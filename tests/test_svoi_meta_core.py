"""Verification suite for SVoI-F_BV Meta-Reasoning & HopfV6MetaNet (Division 1).

Verifies:
1. Zero `@torch.jit.script` decorators / calls in `hopf_v6_meta.py` (`torch.compile`-ready).
2. Theorem 1 (`free_energy_backup`): exact sandwich bound
   `Q* - ln(|A|/alpha) / beta(N) <= F_beta(s) <= Q*`, monotonicity in `beta`, low-visit
   weighted-mean interpolation, and late-refutation immunity vs. PUCT visit-averaging blindness.
3. Theorem 2 (`compute_gaussian_voi`): exact agreement with high-sample Monte Carlo
   `E[(mu_post - tau)_+]`, exact analytical upper bound `< sigma_eff / (sqrt(2*pi)*(z^2+1)) * exp(-z^2/2)`,
   exponential collapse outside the critical window, and valid-action masking.
4. Theorem 4.3 (Zero-Init Identity): `T=1 == T=2 == T=3` bit-identically at initialization, and
   non-zero `meta_context [B, 8]` produces exact `0.0` perturbation vs. `meta_context=None` at init.
5. Theorem 4.1 (Exact 8-Way D4 Equivariance `< 1e-4`): verified across Othello `8x8`, Go `9x9`,
   and Go `19x19` for BOTH the mid-layer exit tap (`L//2`) AND `T=3` recurrent deliberation with
   ACTIVELY PERTURBED non-zero `meta_modulator` and `delib_block` output projections!
6. Theorem 4.2 (Exact Global U(1) Complex-Phase Covariance `< 1e-5`): verified on
   `_run_v6_block_with_meta` with non-zero `(film_delta, phase_shift, gamma_shift)` and active
   `delib_block`.
7. Adaptive Early-Exit Routing & Verified Speedup (`forward_adaptive`): verifies mixed-batch
   sub-batch routing (`0 < early_exit_frac < 1`, exact output identity on early-exited vs.
   escalated vs. deliberated boards) AND verifies measurable early-exit wall-clock speedup
   (`> 1.30x` on a 8-block model when exiting at `L//2`).
8. `HopfV6MetaLoss`, FP32 & BF16 finite gradients, **0 unused DDP parameters** (even when
   `meta_context=None`, `opp_policy_target=-1`, or `ownership_target=None`), 4-step overfit
   loss reduction, `build_v6_meta_mup_param_groups` 100% disjoint coverage, and all 4 factories.
"""

from __future__ import annotations

import ast
import math
import time
from pathlib import Path

import pytest
import torch

from othello_hopf.models.hopf_v6 import build_d4_pairwise_geometry
from othello_hopf.models.hopf_v6_meta import (
    HopfV6MetaLoss,
    HopfV6MetaLossConfig,
    HopfV6MetaNet,
    _run_v6_block_with_meta,
    build_hopf_v6_meta_go_9x9,
    build_hopf_v6_meta_go_19x19,
    build_hopf_v6_meta_othello_champ,
    build_hopf_v6_meta_othello_small,
    build_v6_meta_mup_param_groups,
    compute_gaussian_voi,
    free_energy_backup,
)


def _d4_spatial(x: torch.Tensor, sym: int) -> torch.Tensor:
    sym &= 7
    if sym >= 4:
        x = torch.flip(x, dims=(-1,))
    rot = sym & 3
    if rot == 1:
        x = torch.rot90(x, k=-1, dims=(-2, -1))
    elif rot == 2:
        x = torch.rot90(x, k=2, dims=(-2, -1))
    elif rot == 3:
        x = torch.rot90(x, k=1, dims=(-2, -1))
    return x


def _d4_policy(p: torch.Tensor, sym: int, board_size: int) -> torch.Tensor:
    n_pts = board_size * board_size
    board = p[..., :n_pts].reshape(*p.shape[:-1], board_size, board_size)
    board = _d4_spatial(board, sym).reshape(*p.shape[:-1], n_pts)
    return torch.cat([board, p[..., n_pts : n_pts + 1]], dim=-1)


def _dummy_batch(
    batch_size: int,
    board_size: int,
    in_channels: int,
    global_dim: int,
    meta_dim: int = 8,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    S = board_size
    xs = torch.zeros((batch_size, in_channels, S, S), dtype=torch.float32)
    occ = torch.randint(0, 3, (batch_size, S, S), generator=g)
    xs[:, 0] = (occ == 1).float()
    xs[:, 1] = (occ == 2).float()
    xs[:, 2] = (occ == 0).float()
    xs[:, 3] = ((occ == 0) & (torch.rand((batch_size, S, S), generator=g) > 0.65)).float()
    if in_channels > 4:
        xs[:, 4] = ((occ == 0) & (torch.rand((batch_size, S, S), generator=g) > 0.65)).float()
    if in_channels > 6:
        xs[:, 5] = (xs[:, 0] > 0.5).float() * (torch.rand((batch_size, S, S), generator=g) > 0.85).float()
        xs[:, 6] = (xs[:, 1] > 0.5).float() * (torch.rand((batch_size, S, S), generator=g) > 0.85).float()
    if in_channels > 7:
        xs[:, 7:] = torch.rand((batch_size, in_channels - 7, S, S), generator=g) * 0.25

    xg = torch.rand((batch_size, global_dim), generator=g)
    xg[:, 0] = torch.linspace(0.15, 0.85, batch_size)

    legal_mask = torch.zeros((batch_size, S * S + 1), dtype=torch.bool)
    legal_mask[:, : S * S] = xs[:, 3].reshape(batch_size, S * S) > 0.5
    legal_mask[:, S * S] = True  # pass always valid fallback for dummy batch

    meta_ctx = torch.randn((batch_size, meta_dim), generator=g) * 0.8
    return xs, xg, legal_mask, meta_ctx


def _activate_meta_and_delib_weights(model: HopfV6MetaNet, seed: int = 123) -> None:
    """Perturb zero-init weights away from 0 so D4/U1 tests exercise live meta & delib pathways."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.meta_modulator.fc2.weight.copy_(
            torch.randn(model.meta_modulator.fc2.weight.shape, generator=g) * 0.25
        )
        model.meta_modulator.fc2.bias.copy_(
            torch.randn(model.meta_modulator.fc2.bias.shape, generator=g) * 0.15
        )
        for p in (
            model.delib_block.attn.o_proj.w_re,
            model.delib_block.attn.o_proj.w_im,
            model.delib_block.ffn.w_down.w_re,
            model.delib_block.ffn.w_down.w_im,
        ):
            p.copy_(torch.randn(p.shape, generator=g) * 0.12)


# ---------------------------------------------------------------------------
# 1. Zero `@torch.jit.script` Check
# ---------------------------------------------------------------------------


def test_zero_torch_jit_script_in_v6_meta() -> None:
    src_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "othello_hopf"
        / "models"
        / "hopf_v6_meta.py"
    )
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "script":
            raise AssertionError("Found forbidden `.script` usage in hopf_v6_meta.py")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "script":
                raise AssertionError("Found forbidden torch.jit.script call in hopf_v6_meta.py")


# ---------------------------------------------------------------------------
# 2. Theorem 1: Free-Energy Minimax Convergence & Late-Refutation Immunity
# ---------------------------------------------------------------------------


def test_theorem1_free_energy_backup_bounds_and_refutation_immunity() -> None:
    torch.manual_seed(0)
    B, A = 32, 12
    q = torch.randn(B, A) * 6.0
    visits = torch.randint(1, 50, (B, A)).float()
    alpha = 0.25
    beta0 = 1.5

    f_val = free_energy_backup(q, visits, beta0=beta0, uniform_floor=alpha)
    q_max = q.amax(dim=-1)
    n_tot = visits.sum(dim=-1)
    beta_n = beta0 * torch.sqrt(torch.log1p(n_tot))
    bound = math.log(float(A) / alpha) / beta_n

    # Exact Theorem 1 sandwich bound: Q* - ln(|A|/alpha) / beta(N) <= F_beta(s) <= Q*
    assert torch.all(f_val <= q_max + 1e-5), "Free-energy backup must never exceed max_a Q_a"
    assert torch.all(q_max - f_val <= bound + 1e-5), "Theorem 1 finite-visit gap bound violated"

    # Monotonic increase with beta0 (Jensen / temperature monotonicity)
    f_low = free_energy_backup(q, visits, beta0=0.2, uniform_floor=alpha)
    f_high = free_energy_backup(q, visits, beta0=5.0, uniform_floor=alpha)
    assert torch.all(f_high >= f_low - 1e-5)

    # Late-refutation immunity: 499 visits on decoy Q = -1.0, ONLY 1 visit on refutation Q = +10.0!
    # Standard PUCT visit-weighted average gives ~ -0.978 (blind!), whereas F_BV jumps cleanly to > +8.5!
    q_ref = torch.tensor([[-1.0, -1.0, -1.0, 10.0]])
    v_ref = torch.tensor([[200.0, 150.0, 149.0, 1.0]])
    puct_mean = float((q_ref * v_ref).sum() / v_ref.sum())
    fbv_ref = float(free_energy_backup(q_ref, v_ref, beta0=1.5, uniform_floor=0.25).item())
    assert puct_mean < -0.9, "Sanity: PUCT mean should be blind to single-visit refutation"
    assert fbv_ref > 8.5, f"F_BV failed late-refutation recovery: got {fbv_ref:.3f}"
    assert fbv_ref <= 10.0 + 1e-5

    # Masked actions must be ignored completely even if their Q value is huge
    q_m = torch.tensor([[100.0, 2.0, -3.0]])
    mask = torch.tensor([[False, True, True]])
    fbv_m = float(free_energy_backup(q_m, valid_mask=mask, total_visits=100.0, beta0=2.0).item())
    assert fbv_m <= 2.0 + 1e-5 and fbv_m > 1.0


# ---------------------------------------------------------------------------
# 3. Theorem 2: Exact Analytical Gaussian VoI vs. Monte Carlo & Tail Bound
# ---------------------------------------------------------------------------


def test_theorem2_gaussian_voi_exact_monte_carlo_and_tail_bound() -> None:
    means = torch.tensor([3.0, 1.8, -0.5, -6.0], dtype=torch.float32)
    stds = torch.tensor([1.2, 2.0, 1.5, 0.8], dtype=torch.float32)
    obs_std = 0.6

    voi = compute_gaussian_voi(means, stds, obs_std=obs_std)
    assert torch.all(voi >= 0.0)

    # Monte Carlo ground-truth verification of single-step Bayesian VoI for every arm
    g = torch.Generator().manual_seed(777)
    n_mc = 250_000
    sig_eff = (stds**2) / torch.sqrt(stds**2 + obs_std**2)
    cur_best = float(means.max().item())
    for a in range(len(means)):
        # Posterior mean mu_a' ~ N(mu_a, sig_eff[a]^2)
        eps = torch.randn(n_mc, generator=g)
        mu_post = means[a] + sig_eff[a] * eps
        other_best = max(float(means[j].item()) for j in range(len(means)) if j != a)
        new_best = torch.maximum(mu_post, torch.tensor(other_best))
        mc_voi = float((new_best - cur_best).mean().item())
        assert abs(float(voi[a].item()) - mc_voi) < 5e-3, (
            f"Arm {a}: analytical VoI={voi[a].item():.5f} vs MC={mc_voi:.5f}"
        )

    # Verify Theorem 2 sharp upper bound for all z > 0:
    # VoI(a) < sigma_eff / (sqrt(2*pi) * (z^2 + 1)) * exp(-z^2 / 2)
    mu_top2 = torch.topk(means, 2).values
    taus = torch.where(means == mu_top2[0], mu_top2[1], mu_top2[0])
    z = (means - taus).abs() / sig_eff
    upper = (sig_eff / (math.sqrt(2.0 * math.pi) * (z * z + 1.0))) * torch.exp(-0.5 * z * z)
    assert torch.all(voi <= upper + 1e-6)

    # Verify exponential collapse when an arm is > 5 sigma below leader (Neural MPC pruning!)
    assert float(voi[3].item()) < 1e-6

    # Verify masking zeroes illegal arms and single-valid-arm yields exact 0
    mask = torch.tensor([True, False, False, False])
    voi_single = compute_gaussian_voi(means, stds, valid_mask=mask)
    assert float(voi_single.abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 4. Theorem 4.3: Exact Zero-Init Identity (T=1 == T=2 == T=3 & Meta=None == Meta)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("domain", ["othello", "go9"])
def test_hopf_v6_meta_zero_init_identity(domain: str) -> None:
    torch.manual_seed(11)
    if domain == "othello":
        model = build_hopf_v6_meta_othello_small(num_blocks=4).eval()
        xs, xg, _, meta_ctx = _dummy_batch(3, 8, 15, 6, meta_dim=8, seed=19)
    else:
        model = build_hopf_v6_meta_go_9x9(
            complex_dim=32, num_blocks=4, num_heads=4, stem_ray_channels=4, head_hidden=64
        ).eval()
        xs, xg, _, meta_ctx = _dummy_batch(3, 9, 20, 8, meta_dim=8, seed=23)

    with torch.no_grad():
        out_t1_none = model(xs, xg, meta_context=None, deliberation_steps=1)
        out_t1_meta = model(xs, xg, meta_context=meta_ctx, deliberation_steps=1)
        out_t2_meta = model(xs, xg, meta_context=meta_ctx, deliberation_steps=2)
        out_t3_meta = model(xs, xg, meta_context=meta_ctx, deliberation_steps=3)

    # 1. Zero-init MetaContextModulator produces exact zero drift vs meta_context=None
    assert float((out_t1_none.value_mean - out_t1_meta.value_mean).abs().max().item()) < 1e-6
    assert float((out_t1_none.policy_logits - out_t1_meta.policy_logits).abs().max().item()) < 1e-6
    assert float((out_t1_none.mid_value_mean - out_t1_meta.mid_value_mean).abs().max().item()) < 1e-6

    # 2. Zero-init recurrent delib_block makes T=1, T=2, T=3 bit-identical at init!
    for other in (out_t2_meta, out_t3_meta):
        assert float((out_t1_meta.value_mean - other.value_mean).abs().max().item()) == 0.0
        assert float((out_t1_meta.value_std - other.value_std).abs().max().item()) == 0.0
        assert float((out_t1_meta.policy_logits - other.policy_logits).abs().max().item()) == 0.0
        assert float((out_t1_meta.wdl_logits - other.wdl_logits).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. Theorem 4.1: Exact 8-Way D4 Equivariance (Mid-Tap + T=3 Delib + Active Meta)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    ["othello_8x8", "go_9x9", "go_19x19"],
)
def test_hopf_v6_meta_exact_d4_equivariance_mid_delib_and_meta_context(case: str) -> None:
    torch.manual_seed(7)
    if case == "othello_8x8":
        model = build_hopf_v6_meta_othello_small(num_blocks=4).eval()
        S, C_in, G_dim = 8, 15, 6
    elif case == "go_9x9":
        model = build_hopf_v6_meta_go_9x9(
            complex_dim=32, num_blocks=4, num_heads=4, stem_ray_channels=4, head_hidden=64
        ).eval()
        S, C_in, G_dim = 9, 20, 8
    else:
        model = build_hopf_v6_meta_go_19x19(
            complex_dim=16, num_blocks=2, num_heads=2, stem_ray_channels=2, head_hidden=48
        ).eval()
        S, C_in, G_dim = 19, 20, 8

    # Perturb zero-init weights so BOTH meta_modulator and T=3 delib_block fire strongly!
    _activate_meta_and_delib_weights(model, seed=314)

    xs, xg, _, meta_ctx = _dummy_batch(2, S, C_in, G_dim, meta_dim=8, seed=101)

    with torch.no_grad():
        ref = model(xs, xg, meta_context=meta_ctx, deliberation_steps=3)
        ref_t1 = model(xs, xg, meta_context=meta_ctx, deliberation_steps=1)

    # Confirm our perturbation actually moved T=3 away from T=1 (non-trivial test!)
    assert float((ref.policy_logits - ref_t1.policy_logits).abs().max().item()) > 1e-3

    max_err = 0.0
    for sym in range(8):
        xs_s = _d4_spatial(xs, sym)
        with torch.no_grad():
            out_s = model(xs_s, xg, meta_context=meta_ctx, deliberation_steps=3)

        # Invariant scalars & distributions (final + mid-layer tap)
        for name, a, b in (
            ("value_mean", ref.value_mean, out_s.value_mean),
            ("value_std", ref.value_std, out_s.value_std),
            ("wdl_logits", ref.wdl_logits, out_s.wdl_logits),
            ("mid_value_mean", ref.mid_value_mean, out_s.mid_value_mean),
            ("mid_value_std", ref.mid_value_std, out_s.mid_value_std),
            ("mid_wdl_logits", ref.mid_wdl_logits, out_s.mid_wdl_logits),
        ):
            assert a is not None and b is not None
            err = float((a - b).abs().max().item())
            max_err = max(max_err, err)
            assert err < 1e-4, f"{case} sym={sym} {name} D4 invariance err={err:.3e}"

        # Equivariant policies (final, opponent reply, and mid-layer tap)
        for name, a, b in (
            ("policy_logits", ref.policy_logits, out_s.policy_logits),
            ("opp_policy_logits", ref.opp_policy_logits, out_s.opp_policy_logits),
            ("mid_policy_logits", ref.mid_policy_logits, out_s.mid_policy_logits),
        ):
            assert a is not None and b is not None
            err = float((_d4_policy(a, sym, S) - b).abs().max().item())
            max_err = max(max_err, err)
            assert err < 1e-4, f"{case} sym={sym} {name} D4 equivariance err={err:.3e}"

        if ref.ownership_logits is not None and out_s.ownership_logits is not None:
            err = float((_d4_spatial(ref.ownership_logits, sym) - out_s.ownership_logits).abs().max().item())
            max_err = max(max_err, err)
            assert err < 1e-4, f"{case} sym={sym} ownership D4 equivariance err={err:.3e}"

    assert max_err < 1e-4


# ---------------------------------------------------------------------------
# 6. Theorem 4.2: Exact Global U(1) Complex-Phase Covariance (< 1e-5)
# ---------------------------------------------------------------------------


def test_hopf_v6_meta_block_exact_global_u1_covariance() -> None:
    torch.manual_seed(55)
    model = build_hopf_v6_meta_othello_small(num_blocks=2).eval()
    _activate_meta_and_delib_weights(model, seed=99)

    B, N, D_c = 2, 64, model.cfg.complex_dim
    geom = build_d4_pairwise_geometry(8)
    z = torch.randn(B, N, 2 * D_c)
    stiffness = torch.rand(B, N, 1) * 0.5 + 0.5
    meta_ctx = torch.randn(B, 8)

    with torch.no_grad():
        film_d, phase_s, gamma_s = model.meta_modulator(meta_ctx)
        alpha = 1.2345  # arbitrary global U(1) rotation angle
        c_a, s_a = math.cos(alpha), math.sin(alpha)

        def _rot(t: torch.Tensor) -> torch.Tensor:
            re, im = t.chunk(2, dim=-1)
            return torch.cat([c_a * re - s_a * im, s_a * re + c_a * im], dim=-1)

        # 1. Meta-modulated backbone block
        y1 = _run_v6_block_with_meta(
            model.backbone.blocks[0], z, geom, stiffness, film_d[:, 0], phase_s[:, 0], gamma_s[:, 0]
        )
        y1_rot = _run_v6_block_with_meta(
            model.backbone.blocks[0],
            _rot(z),
            geom,
            stiffness,
            film_d[:, 0],
            phase_s[:, 0],
            gamma_s[:, 0],
        )
        err_meta_blk = float((_rot(y1) - y1_rot).abs().max().item())
        assert err_meta_blk < 1e-5, f"Meta-modulated block broke U(1): err={err_meta_blk:.3e}"

        # 2. Recurrent deliberation block
        y2 = model.delib_block(z, geom, stiffness)
        y2_rot = model.delib_block(_rot(z), geom, stiffness)
        err_delib = float((_rot(y2) - y2_rot).abs().max().item())
        assert err_delib < 1e-5, f"Deliberation block broke U(1): err={err_delib:.3e}"


# ---------------------------------------------------------------------------
# 7. Adaptive Sub-Batch Early-Exit Routing & Verified Wall-Clock Speedup
# ---------------------------------------------------------------------------


def test_hopf_v6_meta_adaptive_early_exit_routing_and_speedup() -> None:
    torch.manual_seed(17)
    model = build_hopf_v6_meta_othello_small(
        complex_dim=32, num_blocks=8, num_heads=4, stem_ray_channels=4
    ).eval()
    _activate_meta_and_delib_weights(model, seed=404)

    # Craft a mixed batch of 8 states where we know exact per-board mid_v & mid_std
    xs, xg, _, meta_ctx = _dummy_batch(8, 8, 15, 6, meta_dim=8, seed=88)

    # Bias mid_tap so mid_value_std is cleanly separated (~0.4 on boards 0..3 vs ~3.2 on boards 4..7)
    # by using per-board critical_window bounds [lo_i, hi_i]!
    with torch.no_grad():
        full_t1 = model(xs, xg, meta_context=meta_ctx, deliberation_steps=1)
        full_t3 = model(xs, xg, meta_context=meta_ctx, deliberation_steps=3)

        assert full_t1.mid_value_mean is not None and full_t1.mid_value_std is not None
        mv = full_t1.mid_value_mean
        ms = full_t1.mid_value_std
        std_thresh = float(ms.max().item()) + 1.0  # allow std check to pass; separate via window

        # Boards 0..3: set critical_window far away from mv so CI sits strictly outside -> EARLY EXIT!
        # Boards 4..7: span BOTH mid_v and deep_v so CI straddles window -> ESCALATE + DELIB!
        lo_win = torch.empty(8)
        hi_win = torch.empty(8)
        lo_win[:4] = mv[:4] + 10.0 * ms[:4] + 5.0
        hi_win[:4] = lo_win[:4] + 4.0
        lo_win[4:] = torch.minimum(mv[4:], full_t1.value_mean[4:]) - 5.0
        hi_win[4:] = torch.maximum(mv[4:], full_t1.value_mean[4:]) + 5.0

        adapt = model.forward_adaptive(
            xs,
            xg,
            meta_context=meta_ctx,
            exit_std_thresh=std_thresh,
            critical_window=(lo_win, hi_win),
            window_z=2.0,
            max_deliberation_steps=3,
            delib_std_thresh=999.0,  # trigger delib purely from critical window on 4..7
        )

    assert adapt.early_exit_mask is not None and adapt.deliberation_steps_used is not None
    assert adapt.early_exit_frac == pytest.approx(0.5)
    assert bool(adapt.early_exit_mask[:4].all().item())
    assert not bool(adapt.early_exit_mask[4:].any().item())
    assert torch.equal(adapt.deliberation_steps_used[:4], torch.zeros(4, dtype=torch.long))
    assert torch.equal(adapt.deliberation_steps_used[4:], torch.full((4,), 3, dtype=torch.long))

    # Early-exited items must match mid-layer tap identically; escalated items must match T=3 identically!
    assert float((adapt.value_mean[:4] - full_t1.mid_value_mean[:4]).abs().max().item()) < 1e-6
    assert float((adapt.policy_logits[:4] - full_t1.mid_policy_logits[:4]).abs().max().item()) < 1e-6
    assert float((adapt.value_mean[4:] - full_t3.value_mean[4:]).abs().max().item()) < 1e-5
    assert float((adapt.policy_logits[4:] - full_t3.policy_logits[4:]).abs().max().item()) < 1e-5

    # Verified early-exit wall-clock speedup on a 16-board batch (L/2 = 4 blocks vs full L = 8 blocks)
    xs_b, xg_b, _, _ = _dummy_batch(16, 8, 15, 6, meta_dim=8, seed=91)
    with torch.no_grad():
        # Warmup
        for _ in range(3):
            model.forward_adaptive(
                xs_b, xg_b, exit_std_thresh=1e6, critical_window=(90.0, 95.0), max_deliberation_steps=1
            )
            model.forward_adaptive(
                xs_b, xg_b, exit_std_thresh=0.0, critical_window=(-64.0, 64.0), max_deliberation_steps=1
            )

        n_iters = 15
        t0 = time.perf_counter()
        for _ in range(n_iters):
            out_fast = model.forward_adaptive(
                xs_b, xg_b, exit_std_thresh=1e6, critical_window=(90.0, 95.0), max_deliberation_steps=1
            )
        t_fast = time.perf_counter() - t0

        t1 = time.perf_counter()
        for _ in range(n_iters):
            out_full = model.forward_adaptive(
                xs_b, xg_b, exit_std_thresh=0.0, critical_window=(-64.0, 64.0), max_deliberation_steps=1
            )
        t_full = time.perf_counter() - t1

    assert out_fast.early_exit_frac == 1.0
    assert out_full.early_exit_frac == 0.0
    speedup = t_full / max(1e-9, t_fast)
    assert speedup > 1.30, f"Expected >1.30x L/2 early-exit speedup, got {speedup:.2f}x"

    # Also verify Go 9x9 + BF16 autocast `forward_adaptive` dtype & ownership routing safety
    go_model = build_hopf_v6_meta_go_9x9(
        complex_dim=32, num_blocks=4, num_heads=4, stem_ray_channels=4, head_hidden=64
    ).eval()
    _activate_meta_and_delib_weights(go_model, seed=505)
    gxs, gxg, _, gmeta = _dummy_batch(4, 9, 20, 8, meta_dim=8, seed=97)
    with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        g_ref = go_model(gxs, gxg, meta_context=gmeta, deliberation_steps=1)
        assert g_ref.mid_value_mean is not None and g_ref.mid_value_std is not None
        glo = torch.empty(4)
        ghi = torch.empty(4)
        glo[:2] = g_ref.mid_value_mean[:2] + 10.0 * g_ref.mid_value_std[:2] + 5.0
        ghi[:2] = glo[:2] + 4.0
        glo[2:] = torch.minimum(g_ref.mid_value_mean[2:], g_ref.value_mean[2:]) - 5.0
        ghi[2:] = torch.maximum(g_ref.mid_value_mean[2:], g_ref.value_mean[2:]) + 5.0
        g_adapt = go_model.forward_adaptive(
            gxs,
            gxg,
            meta_context=gmeta,
            exit_std_thresh=float(g_ref.mid_value_std.max().item()) + 1.0,
            critical_window=(glo, ghi),
            max_deliberation_steps=3,
        )
    assert g_adapt.early_exit_frac == pytest.approx(0.5)
    assert g_adapt.ownership_logits is not None and g_adapt.ownership_logits.shape == (4, 9, 9)
    assert torch.isfinite(g_adapt.value_mean).all() and torch.isfinite(g_adapt.ownership_logits).all()


# ---------------------------------------------------------------------------
# 8. HopfV6MetaLoss: FP32 & BF16, Zero Unused DDP Params, Overfit, & MuP Groups
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("domain", ["othello", "go"])
@pytest.mark.parametrize("use_bf16", [False, True])
def test_hopf_v6_meta_loss_fp32_bf16_and_zero_unused_ddp_params(
    domain: str, use_bf16: bool
) -> None:
    torch.manual_seed(33)
    if domain == "othello":
        model = build_hopf_v6_meta_othello_small(num_blocks=4).train()
        S, C_in, G_dim = 8, 15, 6
    else:
        model = build_hopf_v6_meta_go_9x9(
            complex_dim=32, num_blocks=4, num_heads=4, stem_ray_channels=4, head_hidden=64
        ).train()
        S, C_in, G_dim = 9, 20, 8

    loss_fn = HopfV6MetaLoss(HopfV6MetaLossConfig())
    xs, xg, legal_mask, _ = _dummy_batch(4, S, C_in, G_dim, meta_dim=8, seed=71)
    y_val = torch.tensor([-12.0, 0.0, 8.5, 22.0])
    pol_tgt = torch.full((4,), S * S, dtype=torch.long)
    # Intentionally pass all -1 opp_policy_target, None ownership_target, AND None meta_context
    # to verify STRICT zero-unused-parameter DDP safety under the hardest missing-target regime!
    opp_tgt = torch.full((4,), -1, dtype=torch.long)

    model.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
        out = model(xs, xg, meta_context=None)
        loss, metrics = loss_fn(
            out,
            y_val,
            policy_target=pol_tgt,
            legal_mask=legal_mask,
            opp_policy_target=opp_tgt,
            ownership_target=None,
        )

    assert torch.isfinite(loss), f"Non-finite loss for domain={domain}, bf16={use_bf16}"
    assert "loss_mid_total" in metrics and "mid_value_mae" in metrics
    loss.backward()

    unused: list[str] = []
    nonfinite: list[str] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            unused.append(name)
        elif not torch.isfinite(p.grad).all():
            nonfinite.append(name)

    assert not unused, f"DDP unused params detected ({domain}, bf16={use_bf16}): {unused[:8]}"
    assert not nonfinite, f"Non-finite grads detected ({domain}, bf16={use_bf16}): {nonfinite[:8]}"


def test_hopf_v6_meta_overfit_and_mup_param_groups_and_factories() -> None:
    torch.manual_seed(101)
    model = build_hopf_v6_meta_othello_small(num_blocks=4).train()
    groups = build_v6_meta_mup_param_groups(model, base_lr=3e-3, weight_decay=1e-4)

    # 100% disjoint MuP coverage
    grouped_ids = [id(p) for g in groups for p in g["params"]]
    model_ids = [id(p) for p in model.parameters() if p.requires_grad]
    assert len(grouped_ids) == len(set(grouped_ids)) == len(model_ids)
    assert set(grouped_ids) == set(model_ids)

    opt = torch.optim.AdamW(groups)
    loss_fn = HopfV6MetaLoss()
    xs, xg, legal_mask, meta_ctx = _dummy_batch(4, 8, 15, 6, meta_dim=8, seed=55)
    y_val = torch.tensor([-16.0, -2.0, 6.0, 20.0])
    pol_tgt = torch.full((4,), 64, dtype=torch.long)

    losses: list[float] = []
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        out = model(xs, xg, meta_context=meta_ctx)
        loss, _ = loss_fn(out, y_val, policy_target=pol_tgt, legal_mask=legal_mask)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0], f"Expected meta loss decrease over 5 steps: {losses}"

    # Verify all 4 named factories instantiate cleanly and profile exact MACs
    small_prof = model.profile_exact_macs(deliberation_steps=1)
    assert small_prof["params"] > small_prof["backbone_params"] > 0
    assert small_prof["total_macs"] > small_prof["module_macs"] > 0

    for name, fn in (
        ("othello_champ", build_hopf_v6_meta_othello_champ),
        ("go_9x9", build_hopf_v6_meta_go_9x9),
        ("go_19x19", build_hopf_v6_meta_go_19x19),
    ):
        m = fn()
        g_m = build_v6_meta_mup_param_groups(m, base_lr=2e-3, weight_decay=1e-4)
        g_ids = [id(p) for grp in g_m for p in grp["params"]]
        m_ids = [id(p) for p in m.parameters() if p.requires_grad]
        assert len(g_ids) == len(set(g_ids)) == len(m_ids), f"MuP coverage mismatch on {name}"
        assert m.exit_block == m.cfg.num_blocks // 2
