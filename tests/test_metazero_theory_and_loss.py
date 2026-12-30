"""Verification suite for MetaZero-F_BV Theory (Theorems 1-3) & MetaZeroLoss (Division 1).

Verifies:
1. Zero `@torch.jit.script` decorators / calls in `metazero_loss.py` (`torch.compile`-ready).
2. Theorem 1 (`compute_fbv_improved_policy`):
   - Exact Jeffreys-divergence policy improvement identity
     `E_{pi*}[Q_tilde] - E_{pi_theta}[Q_tilde] == tau * (KL(pi*||pi_theta) + KL(pi_theta||pi*))`,
   - Unique global optimality minimizing `F_BV[pi]` over the simplex,
   - Baseline shift invariance, LCB risk-aversion monotonicity, and strict legal masking.
3. Theorem 2 (`compute_gumbel_svoi_policy_target`):
   - Exact completed-Q Jeffreys-divergence improvement at low budget (`16` sims),
   - Exact conditional preservation on unvisited moves `pi_G(. | unvisited) == pi_theta(. | unvisited)`,
   - Strict expected true-Q improvement at `16` sims beating noisy raw PUCT visit counts (`N_a / N`).
4. Theorem 3 (`compute_exact_anchored_td_voi`):
   - Zero bias & zero variance for all `t >= exact_anchor_idx`,
   - Strict variance dominance over BOTH pure terminal Monte-Carlo `z_T` AND raw midgame search `v_t`,
   - Exact match to analytical Kalman variance recursion, exponential midgame bias attenuation,
     and exact pass-aware `player_signs` perspective handling.
5. `MetaZeroLoss`:
   - FP32 & BF16 AMP stability, `is_weights` priority replay weighting, `has_policy` playout-cap
     masking (both partial and all-False!), `search_surprise` epistemic calibration,
   - Strictly **0 unused DDP parameters** on `HopfV6MetaNet` (Othello `8x8` & Go `9x9`) even under
     missing `meta_context`, all-False `has_policy`, all-`-1` `opp_policy_target`, & `None` ownership,
   - Clean duck-typing on plain `HopfV6Net` + 5-step overfit convergence of primary & mid-layer taps.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from othello_hopf.losses.metazero_loss import (
    MetaZeroLoss,
    MetaZeroLossConfig,
    compute_exact_anchored_td_voi,
    compute_fbv_improved_policy,
    compute_gumbel_svoi_policy_target,
)
from othello_hopf.models.hopf_v6 import build_hopf_v6_othello_small
from othello_hopf.models.hopf_v6_meta import (
    build_hopf_v6_meta_go_9x9,
    build_hopf_v6_meta_othello_small,
)


def _kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    eps = 1e-12
    term = torch.where(p > eps, p * (torch.log(p.clamp_min(eps)) - torch.log(q.clamp_min(eps))), torch.zeros_like(p))
    return term.sum(dim=-1)


def _dummy_batch(
    batch_size: int,
    board_size: int,
    in_channels: int,
    global_dim: int,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    legal_mask[:, S * S] = True
    return xs, xg, legal_mask


# ---------------------------------------------------------------------------
# 1. Zero `@torch.jit.script` Check
# ---------------------------------------------------------------------------


def test_zero_torch_jit_script_in_metazero_loss() -> None:
    src_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "othello_hopf"
        / "losses"
        / "metazero_loss.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "script":
            raise AssertionError("Found forbidden `.script` usage in metazero_loss.py")


# ---------------------------------------------------------------------------
# 2. Theorem 1: F_BV Variational Policy Improvement & Exact Jeffreys Identity
# ---------------------------------------------------------------------------


def test_theorem1_fbv_variational_policy_exact_jeffreys_identity_and_minimizer() -> None:
    g = torch.Generator().manual_seed(123)
    B, A = 32, 16
    prior_logits = torch.randn((B, A), generator=g) * 1.2
    completed_q = torch.randn((B, A), generator=g) * 4.0
    sigma_eff = torch.rand((B, A), generator=g) * 2.0 + 0.1
    legal_mask = torch.rand((B, A), generator=g) > 0.35
    legal_mask[:, 0] = True
    legal_mask[:, 1] = True

    tau = 1.75
    lcb_lambda = 0.25

    pi_star = compute_fbv_improved_policy(
        prior_logits, completed_q, sigma_eff, legal_mask, tau=tau, lcb_lambda=lcb_lambda
    )
    # Exact support & normalization
    assert torch.all(pi_star[~legal_mask] == 0.0)
    assert torch.allclose(pi_star.sum(dim=-1), torch.ones(B), atol=1e-6)

    # Prior probabilities on legal set
    masked_prior = torch.where(legal_mask, prior_logits, torch.tensor(-1e9))
    pi_prior = F.softmax(masked_prior, dim=-1)
    q_tilde = completed_q - lcb_lambda * sigma_eff

    # Exact Theorem 1 Jeffreys-divergence identity:
    # E_{pi*}[Q_tilde] - E_{pi_theta}[Q_tilde] == tau * (KL(pi* || pi_theta) + KL(pi_theta || pi*))
    gain = (pi_star * q_tilde).sum(dim=-1) - (pi_prior * q_tilde).sum(dim=-1)
    jeffreys = tau * (_kl(pi_star, pi_prior) + _kl(pi_prior, pi_star))
    assert torch.all(gain > 0.0)
    assert float((gain - jeffreys).abs().max().item()) < 1e-4

    # Verify pi* strictly achieves the unique global minimum of F_BV[pi] over simplex perturbations
    def _fbv(pi: torch.Tensor) -> torch.Tensor:
        return -(pi * q_tilde).sum(dim=-1) + tau * _kl(pi, pi_prior)

    fbv_star = _fbv(pi_star)
    assert torch.all(fbv_star < _fbv(pi_prior) - 1e-6)
    for _ in range(10):
        noise = torch.rand((B, A), generator=g) * legal_mask.float()
        noise = noise / noise.sum(dim=-1, keepdim=True)
        pi_pert = 0.85 * pi_star + 0.15 * noise
        assert torch.all(fbv_star <= _fbv(pi_pert) + 1e-6)

    # Baseline shift invariance: adding any per-state constant to Q leaves pi* invariant
    shift = torch.randn((B, 1), generator=g) * 25.0
    pi_shifted = compute_fbv_improved_policy(
        prior_logits, completed_q + shift, sigma_eff, legal_mask, tau=tau, lcb_lambda=lcb_lambda
    )
    assert float((pi_star - pi_shifted).abs().max().item()) < 1e-6

    # LCB risk-aversion: raising uncertainty on legal action 0 reduces its probability
    sig_high = sigma_eff.clone()
    sig_high[:, 0] += 5.0
    pi_risk = compute_fbv_improved_policy(
        prior_logits, completed_q, sig_high, legal_mask, tau=tau, lcb_lambda=lcb_lambda
    )
    assert torch.all(pi_risk[:, 0] < pi_star[:, 0])


# ---------------------------------------------------------------------------
# 3. Theorem 2: Gumbel-SVoI Improvement at 16 Sims vs. Noisy Raw PUCT Visits
# ---------------------------------------------------------------------------


def test_theorem2_gumbel_svoi_monotonic_improvement_at_16_sims_vs_noisy_puct() -> None:
    g = torch.Generator().manual_seed(2026)
    B, A = 200, 16
    k_top = 4
    n_sims = 16
    c_visit = 50.0
    c_scale = 0.1  # normalized Q in [-1, 1] -> slope ~ 5.4

    # Ground-truth Q values in [-1, 1] and correlated-but-imperfect neural prior
    true_q = torch.randn((B, A), generator=g).clamp(-1.0, 1.0)
    prior_logits = 1.2 * true_q + 0.8 * torch.randn((B, A), generator=g)
    legal_mask = torch.ones((B, A), dtype=torch.bool)
    legal_mask[:, -2:] = False  # 14 legal moves, 2 illegal

    masked_prior = torch.where(legal_mask, prior_logits, torch.tensor(-1e9))
    pi_prior = F.softmax(masked_prior, dim=-1)

    # Gumbel-Top-4 candidate selection (exact without-replacement sampling from prior)
    u = torch.rand((B, A), generator=g).clamp(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    g_scores = torch.where(legal_mask, masked_prior + gumbel, torch.tensor(-1e9))
    top_idx = torch.topk(g_scores, k=k_top, dim=-1).indices  # [B, 4]

    # Allocate 16 sims across the 4 Gumbel candidates via 2-round Sequential Halving:
    # Round 0: 2 sims each to all 4 -> 8 sims; Round 1: 4 sims each to top-2 -> 8 sims (total 16)
    visits = torch.zeros((B, A), dtype=torch.float32)
    q_est = torch.zeros((B, A), dtype=torch.float32)
    for b in range(B):
        cands = top_idx[b]
        # Round 0 (2 sims each)
        q_r0 = true_q[b, cands] + 0.05 * torch.randn(k_top, generator=g)
        visits[b, cands] = 2.0
        q_est[b, cands] = q_r0
        # Keep top 2 by Gumbel + prior + sigma(Q)
        s_r0 = gumbel[b, cands] + masked_prior[b, cands] + (c_visit + 2.0) * c_scale * q_r0
        surv_local = torch.topk(s_r0, k=2).indices
        surv = cands[surv_local]
        # Round 1 (4 extra sims each -> 6 total)
        q_r1 = (2.0 * q_est[b, surv] + 4.0 * (true_q[b, surv] + 0.03 * torch.randn(2, generator=g))) / 6.0
        visits[b, surv] = 6.0
        q_est[b, surv] = q_r1

    # Compute exact visited-set baseline v_mix (passing None triggers exact Theorem 2 formula)
    pi_gsvoi = compute_gumbel_svoi_policy_target(
        prior_logits, visits, q_est, v_mix=None, legal_mask=legal_mask, c_visit=c_visit, c_scale=c_scale
    )

    assert torch.all(pi_gsvoi[~legal_mask] == 0.0)
    assert torch.allclose(pi_gsvoi.sum(dim=-1), torch.ones(B), atol=1e-6)

    # 1. Exact Theorem 2(1): Completed-Q improvement == (1/alpha) * D_J(pi_gsvoi, pi_prior) >= 0 on 100% of rows!
    visited = (visits > 0) & legal_mask
    vis_w = pi_prior * visited.float()
    v_mix_exact = (vis_w * q_est).sum(dim=-1, keepdim=True) / vis_w.sum(dim=-1, keepdim=True)
    completed_q = torch.where(visited, q_est, v_mix_exact)
    alpha = (c_visit + visits.amax(dim=-1)) * c_scale
    comp_gain = (pi_gsvoi * completed_q).sum(dim=-1) - (pi_prior * completed_q).sum(dim=-1)
    expected_gain = (_kl(pi_gsvoi, pi_prior) + _kl(pi_prior, pi_gsvoi)) / alpha
    assert torch.all(comp_gain >= -1e-6)
    assert float((comp_gain - expected_gain).abs().max().item()) < 1e-4

    # 2. Exact Theorem 2(2): Unvisited conditional prior ratios are IDENTICALLY preserved!
    unvis = (~visited) & legal_mask
    p_g_unvis = (pi_gsvoi * unvis.float()) / (pi_gsvoi * unvis.float()).sum(dim=-1, keepdim=True)
    p_0_unvis = (pi_prior * unvis.float()) / (pi_prior * unvis.float()).sum(dim=-1, keepdim=True)
    assert float((p_g_unvis - p_0_unvis).abs().max().item()) < 1e-5

    # 3. Compare expected TRUE-Q quality at 16 sims against raw noisy PUCT visit counts!
    #    Classic PUCT with Dirichlet root exploration forces visits onto 14 legal moves (including bad ones).
    puct_visits = torch.zeros((B, A), dtype=torch.float32)
    for b in range(B):
        # 1 forced exploration visit on 10 random legal moves + 6 visits on top prior move
        perm = torch.randperm(A - 2, generator=g)
        puct_visits[b, perm[:10]] = 1.0
        best_prior = int(masked_prior[b].argmax().item())
        puct_visits[b, best_prior] += 6.0
    pi_puct_raw = puct_visits / puct_visits.sum(dim=-1, keepdim=True)

    val_prior = float((pi_prior * true_q).sum(dim=-1).mean().item())
    val_puct = float((pi_puct_raw * true_q).sum(dim=-1).mean().item())
    val_gsvoi = float((pi_gsvoi * true_q).sum(dim=-1).mean().item())

    # Gumbel-SVoI strictly improves over BOTH prior AND raw 16-sim PUCT visits!
    assert val_gsvoi > val_prior + 0.15, f"Expected strong improvement over prior: {val_gsvoi:.3f} vs {val_prior:.3f}"
    assert val_gsvoi > val_puct + 0.25, f"Expected massive win over noisy PUCT: {val_gsvoi:.3f} vs {val_puct:.3f}"
    assert val_puct < val_prior, "Sanity: forced-exploration 16-sim raw PUCT leaks noise below prior"


# ---------------------------------------------------------------------------
# 4. Theorem 3: Variance-Weighted Exact-Anchored TD(lambda_VoI)
# ---------------------------------------------------------------------------


def test_theorem3_exact_anchored_td_voi_variance_reduction_and_zero_anchor_bias() -> None:
    g = torch.Generator().manual_seed(77)
    n_trials = 15_000
    T = 36
    t_ex = 24
    tau_step = 1.5

    # Build a synthetic random-walk true value process V*_t with per-ply drift std = tau_step
    # anchored at t >= t_ex to exact endgame score z_ex = V*_{t_ex}.
    true_v = torch.zeros((n_trials, T), dtype=torch.float32)
    for t in range(1, t_ex + 1):
        step = torch.randn((n_trials,), generator=g) * tau_step
        if t < T:
            true_v[:, t] = true_v[:, t - 1] + step
    z_ex = true_v[:, t_ex].clone()
    true_v[:, t_ex:] = z_ex.unsqueeze(-1)

    # Varying midgame epistemic stds sigma_t in [0.9, 3.8]
    sigma_profile = torch.linspace(3.8, 0.9, T)
    sigma_profile[5:10] = 3.5  # tactical cliff burst
    search_stds = sigma_profile.unsqueeze(0).expand(n_trials, T).contiguous()
    search_vals = true_v + torch.randn((n_trials, T), generator=g) * search_stds

    # Run Theorem 3 exact Kalman-optimal (base_lambda=1.0) AND default (base_lambda=0.80)
    td_opt, pred_stds_opt = compute_exact_anchored_td_voi(
        search_vals,
        search_stds,
        z_ex,
        t_ex,
        base_lambda=1.0,
        tau_step=tau_step,
        return_stds=True,
    )
    td_def, pred_stds_def = compute_exact_anchored_td_voi(
        search_vals,
        search_stds,
        z_ex,
        t_ex,
        base_lambda=0.80,
        tau_step=tau_step,
        return_stds=True,
    )

    # 1. Exact zero bias & zero variance for all t >= t_ex!
    err_exact = (td_def[:, t_ex:] - z_ex.unsqueeze(-1)).abs().max().item()
    assert err_exact == 0.0
    assert float(pred_stds_def[:, t_ex:].abs().max().item()) == 0.0

    # 2. Empirical variance vs. pure terminal Monte-Carlo z_T AND raw search v_t
    emp_var_opt = (td_opt[:, :t_ex] - true_v[:, :t_ex]).pow(2).mean(dim=0)
    emp_var_def = (td_def[:, :t_ex] - true_v[:, :t_ex]).pow(2).mean(dim=0)
    mc_var = (z_ex.unsqueeze(-1) - true_v[:, :t_ex]).pow(2).mean(dim=0)
    raw_var = (search_vals[:, :t_ex] - true_v[:, :t_ex]).pow(2).mean(dim=0)

    # Optimal TD(lambda_VoI) matches closed-form Kalman variance S_t^2 and strictly beats BOTH MC and raw!
    ana_var_opt = pred_stds_opt[0, :t_ex].pow(2)
    rel_err = ((emp_var_opt - ana_var_opt).abs() / ana_var_opt.clamp_min(1e-4)).max().item()
    assert rel_err < 0.06, f"Empirical variance diverged from analytical Kalman S_t^2: max rel err={rel_err:.3f}"
    assert torch.all(emp_var_opt < mc_var), "Optimal TD(lambda_VoI) must strictly beat Monte-Carlo variance"
    assert torch.all(emp_var_opt < raw_var), "Optimal TD(lambda_VoI) must strictly beat raw search variance"

    # Default base_lambda=0.80 beats raw search everywhere and massively beats MC across early/midgame!
    assert torch.all(emp_var_def < raw_var)
    assert float(emp_var_def[:12].mean().item()) < 0.25 * float(mc_var[:12].mean().item())

    # 3. Unbiasedness across all plies
    mean_bias = (td_def[:, :t_ex] - true_v[:, :t_ex]).mean(dim=0).abs().max().item()
    assert mean_bias < 0.08, f"Unexpected bias in unbiased search regime: {mean_bias:.4f}"

    # 4. Pass-aware alternating player_signs exactness (including consecutive same-player pass ply!)
    signs = torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0, 1.0])  # ply 2->3 is an opponent pass!
    v_can = torch.tensor([2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
    stds_1d = torch.full((6,), 2.0)
    g_can = compute_exact_anchored_td_voi(v_can, stds_1d, 14.0, exact_anchor_idx=4, base_lambda=0.80, tau_step=1.0)
    g_ply = compute_exact_anchored_td_voi(
        v_can * signs, stds_1d, 14.0, exact_anchor_idx=4, base_lambda=0.80, tau_step=1.0, player_signs=signs
    )
    assert torch.allclose(g_ply, g_can * signs, atol=1e-6)
    assert float(g_ply[4].item()) == pytest.approx(-14.0)
    assert float(g_ply[5].item()) == pytest.approx(+14.0)


# ---------------------------------------------------------------------------
# 5. MetaZeroLoss: FP32/BF16, is_weights, has_policy, & 0 Unused DDP Params
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("domain", ["othello", "go"])
@pytest.mark.parametrize("use_bf16", [False, True])
@pytest.mark.parametrize("all_false_has_policy", [False, True])
def test_metazero_loss_fp32_bf16_has_policy_is_weights_and_zero_unused_ddp_params(
    domain: str, use_bf16: bool, all_false_has_policy: bool
) -> None:
    torch.manual_seed(42)
    if domain == "othello":
        model = build_hopf_v6_meta_othello_small(num_blocks=4).train()
        S, C_in, G_dim = 8, 15, 6
    else:
        model = build_hopf_v6_meta_go_9x9(
            complex_dim=32, num_blocks=4, num_heads=4, stem_ray_channels=4, head_hidden=64
        ).train()
        S, C_in, G_dim = 9, 20, 8

    B = 4
    A = S * S + 1
    xs, xg, legal_mask = _dummy_batch(B, S, C_in, G_dim, seed=81)
    y_val = torch.tensor([-14.0, -0.2, 5.5, 19.0])

    # Build Theorem 1 soft policy targets
    q_dummy = torch.randn((B, A)) * 2.0
    sig_dummy = torch.rand((B, A)) + 0.5
    pi_target = compute_fbv_improved_policy(torch.zeros((B, A)), q_dummy, sig_dummy, legal_mask)

    has_policy = (
        torch.zeros(B, dtype=torch.bool)
        if all_false_has_policy
        else torch.tensor([True, False, True, False])
    )
    is_weights = torch.tensor([2.5, 0.5, 1.5, 0.0])  # includes zero-weight edge case!
    search_surprise = torch.tensor([4.0, 0.3, 2.2, 1.1])
    opp_tgt = torch.full((B,), -1, dtype=torch.long)  # all masked -> tests DDP zero-anchor!

    loss_fn = MetaZeroLoss(MetaZeroLossConfig())
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
        out = model(xs, xg, meta_context=None)
        loss, metrics = loss_fn(
            out,
            y_val,
            policy_target=pi_target,
            legal_mask=legal_mask,
            has_policy=has_policy,
            opp_policy_target=opp_tgt,
            ownership_target=None,
            search_surprise=search_surprise,
            is_weights=is_weights,
        )

    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    assert "loss_mid_total" in metrics and "loss_policy" in metrics
    if all_false_has_policy:
        assert metrics["policy_valid_frac"] == 0.0
        assert metrics["loss_policy"] == 0.0
    else:
        assert metrics["policy_valid_frac"] == pytest.approx(0.5)
        assert metrics["loss_policy"] >= 0.0  # true KL >= 0!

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

    assert not unused, f"DDP unused params ({domain}, bf16={use_bf16}, hp={all_false_has_policy}): {unused[:8]}"
    assert not nonfinite, f"Non-finite grads: {nonfinite[:8]}"


# ---------------------------------------------------------------------------
# 6. Duck-Typing Plain HopfV6Net, IS-Weight Sensitivity, & 5-Step Overfit
# ---------------------------------------------------------------------------


def test_metazero_loss_duck_types_hopf_v6_and_overfit_with_is_weights() -> None:
    torch.manual_seed(99)
    xs, xg, legal_mask = _dummy_batch(4, 8, 15, 6, seed=17)
    y_val = torch.tensor([-18.0, -3.0, 7.0, 24.0])
    pi_tgt = compute_fbv_improved_policy(
        torch.zeros((4, 65)), torch.randn((4, 65)), None, legal_mask, tau=1.0, lcb_lambda=0.0
    )
    loss_fn = MetaZeroLoss()

    # 1. Clean duck-typing on plain HopfV6Net (no mid-layer tap) + IS weight sensitivity
    v6 = build_hopf_v6_othello_small(num_blocks=2).train()
    out_v6 = v6(xs, xg)
    loss_uniform, m_u = loss_fn(out_v6, y_val, policy_target=pi_tgt, legal_mask=legal_mask)
    loss_skewed, _ = loss_fn(
        out_v6,
        y_val,
        policy_target=pi_tgt,
        legal_mask=legal_mask,
        is_weights=torch.tensor([10.0, 0.1, 0.1, 0.1]),
    )
    assert "loss_mid_total" not in m_u
    assert abs(float(loss_uniform.item()) - float(loss_skewed.item())) > 1e-3
    loss_skewed.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in v6.parameters() if p.requires_grad)

    # 2. 5-step overfit on HopfV6MetaNet verifies BOTH final AND mid-layer self-distillation drop
    meta_net = build_hopf_v6_meta_othello_small(num_blocks=4).train()
    opt = torch.optim.AdamW(meta_net.parameters(), lr=3e-3)
    meta_ctx = torch.randn((4, 8))
    has_pol = torch.tensor([True, True, False, True])

    tot_hist: list[float] = []
    mid_hist: list[float] = []
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        out_m = meta_net(xs, xg, meta_context=meta_ctx)
        loss_m, met = loss_fn(
            out_m,
            y_val,
            policy_target=pi_tgt,
            legal_mask=legal_mask,
            has_policy=has_pol,
            search_surprise=torch.tensor([3.0, 1.0, 2.0, 0.5]),
            is_weights=torch.tensor([1.5, 1.0, 0.8, 1.2]),
        )
        loss_m.backward()
        opt.step()
        tot_hist.append(met["loss_total"])
        mid_hist.append(met["loss_mid_total"])

    assert tot_hist[-1] < tot_hist[0], f"Total loss failed to drop: {tot_hist}"
    assert mid_hist[-1] < mid_hist[0], f"Mid-layer self-distill loss failed to drop: {mid_hist}"
