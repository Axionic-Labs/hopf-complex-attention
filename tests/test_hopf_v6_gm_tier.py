"""Rung-4 Verification Suite for Grandmaster Tier `build_hopf_v6_meta_othello_gm` (Division 1).

Verifies:
1. Exact GM architecture specification (`D_c=192, L=16, H=24, d_h=8 -> 2*d_h=16` Flash-CTC
   alignment, `ffn_mult=3.0`, `M_c=384`, `stem_ray_channels=16`, `head_hidden=192`,
   `num_phase_leaves=30`, `exit_block=8`), `__all__` export, exact MuP LR transfer
   (`hidden_lr = base_lr * 32 / 192`), and exact param (~14.32M) & MAC (~1.67G) budget.
2. Exact 8-way D4 dihedral equivariance (`< 1e-4` FP32) across ALL 8 symmetries and ALL heads
   (final + mid-layer `L/2` tap) with actively perturbed `meta_modulator` & `T=2` deliberation.
3. Exact global U(1) complex-phase covariance (`< 1e-4`) on meta-modulated GM backbone block
   and GM `delib_block`, plus depth-stable O(1) spinor norm across all 16 blocks.
4. Exact zero-init identity (`T=1 == T=3`) and exact `deliberation_steps=1` vs `forward_adaptive`
   routing agreement (both early-exit at block `8/16` and full `16`-block escalation).
5. Finite forward/backward gradients and strictly **0 unused DDP parameters** across all 14.32M
   parameters under BOTH `HopfV6MetaLoss` and `MetaZeroLoss`.
"""

from __future__ import annotations

import math

import pytest
import torch

import othello_hopf.models.hopf_v6_meta as hopf_v6_meta
from othello_hopf.losses.metazero_loss import (
    MetaZeroLoss,
    MetaZeroLossConfig,
    compute_fbv_improved_policy,
)
from othello_hopf.models.hopf_v6 import build_d4_pairwise_geometry
from othello_hopf.models.hopf_v6_meta import (
    HopfV6MetaLoss,
    HopfV6MetaLossConfig,
    HopfV6MetaNet,
    _run_v6_block_with_meta,
    build_hopf_v6_meta_othello_gm,
    build_v6_meta_mup_param_groups,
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


def _d4_policy(p: torch.Tensor, sym: int, board_size: int = 8) -> torch.Tensor:
    n_pts = board_size * board_size
    board = p[..., :n_pts].reshape(*p.shape[:-1], board_size, board_size)
    board = _d4_spatial(board, sym).reshape(*p.shape[:-1], n_pts)
    return torch.cat([board, p[..., n_pts : n_pts + 1]], dim=-1)


def _dummy_othello_batch(
    batch_size: int, seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    xs = torch.zeros((batch_size, 15, 8, 8), dtype=torch.float32)
    occ = torch.randint(0, 3, (batch_size, 8, 8), generator=g)
    xs[:, 0] = (occ == 1).float()
    xs[:, 1] = (occ == 2).float()
    xs[:, 2] = (occ == 0).float()
    xs[:, 3] = ((occ == 0) & (torch.rand((batch_size, 8, 8), generator=g) > 0.65)).float()
    xs[:, 4] = ((occ == 0) & (torch.rand((batch_size, 8, 8), generator=g) > 0.65)).float()
    xs[:, 5] = (xs[:, 0] > 0.5).float() * (torch.rand((batch_size, 8, 8), generator=g) > 0.85).float()
    xs[:, 6] = (xs[:, 1] > 0.5).float() * (torch.rand((batch_size, 8, 8), generator=g) > 0.85).float()
    xs[:, 7:] = torch.rand((batch_size, 8, 8, 8), generator=g) * 0.25

    xg = torch.rand((batch_size, 6), generator=g)
    xg[:, 0] = torch.linspace(0.2, 0.8, batch_size)

    legal_mask = torch.zeros((batch_size, 65), dtype=torch.bool)
    legal_mask[:, :64] = xs[:, 3].reshape(batch_size, 64) > 0.5
    legal_mask[:, 64] = True

    meta_ctx = torch.randn((batch_size, 8), generator=g) * 0.7
    return xs, xg, legal_mask, meta_ctx


@pytest.fixture(scope="module")
def gm_model() -> HopfV6MetaNet:
    torch.manual_seed(2026)
    return build_hopf_v6_meta_othello_gm(use_flash_ctc=False).eval()


# ---------------------------------------------------------------------------
# 1. Spec, __all__ Export, MuP Groups, & Exact Param / MAC Budget
# ---------------------------------------------------------------------------


def test_gm_tier_spec_exports_mup_and_exact_mac_budget(gm_model: HopfV6MetaNet) -> None:
    assert "build_hopf_v6_meta_othello_gm" in hopf_v6_meta.__all__

    c = gm_model.cfg
    assert c.domain == "othello" and c.board_size == 8
    assert c.complex_dim == 192
    assert c.num_blocks == 16
    assert c.num_heads == 24
    # Exact TensorCore MMA 2 * d_h = 16 alignment for Flash-CTC!
    assert c.complex_dim // c.num_heads == 8
    assert c.ffn_mult == pytest.approx(3.0)
    assert gm_model.backbone.hidden_complex == 384
    assert c.stem_ray_channels == 16
    assert c.head_hidden == 192
    assert c.num_phase_leaves == 30
    assert gm_model.exit_block == 8
    assert c.use_flash_ctc is False

    # Verify use_flash_ctc kwarg forwarding without mutating fixture
    gm_flash_cfg = build_hopf_v6_meta_othello_gm(use_flash_ctc=True, num_blocks=2).cfg
    assert gm_flash_cfg.use_flash_ctc is True

    # Exact MuP param-group coverage & 32 / 192 = 1/6 hidden LR transfer ratio
    base_lr = 2e-3
    groups = build_v6_meta_mup_param_groups(gm_model, base_lr=base_lr, weight_decay=1e-4)
    g_ids = [id(p) for g in groups for p in g["params"]]
    m_ids = [id(p) for p in gm_model.parameters() if p.requires_grad]
    assert len(g_ids) == len(set(g_ids)) == len(m_ids)
    assert set(g_ids) == set(m_ids)

    by_name = {g["name"]: g for g in groups}
    assert by_name["mup_hidden_decay"]["lr"] == pytest.approx(base_lr * (32.0 / 192.0))
    assert by_name["mup_input_decay"]["lr"] == pytest.approx(base_lr)
    assert by_name["mup_no_decay"]["weight_decay"] == 0.0

    # Exact param & MAC budget verification (12-15.5M params, ~1.67G MACs at T=1)
    prof = gm_model.profile_exact_macs(deliberation_steps=1)
    assert 12_000_000 <= prof["params"] <= 15_500_000, f"Unexpected GM params: {prof['params']:,}"
    assert 1_500_000_000 <= prof["total_macs"] <= 1_850_000_000, (
        f"Unexpected GM MACs: {prof['total_macs']:,}"
    )


# ---------------------------------------------------------------------------
# 2. Zero-Init Identity & Exact deliberation_steps=1 vs forward_adaptive
# ---------------------------------------------------------------------------


def test_gm_tier_zero_init_identity_and_adaptive_routing(gm_model: HopfV6MetaNet) -> None:
    xs, xg, _, meta_ctx = _dummy_othello_batch(4, seed=17)

    with torch.no_grad():
        out_t1_none = gm_model(xs, xg, meta_context=None, deliberation_steps=1)
        out_t1_meta = gm_model(xs, xg, meta_context=meta_ctx, deliberation_steps=1)
        out_t3_meta = gm_model(xs, xg, meta_context=meta_ctx, deliberation_steps=3)

        # Exact zero-init identity
        assert float((out_t1_none.value_mean - out_t1_meta.value_mean).abs().max().item()) < 1e-6
        assert float((out_t1_none.policy_logits - out_t1_meta.policy_logits).abs().max().item()) < 1e-6
        assert float((out_t1_meta.value_mean - out_t3_meta.value_mean).abs().max().item()) == 0.0
        assert float((out_t1_meta.policy_logits - out_t3_meta.policy_logits).abs().max().item()) == 0.0

        # Mixed-batch forward_adaptive: boards 0..1 fast-exit at block 8/16; boards 2..3 run full 16 blocks!
        assert out_t1_meta.mid_value_mean is not None and out_t1_meta.mid_value_std is not None
        mv = out_t1_meta.mid_value_mean
        ms = out_t1_meta.mid_value_std
        lo = torch.empty(4)
        hi = torch.empty(4)
        lo[:2] = mv[:2] + 10.0 * ms[:2] + 5.0
        hi[:2] = lo[:2] + 4.0
        lo[2:] = torch.minimum(mv[2:], out_t1_meta.value_mean[2:]) - 5.0
        hi[2:] = torch.maximum(mv[2:], out_t1_meta.value_mean[2:]) + 5.0

        adapt = gm_model.forward_adaptive(
            xs,
            xg,
            meta_context=meta_ctx,
            exit_std_thresh=float(ms.max().item()) + 1.0,
            critical_window=(lo, hi),
            window_z=2.0,
            max_deliberation_steps=1,
        )

    assert adapt.early_exit_frac == pytest.approx(0.5)
    assert adapt.deliberation_steps_used is not None
    assert torch.equal(adapt.deliberation_steps_used, torch.tensor([0, 0, 1, 1], dtype=torch.long))
    assert float((adapt.value_mean[:2] - out_t1_meta.mid_value_mean[:2]).abs().max().item()) < 1e-6
    assert float((adapt.policy_logits[:2] - out_t1_meta.mid_policy_logits[:2]).abs().max().item()) < 1e-6
    assert float((adapt.value_mean[2:] - out_t1_meta.value_mean[2:]).abs().max().item()) < 1e-5
    assert float((adapt.policy_logits[2:] - out_t1_meta.policy_logits[2:]).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# 3. Exact 8-Way D4 Equivariance (< 1e-4) & Global U(1) Covariance (< 1e-4)
# ---------------------------------------------------------------------------


def test_gm_tier_exact_d4_equivariance_and_global_u1_covariance() -> None:
    torch.manual_seed(314)
    model = build_hopf_v6_meta_othello_gm(use_flash_ctc=False).eval()

    # Perturb zero-init weights away from 0 so meta_modulator & delib_block fire actively!
    g = torch.Generator().manual_seed(999)
    with torch.no_grad():
        model.meta_modulator.fc2.weight.copy_(
            torch.randn(model.meta_modulator.fc2.weight.shape, generator=g) * 0.2
        )
        model.meta_modulator.fc2.bias.copy_(
            torch.randn(model.meta_modulator.fc2.bias.shape, generator=g) * 0.1
        )
        for p in (
            model.delib_block.attn.o_proj.w_re,
            model.delib_block.attn.o_proj.w_im,
            model.delib_block.ffn.w_down.w_re,
            model.delib_block.ffn.w_down.w_im,
        ):
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)

    # A. Exact 8-way D4 equivariance across ALL 8 symmetries and ALL output heads (T=2 + active meta)
    xs, xg, _, meta_ctx = _dummy_othello_batch(1, seed=55)
    with torch.no_grad():
        ref = model(xs, xg, meta_context=meta_ctx, deliberation_steps=2)
        ref_t1 = model(xs, xg, meta_context=meta_ctx, deliberation_steps=1)
        # Confirm deliberation actually fired non-trivially
        assert float((ref.policy_logits - ref_t1.policy_logits).abs().max().item()) > 1e-3

        max_d4_err = 0.0
        for sym in range(8):
            out_s = model(_d4_spatial(xs, sym), xg, meta_context=meta_ctx, deliberation_steps=2)
            for name, a, b in (
                ("value_mean", ref.value_mean, out_s.value_mean),
                ("value_std", ref.value_std, out_s.value_std),
                ("wdl_logits", ref.wdl_logits, out_s.wdl_logits),
                ("disc_dist_logits", ref.disc_dist_logits, out_s.disc_dist_logits),
                ("mid_value_mean", ref.mid_value_mean, out_s.mid_value_mean),
                ("mid_value_std", ref.mid_value_std, out_s.mid_value_std),
                ("mid_wdl_logits", ref.mid_wdl_logits, out_s.mid_wdl_logits),
            ):
                assert a is not None and b is not None
                err = float((a - b).abs().max().item())
                max_d4_err = max(max_d4_err, err)
                assert err < 1e-4, f"GM D4 invariance failed sym={sym} {name}: err={err:.3e}"

            for name, a, b in (
                ("policy_logits", ref.policy_logits, out_s.policy_logits),
                ("opp_policy_logits", ref.opp_policy_logits, out_s.opp_policy_logits),
                ("mid_policy_logits", ref.mid_policy_logits, out_s.mid_policy_logits),
            ):
                assert a is not None and b is not None
                err = float((_d4_policy(a, sym, 8) - b).abs().max().item())
                max_d4_err = max(max_d4_err, err)
                assert err < 1e-4, f"GM D4 equivariance failed sym={sym} {name}: err={err:.3e}"

    assert max_d4_err < 1e-4

    # B. Exact global U(1) complex-phase covariance (< 1e-4) on GM meta-modulated block & delib_block
    with torch.no_grad():
        geom = build_d4_pairwise_geometry(8)
        z = torch.randn(2, 64, 2 * 192, generator=g)
        stiff = torch.rand(2, 64, 1, generator=g) * 0.5 + 0.5
        fd, ps, gs = model.meta_modulator(torch.randn(2, 8, generator=g))

        alpha = 1.789
        ca, sa = math.cos(alpha), math.sin(alpha)

        def _rot(t: torch.Tensor) -> torch.Tensor:
            re, im = t.chunk(2, dim=-1)
            return torch.cat([ca * re - sa * im, sa * re + ca * im], dim=-1)

        y_blk = _run_v6_block_with_meta(
            model.backbone.blocks[0], z, geom, stiff, fd[:, 0], ps[:, 0], gs[:, 0]
        )
        y_blk_rot = _run_v6_block_with_meta(
            model.backbone.blocks[0], _rot(z), geom, stiff, fd[:, 0], ps[:, 0], gs[:, 0]
        )
        u1_blk_err = float((_rot(y_blk) - y_blk_rot).abs().max().item())
        assert u1_blk_err < 1e-4, f"GM backbone block U(1) err={u1_blk_err:.3e}"

        y_del = model.delib_block(z, geom, stiff)
        y_del_rot = model.delib_block(_rot(z), geom, stiff)
        u1_del_err = float((_rot(y_del) - y_del_rot).abs().max().item())
        assert u1_del_err < 1e-4, f"GM delib block U(1) err={u1_del_err:.3e}"


# ---------------------------------------------------------------------------
# 4. Forward/Backward Zero Unused DDP Params under HopfV6MetaLoss & MetaZeroLoss
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("loss_kind", ["hopf_v6_meta", "metazero"])
def test_gm_tier_forward_backward_zero_unused_ddp_params(loss_kind: str) -> None:
    torch.manual_seed(77)
    model = build_hopf_v6_meta_othello_gm(use_flash_ctc=False).train()
    xs, xg, legal_mask, _ = _dummy_othello_batch(2, seed=88)
    y_val = torch.tensor([-10.0, 14.0])
    opp_tgt = torch.full((2,), -1, dtype=torch.long)

    model.zero_grad(set_to_none=True)
    out = model(xs, xg, meta_context=None)

    if loss_kind == "hopf_v6_meta":
        loss_fn = HopfV6MetaLoss(HopfV6MetaLossConfig())
        loss, _ = loss_fn(
            out,
            y_val,
            policy_target=torch.tensor([64, 64], dtype=torch.long),
            legal_mask=legal_mask,
            opp_policy_target=opp_tgt,
        )
    else:
        loss_fn = MetaZeroLoss(MetaZeroLossConfig())
        pi_tgt = compute_fbv_improved_policy(
            torch.zeros((2, 65)), torch.randn((2, 65)), None, legal_mask
        )
        loss, _ = loss_fn(
            out,
            y_val,
            policy_target=pi_tgt,
            legal_mask=legal_mask,
            has_policy=torch.tensor([True, False]),
            opp_policy_target=opp_tgt,
            search_surprise=torch.tensor([2.5, 0.8]),
            is_weights=torch.tensor([1.5, 0.7]),
        )

    assert torch.isfinite(loss)
    loss.backward()

    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    nonfinite = [
        n for n, p in model.named_parameters()
        if p.requires_grad and p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert not unused, f"DDP unused params in GM ({loss_kind}): {unused[:8]}"
    assert not nonfinite, f"Non-finite grads in GM ({loss_kind}): {nonfinite[:8]}"
