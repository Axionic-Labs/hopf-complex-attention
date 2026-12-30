"""Verification suite for Pillar 1 Control C (`VanillaRoPETransformer`):
- Drop-in `HopfOutput` contract & shape parity in train/eval modes + input ablation masking.
- Exact 2D axial RoPE norm preservation & relative 2D shift invariance.
- Exact `analytical_attention_macs()` formula & linear/conv hook MAC accounting.
- Finite non-None gradients on all parameters through `KeldyshFreeEnergyLoss` + 5-step overfit sanity.
- `match_transformer_to_hopf_budget` iso-FLOP MAC parity against BOTH `HopfOthelloNet v3` and `HopfV4-SpinorLoop`.
- Drop-in `NeuralOthelloPlayer` (0/1/2-ply) + paired XOT mini-match compatibility.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from othello_hopf.bench import profile_model
from othello_hopf.game import bitboard as bb
from othello_hopf.game.features import GLOBAL_FEATURES, SPATIAL_CHANNELS, extract_features_batch
from othello_hopf.game.xot import generate_balanced_xot_openings
from othello_hopf.losses import FreeEnergyConfig, KeldyshFreeEnergyLoss
from othello_hopf.models.hopf_net import HopfConfig, HopfOthelloNet, HopfOutput
from othello_hopf.models.transformer_baseline import (
    TransformerConfig,
    VanillaRoPETransformer,
    apply_axial_2d_rope,
    build_axial_2d_rope_cache,
    match_transformer_to_hopf_budget,
)
from othello_hopf.search import CppPVSPlayer, NeuralOthelloPlayer, play_paired_xot_match


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _measure_conv_linear_macs(model: nn.Module) -> int:
    """Measure exact nn.Conv2d + nn.Linear MACs via forward hooks (batch=1)."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    x_sp = torch.zeros((1, SPATIAL_CHANNELS, 8, 8), device=device, dtype=dtype)
    x_gl = torch.zeros((1, GLOBAL_FEATURES), device=device, dtype=dtype)

    mod_macs = 0
    handles = []

    def hook(m: nn.Module, inp, out):
        nonlocal mod_macs
        if isinstance(m, nn.Conv2d) and isinstance(out, torch.Tensor):
            _, c_out, h_out, w_out = out.shape
            k_h, k_w = m.kernel_size
            c_in_grp = m.in_channels // m.groups
            mod_macs += int(h_out * w_out * c_out * c_in_grp * k_h * k_w)
        elif isinstance(m, nn.Linear) and isinstance(out, torch.Tensor):
            n_pos = out.numel() // m.out_features
            mod_macs += int(n_pos * m.in_features * m.out_features)

    for m in model.modules():
        handles.append(m.register_forward_hook(hook))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(x_sp, x_gl)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()
    return mod_macs


def _build_diverse_grad_batch() -> dict[str, torch.Tensor]:
    """Construct deterministic batch with corner-stable discs, midgame boards, and a forced pass."""
    boards: list[tuple[int, int]] = [
        (bb.INITIAL_P, bb.INITIAL_O),
        (
            (1 << bb.str_to_sq("a1"))
            | (1 << bb.str_to_sq("b1"))
            | (1 << bb.str_to_sq("d4"))
            | (1 << bb.str_to_sq("e5")),
            (1 << bb.str_to_sq("h8"))
            | (1 << bb.str_to_sq("g8"))
            | (1 << bb.str_to_sq("e4"))
            | (1 << bb.str_to_sq("d5")),
        ),
        # Genuine Othello forced-pass position
        (1 << bb.str_to_sq("b2"), 1 << bb.str_to_sq("a1")),
    ]
    P, O = bb.INITIAL_P, bb.INITIAL_O
    for step in range(18):
        ml = bb.legal_moves_list(P, O)
        if not ml:
            P, O = O, P
            continue
        sq = ml[step % len(ml)]
        P, O = bb.apply_move(P, O, sq)
        if step >= 12:
            boards.append((P, O))

    Ps = [p for p, _ in boards]
    Os = [o for _, o in boards]
    x_sp_np, x_gl_np = extract_features_batch(Ps, Os)

    n = len(boards)
    legal_mask = torch.zeros((n, 65), dtype=torch.bool)
    policy_target = torch.full((n,), -100, dtype=torch.long)
    disc_target = torch.linspace(-18.0, 18.0, steps=n, dtype=torch.float32)

    for i, (p_bb, o_bb) in enumerate(boards):
        ml = bb.legal_moves_list(p_bb, o_bb)
        if ml:
            for sq in ml:
                legal_mask[i, sq] = True
            policy_target[i] = ml[0]
        else:
            legal_mask[i, 64] = True
            policy_target[i] = 64

    return {
        "spatial": torch.from_numpy(x_sp_np),
        "global": torch.from_numpy(x_gl_np),
        "disc_target": disc_target,
        "policy_target": policy_target,
        "legal_mask": legal_mask,
    }


# ---------------------------------------------------------------------------
# 1. Forward Shapes, HopfOutput Contract & Input Masking
# ---------------------------------------------------------------------------

def test_transformer_forward_shapes_and_hopf_output_contract() -> None:
    torch.manual_seed(42)
    cfg = TransformerConfig(embed_dim=48, num_layers=3, num_heads=4, mlp_hidden=96, phase_head_hidden=48)
    # Round-trip config serialization check (checkpoint contract)
    assert TransformerConfig(**cfg.to_dict()) == cfg

    model = VanillaRoPETransformer(cfg)
    batch = _build_diverse_grad_batch()
    B = batch["spatial"].shape[0]

    # Eval mode: clamped to [-64, 64], accepts max_stage & soliton_skip_threshold drop-in kwargs
    model.eval()
    with torch.no_grad():
        out = model(batch["spatial"], batch["global"], max_stage=1, soliton_skip_threshold=0.5)

    assert isinstance(out, HopfOutput)
    assert out.disc_diff.shape == (B,)
    assert out.wdl_logits.shape == (B, 3)
    assert out.policy_logits.shape == (B, 65)
    assert out.gate_z2.shape == (B, 1)
    assert out.link_energy.shape == ()
    assert out.laminar_disc_diff.shape == (B,)
    assert out.soliton_disc_diff.shape == (B,)
    assert out.is_keldysh_ladder is False
    assert len(out.stage_disc_diffs) == 1
    assert len(out.stage_wdl_logits) == 1
    assert len(out.stage_policy_logits) == 1
    assert (out.gate_z2 == 0.0).all()
    assert out.link_energy.item() == 0.0
    torch.testing.assert_close(out.laminar_disc_diff, out.disc_diff)
    torch.testing.assert_close(out.soliton_disc_diff, out.disc_diff)
    assert out.disc_diff.min().item() >= -64.0 and out.disc_diff.max().item() <= 64.0

    # Input ablation toggles cleanly mask stability BC and Betti-0 channels
    cfg_masked = TransformerConfig(
        embed_dim=32, num_layers=2, num_heads=4, mlp_hidden=64,
        use_stability_bc=False, use_betti_parity=False,
    )
    m_masked = VanillaRoPETransformer(cfg_masked).eval()
    xs_pert = batch["spatial"].clone()
    xg_pert = batch["global"].clone()
    xs_pert[:, 5:7] = 99.0
    xs_pert[:, 9:11] = -99.0
    xg_pert[:, 4] = 99.0
    xg_pert[:, 1:3] = -99.0
    with torch.no_grad():
        out_a = m_masked(batch["spatial"], batch["global"])
        out_b = m_masked(xs_pert, xg_pert)
    torch.testing.assert_close(out_a.disc_diff, out_b.disc_diff, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(out_a.policy_logits, out_b.policy_logits, atol=1e-6, rtol=0.0)


# ---------------------------------------------------------------------------
# 2. Exact 2D Axial RoPE Properties
# ---------------------------------------------------------------------------

def test_axial_2d_rope_norm_preservation_and_relative_shift_invariance() -> None:
    torch.manual_seed(11)
    head_dim = 16
    cos, sin = build_axial_2d_rope_cache(head_dim=head_dim, board_size=8, rope_theta=100.0)
    assert cos.shape == (1, 1, 64, head_dim // 2)
    assert sin.shape == (1, 1, 64, head_dim // 2)

    q = torch.randn(2, 4, 64, head_dim)
    k = torch.randn(2, 4, 64, head_dim)
    q_rot = apply_axial_2d_rope(q, cos, sin)
    k_rot = apply_axial_2d_rope(k, cos, sin)

    # Exact Euclidean norm preservation
    torch.testing.assert_close(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5, rtol=0.0)
    torch.testing.assert_close(k_rot.norm(dim=-1), k.norm(dim=-1), atol=1e-5, rtol=0.0)

    # Exact 2D relative translation invariance:
    # <R(r1, c1) q0, R(r2, c2) k0> == <R(r1+dr, c1+dc) q0, R(r2+dr, c2+dc) k0>
    q0 = torch.randn(1, 1, 1, head_dim)
    k0 = torch.randn(1, 1, 1, head_dim)
    q_all = apply_axial_2d_rope(q0.expand(1, 1, 64, head_dim), cos, sin)
    k_all = apply_axial_2d_rope(k0.expand(1, 1, 64, head_dim), cos, sin)

    def _dot(r1: int, c1: int, r2: int, c2: int) -> torch.Tensor:
        return (q_all[0, 0, r1 * 8 + c1] * k_all[0, 0, r2 * 8 + c2]).sum()

    base_dot = _dot(1, 2, 4, 5)
    for dr, dc in ((0, 1), (2, -1), (3, 2), (-1, -2)):
        shifted_dot = _dot(1 + dr, 2 + dc, 4 + dr, 5 + dc)
        torch.testing.assert_close(shifted_dot, base_dot, atol=1e-5, rtol=0.0)


# ---------------------------------------------------------------------------
# 3. Exact Analytical Attention MAC Formula & Full MAC Accounting
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "embed_dim,num_layers,num_heads,mlp_hidden",
    [
        (32, 2, 4, 64),
        (48, 5, 4, 128),
        (64, 4, 4, 176),
        (96, 4, 6, 256),
    ],
)
def test_analytical_attention_and_linear_macs_exact(
    embed_dim: int, num_layers: int, num_heads: int, mlp_hidden: int
) -> None:
    cfg = TransformerConfig(
        embed_dim=embed_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        mlp_hidden=mlp_hidden,
        phase_head_hidden=max(48, embed_dim),
    )
    model = VanillaRoPETransformer(cfg)

    expected_attn_macs = 2 * num_layers * 64 * 64 * embed_dim
    assert model.analytical_attention_macs() == expected_attn_macs

    measured_linear_conv = _measure_conv_linear_macs(model)
    assert model.analytical_linear_conv_macs() == measured_linear_conv
    assert model.exact_total_macs() == measured_linear_conv + expected_attn_macs


# ---------------------------------------------------------------------------
# 4. Finite Gradients on ALL Parameters via KeldyshFreeEnergyLoss + 5-Step Overfit
# ---------------------------------------------------------------------------

def test_transformer_finite_gradients_and_overfit_through_keldysh_loss() -> None:
    torch.manual_seed(42)
    batch = _build_diverse_grad_batch()
    criterion = KeldyshFreeEnergyLoss(FreeEnergyConfig())

    cfg = TransformerConfig(embed_dim=32, num_layers=2, num_heads=4, mlp_hidden=64, phase_head_hidden=48)
    model = VanillaRoPETransformer(cfg)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

    # Step 1: every trainable parameter must get a non-None, strictly finite gradient
    optimizer.zero_grad(set_to_none=True)
    out = model(batch["spatial"], batch["global"])
    loss, metrics = criterion(out, batch["disc_target"], batch["policy_target"], batch["legal_mask"])
    assert torch.isfinite(loss)
    assert metrics["loss_total"] > 0.0
    loss.backward()

    def _is_masked_policy_shift_param(param_name: str) -> bool:
        return "policy_pass" in param_name or param_name.endswith("policy_sq.bias")

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"Parameter {name} received grad=None"
        assert torch.isfinite(param.grad).all(), f"Parameter {name} received non-finite gradient"
        if not _is_masked_policy_shift_param(name):
            assert param.grad.abs().max().item() > 0.0, f"Parameter {name} received zero gradient!"

    # Also verify policy_pass and policy_sq.bias are wired cleanly when unmasked
    optimizer.zero_grad(set_to_none=True)
    out_unmasked = model(batch["spatial"], batch["global"])
    loss_unmasked, _ = criterion(out_unmasked, batch["disc_target"], batch["policy_target"], legal_mask=None)
    loss_unmasked.backward()
    for name, param in model.named_parameters():
        if param.requires_grad and _is_masked_policy_shift_param(name):
            assert param.grad is not None and torch.isfinite(param.grad).all()
            assert param.grad.abs().max().item() > 0.0, f"{name} disconnected even without legal_mask"

    # 5-step overfit sanity check: loss decreases cleanly
    losses: list[float] = []
    for _ in range(6):
        optimizer.zero_grad(set_to_none=True)
        out = model(batch["spatial"], batch["global"])
        loss, _ = criterion(out, batch["disc_target"], batch["policy_target"], batch["legal_mask"])
        assert torch.isfinite(loss)
        losses.append(float(loss.item()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()

    assert losses[-1] < losses[0], f"5-step overfit failed to decrease loss: {losses}"


# ---------------------------------------------------------------------------
# 5. Iso-FLOP Budget Matching Against HopfOthelloNet v3 AND HopfV4-SpinorLoop
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "label,hopf_cfg",
    [
        ("HopfOthelloNet-v3", HopfConfig()),
        ("HopfV4-SpinorLoop", HopfConfig(use_spinor_loop=True)),
    ],
)
def test_match_transformer_to_hopf_budget_v3_and_v4(label: str, hopf_cfg: HopfConfig) -> None:
    hopf_model = HopfOthelloNet(hopf_cfg)
    hopf_prof = profile_model(hopf_model)

    tf_cfg, tf_model = match_transformer_to_hopf_budget(hopf_model, prefer_ge=True)
    linear_conv_macs = _measure_conv_linear_macs(tf_model)
    attn_macs = tf_model.analytical_attention_macs()
    tf_total_macs = linear_conv_macs + attn_macs

    assert tf_model.exact_total_macs() == tf_total_macs
    assert tf_total_macs >= hopf_prof.total_macs, (
        f"[{label}] Matched VanillaRoPETransformer ({tf_total_macs:,}) has fewer MACs "
        f"than {label} ({hopf_prof.total_macs:,})!"
    )
    # Tight iso-FLOP match: must not overshoot budget by more than 5%
    assert tf_total_macs <= int(hopf_prof.total_macs * 1.05), (
        f"[{label}] Matched VanillaRoPETransformer ({tf_total_macs:,}) overshot "
        f"{label} ({hopf_prof.total_macs:,}) by >5%!"
    )
    assert tf_cfg.num_phase_leaves == hopf_cfg.num_phase_leaves
    assert tf_cfg.use_stability_bc == hopf_cfg.use_stability_bc
    assert tf_cfg.use_betti_parity == hopf_cfg.use_betti_parity
    assert (tf_cfg.embed_dim // tf_cfg.num_heads) % 4 == 0

    # Also verify `profile_model` runs cleanly on VanillaRoPETransformer
    prof_tf = profile_model(tf_model)
    assert prof_tf.params == sum(p.numel() for p in tf_model.parameters())
    assert prof_tf.total_macs >= linear_conv_macs


def test_match_transformer_fixed_layers_and_prefer_ge_false() -> None:
    hopf_v3 = HopfOthelloNet(HopfConfig())
    target = profile_model(hopf_v3).total_macs

    cfg_l4, m_l4 = match_transformer_to_hopf_budget(hopf_v3, num_layers=4, prefer_ge=True)
    assert cfg_l4.num_layers == 4
    assert m_l4.exact_total_macs() >= target

    cfg_near, m_near = match_transformer_to_hopf_budget(hopf_v3, prefer_ge=False)
    assert abs(m_near.exact_total_macs() - target) <= int(0.05 * target)


# ---------------------------------------------------------------------------
# 6. NeuralOthelloPlayer & Paired XOT Mini-Match Compatibility
# ---------------------------------------------------------------------------

def test_transformer_neural_player_and_paired_xot_compatibility() -> None:
    torch.manual_seed(77)
    cfg = TransformerConfig(embed_dim=32, num_layers=2, num_heads=4, mlp_hidden=64, phase_head_hidden=48)
    model = VanillaRoPETransformer(cfg).eval()
    device = torch.device("cpu")

    p0 = NeuralOthelloPlayer(model, name="RoPE-0ply", depth=0, device=device, use_keldysh_mpc=True, use_amp=False)
    p1 = NeuralOthelloPlayer(model, name="RoPE-1ply", depth=1, device=device, use_keldysh_mpc=True, use_amp=False)
    p2 = NeuralOthelloPlayer(model, name="RoPE-2ply", depth=2, device=device, use_keldysh_mpc=True, use_amp=False)
    # Non-ladder Transformer must cleanly disable Keldysh-MPC early exit
    assert p1._supports_keldysh_mpc is False
    assert p2._supports_keldysh_mpc is False

    openings = generate_balanced_xot_openings(num_openings=2, ply=8, seed=42, eval_depth=0)
    test_boards = [(bb.INITIAL_P, bb.INITIAL_O)] + [(op.P, op.O) for op in openings]

    for P, O in test_boards:
        legal = set(bb.legal_moves_list(P, O))
        for player in (p0, p1, p2):
            mv = player.select_move(P, O)
            assert mv in legal, f"{player.name} returned illegal move {mv}"

    # Complete a fast 2-opening (4-game) paired XOT mini-match against CppPVSPlayer(depth=1)
    pvs_opp = CppPVSPlayer(depth=1)
    res = play_paired_xot_match(p1, pvs_opp, openings=openings)
    assert res.total_games == 4
    assert res.wins_a + res.draws + res.losses_a == 4
    assert math.isfinite(res.elo_diff_a)
    assert p1.stats.positions_searched > 0
