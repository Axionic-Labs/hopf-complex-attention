"""Unit tests for the non-Copenhagen Brain Lagrangian & Complex (omega, gamma) Spinor Loop."""

from __future__ import annotations

import math

import pytest
import torch

from othello_hopf.game.features import SPATIAL_CHANNELS, apply_d4_spatial
from othello_hopf.physics import (
    ComplexOmegaGammaSpinorLoop,
    build_d4_relative_geometry,
    q_norm,
    q_unit,
    stuart_landau_step,
)


def _transform_psi_d4(psi: torch.Tensor, sym: int) -> torch.Tensor:
    x = psi.permute(0, 1, 4, 2, 3)
    x = apply_d4_spatial(x, sym)
    return x.permute(0, 1, 3, 4, 2).contiguous()


def test_stuart_landau_exact_limit_cycle_and_rmsnorm_broken_limit() -> None:
    torch.manual_seed(0)
    # 1. Supercritical Hopf bifurcation (gamma = -0.5, beta = 0.25) -> exact limit cycle r* = sqrt(2)
    pr = torch.randn(2, 4, 2, 4, 4) * 0.2
    pi = torch.randn(2, 4, 2, 4, 4) * 0.2
    gamma = torch.full((2, 4, 1, 4, 4), -0.5)
    omega = torch.full((2, 4, 1, 4, 4), 0.7)
    beta = torch.full((2, 4, 1, 4, 4), 0.25)

    for _ in range(40):
        pr, pi = stuart_landau_step(pr, pi, gamma, omega, beta, dt=0.5)

    r_final = torch.sqrt((pr * pr + pi * pi).sum(dim=2))
    torch.testing.assert_close(r_final, torch.full_like(r_final, math.sqrt(2.0)), atol=1e-4, rtol=0.0)

    # 2. Singular RMSNorm broken limit: beta = -gamma = 20, omega = 0, dt = 1 -> exact unit norm
    pr2 = torch.randn(2, 4, 2, 4, 4) * 3.0 + 0.5
    pi2 = torch.randn(2, 4, 2, 4, 4) * 3.0 - 0.5
    gamma_s = torch.full((2, 4, 1, 4, 4), -20.0)
    omega_s = torch.zeros((2, 4, 1, 4, 4))
    beta_s = torch.full((2, 4, 1, 4, 4), 20.0)
    nr, ni = stuart_landau_step(pr2, pi2, gamma_s, omega_s, beta_s, dt=1.0)
    r_rms = torch.sqrt((nr * nr + ni * ni).sum(dim=2))
    torch.testing.assert_close(r_rms, torch.ones_like(r_rms), atol=1e-5, rtol=0.0)


@pytest.mark.parametrize("board_size", [8, 9])
def test_complex_omega_gamma_spinor_loop_d4_equivariance_and_zero_init(board_size: int) -> None:
    torch.manual_seed(11)
    C = 4
    mod = ComplexOmegaGammaSpinorLoop(
        spinor_channels=C,
        board_channels=SPATIAL_CHANNELS,
        num_heads=2,
        num_loops=3,
        board_size=board_size,
    )
    mod.eval()

    psi = q_unit(torch.randn(2, C, board_size, board_size, 4))
    x_board = torch.randn(2, SPATIAL_CHANNELS, board_size, board_size)
    stiffness = torch.rand(2, 1, board_size, board_size, 1) * 0.5 + 0.5

    # 1. Exact zero-init Keldysh identity
    with torch.no_grad():
        psi0 = mod(psi, x_board, stiffness)
        torch.testing.assert_close(psi0, psi, atol=1e-6, rtol=0.0)

    # 2. Perturb zero-init readout weights so every complex (omega, gamma) op is active
    gen = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for p in mod.parameters():
            if p.abs().max().item() == 0.0:
                p.copy_(torch.randn(p.shape, generator=gen) * 0.25)

    with torch.no_grad():
        base_psi, base_info = mod(psi, x_board, stiffness, return_diagnostics=True)
        # Unit-rotor SU(2)^C preservation
        torch.testing.assert_close(
            q_norm(base_psi, eps=0.0), torch.ones_like(q_norm(base_psi, eps=0.0)), atol=1e-5, rtol=0.0
        )
        # Genuine destructive CTC phase interference exists (real part of coherence takes negative values)
        assert float(base_info["coherence_neg_real_fraction"].item()) > 0.1

        # Exact D4 equivariance across all 8 symmetries!
        for sym in range(8):
            psi_g = _transform_psi_d4(psi, sym)
            xb_g = apply_d4_spatial(x_board, sym)
            st_g = apply_d4_spatial(stiffness.squeeze(-1), sym).unsqueeze(-1)
            out_g = mod(psi_g, xb_g, st_g)
            expected = _transform_psi_d4(base_psi, sym)
            assert (out_g - expected).abs().max().item() < 1e-4, f"Broke D4 at S={board_size}, sym={sym}"


def test_d4_relative_geometry_and_analytical_macs() -> None:
    geom = build_d4_relative_geometry(8)
    assert geom.shape == (6, 64, 64)
    mod = ComplexOmegaGammaSpinorLoop(
        spinor_channels=8,
        board_channels=SPATIAL_CHANNELS,
        num_heads=4,
        num_loops=4,
    )
    macs = mod.analytical_macs(board_size=8)
    assert macs["total_macs"] > 0
    assert macs["params"] == sum(p.numel() for p in mod.parameters())


def test_hopf_v4_spinor_loop_and_d4_resnet_control_equivariance_and_macs() -> None:
    """Verify full HopfOthelloNet(use_spinor_loop=True) AND D4EquivResNet control satisfy
    exact D4 equivariance (< 1e-4), zero-init Keldysh identity, and exact MAC accounting.
    """
    from othello_hopf.bench import profile_model
    from othello_hopf.game import bitboard as bb
    from othello_hopf.game.features import apply_d4_policy, extract_features_batch
    from othello_hopf.models import HopfConfig, HopfOthelloNet, match_resnet_to_hopf_budget

    torch.manual_seed(77)
    cfg_v4 = HopfConfig(
        spinor_channels=6,
        num_stages=2,
        stage_hidden=32,
        phase_head_hidden=32,
        use_spinor_loop=True,
        spinor_loops=3,
        spinor_heads=3,
    )
    v4 = HopfOthelloNet(cfg_v4).eval()

    Ps = [bb.INITIAL_P, bb.INITIAL_P | (1 << 19)]
    Os = [bb.INITIAL_O, bb.INITIAL_O]
    x_sp_np, x_gl_np = extract_features_batch(Ps, Os)
    x_sp = torch.from_numpy(x_sp_np)
    x_gl = torch.from_numpy(x_gl_np)

    # 1. Exact zero-init Keldysh stage identity (lift + 2 stages + 1 spinor loop + 1 Z2 = 5 stages)
    with torch.no_grad():
        out_init = v4(x_sp, x_gl)
        assert len(out_init.stage_disc_diffs) == 5
        for k in range(1, 5):
            assert (out_init.stage_disc_diffs[k] - out_init.stage_disc_diffs[0]).abs().max().item() < 1e-5

    # 2. Perturb zero-init weights so ALL operators + SpinorLoop are active, check exact D4 equivariance
    gen = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for p in v4.parameters():
            if p.abs().max().item() == 0.0:
                p.copy_(torch.randn(p.shape, generator=gen) * 0.2)

    with torch.no_grad():
        base = v4(x_sp, x_gl)
        for sym in range(8):
            Ps_g = [bb.transform_bitboard(p, sym) for p in Ps]
            Os_g = [bb.transform_bitboard(o, sym) for o in Os]
            sp_g, gl_g = extract_features_batch(Ps_g, Os_g)
            out_g = v4(torch.from_numpy(sp_g), torch.from_numpy(gl_g))
            assert (out_g.disc_diff - base.disc_diff).abs().max().item() < 1e-4
            assert (out_g.policy_logits - apply_d4_policy(base.policy_logits, sym)).abs().max().item() < 1e-4

    # 3. Verify D4EquivResNet control exact D4 equivariance and MAC parity >= HopfV4
    d4_cfg, d4_res = match_resnet_to_hopf_budget(v4, prefer_ge=True, d4_equivariant=True)
    d4_res.eval()
    assert d4_cfg.d4_equivariant is True
    assert profile_model(d4_res).total_macs >= profile_model(v4).total_macs
    assert profile_model(d4_res).physics_op_macs == 0

    with torch.no_grad():
        base_r = d4_res(x_sp, x_gl)
        for sym in range(8):
            Ps_g = [bb.transform_bitboard(p, sym) for p in Ps]
            Os_g = [bb.transform_bitboard(o, sym) for o in Os]
            sp_g, gl_g = extract_features_batch(Ps_g, Os_g)
            out_r = d4_res(torch.from_numpy(sp_g), torch.from_numpy(gl_g))
            assert (out_r.disc_diff - base_r.disc_diff).abs().max().item() < 1e-4
            assert (out_r.policy_logits - apply_d4_policy(base_r.policy_logits, sym)).abs().max().item() < 1e-4
