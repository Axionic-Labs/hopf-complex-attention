"""Rigorous verification suite for Othello bitboard core, exact stability, Betti-0 parity,
D4 equivariance, SU(2)/Hopf algebra, curved Wilson plaquettes, Keldysh zero-init, and MAC profiling.
"""

from __future__ import annotations

import ctypes
import math
import random

import numpy as np
import pytest
import torch

from othello_hopf.bench import profile_model
from othello_hopf.game import bitboard as bb
from othello_hopf.game.features import (
    GLOBAL_FEATURES,
    SPATIAL_CHANNELS,
    apply_d4_policy,
    apply_d4_spatial,
    extract_features_batch,
    extract_features_single,
)
from othello_hopf.models import (
    HopfConfig,
    HopfOthelloNet,
    match_resnet_to_hopf_budget,
)
from othello_hopf.physics.operators import PlaquetteTwist
from othello_hopf.physics.quaternion import (
    hopf_project,
    q_conj,
    q_exp,
    q_identity_like,
    q_mul,
    q_norm,
    q_unit,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sq(coord: str) -> int:
    return bb.str_to_sq(coord)


def _bit(coord: str) -> int:
    return 1 << _sq(coord)


def _mask(*coords: str) -> int:
    m = 0
    for c in coords:
        m |= _bit(c)
    return m


def _sample_random_positions(num_games: int = 12, seed: int = 2026) -> list[tuple[int, int]]:
    """Collect diverse boards from random full Othello playouts."""
    rng = random.Random(seed)
    positions: list[tuple[int, int]] = [(bb.INITIAL_P, bb.INITIAL_O)]
    for _ in range(num_games):
        P, O = bb.INITIAL_P, bb.INITIAL_O
        passed = False
        while True:
            moves = bb.legal_moves_list(P, O)
            if not moves:
                if passed:
                    break
                passed = True
                P, O = O, P
                positions.append((P, O))
                continue
            passed = False
            sq = rng.choice(moves)
            P, O = bb.apply_move(P, O, sq)
            positions.append((P, O))
    return positions


def _transform_psi_d4(psi: torch.Tensor, sym: int) -> torch.Tensor:
    """Apply exact D4 spatial symmetry to spinor field psi of shape [B, C, 8, 8, 4]."""
    # [B, C, 8, 8, 4] -> [B, C, 4, 8, 8] -> apply D4 -> [B, C, 8, 8, 4]
    x = psi.permute(0, 1, 4, 2, 3)
    x = apply_d4_spatial(x, sym)
    return x.permute(0, 1, 3, 4, 2).contiguous()


def _perturb_zero_init_layers(model: HopfOthelloNet, seed: int = 123) -> None:
    """Populate zero-initialized Keldysh/soliton/phase layers with non-zero random weights
    so D4 equivariance tests rigorously exercise every single physics operator and stage!
    """
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.abs().max().item() == 0.0:
                scale = 0.25 if param.ndim >= 2 else 0.1
                param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * scale)


# ---------------------------------------------------------------------------
# 1. C++20 vs Pure-Python Bit-for-Bit Parity
# ---------------------------------------------------------------------------

def test_cpp_vs_python_bitboard_and_feature_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    if not bb.has_cpp_core():
        pytest.skip("C++20 core library is not compiled in this environment")

    positions = _sample_random_positions(num_games=10, seed=77)
    # Add edge cases: empty board, full board, wipeout, single corner, B2 counterexample
    edge_cases = [
        (0, 0),
        (bb.MASK64, 0),
        (0, bb.MASK64),
        (_bit("a1"), _bit("h8")),
        (_mask("a1", "a2", "b1", "b2"), _mask("d4", "e5")),
        (_mask("a1", "b1", "c1", "d1", "e1", "f1", "g1", "h1"), _mask("a2", "b2", "c2")),
    ]
    all_positions = positions[:120] + edge_cases

    cpp_lib = bb._CPP_LIB
    assert cpp_lib is not None

    for P, O in all_positions:
        # Legal moves parity
        assert bb.legal_moves(P, O) == bb.legal_moves_py(P, O)
        assert bb.legal_moves(O, P) == bb.legal_moves_py(O, P)

        # Flips parity across legal moves and sample illegal/occupied squares
        for sq in range(0, 64, 3):
            assert bb.compute_flips(P, O, sq) == bb.compute_flips_py(P, O, sq)
        for sq in bb.legal_moves_list(P, O):
            fl_cpp = bb.compute_flips(P, O, sq)
            fl_py = bb.compute_flips_py(P, O, sq)
            assert fl_cpp == fl_py and fl_cpp != 0

        # Exact stability parity
        sp_cpp, so_cpp = bb.compute_stable_discs(P, O)
        sp_py, so_py = bb.compute_stable_discs_py(P, O)
        assert (sp_cpp, so_cpp) == (sp_py, so_py)

        # Terminal score parity
        assert int(cpp_lib.oth_terminal_score(P, O)) == bb.terminal_score(P, O)

        # D4 transform bitboard parity across all 8 symmetries
        for sym in range(8):
            t_cpp = int(cpp_lib.oth_transform_bb(P, sym))
            # Reference Python transform via D4_MAP
            tbl = bb.D4_MAP[sym]
            t_py = 0
            x = P
            while x:
                lsb = x & -x
                t_py |= 1 << tbl[lsb.bit_length() - 1]
                x ^= lsb
            assert t_cpp == t_py

    # Batched feature extraction C++ vs pure-Python parity
    Ps = np.array([p for p, _ in all_positions], dtype=np.uint64)
    Os = np.array([o for _, o in all_positions], dtype=np.uint64)
    sp_cpp_arr, gl_cpp_arr = extract_features_batch(Ps, Os)

    monkeypatch.setattr(bb, "_CPP_LIB", None)
    sp_py_arr, gl_py_arr = extract_features_batch(Ps, Os)

    assert sp_cpp_arr.shape == (len(all_positions), SPATIAL_CHANNELS, 8, 8)
    assert gl_cpp_arr.shape == (len(all_positions), GLOBAL_FEATURES)
    np.testing.assert_allclose(sp_cpp_arr, sp_py_arr, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(gl_cpp_arr, gl_py_arr, atol=1e-6, rtol=0.0)


# ---------------------------------------------------------------------------
# 2. Exact Stability Proofs (Corner Propagation + B2 Anti-Diagonal Counterexample)
# ---------------------------------------------------------------------------

def test_exact_stability_corner_propagation_and_full_lines() -> None:
    # Initial position has zero stable discs
    sp, so = bb.compute_stable_discs(bb.INITIAL_P, bb.INITIAL_O)
    assert sp == 0 and so == 0

    # Single corner is stable
    P = _bit("a1")
    O = _bit("d4")
    sp, so = bb.compute_stable_discs(P, O)
    assert sp == _bit("a1") and so == 0

    # Corner propagation along Rank 1 and File A
    P = _mask("a1", "b1", "c1", "a2", "a3")
    O = _mask("d4", "e5")
    sp, so = bb.compute_stable_discs(P, O)
    assert sp == P
    assert so == 0

    # Disconnected edge disc without corner anchor or full rank is NOT stable
    P = _mask("a1", "b1", "d1")  # c1 is empty -> d1 cannot anchor to b1
    O = 0
    sp, so = bb.compute_stable_discs(P, O)
    assert sp == _mask("a1", "b1")
    assert (sp & _bit("d1")) == 0

    # Full Rank 1 (mixed colors) makes every disc on Rank 1 stable
    P = _mask("a1", "c1", "e1", "g1")
    O = _mask("b1", "d1", "f1", "h1")
    sp, so = bb.compute_stable_discs(P, O)
    assert sp == P and so == O

    # Full board: every disc of both players is stable
    P = 0xAAAAAAAAAAAAAAAA
    O = bb.MASK64 ^ P
    sp, so = bb.compute_stable_discs(P, O)
    assert sp == P and so == O


def test_exact_stability_b2_antidiagonal_counterexample() -> None:
    """Critical red-team counterexample:
    Black occupies A1, A2, B1, B2 with C1 and A3 empty.
    Although B2 is anchored horizontally (A2), vertically (B1), and along the main diagonal (A1),
    its anti-diagonal (A3-B2-C1) is open on both ends so White can flip B2!
    Therefore B2 MUST NOT be marked stable.
    """
    P = _mask("a1", "a2", "b1", "b2")
    O = _mask("d4", "e5")
    sp, so = bb.compute_stable_discs(P, O)

    # A1, A2, B1 are provably stable; B2 MUST NOT be stable!
    assert (sp & _bit("a1")) != 0
    assert (sp & _bit("a2")) != 0
    assert (sp & _bit("b1")) != 0
    assert (sp & _bit("b2")) == 0, "B2 was falsely marked stable despite open A3-B2-C1 anti-diagonal!"
    assert so == 0

    # Even if only ONE side of the anti-diagonal (say C1) is occupied by opponent White,
    # A3 is still empty so White playing A3 would flip B2 -> B2 is STILL NOT stable!
    sp2, _ = bb.compute_stable_discs(P, O | _bit("c1"))
    assert (sp2 & _bit("b2")) == 0

    # Once BOTH C1 and A3 are occupied by White (anti-diagonal A3-B2-C1 is now full),
    # B2 becomes safe along all 4 axes -> B2 IS NOW STABLE!
    sp3, _ = bb.compute_stable_discs(P, O | _mask("c1", "a3"))
    assert (sp3 & _bit("b2")) != 0

    # Alternatively, if C1 is Black (anchored via A1-B1-C1), B2's NE neighbor is stable Black
    # -> B2 becomes safe along D2 and IS NOW STABLE!
    sp4, _ = bb.compute_stable_discs(P | _bit("c1"), O)
    assert (sp4 & _bit("b2")) != 0

    # Also verify pure-Python reference agrees identically on the counterexample
    assert bb.compute_stable_discs_py(P, O) == (sp, so)


# ---------------------------------------------------------------------------
# 3. Exact Betti-0 Empty-Component Parity
# ---------------------------------------------------------------------------

def test_exact_betti0_empty_component_parity() -> None:
    # Create exact isolated 4-connected empty components:
    # - size 1 (odd):  a1
    # - size 2 (even): h1, h2
    # - size 3 (odd):  a8, b8, a7 (L-shaped 4-connected hole)
    # - two diagonally adjacent empties d4 and e5 -> MUST be two separate size-1 (odd) components!
    hole1 = _bit("a1")
    hole2 = _mask("h1", "h2")
    hole3 = _mask("a8", "b8", "a7")
    diag_a = _bit("d4")
    diag_b = _bit("e5")
    empty = hole1 | hole2 | hole3 | diag_a | diag_b

    odd_mask, hole_inv, beta0_odd = bb.compute_empty_parity(empty)

    expected_odd = hole1 | hole3 | diag_a | diag_b
    assert odd_mask == expected_odd
    assert (odd_mask & hole2) == 0
    assert beta0_odd == 4  # hole1 (1), hole3 (3), d4 (1), e5 (1)

    assert math.isclose(float(hole_inv[_sq("a1")]), 1.0, rel_tol=1e-6)
    assert math.isclose(float(hole_inv[_sq("h1")]), 0.5, rel_tol=1e-6)
    assert math.isclose(float(hole_inv[_sq("h2")]), 0.5, rel_tol=1e-6)
    for coord in ("a8", "b8", "a7"):
        assert math.isclose(float(hole_inv[_sq(coord)]), 1.0 / 3.0, rel_tol=1e-6)
    assert math.isclose(float(hole_inv[_sq("d4")]), 1.0, rel_tol=1e-6)
    assert math.isclose(float(hole_inv[_sq("e5")]), 1.0, rel_tol=1e-6)
    # Occupied square must have 0.0
    assert hole_inv[_sq("c3")] == 0.0

    # Verify extracted feature channels 9, 10 and global features 0, 1, 2 match
    occ = bb.MASK64 ^ empty
    P = occ & 0x0F0F0F0F0F0F0F0F
    O = occ ^ P
    sp, gl = extract_features_single(P, O)
    assert sp[9].reshape(64)[_sq("a1")] == 1.0
    assert sp[9].reshape(64)[_sq("h1")] == 0.0
    assert sp[9].reshape(64)[_sq("a8")] == 1.0
    assert math.isclose(float(sp[10].reshape(64)[_sq("a8")]), 1.0 / 3.0, rel_tol=1e-6)
    assert math.isclose(float(gl[0]), 8.0 / 60.0, rel_tol=1e-6)  # 8 empties total
    assert gl[1] == 0.0  # global parity 8 % 2 == 0
    assert math.isclose(float(gl[2]), 4.0 / 8.0, rel_tol=1e-6)  # beta0_odd / 8.0


# ---------------------------------------------------------------------------
# 4. Official WOF Terminal Score
# ---------------------------------------------------------------------------

def test_official_wof_terminal_score() -> None:
    # Full board: 38 P vs 26 O -> +12
    P_full = (1 << 38) - 1
    O_full = bb.MASK64 ^ P_full
    assert bb.terminal_score(P_full, O_full) == 12
    assert bb.terminal_score(O_full, P_full) == -12

    # Full-board draw: 32 vs 32 -> 0
    P_draw = (1 << 32) - 1
    O_draw = bb.MASK64 ^ P_draw
    assert bb.terminal_score(P_draw, O_draw) == 0

    # Wipeout with empties: 20 P vs 0 O (44 empties go to winner!) -> +64
    P_wipe = (1 << 20) - 1
    assert bb.terminal_score(P_wipe, 0) == 64
    assert bb.terminal_score(0, P_wipe) == -64

    # Double-pass with 10 empties: 30 P vs 24 O -> 30 - 24 + 10 = +16
    P_dp = (1 << 30) - 1
    O_dp = ((1 << 24) - 1) << 30
    assert bb.popcount(P_dp | O_dp) == 54
    assert bb.terminal_score(P_dp, O_dp) == 16
    assert bb.terminal_score(O_dp, P_dp) == -16

    # Double-pass draw with 10 empties: 27 vs 27 -> 0 (empties split / neither wins)
    P_dp_draw = (1 << 27) - 1
    O_dp_draw = ((1 << 27) - 1) << 27
    assert bb.terminal_score(P_dp_draw, O_dp_draw) == 0


# ---------------------------------------------------------------------------
# 5. Exact D4 Bitboard vs Spatial/Policy Tensor Agreement (All 8 Symmetries)
# ---------------------------------------------------------------------------

def test_d4_bitboard_spatial_and_policy_agreement() -> None:
    # Verify D4 inverse table and distinctness of all 8 permutations
    perms = [tuple(bb.D4_MAP[s]) for s in range(8)]
    assert len(set(perms)) == 8
    for s in range(8):
        inv = bb.D4_INV[s]
        for sq in range(64):
            assert bb.transform_square(bb.transform_square(sq, s), inv) == sq

    positions = _sample_random_positions(num_games=4, seed=99)[10:18]
    for P, O in positions:
        sp_np, gl_np = extract_features_single(P, O)
        sp_t = torch.from_numpy(sp_np)

        for sym in range(8):
            P_g = bb.transform_bitboard(P, sym)
            O_g = bb.transform_bitboard(O, sym)
            sp_g_np, gl_g_np = extract_features_single(P_g, O_g)

            sp_transformed = apply_d4_spatial(sp_t, sym)
            torch.testing.assert_close(sp_transformed, torch.from_numpy(sp_g_np), atol=1e-6, rtol=0.0)
            np.testing.assert_allclose(gl_g_np, gl_np, atol=1e-6, rtol=0.0)

    # Verify apply_d4_policy agrees with transform_square on all 64 squares + pass (index 64)
    for sym in range(8):
        eye = torch.eye(65, dtype=torch.float32)  # [65, 65]
        transformed = apply_d4_policy(eye, sym)
        for sq in range(64):
            mapped_sq = bb.transform_square(sq, sym)
            assert transformed[sq, mapped_sq].item() == 1.0
            assert transformed[sq].sum().item() == 1.0
        # Pass logit index 64 must stay fixed at 64
        assert transformed[64, 64].item() == 1.0
        assert transformed[64].sum().item() == 1.0

        # Round-trip with inverse symmetry
        rand_logits = torch.randn(5, 65)
        round_trip = apply_d4_policy(apply_d4_policy(rand_logits, sym), bb.D4_INV[sym])
        torch.testing.assert_close(round_trip, rand_logits, atol=1e-6, rtol=0.0)


# ---------------------------------------------------------------------------
# 6. Quaternion / SU(2) Axioms & Hopf U(1) Fiber Invariance
# ---------------------------------------------------------------------------

def test_quaternion_su2_axioms_and_hopf_fiber_invariance() -> None:
    torch.manual_seed(42)
    a = q_unit(torch.randn(16, 4, dtype=torch.float64))
    b = q_unit(torch.randn(16, 4, dtype=torch.float64))
    c = q_unit(torch.randn(16, 4, dtype=torch.float64))

    # Associativity: (a * b) * c == a * (b * c)
    lhs = q_mul(q_mul(a, b), c)
    rhs = q_mul(a, q_mul(b, c))
    torch.testing.assert_close(lhs, rhs, atol=1e-12, rtol=0.0)

    # Non-commutativity: i * j = k != -k = j * i, and generic random quaternions don't commute
    qi = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    qj = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    qk = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    torch.testing.assert_close(q_mul(qi, qj), qk, atol=1e-12, rtol=0.0)
    torch.testing.assert_close(q_mul(qj, qi), -qk, atol=1e-12, rtol=0.0)
    assert (q_mul(a, b) - q_mul(b, a)).abs().max().item() > 1e-2

    # Unit norm & inverse on SU(2)
    ab = q_mul(a, b)
    torch.testing.assert_close(q_norm(ab, eps=0.0), torch.ones(16, 1, dtype=torch.float64), atol=1e-12, rtol=0.0)
    torch.testing.assert_close(q_mul(a, q_conj(a)), q_identity_like(a), atol=1e-12, rtol=0.0)

    # q_exp unit norm across tiny, moderate, and large Lie algebra norms
    omegas = torch.cat(
        [
            torch.zeros(4, 3, dtype=torch.float64),
            torch.randn(4, 3, dtype=torch.float64) * 1e-5,
            torch.randn(4, 3, dtype=torch.float64) * 1.5,
            torch.randn(4, 3, dtype=torch.float64) * 8.0,
        ],
        dim=0,
    )
    q_e = q_exp(omegas)
    torch.testing.assert_close(q_norm(q_e, eps=0.0), torch.ones(16, 1, dtype=torch.float64), atol=1e-7, rtol=0.0)

    # Exact q_exp(0) == (1, 0, 0, 0) AND exact finite Jacobian at omega == 0!
    zero_w = torch.zeros(3, dtype=torch.float32, requires_grad=True)
    q0 = q_exp(zero_w)
    torch.testing.assert_close(q0, torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=1e-7, rtol=0.0)

    expected_jac = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    for comp in range(4):
        if zero_w.grad is not None:
            zero_w.grad.zero_()
        q_exp(zero_w)[comp].backward()
        assert zero_w.grad is not None
        assert torch.isfinite(zero_w.grad).all()
        torch.testing.assert_close(zero_w.grad, expected_jac[comp], atol=1e-6, rtol=0.0)

    # Hopf U(1) fiber invariance: pi(q * exp(i * phi / 2)) == pi(q) for all phi
    q = q_unit(torch.randn(32, 4, dtype=torch.float64))
    n_base = hopf_project(q)
    # Image lies on S^2
    torch.testing.assert_close(n_base.norm(dim=-1), torch.ones(32, dtype=torch.float64), atol=1e-12, rtol=0.0)

    for phi in (0.37, math.pi / 2.0, math.pi, 2.71, -1.93):
        fiber_rot = torch.tensor(
            [math.cos(phi / 2.0), math.sin(phi / 2.0), 0.0, 0.0], dtype=torch.float64
        ).expand_as(q)
        q_rot = q_mul(q, fiber_rot)
        # Fiber rotation genuinely moves q on S^3, yet Hopf projection on S^2 is invariant!
        assert (q_rot - q).abs().max().item() > 1e-2
        torch.testing.assert_close(hopf_project(q_rot), n_base, atol=1e-12, rtol=0.0)


# ---------------------------------------------------------------------------
# 7. Curved PlaquetteTwist (Non-Flat Wilson Loops & D4 Invariance)
# ---------------------------------------------------------------------------

def test_plaquette_twist_nonflat_curvature_and_d4_equivariance() -> None:
    torch.manual_seed(7)
    C = 4
    plaq = PlaquetteTwist(spinor_channels=C, board_channels=SPATIAL_CHANNELS)
    plaq.eval()

    positions = _sample_random_positions(num_games=3, seed=31)[8:12]
    Ps = [p for p, _ in positions]
    Os = [o for _, o in positions]
    x_sp_np, _ = extract_features_batch(Ps, Os)
    x_board = torch.from_numpy(x_sp_np)
    psi = q_unit(torch.randn(len(positions), C, 8, 8, 4))

    with torch.no_grad():
        v_curv, wilson_act, skyrm_abs = plaq(psi, x_board)

        # Must be genuinely curved (NOT flat pure gauge where 1 - Re(W) == 0 everywhere!)
        assert wilson_act.min().item() >= -1e-6
        assert wilson_act.max().item() <= 2.0 + 1e-6
        assert wilson_act.max().item() > 1e-4, "PlaquetteTwist produced flat zero Wilson action!"
        assert wilson_act.mean().item() > 1e-5
        assert skyrm_abs.max().item() > 1e-4, "Berg-Luscher Skyrmion density vanished on nontrivial spinor field!"

        # Constant spinor field must yield ~0 Skyrmion density
        psi_const = q_identity_like(psi)
        _, _, skyrm_flat = plaq(psi_const, x_board)
        assert skyrm_flat.max().item() < 2e-4

        # Exact D4 equivariance of vertex_curv (8x8) and Wilson/Skyrmion plaquette grids (7x7)
        for sym in range(8):
            psi_g = _transform_psi_d4(psi, sym)
            x_g = apply_d4_spatial(x_board, sym)
            v_curv_g, wilson_g, skyrm_g = plaq(psi_g, x_g)

            torch.testing.assert_close(v_curv_g, apply_d4_spatial(v_curv, sym), atol=1e-4, rtol=0.0)
            torch.testing.assert_close(wilson_g, apply_d4_spatial(wilson_act, sym), atol=1e-4, rtol=0.0)
            torch.testing.assert_close(skyrm_g, apply_d4_spatial(skyrm_abs, sym), atol=1e-4, rtol=0.0)


# ---------------------------------------------------------------------------
# 8. Full HopfOthelloNet Exact D4 Equivariance Across ALL 8 Symmetries
# ---------------------------------------------------------------------------

def test_hopf_net_full_d4_equivariance_all_8_symmetries() -> None:
    torch.manual_seed(101)
    cfg = HopfConfig(spinor_channels=6, num_stages=3, stage_hidden=32, phase_head_hidden=32)
    model = HopfOthelloNet(cfg)
    # Perturb zero-initialized stages/soliton so ALL operators (RayHolonomy, ChiralPerimeterInflow,
    # PlaquetteTwist, AdaptiveZ2Soliton, and all Keldysh heads) actively contribute!
    _perturb_zero_init_layers(model, seed=202)
    model.eval()

    positions = _sample_random_positions(num_games=4, seed=55)[15:21]
    Ps = [p for p, _ in positions]
    Os = [o for _, o in positions]
    x_sp_np, x_gl_np = extract_features_batch(Ps, Os)
    x_sp = torch.from_numpy(x_sp_np)
    x_gl = torch.from_numpy(x_gl_np)

    with torch.no_grad():
        base_out = model(x_sp, x_gl)
        # Sanity check: perturbed stages & soliton really changed predictions vs stage 0
        assert (base_out.disc_diff - base_out.stage_disc_diffs[0]).abs().max().item() > 1e-3
        assert (base_out.disc_diff - base_out.laminar_disc_diff).abs().max().item() > 1e-4

        for sym in range(8):
            # Transform via true bitboard symmetry AND verify against apply_d4_spatial
            Ps_g = [bb.transform_bitboard(p, sym) for p in Ps]
            Os_g = [bb.transform_bitboard(o, sym) for o in Os]
            x_sp_g_np, x_gl_g_np = extract_features_batch(Ps_g, Os_g)
            x_sp_g = torch.from_numpy(x_sp_g_np)
            x_gl_g = torch.from_numpy(x_gl_g_np)

            out_g = model(x_sp_g, x_gl_g)

            # Value invariance: |v(g(x)) - v(x)| < 1e-4
            assert (out_g.disc_diff - base_out.disc_diff).abs().max().item() < 1e-4
            assert (out_g.laminar_disc_diff - base_out.laminar_disc_diff).abs().max().item() < 1e-4
            assert (out_g.wdl_logits - base_out.wdl_logits).abs().max().item() < 1e-4
            assert (out_g.gate_z2 - base_out.gate_z2).abs().max().item() < 1e-4
            assert (out_g.link_energy - base_out.link_energy).abs().max().item() < 1e-4

            # Policy equivariance: |pi(g(x)) - g(pi(x))| < 1e-4
            expected_pol = apply_d4_policy(base_out.policy_logits, sym)
            assert (out_g.policy_logits - expected_pol).abs().max().item() < 1e-4

            # Every Keldysh intermediate stage must ALSO satisfy exact D4 equivariance!
            for s_idx, (sd_g, sd_0) in enumerate(zip(out_g.stage_disc_diffs, base_out.stage_disc_diffs)):
                assert (sd_g - sd_0).abs().max().item() < 1e-4, f"Stage {s_idx} value broke D4 at sym={sym}"
            for s_idx, (sp_g, sp_0) in enumerate(zip(out_g.stage_policy_logits, base_out.stage_policy_logits)):
                exp_sp = apply_d4_policy(sp_0, sym)
                assert (sp_g - exp_sp).abs().max().item() < 1e-4, f"Stage {s_idx} policy broke D4 at sym={sym}"


# ---------------------------------------------------------------------------
# 9. Strict Zero-Init Keldysh Stage Identity at Initialization
# ---------------------------------------------------------------------------

def test_strict_zero_init_keldysh_stage_identity() -> None:
    torch.manual_seed(17)
    cfg = HopfConfig(
        spinor_channels=8,
        num_stages=4,
        stage_hidden=48,
        use_keldysh_ladder=True,
        use_z2_soliton=True,
    )
    model = HopfOthelloNet(cfg)
    model.eval()

    positions = _sample_random_positions(num_games=3, seed=88)[12:20]
    x_sp_np, x_gl_np = extract_features_batch([p for p, _ in positions], [o for _, o in positions])
    x_sp = torch.from_numpy(x_sp_np)
    x_gl = torch.from_numpy(x_gl_np)

    with torch.no_grad():
        out = model(x_sp, x_gl)
        # Stages: s0 (lift), s1..s4 (4 Keldysh stages), s5 (Z2 soliton) = 6 stages total
        assert len(out.stage_disc_diffs) == cfg.num_stages + 2

        v0 = out.stage_disc_diffs[0]
        w0 = out.stage_wdl_logits[0]
        p0 = out.stage_policy_logits[0]

        for k in range(1, len(out.stage_disc_diffs)):
            assert (out.stage_disc_diffs[k] - v0).abs().max().item() < 1e-5, (
                f"Stage {k} violated zero-init identity on disc_diff"
            )
            assert (out.stage_wdl_logits[k] - w0).abs().max().item() < 1e-5, (
                f"Stage {k} violated zero-init identity on wdl_logits"
            )
            assert (out.stage_policy_logits[k] - p0).abs().max().item() < 1e-5, (
                f"Stage {k} violated zero-init identity on policy_logits"
            )

        assert (out.disc_diff - out.laminar_disc_diff).abs().max().item() < 1e-5

        # Early-exit max_stage=0 matches full output identically at initialization
        out_s0 = model(x_sp, x_gl, max_stage=0)
        assert (out_s0.disc_diff - out.disc_diff).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 10. Exact MAC Profiler & Iso-FLOP ResNet Budget Matching
# ---------------------------------------------------------------------------

def test_mac_profiler_and_isoflop_resnet_matching() -> None:
    cfg = HopfConfig(spinor_channels=8, num_stages=4, stage_hidden=48)
    hopf = HopfOthelloNet(cfg)
    prof_hopf = profile_model(hopf)

    assert prof_hopf.params > 0
    assert prof_hopf.module_macs > 0
    assert prof_hopf.physics_op_macs > 0
    assert prof_hopf.total_macs == prof_hopf.module_macs + prof_hopf.physics_op_macs
    assert prof_hopf.stage0_macs < prof_hopf.laminar_macs < prof_hopf.expected_macs_25pct_z2 < prof_hopf.total_macs

    # Ablating physics operators must strictly reduce MACs
    hopf_no_ray = HopfOthelloNet(HopfConfig(spinor_channels=8, num_stages=4, stage_hidden=48, use_ray_holonomy=False))
    hopf_no_z2 = HopfOthelloNet(HopfConfig(spinor_channels=8, num_stages=4, stage_hidden=48, use_z2_soliton=False))
    assert profile_model(hopf_no_ray).total_macs < prof_hopf.total_macs
    assert profile_model(hopf_no_z2).total_macs < prof_hopf.total_macs

    # MAC-matched IsoFlopResNet must have total_macs >= hopf.total_macs (no free pass for physics!)
    resnet_cfg, resnet = match_resnet_to_hopf_budget(hopf, prefer_ge=True)
    prof_resnet = profile_model(resnet)
    assert prof_resnet.physics_op_macs == 0
    assert prof_resnet.total_macs >= prof_hopf.total_macs, (
        f"IsoFlopResNet ({prof_resnet.total_macs:,}) has fewer MACs than HopfOthelloNet ({prof_hopf.total_macs:,})!"
    )
    # Also ensure matching isn't wildly oversized (within 1.5x budget)
    assert prof_resnet.total_macs <= int(prof_hopf.total_macs * 1.5), (
        f"IsoFlopResNet ({prof_resnet.total_macs:,}) overshot Hopf budget ({prof_hopf.total_macs:,}) by >50%"
    )
    assert resnet_cfg.num_phase_leaves == cfg.num_phase_leaves
