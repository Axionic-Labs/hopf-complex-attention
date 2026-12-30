"""Pillar 5 Verification Suite: Go (9x9 & 19x19) Adapter, Exact Ladder Solver, and HopfGoNet."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from othello_hopf.core.game_spec import BoundaryValueAdapter, GO_9X9_SPEC, GO_19X19_SPEC
from othello_hopf.go.board import (
    GoBoardAdapter,
    GoState,
    build_canonical_ladder_state,
    generate_19x19_ladder_dataset,
    solve_ladder_exact,
)
from othello_hopf.go.hopf_go_net import (
    D4EquivGoResNet,
    HopfGoConfig,
    HopfGoNet,
    IsoFlopGoResNet,
    match_go_resnet_to_hopf_budget,
    profile_go_model,
)


def _d4_torch_spatial(x: torch.Tensor, sym: int) -> torch.Tensor:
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


def _d4_torch_policy(logits: torch.Tensor, board_size: int, sym: int) -> torch.Tensor:
    n_pts = board_size * board_size
    b = logits[..., :n_pts].reshape(*logits.shape[:-1], board_size, board_size)
    b = _d4_torch_spatial(b, sym).reshape(*logits.shape[:-1], n_pts)
    return torch.cat([b, logits[..., n_pts : n_pts + 1]], dim=-1)


# ---------------------------------------------------------------------------
# 1. GoBoardAdapter Protocol Conformance & Exact Rules (9x9 & 19x19)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("board_size,expected_spec", [(9, GO_9X9_SPEC), (19, GO_19X19_SPEC)])
def test_go_adapter_protocol_and_feature_shapes(board_size: int, expected_spec) -> None:
    adapter = GoBoardAdapter(board_size=board_size)
    assert isinstance(adapter, BoundaryValueAdapter)
    assert adapter.spec is expected_spec

    st = adapter.initial_state()
    assert not adapter.is_terminal(st)
    legal = adapter.legal_action_mask(st)
    assert legal.shape == (expected_spec.action_space_size,)
    assert legal.dtype == np.bool_
    assert legal.all()

    # Double-pass termination & exact Tromp-Taylor empty-board score = +/- komi
    st1 = adapter.apply_action(st, adapter.pass_action)
    assert not adapter.is_terminal(st1)
    st2 = adapter.apply_action(st1, adapter.pass_action)
    assert adapter.is_terminal(st2)
    # After 2 passes, Black (+1) is to move again; empty board area_diff = 0 -> reward = -komi
    assert abs(adapter.terminal_reward(st2) - (-st2.komi)) < 1e-6

    sp, gl = adapter.extract_features([st, st1])
    assert sp.shape == (2, 20, board_size, board_size)
    assert gl.shape == (2, 8)
    assert sp.dtype == np.float32 and gl.dtype == np.float32


def test_go_capture_suicide_ko_and_benson_life() -> None:
    adapter = GoBoardAdapter(board_size=9, komi=7.0)
    n = 9

    # 1. Capture + suicide check: surround (1,1) with Black at (0,1),(1,0),(1,2),(2,1)
    board = np.zeros((n, n), dtype=np.int8)
    board[0, 1] = 1
    board[1, 0] = 1
    board[1, 2] = 1
    board[2, 1] = 1
    st_white = GoState(board_size=n, board=board, to_move=-1, komi=7.0)
    # White playing (1, 1) is suicide -> illegal!
    assert not adapter.is_legal(st_white, 1 * n + 1)
    with pytest.raises(ValueError):
        adapter.apply_action(st_white, 1 * n + 1)

    # 2. Exact Simple Ko test:
    # Classic ko shape around (3,3) empty and (3,4) White in atari:
    # Black at (2,3), (4,3), (3,2); White at (2,4), (4,4), (3,5), (3,3) -> Wait:
    # Set White stone at (3,4) surrounded by Black at (2,4), (4,4), (3,5), with (3,3) empty.
    # Also place White at (2,3), (4,3), (3,2) so when Black plays (3,3) capturing (3,4),
    # Black at (3,3) has size 1 and sole liberty (3,4) -> exact simple ko at (3,4)!
    ko_board = np.zeros((n, n), dtype=np.int8)
    ko_board[3, 4] = -1  # White stone in atari
    ko_board[2, 4] = 1
    ko_board[4, 4] = 1
    ko_board[3, 5] = 1
    ko_board[2, 3] = -1
    ko_board[4, 3] = -1
    ko_board[3, 2] = -1
    st_ko = GoState(board_size=n, board=ko_board, to_move=1, komi=7.0)
    st_after_cap = adapter.apply_action(st_ko, 3 * n + 3)
    assert st_after_cap.board[3, 4] == 0  # captured!
    assert st_after_cap.ko_point == 3 * n + 4
    # Immediate recapture at (3,4) is ILLEGAL due to simple ko!
    assert not adapter.is_legal(st_after_cap, 3 * n + 4)
    assert not adapter.legal_action_mask(st_after_cap)[3 * n + 4]
    # After a pass, ko clears and recapture becomes legal
    st_pass = adapter.apply_action(st_after_cap, adapter.pass_action)
    assert st_pass.ko_point == -1

    # 3. Exact Benson unconditional life & Betti-1 two-eye test:
    # Black corner block with 2 separate 1-point eyes at (0,0) and (0,2):
    # Black stones at (0,1), (0,3), (1,0), (1,1), (1,2), (1,3)
    life_board = np.zeros((n, n), dtype=np.int8)
    for r, c in ((0, 1), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)):
        life_board[r, c] = 1
    # Add an opponent single stone far away (not unconditionally alive)
    life_board[7, 7] = -1
    st_life = GoState(board_size=n, board=life_board, to_move=1, komi=7.0)
    bc = adapter.compute_dirichlet_bc(st_life)
    assert bc.shape == (4, n, n)
    # All 6 Black stones unconditionally alive; (0,0) and (0,2) are pass-alive territory!
    assert int(bc[0].sum()) == 6
    assert int(bc[1].sum()) == 0
    assert bc[2, 0, 0] == 1.0 and bc[2, 0, 2] == 1.0
    hom = adapter.compute_homology(st_life)
    assert hom["betti1_eye_player"][0, 0] == 1.0
    assert hom["betti1_eye_player"][0, 2] == 1.0

    # 4. Exact Tromp-Taylor area scoring:
    # Suppose Black divides 9x9 cleanly: row 0..3 all Black stones/empty, row 4 all White, row 5..8 White
    sc_board = np.zeros((n, n), dtype=np.int8)
    sc_board[3, :] = 1   # Black wall on row 3 -> encloses rows 0..3 (36 points)
    sc_board[5, :] = -1  # White wall on row 5 -> encloses rows 5..8 (36 points); row 4 is dame (9 pts)
    st_sc = GoState(board_size=n, board=sc_board, to_move=1, komi=7.0)
    assert abs(adapter.terminal_reward(st_sc) - (36.0 - 36.0 - 7.0)) < 1e-6


@pytest.mark.parametrize("board_size", [9, 19])
def test_go_adapter_exact_d4_feature_agreement(board_size: int) -> None:
    adapter = GoBoardAdapter(board_size=board_size)
    st = adapter.initial_state()
    # Play several asymmetric moves
    moves = [(2, 3), (3, 2), (2, 4), (4, 2), (1, 3)]
    for r, c in moves:
        st = adapter.apply_action(st, r * board_size + c)

    sp0, gl0 = adapter.extract_features_single(st)
    for sym in range(8):
        st_sym = adapter.transform_state(st, sym)
        sp_s, gl_s = adapter.extract_features_single(st_sym)
        sp_expected = adapter.apply_symmetry_spatial(sp0, sym)
        assert np.allclose(sp_s, sp_expected, atol=1e-6), f"Spatial D4 mismatch at sym={sym}"
        assert np.allclose(gl_s, gl0, atol=1e-6), f"Global D4 mismatch at sym={sym}"


# ---------------------------------------------------------------------------
# 2. Exact 19x19 Go Ladder Solver & Dataset Unit Tests
# ---------------------------------------------------------------------------


def test_exact_19x19_ladder_solver_capture_breaker_and_decoy() -> None:
    adapter = GoBoardAdapter(board_size=19)

    # Case A: Clean empty 19x19 ladder from (2, 2) -> MUST be captured at edge!
    st_clean, target_sq = build_canonical_ladder_state(adapter, 2, 2)
    cap_clean, plies_clean = solve_ladder_exact(adapter, st_clean, target_sq)
    assert cap_clean is True
    assert plies_clean >= 40  # traverses ~15 diagonal steps across 19x19!

    # Case B: True White ladder-breaker 11 steps away ON the corridor at (13, 13) -> ESCAPES!
    st_break, target_sq_b = build_canonical_ladder_state(adapter, 2, 2, breaker_coords=[(13, 13)])
    cap_break, plies_break = solve_ladder_exact(adapter, st_break, target_sq_b)
    assert cap_break is False
    assert plies_break >= 20  # reaches near step 11 before breaking!

    # Case C: True White breaker causing counter-capture of chasing Black stone at (12, 13) -> ESCAPES!
    st_counter, target_sq_c = build_canonical_ladder_state(adapter, 2, 2, breaker_coords=[(12, 13)])
    cap_counter, _ = solve_ladder_exact(adapter, st_counter, target_sq_c)
    assert cap_counter is False

    # Case D: HARD DECOY White stone at the EXACT same distance 11, shifted off corridor to (11, 15) -> CAPTURED!
    st_decoy, target_sq_d = build_canonical_ladder_state(adapter, 2, 2, breaker_coords=[(11, 15)])
    cap_decoy, _ = solve_ladder_exact(adapter, st_decoy, target_sq_d)
    assert cap_decoy is True

    # Case E: Exact D4 invariance of ladder solver across all 8 symmetries!
    for sym in range(8):
        st_b_sym, t_b_sym = build_canonical_ladder_state(adapter, 2, 2, breaker_coords=[(13, 13)], sym=sym)
        st_d_sym, t_d_sym = build_canonical_ladder_state(adapter, 2, 2, breaker_coords=[(11, 15)], sym=sym)
        assert solve_ladder_exact(adapter, st_b_sym, t_b_sym)[0] is False
        assert solve_ladder_exact(adapter, st_d_sym, t_d_sym)[0] is True


def test_generate_19x19_ladder_dataset_balanced_and_valid() -> None:
    ds = generate_19x19_ladder_dataset(num_samples=20, min_dist=5, max_dist=14, seed=123)
    assert ds["spatial"].shape == (20, 20, 19, 19)
    assert ds["global_feat"].shape == (20, 8)
    assert ds["label"].shape == (20,)
    assert ds["distance"].shape == (20,)
    # Exact 50/50 balance
    assert int(ds["label"].sum()) == 10
    assert int(ds["distance"].min()) >= 5
    assert int(ds["distance"].max()) <= 14


# ---------------------------------------------------------------------------
# 3. HopfGoNet Exact D4 Equivariance (9x9 & 19x19), Zero-Init & MAC Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "board_size,use_plaquette,use_spinor_loop",
    [
        (9, True, True),
        (19, True, False),
    ],
)
def test_hopf_go_net_exact_d4_equivariance_and_zero_init(
    board_size: int, use_plaquette: bool, use_spinor_loop: bool
) -> None:
    torch.manual_seed(7)
    cfg = HopfGoConfig(
        board_size=board_size,
        spinor_channels=4,
        num_stages=2,
        stage_hidden=20,
        num_phase_leaves=6,
        phase_head_hidden=24,
        use_plaquette_twist=use_plaquette,
        use_spinor_loop=use_spinor_loop,
        spinor_loop_steps=2,
        spinor_loop_heads=2,
    )
    net = HopfGoNet(cfg).eval()

    # Build realistic Go feature tensors via GoBoardAdapter
    adapter = GoBoardAdapter(board_size=board_size)
    st = adapter.initial_state()
    for r, c in ((2, 3), (3, 2), (2, 4), (4, 3), (1, 3)):
        st = adapter.apply_action(st, r * board_size + c)
    sp_np, gl_np = adapter.extract_features([st])
    xs = torch.from_numpy(sp_np)
    xg = torch.from_numpy(gl_np)

    # 1. Exact zero-init Keldysh stage identity!
    with torch.no_grad():
        out_init = net(xs, xg)
        for k, sv in enumerate(out_init.stage_values):
            diff = (sv - out_init.stage_values[0]).abs().max().item()
            assert diff < 1e-6, f"Stage {k} violated zero-init identity: {diff}"

    # 2. Perturb weights away from zero-init and verify exact D4 equivariance across ALL 8 symmetries!
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.08)

        out0 = net(xs, xg)
        for sym in range(8):
            xs_s = _d4_torch_spatial(xs, sym)
            outs = net(xs_s, xg)
            v_err = (outs.value_logit - out0.value_logit).abs().max().item()
            o_err = (outs.ownership_logits - _d4_torch_spatial(out0.ownership_logits, sym)).abs().max().item()
            p_err = (outs.policy_logits - _d4_torch_policy(out0.policy_logits, board_size, sym)).abs().max().item()
            assert v_err < 1e-4, f"Value D4 error on {board_size}x{board_size} sym={sym}: {v_err}"
            assert o_err < 1e-4, f"Ownership D4 error on {board_size}x{board_size} sym={sym}: {o_err}"
            assert p_err < 1e-4, f"Policy D4 error on {board_size}x{board_size} sym={sym}: {p_err}"


def test_go_19x19_exact_mac_parity_and_d4_resnet_control() -> None:
    torch.manual_seed(11)
    hopf = HopfGoNet(HopfGoConfig(board_size=19, spinor_channels=6, num_stages=2, stage_hidden=32))
    hopf_prof = profile_go_model(hopf, board_size=19)

    res_cfg, res = match_go_resnet_to_hopf_budget(hopf, num_blocks=4, prefer_ge=True, d4_equivariant=False)
    res_prof = profile_go_model(res, board_size=19)
    assert isinstance(res, IsoFlopGoResNet)
    assert res_prof.total_macs >= hopf_prof.total_macs

    d4_cfg, d4_res = match_go_resnet_to_hopf_budget(hopf, num_blocks=4, prefer_ge=True, d4_equivariant=True)
    d4_prof = profile_go_model(d4_res, board_size=19)
    assert isinstance(d4_res, D4EquivGoResNet)
    assert d4_prof.total_macs >= hopf_prof.total_macs

    # Verify D4EquivGoResNet control is ALSO strictly D4-equivariant on 19x19!
    adapter = GoBoardAdapter(board_size=19)
    st, _ = build_canonical_ladder_state(adapter, 2, 2, breaker_coords=[(13, 13)])
    sp_np, gl_np = adapter.extract_features([st])
    xs = torch.from_numpy(sp_np)
    xg = torch.from_numpy(gl_np)

    d4_res.eval()
    with torch.no_grad():
        out0 = d4_res(xs, xg)
        for sym in range(8):
            outs = d4_res(_d4_torch_spatial(xs, sym), xg)
            assert (outs.value_logit - out0.value_logit).abs().max().item() < 1e-4
            assert (
                outs.ownership_logits - _d4_torch_spatial(out0.ownership_logits, sym)
            ).abs().max().item() < 1e-4
            assert (
                outs.policy_logits - _d4_torch_policy(out0.policy_logits, 19, sym)
            ).abs().max().item() < 1e-4
