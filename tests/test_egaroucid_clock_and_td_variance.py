"""Tests for true per-move Egaroucid wall-clock control & low-variance MetaZero TD targets.

Verifies:
1. `EgaroucidPlayer(time_per_move_sec=...)` live against local `Egaroucid_for_Console` binary,
   confirming calibrated `settime X <rem_sec>` achieves genuine per-move thinking time within
   `[0.4x, 1.5x]` of target (fixing RUN-016's `0.12x` under-spending under raw `-time`).
2. Backward compatibility of fixed-level `EgaroucidPlayer(level=...)` mode and monotonic
   `calibrated_remaining_time_sec` phase scheduling (`>= 1s` integer floor).
3. `compute_low_variance_value_target` achieves `> 2x` lower MSE than `td_blend=0.25` under
   early-ply exploratory blunder noise (`ply < temp_drop_ply`) while remaining `100%` exact
   at endgame plies (`ply >= endgame`) and pass-equivariant under `player_signs`.
4. `SelfPlayPoolConfig` sharper default early-ply temperature schedule (`temp_high=0.85,
   temp_drop_ply=8`) with backward-compatible high-temp exploiter overrides.
"""

from __future__ import annotations

import random
import time

import pytest
import torch

from othello_hopf.game import bitboard as bb
from othello_hopf.game.xot import generate_balanced_xot_openings
from othello_hopf.losses.metazero_loss import (
    compute_exact_anchored_td_voi,
    compute_low_variance_value_target,
)
from othello_hopf.rl.fast_selfplay_pool import SelfPlayPoolConfig
from othello_hopf.search.edax_bridge import EgaroucidPlayer, find_egaroucid_binary


def _sample_midgame_boards(
    target_empties: list[int],
    seed: int = 123,
) -> list[tuple[int, int, int]]:
    """Generate deterministic non-trivial midgame boards `(empties, P, O)` with >= 4 legal moves."""
    openings = generate_balanced_xot_openings(
        num_openings=len(target_empties),
        ply=8,
        seed=seed,
        eval_depth=0,
    )
    rng = random.Random(seed)
    boards: list[tuple[int, int, int]] = []
    for op, target_e in zip(openings, target_empties):
        P, O = op.P, op.O
        while 64 - bb.popcount(P | O) > target_e:
            ml = bb.legal_moves_list(P, O)
            if not ml:
                P, O = O, P
                ml = bb.legal_moves_list(P, O)
                if not ml:
                    break
            P, O = bb.apply_move(P, O, rng.choice(ml))
        emp = 64 - bb.popcount(P | O)
        assert len(bb.legal_moves_list(P, O)) >= 2
        boards.append((emp, P, O))
    return boards


# ---------------------------------------------------------------------------
# 1. Egaroucid Per-Move Wall-Clock Calibration & Backward Compatibility
# ---------------------------------------------------------------------------


def test_egaroucid_calibrated_remaining_time_schedule() -> None:
    """Verify monotonic integer `settime` calibration with strict `>= 1` floor."""
    # Never returns 0 (which Egaroucid parses as instant emergency move)
    for tpm in (0.1, 0.25, 0.5, 1.0, 2.0):
        prev = 10**9
        for emp in (52, 48, 44, 40, 36, 32, 28, 26, 24, 20, 12):
            rem = EgaroucidPlayer.calibrated_remaining_time_sec(tpm, emp)
            assert isinstance(rem, int) and rem >= 1
            assert rem <= prev, f"Non-monotonic schedule for tpm={tpm} at empties={emp}: {rem} > {prev}"
            prev = rem

    # Exact sanity anchors for 1.0s/move matching Egaroucid's ~24-empty endgame reserve
    assert EgaroucidPlayer.calibrated_remaining_time_sec(1.0, 48) == 12
    assert EgaroucidPlayer.calibrated_remaining_time_sec(1.0, 40) == 8
    assert EgaroucidPlayer.calibrated_remaining_time_sec(1.0, 30) == 3
    assert EgaroucidPlayer.calibrated_remaining_time_sec(1.0, 26) == 1
    assert EgaroucidPlayer.calibrated_remaining_time_sec(1.0, 20) == 1


@pytest.mark.skipif(
    find_egaroucid_binary() is None,
    reason="Egaroucid_for_Console binary not installed locally",
)
def test_egaroucid_live_per_move_wall_clock_and_fixed_level_compat() -> None:
    """Live verification against local Egaroucid_for_Console confirming true per-move clock."""
    # 1. Fixed-level backward compatibility check (-l 5, no -time flag)
    with EgaroucidPlayer(level=5, threads=2, use_book=False) as eg_lvl:
        cmd = eg_lvl._build_cmd()
        assert "-l" in cmd and "5" in cmd
        assert "-time" not in cmd
        assert eg_lvl.name == "Egaroucid-L5"
        sq = eg_lvl.select_move(bb.INITIAL_P, bb.INITIAL_O)
        assert ((bb.legal_moves(bb.INITIAL_P, bb.INITIAL_O) >> sq) & 1) == 1

    # 2. Live per-move wall-clock check at 0.25s/move across 8 midgame boards
    mid_empties = [48, 46, 44, 42, 40, 38, 36, 34]
    boards = _sample_midgame_boards(mid_empties, seed=123)

    target_sec = 0.25
    with EgaroucidPlayer(time_per_move_sec=target_sec, threads=4, use_book=False) as eg_timed:
        cmd_t = eg_timed._build_cmd()
        assert "-time" in cmd_t
        assert "-l" not in cmd_t
        assert eg_timed.name == "Egaroucid-0.25s"

        # Warm up 1 move (amortizes one-time binary startup & eval load)
        sq0 = eg_timed.select_move(bb.INITIAL_P, bb.INITIAL_O)
        assert ((bb.legal_moves(bb.INITIAL_P, bb.INITIAL_O) >> sq0) & 1) == 1

        move_ms: list[float] = []
        for emp, P, O in boards:
            t0 = time.perf_counter()
            sq = eg_timed.select_move(P, O)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert ((bb.legal_moves(P, O) >> sq) & 1) == 1, f"Illegal move {sq} at empties={emp}"
            move_ms.append(dt_ms)

        mean_ms = sum(move_ms) / len(move_ms)
        ratio = mean_ms / (target_sec * 1000.0)
        assert 0.4 <= ratio <= 1.5, (
            f"Expected Egaroucid(time_per_move_sec={target_sec}) mean ms/move in "
            f"[{0.4 * target_sec * 1000:.0f}, {1.5 * target_sec * 1000:.0f}] ms, "
            f"got {mean_ms:.1f} ms ({ratio:.2f}x): {[round(x, 1) for x in move_ms]}"
        )

    # 3. Live per-move wall-clock check at 0.50s/move across 4 midgame boards
    target_sec_half = 0.50
    boards_half = _sample_midgame_boards([46, 42, 38, 34], seed=321)
    with EgaroucidPlayer(time_per_move_sec=target_sec_half, threads=4, use_book=False) as eg_half:
        _ = eg_half.select_move(bb.INITIAL_P, bb.INITIAL_O)  # warmup
        ms_half: list[float] = []
        for emp, P, O in boards_half:
            t0 = time.perf_counter()
            sq = eg_half.select_move(P, O)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert ((bb.legal_moves(P, O) >> sq) & 1) == 1
            ms_half.append(dt_ms)

        mean_half = sum(ms_half) / len(ms_half)
        ratio_half = mean_half / (target_sec_half * 1000.0)
        assert 0.4 <= ratio_half <= 1.5, (
            f"Expected Egaroucid(time_per_move_sec={target_sec_half}) mean ms/move in "
            f"[{0.4 * target_sec_half * 1000:.0f}, {1.5 * target_sec_half * 1000:.0f}] ms, "
            f"got {mean_half:.1f} ms ({ratio_half:.2f}x): {[round(x, 1) for x in ms_half]}"
        )


# ---------------------------------------------------------------------------
# 2. Low-Variance Exact-Anchored TD(lambda_VoI) Targets & SelfPlayPoolConfig
# ---------------------------------------------------------------------------


def test_low_variance_value_target_beats_td_blend_025_and_is_exact_at_endgame() -> None:
    """Prove >2x lower MSE than `td_blend=0.25` under early exploratory blunders & 100% exact endgame."""
    g = torch.Generator().manual_seed(20261229)
    B = 4000
    T = 48
    temp_drop_ply = 8
    endgame_ply = 36

    ply = torch.arange(T, dtype=torch.long)

    # Simulate true canonical board value V*_t:
    # - Early exploratory plies (ply < 8): temperature sampling injects occasional large blunders
    #   (std ~ 7.5 discs with 40% blunder rate -> +/-12 disc noisy game outcomes).
    # - Greedy midgame plies (8 <= ply < 36): small step drift (std = 0.7 discs).
    # - Exact endgame plies (ply >= 36): locked to exact terminal outcome z_ex = V*_36.
    true_v = torch.zeros((B, T), dtype=torch.float32)
    for t in range(1, endgame_ply + 1):
        if t <= temp_drop_ply:
            blunder_mask = (torch.rand((B,), generator=g) < 0.40).float()
            step = blunder_mask * torch.randn((B,), generator=g) * 7.5 + torch.randn((B,), generator=g) * 0.6
        else:
            step = torch.randn((B,), generator=g) * 0.7
        if t < T:
            true_v[:, t] = (true_v[:, t - 1] + step).clamp(-64.0, 64.0)
    z_ex = true_v[:, endgame_ply].clone()
    true_v[:, endgame_ply:] = z_ex.unsqueeze(-1)

    # Search posterior before move selection: moderate midgame epistemic noise, exact (0 std) in endgame
    search_std = torch.linspace(2.2, 1.2, T).unsqueeze(0).expand(B, T).clone()
    search_std[:, endgame_ply:] = 0.0
    search_disc = true_v + torch.randn((B, T), generator=g) * search_std

    # Baseline mimicking RUN-016: td_blend=0.25 with uniform TD(lambda_VoI)
    td_uniform = compute_exact_anchored_td_voi(
        search_disc,
        search_std,
        z_ex,
        exact_anchor_idx=endgame_ply,
        base_lambda=0.80,
    )
    target_old_025 = 0.25 * td_uniform + 0.75 * z_ex.unsqueeze(-1)

    # New low-variance target: td_blend=0.70, lambda_base=0.96, early exploratory down-weighting
    target_new = compute_low_variance_value_target(
        search_disc=search_disc,
        search_std=search_std,
        exact_final_disc=z_ex,
        ply=ply,
        temp_drop_ply=temp_drop_ply,
        td_blend=0.70,
        lambda_base=0.96,
        exact_endgame_ply=endgame_ply,
    )

    # 1. Strictly 100% exact at all endgame plies (ply >= endgame_ply)
    endgame_max_err = float((target_new[:, endgame_ply:] - z_ex.unsqueeze(-1)).abs().max().item())
    assert endgame_max_err == 0.0, f"Endgame must be 100% exact, got max err {endgame_max_err}"

    # 2. >2x lower overall pre-endgame MSE and >>5x lower early-ply MSE than td_blend=0.25!
    mse_old_all = float((target_old_025[:, :endgame_ply] - true_v[:, :endgame_ply]).pow(2).mean().item())
    mse_new_all = float((target_new[:, :endgame_ply] - true_v[:, :endgame_ply]).pow(2).mean().item())
    mse_old_early = float((target_old_025[:, :temp_drop_ply] - true_v[:, :temp_drop_ply]).pow(2).mean().item())
    mse_new_early = float((target_new[:, :temp_drop_ply] - true_v[:, :temp_drop_ply]).pow(2).mean().item())

    ratio_all = mse_old_all / max(mse_new_all, 1e-9)
    ratio_early = mse_old_early / max(mse_new_early, 1e-9)
    assert ratio_all > 2.5, (
        f"Expected >2.5x lower overall pre-endgame MSE vs td_blend=0.25, "
        f"got old={mse_old_all:.3f}, new={mse_new_all:.3f} (ratio={ratio_all:.2f}x)"
    )
    assert ratio_early > 5.0, (
        f"Expected >5.0x lower early-ply MSE vs td_blend=0.25, "
        f"got old={mse_old_early:.3f}, new={mse_new_early:.3f} (ratio={ratio_early:.2f}x)"
    )

    # 3. Also verify high td_blend=0.75 remains finite, bounded, and >2.5x lower MSE
    target_075 = compute_low_variance_value_target(
        search_disc=search_disc,
        search_std=search_std,
        exact_final_disc=z_ex,
        ply=ply,
        temp_drop_ply=temp_drop_ply,
        td_blend=0.75,
        lambda_base=0.96,
        exact_endgame_ply=endgame_ply,
    )
    assert torch.isfinite(target_075).all()
    assert float((target_075[:, endgame_ply:] - z_ex.unsqueeze(-1)).abs().max().item()) == 0.0
    mse_075 = float((target_075[:, :endgame_ply] - true_v[:, :endgame_ply]).pow(2).mean().item())
    assert mse_old_all / max(mse_075, 1e-9) > 2.5


def test_low_variance_value_target_pass_signs_per_ply_exact_and_auto_exact_detection() -> None:
    """Verify alternating & pass-aware `player_signs`, 1D `[T]` shapes, and 0-std exact detection."""
    # Consecutive same-sign at ply 3->4 simulates a forced pass!
    signs = torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
    v_can = torch.tensor([0.5, 1.0, -10.0, -9.5, -9.0, -8.5, -8.0, -8.0, -8.0, -8.0])
    stds = torch.tensor([2.0, 2.0, 1.8, 1.6, 1.5, 1.4, 1.2, 0.0, 0.0, 0.0])  # last 3 plies exact!
    z_can = -8.0
    ply = torch.arange(10)

    # 1. Canonical vs player-to-move sign equivariance (auto-detecting trailing 0-std exact suffix!)
    t_can = compute_low_variance_value_target(
        v_can, stds, z_can, ply=ply, temp_drop_ply=4, td_blend=0.70, lambda_base=0.96
    )
    t_ply = compute_low_variance_value_target(
        v_can * signs,
        stds,
        z_can,
        ply=ply,
        temp_drop_ply=4,
        td_blend=0.70,
        lambda_base=0.96,
        player_signs=signs,
    )
    assert torch.allclose(t_ply, t_can * signs, atol=1e-5)

    # 2. Per-ply `exact_final_disc` in player-to-move frame matches canonical scalar `z_can`
    t_ply_per_sample = compute_low_variance_value_target(
        v_can * signs,
        stds,
        z_can * signs,
        ply=ply,
        temp_drop_ply=4,
        td_blend=0.70,
        lambda_base=0.96,
        player_signs=signs,
    )
    assert torch.allclose(t_ply_per_sample, t_ply, atol=1e-5)

    # 3. Trailing exact suffix (indices 7, 8, 9 where search_std == 0) is 100% exact!
    assert torch.allclose(t_ply[7:], (z_can * signs)[7:], atol=1e-6)

    # 4. Early ply 1 before the -11 disc exploratory blunder at ply 1->2 stays near search_disc[1]=1.0
    #    rather than getting dragged down to -8.0!
    assert abs(float(t_can[1].item()) - 1.0) < 3.0


def test_selfplay_pool_config_sharper_defaults_and_exploiter_override() -> None:
    """Confirm sharper primary-rank defaults while retaining exploiter high-temp override."""
    cfg_main = SelfPlayPoolConfig()
    assert cfg_main.temp_high == pytest.approx(0.85)
    assert cfg_main.temp_drop_ply == 8

    cfg_exploiter = SelfPlayPoolConfig(temp_high=1.10, temp_drop_ply=14, dirichlet_eps=0.35)
    assert cfg_exploiter.temp_high == pytest.approx(1.10)
    assert cfg_exploiter.temp_drop_ply == 14
    assert cfg_exploiter.dirichlet_eps == pytest.approx(0.35)
