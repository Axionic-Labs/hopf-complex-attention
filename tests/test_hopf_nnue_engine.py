"""Comprehensive C++20 AVX2 Hopf-NNUE Engine Verification & Roofline Benchmark Suite.

Division 2 — Engine & GPU Systems Architect (`cpp/othello_hopf_nnue.cpp` -> `othello_hopf_nnue.dll`).

Verifies:
1. Exact `0` integer discrepancy across 200 diverse reachable boards (`eval_raw` & `eval_batch`
   vs `HopfNNUEQuantized.eval_int16_reference`), plus strict CRC32 & header rejection tests.
2. Exact `0` `D_4` dihedral invariance in C++ across 50 boards x 8 symmetries (`400` evals).
3. Exact `0` incremental `push_move` vs from-scratch `init_state` discrepancy across 20 full
   random games (~1,000+ moves) on BOTH `acc[64]` and `eval_state`.
4. Exact `0` disc error endgame solver parity vs `othello_core.dll` across 30 endgames up to `14e`.
5. Search legality, strict time-limit discipline, 1T vs 8T Lazy SMP stability, `search_root_scores`
   tactical ordering, `HopfNNUEPlayer` full-game completion, and `HopfV6HybridPlayer` (`T=2` guard).
6. Roofline NPS benchmark: pure incremental eval NPS (1T), midgame search NPS (1T & 8T),
   and `18e` exact endgame NPS!
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from othello_hopf.game import bitboard as bb
from othello_hopf.models.hopf_nnue import (
    HopfNNUE,
    HopfNNUEConfig,
    HopfNNUEQuantized,
    load_hnnue,
)
from othello_hopf.models.hopf_v6 import HopfV6Config
from othello_hopf.models.hopf_v6_meta import HopfV6MetaConfig, HopfV6MetaNet
from othello_hopf.search.hopf_nnue_engine import (
    HopfNNUEEngine,
    HopfNNUEPlayer,
    HopfV6HybridPlayer,
    has_hopf_nnue_lib,
)

# ---------------------------------------------------------------------------
# Fixtures & Deterministic Board Generators
# ---------------------------------------------------------------------------


def _make_rich_random_model(seed: int = 2026) -> HopfNNUE:
    """Create a HopfNNUE with non-zero weights across ALL 7 tensors (including L, E, MLP)."""
    gen = torch.Generator().manual_seed(seed)
    model = HopfNNUE(HopfNNUEConfig(init_embed_std=0.14, init_lin_std=0.35))
    with torch.no_grad():
        model.acc_bias.normal_(0.0, 0.30, generator=gen)
        model.E_canon.normal_(0.0, 0.14, generator=gen)
        model.L_canon.normal_(0.0, 0.35, generator=gen)
        model.W1.normal_(0.0, 0.16, generator=gen)
        model.b1.normal_(0.0, 0.25, generator=gen)
        model.W2.normal_(0.0, 0.28, generator=gen)
        model.b2.normal_(0.0, 0.55, generator=gen)
    model.enforce_symmetries()
    model.eval()
    return model


def _generate_random_games(
    num_games: int, seed: int = 31415
) -> list[list[tuple[int, int, int, int]]]:
    """Generate full legal Othello games.

    Each step is `(B, W, stm, move_sq)` where `move_sq == -1` denotes pass.
    """
    rng = random.Random(seed)
    games: list[list[tuple[int, int, int, int]]] = []
    for _ in range(num_games):
        B, W = bb.INITIAL_P, bb.INITIAL_O
        stm = 0
        seq: list[tuple[int, int, int, int]] = []
        while True:
            P, O = (B, W) if stm == 0 else (W, B)
            moves = bb.legal_moves_list(P, O)
            if not moves:
                if not bb.legal_moves_list(O, P):
                    break
                seq.append((B, W, stm, -1))
                stm ^= 1
                continue
            sq = rng.choice(moves)
            flips = bb.compute_flips(P, O, sq)
            seq.append((B, W, stm, sq))
            bit = 1 << sq
            if stm == 0:
                B = (B | bit | flips) & bb.MASK64
                W = (W ^ flips) & bb.MASK64
            else:
                W = (W | bit | flips) & bb.MASK64
                B = (B ^ flips) & bb.MASK64
            stm ^= 1
        games.append(seq)
    return games


def _sample_boards_by_empties(
    target_empties: int, count: int, seed: int = 777
) -> list[tuple[int, int]]:
    """Sample reachable `(P, O)` player-relative boards with exact `target_empties` empty squares."""
    rng = random.Random(seed)
    found: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    attempts = 0
    while len(found) < count and attempts < count * 80:
        attempts += 1
        P, O = bb.INITIAL_P, bb.INITIAL_O
        while True:
            emp = 64 - ((P | O) & bb.MASK64).bit_count()
            if emp == target_empties:
                if bb.legal_moves(P, O) != 0 and (P, O) not in seen:
                    seen.add((P, O))
                    found.append((P, O))
                break
            if emp < target_empties:
                break
            moves = bb.legal_moves_list(P, O)
            if not moves:
                if not bb.legal_moves_list(O, P):
                    break
                P, O = O, P
                continue
            sq = rng.choice(moves)
            P, O = bb.apply_move(P, O, sq)
    return found


@pytest.fixture(scope="module")
def hnnue_bundle(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, HopfNNUEQuantized]:
    assert has_hopf_nnue_lib(), "Compiled othello_hopf_nnue.dll must exist before running tests"
    tmp_dir = tmp_path_factory.mktemp("hopf_nnue_engine_tests")
    hnnue_path = tmp_dir / "test_model.hnnue"
    model = _make_rich_random_model(seed=2026)
    qmodel = model.quantize_to_hopf_nnue()
    qmodel.export_hnnue(hnnue_path)
    reloaded = load_hnnue(hnnue_path)
    return hnnue_path, reloaded


# ---------------------------------------------------------------------------
# Test 1: Exact `0` Integer Diff Across 200 Diverse Boards + CRC32 Rejection
# ---------------------------------------------------------------------------


def test_exact_zero_diff_200_boards_and_crc32(
    hnnue_bundle: tuple[Path, HopfNNUEQuantized], tmp_path: Path
) -> None:
    hnnue_path, qmodel = hnnue_bundle
    games = _generate_random_games(12, seed=101)

    # Collect 200 diverse boards spanning opening, midgame, endgame + synthetic edge cases
    boards: list[tuple[int, int]] = [
        (bb.INITIAL_P, bb.INITIAL_O),
        (bb.CORNER_MASK, 0),
        (0, bb.CORNER_MASK),
        (bb.RANK_1 | bb.FILE_A, bb.RANK_8 | bb.FILE_H),
        (0x00000000000000FF, 0x000000000000FF00),
        (0xFFFFFFFF00000000, 0x00000000FFFFFFFF),
    ]
    rng = random.Random(202)
    pool: list[tuple[int, int]] = []
    for g in games:
        for B, W, stm, _sq in g:
            P, O = (B, W) if stm == 0 else (W, B)
            pool.append((P, O))
    rng.shuffle(pool)
    boards.extend(pool[: 200 - len(boards)])
    assert len(boards) == 200

    with HopfNNUEEngine(hnnue_path, tt_mb=16) as eng:
        # Single-board eval_raw exact 0-diff check
        max_diff = 0
        expected_q8 = np.empty(len(boards), dtype=np.int32)
        for i, (P, O) in enumerate(boards):
            ref = qmodel.eval_int16_reference(P, O)
            cpp = eng.eval_raw(P, O)
            expected_q8[i] = ref
            diff = abs(cpp - ref)
            if diff > max_diff:
                max_diff = diff
            assert cpp == ref, f"Board {i}: C++ {cpp} != Python ref {ref} (P={P:#x}, O={O:#x})"
        assert max_diff == 0

        # Batched eval_batch exact 0-diff check
        Ps = np.array([b[0] for b in boards], dtype=np.uint64)
        Os = np.array([b[1] for b in boards], dtype=np.uint64)
        batch_q8 = eng.eval_batch(Ps, Os)
        assert np.array_equal(batch_q8, expected_q8), "eval_batch diverged from eval_int16_reference"

    # Verify CRC32 corruption is strictly rejected by C++ loader
    corrupt_path = tmp_path / "corrupt_crc.hnnue"
    raw = bytearray(hnnue_path.read_bytes())
    raw[256] ^= 0x01  # flip 1 payload bit
    corrupt_path.write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="hopf_nnue_load failed"):
        HopfNNUEEngine(corrupt_path, tt_mb=8)

    # Verify bad magic is strictly rejected
    bad_magic_path = tmp_path / "bad_magic.hnnue"
    raw2 = bytearray(hnnue_path.read_bytes())
    raw2[0:4] = b"NOPE"
    bad_magic_path.write_bytes(bytes(raw2))
    with pytest.raises(RuntimeError, match="hopf_nnue_load failed"):
        HopfNNUEEngine(bad_magic_path, tt_mb=8)


# ---------------------------------------------------------------------------
# Test 2: Exact `0` D4 Dihedral Invariance Across 50 Boards x 8 Transforms
# ---------------------------------------------------------------------------


def test_exact_zero_d4_invariance_50_boards(hnnue_bundle: tuple[Path, HopfNNUEQuantized]) -> None:
    hnnue_path, _ = hnnue_bundle
    games = _generate_random_games(8, seed=303)
    rng = random.Random(404)
    pool = [(B, W) if stm == 0 else (W, B) for g in games for B, W, stm, _ in g]
    rng.shuffle(pool)
    boards = pool[:50]
    assert len(boards) == 50

    with HopfNNUEEngine(hnnue_path, tt_mb=16) as eng:
        for bi, (P, O) in enumerate(boards):
            base_val = eng.eval_raw(P, O)
            for sym in range(8):
                tP = bb.transform_bitboard(P, sym)
                tO = bb.transform_bitboard(O, sym)
                t_val = eng.eval_raw(tP, tO)
                assert t_val == base_val, (
                    f"D4 invariance broken on board {bi}, sym={sym}: {t_val} != {base_val}"
                )


# ---------------------------------------------------------------------------
# Test 3: Exact `0` Incremental vs From-Scratch Diff Across 20 Full Games (~1,000+ Moves)
# ---------------------------------------------------------------------------


def test_exact_zero_incremental_vs_scratch_20_games(
    hnnue_bundle: tuple[Path, HopfNNUEQuantized],
) -> None:
    hnnue_path, qmodel = hnnue_bundle
    games = _generate_random_games(20, seed=505)
    total_moves = sum(len(g) for g in games)
    assert total_moves >= 1000, f"Expected >= 1000 moves across 20 games, got {total_moves}"

    with HopfNNUEEngine(hnnue_path, tt_mb=16) as eng:
        for gi, g in enumerate(games):
            move_seq = [sq for _B, _W, _stm, sq in g]
            max_acc_diff, max_eval_diff = eng.verify_incremental_game(
                bb.INITIAL_P, bb.INITIAL_O, 0, move_seq
            )
            assert max_acc_diff == 0, f"Game {gi}: incremental acc max diff = {max_acc_diff}"
            assert max_eval_diff == 0, f"Game {gi}: incremental eval max diff = {max_eval_diff}"

        # Also cross-check final positions of all 20 games against Python reference
        for B, W, stm, _ in (g[-1] for g in games):
            P, O = (B, W) if stm == 0 else (W, B)
            assert eng.eval_raw(P, O) == qmodel.eval_int16_reference(P, O)


# ---------------------------------------------------------------------------
# Test 4: Exact Endgame Solver Parity (`0` Disc Error vs `othello_core.dll` on 30 Endgames)
# ---------------------------------------------------------------------------


def test_exact_endgame_solver_parity_30_boards(
    hnnue_bundle: tuple[Path, HopfNNUEQuantized],
) -> None:
    assert bb.has_cpp_core(), "othello_core.dll required for exact endgame parity proof"
    hnnue_path, _ = hnnue_bundle

    # 30 endgames spanning 6e, 8e, 10e, 12e, 14e
    endgames: list[tuple[int, int]] = []
    for emp, cnt, sd in ((6, 6, 601), (8, 6, 602), (10, 6, 603), (12, 6, 604), (14, 6, 605)):
        endgames.extend(_sample_boards_by_empties(emp, cnt, seed=sd))
    assert len(endgames) == 30

    with HopfNNUEEngine(hnnue_path, tt_mb=32) as eng:
        for i, (P, O) in enumerate(endgames):
            # Reference exact score from othello_core.dll
            ref_mv, ref_sc, _ = bb.exact_best_move(P, O)

            # 1) Direct solve_exact parity
            cpp_sc, cpp_nodes = eng.solve_exact(P, O, -64, 64)
            assert cpp_sc == ref_sc, f"Endgame {i}: solve_exact {cpp_sc} != ref {ref_sc}"
            assert cpp_nodes > 0

            # 2) search_time exact endgame authority parity
            res = eng.search_time(
                P,
                O,
                time_limit_ms=500,
                num_threads=2,
                exact_empties=16,
                wdl_empties=16,
            )
            assert res.is_exact, f"Endgame {i}: expected exact solve flag"
            assert res.score_q8 == ref_sc * 256, (
                f"Endgame {i}: search_time score_q8={res.score_q8} != {ref_sc * 256}"
            )
            # Verify the chosen move achieves the exact optimal score (handles optimal ties!)
            assert (bb.legal_moves(P, O) >> res.best_move) & 1 == 1
            nP, nO = bb.apply_move(P, O, res.best_move)
            child_sc, _ = eng.solve_exact(nP, nO, -64, 64)
            assert -child_sc == ref_sc, (
                f"Endgame {i}: chosen move {res.best_move} achieves {-child_sc} != optimal {ref_sc} (ref move {ref_mv})"
            )


# ---------------------------------------------------------------------------
# Test 5: Search Legality, Time-Limit Discipline, 1T vs 8T Lazy SMP, Players
# ---------------------------------------------------------------------------


def test_search_legality_time_discipline_smp_and_players(
    hnnue_bundle: tuple[Path, HopfNNUEQuantized],
) -> None:
    hnnue_path, _ = hnnue_bundle
    mid_boards = _sample_boards_by_empties(36, 6, seed=808)
    assert len(mid_boards) == 6

    with HopfNNUEEngine(hnnue_path, tt_mb=32, use_mpc=True, mpc_z=1.5) as eng:
        # 1. Fixed-depth search with MPC off vs on
        P0, O0 = mid_boards[0]
        r_nompc = eng.search_fixed_depth(P0, O0, depth=6, use_mpc=False, exact_empties=12)
        assert (bb.legal_moves(P0, O0) >> r_nompc.best_move) & 1 == 1
        assert r_nompc.nodes > 0
        assert -16384 <= r_nompc.score_q8 <= 16384

        eng.clear_tt()
        r_mpc = eng.search_fixed_depth(P0, O0, depth=6, use_mpc=True, mpc_z=1.5, exact_empties=12)
        assert (bb.legal_moves(P0, O0) >> r_mpc.best_move) & 1 == 1
        assert r_mpc.nodes > 0

        # 2. Time-limit discipline & 1T vs 8T Lazy SMP stability
        budget_ms = 40
        for P, O in mid_boards[:4]:
            legal = bb.legal_moves(P, O)
            eng.clear_tt()
            t0 = time.perf_counter()
            r1 = eng.search_time(P, O, budget_ms, max_depth=24, num_threads=1, exact_empties=14)
            dt1_ms = 1000.0 * (time.perf_counter() - t0)
            assert (legal >> r1.best_move) & 1 == 1
            assert r1.depth >= 2
            assert dt1_ms < budget_ms * 1.6 + 20.0, f"1T overran budget: {dt1_ms:.1f}ms vs {budget_ms}ms"

            eng.clear_tt()
            t0 = time.perf_counter()
            r8 = eng.search_time(P, O, budget_ms, max_depth=24, num_threads=8, exact_empties=14)
            dt8_ms = 1000.0 * (time.perf_counter() - t0)
            assert (legal >> r8.best_move) & 1 == 1
            assert r8.depth >= 2
            assert r8.nodes > 0
            assert dt8_ms < budget_ms * 1.8 + 25.0, f"8T overran budget: {dt8_ms:.1f}ms vs {budget_ms}ms"

        # 3. search_root_scores returns all legal moves sorted descending
        pairs, rn = eng.search_root_scores(P0, O0, time_limit_ms=30, max_depth=12, num_threads=4)
        legal_list = bb.legal_moves_list(P0, O0)
        assert len(pairs) == len(legal_list)
        assert set(sq for sq, _ in pairs) == set(legal_list)
        scores = [sc for _, sc in pairs]
        assert scores == sorted(scores, reverse=True)
        assert rn > 0

        # 3b. Exact-timeout fallback guard (empties=16..18 under tiny 6ms budget MUST NOT fall back to depth-1!)
        eg17 = _sample_boards_by_empties(17, 2, seed=817)
        for P_eg, O_eg in eg17:
            eng.clear_tt()
            r_eg = eng.search_time(P_eg, O_eg, time_limit_ms=6, max_depth=24, num_threads=2, exact_empties=18, wdl_empties=22)
            assert (bb.legal_moves(P_eg, O_eg) >> r_eg.best_move) & 1 == 1
            assert r_eg.depth >= 2, f"17e exact timeout fell back to depth={r_eg.depth}!"

    # 4. HopfNNUEPlayer full game completion + telemetry
    with HopfNNUEPlayer(
        hnnue_path,
        time_limit_ms=8,
        num_threads=2,
        tt_mb=16,
        exact_empties=12,
        wdl_empties=14,
    ) as player:
        P, O = bb.INITIAL_P, bb.INITIAL_O
        ply = 0
        while True:
            legal = bb.legal_moves(P, O)
            if legal == 0:
                if bb.legal_moves(O, P) == 0:
                    break
                mv = player.select_move(P, O)
                assert mv == -1
                P, O = O, P
                continue
            mv = player.select_move(P, O)
            assert 0 <= mv < 64 and ((legal >> mv) & 1 == 1)
            P, O = bb.apply_move(P, O, mv)
            ply += 1
        assert ply >= 50
        assert player.moves_played >= 50
        assert player.total_nodes > 0
        assert player.total_ms > 0.0
        assert player.avg_depth >= 1.0
        assert player.exact_moves >= 1

    # 5. HopfV6HybridPlayer guard (`deliberation_steps=1` forbidden!) & midgame blend
    tiny_v6 = HopfV6MetaNet(
        HopfV6MetaConfig(
            base=HopfV6Config(
                board_size=8,
                complex_dim=16,
                num_heads=2,
                num_blocks=2,
                ffn_mult=2.0,
                head_hidden=32,
                domain="othello",
            ),
            max_deliberation_steps=3,
            train_deliberation_steps=2,
        )
    )
    with pytest.raises(ValueError, match="deliberation_steps >= 2"):
        HopfV6HybridPlayer(hnnue_path, v6_model=tiny_v6, deliberation_steps=1)

    with HopfV6HybridPlayer(
        hnnue_path,
        v6_model=tiny_v6,
        device="cpu",
        time_limit_ms=30,
        num_threads=2,
        tt_mb=16,
        exact_empties=12,
        tactical_band_discs=64.0,  # force multi-candidate V6 blend path in test
        deliberation_steps=2,
        use_bf16=False,
    ) as hybrid:
        mv = hybrid.select_move(P0, O0)
        assert (bb.legal_moves(P0, O0) >> mv) & 1 == 1
        assert hybrid.v6_blends >= 1


# ---------------------------------------------------------------------------
# Test 6: Roofline NPS Benchmark (Pure Eval 1T, Midgame 1T & 8T, 18e Exact)
# ---------------------------------------------------------------------------


def test_roofline_nps_benchmark(hnnue_bundle: tuple[Path, HopfNNUEQuantized]) -> None:
    hnnue_path, _ = hnnue_bundle
    mid_boards = _sample_boards_by_empties(36, 4, seed=909)
    eg18_boards = _sample_boards_by_empties(18, 3, seed=918)
    assert len(mid_boards) == 4 and len(eg18_boards) == 3

    with HopfNNUEEngine(hnnue_path, tt_mb=64, use_mpc=True, mpc_z=1.5) as eng:
        # 1. Pure incremental eval NPS (1T)
        eval_nps_1t = eng.bench_eval_nps(1_000_000)
        assert eval_nps_1t > 1_000_000.0, f"Pure incremental eval too slow: {eval_nps_1t:,.0f} NPS"

        # 2. Midgame search NPS (1T)
        nodes_1t = 0
        t0 = time.perf_counter()
        for P, O in mid_boards:
            eng.clear_tt()
            res = eng.search_time(P, O, time_limit_ms=150, max_depth=32, num_threads=1, exact_empties=16)
            nodes_1t += res.nodes
        dt_1t = time.perf_counter() - t0
        mid_nps_1t = nodes_1t / max(1e-9, dt_1t)

        # 3. Midgame search NPS (8T Lazy SMP)
        nodes_8t = 0
        t0 = time.perf_counter()
        for P, O in mid_boards:
            eng.clear_tt()
            res = eng.search_time(P, O, time_limit_ms=150, max_depth=32, num_threads=8, exact_empties=16)
            nodes_8t += res.nodes
        dt_8t = time.perf_counter() - t0
        mid_nps_8t = nodes_8t / max(1e-9, dt_8t)

        # 4. 18e Exact Endgame NPS (1T direct solve_exact + 8T search_time exact)
        eg_nodes_1t = 0
        t0 = time.perf_counter()
        for P, O in eg18_boards:
            eng.clear_tt()
            sc, n = eng.solve_exact(P, O, -64, 64)
            assert -64 <= sc <= 64
            eg_nodes_1t += n
        dt_eg_1t = time.perf_counter() - t0
        eg18_nps_1t = eg_nodes_1t / max(1e-9, dt_eg_1t)

        eg_nodes_8t = 0
        t0 = time.perf_counter()
        for P, O in eg18_boards:
            eng.clear_tt()
            res = eng.search_time(P, O, time_limit_ms=5000, num_threads=8, exact_empties=20, wdl_empties=20)
            assert res.is_exact
            eg_nodes_8t += res.nodes
        dt_eg_8t = time.perf_counter() - t0
        eg18_nps_8t = eg_nodes_8t / max(1e-9, dt_eg_8t)

        print(
            "\n"
            "================ HOPF-NNUE C++20 AVX2 ROOFLINE BENCHMARK ================\n"
            f"  Pure Incremental Eval NPS (1T) : {eval_nps_1t / 1e6:7.2f} MNPS ({eval_nps_1t:,.0f} evals/s)\n"
            f"  Midgame Search NPS        (1T) : {mid_nps_1t / 1e6:7.2f} MNPS ({nodes_1t:,} nodes / {dt_1t:.3f}s)\n"
            f"  Midgame Search NPS        (8T) : {mid_nps_8t / 1e6:7.2f} MNPS ({nodes_8t:,} nodes / {dt_8t:.3f}s, {mid_nps_8t / max(1.0, mid_nps_1t):.2f}x scaling)\n"
            f"  18e Exact Endgame NPS     (1T) : {eg18_nps_1t / 1e6:7.2f} MNPS ({eg_nodes_1t:,} nodes / {dt_eg_1t:.3f}s)\n"
            f"  18e Exact Endgame NPS     (8T) : {eg18_nps_8t / 1e6:7.2f} MNPS ({eg_nodes_8t:,} nodes / {dt_eg_8t:.3f}s)\n"
            "========================================================================="
        )
        assert mid_nps_1t > 500_000.0
        assert mid_nps_8t > mid_nps_1t * 1.5
        assert eg18_nps_1t > 5_000_000.0
