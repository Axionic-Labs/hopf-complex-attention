"""Verification & Live Throughput Suite for `MetaZero-F_BV` C++20 Parallel Self-Play Pool."""

from __future__ import annotations

import ctypes
import random
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from othello_hopf.game import bitboard as bb
from othello_hopf.game.features import extract_features_batch
from othello_hopf.rl.fast_selfplay_pool import (
    METAZERO_SAMPLE_DTYPE,
    FastCppSelfPlayPool,
    MetaZeroSampleC,
    SelfPlayPoolConfig,
    _PurePythonSelfPlayPool,
    has_cpp_selfplay_pool,
)
from othello_hopf.search.fast_hybrid_search import load_model_checkpoint
from othello_hopf.search.mcts import PASS_ACTION

ROOT_DIR = Path(__file__).resolve().parents[1]
TRANS_CKPT = ROOT_DIR / "runs" / "run002_local_5way" / "transformer_best.pt"
HOPF_CKPT = ROOT_DIR / "runs" / "run002_local_5way" / "hopf_best.pt"


class FastMockNet(nn.Module):
    """Fast deterministic position-dependent mock evaluator for CPU/CI tests."""

    def forward(self, x_sp: torch.Tensor, x_gl: torch.Tensor) -> dict[str, torch.Tensor]:
        B = x_sp.shape[0]
        own = x_sp[:, 0].reshape(B, 64)
        opp = x_sp[:, 1].reshape(B, 64)
        legal = x_sp[:, 3].reshape(B, 64)
        corners = x_sp[:, 11].reshape(B, 64)
        x_sq = x_sp[:, 13].reshape(B, 64)

        disc = (own.sum(dim=1) - opp.sum(dim=1)) * 0.4 + x_gl[:, 3] * 6.0 + x_gl[:, 4] * 12.0
        wdl = torch.zeros((B, 3), dtype=torch.float32, device=x_sp.device)
        wdl[:, 2] = disc * 0.08
        wdl[:, 0] = -disc * 0.08

        pol = torch.zeros((B, 65), dtype=torch.float32, device=x_sp.device)
        pol[:, :64] = legal * (0.2 + 2.0 * corners - 1.2 * x_sq) + (own - opp) * 0.05
        return {"disc_diff": disc, "wdl_logits": wdl, "policy_logits": pol}


def _gen_random_midgame(target_empties: int, seed: int) -> tuple[int, int]:
    rng = random.Random(seed)
    for _ in range(200):
        P, O = bb.INITIAL_P, bb.INITIAL_O
        while 64 - bb.popcount(P | O) > target_empties:
            moves = bb.legal_moves_list(P, O)
            if not moves:
                if not bb.legal_moves_list(O, P):
                    break
                P, O = O, P
                continue
            P, O = bb.apply_move(P, O, rng.choice(moves))
        if 64 - bb.popcount(P | O) == target_empties and bb.legal_moves(P, O) != 0:
            return P, O
    raise RuntimeError(f"Could not generate board with {target_empties} empties")


def _d4_transform_sq(sq: int, sym: int) -> int:
    r, c = divmod(sq, 8)
    if sym == 0:
        nr, nc = r, c
    elif sym == 1:
        nr, nc = c, 7 - r
    elif sym == 2:
        nr, nc = 7 - r, 7 - c
    elif sym == 3:
        nr, nc = 7 - c, r
    elif sym == 4:
        nr, nc = r, 7 - c
    elif sym == 5:
        nr, nc = 7 - c, 7 - r
    elif sym == 6:
        nr, nc = 7 - r, c
    else:
        nr, nc = c, r
    return nr * 8 + nc


def _d4_transform_bb(mask: int, sym: int) -> int:
    out = 0
    for sq in range(64):
        if (mask >> sq) & 1:
            out |= 1 << _d4_transform_sq(sq, sym)
    return out


def test_pool_dll_loads_abi_and_features_bit_exact() -> None:
    """Verify compiled C++20 DLL loads with exact 312B ABI & bit-exact 15ch+6gl features."""
    assert has_cpp_selfplay_pool(), "othello_selfplay_pool.dll/.so must be compiled and loaded"
    assert ctypes.sizeof(MetaZeroSampleC) == 312
    assert METAZERO_SAMPLE_DTYPE.itemsize == 312

    boards = [_gen_random_midgame(34 - 2 * i, seed=100 + i) for i in range(8)]
    cfg = SelfPlayPoolConfig(
        num_games=8,
        num_threads=4,
        max_leaves_per_game=4,
        max_batch=64,
        exact_endgame_empties=0,
        use_shared_tt=False,
        seed=777,
    )
    with FastCppSelfPlayPool(cfg, pin_memory=False, allow_python_fallback=False) as pool:
        assert pool.is_cpp
        for idx, (P, O) in enumerate(boards):
            pool.reset_game(idx, P, O, game_id=1000 + idx, is_novel_fork=False)

        sp_t, gl_t, M = pool.step_collect()
        assert M == 8

        # Match each collected feature vector to its exact board (multi-thread order is arbitrary)
        ref_ps = np.array([b[0] for b in boards], dtype=np.uint64)
        ref_os = np.array([b[1] for b in boards], dtype=np.uint64)
        ref_sp, ref_gl = extract_features_batch(ref_ps, ref_os)
        matched = set()
        for i in range(M):
            sp_i = sp_t[i].numpy()
            gl_i = gl_t[i].numpy()
            found = False
            for j in range(8):
                if j in matched:
                    continue
                if np.allclose(sp_i, ref_sp[j], atol=1e-5) and np.allclose(gl_i, ref_gl[j], atol=1e-5):
                    matched.add(j)
                    found = True
                    break
            assert found, f"Collected row {i} did not match any seeded board feature tensor!"
        assert len(matched) == 8


def test_32_concurrent_games_legality_exact_scores_and_policies() -> None:
    """Play 32 concurrent games to completion: check legality, normalized policies, exact WOF outcomes & D4 TT."""
    net = FastMockNet().eval()
    cfg = SelfPlayPoolConfig(
        num_games=32,
        num_threads=8,
        max_leaves_per_game=8,
        max_batch=512,
        full_search_prob=0.30,
        full_sims=48,
        fast_sims=16,
        gumbel_top_k=12,
        exact_endgame_empties=10,
        exact_leaf_empties=8,
        f_bv_beta=2.5,
        voi_weight=0.30,
        forced_playout_k=2.0,
        use_shared_tt=True,
        auto_reset=True,
        seed=202601,
    )
    with FastCppSelfPlayPool(cfg, pin_memory=False, allow_python_fallback=False) as pool:
        samples, stats = pool.run_games(net, target_games=32, device="cpu", use_amp=False, use_cuda_graph=False)

    assert stats["games_completed"] >= 32
    assert len(samples) > 32 * 25
    assert stats["tt_hits"] > 0, f"Expected cross-game D4 TT hits, got {stats}"
    assert stats["tt_hit_rate"] > 0.05, f"Expected meaningful cross-game D4 TT hit rate, got {stats}"
    assert stats["exact_solves"] >= 32
    assert stats["reused_visits"] > 0, f"Expected per-game subtree reuse visits, got {stats}"

    n_full = int(np.sum(samples["has_full_policy"] == 1))
    n_fast = int(np.sum(samples["has_full_policy"] == 0))
    assert n_full > 50, f"Expected Full SVoI policy samples, got {n_full}"
    assert n_fast > 100, f"Expected Fast Gumbel-SVoI policy samples, got {n_fast}"

    # Group by game_id and check EVERY single trajectory & sample invariant
    by_game: dict[int, list[int]] = {}
    for idx in range(len(samples)):
        gid = int(samples["game_id"][idx])
        by_game.setdefault(gid, []).append(idx)
    assert len(by_game) >= 32

    checked_exact_games = 0
    for gid, idxs in by_game.items():
        idxs.sort(key=lambda k: int(samples["ply"][k]))
        abs_final = abs(float(samples["exact_final_disc"][idxs[0]]))
        for k_pos, idx in enumerate(idxs):
            P = int(samples["P"][idx])
            O = int(samples["O"][idx])
            assert (P & O) == 0, f"Overlapping bitboards in game {gid}"

            lm = bb.legal_moves(P, O)
            bm = int(samples["best_move"][idx])
            assert 0 <= bm < 64 and ((lm >> bm) & 1) == 1, f"Illegal best_move={bm} on game {gid}"

            # Strictly normalized legal pi_improved[65] with ZERO mass on illegal moves
            pi = samples["pi_improved"][idx]
            assert np.all(np.isfinite(pi))
            assert np.all(pi >= 0.0), f"Negative policy prob in game {gid}"
            assert abs(float(pi.sum()) - 1.0) < 1e-4, f"pi sum={float(pi.sum())} != 1.0"
            for sq in range(64):
                if ((lm >> sq) & 1) == 0:
                    assert pi[sq] == 0.0, f"Non-zero mass {pi[sq]} on illegal sq {sq} (full={samples['has_full_policy'][idx]})"
            assert pi[PASS_ACTION] == 0.0

            # Exact surprise definition & finite stats
            sd = float(samples["search_disc"][idx])
            rp = float(samples["root_prior_disc"][idx])
            surp = float(samples["surprise"][idx])
            assert abs(surp - abs(sd - rp)) < 1e-4
            assert float(samples["search_std"][idx]) >= 0.0

            # Final exact disc diff magnitude is constant across the whole game
            fd = float(samples["exact_final_disc"][idx])
            assert abs(abs(fd) - abs_final) < 1e-4

            # Verify exact terminal score on final recorded ply (which is at empties <= exact_endgame_empties)
            if k_pos == len(idxs) - 1 and (64 - bb.popcount(P | O)) <= 10:
                if bb.has_cpp_core():
                    ex_ref, _ = bb.exact_solve(P, O)
                    assert abs(fd - float(ex_ref)) < 1e-4, (
                        f"Game {gid} exact_final_disc={fd} != exact_solve={ex_ref}"
                    )
                    checked_exact_games += 1
    if bb.has_cpp_core():
        assert checked_exact_games >= 32


def test_cross_game_d4_tt_hits_zero_gpu_eval_across_8_symmetries() -> None:
    """Seed 8 concurrent games with the 8 D4 symmetries of one board -> 7 instant TT hits on roots!"""
    P0, O0 = _gen_random_midgame(32, seed=404)
    cfg = SelfPlayPoolConfig(
        num_games=8,
        num_threads=1,  # deterministic sequential slot ordering so slot 0 populates cache first
        max_leaves_per_game=1,
        max_batch=16,
        full_search_prob=1.0,
        full_sims=2,
        dirichlet_eps=0.0,
        exact_endgame_empties=0,
        exact_leaf_empties=0,
        use_shared_tt=True,
        auto_reset=False,
        seed=88,
    )
    with FastCppSelfPlayPool(cfg, pin_memory=False, allow_python_fallback=False) as pool:
        # First warm slot 0 alone (leave slots 1..7 on terminal full boards temporarily)
        pool.reset_game(0, P0, O0, game_id=1, is_novel_fork=False)
        for s in range(1, 8):
            pool.reset_game(s, (1 << 64) - 1, 0, game_id=100 + s, is_novel_fork=False)

        sp_t, gl_t, M = pool.step_collect()
        assert M == 1
        # Give distinct strongly peaked legal logits on slot 0
        lm0 = bb.legal_moves_list(P0, O0)
        packed = np.zeros((1, 69), dtype=np.float32)
        packed[0, 0] = 6.0
        packed[0, 1:4] = np.array([0.1, 0.2, 0.7], dtype=np.float32)
        for rank, sq in enumerate(lm0):
            packed[0, 4 + sq] = float(rank) * 0.7
        pool.step_apply(packed, 1)

        # Now seed all 8 D4-transformed boards into slots 0..7!
        for sym in range(8):
            Ps = _d4_transform_bb(P0, sym)
            Os = _d4_transform_bb(O0, sym)
            pool.reset_game(sym, Ps, Os, game_id=200 + sym, is_novel_fork=False)

        # Collect wave 1: ALL 8 roots must hit the shared cross-game D4 TT cache (0 root GPU evals!)
        hits_before = pool.get_stats()["tt_hits"]
        sp2, gl2, M2 = pool.step_collect()
        hits_after = pool.get_stats()["tt_hits"]
        assert hits_after - hits_before >= 8, (
            f"Expected all 8 D4 symmetric roots to hit shared TT, delta={hits_after - hits_before}"
        )
        # Every collected leaf must be at depth >= 1 (empties == 31, NOT root empties == 32!)
        assert M2 >= 1
        for i in range(M2):
            emp_i = int(round(float(gl2[i, 0]) * 60.0))
            assert emp_i == 31, f"Expected depth-1 child (31 empties), got {emp_i} empties!"


def test_gumbel_only_full_only_and_natural_terminal_playout() -> None:
    """Verify 100% Gumbel fast mode, 100% Full forced-playout mode, and exact_endgame_empties=0."""
    net = FastMockNet().eval()

    # 1. Pure Gumbel-SVoI Fast Mode + full playout to natural terminal (exact_endgame_empties=0)
    cfg_gumbel = SelfPlayPoolConfig(
        num_games=8,
        num_threads=4,
        max_leaves_per_game=4,
        max_batch=64,
        full_search_prob=0.0,
        fast_sims=12,
        gumbel_top_k=8,
        exact_endgame_empties=0,
        exact_leaf_empties=0,
        use_shared_tt=True,
        auto_reset=True,
        seed=555,
    )
    with FastCppSelfPlayPool(cfg_gumbel, pin_memory=False, allow_python_fallback=False) as pool:
        smps, st = pool.run_games(net, target_games=8, device="cpu", use_amp=False, use_cuda_graph=False)
    assert st["games_completed"] >= 8
    assert np.all(smps["has_full_policy"] == 0)
    assert np.all(np.abs(smps["pi_improved"].sum(axis=1) - 1.0) < 1e-4)

    # 2. Pure Full SVoI Forced-Playout + Policy Target Pruning Mode
    cfg_full = SelfPlayPoolConfig(
        num_games=8,
        num_threads=4,
        max_leaves_per_game=8,
        max_batch=128,
        full_search_prob=1.0,
        full_sims=48,
        exact_endgame_empties=10,
        exact_leaf_empties=8,
        forced_playout_k=2.0,
        voi_stop_thresh=0.02,
        use_shared_tt=True,
        auto_reset=True,
        seed=666,
    )
    with FastCppSelfPlayPool(cfg_full, pin_memory=False, allow_python_fallback=False) as pool:
        smps2, st2 = pool.run_games(net, target_games=8, device="cpu", use_amp=False, use_cuda_graph=False)
    assert st2["games_completed"] >= 8
    assert np.all(smps2["has_full_policy"] == 1)
    assert np.all(np.abs(smps2["pi_improved"].sum(axis=1) - 1.0) < 1e-4)


def test_go_explore_midgame_fork_seeding_and_manual_recycling() -> None:
    """Verify `pool_reset_game(..., is_novel_fork=True)` & `on_finished_slot` manual recycling."""
    net = FastMockNet().eval()
    fork_boards = [_gen_random_midgame(18, seed=900 + i) for i in range(12)]
    next_fork = {"i": 0}

    cfg = SelfPlayPoolConfig(
        num_games=4,
        num_threads=4,
        max_leaves_per_game=4,
        max_batch=64,
        full_search_prob=0.5,
        full_sims=32,
        fast_sims=12,
        exact_endgame_empties=10,
        exact_leaf_empties=8,
        auto_reset=False,
        seed=909,
    )

    def refill(slot_id: int) -> tuple[int, int, int, bool] | None:
        idx = next_fork["i"]
        if idx >= len(fork_boards):
            return None
        next_fork["i"] += 1
        Pf, Of = fork_boards[idx]
        return Pf, Of, 5000 + idx, True

    with FastCppSelfPlayPool(cfg, pin_memory=False, allow_python_fallback=False) as pool:
        for sl in range(4):
            spec = refill(sl)
            assert spec is not None
            pool.reset_game(sl, spec[0], spec[1], game_id=spec[2], is_novel_fork=spec[3])

        smps, st = pool.run_games(
            net,
            target_games=12,
            device="cpu",
            use_amp=False,
            use_cuda_graph=False,
            on_finished_slot=refill,
        )

    assert st["games_completed"] == 12
    assert len(smps) >= 12 * 5
    assert np.all(smps["is_novel_fork"] == 1)
    gids = set(int(g) for g in smps["game_id"])
    assert gids == set(range(5000, 5012))


def test_pure_python_fallback_compatibility() -> None:
    """Verify the pure-Python fallback produces valid legal normalized samples."""
    cfg = SelfPlayPoolConfig(num_games=2, max_batch=4, full_search_prob=0.5, auto_reset=True, seed=123)
    fb = _PurePythonSelfPlayPool(cfg)
    net = FastMockNet().eval()
    sp = np.zeros((4, 15, 8, 8), dtype=np.float32)
    gl = np.zeros((4, 6), dtype=np.float32)
    for _ in range(150):
        M = fb.step_collect(sp, gl, 4)
        if M == 0:
            break
        out = net(torch.from_numpy(sp[:M]), torch.from_numpy(gl[:M]))
        packed = np.zeros((M, 69), dtype=np.float32)
        packed[:, 0] = out["disc_diff"].numpy()
        packed[:, 1:4] = torch.softmax(out["wdl_logits"], dim=-1).numpy()
        packed[:, 4:69] = out["policy_logits"].numpy()
        fb.step_apply(packed, M)
        if fb.get_stats()["games_completed"] >= 2:
            break
    assert fb.get_stats()["games_completed"] >= 2
    arr = fb.pop_completed_samples(1024)
    assert len(arr) >= 80
    assert np.all(np.abs(arr["pi_improved"].sum(axis=1) - 1.0) < 1e-4)


def test_256_concurrent_games_superbatch_saturation() -> None:
    """Verify full 256-game concurrency saturates B=512..2048 super-batches with zero race conditions."""
    net = FastMockNet().eval()
    cfg = SelfPlayPoolConfig(
        num_games=256,
        num_threads=8,
        max_leaves_per_game=8,
        max_batch=2048,
        full_search_prob=0.25,
        full_sims=64,
        fast_sims=16,
        gumbel_top_k=12,
        exact_endgame_empties=16,
        exact_leaf_empties=10,
        use_shared_tt=True,
        auto_reset=True,
        seed=256256,
    )
    with FastCppSelfPlayPool(cfg, pin_memory=False, allow_python_fallback=False) as pool:
        # Check wave saturation directly across first 3 waves
        peak_M = 0
        for _ in range(3):
            sp_t, gl_t, M = pool.step_collect()
            peak_M = max(peak_M, M)
            out = net(sp_t, gl_t)
            packed = torch.cat(
                [
                    out["disc_diff"].reshape(-1, 1),
                    torch.softmax(out["wdl_logits"], dim=-1),
                    out["policy_logits"],
                ],
                dim=-1,
            )
            pool.step_apply(packed, M)
        assert peak_M >= 512, f"Expected 256 concurrent games to saturate >=512 batch, got peak_M={peak_M}"

        smps, st = pool.run_games(net, target_games=128, device="cpu", use_amp=False, use_cuda_graph=False)
    assert st["games_completed"] >= 128
    assert len(smps) > 128 * 25
    assert st["tt_hit_rate"] > 0.10
    print(
        f"\n[CPU 256-game SuperBatch (peak_M={peak_M})] {st['games_per_sec']:.1f} games/s | "
        f"{st['samples_per_sec']:.0f} samples/s | eff_sims/game={st['effective_sims_per_game']:.0f} | "
        f"D4_TT_hit={100.0 * st['tt_hit_rate']:.1f}% ({st['tt_hits']}/{st['tt_probes']}) | "
        f"waves={st['gpu_waves']} | reused_visits={st['reused_visits']}"
    )


def test_live_throughput_benchmark_cpu_and_rtx4050() -> None:
    """Benchmark 64 concurrent games on CPU fast mock and live RTX 4050 GPU (BF16 + CUDAGraph)."""
    # 1. CPU 64-game high-concurrency super-batch benchmark (measures pure C++20 pool speed!)
    net_cpu = FastMockNet().eval()
    cfg_cpu = SelfPlayPoolConfig(
        num_games=64,
        num_threads=8,
        max_leaves_per_game=16,
        max_batch=1024,
        full_search_prob=0.25,
        full_sims=128,
        fast_sims=24,
        gumbel_top_k=12,
        exact_endgame_empties=16,
        exact_leaf_empties=10,
        use_shared_tt=True,
        auto_reset=True,
        seed=202699,
    )
    with FastCppSelfPlayPool(cfg_cpu, pin_memory=False, allow_python_fallback=False) as pool:
        smps_c, st_c = pool.run_games(net_cpu, target_games=64, device="cpu", use_amp=False, use_cuda_graph=False)
    assert st_c["games_completed"] >= 64
    assert len(smps_c) > 0
    print(
        f"\n[CPU 64-game MetaZero-F_BV Pool (Ex16)] {st_c['games_per_sec']:.1f} games/s | "
        f"{st_c['samples_per_sec']:.0f} samples/s | eff_sims/game={st_c['effective_sims_per_game']:.0f} | "
        f"D4_TT_hit={100.0 * st_c['tt_hit_rate']:.1f}% ({st_c['tt_hits']}/{st_c['tt_probes']}) | "
        f"waves={st_c['gpu_waves']} | reused_visits={st_c['reused_visits']}"
    )

    # 2. Live RTX 4050 GPU steady-state benchmark (pre-captured CUDAGraphs, BF16, Ex16)
    if torch.cuda.is_available() and TRANS_CKPT.exists():
        model, _ = load_model_checkpoint(str(TRANS_CKPT), device="cuda")
        cfg_gpu = SelfPlayPoolConfig(
            num_games=64,
            num_threads=8,
            max_leaves_per_game=16,
            max_batch=1024,
            full_search_prob=0.25,
            full_sims=128,
            fast_sims=24,
            gumbel_top_k=12,
            exact_endgame_empties=16,
            exact_leaf_empties=10,
            use_shared_tt=True,
            auto_reset=True,
            seed=202688,
        )
        with FastCppSelfPlayPool(cfg_gpu, pin_memory=True, allow_python_fallback=False) as pool:
            smps_g, st_g = pool.run_games(
                model,
                target_games=64,
                device="cuda",
                use_amp=True,
                use_cuda_graph=True,
                precapture_graphs=True,
                cuda_graph_buckets=(64, 128, 256, 512, 1024),
            )
        assert st_g["games_completed"] >= 64
        assert len(smps_g) > 0
        avg_m = (st_g["tt_probes"] - st_g["tt_hits"]) / max(1, st_g["gpu_waves"])
        print(
            f"[RTX 4050 64-game RoPE MetaZero-F_BV (steady-state, Ex16)] {st_g['games_per_sec']:.1f} games/s | "
            f"{st_g['samples_per_sec']:.0f} samples/s | eff_sims/game={st_g['effective_sims_per_game']:.0f} | "
            f"avg_batch_M={avg_m:.0f} | D4_TT_hit={100.0 * st_g['tt_hit_rate']:.1f}% "
            f"({st_g['tt_hits']}/{st_g['tt_probes']}) | waves={st_g['gpu_waves']} | "
            f"reused_visits={st_g['reused_visits']}"
        )
