"""Verification & RTX 4050 Throughput Suite for C++20 Arena Batched PUCT-MCTS (`FastCppPUCTPlayer`)."""

from __future__ import annotations

import ctypes
import random
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from othello_hopf.bench.cuda_graph_runner import CudaGraphEvaluator
from othello_hopf.game import bitboard as bb
from othello_hopf.game.features import extract_features_batch
from othello_hopf.models import HopfConfig, HopfOthelloNet
from othello_hopf.search.edax_bridge import CppPVSPlayer, play_paired_xot_match
from othello_hopf.search.fast_hybrid_search import (
    FastCppPUCTPlayer,
    FastHybridConfig,
    _TREE_LIB,
    has_cpp_tree,
    load_model_checkpoint,
)
from othello_hopf.search.mcts import BatchedPUCTPlayer, MCTSConfig, exact_disc_to_utility

ROOT_DIR = Path(__file__).resolve().parents[1]
HOPF_CKPT = ROOT_DIR / "runs" / "run002_local_5way" / "hopf_best.pt"
TRANS_CKPT = ROOT_DIR / "runs" / "run002_local_5way" / "transformer_best.pt"


def _brute_force_exact(P: int, O: int, prev_passed: bool = False) -> tuple[int, list[int]]:
    """Independent zero-TT pure-Python minimax oracle returning (exact_score, all_optimal_moves)."""
    if bb.popcount(P | O) == 64:
        return bb.terminal_score(P, O), [-1]
    moves = bb.legal_moves_list(P, O)
    if not moves:
        if prev_passed:
            return bb.terminal_score(P, O), [-1]
        sc, _ = _brute_force_exact(O, P, prev_passed=True)
        return -sc, [-1]
    best_sc = -65
    best_moves: list[int] = []
    for sq in moves:
        np_, no_ = bb.apply_move(P, O, sq)
        v = -_brute_force_exact(np_, no_, prev_passed=False)[0]
        if v > best_sc:
            best_sc = v
            best_moves = [sq]
        elif v == best_sc:
            best_moves.append(sq)
    return best_sc, best_moves


def _gen_position(target_empties: int, seed: int) -> tuple[int, int]:
    rng = random.Random(seed)
    for _ in range(500):
        P, O = bb.INITIAL_P, bb.INITIAL_O
        while 64 - bb.popcount(P | O) > target_empties:
            moves = bb.legal_moves_list(P, O)
            if not moves:
                if not bb.legal_moves_list(O, P):
                    break
                P, O = O, P
                continue
            P, O = bb.apply_move(P, O, rng.choice(moves))
        if 64 - bb.popcount(P | O) == target_empties and bb.legal_moves(P, O):
            return P, O
    raise RuntimeError(f"Failed to generate position with {target_empties} empties.")


# ---------------------------------------------------------------------------
# 1. Native Library Load, Zero-Copy Feature Extraction Parity & Legality Tests
# ---------------------------------------------------------------------------

def test_tree_dll_loads_and_feature_extraction_is_bit_exact():
    """Verify `othello_tree.dll` loads cleanly and its L1-LUT feature extraction matches `features.py`."""
    assert has_cpp_tree() and _TREE_LIB is not None

    handle = _TREE_LIB.tree_create(18)
    assert handle
    try:
        sp_buf = np.empty((1, 15, 8, 8), dtype=np.float32)
        gl_buf = np.empty((1, 6), dtype=np.float32)
        for seed in range(15):
            P, O = _gen_position(30 - seed, seed=700 + seed)
            solved = _TREE_LIB.tree_begin_search(
                handle, P, O, 16, 8, 0, 0, 1.5, 0.25, 0.35, 1.0, 0.3, 0.0, 42
            )
            if solved != 0:
                continue
            n = _TREE_LIB.tree_collect_wave(
                handle,
                sp_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                gl_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                1,
            )
            assert n == 1
            ref_sp, ref_gl = extract_features_batch([P], [O])
            assert np.array_equal(sp_buf, ref_sp), f"Spatial feature mismatch on seed={seed}"
            assert np.allclose(gl_buf, ref_gl, atol=1e-7), f"Global feature mismatch on seed={seed}"
    finally:
        _TREE_LIB.tree_destroy(handle)


def test_legality_forced_pass_and_double_pass_semantics():
    """Verify 100% legal moves, forced pass, single move, and terminal double-pass handling."""
    torch.manual_seed(11)
    model = HopfOthelloNet(HopfConfig(spinor_channels=4, num_stages=1, stage_hidden=16)).eval()
    player = FastCppPUCTPlayer(
        model=model,
        config=FastHybridConfig(
            num_simulations=32,
            batch_leaves=8,
            exact_root_empties=0,
            exact_leaf_empties=0,
            use_cuda_graph=False,
        ),
        device="cpu",
        seed=123,
    )
    try:
        # 1. Forced pass (empties at a1, b1; P only at c1 -> P has 0 moves, O has b1)
        P_pass = 1 << 2
        O_pass = bb.MASK64 ^ ((1 << 0) | (1 << 1) | P_pass)
        assert bb.legal_moves(P_pass, O_pass) == 0 and bb.legal_moves(O_pass, P_pass) != 0
        res_pass = player.search(P_pass, O_pass)
        assert res_pass.best_move == -1
        assert abs(float(res_pass.visit_policy_65[64]) - 1.0) < 1e-6

        # 2. Early double-pass terminal (6 empties, P has all remaining 58 discs -> +64)
        P_term = bb.MASK64 ^ ((1 << 0) | (1 << 1) | (1 << 7) | (1 << 56) | (1 << 62) | (1 << 63))
        res_term = player.search(P_term, 0)
        assert res_term.best_move == -1
        assert res_term.exact_solved is True
        assert res_term.root_disc_est == 64.0

        # 3. Midgame legality + Dirichlet noise + temperature sampling across 10 random positions
        for i in range(10):
            P, O = _gen_position(40 - i * 2, seed=200 + i)
            legal = set(bb.legal_moves_list(P, O))
            res = player.search(P, O, temperature=0.5 if i % 2 else 0.0, add_noise=(i % 2 == 1))
            assert res.best_move in legal, f"Illegal move {res.best_move} not in {legal}"
            assert abs(float(res.visit_policy_65.sum()) - 1.0) < 1e-5
            # Zero probability mass on illegal squares
            for sq in range(64):
                if sq not in legal:
                    assert float(res.visit_policy_65[sq]) == 0.0
    finally:
        player.close()


# ---------------------------------------------------------------------------
# 2. 100% Exact Root & Leaf Endgame Verification vs Brute-Force Minimax
# ---------------------------------------------------------------------------

def test_exact_root_and_leaf_endgame_accuracy_8_and_10_empties():
    """Verify 100% exact root solving on 8-empty & 10-empty boards AND exact leaf caching in-tree."""
    torch.manual_seed(5)
    model = HopfOthelloNet(HopfConfig(spinor_channels=4, num_stages=1, stage_hidden=16)).eval()

    # A. Root exact solving on 8-empty (vs brute-force) and 10-empty (vs othello_core exact_solve)
    player_root = FastCppPUCTPlayer(
        model=model,
        config=FastHybridConfig(
            num_simulations=32,
            batch_leaves=8,
            exact_root_empties=10,
            exact_leaf_empties=10,
            use_cuda_graph=False,
        ),
        device="cpu",
    )
    try:
        for i in range(12):
            P, O = _gen_position(8, seed=8100 + i)
            ref_sc, ref_mvs = _brute_force_exact(P, O)
            res = player_root.search(P, O)
            assert res.exact_solved is True
            assert res.best_move in ref_mvs, f"8-empty i={i}: {res.best_move} not in {ref_mvs}"
            assert int(round(res.root_disc_est)) == ref_sc, f"8-empty i={i}: {res.root_disc_est} != {ref_sc}"
            assert abs(res.root_q - exact_disc_to_utility(ref_sc, player_root.cfg.score_weight)) < 1e-5
            assert player_root.stats.nn_eval_leaves == 0

        for i in range(6):
            P, O = _gen_position(10, seed=10100 + i)
            ref_sc, _ = bb.exact_solve(P, O)
            mv_ex, sc_ex, _ = player_root.exact_best_move(P, O)
            res = player_root.search(P, O)
            assert res.exact_solved is True
            assert sc_ex == ref_sc and int(round(res.root_disc_est)) == ref_sc
            assert res.best_move == mv_ex
            # Confirm chosen move preserves exact minimax value
            np_, no_ = bb.apply_move(P, O, res.best_move)
            child_sc, _ = bb.exact_solve(np_, no_)
            assert -child_sc == ref_sc
    finally:
        player_root.close()

    # B. Leaf exact solving & caching: root at 9 empties (exact_root=0, exact_leaf=8 -> ALL depth-1 leaves solved exactly!)
    player_leaf = FastCppPUCTPlayer(
        model=model,
        config=FastHybridConfig(
            num_simulations=64,
            batch_leaves=8,
            exact_root_empties=0,
            exact_leaf_empties=8,
            c_puct=1.5,
            use_cuda_graph=False,
        ),
        device="cpu",
    )
    try:
        P, O = _gen_position(9, seed=9200)
        ref_sc, ref_mvs = _brute_force_exact(P, O)
        res = player_leaf.search(P, O)
        assert res.exact_solved is False  # root was NOT solved directly; leaves were!
        assert player_leaf.stats.exact_endgame_calls > 0
        assert player_leaf.stats.exact_cache_hits > 0
        # Only root needed NN eval (1 leaf!); all depth-1 children hit exact solver with 0 NN calls!
        assert player_leaf.stats.nn_eval_leaves == 1
        assert res.best_move in ref_mvs, f"9-empty leaf-exact search chose {res.best_move}, optimal={ref_mvs}"
        assert abs(res.root_disc_est - ref_sc) < 0.05
    finally:
        player_leaf.close()


# ---------------------------------------------------------------------------
# 3. `play_paired_xot_match` End-to-End Compatibility Check
# ---------------------------------------------------------------------------

def test_play_paired_xot_match_compatibility():
    """Verify `FastCppPUCTPlayer` plugs directly into `play_paired_xot_match` vs `CppPVSPlayer`."""
    torch.manual_seed(99)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HopfOthelloNet(HopfConfig(spinor_channels=4, num_stages=1, stage_hidden=16)).to(device).eval()
    fast_p = FastCppPUCTPlayer(
        model=model,
        config=FastHybridConfig(
            num_simulations=24,
            batch_leaves=8,
            exact_root_empties=12,
            exact_leaf_empties=10,
            use_cuda_graph=(device == "cuda"),
        ),
        name="FastCppPUCT-Smoke",
        device=device,
    )
    opp = CppPVSPlayer(depth=1, exact_empties=8, name="CppPVS-d1")
    try:
        match = play_paired_xot_match(fast_p, opp, num_openings=2, seed=42)
        assert match.total_games == 4
        assert fast_p.stats.positions_searched > 0
    finally:
        fast_p.close()


# ---------------------------------------------------------------------------
# 4. Live RTX 4050 `sims/sec` Benchmark: FastCppPUCTPlayer vs Python BatchedPUCTPlayer
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for live sims/sec benchmark")
def test_live_rtx4050_sims_per_sec_speedup_vs_python_mcts():
    """Benchmark FastCppPUCTPlayer (C++20 Arena + CUDAGraph) vs Python BatchedPUCTPlayer
    on real Run 002 checkpoints (`hopf_best.pt` and `transformer_best.pt`)."""
    if not HOPF_CKPT.exists() or not TRANS_CKPT.exists():
        pytest.skip("Run 002 checkpoints not found under runs/run002_local_5way/.")

    device = torch.device("cuda")
    # 4 midgame XOT-like positions (~38-46 empties: pure neural MCTS waves, zero exact shortcuts)
    positions = [_gen_position(44 - i * 2, seed=4050 + i) for i in range(4)]
    num_sims = 256
    batch_leaves = 32

    summary = []
    for label, ckpt_path in (("HopfV3", HOPF_CKPT), ("RoPETransformer", TRANS_CKPT)):
        model, _ = load_model_checkpoint(ckpt_path, device=device)
        buckets = (1, 8, 16, 32, 64)

        # 1. Python BatchedPUCTPlayer (eager BF16 baseline, matching Run 002)
        py_eager = BatchedPUCTPlayer(
            model=model,
            config=MCTSConfig(
                num_simulations=num_sims,
                batch_leaves=batch_leaves,
                exact_endgame_empties=0,
                use_amp=True,
            ),
            name=f"PyEager-{label}",
            device=device,
        )
        py_eager.search(*positions[0])
        py_eager.reset_stats()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for P, O in positions:
            py_eager.search(P, O)
        torch.cuda.synchronize(device)
        py_eager_sps = (num_sims * len(positions)) / (time.perf_counter() - t0)

        # 2. Python BatchedPUCTPlayer + CudaGraphEvaluator (apples-to-apples GPU backend)
        cg_eval_py = CudaGraphEvaluator(
            model,
            buckets=buckets,
            use_amp=True,
            precapture=True,
            clone_outputs=True,
        )
        py_cg = BatchedPUCTPlayer(
            model=model,
            evaluator=cg_eval_py,
            config=MCTSConfig(
                num_simulations=num_sims,
                batch_leaves=batch_leaves,
                exact_endgame_empties=0,
                use_amp=True,
            ),
            name=f"PyCG-{label}",
            device=device,
        )
        py_cg.search(*positions[0])
        py_cg.reset_stats()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for P, O in positions:
            py_cg.search(P, O)
        torch.cuda.synchronize(device)
        py_cg_sps = (num_sims * len(positions)) / (time.perf_counter() - t0)

        # 3. C++20 Arena FastCppPUCTPlayer (zero-copy pinned bridge + fused-pack CudaGraphEvaluator)
        cpp_player = FastCppPUCTPlayer(
            model=model,
            config=FastHybridConfig(
                num_simulations=num_sims,
                batch_leaves=batch_leaves,
                exact_root_empties=0,
                exact_leaf_empties=0,
                use_amp=True,
                use_cuda_graph=True,
                cuda_graph_buckets=buckets,
            ),
            name=f"CppCG-{label}",
            device=device,
        )
        try:
            # Warmup captures all needed buckets
            cpp_player.search(*positions[0])
            cpp_player.reset_stats()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for P, O in positions:
                res = cpp_player.search(P, O)
                assert (bb.legal_moves(P, O) & (1 << res.best_move)) != 0
            torch.cuda.synchronize(device)
            cpp_sps = (num_sims * len(positions)) / (time.perf_counter() - t0)
            sp_vs_eager = cpp_sps / max(1e-9, py_eager_sps)
            sp_vs_pycg = cpp_sps / max(1e-9, py_cg_sps)
            summary.append(
                f"{label}: Py-Eager={py_eager_sps:,.1f}/s | Py-CG={py_cg_sps:,.1f}/s | "
                f"C++20-CG={cpp_sps:,.1f}/s ({sp_vs_eager:.2f}x vs eager, {sp_vs_pycg:.2f}x vs Py-CG)"
            )
            assert cpp_sps > py_cg_sps, f"Expected C++20 > Py-CG on {label}: {cpp_sps:.1f} vs {py_cg_sps:.1f}"
        finally:
            cpp_player.close()

    print("\n[Live RTX 4050 MCTS Speedup @ 256 sims, batch_leaves=32]\n  " + "\n  ".join(summary))
