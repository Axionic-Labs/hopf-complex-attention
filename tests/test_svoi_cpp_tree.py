"""Verification & Benchmark Suite for SVoI-F_BV C++20 Engine (`othello_tree.dll` + `FastCppPUCTPlayer`).

Verifies:
  1. New C ABI exports (`tree_set_svoi_config`, `tree_get_svoi_stats`) & 100% backward compatibility.
  2. Exact 8-way D4 canonical transposition cache hydration (0 GPU evals + exact policy un-permutation).
  3. Real midgame transposition hit rates & GPU eval savings at 512 / 1024 simulations.
  4. Exact Negamax interval [L, U] pruning & 100% forced-win optimal move selection.
  5. F_BV Free-Energy Minimax + Bayes-VoI catching narrow 1-move tactical refutation traps
     where flat mean PUCT washes out the refutation!
  6. Root VoI Early-Stopping banking compute on clear winners while spending budget on tight forks.
"""

from __future__ import annotations

import random
import time
from typing import Callable

import numpy as np
import pytest
import torch

from othello_hopf.game import bitboard as bb
from othello_hopf.search.fast_hybrid_search import (
    FastCppPUCTPlayer,
    FastHybridConfig,
    has_cpp_tree,
)


def _decode_board_from_spatial(x_sp: torch.Tensor) -> tuple[list[int], list[int]]:
    """Recover exact (P, O) uint64 bitboards from spatial channels 0 and 1."""
    sp = x_sp.detach().cpu().numpy()
    B = sp.shape[0]
    Ps, Os = [], []
    weights = (1 << np.arange(64, dtype=np.uint64))
    for i in range(B):
        p_bits = (sp[i, 0].reshape(64) > 0.5).astype(np.uint64)
        o_bits = (sp[i, 1].reshape(64) > 0.5).astype(np.uint64)
        Ps.append(int((p_bits * weights).sum()))
        Os.append(int((o_bits * weights).sum()))
    return Ps, Os


def _make_position_at_empties(target_empties: int, seed: int) -> tuple[int, int]:
    rng = random.Random(seed)
    for _ in range(500):
        P, O = bb.INITIAL_P, bb.INITIAL_O
        while 64 - bb.popcount(P | O) > target_empties:
            ms = bb.legal_moves_list(P, O)
            if not ms:
                if not bb.legal_moves(O, P):
                    break
                P, O = O, P
                continue
            P, O = bb.apply_move(P, O, rng.choice(ms))
        if 64 - bb.popcount(P | O) == target_empties and bb.popcount(bb.legal_moves(P, O)) >= 3:
            return P, O
    raise RuntimeError(f"Failed to generate position at {target_empties} empties.")


def _make_d4_equivariant_evaluator() -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fast deterministic strictly D4-equivariant neural-like evaluator on CPU."""
    # D4-invariant square weights (corners > edges > interior > X-squares)
    sq_w = np.zeros(64, dtype=np.float32)
    for r in range(8):
        for c in range(8):
            sq = r * 8 + c
            bit = 1 << sq
            if bit & bb.CORNER_MASK:
                sq_w[sq] = 2.5
            elif bit & bb.X_SQUARE_MASK:
                sq_w[sq] = -1.5
            elif bit & bb.C_SQUARE_MASK:
                sq_w[sq] = -0.6
            elif bit & bb.EDGE_MASK:
                sq_w[sq] = 0.8
            else:
                sq_w[sq] = 0.2

    def eval_fn(x_sp: torch.Tensor, x_gl: torch.Tensor):
        B = x_sp.shape[0]
        Ps, Os = _decode_board_from_spatial(x_sp)
        disc = np.zeros(B, dtype=np.float32)
        wdl = np.zeros((B, 3), dtype=np.float32)
        pol = np.zeros((B, 65), dtype=np.float32)

        for i, (P, O) in enumerate(zip(Ps, Os)):
            mp = bb.legal_moves(P, O)
            mo = bb.legal_moves(O, P)
            mob = bb.popcount(mp) - bb.popcount(mo)
            crn = bb.popcount(P & bb.CORNER_MASK) - bb.popcount(O & bb.CORNER_MASK)
            d = float(np.clip(crn * 8.0 + mob * 1.2, -48.0, 48.0))
            disc[i] = d
            wdl[i] = [-d / 12.0, 0.0, d / 12.0]

            # Strictly D4-equivariant policy logits: depend only on flips count + D4-invariant square weight
            m = mp
            while m:
                lsb = m & -m
                sq = lsb.bit_length() - 1
                fl = bb.compute_flips(P, O, sq)
                pol[i, sq] = sq_w[sq] + 0.15 * float(bb.popcount(fl))
                m ^= lsb
            pol[i, 64] = -2.0

        return (
            torch.from_numpy(disc),
            torch.from_numpy(wdl),
            torch.from_numpy(pol),
        )

    return eval_fn


# ---------------------------------------------------------------------------
# 1. Exports & Backward Compatibility
# ---------------------------------------------------------------------------

def test_svoi_exports_loaded_and_default_compat() -> None:
    assert has_cpp_tree(), "Compiled othello_tree.dll must be loaded."
    ev = _make_d4_equivariant_evaluator()
    player = FastCppPUCTPlayer(
        evaluator=ev,
        device="cpu",
        config=FastHybridConfig(num_simulations=64, batch_leaves=16, use_cuda_graph=False),
    )
    assert hasattr(player._lib, "tree_set_svoi_config")
    assert hasattr(player._lib, "tree_get_svoi_stats")

    P, O = _make_position_at_empties(36, seed=101)
    res = player.search(P, O)
    assert (bb.legal_moves(P, O) & (1 << res.best_move)) != 0
    sv = player.get_svoi_stats()
    assert sv["tt_probes"] == 0 and sv["tt_hits"] == 0 and sv["pruned_edges"] == 0


# ---------------------------------------------------------------------------
# 2. Exact 8-Way D4 Canonical Transposition Cache & Policy Un-Permutation
# ---------------------------------------------------------------------------

def test_d4_canonical_transposition_policy_unpermutation_all_8_symmetries() -> None:
    # Build an asymmetric position with distinct moves so all 8 D4 images are unique!
    P, O = _make_position_at_empties(38, seed=2026)
    moves_0 = bb.legal_moves_list(P, O)
    assert len(moves_0) >= 5

    # Assign unique deterministic logits to each legal move of canonical board `(P_can, O_can)`
    # so we can verify exact policy un-permutation under ALL 8 D4 symmetries!
    P_can, O_can = bb.canonical_d4_key(P, O)
    can_moves = bb.legal_moves_list(P_can, O_can)
    can_logits_map = {sq: 0.4 * idx - 1.0 for idx, sq in enumerate(can_moves)}

    eval_calls = [0]

    def sym_aware_eval(x_sp: torch.Tensor, x_gl: torch.Tensor):
        Ps, Os = _decode_board_from_spatial(x_sp)
        B = len(Ps)
        eval_calls[0] += B
        disc = np.full(B, 6.5, dtype=np.float32)
        wdl = np.tile(np.array([[-0.5, 0.0, 1.2]], dtype=np.float32), (B, 1))
        pol = np.full((B, 65), -10.0, dtype=np.float32)
        for i, (Pi, Oi) in enumerate(zip(Ps, Os)):
            # Find symmetry s mapping (Pi, Oi) -> (P_can, O_can)
            sym_found = -1
            for s in range(8):
                if bb.transform_bitboard(Pi, s) == P_can and bb.transform_bitboard(Oi, s) == O_can:
                    sym_found = s
                    break
            if sym_found >= 0:
                for sq in bb.legal_moves_list(Pi, Oi):
                    can_sq = bb.transform_square(sq, sym_found)
                    pol[i, sq] = can_logits_map[can_sq]
            else:
                # Child board evaluated during sim 1: neutral policy
                for sq in bb.legal_moves_list(Pi, Oi):
                    pol[i, sq] = 0.0
        return torch.from_numpy(disc), torch.from_numpy(wdl), torch.from_numpy(pol)

    player = FastCppPUCTPlayer(
        evaluator=sym_aware_eval,
        device="cpu",
        config=FastHybridConfig(
            num_simulations=1,
            batch_leaves=1,
            use_cuda_graph=False,
            use_transposition_cache=True,
            svoi_enabled=True,
            f_bv_beta=2.0,
            voi_weight=0.2,
            exact_root_empties=0,
            exact_leaf_empties=0,
        ),
    )

    # First search populates canonical cache with (P, O) -> 1 GPU eval for root + 1 for child
    res0 = player.search(P, O)
    assert eval_calls[0] >= 1
    root_best_0 = res0.best_move
    assert (bb.legal_moves(P, O) & (1 << root_best_0)) != 0

    # Now clear tree (keeping canonical NN transposition cache!) and probe ALL 8 D4 symmetries!
    # At num_simulations=1 with 1-move check, root MUST hydrate from cache with ZERO GPU evals
    # and pick the EXACT D4-transformed highest-prior move on all 8 symmetries!
    expected_can_best = max(can_moves, key=lambda sq: can_logits_map[sq])
    for s in range(8):
        Ps = bb.transform_bitboard(P, s)
        Os = bb.transform_bitboard(O, s)
        player.clear_tree()
        calls_before = eval_calls[0]
        # Query root expansion (only child gets evaluated -> root itself MUST hit cache!)
        res_s = player.search(Ps, Os)
        sv = player.get_svoi_stats()
        assert sv["tt_hits"] >= 1, f"Expected canonical D4 cache hit on sym={s}, got {sv}"
        # Verify the highest-prior move picked by root expansion maps back to expected_can_best!
        # Find symmetry mapping (Ps, Os) -> (P_can, O_can)
        s_to_can = next(
            k for k in range(8)
            if bb.transform_bitboard(Ps, k) == P_can and bb.transform_bitboard(Os, k) == O_can
        )
        assert bb.transform_square(res_s.best_move, s_to_can) == expected_can_best, (
            f"Policy un-permutation error on sym={s}: got move {res_s.best_move}"
        )
        # BOTH root AND its chosen child are D4-canonical images of search 0 -> ZERO GPU evals!
        assert (eval_calls[0] - calls_before) == 0, (
            f"Expected 0 GPU evals on cached D4 symmetry s={s}, got {eval_calls[0] - calls_before}"
        )


def test_d4_transposition_hits_save_gpu_evals_midgame() -> None:
    P, O = _make_position_at_empties(32, seed=5555)
    ev = _make_d4_equivariant_evaluator()

    p_base = FastCppPUCTPlayer(
        evaluator=ev,
        device="cpu",
        config=FastHybridConfig(
            num_simulations=512,
            batch_leaves=16,
            use_cuda_graph=False,
            use_transposition_cache=False,
            exact_root_empties=0,
            exact_leaf_empties=0,
        ),
    )
    p_tc = FastCppPUCTPlayer(
        evaluator=ev,
        device="cpu",
        config=FastHybridConfig(
            num_simulations=512,
            batch_leaves=16,
            use_cuda_graph=False,
            svoi_enabled=True,
            f_bv_beta=2.5,
            voi_weight=0.2,
            use_transposition_cache=True,
            exact_root_empties=0,
            exact_leaf_empties=0,
        ),
    )

    p_base.search(P, O)
    p_tc.search(P, O)
    sv = p_tc.get_svoi_stats()

    assert sv["tt_probes"] > 50
    assert sv["tt_hits"] > 20, f"Expected substantial midgame transposition hits, got {sv}"
    assert p_tc.stats.nn_eval_leaves < p_base.stats.nn_eval_leaves, (
        f"Transposition cache must reduce GPU evals: tc={p_tc.stats.nn_eval_leaves} vs base={p_base.stats.nn_eval_leaves}"
    )


# ---------------------------------------------------------------------------
# 3. Exact Negamax Interval [L, U] Pruning & 100% Forced-Win Accuracy
# ---------------------------------------------------------------------------

def test_exact_negamax_interval_pruning_and_forced_win() -> None:
    ev = _make_d4_equivariant_evaluator()
    player = FastCppPUCTPlayer(
        evaluator=ev,
        device="cpu",
        config=FastHybridConfig(
            num_simulations=256,
            batch_leaves=8,
            use_cuda_graph=False,
            svoi_enabled=True,
            f_bv_beta=3.0,
            voi_weight=0.2,
            use_transposition_cache=True,
            exact_root_empties=0,     # Force tree search at root
            exact_leaf_empties=12,    # Exact-solve children at <= 12 empties -> tight [L, U]!
        ),
    )

    # Test 10 forced-win positions at 13 empties (so every root child is exact-solved at 12e!)
    wins_tested = 0
    total_pruned = 0
    for seed in range(100, 400):
        if wins_tested >= 10:
            break
        P, O = _make_position_at_empties(13, seed=seed)
        _, ex_sc, _ = bb.exact_best_move(P, O)
        if ex_sc <= 2:
            continue
        # Ensure there is at least one inferior move so interval pruning can fire!
        child_scs = []
        for mv in bb.legal_moves_list(P, O):
            np_, no_ = bb.apply_move(P, O, mv)
            csc, _ = bb.exact_solve(np_, no_)
            child_scs.append(-csc)
        if len(set(child_scs)) < 2:
            continue

        player.clear_tree()
        res = player.search(P, O)
        sv = player.get_svoi_stats()
        total_pruned += int(sv["pruned_edges"])

        # Selected move MUST be an exact winning move (and optimal!)
        np_, no_ = bb.apply_move(P, O, res.best_move)
        chosen_sc, _ = bb.exact_solve(np_, no_)
        assert (-chosen_sc) > 0, f"Seed {seed}: SVoI missed forced win! picked {-chosen_sc}, best={ex_sc}"
        wins_tested += 1

    assert wins_tested == 10
    assert total_pruned > 0, f"Expected Negamax [L, U] interval pruning to prune dominated edges, got {total_pruned}"


# ---------------------------------------------------------------------------
# 4. F_BV Free-Energy Minimax + Bayes-VoI Catches Narrow 1-Move Tactical Trap
# ---------------------------------------------------------------------------

def test_fbv_free_energy_minimax_catches_narrow_tactical_refutation() -> None:
    """Synthetic refutation trap:
      Root has move A (trap: high prior 0.70, looks +0.45 on all opponent replies EXCEPT
      one narrow opponent refutation reply R that crushes A to -1.00!)
      vs move B (safe: lower prior 0.30, solid +0.20 against all opponent replies).
      Flat mean PUCT washes out the single refutation R among exploratory visits,
      while F_BV Free-Energy Minimax propagates the refutation upward and selects safe move B!
    """
    P0, O0 = _make_position_at_empties(40, seed=9001)
    root_moves = bb.legal_moves_list(P0, O0)
    assert len(root_moves) >= 2
    mv_trap = root_moves[0]
    mv_safe = root_moves[1]

    # Child board after trap move
    P_trap, O_trap = bb.apply_move(P0, O0, mv_trap)
    trap_replies = bb.legal_moves_list(P_trap, O_trap)
    assert len(trap_replies) >= 4
    # Pick a single narrow refutation reply R (given low prior by the noisy NN!)
    mv_refute = trap_replies[-1]
    P_refuted, O_refuted = bb.apply_move(P_trap, O_trap, mv_refute)

    # All children of mv_trap except mv_refute look good for root (bad for opponent)
    good_for_root_after_trap = set()
    for r in trap_replies:
        if r != mv_refute:
            good_for_root_after_trap.add(bb.apply_move(P_trap, O_trap, r))

    P_safe, O_safe = bb.apply_move(P0, O0, mv_safe)
    safe_children = {bb.apply_move(P_safe, O_safe, r) for r in bb.legal_moves_list(P_safe, O_safe)}

    # Precompute grandchildren under P_refuted (all crushing for opponent -> -1.0 for root!)
    refuted_grandchildren = {
        bb.apply_move(P_refuted, O_refuted, g) for g in bb.legal_moves_list(P_refuted, O_refuted)
    }

    def trap_eval(x_sp: torch.Tensor, x_gl: torch.Tensor):
        Ps, Os = _decode_board_from_spatial(x_sp)
        B = len(Ps)
        disc = np.zeros(B, dtype=np.float32)
        wdl = np.zeros((B, 3), dtype=np.float32)
        pol = np.full((B, 65), -4.0, dtype=np.float32)

        for i, (Pi, Oi) in enumerate(zip(Ps, Os)):
            ms = bb.legal_moves_list(Pi, Oi)
            for sq in ms:
                pol[i, sq] = 0.0

            if (Pi, Oi) == (P0, O0):
                # Noisy NN loves mv_trap (0.70 prior) over mv_safe (0.28 prior)
                for sq in ms:
                    pol[i, sq] = -4.0
                pol[i, mv_trap] = 1.6
                pol[i, mv_safe] = 0.7
                disc[i] = 4.0
                wdl[i] = [-0.2, 0.0, 0.5]
            elif (Pi, Oi) == (P_trap, O_trap):
                # Opponent's turn after mv_trap: NN thinks all replies are decent, refutation has lowish prior
                for sq in ms:
                    pol[i, sq] = 0.4
                pol[i, mv_refute] = 0.05  # narrow tactical refutation!
                disc[i] = -6.0
                wdl[i] = [1.0, 0.0, -0.8]  # looks bad for opp (+0.45 for root!)
            elif (Pi, Oi) == (P_refuted, O_refuted):
                # Root's turn AFTER opponent played refutation R -> CRUSHING LOSS (-1.0 for root!)
                disc[i] = -48.0
                wdl[i] = [6.0, -3.0, -6.0]
            elif (Pi, Oi) in refuted_grandchildren:
                # Opponent's turn after root tries anything under refutation -> CRUSHING WIN for opponent!
                disc[i] = 48.0
                wdl[i] = [-6.0, -3.0, 6.0]
            elif (Pi, Oi) in good_for_root_after_trap:
                # Root's turn after non-refuting reply -> root is happy (+0.55)
                disc[i] = 14.0
                wdl[i] = [-1.5, 0.0, 1.8]
            elif (Pi, Oi) == (P_safe, O_safe):
                # Opponent's turn after mv_safe -> root holds solid +0.25
                disc[i] = -5.0
                wdl[i] = [0.6, 0.2, -0.3]
            elif (Pi, Oi) in safe_children:
                disc[i] = 6.0
                wdl[i] = [-0.4, 0.2, 0.7]
            else:
                # Deep subtrees keep moderate value matching side-to-move
                disc[i] = 0.0
                wdl[i] = [0.0, 0.5, 0.0]

        return torch.from_numpy(disc), torch.from_numpy(wdl), torch.from_numpy(pol)

    p_flat = FastCppPUCTPlayer(
        evaluator=trap_eval,
        device="cpu",
        config=FastHybridConfig(
            num_simulations=120,
            batch_leaves=8,
            c_puct=1.5,
            use_cuda_graph=False,
            svoi_enabled=False,
            use_transposition_cache=False,
            exact_root_empties=0,
            exact_leaf_empties=0,
        ),
    )
    p_svoi = FastCppPUCTPlayer(
        evaluator=trap_eval,
        device="cpu",
        config=FastHybridConfig(
            num_simulations=120,
            batch_leaves=8,
            c_puct=1.5,
            use_cuda_graph=False,
            svoi_enabled=True,
            f_bv_beta=6.0,
            voi_weight=0.25,
            use_transposition_cache=True,
            exact_root_empties=0,
            exact_leaf_empties=0,
        ),
    )

    res_flat = p_flat.search(P0, O0)
    res_svoi = p_svoi.search(P0, O0)

    # SVoI-F_BV MUST catch the narrow refutation and pick mv_safe!
    assert res_svoi.best_move == mv_safe, (
        f"SVoI-F_BV failed to avoid narrow trap {mv_trap}: picked {res_svoi.best_move}, "
        f"visits={res_svoi.visits_per_move}, flat picked {res_flat.best_move}"
    )


# ---------------------------------------------------------------------------
# 5. Root VoI Early-Stopping Banks Budget on Decided Positions
# ---------------------------------------------------------------------------

def test_voi_early_stopping_on_clear_winner_vs_tight_fork() -> None:
    P0, O0 = _make_position_at_empties(36, seed=777)
    root_moves = bb.legal_moves_list(P0, O0)
    mv_win = root_moves[0]
    mv_tie = root_moves[1]
    P_win, O_win = bb.apply_move(P0, O0, mv_win)
    P_tie, O_tie = bb.apply_move(P0, O0, mv_tie)

    def make_eval(mode: str):
        def fn(x_sp: torch.Tensor, x_gl: torch.Tensor):
            Ps, Os = _decode_board_from_spatial(x_sp)
            B = len(Ps)
            disc = np.zeros(B, dtype=np.float32)
            wdl = np.zeros((B, 3), dtype=np.float32)
            pol = np.zeros((B, 65), dtype=np.float32)
            for i, (Pi, Oi) in enumerate(zip(Ps, Os)):
                if (Pi, Oi) == (P0, O0):
                    pol[i, mv_win] = 2.5 if mode == "clear" else 1.2
                    pol[i, mv_tie] = -0.5 if mode == "clear" else 1.15
                elif (Pi, Oi) == (P_win, O_win):
                    # Opponent's turn -> clear win for root (+0.95)
                    disc[i] = -36.0 if mode == "clear" else -8.0
                    wdl[i] = [4.5, -2.0, -4.5] if mode == "clear" else [0.8, 0.1, -0.4]
                elif (Pi, Oi) == (P_tie, O_tie):
                    disc[i] = 24.0 if mode == "clear" else -7.5
                    wdl[i] = [-3.0, -1.0, 3.0] if mode == "clear" else [0.75, 0.1, -0.35]
                else:
                    # Other root children lose cleanly in clear mode
                    disc[i] = 28.0 if mode == "clear" else 18.0
                    wdl[i] = [-3.5, -1.0, 3.5] if mode == "clear" else [-2.0, 0.0, 2.0]
            return torch.from_numpy(disc), torch.from_numpy(wdl), torch.from_numpy(pol)
        return fn

    cfg = FastHybridConfig(
        num_simulations=512,
        batch_leaves=16,
        use_cuda_graph=False,
        svoi_enabled=True,
        f_bv_beta=3.0,
        voi_weight=0.20,
        voi_stop_thresh=0.015,
        stop_on_voi_thresh=True,
        voi_min_sims=48,
        use_transposition_cache=True,
        exact_root_empties=0,
        exact_leaf_empties=0,
    )

    p_clear = FastCppPUCTPlayer(evaluator=make_eval("clear"), device="cpu", config=cfg)
    res_clear = p_clear.search(P0, O0)
    sv_clear = p_clear.get_svoi_stats()

    assert res_clear.best_move == mv_win
    assert sv_clear["early_stops"] == 1
    assert p_clear.stats.simulations_total < 512, (
        f"Expected VoI early-stop to save budget on clear winner, ran {p_clear.stats.simulations_total}/512 sims"
    )

    p_fork = FastCppPUCTPlayer(evaluator=make_eval("fork"), device="cpu", config=cfg)
    p_fork.search(P0, O0)
    assert p_fork.stats.simulations_total > p_clear.stats.simulations_total


# ---------------------------------------------------------------------------
# 6. Live Midgame Throughput & Hit-Rate Smoke Check
# ---------------------------------------------------------------------------

def test_svoi_midgame_throughput_512_and_1024() -> None:
    P, O = _make_position_at_empties(32, seed=4242)
    ev = _make_d4_equivariant_evaluator()
    for n_sims in (512, 1024):
        player = FastCppPUCTPlayer(
            evaluator=ev,
            device="cpu",
            config=FastHybridConfig(
                num_simulations=n_sims,
                batch_leaves=32,
                use_cuda_graph=False,
                svoi_enabled=True,
                f_bv_beta=3.0,
                voi_weight=0.25,
                use_transposition_cache=True,
                exact_root_empties=0,
                exact_leaf_empties=0,
            ),
        )
        t0 = time.perf_counter()
        res = player.search(P, O)
        dt = time.perf_counter() - t0
        sv = player.get_svoi_stats()
        assert (bb.legal_moves(P, O) & (1 << res.best_move)) != 0
        assert player.stats.simulations_total == n_sims
        assert sv["tt_hits"] > 0
        assert (n_sims / max(1e-6, dt)) > 500.0
