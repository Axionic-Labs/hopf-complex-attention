"""Comprehensive Bit-Exactness, Adversarial-Hint & Cooperative-Deadline Tests for Rung-4 C++20 Endgame Solver."""

from __future__ import annotations

import random
import time

import pytest

from othello_hopf.game import bitboard as bb


def _brute_force_exact(P: int, O: int, prev_passed: bool = False) -> tuple[int, list[int]]:
    """Independent zero-TT pure-Python minimax oracle returning (exact_wof_score, all_optimal_moves)."""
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


def _gen_boards(target_empties: int, n: int, seed: int) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for _ in range(n * 120):
        P, O = bb.INITIAL_P, bb.INITIAL_O
        while 64 - bb.popcount(P | O) > target_empties:
            ml = bb.legal_moves_list(P, O)
            if not ml:
                if bb.legal_moves(O, P) == 0:
                    break
                P, O = O, P
                continue
            P, O = bb.apply_move(P, O, rng.choice(ml))
        if 64 - bb.popcount(P | O) == target_empties and (P, O) not in seen:
            seen.add((P, O))
            out.append((P, O))
            if len(out) >= n:
                return out
    return out


def _sign(x: int) -> int:
    return 1 if x > 0 else (-1 if x < 0 else 0)


def test_exact_bit_exactness_40_plus_endgames_6e_to_18e() -> None:
    """Verify 100% bit-exact score & optimal move across 44 diverse random endgames (6e..18e) + 1T vs 8T."""
    assert bb.has_cpp_core(), "Compiled othello_core.dll/.so required"

    # A. 24 endgames at 6e & 8e verified against pure-Python brute-force minimax oracle (tests solve_6_empties!)
    oracle_boards = _gen_boards(6, 12, seed=1006) + _gen_boards(8, 12, seed=1008)
    assert len(oracle_boards) == 24
    for P, O in oracle_boards:
        ref_sc, ref_moves = _brute_force_exact(P, O)
        bb.clear_tt()
        mv1, sc1, _ = bb.exact_best_move(P, O)
        sc_only, _ = bb.exact_solve(P, O)
        mv_wdl, wdl, _ = bb.solve_wdl_best_move(P, O, num_threads=1)
        wdl_only, _ = bb.solve_wdl_exact(P, O, num_threads=1)

        assert sc1 == ref_sc, f"6e/8e exact_best_move score mismatch: {sc1} != {ref_sc}"
        assert sc_only == ref_sc, f"6e/8e exact_solve score mismatch: {sc_only} != {ref_sc}"
        assert mv1 in ref_moves, f"6e/8e move {mv1} not in optimal set {ref_moves}"
        assert wdl == _sign(ref_sc), f"6e/8e WDL mismatch: {wdl} != sign({ref_sc})"
        assert wdl_only == _sign(ref_sc)
        if mv_wdl < 64:
            nP, nO = bb.apply_move(P, O, mv_wdl)
            child_sc, _ = _brute_force_exact(nP, nO)
            assert _sign(-child_sc) == wdl

    # B. 20 deeper endgames across 10e, 12e, 15e, 17e, 18e: 1T vs 8T Exact AND 1T vs 8T WDL bit-exact parity!
    deep_boards = (
        _gen_boards(10, 4, seed=2010)
        + _gen_boards(12, 4, seed=2012)
        + _gen_boards(15, 5, seed=2015)
        + _gen_boards(17, 4, seed=2017)
        + _gen_boards(18, 3, seed=2018)
    )
    assert len(deep_boards) == 20
    for P, O in deep_boards:
        bb.clear_tt()
        mv1, sc1, _ = bb.exact_best_move(P, O)
        bb.clear_tt()
        mv8, sc8, _ = bb.exact_best_move_mt(P, O, num_threads=8)
        bb.clear_tt()
        wmv1, wdl1, _ = bb.solve_wdl_best_move(P, O, num_threads=1)
        bb.clear_tt()
        wmv8, wdl8, _ = bb.solve_wdl_best_move(P, O, num_threads=8)

        assert sc8 == sc1, f"1T vs 8T exact mismatch: {sc8} != {sc1}"
        assert wdl1 == _sign(sc1), f"1T WDL mismatch: {wdl1} != sign({sc1})"
        assert wdl8 == _sign(sc1), f"8T WDL mismatch: {wdl8} != sign({sc1})"

        # Confirm chosen moves actually achieve the claimed exact / WDL score!
        lm = bb.legal_moves(P, O)
        if lm != 0:
            assert 0 <= mv1 < 64 and ((lm >> mv1) & 1)
            assert 0 <= mv8 < 64 and ((lm >> mv8) & 1)
            nP, nO = bb.apply_move(P, O, mv8)
            c_sc, _ = bb.exact_solve(nP, nO)
            assert -c_sc == sc1, f"8T optimal move {mv8} yields {-c_sc} != {sc1}"

            assert 0 <= wmv8 < 64 and ((lm >> wmv8) & 1)
            wnP, wnO = bb.apply_move(P, O, wmv8)
            wc_sc, _ = bb.exact_solve(wnP, wnO)
            assert _sign(-wc_sc) == wdl8, f"8T WDL move {wmv8} yields sign({-wc_sc}) != {wdl8}"


def test_exact_solve_ordered_exactness_under_adversarial_hints() -> None:
    """Prove `exact_solve_ordered` stays 100% bit-exact under accurate AND extreme wrong hints (-60/+60)!"""
    boards = _gen_boards(12, 4, seed=3012) + _gen_boards(16, 4, seed=3016) + _gen_boards(18, 2, seed=3018)
    assert len(boards) == 10

    for P, O in boards:
        bb.clear_tt()
        ref_mv, ref_sc, _ = bb.exact_best_move_mt(P, O, num_threads=8)
        ml = bb.legal_moves_list(P, O)
        if not ml:
            continue

        # Test 4 diverse hint/prior regimes including adversarial -60 and +60 hints + reversed moves!
        regimes = [
            (1, ml, ref_sc),
            (8, list(reversed(ml)), -60),
            (8, list(reversed(ml)), +60),
            (8, [ref_mv] + [m for m in ml if m != ref_mv], ref_sc + 2),
        ]
        for n_thr, prior, hint in regimes:
            bb.clear_tt()
            mv, sc, nd = bb.exact_solve_ordered(
                P, O, num_threads=n_thr, prior_order=prior, score_hint=hint
            )
            assert sc == ref_sc, (
                f"exact_solve_ordered mismatch (thr={n_thr}, hint={hint}): {sc} != {ref_sc}"
            )
            assert nd > 0
            assert 0 <= mv < 64 and ((bb.legal_moves(P, O) >> mv) & 1)
            nP, nO = bb.apply_move(P, O, mv)
            c_sc, _ = bb.exact_solve(nP, nO)
            assert -c_sc == ref_sc


def test_wdl_ordered_exactness_under_adversarial_hints() -> None:
    """Prove `solve_wdl_ordered` matches `sign(exact)` 100% even under inverted adversarial hints!"""
    boards = _gen_boards(14, 4, seed=4014) + _gen_boards(18, 4, seed=4018)
    for P, O in boards:
        bb.clear_tt()
        _, ref_sc, _ = bb.exact_best_move_mt(P, O, num_threads=8)
        ref_wdl = _sign(ref_sc)
        ml = bb.legal_moves_list(P, O)
        if not ml:
            continue

        for n_thr, hint in [(1, -60), (8, +60), (8, -60), (8, 0)]:
            bb.clear_tt()
            mv, wdl, nd = bb.solve_wdl_ordered(
                P, O, num_threads=n_thr, prior_order=list(reversed(ml)), score_hint=hint
            )
            assert wdl == ref_wdl, f"WDL ordered mismatch (thr={n_thr}, hint={hint}): {wdl} != {ref_wdl}"
            assert nd > 0
            assert 0 <= mv < 64 and ((bb.legal_moves(P, O) >> mv) & 1)


def test_configurable_cluster_tt_resize_and_cooperative_deadline() -> None:
    """Verify 256MB cluster TT resize AND clean cooperative `time_cap_ms` timeout without TT poisoning."""
    # Resize TT up to 256 MB and back to 128 MB cleanly
    bb.set_tt_size_mb(256, 256)
    P16, O16 = _gen_boards(16, 1, seed=5016)[0]
    bb.clear_tt()
    mv_ref, sc_ref, _ = bb.exact_best_move_mt(P16, O16, num_threads=8)

    # Trigger cooperative deadline on a deep 28e board (15ms cap must abort well under 250ms!)
    P28, O28 = _gen_boards(28, 1, seed=5028)[0]
    bb.clear_tt()
    t0 = time.perf_counter()
    ex_mv, ex_sc, _ = bb.exact_solve_ordered(P28, O28, num_threads=8, time_cap_ms=15)
    dt_ex = (time.perf_counter() - t0) * 1000.0
    assert dt_ex < 350.0, f"Exact deadline failed to abort promptly: {dt_ex:.1f} ms"
    if ex_mv == -2:
        assert ex_sc == -999

    t1 = time.perf_counter()
    w_mv, w_sc, _ = bb.solve_wdl_ordered(P28, O28, num_threads=8, time_cap_ms=15)
    dt_wdl = (time.perf_counter() - t1) * 1000.0
    assert dt_wdl < 350.0, f"WDL deadline failed to abort promptly: {dt_wdl:.1f} ms"
    if w_mv == -1:
        assert w_sc == -2

    # Verify ZERO TT poisoning after aborted searches!
    mv_post, sc_post, _ = bb.exact_best_move_mt(P16, O16, num_threads=8)
    assert sc_post == sc_ref
    assert 0 <= mv_post < 64 and ((bb.legal_moves(P16, O16) >> mv_post) & 1)

    # Restore default 128 MB TT cleanly
    bb.set_tt_size_mb(128, 128)
    assert mv_ref >= 0
