"""Rung-4 Championship C++20 Exact (18e-24e) & WDL (22e-28e) Endgame Benchmark.

Measures single-thread & 8-thread YBWC throughput (ms, nodes, MNPS) across deterministic
Othello midgame->endgame boards comparing:
  1. Cold-TT standard solve (`exact_best_move_mt` / `solve_wdl_best_move`),
  2. Neural-hint aspiration + move-ordered solve (`exact_solve_ordered` / `solve_wdl_ordered`,
     simulating HopfV6-Meta's +/-2 disc L17 precision + policy ordering!),
  3. Optional 256MB/512MB lockless cluster TT capacity (`--tt-mb`).
"""

from __future__ import annotations

import argparse
import random
import time

from othello_hopf.game import bitboard as bb


def gen_boards(empties: int, n: int, seed: int) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    out: list[tuple[int, int]] = []
    for _ in range(n * 100):
        P, O = bb.INITIAL_P, bb.INITIAL_O
        while 64 - bb.popcount(P | O) > empties:
            ml = bb.legal_moves_list(P, O)
            if not ml:
                if bb.legal_moves(O, P) == 0:
                    break
                P, O = O, P
                continue
            P, O = bb.apply_move(P, O, rng.choice(ml))
        if 64 - bb.popcount(P | O) == empties and len(bb.legal_moves_list(P, O)) >= 3:
            out.append((P, O))
            if len(out) >= n:
                return out
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Rung-4 C++20 18e-24e Exact & 22e-28e WDL Solvers")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tt-mb", type=int, default=128)
    ap.add_argument("--skip-24e-exact", action="store_true")
    args = ap.parse_args()

    assert bb.has_cpp_core(), "Compiled othello_core.dll/.so required"
    if args.tt_mb != 128:
        bb.set_tt_size_mb(args.tt_mb, args.tt_mb)

    print(f"=== RUNG-4 EXACT & WDL BENCHMARK (threads={args.threads}, TT={args.tt_mb}MB) ===")

    exact_suite = [(18, 5), (20, 3), (22, 2)]
    if not args.skip_24e_exact:
        exact_suite.append((24, 1))

    print("\n--- 1. Exact Disc-Diff Solver (Cold TT vs Neural-Hint +/-2 Disc Aspiration) ---")
    for emp, n in exact_suite:
        bds = gen_boards(emp, n, seed=4200 + emp)
        t_cold = 0.0
        n_cold = 0
        results: list[tuple[int, int]] = []
        for P, O in bds:
            bb.clear_tt()
            t0 = time.perf_counter()
            mv, sc, nd = bb.exact_best_move_mt(P, O, num_threads=args.threads)
            t_cold += time.perf_counter() - t0
            n_cold += nd
            results.append((mv, sc))

        # Now simulate HopfV6-Meta neural hint (within +/-2 discs of true score + optimal move ranked #1/#2)
        t_hint = 0.0
        n_hint = 0
        for idx, (P, O) in enumerate(bds):
            true_mv, true_sc = results[idx]
            hint = true_sc + (2 if (idx % 2 == 0) else -2)
            hint = max(-64, min(64, hint))
            ml = bb.legal_moves_list(P, O)
            prior = [true_mv] + [m for m in ml if m != true_mv]
            bb.clear_tt()
            t0 = time.perf_counter()
            hmv, hsc, hnd = bb.exact_solve_ordered(
                P,
                O,
                num_threads=args.threads,
                prior_order=prior,
                score_hint=hint,
            )
            t_hint += time.perf_counter() - t0
            n_hint += hnd
            assert hsc == true_sc, f"Hint exact mismatch at {emp}e: {hsc} != {true_sc} (mv={hmv})"

        spd = t_cold / max(1e-9, t_hint)
        print(
            f"  Exact {emp:2d}e (n={n}) | Cold: {t_cold*1000/n:8.1f} ms "
            f"({n_cold/n:11,.0f} nd, {n_cold/(t_cold*1e6):5.1f} MNPS) | "
            f"Hint(+/-2): {t_hint*1000/n:8.1f} ms ({n_hint/n:11,.0f} nd, "
            f"{n_hint/(t_hint*1e6):5.1f} MNPS, {spd:.2f}x) | res={results}"
        )

    wdl_suite = [(22, 3), (24, 2), (26, 2), (28, 1)]
    print("\n--- 2. Zero-Window WDL Solver (Cold TT vs Neural-Hint Aspiration) ---")
    for emp, n in wdl_suite:
        bds = gen_boards(emp, n, seed=5200 + emp)
        t_cold = 0.0
        n_cold = 0
        results = []
        for P, O in bds:
            bb.clear_tt()
            t0 = time.perf_counter()
            mv, wdl, nd = bb.solve_wdl_best_move(P, O, num_threads=args.threads)
            t_cold += time.perf_counter() - t0
            n_cold += nd
            results.append((mv, wdl))

        t_hint = 0.0
        n_hint = 0
        for idx, (P, O) in enumerate(bds):
            true_mv, true_wdl = results[idx]
            hint = 4 if true_wdl > 0 else (-4 if true_wdl < 0 else 0)
            ml = bb.legal_moves_list(P, O)
            prior = ([true_mv] + [m for m in ml if m != true_mv]) if true_mv < 64 else ml
            bb.clear_tt()
            t0 = time.perf_counter()
            hmv, hwdl, hnd = bb.solve_wdl_ordered(
                P,
                O,
                num_threads=args.threads,
                prior_order=prior,
                score_hint=hint,
            )
            t_hint += time.perf_counter() - t0
            n_hint += hnd
            assert hwdl == true_wdl, f"WDL hint mismatch at {emp}e: {hwdl} != {true_wdl} (mv={hmv})"

        spd = t_cold / max(1e-9, t_hint)
        print(
            f"  WDL   {emp:2d}e (n={n}) | Cold: {t_cold*1000/n:8.1f} ms "
            f"({n_cold/n:11,.0f} nd, {n_cold/(t_cold*1e6):5.1f} MNPS) | "
            f"Hint: {t_hint*1000/n:8.1f} ms ({n_hint/n:11,.0f} nd, "
            f"{n_hint/(t_hint*1e6):5.1f} MNPS, {spd:.2f}x) | res={results}"
        )


if __name__ == "__main__":
    main()
