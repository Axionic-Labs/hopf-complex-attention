#!/usr/bin/env python3
"""Tier-3 Championship Exact Endgame Solver Benchmark (`16e / 18e / 20e / 22e / 24e+`).

Measures cold-TT single-thread (`oth_exact_best_move`) and multi-threaded YBWC
(`oth_exact_best_move_mt`) exact solve latency, nodes/sec (MNPS), parallel speedup,
and 100% bit-exact score & optimal-move agreement across realistic Othello positions.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from othello_hopf.game import bitboard as bb


def _load_core_lib() -> ctypes.CDLL:
    lib = bb._CPP_LIB
    if lib is None:
        raise RuntimeError("othello_core C++20 library is not loaded. Run `python scripts/build_cpp.py`.")
    u64 = ctypes.c_uint64
    u64p = ctypes.POINTER(ctypes.c_uint64)
    ip = ctypes.POINTER(ctypes.c_int)
    lib.oth_clear_tt.argtypes = []
    lib.oth_exact_best_move.argtypes = [u64, u64, ip, u64p]
    lib.oth_exact_best_move.restype = ctypes.c_int
    lib.oth_exact_best_move_mt.argtypes = [u64, u64, ctypes.c_int, ip, u64p]
    lib.oth_exact_best_move_mt.restype = ctypes.c_int
    lib.oth_exact_solve.argtypes = [u64, u64, u64p]
    lib.oth_exact_solve.restype = ctypes.c_int
    return lib


def collect_endgame_positions(
    empties_list: list[int],
    counts: dict[int, int],
    seed: int = 2027,
) -> dict[int, list[tuple[int, int]]]:
    """Deterministically collect realistic diverse Othello endgame positions (D4-deduplicated)."""
    rng = random.Random(seed)
    by_emp: dict[int, list[tuple[int, int]]] = {e: [] for e in empties_list}
    seen: set[tuple[int, int]] = set()
    max_games = 600

    for _ in range(max_games):
        if all(len(by_emp[e]) >= counts[e] for e in empties_list):
            break
        P, O = bb.INITIAL_P, bb.INITIAL_O
        for _step in range(64):
            ml = bb.legal_moves_list(P, O)
            if not ml:
                if bb.legal_moves(O, P) == 0:
                    break
                P, O = O, P
                continue
            emp = 64 - (P | O).bit_count()
            if emp in by_emp and len(by_emp[emp]) < counts[emp] and len(ml) >= 4:
                key = bb.canonical_d4_key(P, O)
                if key not in seen:
                    seen.add(key)
                    by_emp[emp].append((P, O))
            # Realistic depth-2 playout with 30% opening/midgame exploration
            if rng.random() < 0.30:
                sq = rng.choice(ml)
            else:
                sq, _, _ = bb.search_best_move(P, O, depth=2, exact_empties=0)
                if sq < 0:
                    sq = rng.choice(ml)
            P, O = bb.apply_move(P, O, sq)
    return by_emp


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark C++20 Tier-3 Exact Endgame Solver (16e-24e+).")
    parser.add_argument("--empties", type=int, nargs="+", default=[16, 18, 20, 22, 24])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--skip-1t-above", type=int, default=24, help="Skip 1T solve when empties > this value.")
    parser.add_argument("--n16", type=int, default=8)
    parser.add_argument("--n18", type=int, default=6)
    parser.add_argument("--n20", type=int, default=4)
    parser.add_argument("--n22", type=int, default=3)
    parser.add_argument("--n24", type=int, default=2)
    parser.add_argument("--n-other", type=int, default=2)
    parser.add_argument("--json-out", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    lib = _load_core_lib()

    default_counts = {16: args.n16, 18: args.n18, 20: args.n20, 22: args.n22, 24: args.n24}
    counts = {e: default_counts.get(e, args.n_other) for e in args.empties}

    by_emp = collect_endgame_positions(args.empties, counts, seed=args.seed)

    def solve_1t(P: int, O: int) -> tuple[int, int, int, float]:
        sc = ctypes.c_int(0)
        nd = ctypes.c_uint64(0)
        t0 = time.perf_counter()
        sq = int(lib.oth_exact_best_move(P, O, ctypes.byref(sc), ctypes.byref(nd)))
        dt = (time.perf_counter() - t0) * 1000.0
        return sq, int(sc.value), int(nd.value), dt

    def solve_mt(P: int, O: int, nt: int) -> tuple[int, int, int, float]:
        sc = ctypes.c_int(0)
        nd = ctypes.c_uint64(0)
        t0 = time.perf_counter()
        sq = int(lib.oth_exact_best_move_mt(P, O, nt, ctypes.byref(sc), ctypes.byref(nd)))
        dt = (time.perf_counter() - t0) * 1000.0
        return sq, int(sc.value), int(nd.value), dt

    # Warm up worker TT allocations once before timing
    first_emp = args.empties[0]
    if by_emp[first_emp]:
        p0, o0 = by_emp[first_emp][0]
        solve_mt(p0, o0, args.threads)
        lib.oth_clear_tt()

    print(
        f"=== TIER-3 EXACT ENDGAME BENCHMARK (COLD TT PER POSITION | threads={args.threads} | seed={args.seed}) ==="
    )
    print(
        f"{'Emp':>4s} | {'N':>2s} | {'1T mean ms':>11s} | {'1T MNPS':>8s} | "
        f"{f'{args.threads}T mean ms':>11s} | {f'{args.threads}T MNPS':>8s} | "
        f"{'Speedup':>7s} | {'Nodes MT/1T':>11s} | {'Exact':>7s}"
    )
    print("-" * 92, flush=True)

    results: dict[str, Any] = {"threads": args.threads, "seed": args.seed, "by_empties": {}}

    for emp in args.empties:
        pos_list = by_emp[emp]
        k = len(pos_list)
        if k == 0:
            continue

        run_1t = emp <= args.skip_1t_above
        t1_sum = tmt_sum = 0.0
        n1_sum = nmt_sum = 0
        exact_ok = 0

        for idx, (P, O) in enumerate(pos_list):
            if run_1t:
                lib.oth_clear_tt()
                sq1, sc1, nd1, dt1 = solve_1t(P, O)
                t1_sum += dt1
                n1_sum += nd1
            else:
                sq1, sc1, nd1, dt1 = -1, 0, 0, 0.0

            lib.oth_clear_tt()
            sq_mt, sc_mt, nd_mt, dt_mt = solve_mt(P, O, args.threads)
            tmt_sum += dt_mt
            nmt_sum += nd_mt

            if run_1t:
                assert sc1 == sc_mt, f"EXACT SCORE MISMATCH emp={emp} idx={idx}: 1T={sc1} vs MT={sc_mt}"
                if sq1 != sq_mt:
                    nP, nO = bb.apply_move(P, O, sq_mt)
                    nd_chk = ctypes.c_uint64(0)
                    v_chk = -int(lib.oth_exact_solve(nP, nO, ctypes.byref(nd_chk)))
                    assert v_chk == sc1, f"SUBOPTIMAL MOVE emp={emp} idx={idx}: sq_mt={sq_mt} gave {v_chk} != {sc1}"
                exact_ok += 1
            else:
                assert 0 <= sq_mt < 64 and ((bb.legal_moves(P, O) >> sq_mt) & 1)
                exact_ok += 1

        mt_mean = tmt_sum / k
        mt_mnps = (nmt_sum / 1e6) / max(1e-9, tmt_sum / 1000.0)
        if run_1t:
            t1_mean = t1_sum / k
            t1_mnps = (n1_sum / 1e6) / max(1e-9, t1_sum / 1000.0)
            speedup = t1_sum / max(1e-9, tmt_sum)
            node_ratio = nmt_sum / max(1, n1_sum)
            print(
                f"{emp:3d}e | {k:2d} | {t1_mean:11.2f} | {t1_mnps:8.2f} | "
                f"{mt_mean:11.2f} | {mt_mnps:8.2f} | {speedup:6.2f}x | {node_ratio:10.2f}x | "
                f"{exact_ok:>3d}/{k:<3d}",
                flush=True,
            )
            results["by_empties"][str(emp)] = {
                "positions": k,
                "t1_mean_ms": round(t1_mean, 3),
                "t1_mnps": round(t1_mnps, 3),
                "t1_total_nodes": int(n1_sum),
                "mt_mean_ms": round(mt_mean, 3),
                "mt_mnps": round(mt_mnps, 3),
                "mt_total_nodes": int(nmt_sum),
                "speedup": round(speedup, 3),
                "node_ratio": round(node_ratio, 3),
                "exact_ok": exact_ok,
            }
        else:
            print(
                f"{emp:3d}e | {k:2d} | {'(skipped)':>11s} | {'-':>8s} | "
                f"{mt_mean:11.2f} | {mt_mnps:8.2f} | {'-':>7s} | {'-':>11s} | "
                f"legal {exact_ok}/{k}",
                flush=True,
            )
            results["by_empties"][str(emp)] = {
                "positions": k,
                "mt_mean_ms": round(mt_mean, 3),
                "mt_mnps": round(mt_mnps, 3),
                "mt_total_nodes": int(nmt_sum),
            }

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[saved] {out_p}")


if __name__ == "__main__":
    main()
