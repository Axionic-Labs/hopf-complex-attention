#!/usr/bin/env python3
"""Ultra-fast multi-process balanced XOT Othello dataset generator (PyTorch-free workers).

Each worker process loads ONLY `othello_core.dll` / `libothello_core.so` via `ctypes` + `numpy`
(ZERO `import torch` inside workers -> ~40 MB/worker RAM, instant Windows `spawn`, and
zero Windows WinError 1455 paging-file exhaustion across 12-16 workers!).
Each worker owns an isolated 32 MB C++20 transposition table with zero lock contention.

After all workers complete and exit, the main process merges shards deterministically,
applies global exact D4 canonical deduplication (preserving disjoint `game_id`s), and saves
via `OthelloPositionDataset` + `save_npz_dataset` for 100% schema compatibility.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
_GAME_DIR = _SRC / "othello_hopf" / "game"

MASK64 = 0xFFFFFFFFFFFFFFFF
INITIAL_P = (1 << 28) | (1 << 35)  # e4, d5
INITIAL_O = (1 << 27) | (1 << 36)  # d4, e5
IGNORE_INDEX = -100
PASS_MOVE_INDEX = 64


# ---------------------------------------------------------------------------
# Lightweight Pure-ctypes C++20 Core Binding (Zero `torch` Import in Workers!)
# ---------------------------------------------------------------------------

class _FastCore:
    """Minimal zero-overhead ctypes handle to `othello_core.dll` / `libothello_core.so`."""

    def __init__(self) -> None:
        system = platform.system().lower()
        if system == "windows":
            lib_path = _GAME_DIR / "othello_core.dll"
        elif system == "darwin":
            lib_path = _GAME_DIR / "libothello_core.dylib"
        else:
            lib_path = _GAME_DIR / "libothello_core.so"

        if not lib_path.exists():
            raise FileNotFoundError(
                f"Compiled C++20 core not found at {lib_path}. Run `python scripts/build_cpp.py`."
            )

        lib = ctypes.CDLL(str(lib_path))
        u64 = ctypes.c_uint64
        u64p = ctypes.POINTER(ctypes.c_uint64)
        f32p = ctypes.POINTER(ctypes.c_float)

        lib.oth_legal_moves.argtypes = [u64, u64]
        lib.oth_legal_moves.restype = u64

        lib.oth_compute_flips.argtypes = [u64, u64, ctypes.c_int]
        lib.oth_compute_flips.restype = u64

        lib.oth_transform_bb.argtypes = [u64, ctypes.c_int]
        lib.oth_transform_bb.restype = u64

        lib.oth_clear_tt.argtypes = []
        lib.oth_clear_tt.restype = None

        lib.oth_search_best_move.argtypes = [u64, u64, ctypes.c_int, ctypes.c_int, f32p, u64p]
        lib.oth_search_best_move.restype = ctypes.c_int

        self.lib = lib
        self._score_c = ctypes.c_float(0.0)
        self._nodes_c = ctypes.c_uint64(0)
        self._score_ref = ctypes.byref(self._score_c)
        self._nodes_ref = ctypes.byref(self._nodes_c)

    def clear_tt(self) -> None:
        self.lib.oth_clear_tt()

    def legal_moves(self, P: int, O: int) -> int:
        return int(self.lib.oth_legal_moves(P, O))

    def legal_moves_list(self, P: int, O: int) -> list[int]:
        m = int(self.lib.oth_legal_moves(P, O))
        out: list[int] = []
        while m:
            lsb = m & -m
            out.append(lsb.bit_length() - 1)
            m ^= lsb
        return out

    def apply_move(self, P: int, O: int, sq: int) -> tuple[int, int]:
        if sq < 0:
            return O, P
        flips = int(self.lib.oth_compute_flips(P, O, sq))
        return O ^ flips, P | flips | (1 << sq)

    def canonical_d4_key(self, P: int, O: int) -> tuple[int, int]:
        best = (P, O)
        tf = self.lib.oth_transform_bb
        for s in range(1, 8):
            cand = (int(tf(P, s)), int(tf(O, s)))
            if cand < best:
                best = cand
        return best

    def search_best_move(self, P: int, O: int, depth: int, exact_empties: int) -> tuple[int, float, int]:
        sq = int(
            self.lib.oth_search_best_move(P, O, depth, exact_empties, self._score_ref, self._nodes_ref)
        )
        return sq, float(self._score_c.value), int(self._nodes_c.value)


def _str_to_sq(text: str) -> int:
    s = text.strip().lower()
    if s in ("ps", "pa", "pass", "--", "-1"):
        return -1
    return (int(s[1]) - 1) * 8 + (ord(s[0]) - ord("a"))


def _load_xot_pairs(core: _FastCore, path: str | Path) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw or raw.startswith("#") or raw.startswith(";"):
                continue
            tok = raw.split()[0].lower()
            P, O = INITIAL_P, INITIAL_O
            for i in range(0, len(tok), 2):
                P, O = core.apply_move(P, O, _str_to_sq(tok[i : i + 2]))
            out.append((P, O))
    return out


def _generate_balanced_openings(
    core: _FastCore,
    num_openings: int,
    seed: int,
    ply: int = 8,
    eval_depth: int = 4,
    max_abs_eval: float = 3.0,
) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    seen: set[tuple[int, int]] = set()
    openings: list[tuple[int, int]] = []
    max_attempts = max(num_openings * 60, 2000)

    for _ in range(max_attempts):
        if len(openings) >= num_openings:
            break
        P, O = INITIAL_P, INITIAL_O
        valid = True
        for _ in range(ply):
            ml = core.legal_moves_list(P, O)
            if not ml:
                if core.legal_moves(O, P) == 0:
                    valid = False
                    break
                P, O = O, P
                continue
            P, O = core.apply_move(P, O, rng.choice(ml))
        if not valid:
            continue
        key = core.canonical_d4_key(P, O)
        if key in seen:
            continue
        if eval_depth > 0:
            _, sc, _ = core.search_best_move(P, O, depth=eval_depth, exact_empties=0)
            if abs(sc) > max_abs_eval:
                continue
        seen.add(key)
        openings.append((P, O))

    if len(openings) < num_openings:
        for _ in range((num_openings - len(openings)) * 20):
            if len(openings) >= num_openings:
                break
            P, O = INITIAL_P, INITIAL_O
            for _ in range(ply):
                ml = core.legal_moves_list(P, O)
                if not ml:
                    if core.legal_moves(O, P) == 0:
                        break
                    P, O = O, P
                    continue
                P, O = core.apply_move(P, O, rng.choice(ml))
            openings.append((P, O))

    return openings or [(INITIAL_P, INITIAL_O)]


# ---------------------------------------------------------------------------
# Top-Level Spawn-Safe Worker Process
# ---------------------------------------------------------------------------

def _worker_generate_shard(task: dict[str, Any]) -> dict[str, Any]:
    """Generate a disjoint slice of `game_id`s in an isolated process with its own 32 MB C++20 TT."""
    worker_id: int = int(task["worker_id"])
    start_gid: int = int(task["start_gid"])
    end_gid: int = int(task["end_gid"])
    n_games: int = end_gid - start_gid
    search_depth: int = int(task["search_depth"])
    exact_empties: int = int(task["exact_empties"])
    epsilon: float = float(task["epsilon"])
    playout_depth: int = int(task["playout_depth"])
    min_empties: int = int(task["min_empties"])
    max_empties: int = int(task["max_empties"])
    deduplicate_d4: bool = bool(task["deduplicate_d4"])
    seed: int = int(task["worker_seed"])
    provided_openings: Optional[list[tuple[int, int]]] = task["openings"]

    t0 = time.perf_counter()
    core = _FastCore()
    core.clear_tt()
    rng = random.Random(seed)

    if provided_openings is not None and len(provided_openings) > 0:
        opening_pairs = provided_openings
    else:
        opening_pairs = _generate_balanced_openings(
            core,
            num_openings=n_games,
            seed=seed,
            ply=8,
            eval_depth=min(4, max(2, search_depth)),
            max_abs_eval=3.0,
        )

    Ps: list[int] = []
    Os: list[int] = []
    disc_targets: list[float] = []
    best_moves: list[int] = []
    hardnesses: list[float] = []
    game_ids: list[int] = []

    local_seen_d4: set[tuple[int, int]] = set()
    total_nodes = 0

    for local_i in range(n_games):
        gid = start_gid + local_i
        P, O = opening_pairs[local_i % len(opening_pairs)]

        for _step in range(64):
            ml = core.legal_moves_list(P, O)
            if not ml:
                if core.legal_moves(O, P) == 0:
                    break
                empties = 64 - (P | O).bit_count()
                if min_empties <= empties <= max_empties:
                    key = core.canonical_d4_key(P, O) if deduplicate_d4 else None
                    if key is None or key not in local_seen_d4:
                        if key is not None:
                            local_seen_d4.add(key)
                        # Depth-1 BEFORE deeper search so d1_eval never reuses deeper TT entries
                        _, d1_eval, n1 = core.search_best_move(P, O, depth=1, exact_empties=0)
                        _, target, n2 = core.search_best_move(
                            P, O, depth=search_depth, exact_empties=exact_empties
                        )
                        total_nodes += n1 + n2
                        Ps.append(P)
                        Os.append(O)
                        disc_targets.append(float(max(-64.0, min(64.0, target))))
                        best_moves.append(PASS_MOVE_INDEX)
                        hardnesses.append(abs(float(target) - float(d1_eval)))
                        game_ids.append(gid)
                P, O = O, P
                continue

            empties = 64 - (P | O).bit_count()
            labeled_best_sq: Optional[int] = None

            if min_empties <= empties <= max_empties:
                key = core.canonical_d4_key(P, O) if deduplicate_d4 else None
                if key is None or key not in local_seen_d4:
                    if key is not None:
                        local_seen_d4.add(key)
                    _, d1_eval, n1 = core.search_best_move(P, O, depth=1, exact_empties=0)
                    best_sq, target, n2 = core.search_best_move(
                        P, O, depth=search_depth, exact_empties=exact_empties
                    )
                    total_nodes += n1 + n2
                    labeled_best_sq = best_sq
                    Ps.append(P)
                    Os.append(O)
                    disc_targets.append(float(max(-64.0, min(64.0, target))))
                    best_moves.append(best_sq if 0 <= best_sq < 64 else IGNORE_INDEX)
                    hardnesses.append(abs(float(target) - float(d1_eval)))
                    game_ids.append(gid)

            if rng.random() < epsilon:
                chosen_sq = rng.choice(ml)
            elif labeled_best_sq is not None and 0 <= labeled_best_sq < 64:
                chosen_sq = labeled_best_sq
            else:
                chosen_sq, _, np_nodes = core.search_best_move(
                    P, O, depth=playout_depth, exact_empties=min(exact_empties, 8)
                )
                total_nodes += np_nodes
                if chosen_sq < 0:
                    chosen_sq = rng.choice(ml)

            P, O = core.apply_move(P, O, chosen_sq)

    return {
        "worker_id": worker_id,
        "num_games": n_games,
        "elapsed_sec": time.perf_counter() - t0,
        "total_nodes": total_nodes,
        "P": np.asarray(Ps, dtype=np.uint64),
        "O": np.asarray(Os, dtype=np.uint64),
        "disc_target": np.asarray(disc_targets, dtype=np.float32),
        "best_move": np.asarray(best_moves, dtype=np.int16),
        "hardness": np.asarray(hardnesses, dtype=np.float32),
        "game_id": np.asarray(game_ids, dtype=np.int32),
    }


def generate_dataset_parallel(
    num_games: int = 2000,
    search_depth: int = 6,
    exact_empties: int = 14,
    workers: int = 12,
    epsilon: float = 0.20,
    playout_depth: int = 2,
    min_empties: int = 4,
    max_empties: int = 56,
    xot_file: Optional[str | Path] = None,
    deduplicate_d4: bool = True,
    seed: int = 42,
    verbose: bool = True,
):
    """Run multi-process XOT dataset generation and merge with global exact D4 deduplication."""
    t0 = time.perf_counter()
    num_games = max(1, int(num_games))
    n_workers = max(1, min(int(workers), num_games))

    main_core = _FastCore()

    all_file_openings: Optional[list[tuple[int, int]]] = None
    if xot_file is not None:
        loaded = _load_xot_pairs(main_core, xot_file)
        if not loaded:
            raise ValueError(f"No valid XOT openings found in {xot_file}")
        rng_main = random.Random(seed)
        if len(loaded) >= num_games:
            all_file_openings = rng_main.sample(loaded, num_games)
        else:
            all_file_openings = [loaded[i % len(loaded)] for i in range(num_games)]
            rng_main.shuffle(all_file_openings)

    # Disjoint contiguous game_id partitions across all workers
    base_chunk = num_games // n_workers
    rem = num_games % n_workers
    tasks: list[dict[str, Any]] = []
    cur_gid = 0
    for wid in range(n_workers):
        chunk = base_chunk + (1 if wid < rem else 0)
        end_gid = cur_gid + chunk
        worker_ops = (
            all_file_openings[cur_gid:end_gid] if all_file_openings is not None else None
        )
        tasks.append(
            {
                "worker_id": wid,
                "start_gid": cur_gid,
                "end_gid": end_gid,
                "search_depth": int(search_depth),
                "exact_empties": int(exact_empties),
                "epsilon": float(epsilon),
                "playout_depth": int(playout_depth),
                "min_empties": int(min_empties),
                "max_empties": int(max_empties),
                "deduplicate_d4": bool(deduplicate_d4),
                "worker_seed": int(seed) + 100_003 * wid + 17,
                "openings": worker_ops,
            }
        )
        cur_gid = end_gid

    if verbose:
        print(
            f"[generate_dataset_parallel] Launching {n_workers} PyTorch-free C++20 workers "
            f"for {num_games} games (depth={search_depth}, exact_empties={exact_empties}, "
            f"eps={epsilon}, empties=[{min_empties},{max_empties}], seed={seed})..."
        )

    shards: list[dict[str, Any]] = []
    if n_workers == 1:
        shards.append(_worker_generate_shard(tasks[0]))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_worker_generate_shard, t) for t in tasks]
            done_games = 0
            for fut in concurrent.futures.as_completed(futures):
                sh = fut.result()
                shards.append(sh)
                done_games += int(sh["num_games"])
                if verbose:
                    el = time.perf_counter() - t0
                    print(
                        f"  worker {sh['worker_id']:2d} done: {sh['num_games']:4d} games, "
                        f"{sh['P'].shape[0]:6d} pos in {sh['elapsed_sec']:6.2f}s "
                        f"| total {done_games}/{num_games} ({done_games / max(1e-6, el):.1f} games/s)"
                    )

    # Deterministic merge sorted by worker_id (strictly preserves disjoint game_ids)
    shards.sort(key=lambda s: int(s["worker_id"]))
    total_nodes = sum(int(s["total_nodes"]) for s in shards)

    P_raw = np.concatenate([s["P"] for s in shards]) if shards else np.empty((0,), dtype=np.uint64)
    O_raw = np.concatenate([s["O"] for s in shards]) if shards else np.empty((0,), dtype=np.uint64)
    d_raw = np.concatenate([s["disc_target"] for s in shards]) if shards else np.empty((0,), dtype=np.float32)
    m_raw = np.concatenate([s["best_move"] for s in shards]) if shards else np.empty((0,), dtype=np.int16)
    h_raw = np.concatenate([s["hardness"] for s in shards]) if shards else np.empty((0,), dtype=np.float32)
    g_raw = np.concatenate([s["game_id"] for s in shards]) if shards else np.empty((0,), dtype=np.int32)

    raw_count = int(P_raw.shape[0])

    # Global exact D4 canonical deduplication across workers (preserving first-seen game_id)
    if deduplicate_d4 and raw_count > 0:
        t_dedup = time.perf_counter()
        seen_global: set[tuple[int, int]] = set()
        keep_idx: list[int] = []
        canon = main_core.canonical_d4_key
        for i in range(raw_count):
            key = canon(int(P_raw[i]), int(O_raw[i]))
            if key not in seen_global:
                seen_global.add(key)
                keep_idx.append(i)
        keep = np.asarray(keep_idx, dtype=np.int64)
        P_out, O_out = P_raw[keep], O_raw[keep]
        d_out, m_out = d_raw[keep], m_raw[keep]
        h_out, g_out = h_raw[keep], g_raw[keep]
        dedup_sec = time.perf_counter() - t_dedup
    else:
        P_out, O_out, d_out, m_out, h_out, g_out = P_raw, O_raw, d_raw, m_raw, h_raw, g_raw
        dedup_sec = 0.0

    wall_sec = time.perf_counter() - t0
    n_final = int(P_out.shape[0])
    n_unique_games = int(np.unique(g_out).size) if n_final > 0 else 0

    meta = {
        "source": "generate_dataset_parallel",
        "num_games": int(num_games),
        "unique_games": n_unique_games,
        "workers": int(n_workers),
        "search_depth": int(search_depth),
        "exact_empties": int(exact_empties),
        "epsilon": float(epsilon),
        "playout_depth": int(playout_depth),
        "min_empties": int(min_empties),
        "max_empties": int(max_empties),
        "xot_file": str(xot_file) if xot_file is not None else None,
        "seed": int(seed),
        "deduplicate_d4": bool(deduplicate_d4),
        "raw_positions": raw_count,
        "dedup_positions": n_final,
        "cpp_core": True,
        "total_search_nodes": int(total_nodes),
        "generation_sec": round(wall_sec, 3),
        "dedup_sec": round(dedup_sec, 3),
        "games_per_sec": round(num_games / max(1e-6, wall_sec), 2),
        "positions_per_sec": round(n_final / max(1e-6, wall_sec), 1),
    }

    if verbose:
        print(
            f"[generate_dataset_parallel] Complete in {wall_sec:.2f}s (dedup={dedup_sec:.2f}s) | "
            f"games={num_games} (unique_game_ids={n_unique_games}) | "
            f"raw={raw_count:,} -> dedup={n_final:,} pos | "
            f"{meta['games_per_sec']:.2f} games/s | {meta['positions_per_sec']:,.1f} pos/s | "
            f"nodes={total_nodes:,} ({total_nodes / max(1e-6, wall_sec) / 1e6:.2f} MNPS agg)"
        )

    # Lazy import in main process ONLY after all worker processes have exited
    if _SRC.is_dir() and str(_SRC) not in sys.path:
        sys.path.insert(0, str(_SRC))
    from othello_hopf.data.dataset import OthelloPositionDataset

    return OthelloPositionDataset(
        P=P_out,
        O=O_out,
        disc_target=d_out,
        best_move=m_out,
        hardness=h_out,
        game_id=g_out,
        metadata=meta,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_workers = min(12, max(1, os.cpu_count() or 4))
    parser = argparse.ArgumentParser(
        description="Multi-process balanced XOT Othello dataset generator (C++20 PVS + exact endgame)."
    )
    parser.add_argument("--num-games", type=int, default=2000, help="Total balanced XOT games to simulate.")
    parser.add_argument("--search-depth", type=int, default=6, help="C++20 PVS search depth for labels.")
    parser.add_argument(
        "--exact-empties",
        "--endgame-empties",
        dest="exact_empties",
        type=int,
        default=14,
        help="Exact C++20 endgame solver handoff threshold in empties.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help=f"Parallel worker processes (default: {default_workers}).",
    )
    parser.add_argument("--epsilon", type=float, default=0.20, help="Epsilon-greedy playout noise.")
    parser.add_argument("--playout-depth", type=int, default=2, help="Fallback playout depth.")
    parser.add_argument("--min-empties", type=int, default=4, help="Min empties recorded.")
    parser.add_argument("--max-empties", type=int, default=56, help="Max empties recorded.")
    parser.add_argument("--xot-file", type=str, default=None, help="Optional XOT openings text file.")
    parser.add_argument("--no-dedup", action="store_true", help="Disable D4 canonical deduplication.")
    parser.add_argument("--out", type=str, default="data/xot_parallel.npz", help="Output .npz archive path.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic base random seed.")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    ds = generate_dataset_parallel(
        num_games=args.num_games,
        search_depth=args.search_depth,
        exact_empties=args.exact_empties,
        workers=args.workers,
        epsilon=args.epsilon,
        playout_depth=args.playout_depth,
        min_empties=args.min_empties,
        max_empties=args.max_empties,
        xot_file=args.xot_file,
        deduplicate_d4=not args.no_dedup,
        seed=args.seed,
        verbose=not args.quiet,
    )
    from othello_hopf.data.dataset import save_npz_dataset

    out_path = save_npz_dataset(ds, args.out)
    if not args.quiet:
        s = ds.summary()
        print(
            f"[saved] {out_path} ({out_path.stat().st_size / 1024.0:.1f} KB) | "
            f"positions={s['num_positions']:,} | games={s['num_games']} | "
            f"mean_hardness={s['mean_hardness']:.2f} | p75_hardness={s['p75_hardness']:.2f}"
        )


if __name__ == "__main__":
    main()
