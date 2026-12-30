#!/usr/bin/env python
"""Generate balanced XOT bitboard datasets or import Egaroucid/Edax corpora into compact `.npz` files."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

# Allow running directly from repository root without editable install
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _gxx = shutil.which("g++")
    if _gxx:
        os.add_dll_directory(str(Path(_gxx).parent))

from othello_hopf.data import (  # noqa: E402
    generate_xot_dataset,
    import_egaroucid_corpus,
    save_npz_dataset,
)
from othello_hopf.game import has_cpp_core  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a balanced XOT Othello dataset or import an Egaroucid corpus."
    )
    parser.add_argument(
        "--num-games",
        type=int,
        default=200,
        help="Number of XOT games to simulate (ignored when --egaroucid-file is set).",
    )
    parser.add_argument(
        "--search-depth",
        type=int,
        default=4,
        help="C++ PVS search depth for midgame value/move labels (default: 4).",
    )
    parser.add_argument(
        "--exact-empties",
        "--endgame-empties",
        dest="exact_empties",
        type=int,
        default=10,
        help="Exact endgame solver handoff threshold in empties (default: 10).",
    )
    parser.add_argument(
        "--xot-file",
        type=str,
        default=None,
        help="Optional path to standard XOT openings text file.",
    )
    parser.add_argument(
        "--egaroucid-file",
        type=str,
        default=None,
        help="Optional path to Egaroucid/Edax corpus file or directory (64-char board+score or move transcripts).",
    )
    parser.add_argument(
        "--max-positions",
        type=int,
        default=None,
        help="Optional maximum positions to import from --egaroucid-file.",
    )
    parser.add_argument(
        "--relabel-depth",
        type=int,
        default=0,
        help="Optional C++ PVS relabeling depth for Egaroucid transcripts (0 = use corpus/terminal scores).",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.20,
        help="Epsilon-greedy random move probability during XOT playouts (default: 0.20).",
    )
    parser.add_argument(
        "--playout-depth",
        type=int,
        default=2,
        help="Fallback playout move depth for non-labeled plies (default: 2).",
    )
    parser.add_argument(
        "--min-empties",
        type=int,
        default=4,
        help="Minimum empties for recorded positions (default: 4).",
    )
    parser.add_argument(
        "--max-empties",
        type=int,
        default=56,
        help="Maximum empties for recorded positions (default: 56).",
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="Disable D4 canonical position deduplication.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data/xot_dataset.npz",
        help="Output .npz dataset path (default: data/xot_dataset.npz).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic generation (default: 42).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress logging.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    if not args.quiet:
        backend = "C++20 core" if has_cpp_core() else "pure-Python fallback"
        print(f"[generate_dataset] backend={backend} | seed={args.seed}")

    if args.egaroucid_file is not None:
        if not args.quiet:
            print(
                f"[generate_dataset] Importing Egaroucid corpus from {args.egaroucid_file} "
                f"(relabel_depth={args.relabel_depth}, exact_empties={args.exact_empties})..."
            )
        ds = import_egaroucid_corpus(
            path=args.egaroucid_file,
            max_positions=args.max_positions,
            min_empties=args.min_empties,
            max_empties=args.max_empties,
            relabel_depth=args.relabel_depth,
            exact_empties=args.exact_empties,
            deduplicate_d4=not args.no_dedup,
            compute_hardness=True,
        )
    else:
        if not args.quiet:
            print(
                f"[generate_dataset] Generating {args.num_games} XOT games "
                f"(depth={args.search_depth}, exact_empties={args.exact_empties}, "
                f"epsilon={args.epsilon:.2f}, dedup_d4={not args.no_dedup})..."
            )
        ds = generate_xot_dataset(
            num_games=args.num_games,
            search_depth=args.search_depth,
            exact_empties=args.exact_empties,
            xot_file=args.xot_file,
            seed=args.seed,
            epsilon=args.epsilon,
            playout_depth=args.playout_depth,
            min_empties=args.min_empties,
            max_empties=args.max_empties,
            deduplicate_d4=not args.no_dedup,
            verbose=not args.quiet,
        )

    out_path = save_npz_dataset(ds, args.out)
    dt = time.perf_counter() - t0
    stats = ds.summary()
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)

    print(
        f"[generate_dataset] Saved {stats['num_positions']} positions "
        f"({stats['num_games']} games) to {out_path} ({size_mb:.2f} MB) in {dt:.2f}s"
    )
    print(
        f"  policy_coverage={stats['policy_coverage'] * 100.0:.1f}% | "
        f"mean_|disc|={stats['mean_abs_disc']:.2f} | "
        f"mean_hardness={stats['mean_hardness']:.2f} (p75={stats['p75_hardness']:.2f}) | "
        f"mean_empties={stats['mean_empties']:.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
