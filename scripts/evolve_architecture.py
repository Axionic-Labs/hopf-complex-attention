#!/usr/bin/env python3
"""Turnkey CLI for Rule-Based Evolutionary Architecture & Hyper-Efficiency Search.

Runs MAP-Elites Quality-Diversity + Symbolic Physics Grammar Rules (R1-R4) + Multi-Objective
NSGA-II Pareto selection over `(min val_mae, max policy_top1, min total_macs, max boards_per_sec)`
on real `.npz` Othello datasets (or auto-generated balanced XOT datasets), verifies exact D4
equivariance on Pareto winners, and exports `best_genome.json` + `evolution_report.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from othello_hopf.data import (
    generate_xot_dataset,
    load_npz_dataset,
    save_npz_dataset,
    split_dataset_by_game,
)
from othello_hopf.evolution import (
    EvolutionConfig,
    EvolutionaryArchSearch,
)
from othello_hopf.game import bitboard as bb


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rule-Based Evolutionary Architecture & Hyper-Efficiency Search (MAP-Elites + NSGA-II)."
    )
    parser.add_argument("--data", type=Path, default=None, help="Path to .npz Othello dataset.")
    parser.add_argument(
        "--auto-generate",
        action="store_true",
        help="Synthesize a balanced XOT dataset if --data is omitted or missing.",
    )
    parser.add_argument("--num-games", type=int, default=120, help="Games for --auto-generate.")
    parser.add_argument("--search-depth", type=int, default=3, help="PVS depth for --auto-generate.")
    parser.add_argument("--endgame-empties", type=int, default=8, help="Exact endgame empties for --auto-generate.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Strict game-ID validation split ratio.")

    parser.add_argument(
        "--family",
        type=str,
        choices=("hopfv5", "hopfv3"),
        default="hopfv5",
        help="Target architecture family: hopfv5 (HopfV5SpinorNet) or hopfv3 (HopfOthelloNet).",
    )
    parser.add_argument("--generations", type=int, default=5, help="Number of evolutionary generations.")
    parser.add_argument("--pop-size", type=int, default=8, help="Candidates evaluated per generation.")
    parser.add_argument("--proxy-epochs", type=int, default=3, help="Proxy training epochs per candidate.")
    parser.add_argument(
        "--max-macs",
        type=int,
        default=10_750_000,
        help="Strict Rule R1 iso-FLOP MAC cap (default 10.75M, matching VanillaRoPETransformer).",
    )
    parser.add_argument("--target-bps", type=float, default=8_000.0, help="Rule R4 throughput target (boards/sec).")
    parser.add_argument("--batch-size", type=int, default=128, help="Proxy training batch size.")
    parser.add_argument("--lr", type=float, default=2e-3, help="Base peak AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/evolution"), help="Output directory.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, cpu.")
    parser.add_argument("--seed", type=int, default=42, help="Global deterministic seed.")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="Enable CUDA BF16/FP16 AMP.")
    parser.add_argument("--augment-d4", action=argparse.BooleanOptionalAction, default=True, help="Enable D4 augmentation.")
    parser.add_argument("--verify-d4", action=argparse.BooleanOptionalAction, default=True, help="Verify exact D4 (<1e-4) on Pareto winners.")

    args = parser.parse_args(argv)
    if args.data is None and not args.auto_generate:
        parser.error("Provide --data <path.npz> or pass --auto-generate to synthesize an XOT dataset.")
    return args


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)

    print(
        f"Evolutionary Architecture Search | family={args.family} | gens={args.generations} | "
        f"pop={args.pop_size} | proxy_epochs={args.proxy_epochs} | max_macs={args.max_macs:,} | "
        f"device={device} | cpp_core={bb.has_cpp_core()} | seed={args.seed}"
    )

    # 1. Load or auto-generate dataset
    if args.data is not None and args.data.exists():
        dataset = load_npz_dataset(args.data)
        data_source = str(args.data)
    elif args.auto_generate:
        save_npz = args.data if args.data is not None else (args.out_dir / "evo_auto_xot.npz")
        print(
            f"Auto-generating balanced XOT dataset: games={args.num_games}, "
            f"depth={args.search_depth}, exact_empties={args.endgame_empties} -> {save_npz}"
        )
        dataset = generate_xot_dataset(
            num_games=args.num_games,
            search_depth=args.search_depth,
            exact_empties=args.endgame_empties,
            seed=args.seed,
            verbose=True,
        )
        save_npz_dataset(dataset, save_npz)
        data_source = f"auto_generated:{save_npz}"
    else:
        raise FileNotFoundError(
            f"Dataset {args.data} does not exist. Pass --auto-generate to synthesize one automatically."
        )

    # 2. Strict disjoint game-ID split (zero within-game leakage)
    train_ds, val_ds = split_dataset_by_game(dataset, val_frac=args.val_ratio, seed=args.seed)
    overlap = set(train_ds.game_id.tolist()).intersection(set(val_ds.game_id.tolist()))
    if overlap:
        raise RuntimeError(f"DATA LEAKAGE DETECTED: {len(overlap)} overlapping game IDs!")
    print(
        f"Dataset ready ({data_source}): train={len(train_ds):,} ({np.unique(train_ds.game_id).size} games) | "
        f"val={len(val_ds):,} ({np.unique(val_ds.game_id).size} games) | disjoint=True"
    )

    # 3. Configure and run MAP-Elites + NSGA-II symbolic evolution
    # Auto-adjust MAP-Elites throughput edges for CPU vs GPU so the 2D grid stays well-calibrated
    if device.type == "cuda":
        tp_edges = (3_000.0, 8_000.0, 18_000.0)
        target_bps = args.target_bps
    else:
        tp_edges = (150.0, 400.0, 900.0)
        target_bps = min(args.target_bps, 400.0)

    evo_cfg = EvolutionConfig(
        family=args.family,
        generations=args.generations,
        pop_size=args.pop_size,
        proxy_epochs=args.proxy_epochs,
        max_macs=args.max_macs,
        target_boards_per_sec=target_bps,
        throughput_edges=tp_edges,
        batch_size=args.batch_size,
        base_lr=args.lr,
        weight_decay=args.weight_decay,
        use_amp=bool(args.amp and device.type == "cuda"),
        augment_d4=args.augment_d4,
        verify_pareto_d4=args.verify_d4,
        seed=args.seed,
    )

    engine = EvolutionaryArchSearch(
        cfg=evo_cfg,
        train_ds=train_ds,
        val_ds=val_ds,
        device=device,
    )
    report = engine.run(verbose=True)
    report["dataset"] = {
        "source": data_source,
        "num_total": len(dataset),
        "num_train": len(train_ds),
        "num_val": len(val_ds),
        "game_split_disjoint": True,
    }
    report["environment"] = {
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "cpp_core_active": bb.has_cpp_core(),
    }

    best_path = args.out_dir / "best_genome.json"
    report_path = args.out_dir / "evolution_report.json"

    if report.get("best") is not None:
        with open(best_path, "w", encoding="utf-8") as fh:
            json.dump(report["best"], fh, indent=2)
        print(f"\nExported best genome     -> {best_path}")

    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"Exported evolution report -> {report_path}")
    return report


if __name__ == "__main__":
    main()
