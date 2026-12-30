#!/usr/bin/env python
"""Phase-2 Exact-Endgame Retrograde Self-Play Flywheel CLI (with optional fine-tune & XOT gate)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

# Allow direct invocation from repository root without editable install
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _gxx = shutil.which("g++")
    if _gxx:
        try:
            os.add_dll_directory(str(Path(_gxx).parent))
        except OSError:
            pass

from othello_hopf.bench import CudaGraphEvaluator  # noqa: E402
from othello_hopf.data import save_npz_dataset  # noqa: E402
from othello_hopf.game import has_cpp_core  # noqa: E402
from othello_hopf.models import (  # noqa: E402
    HopfConfig,
    HopfOthelloNet,
    HopfV5Config,
    HopfV5SpinorNet,
    IsoFlopResNet,
    ResNetConfig,
    TransformerConfig,
    VanillaRoPETransformer,
)
from othello_hopf.rl import (  # noqa: E402
    SelfPlayConfig,
    finetune_on_selfplay,
    generate_self_play_dataset,
    run_paired_xot_gate,
)


def _filter_dataclass_kwargs(cls: type, raw: dict[str, Any]) -> dict[str, Any]:
    valid = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in raw.items() if k in valid}


def load_checkpoint_or_init(
    ckpt_path: Optional[str],
    device: torch.device,
) -> tuple[nn.Module, str, dict[str, Any]]:
    """Load `HopfOthelloNet` / `IsoFlopResNet` from shared checkpoint schema, or init fresh Hopf."""
    if ckpt_path is None or ckpt_path.lower() == "none":
        cfg = HopfConfig()
        model: nn.Module = HopfOthelloNet(cfg).to(device)
        model.eval()
        return model, "hopf", cfg.to_dict()

    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt: dict[str, Any] = torch.load(path, map_location=device, weights_only=False)
    model_type = str(ckpt["model_type"]).lower()
    cfg_dict = dict(ckpt.get("config", {}))

    if model_type == "hopf":
        cfg = HopfConfig(**_filter_dataclass_kwargs(HopfConfig, cfg_dict))
        model = HopfOthelloNet(cfg)
    elif model_type in ("hopf_v5", "hopfv5"):
        cfg = HopfV5Config(**_filter_dataclass_kwargs(HopfV5Config, cfg_dict))
        model = HopfV5SpinorNet(cfg)
    elif model_type == "resnet":
        cfg = ResNetConfig(**_filter_dataclass_kwargs(ResNetConfig, cfg_dict))
        model = IsoFlopResNet(cfg)
    elif model_type == "transformer":
        cfg = TransformerConfig(**_filter_dataclass_kwargs(TransformerConfig, cfg_dict))
        model = VanillaRoPETransformer(cfg)
    else:
        raise ValueError(f"Unsupported checkpoint model_type={model_type!r} in {path}")

    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, model_type, cfg.to_dict()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase-2 Exact-Endgame Retrograde Self-Play Flywheel with Soliton Mining."
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Path to base Hopf/ResNet checkpoint (omit or 'none' for fresh HopfOthelloNet).",
    )
    parser.add_argument(
        "--num-games",
        type=int,
        default=32,
        help="Number of balanced 8-ply XOT self-play games to generate (default: 32).",
    )
    parser.add_argument(
        "--sims",
        type=int,
        default=64,
        help="PUCT-MCTS simulations per midgame move (default: 64).",
    )
    parser.add_argument(
        "--batch-leaves",
        type=int,
        default=16,
        help="Virtual-loss leaf batch size for batched GPU inference (default: 16).",
    )
    parser.add_argument(
        "--c-puct",
        type=float,
        default=1.5,
        help="PUCT exploration constant (default: 1.5).",
    )
    parser.add_argument(
        "--score-weight",
        type=float,
        default=0.35,
        help="Hybrid Othello utility score weight on tanh(disc/24) (default: 0.35).",
    )
    parser.add_argument(
        "--exact-empties",
        "--exact-endgame-empties",
        dest="exact_empties",
        type=int,
        default=12,
        help="Exact C++20 endgame solver handoff threshold in empties (default: 12).",
    )
    parser.add_argument(
        "--keldysh-mpc",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Keldysh-MPC early-exit leaf screening inside MCTS (default: False).",
    )
    parser.add_argument("--mpc-stage", type=int, default=1, help="Shallow Keldysh stage for MPC.")
    parser.add_argument("--mpc-margin", type=float, default=6.0, help="Keldysh-MPC margin in discs.")
    parser.add_argument(
        "--soliton-threshold",
        type=float,
        default=4.0,
        help="Hard-example soliton mining threshold |v_laminar - v_target| in discs (default: 4.0).",
    )
    parser.add_argument("--xot-file", type=str, default=None, help="Optional XOT openings file.")
    parser.add_argument(
        "--out",
        type=str,
        default="data/selfplay_gen1.npz",
        help="Output .npz dataset path (default: data/selfplay_gen1.npz).",
    )

    # Optional closed-loop Phase-2 Fine-Tune + Paired XOT Promotion Gate
    parser.add_argument(
        "--train-after",
        action="store_true",
        help="Fine-tune candidate model on mined self-play data and run paired XOT promotion gate.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Directory for fine-tuned checkpoint and JSON flywheel report (defaults to --out parent).",
    )
    parser.add_argument("--finetune-epochs", type=int, default=5, help="Fine-tuning epochs (default: 5).")
    parser.add_argument("--finetune-lr", type=float, default=5e-4, help="Fine-tuning LR (default: 5e-4).")
    parser.add_argument(
        "--finetune-batch-size", type=int, default=128, help="Fine-tuning batch size (default: 128)."
    )
    parser.add_argument(
        "--soliton-oversample",
        type=float,
        default=2.0,
        help="Priority sampling weight for mined hard solitons (hardness > threshold, default: 2.0).",
    )
    parser.add_argument(
        "--gate-games",
        type=int,
        default=12,
        help="Total paired XOT games for promotion gate (2 games per opening; default: 12).",
    )
    parser.add_argument(
        "--gate-sims",
        type=int,
        default=32,
        help="MCTS simulations per move during paired XOT promotion gate (default: 32).",
    )

    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, or cpu.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA BF16/FP16 AMP.")
    parser.add_argument(
        "--cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Wrap CUDA inference in CudaGraphEvaluator for ~4-8x faster MCTS self-play (default: True on CUDA).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--quiet", action="store_true", help="Reduce progress logging.")
    return parser.parse_args(argv)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = _resolve_device(args.device)
    use_amp = not args.no_amp

    model, model_type, cfg_dict = load_checkpoint_or_init(args.ckpt, device)

    if not args.quiet:
        print(
            f"[run_self_play] model={model_type} ({args.ckpt or 'fresh'}) | device={device} | "
            f"cpp_core={has_cpp_core()} | games={args.num_games} | sims={args.sims} | "
            f"batch_leaves={args.batch_leaves} | exact_empties={args.exact_empties}"
        )

    sp_cfg = SelfPlayConfig(
        num_games=args.num_games,
        num_simulations=args.sims,
        batch_leaves=args.batch_leaves,
        c_puct=args.c_puct,
        score_weight=args.score_weight,
        exact_endgame_empties=args.exact_empties,
        use_keldysh_mpc=args.keldysh_mpc,
        mpc_stage=args.mpc_stage,
        mpc_margin=args.mpc_margin,
        soliton_hard_threshold=args.soliton_threshold,
        xot_file=args.xot_file,
        seed=args.seed,
        use_amp=use_amp,
    )

    evaluator = None
    if args.cuda_graph and device.type == "cuda":
        buckets = sorted({1, 4, 8, 16, 32, 64, 128, int(args.batch_leaves)})
        evaluator = CudaGraphEvaluator(
            model=model,
            buckets=tuple(buckets),
            use_amp=use_amp,
        )

    sp_result = generate_self_play_dataset(
        model=model,
        config=sp_cfg,
        device=device,
        evaluator=evaluator,
        verbose=not args.quiet,
    )

    out_path = save_npz_dataset(sp_result.dataset, args.out)
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    summary = sp_result.summary()

    print(
        f"[run_self_play] Saved {summary['num_positions']} positions "
        f"({summary['num_games']} games; exact={summary['exact_endgame_positions']}, "
        f"mid={summary['midgame_positions']}) to {out_path} ({size_mb:.2f} MB) "
        f"in {summary['elapsed_sec']:.2f}s"
    )
    print(
        f"  soliton_hard(>{args.soliton_threshold:.1f}d)="
        f"{summary['soliton_hard_count']}/{summary['num_positions']} "
        f"({summary['soliton_hard_fraction'] * 100.0:.1f}%) | "
        f"mean_hardness={summary['mean_hardness']:.2f} (p75={summary['p75_hardness']:.2f}) | "
        f"sims/s={summary['mcts_stats']['sims_per_sec']:.1f} | "
        f"exact_calls={summary['mcts_stats']['exact_endgame_calls']}"
    )

    report: dict[str, Any] = {
        "ckpt": args.ckpt,
        "model_type": model_type,
        "device": str(device),
        "dataset_path": str(out_path),
        "self_play": summary,
    }

    if args.train_after:
        out_dir = Path(args.out_dir) if args.out_dir else out_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        cand_ckpt = out_dir / f"{model_type}_selfplay_candidate.pt"

        print(
            f"[run_self_play] Fine-tuning candidate for {args.finetune_epochs} epochs "
            f"(lr={args.finetune_lr}, soliton_oversample={args.soliton_oversample}x)..."
        )
        candidate, ft_info = finetune_on_selfplay(
            model=model,
            model_type=model_type,
            model_cfg_dict=cfg_dict,
            dataset=sp_result.dataset,
            device=device,
            epochs=args.finetune_epochs,
            batch_size=args.finetune_batch_size,
            lr=args.finetune_lr,
            soliton_hard_threshold=args.soliton_threshold,
            soliton_oversample=args.soliton_oversample,
            use_amp=use_amp,
            seed=args.seed + 100,
            save_ckpt_path=cand_ckpt,
            verbose=not args.quiet,
        )
        report["finetune"] = ft_info
        report["candidate_checkpoint"] = str(cand_ckpt)

        n_gate_openings = max(1, args.gate_games // 2)
        print(
            f"[run_self_play] Running paired XOT promotion gate "
            f"({2 * n_gate_openings} games, {args.gate_sims} sims/move)..."
        )
        gate_res, promoted = run_paired_xot_gate(
            candidate_model=candidate,
            base_model=model,
            device=device,
            num_openings=n_gate_openings,
            num_simulations=args.gate_sims,
            batch_leaves=args.batch_leaves,
            exact_endgame_empties=min(args.exact_empties, 10),
            seed=args.seed + 1000,
            verbose=not args.quiet,
        )
        print("  GATE: " + gate_res.summary_str())
        print(f"  VERDICT: {'PROMOTED' if promoted else 'HELD (not promoted)'}")

        if promoted:
            promoted_ckpt = out_dir / f"{model_type}_selfplay_promoted.pt"
            shutil.copyfile(cand_ckpt, promoted_ckpt)
            report["promoted_checkpoint"] = str(promoted_ckpt)

        report["gate"] = {
            **gate_res.to_dict(include_games=True),
            "promoted": bool(promoted),
        }

        report_path = out_dir / "selfplay_flywheel_report.json"
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"[run_self_play] Saved flywheel report to {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
