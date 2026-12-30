#!/usr/bin/env python
"""Turnkey CLI for Task-Partitioned Reptile/FOMAML Meta-Training & Adaptive MetaSearchPolicy Calibration."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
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

from othello_hopf.bench.profiler import profile_model  # noqa: E402
from othello_hopf.data import (  # noqa: E402
    OthelloPositionDataset,
    generate_xot_dataset,
    load_npz_dataset,
)
from othello_hopf.meta import (  # noqa: E402
    PhaseResidualCalibrator,
    ReptileConfig,
    ReptileMetaTrainer,
    evaluate_few_shot_adaptation,
    partition_tasks_by_regime,
    split_tasks_meta,
    train_erm_baseline,
)
from othello_hopf.models import (  # noqa: E402
    HopfConfig,
    HopfOthelloNet,
    IsoFlopResNet,
    ResNetConfig,
    TransformerConfig,
    VanillaRoPETransformer,
)


def _filter_dataclass_kwargs(cls: type, raw: dict[str, Any]) -> dict[str, Any]:
    valid = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in raw.items() if k in valid}


def load_checkpoint_model(
    ckpt_path: Optional[str],
    device: torch.device,
) -> tuple[nn.Module, str, dict[str, Any], str]:
    """Load any shared-schema checkpoint (`hopf`, `hopf_v5`, `resnet`, `transformer`) or fresh Hopf."""
    if ckpt_path is None or ckpt_path.lower() == "none":
        cfg = HopfConfig()
        model: nn.Module = HopfOthelloNet(cfg).to(device)
        model.eval()
        return model, "hopf", cfg.to_dict(), "HopfOthelloNet(fresh)"

    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt: dict[str, Any] = torch.load(path, map_location=device, weights_only=False)
    model_type = str(ckpt["model_type"]).lower()
    cfg_dict = dict(ckpt.get("config", {}))

    if model_type in ("hopf", "hopf_v4"):
        cfg = HopfConfig(**_filter_dataclass_kwargs(HopfConfig, cfg_dict))
        model = HopfOthelloNet(cfg)
    elif model_type in ("hopf_v5", "v5"):
        try:
            from othello_hopf import models as _m

            v5_cls = getattr(_m, "HopfV5SpinorNet")
            v5_cfg_cls = getattr(_m, "HopfV5Config")
            cfg = v5_cfg_cls(**_filter_dataclass_kwargs(v5_cfg_cls, cfg_dict))
            model = v5_cls(cfg)
        except Exception as exc:
            raise ValueError(f"Could not instantiate HopfV5SpinorNet from {path}: {exc}") from exc
    elif model_type in ("resnet", "d4_resnet"):
        cfg = ResNetConfig(**_filter_dataclass_kwargs(ResNetConfig, cfg_dict))
        model = IsoFlopResNet(cfg)
    elif model_type == "transformer":
        cfg = TransformerConfig(**_filter_dataclass_kwargs(TransformerConfig, cfg_dict))
        model = VanillaRoPETransformer(cfg)
    else:
        raise ValueError(f"Unsupported checkpoint model_type={model_type!r} in {path}")

    model.load_state_dict(ckpt["state_dict"])
    model.float().to(device)
    model.eval()
    return model, model_type, cfg.to_dict(), f"{model_type}:{path.stem}"


def _concat_datasets(datasets: list[OthelloPositionDataset]) -> OthelloPositionDataset:
    return OthelloPositionDataset(
        P=np.concatenate([d.P for d in datasets]),
        O=np.concatenate([d.O for d in datasets]),
        disc_target=np.concatenate([d.disc_target for d in datasets]),
        best_move=np.concatenate([d.best_move for d in datasets]),
        hardness=np.concatenate([d.hardness for d in datasets]),
        game_id=np.concatenate([d.game_id for d in datasets]),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Reptile/FOMAML Opening-Regime Meta-Training & Adaptive MetaSearchPolicy Calibration."
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Path to base checkpoint (omit or 'none' for fresh HopfOthelloNet).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to .npz Othello dataset (auto-generates small dev dataset if omitted).",
    )
    parser.add_argument(
        "--auto-games",
        type=int,
        default=48,
        help="Number of XOT games to auto-generate if --data is omitted (default: 48).",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        choices=("reptile", "fomaml"),
        default="reptile",
        help="First-order meta-learning algorithm (default: reptile).",
    )
    parser.add_argument("--num-tasks", type=int, default=8, help="Number of game-disjoint regime tasks (default: 8).")
    parser.add_argument("--val-task-frac", type=float, default=0.25, help="Fraction of tasks held out (default: 0.25).")
    parser.add_argument("--meta-iters", type=int, default=40, help="Outer meta-iterations (default: 40).")
    parser.add_argument("--meta-batch-size", type=int, default=4, help="Tasks per meta-iteration (default: 4).")
    parser.add_argument("--inner-steps", type=int, default=5, help="Inner-loop adaptation steps K (default: 5).")
    parser.add_argument("--inner-lr", type=float, default=1e-3, help="Inner-loop learning rate (default: 1e-3).")
    parser.add_argument("--meta-lr", type=float, default=0.20, help="Outer Reptile beta / FOMAML LR (default: 0.20).")
    parser.add_argument("--meta-lr-min", type=float, default=0.02, help="Final cosine meta LR (default: 0.02).")
    parser.add_argument("--inner-batch-size", type=int, default=64, help="Inner-loop batch size (default: 64).")
    parser.add_argument("--erm-warmstart-steps", type=int, default=0, help="Optional ERM warmstart steps (default: 0).")
    parser.add_argument("--eval-k-steps", type=int, default=5, help="Few-shot evaluation steps on held-out tasks (default: 5).")
    parser.add_argument("--skip-erm-baseline", action="store_true", help="Skip matched-step ERM comparison.")

    parser.add_argument(
        "--calibrate-search",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run PhaseResidualCalibrator and save meta_search_policy.json (default: True).",
    )
    parser.add_argument(
        "--calibrate-only",
        action="store_true",
        help="Skip meta-training and only calibrate MetaSearchPolicy on the loaded checkpoint.",
    )
    parser.add_argument("--z-alpha", type=float, default=2.0, help="Statistical z-score for MPC margin (default: 2.0).")
    parser.add_argument("--out-dir", type=str, default="runs/meta_phase2", help="Output directory.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, or cpu.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA BF16/FP16 AMP.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    return parser.parse_args(argv)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = _resolve_device(args.device)
    use_amp = not args.no_amp
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_model, model_type, cfg_dict, model_label = load_checkpoint_model(args.ckpt, device)

    if args.data is not None:
        dataset = load_npz_dataset(args.data)
        data_label = str(args.data)
    else:
        print(f"[run_meta_train] --data not provided; generating {args.auto_games} balanced XOT games...")
        dataset = generate_xot_dataset(
            num_games=args.auto_games,
            search_depth=3,
            exact_empties=8,
            seed=args.seed,
            verbose=False,
        )
        data_label = f"auto_xot_{args.auto_games}g"

    tasks = partition_tasks_by_regime(dataset, num_tasks=args.num_tasks, seed=args.seed)
    meta_train_tasks, meta_val_tasks = split_tasks_meta(
        tasks, val_frac=args.val_task_frac, seed=args.seed
    )

    # Hard zero-leakage assertion across meta-train and meta-val game IDs
    tr_gids = {g for t in meta_train_tasks for g in t.game_ids}
    va_gids = {g for t in meta_val_tasks for g in t.game_ids}
    if not tr_gids.isdisjoint(va_gids):
        raise RuntimeError(f"Game leakage detected between meta-train and meta-val: {tr_gids & va_gids}")

    print(
        f"[run_meta_train] model={model_label} | device={device} | data={data_label} "
        f"({len(dataset):,} pos) | tasks={len(tasks)} "
        f"(train={len(meta_train_tasks)} [{len(tr_gids)}g], val={len(meta_val_tasks)} [{len(va_gids)}g])"
    )
    for t in tasks:
        tag = "VAL  " if t in meta_val_tasks else "TRAIN"
        s = t.summary()
        print(
            f"  [{tag}] {s['name']:<32} | games={s['num_games']:>3d} | pos={s['num_positions']:>4d} "
            f"(sup={s['support_positions']}, qry={s['query_positions']}) | "
            f"emp={s['mean_empties']:4.1f} | hard={s['mean_hardness']:4.2f}"
        )

    report: dict[str, Any] = {
        "model_label": model_label,
        "model_type": model_type,
        "ckpt": args.ckpt,
        "data": data_label,
        "device": str(device),
        "tasks": [t.summary() for t in tasks],
        "meta_train_task_ids": [t.task_id for t in meta_train_tasks],
        "meta_val_task_ids": [t.task_id for t in meta_val_tasks],
    }

    target_model_for_calibration = base_model

    if not args.calibrate_only and args.meta_iters > 0:
        # 1. Base checkpoint zero-shot & few-shot baseline on unseen held-out tasks
        base_fs = evaluate_few_shot_adaptation(
            base_model,
            meta_val_tasks,
            k_steps=args.eval_k_steps,
            inner_lr=args.inner_lr,
            batch_size=args.inner_batch_size,
            use_amp=use_amp,
            seed=args.seed,
            device=device,
        )
        report["base_few_shot"] = base_fs.to_dict()

        # 2. Reptile / FOMAML meta-fine-tuning
        meta_model = copy.deepcopy(base_model)
        rcfg = ReptileConfig(
            algorithm=args.algorithm,
            meta_iters=args.meta_iters,
            meta_batch_size=args.meta_batch_size,
            inner_steps=args.inner_steps,
            inner_lr=args.inner_lr,
            meta_lr=args.meta_lr,
            meta_lr_min=args.meta_lr_min,
            inner_batch_size=args.inner_batch_size,
            erm_warmstart_steps=args.erm_warmstart_steps,
            use_amp=use_amp,
            seed=args.seed,
        )
        trainer = ReptileMetaTrainer(meta_model, config=rcfg, device=device)
        meta_train_rep = trainer.train(meta_train_tasks, meta_val_tasks, verbose=True)
        meta_fs = evaluate_few_shot_adaptation(
            meta_model,
            meta_val_tasks,
            k_steps=args.eval_k_steps,
            inner_lr=args.inner_lr,
            batch_size=args.inner_batch_size,
            use_amp=use_amp,
            seed=args.seed,
            device=device,
        )
        report["meta_train"] = meta_train_rep.to_dict()
        report["meta_few_shot"] = meta_fs.to_dict()

        # Save meta-fine-tuned checkpoint using exact shared checkpoint schema
        meta_ckpt_path = out_dir / f"{model_type}_meta_best.pt"
        prof = profile_model(meta_model).to_dict()
        torch.save(
            {
                "model_type": model_type,
                "config": cfg_dict,
                "state_dict": {k: v.detach().cpu().clone() for k, v in meta_model.state_dict().items()},
                "metrics": {
                    "meta_zero_shot_mae": meta_fs.mean_zero_shot_mae,
                    "meta_adapted_mae": meta_fs.mean_adapted_mae,
                    "meta_adaptation_gain": meta_fs.mean_adaptation_gain,
                },
                "profile": prof,
            },
            meta_ckpt_path,
        )
        report["meta_checkpoint"] = str(meta_ckpt_path)
        target_model_for_calibration = meta_model

        # 3. Matched-step Standard ERM baseline on exact same meta-train tasks
        erm_fs = None
        if not args.skip_erm_baseline:
            matched_steps = max(1, meta_train_rep.total_inner_steps // max(1, args.meta_batch_size))
            erm_model = train_erm_baseline(
                base_model,
                meta_train_tasks,
                total_steps=matched_steps,
                lr=args.inner_lr,
                batch_size=args.inner_batch_size,
                use_amp=use_amp,
                seed=args.seed,
                device=device,
            )
            erm_fs = evaluate_few_shot_adaptation(
                erm_model,
                meta_val_tasks,
                k_steps=args.eval_k_steps,
                inner_lr=args.inner_lr,
                batch_size=args.inner_batch_size,
                use_amp=use_amp,
                seed=args.seed,
                device=device,
            )
            report["erm_baseline_steps"] = matched_steps
            report["erm_few_shot"] = erm_fs.to_dict()

        # Print clean few-shot comparison scorecard
        print("\n" + "=" * 92)
        print(
            f"Held-Out Unseen Task Few-Shot Adaptation ({len(meta_val_tasks)} tasks, "
            f"K={args.eval_k_steps} steps, lr={args.inner_lr})"
        )
        print("-" * 92)
        print(
            f"{'Initialization':<26} | {'0-Shot MAE':>10} | {f'{args.eval_k_steps}-Step MAE':>10} | "
            f"{'Adapt Gain':>10} | {'0-Shot WDL':>10} | {f'{args.eval_k_steps}-Step WDL':>10}"
        )
        print("-" * 92)
        rows = [("Base Checkpoint", base_fs)]
        if erm_fs is not None:
            rows.append(("Standard ERM (matched)", erm_fs))
        rows.append((f"{args.algorithm.upper()} Meta-Init", meta_fs))
        for name, fs in rows:
            print(
                f"{name:<26} | {fs.mean_zero_shot_mae:>10.4f} | {fs.mean_adapted_mae:>10.4f} | "
                f"{fs.mean_adaptation_gain:>+10.4f} | {fs.mean_zero_shot_wdl_acc * 100:>9.1f}% | "
                f"{fs.mean_adapted_wdl_acc * 100:>9.1f}%"
            )
        print("=" * 92)

    if args.calibrate_search:
        # Calibrate on ALL phase positions of strictly held-out validation games (zero leakage!)
        val_mask = np.isin(dataset.game_id, list(va_gids))
        cal_ds = dataset.subset(np.flatnonzero(val_mask))
        calibrator = PhaseResidualCalibrator(z_alpha=args.z_alpha, use_amp=use_amp)
        policy = calibrator.calibrate(
            target_model_for_calibration,
            cal_ds,
            device=device,
            model_name=model_label,
        )
        print("\n" + policy.format_calibration_table())
        policy_path = policy.save(out_dir / "meta_search_policy.json")
        report["meta_search_policy_path"] = str(policy_path)
        report["meta_search_policy"] = policy.to_dict()
        print(f"[run_meta_train] Saved calibrated MetaSearchPolicy to {policy_path}")

    report_path = out_dir / "meta_train_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"[run_meta_train] Saved meta-training report to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
