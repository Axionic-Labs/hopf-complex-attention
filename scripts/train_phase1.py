#!/usr/bin/env python3
"""Phase-1 Pareto validation, Keldysh-GBDT stage calibration, operator ablation, and benchmarking.

Enforces ruthless empirical honesty:
- Exact MAC accounting via `profile_model` (including all analytical quaternion/gauge/scan MACs).
- Iso-FLOP baseline (`IsoFlopResNet` with `resnet.total_macs >= hopf.total_macs`) trained on the
  EXACT same game-ID train/val split, batch order, epochs, optimizer, loss, and D4 augmentation.
- Stage-by-stage Keldysh-GBDT MAE logging every epoch to catch Stage-2 regression immediately.
- Hardest-25% tactical subset Z2 soliton lift verified under BOTH dataset `hardness` top-25%
  AND laminar-error top-25%, alongside criticality gate selectivity (`hard25` vs `easy75`).
- Structured accuracy-per-MAC ablation suite dropping each physics operator one at a time.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Ensure `src/` is importable when invoked directly as `python scripts/train_phase1.py`
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from othello_hopf.bench import ModelProfile, benchmark_throughput, profile_model
from othello_hopf.data import (
    OthelloBatchCollator,
    OthelloPositionDataset,
    generate_xot_dataset,
    load_npz_dataset,
    save_npz_dataset,
    split_dataset_by_game,
)
from othello_hopf.game import bitboard as bb
from othello_hopf.losses import FreeEnergyConfig, KeldyshFreeEnergyLoss, disc_diff_to_wdl_target
from othello_hopf.models import (
    HopfConfig,
    HopfOthelloNet,
    HopfV5Config,
    HopfV5SpinorNet,
    IsoFlopResNet,
    ResNetConfig,
    TransformerConfig,
    VanillaRoPETransformer,
    match_resnet_to_hopf_budget,
    match_transformer_to_hopf_budget,
)

ABLATION_SPECS: list[tuple[str, str, str]] = [
    ("no_ray_holonomy", "use_ray_holonomy", "--disable-ray-holonomy"),
    ("no_chiral_perimeter", "use_chiral_perimeter", "--disable-chiral-perimeter"),
    ("no_plaquette_twist", "use_plaquette_twist", "--disable-plaquette-twist"),
    ("no_z2_soliton", "use_z2_soliton", "--disable-z2-soliton"),
    ("no_stability_bc", "use_stability_bc", "--disable-stability-bc"),
    ("no_betti_parity", "use_betti_parity", "--disable-betti-parity"),
    ("no_keldysh_ladder", "use_keldysh_ladder", "--disable-keldysh-ladder"),
]


# ---------------------------------------------------------------------------
# Reproducibility & Deterministic DataLoader Construction
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _build_dataloaders(
    train_ds: OthelloPositionDataset,
    val_ds: OthelloPositionDataset,
    batch_size: int,
    augment_d4: bool,
    seed: int,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Construct strictly reproducible train/val DataLoaders with matched D4 augmentation stream."""
    train_col = OthelloBatchCollator(augment_d4=augment_d4, seed=seed)
    val_col = OthelloBatchCollator(augment_d4=False, seed=seed + 1000)

    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=train_col,
        generator=gen,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=val_col,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Validation & Red-Team Diagnostics
# ---------------------------------------------------------------------------

def _compute_hard25_stats(
    hardness_score: torch.Tensor,
    err_laminar: torch.Tensor,
    err_final: torch.Tensor,
    gate_z2: torch.Tensor,
) -> dict[str, float | int]:
    """Exact hardest-25% subset analysis using deterministic top-k partitioning."""
    n = int(hardness_score.numel())
    k = max(1, int(math.ceil(0.25 * n)))
    _, top_idx = torch.topk(hardness_score, k=k, largest=True, sorted=False)
    hard_mask = torch.zeros(n, dtype=torch.bool)
    hard_mask[top_idx] = True
    easy_mask = ~hard_mask

    h_lam = float(err_laminar[hard_mask].mean().item())
    h_fin = float(err_final[hard_mask].mean().item())
    h_lift = h_lam - h_fin
    g_hard = float(gate_z2[hard_mask].mean().item())
    g_easy = float(gate_z2[easy_mask].mean().item()) if easy_mask.any() else g_hard

    return {
        "hard25_count": int(k),
        "hard25_mae_laminar": h_lam,
        "hard25_mae_final": h_fin,
        "hard25_z2_lift": h_lift,
        "z2_gate_hard25_mean": g_hard,
        "z2_gate_easy75_mean": g_easy,
        "z2_gate_selectivity": g_hard - g_easy,
    }


def _amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: KeldyshFreeEnergyLoss,
    device: torch.device,
    use_amp: bool,
    stage_mono_tol: float = 0.02,
) -> dict[str, Any]:
    """Run full-dataset validation collecting exact per-stage Keldysh MAEs, hard-25% Z2 lift,
    WDL accuracy, and legal-move masked policy top-1 accuracy.
    """
    model.eval()

    total_samples = 0
    loss_sums = {
        "loss_total": 0.0,
        "loss_disc": 0.0,
        "loss_wdl": 0.0,
        "loss_pol": 0.0,
        "link_energy": 0.0,
    }

    disc_targets_all: list[torch.Tensor] = []
    disc_final_all: list[torch.Tensor] = []
    disc_laminar_all: list[torch.Tensor] = []
    stage_discs_all: list[list[torch.Tensor]] = []
    gate_z2_all: list[torch.Tensor] = []
    hardness_all: list[torch.Tensor] = []

    wdl_correct = 0
    policy_correct = 0
    policy_valid = 0

    for batch in val_loader:
        x_sp = batch["spatial"].to(device, non_blocking=True)
        x_gl = batch["global"].to(device, non_blocking=True)
        disc_t = batch["disc_target"].to(device, dtype=torch.float32, non_blocking=True)
        pol_t = batch["policy_target"].to(device, dtype=torch.long, non_blocking=True)
        legal_m = batch["legal_mask"].to(device, dtype=torch.bool, non_blocking=True)
        hardness = batch["hardness"].detach().cpu().float().view(-1)

        bs = int(disc_t.shape[0])
        amp_dt = _amp_dtype(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
            out = model(x_sp, x_gl)
            _, b_metrics = criterion(out, disc_t, pol_t, legal_m)

        total_samples += bs
        for key in loss_sums:
            loss_sums[key] += b_metrics.get(key, 0.0) * bs

        # Collect full vectors on CPU for exact full-val quantiles & stage MAEs
        disc_targets_all.append(disc_t.detach().cpu().float())
        disc_final_all.append(out.disc_diff.detach().cpu().float())
        disc_laminar_all.append(out.laminar_disc_diff.detach().cpu().float())
        gate_z2_all.append(out.gate_z2.detach().cpu().float().view(-1))
        hardness_all.append(hardness)

        if not stage_discs_all:
            stage_discs_all = [[] for _ in range(len(out.stage_disc_diffs))]
        for s_idx, sd in enumerate(out.stage_disc_diffs):
            stage_discs_all[s_idx].append(sd.clamp(-64.0, 64.0).detach().cpu().float())

        # WDL accuracy
        wdl_t = disc_diff_to_wdl_target(disc_t)
        wdl_pred = out.wdl_logits.argmax(dim=-1)
        wdl_correct += int((wdl_pred == wdl_t).sum().item())

        # Legal-move masked policy top-1 accuracy
        valid_mask = pol_t >= 0
        if valid_mask.any():
            lg = out.policy_logits[valid_mask].float()
            tm = pol_t[valid_mask]
            lm = legal_m[valid_mask].clone()
            lm.scatter_(1, tm.unsqueeze(1), True)
            lg = lg.masked_fill(~lm, -1e9)
            pred_move = lg.argmax(dim=-1)
            policy_correct += int((pred_move == tm).sum().item())
            policy_valid += int(valid_mask.sum().item())

    y = torch.cat(disc_targets_all, dim=0)
    pred_fin = torch.cat(disc_final_all, dim=0)
    pred_lam = torch.cat(disc_laminar_all, dim=0)
    gate_vec = torch.cat(gate_z2_all, dim=0)
    hard_vec = torch.cat(hardness_all, dim=0)

    err_fin = (pred_fin - y).abs()
    err_lam = (pred_lam - y).abs()

    metrics: dict[str, Any] = {
        "num_val": total_samples,
        "loss_total": loss_sums["loss_total"] / max(1, total_samples),
        "loss_disc": loss_sums["loss_disc"] / max(1, total_samples),
        "loss_wdl": loss_sums["loss_wdl"] / max(1, total_samples),
        "loss_pol": loss_sums["loss_pol"] / max(1, total_samples),
        "link_energy": loss_sums["link_energy"] / max(1, total_samples),
        "mae_final": float(err_fin.mean().item()),
        "mae_laminar": float(err_lam.mean().item()),
        "wdl_acc": float(wdl_correct / max(1, total_samples)),
        "policy_top1_acc": float(policy_correct / policy_valid) if policy_valid > 0 else 0.0,
        "policy_valid_count": policy_valid,
        "z2_gate_mean": float(gate_vec.mean().item()),
        "hardness_std": float(hard_vec.std().item()) if total_samples > 1 else 0.0,
    }

    # Exact MAE at EVERY Keldysh stage: mae_s0, mae_s1, ..., mae_sK, (mae_sZ2)
    stage_maes: list[float] = []
    for s_idx, chunks in enumerate(stage_discs_all):
        s_pred = torch.cat(chunks, dim=0)
        s_mae = float((s_pred - y).abs().mean().item())
        metrics[f"mae_s{s_idx}"] = s_mae
        stage_maes.append(s_mae)
    metrics["stage_maes"] = stage_maes

    # Check whether laminar Keldysh stages stack monotonically without Stage-2 regression
    if isinstance(model, HopfOthelloNet):
        n_lam_extra = 1 if getattr(model, "spinor_loop", None) is not None else 0
        laminar_count = min(len(stage_maes), model.cfg.num_stages + n_lam_extra + 1)
    else:
        laminar_count = len(stage_maes)

    laminar_maes = stage_maes[:laminar_count]
    if len(laminar_maes) > 1:
        deltas = [laminar_maes[k] - laminar_maes[k - 1] for k in range(1, len(laminar_maes))]
        max_reg = max(0.0, max(deltas))
        mono_strict = all(d <= 0.0 for d in deltas)
        mono_tol = all(d <= stage_mono_tol for d in deltas)
        stage2_reg = bool(len(laminar_maes) > 2 and (laminar_maes[2] - laminar_maes[1] > stage_mono_tol))
    else:
        deltas = []
        max_reg = 0.0
        mono_strict = True
        mono_tol = True
        stage2_reg = False

    metrics["laminar_stage_deltas"] = deltas
    metrics["max_stage_regression"] = max_reg
    metrics["keldysh_monotonic_strict"] = mono_strict
    metrics["keldysh_monotonic"] = mono_tol
    metrics["stage2_regression_detected"] = stage2_reg

    # Hardest 25% subset analysis: BOTH dataset hardness top-25% AND laminar-error top-25%
    by_hardness = _compute_hard25_stats(hard_vec, err_lam, err_fin, gate_vec)
    by_lam_err = _compute_hard25_stats(err_lam, err_lam, err_fin, gate_vec)

    metrics["hard25_by_hardness"] = by_hardness
    metrics["hard25_by_laminar_error"] = by_lam_err

    # Canonical flat keys for concise epoch logging & JSON reporting
    metrics["hard25_mae_laminar"] = by_hardness["hard25_mae_laminar"]
    metrics["hard25_mae_final"] = by_hardness["hard25_mae_final"]
    metrics["hard25_z2_lift"] = by_hardness["hard25_z2_lift"]
    metrics["z2_gate_hard25_mean"] = by_hardness["z2_gate_hard25_mean"]
    metrics["z2_gate_easy75_mean"] = by_hardness["z2_gate_easy75_mean"]

    metrics["lam_err_hard25_mae_laminar"] = by_lam_err["hard25_mae_laminar"]
    metrics["lam_err_hard25_mae_final"] = by_lam_err["hard25_mae_final"]
    metrics["lam_err_hard25_z2_lift"] = by_lam_err["hard25_z2_lift"]
    metrics["lam_err_z2_gate_hard25_mean"] = by_lam_err["z2_gate_hard25_mean"]
    metrics["lam_err_z2_gate_easy75_mean"] = by_lam_err["z2_gate_easy75_mean"]

    return metrics


# ---------------------------------------------------------------------------
# Training Loop (Shared Identically by HopfOthelloNet, IsoFlopResNet, Ablations)
# ---------------------------------------------------------------------------

def train_single_model(
    model: nn.Module,
    model_type: str,
    cfg: HopfConfig | ResNetConfig,
    label: str,
    train_ds: OthelloPositionDataset,
    val_ds: OthelloPositionDataset,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    seed: int,
    device: torch.device,
    use_amp: bool,
    augment_d4: bool,
    num_workers: int,
    stage_mono_tol: float,
    ckpt_path: Optional[Path] = None,
    run_throughput: bool = True,
    use_compile: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train one model end-to-end with identical protocol, logging every epoch."""
    set_seed(seed)
    model = model.to(device)
    profile: ModelProfile = profile_model(model)
    exec_model: nn.Module = model
    if use_compile and hasattr(torch, "compile"):
        try:
            exec_model = torch.compile(model)
            if verbose:
                print(f"[{label}] torch.compile enabled (Triton/Inductor fusion active)", flush=True)
        except Exception as exc:
            if verbose:
                print(f"[{label}] torch.compile unavailable ({exc}); continuing eager.", flush=True)
            exec_model = model

    train_loader, val_loader = _build_dataloaders(
        train_ds=train_ds,
        val_ds=val_ds,
        batch_size=batch_size,
        augment_d4=augment_d4,
        seed=seed,
        num_workers=num_workers,
    )

    criterion = KeldyshFreeEnergyLoss(FreeEnergyConfig())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.05
    )
    amp_dt = _amp_dtype(device)
    use_scaler = use_amp and device.type == "cuda" and amp_dt == torch.float16
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_scaler)

    if verbose:
        print(f"\n{'=' * 96}")
        print(
            f"[{label}] type={model_type} | params={profile.params:,} | "
            f"total_macs={profile.total_macs:,} (mod={profile.module_macs:,}, phys={profile.physics_op_macs:,}) | "
            f"laminar={profile.laminar_macs:,} | exp25%_z2={profile.expected_macs_25pct_z2:,} | "
            f"stage0={profile.stage0_macs:,}"
        )
        print(f"{'=' * 96}")

    best_mae = float("inf")
    best_epoch = 0
    best_metrics: dict[str, Any] = {}
    best_state_dict: dict[str, torch.Tensor] = {}
    history: list[dict[str, Any]] = []

    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()

        tr_samples = 0
        tr_loss_sum = 0.0
        tr_mae_sum = 0.0

        for batch in train_loader:
            x_sp = batch["spatial"].to(device, non_blocking=True)
            x_gl = batch["global"].to(device, non_blocking=True)
            disc_t = batch["disc_target"].to(device, dtype=torch.float32, non_blocking=True)
            pol_t = batch["policy_target"].to(device, dtype=torch.long, non_blocking=True)
            legal_m = batch["legal_mask"].to(device, dtype=torch.bool, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
                out = exec_model(x_sp, x_gl)
                loss, b_metrics = criterion(out, disc_t, pol_t, legal_m)

            if use_scaler:
                scaler.scale(loss).backward()
                if grad_clip > 0.0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            bs = int(disc_t.shape[0])
            tr_samples += bs
            tr_loss_sum += b_metrics["loss_total"] * bs
            tr_mae_sum += b_metrics["mae_final"] * bs

        scheduler.step()

        val_metrics = evaluate_model(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            stage_mono_tol=stage_mono_tol,
        )
        ep_sec = time.perf_counter() - ep_t0
        val_metrics["epoch"] = ep
        val_metrics["train_loss"] = tr_loss_sum / max(1, tr_samples)
        val_metrics["train_mae"] = tr_mae_sum / max(1, tr_samples)
        val_metrics["lr"] = float(optimizer.param_groups[0]["lr"])
        val_metrics["epoch_sec"] = round(ep_sec, 2)
        history.append(val_metrics)

        if val_metrics["mae_final"] < best_mae:
            best_mae = val_metrics["mae_final"]
            best_epoch = ep
            best_metrics = copy.deepcopy(val_metrics)
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            if ckpt_path is not None:
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_type": model_type,
                        "config": cfg.to_dict(),
                        "state_dict": best_state_dict,
                        "metrics": best_metrics,
                        "profile": profile.to_dict(),
                    },
                    ckpt_path,
                )

        if verbose:
            stage_str = " -> ".join(
                f"s{i}={m:.3f}" for i, m in enumerate(val_metrics["stage_maes"])
            )
            mono_tag = "MONO_OK" if val_metrics["keldysh_monotonic"] else "STAGE_REGR!"
            if val_metrics["stage2_regression_detected"]:
                mono_tag = "STAGE2_REGR!"
            print(
                f"Ep {ep:02d}/{epochs:02d} ({ep_sec:4.1f}s) | "
                f"tr_mae={val_metrics['train_mae']:.3f} | "
                f"val_mae={val_metrics['mae_final']:.3f} (lam={val_metrics['mae_laminar']:.3f}) | "
                f"wdl={val_metrics['wdl_acc'] * 100:5.1f}% | "
                f"pol@1={val_metrics['policy_top1_acc'] * 100:5.1f}% | "
                f"[{mono_tag}] {stage_str}",
                flush=True,
            )
            if model_type == "hopf":
                hb = val_metrics["hard25_by_hardness"]
                lb = val_metrics["hard25_by_laminar_error"]
                print(
                    f"         Hard25(hardness): lam={hb['hard25_mae_laminar']:.3f} fin={hb['hard25_mae_final']:.3f} "
                    f"z2_lift={hb['hard25_z2_lift']:+.4f} gate(H/E)={hb['z2_gate_hard25_mean']:.3f}/{hb['z2_gate_easy75_mean']:.3f} | "
                    f"Hard25(lam_err): lam={lb['hard25_mae_laminar']:.3f} fin={lb['hard25_mae_final']:.3f} "
                    f"z2_lift={lb['hard25_z2_lift']:+.4f} gate(H/E)={lb['z2_gate_hard25_mean']:.3f}/{lb['z2_gate_easy75_mean']:.3f}",
                    flush=True,
                )

    total_train_sec = time.perf_counter() - t_start

    # Restore best checkpoint weights before saving & throughput benchmarking
    model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})

    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        # STRICT CHECKPOINT INTERFACE CONTRACT
        checkpoint = {
            "model_type": model_type,
            "config": cfg.to_dict(),
            "state_dict": best_state_dict,
            "metrics": best_metrics,
            "profile": profile.to_dict(),
        }
        torch.save(checkpoint, ckpt_path)

    throughput: dict[int, dict[str, float]] = {}
    if run_throughput:
        throughput = benchmark_throughput(
            model, batch_sizes=(32, 128, 512), warmup=5, iters=20, amp=use_amp
        )
        if verbose:
            tp_str = " | ".join(
                f"bs={bs}: {info['ms_per_batch']:.2f}ms ({info['boards_per_sec']:,.0f} b/s)"
                for bs, info in throughput.items()
            )
            print(f"[{label}] Best Ep={best_epoch} MAE={best_mae:.4f} | Throughput: {tp_str}")

    return {
        "label": label,
        "model_type": model_type,
        "config": cfg.to_dict(),
        "profile": profile.to_dict(),
        "throughput": {str(k): v for k, v in throughput.items()},
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "history": history,
        "train_seconds": round(total_train_sec, 2),
        "checkpoint": str(ckpt_path) if ckpt_path is not None else None,
    }


# ---------------------------------------------------------------------------
# Ablation Suite & Accuracy-per-MAC Scorecard
# ---------------------------------------------------------------------------

def _best_up_to_epoch(history: list[dict[str, Any]], max_ep: int) -> dict[str, Any]:
    sliced = history[:max_ep] if len(history) >= max_ep else history
    return min(sliced, key=lambda m: m["mae_final"])


def run_ablation_suite(
    base_cfg: HopfConfig,
    anchor_result: dict[str, Any],
    train_ds: OthelloPositionDataset,
    val_ds: OthelloPositionDataset,
    args: argparse.Namespace,
    device: torch.device,
    use_amp: bool,
) -> list[dict[str, Any]]:
    """Drop each physics operator one at a time and evaluate accuracy-per-MAC rigorously."""
    abl_epochs = args.ablation_epochs if args.ablation_epochs is not None else args.epochs
    anchor_at_ep = _best_up_to_epoch(anchor_result["history"], abl_epochs)
    anchor_mae = float(anchor_at_ep["mae_final"])
    anchor_macs = int(anchor_result["profile"]["total_macs"])

    print(f"\n{'#' * 96}")
    print(
        f"PHASE-1 OPERATOR ACCURACY-PER-MAC ABLATION SUITE "
        f"(epochs={abl_epochs}, anchor_mae={anchor_mae:.4f}, anchor_macs={anchor_macs:,})"
    )
    print(f"{'#' * 96}")

    results: list[dict[str, Any]] = []
    for name, field_name, cli_flag in ABLATION_SPECS:
        if not getattr(base_cfg, field_name):
            continue
        abl_cfg = copy.deepcopy(base_cfg)
        setattr(abl_cfg, field_name, False)
        abl_model = HopfOthelloNet(abl_cfg)
        res = train_single_model(
            model=abl_model,
            model_type="hopf",
            cfg=abl_cfg,
            label=f"Ablation:{name}",
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=abl_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            seed=args.seed,
            device=device,
            use_amp=use_amp,
            augment_d4=args.augment_d4,
            num_workers=args.num_workers,
            stage_mono_tol=args.stage_mono_tol,
            ckpt_path=None,
            run_throughput=False,
            verbose=False,
        )
        abl_mae = float(res["best_metrics"]["mae_final"])
        abl_macs = int(res["profile"]["total_macs"])
        delta_mae = abl_mae - anchor_mae  # > 0 means removing operator HURT accuracy (operator helped!)
        delta_macs = anchor_macs - abl_macs  # > 0 means operator costs extra MACs

        if delta_mae <= 0.0:
            verdict = "DROP (no MAE gain)"
            gain_per_m_mac = 0.0 if delta_macs <= 0 else delta_mae / (delta_macs / 1e6)
        elif delta_macs <= 0:
            verdict = "KEEP (free MAE gain)"
            gain_per_m_mac = float("inf")
        else:
            gain_per_m_mac = delta_mae / (delta_macs / 1e6)
            verdict = "KEEP" if delta_mae >= 0.01 else "AUDIT (marginal)"

        entry = {
            "name": name,
            "disabled_field": field_name,
            "cli_flag": cli_flag,
            "epochs": abl_epochs,
            "params": res["profile"]["params"],
            "total_macs": abl_macs,
            "physics_op_macs": res["profile"]["physics_op_macs"],
            "val_mae": abl_mae,
            "val_wdl_acc": float(res["best_metrics"]["wdl_acc"]),
            "val_policy_top1_acc": float(res["best_metrics"]["policy_top1_acc"]),
            "keldysh_monotonic": bool(res["best_metrics"]["keldysh_monotonic"]),
            "delta_mae_when_removed": delta_mae,
            "delta_macs_saved": delta_macs,
            "mae_gain_per_m_mac": None if math.isinf(gain_per_m_mac) else gain_per_m_mac,
            "verdict": verdict,
        }
        results.append(entry)

    # Print crisp Accuracy-per-MAC Scorecard Table
    print("\n" + "=" * 118)
    print(
        f"{'Variant':<24} | {'Params':>9} | {'MACs(M)':>8} | {'Val MAE':>8} | "
        f"{'dMAE':>8} | {'dMAC(M)':>8} | {'dMAE/M-MAC':>10} | {'WDL%':>6} | {'Verdict'}"
    )
    print("-" * 118)
    print(
        f"{'HopfOthelloNet (Full)':<24} | {anchor_result['profile']['params']:>9,} | "
        f"{anchor_macs / 1e6:>8.3f} | {anchor_mae:>8.4f} | {'0.0000':>8} | {'0.000':>8} | "
        f"{'ANCHOR':>10} | {anchor_at_ep['wdl_acc'] * 100:>5.1f}% | ANCHOR"
    )
    for e in results:
        g_str = "FREE" if e["mae_gain_per_m_mac"] is None else f"{e['mae_gain_per_m_mac']:+.4f}"
        print(
            f"{('- ' + e['name']):<24} | {e['params']:>9,} | "
            f"{e['total_macs'] / 1e6:>8.3f} | {e['val_mae']:>8.4f} | "
            f"{e['delta_mae_when_removed']:>+8.4f} | {e['delta_macs_saved'] / 1e6:>8.3f} | "
            f"{g_str:>10} | {e['val_wdl_acc'] * 100:>5.1f}% | {e['verdict']}"
        )
    print("=" * 118)
    return results


# ---------------------------------------------------------------------------
# CLI & Main Entry Point
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase-1 Pareto validation, ablation, and benchmarking for HopfOthelloNet vs IsoFlopResNet."
    )
    # Data options
    parser.add_argument("--data", type=Path, default=None, help="Path to .npz Othello dataset.")
    parser.add_argument(
        "--auto-generate",
        action="store_true",
        help="Automatically generate balanced XOT dataset if --data is omitted or missing.",
    )
    parser.add_argument("--num-games", type=int, default=200, help="Games to generate with --auto-generate.")
    parser.add_argument("--search-depth", type=int, default=4, help="C++ PVS depth for --auto-generate.")
    parser.add_argument("--endgame-empties", type=int, default=10, help="Exact endgame empties for --auto-generate.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Game-level held-out validation ratio.")

    # Training & hardware options
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase1"), help="Output directory for checkpoints & report.")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs.")
    parser.add_argument(
        "--ablation-epochs",
        type=int,
        default=None,
        help="Optional epoch count for --run-ablation-suite (defaults to --epochs).",
    )
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (0 recommended on Windows).")
    parser.add_argument("--lr", type=float, default=2e-3, help="Peak AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient L2 norm clip (0 disables).")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, cpu.")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="Enable CUDA AMP.")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (recommended on Colab/Linux Triton!).")
    parser.add_argument("--augment-d4", action=argparse.BooleanOptionalAction, default=True, help="Enable D4 augmentation.")
    parser.add_argument("--stage-mono-tol", type=float, default=0.02, help="Disc tolerance for monotonic Keldysh check.")

    # Hopf architecture hyperparameters
    parser.add_argument("--spinor-channels", type=int, default=8, help="SU(2) spinor channels C.")
    parser.add_argument("--num-stages", type=int, default=4, help="Number of Keldysh gauge stages K.")
    parser.add_argument("--stage-hidden", type=int, default=48, help="Hidden channels inside each Keldysh stage.")
    parser.add_argument("--num-phases", type=int, default=15, help="Number of PhaseTreeHead leaves.")
    parser.add_argument("--phase-head-hidden", type=int, default=48, help="Hidden dim of PhaseTreeHead.")
    parser.add_argument("--use-spinor-loop", action="store_true", help="Enable v4 Brain-Lagrangian ComplexOmegaGammaSpinorLoop stage.")
    parser.add_argument("--spinor-loops", type=int, default=4, help="Recurrent loop count T in ComplexOmegaGammaSpinorLoop.")
    parser.add_argument("--spinor-heads", type=int, default=4, help="Complex CTC attention heads H in ComplexOmegaGammaSpinorLoop.")

    # Operator ablation flags
    parser.add_argument("--disable-ray-holonomy", action="store_true", help="Ablate RayHolonomy.")
    parser.add_argument("--disable-chiral-perimeter", action="store_true", help="Ablate ChiralPerimeterInflow.")
    parser.add_argument("--disable-plaquette-twist", action="store_true", help="Ablate PlaquetteTwist.")
    parser.add_argument("--disable-z2-soliton", action="store_true", help="Ablate AdaptiveZ2Soliton.")
    parser.add_argument("--disable-stability-bc", action="store_true", help="Ablate Dirichlet stability BC.")
    parser.add_argument("--disable-betti-parity", action="store_true", help="Ablate Betti-0 empty parity.")
    parser.add_argument("--disable-keldysh-ladder", action="store_true", help="Ablate zero-init Keldysh additive ladder.")

    # Comparison & ablation suite
    parser.add_argument(
        "--compare-resnet",
        action="store_true",
        help="Build MAC-matched IsoFlopResNet and train on the exact same split/schedule.",
    )
    parser.add_argument(
        "--compare-d4-resnet",
        action="store_true",
        help="Also train a strictly D4-equivariant IsoFlopResNet control (isolates gauge/soliton gain over D4!).",
    )
    parser.add_argument(
        "--compare-v4-spinor-loop",
        action="store_true",
        help="Also train MAC-matched v4 Hopf+ComplexOmegaGammaSpinorLoop (num_stages=2 + 4-loop complex (omega,gamma) CTC).",
    )
    parser.add_argument(
        "--compare-transformer",
        action="store_true",
        help="Also train MAC-matched real-vector 2D-RoPE VanillaRoPETransformer (Control C: scar-tissue test).",
    )
    parser.add_argument(
        "--compare-v5",
        action="store_true",
        help="Also train TensorCore-native exact-D4 HopfV5SpinorNet (<=10.6M MACs).",
    )
    parser.add_argument(
        "--v5-genome-json",
        type=Path,
        default=None,
        help="Optional evolved ArchGenome / HopfV5Config JSON file for --compare-v5.",
    )
    parser.add_argument(
        "--run-ablation-suite",
        action="store_true",
        help="Run leave-one-out operator ablation suite and print accuracy-per-MAC scorecard.",
    )

    args = parser.parse_args(argv)
    if args.data is None and not args.auto_generate:
        parser.error("Provide --data <path.npz> or pass --auto-generate to synthesize an XOT dataset.")
    return args


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    device = _resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")

    print(
        f"Phase-1 Lab Runner | device={device} | amp={use_amp} | d4_aug={args.augment_d4} | "
        f"cpp_core={bb.has_cpp_core()} | seed={args.seed}"
    )

    # 1. Load or auto-generate dataset
    if args.data is not None and args.data.exists():
        dataset = load_npz_dataset(args.data)
        data_source = str(args.data)
    elif args.auto_generate:
        save_npz = args.data if args.data is not None else (args.out_dir / "auto_xot_dataset.npz")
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

    # 2. Strict game-ID train/val split (zero within-game leakage!)
    train_ds, val_ds = split_dataset_by_game(dataset, val_frac=args.val_ratio, seed=args.seed)
    overlap = set(train_ds.game_id.tolist()).intersection(set(val_ds.game_id.tolist()))
    if overlap:
        raise RuntimeError(
            f"DATA LEAKAGE DETECTED: {len(overlap)} game IDs appear in both train and val splits!"
        )
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(
            f"Empty split (train={len(train_ds)}, val={len(val_ds)}); increase --num-games or check dataset."
        )

    print(
        f"Dataset ready ({data_source}): total={len(dataset):,} | "
        f"train={len(train_ds):,} ({len(np.unique(train_ds.game_id))} games) | "
        f"val={len(val_ds):,} ({len(np.unique(val_ds.game_id))} games) | game_split_disjoint=True"
    )

    # 3. Build & train HopfOthelloNet
    hopf_cfg = HopfConfig(
        spinor_channels=args.spinor_channels,
        num_stages=args.num_stages,
        stage_hidden=args.stage_hidden,
        num_phase_leaves=args.num_phases,
        phase_head_hidden=args.phase_head_hidden,
        use_ray_holonomy=not args.disable_ray_holonomy,
        use_chiral_perimeter=not args.disable_chiral_perimeter,
        use_plaquette_twist=not args.disable_plaquette_twist,
        use_z2_soliton=not args.disable_z2_soliton,
        use_stability_bc=not args.disable_stability_bc,
        use_betti_parity=not args.disable_betti_parity,
        use_keldysh_ladder=not args.disable_keldysh_ladder,
        use_spinor_loop=args.use_spinor_loop,
        spinor_loops=args.spinor_loops,
        spinor_heads=args.spinor_heads,
    )
    set_seed(args.seed)
    hopf_model = HopfOthelloNet(hopf_cfg)

    hopf_result = train_single_model(
        model=hopf_model,
        model_type="hopf",
        cfg=hopf_cfg,
        label="HopfOthelloNet",
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=args.seed,
        device=device,
        use_amp=use_amp,
        augment_d4=args.augment_d4,
        num_workers=args.num_workers,
        stage_mono_tol=args.stage_mono_tol,
        ckpt_path=args.out_dir / "hopf_best.pt",
        run_throughput=True,
        use_compile=args.compile,
        verbose=True,
    )

    report: dict[str, Any] = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "environment": {
            "device": str(device),
            "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_version": torch.__version__,
            "cpp_core_active": bb.has_cpp_core(),
            "amp_enabled": use_amp,
        },
        "dataset": {
            "source": data_source,
            "summary": dataset.summary(),
            "num_total": len(dataset),
            "num_train": len(train_ds),
            "num_val": len(val_ds),
            "num_train_games": int(np.unique(train_ds.game_id).size),
            "num_val_games": int(np.unique(val_ds.game_id).size),
            "game_split_disjoint": True,
        },
        "hopf": hopf_result,
    }

    # 4. Optional MAC-matched IsoFlopResNet comparison on the EXACT same split & schedule
    if args.compare_resnet:
        set_seed(args.seed)
        fresh_hopf_for_match = HopfOthelloNet(hopf_cfg)
        resnet_cfg, resnet_model = match_resnet_to_hopf_budget(fresh_hopf_for_match, prefer_ge=True)
        resnet_result = train_single_model(
            model=resnet_model,
            model_type="resnet",
            cfg=resnet_cfg,
            label=f"IsoFlopResNet(ch={resnet_cfg.channels},blk={resnet_cfg.num_blocks})",
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            seed=args.seed,
            device=device,
            use_amp=use_amp,
            augment_d4=args.augment_d4,
            num_workers=args.num_workers,
            stage_mono_tol=args.stage_mono_tol,
            ckpt_path=args.out_dir / "resnet_best.pt",
            run_throughput=True,
            use_compile=args.compile,
            verbose=True,
        )
        report["resnet"] = resnet_result

        h_macs = int(hopf_result["profile"]["total_macs"])
        r_macs = int(resnet_result["profile"]["total_macs"])
        h_mae = float(hopf_result["best_metrics"]["mae_final"])
        r_mae = float(resnet_result["best_metrics"]["mae_final"])
        h_wdl = float(hopf_result["best_metrics"]["wdl_acc"])
        r_wdl = float(resnet_result["best_metrics"]["wdl_acc"])
        h_pol = float(hopf_result["best_metrics"]["policy_top1_acc"])
        r_pol = float(resnet_result["best_metrics"]["policy_top1_acc"])

        comp = {
            "resnet_macs_ge_hopf": r_macs >= h_macs,
            "mac_ratio_resnet_over_hopf": round(r_macs / max(1, h_macs), 4),
            "mae_delta_hopf_minus_resnet": round(h_mae - r_mae, 5),
            "wdl_acc_delta_hopf_minus_resnet": round(h_wdl - r_wdl, 5),
            "policy_top1_delta_hopf_minus_resnet": round(h_pol - r_pol, 5),
            "hopf_wins_isoflop_pareto": bool(r_macs >= h_macs and h_mae < r_mae and h_wdl >= r_wdl),
        }
        report["comparison"] = comp

        print("\n" + "=" * 96)
        print("PHASE-1 ISO-FLOP HEAD-TO-HEAD SUMMARY (HopfOthelloNet vs IsoFlopResNet)")
        print("-" * 96)
        print(
            f"MACs   : Hopf={h_macs:,} (exp25%_Z2={hopf_result['profile']['expected_macs_25pct_z2']:,}) | "
            f"ResNet={r_macs:,} (ratio={comp['mac_ratio_resnet_over_hopf']:.3f}x, >=Hopf: {comp['resnet_macs_ge_hopf']})"
        )
        print(
            f"Val MAE: Hopf={h_mae:.4f} | ResNet={r_mae:.4f} | "
            f"Delta(Hopf-ResNet)={comp['mae_delta_hopf_minus_resnet']:+.4f}"
        )
        print(
            f"WDL Acc: Hopf={h_wdl * 100:.2f}% | ResNet={r_wdl * 100:.2f}% | "
            f"Policy@1: Hopf={h_pol * 100:.2f}% | ResNet={r_pol * 100:.2f}%"
        )
        print(
            f"Gate O1-B (Iso-FLOP Pareto Win): {'PASS' if comp['hopf_wins_isoflop_pareto'] else 'FAIL'}"
        )
        print("=" * 96)

    # 4b. Optional strictly D4-equivariant IsoFlopResNet control (isolates gauge/soliton gain over D4!)
    if args.compare_d4_resnet:
        set_seed(args.seed)
        fresh_hopf_d4 = HopfOthelloNet(hopf_cfg)
        d4_cfg, d4_model = match_resnet_to_hopf_budget(
            fresh_hopf_d4, prefer_ge=True, d4_equivariant=True
        )
        d4_result = train_single_model(
            model=d4_model,
            model_type="resnet",
            cfg=d4_cfg,
            label=f"D4EquivResNet(ch={d4_cfg.channels},blk={d4_cfg.num_blocks})",
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            seed=args.seed,
            device=device,
            use_amp=use_amp,
            augment_d4=args.augment_d4,
            num_workers=args.num_workers,
            stage_mono_tol=args.stage_mono_tol,
            ckpt_path=args.out_dir / "d4_resnet_best.pt",
            run_throughput=True,
            use_compile=args.compile,
            verbose=True,
        )
        report["d4_resnet"] = d4_result

    # 4c. Optional v4 Brain-Lagrangian Hopf + ComplexOmegaGammaSpinorLoop (MAC-matched iso-FLOP!)
    if args.compare_v4_spinor_loop:
        set_seed(args.seed)
        v4_cfg = copy.deepcopy(hopf_cfg)
        v4_cfg.num_stages = max(1, hopf_cfg.num_stages - 2)
        v4_cfg.use_spinor_loop = True
        v4_cfg.spinor_loops = args.spinor_loops
        v4_cfg.spinor_heads = args.spinor_heads
        v4_model = HopfOthelloNet(v4_cfg)
        v4_result = train_single_model(
            model=v4_model,
            model_type="hopf",
            cfg=v4_cfg,
            label=f"HopfV4-SpinorLoop(K={v4_cfg.num_stages},T={v4_cfg.spinor_loops})",
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            seed=args.seed,
            device=device,
            use_amp=use_amp,
            augment_d4=args.augment_d4,
            num_workers=args.num_workers,
            stage_mono_tol=args.stage_mono_tol,
            ckpt_path=args.out_dir / "hopf_v4_spinor_loop_best.pt",
            run_throughput=True,
            use_compile=args.compile,
            verbose=True,
        )
        report["hopf_v4_spinor_loop"] = v4_result

    # 4d. Optional Control C: MAC-matched real-vector 2D-RoPE VanillaRoPETransformer (scar-tissue test)
    if args.compare_transformer:
        set_seed(args.seed)
        fresh_hopf_tf = HopfOthelloNet(hopf_cfg)
        tf_cfg, tf_model = match_transformer_to_hopf_budget(fresh_hopf_tf, prefer_ge=True)
        tf_result = train_single_model(
            model=tf_model,
            model_type="transformer",
            cfg=tf_cfg,
            label=f"VanillaRoPETransformer(D={tf_cfg.embed_dim},L={tf_cfg.num_layers},H={tf_cfg.num_heads})",
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            seed=args.seed,
            device=device,
            use_amp=use_amp,
            augment_d4=args.augment_d4,
            num_workers=args.num_workers,
            stage_mono_tol=args.stage_mono_tol,
            ckpt_path=args.out_dir / "transformer_best.pt",
            run_throughput=True,
            use_compile=args.compile,
            verbose=True,
        )
        report["transformer"] = tf_result

    # 4e. Optional TensorCore-native exact-D4 HopfV5SpinorNet (or evolved genome!)
    if args.compare_v5:
        set_seed(args.seed)
        if args.v5_genome_json is not None and args.v5_genome_json.exists():
            raw_g = json.loads(args.v5_genome_json.read_text(encoding="utf-8"))
            g_dict = raw_g.get("genome", raw_g)
            valid_v5 = {f.name for f in dataclasses.fields(HopfV5Config)}
            v5_cfg = HopfV5Config(**{k: v for k, v in g_dict.items() if k in valid_v5})
            v5_label = f"HopfV5-Evolved(Dc={v5_cfg.complex_dim},L={v5_cfg.num_blocks},ray={v5_cfg.stem_ray_channels})"
        else:
            v5_cfg = HopfV5Config(
                num_phase_leaves=args.num_phases,
                phase_head_hidden=args.phase_head_hidden,
            )
            v5_label = f"HopfV5-SpinorNet(Dc={v5_cfg.complex_dim},L={v5_cfg.num_blocks},ray={v5_cfg.stem_ray_channels})"
        v5_model = HopfV5SpinorNet(v5_cfg)
        v5_result = train_single_model(
            model=v5_model,
            model_type="hopf_v5",
            cfg=v5_cfg,
            label=v5_label,
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            seed=args.seed,
            device=device,
            use_amp=use_amp,
            augment_d4=args.augment_d4,
            num_workers=args.num_workers,
            stage_mono_tol=args.stage_mono_tol,
            ckpt_path=args.out_dir / "hopf_v5_best.pt",
            run_throughput=True,
            use_compile=args.compile,
            verbose=True,
        )
        report["hopf_v5"] = v5_result

    # 5. Optional leave-one-out operator ablation suite
    if args.run_ablation_suite:
        report["ablation_suite"] = run_ablation_suite(
            base_cfg=hopf_cfg,
            anchor_result=hopf_result,
            train_ds=train_ds,
            val_ds=val_ds,
            args=args,
            device=device,
            use_amp=use_amp,
        )

    report_path = args.out_dir / "phase1_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nSaved Phase-1 report -> {report_path}")
    return report


if __name__ == "__main__":
    main()
