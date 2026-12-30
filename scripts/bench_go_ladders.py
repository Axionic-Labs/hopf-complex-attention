"""Pillar 5 Benchmark: 19x19 Full-Board Go Ladder Reading — Kogge-Stone RayHolonomy vs Iso-FLOP CNNs.

Generates a strictly balanced 50/50 19x19 Go ladder dataset certified by `solve_ladder_exact`
(with hard off-corridor White decoy stones matching exact breaker distances so global-pooling and
stone-count shortcuts fail!), then trains:
  1. `HopfGoNet` (1-2 stages of 5-step Kogge-Stone GeneralizedRayHolonomy + optional Plaquette/SpinorLoop)
  2. `IsoFlopGoResNet` (MAC-matched KataGo-style Pre-Act SE-ResNet, MAC_resnet >= MAC_hopf)
  3. `D4EquivGoResNet` (MAC-matched strictly D4-equivariant SE-ResNet control)

Reports exact MAC budgets, overall accuracy, short-range (5-8) vs long-range (9-15) accuracy,
per-distance accuracy breakdown, and saves JSON results.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from othello_hopf.go.board import generate_19x19_ladder_dataset
from othello_hopf.go.hopf_go_net import (
    HopfGoConfig,
    HopfGoNet,
    match_go_resnet_to_hopf_budget,
    profile_go_model,
)


def _evaluate_model(
    model: nn.Module,
    val_sp: torch.Tensor,
    val_gl: torch.Tensor,
    val_lbl: torch.Tensor,
    val_dist: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, object]:
    model.eval()
    logits_all: list[torch.Tensor] = []
    n = val_sp.shape[0]
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = val_sp[i : i + batch_size].to(device, non_blocking=True)
            gb = val_gl[i : i + batch_size].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(xb, gb)
            logits_all.append(out.value_logit.float().cpu())

    logits = torch.cat(logits_all, dim=0)
    bce = float(F.binary_cross_entropy_with_logits(logits, val_lbl.float()).item())
    preds = (logits > 0.0).long()
    correct = (preds == val_lbl).float()
    overall_acc = float(correct.mean().item())

    short_mask = val_dist <= 8
    long_mask = val_dist >= 9
    short_acc = float(correct[short_mask].mean().item()) if bool(short_mask.any()) else float("nan")
    long_acc = float(correct[long_mask].mean().item()) if bool(long_mask.any()) else float("nan")

    per_dist: dict[str, dict[str, float | int]] = {}
    for d in sorted(set(int(x) for x in val_dist.tolist())):
        dm = val_dist == d
        per_dist[str(d)] = {
            "count": int(dm.sum().item()),
            "acc": round(float(correct[dm].mean().item()), 4),
        }

    return {
        "overall_acc": round(overall_acc, 4),
        "short_acc_le8": round(short_acc, 4),
        "long_acc_ge9": round(long_acc, 4),
        "val_bce": round(bce, 4),
        "per_distance": per_dist,
    }


def _train_one_model(
    name: str,
    model: nn.Module,
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    use_bf16: bool,
    seed: int,
) -> dict[str, object]:
    torch.manual_seed(seed)
    profile = profile_go_model(model, board_size=19)
    model = model.to(device)

    tr_sp = torch.from_numpy(train_data["spatial"])
    tr_gl = torch.from_numpy(train_data["global_feat"])
    tr_lbl = torch.from_numpy(train_data["label"])
    va_sp = torch.from_numpy(val_data["spatial"])
    va_gl = torch.from_numpy(val_data["global_feat"])
    va_lbl = torch.from_numpy(val_data["label"])
    va_dist = torch.from_numpy(val_data["distance"])

    loader = DataLoader(
        TensorDataset(tr_sp, tr_gl, tr_lbl),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    best_metrics: dict[str, object] | None = None
    best_acc = -1.0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0
        for xb, gb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            gb = gb.to(device, non_blocking=True)
            yb_f = yb.float().to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(xb, gb)
                loss = F.binary_cross_entropy_with_logits(out.value_logit.float(), yb_f)
                # Gentle Keldysh-GBDT stage calibration when multi-stage
                if len(out.stage_values) > 1:
                    aux = []
                    aux.append(F.binary_cross_entropy_with_logits(out.stage_values[0].float(), yb_f))
                    for k in range(1, len(out.stage_values) - 1):
                        prev_v = out.stage_values[k - 1].float()
                        cur_v = out.stage_values[k].float()
                        v_cal = prev_v.detach() + (cur_v - prev_v)
                        aux.append(F.binary_cross_entropy_with_logits(v_cal, yb_f))
                    loss = loss + 0.25 * torch.stack(aux).mean()
                if out.link_energy.requires_grad:
                    loss = loss + 0.01 * out.link_energy.float()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item())
            n_batches += 1

        sched.step()
        metrics = _evaluate_model(
            model,
            va_sp,
            va_gl,
            va_lbl,
            va_dist,
            batch_size=batch_size,
            device=device,
            use_bf16=use_bf16,
        )
        acc = float(metrics["overall_acc"])  # type: ignore[arg-type]
        if acc >= best_acc:
            best_acc = acc
            best_metrics = {**metrics, "best_epoch": ep}

        if ep == 1 or ep == epochs or ep % max(1, epochs // 5) == 0:
            print(
                f"  [{name}] ep {ep:2d}/{epochs} | tr_loss={loss_sum/max(1,n_batches):.4f} "
                f"| val_acc={metrics['overall_acc']:.4f} "
                f"| short(<=8)={metrics['short_acc_le8']:.4f} "
                f"| long(>=9)={metrics['long_acc_ge9']:.4f}"
            )

    elapsed = time.perf_counter() - t0
    assert best_metrics is not None
    return {
        "name": name,
        "profile": profile.to_dict(),
        "train_seconds": round(elapsed, 2),
        "best": best_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pillar 5: 19x19 Go Ladder Reading Benchmark")
    parser.add_argument("--num-train", type=int, default=2000, help="Number of training 19x19 ladders")
    parser.add_argument("--num-val", type=int, default=600, help="Number of validation 19x19 ladders")
    parser.add_argument("--min-dist", type=int, default=5, help="Minimum ladder distance")
    parser.add_argument("--max-dist", type=int, default=14, help="Maximum ladder distance (<= 15)")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs per model")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=2.5e-3, help="Peak AdamW learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--spinor-channels", type=int, default=6, help="HopfGoNet spinor channels C")
    parser.add_argument("--num-stages", type=int, default=1, help="HopfGoNet Keldysh stages (1 = 1-layer 5-step KS)")
    parser.add_argument("--stage-hidden", type=int, default=32, help="HopfGoNet stage hidden dim")
    parser.add_argument("--resnet-blocks", type=int, default=4, help="ResNet blocks (4-6)")
    parser.add_argument("--use-plaquette", action="store_true", help="Enable GeneralizedPlaquetteTwist")
    parser.add_argument("--use-spinor-loop", action="store_true", help="Enable ComplexOmegaGammaSpinorLoop")
    parser.add_argument("--bf16", action="store_true", help="Use BF16 AMP (default: FP32/TF32 for exact 15-step ray precision)")
    parser.add_argument("--skip-d4-resnet", action="store_true", help="Skip D4EquivGoResNet control")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out", type=str, default="runs/pillar5_go_ladders/results.json", help="Output JSON path")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    use_bf16 = bool(args.bf16) and device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Device: {device} | BF16 AMP: {use_bf16}", flush=True)

    t_gen = time.perf_counter()
    print(f"Generating certified 19x19 Go ladders (train={args.num_train}, val={args.num_val}, dist={args.min_dist}..{args.max_dist})...")
    train_data = generate_19x19_ladder_dataset(
        args.num_train, min_dist=args.min_dist, max_dist=args.max_dist, seed=args.seed
    )
    val_data = generate_19x19_ladder_dataset(
        args.num_val, min_dist=args.min_dist, max_dist=args.max_dist, seed=args.seed + 10007
    )
    print(
        f"Generated in {time.perf_counter() - t_gen:.2f}s | "
        f"train capture rate={train_data['label'].mean():.3f} | "
        f"val capture rate={val_data['label'].mean():.3f}"
    )

    hopf_cfg = HopfGoConfig(
        board_size=19,
        spinor_channels=args.spinor_channels,
        num_stages=args.num_stages,
        stage_hidden=args.stage_hidden,
        use_plaquette_twist=args.use_plaquette,
        use_spinor_loop=args.use_spinor_loop,
    )
    hopf_model = HopfGoNet(hopf_cfg)
    hopf_prof = profile_go_model(hopf_model, board_size=19)

    res_cfg, res_model = match_go_resnet_to_hopf_budget(
        hopf_model, num_blocks=args.resnet_blocks, prefer_ge=True, d4_equivariant=False
    )
    res_prof = profile_go_model(res_model, board_size=19)
    assert res_prof.total_macs >= hopf_prof.total_macs

    models_to_run: list[tuple[str, nn.Module]] = [
        ("HopfGoNet_5stepKS", hopf_model),
        (f"IsoFlopGoResNet_{res_cfg.num_blocks}b_{res_cfg.channels}c", res_model),
    ]
    if not args.skip_d4_resnet:
        d4_cfg, d4_model = match_go_resnet_to_hopf_budget(
            hopf_model, num_blocks=args.resnet_blocks, prefer_ge=True, d4_equivariant=True
        )
        d4_prof = profile_go_model(d4_model, board_size=19)
        assert d4_prof.total_macs >= hopf_prof.total_macs
        models_to_run.append((f"D4EquivGoResNet_{d4_cfg.num_blocks}b_{d4_cfg.channels}c", d4_model))

    print("\n--- Exact 19x19 MAC Budgets (MAC_resnet >= MAC_hopf) ---")
    for m_name, m_obj in models_to_run:
        p = profile_go_model(m_obj, board_size=19)
        print(
            f"  {m_name:32s} | params={p.params:7,d} | total_macs={p.total_macs:11,d} "
            f"(mod={p.module_macs:,d}, phys={p.physics_op_macs:,d})"
        )

    results_list: list[dict[str, object]] = []
    for m_name, m_obj in models_to_run:
        print(f"\nTraining {m_name}...")
        res = _train_one_model(
            m_name,
            m_obj,
            train_data,
            val_data,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            device=device,
            use_bf16=use_bf16,
            seed=args.seed,
        )
        results_list.append(res)

    print("\n=== Pillar 5 Summary: 19x19 Go Ladder Reading ===")
    print(f"{'Model':32s} | {'MACs':>11s} | {'Params':>7s} | {'Overall':>8s} | {'Short(5-8)':>10s} | {'Long(9+)':>9s} | {'BCE':>7s}")
    print("-" * 102)
    for r in results_list:
        p = r["profile"]  # type: ignore[index]
        b = r["best"]  # type: ignore[index]
        print(
            f"{str(r['name']):32s} | {p['total_macs']:11,d} | {p['params']:7,d} | "
            f"{b['overall_acc']:8.4f} | {b['short_acc_le8']:10.4f} | "
            f"{b['long_acc_ge9']:9.4f} | {b['val_bce']:7.4f}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": vars(args),
        "device": str(device),
        "bf16": use_bf16,
        "models": results_list,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
