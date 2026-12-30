"""Local Experiment 1: Controlled Iso-MAC HopfV6 vs HopfV5 Ablation & Uncertainty Calibration.

Compares three matched ~10.5-11.4M MAC models on identical zero-leakage game-disjoint splits
of `data/xot_overnight_2k_d6_e15.npz` (98,601 real Othello positions, 8-way D4 augmentation, BF16):
  1. `HopfV5-Pruned` (Track-1 champion baseline, FreeEnergyLoss, AdamW)
  2. `HopfV6-Small (Full)` (ComplexRMSNorm + ComplexQKRMSNorm + 129-bin HL-Gauss + calibrated GNLL + 3-group MuP)
  3. `HopfV6-Small (No-HLG)` (same V6 architecture & MuP, w_hl_gauss=0, w_gnll=0 -> isolates HL-Gauss+GNLL gain!)

Reports: Val MAE, Midgame MAE (>20e), Endgame MAE (<=20e), Hard-25% MAE, WDL Acc, Legal Policy@1,
exact 8-way D4 equivariance, uncertainty calibration (`Pearson r(value_std, |err|)`, `1-sigma`/`2-sigma`
coverage), exact MACs, and 5,000-resample paired bootstrap p-values.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from othello_hopf.bench.profiler import profile_model
from othello_hopf.data.dataset import (
    OthelloBatchCollator,
    load_npz_dataset,
    split_dataset_by_game,
)
from othello_hopf.game.features import apply_d4_policy, apply_d4_spatial
from othello_hopf.losses.free_energy import FreeEnergyConfig, KeldyshFreeEnergyLoss
from othello_hopf.losses.v6_loss import HopfV6Loss, HopfV6LossConfig
from othello_hopf.models.hopf_v5 import HopfV5Config, HopfV5SpinorNet
from othello_hopf.models.hopf_v6 import (
    HopfV6Net,
    build_hopf_v6_othello_small,
    build_v6_mup_param_groups,
)


def _update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(mp.data, alpha=1.0 - decay)
        for (en, eb), (mn, mb) in zip(ema.named_buffers(), model.named_buffers()):
            if eb.dtype.is_floating_point:
                eb.copy_(mb)


@torch.no_grad()
def _check_d4_equiv(model: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    torch.manual_seed(999)
    xs = torch.randn(4, 15, 8, 8, device=device)
    xs[:, 5:7] = (xs[:, 5:7] > 0.5).float()
    xg = torch.randn(4, 6, device=device)
    o0 = model(xs, xg)
    v0 = o0.value_mean.float() if hasattr(o0, "value_mean") else o0.disc_diff.float()
    p0 = o0.policy_logits.float()
    max_v = 0.0
    max_p = 0.0
    for sym in range(1, 8):
        os_ = model(apply_d4_spatial(xs, sym), xg)
        vs = os_.value_mean.float() if hasattr(os_, "value_mean") else os_.disc_diff.float()
        ps = os_.policy_logits.float()
        max_v = max(max_v, float((vs - v0).abs().max().item()))
        max_p = max(max_p, float((ps - apply_d4_policy(p0, sym)).abs().max().item()))
    return max_v, max_p


@torch.no_grad()
def _evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    abs_errs: list[np.ndarray] = []
    stds: list[np.ndarray] = []
    empties_all: list[np.ndarray] = []
    hard_all: list[np.ndarray] = []
    wdl_ok_all: list[np.ndarray] = []
    pol_ok_all: list[np.ndarray] = []
    pol_valid_all: list[np.ndarray] = []

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    for batch in val_loader:
        xs = batch["spatial"].to(device, non_blocking=True)
        xg = batch["global"].to(device, non_blocking=True)
        y = batch["disc_target"].to(device, non_blocking=True)
        pt = batch["policy_target"].to(device, non_blocking=True)
        lm = batch["legal_mask"].to(device, non_blocking=True)
        hd = batch["hardness"].numpy()
        emp = (xg[:, 0].cpu().numpy() * 60.0)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(xs, xg)

        pred = (out.value_mean if hasattr(out, "value_mean") else out.disc_diff).float()
        err = (pred - y).abs().cpu().numpy()
        abs_errs.append(err)
        empties_all.append(emp)
        hard_all.append(hd)

        if hasattr(out, "value_std") and out.value_std is not None:
            stds.append(out.value_std.float().cpu().numpy())

        wdl_cls = torch.ones_like(y, dtype=torch.long)
        wdl_cls = torch.where(y < -0.5, torch.zeros_like(wdl_cls), wdl_cls)
        wdl_cls = torch.where(y > 0.5, torch.full_like(wdl_cls, 2), wdl_cls)
        wdl_ok = (out.wdl_logits.float().argmax(dim=-1) == wdl_cls).cpu().numpy()
        wdl_ok_all.append(wdl_ok)

        pol_logits = torch.where(lm, out.policy_logits.float(), torch.tensor(-1e4, device=device))
        valid = (pt >= 0) & (pt < 65)
        pol_ok = ((pol_logits.argmax(dim=-1) == pt.clamp(0, 64)) & valid).cpu().numpy()
        pol_ok_all.append(pol_ok)
        pol_valid_all.append(valid.cpu().numpy())

    err_arr = np.concatenate(abs_errs)
    emp_arr = np.concatenate(empties_all)
    hard_arr = np.concatenate(hard_all)
    wdl_arr = np.concatenate(wdl_ok_all).astype(np.float32)
    pol_ok_arr = np.concatenate(pol_ok_all).astype(np.float32)
    pol_val_arr = np.concatenate(pol_valid_all).astype(np.float32)

    mid_mask = emp_arr > 20.5
    end_mask = ~mid_mask
    hard_thresh = float(np.percentile(hard_arr, 75.0))
    hard_mask = hard_arr >= hard_thresh

    metrics: dict[str, float] = {
        "mae": float(err_arr.mean()),
        "midgame_mae": float(err_arr[mid_mask].mean()) if mid_mask.any() else 0.0,
        "endgame_mae": float(err_arr[end_mask].mean()) if end_mask.any() else 0.0,
        "hard25_mae": float(err_arr[hard_mask].mean()) if hard_mask.any() else 0.0,
        "wdl_acc": float(wdl_arr.mean()),
        "policy_top1": float(pol_ok_arr.sum() / max(1.0, pol_val_arr.sum())),
    }

    if stds:
        std_arr = np.concatenate(stds)
        r = float(np.corrcoef(std_arr, err_arr)[0, 1]) if std_arr.std() > 1e-6 else 0.0
        cov1 = float((err_arr <= std_arr).mean())
        cov2 = float((err_arr <= 2.0 * std_arr).mean())
        metrics["std_mean"] = float(std_arr.mean())
        metrics["std_err_pearson_r"] = r
        metrics["cov_1sigma"] = cov1  # Ideal Gaussian = 0.6827
        metrics["cov_2sigma"] = cov2  # Ideal Gaussian = 0.9545

    return metrics, err_arr, pol_ok_arr


def _paired_bootstrap_p(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> tuple[float, float]:
    """Return (mean_diff_a_minus_b, two_sided_p) via paired bootstrap."""
    rng = np.random.default_rng(seed)
    diff = a - b
    obs = float(diff.mean())
    n = diff.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    p_pos = float((boot_means >= 0.0).mean())
    p_neg = float((boot_means <= 0.0).mean())
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return obs, p_two


def _train_one(
    name: str,
    model: nn.Module,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    device: torch.device,
    is_v6: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model = model.to(device)
    ema = deepcopy(model).eval()
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_mae = 1e9
    best_metrics: dict[str, float] = {}
    best_err = np.empty(0)
    best_pol = np.empty(0)
    history: list[dict[str, Any]] = []
    step_idx = 0

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_b = 0
        for batch in train_loader:
            xs = batch["spatial"].to(device, non_blocking=True)
            xg = batch["global"].to(device, non_blocking=True)
            y = batch["disc_target"].to(device, non_blocking=True)
            pt = batch["policy_target"].to(device, non_blocking=True)
            lm = batch["legal_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(xs, xg)
                if is_v6:
                    loss, _ = loss_fn(out, y, policy_target=pt, legal_mask=lm)
                else:
                    loss, _ = loss_fn(out, y, pt, lm)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            sched.step()
            step_idx += 1
            _update_ema(ema, model, 0.995 if step_idx > 50 else 0.95)
            ep_loss += float(loss.item())
            n_b += 1

        if ep in (1, epochs // 2, epochs) or ep >= epochs - 2:
            m, err_arr, pol_arr = _evaluate(ema, val_loader, device)
            history.append({"epoch": ep, "train_loss": round(ep_loss / max(1, n_b), 4), **m})
            print(
                f"[{name:24s}] ep={ep:2d}/{epochs} | loss={ep_loss/max(1,n_b):.4f} | "
                f"MAE={m['mae']:.4f} (mid={m['midgame_mae']:.4f}, end={m['endgame_mae']:.4f}, h25={m['hard25_mae']:.4f}) | "
                f"WDL={m['wdl_acc']*100:.2f}% | Pol@1={m['policy_top1']*100:.2f}%"
                + (f" | std_r={m['std_err_pearson_r']:.3f} cov1={m['cov_1sigma']*100:.1f}%" if "std_err_pearson_r" in m else ""),
                flush=True,
            )
            if m["mae"] < best_mae:
                best_mae = m["mae"]
                best_metrics = dict(m)
                best_err = err_arr.copy()
                best_pol = pol_arr.copy()

    d4_v, d4_p = _check_d4_equiv(ema, device)
    if isinstance(ema, HopfV6Net):
        mb = ema.exact_mac_breakdown()
        params = mb["params"]
        total_macs = mb["total_macs"]
    else:
        prof = profile_model(ema)
        params = prof.params
        total_macs = prof.total_macs

    return {
        "name": name,
        "params": int(params),
        "total_macs": int(total_macs),
        "train_sec": round(time.perf_counter() - t0, 1),
        "d4_max_val_err": d4_v,
        "d4_max_pol_err": d4_p,
        "best_metrics": best_metrics,
        "history": history,
        "_err_arr": best_err,
        "_pol_arr": best_pol,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Local Experiment 1: Iso-MAC HopfV6 vs HopfV5 on 98.6K Othello.")
    ap.add_argument("--data", type=str, default="data/xot_overnight_2k_d6_e15.npz")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="runs/local_track2_experiments/exp1_v6_vs_v5")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Exp 1: Iso-MAC HopfV6 vs HopfV5 on {args.data} | device={device} | epochs={args.epochs} ===", flush=True)

    full_ds = load_npz_dataset(args.data)
    train_ds, val_ds = split_dataset_by_game(full_ds, val_frac=0.15, seed=args.seed)
    print(f"Game-disjoint split: train={len(train_ds):,} ({len(np.unique(train_ds.game_id))} games), val={len(val_ds):,} ({len(np.unique(val_ds.game_id))} games)", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=OthelloBatchCollator(augment_d4=True, seed=args.seed),
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=512,
        shuffle=False,
        collate_fn=OthelloBatchCollator(augment_d4=False),
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    results: list[dict[str, Any]] = []

    # 1. Track-1 Baseline: HopfV5-Pruned (exact architecture from Track 1, ~10.48M MACs)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    m_v5 = HopfV5SpinorNet(
        HopfV5Config(
            complex_dim=32,
            num_blocks=3,
            num_heads=4,
            ffn_mult=2.0,
            stem_ray_channels=4,
            use_perimeter_stem=True,
            use_plaquette_stem=False,
            attn_mode="hermitian_ctc",
            use_stuart_landau=False,
            use_meta_plasticity=False,
            use_z2_soliton=False,
            use_keldysh_ladder=False,
            num_phase_leaves=15,
        )
    )
    loss_v5 = KeldyshFreeEnergyLoss(FreeEnergyConfig(stage_aux_weight=0.0, mixture_bv_weight=0.0, link_action_weight=0.0))
    opt_v5 = torch.optim.AdamW(m_v5.parameters(), lr=args.lr, weight_decay=1e-4)
    results.append(_train_one("HopfV5-Pruned", m_v5, loss_v5, opt_v5, train_loader, val_loader, args.epochs, device, is_v6=False))

    # 2. Track-2 Full: HopfV6-Small (Complex QK-RMSNorm + 129-bin HL-Gauss + Calibrated GNLL + 3-group MuP)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    m_v6_full = build_hopf_v6_othello_small()
    loss_v6_full = HopfV6Loss(HopfV6LossConfig(w_hl_gauss=1.0, w_huber=0.5, w_gnll=0.15, w_wdl=1.0, w_policy=1.0, w_opp_policy=0.0))
    opt_v6_full = torch.optim.AdamW(build_v6_mup_param_groups(m_v6_full, base_lr=args.lr, weight_decay=1e-4))
    results.append(_train_one("HopfV6-Small(Full-HLG)", m_v6_full, loss_v6_full, opt_v6_full, train_loader, val_loader, args.epochs, device, is_v6=True))

    # 3. Track-2 Ablation: HopfV6-Small WITHOUT HL-Gauss / GNLL (isolates QK-RMSNorm + MuP vs HL-Gauss!)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    m_v6_nohlg = build_hopf_v6_othello_small()
    loss_v6_nohlg = HopfV6Loss(HopfV6LossConfig(w_hl_gauss=0.0, w_huber=1.0, w_gnll=0.0, w_wdl=1.0, w_policy=1.0, w_opp_policy=0.0))
    opt_v6_nohlg = torch.optim.AdamW(build_v6_mup_param_groups(m_v6_nohlg, base_lr=args.lr, weight_decay=1e-4))
    results.append(_train_one("HopfV6-Small(No-HLG)", m_v6_nohlg, loss_v6_nohlg, opt_v6_nohlg, train_loader, val_loader, args.epochs, device, is_v6=True))

    # Paired bootstrap significance: V6-Full vs V5-Pruned, and V6-Full vs V6-NoHLG
    r_v5, r_v6f, r_v6n = results
    d_mae_f_v5, p_mae_f_v5 = _paired_bootstrap_p(r_v6f["_err_arr"], r_v5["_err_arr"])
    d_pol_f_v5, p_pol_f_v5 = _paired_bootstrap_p(r_v6f["_pol_arr"], r_v5["_pol_arr"])
    d_mae_f_n, p_mae_f_n = _paired_bootstrap_p(r_v6f["_err_arr"], r_v6n["_err_arr"])
    d_pol_f_n, p_pol_f_n = _paired_bootstrap_p(r_v6f["_pol_arr"], r_v6n["_pol_arr"])

    summary_models = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    report = {
        "dataset": args.data,
        "train_n": len(train_ds),
        "val_n": len(val_ds),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "device": str(device),
        "models": summary_models,
        "paired_bootstrap_5000": {
            "v6_full_minus_v5_mae": round(d_mae_f_v5, 5),
            "v6_full_vs_v5_mae_p": p_mae_f_v5,
            "v6_full_minus_v5_pol": round(d_pol_f_v5, 5),
            "v6_full_vs_v5_pol_p": p_pol_f_v5,
            "v6_full_minus_v6_nohlg_mae": round(d_mae_f_n, 5),
            "v6_full_vs_v6_nohlg_mae_p": p_mae_f_n,
            "v6_full_minus_v6_nohlg_pol": round(d_pol_f_n, 5),
            "v6_full_vs_v6_nohlg_pol_p": p_pol_f_n,
        },
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "exp1_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== EXP 1 SUMMARY ===", flush=True)
    print(json.dumps(report["paired_bootstrap_5000"], indent=2), flush=True)


if __name__ == "__main__":
    main()
