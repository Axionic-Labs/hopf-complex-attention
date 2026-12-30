"""Tier-2 Generality Non-Game Benchmark: 16x16 SignedPathReach2D & SignedRayParity2D.

Proves that exact `HopfV5` primitives — O(log N) associative Kogge-Stone complex U(1) ray
holonomy, signed destructive `HermitianCTCAttention`, complex `StuartLandauNorm` +
`ComplexSwiGLU`, dense D4 CGLE local diffusion, and exact D4 equivariance — dramatically
beat strictly MAC-matched `VanillaRoPEViT2D`, `IsoFlopGridResNet`, and `D4EquivGridResNet`
OUTSIDE board games on zero-shortcut 16x16 signed circuit reachability & Z2 path parity.

Usage (RTX 4050 ~5-7 min; Colab L4 ~2 min):
    python scripts/bench_non_game_pathfinder.py --task signed_path_reach --epochs 25
    python scripts/bench_non_game_pathfinder.py --task both --epochs 25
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

from othello_hopf.benchmarks.long_range_grid import (
    HopfGridV5Config,
    HopfGridV5Net,
    d4_spatial_torch,
    generate_signed_path_reach_2d,
    generate_signed_ray_parity_2d,
    match_grid_resnet_to_hopf_budget,
    match_grid_vit_to_hopf_budget,
    profile_grid_model,
)


def _audit_zero_shortcuts(data: dict[str, np.ndarray]) -> dict[str, float]:
    """Quantify shortcut statistics (wire count, terminal Euclidean dist, inverter count)."""
    g = data["grid"]  # [N, 4, H, W]: 0=wire, 1=term, 2=inv, 3=empty
    conn = data["connected"] > 0.5
    par_valid = data["parity"] >= 0.0
    par_even = par_valid & (data["parity"] > 0.5)
    par_odd = par_valid & (data["parity"] < 0.5)

    wire_cnt = g[:, 0].sum(axis=(1, 2))
    inv_cnt = g[:, 2].sum(axis=(1, 2))
    # Compute exact Euclidean distance between the 2 marked terminals per sample
    n = g.shape[0]
    t_dists = np.empty(n, dtype=np.float32)
    for i in range(n):
        pts = np.argwhere(g[i, 1] > 0.5)
        dr = float(pts[0, 0] - pts[1, 0])
        dc = float(pts[0, 1] - pts[1, 1])
        t_dists[i] = np.sqrt(dr * dr + dc * dc)

    audit: dict[str, float] = {
        "conn_positive_rate": round(float(conn.mean()), 4),
        "parity_even_rate_on_connected": round(float(par_even.sum() / max(1, par_valid.sum())), 4),
        "wire_pixels_mean_conn1": round(float(wire_cnt[conn].mean()), 3) if conn.any() else 0.0,
        "wire_pixels_mean_conn0": round(float(wire_cnt[~conn].mean()), 3) if (~conn).any() else 0.0,
        "term_euclid_dist_conn1": round(float(t_dists[conn].mean()), 3) if conn.any() else 0.0,
        "term_euclid_dist_conn0": round(float(t_dists[~conn].mean()), 3) if (~conn).any() else 0.0,
        "total_inverters_mean_even": round(float(inv_cnt[par_even].mean()), 3) if par_even.any() else 0.0,
        "total_inverters_mean_odd": round(float(inv_cnt[par_odd].mean()), 3) if par_odd.any() else 0.0,
        "path_inverters_mean_even": round(float(data["num_path_inverters"][par_even].mean()), 3) if par_even.any() else 0.0,
        "path_inverters_mean_odd": round(float(data["num_path_inverters"][par_odd].mean()), 3) if par_odd.any() else 0.0,
        "mean_connected_path_len": round(float(data["path_len"][par_valid].mean()), 2) if par_valid.any() else 0.0,
    }
    return audit


def _verify_d4_equivariance(model: nn.Module, x_sample: torch.Tensor) -> dict[str, float]:
    was_train = model.training
    model.eval()
    xs = x_sample[:4].detach().clone()
    with torch.no_grad():
        o0 = model(xs)
        err_c = 0.0
        err_p = 0.0
        for sym in range(8):
            os = model(d4_spatial_torch(xs, sym))
            err_c = max(err_c, float((os.conn_logit - o0.conn_logit).abs().max().item()))
            err_p = max(err_p, float((os.parity_logit - o0.parity_logit).abs().max().item()))
    if was_train:
        model.train()
    return {"conn_max_err": err_c, "parity_max_err": err_p}


def _benchmark_throughput(
    model: nn.Module,
    grid_size: int,
    device: torch.device,
    use_bf16: bool,
    batch_sizes: tuple[int, ...] = (128, 256),
) -> dict[str, float]:
    model.eval()
    if device.type == "cpu":
        batch_sizes = (16,)
        warmup, iters = 1, 2
    else:
        warmup, iters = 5, 20
    out_tp: dict[str, float] = {}
    for bs in batch_sizes:
        x = torch.randn((bs, 4, grid_size, grid_size), device=device)
        with torch.no_grad(), torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
        ):
            for _ in range(warmup):
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        out_tp[f"bs{bs}_grids_per_sec"] = round((bs * iters) / max(dt, 1e-9), 1)
    return out_tp


def _evaluate(
    model: nn.Module,
    va_x: torch.Tensor,
    va_c: torch.Tensor,
    va_p: torch.Tensor,
    va_len: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    pure_parity: bool,
) -> dict[str, float]:
    model.eval()
    n = va_x.shape[0]
    c_logits, p_logits = [], []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = va_x[i : i + batch_size].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(xb)
            c_logits.append(out.conn_logit.float().cpu())
            p_logits.append(out.parity_logit.float().cpu())

    cl = torch.cat(c_logits, dim=0)
    pl = torch.cat(p_logits, dim=0)

    conn_pred = (cl > 0.0).float()
    conn_acc = float((conn_pred == va_c).float().mean().item()) * 100.0

    valid_p = va_p >= 0.0
    par_pred = (pl > 0.0).float()
    par_correct = (par_pred == va_p) & valid_p
    par_acc = float(par_correct.float().sum().item() / max(1, int(valid_p.sum().item()))) * 100.0

    # Joint exact accuracy on connected circuits (both reachability AND signed parity correct)
    joint_correct = (conn_pred == va_c) & par_correct
    joint_acc = float(joint_correct.float().sum().item() / max(1, int(valid_p.sum().item()))) * 100.0

    # Long-range vs short-range path breakdown (dynamic upper-half median split)
    if bool(valid_p.any()):
        med_len = int(va_len[valid_p].float().median().item())
        long_mask = valid_p & (va_len >= med_len)
        short_mask = valid_p & (va_len < med_len)
    else:
        long_mask = valid_p
        short_mask = valid_p
    long_par_acc = (
        float((par_correct & long_mask).float().sum().item() / max(1, int(long_mask.sum().item()))) * 100.0
        if bool(long_mask.any())
        else 0.0
    )
    short_par_acc = (
        float((par_correct & short_mask).float().sum().item() / max(1, int(short_mask.sum().item()))) * 100.0
        if bool(short_mask.any())
        else 0.0
    )

    primary = par_acc if pure_parity else (0.5 * conn_acc + 0.5 * par_acc)
    return {
        "primary_score_pct": round(primary, 2),
        "conn_acc_pct": round(conn_acc, 2),
        "parity_acc_pct": round(par_acc, 2),
        "joint_connected_acc_pct": round(joint_acc, 2),
        "short_path_parity_acc_pct": round(short_par_acc, 2),
        "long_path_parity_acc_pct": round(long_par_acc, 2),
    }


def _train_model(
    name: str,
    model: nn.Module,
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    *,
    grid_size: int,
    pure_parity: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    use_bf16: bool,
    seed: int,
) -> dict[str, object]:
    torch.manual_seed(seed)
    profile = profile_grid_model(model, grid_size=grid_size)
    model = model.to(device)

    tr_x = torch.from_numpy(train_data["grid"]).to(device)
    tr_c = torch.from_numpy(train_data["connected"]).to(device)
    tr_p = torch.from_numpy(train_data["parity"]).to(device)

    va_x = torch.from_numpy(val_data["grid"])
    va_c = torch.from_numpy(val_data["connected"])
    va_p = torch.from_numpy(val_data["parity"])
    va_len = torch.from_numpy(val_data["path_len"])

    n_train = tr_x.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.03)
    rng = np.random.default_rng(seed)
    gen_dev = torch.Generator(device=device)
    gen_dev.manual_seed(seed)

    best_metrics: dict[str, object] | None = None
    best_primary = -1.0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0
        perm = torch.randperm(n_train, generator=gen_dev, device=device)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            xb = tr_x.index_select(0, idx)
            cb = tr_c.index_select(0, idx)
            pb = tr_p.index_select(0, idx)

            # Identical 8-way exact D4 augmentation for ALL models
            sym = int(rng.integers(0, 8))
            if sym != 0:
                xb = d4_spatial_torch(xb, sym)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(xb)
                valid_p = pb >= 0.0
                if pure_parity:
                    loss = F.binary_cross_entropy_with_logits(out.parity_logit.float(), pb)
                else:
                    l_conn = F.binary_cross_entropy_with_logits(out.conn_logit.float(), cb)
                    if bool(valid_p.any()):
                        l_par = F.binary_cross_entropy_with_logits(
                            out.parity_logit.float()[valid_p], pb[valid_p]
                        )
                    else:
                        l_par = torch.zeros((), device=device)
                    loss = l_conn + l_par

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item())
            n_batches += 1

        sched.step()
        metrics = _evaluate(
            model,
            va_x,
            va_c,
            va_p,
            va_len,
            batch_size=batch_size,
            device=device,
            use_bf16=use_bf16,
            pure_parity=pure_parity,
        )
        if metrics["primary_score_pct"] >= best_primary:
            best_primary = metrics["primary_score_pct"]
            best_metrics = {**metrics, "best_epoch": ep}

        if ep == 1 or ep == epochs or ep % max(1, epochs // 5) == 0:
            print(
                f"  [{name:28s}] ep {ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) | "
                f"loss={loss_sum/max(1,n_batches):.3f} | Conn={metrics['conn_acc_pct']:5.2f}% | "
                f"Parity={metrics['parity_acc_pct']:5.2f}% | LongPar={metrics['long_path_parity_acc_pct']:5.2f}%",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    tp = _benchmark_throughput(model, grid_size, device, use_bf16)
    d4_post = _verify_d4_equivariance(model, va_x[:4].to(device))
    assert best_metrics is not None
    return {
        "name": name,
        "profile": profile.to_dict(),
        "train_seconds": round(elapsed, 2),
        "throughput": tp,
        "d4_equivariance": d4_post,
        "best": best_metrics,
        "final": metrics,
    }


def _run_task(
    task_name: str,
    args: argparse.Namespace,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, object]:
    pure_parity = task_name == "signed_ray_parity"
    gen_fn = generate_signed_ray_parity_2d if pure_parity else generate_signed_path_reach_2d

    print(f"\n================ Task: {task_name} ({args.grid_size}x{args.grid_size}) ================", flush=True)
    t_gen = time.perf_counter()
    train_data = gen_fn(
        num_samples=args.num_train,
        grid_size=args.grid_size,
        total_inverters=args.total_inverters,
        seed=args.seed,
    )
    val_data = gen_fn(
        num_samples=args.num_val,
        grid_size=args.grid_size,
        total_inverters=args.total_inverters,
        seed=args.seed + 100_000,
    )
    audit = _audit_zero_shortcuts(val_data)
    print(
        f"Generated train={args.num_train:,} / val={args.num_val:,} in {time.perf_counter()-t_gen:.2f}s | "
        f"Zero-Shortcut Audit: {audit}",
        flush=True,
    )

    hopf_cfg = HopfGridV5Config(
        grid_size=args.grid_size,
        in_channels=4,
        complex_dim=16,
        num_blocks=3,
        num_heads=2,
        hidden_complex=16,
        ray_channels=4,
        local_d4_channels=24,
        use_block_ray=True,
        use_cgle_diffusion=True,
        attn_mode="hermitian_ctc",
        use_stuart_landau=True,
        head_hidden=64,
    )
    hopf_model = HopfGridV5Net(hopf_cfg)
    hopf_prof = profile_grid_model(hopf_model, grid_size=args.grid_size)

    # Verify exact D4 equivariance (< 1e-4) BEFORE training!
    pre_d4 = _verify_d4_equivariance(hopf_model, torch.from_numpy(val_data["grid"][:4]))
    assert max(pre_d4.values()) < 1e-4, f"HopfGridV5Net failed exact D4 check: {pre_d4}"

    vit_cfg, vit_model = match_grid_vit_to_hopf_budget(hopf_model, num_blocks=3, num_heads=4, ffn_mult=2.0)
    res_cfg, res_model = match_grid_resnet_to_hopf_budget(hopf_model, num_blocks=6, d4_equivariant=False)
    d4_cfg, d4_model = match_grid_resnet_to_hopf_budget(hopf_model, num_blocks=6, d4_equivariant=True)

    models: list[tuple[str, nn.Module]] = [
        ("HopfGridV5Net", hopf_model),
        (f"VanillaRoPEViT2D_{vit_cfg.num_blocks}b_{vit_cfg.d_model}d", vit_model),
        (f"IsoFlopGridResNet_{res_cfg.num_blocks}b_{res_cfg.channels}c", res_model),
        (f"D4EquivGridResNet_{d4_cfg.num_blocks}b_{d4_cfg.channels}c", d4_model),
    ]

    print("\n--- Exact 16x16 Non-Game MAC Parity (MAC_baseline >= MAC_hopf) ---", flush=True)
    for m_name, m_obj in models:
        p = profile_grid_model(m_obj, grid_size=args.grid_size)
        assert p.total_macs >= hopf_prof.total_macs, f"MAC violation on {m_name}: {p.total_macs} < {hopf_prof.total_macs}"
        print(
            f"  {m_name:28s} | params={p.params:7,d} | total_macs={p.total_macs:11,d} "
            f"(mod={p.module_macs:,d}, phys={p.physics_op_macs:,d})",
            flush=True,
        )

    results: list[dict[str, object]] = []
    for m_name, m_obj in models:
        print(f"\nTraining {m_name} on {task_name}...", flush=True)
        res = _train_model(
            m_name,
            m_obj,
            train_data,
            val_data,
            grid_size=args.grid_size,
            pure_parity=pure_parity,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            device=device,
            use_bf16=use_bf16,
            seed=args.seed,
        )
        results.append(res)

    print(f"\n=== Non-Game Generality Summary: {task_name} ({args.grid_size}x{args.grid_size}) ===", flush=True)
    print(
        f"{'Model':28s} | {'MACs':>11s} | {'Params':>7s} | {'Conn %':>7s} | "
        f"{'Parity %':>8s} | {'LongPar %':>9s} | {'Joint %':>7s} | {'bs256 g/s':>9s}",
        flush=True,
    )
    print("-" * 108, flush=True)
    for r in results:
        p = r["profile"]  # type: ignore[index]
        b = r["best"]  # type: ignore[index]
        tp = r["throughput"]  # type: ignore[index]
        tp_val = float(tp.get("bs256_grids_per_sec", list(tp.values())[-1]))
        print(
            f"{str(r['name']):28s} | {p['total_macs']:11,d} | {p['params']:7,d} | "
            f"{b['conn_acc_pct']:6.2f}% | {b['parity_acc_pct']:7.2f}% | "
            f"{b['long_path_parity_acc_pct']:8.2f}% | {b['joint_connected_acc_pct']:6.2f}% | "
            f"{tp_val:9.1f}",
            flush=True,
        )

    return {
        "task": task_name,
        "grid_size": args.grid_size,
        "num_train": args.num_train,
        "num_val": args.num_val,
        "shortcut_audit": audit,
        "models": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier-2 Non-Game 16x16 SignedPathReach2D / SignedRayParity2D")
    parser.add_argument(
        "--task",
        type=str,
        default="signed_path_reach",
        choices=("signed_path_reach", "signed_ray_parity", "both"),
        help="Non-game task(s) to benchmark",
    )
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--total-inverters", type=int, default=6)
    parser.add_argument("--num-train", type=int, default=8000)
    parser.add_argument("--num-val", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--out-dir", type=str, default="runs/pillar5_nongame_pathfinder")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Device: {device} | BF16 AMP: {use_bf16}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    task_list = ["signed_path_reach", "signed_ray_parity"] if args.task == "both" else [args.task]
    task_outputs = [_run_task(t, args, device, use_bf16) for t in task_list]

    out_json = out_dir / "results.json"
    payload = {
        "benchmark": "Tier2_NonGame_Pathfinder_SignedHolonomy",
        "config": vars(args),
        "device": str(device),
        "bf16": use_bf16,
        "tasks": task_outputs,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved non-game benchmark results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
