"""Pillar 5 Gate G1-B: Real 9x9 Go Full-Game Value/Score/Ownership/Policy Iso-FLOP Benchmark.

Generates complete 9x9 Go games (Tromp-Taylor Chinese area rules, komi=7.0) with exact terminal
score, per-intersection 9x9 ownership, tactical policy targets, exact 8-way D4 deduplication, and
strictly leakage-free `game_id` splits. Trains three strictly iso-FLOP models under identical
8-way D4 augmentation, BF16 AMP, and multi-task KataGo-style loss:
  1. `HopfGoNet-9x9` (4-step Kogge-Stone GeneralizedRayHolonomy + GeneralizedPlaquetteTwist
     + ComplexOmegaGammaSpinorLoop + Benson/Betti-0/Betti-1 channels)
  2. `IsoFlopGoResNet-9x9` (KataGo-style Pre-Act SE-ResNet, MAC_resnet >= MAC_hopf)
  3. `D4EquivGoResNet-9x9` (strictly D4-equivariant Pre-Act SE-ResNet, MAC_d4 >= MAC_hopf)

Logs exact Val Score MAE, Win/Loss Acc (%), Ownership Acc (%), Policy Top-1 (%), Params, Exact MACs,
exact D4 equivariance verification, and RTX 4050 throughput to `<out-dir>/results.json`.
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

from othello_hopf.go.dataset_9x9 import (
    generate_go9_dataset,
    load_go9_dataset,
    save_go9_dataset,
    split_go9_by_game,
)
from othello_hopf.go.hopf_go_net import (
    HopfGoConfig,
    HopfGoNet,
    HopfGoV5Config,
    HopfGoV5Net,
    match_go_resnet_to_hopf_budget,
    profile_go_model,
)


def _d4_spatial_torch(x: torch.Tensor, sym: int) -> torch.Tensor:
    sym &= 7
    if sym >= 4:
        x = torch.flip(x, dims=(-1,))
    rot = sym & 3
    if rot == 1:
        x = torch.rot90(x, k=-1, dims=(-2, -1))
    elif rot == 2:
        x = torch.rot90(x, k=2, dims=(-2, -1))
    elif rot == 3:
        x = torch.rot90(x, k=1, dims=(-2, -1))
    return x


def _d4_policy_torch(x: torch.Tensor, sym: int, n: int = 9) -> torch.Tensor:
    sym &= 7
    if sym == 0:
        return x
    n_pts = n * n
    b = x[..., :n_pts].reshape(*x.shape[:-1], n, n)
    b = _d4_spatial_torch(b, sym).reshape(*x.shape[:-1], n_pts)
    return torch.cat([b, x[..., n_pts : n_pts + 1]], dim=-1)


def _build_d4_action_index_table(n: int = 9) -> torch.Tensor:
    """Build exact [8, N^2 + 1] map: `new_act = table[sym, old_act]` matching `_d4_spatial_torch`."""
    n_pts = n * n
    tbl = torch.zeros((8, n_pts + 1), dtype=torch.long)
    grid = torch.arange(n_pts, dtype=torch.long).view(n, n)
    for sym in range(8):
        # `_d4_spatial_torch(one_hot(old_act), sym)` places 1 at `new_act` where `transformed_grid[new_act] == old_act`
        t_grid = _d4_spatial_torch(grid, sym).reshape(-1)
        for new_sq in range(n_pts):
            old_sq = int(t_grid[new_sq].item())
            tbl[sym, old_sq] = new_sq
        tbl[sym, n_pts] = n_pts  # pass is invariant
    return tbl


def _masked_policy_ce(
    logits: torch.Tensor, target: torch.Tensor, legal_mask: torch.Tensor
) -> torch.Tensor:
    lm = legal_mask.clone()
    lm.scatter_(1, target.unsqueeze(1), True)
    masked = logits.masked_fill(~lm, -1e4)
    return F.cross_entropy(masked, target)


def _verify_4head_d4_equivariance(model: nn.Module, xs_sample: torch.Tensor, xg_sample: torch.Tensor) -> dict[str, float]:
    """Verify exact D4 equivariance across all 8 symmetries on value, score, ownership, policy."""
    was_train = model.training
    model.eval()
    xs = xs_sample[:4].detach().clone()
    xg = xg_sample[:4].detach().clone()
    with torch.no_grad():
        o0 = model(xs, xg)
        err_v = err_s = err_o = err_p = 0.0
        for sym in range(8):
            os = model(_d4_spatial_torch(xs, sym), xg)
            err_v = max(err_v, float((os.value_logit - o0.value_logit).abs().max().item()))
            err_s = max(err_s, float((os.score_pred - o0.score_pred).abs().max().item()))
            err_o = max(err_o, float((os.ownership_logits - _d4_spatial_torch(o0.ownership_logits, sym)).abs().max().item()))
            err_p = max(err_p, float((os.policy_logits - _d4_policy_torch(o0.policy_logits, sym, 9)).abs().max().item()))
    if was_train:
        model.train()
    return {
        "value_max_err": err_v,
        "score_max_err": err_s,
        "ownership_max_err": err_o,
        "policy_max_err": err_p,
    }


def _benchmark_throughput(
    model: nn.Module, device: torch.device, use_bf16: bool, batch_sizes: tuple[int, ...] = (128, 512)
) -> dict[str, float]:
    model.eval()
    out_tp: dict[str, float] = {}
    for bs in batch_sizes:
        xs = torch.randn((bs, 20, 9, 9), device=device)
        xg = torch.rand((bs, 8), device=device)
        with torch.no_grad(), torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
        ):
            for _ in range(8):
                model(xs, xg)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 30
            for _ in range(iters):
                model(xs, xg)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        out_tp[f"bs{bs}_boards_per_sec"] = round((bs * iters) / dt, 1)
    return out_tp


def _evaluate_go9(
    model: nn.Module,
    val_sp: torch.Tensor,
    val_gl: torch.Tensor,
    val_sc: torch.Tensor,
    val_win: torch.Tensor,
    val_own: torch.Tensor,
    val_pol: torch.Tensor,
    val_lm: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, float]:
    model.eval()
    n = val_sp.shape[0]
    sc_preds, val_preds, own_preds, pol_preds = [], [], [], []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = val_sp[i : i + batch_size].to(device, non_blocking=True)
            gb = val_gl[i : i + batch_size].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(xb, gb)
            sc_preds.append(out.score_pred.float().cpu())
            val_preds.append(out.value_logit.float().cpu())
            own_preds.append(out.ownership_logits.float().cpu())
            pol_preds.append(out.policy_logits.float().cpu())

    sc_p = torch.cat(sc_preds, dim=0)
    val_p = torch.cat(val_preds, dim=0)
    own_p = torch.cat(own_preds, dim=0)
    pol_p = torch.cat(pol_preds, dim=0)

    score_mae = float((sc_p - val_sc).abs().mean().item())
    # Win/Loss accuracy on decisive positions (val_win != 0.5)
    decisive = (val_win - 0.5).abs() > 0.1
    if bool(decisive.any()):
        win_acc = float(((val_p[decisive] > 0.0).float() == val_win[decisive]).float().mean().item()) * 100.0
    else:
        win_acc = 50.0

    # Per-intersection ownership accuracy on non-dame intersections (|own| > 0.5)
    non_dame = val_own.abs() > 0.5
    own_acc = float(((own_p[non_dame] > 0.0).float() == (val_own[non_dame] > 0.0).float()).float().mean().item()) * 100.0

    # Legal-masked Policy Top-1 accuracy
    lm = val_lm.clone()
    lm.scatter_(1, val_pol.unsqueeze(1), True)
    masked_pol = pol_p.masked_fill(~lm, -1e9)
    pol_top1 = float((masked_pol.argmax(dim=-1) == val_pol).float().mean().item()) * 100.0
    pol_ce = float(F.cross_entropy(masked_pol, val_pol).item())

    return {
        "score_mae": round(score_mae, 4),
        "win_acc_pct": round(win_acc, 2),
        "own_acc_pct": round(own_acc, 2),
        "policy_top1_pct": round(pol_top1, 2),
        "policy_ce": round(pol_ce, 4),
    }


def _train_go9_model(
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
    profile = profile_go_model(model, board_size=9)
    model = model.to(device)

    tr_sp = torch.from_numpy(train_data["spatial"]).to(device)
    tr_gl = torch.from_numpy(train_data["global_feat"]).to(device)
    tr_sc = torch.from_numpy(train_data["score_target"]).to(device)
    tr_win = torch.from_numpy(train_data["win_target"]).to(device)
    tr_own = torch.from_numpy(train_data["ownership"]).to(device)
    tr_pol = torch.from_numpy(train_data["policy_target"]).to(device)
    tr_lm = torch.from_numpy(train_data["legal_mask"]).to(device)

    va_sp = torch.from_numpy(val_data["spatial"])
    va_gl = torch.from_numpy(val_data["global_feat"])
    va_sc = torch.from_numpy(val_data["score_target"])
    va_win = torch.from_numpy(val_data["win_target"])
    va_own = torch.from_numpy(val_data["ownership"])
    va_pol = torch.from_numpy(val_data["policy_target"])
    va_lm = torch.from_numpy(val_data["legal_mask"])

    d4_act_tbl = _build_d4_action_index_table(9).to(device)
    n_train = tr_sp.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    rng = np.random.default_rng(seed)
    gen_gpu = torch.Generator(device=device)
    gen_gpu.manual_seed(seed)
    best_metrics: dict[str, object] | None = None
    best_score_mae = float("inf")
    best_peaks: dict[str, float] = {
        "best_score_mae": float("inf"),
        "best_win_acc_pct": 0.0,
        "best_own_acc_pct": 0.0,
        "best_policy_top1_pct": 0.0,
    }
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0
        perm = torch.randperm(n_train, generator=gen_gpu, device=device)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            xb = tr_sp.index_select(0, idx)
            gb = tr_gl.index_select(0, idx)
            scb = tr_sc.index_select(0, idx)
            wb = tr_win.index_select(0, idx)
            ob = tr_own.index_select(0, idx)
            pb = tr_pol.index_select(0, idx)
            lmb = tr_lm.index_select(0, idx)

            # Exact 8-way random D4 augmentation (identical distribution for all 3 models!)
            sym = int(rng.integers(0, 8))
            if sym != 0:
                xb = _d4_spatial_torch(xb, sym)
                ob = _d4_spatial_torch(ob, sym)
                pb = d4_act_tbl[sym, pb]
                lmb = _d4_policy_torch(lmb.float(), sym, 9) > 0.5

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(xb, gb)
                l_score = F.smooth_l1_loss(out.score_pred.float(), scb, beta=3.0)
                l_win = F.binary_cross_entropy_with_logits(out.value_logit.float(), wb)
                l_own = F.binary_cross_entropy_with_logits(out.ownership_logits.float(), 0.5 * (ob + 1.0))
                l_pol = _masked_policy_ce(out.policy_logits.float(), pb, lmb)
                loss = 1.0 * l_score + 2.5 * l_win + 3.0 * l_own + 1.2 * l_pol

                # Keldysh-GBDT detached intermediate stage calibration
                if len(out.stage_scores) > 1:
                    aux_terms = [
                        F.smooth_l1_loss(out.stage_scores[0].float(), scb, beta=3.0)
                        + 1.5 * F.binary_cross_entropy_with_logits(out.stage_values[0].float(), wb)
                    ]
                    for k in range(1, len(out.stage_scores) - 1):
                        ps = out.stage_scores[k - 1].float()
                        cs = out.stage_scores[k].float()
                        pv = out.stage_values[k - 1].float()
                        cv = out.stage_values[k].float()
                        s_cal = ps.detach() + (cs - ps)
                        v_cal = pv.detach() + (cv - pv)
                        aux_terms.append(
                            F.smooth_l1_loss(s_cal, scb, beta=3.0)
                            + 1.5 * F.binary_cross_entropy_with_logits(v_cal, wb)
                        )
                    loss = loss + 0.20 * torch.stack(aux_terms).mean()

                if out.link_energy.requires_grad:
                    loss = loss + 0.01 * out.link_energy.float()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item())
            n_batches += 1

        sched.step()
        metrics = _evaluate_go9(
            model,
            va_sp,
            va_gl,
            va_sc,
            va_win,
            va_own,
            va_pol,
            va_lm,
            batch_size=batch_size,
            device=device,
            use_bf16=use_bf16,
        )
        if metrics["score_mae"] <= best_score_mae:
            best_score_mae = metrics["score_mae"]
            best_metrics = {**metrics, "best_epoch": ep}
        best_peaks["best_score_mae"] = min(best_peaks["best_score_mae"], float(metrics["score_mae"]))
        best_peaks["best_win_acc_pct"] = max(best_peaks["best_win_acc_pct"], float(metrics["win_acc_pct"]))
        best_peaks["best_own_acc_pct"] = max(best_peaks["best_own_acc_pct"], float(metrics["own_acc_pct"]))
        best_peaks["best_policy_top1_pct"] = max(best_peaks["best_policy_top1_pct"], float(metrics["policy_top1_pct"]))

        if ep == 1 or ep == epochs or ep % max(1, epochs // 10) == 0:
            print(
                f"  [{name:26s}] ep {ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) | tr_loss={loss_sum/max(1,n_batches):.3f} "
                f"| MAE={metrics['score_mae']:.3f} | Win={metrics['win_acc_pct']:5.2f}% "
                f"| Own={metrics['own_acc_pct']:5.2f}% | Pol@1={metrics['policy_top1_pct']:5.2f}%",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    tp = _benchmark_throughput(model, device, use_bf16)
    d4_err = _verify_4head_d4_equivariance(model, va_sp[:4].to(device), va_gl[:4].to(device))
    assert best_metrics is not None
    return {
        "name": name,
        "profile": profile.to_dict(),
        "train_seconds": round(elapsed, 2),
        "throughput": tp,
        "d4_equivariance": d4_err,
        "best": best_metrics,
        "peaks": best_peaks,
        "final": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pillar 5 Gate G1-B: 9x9 Go Full-Game Iso-FLOP Benchmark")
    parser.add_argument("--num-games", type=int, default=300, help="Complete 9x9 Go games to generate")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs per model")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-3, help="Peak AdamW learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--out-dir", type=str, default="runs/pillar5_go_9x9", help="Output directory")
    parser.add_argument("--dataset-cache", type=str, default="", help="Optional .npz cache path")
    parser.add_argument("--device", type=str, default="cuda", help="Device ('cuda' or 'cpu')")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--only-models",
        type=str,
        default="",
        help="Optional comma-separated substring filter of models to train (e.g. 'HopfGoV5'); merges into existing results.json if present.",
    )
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Device: {device} | BF16 AMP: {use_bf16}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_path = Path(args.dataset_cache) if args.dataset_cache else (out_dir / f"go9_{args.num_games}g_s{args.seed}.npz")
    if args.dataset_cache and cache_path.exists():
        print(f"Loading cached 9x9 Go dataset from {cache_path}...", flush=True)
        full_data = load_go9_dataset(cache_path)
    else:
        t_gen = time.perf_counter()
        print(f"Generating {args.num_games} full 9x9 Go games (Tromp-Taylor komi=7.0, exact D4 dedup)...", flush=True)
        full_data = generate_go9_dataset(num_games=args.num_games, komi=7.0, seed=args.seed)
        save_go9_dataset(cache_path, full_data)
        print(
            f"Generated {len(full_data['score_target']):,} unique canonical positions in "
            f"{time.perf_counter() - t_gen:.2f}s -> saved {cache_path}",
            flush=True,
        )

    train_data, val_data = split_go9_by_game(full_data, val_fraction=0.15, seed=args.seed)
    tr_gids = set(int(g) for g in np.unique(train_data["game_id"]))
    va_gids = set(int(g) for g in np.unique(val_data["game_id"]))
    assert tr_gids.isdisjoint(va_gids), "Game-ID leakage detected!"
    print(
        f"Leakage-free game split: train={len(train_data['score_target']):,} pos ({len(tr_gids)} games) | "
        f"val={len(val_data['score_target']):,} pos ({len(va_gids)} games) | "
        f"val mean |score|={np.abs(val_data['score_target']).mean():.2f}, "
        f"val Black/STM win rate={val_data['win_target'].mean():.3f}",
        flush=True,
    )

    # 1a. HopfGoV5-9x9: Universal TensorCore-native Exact-D4 Complex (omega, gamma) Spinor Transformer
    #     with 4-step Kogge-Stone Ray Stem + Hermitian CTC + Stuart-Landau + ComplexSwiGLU + MetaPlasticity
    v5_cfg = HopfGoV5Config(
        board_size=9,
        in_channels=20,
        global_dim=8,
        complex_dim=16,
        num_blocks=2,
        num_heads=4,
        hidden_complex=16,
        stem_ray_channels=4,
        local_d4_channels=32,
        use_cgle_diffusion=True,
        attn_mode="hermitian_ctc",
        use_stuart_landau=True,
        use_meta_plasticity=True,
        use_dirichlet_bc=True,
        num_phase_leaves=12,
        phase_head_hidden=48,
    )
    v5_model = HopfGoV5Net(v5_cfg)
    v5_prof = profile_go_model(v5_model, board_size=9)
    pre_d4_v5 = _verify_4head_d4_equivariance(
        v5_model,
        torch.from_numpy(val_data["spatial"][:4]),
        torch.from_numpy(val_data["global_feat"][:4]),
    )
    assert max(pre_d4_v5.values()) < 1e-4, f"HopfGoV5-9x9 failed D4 check: {pre_d4_v5}"

    # 1b. HopfGoNet-9x9: 4-step Kogge-Stone RayHolonomy + PlaquetteTwist + ComplexOmegaGammaSpinorLoop
    hopf_cfg = HopfGoConfig(
        board_size=9,
        spinor_channels=8,
        num_stages=1,
        stage_hidden=36,
        num_phase_leaves=12,
        phase_head_hidden=48,
        in_channels=20,
        global_dim=8,
        use_dirichlet_bc=True,
        use_plaquette_twist=True,
        use_spinor_loop=True,
        spinor_loop_steps=2,
        spinor_loop_heads=4,
        use_dense_d4_mix=True,
    )
    hopf_model = HopfGoNet(hopf_cfg)
    hopf_prof = profile_go_model(hopf_model, board_size=9)

    # Verify exact D4 equivariance (< 1e-4) on all 4 heads BEFORE training!
    pre_d4 = _verify_4head_d4_equivariance(
        hopf_model,
        torch.from_numpy(val_data["spatial"][:4]),
        torch.from_numpy(val_data["global_feat"][:4]),
    )
    assert max(pre_d4.values()) < 1e-4, f"HopfGoNet-9x9 failed D4 check: {pre_d4}"

    # 2. IsoFlopGoResNet-9x9 (strictly MAC_resnet >= max(MAC_hopf, MAC_v5))
    res_cfg, res_model = match_go_resnet_to_hopf_budget(
        hopf_model, num_blocks=4, prefer_ge=True, d4_equivariant=False
    )
    res_prof = profile_go_model(res_model, board_size=9)
    assert res_prof.total_macs >= max(hopf_prof.total_macs, v5_prof.total_macs)

    # 3. D4EquivGoResNet-9x9 (strictly D4-equivariant control, MAC_d4 >= max(MAC_hopf, MAC_v5))
    d4_cfg, d4_model = match_go_resnet_to_hopf_budget(
        hopf_model, num_blocks=4, prefer_ge=True, d4_equivariant=True
    )
    d4_prof = profile_go_model(d4_model, board_size=9)
    assert d4_prof.total_macs >= max(hopf_prof.total_macs, v5_prof.total_macs)

    all_models: list[tuple[str, nn.Module]] = [
        ("HopfGoV5-9x9", v5_model),
        ("HopfGoNet-9x9", hopf_model),
        (f"IsoFlopGoResNet-9x9_{res_cfg.num_blocks}b_{res_cfg.channels}c", res_model),
        (f"D4EquivGoResNet-9x9_{d4_cfg.num_blocks}b_{d4_cfg.channels}c", d4_model),
    ]
    if args.only_models.strip():
        tokens = [t.strip() for t in args.only_models.split(",") if t.strip()]
        models_to_run = [(n, m) for n, m in all_models if any(tok in n for tok in tokens)]
    else:
        models_to_run = all_models

    print("\n--- Exact 9x9 Go MAC Budgets (MAC_resnet >= MAC_hopf) ---", flush=True)
    for m_name, m_obj in all_models:
        p = profile_go_model(m_obj, board_size=9)
        print(
            f"  {m_name:30s} | params={p.params:7,d} | total_macs={p.total_macs:10,d} "
            f"(mod={p.module_macs:,d}, phys={p.physics_op_macs:,d})",
            flush=True,
        )

    out_json = out_dir / "results.json"
    existing_by_name: dict[str, dict[str, object]] = {}
    if args.only_models.strip() and out_json.exists():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        for r in prev.get("models", []):
            existing_by_name[str(r["name"])] = r

    for m_name, m_obj in models_to_run:
        print(f"\nTraining {m_name}...", flush=True)
        res = _train_go9_model(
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
        existing_by_name[m_name] = res

    ordered_names = [n for n, _ in all_models if n in existing_by_name]
    results: list[dict[str, object]] = [existing_by_name[n] for n in ordered_names]

    print("\n=== Pillar 5 Gate G1-B Summary: 9x9 Go Full-Game Benchmark (Best-MAE Epoch) ===", flush=True)
    print(
        f"{'Model':30s} | {'MACs':>10s} | {'Params':>7s} | {'Score MAE':>9s} | "
        f"{'Win Acc':>8s} | {'Own Acc':>8s} | {'Pol@1':>7s} | {'bs512 b/s':>9s}",
        flush=True,
    )
    print("-" * 108, flush=True)
    for r in results:
        p = r["profile"]  # type: ignore[index]
        b = r["best"]  # type: ignore[index]
        tp = r["throughput"]  # type: ignore[index]
        print(
            f"{str(r['name']):30s} | {p['total_macs']:10,d} | {p['params']:7,d} | "
            f"{b['score_mae']:9.4f} | {b['win_acc_pct']:7.2f}% | "
            f"{b['own_acc_pct']:7.2f}% | {b['policy_top1_pct']:6.2f}% | "
            f"{tp['bs512_boards_per_sec']:9.1f}",
            flush=True,
        )

    print("\n=== Pillar 5 Gate G1-B Summary: Final Epoch (ep 20) & Best Peaks ===", flush=True)
    print(
        f"{'Model':30s} | {'Final MAE':>9s} | {'Final Win':>9s} | {'Final Own':>9s} | "
        f"{'Final Pol@1':>11s} | {'Peak Win':>8s} | {'Peak Own':>8s} | {'Peak Pol@1':>10s}",
        flush=True,
    )
    print("-" * 116, flush=True)
    for r in results:
        f = r["final"]  # type: ignore[index]
        pk = r["peaks"]  # type: ignore[index]
        print(
            f"{str(r['name']):30s} | {f['score_mae']:9.4f} | {f['win_acc_pct']:8.2f}% | "
            f"{f['own_acc_pct']:8.2f}% | {f['policy_top1_pct']:10.2f}% | "
            f"{pk['best_win_acc_pct']:7.2f}% | {pk['best_own_acc_pct']:7.2f}% | {pk['best_policy_top1_pct']:9.2f}%",
            flush=True,
        )

    payload = {
        "gate": "G1-B_9x9_Go_FullGame",
        "config": vars(args),
        "device": str(device),
        "bf16": use_bf16,
        "dataset": {
            "total_positions": int(len(full_data["score_target"])),
            "train_positions": int(len(train_data["score_target"])),
            "val_positions": int(len(val_data["score_target"])),
            "train_games": len(tr_gids),
            "val_games": len(va_gids),
            "komi": 7.0,
        },
        "models": results,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Gate G1-B results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
