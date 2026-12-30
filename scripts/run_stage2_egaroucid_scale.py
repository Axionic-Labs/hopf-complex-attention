#!/usr/bin/env python3
"""Stage-2 Grandmaster Scaling & Championship Elo Orchestrator (`RUN-006-EGAROUCID-SCALE`).

Scales the proven `HopfV5-Pruned` physics architecture (`StabilityBC + PerimeterStem +
FastRayHolonomy + HermitianCTC + Betti0Parity`) to millions of real **Egaroucid 7.5.1 Level-17**
and **Egaroucid 7.8.0 Level-11 vs Edax 4.5.5 Level-11** positions on Colab L4 / A100 / H100:

  1. Streams & caches official Egaroucid datasets directly from GitHub Releases:
       - `Egaroucid_Train_Data.zip` (401 MB -> Level-17 exact value targets across all phases)
       - `Egaroucid_Train_Data_v0002_0.zip` (1.3 GB -> Level-11 battle policy + exact terminal score,
         strictly excluding the first N random opening moves per folder)
     with strict zero-leakage validation splits:
       - `val_l17`: 50,000 held-out Level-17 positions (Overall + Midgame 25-56e + Endgame 4-24e MAE!)
       - `val_l11`: 40,000 held-out Level-11 game-disjoint positions (Grandmaster Policy@1 + MAE + WDL!)
  2. Trains the exact **Iso-FLOP Scaling-Law Matrix** (BF16 AMP, 8-way D4, multi-worker C++20
     collation, AdamW cosine + EMA weights, 100% crash-proof checkpoint resume):
       - `HopfV5-Pruned` (`96K` P, `10.48M` MACs, exact D4 — Tier-1 scaling anchor)
       - `HopfV5-Heavy` (`479K` P [-52.3% vs RoPE], `63.40M` MACs, exact D4 — Championship Tier)
       - `HopfV5-Heavy-Z2` (`559K` P, `66.93M` MACs, exact D4 + Adaptive Z2 Soliton — optional)
       - `VanillaRoPETransformer-Heavy` (`1,004K` P, `63.60M` MACs — strict iso-FLOP Transformer)
       - `IsoFlopResNet-Heavy` (`1,142K` P, `66.16M` MACs — strict iso-FLOP ResNet)
  3. Evaluates the winning `HopfV5-Heavy` champion on official paired XOT gauntlets
     (`libothello_tree.so` + BF16 CUDAGraph + 20-empty exact endgame) against:
       - `VanillaRoPETransformer-Heavy` & `IsoFlopResNet-Heavy` (equal sims + exact endgame)
       - **Edax 4.7** across the championship ladder (`L1 / L3 / L5 / L8 / L10 / L12 / L15`)!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from othello_hopf.bench import benchmark_throughput, profile_model
from othello_hopf.data import (
    OthelloBatchCollator,
    OthelloPositionDataset,
    load_npz_dataset,
    save_npz_dataset,
    split_dataset_by_game,
)
from othello_hopf.data.egaroucid_fast import (
    EGAROUCID_L17_URL,
    EGAROUCID_TRANSCRIPT_URL,
    EGAROUCID_V2_0_URL,
    concat_datasets,
    download_file_if_missing,
    load_egaroucid_l17_from_zip,
    load_egaroucid_transcripts_from_zip,
)
from othello_hopf.game import bitboard as bb
from othello_hopf.game.xot import generate_balanced_xot_openings
from othello_hopf.losses import FreeEnergyConfig, KeldyshFreeEnergyLoss, disc_diff_to_wdl_target
from othello_hopf.models import (
    HopfV5Config,
    HopfV5SpinorNet,
    IsoFlopResNet,
    ResNetConfig,
    TransformerConfig,
    VanillaRoPETransformer,
    match_resnet_to_hopf_budget,
    match_transformer_to_hopf_budget,
)
from othello_hopf.search.edax_bridge import (
    CppPVSPlayer,
    EdaxPlayer,
    find_edax_binary,
    play_paired_xot_match,
)
from othello_hopf.search.fast_hybrid_search import (
    FastCppPUCTPlayer,
    FastHybridConfig,
    has_cpp_tree,
    load_model_checkpoint,
)


def save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Exact Scaling-Law Architecture Specs (Tier-1 10.5M vs Tier-2 63.4M MACs)
# ---------------------------------------------------------------------------

def build_hopf_v5_pruned_cfg() -> HopfV5Config:
    """Tier-1 Gate O1-E Champion: 96,024 params, 10.48M MACs, exact D4."""
    return HopfV5Config(
        in_channels=15,
        global_dim=6,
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
        use_stability_bc=True,
        use_betti_parity=True,
        num_phase_leaves=15,
        phase_head_hidden=48,
    )


def build_hopf_v5_heavy_cfg(*, use_z2_soliton: bool = False) -> HopfV5Config:
    """Tier-2 Heavy Tactical Champion: 479,404 params (-52.3% vs RoPE-Heavy), 63.40M MACs, exact D4."""
    return HopfV5Config(
        in_channels=15,
        global_dim=6,
        complex_dim=64,
        num_blocks=6,
        num_heads=8,
        ffn_mult=2.0,
        stem_ray_channels=8,
        use_perimeter_stem=True,
        use_plaquette_stem=False,
        attn_mode="hermitian_ctc",
        use_stuart_landau=False,
        use_meta_plasticity=False,
        use_z2_soliton=use_z2_soliton,
        use_keldysh_ladder=False,
        use_stability_bc=True,
        use_betti_parity=True,
        num_phase_leaves=15,
        phase_head_hidden=64,
    )


def build_stage2_models(include_tier1: bool, include_z2: bool) -> list[tuple[str, str, str, Any, nn.Module]]:
    """Return strictly iso-FLOP model roster (MAC_baseline >= MAC_hopf_heavy)."""
    v5_heavy_cfg = build_hopf_v5_heavy_cfg(use_z2_soliton=False)
    v5_heavy = HopfV5SpinorNet(v5_heavy_cfg)

    tf_heavy_cfg, tf_heavy = match_transformer_to_hopf_budget(v5_heavy, num_layers=6, prefer_ge=True)
    rn_heavy_cfg, rn_heavy = match_resnet_to_hopf_budget(
        v5_heavy, num_blocks=8, prefer_ge=True, d4_equivariant=False
    )

    roster: list[tuple[str, str, str, Any, nn.Module]] = [
        ("hopf_v5_heavy", "hopf_v5", "HopfV5-Heavy", v5_heavy_cfg, v5_heavy),
        ("rope_transformer_heavy", "transformer", "VanillaRoPE-Heavy", tf_heavy_cfg, tf_heavy),
        ("iso_flop_resnet_heavy", "resnet", "IsoFlopResNet-Heavy", rn_heavy_cfg, rn_heavy),
    ]
    if include_z2:
        v5_z2_cfg = build_hopf_v5_heavy_cfg(use_z2_soliton=True)
        roster.insert(1, ("hopf_v5_heavy_z2", "hopf_v5", "HopfV5-Heavy-Z2", v5_z2_cfg, HopfV5SpinorNet(v5_z2_cfg)))
    if include_tier1:
        v5_t1_cfg = build_hopf_v5_pruned_cfg()
        roster.append(("hopf_v5_pruned_t1", "hopf_v5", "HopfV5-Pruned(10M)", v5_t1_cfg, HopfV5SpinorNet(v5_t1_cfg)))
    return roster


# ---------------------------------------------------------------------------
# 2. Dual-Benchmark Evaluation (Egaroucid L17 Midgame/Endgame + L11 Policy)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_egaroucid_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    model.eval()
    err_all: list[torch.Tensor] = []
    emp_all: list[torch.Tensor] = []
    wdl_ok = 0
    tot_n = 0
    pol_ok = 0
    pol_n = 0

    for batch in loader:
        x_sp = batch["spatial"].to(device, non_blocking=True)
        x_gl = batch["global"].to(device, non_blocking=True)
        disc_t = batch["disc_target"].to(device, dtype=torch.float32, non_blocking=True)
        pol_t = batch["policy_target"].to(device, dtype=torch.long, non_blocking=True)
        legal_m = batch["legal_mask"].to(device, dtype=torch.bool, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model(x_sp, x_gl)

        pred = out.disc_diff.float().clamp(-64.0, 64.0)
        err_all.append((pred - disc_t).abs().cpu())
        emp_all.append((x_gl[:, 0].float() * 60.0).round().cpu())

        bs = int(disc_t.shape[0])
        tot_n += bs
        wdl_ok += int((out.wdl_logits.argmax(dim=-1) == disc_diff_to_wdl_target(disc_t)).sum().item())

        valid_m = pol_t >= 0
        if valid_m.any():
            lg = out.policy_logits[valid_m].float()
            tm = pol_t[valid_m]
            lm = legal_m[valid_m].clone()
            lm.scatter_(1, tm.unsqueeze(1), True)
            lg = lg.masked_fill(~lm, -1e9)
            pol_ok += int((lg.argmax(dim=-1) == tm).sum().item())
            pol_n += int(valid_m.sum().item())

    errs = torch.cat(err_all)
    emps = torch.cat(emp_all)
    mid_m = (emps >= 25.0) & (emps <= 56.0)
    end_m = (emps >= 4.0) & (emps <= 24.0)
    return {
        "mae_overall": float(errs.mean().item()),
        "mae_midgame_25_56e": float(errs[mid_m].mean().item()) if bool(mid_m.any()) else float("nan"),
        "mae_endgame_4_24e": float(errs[end_m].mean().item()) if bool(end_m.any()) else float("nan"),
        "wdl_acc": float(wdl_ok / max(1, tot_n)),
        "policy_top1_acc": float(pol_ok / max(1, pol_n)) if pol_n > 0 else float("nan"),
        "num_positions": int(tot_n),
        "num_policy_positions": int(pol_n),
    }


def _update_ema(ema_sd: dict[str, torch.Tensor], model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                ema_sd[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
            else:
                ema_sd[k].copy_(v)


def train_stage2_model(
    *,
    key: str,
    model_type: str,
    label: str,
    cfg: Any,
    model: nn.Module,
    train_ds: OthelloPositionDataset,
    val_l17_ds: OthelloPositionDataset,
    val_l11_ds: OthelloPositionDataset,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    num_workers: int,
    ema_decay: float,
    seed: int,
    device: torch.device,
    use_amp: bool,
    ckpt_path: Path,
) -> dict[str, Any]:
    seed_everything(seed)
    prof = profile_model(model)
    model = model.to(device)
    amp_enabled = bool(use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = bool(amp_enabled and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    print(
        f"\n{'=' * 108}\n"
        f"[{label}] params={prof.params:,} | total_macs={prof.total_macs:,} ({prof.total_macs/1e6:.2f}M) | "
        f"train={len(train_ds):,} | epochs={epochs} | bs={batch_size} | lr={lr:.1e}\n"
        f"{'=' * 108}",
        flush=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=True,
        collate_fn=OthelloBatchCollator(augment_d4=True, seed=seed),
    )
    val_l17_loader = DataLoader(
        val_l17_ds,
        batch_size=min(1024, batch_size * 2),
        shuffle=False,
        num_workers=min(2, num_workers),
        pin_memory=(device.type == "cuda"),
        collate_fn=OthelloBatchCollator(augment_d4=False),
    )
    val_l11_loader = DataLoader(
        val_l11_ds,
        batch_size=min(1024, batch_size * 2),
        shuffle=False,
        num_workers=min(2, num_workers),
        pin_memory=(device.type == "cuda"),
        collate_fn=OthelloBatchCollator(augment_d4=False),
    )

    criterion = KeldyshFreeEnergyLoss(
        FreeEnergyConfig(
            huber_beta=2.0,
            wdl_weight=1.0,
            policy_weight=0.75,
            stage_aux_weight=0.0,
            mixture_bv_weight=0.40 if getattr(cfg, "use_z2_soliton", False) else 0.0,
            link_action_weight=0.005,
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = min(500, max(50, total_steps // 20))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    best_score = float("inf")
    best_epoch = 0
    best_l17: dict[str, float] = {}
    best_l11: dict[str, float] = {}
    best_sd: dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_mae_sum = 0.0
        tr_n = 0

        for step_i, batch in enumerate(train_loader):
            x_sp = batch["spatial"].to(device, non_blocking=True)
            x_gl = batch["global"].to(device, non_blocking=True)
            disc_t = batch["disc_target"].to(device, dtype=torch.float32, non_blocking=True)
            pol_t = batch["policy_target"].to(device, dtype=torch.long, non_blocking=True)
            legal_m = batch["legal_mask"].to(device, dtype=torch.bool, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(x_sp, x_gl)
                loss, bm = criterion(out, disc_t, pol_t, legal_m)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

            scheduler.step()
            _update_ema(ema_sd, model, decay=ema_decay)

            bs = int(disc_t.shape[0])
            tr_n += bs
            tr_mae_sum += bm["mae_final"] * bs

        # Evaluate EMA weights cleanly without losing live training state
        live_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_sd)
        l17_m = evaluate_egaroucid_split(model, val_l17_loader, device, amp_enabled, amp_dtype)
        l11_m = evaluate_egaroucid_split(model, val_l11_loader, device, amp_enabled, amp_dtype)
        model.load_state_dict(live_sd)

        ep_sec = time.perf_counter() - ep_t0
        tr_mae = tr_mae_sum / max(1, tr_n)
        # Primary checkpoint selection: Egaroucid Level-17 overall disc MAE
        if l17_m["mae_overall"] < best_score:
            best_score = l17_m["mae_overall"]
            best_epoch = ep
            best_l17 = copy.deepcopy(l17_m)
            best_l11 = copy.deepcopy(l11_m)
            best_sd = {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_type": model_type,
                    "config": cfg.to_dict(),
                    "state_dict": best_sd,
                    "metrics": {"l17": best_l17, "l11": best_l11, "epoch": best_epoch},
                    "profile": prof.to_dict(),
                },
                ckpt_path,
            )

        history.append({"epoch": ep, "sec": round(ep_sec, 1), "train_mae": round(tr_mae, 4), "l17": l17_m, "l11": l11_m})
        print(
            f"  Ep {ep:02d}/{epochs:02d} ({ep_sec:5.1f}s) | tr_mae={tr_mae:.3f} | "
            f"L17[all={l17_m['mae_overall']:.3f}, mid25-56={l17_m['mae_midgame_25_56e']:.3f}, "
            f"end4-24={l17_m['mae_endgame_4_24e']:.3f}, wdl={l17_m['wdl_acc']*100:5.2f}%] | "
            f"L11[pol@1={l11_m['policy_top1_acc']*100:5.2f}%, mae={l11_m['mae_overall']:.3f}]",
            flush=True,
        )

    # Restore best EMA weights and benchmark GPU throughput
    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    tp = benchmark_throughput(model, batch_sizes=(32, 128, 512), warmup=5, iters=20, amp=amp_enabled)
    train_sec = time.perf_counter() - t_start
    print(
        f"  DONE [{label}] Best Ep={best_epoch} | L17 MAE={best_l17['mae_overall']:.4f} "
        f"(Mid25-56={best_l17['mae_midgame_25_56e']:.4f}, End4-24={best_l17['mae_endgame_4_24e']:.4f}, "
        f"WDL={best_l17['wdl_acc']*100:.2f}%) | L11 Pol@1={best_l11['policy_top1_acc']*100:.2f}% | "
        f"bs512={tp[512]['boards_per_sec']:,.0f} b/s ({train_sec/60.0:.1f} min)",
        flush=True,
    )
    return {
        "key": key,
        "label": label,
        "model_type": model_type,
        "config": cfg.to_dict(),
        "profile": prof.to_dict(),
        "best_epoch": best_epoch,
        "best_l17": best_l17,
        "best_l11": best_l11,
        "throughput": {str(k): v for k, v in tp.items()},
        "train_seconds": round(train_sec, 1),
        "checkpoint": str(ckpt_path),
        "history": history,
    }


# ---------------------------------------------------------------------------
# 3. Official Championship Edax 4.7 Ladder & Heavy Iso-FLOP Paired XOT Gauntlets
# ---------------------------------------------------------------------------

def run_championship_gauntlets(
    *,
    report: dict[str, Any],
    report_path: Path,
    models_res: dict[str, Any],
    edax_levels: list[int],
    num_openings: int,
    sims: int,
    high_sims: int,
    exact_root_empties: int,
    exact_leaf_empties: int,
    device: torch.device,
) -> None:
    if not has_cpp_tree():
        print("[warn] libothello_tree.so not found; skipping championship gauntlets.")
        return

    # Select best HopfV5-Heavy variant (between hopf_v5_heavy and hopf_v5_heavy_z2) by L17 MAE
    hopf_cands = [k for k in ("hopf_v5_heavy", "hopf_v5_heavy_z2", "hopf_v5_pruned_t1") if k in models_res]
    if not hopf_cands:
        return
    champ_key = min(hopf_cands, key=lambda k: models_res[k]["best_l17"]["mae_overall"])
    champ_ckpt = Path(models_res[champ_key]["checkpoint"])
    champ_label = models_res[champ_key]["label"]

    print(f"\n{'=' * 108}")
    print(
        f"CHAMPIONSHIP PAIRED XOT GAUNTLETS | Champion={champ_label} ({champ_ckpt.name}) | "
        f"{num_openings} openings = {2*num_openings} games/opp | sims={sims} (high={high_sims}) | "
        f"exact={exact_root_empties}r/{exact_leaf_empties}l"
    )
    print(f"{'=' * 108}", flush=True)

    openings = generate_balanced_xot_openings(num_openings, seed=20261225, eval_depth=2)
    champ_model, _ = load_model_checkpoint(champ_ckpt, device=device)

    def _make_hybrid(m: nn.Module, name: str, n_sims: int, seed: int) -> FastCppPUCTPlayer:
        hcfg = FastHybridConfig(
            num_simulations=n_sims,
            batch_leaves=32,
            exact_root_empties=exact_root_empties,
            exact_leaf_empties=exact_leaf_empties,
            dirichlet_eps=0.0,
            use_amp=True,
            use_cuda_graph=True,
        )
        return FastCppPUCTPlayer(model=m, config=hcfg, name=name, device=device, seed=seed)

    champ_std = _make_hybrid(champ_model, f"{champ_label}({sims}s,e{exact_root_empties})", sims, 7001)
    champ_hi = (
        _make_hybrid(champ_model, f"{champ_label}({high_sims}s,e{exact_root_empties})", high_sims, 7002)
        if high_sims > sims
        else champ_std
    )

    gauntlet_rows: list[dict[str, Any]] = []
    match_queue: list[tuple[FastCppPUCTPlayer, Any]] = []

    # 1. Equal-sims head-to-head vs Heavy Iso-FLOP Baselines
    for b_idx, b_key in enumerate(("rope_transformer_heavy", "iso_flop_resnet_heavy", "hopf_v5_pruned_t1")):
        if b_key in models_res and b_key != champ_key:
            bm, _ = load_model_checkpoint(models_res[b_key]["checkpoint"], device=device)
            b_name = f"{models_res[b_key]['label']}({sims}s,e{exact_root_empties})"
            match_queue.append((champ_std, _make_hybrid(bm, b_name, sims, 7100 + b_idx)))

    # 2. Official Edax 4.7 Championship Ladder (uses high_sims for Edax >= L8)
    edax_bin = find_edax_binary()
    if edax_bin is not None:
        print(f"Using Edax binary: {edax_bin}", flush=True)
        for lvl in edax_levels:
            p_champ = champ_hi if lvl >= 8 else champ_std
            match_queue.append((p_champ, EdaxPlayer(level=lvl, edax_bin=edax_bin, threads=2, use_book=False)))
    else:
        print("[warn] Edax binary not found; falling back to C++20 PVS d5/d6/d7/d8.", flush=True)
        for d in (5, 6, 7, 8):
            match_queue.append((champ_std, CppPVSPlayer(depth=d, exact_empties=18)))

    print(f"\n{'Champion':<32} | {'Opponent':<34} | {'W-D-L':>9} | {'Score%':>7} | {'DiscDiff':>8} | {'Elo [95% CI]':>24}")
    print("-" * 128, flush=True)

    for p_champ, opp in match_queue:
        t0 = time.perf_counter()
        res = play_paired_xot_match(p_champ, opp, openings=openings, verbose=False)
        dt = time.perf_counter() - t0
        row = {
            "champion": p_champ.name,
            "opponent": opp.name,
            "wins": res.wins_a,
            "draws": res.draws,
            "losses": res.losses_a,
            "score_rate": round(res.score_rate_a, 4),
            "avg_disc_diff": round(res.avg_disc_diff_a, 2),
            "elo": round(res.elo_diff_a, 1),
            "elo_ci95": [round(res.elo_ci95_low, 1), round(res.elo_ci95_high, 1)],
            "seconds": round(dt, 1),
        }
        gauntlet_rows.append(row)
        print(
            f"{p_champ.name:<32} | {opp.name:<34} | {res.wins_a:2d}-{res.draws:2d}-{res.losses_a:2d} | "
            f"{res.score_rate_a*100:6.1f}% | {res.avg_disc_diff_a:+8.2f} | "
            f"{res.elo_diff_a:+6.1f} [{res.elo_ci95_low:+6.1f}, {res.elo_ci95_high:+6.1f}] ({dt:.0f}s)",
            flush=True,
        )
        if hasattr(opp, "close"):
            opp.close()
        report["gauntlets"] = gauntlet_rows
        save_json_atomic(report_path, report)

    print("=" * 128, flush=True)


# ---------------------------------------------------------------------------
# 4. CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage-2 Egaroucid L17/L11 Grandmaster Scaling & Championship Edax Gauntlet."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/stage2_egaroucid_scale"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/egaroucid_cache"))
    parser.add_argument("--l17-positions", type=int, default=1_500_000, help="Egaroucid L17 board+score positions.")
    parser.add_argument("--l11-games", type=int, default=45_000, help="Egaroucid v7.8 lv.11 vs Edax lv.11 games.")
    parser.add_argument("--l11-max-positions", type=int, default=1_500_000, help="Cap on L11 policy+value positions.")
    parser.add_argument("--use-small-transcripts", action="store_true", help="Use 105MB Egaroucid_Transcript.zip instead of 1.3GB v0002_0.zip.")
    parser.add_argument("--val-l17-size", type=int, default=50_000, help="Held-out L17 benchmark positions.")
    parser.add_argument("--val-l11-frac", type=float, default=0.03, help="Held-out game-disjoint L11 fraction.")

    parser.add_argument("--epochs", type=int, default=10, help="Training epochs over full Egaroucid corpus.")
    parser.add_argument("--batch-size", type=int, default=1024, help="Training batch size (BF16).")
    parser.add_argument("--lr", type=float, default=1.8e-3, help="Peak AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.998)
    parser.add_argument("--workers", type=int, default=4, help="DataLoader CPU feature workers.")
    parser.add_argument("--include-tier1", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-z2", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--gauntlet-openings", type=int, default=30, help="Paired XOT openings (x2 games/opp).")
    parser.add_argument("--gauntlet-sims", type=int, default=512, help="MCTS sims/move vs baselines & Edax <=L5.")
    parser.add_argument("--gauntlet-high-sims", type=int, default=1024, help="MCTS sims/move vs Edax >=L8.")
    parser.add_argument("--exact-root-empties", type=int, default=20, help="Exact C++20 root endgame threshold.")
    parser.add_argument("--exact-leaf-empties", type=int, default=16, help="Exact C++20 leaf endgame threshold.")
    parser.add_argument("--edax-levels", type=int, nargs="+", default=[1, 3, 5, 8, 10, 12, 15])
    parser.add_argument("--skip-gauntlets", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "stage2_egaroucid_report.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(
        f"Stage-2 Egaroucid Grandmaster Scaling | device={device} "
        f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | "
        f"cpp_core={bb.has_cpp_core()} | cpp_tree={has_cpp_tree()}",
        flush=True,
    )

    report: dict[str, Any] = (
        json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    )

    # 1. Prepare or reload cached Egaroucid L17 + L11 splits
    tr_npz = args.out_dir / "egaroucid_train.npz"
    v17_npz = args.out_dir / "egaroucid_val_l17.npz"
    v11_npz = args.out_dir / "egaroucid_val_l11.npz"

    if tr_npz.exists() and v17_npz.exists() and v11_npz.exists():
        print("[resume] Loading cached Egaroucid train/val_l17/val_l11 .npz splits...", flush=True)
        train_ds = load_npz_dataset(tr_npz)
        val_l17_ds = load_npz_dataset(v17_npz)
        val_l11_ds = load_npz_dataset(v11_npz)
    else:
        l17_zip = download_file_if_missing(EGAROUCID_L17_URL, args.cache_dir / "Egaroucid_Train_Data.zip")
        if args.use_small_transcripts:
            tr_zip = download_file_if_missing(
                EGAROUCID_TRANSCRIPT_URL, args.cache_dir / "Egaroucid_Transcript.zip"
            )
        else:
            tr_zip = download_file_if_missing(
                EGAROUCID_V2_0_URL, args.cache_dir / "Egaroucid_Train_Data_v0002_0.zip"
            )

        ds_l17 = load_egaroucid_l17_from_zip(
            l17_zip,
            num_positions=args.l17_positions + args.val_l17_size,
            seed=args.seed,
        )
        # Strictly partition L17 by unique position/game ID
        val_l17_frac = min(0.20, float(args.val_l17_size) / max(1, len(ds_l17)))
        tr_l17, val_l17_ds = split_dataset_by_game(ds_l17, val_frac=val_l17_frac, seed=args.seed)

        ds_l11 = load_egaroucid_transcripts_from_zip(
            tr_zip,
            num_games=args.l11_games,
            max_positions=args.l11_max_positions,
            seed=args.seed,
        )
        tr_l11, val_l11_ds = split_dataset_by_game(ds_l11, val_frac=args.val_l11_frac, seed=args.seed)
        train_ds = concat_datasets([tr_l17, tr_l11])

        save_npz_dataset(train_ds, tr_npz, compressed=False)
        save_npz_dataset(val_l17_ds, v17_npz, compressed=True)
        save_npz_dataset(val_l11_ds, v11_npz, compressed=True)
        print(
            f"[saved] train={len(train_ds):,} (L17={len(tr_l17):,} + L11={len(tr_l11):,}) | "
            f"val_l17={len(val_l17_ds):,} | val_l11={len(val_l11_ds):,}",
            flush=True,
        )

    report["dataset"] = {
        "num_train": len(train_ds),
        "num_val_l17": len(val_l17_ds),
        "num_val_l11": len(val_l11_ds),
        "source": train_ds.metadata.get("source", "egaroucid"),
    }
    save_json_atomic(report_path, report)

    # 2. Train Iso-FLOP Scaling-Law Matrix
    models_res = report.setdefault("models", {})
    roster = build_stage2_models(include_tier1=args.include_tier1, include_z2=args.include_z2)

    print("\n--- Stage-2 Exact Iso-FLOP Roster ---")
    for key, _mtype, label, _cfg, model in roster:
        p = profile_model(model)
        print(f"  {label:<24s} | params={p.params:9,d} | exact_macs={p.total_macs:11,d} ({p.total_macs/1e6:5.2f}M)")

    for key, mtype, label, cfg_obj, model in roster:
        ckpt_p = args.out_dir / "checkpoints" / f"{key}_ema_best.pt"
        if key in models_res and ckpt_p.exists():
            print(f"[resume] Skipping {label} (already completed -> {ckpt_p.name})", flush=True)
            continue
        res = train_stage2_model(
            key=key,
            model_type=mtype,
            label=label,
            cfg=cfg_obj,
            model=model,
            train_ds=train_ds,
            val_l17_ds=val_l17_ds,
            val_l11_ds=val_l11_ds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            num_workers=args.workers,
            ema_decay=args.ema_decay,
            seed=args.seed,
            device=device,
            use_amp=(device.type == "cuda"),
            ckpt_path=ckpt_p,
        )
        models_res[key] = res
        save_json_atomic(report_path, report)

    # Print crisp Stage-2 Scaling-Law Leaderboard
    print("\n" + "=" * 124)
    print(
        f"{'Model':<24} | {'Params':>9} | {'MACs(M)':>7} | {'L17 All':>8} | {'L17 Mid25-56':>12} | "
        f"{'L17 End4-24':>11} | {'L17 WDL':>8} | {'L11 Pol@1':>9} | {'bs512 b/s':>10}"
    )
    print("-" * 124)
    for key, _mt, _lbl, _c, _m in roster:
        if key not in models_res:
            continue
        r = models_res[key]
        p = r["profile"]
        l17 = r["best_l17"]
        l11 = r["best_l11"]
        tp512 = r["throughput"]["512"]["boards_per_sec"]
        print(
            f"{r['label']:<24} | {p['params']:9,d} | {p['total_macs']/1e6:7.2f} | "
            f"{l17['mae_overall']:8.4f} | {l17['mae_midgame_25_56e']:12.4f} | "
            f"{l17['mae_endgame_4_24e']:11.4f} | {l17['wdl_acc']*100:7.2f}% | "
            f"{l11['policy_top1_acc']*100:8.2f}% | {tp512:10,.0f}"
        )
    print("=" * 124, flush=True)

    # 3. Official Championship Edax 4.7 Ladder & Heavy Iso-FLOP Gauntlets
    if not args.skip_gauntlets:
        run_championship_gauntlets(
            report=report,
            report_path=report_path,
            models_res=models_res,
            edax_levels=list(args.edax_levels),
            num_openings=args.gauntlet_openings,
            sims=args.gauntlet_sims,
            high_sims=args.gauntlet_high_sims,
            exact_root_empties=args.exact_root_empties,
            exact_leaf_empties=args.exact_leaf_empties,
            device=device,
        )

    print(f"\nStage-2 Egaroucid Scaling Complete -> {report_path}", flush=True)
    return report


if __name__ == "__main__":
    main()
