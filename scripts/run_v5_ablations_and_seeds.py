#!/usr/bin/env python3
"""Overnight NMI Publication Campaign Orchestrator for HopfV5:
  Study A — 3-Seed Full Iso-FLOP Leaderboard (HopfV5-Default, HopfV5-SOTA, VanillaRoPETransformer
            x 3 seeds + IsoFlopResNet, D4EquivResNet, HopfOthelloNet v3) with Mean +/- Std & t-tests.
  Study B — Full 10-Operator Leave-One-Out Accuracy-per-MAC Ablation Suite (Gate O1-E).
  Study C — Calibrated Keldysh-MPC Pareto A/B Curve (Gate O2-B) across z_alpha in [1.0..2.5].

100% crash-proof & resumable: checkpoints and atomic JSON reports are persisted after every model
and every MPC operating point so an interrupted overnight run resumes seamlessly with zero rework.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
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

from othello_hopf.bench import ModelProfile, benchmark_throughput, profile_model
from othello_hopf.data import (
    OthelloBatchCollator,
    OthelloPositionDataset,
    load_npz_dataset,
    split_dataset_by_game,
)
from othello_hopf.evolution import ArchGenome, RuleBasedValidator
from othello_hopf.game import bitboard as bb
from othello_hopf.game.xot import generate_balanced_xot_openings
from othello_hopf.losses import FreeEnergyConfig, KeldyshFreeEnergyLoss, disc_diff_to_wdl_target
from othello_hopf.meta import MetaSearchPolicy, PhaseResidualCalibrator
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
from othello_hopf.search import NeuralOthelloPlayer, play_paired_xot_match


# ---------------------------------------------------------------------------
# Pure-Python Statistical Testing (Exact Student-t p-value, zero scipy dep)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: float) -> float:
    """Exact two-sided p-value for Student's t distribution (df > 0)."""
    if df <= 0.0 or not math.isfinite(t_stat):
        return 1.0
    if t_stat == 0.0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    return float(max(0.0, min(1.0, _reg_inc_beta(0.5 * df, 0.5, x))))


def compute_paired_and_welch_stats(xs: list[float], ys: list[float]) -> dict[str, Any]:
    """Compute exact paired & Welch two-sample t-statistics and p-values (x - y)."""
    a = np.asarray(xs, dtype=np.float64)
    b = np.asarray(ys, dtype=np.float64)
    n_a, n_b = int(a.size), int(b.size)
    mean_a = float(a.mean()) if n_a else 0.0
    mean_b = float(b.mean()) if n_b else 0.0
    std_a = float(a.std(ddof=1)) if n_a > 1 else 0.0
    std_b = float(b.std(ddof=1)) if n_b > 1 else 0.0
    diff_mean = mean_a - mean_b

    # Welch's two-sample t-test
    var_a = std_a ** 2
    var_b = std_b ** 2
    se_welch = math.sqrt((var_a / max(1, n_a)) + (var_b / max(1, n_b)))
    if se_welch > 1e-12 and n_a > 1 and n_b > 1:
        t_welch = diff_mean / se_welch
        num = (var_a / n_a + var_b / n_b) ** 2
        den = ((var_a / n_a) ** 2) / (n_a - 1) + ((var_b / n_b) ** 2) / (n_b - 1)
        df_welch = num / max(1e-12, den)
        p_welch = student_t_two_sided_p(t_welch, df_welch)
    else:
        t_welch, df_welch, p_welch = 0.0, float(max(1, n_a + n_b - 2)), 1.0

    # Paired t-test (when matched seeds exist)
    t_paired, df_paired, p_paired, diff_std = None, None, None, None
    if n_a == n_b and n_a > 1:
        diffs = a - b
        diff_std = float(diffs.std(ddof=1))
        se_p = diff_std / math.sqrt(float(n_a))
        df_paired = float(n_a - 1)
        if se_p > 1e-12:
            t_paired = float(diffs.mean() / se_p)
            p_paired = student_t_two_sided_p(t_paired, df_paired)
        else:
            t_paired = 0.0 if abs(diff_mean) < 1e-12 else math.copysign(float("inf"), diff_mean)
            p_paired = 1.0 if abs(diff_mean) < 1e-12 else 0.0

    return {
        "n_a": n_a,
        "n_b": n_b,
        "mean_a": round(mean_a, 5),
        "std_a": round(std_a, 5),
        "mean_b": round(mean_b, 5),
        "std_b": round(std_b, 5),
        "diff_mean_a_minus_b": round(diff_mean, 5),
        "diff_std": round(diff_std, 5) if diff_std is not None else None,
        "welch_t": round(float(t_welch), 4),
        "welch_df": round(float(df_welch), 3),
        "welch_p": round(float(p_welch), 6),
        "paired_t": round(float(t_paired), 4) if (t_paired is not None and math.isfinite(t_paired)) else None,
        "paired_df": df_paired,
        "paired_p": round(float(p_paired), 6) if p_paired is not None else None,
    }


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 5) if arr.size else 0.0,
        "std": round(float(arr.std(ddof=1)), 5) if arr.size > 1 else 0.0,
        "n": int(arr.size),
    }


# ---------------------------------------------------------------------------
# Atomic Crash-Proof JSON Persistence & Model Builders
# ---------------------------------------------------------------------------

def save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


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


def exact_model_profile(model: nn.Module) -> ModelProfile:
    """Compute exact ModelProfile (ensuring HopfV5SpinorNet fused GEMMs/ops are never undercounted)."""
    prof = profile_model(model)
    if isinstance(model, HopfV5SpinorNet):
        brk = model.exact_mac_breakdown(max_stage=None)
        if brk["total_macs"] > prof.total_macs:
            brk_s0 = model.exact_mac_breakdown(max_stage=0)
            brk_lam = model.exact_mac_breakdown(max_stage=model.cfg.num_blocks)
            z2_delta = max(0, brk["total_macs"] - brk_lam["total_macs"])
            return ModelProfile(
                params=brk["params"],
                module_macs=brk["module_macs"],
                physics_op_macs=brk["physics_and_attn_macs"],
                total_macs=brk["total_macs"],
                laminar_macs=brk_lam["total_macs"],
                expected_macs_25pct_z2=int(round(brk_lam["total_macs"] + 0.25 * z2_delta)),
                stage0_macs=brk_s0["total_macs"],
            )
    return prof


def build_hopf_v5_default_config() -> HopfV5Config:
    """Canonical HopfV5-Default (10.53M MACs): Dc=32, L=3, ray=4, hermitian_ctc, SL, meta_plasticity."""
    return HopfV5Config(
        complex_dim=32,
        num_blocks=3,
        num_heads=4,
        ffn_mult=2.0,
        stem_ray_channels=4,
        use_perimeter_stem=False,
        use_plaquette_stem=False,
        attn_mode="hermitian_ctc",
        use_stuart_landau=True,
        use_meta_plasticity=True,
        use_z2_soliton=False,
        use_keldysh_ladder=True,
        use_stability_bc=True,
        use_betti_parity=True,
        num_phase_leaves=15,
        phase_head_hidden=48,
    )


def build_hopf_v5_sota_config(max_macs: int = 10_740_000) -> HopfV5Config:
    """Full-operator HopfV5-SOTA strictly capped at <= max_macs (<= VanillaRoPETransformer's 10.74M).

    Tries the prompt-specified SOTA geometry first (Dc=28, L=4, H=4, ffn_mult=1.0, ray=4,
    perim=True, plaq=True, hermitian_ctc, stuart_landau=True, meta_plasticity=True, z2=True).
    If exact MACs exceed `max_macs`, shrinks width/depth while preserving all 10 operators,
    falling back to `RuleBasedValidator(max_macs=max_macs)` if still over budget.
    """
    candidates = [
        (28, 4, 4, 1.0),
        (24, 4, 4, 1.0),
        (28, 3, 4, 1.0),
        (24, 3, 4, 1.0),
    ]
    for dc, nb, nh, fm in candidates:
        cfg = HopfV5Config(
            complex_dim=dc,
            num_blocks=nb,
            num_heads=nh,
            ffn_mult=fm,
            stem_ray_channels=4,
            use_perimeter_stem=True,
            use_plaquette_stem=True,
            attn_mode="hermitian_ctc",
            use_stuart_landau=True,
            use_meta_plasticity=True,
            use_z2_soliton=True,
            use_keldysh_ladder=True,
            use_stability_bc=True,
            use_betti_parity=True,
            num_phase_leaves=15,
            phase_head_hidden=48,
        )
        m = HopfV5SpinorNet(cfg)
        if exact_model_profile(m).total_macs <= max_macs:
            return cfg

    # Deterministic Rule R1 algebraic repair fallback
    genome = ArchGenome(
        complex_dim=28,
        num_blocks=4,
        num_heads=4,
        ffn_mult=1.0,
        stem_ray_channels=4,
        use_perimeter_stem=True,
        use_plaquette_stem=True,
        attn_mode="hermitian_ctc",
        use_stuart_landau=True,
        use_meta_plasticity=True,
        use_z2_soliton=True,
        use_keldysh_ladder=True,
        use_stability_bc=True,
        use_betti_parity=True,
        num_phase_leaves=15,
        phase_head_hidden=48,
        family="hopfv5",
    )
    vres = RuleBasedValidator(max_macs=max_macs, family="hopfv5", exact_mac_check=True).validate_and_repair(genome)
    return vres.genome.to_hopf_v5_config()


def build_hopf_v5_pruned_config() -> HopfV5Config:
    """Gate O1-E Champion: retains ONLY the 5 causally verified physics operators
    (StabilityBC, PerimeterStem, HermitianCTC, Betti0Parity, FastRayHolonomy) and
    honestly prunes StuartLandauNorm, PlaquetteStem, MetaPlasticity, Z2Soliton, and
    KeldyshLadder -> 96,024 params (-44.6% vs RoPE), 10.48M exact MACs, 6.7e-8 D4.
    """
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


# ---------------------------------------------------------------------------
# Unified Training & Validation Harness (BF16-Native, Exact Hard-25% Metrics)
# ---------------------------------------------------------------------------

def _hard25_stats(
    score_vec: torch.Tensor,
    err_lam: torch.Tensor,
    err_fin: torch.Tensor,
    gate_z2: torch.Tensor,
) -> dict[str, float | int]:
    n = int(score_vec.numel())
    k = max(1, int(math.ceil(0.25 * n)))
    _, top_idx = torch.topk(score_vec, k=k, largest=True, sorted=False)
    hard_mask = torch.zeros(n, dtype=torch.bool)
    hard_mask[top_idx] = True
    easy_mask = ~hard_mask
    h_lam = float(err_lam[hard_mask].mean().item())
    h_fin = float(err_fin[hard_mask].mean().item())
    g_h = float(gate_z2[hard_mask].mean().item())
    g_e = float(gate_z2[easy_mask].mean().item()) if easy_mask.any() else g_h
    return {
        "hard25_count": int(k),
        "hard25_mae_laminar": h_lam,
        "hard25_mae_final": h_fin,
        "hard25_z2_lift": h_lam - h_fin,
        "z2_gate_hard25_mean": g_h,
        "z2_gate_easy75_mean": g_e,
        "z2_gate_selectivity": g_h - g_e,
    }


@torch.no_grad()
def evaluate_full(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: KeldyshFreeEnergyLoss,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    stage_mono_tol: float = 0.02,
) -> dict[str, Any]:
    model.eval()
    ys, p_fin, p_lam, gates, hards = [], [], [], [], []
    stage_chunks: list[list[torch.Tensor]] = []
    wdl_ok = 0
    pol_ok = 0
    pol_n = 0
    tot_n = 0
    loss_sum = 0.0
    link_sum = 0.0

    for batch in val_loader:
        x_sp = batch["spatial"].to(device, non_blocking=True)
        x_gl = batch["global"].to(device, non_blocking=True)
        disc_t = batch["disc_target"].to(device, dtype=torch.float32, non_blocking=True)
        pol_t = batch["policy_target"].to(device, dtype=torch.long, non_blocking=True)
        legal_m = batch["legal_mask"].to(device, dtype=torch.bool, non_blocking=True)
        hardness = batch["hardness"].detach().cpu().float().view(-1)

        bs = int(disc_t.shape[0])
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model(x_sp, x_gl)
            _, bm = criterion(out, disc_t, pol_t, legal_m)

        tot_n += bs
        loss_sum += bm["loss_total"] * bs
        link_sum += bm["link_energy"] * bs

        ys.append(disc_t.detach().cpu().float())
        p_fin.append(out.disc_diff.detach().cpu().float())
        p_lam.append(out.laminar_disc_diff.detach().cpu().float())
        gates.append(out.gate_z2.detach().cpu().float().view(-1))
        hards.append(hardness)

        if not stage_chunks:
            stage_chunks = [[] for _ in range(len(out.stage_disc_diffs))]
        for s_idx, sd in enumerate(out.stage_disc_diffs):
            stage_chunks[s_idx].append(sd.clamp(-64.0, 64.0).detach().cpu().float())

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

    y = torch.cat(ys)
    pf = torch.cat(p_fin)
    pl = torch.cat(p_lam)
    gv = torch.cat(gates)
    hv = torch.cat(hards)

    err_f = (pf - y).abs()
    err_l = (pl - y).abs()

    stage_maes = [float((torch.cat(ch) - y).abs().mean().item()) for ch in stage_chunks]
    if isinstance(model, HopfV5SpinorNet):
        lam_len = min(len(stage_maes), model.cfg.num_blocks + 1)
    elif isinstance(model, HopfOthelloNet):
        lam_len = min(len(stage_maes), model.cfg.num_stages + 1)
    else:
        lam_len = len(stage_maes)

    lam_maes = stage_maes[:lam_len]
    deltas = [lam_maes[k] - lam_maes[k - 1] for k in range(1, len(lam_maes))]
    max_reg = max(0.0, max(deltas)) if deltas else 0.0
    mono = all(d <= stage_mono_tol for d in deltas) if deltas else True

    by_hard = _hard25_stats(hv, err_l, err_f, gv)
    by_lerr = _hard25_stats(err_l, err_l, err_f, gv)

    res: dict[str, Any] = {
        "num_val": tot_n,
        "loss_total": loss_sum / max(1, tot_n),
        "link_energy": link_sum / max(1, tot_n),
        "mae_final": float(err_f.mean().item()),
        "mae_laminar": float(err_l.mean().item()),
        "wdl_acc": float(wdl_ok / max(1, tot_n)),
        "policy_top1_acc": float(pol_ok / pol_n) if pol_n > 0 else 0.0,
        "z2_gate_mean": float(gv.mean().item()),
        "stage_maes": stage_maes,
        "max_stage_regression": max_reg,
        "keldysh_monotonic": mono,
        "hard25_by_hardness": by_hard,
        "hard25_by_laminar_error": by_lerr,
        "hard25_mae_laminar": by_hard["hard25_mae_laminar"],
        "hard25_mae_final": by_hard["hard25_mae_final"],
        "hard25_z2_lift": by_hard["hard25_z2_lift"],
        "lam_err_hard25_z2_lift": by_lerr["hard25_z2_lift"],
    }
    for i, sm in enumerate(stage_maes):
        res[f"mae_s{i}"] = sm
    return res


def train_and_benchmark(
    model: nn.Module,
    model_type: str,
    cfg: Any,
    label: str,
    train_ds: OthelloPositionDataset,
    val_ds: OthelloPositionDataset,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    stage_aux_weight: float,
    seed: int,
    device: torch.device,
    use_amp: bool,
    augment_d4: bool,
    ckpt_path: Optional[Path] = None,
) -> dict[str, Any]:
    set_seed(seed)
    model = model.to(device)
    prof = exact_model_profile(model)

    amp_enabled = bool(use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = amp_enabled and (amp_dtype == torch.float16)

    train_col = OthelloBatchCollator(augment_d4=augment_d4, seed=seed)
    val_col = OthelloBatchCollator(augment_d4=False, seed=seed + 1000)
    dl_gen = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=train_col,
        generator=dl_gen,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=val_col,
        pin_memory=(device.type == "cuda"),
    )

    criterion = KeldyshFreeEnergyLoss(FreeEnergyConfig(stage_aux_weight=stage_aux_weight))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.05
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    print(
        f"\n[{label}] seed={seed} | epochs={epochs} | aux_w={stage_aux_weight:.2f} | "
        f"params={prof.params:,} | total_macs={prof.total_macs:,} "
        f"(mod={prof.module_macs:,}, phys={prof.physics_op_macs:,})"
    )

    best_mae = float("inf")
    best_epoch = 0
    best_metrics: dict[str, Any] = {}
    best_sd: dict[str, torch.Tensor] = {}
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_n = 0
        tr_mae_sum = 0.0

        for batch in train_loader:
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            bs = int(disc_t.shape[0])
            tr_n += bs
            tr_mae_sum += bm["mae_final"] * bs

        scheduler.step()
        vm = evaluate_full(model, val_loader, criterion, device, amp_enabled, amp_dtype)
        ep_sec = time.perf_counter() - ep_t0
        vm["epoch"] = ep
        vm["train_mae"] = tr_mae_sum / max(1, tr_n)
        vm["epoch_sec"] = round(ep_sec, 2)

        if vm["mae_final"] < best_mae:
            best_mae = vm["mae_final"]
            best_epoch = ep
            best_metrics = copy.deepcopy(vm)
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep == 1 or ep == epochs or ep % max(1, epochs // 4) == 0:
            s_str = "->".join(f"{m:.2f}" for m in vm["stage_maes"])
            print(
                f"  Ep {ep:02d}/{epochs:02d} ({ep_sec:4.1f}s) | tr_mae={vm['train_mae']:.3f} | "
                f"val_mae={vm['mae_final']:.3f} | wdl={vm['wdl_acc']*100:5.1f}% | "
                f"pol@1={vm['policy_top1_acc']*100:5.1f}% | H25={vm['hard25_mae_final']:.3f} | "
                f"stages=[{s_str}]"
            )

    train_sec = time.perf_counter() - t_start
    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})

    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_type": model_type,
                "config": cfg.to_dict(),
                "state_dict": best_sd,
                "metrics": best_metrics,
                "profile": prof.to_dict(),
            },
            ckpt_path,
        )

    tp = benchmark_throughput(model, batch_sizes=(128, 512), warmup=5, iters=20, amp=amp_enabled)
    print(
        f"  DONE [{label}] Best Ep={best_epoch} MAE={best_mae:.4f} WDL={best_metrics['wdl_acc']*100:.2f}% "
        f"Pol@1={best_metrics['policy_top1_acc']*100:.2f}% | "
        f"bs128={tp[128]['boards_per_sec']:,.0f} b/s | bs512={tp[512]['boards_per_sec']:,.0f} b/s"
    )

    return {
        "label": label,
        "model_type": model_type,
        "seed": int(seed),
        "epochs": int(epochs),
        "stage_aux_weight": float(stage_aux_weight),
        "config": cfg.to_dict(),
        "profile": prof.to_dict(),
        "throughput": {str(k): v for k, v in tp.items()},
        "best_epoch": int(best_epoch),
        "best_metrics": best_metrics,
        "train_seconds": round(train_sec, 2),
        "checkpoint": str(ckpt_path) if ckpt_path is not None else None,
    }


# ---------------------------------------------------------------------------
# Study A: 3-Seed Full Iso-FLOP Leaderboard
# ---------------------------------------------------------------------------

def run_study_a_seeds(
    report: dict[str, Any],
    report_path: Path,
    train_ds: OthelloPositionDataset,
    val_ds: OthelloPositionDataset,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    print("\n" + "=" * 108)
    print(f"STUDY A — 3-SEED FULL ISO-FLOP LEADERBOARD (seeds={args.seeds}, epochs={args.epochs})")
    print("=" * 108)

    study_a = report.setdefault("study_a_leaderboard", {})
    runs = study_a.setdefault("runs", {})
    ckpt_dir = args.out_dir / "checkpoints"

    # Reference HopfV3 budget anchor for exact iso-FLOP matching
    hopf_v3_ref = HopfOthelloNet(HopfConfig())
    v5_pruned_cfg = build_hopf_v5_pruned_config()
    v5_def_cfg = build_hopf_v5_default_config()
    v5_sota_cfg = build_hopf_v5_sota_config(max_macs=10_740_000)
    tf_cfg, _ = match_transformer_to_hopf_budget(hopf_v3_ref, prefer_ge=True)
    res_cfg, _ = match_resnet_to_hopf_budget(hopf_v3_ref, prefer_ge=True, d4_equivariant=False)
    d4res_cfg, _ = match_resnet_to_hopf_budget(hopf_v3_ref, prefer_ge=True, d4_equivariant=True)
    v3_cfg = HopfConfig()

    schedule: list[tuple[str, str, str, Any, float, list[int]]] = [
        ("hopf_v5_pruned", "hopf_v5", "HopfV5-Pruned", v5_pruned_cfg, 0.0, list(args.seeds)),
        ("hopf_v5_default", "hopf_v5", "HopfV5-Default", v5_def_cfg, args.stage_aux_weight, list(args.seeds)),
        ("hopf_v5_sota", "hopf_v5", "HopfV5-SOTA", v5_sota_cfg, args.stage_aux_weight, list(args.seeds)),
        ("vanilla_rope_transformer", "transformer", "VanillaRoPETransformer", tf_cfg, 0.0, list(args.seeds)),
        ("iso_flop_resnet", "resnet", "IsoFlopResNet", res_cfg, 0.0, [args.seeds[0]]),
        ("d4_equiv_resnet", "d4_resnet", "D4EquivResNet", d4res_cfg, 0.0, [args.seeds[0]]),
        ("hopf_v3", "hopf", "HopfOthelloNet-v3", v3_cfg, args.v3_stage_aux_weight, [args.seeds[0]]),
    ]

    def _instantiate(mtype: str, cfg_obj: Any) -> nn.Module:
        if mtype == "hopf_v5":
            return HopfV5SpinorNet(cfg_obj)
        if mtype == "transformer":
            return VanillaRoPETransformer(cfg_obj)
        if mtype in ("resnet", "d4_resnet"):
            return IsoFlopResNet(cfg_obj)
        if mtype == "hopf":
            return HopfOthelloNet(cfg_obj)
        raise ValueError(f"Unknown model_type: {mtype}")

    for family_key, mtype, pretty_name, cfg_obj, aux_w, seed_list in schedule:
        fam_runs = runs.setdefault(family_key, {})
        for s in seed_list:
            s_key = str(s)
            if s_key in fam_runs:
                print(f"[RESUME] Skipping Study A {pretty_name} seed={s} (already completed).")
                continue
            model = _instantiate(mtype, cfg_obj)
            ckpt_p = ckpt_dir / f"{family_key}_seed{s}.pt"
            res = train_and_benchmark(
                model=model,
                model_type=mtype,
                cfg=cfg_obj,
                label=pretty_name,
                train_ds=train_ds,
                val_ds=val_ds,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                stage_aux_weight=aux_w,
                seed=s,
                device=device,
                use_amp=args.amp,
                augment_d4=args.augment_d4,
                ckpt_path=ckpt_p,
            )
            fam_runs[s_key] = res
            save_json_atomic(report_path, report)

    # Aggregate 3-seed Mean +/- Std summary table
    summary_rows: dict[str, dict[str, Any]] = {}
    for family_key, _mtype, pretty_name, _cfg_obj, _aux_w, seed_list in schedule:
        fam_runs = runs.get(family_key, {})
        ordered = [fam_runs[str(s)] for s in seed_list if str(s) in fam_runs]
        if not ordered:
            continue
        first_prof = ordered[0]["profile"]
        summary_rows[family_key] = {
            "name": pretty_name,
            "seeds": [r["seed"] for r in ordered],
            "params": int(first_prof["params"]),
            "total_macs": int(first_prof["total_macs"]),
            "val_mae": _mean_std([r["best_metrics"]["mae_final"] for r in ordered]),
            "wdl_acc": _mean_std([r["best_metrics"]["wdl_acc"] for r in ordered]),
            "policy_top1_acc": _mean_std([r["best_metrics"]["policy_top1_acc"] for r in ordered]),
            "hard25_mae": _mean_std([r["best_metrics"]["hard25_mae_final"] for r in ordered]),
            "bps_128": _mean_std([r["throughput"]["128"]["boards_per_sec"] for r in ordered]),
            "bps_512": _mean_std([r["throughput"]["512"]["boards_per_sec"] for r in ordered]),
        }
    study_a["summary"] = summary_rows

    # Exact Welch & Paired t-tests: HopfV5-Pruned, HopfV5-Default & HopfV5-SOTA vs VanillaRoPETransformer
    sig_tests: dict[str, Any] = {}
    tf_runs = runs.get("vanilla_rope_transformer", {})
    for v5_key in ("hopf_v5_pruned", "hopf_v5_default", "hopf_v5_sota"):
        v5_runs = runs.get(v5_key, {})
        common_seeds = [str(s) for s in args.seeds if str(s) in v5_runs and str(s) in tf_runs]
        if len(common_seeds) >= 2:
            sig_tests[f"{v5_key}_vs_transformer"] = {
                "seeds": [int(s) for s in common_seeds],
                "val_mae": compute_paired_and_welch_stats(
                    [v5_runs[s]["best_metrics"]["mae_final"] for s in common_seeds],
                    [tf_runs[s]["best_metrics"]["mae_final"] for s in common_seeds],
                ),
                "policy_top1_acc": compute_paired_and_welch_stats(
                    [v5_runs[s]["best_metrics"]["policy_top1_acc"] for s in common_seeds],
                    [tf_runs[s]["best_metrics"]["policy_top1_acc"] for s in common_seeds],
                ),
                "wdl_acc": compute_paired_and_welch_stats(
                    [v5_runs[s]["best_metrics"]["wdl_acc"] for s in common_seeds],
                    [tf_runs[s]["best_metrics"]["wdl_acc"] for s in common_seeds],
                ),
                "hard25_mae": compute_paired_and_welch_stats(
                    [v5_runs[s]["best_metrics"]["hard25_mae_final"] for s in common_seeds],
                    [tf_runs[s]["best_metrics"]["hard25_mae_final"] for s in common_seeds],
                ),
            }
    study_a["significance_tests"] = sig_tests
    save_json_atomic(report_path, report)

    # Print crisp NMI Leaderboard Table
    print("\n" + "=" * 124)
    print(
        f"{'Model':<24} | {'N':>2} | {'MACs(M)':>7} | {'Val MAE':>15} | {'WDL (%)':>15} | "
        f"{'Policy@1 (%)':>15} | {'Hard25 MAE':>15} | {'bs=512 (b/s)':>13}"
    )
    print("-" * 124)
    for key in ("hopf_v5_pruned", "hopf_v5_default", "hopf_v5_sota", "vanilla_rope_transformer", "hopf_v3", "iso_flop_resnet", "d4_equiv_resnet"):
        row = summary_rows.get(key)
        if not row:
            continue
        def _fmt(d: dict[str, float], scale: float = 1.0, dec: int = 3) -> str:
            if d["n"] > 1:
                return f"{d['mean']*scale:.{dec}f} +/- {d['std']*scale:.{dec}f}"
            return f"{d['mean']*scale:.{dec}f}"
        print(
            f"{row['name']:<24} | {row['val_mae']['n']:>2d} | {row['total_macs']/1e6:>7.2f} | "
            f"{_fmt(row['val_mae'], 1.0, 3):>15} | {_fmt(row['wdl_acc'], 100.0, 2):>15} | "
            f"{_fmt(row['policy_top1_acc'], 100.0, 2):>15} | {_fmt(row['hard25_mae'], 1.0, 3):>15} | "
            f"{row['bps_512']['mean']:>13,.0f}"
        )
    print("=" * 124)
    for cmp_name, cmp_data in sig_tests.items():
        m_t = cmp_data["val_mae"]
        p_t = cmp_data["policy_top1_acc"]
        print(
            f"  [t-test] {cmp_name}: "
            f"dMAE={m_t['diff_mean_a_minus_b']:+.4f} (paired t={m_t['paired_t']}, p={m_t['paired_p']}; welch p={m_t['welch_p']}) | "
            f"dPol={p_t['diff_mean_a_minus_b']*100:+.2f}% (paired t={p_t['paired_t']}, p={p_t['paired_p']})"
        )


# ---------------------------------------------------------------------------
# Study B: Full 10-Operator Leave-One-Out Accuracy-per-MAC Ablation (Gate O1-E)
# ---------------------------------------------------------------------------

V5_ABLATION_SPECS: list[tuple[str, str, Any, str]] = [
    ("no_hermitian_ctc", "attn_mode", "real_softmax", "-HermitianCTC (real_softmax)"),
    ("no_stuart_landau", "use_stuart_landau", False, "-StuartLandau (RMSNorm)"),
    ("no_fast_ray_holonomy", "stem_ray_channels", 0, "-FastRayHolonomy (ray=0)"),
    ("no_perimeter_stem", "use_perimeter_stem", False, "-PerimeterStem"),
    ("no_plaquette_stem", "use_plaquette_stem", False, "-PlaquetteStem"),
    ("no_z2_soliton", "use_z2_soliton", False, "-AdaptiveZ2Soliton"),
    ("no_stability_bc", "use_stability_bc", False, "-StabilityBC"),
    ("no_betti_parity", "use_betti_parity", False, "-Betti0Parity"),
    ("no_meta_plasticity", "use_meta_plasticity", False, "-MetaPlasticity"),
    ("no_keldysh_ladder", "use_keldysh_ladder", False, "-KeldyshLadder"),
]


def run_study_b_ablations(
    report: dict[str, Any],
    report_path: Path,
    train_ds: OthelloPositionDataset,
    val_ds: OthelloPositionDataset,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    print("\n" + "=" * 108)
    print(
        f"STUDY B — 10-OPERATOR LEAVE-ONE-OUT ABLATION SUITE (Gate O1-E | "
        f"anchor={args.ablation_anchor}, epochs={args.ablation_epochs}, seed={args.seeds[0]})"
    )
    print("=" * 108)

    study_b = report.setdefault("study_b_ablations", {})
    abl_runs = study_b.setdefault("runs", {})
    seed0 = int(args.seeds[0])

    anchor_cfg = (
        build_hopf_v5_sota_config(max_macs=10_740_000)
        if args.ablation_anchor == "sota"
        else build_hopf_v5_default_config()
    )
    study_b["anchor_type"] = args.ablation_anchor
    study_b["anchor_config"] = anchor_cfg.to_dict()
    study_b["epochs"] = int(args.ablation_epochs)
    study_b["seed"] = seed0

    if "anchor" not in abl_runs:
        anchor_model = HopfV5SpinorNet(anchor_cfg)
        abl_runs["anchor"] = train_and_benchmark(
            model=anchor_model,
            model_type="hopf_v5",
            cfg=anchor_cfg,
            label=f"AblAnchor:HopfV5-{args.ablation_anchor.upper()}",
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=args.ablation_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            stage_aux_weight=args.stage_aux_weight,
            seed=seed0,
            device=device,
            use_amp=args.amp,
            augment_d4=args.augment_d4,
            ckpt_path=args.out_dir / "checkpoints" / f"ablation_anchor_{args.ablation_anchor}.pt",
        )
        save_json_atomic(report_path, report)
    else:
        print("[RESUME] Skipping Study B anchor (already completed).")

    anchor_res = abl_runs["anchor"]
    anchor_mae = float(anchor_res["best_metrics"]["mae_final"])
    anchor_pol = float(anchor_res["best_metrics"]["policy_top1_acc"])
    anchor_wdl = float(anchor_res["best_metrics"]["wdl_acc"])
    anchor_macs = int(anchor_res["profile"]["total_macs"])

    scorecard: list[dict[str, Any]] = []
    for abl_key, field_name, disabled_val, pretty_label in V5_ABLATION_SPECS:
        cur_val = getattr(anchor_cfg, field_name)
        if cur_val == disabled_val:
            scorecard.append(
                {
                    "key": abl_key,
                    "label": pretty_label,
                    "skipped_not_in_anchor": True,
                    "verdict": "N/A (inactive in anchor)",
                }
            )
            continue

        if abl_key not in abl_runs:
            abl_cfg = copy.deepcopy(anchor_cfg)
            setattr(abl_cfg, field_name, disabled_val)
            abl_model = HopfV5SpinorNet(abl_cfg)
            abl_runs[abl_key] = train_and_benchmark(
                model=abl_model,
                model_type="hopf_v5",
                cfg=abl_cfg,
                label=f"Ablation:{pretty_label}",
                train_ds=train_ds,
                val_ds=val_ds,
                epochs=args.ablation_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                stage_aux_weight=args.stage_aux_weight,
                seed=seed0,
                device=device,
                use_amp=args.amp,
                augment_d4=args.augment_d4,
                ckpt_path=None,
            )
            save_json_atomic(report_path, report)
        else:
            print(f"[RESUME] Skipping Study B {pretty_label} (already completed).")

        res = abl_runs[abl_key]
        m_abl = float(res["best_metrics"]["mae_final"])
        p_abl = float(res["best_metrics"]["policy_top1_acc"])
        w_abl = float(res["best_metrics"]["wdl_acc"])
        macs_abl = int(res["profile"]["total_macs"])
        bps512 = float(res["throughput"]["512"]["boards_per_sec"])

        # Positive delta means the operator HELPED when present (removing it degraded performance!)
        delta_mae = m_abl - anchor_mae
        delta_pol = anchor_pol - p_abl
        delta_wdl = anchor_wdl - w_abl
        delta_macs_saved = anchor_macs - macs_abl

        if delta_mae >= 0.015 or (delta_mae > 0.0 and delta_pol >= 0.005):
            verdict = "KEEP (FREE)" if delta_macs_saved <= 0 else "KEEP"
        elif delta_mae > 0.0 or delta_pol >= 0.005:
            verdict = "AUDIT (MARGINAL)"
        else:
            verdict = "DROP"

        scorecard.append(
            {
                "key": abl_key,
                "label": pretty_label,
                "skipped_not_in_anchor": False,
                "params": int(res["profile"]["params"]),
                "total_macs": macs_abl,
                "val_mae": round(m_abl, 5),
                "policy_top1_acc": round(p_abl, 5),
                "wdl_acc": round(w_abl, 5),
                "delta_mae": round(delta_mae, 5),
                "delta_policy": round(delta_pol, 5),
                "delta_wdl": round(delta_wdl, 5),
                "delta_macs_saved": int(delta_macs_saved),
                "bps_512": round(bps512, 1),
                "verdict": verdict,
            }
        )

    study_b["scorecard"] = scorecard
    save_json_atomic(report_path, report)

    print("\n" + "=" * 126)
    print(
        f"{'Ablation Variant':<30} | {'MACs(M)':>7} | {'dMAC(M)':>7} | {'Val MAE':>8} | {'dMAE':>8} | "
        f"{'dPol(%)':>8} | {'dWDL(%)':>8} | {'bs512(b/s)':>11} | {'Verdict'}"
    )
    print("-" * 126)
    print(
        f"{'Anchor (Full)':<30} | {anchor_macs/1e6:>7.2f} | {'0.00':>7} | {anchor_mae:>8.4f} | {'+0.0000':>8} | "
        f"{'+0.00%':>8} | {'+0.00%':>8} | {anchor_res['throughput']['512']['boards_per_sec']:>11,.0f} | ANCHOR"
    )
    for row in scorecard:
        if row.get("skipped_not_in_anchor"):
            print(f"{row['label']:<30} | {'---':>7} | {'---':>7} | {'---':>8} | {'---':>8} | {'---':>8} | {'---':>8} | {'---':>11} | {row['verdict']}")
        else:
            print(
                f"{row['label']:<30} | {row['total_macs']/1e6:>7.2f} | {row['delta_macs_saved']/1e6:>7.2f} | "
                f"{row['val_mae']:>8.4f} | {row['delta_mae']:>+8.4f} | {row['delta_policy']*100:>+7.2f}% | "
                f"{row['delta_wdl']*100:>+7.2f}% | {row['bps_512']:>11,.0f} | {row['verdict']}"
            )
    print("=" * 126)


# ---------------------------------------------------------------------------
# Study C: Calibrated Keldysh-MPC Pareto A/B Curve (Gate O2-B)
# ---------------------------------------------------------------------------

class _PhaseCalibratedMPCPlayer(NeuralOthelloPlayer):
    """2-ply NeuralOthelloPlayer dynamically driven by `MetaSearchPolicy` at every `empties`."""

    def __init__(
        self,
        model: nn.Module,
        policy: MetaSearchPolicy,
        z_alpha: float,
        name: str,
        device: torch.device,
        exact_endgame_empties: int = 8,
        use_amp: bool = True,
    ) -> None:
        self.policy = copy.deepcopy(policy)
        self.policy.z_alpha = float(z_alpha)
        self.z_alpha = float(z_alpha)
        self.stage_eval_counts: dict[int, int] = {}
        init_stage = self.policy.mpc_stage(30)
        init_margin = self.policy.mpc_margin(30, stage=init_stage)
        super().__init__(
            model=model,
            name=name,
            depth=2,
            device=device,
            use_keldysh_mpc=True,
            mpc_stage=init_stage,
            mpc_margin=init_margin,
            exact_endgame_empties=exact_endgame_empties,
            use_amp=use_amp,
        )

    def select_move_with_score(self, P: int, O: int) -> tuple[int, float]:
        empties = 64 - bb.popcount(P | O)
        stage = self.policy.mpc_stage(empties)
        margin = self.policy.mpc_margin(empties, stage=stage)
        self.mpc_stage = stage
        self.mpc_margin = margin
        self.stage_eval_counts[stage] = self.stage_eval_counts.get(stage, 0) + 1
        return super().select_move_with_score(P, O)


def _load_hopf_v5_from_ckpt(ckpt_path: Path, device: torch.device) -> HopfV5SpinorNet:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    valid_keys = {f.name for f in dataclasses.fields(HopfV5Config)}
    cfg = HopfV5Config(**{k: v for k, v in payload["config"].items() if k in valid_keys})
    model = HopfV5SpinorNet(cfg)
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()


def run_study_c_keldysh_mpc(
    report: dict[str, Any],
    report_path: Path,
    val_ds: OthelloPositionDataset,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    print("\n" + "=" * 108)
    print(
        f"STUDY C — CALIBRATED KELDYSH-MPC PARETO A/B CURVE (Gate O2-B | "
        f"openings={args.mpc_openings}, z_alphas={args.mpc_z_alphas})"
    )
    print("=" * 108)

    # Locate HopfV5-Default checkpoint (Study A seed0 -> explicit --mpc-ckpt -> run003 fallback)
    seed0 = int(args.seeds[0])
    candidates = []
    if args.mpc_ckpt is not None:
        candidates.append(args.mpc_ckpt)
    candidates.append(args.out_dir / "checkpoints" / f"hopf_v5_default_seed{seed0}.pt")
    candidates.append(_ROOT / "runs" / "run003_hopfv5_showdown" / "hopf_v5_default_best.pt")

    ckpt_path = next((p for p in candidates if p.exists()), None)
    if ckpt_path is None:
        raise FileNotFoundError(
            f"No HopfV5-Default checkpoint found for Study C. Checked: {[str(p) for p in candidates]}"
        )

    print(f"Loading HopfV5-Default checkpoint for Study C -> {ckpt_path}")
    model = _load_hopf_v5_from_ckpt(ckpt_path, device=device)

    # Calibrate phase-by-stage residual sigma(k, empties)
    calibrator = PhaseResidualCalibrator(z_alpha=2.0, use_amp=args.amp)
    policy = calibrator.calibrate(model, val_ds, device=device, model_name="HopfV5-Default")
    policy_path = args.out_dir / "hopf_v5_default_meta_policy.json"
    policy.save(policy_path)
    print(policy.format_calibration_table())

    # Exact per-stage MACs for honest MAC-reduction computation
    full_macs = int(model.exact_mac_breakdown(max_stage=None)["total_macs"])
    stage_macs = {
        k: int(model.exact_mac_breakdown(max_stage=k)["total_macs"])
        for k in range(model.cfg.num_blocks + 1)
    }

    study_c = report.setdefault("study_c_keldysh_mpc", {})
    study_c["checkpoint"] = str(ckpt_path)
    study_c["meta_policy_path"] = str(policy_path)
    study_c["full_macs"] = full_macs
    study_c["stage_macs"] = {str(k): v for k, v in stage_macs.items()}
    study_c["num_openings"] = int(args.mpc_openings)
    study_c["exact_endgame_empties"] = int(args.mpc_exact_empties)
    curve = study_c.setdefault("points", {})

    openings = generate_balanced_xot_openings(
        num_openings=args.mpc_openings,
        ply=8,
        seed=args.seeds[0] + 500,
        eval_depth=3,
        max_abs_eval=3.0,
    )
    if len(openings) < args.mpc_openings:
        openings.extend(
            generate_balanced_xot_openings(
                num_openings=args.mpc_openings - len(openings),
                ply=8,
                seed=args.seeds[0] + 1500,
                eval_depth=0,
            )
        )

    unpruned = NeuralOthelloPlayer(
        model=model,
        name="HopfV5-2ply-Unpruned",
        depth=2,
        device=device,
        use_keldysh_mpc=False,
        exact_endgame_empties=args.mpc_exact_empties,
        use_amp=args.amp,
    )

    for z_val in args.mpc_z_alphas:
        z_key = f"{z_val:.2f}"
        if z_key in curve:
            print(f"[RESUME] Skipping Study C z_alpha={z_key} (already completed).")
            continue

        unpruned.reset_stats()
        mpc_player = _PhaseCalibratedMPCPlayer(
            model=model,
            policy=policy,
            z_alpha=z_val,
            name=f"HopfV5-2ply-MPC(z={z_val:.1f})",
            device=device,
            exact_endgame_empties=args.mpc_exact_empties,
            use_amp=args.amp,
        )
        mres = play_paired_xot_match(mpc_player, unpruned, openings=openings, verbose=False)

        # Weighted average screening stage MACs across all searched positions
        tot_stage_calls = sum(mpc_player.stage_eval_counts.values())
        if tot_stage_calls > 0:
            avg_screen_macs = sum(
                stage_macs.get(st, stage_macs[1]) * cnt
                for st, cnt in mpc_player.stage_eval_counts.items()
            ) / float(tot_stage_calls)
        else:
            avg_screen_macs = float(stage_macs.get(1, full_macs))

        prune_rate = float(mpc_player.stats.mpc_prune_rate)
        # 1. Fused-reuse Keldysh MAC savings (cached stage-k tensor continues to stage K on survivors)
        fused_savings = prune_rate * (1.0 - avg_screen_macs / max(1.0, float(full_macs)))
        # 2. Naive two-pass PyTorch MAC savings (screen stage-k + full recompute on survivors)
        twopass_savings = 1.0 - (avg_screen_macs + (1.0 - prune_rate) * full_macs) / max(1.0, float(full_macs))

        entry = {
            "z_alpha": float(z_val),
            "match": mres.to_dict(include_games=False),
            "mpc_stats": mpc_player.stats.to_dict(),
            "stage_eval_counts": {str(k): int(v) for k, v in mpc_player.stage_eval_counts.items()},
            "avg_screen_macs": round(avg_screen_macs, 1),
            "leaves_pruned_pct": round(prune_rate * 100.0, 2),
            "mac_savings_fused_pct": round(fused_savings * 100.0, 2),
            "mac_savings_twopass_pct": round(twopass_savings * 100.0, 2),
            "elo_diff_vs_unpruned": round(float(mres.elo_diff_a), 2),
            "elo_ci95_low": round(float(mres.elo_ci95_low), 2),
            "elo_ci95_high": round(float(mres.elo_ci95_high), 2),
            "gate_o2b_pass": bool(fused_savings >= 0.35 and mres.elo_diff_a >= -5.0),
        }
        curve[z_key] = entry
        save_json_atomic(report_path, report)

        print(
            f"  z={z_val:3.1f} | pruned={entry['leaves_pruned_pct']:5.1f}% | "
            f"MAC_save(fused/2pass)={entry['mac_savings_fused_pct']:5.1f}% / {entry['mac_savings_twopass_pct']:+5.1f}% | "
            f"W-D-L={mres.wins_a}-{mres.draws}-{mres.losses_a} | "
            f"Elo={mres.elo_diff_a:+6.1f} [{mres.elo_ci95_low:+.1f}, {mres.elo_ci95_high:+.1f}]"
        )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run NMI Study A (3-seed leaderboard), Study B (10-op ablations), and Study C (Keldysh-MPC curve)."
    )
    parser.add_argument("--data", type=Path, required=True, help="Path to .npz Othello dataset.")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/nmi_campaign_v5"), help="Output directory.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 2026], help="Seeds for Study A.")
    parser.add_argument("--split-seed", type=int, default=42, help="Fixed game-ID train/val split seed.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Game-level validation fraction.")
    parser.add_argument("--epochs", type=int, default=20, help="Epochs for Study A full leaderboard.")
    parser.add_argument("--ablation-epochs", type=int, default=12, help="Epochs for Study B ablations.")
    parser.add_argument("--ablation-anchor", choices=("sota", "default"), default="sota", help="Study B anchor config.")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=2e-3, help="Peak AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--stage-aux-weight", type=float, default=0.25, help="Stage auxiliary weight for HopfV5.")
    parser.add_argument("--v3-stage-aux-weight", type=float, default=0.60, help="Stage auxiliary weight for HopfV3.")

    parser.add_argument("--mpc-openings", type=int, default=20, help="Paired XOT openings per z_alpha in Study C.")
    parser.add_argument("--mpc-z-alphas", type=float, nargs="+", default=[1.0, 1.5, 2.0, 2.5], help="z_alpha grid for Study C.")
    parser.add_argument("--mpc-exact-empties", type=int, default=8, help="Exact endgame empties for Study C 2-ply matches.")
    parser.add_argument("--mpc-ckpt", type=Path, default=None, help="Optional explicit HopfV5-Default checkpoint for Study C.")

    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, cpu.")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="Enable CUDA BF16/FP16 AMP.")
    parser.add_argument("--augment-d4", action=argparse.BooleanOptionalAction, default=True, help="Enable D4 augmentation.")
    parser.add_argument("--skip-seeds", action="store_true", help="Skip Study A (3-seed leaderboard).")
    parser.add_argument("--skip-ablations", action="store_true", help="Skip Study B (10-operator ablations).")
    parser.add_argument("--skip-mpc", action="store_true", help="Skip Study C (Keldysh-MPC Pareto curve).")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "nmi_v5_study_report.json"

    device = _resolve_device(args.device)
    print(
        f"NMI Campaign Orchestrator | device={device} | amp={args.amp} | "
        f"cpp_core={bb.has_cpp_core()} | out_dir={args.out_dir}"
    )

    # Load existing report for seamless crash-proof resume
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as fh:
            report: dict[str, Any] = json.load(fh)
        print(f"[RESUME] Loaded existing report from {report_path}")
    else:
        report = {}

    dataset = load_npz_dataset(args.data)
    train_ds, val_ds = split_dataset_by_game(dataset, val_frac=args.val_ratio, seed=args.split_seed)
    overlap = set(train_ds.game_id.tolist()).intersection(set(val_ds.game_id.tolist()))
    if overlap:
        raise RuntimeError(f"DATA LEAKAGE: {len(overlap)} overlapping game IDs!")

    report["metadata"] = {
        "data_path": str(args.data),
        "num_total": len(dataset),
        "num_train": len(train_ds),
        "num_val": len(val_ds),
        "split_seed": int(args.split_seed),
        "game_split_disjoint": True,
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
    }
    save_json_atomic(report_path, report)

    if not args.skip_seeds:
        run_study_a_seeds(report, report_path, train_ds, val_ds, args, device)
    if not args.skip_ablations:
        run_study_b_ablations(report, report_path, train_ds, val_ds, args, device)
    if not args.skip_mpc:
        run_study_c_keldysh_mpc(report, report_path, val_ds, args, device)

    save_json_atomic(report_path, report)
    print(f"\nAll selected NMI studies complete -> {report_path}")
    return report


if __name__ == "__main__":
    main()
