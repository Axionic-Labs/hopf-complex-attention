#!/usr/bin/env python
"""Stage-3 Stabilized Phase-2B Self-Play Flywheel: Push HopfV5-Heavy Past Edax-L15 (> 60%).

Specifically engineered to eliminate Gen-3 anchor drift observed in unanchored self-play:
  1. Low cosine-decayed fine-tune LR (`1.2e-4 -> 1.2e-5`) with per-step Exponential Moving
     Average (`ema_decay=0.995`) over FP32 master weights under BF16 AMP.
  2. High supervised anchor mixing (`anchor_mix_ratio=0.55`) from Egaroucid L17/L11 train/val
     slices (`.npz` or direct Egaroucid `.zip` streams) + explicit held-out `anchor_drift` tracking.
  3. Gentle F_BV policy KL trust-region regularization (`kl_ref_weight=0.05`) toward the active
     champion so policy priors cannot collapse under off-policy soliton oversampling.
  4. Deep C++20 `FastCppPUCTPlayer` self-play (`sims=512`, `exact_root_empties=22`,
     `exact_leaf_empties=16`, `games_per_gen=350`, `generations=3`), paired XOT promotion gate,
     and automatic unseen-opening **Edax-L10 / L12 / L15** evaluation after Gen 0 and every
     promoted generation (with automatic `CppPVS` fallback if Edax is absent).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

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
    OthelloBatchCollator,
    OthelloPositionDataset,
    load_npz_dataset,
    save_npz_dataset,
    split_dataset_by_game,
)
from othello_hopf.data.egaroucid_fast import (  # noqa: E402
    concat_datasets,
    load_egaroucid_l17_from_zip,
    load_egaroucid_transcripts_from_zip,
)
from othello_hopf.game import has_cpp_core  # noqa: E402
from othello_hopf.game.xot import (  # noqa: E402
    XOTOpening,
    generate_balanced_xot_openings,
)
from othello_hopf.losses.free_energy import (  # noqa: E402
    FreeEnergyConfig,
    KeldyshFreeEnergyLoss,
    disc_diff_to_wdl_target,
)
from othello_hopf.rl import (  # noqa: E402
    SelfPlayConfig,
    generate_self_play_dataset,
    run_paired_xot_gate,
)
from othello_hopf.search.edax_bridge import (  # noqa: E402
    CppPVSPlayer,
    EdaxPlayer,
    find_edax_binary,
    play_paired_xot_match,
)
from othello_hopf.search.fast_hybrid_search import (  # noqa: E402
    FastCppPUCTPlayer,
    FastHybridConfig,
    has_cpp_tree,
    load_model_checkpoint,
)
from othello_hopf.search.mcts import BatchedPUCTPlayer, MCTSConfig  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Stabilized EMA + Anchor-Mixed + KL Trust-Region Fine-Tuning
# ---------------------------------------------------------------------------

def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


def _masked_policy_kl(
    online_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    legal_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute F_BV legal-move policy trust-region penalty `D_KL(pi_ref || pi_online)`."""
    on_m = online_logits.float().masked_fill(~legal_mask, -1e4)
    rf_m = ref_logits.float().masked_fill(~legal_mask, -1e4)
    log_p_on = F.log_softmax(on_m, dim=-1)
    p_rf = F.softmax(rf_m, dim=-1)
    log_p_rf = F.log_softmax(rf_m, dim=-1)
    kl = (p_rf * (log_p_rf - log_p_on)).sum(dim=-1)
    return kl.mean()


def _param_l2_distance(model_a: nn.Module, model_b: nn.Module) -> float:
    sq_sum = 0.0
    with torch.no_grad():
        for pa, pb in zip(model_a.parameters(), model_b.parameters()):
            diff = pa.detach().float() - pb.detach().float()
            sq_sum += float(diff.pow(2).sum().item())
    return math.sqrt(max(0.0, sq_sum))


def stabilized_ema_finetune(
    model: nn.Module,
    model_type: str,
    model_cfg_dict: dict[str, Any],
    selfplay_dataset: OthelloPositionDataset,
    device: torch.device,
    anchor_dataset: Optional[OthelloPositionDataset] = None,
    epochs: int = 4,
    batch_size: int = 128,
    lr: float = 1.2e-4,
    min_lr_ratio: float = 0.10,
    weight_decay: float = 1e-4,
    ema_decay: float = 0.995,
    anchor_mix_ratio: float = 0.55,
    soliton_hard_threshold: float = 4.0,
    soliton_oversample: float = 2.0,
    stage_aux_weight: float = 0.25,
    kl_ref_weight: float = 0.05,
    val_frac: float = 0.15,
    grad_clip: float = 1.0,
    use_amp: bool = True,
    seed: int = 42,
    save_ckpt_path: Optional[str | Path] = None,
    verbose: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Stabilized Phase-2B fine-tuning with per-step EMA (0.995), 55% anchor mix & KL trust region.

    Eliminates Gen-3 anchor drift by combining:
    - Low cosine-decayed AdamW LR (`1.2e-4 -> 1.2e-5`) on FP32 master weights,
    - Per-step EMA tracking (`ema_p = ema_decay * ema_p + (1 - ema_decay) * online_p`),
    - Exact `anchor_mix_ratio` (default 55%) Egaroucid supervised anchor + `2x` hard-soliton
      priority on the self-play slice,
    - Legal-masked policy KL trust-region regularization toward the frozen champion `ref_model`.

    Returns `(best_ema_model, metrics_and_drift_info)`.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    online = copy.deepcopy(model).float().to(device)
    ema_model = copy.deepcopy(model).float().to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    ref_model = copy.deepcopy(model).float().to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    sp_train, sp_val = split_dataset_by_game(selfplay_dataset, val_frac=val_frac, seed=seed)
    if len(sp_train) == 0:
        raise ValueError("Empty self-play train split in stabilized_ema_finetune.")

    eff_anchor_ratio = float(max(0.0, min(0.85, anchor_mix_ratio)))
    anc_train: Optional[OthelloPositionDataset] = None
    anc_val: Optional[OthelloPositionDataset] = None
    if anchor_dataset is not None and len(anchor_dataset) > 0 and eff_anchor_ratio > 0.0:
        anc_train, anc_val = split_dataset_by_game(anchor_dataset, val_frac=val_frac, seed=seed + 500)
        if len(anc_train) == 0:
            anc_train = anchor_dataset
            anc_val = None

    train_col = OthelloBatchCollator(augment_d4=True, seed=seed)
    val_col = OthelloBatchCollator(augment_d4=False, seed=seed + 1000)

    gen = torch.Generator()
    gen.manual_seed(seed)

    if anc_train is not None and len(anc_train) > 0:
        combined_train = concat_datasets([sp_train, anc_train])
        sp_hard = sp_train.hardness > float(soliton_hard_threshold)
        sp_raw = np.where(sp_hard, max(1.0, float(soliton_oversample)), 1.0).astype(np.float64)
        sp_w = sp_raw * ((1.0 - eff_anchor_ratio) / float(sp_raw.sum()))
        anc_w = np.full((len(anc_train),), eff_anchor_ratio / float(len(anc_train)), dtype=np.float64)
        weights = np.concatenate([sp_w, anc_w])
        num_samples = max(len(sp_train), int(round(len(sp_train) / max(0.15, 1.0 - eff_anchor_ratio))))
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(weights),
            num_samples=num_samples,
            replacement=True,
            generator=gen,
        )
        train_loader = DataLoader(
            combined_train,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=train_col,
            pin_memory=(device.type == "cuda"),
        )
        samples_per_epoch = num_samples
    elif soliton_oversample > 1.0:
        sp_hard = sp_train.hardness > float(soliton_hard_threshold)
        weights = np.where(sp_hard, float(soliton_oversample), 1.0).astype(np.float64)
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(weights),
            num_samples=len(sp_train),
            replacement=True,
            generator=gen,
        )
        train_loader = DataLoader(
            sp_train,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=train_col,
            pin_memory=(device.type == "cuda"),
        )
        samples_per_epoch = len(sp_train)
    else:
        train_loader = DataLoader(
            sp_train,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=train_col,
            generator=gen,
            pin_memory=(device.type == "cuda"),
        )
        samples_per_epoch = len(sp_train)

    sp_val_loader = (
        DataLoader(sp_val, batch_size=batch_size, shuffle=False, collate_fn=val_col, pin_memory=(device.type == "cuda"))
        if len(sp_val) > 0
        else None
    )
    anc_val_loader = (
        DataLoader(anc_val, batch_size=batch_size, shuffle=False, collate_fn=val_col, pin_memory=(device.type == "cuda"))
        if anc_val is not None and len(anc_val) > 0
        else None
    )

    amp_enabled = bool(use_amp) and (device.type == "cuda")
    amp_dtype = (
        torch.bfloat16
        if (amp_enabled and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    scaler = torch.amp.GradScaler(
        device="cuda", enabled=(amp_enabled and amp_dtype == torch.float16)
    )
    non_blocking = device.type == "cuda"

    def _eval_model(m_eval: nn.Module, loader: DataLoader) -> dict[str, float]:
        m_eval.eval()
        abs_sum = 0.0
        lam_sum = 0.0
        wdl_ok = 0
        n_tot = 0
        with torch.inference_mode():
            for batch in loader:
                x_sp = batch["spatial"].to(device, non_blocking=non_blocking)
                x_gl = batch["global"].to(device, non_blocking=non_blocking)
                y_disc = batch["disc_target"].to(device, non_blocking=non_blocking)
                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
                ):
                    out = m_eval(x_sp, x_gl)
                bs = int(y_disc.shape[0])
                abs_sum += float((out.disc_diff.float() - y_disc.float()).abs().sum().item())
                lam_sum += float((out.laminar_disc_diff.float() - y_disc.float()).abs().sum().item())
                wdl_ok += int((out.wdl_logits.argmax(dim=-1) == disc_diff_to_wdl_target(y_disc)).sum().item())
                n_tot += bs
        denom = max(1, n_tot)
        return {
            "mae": abs_sum / denom,
            "mae_laminar": lam_sum / denom,
            "wdl_acc": wdl_ok / denom,
        }

    init_sp_val = _eval_model(ema_model, sp_val_loader) if sp_val_loader is not None else None
    init_anc_val = _eval_model(ema_model, anc_val_loader) if anc_val_loader is not None else None
    init_anc_mae = float(init_anc_val["mae"]) if init_anc_val is not None else 0.0

    loss_fn = KeldyshFreeEnergyLoss(FreeEnergyConfig(stage_aux_weight=float(stage_aux_weight)))
    optimizer = torch.optim.AdamW(online.parameters(), lr=lr, weight_decay=weight_decay)
    total_opt_steps = max(1, epochs * max(1, len(train_loader)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_opt_steps, eta_min=lr * min_lr_ratio
    )

    best_score = float("inf")
    best_ema_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
    best_metrics: dict[str, float] = {}
    history: list[dict[str, float]] = []
    decay = float(max(0.0, min(0.99999, ema_decay)))
    opt_steps_done = 0

    for ep in range(1, epochs + 1):
        online.train()
        tr_loss = 0.0
        tr_kl = 0.0
        tr_mae = 0.0
        tr_n = 0

        for batch in train_loader:
            x_sp = batch["spatial"].to(device, non_blocking=non_blocking)
            x_gl = batch["global"].to(device, non_blocking=non_blocking)
            y_disc = batch["disc_target"].to(device, non_blocking=non_blocking)
            y_pol = batch["policy_target"].to(device, non_blocking=non_blocking)
            lmask = batch["legal_mask"].to(device, non_blocking=non_blocking)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = online(x_sp, x_gl)
                loss, m = loss_fn(out, y_disc, y_pol, lmask)
                if kl_ref_weight > 0.0:
                    with torch.no_grad():
                        ref_out = ref_model(x_sp, x_gl)
                    kl_val = _masked_policy_kl(out.policy_logits, ref_out.policy_logits, lmask)
                    loss = loss + float(kl_ref_weight) * kl_val
                else:
                    kl_val = torch.zeros((), device=device)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in stabilized_ema_finetune ep={ep}: {loss.item()}")

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if grad_clip > 0.0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(online.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(online.parameters(), grad_clip)
                optimizer.step()

            scheduler.step()
            opt_steps_done += 1

            # Per-step EMA parameter update (keeps EMA smoothly anchored!)
            with torch.no_grad():
                for p_ema, p_on in zip(ema_model.parameters(), online.parameters()):
                    p_ema.mul_(decay).add_(p_on.detach(), alpha=1.0 - decay)
                for b_ema, b_on in zip(ema_model.buffers(), online.buffers()):
                    b_ema.copy_(b_on)

            bs = int(y_disc.shape[0])
            tr_loss += float(loss.item()) * bs
            tr_kl += float(kl_val.item()) * bs
            tr_mae += float(m["mae_final"]) * bs
            tr_n += bs

        cur_lr = float(optimizer.param_groups[0]["lr"])
        ep_row: dict[str, float] = {
            "epoch": float(ep),
            "lr": cur_lr,
            "train_loss": tr_loss / max(1, tr_n),
            "train_kl": tr_kl / max(1, tr_n),
            "train_mae": tr_mae / max(1, tr_n),
        }

        # Always evaluate the EMA weights on held-out self-play & anchor slices
        if sp_val_loader is not None:
            sp_m = _eval_model(ema_model, sp_val_loader)
            ep_row["sp_val_mae"] = sp_m["mae"]
            ep_row["sp_val_wdl_acc"] = sp_m["wdl_acc"]
            score_key = sp_m["mae"]
        else:
            score_key = ep_row["train_mae"]

        if anc_val_loader is not None:
            anc_m = _eval_model(ema_model, anc_val_loader)
            ep_row["anchor_val_mae"] = anc_m["mae"]
            ep_row["anchor_val_wdl_acc"] = anc_m["wdl_acc"]
            ep_row["anchor_drift"] = anc_m["mae"] - init_anc_mae
            if sp_val_loader is not None:
                score_key = (1.0 - eff_anchor_ratio) * ep_row["sp_val_mae"] + eff_anchor_ratio * anc_m["mae"]

        history.append(ep_row)
        if score_key < best_score:
            best_score = score_key
            best_metrics = dict(ep_row)
            best_ema_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

        if verbose:
            parts = [f"lr={cur_lr:.2e}", f"tr_mae={ep_row['train_mae']:.3f}", f"kl={ep_row['train_kl']:.4f}"]
            if "sp_val_mae" in ep_row:
                parts.append(f"sp_val={ep_row['sp_val_mae']:.3f} ({ep_row['sp_val_wdl_acc']*100:.1f}%)")
            if "anchor_val_mae" in ep_row:
                parts.append(
                    f"anc_val={ep_row['anchor_val_mae']:.3f} (drift={ep_row['anchor_drift']:+.3f}d)"
                )
            print(f"[stage3-ema:{model_type}] ep {ep:02d}/{epochs:02d} | " + " | ".join(parts))

    online_delta = _param_l2_distance(online, ref_model)
    ema_model.load_state_dict({k: v.to(device) for k, v in best_ema_state.items()})
    ema_model.eval()
    ema_delta = _param_l2_distance(ema_model, ref_model)

    prof = profile_model(ema_model).to_dict()
    if save_ckpt_path is not None:
        out_p = Path(save_ckpt_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_type": model_type,
                "config": dict(model_cfg_dict),
                "state_dict": best_ema_state,
                "metrics": best_metrics,
                "profile": prof,
            },
            out_p,
        )

    return ema_model, {
        "best_metrics": best_metrics,
        "history": history,
        "init_sp_val_mae": round(float(init_sp_val["mae"]), 4) if init_sp_val is not None else None,
        "init_anchor_val_mae": round(init_anc_mae, 4) if init_anc_val is not None else None,
        "best_anchor_drift": round(float(best_metrics.get("anchor_drift", 0.0)), 4),
        "online_l2_delta": round(online_delta, 5),
        "ema_l2_delta": round(ema_delta, 5),
        "ema_decay": decay,
        "anchor_mix_ratio": eff_anchor_ratio,
        "kl_ref_weight": float(kl_ref_weight),
        "opt_steps": opt_steps_done,
        "sp_train_positions": len(sp_train),
        "anchor_train_positions": len(anc_train) if anc_train is not None else 0,
        "samples_per_epoch": samples_per_epoch,
        "profile": prof,
    }


# ---------------------------------------------------------------------------
# 2. Edax-L10 / L12 / L15 Progression Evaluator (with CppPVS Fallback)
# ---------------------------------------------------------------------------

def evaluate_edax_levels(
    model: nn.Module,
    model_label: str,
    edax_levels: Sequence[int],
    openings: Sequence[XOTOpening],
    device: torch.device,
    sims: int,
    batch_leaves: int,
    exact_root_empties: int,
    exact_leaf_empties: int,
    use_cpp_tree: bool,
    use_cuda_graph: bool,
    use_amp: bool,
    edax_bin: Optional[str | Path],
    edax_threads: int = 2,
    edax_book: bool = False,
    seed: int = 8000,
    verbose: bool = False,
    exact_threads: int = 0,
) -> dict[str, Any]:
    """Evaluate `model` against Edax L10/L12/L15 (or CppPVS fallback when Edax absent)."""
    t0 = time.perf_counter()
    resolved_edax = find_edax_binary(edax_bin)
    engine_label = "Edax" if resolved_edax is not None else "CppPVS-Fallback"

    if use_cpp_tree and has_cpp_tree():
        eff_root = max(0, int(exact_root_empties))
        eff_leaf = min(max(0, int(exact_leaf_empties)), eff_root) if eff_root > 0 else 0
        player: FastCppPUCTPlayer | BatchedPUCTPlayer = FastCppPUCTPlayer(
            model=model,
            config=FastHybridConfig(
                num_simulations=sims,
                batch_leaves=batch_leaves,
                exact_root_empties=eff_root,
                exact_leaf_empties=eff_leaf,
                exact_threads=int(exact_threads),
                use_amp=use_amp,
                use_cuda_graph=use_cuda_graph,
            ),
            name=model_label,
            device=device,
            seed=seed,
        )
    else:
        player = BatchedPUCTPlayer(
            model=model,
            config=MCTSConfig(
                num_simulations=sims,
                batch_leaves=batch_leaves,
                exact_endgame_empties=exact_root_empties,
                use_amp=use_amp,
            ),
            name=model_label,
            device=device,
            seed=seed,
        )

    matches: dict[str, Any] = {}
    try:
        for lvl in edax_levels:
            lkey = f"L{lvl}"
            player.reset_stats()
            if resolved_edax is not None:
                opp: EdaxPlayer | CppPVSPlayer = EdaxPlayer(
                    level=lvl,
                    edax_bin=resolved_edax,
                    threads=edax_threads,
                    use_book=edax_book,
                    name=f"Edax-L{lvl}",
                )
            else:
                pvs_d = max(1, min(int(lvl), 6))
                opp = CppPVSPlayer(depth=pvs_d, exact_empties=min(12, pvs_d * 2), name=f"CppPVS-d{pvs_d}")
            try:
                res = play_paired_xot_match(player, opp, openings=openings, seed=seed, verbose=verbose)
            finally:
                if isinstance(opp, EdaxPlayer):
                    opp.close()

            print("    [EDAX-EVAL] " + res.summary_str())
            matches[lkey] = {
                **res.to_dict(include_games=False),
                "engine": engine_label,
                "level": int(lvl),
                "player_stats": player.stats.to_dict(),
            }
    finally:
        if isinstance(player, FastCppPUCTPlayer):
            player.close()

    return {
        "engine": engine_label,
        "matches": matches,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _load_stage3_anchor_dataset(args: argparse.Namespace) -> Optional[OthelloPositionDataset]:
    """Load supervised anchor slice from `.npz` and/or Egaroucid L17/L11 `.zip` archives."""
    parts: list[OthelloPositionDataset] = []
    if args.anchor_data is not None:
        parts.append(load_npz_dataset(args.anchor_data))
    if args.egaroucid_l17_zip is not None:
        parts.append(
            load_egaroucid_l17_from_zip(
                args.egaroucid_l17_zip,
                num_positions=args.anchor_l17_count,
                seed=args.seed + 71,
                verbose=not args.quiet,
            )
        )
    if args.egaroucid_l11_zip is not None:
        parts.append(
            load_egaroucid_transcripts_from_zip(
                args.egaroucid_l11_zip,
                num_games=args.anchor_l11_games,
                max_positions=args.anchor_l11_max_pos,
                seed=args.seed + 72,
                verbose=not args.quiet,
            )
        )
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else concat_datasets(parts)


def _print_stage3_progression(summary: dict[str, Any], levels: Sequence[int], target_l15: float) -> None:
    cols = [f"L{lvl}" for lvl in levels]
    col_hdr = " | ".join(f"{c:>20}" for c in cols)
    header = f"{'Gen':<6} | {'Gate':<16} | {'AncDrift':>8} | {'Status':<8} | {col_hdr}"
    sep = "-" * len(header)
    print("\n" + "=" * len(header))
    print(f"Stage-3 Stabilized Self-Play Progression (Target: Edax-L15 > {target_l15 * 100:.0f}%)")
    print(sep)
    print(header)
    print(sep)
    for row in summary["generations"]:
        g_lbl = f"Gen {row['generation']}"
        if row["generation"] == 0:
            gate_s, drift_s, stat_s = "init Stage-2", "+0.000d", "INIT"
        else:
            gt = row["gate"]
            gate_s = f"{gt['score_rate_a']*100:4.1f}% ({gt['elo_diff_a']:+5.0f})"
            drift = row["finetune"].get("best_anchor_drift", 0.0)
            drift_s = f"{drift:+.3f}d"
            stat_s = "PROMOTED" if gt["promoted"] else "HELD"
        em = row["edax_eval"]["matches"]
        cells = []
        for c in cols:
            if c in em:
                m = em[c]
                cells.append(f"{m['score_rate_a']*100:4.1f}% ({m['elo_diff_a']:+6.1f})")
            else:
                cells.append("n/a")
        print(
            f"{g_lbl:<6} | {gate_s:<16} | {drift_s:>8} | {stat_s:<8} | "
            + " | ".join(f"{x:>20}" for x in cells)
        )
    print("=" * len(header) + "\n")


# ---------------------------------------------------------------------------
# 3. CLI & Main Flywheel Loop
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage-3 Stabilized Self-Play Flywheel: Push HopfV5-Heavy Past Edax-L15 (>60%)."
    )
    parser.add_argument(
        "--init-ckpt",
        type=str,
        default="runs/stage2_egaroucid_scale/checkpoints/hopf_v5_heavy_ema_best.pt",
        help="Stage-2 initial EMA checkpoint.",
    )
    parser.add_argument(
        "--anchor-data",
        type=str,
        default=None,
        help="Supervised anchor .npz dataset (Egaroucid L17/L11 slice or dev anchor).",
    )
    parser.add_argument("--egaroucid-l17-zip", type=str, default=None, help="Optional Egaroucid_Train_Data.zip for anchor.")
    parser.add_argument("--egaroucid-l11-zip", type=str, default=None, help="Optional Egaroucid_Transcript.zip for anchor.")
    parser.add_argument("--anchor-l17-count", type=int, default=40000, help="L17 anchor positions to stream (default: 40000).")
    parser.add_argument("--anchor-l11-games", type=int, default=1200, help="L11 anchor games to stream (default: 1200).")
    parser.add_argument("--anchor-l11-max-pos", type=int, default=40000, help="Max L11 anchor positions (default: 40000).")

    parser.add_argument("--generations", type=int, default=3, help="Self-play RL generations (default: 3).")
    parser.add_argument("--games-per-gen", type=int, default=350, help="Self-play XOT games/gen (default: 350).")
    parser.add_argument("--sims", type=int, default=512, help="PUCT-MCTS simulations/move in self-play (default: 512).")
    parser.add_argument("--batch-leaves", type=int, default=32, help="Virtual-loss leaf batch size (default: 32).")
    parser.add_argument("--exact-root-empties", type=int, default=22, help="Exact C++20 root solver empties (default: 22).")
    parser.add_argument("--exact-leaf-empties", type=int, default=16, help="Exact C++20 leaf solver empties (default: 16).")
    parser.add_argument("--exact-threads", type=int, default=0, help="YBWC exact solver threads for >=18e (0=auto up to 12).")

    # Stabilization hyperparameters (anti-Gen-3 anchor drift!)
    parser.add_argument("--finetune-epochs", type=int, default=4, help="Stabilized fine-tune epochs/gen (default: 4).")
    parser.add_argument("--finetune-lr", type=float, default=1.2e-4, help="Peak cosine fine-tune LR (default: 1.2e-4).")
    parser.add_argument("--finetune-batch-size", type=int, default=128, help="Fine-tune batch size (default: 128).")
    parser.add_argument("--ema-decay", type=float, default=0.995, help="Per-step EMA decay (default: 0.995).")
    parser.add_argument("--anchor-mix-ratio", type=float, default=0.55, help="Supervised anchor mix ratio (default: 0.55).")
    parser.add_argument("--kl-ref-weight", type=float, default=0.05, help="F_BV policy KL trust-region weight (default: 0.05).")
    parser.add_argument("--stage-aux-weight", type=float, default=0.25, help="Keldysh stage aux weight (default: 0.25).")
    parser.add_argument("--soliton-oversample", type=float, default=2.0, help="Hard-soliton oversampling factor (default: 2.0).")
    parser.add_argument("--soliton-threshold", type=float, default=4.0, help="Soliton hardness threshold in discs (default: 4.0).")
    parser.add_argument("--replay-window", type=int, default=2, help="Recent self-play generations kept in replay (default: 2).")
    parser.add_argument(
        "--max-anchor-drift",
        type=float,
        default=0.35,
        help="Soft warning / gate guard on held-out anchor MAE drift in discs (default: 0.35).",
    )

    # Gate & Edax L10/L12/L15 Evaluation
    parser.add_argument("--gate-openings", type=int, default=30, help="Paired XOT openings for gate (default: 30 = 60 games).")
    parser.add_argument("--gate-sims", type=int, default=512, help="Simulations/move for gate match (default: 512).")
    parser.add_argument("--promote-score-rate", type=float, default=0.52, help="Gate promotion score threshold (default: 0.52).")
    parser.add_argument(
        "--edax-levels",
        nargs="+",
        type=int,
        default=[10, 12, 15],
        help="Edax levels evaluated after Gen 0 and each promoted generation (default: 10 12 15).",
    )
    parser.add_argument("--edax-openings", type=int, default=30, help="Paired XOT openings per Edax level (default: 30 = 60 games).")
    parser.add_argument("--edax-sims", type=int, default=None, help="Simulations/move vs Edax (defaults to --sims).")
    parser.add_argument("--edax-bin", type=str, default=None, help="Optional explicit path to Edax binary.")
    parser.add_argument("--edax-threads", type=int, default=2, help="Edax search threads (default: 2).")
    parser.add_argument("--edax-book", action="store_true", help="Enable Edax opening book (default: off).")
    parser.add_argument("--target-l15-score", type=float, default=0.60, help="Target win/score rate vs Edax-L15 (default: 0.60).")

    parser.add_argument("--xot-file", type=str, default=None, help="Optional XOT opening book for self-play.")
    parser.add_argument("--no-cpp-tree", action="store_true", help="Force Python BatchedPUCTPlayer fallback.")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA BF16/FP16 AMP.")
    parser.add_argument("--out-dir", type=str, default="runs/stage3_push_l15", help="Output directory.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, or cpu.")
    parser.add_argument("--seed", type=int, default=42, help="Master random seed (default: 42).")
    parser.add_argument("--quiet", action="store_true", help="Reduce progress logging.")
    return parser.parse_args(argv)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_all = time.perf_counter()
    device = _resolve_device(args.device)
    use_amp = not args.no_amp
    use_cpp_tree = (not args.no_cpp_tree) and has_cpp_tree()
    use_cuda_graph = (not args.no_cuda_graph) and (device.type == "cuda")
    edax_sims = args.edax_sims if args.edax_sims is not None else args.sims

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "stage3_summary.json"

    champion_model, init_ckpt = load_model_checkpoint(args.init_ckpt, device=device)
    model_type = str(init_ckpt.get("model_type", "hopf_v5")).lower()
    cfg_dict = dict(init_ckpt.get("config", {}))
    champion_ckpt_path = out_dir / "champion_ema_best.pt"
    shutil.copyfile(args.init_ckpt, champion_ckpt_path)

    anchor_ds = _load_stage3_anchor_dataset(args)
    edax_openings = generate_balanced_xot_openings(
        num_openings=args.edax_openings, ply=8, seed=args.seed + 910_000, eval_depth=4, max_abs_eval=3.0
    )
    if len(edax_openings) < args.edax_openings:
        edax_openings.extend(
            generate_balanced_xot_openings(
                num_openings=args.edax_openings - len(edax_openings),
                ply=8,
                seed=args.seed + 920_000,
                eval_depth=0,
            )
        )

    print(
        f"[stage3-l15] init={args.init_ckpt} ({model_type}) | device={device} | "
        f"cpp_core={has_cpp_core()} | cpp_tree={use_cpp_tree} | gens={args.generations} | "
        f"games/gen={args.games_per_gen} | sims={args.sims} | "
        f"exact=({args.exact_root_empties}r/{args.exact_leaf_empties}l)"
    )
    print(
        f"[stage3-l15] stabilization: lr={args.finetune_lr:.2e} (cosine) | ema={args.ema_decay} | "
        f"anchor_mix={args.anchor_mix_ratio:.2f} "
        f"({len(anchor_ds):,} pos) | kl_ref={args.kl_ref_weight}"
        if anchor_ds is not None
        else f"[stage3-l15] stabilization: lr={args.finetune_lr:.2e} | ema={args.ema_decay} | "
        f"WARNING: no anchor dataset provided! | kl_ref={args.kl_ref_weight}"
    )

    summary: dict[str, Any] = {
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "model_type": model_type,
        "model_config": cfg_dict,
        "anchor_positions": len(anchor_ds) if anchor_ds is not None else 0,
        "champion_generation": 0,
        "champion_checkpoint": str(champion_ckpt_path),
        "target_l15_reached": False,
        "generations": [],
    }

    # --- Gen 0: Baseline Edax L10 / L12 / L15 evaluation ---
    print(f"\n[stage3-l15] === Gen 0: Baseline Edax {args.edax_levels} Evaluation ===")
    gen0_edax = evaluate_edax_levels(
        model=champion_model,
        model_label=f"{model_type}-Gen0",
        edax_levels=args.edax_levels,
        openings=edax_openings,
        device=device,
        sims=edax_sims,
        batch_leaves=args.batch_leaves,
        exact_root_empties=args.exact_root_empties,
        exact_leaf_empties=args.exact_leaf_empties,
        use_cpp_tree=use_cpp_tree,
        use_cuda_graph=use_cuda_graph,
        use_amp=use_amp,
        edax_bin=args.edax_bin,
        edax_threads=args.edax_threads,
        edax_book=args.edax_book,
        seed=args.seed + 8000,
        exact_threads=args.exact_threads,
    )
    last_edax = gen0_edax
    summary["generations"].append(
        {
            "generation": 0,
            "checkpoint": str(args.init_ckpt),
            "promoted": True,
            "edax_eval": gen0_edax,
            "elapsed_total_sec": round(time.perf_counter() - t_all, 2),
        }
    )
    _atomic_write_json(summary_path, summary)

    replay_window: list[OthelloPositionDataset] = []

    for gen in range(1, args.generations + 1):
        t_gen = time.perf_counter()
        print(f"\n[stage3-l15] ================= GENERATION {gen}/{args.generations} =================")

        # 1. Self-Play with FastCppPUCTPlayer (512 sims, 22r / 16l exact endgame!)
        sp_cfg = SelfPlayConfig(
            num_games=args.games_per_gen,
            num_simulations=args.sims,
            batch_leaves=args.batch_leaves,
            exact_endgame_empties=args.exact_root_empties,
            exact_leaf_empties=args.exact_leaf_empties,
            exact_threads=args.exact_threads,
            use_cpp_tree=use_cpp_tree,
            use_cuda_graph=use_cuda_graph,
            stage_aux_weight=args.stage_aux_weight,
            soliton_hard_threshold=args.soliton_threshold,
            xot_file=args.xot_file,
            seed=args.seed + 1000 * gen,
            use_amp=use_amp,
        )
        sp_res = generate_self_play_dataset(
            model=champion_model, config=sp_cfg, device=device, verbose=not args.quiet
        )
        sp_npz = save_npz_dataset(sp_res.dataset, out_dir / f"gen{gen}_selfplay.npz")
        sp_sum = sp_res.summary()
        print(
            f"  [Gen {gen} Self-Play] {sp_sum['num_positions']:,} pos | "
            f"exact={sp_sum['exact_endgame_positions']:,} | "
            f"soliton_hard={sp_sum['soliton_hard_count']:,} ({sp_sum['soliton_hard_fraction']*100:.1f}%) | "
            f"sims/s={sp_sum['mcts_stats']['sims_per_sec']:.0f} ({sp_sum['elapsed_sec']:.1f}s)"
        )

        replay_window.append(sp_res.dataset)
        if len(replay_window) > max(1, int(args.replay_window)):
            replay_window = replay_window[-max(1, int(args.replay_window)) :]
        merged_replay = replay_window[0] if len(replay_window) == 1 else concat_datasets(replay_window)

        # 2. Stabilized EMA + 55% Anchor + KL Trust-Region Fine-Tuning
        cand_ckpt = out_dir / f"gen{gen}_ema_candidate.pt"
        cand_model, ft_info = stabilized_ema_finetune(
            model=champion_model,
            model_type=model_type,
            model_cfg_dict=cfg_dict,
            selfplay_dataset=merged_replay,
            device=device,
            anchor_dataset=anchor_ds,
            epochs=args.finetune_epochs,
            batch_size=args.finetune_batch_size,
            lr=args.finetune_lr,
            ema_decay=args.ema_decay,
            anchor_mix_ratio=args.anchor_mix_ratio,
            soliton_hard_threshold=args.soliton_threshold,
            soliton_oversample=args.soliton_oversample,
            stage_aux_weight=args.stage_aux_weight,
            kl_ref_weight=args.kl_ref_weight,
            use_amp=use_amp,
            seed=args.seed + 100 * gen,
            save_ckpt_path=cand_ckpt,
            verbose=not args.quiet,
        )
        anchor_drift = float(ft_info.get("best_anchor_drift", 0.0))
        if anchor_drift > args.max_anchor_drift:
            print(
                f"  [WARN] Gen {gen} anchor_drift={anchor_drift:+.3f}d exceeded "
                f"max_anchor_drift={args.max_anchor_drift:.3f}d!"
            )

        # 3. Paired XOT Promotion Gate
        print(f"  [Gen {gen} Gate] {2 * args.gate_openings} paired XOT games @ {args.gate_sims} sims...")
        gate_res, promoted = run_paired_xot_gate(
            candidate_model=cand_model,
            base_model=champion_model,
            device=device,
            num_openings=args.gate_openings,
            num_simulations=args.gate_sims,
            batch_leaves=args.batch_leaves,
            exact_endgame_empties=args.exact_root_empties,
            exact_leaf_empties=args.exact_leaf_empties,
            exact_threads=args.exact_threads,
            use_cpp_tree=use_cpp_tree,
            use_cuda_graph=use_cuda_graph,
            promote_threshold=args.promote_score_rate,
            seed=args.seed + 50_000 * gen,
            verbose=False,
        )
        print("    [GATE] " + gate_res.summary_str())
        print(f"    [VERDICT] {'PROMOTED' if promoted else 'HELD'} (threshold >= {args.promote_score_rate*100:.1f}%)")

        # 4. Automatic Edax-L10 / L12 / L15 evaluation after promoted generation
        if promoted:
            champion_model = cand_model
            shutil.copyfile(cand_ckpt, out_dir / f"gen{gen}_ema_promoted.pt")
            shutil.copyfile(cand_ckpt, champion_ckpt_path)
            summary["champion_generation"] = gen
            summary["champion_checkpoint"] = str(champion_ckpt_path)

            print(f"  [Gen {gen} Edax Eval] Testing promoted Gen-{gen} champion vs Edax {args.edax_levels}...")
            gen_edax = evaluate_edax_levels(
                model=champion_model,
                model_label=f"{model_type}-Gen{gen}",
                edax_levels=args.edax_levels,
                openings=edax_openings,
                device=device,
                sims=edax_sims,
                batch_leaves=args.batch_leaves,
                exact_root_empties=args.exact_root_empties,
                exact_leaf_empties=args.exact_leaf_empties,
                use_cpp_tree=use_cpp_tree,
                use_cuda_graph=use_cuda_graph,
                use_amp=use_amp,
                edax_bin=args.edax_bin,
                edax_threads=args.edax_threads,
                edax_book=args.edax_book,
                seed=args.seed + 8000,
            )
            last_edax = gen_edax
            if "L15" in gen_edax["matches"]:
                l15_score = float(gen_edax["matches"]["L15"]["score_rate_a"])
                if l15_score > args.target_l15_score:
                    summary["target_l15_reached"] = True
                    print(
                        f"  *** MILESTONE REACHED: Gen-{gen} scored {l15_score*100:.1f}% (> {args.target_l15_score*100:.0f}%) vs Edax-L15! ***"
                    )
        else:
            gen_edax = copy.deepcopy(last_edax)
            gen_edax["carried_from_generation"] = summary["champion_generation"]

        summary["generations"].append(
            {
                "generation": gen,
                "self_play_npz": str(sp_npz),
                "self_play": sp_sum,
                "replay_positions": len(merged_replay),
                "candidate_checkpoint": str(cand_ckpt),
                "finetune": ft_info,
                "gate": {
                    **gate_res.to_dict(include_games=False),
                    "promoted": bool(promoted),
                    "promote_threshold": float(args.promote_score_rate),
                },
                "edax_eval": gen_edax,
                "active_champion_generation": summary["champion_generation"],
                "generation_elapsed_sec": round(time.perf_counter() - t_gen, 2),
                "elapsed_total_sec": round(time.perf_counter() - t_all, 2),
            }
        )
        _atomic_write_json(summary_path, summary)
        _print_stage3_progression(summary, args.edax_levels, args.target_l15_score)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(
        f"[stage3-l15] Complete! Active champion: Gen {summary['champion_generation']} "
        f"({summary['champion_checkpoint']}) | target_l15_reached={summary['target_l15_reached']} | "
        f"Summary: {summary_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
