#!/usr/bin/env python3
"""Native 4-GPU PyTorch DDP & Single-Device Trainer for Tier-3 World #1 SOTA (`HopfV5-Fast/Heavy/XL/XXL`).

Works seamlessly under BOTH:
  - Multi-GPU NCCL DDP: `torchrun --standalone --nproc_per_node=4 scripts/train_tier3_ddp.py ...`
  - Single-GPU / CPU:   `python scripts/train_tier3_ddp.py ...`

Capabilities:
  1. Zero-Copy Memory-Mapped Shards (`MmapOthelloDataset` + `MmapOthelloCollator`) AND `.npz`
     support with distributed sharding (`DistributedSampler`) + optional supervised anchor mixing
     (`--anchor-data`, `--anchor-mix-ratio`) for Stage-3 RL updates.
  2. Triton-3.8.0 SRAM-aligned scaling ladder (`--tier {fast, heavy, xl, xxl}`) via
     `othello_hopf.models.hopf_v5_xl` (`build_hopf_v5_tier`, `init_hopf_v5_xl_weights`) with
     clean fallback configs when run standalone.
  3. Auto-enabled fused Triton training (`othello_hopf.kernels.triton_hopf_v5_train.enable_triton_training`
     when available on CUDA, graceful BF16 eager fallback otherwise), optional `--compile`, and BF16 AMP.
  4. Warmup-Cosine & Warmup-Stable-Decay (`--lr-schedule {cosine, wsd}`) with optional global-batch
     LR scaling, per-step FP32 EMA (`--ema-decay 0.9985`), and exact F_BV legal-masked KL trust-region
     anchoring (`--init-ckpt` + `--kl-ref-weight > 0`).
  5. Online Frontier Distillation Mode (`--teacher-ckpt`) using `DualTierDistillationLoss` to
     distill a frozen `HopfV5-XL` champion into a `96K`-param `HopfV5-Fast` frontier net.
  6. Atomic crash-proof Rank-0 checkpointing (`--resume`, `--max-minutes`, `--max-steps`) writing
     `ema_best.pt`, `last.pt`, and `train_metrics.json`.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler
from torch.utils.data.distributed import DistributedSampler

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _gxx = shutil.which("g++")
    if _gxx:
        try:
            os.add_dll_directory(str(Path(_gxx).parent))
        except OSError:
            pass

from othello_hopf.bench.profiler import profile_model  # noqa: E402
from othello_hopf.data import OthelloPositionDataset, load_npz_dataset  # noqa: E402
from othello_hopf.data.mmap_dataset import (  # noqa: E402
    MmapOthelloCollator,
    MmapOthelloDataset,
)
from othello_hopf.losses.free_energy import (  # noqa: E402
    FreeEnergyConfig,
    KeldyshFreeEnergyLoss,
    disc_diff_to_wdl_target,
)
from othello_hopf.models.hopf_v5 import HopfV5Config, HopfV5SpinorNet  # noqa: E402
from othello_hopf.search.fast_hybrid_search import load_model_checkpoint  # noqa: E402

# Optional Tier-3 peer modules (seamless integration when present, clean fallbacks otherwise)
try:
    from othello_hopf.models.hopf_v5_xl import (  # noqa: E402
        DualTierDistillationConfig,
        DualTierDistillationLoss,
        build_hopf_v5_tier,
        build_hopf_v5_xl_config,
        init_hopf_v5_xl_weights,
        mup_recommended_lr,
    )

    _HAS_XL_MODULE = True
except Exception:
    _HAS_XL_MODULE = False
    DualTierDistillationConfig = None  # type: ignore[assignment]
    DualTierDistillationLoss = None  # type: ignore[assignment]
    build_hopf_v5_tier = None  # type: ignore[assignment]
    build_hopf_v5_xl_config = None  # type: ignore[assignment]
    init_hopf_v5_xl_weights = None  # type: ignore[assignment]
    mup_recommended_lr = None  # type: ignore[assignment]

try:
    from othello_hopf.models.hopf_v5_xl import build_mup_param_groups  # noqa: E402
except Exception:
    build_mup_param_groups = None  # type: ignore[assignment]

try:
    from othello_hopf.kernels.triton_hopf_v5_train import enable_triton_training  # noqa: E402

    _HAS_TRITON_TRAIN = True
except Exception:
    _HAS_TRITON_TRAIN = False
    enable_triton_training = None  # type: ignore[assignment]

try:
    from othello_hopf.kernels.triton_hopf_v5 import optimize_hopf_v5_for_inference  # noqa: E402
except Exception:
    optimize_hopf_v5_for_inference = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Distributed Runtime Helpers
# ---------------------------------------------------------------------------


def _init_distributed(device_arg: str) -> tuple[bool, int, int, int, torch.device]:
    """Initialize DDP when launched via `torchrun`, else return single-process device."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if device_arg == "cpu":
        use_cuda = False
    elif device_arg == "cuda":
        use_cuda = torch.cuda.is_available()
    else:
        use_cuda = torch.cuda.is_available()

    is_ddp = world_size > 1
    if is_ddp:
        backend = "nccl" if use_cuda else "gloo"
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, init_method="env://")
    else:
        device = torch.device("cuda:0" if use_cuda else "cpu")

    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    return is_ddp, rank, local_rank, world_size, device


def _cleanup_distributed(is_ddp: bool) -> None:
    if is_ddp and dist.is_initialized():
        try:
            dist.barrier()
        except Exception:
            pass
        dist.destroy_process_group()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Model Tier Builder (hopf_v5_xl with Clean Standalone Fallback)
# ---------------------------------------------------------------------------

_FALLBACK_TIERS: dict[str, dict[str, Any]] = {
    "fast": dict(complex_dim=32, num_blocks=3, num_heads=4, stem_ray_channels=4, phase_head_hidden=48),
    "heavy": dict(complex_dim=64, num_blocks=6, num_heads=8, stem_ray_channels=8, phase_head_hidden=64),
    "xl": dict(complex_dim=96, num_blocks=10, num_heads=12, stem_ray_channels=12, phase_head_hidden=96),
    "xxl": dict(complex_dim=128, num_blocks=12, num_heads=16, stem_ray_channels=16, phase_head_hidden=128),
}


def build_tier3_model(
    tier: str,
    *,
    use_keldysh_ladder: Optional[bool] = None,
    use_z2_soliton: bool = False,
) -> tuple[HopfV5Config, HopfV5SpinorNet]:
    key = tier.strip().lower()
    if key not in _FALLBACK_TIERS:
        raise ValueError(f"Unsupported tier {tier!r}. Choose from {tuple(_FALLBACK_TIERS.keys())}.")

    # Default: enable Keldysh ladder on `fast` (frontier MPC net); disable on `heavy/xl/xxl` unless requested
    keldysh = (key == "fast") if use_keldysh_ladder is None else bool(use_keldysh_ladder)

    if _HAS_XL_MODULE and build_hopf_v5_xl_config is not None and build_hopf_v5_tier is not None:
        cfg = build_hopf_v5_xl_config(
            key,
            use_keldysh_ladder=keldysh,
            use_z2_soliton=bool(use_z2_soliton),
        )
        model = build_hopf_v5_tier(
            key,
            apply_xl_init=True,
            use_keldysh_ladder=keldysh,
            use_z2_soliton=bool(use_z2_soliton),
        )
        return cfg, model

    spec = _FALLBACK_TIERS[key]
    cfg = HopfV5Config(
        in_channels=15,
        global_dim=6,
        complex_dim=int(spec["complex_dim"]),
        num_blocks=int(spec["num_blocks"]),
        num_heads=int(spec["num_heads"]),
        ffn_mult=2.0,
        stem_ray_channels=int(spec["stem_ray_channels"]),
        use_perimeter_stem=True,
        use_plaquette_stem=False,
        attn_mode="hermitian_ctc",
        use_stuart_landau=False,
        use_meta_plasticity=False,
        use_z2_soliton=bool(use_z2_soliton),
        use_keldysh_ladder=keldysh,
        use_stability_bc=True,
        use_betti_parity=True,
        num_phase_leaves=15,
        phase_head_hidden=int(spec["phase_head_hidden"]),
    )
    model = HopfV5SpinorNet(cfg)
    return cfg, model


# ---------------------------------------------------------------------------
# Dataset Loader (Mmap Shards + NPZ + Anchor Mixing)
# ---------------------------------------------------------------------------


def open_othello_dataset(paths: Sequence[str | Path]) -> Dataset:
    """Open one or more `.bin`/mmap directories/manifests OR `.npz` datasets seamlessly."""
    expanded: list[Path] = []
    for raw in paths:
        for tok in str(raw).split(","):
            tok = tok.strip()
            if tok:
                expanded.append(Path(tok))
    if not expanded:
        raise ValueError("No dataset paths provided.")

    if all(p.suffix.lower() != ".npz" for p in expanded):
        return MmapOthelloDataset(expanded)

    parts: list[Dataset] = []
    for p in expanded:
        if p.suffix.lower() == ".npz":
            parts.append(load_npz_dataset(p))
        else:
            parts.append(MmapOthelloDataset(p))
    return parts[0] if len(parts) == 1 else ConcatDataset(parts)


def _choose_coprime_stride(n: int, target: int = 2654435761) -> int:
    """Return a large golden-ratio-like stride coprime to `n` for uniform phase-spanning traversal."""
    if n <= 1:
        return 1
    s = (int(target) % n) or 1
    while math.gcd(s, n) != 1:
        s = (s + 1) % n
        if s == 0:
            s = 1
    return s


def _fetch_dataset_batch(ds: Dataset, indices: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorized fetch from `MmapOthelloDataset` (via `__getitems__`) or generic `Dataset`."""
    idx_list = indices.tolist()
    if hasattr(ds, "__getitems__"):
        out = ds.__getitems__(idx_list)  # type: ignore[attr-defined]
        if isinstance(out, dict) and "P" in out:
            return out
    n = len(idx_list)
    Ps = np.empty(n, dtype=np.uint64)
    Os = np.empty(n, dtype=np.uint64)
    Ds = np.empty(n, dtype=np.float32)
    Ms = np.empty(n, dtype=np.int16)
    Hs = np.empty(n, dtype=np.float32)
    Gs = np.empty(n, dtype=np.int32)
    for i, k in enumerate(idx_list):
        rec = ds[k]
        Ps[i] = np.uint64(int(rec[0]))
        Os[i] = np.uint64(int(rec[1]))
        Ds[i] = float(rec[2])
        Ms[i] = int(rec[3])
        Hs[i] = float(rec[4])
        Gs[i] = int(rec[5])
    return {"P": Ps, "O": Os, "disc_target": Ds, "best_move": Ms, "hardness": Hs, "game_id": Gs}


class MixedAnchorDataset(Dataset):
    """Virtual epoch dataset mixing RL self-play with uniform full-phase L17 + L11 anchors.

    Fixes two subtle Stage-3 RL failure modes:
      1. Uses exact coprime golden-ratio stride indexing across the ENTIRE anchor corpus so
         every RL generation anchors uniformly across all 4–56 empties (never opening-only!).
      2. Supports an explicit secondary L11 policy anchor (`anchor_l11`, with `anchor_l11_share`)
         so grandmaster policy priors never drift even when L17 vastly outnumbers L11.
      3. Implements vectorized PyTorch 2.x `__getitems__` delegating directly to
         `MmapOthelloDataset.__getitems__` (zero per-item Python overhead!).
    """

    def __init__(
        self,
        primary: Dataset,
        anchor: Dataset,
        anchor_mix_ratio: float = 0.45,
        anchor_l11: Optional[Dataset] = None,
        anchor_l11_share: float = 0.35,
        epoch_samples: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        self.primary = primary
        self.anchor = anchor
        self.anchor_l11 = anchor_l11 if (anchor_l11 is not None and len(anchor_l11) > 0) else None
        self.ratio = float(max(0.0, min(0.85, anchor_mix_ratio)))
        self.l11_share = float(max(0.0, min(1.0, anchor_l11_share))) if self.anchor_l11 is not None else 0.0

        n_prim = max(1, len(primary))
        if epoch_samples is None:
            self.n_total = max(n_prim, int(round(n_prim / max(0.15, 1.0 - self.ratio))))
        else:
            self.n_total = int(epoch_samples)

        self.n_anchor_total = int(round(self.n_total * self.ratio))
        self.n_anchor_l11_slots = int(round(self.n_anchor_total * self.l11_share))
        self.n_anchor_main_slots = self.n_anchor_total - self.n_anchor_l11_slots
        self.n_primary_slots = max(1, self.n_total - self.n_anchor_total)

        self.seed = int(seed)
        self._epoch = 0
        self._stride_main = _choose_coprime_stride(len(self.anchor), 2654435761)
        self._stride_l11 = (
            _choose_coprime_stride(len(self.anchor_l11), 2246822519)
            if self.anchor_l11 is not None
            else 1
        )

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self.n_primary_slots + self.n_anchor_main_slots + self.n_anchor_l11_slots

    def _map_main_anchor_indices(self, rel: np.ndarray) -> np.ndarray:
        n_a = len(self.anchor)
        base = (self._epoch * max(1, self.n_anchor_main_slots) + self.seed * 1000003) % n_a
        return ((rel.astype(np.int64) * self._stride_main + base) % n_a).astype(np.int64)

    def _map_l11_anchor_indices(self, rel: np.ndarray) -> np.ndarray:
        assert self.anchor_l11 is not None
        n_b = len(self.anchor_l11)
        base = (self._epoch * max(1, self.n_anchor_l11_slots) + (self.seed + 17) * 1000033) % n_b
        return ((rel.astype(np.int64) * self._stride_l11 + base) % n_b).astype(np.int64)

    def __getitem__(self, idx: int):
        if idx < self.n_primary_slots:
            return self.primary[idx % len(self.primary)]
        off = idx - self.n_primary_slots
        if off < self.n_anchor_main_slots:
            ai = int(self._map_main_anchor_indices(np.array([off], dtype=np.int64))[0])
            return self.anchor[ai]
        assert self.anchor_l11 is not None
        bi = int(self._map_l11_anchor_indices(np.array([off - self.n_anchor_main_slots], dtype=np.int64))[0])
        return self.anchor_l11[bi]

    def __getitems__(self, indices: Sequence[int]) -> dict[str, np.ndarray]:
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = int(idx_arr.size)
        if bsz == 0:
            return {
                "P": np.zeros(0, dtype=np.uint64),
                "O": np.zeros(0, dtype=np.uint64),
                "disc_target": np.zeros(0, dtype=np.float32),
                "best_move": np.zeros(0, dtype=np.int16),
                "hardness": np.zeros(0, dtype=np.float32),
                "game_id": np.zeros(0, dtype=np.int32),
            }

        out_P = np.empty(bsz, dtype=np.uint64)
        out_O = np.empty(bsz, dtype=np.uint64)
        out_D = np.empty(bsz, dtype=np.float32)
        out_M = np.empty(bsz, dtype=np.int16)
        out_H = np.empty(bsz, dtype=np.float32)
        out_G = np.empty(bsz, dtype=np.int32)

        cut1 = self.n_primary_slots
        cut2 = cut1 + self.n_anchor_main_slots

        m_prim = idx_arr < cut1
        m_main = (idx_arr >= cut1) & (idx_arr < cut2)
        m_l11 = idx_arr >= cut2

        if m_prim.any():
            p_idx = (idx_arr[m_prim] % len(self.primary)).astype(np.int64)
            chunk = _fetch_dataset_batch(self.primary, p_idx)
            out_P[m_prim] = chunk["P"]
            out_O[m_prim] = chunk["O"]
            out_D[m_prim] = chunk["disc_target"]
            out_M[m_prim] = chunk["best_move"]
            out_H[m_prim] = chunk["hardness"]
            out_G[m_prim] = chunk["game_id"]

        if m_main.any():
            a_idx = self._map_main_anchor_indices(idx_arr[m_main] - cut1)
            chunk = _fetch_dataset_batch(self.anchor, a_idx)
            out_P[m_main] = chunk["P"]
            out_O[m_main] = chunk["O"]
            out_D[m_main] = chunk["disc_target"]
            out_M[m_main] = chunk["best_move"]
            out_H[m_main] = chunk["hardness"]
            out_G[m_main] = chunk["game_id"]

        if m_l11.any() and self.anchor_l11 is not None:
            b_idx = self._map_l11_anchor_indices(idx_arr[m_l11] - cut2)
            chunk = _fetch_dataset_batch(self.anchor_l11, b_idx)
            out_P[m_l11] = chunk["P"]
            out_O[m_l11] = chunk["O"]
            out_D[m_l11] = chunk["disc_target"]
            out_M[m_l11] = chunk["best_move"]
            out_H[m_l11] = chunk["hardness"]
            out_G[m_l11] = chunk["game_id"]

        return {
            "P": out_P,
            "O": out_O,
            "disc_target": out_D,
            "best_move": out_M,
            "hardness": out_H,
            "game_id": out_G,
        }


# ---------------------------------------------------------------------------
# LR Schedule (Warmup-Cosine & Warmup-Stable-Decay) + KL Trust Region
# ---------------------------------------------------------------------------


def compute_lr_mult(
    step: int,
    total_steps: int,
    *,
    schedule: str = "wsd",
    warmup_frac: float = 0.03,
    decay_frac: float = 0.15,
    min_lr_ratio: float = 0.05,
) -> float:
    total = max(1, int(total_steps))
    s = max(0, min(int(step), total))
    warmup_steps = max(1, int(round(total * max(0.0, warmup_frac))))

    if s < warmup_steps:
        return float(s + 1) / float(warmup_steps)

    if schedule == "wsd":
        decay_steps = max(1, int(round(total * max(0.01, decay_frac))))
        stable_end = max(warmup_steps, total - decay_steps)
        if s < stable_end:
            return 1.0
        prog = float(s - stable_end) / float(max(1, total - stable_end))
        # Smooth cosine cooldown in final decay window
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # Default: warmup + cosine decay
    prog = float(s - warmup_steps) / float(max(1, total - warmup_steps))
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _masked_policy_kl(
    online_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    legal_mask: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """AMP-safe legal-masked `T^2 * D_KL(pi_ref || pi_online)` in FP32."""
    t = max(1e-3, float(temperature))
    on_f = online_logits.float() / t
    rf_f = ref_logits.detach().float() / t
    lm = legal_mask.to(dtype=torch.bool, device=on_f.device)
    has_any = lm.any(dim=-1, keepdim=True)
    safe_lm = torch.where(has_any, lm, torch.ones_like(lm))
    neg_inf = torch.tensor(-1e9, device=on_f.device, dtype=torch.float32)
    on_m = torch.where(safe_lm, on_f, neg_inf)
    rf_m = torch.where(safe_lm, rf_f, neg_inf)
    p_rf = F.softmax(rf_m, dim=-1)
    log_p_rf = F.log_softmax(rf_m, dim=-1)
    log_p_on = F.log_softmax(on_m, dim=-1)
    kl_elem = torch.where(safe_lm, p_rf * (log_p_rf - log_p_on), torch.zeros_like(p_rf))
    return kl_elem.sum(dim=-1).mean() * (t * t)


def _update_ema(ema_model: nn.Module, online_model: nn.Module, decay: float, step: int) -> None:
    """Name-matched FP32 EMA update (safe when `enable_triton_training` adds extra buffers!)."""
    eff_decay = min(float(decay), float(1 + step) / float(10 + step))
    one_m = 1.0 - eff_decay
    on_params = dict(online_model.named_parameters())
    on_bufs = dict(online_model.named_buffers())
    with torch.no_grad():
        for name, p_ema in ema_model.named_parameters():
            p_on = on_params.get(name)
            if p_on is not None and p_on.shape == p_ema.shape:
                p_ema.data.mul_(eff_decay).add_(p_on.detach().float(), alpha=one_m)
        for name, b_ema in ema_model.named_buffers():
            b_on = on_bufs.get(name)
            if b_on is not None and b_on.shape == b_ema.shape:
                b_ema.data.copy_(b_on.detach())


# ---------------------------------------------------------------------------
# Distributed Validation Evaluator (L17 Value/Endgame + L11 Policy@1)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_distributed(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    is_ddp: bool,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    model.eval()
    # Accumulators: [n, abs_err, wdl_ok, pol_n, pol_ok, mid_n, mid_err, end_n, end_err]
    acc = torch.zeros(9, device=device, dtype=torch.float64)

    for batch in loader:
        sp = batch["spatial"].to(device, non_blocking=True)
        gl = batch["global"].to(device, non_blocking=True)
        disc_t = batch["disc_target"].to(device, non_blocking=True)
        pol_t = batch["policy_target"].to(device, non_blocking=True)
        legal = batch["legal_mask"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model(sp, gl)

        pred_d = out.disc_diff.float().clamp(-64.0, 64.0)
        abs_err = (pred_d - disc_t.float()).abs()
        wdl_t = disc_diff_to_wdl_target(disc_t)
        wdl_ok = (out.wdl_logits.float().argmax(dim=-1) == wdl_t).float()

        # Empties from spatial channel 2 (`empty` mask)
        empties = sp[:, 2].sum(dim=(1, 2))
        mid_mask = empties >= 25.0
        end_mask = empties <= 24.0

        acc[0] += float(sp.shape[0])
        acc[1] += float(abs_err.sum().item())
        acc[2] += float(wdl_ok.sum().item())
        acc[5] += float(mid_mask.sum().item())
        acc[6] += float(abs_err[mid_mask].sum().item()) if mid_mask.any() else 0.0
        acc[7] += float(end_mask.sum().item())
        acc[8] += float(abs_err[end_mask].sum().item()) if end_mask.any() else 0.0

        valid_p = pol_t >= 0
        if valid_p.any():
            lg = out.policy_logits[valid_p].float()
            lm = legal[valid_p].clone()
            tm = pol_t[valid_p]
            lm.scatter_(1, tm.unsqueeze(1), True)
            lg = lg.masked_fill(~lm, -1e9)
            acc[3] += float(valid_p.sum().item())
            acc[4] += float((lg.argmax(dim=-1) == tm).float().sum().item())

    if is_ddp and dist.is_initialized():
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)

    n = max(1.0, float(acc[0].item()))
    pol_n = float(acc[3].item())
    mid_n = float(acc[5].item())
    end_n = float(acc[7].item())
    return {
        "num_positions": int(round(acc[0].item())),
        "mae_overall": float(acc[1].item() / n),
        "wdl_acc": float(acc[2].item() / n),
        "policy_top1_acc": float(acc[4].item() / pol_n) if pol_n > 0 else 0.0,
        "policy_count": int(round(pol_n)),
        "mae_midgame_25_56e": float(acc[6].item() / mid_n) if mid_n > 0 else 0.0,
        "mae_endgame_4_24e": float(acc[8].item() / end_n) if end_n > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Main DDP Training Loop
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tier-3 Native 4-GPU PyTorch DDP Trainer for HopfV5.")
    p.add_argument("--tier", type=str, default="xl", choices=("fast", "heavy", "xl", "xxl"))
    p.add_argument("--data", type=str, required=True, help="Comma-separated mmap dirs/manifests/bins or .npz files.")
    p.add_argument("--val-data", type=str, default=None, help="Primary validation dataset (e.g. val_l17).")
    p.add_argument("--val-l11-data", type=str, default=None, help="Secondary L11 policy validation dataset.")
    p.add_argument("--anchor-data", type=str, default=None, help="Supervised anchor dataset for Stage-3 RL mixing.")
    p.add_argument("--anchor-l11-data", type=str, default=None, help="Optional separate L11 policy anchor shard for Stage-3 RL.")
    p.add_argument("--anchor-l11-share", type=float, default=0.35, help="Share of anchor slots drawn from --anchor-l11-data.")
    p.add_argument("--anchor-mix-ratio", type=float, default=0.45, help="Fraction of anchor samples when --anchor-data set.")
    p.add_argument("--out-dir", type=Path, required=True)

    # Optimization & schedule
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=1024, help="Per-GPU batch size (global = batch_size * world_size).")
    p.add_argument("--val-batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=None, help="Peak LR (defaults to MuP recommended LR for tier & global bs).")
    p.add_argument("--scale-lr-ref-batch", type=int, default=0, help="If >0 and --lr set, scale --lr linearly by global_bs / ref_bs.")
    p.add_argument("--lr-schedule", type=str, default="wsd", choices=("cosine", "wsd"))
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--decay-frac", type=float, default=0.15)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.9985)
    p.add_argument("--stage-aux-weight", type=float, default=0.15)
    p.add_argument("--policy-weight", type=float, default=0.75)
    p.add_argument("--wdl-weight", type=float, default=2.0)

    # Architecture & Stage-3 KL anchor / Distillation
    p.add_argument("--use-keldysh-ladder", dest="use_keldysh_ladder", action="store_true", default=None)
    p.add_argument("--no-keldysh-ladder", dest="use_keldysh_ladder", action="store_false")
    p.add_argument("--use-z2-soliton", action="store_true", default=False)
    p.add_argument("--init-ckpt", type=Path, default=None, help="Initialize weights (and optional KL ref) from checkpoint.")
    p.add_argument("--kl-ref-weight", type=float, default=0.0, help="F_BV policy KL trust-region weight toward --init-ckpt.")
    p.add_argument("--teacher-ckpt", type=Path, default=None, help="Frozen teacher checkpoint for frontier distillation mode.")
    p.add_argument("--distill-temp", type=float, default=2.0)
    p.add_argument("--distill-gt-weight", type=float, default=0.50)

    # Hardware & runtime budgets
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--amp", dest="amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--triton", dest="triton", action="store_true", default=True)
    p.add_argument("--no-triton", dest="triton", action="store_false")
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument("--augment-d4", dest="augment_d4", action="store_true", default=True)
    p.add_argument("--no-augment-d4", dest="augment_d4", action="store_false")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every-steps", type=int, default=0, help="Optional mid-epoch validation interval (0=end of epoch only).")
    p.add_argument("--max-minutes", type=float, default=0.0, help="Graceful wall-clock training limit in minutes (0=unlimited).")
    p.add_argument("--max-steps", type=int, default=0, help="Optional hard step limit (for smoke tests / micro-runs).")
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    args = parse_args(argv)
    t_wall_start = time.perf_counter()
    deadline = (t_wall_start + args.max_minutes * 60.0) if args.max_minutes > 0 else float("inf")

    is_ddp, rank, local_rank, world_size, device = _init_distributed(args.device)
    is_rank0 = rank == 0
    _seed_everything(args.seed + rank * 1009)

    amp_enabled = bool(args.amp and device.type == "cuda")
    use_bf16 = bool(amp_enabled and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_grad_scaler = bool(amp_enabled and not use_bf16)

    global_batch_size = int(args.batch_size) * int(world_size)
    if args.lr is not None:
        peak_lr = float(args.lr)
        if args.scale_lr_ref_batch > 0:
            peak_lr *= float(global_batch_size) / float(args.scale_lr_ref_batch)
    elif _HAS_XL_MODULE and mup_recommended_lr is not None:
        peak_lr = float(mup_recommended_lr(args.tier, global_batch_size=global_batch_size))
    else:
        peak_lr = 1.6e-3 * math.sqrt(float(global_batch_size) / 1024.0)

    if is_rank0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[tier3-ddp] tier={args.tier} | world_size={world_size} | device={device} | "
            f"global_bs={global_batch_size} ({args.batch_size}/rank) | peak_lr={peak_lr:.6g} | "
            f"sched={args.lr_schedule} | amp={amp_enabled} ({'bf16' if use_bf16 else 'fp16'})",
            flush=True,
        )

    # 1. Build Model (or restore exact config from --init-ckpt)
    init_state: Optional[dict[str, Any]] = None
    if args.init_ckpt is not None:
        ckpt_init = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        raw_cfg = dict(ckpt_init.get("config", {}))
        valid_fields = {f.name for f in dataclasses.fields(HopfV5Config)}
        cfg = HopfV5Config(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
        base_model = HopfV5SpinorNet(cfg)
        base_model.load_state_dict(ckpt_init["state_dict"])
        init_state = copy.deepcopy(base_model.state_dict())
        if is_rank0:
            print(f"[tier3-ddp] Loaded init checkpoint: {args.init_ckpt}", flush=True)
    else:
        cfg, base_model = build_tier3_model(
            args.tier,
            use_keldysh_ladder=args.use_keldysh_ladder,
            use_z2_soliton=args.use_z2_soliton,
        )

    prof = profile_model(base_model)
    if is_rank0:
        print(
            f"[tier3-ddp] Model profile: params={prof.params:,} | "
            f"total_macs={prof.total_macs / 1e6:.2f}M | keldysh={cfg.use_keldysh_ladder}",
            flush=True,
        )

    # Frozen reference model for F_BV KL trust-region anchoring
    ref_model: Optional[nn.Module] = None
    if args.kl_ref_weight > 0.0 and init_state is not None:
        ref_model = HopfV5SpinorNet(cfg)
        ref_model.load_state_dict(init_state)
        ref_model.to(device).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        if (
            args.triton
            and device.type == "cuda"
            and optimize_hopf_v5_for_inference is not None
            and isinstance(ref_model, HopfV5SpinorNet)
        ):
            try:
                ref_model = optimize_hopf_v5_for_inference(
                    ref_model, use_cuda_graph=False, amp_dtype=amp_dtype if amp_enabled else None
                )
            except Exception:
                pass
        if is_rank0:
            print(f"[tier3-ddp] Enabled F_BV KL trust-region anchor (weight={args.kl_ref_weight})", flush=True)

    # Frozen teacher model for Frontier Distillation Mode
    teacher_model: Optional[nn.Module] = None
    distill_loss_fn: Optional[nn.Module] = None
    if args.teacher_ckpt is not None:
        teacher_model, _ = load_model_checkpoint(args.teacher_ckpt, device=device)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        if (
            args.triton
            and device.type == "cuda"
            and optimize_hopf_v5_for_inference is not None
            and isinstance(teacher_model, HopfV5SpinorNet)
        ):
            try:
                teacher_model = optimize_hopf_v5_for_inference(
                    teacher_model, use_cuda_graph=False, amp_dtype=amp_dtype if amp_enabled else None
                )
            except Exception:
                pass
        if _HAS_XL_MODULE and DualTierDistillationLoss is not None and DualTierDistillationConfig is not None:
            fe_cfg = FreeEnergyConfig(
                wdl_weight=args.wdl_weight,
                policy_weight=args.policy_weight,
                stage_aux_weight=args.stage_aux_weight if cfg.use_keldysh_ladder else 0.0,
            )
            distill_loss_fn = DualTierDistillationLoss(
                DualTierDistillationConfig(
                    free_energy_cfg=fe_cfg,
                    gt_weight=args.distill_gt_weight,
                    policy_temperature=args.distill_temp,
                    wdl_temperature=args.distill_temp,
                )
            )
        if is_rank0:
            print(f"[tier3-ddp] Enabled Frontier Distillation from teacher={args.teacher_ckpt}", flush=True)

    # Move online + EMA shadow weights to device
    base_model.to(device)
    ema_model = copy.deepcopy(base_model).float().to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Optional fused Triton training hook on CUDA
    triton_train_active = False
    if args.triton and device.type == "cuda" and _HAS_TRITON_TRAIN and enable_triton_training is not None:
        try:
            enable_triton_training(base_model)
            triton_train_active = bool(
                getattr(base_model, "_hopf_v5_train_info", {}).get("triton_active", False)
            )
            if is_rank0:
                print(
                    f"[tier3-ddp] Triton training hook installed (triton_active={triton_train_active}).",
                    flush=True,
                )
        except Exception as exc:
            if is_rank0:
                print(f"[tier3-ddp] Triton training hook fallback -> eager BF16 ({exc})", flush=True)

    train_module: nn.Module = base_model
    if args.compile and device.type == "cuda":
        try:
            train_module = torch.compile(train_module, mode="default")  # type: ignore[assignment]
            if is_rank0:
                print("[tier3-ddp] Enabled torch.compile(mode='default').", flush=True)
        except Exception as exc:
            if is_rank0:
                print(f"[tier3-ddp] torch.compile skipped ({exc})", flush=True)

    find_unused = bool(cfg.use_keldysh_ladder and args.stage_aux_weight <= 0.0)
    if is_ddp:
        ddp_kwargs: dict[str, Any] = {
            "broadcast_buffers": False,
            "find_unused_parameters": find_unused,
        }
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [local_rank]
            ddp_kwargs["output_device"] = local_rank
        train_module = DDP(train_module, **ddp_kwargs)

    # 2. Datasets & DataLoaders
    primary_ds = open_othello_dataset([args.data])
    if args.anchor_data:
        anchor_ds = open_othello_dataset([args.anchor_data])
        anchor_l11_ds = open_othello_dataset([args.anchor_l11_data]) if args.anchor_l11_data else None
        train_ds: Dataset = MixedAnchorDataset(
            primary_ds,
            anchor_ds,
            anchor_mix_ratio=args.anchor_mix_ratio,
            anchor_l11=anchor_l11_ds,
            anchor_l11_share=args.anchor_l11_share,
            seed=args.seed,
        )
    else:
        train_ds = primary_ds

    train_sampler: Optional[Sampler] = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
        if is_ddp
        else None
    )
    eff_workers = int(args.num_workers) if (device.type == "cuda" and len(train_ds) >= 512) else 0
    train_collator = MmapOthelloCollator(augment_d4=args.augment_d4, seed=args.seed + rank * 10007)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=eff_workers,
        collate_fn=train_collator,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(eff_workers > 0),
        drop_last=(len(train_ds) >= global_batch_size),
    )

    def _make_val_loader(spec: Optional[str]) -> Optional[DataLoader]:
        if not spec:
            return None
        vds = open_othello_dataset([spec])
        if len(vds) == 0:
            return None
        vsamp = (
            DistributedSampler(vds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
            if is_ddp
            else None
        )
        return DataLoader(
            vds,
            batch_size=args.val_batch_size,
            shuffle=False,
            sampler=vsamp,
            num_workers=min(2, eff_workers),
            collate_fn=MmapOthelloCollator(augment_d4=False),
            pin_memory=(device.type == "cuda"),
        )

    val_loader = _make_val_loader(args.val_data)
    val_l11_loader = _make_val_loader(args.val_l11_data)

    # 3. Optimizer (MuP param groups when available), Loss & Crash-Proof Resume
    param_groups: list[dict[str, Any]]
    if build_mup_param_groups is not None:
        try:
            param_groups = build_mup_param_groups(
                base_model, base_lr=peak_lr, weight_decay=args.weight_decay
            )
        except TypeError:
            param_groups = build_mup_param_groups(
                base_model, lr=peak_lr, weight_decay=args.weight_decay
            )
    else:
        decay_params: list[torch.Tensor] = []
        no_decay_params: list[torch.Tensor] = []
        for name, param in base_model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        param_groups = [
            {"params": decay_params, "lr": peak_lr, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "lr": peak_lr, "weight_decay": 0.0},
        ]

    for pg in param_groups:
        pg.setdefault("lr", peak_lr)
        pg["initial_lr"] = float(pg["lr"])

    adamw_kwargs: dict[str, Any] = {"lr": peak_lr, "betas": (0.9, 0.95), "eps": 1e-8}
    if device.type == "cuda":
        adamw_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(param_groups, **adamw_kwargs)
    except Exception:
        adamw_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(param_groups, **adamw_kwargs)

    scaler = torch.amp.GradScaler(device.type, enabled=use_grad_scaler)
    loss_fn = KeldyshFreeEnergyLoss(
        FreeEnergyConfig(
            wdl_weight=args.wdl_weight,
            policy_weight=args.policy_weight,
            stage_aux_weight=args.stage_aux_weight if cfg.use_keldysh_ladder else 0.0,
        )
    )

    steps_per_epoch = max(1, len(train_loader))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * max(1, args.epochs)

    start_epoch = 0
    global_step = 0
    best_val_mae = float("inf")
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    last_ckpt_path = args.out_dir / "last.pt"
    best_ckpt_path = args.out_dir / "ema_best.pt"
    metrics_path = args.out_dir / "train_metrics.json"

    if args.resume and last_ckpt_path.exists():
        ck = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        base_model.load_state_dict(ck.get("online_state_dict", ck["state_dict"]))
        ema_model.load_state_dict(ck["state_dict"])
        if "optimizer_state_dict" in ck:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
            for pg, base_pg in zip(optimizer.param_groups, param_groups):
                pg["initial_lr"] = float(base_pg["initial_lr"])
        # Use `completed_epoch` so mid-epoch checkpoints never skip the rest of the epoch!
        start_epoch = int(ck.get("completed_epoch", ck.get("epoch", 0)))
        global_step = int(ck.get("global_step", 0))
        best_val_mae = float(ck.get("best_val_mae", float("inf")))
        best_metrics = dict(ck.get("best_metrics", ck.get("metrics", {})))
        history = list(ck.get("history", []))
        if is_rank0:
            print(
                f"[tier3-ddp] Resumed from {last_ckpt_path}: start_epoch={start_epoch}, "
                f"global_step={global_step}, best_val_mae={best_val_mae:.4f}",
                flush=True,
            )

    def _run_eval_and_save(
        ep_idx: int,
        completed_epoch: int,
        train_loss_avg: float,
        train_mae_avg: float,
    ) -> bool:
        nonlocal best_val_mae, best_metrics
        ev_main: dict[str, float] = {}
        ev_l11: dict[str, float] = {}
        if val_loader is not None:
            ev_main = evaluate_distributed(
                ema_model, val_loader, device, is_ddp=is_ddp, amp_enabled=amp_enabled, amp_dtype=amp_dtype
            )
        if val_l11_loader is not None:
            ev_l11 = evaluate_distributed(
                ema_model, val_l11_loader, device, is_ddp=is_ddp, amp_enabled=amp_enabled, amp_dtype=amp_dtype
            )

        cur_mae = float(ev_main.get("mae_overall", train_mae_avg))
        rec: dict[str, Any] = {
            "epoch": ep_idx,
            "completed_epoch": completed_epoch,
            "global_step": global_step,
            "elapsed_sec": round(time.perf_counter() - t_wall_start, 2),
            "train_loss": round(train_loss_avg, 5),
            "train_mae": round(train_mae_avg, 5),
            "val_main": ev_main,
            "val_l11": ev_l11,
        }
        history.append(rec)
        improved = cur_mae < best_val_mae
        if improved:
            best_val_mae = cur_mae
            best_metrics = rec

        if is_rank0:
            ema_sd = {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}
            on_sd = {k: v.detach().cpu() for k, v in base_model.state_dict().items()}
            ckpt_payload = {
                "model_type": "hopf_v5",
                "tier": args.tier,
                "config": cfg.to_dict(),
                "state_dict": ema_sd,
                "online_state_dict": on_sd,
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": ep_idx,
                "completed_epoch": completed_epoch,
                "global_step": global_step,
                "best_val_mae": best_val_mae,
                "metrics": rec,
                "best_metrics": best_metrics,
                "profile": prof.to_dict(),
                "triton_train_active": triton_train_active,
                "history": history,
            }
            _atomic_torch_save(ckpt_payload, last_ckpt_path)
            if improved or not best_ckpt_path.exists():
                best_payload = {
                    "model_type": "hopf_v5",
                    "tier": args.tier,
                    "config": cfg.to_dict(),
                    "state_dict": ema_sd,
                    "epoch": ep_idx,
                    "completed_epoch": completed_epoch,
                    "global_step": global_step,
                    "metrics": best_metrics,
                    "profile": prof.to_dict(),
                }
                _atomic_torch_save(best_payload, best_ckpt_path)

            summary_out = {
                "tier": args.tier,
                "world_size": world_size,
                "global_batch_size": global_batch_size,
                "peak_lr": peak_lr,
                "lr_schedule": args.lr_schedule,
                "triton_train_active": triton_train_active,
                "profile": prof.to_dict(),
                "best_val_mae": best_val_mae,
                "best_metrics": best_metrics,
                "last_metrics": rec,
                "history": history,
                "checkpoints": {
                    "ema_best": str(best_ckpt_path),
                    "last": str(last_ckpt_path),
                },
            }
            _atomic_write_json(metrics_path, summary_out)

            l11_str = (
                f" | L11 Pol@1={ev_l11['policy_top1_acc']*100:.2f}% MAE={ev_l11['mae_overall']:.3f}"
                if ev_l11
                else ""
            )
            val_str = (
                f"Val MAE={ev_main['mae_overall']:.4f} (End={ev_main['mae_endgame_4_24e']:.4f}) "
                f"WDL={ev_main['wdl_acc']*100:.2f}%"
                if ev_main
                else f"Train MAE={train_mae_avg:.4f}"
            )
            print(
                f"[tier3-ddp] Ep {ep_idx}/{args.epochs} step={global_step}/{total_steps} | "
                f"loss={train_loss_avg:.4f} | {val_str}{l11_str} | "
                f"{'BEST' if improved else 'keep'} ({time.perf_counter() - t_wall_start:.1f}s)",
                flush=True,
            )

        if is_ddp and dist.is_initialized():
            dist.barrier()
        return improved

    # 4. Training Loop
    stop_early = False
    for epoch in range(start_epoch, args.epochs):
        if stop_early:
            break
        if isinstance(train_sampler, DistributedSampler):
            train_sampler.set_epoch(epoch)
        if isinstance(train_ds, MixedAnchorDataset):
            train_ds.set_epoch(epoch)

        train_module.train()
        running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        running_mae_t = torch.zeros((), device=device, dtype=torch.float32)
        running_steps = 0
        t_log = time.perf_counter()

        for batch in train_loader:
            if args.max_steps > 0 and global_step >= args.max_steps:
                stop_early = True
                break

            # Wall-clock deadline check throttled to every 25 steps (zero per-step NCCL sync!)
            if args.max_minutes > 0 and (global_step % 25 == 0):
                hit_deadline = 1 if time.perf_counter() >= deadline else 0
                if is_ddp:
                    flag = torch.tensor([hit_deadline], device=device, dtype=torch.int32)
                    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                    hit_deadline = int(flag.item())
                if hit_deadline:
                    if is_rank0:
                        print(f"[tier3-ddp] Reached --max-minutes={args.max_minutes:.1f}; wrapping up cleanly.", flush=True)
                    stop_early = True
                    break

            lr_mult = compute_lr_mult(
                global_step,
                total_steps,
                schedule=args.lr_schedule,
                warmup_frac=args.warmup_frac,
                decay_frac=args.decay_frac,
                min_lr_ratio=args.min_lr_ratio,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = float(pg["initial_lr"]) * lr_mult
            lr_now = peak_lr * lr_mult

            sp = batch["spatial"].to(device, non_blocking=True)
            gl = batch["global"].to(device, non_blocking=True)
            disc_t = batch["disc_target"].to(device, non_blocking=True)
            pol_t = batch["policy_target"].to(device, non_blocking=True)
            legal = batch["legal_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = train_module(sp, gl)

                if teacher_model is not None:
                    with torch.no_grad():
                        t_out = teacher_model(sp, gl)
                    if distill_loss_fn is not None:
                        loss, _ = distill_loss_fn(
                            out, t_out, disc_t, policy_target=pol_t, legal_mask=legal
                        )
                    else:
                        gt_l, _ = loss_fn(out, disc_t, policy_target=pol_t, legal_mask=legal)
                        kd_d = F.smooth_l1_loss(out.disc_diff.float(), t_out.disc_diff.detach().float(), beta=1.5)
                        kd_p = _masked_policy_kl(out.policy_logits, t_out.policy_logits, legal, args.distill_temp)
                        loss = args.distill_gt_weight * gt_l + 0.6 * kd_d + 1.5 * kd_p
                else:
                    loss, _ = loss_fn(out, disc_t, policy_target=pol_t, legal_mask=legal)

                if ref_model is not None and args.kl_ref_weight > 0.0:
                    with torch.no_grad():
                        r_out = ref_model(sp, gl)
                    loss = loss + args.kl_ref_weight * _masked_policy_kl(
                        out.policy_logits, r_out.policy_logits, legal, temperature=1.0
                    )

            if use_grad_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(base_model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(base_model.parameters(), args.grad_clip)
                optimizer.step()

            global_step += 1
            _update_ema(ema_model, base_model, args.ema_decay, global_step)

            with torch.no_grad():
                running_loss_t.add_(loss.detach().float())
                running_mae_t.add_((out.disc_diff.detach().float().clamp(-64.0, 64.0) - disc_t.float()).abs().mean())
            running_steps += 1

            if is_rank0 and args.log_every > 0 and (global_step % args.log_every == 0):
                dt_log = max(1e-6, time.perf_counter() - t_log)
                bps = (args.log_every * global_batch_size) / dt_log
                avg_l = float(running_loss_t.item()) / max(1, running_steps)
                avg_m = float(running_mae_t.item()) / max(1, running_steps)
                print(
                    f"  [step {global_step:6d}/{total_steps}] lr={lr_now:.2e} "
                    f"loss={avg_l:.4f} mae={avg_m:.3f} "
                    f"speed={bps:,.0f} b/s",
                    flush=True,
                )
                t_log = time.perf_counter()

            if args.eval_every_steps > 0 and (global_step % args.eval_every_steps == 0):
                _run_eval_and_save(
                    epoch + 1,
                    epoch,  # mid-epoch: do NOT skip remainder of this epoch on --resume
                    float(running_loss_t.item()) / max(1, running_steps),
                    float(running_mae_t.item()) / max(1, running_steps),
                )
                train_module.train()

        _run_eval_and_save(
            epoch + 1,
            epoch if stop_early else (epoch + 1),
            float(running_loss_t.item()) / max(1, running_steps),
            float(running_mae_t.item()) / max(1, running_steps),
        )

    final_summary: dict[str, Any] = {}
    if is_rank0 and metrics_path.exists():
        final_summary = json.loads(metrics_path.read_text(encoding="utf-8"))
    _cleanup_distributed(is_ddp)
    return final_summary


if __name__ == "__main__":
    main()
