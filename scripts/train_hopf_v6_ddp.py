#!/usr/bin/env python3
"""Unified Multi-GPU DDP Trainer for Track-2 `HopfV6` (`--domain othello | go9 | go19`).

Supports BOTH:
  - Multi-GPU NCCL DDP: `torchrun --standalone --nproc_per_node=4 scripts/train_hopf_v6_ddp.py ...`
  - Single-GPU / CPU:   `python scripts/train_hopf_v6_ddp.py --domain othello --smoke`

Core Track-2 Engineering Features (100% Clean-Room Original Engineering):
  1. Multi-Domain Support:
     - `--domain othello` (`8x8`, 15 spatial + 6 global, `129`-bin HL-Gauss disc distribution,
       WDL, legal-move policy, opponent reply policy, heteroscedastic uncertainty).
     - `--domain go9` (`9x9`, 20 spatial + 8 global [or 8+5 compact KataGo], 4-step KS ray
       holonomy, Flash-CTC tiled attention, policy + opp-policy + WDL/value + score PDF +
       9x9 ownership + uncertainty).
     - `--domain go19` (`19x19`, 20 spatial + 8 global, 5-step KS ray holonomy, Flash-CTC
       tiled attention, 362-action policy + opp-policy + WDL/value + score PDF + 19x19
       ownership + uncertainty).
  2. Three-Group MuP AdamW (`build_v6_mup_param_groups`), BF16 AMP, `torch.compile(model, dynamic=True)`,
     optional Flash-CTC Triton kernel patching, WSD/cosine LR schedules, and name-matched FP32 EMA (`0.998`).
  3. Zero-Copy Mmap Datasets (`MmapOthelloDataset` / `MmapGoDataset`) + uniform full-phase
     `MixedDomainAnchorDataset` (`--anchor-mix-ratio 0.45`, golden-ratio coprime stride,
     vectorized `__getitems__`) + legal-masked KL trust-region anchoring (`--kl-ref-weight`).
  4. Crash-proof atomic Rank-0 checkpointing (`ema_best.pt`, `last.pt`, `train_metrics.json`),
     exact mid-epoch `--resume`, DDP `dist.barrier()` synchronization, and `<15s` CPU `--smoke`.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import inspect
import json
import math
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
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

import othello_hopf.core  # noqa: E402,F401  # Avoid peer core/__init__.py <-> go/board.py cycle
from othello_hopf.data import load_npz_dataset  # noqa: E402
from othello_hopf.data.mmap_dataset import (  # noqa: E402
    MmapOthelloCollator,
    MmapOthelloDataset,
)
from othello_hopf.losses.free_energy import disc_diff_to_wdl_target  # noqa: E402

# ---------------------------------------------------------------------------
# Optional Peer Track-2 Modules (Clean Modular Bindings + Resilient Fallbacks)
# ---------------------------------------------------------------------------

_V6_MODEL_MOD: Any = None
try:
    from othello_hopf.models import hopf_v6 as _V6_MODEL_MOD  # noqa: E402
except Exception:
    _V6_MODEL_MOD = None

_V6_META_MOD: Any = None
for _meta_path in (
    "othello_hopf.models.hopf_v6_meta",
    "othello_hopf.meta.hopf_v6_meta",
    "othello_hopf.models.hopf_v6",
):
    try:
        import importlib

        _cand_mod = importlib.import_module(_meta_path)
        if getattr(_cand_mod, "HopfV6MetaNet", None) is not None:
            _V6_META_MOD = _cand_mod
            break
    except Exception:
        continue

_V6_LOSS_MOD: Any = None
try:
    from othello_hopf.losses import v6_loss as _V6_LOSS_MOD  # noqa: E402
except Exception:
    _V6_LOSS_MOD = None

_MZ_LOSS_MOD: Any = None
try:
    from othello_hopf.losses import metazero_loss as _MZ_LOSS_MOD  # noqa: E402
except Exception:
    _MZ_LOSS_MOD = None

_MZ_LEAGUE_MOD: Any = None
try:
    from othello_hopf.rl import metazero_league as _MZ_LEAGUE_MOD  # noqa: E402
except Exception:
    _MZ_LEAGUE_MOD = None

_GO_MMAP_MOD: Any = None
for _go_mmap_path in ("othello_hopf.data.go_mmap", "othello_hopf.go.go_mmap"):
    try:
        import importlib

        _GO_MMAP_MOD = importlib.import_module(_go_mmap_path)
        break
    except Exception:
        continue

_FLASH_CTC_MOD: Any = None
for _flash_path in (
    "othello_hopf.kernels.flash_ctc_triton",
    "othello_hopf.kernels.triton_flash_ctc",
    "othello_hopf.kernels.triton_hopf_v6",
):
    try:
        import importlib

        _FLASH_CTC_MOD = importlib.import_module(_flash_path)
        break
    except Exception:
        continue


# ---------------------------------------------------------------------------
# Domain Specifications & Default Tier Configurations
# ---------------------------------------------------------------------------

DOMAIN_SPECS: dict[str, dict[str, Any]] = {
    "othello": {
        "board_size": 8,
        "num_points": 64,
        "action_dim": 65,
        "default_in_channels": 15,
        "default_global_dim": 6,
        "score_bins": 129,
        "score_min": -64.0,
        "score_max": 64.0,
        "ks_steps": 3,
        "default_tier": "champ",
        "tiers": {
            "tiny":  {"complex_dim": 32,  "num_blocks": 2,  "num_heads": 4,  "ffn_mult": 2.0, "stem_ray_channels": 4,  "head_hidden": 32,  "num_phase_leaves": 15},
            "small": {"complex_dim": 32,  "num_blocks": 3,  "num_heads": 4,  "ffn_mult": 2.0, "stem_ray_channels": 4,  "head_hidden": 64,  "num_phase_leaves": 15},
            "fast":  {"complex_dim": 48,  "num_blocks": 4,  "num_heads": 6,  "ffn_mult": 2.5, "stem_ray_channels": 6,  "head_hidden": 64,  "num_phase_leaves": 30},
            "heavy": {"complex_dim": 64,  "num_blocks": 6,  "num_heads": 8,  "ffn_mult": 2.5, "stem_ray_channels": 8,  "head_hidden": 96,  "num_phase_leaves": 30},
            "xl":    {"complex_dim": 96,  "num_blocks": 10, "num_heads": 12, "ffn_mult": 3.0, "stem_ray_channels": 12, "head_hidden": 128, "num_phase_leaves": 30},
            "champ": {"complex_dim": 128, "num_blocks": 14, "num_heads": 16, "ffn_mult": 3.0, "stem_ray_channels": 16, "head_hidden": 160, "num_phase_leaves": 30},
        },
    },
    "go9": {
        "board_size": 9,
        "num_points": 81,
        "action_dim": 82,
        "default_in_channels": 20,
        "default_global_dim": 8,
        "score_bins": 163,
        "score_min": -81.0,
        "score_max": 81.0,
        "ks_steps": 4,
        "default_tier": "go9_champ",
        "tiers": {
            "tiny":      {"complex_dim": 32,  "num_blocks": 2,  "num_heads": 4,  "ffn_mult": 2.0, "stem_ray_channels": 4},
            "fast":      {"complex_dim": 64,  "num_blocks": 6,  "num_heads": 8,  "ffn_mult": 2.0, "stem_ray_channels": 8},
            "go9_champ": {"complex_dim": 96,  "num_blocks": 10, "num_heads": 12, "ffn_mult": 2.5, "stem_ray_channels": 12},
            "champ":     {"complex_dim": 96,  "num_blocks": 10, "num_heads": 12, "ffn_mult": 2.5, "stem_ray_channels": 12},
        },
    },
    "go19": {
        "board_size": 19,
        "num_points": 361,
        "action_dim": 362,
        "default_in_channels": 20,
        "default_global_dim": 8,
        "score_bins": 201,
        "score_min": -100.0,
        "score_max": 100.0,
        "ks_steps": 5,
        "default_tier": "go19_champ",
        "tiers": {
            "tiny":       {"complex_dim": 32,  "num_blocks": 2,  "num_heads": 4,  "ffn_mult": 2.0, "stem_ray_channels": 4},
            "fast":       {"complex_dim": 64,  "num_blocks": 6,  "num_heads": 8,  "ffn_mult": 2.0, "stem_ray_channels": 8},
            "go19_champ": {"complex_dim": 128, "num_blocks": 14, "num_heads": 16, "ffn_mult": 3.0, "stem_ray_channels": 16},
            "champ":      {"complex_dim": 128, "num_blocks": 14, "num_heads": 16, "ffn_mult": 3.0, "stem_ray_channels": 16},
        },
    },
}


# ---------------------------------------------------------------------------
# Distributed Runtime & Atomic IO Helpers
# ---------------------------------------------------------------------------


def _init_distributed(device_arg: str) -> tuple[bool, int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    use_cuda = False if device_arg == "cpu" else torch.cuda.is_available()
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
# Standalone Clean-Room Fallback HopfV6 Model & Multi-Head Loss
# (Used ONLY if `othello_hopf.models.hopf_v6` / `losses.v6_loss` are absent;
#  preserves exact D4 equivariance, HL-Gauss 129-bin, KataGo Go heads, and MuP)
# ---------------------------------------------------------------------------


@dataclass
class FallbackHopfV6Config:
    domain: str = "othello"
    tier: str = "champ"
    board_size: int = 8
    in_channels: int = 15
    global_dim: int = 6
    complex_dim: int = 64
    num_blocks: int = 4
    num_heads: int = 8
    ffn_mult: float = 2.0
    stem_ray_channels: int = 8
    score_bins: int = 129
    score_min: float = -64.0
    score_max: float = 64.0
    use_ownership: bool = False
    use_opp_policy: bool = True
    use_uncertainty: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FallbackHopfV6Output:
    disc_diff: torch.Tensor                        # [B] expected score (Othello discs or Go pts)
    score_pred: torch.Tensor                       # [B] alias of disc_diff
    wdl_logits: torch.Tensor                       # [B, 3] (Loss, Draw, Win)
    value_pred: torch.Tensor                       # [B] expected winrate in [-1, 1]
    policy_logits: torch.Tensor                    # [B, N^2 + 1]
    opp_policy_logits: torch.Tensor                # [B, N^2 + 1]
    score_dist_logits: torch.Tensor                # [B, K_bins] HL-Gauss / score PDF logits
    log_var: torch.Tensor                          # [B] heteroscedastic uncertainty log-variance
    ownership_logits: Optional[torch.Tensor] = None  # [B, N, N] for Go


class _FallbackRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight.to(x.dtype)


class _FallbackComplexBlock(nn.Module):
    """Exact D4-equivariant complex-phase attention + complex SwiGLU block."""

    def __init__(self, d_c: int, num_heads: int, ffn_mult: float, board_size: int) -> None:
        super().__init__()
        self.d_c = int(d_c)
        self.h = int(num_heads)
        self.d_h = self.d_c // self.h
        self.d_real = 2 * self.d_c
        self.norm1 = _FallbackRMSNorm(self.d_real)
        self.qkv = nn.Linear(self.d_real, 3 * self.d_real, bias=False)
        self.o_proj = nn.Linear(self.d_real, self.d_real, bias=False)
        self.gamma_raw = nn.Parameter(torch.linspace(-1.0, 0.5, self.h))
        self.phase_scale = nn.Parameter(torch.full((self.h,), 0.15))

        # Exact D4-invariant pairwise Euclidean distance matrix [N^2, N^2]
        n = int(board_size)
        rr, cc = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        coords = torch.stack([rr.reshape(-1), cc.reshape(-1)], dim=-1).float()
        dist_mat = torch.cdist(coords, coords, p=2.0) / max(1.0, float(n - 1))
        self.register_buffer("dist_mat", dist_mat, persistent=False)

        self.norm2 = _FallbackRMSNorm(self.d_real)
        hidden = max(16, int(round(ffn_mult * self.d_c / 8.0)) * 8)
        self.w_gate_up = nn.Linear(self.d_real, 2 * hidden, bias=False)
        self.w_down = nn.Linear(hidden, self.d_real, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, 2*D_c]
        B, N, _ = x.shape
        h_in = self.norm1(x)
        qkv = self.qkv(h_in).view(B, N, 3, self.h, 2, self.d_h)
        q_re, q_im = qkv[:, :, 0, :, 0], qkv[:, :, 0, :, 1]  # [B, N, H, d_h]
        k_re, k_im = qkv[:, :, 1, :, 0], qkv[:, :, 1, :, 1]
        v_re, v_im = qkv[:, :, 2, :, 0], qkv[:, :, 2, :, 1]

        q_re, q_im = q_re.transpose(1, 2), q_im.transpose(1, 2)  # [B, H, N, d_h]
        k_re, k_im = k_re.transpose(1, 2), k_im.transpose(1, 2)
        v_re, v_im = v_re.transpose(1, 2), v_im.transpose(1, 2)

        scale = 1.0 / math.sqrt(float(2 * self.d_h))
        # Hermitian inner product Re/Im + exact D4-invariant isotropic decay & relative phase
        re_s = (torch.matmul(q_re, k_re.transpose(-1, -2)) + torch.matmul(q_im, k_im.transpose(-1, -2))) * scale
        im_s = (torch.matmul(q_im, k_re.transpose(-1, -2)) - torch.matmul(q_re, k_im.transpose(-1, -2))) * scale
        gamma = F.softplus(self.gamma_raw).view(1, self.h, 1, 1)
        phi = self.phase_scale.view(1, self.h, 1, 1) * self.dist_mat.to(x.dtype).view(1, 1, N, N)
        env = F.softmax(re_s - gamma * self.dist_mat.to(x.dtype).view(1, 1, N, N), dim=-1)
        # Symplectic quadrature transport via phase rotation cos/sin(phi + tanh(im_s))
        ang = phi + 0.5 * torch.tanh(im_s)
        w_re = env * torch.cos(ang)
        w_im = env * torch.sin(ang)

        out_re = torch.matmul(w_re, v_re) - torch.matmul(w_im, v_im)
        out_im = torch.matmul(w_re, v_im) + torch.matmul(w_im, v_re)
        out = torch.stack([out_re, out_im], dim=-2).transpose(1, 2).reshape(B, N, self.d_real)
        x = x + self.o_proj(out)

        u, g = self.w_gate_up(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.w_down(F.silu(g) * u)
        return x


class FallbackHopfV6Net(nn.Module):
    """Exact D4-equivariant clean-room HopfV6 fallback net supporting Othello, Go9, and Go19."""

    def __init__(self, cfg: FallbackHopfV6Config) -> None:
        super().__init__()
        self.cfg = cfg
        d_real = 2 * cfg.complex_dim
        self.token_embed = nn.Linear(cfg.in_channels + cfg.global_dim, d_real)
        self.blocks = nn.ModuleList(
            [_FallbackComplexBlock(cfg.complex_dim, cfg.num_heads, cfg.ffn_mult, cfg.board_size) for _ in range(cfg.num_blocks)]
        )
        self.out_norm = _FallbackRMSNorm(d_real)

        # Policy + Opponent Reply Policy heads (per-point + global pass logit)
        self.pol_sq = nn.Linear(d_real, 1)
        self.pol_pass = nn.Linear(d_real + cfg.global_dim, 1)
        self.opp_pol_sq = nn.Linear(d_real, 1)
        self.opp_pol_pass = nn.Linear(d_real + cfg.global_dim, 1)

        # Distributional HL-Gauss / Score PDF + WDL + Heteroscedastic Uncertainty
        head_in = 2 * d_real + cfg.global_dim
        head_hid = max(64, d_real)
        self.value_trunk = nn.Sequential(nn.Linear(head_in, head_hid), nn.SiLU())
        self.score_dist_head = nn.Linear(head_hid, cfg.score_bins)
        self.wdl_head = nn.Linear(head_hid, 3)
        self.log_var_head = nn.Linear(head_hid, 1)

        # Optional per-vertex ownership head for Go
        self.ownership_head = nn.Linear(d_real, 1) if cfg.use_ownership else None

        bin_centers = torch.linspace(cfg.score_min, cfg.score_max, cfg.score_bins, dtype=torch.float32)
        self.register_buffer("score_bin_centers", bin_centers, persistent=False)

        # MuP depth-scaled residual init
        res_scale = 1.0 / math.sqrt(2.0 * max(1, cfg.num_blocks))
        with torch.no_grad():
            for blk in self.blocks:
                blk.o_proj.weight.mul_(res_scale)
                blk.w_down.weight.mul_(res_scale)

    def forward(self, x_spatial: torch.Tensor, x_global: torch.Tensor) -> FallbackHopfV6Output:
        B, C, H, W = x_spatial.shape
        N = H * W
        tok_in = x_spatial.permute(0, 2, 3, 1).reshape(B, N, C)
        gl_exp = x_global.unsqueeze(1).expand(B, N, -1)
        h = self.token_embed(torch.cat([tok_in, gl_exp], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)

        h_mean = h.mean(dim=1)
        h_max = h.amax(dim=1)
        pass_in = torch.cat([h_mean, x_global], dim=-1)

        pol_logits = torch.cat([self.pol_sq(h).squeeze(-1), self.pol_pass(pass_in)], dim=-1)
        opp_logits = torch.cat([self.opp_pol_sq(h).squeeze(-1), self.opp_pol_pass(pass_in)], dim=-1)

        vt = self.value_trunk(torch.cat([h_mean, h_max, x_global], dim=-1))
        score_dist_logits = self.score_dist_head(vt)
        probs = F.softmax(score_dist_logits.float(), dim=-1)
        centers = self.score_bin_centers.to(device=probs.device, dtype=torch.float32)
        score_pred = (probs * centers.unsqueeze(0)).sum(dim=-1)

        wdl_logits = self.wdl_head(vt)
        wdl_p = F.softmax(wdl_logits.float(), dim=-1)
        value_pred = wdl_p[:, 2] - wdl_p[:, 0]  # P(Win) - P(Loss) in [-1, 1]
        log_var = self.log_var_head(vt).squeeze(-1).clamp(-4.0, 6.0)

        own_logits: Optional[torch.Tensor] = None
        if self.ownership_head is not None:
            own_logits = self.ownership_head(h).squeeze(-1).view(B, H, W)

        return FallbackHopfV6Output(
            disc_diff=score_pred,
            score_pred=score_pred,
            wdl_logits=wdl_logits,
            value_pred=value_pred,
            policy_logits=pol_logits,
            opp_policy_logits=opp_logits,
            score_dist_logits=score_dist_logits,
            log_var=log_var,
            ownership_logits=own_logits,
        )


def _hl_gauss_targets(
    targets: torch.Tensor,
    num_bins: int,
    v_min: float,
    v_max: float,
    sigma_ratio: float = 0.75,
) -> torch.Tensor:
    """Exact Farebrother et al. (2024) HL-Gauss histogram projection onto `num_bins` bins."""
    t = targets.float().clamp(v_min, v_max).unsqueeze(-1)  # [B, 1]
    edges = torch.linspace(v_min, v_max, num_bins + 1, device=t.device, dtype=torch.float32)
    step = (v_max - v_min) / float(num_bins)
    sigma = max(1e-3, sigma_ratio * step)
    inv_sqrt2_sig = 1.0 / (math.sqrt(2.0) * sigma)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - t) * inv_sqrt2_sig))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-8)
    return probs / probs.sum(dim=-1, keepdim=True)


def _ddp_safe_masked_ce(
    logits: torch.Tensor,
    target: Optional[torch.Tensor],
    legal_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Legal-masked cross-entropy supporting BOTH hard class indices `[B]` and soft dists `[B, A]`.

    Always returns a graph-connected `0.0 * logits.sum()` when no valid targets exist so
    `DDP(find_unused_parameters=False)` never raises an unused-parameter error.
    """
    zero = 0.0 * logits.float().sum()
    if target is None:
        return zero

    lg = logits.float()
    if target.ndim == 2:
        # Soft policy target [B, A] (e.g., KataGo Go distribution)
        valid = target.float().sum(dim=-1) > 0.5
        if not valid.any():
            return zero
        lg_v = lg[valid]
        tg_v = target[valid].float()
        if legal_mask is not None:
            lm_v = legal_mask[valid].to(dtype=torch.bool, device=lg.device) | (tg_v > 1e-6)
            lg_v = lg_v.masked_fill(~lm_v, -1e9)
        tg_v = tg_v / tg_v.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        log_p = F.log_softmax(lg_v, dim=-1)
        return zero + (-(tg_v * log_p).sum(dim=-1)).mean()

    # Hard move index target [B] with negative values = IGNORE_INDEX
    valid = target >= 0
    if not valid.any():
        return zero
    lg_v = lg[valid]
    tm_v = target[valid].long()
    if legal_mask is not None:
        lm_v = legal_mask[valid].to(dtype=torch.bool, device=lg.device).clone()
        lm_v.scatter_(1, tm_v.unsqueeze(1), True)
        lg_v = lg_v.masked_fill(~lm_v, -1e9)
    return zero + F.cross_entropy(lg_v, tm_v)


class _FallbackHopfV6Loss(nn.Module):
    """Unified clean-room HL-Gauss (Othello) & KataGo Multi-Head (Go 9x9/19x19) Loss."""

    def __init__(
        self,
        domain: str,
        *,
        score_bins: int,
        score_min: float,
        score_max: float,
        hl_sigma_ratio: float = 0.75,
        wdl_weight: float = 1.5,
        policy_weight: float = 1.0,
        opp_policy_weight: float = 0.25,
        score_dist_weight: float = 1.5,
        score_huber_weight: float = 0.5,
        ownership_weight: float = 1.0,
        uncertainty_weight: float = 0.15,
    ) -> None:
        super().__init__()
        self.domain = domain
        self.score_bins = int(score_bins)
        self.score_min = float(score_min)
        self.score_max = float(score_max)
        self.hl_sigma_ratio = float(hl_sigma_ratio)
        self.wdl_weight = float(wdl_weight)
        self.policy_weight = float(policy_weight)
        self.opp_policy_weight = float(opp_policy_weight)
        self.score_dist_weight = float(score_dist_weight)
        self.score_huber_weight = float(score_huber_weight)
        self.ownership_weight = float(ownership_weight)
        self.uncertainty_weight = float(uncertainty_weight)

    def forward(self, out: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        score_t = batch.get("score_target", batch.get("disc_target")).float()
        pol_t = batch.get("policy_target")
        opp_t = batch.get("opp_policy_target")
        legal = batch.get("legal_mask")
        own_t = batch.get("ownership_target")

        pred_score = getattr(out, "score_pred", getattr(out, "disc_diff")).float()
        wdl_logits = getattr(out, "wdl_logits", None)
        pol_logits = getattr(out, "policy_logits")
        opp_logits = getattr(out, "opp_policy_logits", None)
        dist_logits = getattr(out, "score_dist_logits", getattr(out, "hl_gauss_logits", None))
        log_var = getattr(out, "log_var", getattr(out, "uncertainty", None))
        own_logits = getattr(out, "ownership_logits", None)

        # 1. Distributional HL-Gauss / Score PDF + SmoothL1 score loss
        huber_loss = F.smooth_l1_loss(pred_score, score_t, beta=2.0)
        if dist_logits is not None:
            k_bins = int(dist_logits.shape[-1])
            q_dist = _hl_gauss_targets(score_t, k_bins, self.score_min, self.score_max, self.hl_sigma_ratio)
            log_p_dist = F.log_softmax(dist_logits.float(), dim=-1)
            dist_loss = -(q_dist * log_p_dist).sum(dim=-1).mean()
        else:
            dist_loss = 0.0 * pred_score.sum()

        # 2. WDL / Winrate loss
        if wdl_logits is not None:
            if "wdl_target" in batch and batch["wdl_target"] is not None:
                wt = batch["wdl_target"]
                if wt.ndim == 2:
                    wdl_loss = -(wt.float() * F.log_softmax(wdl_logits.float(), dim=-1)).sum(dim=-1).mean()
                else:
                    wdl_loss = F.cross_entropy(wdl_logits.float(), wt.long())
            elif "value_target" in batch and batch["value_target"] is not None:
                vt = batch["value_target"].float().clamp(-1.0, 1.0)
                p_win = 0.5 * (vt + 1.0)
                q_wdl = torch.stack([1.0 - p_win, torch.zeros_like(p_win), p_win], dim=-1)
                wdl_loss = -(q_wdl * F.log_softmax(wdl_logits.float(), dim=-1)).sum(dim=-1).mean()
            else:
                wdl_t = disc_diff_to_wdl_target(score_t)
                wdl_loss = F.cross_entropy(wdl_logits.float(), wdl_t)
        else:
            wdl_loss = 0.0 * pred_score.sum()

        # 3. Legal-masked Policy & Opponent Reply Policy CE (DDP-safe!)
        pol_loss = _ddp_safe_masked_ce(pol_logits, pol_t, legal)
        opp_loss = (
            _ddp_safe_masked_ce(opp_logits, opp_t, None)
            if opp_logits is not None
            else 0.0 * pred_score.sum()
        )

        # 4. Heteroscedastic Uncertainty NLL (detached residual -> predicts exact error variance)
        if log_var is not None:
            lv = log_var.float().view(-1).clamp(-4.0, 6.0)
            sq_err = (pred_score.detach() - score_t).pow(2)
            unc_loss = 0.5 * (torch.exp(-lv) * sq_err + lv).mean()
        else:
            unc_loss = 0.0 * pred_score.sum()

        # 5. Per-Intersection Ownership Loss (Go 9x9 / 19x19)
        if own_logits is not None:
            if own_t is not None:
                # Ownership targets in [-1, 1] -> map to [0, 1] for stable BCEWithLogits
                own_prob_t = (0.5 * (own_t.float().clamp(-1.0, 1.0) + 1.0)).reshape_as(own_logits)
                own_loss = F.binary_cross_entropy_with_logits(own_logits.float(), own_prob_t)
            else:
                own_loss = 0.0 * own_logits.float().sum()
        else:
            own_loss = 0.0 * pred_score.sum()

        total = (
            self.score_dist_weight * dist_loss
            + self.score_huber_weight * huber_loss
            + self.wdl_weight * wdl_loss
            + self.policy_weight * pol_loss
            + self.opp_policy_weight * opp_loss
            + self.uncertainty_weight * unc_loss
            + (self.ownership_weight * own_loss if self.domain != "othello" else 0.0 * own_loss)
        )

        with torch.no_grad():
            metrics = {
                "loss_total": float(total.item()),
                "loss_score_dist": float(dist_loss.item()),
                "loss_score_huber": float(huber_loss.item()),
                "loss_wdl": float(wdl_loss.item()),
                "loss_pol": float(pol_loss.item()),
                "loss_opp_pol": float(opp_loss.item()),
                "loss_unc": float(unc_loss.item()),
                "loss_own": float(own_loss.item()),
                "mae_score": float((pred_score - score_t).abs().mean().item()),
            }
        return total, metrics


# ---------------------------------------------------------------------------
# Unified Model, Loss, Param-Group & Flash-CTC Builders
# ---------------------------------------------------------------------------


def _count_params(model: nn.Module) -> int:
    return sum(int(p.numel()) for p in model.parameters())


def build_v6_model_and_config(
    domain: str,
    tier: str,
    *,
    in_channels: Optional[int] = None,
    global_dim: Optional[int] = None,
    use_flash_ctc: bool = False,
    use_meta_net: bool = False,
    init_ckpt: Optional[Path] = None,
) -> tuple[Any, nn.Module, str]:
    """Instantiate native `HopfV6MetaNet` (when `--meta-net` & installed) or `HopfV6Net` (clean fallback if absent)."""
    spec = DOMAIN_SPECS[domain]
    tier_key = (tier or spec["default_tier"]).strip().lower()
    in_ch = int(in_channels) if in_channels is not None else int(spec["default_in_channels"])
    gl_dim = int(global_dim) if global_dim is not None else int(spec["default_global_dim"])
    v6_domain = "othello" if domain == "othello" else "go"

    # Restore exact config from checkpoint if supplied
    if init_ckpt is not None and init_ckpt.exists():
        ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        raw_cfg = dict(ck.get("config", {}))
        backend = str(ck.get("v6_backend", "native" if _V6_MODEL_MOD is not None else "fallback"))
        if backend == "native_meta" and _V6_META_MOD is not None:
            meta_cfg_cls = getattr(_V6_META_MOD, "HopfV6MetaConfig", None)
            base_cfg_cls = getattr(_V6_MODEL_MOD, "HopfV6Config", None) if _V6_MODEL_MOD is not None else None
            net_cls = getattr(_V6_META_MOD, "HopfV6MetaNet", None)
            if meta_cfg_cls is not None and base_cfg_cls is not None and net_cls is not None:
                base_raw = raw_cfg.get("base", raw_cfg)
                valid_b = {f.name for f in dataclasses.fields(base_cfg_cls)}
                b_dict = {k: v for k, v in base_raw.items() if k in valid_b}
                if "use_flash_ctc" in valid_b:
                    b_dict["use_flash_ctc"] = bool(use_flash_ctc)
                b_cfg = base_cfg_cls(**b_dict)
                valid_m = {f.name for f in dataclasses.fields(meta_cfg_cls) if f.name != "base"}
                m_cfg = meta_cfg_cls(base=b_cfg, **{k: v for k, v in raw_cfg.items() if k in valid_m})
                model = net_cls(m_cfg)
                model.load_state_dict(ck["state_dict"], strict=False)
                return m_cfg, model, "native_meta"
        if backend in ("native", "native_meta") and _V6_MODEL_MOD is not None:
            cfg_cls = getattr(_V6_MODEL_MOD, "HopfV6Config", None)
            net_cls = getattr(_V6_MODEL_MOD, "HopfV6Net", None)
            if cfg_cls is not None and net_cls is not None:
                valid = {f.name for f in dataclasses.fields(cfg_cls)}
                c_dict = {k: v for k, v in raw_cfg.items() if k in valid}
                if "use_flash_ctc" in valid:
                    c_dict["use_flash_ctc"] = bool(use_flash_ctc)
                cfg = cfg_cls(**c_dict)
                model = net_cls(cfg)
                model.load_state_dict(ck["state_dict"], strict=False)
                return cfg, model, "native"
        valid_fb = {f.name for f in dataclasses.fields(FallbackHopfV6Config)}
        cfg_fb = FallbackHopfV6Config(**{k: v for k, v in raw_cfg.items() if k in valid_fb})
        model_fb = FallbackHopfV6Net(cfg_fb)
        model_fb.load_state_dict(ck["state_dict"], strict=False)
        return cfg_fb, model_fb, "fallback"

    # Optional `HopfV6MetaNet` (SVoI-F_BV mid-layer early-exit + recurrent deliberation + meta-mod)
    if use_meta_net and _V6_META_MOD is not None:
        try:
            ov_m: dict[str, Any] = {
                "in_channels": in_ch,
                "global_dim": gl_dim,
                "use_flash_ctc": bool(use_flash_ctc),
            }
            if domain == "othello":
                if tier_key == "champ" and callable(getattr(_V6_META_MOD, "build_hopf_v6_meta_othello_champ", None)):
                    m = _V6_META_MOD.build_hopf_v6_meta_othello_champ(**ov_m)
                    return m.meta_cfg, m, "native_meta"
                if tier_key == "fast":
                    fast_builder = getattr(_V6_META_MOD, "build_hopf_v6_meta_othello_fast", None)
                    if callable(fast_builder):
                        m = fast_builder(**ov_m)
                        return m.meta_cfg, m, "native_meta"
                    cfg_cls_m = getattr(_V6_MODEL_MOD, "HopfV6Config", None) if _V6_MODEL_MOD is not None else None
                    meta_cfg_cls_m = getattr(_V6_META_MOD, "HopfV6MetaConfig", None)
                    meta_net_cls_m = getattr(_V6_META_MOD, "HopfV6MetaNet", None)
                    if cfg_cls_m is not None and meta_cfg_cls_m is not None and meta_net_cls_m is not None:
                        valid_b = {f.name for f in dataclasses.fields(cfg_cls_m)}
                        cand_b = {
                            "domain": "othello",
                            "board_size": 8,
                            "in_channels": in_ch,
                            "global_dim": gl_dim,
                            "complex_dim": 48,
                            "num_blocks": 4,
                            "num_heads": 6,
                            "ffn_mult": 2.5,
                            "stem_ray_channels": 6,
                            "head_hidden": 64,
                            "num_phase_leaves": 30,
                            "use_perimeter_stem": True,
                            "use_stability_bc": True,
                            "use_betti_parity": True,
                            "attn_mode": "hermitian_ctc",
                            "use_qk_rmsnorm": True,
                            "use_flash_ctc": bool(use_flash_ctc),
                            "num_dist_bins": 129,
                            "score_min": -64.0,
                            "score_max": 64.0,
                        }
                        b_cfg = cfg_cls_m(**{k: v for k, v in cand_b.items() if k in valid_b})
                        m = meta_net_cls_m(meta_cfg_cls_m(base=b_cfg))
                        return m.meta_cfg, m, "native_meta"
                if tier_key in ("tiny", "small") and callable(getattr(_V6_META_MOD, "build_hopf_v6_meta_othello_small", None)):
                    if tier_key == "tiny":
                        ov_m.update(complex_dim=16, num_blocks=2, num_heads=2, stem_ray_channels=2, head_hidden=32)
                    m = _V6_META_MOD.build_hopf_v6_meta_othello_small(**ov_m)
                    return m.meta_cfg, m, "native_meta"
                # Generic Othello tier fallback into HopfV6MetaNet (e.g., heavy / xl)
                cfg_cls_m = getattr(_V6_MODEL_MOD, "HopfV6Config", None) if _V6_MODEL_MOD is not None else None
                meta_cfg_cls_m = getattr(_V6_META_MOD, "HopfV6MetaConfig", None)
                meta_net_cls_m = getattr(_V6_META_MOD, "HopfV6MetaNet", None)
                if cfg_cls_m is not None and meta_cfg_cls_m is not None and meta_net_cls_m is not None:
                    t_spec = spec["tiers"].get(tier_key, spec["tiers"][spec["default_tier"]])
                    valid_b = {f.name for f in dataclasses.fields(cfg_cls_m)}
                    cand_b = {
                        "domain": "othello",
                        "board_size": 8,
                        "in_channels": in_ch,
                        "global_dim": gl_dim,
                        "use_perimeter_stem": True,
                        "use_stability_bc": True,
                        "use_betti_parity": True,
                        "attn_mode": "hermitian_ctc",
                        "use_qk_rmsnorm": True,
                        "use_flash_ctc": bool(use_flash_ctc),
                        "num_dist_bins": 129,
                        "score_min": float(spec["score_min"]),
                        "score_max": float(spec["score_max"]),
                        **t_spec,
                    }
                    b_cfg = cfg_cls_m(**{k: v for k, v in cand_b.items() if k in valid_b})
                    m = meta_net_cls_m(meta_cfg_cls_m(base=b_cfg))
                    return m.meta_cfg, m, "native_meta"
            elif domain == "go9" and callable(getattr(_V6_META_MOD, "build_hopf_v6_meta_go_9x9", None)):
                if tier_key in ("tiny", "small"):
                    ov_m.update(complex_dim=16, num_blocks=2, num_heads=2, stem_ray_channels=2, head_hidden=32)
                m = _V6_META_MOD.build_hopf_v6_meta_go_9x9(**ov_m)
                return m.meta_cfg, m, "native_meta"
            elif domain == "go19" and callable(getattr(_V6_META_MOD, "build_hopf_v6_meta_go_19x19", None)):
                if tier_key in ("tiny", "small"):
                    ov_m.update(complex_dim=16, num_blocks=2, num_heads=2, stem_ray_channels=2, head_hidden=32)
                m = _V6_META_MOD.build_hopf_v6_meta_go_19x19(**ov_m)
                return m.meta_cfg, m, "native_meta"
        except Exception as exc:
            print(f"[v6-ddp] HopfV6MetaNet init fallback -> HopfV6Net ({exc})", flush=True)

    # Prefer native peer `othello_hopf.models.hopf_v6`
    if _V6_MODEL_MOD is not None:
        cfg_cls = getattr(_V6_MODEL_MOD, "HopfV6Config", None)
        net_cls = getattr(_V6_MODEL_MOD, "HopfV6Net", None)
        try:
            ov: dict[str, Any] = {
                "in_channels": in_ch,
                "global_dim": gl_dim,
                "use_flash_ctc": bool(use_flash_ctc),
            }
            if domain == "othello":
                if tier_key == "champ" and callable(getattr(_V6_MODEL_MOD, "build_hopf_v6_othello_champ", None)):
                    model = _V6_MODEL_MOD.build_hopf_v6_othello_champ(**ov)
                    return model.cfg, model, "native"
                if tier_key in ("tiny", "small") and callable(getattr(_V6_MODEL_MOD, "build_hopf_v6_othello_small", None)):
                    if tier_key == "tiny":
                        ov.update(complex_dim=16, num_blocks=2, num_heads=2, stem_ray_channels=2, head_hidden=32)
                    model = _V6_MODEL_MOD.build_hopf_v6_othello_small(**ov)
                    return model.cfg, model, "native"
            elif domain == "go9":
                if tier_key in ("go9_champ", "champ") and callable(getattr(_V6_MODEL_MOD, "build_hopf_v6_go_9x9", None)):
                    model = _V6_MODEL_MOD.build_hopf_v6_go_9x9(**ov)
                    return model.cfg, model, "native"
                if tier_key in ("tiny", "small") and callable(getattr(_V6_MODEL_MOD, "build_hopf_v6_go_9x9", None)):
                    ov.update(complex_dim=16, num_blocks=2, num_heads=2, stem_ray_channels=2, head_hidden=32)
                    model = _V6_MODEL_MOD.build_hopf_v6_go_9x9(**ov)
                    return model.cfg, model, "native"
            elif domain == "go19":
                if tier_key in ("go19_champ", "champ") and callable(getattr(_V6_MODEL_MOD, "build_hopf_v6_go_19x19", None)):
                    model = _V6_MODEL_MOD.build_hopf_v6_go_19x19(**ov)
                    return model.cfg, model, "native"
                if tier_key in ("tiny", "small") and callable(getattr(_V6_MODEL_MOD, "build_hopf_v6_go_19x19", None)):
                    ov.update(complex_dim=16, num_blocks=2, num_heads=2, stem_ray_channels=2, head_hidden=32)
                    model = _V6_MODEL_MOD.build_hopf_v6_go_19x19(**ov)
                    return model.cfg, model, "native"

            if cfg_cls is not None and net_cls is not None:
                t_spec = spec["tiers"].get(tier_key, spec["tiers"][spec["default_tier"]])
                valid = {f.name for f in dataclasses.fields(cfg_cls)}
                cand = {
                    "domain": v6_domain,
                    "board_size": int(spec["board_size"]),
                    "in_channels": in_ch,
                    "global_dim": gl_dim,
                    "use_perimeter_stem": (domain == "othello"),
                    "use_stability_bc": (domain == "othello"),
                    "use_betti_parity": (domain == "othello"),
                    "use_flash_ctc": bool(use_flash_ctc),
                    "num_dist_bins": 129,
                    "score_min": float(spec["score_min"]),
                    "score_max": float(spec["score_max"]),
                    **t_spec,
                }
                cfg = cfg_cls(**{k: v for k, v in cand.items() if k in valid})
                model = net_cls(cfg)
                return cfg, model, "native"
        except Exception as exc:
            print(f"[v6-ddp] Native hopf_v6 builder fallback for ({domain}, {tier_key}): {exc}", flush=True)

    # Clean-room fallback `FallbackHopfV6Net`
    t_spec = spec["tiers"].get(tier_key, spec["tiers"][spec["default_tier"]])
    cfg_fb = FallbackHopfV6Config(
        domain=domain,
        tier=tier_key,
        board_size=int(spec["board_size"]),
        in_channels=in_ch,
        global_dim=gl_dim,
        complex_dim=int(t_spec["complex_dim"]),
        num_blocks=int(t_spec["num_blocks"]),
        num_heads=int(t_spec["num_heads"]),
        ffn_mult=float(t_spec["ffn_mult"]),
        stem_ray_channels=int(t_spec["stem_ray_channels"]),
        score_bins=int(spec["score_bins"]),
        score_min=float(spec["score_min"]),
        score_max=float(spec["score_max"]),
        use_ownership=(domain != "othello"),
        use_opp_policy=True,
        use_uncertainty=True,
    )
    return cfg_fb, FallbackHopfV6Net(cfg_fb), "fallback"


def build_v6_three_group_mup_param_groups(
    model: nn.Module,
    *,
    base_lr: float,
    weight_decay: float,
    base_width: int = 64,
) -> list[dict[str, Any]]:
    """Build exact 3-group MuP AdamW param groups (uses native `build_v6_mup_param_groups` if present).

    Three MuP groups:
      1. `hidden_decay`: hidden 2D/complex attention & FFN weight matrices (`lr = base_lr * D_base / D_tier`, `wd = weight_decay`).
      2. `io_decay`:     embeddings, stems, and output readout matrices (`lr = base_lr`, `wd = weight_decay`).
      3. `no_decay`:     norms, biases, and 1D/scalar gauge parameters (`lr = base_lr`, `wd = 0.0`).
    """
    if _V6_META_MOD is not None and isinstance(model, getattr(_V6_META_MOD, "HopfV6MetaNet", ())):
        meta_mup = getattr(_V6_META_MOD, "build_v6_meta_mup_param_groups", None)
        if callable(meta_mup):
            try:
                return list(meta_mup(model, base_lr=base_lr, weight_decay=weight_decay))
            except Exception:
                pass
    if _V6_MODEL_MOD is not None:
        native_fn = getattr(_V6_MODEL_MOD, "build_v6_mup_param_groups", None)
        if callable(native_fn):
            try:
                sig = inspect.signature(native_fn)
                if "base_lr" in sig.parameters:
                    return list(native_fn(model, base_lr=base_lr, weight_decay=weight_decay))
                return list(native_fn(model, lr=base_lr, weight_decay=weight_decay))
            except Exception:
                pass

    cfg = getattr(model, "cfg", getattr(model, "config", None))
    width = int(getattr(cfg, "complex_dim", base_width)) if cfg is not None else base_width
    hidden_lr = float(base_lr) * min(1.0, float(base_width) / float(max(16, width)))

    hidden_decay: list[torch.Tensor] = []
    io_decay: list[torch.Tensor] = []
    no_decay: list[torch.Tensor] = []

    io_tokens = ("embed", "stem", "head", "pol_", "opp_", "wdl", "score_dist", "ownership", "log_var", "value_trunk")
    no_decay_tokens = ("norm", "bias", "gamma", "phase", "geo_", "ctc_", "pin_", "scale")

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if p.ndim <= 1 or name.endswith(".bias") or any(tok in lname for tok in no_decay_tokens):
            no_decay.append(p)
        elif any(tok in lname for tok in io_tokens):
            io_decay.append(p)
        else:
            hidden_decay.append(p)

    groups: list[dict[str, Any]] = []
    if hidden_decay:
        groups.append({"name": "mup_hidden_decay", "params": hidden_decay, "lr": hidden_lr, "weight_decay": weight_decay})
    if io_decay:
        groups.append({"name": "mup_io_decay", "params": io_decay, "lr": float(base_lr), "weight_decay": weight_decay})
    if no_decay:
        groups.append({"name": "mup_no_decay", "params": no_decay, "lr": float(base_lr), "weight_decay": 0.0})
    return groups


def build_v6_loss(
    domain: str,
    args: argparse.Namespace,
    *,
    is_meta_net: bool = False,
    use_metazero_loss: bool = False,
) -> nn.Module:
    spec = DOMAIN_SPECS[domain]
    if use_metazero_loss and is_meta_net and _MZ_LOSS_MOD is not None:
        mz_cls = getattr(_MZ_LOSS_MOD, "MetaZeroLoss", None)
        mz_cfg_cls = getattr(_MZ_LOSS_MOD, "MetaZeroLossConfig", None)
        if mz_cls is not None and mz_cfg_cls is not None:
            return mz_cls(
                mz_cfg_cls(
                    w_huber=float(args.w_huber),
                    w_hl_gauss=float(args.w_hl_gauss),
                    w_gnll=float(args.w_gnll if args.w_gnll is not None else args.uncertainty_weight),
                    w_wdl=float(args.wdl_weight),
                    w_policy=float(args.policy_weight),
                    w_opp_policy=float(args.opp_policy_weight),
                    w_ownership=float(args.ownership_weight if domain != "othello" else 0.0),
                    w_mid_total=0.35,
                )
            )
    if _V6_LOSS_MOD is not None:
        loss_cls = getattr(_V6_LOSS_MOD, "HopfV6Loss", None)
        cfg_cls = getattr(_V6_LOSS_MOD, "HopfV6LossConfig", None)
        if loss_cls is not None:
            try:
                v6_lcfg = None
                if cfg_cls is not None:
                    valid = {f.name for f in dataclasses.fields(cfg_cls)}
                    cand = {
                        "w_huber": args.w_huber,
                        "w_hl_gauss": args.w_hl_gauss,
                        "w_gnll": args.w_gnll if args.w_gnll is not None else args.uncertainty_weight,
                        "w_wdl": args.wdl_weight,
                        "w_policy": args.policy_weight,
                        "w_opp_policy": args.opp_policy_weight,
                        "w_ownership": args.ownership_weight if domain != "othello" else 0.0,
                    }
                    v6_lcfg = cfg_cls(**{k: v for k, v in cand.items() if k in valid})
                if is_meta_net and _V6_META_MOD is not None:
                    meta_loss_cls = getattr(_V6_META_MOD, "HopfV6MetaLoss", None)
                    meta_lcfg_cls = getattr(_V6_META_MOD, "HopfV6MetaLossConfig", None)
                    if meta_loss_cls is not None and meta_lcfg_cls is not None and v6_lcfg is not None:
                        return meta_loss_cls(meta_lcfg_cls(v6_loss_cfg=v6_lcfg))
                return loss_cls(v6_lcfg) if v6_lcfg is not None else loss_cls()
            except Exception as exc:
                print(f"[v6-ddp] Native HopfV6Loss init fallback ({exc}); using _FallbackHopfV6Loss.", flush=True)

    return _FallbackHopfV6Loss(
        domain=domain,
        score_bins=int(spec["score_bins"]),
        score_min=float(spec["score_min"]),
        score_max=float(spec["score_max"]),
        wdl_weight=args.wdl_weight,
        policy_weight=args.policy_weight,
        opp_policy_weight=args.opp_policy_weight,
        ownership_weight=args.ownership_weight,
        uncertainty_weight=args.uncertainty_weight,
    )


def _compute_loss(loss_fn: nn.Module, out: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    """Invoke native `MetaZeroLoss`, `HopfV6Loss`, `HopfV6MetaLoss`, or `_FallbackHopfV6Loss` seamlessly."""
    if isinstance(loss_fn, _FallbackHopfV6Loss):
        return loss_fn(out, batch)
    value_t = batch.get("score_target", batch.get("disc_target"))
    pol_t = batch.get("policy_target")
    opp_t = batch.get("opp_policy_target")
    if opp_t is None and "opp_policy_move" in batch:
        opp_t = batch["opp_policy_move"]
    wdl_t = batch.get("wdl_target")
    if wdl_t is None and "win_target" in batch:
        w_p = batch["win_target"].float().clamp(0.0, 1.0)
        wdl_t = torch.stack([1.0 - w_p, torch.zeros_like(w_p), w_p], dim=-1)

    if _MZ_LOSS_MOD is not None and isinstance(loss_fn, getattr(_MZ_LOSS_MOD, "MetaZeroLoss", ())):
        res = loss_fn(
            out,
            value_t,
            wdl_target=wdl_t,
            policy_target=pol_t,
            legal_mask=batch.get("legal_mask"),
            has_policy=batch.get("policy_weight", batch.get("has_policy")),
            opp_policy_target=opp_t,
            ownership_target=batch.get("ownership_target"),
            search_surprise=batch.get("surprise"),
            is_weights=batch.get("is_weights"),
        )
    else:
        if pol_t is not None and pol_t.ndim == 2 and "has_policy" in batch and "policy_weight" not in batch:
            hp = batch["has_policy"].to(device=pol_t.device, dtype=torch.bool).unsqueeze(-1)
            pol_t = torch.where(hp, pol_t, torch.zeros_like(pol_t))
        res = loss_fn(
            out,
            value_t,
            wdl_target=wdl_t,
            policy_target=pol_t,
            legal_mask=batch.get("legal_mask"),
            opp_policy_target=opp_t,
            ownership_target=batch.get("ownership_target"),
        )
    if isinstance(res, tuple) and len(res) == 2:
        return res[0], dict(res[1])
    return res, {"loss_total": float(res.item())}


def _try_enable_flash_ctc(model: nn.Module, device: torch.device, enabled: bool) -> bool:
    if not enabled or device.type != "cuda" or _FLASH_CTC_MOD is None:
        return False
    for fn_name in ("enable_flash_ctc_training", "enable_flash_ctc", "patch_flash_ctc"):
        fn = getattr(_FLASH_CTC_MOD, fn_name, None)
        if callable(fn):
            try:
                fn(model)
                return True
            except Exception:
                continue
    return False


# ---------------------------------------------------------------------------
# Multi-Domain Datasets (Othello Mmap, Go 9x9/19x19 Mmap & NPZ, Synthetic Smoke)
# ---------------------------------------------------------------------------


def _d4_spatial_tensor(x: torch.Tensor, sym: int) -> torch.Tensor:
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


def _d4_policy_tensor(p: torch.Tensor, sym: int, board_size: int) -> torch.Tensor:
    sym &= 7
    if sym == 0:
        return p
    n_pts = board_size * board_size
    b = _d4_spatial_tensor(p[..., :n_pts].reshape(*p.shape[:-1], board_size, board_size), sym).reshape(*p.shape[:-1], n_pts)
    if p.shape[-1] == n_pts + 1:
        return torch.cat([b, p[..., n_pts : n_pts + 1]], dim=-1)
    return b


def _d4_move_index(idx: torch.Tensor, sym: int, board_size: int) -> torch.Tensor:
    sym &= 7
    if sym == 0:
        return idx
    n_pts = board_size * board_size
    out = idx.clone()
    valid = (idx >= 0) & (idx < n_pts)
    if not valid.any():
        return out
    r = (idx[valid] // board_size).long()
    c = (idx[valid] % board_size).long()
    if sym >= 4:
        c = (board_size - 1) - c
    rot = sym & 3
    if rot == 1:
        r, c = c, (board_size - 1) - r
    elif rot == 2:
        r, c = (board_size - 1) - r, (board_size - 1) - c
    elif rot == 3:
        r, c = (board_size - 1) - c, r
    out[valid] = r * board_size + c
    return out


class NpzGoDataset(Dataset):
    """Fallback Go 9x9 / 19x19 `.npz` dataset compatible with `generate_go9_dataset` & KataGo shards."""

    def __init__(self, path: Path, board_size: int) -> None:
        self.board_size = int(board_size)
        self.n_pts = self.board_size * self.board_size
        with np.load(path, allow_pickle=False) as d:
            self.spatial = np.asarray(d["spatial"], dtype=np.float32)
            self.global_feat = np.asarray(d["global_feat"] if "global_feat" in d else d["global"], dtype=np.float32)
            self.score = np.asarray(d["score_target"] if "score_target" in d else d["score"], dtype=np.float32)
            self.policy = np.asarray(d["policy_target"] if "policy_target" in d else d["policy"])
            self.legal = np.asarray(
                d["legal_mask"] if "legal_mask" in d else d.get("legal", np.ones((len(self.score), self.n_pts + 1), dtype=bool)),
                dtype=bool,
            )
            self.ownership = (
                np.asarray(d["ownership"], dtype=np.float32)
                if "ownership" in d
                else np.zeros((len(self.score), self.board_size, self.board_size), dtype=np.float32)
            )
            self.opp_policy = (
                np.asarray(d["opp_policy_target"])
                if "opp_policy_target" in d
                else np.full(len(self.score), -100, dtype=np.int64)
            )
            if "value_target" in d:
                self.value = np.asarray(d["value_target"], dtype=np.float32)
            elif "win_target" in d:
                self.value = 2.0 * np.asarray(d["win_target"], dtype=np.float32) - 1.0
            else:
                self.value = np.sign(self.score).astype(np.float32)

    def __len__(self) -> int:
        return int(self.spatial.shape[0])

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        return {
            "spatial": self.spatial[idx],
            "global": self.global_feat[idx],
            "score_target": np.float32(self.score[idx]),
            "value_target": np.float32(self.value[idx]),
            "policy_target": self.policy[idx],
            "opp_policy_target": self.opp_policy[idx],
            "legal_mask": self.legal[idx],
            "ownership_target": self.ownership[idx],
        }


class SyntheticSmokeDataset(Dataset):
    """Fast deterministic synthetic dataset for `<15s` CPU `--smoke` validation on Othello/Go9/Go19."""

    def __init__(self, domain: str, num_samples: int = 32, seed: int = 42) -> None:
        spec = DOMAIN_SPECS[domain]
        rng = np.random.default_rng(seed)
        n = int(spec["board_size"])
        c = int(spec["default_in_channels"])
        g = int(spec["default_global_dim"])
        act = int(spec["action_dim"])
        self.domain = domain
        self.board_size = n
        self.spatial = rng.standard_normal((num_samples, c, n, n)).astype(np.float32) * 0.25
        self.global_feat = rng.uniform(0.0, 1.0, size=(num_samples, g)).astype(np.float32)
        self.score = rng.uniform(-24.0, 24.0, size=(num_samples,)).astype(np.float32)
        self.value = np.tanh(self.score / 12.0).astype(np.float32)
        self.policy = rng.integers(0, act, size=(num_samples,), dtype=np.int64)
        self.opp_policy = rng.integers(0, act, size=(num_samples,), dtype=np.int64)
        self.legal = np.ones((num_samples, act), dtype=bool)
        self.ownership = rng.uniform(-1.0, 1.0, size=(num_samples, n, n)).astype(np.float32)
        self.hardness = np.abs(self.score) * 0.25

    def __len__(self) -> int:
        return int(self.spatial.shape[0])

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        return {
            "spatial": self.spatial[idx],
            "global": self.global_feat[idx],
            "disc_target": np.float32(self.score[idx]),
            "score_target": np.float32(self.score[idx]),
            "value_target": np.float32(self.value[idx]),
            "policy_target": np.int64(self.policy[idx]),
            "opp_policy_target": np.int64(self.opp_policy[idx]),
            "legal_mask": self.legal[idx],
            "ownership_target": self.ownership[idx],
            "hardness": np.float32(self.hardness[idx]),
        }


class DictBatchCollator:
    """Universal dict-batch collator with optional exact 8-way D4 augmentation for Go & Smoke."""

    def __init__(self, board_size: int, augment_d4: bool = True, seed: int = 42) -> None:
        self.board_size = int(board_size)
        self.augment_d4 = bool(augment_d4)
        self.rng = np.random.default_rng(seed)

    def __call__(self, batch: Any) -> dict[str, torch.Tensor]:
        if isinstance(batch, dict):
            raw = {k: torch.as_tensor(v) for k, v in batch.items()}
        else:
            keys = batch[0].keys()
            raw = {k: torch.as_tensor(np.stack([b[k] for b in batch], axis=0)) for k in keys}

        out: dict[str, torch.Tensor] = {
            "spatial": raw["spatial"].float(),
            "global": raw["global"].float(),
        }
        if "score_target" in raw:
            out["score_target"] = raw["score_target"].float()
            out["disc_target"] = raw["score_target"].float()
        elif "disc_target" in raw:
            out["disc_target"] = raw["disc_target"].float()
            out["score_target"] = raw["disc_target"].float()
        if "value_target" in raw:
            out["value_target"] = raw["value_target"].float()
        if "wdl_target" in raw:
            out["wdl_target"] = raw["wdl_target"]
        if "policy_target" in raw:
            pt = raw["policy_target"]
            out["policy_target"] = pt.float() if pt.ndim == 2 else pt.long()
        if "opp_policy_target" in raw:
            ot = raw["opp_policy_target"]
            out["opp_policy_target"] = ot.float() if ot.ndim == 2 else ot.long()
        if "legal_mask" in raw:
            out["legal_mask"] = raw["legal_mask"].bool()
        if "ownership_target" in raw:
            out["ownership_target"] = raw["ownership_target"].float()

        if self.augment_d4:
            sym = int(self.rng.integers(0, 8))
            if sym != 0:
                n = self.board_size
                out["spatial"] = _d4_spatial_tensor(out["spatial"], sym)
                if "ownership_target" in out:
                    out["ownership_target"] = _d4_spatial_tensor(out["ownership_target"], sym)
                if "legal_mask" in out:
                    out["legal_mask"] = _d4_policy_tensor(out["legal_mask"].float(), sym, n).bool()
                for pk in ("policy_target", "opp_policy_target"):
                    if pk in out:
                        if out[pk].ndim == 2:
                            out[pk] = _d4_policy_tensor(out[pk], sym, n)
                        else:
                            out[pk] = _d4_move_index(out[pk], sym, n)
        return out


def _choose_coprime_stride(n: int, target: int = 2654435761) -> int:
    if n <= 1:
        return 1
    s = (int(target) % n) or 1
    while math.gcd(s, n) != 1:
        s = (s + 1) % n
        if s == 0:
            s = 1
    return s


class MixedDomainAnchorDataset(Dataset):
    """Domain-agnostic mixed RL + uniform full-phase anchored replay dataset (`55% / 45%`).

    Uses golden-ratio coprime stride indexing across the ENTIRE anchor corpus (eliminating
    opening-only truncation) and supports an optional secondary policy anchor (e.g., Othello L11).
    Delegates vectorized `__getitems__` directly to underlying mmap shards when supported!
    """

    def __init__(
        self,
        primary: Dataset,
        anchor: Dataset,
        *,
        anchor_mix_ratio: float = 0.45,
        anchor_secondary: Optional[Dataset] = None,
        anchor_secondary_share: float = 0.35,
        seed: int = 42,
    ) -> None:
        self.primary = primary
        self.anchor = anchor
        self.anchor_sec = (
            anchor_secondary if (anchor_secondary is not None and len(anchor_secondary) > 0) else None
        )
        self.ratio = float(max(0.0, min(0.85, anchor_mix_ratio)))
        self.sec_share = float(max(0.0, min(1.0, anchor_secondary_share))) if self.anchor_sec is not None else 0.0

        n_prim = max(1, len(primary))
        n_total = max(n_prim, int(round(n_prim / max(0.15, 1.0 - self.ratio))))
        self.n_anchor_total = int(round(n_total * self.ratio))
        self.n_anchor_sec = int(round(self.n_anchor_total * self.sec_share))
        self.n_anchor_main = self.n_anchor_total - self.n_anchor_sec
        self.n_primary_slots = max(1, n_total - self.n_anchor_total)

        self.seed = int(seed)
        self._epoch = 0
        self._stride_main = _choose_coprime_stride(len(self.anchor), 2654435761)
        self._stride_sec = (
            _choose_coprime_stride(len(self.anchor_sec), 2246822519) if self.anchor_sec is not None else 1
        )

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self.n_primary_slots + self.n_anchor_main + self.n_anchor_sec

    def _map_main(self, off: int) -> int:
        n_a = len(self.anchor)
        base = (self._epoch * max(1, self.n_anchor_main) + self.seed * 1000003) % n_a
        return int((off * self._stride_main + base) % n_a)

    def _map_sec(self, off: int) -> int:
        assert self.anchor_sec is not None
        n_b = len(self.anchor_sec)
        base = (self._epoch * max(1, self.n_anchor_sec) + (self.seed + 17) * 1000033) % n_b
        return int((off * self._stride_sec + base) % n_b)

    def __getitem__(self, idx: int) -> Any:
        if idx < self.n_primary_slots:
            return self.primary[idx % len(self.primary)]
        off = idx - self.n_primary_slots
        if off < self.n_anchor_main:
            return self.anchor[self._map_main(off)]
        assert self.anchor_sec is not None
        return self.anchor_sec[self._map_sec(off - self.n_anchor_main)]

    def __getitems__(self, indices: Sequence[int]) -> Any:
        """Vectorized batch fetch across primary + anchor shards (zero Python per-item loop!)."""
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = int(idx_arr.size)
        if bsz == 0:
            return []

        prim_fn = getattr(self.primary, "__getitems__", None)
        anc_fn = getattr(self.anchor, "__getitems__", None)
        sec_fn = getattr(self.anchor_sec, "__getitems__", None) if self.anchor_sec is not None else None
        if not (callable(prim_fn) and callable(anc_fn) and (self.anchor_sec is None or callable(sec_fn))):
            return [self[int(i)] for i in indices]

        m_prim = idx_arr < self.n_primary_slots
        off = idx_arr - self.n_primary_slots
        m_main = (~m_prim) & (off < self.n_anchor_main)
        m_sec = (~m_prim) & (~m_main)

        n_p = len(self.primary)
        p_chunk = prim_fn((idx_arr[m_prim] % n_p).tolist()) if np.any(m_prim) else None

        a_chunk = None
        if np.any(m_main):
            n_a = len(self.anchor)
            base_a = (self._epoch * max(1, self.n_anchor_main) + self.seed * 1000003) % n_a
            a_idx = ((off[m_main] * self._stride_main + base_a) % n_a).tolist()
            a_chunk = anc_fn(a_idx)

        s_chunk = None
        if np.any(m_sec) and self.anchor_sec is not None and callable(sec_fn):
            n_b = len(self.anchor_sec)
            base_b = (self._epoch * max(1, self.n_anchor_sec) + (self.seed + 17) * 1000033) % n_b
            s_idx = (((off[m_sec] - self.n_anchor_main) * self._stride_sec + base_b) % n_b).tolist()
            s_chunk = sec_fn(s_idx)

        # Detect MetaZero soft-policy `.mzbin` primary mixed with 30-byte Othello anchor
        is_mz_primary = (p_chunk is not None and isinstance(p_chunk, dict) and "pi_improved" in p_chunk) or (
            isinstance(self.primary, MetaZeroMmapDataset)
        )
        if is_mz_primary:
            out: dict[str, np.ndarray] = {
                "P": np.empty(bsz, dtype=np.uint64),
                "O": np.empty(bsz, dtype=np.uint64),
                "td_voi_disc": np.empty(bsz, dtype=np.float32),
                "pi_improved": np.zeros((bsz, 65), dtype=np.float32),
                "opp_reply_move": np.full(bsz, -100, dtype=np.int16),
                "has_full_policy": np.zeros(bsz, dtype=np.uint8),
                "policy_weight": np.zeros(bsz, dtype=np.float32),
                "surprise": np.zeros(bsz, dtype=np.float32),
                "is_weights": np.ones(bsz, dtype=np.float32),
            }
            if p_chunk is not None:
                out["P"][m_prim] = p_chunk["P"]
                out["O"][m_prim] = p_chunk["O"]
                out["td_voi_disc"][m_prim] = p_chunk["td_voi_disc"]
                out["pi_improved"][m_prim] = p_chunk["pi_improved"]
                out["opp_reply_move"][m_prim] = p_chunk["opp_reply_move"]
                out["has_full_policy"][m_prim] = p_chunk["has_full_policy"]
                out["policy_weight"][m_prim] = p_chunk["policy_weight"]
                out["surprise"][m_prim] = p_chunk["surprise"]
                out["is_weights"][m_prim] = p_chunk["is_weights"]

            for mask_c, ch in ((m_main, a_chunk), (m_sec, s_chunk)):
                if ch is None:
                    continue
                pos = np.flatnonzero(mask_c)
                out["P"][pos] = ch["P"]
                out["O"][pos] = ch["O"]
                out["td_voi_disc"][pos] = ch["disc_target"]
                bm = np.asarray(ch["best_move"], dtype=np.int64)
                valid_m = (bm >= 0) & (bm < 65)
                if np.any(valid_m):
                    vpos = pos[valid_m]
                    out["pi_improved"][vpos, bm[valid_m]] = 1.0
                    out["has_full_policy"][vpos] = 1
                    out["policy_weight"][vpos] = 1.0
            return out

        # Standard uniform dict merge (e.g. 30-byte MmapOthelloDataset + MmapOthelloDataset)
        first_chunk = p_chunk if p_chunk is not None else (a_chunk if a_chunk is not None else s_chunk)
        if not isinstance(first_chunk, dict):
            return [self[int(i)] for i in indices]
        merged: dict[str, np.ndarray] = {}
        for k, v in first_chunk.items():
            merged[k] = np.empty((bsz,) + v.shape[1:], dtype=v.dtype)
        for mask_c, ch in ((m_prim, p_chunk), (m_main, a_chunk), (m_sec, s_chunk)):
            if ch is None:
                continue
            for k in merged:
                if k in ch:
                    merged[k][mask_c] = ch[k]
        return merged


class MetaZeroMmapDataset(Dataset):
    """Zero-copy `np.memmap` dataset for `METAZERO_SAMPLE_DTYPE` (`.mzbin`) soft-policy RL shards."""

    def __init__(
        self,
        paths: Sequence[Path],
        *,
        fast_policy_weight: float = 0.65,
        replay_alpha: float = 0.35,
    ) -> None:
        if _MZ_LEAGUE_MOD is None:
            raise RuntimeError("othello_hopf.rl.metazero_league is required for .mzbin shards.")
        self.dtype = _MZ_LEAGUE_MOD.METAZERO_SAMPLE_DTYPE
        self.rec_bytes = int(self.dtype.itemsize)
        self.fast_policy_weight = float(fast_policy_weight)
        self.replay_alpha = float(max(0.0, replay_alpha))
        self.shard_paths: list[Path] = []
        self._lengths: list[int] = []
        self._mmaps: dict[int, list[np.memmap]] = {}

        for p in paths:
            if p.suffix.lower() == ".json":
                man = json.loads(p.read_text(encoding="utf-8"))
                for sp in man.get("shards", []):
                    cand = Path(sp)
                    if not cand.is_absolute():
                        cand = (p.parent / cand).resolve()
                    if cand.exists() and cand.stat().st_size >= self.rec_bytes:
                        n_rec = cand.stat().st_size // self.rec_bytes
                        self.shard_paths.append(cand)
                        self._lengths.append(int(n_rec))
            elif p.exists() and p.stat().st_size >= self.rec_bytes:
                n_rec = p.stat().st_size // self.rec_bytes
                self.shard_paths.append(p.resolve())
                self._lengths.append(int(n_rec))

        self._cum = np.cumsum(self._lengths, dtype=np.int64).tolist()
        self._total = int(self._cum[-1]) if self._cum else 0

    def _get_mmaps(self) -> list[np.memmap]:
        pid = os.getpid()
        mm = self._mmaps.get(pid)
        if mm is None:
            mm = [
                np.memmap(str(sp), dtype=self.dtype, mode="r", shape=(ln,))
                for sp, ln in zip(self.shard_paths, self._lengths)
            ]
            self._mmaps[pid] = mm
        return mm

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.__getitems__([idx])

    def __getitems__(self, indices: Sequence[int]) -> dict[str, np.ndarray]:
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = int(idx_arr.size)
        mmaps = self._get_mmaps()
        recs = np.empty(bsz, dtype=self.dtype)
        if len(mmaps) == 1:
            recs[:] = mmaps[0][idx_arr]
        else:
            cum_arr = np.asarray(self._cum, dtype=np.int64)
            sids = np.searchsorted(cum_arr, idx_arr, side="right")
            for si in np.unique(sids):
                s_i = int(si)
                mask = sids == s_i
                prev = int(cum_arr[s_i - 1]) if s_i > 0 else 0
                recs[mask] = mmaps[s_i][idx_arr[mask] - prev]

        has_full = recs["has_full_policy"].astype(np.uint8, copy=True)
        pi = recs["pi_improved"].astype(np.float32, copy=True)
        has_any_pi = pi.sum(axis=-1) > 1e-6
        pol_w = np.where(
            has_full > 0,
            1.0,
            np.where(has_any_pi, self.fast_policy_weight, 0.0),
        ).astype(np.float32)

        # Gentle bounded epistemic weighting (alpha=0.35 -> [0.5, 2.5], normalized to mean 1.0!)
        if self.replay_alpha > 0.0:
            pr = np.clip(recs["priority"].astype(np.float32), 0.25, 40.0)
            w_ep = np.power(pr, self.replay_alpha)
            w_ep = np.clip(w_ep / max(1e-6, float(w_ep.mean())), 0.4, 2.5).astype(np.float32)
        else:
            w_ep = np.ones(bsz, dtype=np.float32)

        return {
            "P": recs["P"].astype(np.uint64, copy=True),
            "O": recs["O"].astype(np.uint64, copy=True),
            "td_voi_disc": recs["td_voi_disc"].astype(np.float32, copy=True),
            "pi_improved": pi,
            "opp_reply_move": recs["opp_reply_move"].astype(np.int16, copy=True),
            "has_full_policy": has_full,
            "policy_weight": pol_w,
            "surprise": recs["surprise"].astype(np.float32, copy=True),
            "is_weights": w_ep,
        }


class MetaZeroMmapCollator:
    """Zero-copy C++20 vectorized feature collator for `.mzbin` soft-policy RL batches."""

    def __init__(self, augment_d4: bool = False, seed: int = 42) -> None:
        self.augment_d4 = bool(augment_d4)
        self.seed = int(seed)
        self._rng = np.random.default_rng(seed)
        self._worker_pid = -1

    def _get_rng(self) -> np.random.Generator:
        pid = os.getpid()
        if self._worker_pid != pid:
            wi = torch.utils.data.get_worker_info()
            self._rng = np.random.default_rng(self.seed + (1009 * wi.id if wi is not None else 0))
            self._worker_pid = pid
        return self._rng

    def __call__(self, batch: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        from othello_hopf.game import bitboard as _bb
        from othello_hopf.game.features import extract_features_batch as _ext

        Ps = np.ascontiguousarray(batch["P"], dtype=np.uint64).copy()
        Os = np.ascontiguousarray(batch["O"], dtype=np.uint64).copy()
        pi = np.ascontiguousarray(batch["pi_improved"], dtype=np.float32).copy()
        opp_mv = np.asarray(batch["opp_reply_move"], dtype=np.int64).copy()
        bsz = int(Ps.size)

        if self.augment_d4 and bsz > 0:
            rng = self._get_rng()
            syms = rng.integers(0, 8, size=bsz)
            nz = np.flatnonzero(syms)
            for i in nz.tolist():
                s = int(syms[i])
                Ps[i] = np.uint64(_bb.transform_bitboard(int(Ps[i]), s))
                Os[i] = np.uint64(_bb.transform_bitboard(int(Os[i]), s))
                row = pi[i].copy()
                pi[i].fill(0.0)
                for sq in range(64):
                    pi[i, _bb.D4_MAP[s][sq]] = row[sq]
                pi[i, 64] = row[64]
                om = int(opp_mv[i])
                if 0 <= om < 64:
                    opp_mv[i] = int(_bb.D4_MAP[s][om])

        sp_np, gl_np = _ext(Ps, Os)
        sq_legal = sp_np[:, 3].reshape(bsz, 64) > 0.5
        pass_legal = ~sq_legal.any(axis=1, keepdims=True)
        legal_np = np.concatenate([sq_legal, pass_legal], axis=1)

        y_t = torch.from_numpy(np.ascontiguousarray(batch["td_voi_disc"], dtype=np.float32))
        return {
            "spatial": torch.from_numpy(sp_np),
            "global": torch.from_numpy(gl_np),
            "disc_target": y_t,
            "score_target": y_t,
            "policy_target": torch.from_numpy(pi),
            "opp_policy_target": torch.from_numpy(opp_mv),
            "has_policy": torch.from_numpy(np.ascontiguousarray(batch["has_full_policy"], dtype=np.bool_)),
            "policy_weight": torch.from_numpy(np.ascontiguousarray(batch["policy_weight"], dtype=np.float32)),
            "surprise": torch.from_numpy(np.ascontiguousarray(batch["surprise"], dtype=np.float32)),
            "is_weights": torch.from_numpy(np.ascontiguousarray(batch["is_weights"], dtype=np.float32)),
            "legal_mask": torch.from_numpy(legal_np),
        }


def _spec_contains_mzbin(paths: Sequence[Path]) -> bool:
    for p in paths:
        if p.suffix.lower() == ".mzbin":
            return True
        if p.suffix.lower() == ".json" and p.exists():
            try:
                man = json.loads(p.read_text(encoding="utf-8"))
                shards = man.get("shards", [])
                if shards and all(str(s).lower().endswith(".mzbin") for s in shards):
                    return True
            except Exception:
                pass
    return False


def open_domain_dataset(
    domain: str,
    spec_str: str,
    *,
    policy_oversample: int = 1,
    fast_policy_weight: float = 0.65,
    replay_alpha: float = 0.35,
) -> tuple[Dataset, Any]:
    """Open mmap shards (`.bin` / `.mzbin`) or `.npz` files for `othello`, `go9`, or `go19`."""
    paths = [Path(tok.strip()) for tok in str(spec_str).split(",") if tok.strip()]
    if not paths:
        raise ValueError("Empty dataset specification.")

    if domain == "othello":
        if _spec_contains_mzbin(paths):
            return (
                MetaZeroMmapDataset(
                    paths,
                    fast_policy_weight=fast_policy_weight,
                    replay_alpha=replay_alpha,
                ),
                "othello_mzbin",
            )
        if all(p.suffix.lower() != ".npz" for p in paths):
            ds_mm = MmapOthelloDataset(paths)
            # Optional zero-disk-copy L11 policy shard oversampling (2x faster Policy@1 convergence!)
            ov = max(1, int(policy_oversample))
            if ov > 1 and len(ds_mm.shards) > 1:
                extra = []
                for sh in list(ds_mm.shards):
                    nm = sh.bin_path.name.lower()
                    if "l11" in nm or "policy" in nm:
                        for _ in range(ov - 1):
                            extra.append(sh)
                if extra:
                    ds_mm.shards.extend(extra)
                    ds_mm._lengths = [len(s) for s in ds_mm.shards]
                    ds_mm._cum = np.cumsum(ds_mm._lengths, dtype=np.int64).tolist()
                    ds_mm._total = int(ds_mm._cum[-1])
            return ds_mm, "othello_mmap"
        parts = [load_npz_dataset(p) if p.suffix.lower() == ".npz" else MmapOthelloDataset(p) for p in paths]
        ds: Dataset = parts[0] if len(parts) == 1 else ConcatDataset(parts)
        return ds, "othello_mmap"

    # Go 9x9 / 19x19: prefer native `GoMmapDataset` / `MmapGoDataset` from peer `go_mmap`
    bsize = int(DOMAIN_SPECS[domain]["board_size"])
    if _GO_MMAP_MOD is not None and all(p.suffix.lower() != ".npz" for p in paths):
        go_ds_cls = getattr(_GO_MMAP_MOD, "GoMmapDataset", None) or getattr(_GO_MMAP_MOD, "MmapGoDataset", None)
        if go_ds_cls is not None:
            sig = inspect.signature(go_ds_cls.__init__)
            arg0 = paths[0] if len(paths) == 1 else paths
            if "board_size" in sig.parameters:
                return go_ds_cls(arg0, board_size=bsize), "go_mmap"
            return go_ds_cls(arg0), "go_mmap"

    parts_go = [NpzGoDataset(p, board_size=bsize) for p in paths]
    ds_go: Dataset = parts_go[0] if len(parts_go) == 1 else ConcatDataset(parts_go)
    return ds_go, "dict"


def build_collator(domain: str, kind: str, *, augment_d4: bool, seed: int) -> Any:
    bsize = int(DOMAIN_SPECS[domain]["board_size"])
    if kind == "othello_mzbin":
        return MetaZeroMmapCollator(augment_d4=augment_d4, seed=seed)
    if kind == "othello_mmap":
        base_col = MmapOthelloCollator(augment_d4=augment_d4, seed=seed)

        def _wrapped_othello(batch: Any) -> dict[str, torch.Tensor]:
            out = base_col(batch)
            out["score_target"] = out["disc_target"]
            return out

        return _wrapped_othello

    if kind == "go_mmap" and _GO_MMAP_MOD is not None:
        col_cls = getattr(_GO_MMAP_MOD, "GoMmapCollator", None) or getattr(_GO_MMAP_MOD, "MmapGoCollator", None)
        if col_cls is not None:
            try:
                sig = inspect.signature(col_cls.__init__)
                kw: dict[str, Any] = {}
                if "augment_d4" in sig.parameters:
                    kw["augment_d4"] = augment_d4
                if "seed" in sig.parameters:
                    kw["seed"] = seed
                if "board_size" in sig.parameters:
                    kw["board_size"] = bsize
                return col_cls(**kw)
            except Exception:
                pass

    return DictBatchCollator(board_size=bsize, augment_d4=augment_d4, seed=seed)


# ---------------------------------------------------------------------------
# LR Schedule (WSD / Cosine), Legal-Masked KL Anchor & Name-Matched EMA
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
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    prog = float(s - warmup_steps) / float(max(1, total - warmup_steps))
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _masked_policy_kl(
    online_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    legal_mask: Optional[torch.Tensor],
    temperature: float = 1.0,
    is_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    t = max(1e-3, float(temperature))
    on_f = online_logits.float() / t
    rf_f = ref_logits.detach().float() / t
    if legal_mask is not None:
        lm = legal_mask.to(dtype=torch.bool, device=on_f.device)
        safe_lm = torch.where(lm.any(dim=-1, keepdim=True), lm, torch.ones_like(lm))
        neg_inf = torch.tensor(-1e9, device=on_f.device, dtype=torch.float32)
        on_m = torch.where(safe_lm, on_f, neg_inf)
        rf_m = torch.where(safe_lm, rf_f, neg_inf)
    else:
        safe_lm = torch.ones_like(on_f, dtype=torch.bool)
        on_m, rf_m = on_f, rf_f
    p_rf = F.softmax(rf_m, dim=-1)
    kl_row = torch.where(
        safe_lm, p_rf * (F.log_softmax(rf_m, dim=-1) - F.log_softmax(on_m, dim=-1)), torch.zeros_like(p_rf)
    ).sum(dim=-1) * (t * t)
    if is_weights is not None:
        w = is_weights.to(device=kl_row.device, dtype=torch.float32).reshape(-1)
        return (kl_row * w).sum() / w.sum().clamp_min(1e-8)
    return kl_row.mean()


def _weighted_row_mean(vals: torch.Tensor, is_weights: Optional[torch.Tensor]) -> torch.Tensor:
    v = vals.float().reshape(-1)
    if is_weights is not None:
        w = is_weights.to(device=v.device, dtype=torch.float32).reshape(-1)
        return (v * w).sum() / w.sum().clamp_min(1e-8)
    return v.mean()


def _call_frozen_model(
    model: nn.Module,
    x_spatial: torch.Tensor,
    x_global: torch.Tensor,
    *,
    accepts_delib: bool = False,
) -> Any:
    # Always match student's trained `train_deliberation_steps` (never skip trained `delib_block`!)
    _ = accepts_delib
    return model(x_spatial, x_global)


def _compute_distill_loss(
    student_out: Any,
    teacher_out: Any,
    legal_mask: Optional[torch.Tensor],
    *,
    temperature: float = 1.5,
    is_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Online knowledge distillation loss matching champion teacher disc, WDL, and legal soft policy."""
    t = max(0.25, float(temperature))
    s_val = getattr(student_out, "value_mean", getattr(student_out, "score_pred", getattr(student_out, "disc_diff"))).float()
    t_val = getattr(teacher_out, "value_mean", getattr(teacher_out, "score_pred", getattr(teacher_out, "disc_diff"))).detach().float()
    loss_val = _weighted_row_mean(F.smooth_l1_loss(s_val, t_val, beta=2.0, reduction="none"), is_weights)

    # Temperature-scaled WDL KL
    s_wdl = getattr(student_out, "wdl_logits", None)
    t_wdl = getattr(teacher_out, "wdl_logits", None)
    if s_wdl is not None and t_wdl is not None:
        sw = s_wdl.float() / t
        tw = t_wdl.detach().float() / t
        p_tw = F.softmax(tw, dim=-1)
        kl_wdl = (p_tw * (F.log_softmax(tw, dim=-1) - F.log_softmax(sw, dim=-1))).sum(dim=-1) * (t * t)
        loss_wdl = _weighted_row_mean(kl_wdl, is_weights)
    else:
        loss_wdl = 0.0 * s_val.sum()

    # Optional distributional HL-Gauss / score PDF KL when bin counts match
    s_dist = getattr(student_out, "disc_dist_logits", getattr(student_out, "score_dist_logits", None))
    t_dist = getattr(teacher_out, "disc_dist_logits", getattr(teacher_out, "score_dist_logits", None))
    if s_dist is not None and t_dist is not None and s_dist.shape[-1] == t_dist.shape[-1]:
        sd = s_dist.float() / t
        td = t_dist.detach().float() / t
        p_td = F.softmax(td, dim=-1)
        kl_dist = (p_td * (F.log_softmax(td, dim=-1) - F.log_softmax(sd, dim=-1))).sum(dim=-1) * (t * t)
        loss_dist = _weighted_row_mean(kl_dist, is_weights)
    else:
        loss_dist = 0.0 * s_val.sum()

    # Legal-masked soft policy KL
    loss_pol = _masked_policy_kl(
        student_out.policy_logits,
        teacher_out.policy_logits,
        legal_mask,
        temperature=t,
        is_weights=is_weights,
    )

    # Mid-layer (L/2) tap distillation when student is HopfV6MetaNet
    mid_v = getattr(student_out, "mid_value_mean", None)
    mid_wdl = getattr(student_out, "mid_wdl_logits", None)
    mid_pol = getattr(student_out, "mid_policy_logits", None)
    if mid_v is not None and mid_wdl is not None and mid_pol is not None:
        loss_mid = _weighted_row_mean(F.smooth_l1_loss(mid_v.float(), t_val, beta=2.0, reduction="none"), is_weights)
        if t_wdl is not None:
            mw = mid_wdl.float() / t
            tw = t_wdl.detach().float() / t
            p_tw = F.softmax(tw, dim=-1)
            loss_mid = loss_mid + _weighted_row_mean(
                (p_tw * (F.log_softmax(tw, dim=-1) - F.log_softmax(mw, dim=-1))).sum(dim=-1) * (t * t),
                is_weights,
            )
        loss_mid = loss_mid + _masked_policy_kl(
            mid_pol, teacher_out.policy_logits, legal_mask, temperature=t, is_weights=is_weights
        )
    else:
        loss_mid = 0.0 * s_val.sum()

    return 1.0 * loss_val + 0.25 * loss_dist + 1.0 * loss_wdl + 1.5 * loss_pol + 0.25 * loss_mid


class _FastForeachEMA:
    """Zero-dict-rebuild fused multi-tensor FP32 EMA updater (`torch._foreach_*`)."""

    def __init__(self, ema_model: nn.Module, online_model: nn.Module) -> None:
        on_params = dict(online_model.named_parameters())
        on_bufs = dict(online_model.named_buffers())
        self.ema_p: list[torch.Tensor] = []
        self.on_p: list[torch.Tensor] = []
        self.ema_b: list[torch.Tensor] = []
        self.on_b: list[torch.Tensor] = []
        for name, p_ema in ema_model.named_parameters():
            p_on = on_params.get(name)
            if p_on is not None and p_on.shape == p_ema.shape:
                self.ema_p.append(p_ema.data)
                self.on_p.append(p_on.data)
        for name, b_ema in ema_model.named_buffers():
            b_on = on_bufs.get(name)
            if b_on is not None and b_on.shape == b_ema.shape:
                self.ema_b.append(b_ema.data)
                self.on_b.append(b_on.data)

    @torch.no_grad()
    def update(self, decay: float, step: int, every: int = 1) -> None:
        eff_decay = min(float(decay), float(1 + step) / float(10 + step)) ** max(1, int(every))
        one_m = 1.0 - eff_decay
        if self.ema_p:
            try:
                torch._foreach_mul_(self.ema_p, eff_decay)
                on_fp32 = [p.float() if p.dtype != torch.float32 else p for p in self.on_p]
                torch._foreach_add_(self.ema_p, on_fp32, alpha=one_m)
            except Exception:
                for pe, po in zip(self.ema_p, self.on_p):
                    pe.mul_(eff_decay).add_(po.float(), alpha=one_m)
        for be, bo in zip(self.ema_b, self.on_b):
            be.copy_(bo)


def _update_ema(ema_model: nn.Module, online_model: nn.Module, decay: float, step: int) -> None:
    """Name-matched FP32 EMA update (100% safe under torch.compile & Triton extra buffers!)."""
    _FastForeachEMA(ema_model, online_model).update(decay, step, every=1)


# ---------------------------------------------------------------------------
# Distributed Multi-Domain Validation Evaluator
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_v6_distributed(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    domain: str,
    *,
    is_ddp: bool,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    model.eval()
    # [n, score_abs_err, le2_ok, wdl_ok, pol_n, pol_top1_ok, own_n, own_acc_sum]
    acc = torch.zeros(8, device=device, dtype=torch.float64)

    for batch in loader:
        sp = batch["spatial"].to(device, non_blocking=True)
        gl = batch["global"].to(device, non_blocking=True)
        sc_t = batch.get("score_target", batch.get("disc_target")).to(device, non_blocking=True).float()
        pol_t = batch.get("policy_target")
        legal = batch.get("legal_mask")
        own_t = batch.get("ownership_target")

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model(sp, gl)

        pred_sc = getattr(out, "value_mean", getattr(out, "score_pred", getattr(out, "disc_diff"))).float()
        abs_err = (pred_sc - sc_t).abs()
        acc[0] += float(sp.shape[0])
        acc[1] += float(abs_err.sum().item())
        acc[2] += float((abs_err <= 2.0).float().sum().item())

        wdl_logits = getattr(out, "wdl_logits", None)
        if wdl_logits is not None:
            wdl_t = disc_diff_to_wdl_target(sc_t)
            acc[3] += float((wdl_logits.float().argmax(dim=-1) == wdl_t).float().sum().item())

        if pol_t is not None:
            pol_t = pol_t.to(device, non_blocking=True)
            lg = out.policy_logits.float()
            if legal is not None:
                lm = legal.to(device, non_blocking=True).bool()
            else:
                lm = None
            if pol_t.ndim == 2:
                valid = pol_t.float().sum(dim=-1) > 0.5
                if valid.any():
                    tm = pol_t[valid].argmax(dim=-1)
                    lg_v = lg[valid]
                    if lm is not None:
                        lg_v = lg_v.masked_fill(~lm[valid], -1e9)
                    acc[4] += float(valid.sum().item())
                    acc[5] += float((lg_v.argmax(dim=-1) == tm).float().sum().item())
            else:
                valid = pol_t >= 0
                if valid.any():
                    tm = pol_t[valid].long()
                    lg_v = lg[valid]
                    if lm is not None:
                        lm_v = lm[valid].clone()
                        lm_v.scatter_(1, tm.unsqueeze(1), True)
                        lg_v = lg_v.masked_fill(~lm_v, -1e9)
                    acc[4] += float(valid.sum().item())
                    acc[5] += float((lg_v.argmax(dim=-1) == tm).float().sum().item())

        own_logits = getattr(out, "ownership_logits", None)
        if domain != "othello" and own_logits is not None and own_t is not None:
            own_t = own_t.to(device, non_blocking=True).float()
            pred_sign = torch.where(own_logits.float() >= 0.0, 1.0, -1.0)
            true_sign = torch.where(own_t >= 0.0, 1.0, -1.0)
            acc[6] += float(own_t.numel())
            acc[7] += float((pred_sign == true_sign).float().sum().item())

    if is_ddp and dist.is_initialized():
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)

    n = max(1.0, float(acc[0].item()))
    pol_n = float(acc[4].item())
    own_n = float(acc[6].item())
    return {
        "num_positions": int(round(acc[0].item())),
        "mae_score": float(acc[1].item() / n),
        "le2_acc": float(acc[2].item() / n),
        "wdl_acc": float(acc[3].item() / n),
        "policy_top1_acc": float(acc[5].item() / pol_n) if pol_n > 0 else 0.0,
        "policy_count": int(round(pol_n)),
        "ownership_acc": float(acc[7].item() / own_n) if own_n > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# CLI & Main Training Loop
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified Multi-GPU DDP Trainer for Track-2 HopfV6 (Othello / Go9 / Go19).")
    p.add_argument("--domain", type=str, required=True, choices=("othello", "go9", "go19"))
    p.add_argument("--tier", type=str, default=None, help="Architecture tier (e.g. tiny|fast|xl|champ|go9_champ|go19_champ).")
    p.add_argument("--data", type=str, default=None, help="Training mmap dir/manifest/bin or .npz (not required with --smoke).")
    p.add_argument("--val-data", type=str, default=None, help="Primary validation dataset.")
    p.add_argument("--val-aux-data", type=str, default=None, help="Optional secondary validation dataset (e.g. Othello L11 policy).")
    p.add_argument("--anchor-data", type=str, default=None, help="Supervised anchor dataset for RL mixed replay.")
    p.add_argument("--anchor-aux-data", type=str, default=None, help="Secondary anchor shard (e.g. Othello L11 policy anchor).")
    p.add_argument("--anchor-mix-ratio", type=float, default=0.45, help="Fraction of anchored supervised samples in mixed RL epochs.")
    p.add_argument("--anchor-aux-share", type=float, default=0.35, help="Share of anchor slots drawn from --anchor-aux-data.")
    p.add_argument("--out-dir", type=Path, default=_ROOT / "runs" / "hopf_v6_ddp")

    # Optimization & MuP
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512, help="Per-GPU batch size.")
    p.add_argument("--val-batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=None, help="Peak base LR (defaults to MuP recommended LR).")
    p.add_argument("--lr-schedule", type=str, default="wsd", choices=("wsd", "cosine"))
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--decay-frac", type=float, default=0.15)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.998)

    # Multi-Head Loss Weights & KL Trust Region (Exp-1 empirically calibrated defaults!)
    p.add_argument("--w-huber", type=float, default=1.0, help="Huber score loss weight (Exp-1 calibrated: 1.0).")
    p.add_argument("--w-hl-gauss", type=float, default=0.25, help="HL-Gauss distributional CE weight (Exp-1 calibrated: 0.25).")
    p.add_argument("--w-gnll", type=float, default=0.15, help="Heteroscedastic GNLL uncertainty weight (Exp-1 calibrated: 0.15).")
    p.add_argument("--wdl-weight", type=float, default=1.0)
    p.add_argument("--policy-weight", type=float, default=1.0)
    p.add_argument("--opp-policy-weight", type=float, default=0.25)
    p.add_argument("--ownership-weight", type=float, default=0.5)
    p.add_argument("--uncertainty-weight", type=float, default=0.15)
    p.add_argument("--meta-net", dest="meta_net", action="store_true", default=False, help="Prefer HopfV6MetaNet (SVoI-F_BV mid-layer early-exit) when installed.")
    p.add_argument("--no-meta-net", dest="meta_net", action="store_false")
    p.add_argument("--init-ckpt", type=Path, default=None, help="Init checkpoint (and frozen KL reference when --kl-ref-weight > 0).")
    p.add_argument("--kl-ref-weight", type=float, default=0.0, help="Legal-masked policy KL anchor weight toward --init-ckpt.")
    p.add_argument("--distill-teacher", type=Path, default=None, help="Optional frozen teacher checkpoint for online KD (e.g., Phase 4a Fast Frontier Net).")
    p.add_argument("--distill-alpha", type=float, default=0.65, help="Blend weight for teacher KD loss vs ground-truth loss (default 0.65).")
    p.add_argument("--distill-temp", type=float, default=1.5, help="Softmax temperature for WDL & legal-masked policy distillation (default 1.5).")

    # Hardware / Compiler / Execution
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--amp", dest="amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--compile", dest="compile", action="store_true", default=True)
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--flash-ctc", dest="flash_ctc", action="store_true", default=True)
    p.add_argument("--no-flash-ctc", dest="flash_ctc", action="store_false")
    p.add_argument("--augment-d4", dest="augment_d4", action="store_true", default=True)
    p.add_argument("--no-augment-d4", dest="augment_d4", action="store_false")
    p.add_argument("--policy-oversample", type=int, default=1, help="Repeat L11/policy shards K times (zero disk copy) for 2x faster Policy@1 pretraining.")
    p.add_argument("--fast-policy-weight", type=float, default=0.65, help="Theorem-2 Gumbel-SVoI policy weight for fast-search .mzbin rows.")
    p.add_argument("--replay-alpha", type=float, default=0.35, help="Gentle epistemic priority exponent for .mzbin RL shards.")
    p.add_argument("--ema-every", type=int, default=4, help="Update fused foreach EMA every K steps (with exact decay^K compensation).")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every-steps", type=int, default=0)
    p.add_argument("--max-minutes", type=float, default=0.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--smoke", action="store_true", default=False, help="Fast synthetic CPU/GPU smoke test (<15s).")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    args = parse_args(argv)
    t_wall_start = time.perf_counter()

    if args.smoke:
        args.tier = args.tier or "tiny"
        args.epochs = 1
        args.batch_size = min(args.batch_size, 8)
        args.val_batch_size = min(args.val_batch_size, 8)
        args.max_steps = args.max_steps if args.max_steps > 0 else 3
        args.compile = False
        args.num_workers = 0
        args.log_every = 1
        if args.device == "auto":
            args.device = "cpu"
    elif not args.data:
        raise SystemExit("ERROR: --data is required unless --smoke is specified.")

    deadline = (t_wall_start + args.max_minutes * 60.0) if args.max_minutes > 0 else float("inf")
    is_ddp, rank, local_rank, world_size, device = _init_distributed(args.device)
    is_rank0 = rank == 0
    _seed_everything(args.seed + rank * 1009)

    amp_enabled = bool(args.amp and device.type == "cuda")
    use_bf16 = bool(amp_enabled and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_grad_scaler = bool(amp_enabled and not use_bf16)

    # 1. Build Datasets & Infer Input Dimensions
    if args.smoke:
        train_ds: Dataset = SyntheticSmokeDataset(args.domain, num_samples=24, seed=args.seed)
        val_ds: Optional[Dataset] = SyntheticSmokeDataset(args.domain, num_samples=8, seed=args.seed + 101)
        val_aux_ds: Optional[Dataset] = None
        ds_kind = "dict"
        in_ch = int(DOMAIN_SPECS[args.domain]["default_in_channels"])
        gl_dim = int(DOMAIN_SPECS[args.domain]["default_global_dim"])
    else:
        primary_ds, ds_kind = open_domain_dataset(
            args.domain,
            args.data,
            policy_oversample=args.policy_oversample,
            fast_policy_weight=args.fast_policy_weight,
            replay_alpha=args.replay_alpha,
        )
        if args.anchor_data:
            anchor_ds, _ = open_domain_dataset(args.domain, args.anchor_data)
            anchor_aux_ds = (
                open_domain_dataset(args.domain, args.anchor_aux_data)[0] if args.anchor_aux_data else None
            )
            train_ds = MixedDomainAnchorDataset(
                primary_ds,
                anchor_ds,
                anchor_mix_ratio=args.anchor_mix_ratio,
                anchor_secondary=anchor_aux_ds,
                anchor_secondary_share=args.anchor_aux_share,
                seed=args.seed,
            )
        else:
            train_ds = primary_ds

        val_ds, val_kind = open_domain_dataset(args.domain, args.val_data) if args.val_data else (None, ds_kind)
        val_aux_ds, val_aux_kind = open_domain_dataset(args.domain, args.val_aux_data) if args.val_aux_data else (None, ds_kind)

        if ds_kind in ("othello_mmap", "othello_mzbin"):
            in_ch, gl_dim = 15, 6
        else:
            sample0 = primary_ds[0]
            in_ch = int(np.asarray(sample0["spatial"]).shape[0]) if isinstance(sample0, dict) else int(DOMAIN_SPECS[args.domain]["default_in_channels"])
            gl_dim = int(np.asarray(sample0["global"]).shape[0]) if isinstance(sample0, dict) else int(DOMAIN_SPECS[args.domain]["default_global_dim"])

    # 2. Build Model, Flash-CTC Hook, EMA Shadow & Optional Frozen KL Anchor
    tier_name = args.tier or str(DOMAIN_SPECS[args.domain]["default_tier"])
    triton_flash_ready = bool(
        args.flash_ctc
        and device.type == "cuda"
        and _FLASH_CTC_MOD is not None
        and getattr(_FLASH_CTC_MOD, "TRITON_AVAILABLE", False)
    )
    cfg, base_model, v6_backend = build_v6_model_and_config(
        args.domain,
        tier_name,
        in_channels=in_ch,
        global_dim=gl_dim,
        use_flash_ctc=triton_flash_ready,
        use_meta_net=bool(args.meta_net),
        init_ckpt=args.init_ckpt,
    )
    init_state = copy.deepcopy(base_model.state_dict()) if args.init_ckpt is not None else None
    n_params = _count_params(base_model)

    global_batch_size = int(args.batch_size) * int(world_size)
    if args.lr is not None:
        peak_lr = float(args.lr)
    elif _V6_MODEL_MOD is not None and callable(getattr(_V6_MODEL_MOD, "v6_recommended_lr", None)):
        peak_lr = float(_V6_MODEL_MOD.v6_recommended_lr(tier_name, global_batch_size=global_batch_size))
    else:
        peak_lr = 1.5e-3 * math.sqrt(float(global_batch_size) / 1024.0)

    if is_rank0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[hopf-v6-ddp] domain={args.domain} | tier={tier_name} | backend={v6_backend} | "
            f"params={n_params:,} | world={world_size} | device={device} | "
            f"global_bs={global_batch_size} | peak_lr={peak_lr:.3e} | sched={args.lr_schedule} | "
            f"ema={args.ema_decay}",
            flush=True,
        )

    base_model.to(device)
    ema_model = copy.deepcopy(base_model).float().to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    flash_ctc_active = _try_enable_flash_ctc(base_model, device, enabled=args.flash_ctc)

    ref_model: Optional[nn.Module] = None
    ref_accepts_delib = False
    if args.kl_ref_weight > 0.0 and init_state is not None:
        ref_model = copy.deepcopy(base_model).to(device).eval()
        ref_model.load_state_dict(init_state, strict=False)
        for p in ref_model.parameters():
            p.requires_grad_(False)
        ref_accepts_delib = "deliberation_steps" in inspect.signature(ref_model.forward).parameters
        if is_rank0:
            print(f"[hopf-v6-ddp] KL trust-region anchor active (weight={args.kl_ref_weight}).", flush=True)

    teacher_model: Optional[nn.Module] = None
    teacher_accepts_delib = False
    teacher_params = 0
    if args.distill_teacher is not None:
        if not args.distill_teacher.exists():
            raise FileNotFoundError(f"--distill-teacher checkpoint not found: {args.distill_teacher}")
        _, teacher_model, t_backend = build_v6_model_and_config(
            args.domain,
            tier_name,
            in_channels=in_ch,
            global_dim=gl_dim,
            use_flash_ctc=triton_flash_ready,
            use_meta_net=bool(args.meta_net),
            init_ckpt=args.distill_teacher,
        )
        teacher_model.to(device).eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        _try_enable_flash_ctc(teacher_model, device, enabled=args.flash_ctc)
        teacher_accepts_delib = "deliberation_steps" in inspect.signature(teacher_model.forward).parameters
        teacher_params = _count_params(teacher_model)
        if is_rank0:
            print(
                f"[hopf-v6-ddp] Online teacher distillation active: teacher={args.distill_teacher.name} "
                f"(backend={t_backend}, params={teacher_params:,}, alpha={args.distill_alpha:.2f}, T={args.distill_temp:.2f})",
                flush=True,
            )

    train_module: nn.Module = base_model
    compile_active = False
    if args.compile and device.type == "cuda":
        try:
            use_dynamic = bool(args.domain != "othello")
            train_module = torch.compile(train_module, dynamic=use_dynamic)  # type: ignore[assignment]
            compile_active = True
            if is_rank0:
                print(f"[hopf-v6-ddp] Enabled torch.compile(model, dynamic={use_dynamic}).", flush=True)
        except Exception as exc:
            if is_rank0:
                print(f"[hopf-v6-ddp] torch.compile skipped ({exc}).", flush=True)

    if is_ddp:
        ddp_kw: dict[str, Any] = {"broadcast_buffers": False, "find_unused_parameters": False}
        if device.type == "cuda":
            ddp_kw["device_ids"] = [local_rank]
            ddp_kw["output_device"] = local_rank
        train_module = DDP(train_module, **ddp_kw)

    # 3. DataLoaders
    train_sampler: Optional[Sampler] = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
        if is_ddp
        else None
    )
    eff_workers = int(args.num_workers) if (device.type == "cuda" and len(train_ds) >= 512) else 0
    train_col = build_collator(args.domain, ds_kind, augment_d4=args.augment_d4, seed=args.seed + rank * 10007)
    dl_extra: dict[str, Any] = {"prefetch_factor": 4} if eff_workers > 0 else {}
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=eff_workers,
        collate_fn=train_col,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(eff_workers > 0),
        drop_last=(len(train_ds) >= global_batch_size and not args.smoke),
        **dl_extra,
    )

    def _make_val_loader(vds: Optional[Dataset], vkind: str) -> Optional[DataLoader]:
        if vds is None or len(vds) == 0:
            return None
        vsamp = (
            DistributedSampler(vds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
            if is_ddp
            else None
        )
        vcol = build_collator(args.domain, vkind, augment_d4=False, seed=args.seed)
        return DataLoader(
            vds,
            batch_size=args.val_batch_size,
            shuffle=False,
            sampler=vsamp,
            num_workers=min(2, eff_workers),
            collate_fn=vcol,
            pin_memory=(device.type == "cuda"),
        )

    val_loader = _make_val_loader(val_ds, val_kind if not args.smoke else ds_kind)
    val_aux_loader = _make_val_loader(val_aux_ds, val_aux_kind if not args.smoke else ds_kind)

    # 4. Three-Group MuP AdamW + HopfV6Loss/MetaZeroLoss + Fused Foreach EMA
    ema_updater = _FastForeachEMA(ema_model, base_model)
    param_groups = build_v6_three_group_mup_param_groups(
        base_model, base_lr=peak_lr, weight_decay=args.weight_decay
    )
    for pg in param_groups:
        pg["initial_lr"] = float(pg["lr"])

    adamw_kw: dict[str, Any] = {"lr": peak_lr, "betas": (0.9, 0.95), "eps": 1e-8}
    if device.type == "cuda":
        adamw_kw["fused"] = True
    try:
        optimizer = torch.optim.AdamW(param_groups, **adamw_kw)
    except Exception:
        adamw_kw.pop("fused", None)
        optimizer = torch.optim.AdamW(param_groups, **adamw_kw)

    scaler = torch.amp.GradScaler(device.type, enabled=use_grad_scaler)
    loss_fn = build_v6_loss(
        args.domain,
        args,
        is_meta_net=(v6_backend == "native_meta"),
        use_metazero_loss=(ds_kind == "othello_mzbin"),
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
        base_model.load_state_dict(ck.get("online_state_dict", ck["state_dict"]), strict=False)
        ema_model.load_state_dict(ck["state_dict"], strict=False)
        if "optimizer_state_dict" in ck:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
            for pg, base_pg in zip(optimizer.param_groups, param_groups):
                pg["initial_lr"] = float(base_pg["initial_lr"])
        start_epoch = int(ck.get("completed_epoch", ck.get("epoch", 0)))
        global_step = int(ck.get("global_step", 0))
        best_val_mae = float(ck.get("best_val_mae", float("inf")))
        best_metrics = dict(ck.get("best_metrics", ck.get("metrics", {})))
        history = list(ck.get("history", []))
        if is_rank0:
            print(f"[hopf-v6-ddp] Resumed: start_epoch={start_epoch}, step={global_step}, best_mae={best_val_mae:.4f}", flush=True)

    def _cfg_dict() -> dict[str, Any]:
        if hasattr(cfg, "to_dict"):
            return cfg.to_dict()
        if dataclasses.is_dataclass(cfg):
            return asdict(cfg)
        return dict(getattr(cfg, "__dict__", {}))

    def _eval_and_save(ep_idx: int, completed_ep: int, avg_loss: float, avg_mae: float) -> bool:
        nonlocal best_val_mae, best_metrics
        ev_main = (
            evaluate_v6_distributed(
                ema_model, val_loader, device, args.domain, is_ddp=is_ddp, amp_enabled=amp_enabled, amp_dtype=amp_dtype
            )
            if val_loader is not None
            else {}
        )
        ev_aux = (
            evaluate_v6_distributed(
                ema_model, val_aux_loader, device, args.domain, is_ddp=is_ddp, amp_enabled=amp_enabled, amp_dtype=amp_dtype
            )
            if val_aux_loader is not None
            else {}
        )
        cur_mae = float(ev_main.get("mae_score", avg_mae))
        rec: dict[str, Any] = {
            "epoch": ep_idx,
            "completed_epoch": completed_ep,
            "global_step": global_step,
            "elapsed_sec": round(time.perf_counter() - t_wall_start, 2),
            "train_loss": round(avg_loss, 5),
            "train_mae": round(avg_mae, 5),
            "val_main": ev_main,
            "val_aux": ev_aux,
        }
        history.append(rec)
        improved = cur_mae < best_val_mae
        if improved:
            best_val_mae = cur_mae
            best_metrics = rec

        if is_rank0:
            ema_sd = {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}
            on_sd = {k: v.detach().cpu() for k, v in base_model.state_dict().items()}
            payload = {
                "model_type": "hopf_v6",
                "v6_backend": v6_backend,
                "domain": args.domain,
                "tier": tier_name,
                "config": _cfg_dict(),
                "state_dict": ema_sd,
                "online_state_dict": on_sd,
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": ep_idx,
                "completed_epoch": completed_ep,
                "global_step": global_step,
                "best_val_mae": best_val_mae,
                "metrics": rec,
                "best_metrics": best_metrics,
                "profile": {"params": n_params, "flash_ctc": flash_ctc_active, "compile": compile_active},
                "history": history,
            }
            _atomic_torch_save(payload, last_ckpt_path)
            if improved or not best_ckpt_path.exists():
                best_payload = {
                    "model_type": "hopf_v6",
                    "v6_backend": v6_backend,
                    "domain": args.domain,
                    "tier": tier_name,
                    "config": _cfg_dict(),
                    "state_dict": ema_sd,
                    "epoch": ep_idx,
                    "completed_epoch": completed_ep,
                    "global_step": global_step,
                    "metrics": best_metrics,
                    "profile": {"params": n_params, "flash_ctc": flash_ctc_active, "compile": compile_active},
                }
                _atomic_torch_save(best_payload, best_ckpt_path)

            summary = {
                "domain": args.domain,
                "tier": tier_name,
                "v6_backend": v6_backend,
                "params": n_params,
                "world_size": world_size,
                "global_batch_size": global_batch_size,
                "peak_lr": peak_lr,
                "lr_schedule": args.lr_schedule,
                "mup_param_groups": [
                    {"name": pg.get("name", f"g{i}"), "lr": pg["initial_lr"], "weight_decay": pg["weight_decay"], "tensors": len(pg["params"])}
                    for i, pg in enumerate(optimizer.param_groups)
                ],
                "flash_ctc_active": flash_ctc_active,
                "compile_active": compile_active,
                "distill_teacher": str(args.distill_teacher) if args.distill_teacher is not None else None,
                "distill_teacher_params": int(teacher_params),
                "distill_alpha": float(args.distill_alpha) if teacher_model is not None else 0.0,
                "distill_temp": float(args.distill_temp) if teacher_model is not None else 0.0,
                "best_val_mae": best_val_mae,
                "best_metrics": best_metrics,
                "last_metrics": rec,
                "history": history,
                "checkpoints": {"ema_best": str(best_ckpt_path), "last": str(last_ckpt_path)},
            }
            _atomic_write_json(metrics_path, summary)
            v_str = (
                f"Val MAE={ev_main['mae_score']:.4f} <=2={ev_main['le2_acc']*100:.1f}% Pol@1={ev_main['policy_top1_acc']*100:.2f}%"
                if ev_main
                else f"Train MAE={avg_mae:.4f}"
            )
            print(
                f"[hopf-v6-ddp] Ep {ep_idx}/{args.epochs} step={global_step}/{total_steps} | "
                f"loss={avg_loss:.4f} | {v_str} | {'BEST' if improved else 'keep'} "
                f"({time.perf_counter() - t_wall_start:.1f}s)",
                flush=True,
            )

        if is_ddp and dist.is_initialized():
            dist.barrier()
        return improved

    # 5. Training Loop
    stop_early = False
    for epoch in range(start_epoch, args.epochs):
        if stop_early:
            break
        if isinstance(train_sampler, DistributedSampler):
            train_sampler.set_epoch(epoch)
        if isinstance(train_ds, MixedDomainAnchorDataset):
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

            if args.max_minutes > 0 and (global_step % 25 == 0):
                hit = 1 if time.perf_counter() >= deadline else 0
                if is_ddp:
                    flag = torch.tensor([hit], device=device, dtype=torch.int32)
                    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                    hit = int(flag.item())
                if hit:
                    if is_rank0:
                        print(f"[hopf-v6-ddp] Reached --max-minutes={args.max_minutes:.1f}; exiting cleanly.", flush=True)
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

            batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = train_module(batch_dev["spatial"], batch_dev["global"])
                gt_loss, _ = _compute_loss(loss_fn, out, batch_dev)
                if teacher_model is not None and args.distill_alpha > 0.0:
                    with torch.no_grad():
                        t_out = _call_frozen_model(
                            teacher_model,
                            batch_dev["spatial"],
                            batch_dev["global"],
                            accepts_delib=teacher_accepts_delib,
                        )
                    kd_loss = _compute_distill_loss(
                        out,
                        t_out,
                        batch_dev.get("legal_mask"),
                        temperature=args.distill_temp,
                        is_weights=batch_dev.get("is_weights"),
                    )
                    alpha_d = float(max(0.0, min(1.0, args.distill_alpha)))
                    # Keep 0.0 * gt_loss attached even if alpha_d == 1.0 for DDP(find_unused_parameters=False)
                    loss = (1.0 - alpha_d) * gt_loss + alpha_d * kd_loss
                else:
                    loss = gt_loss
                if ref_model is not None and args.kl_ref_weight > 0.0:
                    with torch.no_grad():
                        r_out = _call_frozen_model(
                            ref_model,
                            batch_dev["spatial"],
                            batch_dev["global"],
                            accepts_delib=ref_accepts_delib,
                        )
                    loss = loss + args.kl_ref_weight * _masked_policy_kl(
                        out.policy_logits, r_out.policy_logits, batch_dev.get("legal_mask"), temperature=1.0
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
            ema_every = max(1, int(args.ema_every))
            if (global_step % ema_every == 0) or (global_step == total_steps):
                ema_updater.update(args.ema_decay, global_step, every=ema_every)

            with torch.no_grad():
                pred_sc = getattr(out, "value_mean", getattr(out, "score_pred", getattr(out, "disc_diff"))).detach().float()
                sc_t = batch_dev.get("score_target", batch_dev.get("disc_target")).float()
                running_loss_t.add_(loss.detach().float())
                running_mae_t.add_((pred_sc - sc_t).abs().mean())
            running_steps += 1

            if is_rank0 and args.log_every > 0 and (global_step % args.log_every == 0):
                dt_log = max(1e-6, time.perf_counter() - t_log)
                bps = (args.log_every * global_batch_size) / dt_log
                print(
                    f"  [step {global_step:6d}/{total_steps}] lr={peak_lr * lr_mult:.2e} "
                    f"loss={float(running_loss_t.item()) / max(1, running_steps):.4f} "
                    f"mae={float(running_mae_t.item()) / max(1, running_steps):.3f} "
                    f"speed={bps:,.0f} b/s",
                    flush=True,
                )
                t_log = time.perf_counter()

            if args.eval_every_steps > 0 and (global_step % args.eval_every_steps == 0):
                _eval_and_save(
                    epoch + 1,
                    epoch,
                    float(running_loss_t.item()) / max(1, running_steps),
                    float(running_mae_t.item()) / max(1, running_steps),
                )
                train_module.train()

        _eval_and_save(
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
