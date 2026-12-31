"""Division 5 Expanded Go Benchmark: Multi-Scale Zero-Shot (9x9 -> 13x13 -> 19x19) & 40-Game C++20 MCTS H2H.

Uses compiled C++20 `go_core.dll` and `go_tree.dll` (`src/othello_hopf/go/fast_go.py`) with strict
VRAM discipline (peak <= 2.2 GB, BF16 AMP, `torch.cuda.empty_cache()` between phases) and strict
iso-MAC (`baseline_macs >= hopf_macs`) & iso-param (`|dP|/P <= 3%`) parity:

  1. Part 1 — Zero-Shot Multi-Scale Tactical Generalization (Train ONLY on 9x9 -> Test on 9x9, 13x13, 19x19):
     - Generates certified 3-family Go tactical datasets using `go_core.dll` (`FastGoBoard`):
         (a) Diagonal Ladder Capture vs. Escape (matched-distance decoy vs. breaker, zero shortcuts),
         (b) Urgent Atari Capture vs. Rescue / Dead Self-Atari,
         (c) 2-Liberty Tactical Semeai / Capturing Races (exact 4-ply tactical certification).
     - Compares `MultiScaleHopfV6GoNet` (`GeneralizedHopfLift` + `GeneralizedRayHolonomy` +
       `GeneralizedPlaquetteTwist` + `MultiScaleAdaptiveZ2Soliton` + `HopfV6Block`s) against strictly
       iso-MAC & iso-param `MultiScaleRoPE2DResNetGo` (`PreActSEResBlock`s + `Standard2DRoPEAttention`
       + `RealSwiGLU`), trained ONLY on 9x9 boards and evaluated zero-shot on 9x9, 13x13, and 19x19!
     - Measures exact causal knockouts (`ablate_ray`, `ablate_plaquette`, `ablate_soliton`, `ablate_ray+plaq`).

  2. Part 2 — Live 40-Game Paired Head-to-Head C++20 `go_tree.dll` MCTS Match (9x9 Go, Komi 6.5):
     - Generates a fresh 200-game 9x9 Go MCTS-labeled dataset via ultra-fast C++20 `go_tree.dll`
       (128 sims/move tactical-influence oracle, exact Tromp-Taylor terminal score & ownership,
       leakage-free game-ID train/val split).
     - Trains `HopfV6-Go9` and strictly iso-MAC/iso-param `RoPE2D-Go9` identically on the dataset.
     - Pits `HopfV6-Go9` vs. `RoPE2D-Go9` in 40 paired games (20 diverse 4-ply openings x color swap)
       with equal 128 sims/move via `go_tree.dll`, reporting exact W-D-L, paired bootstrap 95% Elo CI,
       wall clock, and sims/sec.

Usage:
  .venv\\Scripts\\python.exe scripts\\bench_go_expanded_local.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from othello_hopf.go.fast_go import (
    GO_GLOBAL_FEATURES,
    GO_SPATIAL_CHANNELS,
    FastGoBoard,
    FastGoPUCTSearch,
    GoSearchConfig,
    has_cpp_go_core,
    has_cpp_go_tree,
)
from othello_hopf.go.hopf_go_net import (
    GeneralizedHopfLift,
    GeneralizedPlaquetteTwist,
    GeneralizedRayHolonomy,
    _build_generalized_ray_tables,
    hopf_project,
)
from othello_hopf.models.hopf_v6 import (
    ComplexRMSNorm,
    build_d4_pairwise_geometry,
    build_d4_zone_pool_matrix,
)
from othello_hopf.models.omni_hopf import (
    OmniHopfBlock,
    RealRMSNorm,
    RealSwiGLU,
    Standard2DRoPEAttention,
    build_2d_directional_rope_cache,
)
from othello_hopf.models.resnet_baseline import PreActSEResBlock, _gn_groups
from othello_hopf.physics.operators import IsotropicConv3x3


# ---------------------------------------------------------------------------
# Helpers: GPU VRAM Hygiene & D4 Augmentation on Arbitrary S x S
# ---------------------------------------------------------------------------


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _cleanup_gpu() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _reset_peak_vram(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_gb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    torch.cuda.synchronize()
    return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0**3), 3)


def _d4_spatial(x: torch.Tensor, sym: int) -> torch.Tensor:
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


def _d4_policy(p: torch.Tensor, sym: int, n: int) -> torch.Tensor:
    sym &= 7
    if sym == 0:
        return p
    n2 = n * n
    b = _d4_spatial(p[..., :n2].reshape(*p.shape[:-1], n, n), sym).reshape(*p.shape[:-1], n2)
    return torch.cat([b, p[..., n2 : n2 + 1]], dim=-1)


def _build_d4_action_table(n: int) -> torch.Tensor:
    n2 = n * n
    tbl = torch.zeros((8, n2 + 1), dtype=torch.long)
    grid = torch.arange(n2, dtype=torch.long).view(n, n)
    for sym in range(8):
        t_grid = _d4_spatial(grid, sym).reshape(-1)
        for new_sq in range(n2):
            tbl[sym, int(t_grid[new_sq].item())] = new_sq
        tbl[sym, n2] = n2
    return tbl


def _cosine_lr(step: int, total_steps: int, peak_lr: float, warmup_frac: float = 0.08) -> float:
    w = max(1, int(round(total_steps * warmup_frac)))
    if step <= w:
        return peak_lr * float(step) / float(w)
    prog = float(step - w) / float(max(1, total_steps - w))
    return peak_lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))


# ---------------------------------------------------------------------------
# Multi-Scale Go Architectures (Shared Weights Across 9x9, 13x13, 19x19)
# ---------------------------------------------------------------------------


@dataclass
class GoMultiScaleOutput:
    policy_logits: torch.Tensor      # [B, S*S + 1]
    value_pred: torch.Tensor         # [B] in [-1, 1]
    score_pred: torch.Tensor         # [B] unbounded score differential
    ownership_logits: torch.Tensor   # [B, S, S]
    z2_gate: torch.Tensor            # [B, 1]
    link_energy: torch.Tensor        # scalar


class MultiScaleAdaptiveZ2Soliton(nn.Module):
    """Board-size-agnostic, strictly D4-equivariant, zero-init Z2 topological soliton refinement."""

    def __init__(self, feat_dim: int, curv_channels: int, global_dim: int, hidden_dim: int = 48) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.curv_channels = int(curv_channels)
        self.hidden_dim = int(hidden_dim)
        self.crit_mlp = nn.Sequential(
            nn.Linear(4 + int(global_dim), 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.constant_(self.crit_mlp[-1].bias, -1.1)

        self.twist_in = nn.Conv2d(self.feat_dim + self.curv_channels, self.hidden_dim, kernel_size=1)
        self.twist_iso = IsotropicConv3x3(self.hidden_dim)
        self.twist_out = nn.Conv2d(self.hidden_dim, self.feat_dim, kernel_size=1)
        nn.init.zeros_(self.twist_out.weight)
        nn.init.zeros_(self.twist_out.bias)

    def forward(
        self,
        z: torch.Tensor,
        vertex_curv: torch.Tensor,
        wilson_action: torch.Tensor,
        skyrmion_abs: torch.Tensor,
        x_global: torch.Tensor,
        *,
        board_size: int,
        ablate: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, D = z.shape
        S = int(board_size)
        w_mean = wilson_action.float().mean(dim=(1, 2, 3)).unsqueeze(-1)
        w_max = wilson_action.float().amax(dim=(1, 2, 3)).unsqueeze(-1)
        s_mean = skyrmion_abs.float().mean(dim=(1, 2, 3)).unsqueeze(-1)
        s_max = skyrmion_abs.float().amax(dim=(1, 2, 3)).unsqueeze(-1)
        crit_in = torch.cat([w_mean, w_max, s_mean, s_max, x_global.float()], dim=-1).to(self.crit_mlp[0].weight.dtype)
        gate = torch.sigmoid(self.crit_mlp(crit_in).float())  # [B, 1]
        if ablate:
            return z, gate

        z_2d = z.transpose(1, 2).contiguous().view(B, D, S, S)
        h = F.silu(self.twist_in(torch.cat([z_2d, vertex_curv.to(z.dtype)], dim=1)))
        h = F.silu(self.twist_iso(h))
        dz = self.twist_out(h).view(B, D, N).transpose(1, 2).contiguous()
        return z + gate.to(z.dtype).unsqueeze(-1) * dz, gate

    def exact_macs(self, board_size: int) -> int:
        N = int(board_size) * int(board_size)
        crit = (4 + self.crit_mlp[0].in_features - 4) * 24 + 24
        c1 = N * (self.feat_dim + self.curv_channels) * self.hidden_dim
        iso = N * 9 * self.hidden_dim
        c2 = N * self.hidden_dim * self.feat_dim
        return int(crit + c1 + iso + c2)


class GoMultiScaleHead(nn.Module):
    """Board-size-agnostic, strictly D4-equivariant Go head (policy, value, score, ownership)."""

    def __init__(self, feat_dim: int, global_dim: int = GO_GLOBAL_FEATURES, head_hidden: int = 128) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.global_dim = int(global_dim)
        self.head_hidden = int(head_hidden)
        self.zone_dim = 6 * self.feat_dim + self.global_dim

        self.trunk = nn.Sequential(
            nn.Linear(self.zone_dim, self.head_hidden),
            nn.SiLU(),
            nn.Linear(self.head_hidden, self.head_hidden),
            nn.SiLU(),
        )
        self.value_head = nn.Linear(self.head_hidden, 1)
        self.score_head = nn.Linear(self.head_hidden, 1)
        self.pass_head = nn.Linear(self.head_hidden, 1)

        sp_mid = max(48, self.feat_dim // 2)
        self.sp_mid = sp_mid
        self.spatial_head = nn.Sequential(
            nn.Linear(self.feat_dim, sp_mid),
            nn.SiLU(),
            nn.Linear(sp_mid, 2),  # [policy_sq, ownership_sq]
        )

    def forward(
        self, z: torch.Tensor, zone_mat: torch.Tensor, x_global: torch.Tensor, board_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = z.shape[0]
        S = int(board_size)
        dt = z.dtype
        z_zones = torch.matmul(zone_mat.to(dt), z).reshape(B, 6 * self.feat_dim)
        t = self.trunk(torch.cat([z_zones, x_global.to(dt)], dim=-1))

        val = torch.tanh(self.value_head(t).float().squeeze(-1))
        sc = self.score_head(t).float().squeeze(-1)
        pass_l = self.pass_head(t).float()

        sp = self.spatial_head(z).float()  # [B, S*S, 2]
        pol = torch.cat([sp[..., 0], pass_l], dim=-1)
        own = sp[..., 1].view(B, S, S)
        return pol, val, sc, own

    def exact_macs(self, board_size: int) -> int:
        N = int(board_size) * int(board_size)
        zone_m = 6 * N * self.feat_dim
        trunk_m = self.zone_dim * self.head_hidden + self.head_hidden * self.head_hidden + 3 * self.head_hidden
        sp_m = N * (self.feat_dim * self.sp_mid + self.sp_mid * 2)
        return int(zone_m + trunk_m + sp_m)


@dataclass
class MultiScaleHopfV6GoConfig:
    in_channels: int = GO_SPATIAL_CHANNELS
    global_dim: int = GO_GLOBAL_FEATURES
    spinor_channels: int = 4
    complex_dim: int = 56      # real dim = 112
    num_blocks: int = 3
    num_heads: int = 4
    ffn_mult: float = 2.5
    head_hidden: int = 64
    soliton_hidden: int = 32

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MultiScaleHopfV6GoNet(nn.Module):
    """Board-size-agnostic HopfV6-Go: Lift + RayHolonomy + PlaquetteTwist + AdaptiveZ2Soliton + UnifiedHopfBlocks.

    Runs the EXACT SAME shared weights natively on 9x9, 13x13, and 19x19 Go boards with exact D4 equivariance
    (< 1e-4) and explicit inference-time causal knockout flags for RayHolonomy, PlaquetteTwist, and Z2Soliton.
    """

    def __init__(self, cfg: Optional[MultiScaleHopfV6GoConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or MultiScaleHopfV6GoConfig()
        c = self.cfg
        self.D_c = int(c.complex_dim)
        self.D = 2 * self.D_c
        self.hidden_complex = max(8, int(round(float(c.ffn_mult) * float(self.D_c))))

        # Physics gauge-fiber front-end (all strictly board-size-agnostic & D4-equivariant!)
        self.lift = GeneralizedHopfLift(
            in_channels=c.in_channels,
            global_dim=c.global_dim,
            spinor_channels=c.spinor_channels,
            use_dirichlet_bc=False,
        )
        self.ray = GeneralizedRayHolonomy(
            spinor_channels=c.spinor_channels,
            board_channels=c.in_channels,
            board_size=9,
            alpha_max=0.99,
        )
        self.plaquette = GeneralizedPlaquetteTwist(
            spinor_channels=c.spinor_channels,
            board_channels=c.in_channels,
        )

        # Cache multi-scale ray/geom/zone tables by (S, device) so 9x9, 13x13, 19x19 are zero-overhead
        self._ray_tbl_cache: dict[tuple[int, torch.device], tuple[Any, ...]] = {}
        self._geom_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
        self._zone_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

        # Patch `self.ray._get_tables` with cached multi-scale lookup (zero edits to src/)
        orig_get_tables = self.ray._get_tables

        def _cached_get_tables(n: int, device: torch.device):
            key = (int(n), device)
            val = self._ray_tbl_cache.get(key)
            if val is None:
                val = orig_get_tables(n, device)
                self._ray_tbl_cache[key] = val
            return val

        self.ray._get_tables = _cached_get_tables  # type: ignore[method-assign]

        # Fuse raw features + S^2 Hopf projection + RayHolonomy + PlaquetteTwist -> complex spinor tokens
        stem_in = c.in_channels + c.global_dim + c.spinor_channels * 3 + self.ray.out_channels + self.plaquette.out_channels
        self.stem_in = stem_in
        self.token_embed = nn.Linear(stem_in, self.D)

        # Unified OmniHopfBlock (d4_isotropic Hermitian CTC + RealSwiGLU, exact D4-equivariant!)
        res_scale = 1.0 / math.sqrt(2.0 * float(c.num_blocks))
        self.blocks = nn.ModuleList(
            [
                OmniHopfBlock(
                    complex_dim=self.D_c,
                    num_heads=c.num_heads,
                    hidden_complex=self.hidden_complex,
                    mode="d4_isotropic",
                    use_qk_rmsnorm=True,
                    use_complex_linear=False,
                    residual_scale=res_scale,
                )
                for _ in range(c.num_blocks)
            ]
        )

        # Board-size-agnostic zero-init Adaptive Z2 Soliton refinement
        self.z2_soliton = MultiScaleAdaptiveZ2Soliton(
            feat_dim=self.D,
            curv_channels=self.plaquette.out_channels,
            global_dim=c.global_dim,
            hidden_dim=c.soliton_hidden,
        )

        self.out_norm = ComplexRMSNorm(self.D_c)
        self.head = GoMultiScaleHead(self.D, global_dim=c.global_dim, head_hidden=c.head_hidden)

    def _get_geom_and_zone(self, board_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (int(board_size), device)
        g = self._geom_cache.get(key)
        z = self._zone_cache.get(key)
        if g is None:
            g = build_d4_pairwise_geometry(board_size).to(device)
            self._geom_cache[key] = g
        if z is None:
            z = build_d4_zone_pool_matrix(board_size, domain="go").to(device)
            self._zone_cache[key] = z
        return g, z

    def forward(
        self,
        x_spatial: torch.Tensor,
        x_global: torch.Tensor,
        *,
        ablate_ray: bool = False,
        ablate_plaquette: bool = False,
        ablate_soliton: bool = False,
    ) -> GoMultiScaleOutput:
        B, C_in, H, W = x_spatial.shape
        if H != W:
            raise ValueError(f"Expected square Go board, got ({H}, {W}).")
        S = int(H)
        N = S * S

        psi, _ = self.lift(x_spatial, x_global)
        n_s2 = hopf_project(psi).permute(0, 1, 4, 2, 3).reshape(B, self.cfg.spinor_channels * 3, S, S)

        ray_f = self.ray(psi, x_spatial)
        if ablate_ray:
            ray_f = torch.zeros_like(ray_f)

        vcurv, wilson, skyrm = self.plaquette(psi, x_spatial)
        if ablate_plaquette:
            vcurv = torch.zeros_like(vcurv)
            wilson = torch.zeros_like(wilson)
            skyrm = torch.zeros_like(skyrm)

        g_map = x_global.unsqueeze(-1).unsqueeze(-1).expand(B, self.cfg.global_dim, S, S)
        fused = torch.cat([x_spatial, g_map, n_s2, ray_f, vcurv], dim=1)  # [B, stem_in, S, S]
        tok = fused.reshape(B, self.stem_in, N).transpose(1, 2).contiguous()

        z = self.token_embed(tok)  # [B, N, 2*D_c]
        geom, zone_mat = self._get_geom_and_zone(S, x_spatial.device)
        stiffness = torch.ones((B, N, 1), device=z.device, dtype=z.dtype)
        for blk in self.blocks:
            z = blk(z, rel_geom=geom, stiffness=stiffness)

        z, z2_gate = self.z2_soliton(
            z, vcurv, wilson, skyrm, x_global, board_size=S, ablate=ablate_soliton
        )
        z_out = self.out_norm(z)
        pol, val, sc, own = self.head(z_out, zone_mat, x_global, board_size=S)
        return GoMultiScaleOutput(
            policy_logits=pol,
            value_pred=val,
            score_pred=sc,
            ownership_logits=own,
            z2_gate=z2_gate,
            link_energy=wilson.float().mean(),
        )

    def exact_macs(self, board_size: int = 9) -> int:
        S = int(board_size)
        N = S * S
        steps = math.ceil(math.log2(S))
        n_plaq = (S - 1) * (S - 1)
        n_edges = 2 * S * (S - 1)
        C = self.cfg.spinor_channels
        in_ch = self.cfg.in_channels
        gl_dim = self.cfg.global_dim

        # Lift Conv1x1s + q_exp(10) + hopf(10)
        lift_h = max(24, C * 4)
        lift_m = N * ((in_ch + gl_dim) * lift_h + lift_h * (3 * C)) + N * C * 20

        # RayHolonomy Conv1x1s + Linear dir gates + ceil(log2(S))-step SU(2) Kogge-Stone (16 MACs/q_mul!)
        ray_in = C * 3 + in_ch
        ray_dir_e = self.ray.dir_embed_dim
        ray_lin = (
            2 * N * ray_in * (5 * C)
            + N * ray_in * ray_dir_e
            + 8 * N * (5 * ray_dir_e) * C
        )
        ray_phys = N * C * (10 + 20 + 8 + 8 * steps * 32 + 128 + 16 + 32)

        # PlaquetteTwist antisymmetric edge MLP + Wilson + Berg-Luscher
        node_d = C * 3 + in_ch
        link_h = max(16, C * 3)
        plaq_lin = 2 * n_edges * (2 * node_d * link_h + link_h * 3 * C)
        plaq_phys = N * C * 10 + n_edges * C * 10 + n_plaq * C * (48 + 72)

        # Token embed + Unified OmniHopfBlocks + AdaptiveZ2Soliton + OutNorm + Head
        emb_m = N * self.stem_in * self.D
        blk_m = sum(b.exact_macs(N) for b in self.blocks)
        sol_m = self.z2_soliton.exact_macs(S)
        norm_m = 4 * N * self.D_c
        head_m = self.head.exact_macs(S)
        return int(lift_m + ray_lin + ray_phys + plaq_lin + plaq_phys + emb_m + blk_m + sol_m + norm_m + head_m)


@dataclass
class MultiScaleRoPE2DResNetGoConfig:
    in_channels: int = GO_SPATIAL_CHANNELS
    global_dim: int = GO_GLOBAL_FEATURES
    embed_dim: int = 96
    num_res_blocks: int = 3
    num_attn_blocks: int = 3
    num_heads: int = 4
    mlp_hidden: int = 192
    head_hidden: int = 128
    rope_theta: float = 100.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MultiScaleRoPE2DResNetGo(nn.Module):
    """Board-size-agnostic hybrid RoPE2D-ResNet-Go baseline (`PreActSEResBlock` + 2D-RoPE Transformer).

    Works natively with shared weights across 9x9, 13x13, and 19x19 via dynamic cached 2D-RoPE & zone pool.
    """

    def __init__(self, cfg: Optional[MultiScaleRoPE2DResNetGoConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or MultiScaleRoPE2DResNetGoConfig()
        c = self.cfg
        D = int(c.embed_dim)

        self.stem = nn.Conv2d(c.in_channels + c.global_dim, D, kernel_size=3, padding=1)
        self.res_blocks = nn.ModuleList(
            [PreActSEResBlock(D, se_reduction=4, d4_equivariant=False) for _ in range(c.num_res_blocks)]
        )
        self.res_norm = nn.GroupNorm(_gn_groups(D), D)

        res_scale = 1.0 / math.sqrt(2.0 * max(1, c.num_attn_blocks))
        self.attn_blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm1": RealRMSNorm(D),
                        "attn": Standard2DRoPEAttention(D, c.num_heads, use_qk_rmsnorm=True, residual_scale=res_scale),
                        "norm2": RealRMSNorm(D),
                        "ffn": RealSwiGLU(D, c.mlp_hidden, residual_scale=res_scale),
                    }
                )
                for _ in range(c.num_attn_blocks)
            ]
        )
        self.final_norm = RealRMSNorm(D)
        self.head = GoMultiScaleHead(D, global_dim=c.global_dim, head_hidden=c.head_hidden)

        self._rope_cache: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        self._zone_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

    def _get_caches(self, board_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (int(board_size), device)
        rope = self._rope_cache.get(key)
        if rope is None:
            head_c = (self.cfg.embed_dim // self.cfg.num_heads) // 2
            rope = build_2d_directional_rope_cache(head_c, board_size, board_size, rope_theta=self.cfg.rope_theta, device=device)
            self._rope_cache[key] = rope
        zm = self._zone_cache.get(key)
        if zm is None:
            zm = build_d4_zone_pool_matrix(board_size, domain="go").to(device)
            self._zone_cache[key] = zm
        return rope[0], rope[1], zm

    def forward(self, x_spatial: torch.Tensor, x_global: torch.Tensor) -> GoMultiScaleOutput:
        B, _, H, W = x_spatial.shape
        S = int(H)
        g_map = x_global.unsqueeze(-1).unsqueeze(-1).expand(B, self.cfg.global_dim, S, S)
        h = self.stem(torch.cat([x_spatial, g_map], dim=1))
        for rb in self.res_blocks:
            h = rb(h)
        h = F.silu(self.res_norm(h))
        tok = h.flatten(2).transpose(1, 2).contiguous()

        cos, sin, zone_mat = self._get_caches(S, x_spatial.device)
        for blk in self.attn_blocks:
            tok = tok + blk["attn"](blk["norm1"](tok), cos, sin)
            tok = tok + blk["ffn"](blk["norm2"](tok))
        tok = self.final_norm(tok)

        pol, val, sc, own = self.head(tok, zone_mat, x_global, board_size=S)
        zero_g = torch.zeros((B, 1), device=x_spatial.device, dtype=torch.float32)
        zero_e = torch.zeros((), device=x_spatial.device, dtype=torch.float32)
        return GoMultiScaleOutput(
            policy_logits=pol,
            value_pred=val,
            score_pred=sc,
            ownership_logits=own,
            z2_gate=zero_g,
            link_energy=zero_e,
        )

    def exact_macs(self, board_size: int = 9) -> int:
        S = int(board_size)
        N = S * S
        D = self.cfg.embed_dim
        stem_m = N * (self.cfg.in_channels + self.cfg.global_dim) * D * 9
        se_mid = max(8, D // 4)
        res_m = self.cfg.num_res_blocks * (N * 2 * D * D * 9 + 2 * D * se_mid + N * D)
        attn_m = 0
        for blk in self.attn_blocks:
            attn_m += 4 * N * D + blk["attn"].exact_macs(N) + blk["ffn"].exact_macs(N)
        head_m = self.head.exact_macs(S)
        return int(stem_m + res_m + attn_m + head_m)


def match_go_rope_resnet_iso_budget(
    hopf_model: MultiScaleHopfV6GoNet,
    *,
    board_size: int = 9,
    max_param_rel_diff: float = 0.03,
) -> tuple[MultiScaleRoPE2DResNetGoConfig, dict[str, Any]]:
    """Find a strong `MultiScaleRoPE2DResNetGoConfig` with `baseline_macs >= hopf_macs` and `|dP|/P <= 3%`."""
    p_hopf = count_params(hopf_model)
    m_hopf = hopf_model.exact_macs(board_size)
    N = int(board_size) * int(board_size)
    hh = hopf_model.cfg.head_hidden
    in_ch = hopf_model.cfg.in_channels
    gl_dim = hopf_model.cfg.global_dim
    cands: list[tuple[float, int, int, int, int, int]] = []

    for n_res in (1, 2, 3):
        for n_att in range(2, 17):
            for D in range(32, 145, 8):
                for H in (4, 6, 8):
                    if D % H != 0 or (D // H) % 4 != 0:
                        continue
                    se_mid = max(8, D // 4)
                    sp_mid = max(48, D // 2)
                    p_stem = (in_ch + gl_dim) * D * 9 + D
                    p_res = n_res * (2 * D * D * 9 + 4 * D + 2 * D * se_mid + se_mid + D)
                    p_head = (
                        (6 * D + gl_dim) * hh + hh + hh * hh + hh + 3 * (hh + 1)
                        + D * sp_mid + sp_mid + sp_mid * 2 + 2
                    )
                    m_stem = N * (in_ch + gl_dim) * D * 9
                    m_res = n_res * (N * 18 * D * D + 2 * D * se_mid + N * D)
                    m_head = 6 * N * D + (6 * D + gl_dim) * hh + hh * hh + 3 * hh + N * (D * sp_mid + sp_mid * 2)
                    for M in range(int(1.25 * D), int(2.75 * D) + 1, 8):
                        p_est = p_stem + p_res + n_att * (4 * D * D + 4 * D + 3 * D * M) + p_head + 3 * D
                        rel_p = abs(p_est - p_hopf) / float(p_hopf)
                        if rel_p > max_param_rel_diff + 0.01:
                            continue
                        m_est = m_stem + m_res + n_att * (N * (4 * D * D + 12 * D + 3 * D * M + M) + 2 * N * N * D) + m_head
                        if m_est >= m_hopf * 0.99:
                            sc = rel_p + 0.5 * max(0.0, m_est - m_hopf) / float(m_hopf) + 0.002 * n_att - 0.005 * n_res
                            cands.append((sc, n_res, n_att, D, H, M))

    cands.sort(key=lambda t: t[0])
    for _, n_res, n_att, D, H, M in cands[:24]:
        cfg = MultiScaleRoPE2DResNetGoConfig(
            in_channels=in_ch,
            global_dim=gl_dim,
            embed_dim=D,
            num_res_blocks=n_res,
            num_attn_blocks=n_att,
            num_heads=H,
            mlp_hidden=M,
            head_hidden=hh,
        )
        cand = MultiScaleRoPE2DResNetGo(cfg)
        pc = count_params(cand)
        mc = cand.exact_macs(board_size)
        rel_p = abs(pc - p_hopf) / float(p_hopf)
        if mc >= m_hopf and rel_p <= max_param_rel_diff:
            return cfg, {
                "hopf_params": p_hopf,
                "hopf_macs_9x9": m_hopf,
                "baseline_params": pc,
                "baseline_macs_9x9": mc,
                "param_rel_diff": round((pc - p_hopf) / float(p_hopf), 5),
                "mac_rel_diff": round((mc - m_hopf) / float(m_hopf), 5),
            }
    raise RuntimeError(f"Could not match RoPE2D-ResNet-Go to HopfV6-Go (P={p_hopf:,}, M={m_hopf:,}).")


# ---------------------------------------------------------------------------
# Fast Exact Go Tactical Helpers & Multi-Scale Dataset Generator (`go_core.dll`)
# ---------------------------------------------------------------------------


def _decompose_chains_np(board: np.ndarray) -> tuple[np.ndarray, list[int], list[list[int]], list[set[int]]]:
    """Fast pure-NumPy chain & liberty decomposition on arbitrary `S x S` int8 board."""
    S = int(board.shape[0])
    flat = board.reshape(-1)
    n2 = S * S
    cid = np.full(n2, -1, dtype=np.int32)
    colors: list[int] = []
    stones_l: list[list[int]] = []
    libs_l: list[set[int]] = []
    for sq in range(n2):
        col = int(flat[sq])
        if col == 0 or cid[sq] >= 0:
            continue
        c_idx = len(colors)
        q = deque([sq])
        cid[sq] = c_idx
        st: list[int] = []
        lb: set[int] = set()
        while q:
            u = q.popleft()
            st.append(u)
            r, c = divmod(u, S)
            if r > 0:
                v = u - S
                vc = int(flat[v])
                if vc == 0: lb.add(v)
                elif vc == col and cid[v] < 0: cid[v] = c_idx; q.append(v)
            if r + 1 < S:
                v = u + S
                vc = int(flat[v])
                if vc == 0: lb.add(v)
                elif vc == col and cid[v] < 0: cid[v] = c_idx; q.append(v)
            if c > 0:
                v = u - 1
                vc = int(flat[v])
                if vc == 0: lb.add(v)
                elif vc == col and cid[v] < 0: cid[v] = c_idx; q.append(v)
            if c + 1 < S:
                v = u + 1
                vc = int(flat[v])
                if vc == 0: lb.add(v)
                elif vc == col and cid[v] < 0: cid[v] = c_idx; q.append(v)
        colors.append(col)
        stones_l.append(st)
        libs_l.append(lb)
    return cid, colors, stones_l, libs_l


def _chain_and_libs_at(board: np.ndarray, sq: int) -> tuple[list[int], set[int]]:
    S = int(board.shape[0])
    flat = board.reshape(-1)
    col = int(flat[sq])
    if col == 0:
        return [], set()
    seen = {sq}
    q = deque([sq])
    stones: list[int] = []
    libs: set[int] = set()
    while q:
        u = q.popleft()
        stones.append(u)
        r, c = divmod(u, S)
        for v in (
            ([u - S] if r > 0 else [])
            + ([u + S] if r + 1 < S else [])
            + ([u - 1] if c > 0 else [])
            + ([u + 1] if c + 1 < S else [])
        ):
            vc = int(flat[v])
            if vc == 0:
                libs.add(v)
            elif vc == col and v not in seen:
                seen.add(v)
                q.append(v)
    return stones, libs


def _set_fast_go_board(
    board_arr: np.ndarray,
    to_move: int = 1,
    komi: float = 6.5,
    last1: int = -1,
    last2: int = -1,
    move_count: int = 10,
) -> FastGoBoard:
    """Create a `FastGoBoard` (`go_core.dll`) directly from an `S x S` int8 numpy array."""
    S = int(board_arr.shape[0])
    b = FastGoBoard(board_size=S, komi=komi, use_superko=False)
    if b._lib is not None and b._handle is not None:
        import ctypes
        flat = np.ascontiguousarray(board_arr.reshape(-1), dtype=np.int8)
        b._lib.go_set_from_array(
            ctypes.c_void_p(b._handle),
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            int(to_move),
            ctypes.c_float(komi),
            -1,
            0,
            int(last1),
            int(last2),
            int(move_count),
        )
        return b
    from othello_hopf.go.board import GoState
    st = GoState(board_size=S, board=board_arr.copy(), to_move=to_move, komi=komi, last_move_1=last1, last_move_2=last2, move_count=move_count)
    return FastGoBoard.from_go_state(st, use_superko=False)


def _solve_ladder_fast(board_obj: FastGoBoard, target_sq: int, max_plies: int = 72) -> tuple[bool, int]:
    """Exact tactical ladder solver accelerated by C++20 `go_core.dll` (`FastGoBoard`)."""
    S = board_obj.board_size
    init_arr = board_obj.board_array()
    defender = int(init_arr.reshape(-1)[target_sq])
    if defender == 0:
        return True, 0
    attacker = -defender

    def _rec(b: FastGoBoard, depth: int) -> tuple[bool, int]:
        arr = b.board_array()
        flat = arr.reshape(-1)
        if int(flat[target_sq]) != defender:
            return True, depth
        stones, libs = _chain_and_libs_at(arr, target_sq)
        n_lib = len(libs)
        if n_lib == 0:
            return True, depth
        if n_lib >= 3:
            return False, depth
        if depth >= max_plies:
            return False, depth

        if b.to_move == attacker:
            if n_lib == 1:
                m = next(iter(libs))
                if b.is_legal(m):
                    return True, depth + 1
                return False, depth
            # 2 liberties: try both atari moves; attacker captures if ANY succeeds
            best_esc_d = depth + 1
            for m in libs:
                if not b.is_legal(m):
                    continue
                nxt = b.clone()
                nxt.play(m)
                cap, ed = _rec(nxt, depth + 1)
                if cap:
                    return True, ed
                best_esc_d = max(best_esc_d, ed)
            return False, best_esc_d
        else:
            # Defender to move in atari (1 liberty) or 2 liberties
            def_moves = list(libs)
            # Also check adjacent attacker chains in 1-lib atari (counter-capture!)
            seen_att: set[int] = set()
            for u in stones:
                r, c = divmod(u, S)
                for v in (
                    ([u - S] if r > 0 else [])
                    + ([u + S] if r + 1 < S else [])
                    + ([u - 1] if c > 0 else [])
                    + ([u + 1] if c + 1 < S else [])
                ):
                    if int(flat[v]) == attacker and v not in seen_att:
                        ast, alb = _chain_and_libs_at(arr, v)
                        seen_att.update(ast)
                        if len(alb) == 1:
                            cm = next(iter(alb))
                            if cm not in def_moves:
                                def_moves.append(cm)

            worst_d = depth
            any_leg = False
            for m in def_moves:
                if not b.is_legal(m):
                    continue
                any_leg = True
                nxt = b.clone()
                nxt.play(m)
                narr = nxt.board_array()
                _, nlibs = _chain_and_libs_at(narr, target_sq)
                if len(nlibs) >= 3:
                    return False, depth + 1
                if len(nlibs) <= 1:
                    if len(nlibs) == 0:
                        worst_d = max(worst_d, depth + 1)
                    else:
                        csq = next(iter(nlibs))
                        if nxt.is_legal(csq):
                            worst_d = max(worst_d, depth + 2)
                        else:
                            return False, depth + 1
                    continue
                cap, ed = _rec(nxt, depth + 1)
                if not cap:
                    return False, ed
                worst_d = max(worst_d, ed)
            if not any_leg:
                return True, depth + 1
            return True, worst_d

    return _rec(board_obj, 0)


def _transform_coord(r: int, c: int, n: int, sym: int) -> tuple[int, int]:
    s = sym & 7
    if s >= 4:
        c = n - 1 - c
    rot = s & 3
    if rot == 1:
        r, c = c, n - 1 - r
    elif rot == 2:
        r, c = n - 1 - r, n - 1 - c
    elif rot == 3:
        r, c = n - 1 - c, r
    return r, c


def _apply_d4_np(arr: np.ndarray, sym: int) -> np.ndarray:
    s = sym & 7
    out = arr[:, ::-1] if s >= 4 else arr
    rot = s & 3
    if rot == 1:
        out = np.rot90(out, k=-1)
    elif rot == 2:
        out = np.rot90(out, k=2)
    elif rot == 3:
        out = np.rot90(out, k=1)
    return out.copy()


def _board_is_valid_np(board: np.ndarray) -> bool:
    _, _, _, libs_l = _decompose_chains_np(board)
    return all(len(lb) > 0 for lb in libs_l)


def _gen_ladder_sample(S: int, want_captured: int, rng: np.random.Generator) -> Optional[tuple[np.ndarray, np.ndarray, int, float, np.ndarray]]:
    """Generate one certified multi-scale ladder sample on `S x S` using `go_core.dll`."""
    min_d = 3 if S == 9 else (5 if S == 13 else 6)
    max_d = 5 if S == 9 else (8 if S == 13 else 13)
    breaker_offs = ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (1, -1))
    decoy_offs = ((-1, 2), (0, 2), (-2, 2), (3, -1), (2, -2), (3, -2))
    clutter_lo = 3 if S == 9 else (6 if S == 13 else 10)
    clutter_hi = 7 if S == 9 else (13 if S == 13 else 22)

    for _ in range(48):
        dist = int(rng.integers(min_d, max_d + 1))
        max_start = max(1, S - 3 - dist)
        r0 = int(rng.integers(1, max_start + 1))
        c0 = int(rng.integers(1, max_start + 1))
        d0 = c0 - r0

        offs = breaker_offs if want_captured == 0 else decoy_offs
        dr, dc = offs[int(rng.integers(0, len(offs)))]
        kr, kc = r0 + dist + dr, c0 + dist + dc
        if not (0 <= kr < S and 0 <= kc < S):
            continue

        board = np.zeros((S, S), dtype=np.int8)
        board[r0, c0] = -1
        board[r0 + 1, c0] = -1
        board[r0 - 1, c0] = 1
        board[r0, c0 - 1] = 1
        board[r0 + 1, c0 - 1] = 1
        board[r0, c0 + 1] = 1
        if board[kr, kc] != 0:
            continue
        board[kr, kc] = -1

        n_clut = int(rng.integers(clutter_lo, clutter_hi + 1))
        placed = 0
        for _a in range(n_clut * 4):
            if placed >= n_clut:
                break
            cr = int(rng.integers(0, S))
            cc = int(rng.integers(0, S))
            if board[cr, cc] != 0:
                continue
            if abs(cr - r0) <= 2 and abs(cc - c0) <= 2:
                continue
            dd = (cc - cr) - d0
            if -3 <= dd <= 2 and cr >= r0 - 1 and cc >= c0 - 1:
                continue
            board[cr, cc] = 1 if rng.random() < 0.5 else -1
            placed += 1

        sym = int(rng.integers(0, 8))
        b_sym = _apply_d4_np(board, sym)
        if not _board_is_valid_np(b_sym):
            continue
        tr, tc = _transform_coord(r0, c0, S, sym)
        ar, ac = _transform_coord(r0 + 2, c0, S, sym)
        l1r, l1c = _transform_coord(r0 + 1, c0, S, sym)
        l2r, l2c = _transform_coord(r0, c0 + 1, S, sym)
        target_sq = tr * S + tc
        atari_sq = ar * S + ac

        fb = _set_fast_go_board(b_sym, to_move=1, komi=6.5, last1=l1r * S + l1c, last2=l2r * S + l2c, move_count=7 + placed)
        if not fb.is_legal(atari_sq):
            continue
        cap, plies = _solve_ladder_fast(fb, target_sq, max_plies=72)
        if int(cap) != want_captured:
            continue
        if want_captured == 0 and plies < max(4, 2 * dist - 4):
            continue

        sp, gl = fb.extract_features()
        lm = fb.legal_mask()
        # Exact Go tactical policy: play forced ladder atari if capture works, else pass/tenuki (don't blunder!)
        pol = atari_sq if want_captured == 1 else fb.pass_action
        val = 1.0 if want_captured == 1 else -1.0
        return sp, gl, pol, val, lm
    return None


def _play_clustered_walk(S: int, n_moves: int, rng: np.random.Generator) -> FastGoBoard:
    """Play a fast locally clustered midgame walk on `FastGoBoard(S)` (`go_core.dll`)."""
    fb = FastGoBoard(board_size=S, komi=6.5, use_superko=False)
    for step in range(n_moves):
        lm = fb.legal_mask()[:-1]
        leg = np.flatnonzero(lm)
        if leg.size == 0:
            break
        if step > 0 and rng.random() < 0.78:
            arr = fb.board_array()
            occ = np.argwhere(arr != 0)
            if occ.shape[0] > 0:
                anchor = occ[int(rng.integers(0, occ.shape[0]))]
                r0, c0 = int(anchor[0]), int(anchor[1])
                cands = []
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        rr, cc = r0 + dr, c0 + dc
                        if 0 <= rr < S and 0 <= cc < S and lm[rr * S + cc]:
                            cands.append(rr * S + cc)
                if cands:
                    fb.play(int(cands[int(rng.integers(0, len(cands)))]))
                    continue
        fb.play(int(leg[int(rng.integers(0, leg.size))]))
    return fb


def _gen_atari_sample(S: int, want_capture: int, rng: np.random.Generator) -> Optional[tuple[np.ndarray, np.ndarray, int, float, np.ndarray]]:
    """Generate certified Atari Capture (want_capture=1) or Atari Rescue/Dead-Atari (want_capture=0) via `go_core.dll`."""
    lo_m = 10 if S == 9 else (14 if S == 13 else 18)
    hi_m = 26 if S == 9 else (34 if S == 13 else 44)
    for _ in range(48):
        fb = _play_clustered_walk(S, int(rng.integers(lo_m, hi_m + 1)), rng)
        arr = fb.board_array()
        tm = fb.to_move
        opp = -tm
        _, colors, stones_l, libs_l = _decompose_chains_np(arr)

        opp_atari = [(len(st), next(iter(lb))) for col, st, lb in zip(colors, stones_l, libs_l) if col == opp and len(lb) == 1]
        own_atari = [(len(st), next(iter(lb))) for col, st, lb in zip(colors, stones_l, libs_l) if col == tm and len(lb) == 1]

        if want_capture == 1:
            if len(opp_atari) != 1 or len(own_atari) > 0:
                continue
            sz, cap_sq = opp_atari[0]
            if not fb.is_legal(cap_sq):
                continue
            nxt = fb.clone()
            nxt.play(cap_sq)
            _, post_libs = _chain_and_libs_at(nxt.board_array(), cap_sq)
            if len(post_libs) < 2:
                continue
            sp, gl = fb.extract_features()
            return sp, gl, cap_sq, 1.0, fb.legal_mask()
        else:
            if len(own_atari) != 1 or len(opp_atari) > 0:
                continue
            sz, esc_sq = own_atari[0]
            if not fb.is_legal(esc_sq):
                continue
            nxt = fb.clone()
            nxt.play(esc_sq)
            _, post_libs = _chain_and_libs_at(nxt.board_array(), esc_sq)
            sp, gl = fb.extract_features()
            if len(post_libs) >= 2:
                return sp, gl, esc_sq, 1.0, fb.legal_mask()
            else:
                # Self-atari dead chain -> correct move is tenuki/pass, outcome -1.0!
                return sp, gl, fb.pass_action, -1.0, fb.legal_mask()
    return None


def _solve_semeai_4ply(fb: FastGoBoard, own_anchor: int, opp_anchor: int) -> tuple[Optional[int], float]:
    """Exact 4-ply tactical capturing-race solver on `FastGoBoard` (`go_core.dll`) for 2-liberty semeai."""
    tm = fb.to_move
    arr = fb.board_array()
    _, opp_libs = _chain_and_libs_at(arr, opp_anchor)
    _, own_libs = _chain_and_libs_at(arr, own_anchor)
    if len(opp_libs) != 2 or len(own_libs) < 2:
        return None, 0.0

    winning_moves: list[int] = []
    for m1 in opp_libs:
        if not fb.is_legal(m1):
            continue
        b1 = fb.clone()
        b1.play(m1)
        a1 = b1.board_array()
        # Did m1 self-atari our own chain into 1 lib while opponent can capture us?
        _, own_l1 = _chain_and_libs_at(a1, own_anchor)
        _, opp_l1 = _chain_and_libs_at(a1, opp_anchor)
        if len(opp_l1) == 0:
            winning_moves.append(m1)
            continue
        if len(opp_l1) != 1:
            continue
        # Opponent replies trying to escape or capture our anchor
        opp_escapes = False
        opp_cands = list(opp_l1)
        if len(own_l1) == 1:
            opp_cands.append(next(iter(own_l1)))
        for m2 in set(opp_cands):
            if not b1.is_legal(m2):
                continue
            b2 = b1.clone()
            b2.play(m2)
            a2 = b2.board_array()
            if int(a2.reshape(-1)[own_anchor]) != tm:
                opp_escapes = True
                break
            _, opp_l2 = _chain_and_libs_at(a2, opp_anchor)
            if len(opp_l2) >= 2:
                opp_escapes = True
                break
            # Check if we can immediately capture opponent at ply 3
            if len(opp_l2) == 1 and not b2.is_legal(next(iter(opp_l2))):
                opp_escapes = True
                break
        if not opp_escapes:
            winning_moves.append(m1)

    if len(winning_moves) == 1:
        return winning_moves[0], 1.0
    if len(winning_moves) == 0:
        return fb.pass_action, -1.0
    # If both win, prefer the one leaving more friendly liberties
    best_m = winning_moves[0]
    best_l = -1
    for m in winning_moves:
        b1 = fb.clone()
        b1.play(m)
        _, ol = _chain_and_libs_at(b1.board_array(), own_anchor)
        if len(ol) > best_l:
            best_l = len(ol)
            best_m = m
    return best_m, 1.0


def _gen_semeai_sample(S: int, rng: np.random.Generator) -> Optional[tuple[np.ndarray, np.ndarray, int, float, np.ndarray]]:
    """Generate certified 2-liberty tactical semeai / capturing race sample on `S x S` via `go_core.dll`."""
    lo_m = 14 if S == 9 else (20 if S == 13 else 26)
    hi_m = 32 if S == 9 else (42 if S == 13 else 56)
    for _ in range(64):
        fb = _play_clustered_walk(S, int(rng.integers(lo_m, hi_m + 1)), rng)
        arr = fb.board_array()
        tm = fb.to_move
        opp = -tm
        cid, colors, stones_l, libs_l = _decompose_chains_np(arr)
        # Ensure zero 1-lib chains so the 2-lib race is the exact focal tactic
        if any(len(lb) == 1 for lb in libs_l):
            continue
        opp_2 = [i for i, (col, st, lb) in enumerate(zip(colors, stones_l, libs_l)) if col == opp and len(lb) == 2 and len(st) >= 2]
        if not opp_2:
            continue
        # Find an opponent 2-lib chain adjacent to a friendly 2-lib (or 3-lib) chain
        for oi in opp_2:
            adj_own_ci = -1
            for u in stones_l[oi]:
                r, c = divmod(u, S)
                for v in (
                    ([u - S] if r > 0 else [])
                    + ([u + S] if r + 1 < S else [])
                    + ([u - 1] if c > 0 else [])
                    + ([u + 1] if c + 1 < S else [])
                ):
                    ci = int(cid[v])
                    if ci >= 0 and colors[ci] == tm and len(libs_l[ci]) == 2:
                        adj_own_ci = ci
                        break
                if adj_own_ci >= 0:
                    break
            if adj_own_ci < 0:
                continue
            pol, val = _solve_semeai_4ply(fb, stones_l[adj_own_ci][0], stones_l[oi][0])
            if pol is None:
                continue
            sp, gl = fb.extract_features()
            return sp, gl, pol, val, fb.legal_mask()
    return None


def generate_multiscale_tactical_dataset(
    board_size: int,
    num_samples: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Generate a certified 3-family Go tactical dataset (40% Ladder, 30% Atari, 30% Semeai) on `S x S`."""
    rng = np.random.default_rng(seed)
    S = int(board_size)
    n_lad = int(round(num_samples * 0.40))
    n_ata = int(round(num_samples * 0.30))
    n_sem = num_samples - n_lad - n_ata

    sp_l: list[np.ndarray] = []
    gl_l: list[np.ndarray] = []
    pol_l: list[int] = []
    val_l: list[float] = []
    lm_l: list[np.ndarray] = []
    fam_l: list[int] = []  # 0=ladder, 1=atari, 2=semeai

    # Family 0: Ladders (50/50 capture vs escape)
    for i in range(n_lad):
        res = None
        while res is None:
            res = _gen_ladder_sample(S, i % 2, rng)
        sp, gl, pol, val, lm = res
        sp_l.append(sp); gl_l.append(gl); pol_l.append(pol); val_l.append(val); lm_l.append(lm); fam_l.append(0)

    # Family 1: Atari (50/50 capture vs rescue/dead-atari)
    for i in range(n_ata):
        res = None
        while res is None:
            res = _gen_atari_sample(S, i % 2, rng)
        sp, gl, pol, val, lm = res
        sp_l.append(sp); gl_l.append(gl); pol_l.append(pol); val_l.append(val); lm_l.append(lm); fam_l.append(1)

    # Family 2: 2-Liberty Semeai
    for _ in range(n_sem):
        res = None
        while res is None:
            res = _gen_semeai_sample(S, rng)
        sp, gl, pol, val, lm = res
        sp_l.append(sp); gl_l.append(gl); pol_l.append(pol); val_l.append(val); lm_l.append(lm); fam_l.append(2)

    perm = rng.permutation(len(pol_l))
    return {
        "spatial": np.stack(sp_l, axis=0)[perm].astype(np.float32),
        "global": np.stack(gl_l, axis=0)[perm].astype(np.float32),
        "policy": np.array(pol_l, dtype=np.int64)[perm],
        "value": np.array(val_l, dtype=np.float32)[perm],
        "legal": np.stack(lm_l, axis=0)[perm].astype(np.bool_),
        "family": np.array(fam_l, dtype=np.int64)[perm],
    }


# ---------------------------------------------------------------------------
# Part 1 Runner: 9x9 Train -> 9x9 / 13x13 / 19x19 Zero-Shot + Causal Knockout
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_tactical_split(
    model: nn.Module,
    data: dict[str, np.ndarray],
    board_size: int,
    device: torch.device,
    *,
    batch_size: int = 32,
    ablate_ray: bool = False,
    ablate_plaquette: bool = False,
    ablate_soliton: bool = False,
) -> dict[str, Any]:
    model.eval()
    sp = torch.from_numpy(data["spatial"])
    gl = torch.from_numpy(data["global"])
    pol_t = torch.from_numpy(data["policy"])
    val_t = torch.from_numpy(data["value"])
    lm = torch.from_numpy(data["legal"])
    fam = torch.from_numpy(data["family"])

    is_hopf = isinstance(model, MultiScaleHopfV6GoNet)
    pol_ok_l, val_err_l, val_sign_l = [], [], []
    for i in range(0, sp.shape[0], batch_size):
        xb = sp[i : i + batch_size].to(device)
        gb = gl[i : i + batch_size].to(device)
        pt = pol_t[i : i + batch_size].to(device)
        vt = val_t[i : i + batch_size].to(device)
        lmb = lm[i : i + batch_size].to(device).clone()
        lmb.scatter_(1, pt.unsqueeze(1), True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if is_hopf:
                out = model(xb, gb, ablate_ray=ablate_ray, ablate_plaquette=ablate_plaquette, ablate_soliton=ablate_soliton)
            else:
                out = model(xb, gb)
        pl = out.policy_logits.float().masked_fill(~lmb, -1e9)
        vp = out.value_pred.float()
        pol_ok_l.append((pl.argmax(dim=-1) == pt).float().cpu())
        val_err_l.append((vp - vt).abs().cpu())
        val_sign_l.append(((vp > 0.0) == (vt > 0.0)).float().cpu())

    pol_ok = torch.cat(pol_ok_l)
    val_err = torch.cat(val_err_l)
    val_sign = torch.cat(val_sign_l)

    fam_names = {0: "ladder", 1: "atari", 2: "semeai"}
    by_fam: dict[str, dict[str, float]] = {}
    for fid, fname in fam_names.items():
        m = fam == fid
        if bool(m.any()):
            by_fam[fname] = {
                "count": int(m.sum().item()),
                "top1_move_acc_pct": round(float(pol_ok[m].mean().item() * 100.0), 2),
                "value_mae": round(float(val_err[m].mean().item()), 4),
                "value_sign_acc_pct": round(float(val_sign[m].mean().item() * 100.0), 2),
            }

    return {
        "board_size": board_size,
        "top1_move_acc_pct": round(float(pol_ok.mean().item() * 100.0), 2),
        "value_mae": round(float(val_err.mean().item()), 4),
        "value_sign_acc_pct": round(float(val_sign.mean().item() * 100.0), 2),
        "by_family": by_fam,
    }


def run_part1_multiscale_tactical(
    *,
    device: torch.device,
    seed: int,
    train_samples: int = 4200,
    test_samples: int = 750,
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 2.5e-3,
) -> dict[str, Any]:
    print("\n=== [Part 1] Zero-Shot Multi-Scale Go Tactical Generalization (9x9 Train -> 9x9, 13x13, 19x19 Test) ===", flush=True)
    t_gen = time.perf_counter()
    ds_tr9 = generate_multiscale_tactical_dataset(9, train_samples, seed=seed)
    ds_te9 = generate_multiscale_tactical_dataset(9, test_samples, seed=seed + 1000)
    ds_te13 = generate_multiscale_tactical_dataset(13, test_samples, seed=seed + 2000)
    ds_te19 = generate_multiscale_tactical_dataset(19, test_samples, seed=seed + 3000)
    print(
        f"  Generated 4 certified datasets via go_core.dll in {time.perf_counter()-t_gen:.1f}s "
        f"(train9={train_samples}, te9/te13/te19={test_samples} each)",
        flush=True,
    )

    hopf_cfg = MultiScaleHopfV6GoConfig(
        spinor_channels=4, complex_dim=56, num_blocks=3, num_heads=4, ffn_mult=2.5, head_hidden=64, soliton_hidden=32
    )
    hopf_ref = MultiScaleHopfV6GoNet(hopf_cfg)
    rope_cfg, budget = match_go_rope_resnet_iso_budget(hopf_ref, board_size=9, max_param_rel_diff=0.03)
    print(
        f"  Strict Iso-Budget (9x9): HopfV6-Go P={budget['hopf_params']:,} MACs={budget['hopf_macs_9x9']/1e6:.2f}M | "
        f"RoPE2D-ResNet-Go(res={rope_cfg.num_res_blocks},att={rope_cfg.num_attn_blocks},D={rope_cfg.embed_dim},M={rope_cfg.mlp_hidden}) "
        f"P={budget['baseline_params']:,} ({budget['param_rel_diff']*100:+.2f}%) "
        f"MACs={budget['baseline_macs_9x9']/1e6:.2f}M ({budget['mac_rel_diff']*100:+.2f}%)",
        flush=True,
    )
    del hopf_ref

    tr_sp = torch.from_numpy(ds_tr9["spatial"]).to(device)
    tr_gl = torch.from_numpy(ds_tr9["global"]).to(device)
    tr_pol = torch.from_numpy(ds_tr9["policy"]).to(device)
    tr_val = torch.from_numpy(ds_tr9["value"]).to(device)
    tr_lm = torch.from_numpy(ds_tr9["legal"]).to(device)
    d4_tbl9 = _build_d4_action_table(9).to(device)

    out_res: dict[str, Any] = {
        "train_samples_9x9": train_samples,
        "test_samples_per_scale": test_samples,
        "epochs": epochs,
        "budget_9x9": budget,
        "models": {},
    }

    specs = [
        ("HopfV6-Go", lambda: MultiScaleHopfV6GoNet(hopf_cfg), True),
        ("RoPE2D-ResNet-Go", lambda: MultiScaleRoPE2DResNetGo(rope_cfg), False),
    ]
    n_tr = tr_sp.shape[0]
    total_steps = max(1, epochs * math.ceil(n_tr / batch_size))

    for name, ctor, is_hopf in specs:
        _cleanup_gpu()
        _reset_peak_vram(device)
        torch.manual_seed(seed)
        np.random.seed(seed)

        model = ctor().to(device)
        params = count_params(model)
        macs_9 = model.exact_macs(9)
        macs_13 = model.exact_macs(13)
        macs_19 = model.exact_macs(19)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))
        step_idx = 0
        t0 = time.perf_counter()

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, batch_size):
                step_idx += 1
                lr_now = _cosine_lr(step_idx, total_steps, lr)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
                idx = perm[i : i + batch_size]
                xb = tr_sp[idx]
                gb = tr_gl[idx]
                pb = tr_pol[idx]
                vb = tr_val[idx]
                lmb = tr_lm[idx]

                sym = int(torch.randint(0, 8, (1,)).item())
                if sym != 0:
                    xb = _d4_spatial(xb, sym)
                    pb = d4_tbl9[sym, pb]
                    lmb = _d4_policy(lmb.float(), sym, 9) > 0.5
                lmb = lmb.clone()
                lmb.scatter_(1, pb.unsqueeze(1), True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(xb, gb)
                    pl = out.policy_logits.float().masked_fill(~lmb, -1e4)
                    l_pol = F.cross_entropy(pl, pb)
                    l_val = F.mse_loss(out.value_pred.float(), vb)
                    loss = 1.2 * l_pol + 1.5 * l_val + 0.005 * out.link_energy.float()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

        elapsed = time.perf_counter() - t0
        ev9 = _eval_tactical_split(model, ds_te9, 9, device, batch_size=64)
        ev13 = _eval_tactical_split(model, ds_te13, 13, device, batch_size=32)
        ev19 = _eval_tactical_split(model, ds_te19, 19, device, batch_size=16)

        knockouts: Optional[dict[str, Any]] = None
        if is_hopf:
            knockouts = {}
            for kname, kw in (
                ("ablate_ray", {"ablate_ray": True}),
                ("ablate_plaquette", {"ablate_plaquette": True}),
                ("ablate_soliton", {"ablate_soliton": True}),
                ("ablate_ray_and_plaquette", {"ablate_ray": True, "ablate_plaquette": True}),
            ):
                knockouts[kname] = {
                    "9x9": _eval_tactical_split(model, ds_te9, 9, device, batch_size=64, **kw),
                    "13x13": _eval_tactical_split(model, ds_te13, 13, device, batch_size=32, **kw),
                    "19x19": _eval_tactical_split(model, ds_te19, 19, device, batch_size=16, **kw),
                }

        vram_gb = _peak_vram_gb(device)
        out_res["models"][name] = {
            "params": params,
            "macs_9x9": macs_9,
            "macs_13x13": macs_13,
            "macs_19x19": macs_19,
            "eval_9x9_id": ev9,
            "eval_13x13_zeroshot": ev13,
            "eval_19x19_zeroshot": ev19,
            "causal_knockouts": knockouts,
            "train_sec": round(elapsed, 2),
            "peak_vram_gb": vram_gb,
        }
        print(
            f"  [{name:18s}] P={params:7,d} M9={macs_9/1e6:5.2f}M | "
            f"9x9(ID): Top1={ev9['top1_move_acc_pct']:5.2f}% ValMAE={ev9['value_mae']:.3f} | "
            f"13x13(ZS): Top1={ev13['top1_move_acc_pct']:5.2f}% ValMAE={ev13['value_mae']:.3f} | "
            f"19x19(ZS): Top1={ev19['top1_move_acc_pct']:5.2f}% ValMAE={ev19['value_mae']:.3f} | "
            f"{elapsed:.1f}s | VRAM={vram_gb:.2f}GB",
            flush=True,
        )
        for tag, ev in (("9x9", ev9), ("13x13", ev13), ("19x19", ev19)):
            bf = ev["by_family"]
            print(
                f"    {tag:5s} by family -> Ladder: {bf['ladder']['top1_move_acc_pct']:5.2f}% (MAE={bf['ladder']['value_mae']:.3f}) | "
                f"Atari: {bf['atari']['top1_move_acc_pct']:5.2f}% (MAE={bf['atari']['value_mae']:.3f}) | "
                f"Semeai: {bf['semeai']['top1_move_acc_pct']:5.2f}% (MAE={bf['semeai']['value_mae']:.3f})",
                flush=True,
            )
        if knockouts is not None:
            for kname, kd in knockouts.items():
                print(
                    f"    Knockout [{kname:24s}] -> 9x9 Top1={kd['9x9']['top1_move_acc_pct']:5.2f}% MAE={kd['9x9']['value_mae']:.3f} | "
                    f"13x13 Top1={kd['13x13']['top1_move_acc_pct']:5.2f}% | "
                    f"19x19 Top1={kd['19x19']['top1_move_acc_pct']:5.2f}%",
                    flush=True,
                )

        del model, opt
        _cleanup_gpu()

    del tr_sp, tr_gl, tr_pol, tr_val, tr_lm
    _cleanup_gpu()
    return out_res


# ---------------------------------------------------------------------------
# Part 2: 9x9 Go C++20 `go_tree.dll` MCTS Oracle Dataset + Live 40-Game H2H
# ---------------------------------------------------------------------------


def _neighbor_sum_4(x: np.ndarray) -> np.ndarray:
    """Fast vectorized 4-neighbor sum on `[B, 9, 9]` float32 array."""
    out = np.zeros_like(x)
    out[:, 1:, :] += x[:, :-1, :]
    out[:, :-1, :] += x[:, 1:, :]
    out[:, :, 1:] += x[:, :, :-1]
    out[:, :, :-1] += x[:, :, 1:]
    return out


def _fast_tactical_leaf_eval(sp: np.ndarray, gl: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ultra-fast vectorized NumPy tactical + influence leaf evaluator for `go_tree.dll` dataset generation.

    Uses the 14 spatial channels directly emitted by C++20 `go_core.dll` / `go_tree.dll`:
      0:own, 1:opp, 2:empty, 3:legal, 4..6:own_1/2/3+lib, 7..9:opp_1/2/3+lib, 10:last1, 11:last2, 12:ko, 13:bdist
    """
    B = sp.shape[0]
    own = sp[:, 0]
    opp = sp[:, 1]
    emp = sp[:, 2]
    leg = sp[:, 3]
    own1 = sp[:, 4]
    own2 = sp[:, 5]
    opp1 = sp[:, 7]
    opp2 = sp[:, 8]
    last1 = sp[:, 10]
    bdist = sp[:, 13]

    # 3-step territory influence diffusion for value & score estimate
    inf = own - opp
    for _ in range(3):
        inf = 0.55 * inf + 0.1125 * _neighbor_sum_4(inf)
    # Side-to-move komi adjustment: gl[:, 3] is 1.0 if Black else 0.0; gl[:, 4] = komi / 10.0
    komi_val = gl[:, 4] * 10.0
    komi_stm = np.where(gl[:, 3] > 0.5, -komi_val, komi_val)
    # Scale influence + liberty balance to approximate Chinese Tromp-Taylor score
    lib_bonus = 0.6 * (own2.sum(axis=(1, 2)) - opp2.sum(axis=(1, 2))) + 1.5 * (opp1.sum(axis=(1, 2)) - own1.sum(axis=(1, 2)))
    score_est = (inf.sum(axis=(1, 2)) * 1.15 + lib_bonus + komi_stm).astype(np.float32)
    winrate = np.tanh(score_est / 10.0).astype(np.float32)

    # Tactical policy logits on 81 intersections + pass
    adj_opp1 = _neighbor_sum_4(opp1)
    adj_own1 = _neighbor_sum_4(own1)
    adj_opp2 = _neighbor_sum_4(opp2)
    adj_own = _neighbor_sum_4(own)
    adj_opp = _neighbor_sum_4(opp)
    adj_emp = _neighbor_sum_4(emp)
    adj_last = _neighbor_sum_4(last1)

    # Avoid filling obvious 4-friendly eyes
    own_eye = (adj_own >= 3.5) & (adj_emp < 0.5) & (adj_opp < 0.5)
    # Prefer 3rd/4th line in opening (bdist in [0.5, 0.75])
    line_pref = np.where((bdist >= 0.45) & (bdist <= 0.80), 0.7, np.where(bdist < 0.1, -0.9, 0.15))

    logits_2d = (
        3.2 * adj_opp1
        + 2.4 * adj_own1
        + 1.0 * adj_opp2
        + 0.45 * adj_last
        + 0.35 * ((adj_own > 0) & (adj_opp > 0)).astype(np.float32)
        + line_pref
        - 3.5 * own_eye.astype(np.float32)
    )
    logits_2d = np.where(leg > 0.5, logits_2d, -20.0)
    # Pass logit rises smoothly when few good moves remain (high ply)
    ply_frac = gl[:, 0]
    pass_logit = (np.where(ply_frac > 0.75, 0.5 + 3.0 * (ply_frac - 0.75), -2.5)).astype(np.float32)[:, None]
    pol_logits = np.concatenate([logits_2d.reshape(B, 81), pass_logit], axis=1).astype(np.float32)
    return winrate, score_est, pol_logits


def generate_go9_mcts_dataset(
    num_games: int = 200,
    *,
    komi: float = 6.5,
    oracle_sims: int = 128,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Generate fresh 9x9 Go MCTS-labeled games via ultra-fast C++20 `go_tree.dll`."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    tree = FastGoPUCTSearch(board_size=9, komi=komi, use_superko=True, max_batch=16)

    sp_l, gl_l, pi_l, sc_l, win_l, own_l, lm_l, gid_l = [], [], [], [], [], [], [], []
    total_sims = 0
    total_moves = 0

    for g in range(num_games):
        board = FastGoBoard(board_size=9, komi=komi, use_superko=True)
        tree.reset(board)
        traj: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
        for ply in range(110):
            if board.is_terminal():
                break
            cfg = GoSearchConfig(
                num_sims=oracle_sims,
                batch_leaves=16,
                c_puct=1.5,
                score_weight=0.15,
                dirichlet_alpha=0.25 if ply < 24 else 0.0,
                dirichlet_eps=0.25 if ply < 24 else 0.0,
                lcb_z=1.5,
                seed=int(rng.integers(1, 1 << 30)),
            )
            res = tree.search(_fast_tactical_leaf_eval, board=board if ply == 0 else None, cfg=cfg, reuse_tree=(ply > 0))
            total_sims += res.sims_done
            total_moves += 1

            sp, gl = board.extract_features()
            lm = board.legal_mask()
            pi = res.policy.copy()
            pi[~lm] = 0.0
            s_pi = float(pi.sum())
            if s_pi > 1e-6:
                pi /= s_pi
            else:
                pi[res.best_move] = 1.0

            if ply >= 2:
                traj.append((sp, gl, pi, lm, board.to_move))

            # Sample from visit distribution in first 12 plies for rich game diversity, greedy thereafter
            if ply < 12 and s_pi > 1e-6:
                temp_p = np.power(np.maximum(pi, 0.0), 1.35)
                temp_p /= max(1e-9, float(temp_p.sum()))
                act = int(rng.choice(82, p=temp_p))
                if not board.is_legal(act):
                    act = res.best_move
            else:
                act = res.best_move

            board.play(act)
            if not tree.advance_root(act):
                tree.reset(board)

        b_score, own_abs = board.tromp_taylor_score()
        for sp, gl, pi, lm, tm in traj:
            rel_sc = b_score if tm == 1 else -b_score
            rel_win = 1.0 if rel_sc > 0.0 else -1.0
            rel_own = (own_abs.astype(np.float32) * float(tm))
            sp_l.append(sp); gl_l.append(gl); pi_l.append(pi); lm_l.append(lm)
            sc_l.append(rel_sc); win_l.append(rel_win); own_l.append(rel_own); gid_l.append(g)

    dt = time.perf_counter() - t0
    ds = {
        "spatial": np.stack(sp_l, axis=0).astype(np.float32),
        "global": np.stack(gl_l, axis=0).astype(np.float32),
        "policy_dist": np.stack(pi_l, axis=0).astype(np.float32),
        "score": np.array(sc_l, dtype=np.float32),
        "value": np.array(win_l, dtype=np.float32),
        "ownership": np.stack(own_l, axis=0).astype(np.float32),
        "legal": np.stack(lm_l, axis=0).astype(np.bool_),
        "game_id": np.array(gid_l, dtype=np.int32),
    }
    stats = {
        "num_games": num_games,
        "num_positions": int(len(gid_l)),
        "oracle_sims_per_move": oracle_sims,
        "total_sims": int(total_sims),
        "gen_seconds": round(dt, 2),
        "oracle_sims_per_sec": round(float(total_sims) / max(1e-6, dt), 1),
        "cpp_go_core": has_cpp_go_core(),
        "cpp_go_tree": has_cpp_go_tree(),
    }
    return ds, stats


def _generate_diverse_4ply_openings(num_openings: int, komi: float, seed: int) -> list[list[int]]:
    """Generate `num_openings` distinct legal 4-ply openings on 9x9 Go (avoiding 1st-line edges)."""
    rng = np.random.default_rng(seed)
    # 3rd/4th/5th line interior coordinates (rows/cols 2..6) for rich balanced Go openings
    core_pts = [r * 9 + c for r in range(2, 7) for c in range(2, 7)]
    openings: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    while len(openings) < num_openings:
        b = FastGoBoard(board_size=9, komi=komi, use_superko=True)
        moves: list[int] = []
        ok = True
        for _ in range(4):
            cand = [sq for sq in core_pts if b.is_legal(sq)]
            if not cand:
                ok = False
                break
            m = int(cand[int(rng.integers(0, len(cand)))])
            b.play(m)
            moves.append(m)
        key = tuple(moves)
        if ok and key not in seen:
            seen.add(key)
            openings.append(moves)
    return openings


def _make_torch_mcts_eval(model: nn.Module, device: torch.device):
    model.eval()

    @torch.no_grad()
    def _eval(sp_np: np.ndarray, gl_np: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xb = torch.from_numpy(sp_np).to(device, non_blocking=True)
        gb = torch.from_numpy(gl_np).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(xb, gb)
        return (
            out.value_pred.float().cpu().numpy(),
            out.score_pred.float().cpu().numpy(),
            out.policy_logits.float().cpu().numpy(),
        )

    return _eval


def _paired_elo_bootstrap(
    pair_scores: np.ndarray,
    *,
    num_resamples: int = 10000,
    seed: int = 2026,
) -> dict[str, float]:
    """Paired bootstrap 95% Elo CI over `N_pairs` opening blocks (each entry in `{0.0, 0.5, 1.0}`)."""
    rng = np.random.default_rng(seed)
    n = int(pair_scores.shape[0])
    p_obs = float(pair_scores.mean())

    def _p_to_elo(p: float) -> float:
        p_c = max(0.01, min(0.99, p))
        return 400.0 * math.log10(p_c / (1.0 - p_c))

    idx = rng.integers(0, n, size=(num_resamples, n))
    boot_p = pair_scores[idx].mean(axis=1)
    boot_elo = np.array([_p_to_elo(float(x)) for x in boot_p], dtype=np.float64)
    p_lo, p_hi = np.percentile(boot_p, [2.5, 97.5])
    e_lo, e_hi = np.percentile(boot_elo, [2.5, 97.5])
    p_two = min(1.0, 2.0 * min(float((boot_p <= 0.5).mean()), float((boot_p >= 0.5).mean())))
    return {
        "win_rate_pct": round(p_obs * 100.0, 2),
        "win_rate_ci95_low_pct": round(float(p_lo * 100.0), 2),
        "win_rate_ci95_high_pct": round(float(p_hi * 100.0), 2),
        "elo_diff": round(_p_to_elo(p_obs), 1),
        "elo_ci95_low": round(float(e_lo), 1),
        "elo_ci95_high": round(float(e_hi), 1),
        "p_value_two_sided": float(f"{p_two:.4e}"),
    }


def run_part2_go9_mcts_h2h(
    *,
    device: torch.device,
    seed: int,
    num_data_games: int = 120,
    oracle_sims: int = 96,
    train_epochs: int = 18,
    batch_size: int = 128,
    lr: float = 2.5e-3,
    match_pairs: int = 20,
    match_sims: int = 128,
    komi: float = 6.5,
) -> dict[str, Any]:
    print(
        f"\n=== [Part 2] 9x9 Go C++20 go_tree.dll MCTS Dataset + Live {2*match_pairs}-Game Paired H2H (komi={komi}, sims={match_sims}) ===",
        flush=True,
    )
    ds, gen_stats = generate_go9_mcts_dataset(
        num_games=num_data_games, komi=komi, oracle_sims=oracle_sims, seed=seed
    )
    print(
        f"  Generated {gen_stats['num_positions']:,} positions from {num_data_games} MCTS games in "
        f"{gen_stats['gen_seconds']:.1f}s ({gen_stats['oracle_sims_per_sec']:,.0f} sims/s)",
        flush=True,
    )

    # Leakage-free game-ID split (85% train / 15% val)
    gids = ds["game_id"]
    uniq_g = np.unique(gids)
    rng_sp = np.random.default_rng(seed + 99)
    rng_sp.shuffle(uniq_g)
    n_val_g = max(10, int(round(len(uniq_g) * 0.15)))
    val_g_set = set(int(g) for g in uniq_g[:n_val_g])
    val_mask = np.array([int(g) in val_g_set for g in gids], dtype=np.bool_)
    tr_mask = ~val_mask
    assert set(int(g) for g in gids[tr_mask]).isdisjoint(set(int(g) for g in gids[val_mask]))

    tr_sp = torch.from_numpy(ds["spatial"][tr_mask]).to(device)
    tr_gl = torch.from_numpy(ds["global"][tr_mask]).to(device)
    tr_pi = torch.from_numpy(ds["policy_dist"][tr_mask]).to(device)
    tr_sc = torch.from_numpy(ds["score"][tr_mask]).to(device)
    tr_vl = torch.from_numpy(ds["value"][tr_mask]).to(device)
    tr_ow = torch.from_numpy(ds["ownership"][tr_mask]).to(device)
    tr_lm = torch.from_numpy(ds["legal"][tr_mask]).to(device)

    va_sp = torch.from_numpy(ds["spatial"][val_mask]).to(device)
    va_gl = torch.from_numpy(ds["global"][val_mask]).to(device)
    va_pi = torch.from_numpy(ds["policy_dist"][val_mask]).to(device)
    va_sc = torch.from_numpy(ds["score"][val_mask]).to(device)
    va_vl = torch.from_numpy(ds["value"][val_mask]).to(device)
    va_ow = torch.from_numpy(ds["ownership"][val_mask]).to(device)
    va_lm = torch.from_numpy(ds["legal"][val_mask]).to(device)

    hopf_cfg = MultiScaleHopfV6GoConfig(
        spinor_channels=4, complex_dim=56, num_blocks=3, num_heads=4, ffn_mult=2.5, head_hidden=64, soliton_hidden=32
    )
    hopf_model = MultiScaleHopfV6GoNet(hopf_cfg)
    rope_cfg, budget = match_go_rope_resnet_iso_budget(hopf_model, board_size=9, max_param_rel_diff=0.03)
    rope_model = MultiScaleRoPE2DResNetGo(rope_cfg)

    print(
        f"  Split: train={int(tr_mask.sum()):,} pos ({len(uniq_g)-n_val_g} games) | "
        f"val={int(val_mask.sum()):,} pos ({n_val_g} games, 0 game overlap)",
        flush=True,
    )

    trained_models: dict[str, nn.Module] = {}
    val_reports: dict[str, Any] = {}
    n_tr = tr_sp.shape[0]
    total_steps = max(1, train_epochs * math.ceil(n_tr / batch_size))

    for name, model in (("HopfV6-Go9", hopf_model), ("RoPE2D-Go9", rope_model)):
        _cleanup_gpu()
        _reset_peak_vram(device)
        torch.manual_seed(seed + 7)
        np.random.seed(seed + 7)
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))
        step_idx = 0
        t0 = time.perf_counter()

        for _ep in range(1, train_epochs + 1):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, batch_size):
                step_idx += 1
                lr_now = _cosine_lr(step_idx, total_steps, lr)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
                idx = perm[i : i + batch_size]
                xb = tr_sp[idx]
                gb = tr_gl[idx]
                pib = tr_pi[idx]
                scb = tr_sc[idx]
                vlb = tr_vl[idx]
                owb = tr_ow[idx]
                lmb = tr_lm[idx]

                sym = int(torch.randint(0, 8, (1,)).item())
                if sym != 0:
                    xb = _d4_spatial(xb, sym)
                    owb = _d4_spatial(owb, sym)
                    pib = _d4_policy(pib, sym, 9)
                    lmb = _d4_policy(lmb.float(), sym, 9) > 0.5

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(xb, gb)
                    pl = out.policy_logits.float().masked_fill(~lmb, -1e4)
                    l_pol = -(pib * F.log_softmax(pl, dim=-1)).sum(dim=-1).mean()
                    l_val = F.mse_loss(out.value_pred.float(), vlb)
                    l_sc = F.smooth_l1_loss(out.score_pred.float(), scb, beta=4.0)
                    l_own = F.binary_cross_entropy_with_logits(out.ownership_logits.float(), 0.5 * (owb + 1.0))
                    loss = 1.5 * l_pol + 1.8 * l_val + 0.15 * l_sc + 1.5 * l_own + 0.005 * out.link_energy.float()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

        elapsed = time.perf_counter() - t0
        model.eval()
        with torch.no_grad():
            pol_ce_s, pol_ok_s, val_err_s, sc_err_s, own_ok_s = [], [], [], [], []
            for i in range(0, va_sp.shape[0], 128):
                xb = va_sp[i : i + 128]
                gb = va_gl[i : i + 128]
                pib = va_pi[i : i + 128]
                scb = va_sc[i : i + 128]
                vlb = va_vl[i : i + 128]
                owb = va_ow[i : i + 128]
                lmb = va_lm[i : i + 128]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(xb, gb)
                pl = out.policy_logits.float().masked_fill(~lmb, -1e9)
                pol_ce_s.append((-(pib * F.log_softmax(pl, dim=-1)).sum(dim=-1)).cpu())
                pol_ok_s.append((pl.argmax(dim=-1) == pib.argmax(dim=-1)).float().cpu())
                val_err_s.append((out.value_pred.float() - vlb).abs().cpu())
                sc_err_s.append((out.score_pred.float() - scb).abs().cpu())
                nd = owb.abs() > 0.5
                if bool(nd.any()):
                    own_ok_s.append(((out.ownership_logits.float()[nd] > 0.0) == (owb[nd] > 0.0)).float().cpu())

        vram_gb = _peak_vram_gb(device)
        val_reports[name] = {
            "params": count_params(model),
            "macs_9x9": model.exact_macs(9),
            "val_policy_top1_pct": round(float(torch.cat(pol_ok_s).mean().item() * 100.0), 2),
            "val_policy_ce": round(float(torch.cat(pol_ce_s).mean().item()), 4),
            "val_value_mae": round(float(torch.cat(val_err_s).mean().item()), 4),
            "val_score_mae": round(float(torch.cat(sc_err_s).mean().item()), 3),
            "val_own_acc_pct": round(float(torch.cat(own_ok_s).mean().item() * 100.0), 2),
            "train_sec": round(elapsed, 2),
            "peak_vram_gb": vram_gb,
        }
        print(
            f"  [{name:14s}] P={val_reports[name]['params']:7,d} M={val_reports[name]['macs_9x9']/1e6:5.2f}M | "
            f"Pol@1={val_reports[name]['val_policy_top1_pct']:5.2f}% CE={val_reports[name]['val_policy_ce']:.3f} | "
            f"ScMAE={val_reports[name]['val_score_mae']:.2f} | Own={val_reports[name]['val_own_acc_pct']:5.2f}% | "
            f"{elapsed:.1f}s | VRAM={vram_gb:.2f}GB",
            flush=True,
        )
        trained_models[name] = model
        del opt

    # Free training tensors before launching live 40-game MCTS match
    del tr_sp, tr_gl, tr_pi, tr_sc, tr_vl, tr_ow, tr_lm, va_sp, va_gl, va_pi, va_sc, va_vl, va_ow, va_lm
    _cleanup_gpu()
    _reset_peak_vram(device)

    # Live 40-game paired H2H match (20 openings x exact color swap) using C++20 `go_tree.dll`
    openings = _generate_diverse_4ply_openings(match_pairs, komi=komi, seed=seed + 555)
    eval_hopf = _make_torch_mcts_eval(trained_models["HopfV6-Go9"], device)
    eval_rope = _make_torch_mcts_eval(trained_models["RoPE2D-Go9"], device)

    tree_hopf = FastGoPUCTSearch(board_size=9, komi=komi, use_superko=True, max_batch=16)
    tree_rope = FastGoPUCTSearch(board_size=9, komi=komi, use_superko=True, max_batch=16)

    wins = draws = losses = 0
    wins_as_black = wins_as_white = 0
    hopf_margins: list[float] = []
    pair_scores: list[float] = []
    sims_hopf = sims_rope = 0
    time_hopf = time_rope = 0.0
    t_match0 = time.perf_counter()

    for oi, op_moves in enumerate(openings):
        pair_pts = 0.0
        for hopf_color in (1, -1):  # +1 = Hopf is Black, -1 = Hopf is White
            board = FastGoBoard(board_size=9, komi=komi, use_superko=True)
            for m in op_moves:
                board.play(m)
            tree_hopf.reset(board)
            tree_rope.reset(board)

            for ply in range(136):
                if board.is_terminal():
                    break
                is_hopf_turn = board.to_move == hopf_color
                active_tree = tree_hopf if is_hopf_turn else tree_rope
                other_tree = tree_rope if is_hopf_turn else tree_hopf
                active_eval = eval_hopf if is_hopf_turn else eval_rope

                cfg = GoSearchConfig(
                    num_sims=match_sims,
                    batch_leaves=16,
                    c_puct=1.5,
                    score_weight=0.15,
                    dirichlet_alpha=0.0,
                    dirichlet_eps=0.0,
                    lcb_z=2.0,
                    seed=seed + oi * 1000 + (0 if hopf_color == 1 else 500) + ply,
                )
                tm0 = time.perf_counter()
                res = active_tree.search(active_eval, board=None, cfg=cfg, reuse_tree=True)
                dt_m = time.perf_counter() - tm0
                if is_hopf_turn:
                    sims_hopf += res.sims_done
                    time_hopf += dt_m
                else:
                    sims_rope += res.sims_done
                    time_rope += dt_m

                act = res.best_move
                if not board.is_legal(act):
                    leg = np.flatnonzero(board.legal_mask())
                    act = int(leg[0]) if leg.size > 0 else board.pass_action
                board.play(act)
                if not active_tree.advance_root(act):
                    active_tree.reset(board)
                if not other_tree.advance_root(act):
                    other_tree.reset(board)

            b_score, _ = board.tromp_taylor_score()
            hopf_margin = b_score if hopf_color == 1 else -b_score
            hopf_margins.append(hopf_margin)
            if hopf_margin > 0.0:
                wins += 1
                pair_pts += 0.5
                if hopf_color == 1:
                    wins_as_black += 1
                else:
                    wins_as_white += 1
            elif hopf_margin < 0.0:
                losses += 1
            else:
                draws += 1
                pair_pts += 0.25

        pair_scores.append(pair_pts)
        if (oi + 1) % 5 == 0 or (oi + 1) == match_pairs:
            print(
                f"  [H2H Pairs {oi+1:2d}/{match_pairs} ({2*(oi+1):2d} games, {time.perf_counter()-t_match0:5.1f}s)] "
                f"HopfV6-Go9 vs RoPE2D-Go9: {wins}W-{draws}D-{losses}L | "
                f"avg_margin={np.mean(hopf_margins):+.2f} pts",
                flush=True,
            )

    match_wall = time.perf_counter() - t_match0
    elo_stats = _paired_elo_bootstrap(np.array(pair_scores, dtype=np.float64), seed=seed + 2026)
    h2h_summary = {
        "total_games": 2 * match_pairs,
        "paired_openings": match_pairs,
        "komi": komi,
        "sims_per_move": match_sims,
        "hopf_wins": wins,
        "draws": draws,
        "hopf_losses": losses,
        "hopf_wins_as_black": wins_as_black,
        "hopf_wins_as_white": wins_as_white,
        "mean_hopf_score_margin": round(float(np.mean(hopf_margins)), 2),
        "paired_bootstrap": elo_stats,
        "match_wall_sec": round(match_wall, 2),
        "hopf_sims_per_sec": round(float(sims_hopf) / max(1e-6, time_hopf), 1),
        "rope_sims_per_sec": round(float(sims_rope) / max(1e-6, time_rope), 1),
        "total_sims_per_sec": round(float(sims_hopf + sims_rope) / max(1e-6, match_wall), 1),
        "peak_vram_gb": _peak_vram_gb(device),
    }
    print(
        f"  [H2H FINAL] HopfV6-Go9 vs RoPE2D-Go9: {wins}W-{draws}D-{losses}L "
        f"(WinRate={elo_stats['win_rate_pct']:.1f}%, Elo={elo_stats['elo_diff']:+.1f} "
        f"[{elo_stats['elo_ci95_low']:+.1f}, {elo_stats['elo_ci95_high']:+.1f}], p={elo_stats['p_value_two_sided']}) | "
        f"Hopf={h2h_summary['hopf_sims_per_sec']:.0f} sims/s, RoPE={h2h_summary['rope_sims_per_sec']:.0f} sims/s | "
        f"{match_wall:.1f}s",
        flush=True,
    )

    del trained_models
    _cleanup_gpu()
    return {
        "dataset_gen": gen_stats,
        "budget_9x9": budget,
        "val_metrics": val_reports,
        "h2h_40_games": h2h_summary,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Expanded Local Go Benchmark: Multi-Scale Zero-Shot & 40-Game C++20 MCTS H2H")
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "go_expanded_v1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tactical-train", type=int, default=3000)
    p.add_argument("--tactical-test", type=int, default=600)
    p.add_argument("--tactical-epochs", type=int, default=24)
    p.add_argument("--mcts-data-games", type=int, default=120)
    p.add_argument("--mcts-oracle-sims", type=int, default=96)
    p.add_argument("--mcts-train-epochs", type=int, default=18)
    p.add_argument("--match-pairs", type=int, default=20)
    p.add_argument("--match-sims", type=int, default=128)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu"))
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print(
        f"[Go Expanded Benchmark] device={device} | go_core={has_cpp_go_core()} | go_tree={has_cpp_go_tree()}",
        flush=True,
    )
    p1 = run_part1_multiscale_tactical(
        device=device,
        seed=args.seed,
        train_samples=args.tactical_train,
        test_samples=args.tactical_test,
        epochs=args.tactical_epochs,
    )
    (args.out_dir / "checkpoint_part1.json").write_text(
        json.dumps({"part1_multiscale_tactical_zeroshot": p1}, indent=2), encoding="utf-8"
    )
    _cleanup_gpu()

    p2 = run_part2_go9_mcts_h2h(
        device=device,
        seed=args.seed,
        num_data_games=args.mcts_data_games,
        oracle_sims=args.mcts_oracle_sims,
        train_epochs=args.mcts_train_epochs,
        match_pairs=args.match_pairs,
        match_sims=args.match_sims,
        komi=6.5,
    )
    _cleanup_gpu()

    report = {
        "benchmark_suite": "Division5_Go_Expanded_Local_v1",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "cpp_go_core": has_cpp_go_core(),
        "cpp_go_tree": has_cpp_go_tree(),
        "seed": args.seed,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "part1_multiscale_tactical_zeroshot": p1,
        "part2_go9_mcts_40game_h2h": p2,
    }
    out_path = args.out_dir / "go_expanded_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[ALL GO BENCHMARKS DONE in {report['total_wall_sec']:.1f}s] Saved report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
