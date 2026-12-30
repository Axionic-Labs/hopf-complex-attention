"""Control C: Canonical real-vector 2D-RoPE + Softmax + RMSNorm + SwiGLU Transformer baseline.

Empirically isolates the 6-step "scar tissue" derivation (real 2D axial RoPE + real Softmax
self-attention + RMSNorm amplitude clamping + SwiGLU FFN) against the intact complex
(omega, gamma) Stuart-Landau + phase-coherent CTC spinor loop in `HopfV4-SpinorLoop` and
the gauge-holonomy stages in `HopfOthelloNet v3`.

Strictly drop-in compatible with `HopfOutput`, `KeldyshFreeEnergyLoss`, `train_phase1.py`,
`NeuralOthelloPlayer`, and `profile_model` (including exact analytical attention MAC accounting).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..game.features import GLOBAL_FEATURES, SPATIAL_CHANNELS
from .hopf_net import HopfOthelloNet, HopfOutput


@dataclass
class TransformerConfig:
    """Configuration for the iso-FLOP Vanilla 2D-RoPE Transformer baseline (Control C)."""

    embed_dim: int = 64
    num_layers: int = 4
    num_heads: int = 4
    mlp_hidden: int = 128
    num_phase_leaves: int = 15
    phase_head_hidden: int = 64
    in_channels: int = SPATIAL_CHANNELS
    global_dim: int = GLOBAL_FEATURES
    rope_theta: float = 100.0
    use_stability_bc: bool = True
    use_betti_parity: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (AMP-safe FP32 variance accumulation)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms * self.weight.float()).to(x.dtype)


def build_axial_2d_rope_cache(
    head_dim: int,
    board_size: int = 8,
    rope_theta: float = 100.0,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute exact 2D axial RoPE `(cos, sin)` tables for square grid `(row, col) in [0..S-1]^2`.

    Splits `head_dim` equally into row-rotation and col-rotation subspaces (`head_dim % 4 == 0`),
    producing `[1, 1, S*S, head_dim // 2]` FP32 buffers so `<R(r_i, c_i) q, R(r_j, c_j) k>` depends
    purely on relative displacement `(r_j - r_i, c_j - c_i)`.
    """
    if head_dim < 4 or head_dim % 4 != 0:
        raise ValueError(
            f"head_dim must be a positive multiple of 4 for exact 2D axial RoPE, got {head_dim}."
        )
    num_pairs = head_dim // 4
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, num_pairs, device=device, dtype=torch.float32) / float(num_pairs))
    )

    coords = torch.arange(board_size, device=device, dtype=torch.float32)
    rr, cc = torch.meshgrid(coords, coords, indexing="ij")
    r_flat = rr.reshape(-1)  # [S*S]
    c_flat = cc.reshape(-1)  # [S*S]

    angles_r = r_flat[:, None] * inv_freq[None, :]  # [S*S, head_dim // 4]
    angles_c = c_flat[:, None] * inv_freq[None, :]  # [S*S, head_dim // 4]
    angles = torch.cat([angles_r, angles_c], dim=-1)  # [S*S, head_dim // 2]

    cos = torch.cos(angles).unsqueeze(0).unsqueeze(0)  # [1, 1, S*S, head_dim // 2]
    sin = torch.sin(angles).unsqueeze(0).unsqueeze(0)  # [1, 1, S*S, head_dim // 2]
    return cos, sin


def apply_axial_2d_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply exact norm-preserving 2D axial RoPE to `x` of shape `[B, H, N, head_dim]`."""
    x_f = x.float()
    x_pairs = x_f.view(*x_f.shape[:-1], -1, 2)
    x0 = x_pairs[..., 0]
    x1 = x_pairs[..., 1]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.stack((y0, y1), dim=-1).reshape_as(x_f).to(x.dtype)


class RoPE2DSelfAttention(nn.Module):
    """Canonical real multi-head Softmax self-attention with exact 2D axial RoPE."""

    def __init__(self, embed_dim: int, num_heads: int, residual_scale: float = 1.0) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim % 4 != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be divisible by 4 for exact 2D axial RoPE."
            )
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.o_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)

        for proj in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.normal_(proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02 * residual_scale)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        B, N, D = x.shape
        q = self.q_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        q = apply_axial_2d_rope(q, cos, sin)
        k = apply_axial_2d_rope(k, cos, sin)

        # Native PyTorch 2.x Flash/cuDNN scaled dot-product Softmax self-attention
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.o_proj(out)


class SwiGLUFFN(nn.Module):
    """Canonical SwiGLU feed-forward network: `w_down(SiLU(w_gate(x)) * w_up(x))`."""

    def __init__(
        self, embed_dim: int, mlp_hidden: int, residual_scale: float = 1.0
    ) -> None:
        super().__init__()
        self.w_gate = nn.Linear(embed_dim, mlp_hidden, bias=False)
        self.w_up = nn.Linear(embed_dim, mlp_hidden, bias=False)
        self.w_down = nn.Linear(mlp_hidden, embed_dim, bias=False)

        nn.init.normal_(self.w_gate.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=0.02 * residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class RoPE2DTransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with real 2D-RoPE Softmax self-attention and SwiGLU FFN."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_hidden: int,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(embed_dim)
        self.attn = RoPE2DSelfAttention(embed_dim, num_heads, residual_scale=residual_scale)
        self.norm2 = RMSNorm(embed_dim)
        self.ffn = SwiGLUFFN(embed_dim, mlp_hidden, residual_scale=residual_scale)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class VanillaRoPETransformer(nn.Module):
    """Control C: Iso-FLOP real-vector 2D-RoPE + Softmax + RMSNorm + SwiGLU Transformer.

    Receives the exact same 15-channel spatial + 6-scalar global inputs and uses the exact
    same 6-zone pooled 15-leaf PhaseTree readout as `HopfOthelloNet` and `IsoFlopResNet`.
    """

    def __init__(self, cfg: Optional[TransformerConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or TransformerConfig()
        c = self.cfg

        if c.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {c.num_layers}.")
        if c.embed_dim % c.num_heads != 0:
            raise ValueError(
                f"embed_dim ({c.embed_dim}) must be divisible by num_heads ({c.num_heads})."
            )
        head_dim = c.embed_dim // c.num_heads
        if head_dim % 4 != 0:
            raise ValueError(
                f"head_dim ({head_dim}) must be divisible by 4 for exact 2D axial RoPE."
            )

        # Tokenize [B, 15, 8, 8] + [B, 6] global conditioning into 64 square tokens [B, 64, D]
        self.token_embed = nn.Linear(c.in_channels + c.global_dim, c.embed_dim)

        cos, sin = build_axial_2d_rope_cache(head_dim=head_dim, board_size=8, rope_theta=c.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        residual_scale = 1.0 / math.sqrt(2.0 * float(c.num_layers))
        self.blocks = nn.ModuleList(
            [
                RoPE2DTransformerBlock(
                    embed_dim=c.embed_dim,
                    num_heads=c.num_heads,
                    mlp_hidden=c.mlp_hidden,
                    residual_scale=residual_scale,
                )
                for _ in range(c.num_layers)
            ]
        )
        self.out_norm = RMSNorm(c.embed_dim)

        # Matched 15-leaf PhaseTree readout with identical 6-zone pooling (global, corner, C, X, edge, bulk)
        zone_dim = c.embed_dim * 6 + c.global_dim
        self.trunk = nn.Sequential(
            nn.Linear(zone_dim, c.phase_head_hidden),
            nn.SiLU(),
        )
        self.phase_delta_gate = nn.Linear(c.phase_head_hidden, c.num_phase_leaves)
        nn.init.zeros_(self.phase_delta_gate.weight)
        nn.init.zeros_(self.phase_delta_gate.bias)

        self.leaf_head = nn.Linear(c.phase_head_hidden, c.num_phase_leaves * 4)
        self.policy_sq = nn.Conv2d(c.embed_dim, 1, kernel_size=1)
        self.policy_pass = nn.Linear(c.phase_head_hidden, 1)

        centers = torch.linspace(2.0, 58.0, c.num_phase_leaves)
        self.register_buffer("phase_centers", centers, persistent=False)

    def _mask_inputs(
        self, x_spatial: torch.Tensor, x_global: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.use_stability_bc and self.cfg.use_betti_parity:
            return x_spatial, x_global
        xs = x_spatial.clone()
        xg = x_global.clone()
        if not self.cfg.use_stability_bc:
            xs[:, 5:7] = 0.0
            xg[:, 4] = 0.0
        if not self.cfg.use_betti_parity:
            xs[:, 9:11] = 0.0
            xg[:, 1:3] = 0.0
        return xs, xg

    def analytical_attention_macs(self, num_tokens: int = 64) -> int:
        """Exact MAC count for QK^T and AV attention matmuls omitted by nn.Linear hooks.

        Each layer computes:
          - QK^T: H * N * N * head_dim = N^2 * embed_dim MACs
          - AV:   H * N * N * head_dim = N^2 * embed_dim MACs
        Total across `num_layers` on an 8x8 board (N=64): `2 * num_layers * 64 * 64 * embed_dim`.
        """
        n = int(num_tokens)
        return int(2 * self.cfg.num_layers * n * n * self.cfg.embed_dim)

    def analytical_linear_conv_macs(self, num_tokens: int = 64) -> int:
        """Exact closed-form MAC count for all nn.Linear and nn.Conv2d layers (batch=1)."""
        return _config_linear_conv_macs(self.cfg, num_tokens=num_tokens)

    def exact_total_macs(self, num_tokens: int = 64) -> int:
        """Exact total MACs = all Linear/Conv2d MACs + exact QK^T & AV attention matmul MACs."""
        return self.analytical_linear_conv_macs(num_tokens=num_tokens) + self.analytical_attention_macs(
            num_tokens=num_tokens
        )

    def forward(
        self,
        x_spatial: torch.Tensor,
        x_global: torch.Tensor,
        max_stage: Optional[int] = None,
        soliton_skip_threshold: Optional[float] = None,
    ) -> HopfOutput:
        xs, xg = self._mask_inputs(x_spatial, x_global)
        B = xs.shape[0]
        D = self.cfg.embed_dim

        # Tokenize [B, 15, 8, 8] + broadcast [B, 6] -> [B, 64, 21] -> [B, 64, D]
        g_map = xg.unsqueeze(-1).unsqueeze(-1).expand(B, self.cfg.global_dim, 8, 8)
        tokens_in = torch.cat([xs, g_map], dim=1).reshape(B, self.cfg.in_channels + self.cfg.global_dim, 64)
        tokens_in = tokens_in.transpose(1, 2).contiguous()  # [B, 64, F + G]
        h_tok = self.token_embed(tokens_in)  # [B, 64, D]

        cos = self.rope_cos
        sin = self.rope_sin
        for blk in self.blocks:
            h_tok = blk(h_tok, cos, sin)
        h_tok = self.out_norm(h_tok)

        # Reshape back to [B, D, 8, 8] for identical 6-zone PhaseTree readout
        h = h_tok.transpose(1, 2).contiguous().view(B, D, 8, 8)

        corner_m = xs[:, 11:12]
        c_m = xs[:, 12:13]
        x_m = xs[:, 13:14]
        edge_m = xs[:, 14:15]
        bulk_m = 1.0 - edge_m
        pooled = torch.cat(
            [
                h.mean(dim=(2, 3)),
                (h * corner_m).sum(dim=(2, 3)) / 4.0,
                (h * c_m).sum(dim=(2, 3)) / 8.0,
                (h * x_m).sum(dim=(2, 3)) / 4.0,
                (h * edge_m).sum(dim=(2, 3)) / 28.0,
                (h * bulk_m).sum(dim=(2, 3)) / 36.0,
                xg,
            ],
            dim=-1,
        )
        t = self.trunk(pooled)
        empties = xg[:, 0:1] * 60.0
        sigma = 60.0 / max(1.0, float(self.cfg.num_phase_leaves))
        prior_logits = -0.5 * ((empties - self.phase_centers.view(1, -1)) / sigma).pow(2)
        w_phase = F.softmax(prior_logits + 0.25 * torch.tanh(self.phase_delta_gate(t)), dim=-1)

        leaf_out = self.leaf_head(t).view(B, self.cfg.num_phase_leaves, 4)
        out = (leaf_out * w_phase.unsqueeze(-1)).sum(dim=1)
        disc = out[:, 0]
        wdl = out[:, 1:4]
        pol = torch.cat([self.policy_sq(h).reshape(B, 64), self.policy_pass(t)], dim=-1)

        zero_gate = torch.zeros((B, 1), device=xs.device, dtype=xs.dtype)
        zero_link = torch.zeros((), device=xs.device, dtype=xs.dtype)
        out_disc = disc if self.training else disc.clamp(-64.0, 64.0)
        return HopfOutput(
            disc_diff=out_disc,
            wdl_logits=wdl,
            policy_logits=pol,
            stage_disc_diffs=[disc],
            stage_wdl_logits=[wdl],
            stage_policy_logits=[pol],
            gate_z2=zero_gate,
            link_energy=zero_link,
            laminar_disc_diff=out_disc,
            soliton_disc_diff=out_disc,
            is_keldysh_ladder=False,
        )


def _config_linear_conv_macs(cfg: TransformerConfig, num_tokens: int = 64) -> int:
    """Exact closed-form MAC count of all Linear + Conv2d layers in `VanillaRoPETransformer`."""
    n = int(num_tokens)
    D = int(cfg.embed_dim)
    L = int(cfg.num_layers)
    M = int(cfg.mlp_hidden)
    P_h = int(cfg.phase_head_hidden)
    P_l = int(cfg.num_phase_leaves)
    F_in = int(cfg.in_channels)
    G = int(cfg.global_dim)

    embed_macs = n * (F_in + G) * D
    attn_proj_macs = L * 4 * n * D * D
    ffn_macs = L * 3 * n * D * M
    head_macs = (
        (6 * D + G) * P_h
        + P_h * P_l
        + P_h * (P_l * 4)
        + n * D
        + P_h
    )
    return int(embed_macs + attn_proj_macs + ffn_macs + head_macs)


def _config_total_macs(cfg: TransformerConfig, num_tokens: int = 64) -> int:
    """Exact total MACs (Linear/Conv2d + QK^T/AV attention matmuls) for a candidate config."""
    attn_macs = 2 * int(cfg.num_layers) * int(num_tokens) * int(num_tokens) * int(cfg.embed_dim)
    return _config_linear_conv_macs(cfg, num_tokens=num_tokens) + attn_macs


def _valid_heads_for_dim(embed_dim: int) -> list[int]:
    """Return valid multi-head counts where `head_dim = embed_dim // h` is a multiple of 4."""
    heads: list[int] = []
    for h in (2, 4, 6, 8, 12, 16):
        if embed_dim % (4 * h) == 0:
            hd = embed_dim // h
            if 8 <= hd <= 32:
                heads.append(h)
    if not heads:
        for h in (1, 2, 4, 8):
            if embed_dim % (4 * h) == 0:
                heads.append(h)
    return heads


def match_transformer_to_hopf_budget(
    hopf_model: HopfOthelloNet,
    num_layers: Optional[int] = None,
    prefer_ge: bool = True,
) -> tuple[TransformerConfig, VanillaRoPETransformer]:
    """Select the tightest iso-FLOP `VanillaRoPETransformer` matching `hopf_model.total_macs`.

    Counts BOTH standard Linear/Conv2d MACs AND exact `analytical_attention_macs()`
    (`2 * num_layers * 64 * 64 * embed_dim`) over well-proportioned `(embed_dim, num_layers,
    num_heads, mlp_hidden)` architectures so Control C never gets hidden FLOPs or weak shapes.
    """
    from ..bench.profiler import profile_model

    target_macs = profile_model(hopf_model).total_macs
    target_layers = num_layers if num_layers is not None else max(4, hopf_model.cfg.num_stages)
    layer_candidates = (int(num_layers),) if num_layers is not None else (3, 4, 5, 6, 8)
    dim_candidates = tuple(range(16, 257, 8))

    best_cfg: Optional[TransformerConfig] = None
    best_score: tuple[float, float, float, float] = (float("inf"), float("inf"), float("inf"), float("inf"))

    for L in layer_candidates:
        for D in dim_candidates:
            head_opts = _valid_heads_for_dim(D)
            if not head_opts:
                continue
            # Prefer balanced head_dim closest to 16 (canonical Transformer multi-head geometry)
            H = min(head_opts, key=lambda h: (abs((D // h) - 16), abs(h - 4)))
            # Canonical SwiGLU hidden width ratio in [1.5*D, 3.0*D] (standard 8/3 ~= 2.67)
            m_lo = max(16, int(math.ceil((1.5 * D) / 8.0)) * 8)
            m_hi = max(m_lo, int(math.floor((3.0 * D) / 8.0)) * 8)
            for M in range(m_lo, m_hi + 1, 8):
                cfg = TransformerConfig(
                    embed_dim=D,
                    num_layers=L,
                    num_heads=H,
                    mlp_hidden=M,
                    num_phase_leaves=hopf_model.cfg.num_phase_leaves,
                    phase_head_hidden=max(48, D),
                    use_stability_bc=hopf_model.cfg.use_stability_bc,
                    use_betti_parity=hopf_model.cfg.use_betti_parity,
                )
                macs = _config_total_macs(cfg)
                if prefer_ge:
                    if macs < target_macs:
                        continue
                    gap = float(macs - target_macs)
                else:
                    gap = float(abs(macs - target_macs))

                # Primary: tightest MAC gap; tie-breakers: canonical SwiGLU ratio (~8/3), target depth, head_dim ~16
                swiglu_dev = abs((M / float(D)) - (8.0 / 3.0))
                layer_dev = float(abs(L - target_layers))
                head_dev = float(abs((D // H) - 16))
                score = (gap, layer_dev, swiglu_dev, head_dev)
                if score < best_score:
                    best_score = score
                    best_cfg = cfg

    if best_cfg is None:
        # Fallback for extraordinarily large budgets beyond D=256, L=8
        best_cfg = TransformerConfig(
            embed_dim=256,
            num_layers=max(8, target_layers),
            num_heads=8,
            mlp_hidden=768,
            num_phase_leaves=hopf_model.cfg.num_phase_leaves,
            phase_head_hidden=256,
            use_stability_bc=hopf_model.cfg.use_stability_bc,
            use_betti_parity=hopf_model.cfg.use_betti_parity,
        )

    model = VanillaRoPETransformer(best_cfg)
    return best_cfg, model
