"""OmniHopf: Unified Gauge-Covariant Complex-Phase Architecture for Language, Vision, Games & Math.

Division 5 (Chief Machine Learning Theorist) clean-room unification uniting Axionic Labs'
Hermitian CTC complex-phase attention, O(log N) Kogge-Stone associative holonomy, Dirichlet
boundary anchoring, mid-layer adaptive compute, and zero-init recurrent latent deliberation
with mainstream Transformers (Llama/GPT, ViT) and Complex State-Space Models (S5/LRU/Mamba-2).

Non-negotiable engineering & mathematical invariants:
  1. ZERO `@torch.jit.script` decorators (100% `torch.compile`-native pure PyTorch).
  2. Strict mathematical superset of Llama/GPT (1D-RoPE) and ViT (2D-RoPE): at (eta -> 0, lam -> 0),
     `UnifiedHermitianCTCAttention` reduces identically to standard real Softmax + RoPE; for eta > 0
     it unlocks symplectic quadrature transport (Im(W) != 0) and signed destructive interference
     under unconditional l1 contraction (sum_j |W_{h,ij}| <= 1).
  3. Exact O(log T) strictly causal 1D parallel complex associative scan (`CausalComplexKoggeStoneScan1D`)
     with |a_t| < 1 BIBO stability, zero-init residual identity, and exact 0.0 future-token leakage.
  4. Exact 4-way gravity-preserving 2D complex scan (`DirectionalComplexScan2D`) + directional 2D-RoPE
     fixing RUN-011's CIFAR-10 D4 gravity blindness while preserving exact D4 equivariance in
     `mode="d4_isotropic"`.
  5. Exact honest MAC and parameter accounting against strong modern iso-MAC baselines
     (`StandardGPTBaseline` with 1D-RoPE + SwiGLU + QK-RMSNorm; `StandardViTBaseline` with 2D-RoPE).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hopf_v6 import (
    ComplexRMSNorm,
    ComplexSwiGLUV6,
    FusedComplexLinearV6,
    build_d4_pairwise_geometry,
)


class OmniComplexQKRMSNorm(nn.Module):
    """Exact U(1)-covariant QK-RMSNorm matching real RMSNorm variance (`0.5*(xr^2 + xi^2)`).

    Guarantees both:
      1. Exact global U(1) covariance `norm(e^{i beta} q) == e^{i beta} norm(q)` (shared gain), and
      2. Bit-for-bit equality with `RealQKRMSNorm` over `2*d_h` real dims when `w_real = [w, w]`.
    """

    def __init__(self, num_heads: int, head_complex_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_complex_dim = int(head_complex_dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, self.num_heads, 1, self.head_complex_dim))

    def forward(
        self, x_r: torch.Tensor, x_i: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dt = x_r.dtype
        xr = x_r.float()
        xi = x_i.float()
        ms = 0.5 * (xr * xr + xi * xi).mean(dim=-1, keepdim=True)
        scale = torch.rsqrt(ms + self.eps) * self.weight.float()
        return (xr * scale).to(orig_dt), (xi * scale).to(orig_dt)


# ---------------------------------------------------------------------------
# 1. Complex-Native Split-Half 1D & Directional 2D RoPE + Real Baseline Blocks
# ---------------------------------------------------------------------------


def build_1d_rope_cache(
    head_complex_dim: int,
    max_seq_len: int,
    rope_theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact 1D rotary phase cache `(cos, sin)` of shape `[1, 1, max_seq_len, d_h]`.

    Matches standard Llama / GPT-NeoX split-half 1D-RoPE on real head dim `2 * d_h`:
    frequency `theta_m = rope_theta ** (-m / d_h)` for `m = 0 .. d_h - 1`.
    """
    d_h = int(head_complex_dim)
    if d_h < 1:
        raise ValueError(f"head_complex_dim must be >= 1, got {d_h}.")
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, d_h, device=device, dtype=torch.float32) / float(d_h))
    )
    pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    angles = pos[:, None] * inv_freq[None, :]  # [T, d_h]
    cos = torch.cos(angles).unsqueeze(0).unsqueeze(0)  # [1, 1, T, d_h]
    sin = torch.sin(angles).unsqueeze(0).unsqueeze(0)
    return cos, sin


def build_2d_directional_rope_cache(
    head_complex_dim: int,
    height: int,
    width: int,
    rope_theta: float = 100.0,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact directional 2D axial rotary cache `[1, 1, H*W, d_h]` preserving gravity orientation.

    Splits the `d_h` complex head channels into `p_y = d_h // 2` vertical (`y`) rotary planes and
    `p_x = d_h - p_y` horizontal (`x`) rotary planes so relative attention depends on signed
    displacement `(y_i - y_j, x_i - x_j)` — strictly translation-covariant yet distinguishing
    up-vs-down and left-vs-right!
    """
    d_h = int(head_complex_dim)
    if d_h < 2:
        raise ValueError(f"head_complex_dim must be >= 2 for directional 2D RoPE, got {d_h}.")
    p_y = d_h // 2
    p_x = d_h - p_y

    inv_freq_y = 1.0 / (
        float(rope_theta) ** (torch.arange(0, p_y, device=device, dtype=torch.float32) / float(p_y))
    )
    inv_freq_x = 1.0 / (
        float(rope_theta) ** (torch.arange(0, p_x, device=device, dtype=torch.float32) / float(p_x))
    )

    ys = torch.arange(height, device=device, dtype=torch.float32)
    xs = torch.arange(width, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    yf = yy.reshape(-1)  # [H*W]
    xf = xx.reshape(-1)  # [H*W]

    angles_y = yf[:, None] * inv_freq_y[None, :]  # [H*W, p_y]
    angles_x = xf[:, None] * inv_freq_x[None, :]  # [H*W, p_x]
    angles = torch.cat([angles_y, angles_x], dim=-1)  # [H*W, d_h]

    cos = torch.cos(angles).unsqueeze(0).unsqueeze(0)  # [1, 1, H*W, d_h]
    sin = torch.sin(angles).unsqueeze(0).unsqueeze(0)
    return cos, sin


def apply_complex_rope(
    xr: torch.Tensor,
    xi: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply exact complex unitary phase rotation `(xr + i xi) * (cos + i sin)` in FP32."""
    orig_dt = xr.dtype
    xrf = xr.float()
    xif = xi.float()
    c = cos.to(device=xr.device, dtype=torch.float32)
    s = sin.to(device=xr.device, dtype=torch.float32)
    yr = xrf * c - xif * s
    yi = xrf * s + xif * c
    return yr.to(orig_dt), yi.to(orig_dt)


def apply_split_half_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply Llama/GPT-NeoX split-half RoPE to real head tensor `[B, H, N, 2*d_h]`.

    Mathematically identical to `apply_complex_rope` on `(x[..., :d_h], x[..., d_h:])`.
    """
    xr, xi = x.chunk(2, dim=-1)
    yr, yi = apply_complex_rope(xr, xi, cos, sin)
    return torch.cat([yr, yi], dim=-1)


class RealRMSNorm(nn.Module):
    """Native PyTorch 2.x RMSNorm for modern Llama/ViT baselines."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms * self.weight.float()).to(x.dtype)


class RealQKRMSNorm(nn.Module):
    """Per-head QK-RMSNorm for strong modern Llama-3 / Gemma-2 / ViT-22B baselines."""

    def __init__(self, num_heads: int, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, self.num_heads, 1, self.head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms * self.weight.float()).to(x.dtype)


class RealSwiGLU(nn.Module):
    """Canonical Llama/ViT SwiGLU FFN: `w_down(SiLU(w_gate(x)) * w_up(x))`."""

    def __init__(self, embed_dim: int, mlp_hidden: int, residual_scale: float = 1.0) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.mlp_hidden = int(mlp_hidden)
        self.w_gate = nn.Linear(self.embed_dim, self.mlp_hidden, bias=False)
        self.w_up = nn.Linear(self.embed_dim, self.mlp_hidden, bias=False)
        self.w_down = nn.Linear(self.mlp_hidden, self.embed_dim, bias=False)
        std = 1.0 / math.sqrt(float(self.embed_dim))
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=std)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=std)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=std * residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

    def exact_macs(self, num_tokens: int) -> int:
        return int(3 * num_tokens * self.embed_dim * self.mlp_hidden + num_tokens * self.mlp_hidden)


def _normalized_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Strictly pointwise normalized predictive entropy `H(p) / log(V) in [0, 1]`."""
    lf = logits.float()
    log_p = F.log_softmax(lf, dim=-1)
    p = torch.exp(log_p)
    ent = -(p * log_p).sum(dim=-1)
    denom = math.log(max(2, int(logits.shape[-1])))
    return (ent / denom).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# 2. Exact O(log T) Causal 1D & 4-Way Directional 2D Complex Kogge-Stone Scans
# ---------------------------------------------------------------------------


def _kogge_stone_complex_scan_1d(
    ar: torch.Tensor,
    ai: torch.Tensor,
    br: torch.Tensor,
    bi: torch.Tensor,
    h_init_r: torch.Tensor,
    h_init_i: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(log T) strictly causal parallel prefix solve of `h_t = a_t * h_{t-1} + b_t`.

    Args:
        ar, ai: `[N_seq, T, C]` FP32 real/imag transition multipliers `a_t` (`|a_t| < 1`).
        br, bi: `[N_seq, T, C]` FP32 real/imag source emissions `b_t`.
        h_init_r, h_init_i: `[1, 1, C]` FP32 left boundary state `h_{-1}`.

    Returns:
        `(hr, hi)` of shape `[N_seq, T, C]` matching the sequential recurrence identically,
        with exact 0.0 dependence on any future index `t' > t`.
    """
    T = ar.shape[1]
    Ar, Ai = ar, ai
    Br, Bi = br, bi
    num_steps = 0 if T <= 1 else math.ceil(math.log2(T))
    for k in range(num_steps):
        s = 1 << k
        # Left-pad by s with monoid identity (1 + 0i, 0 + 0i): strictly causal (reads t - s only!)
        Apr = F.pad(Ar[:, :-s, :], (0, 0, s, 0), value=1.0)
        Api = F.pad(Ai[:, :-s, :], (0, 0, s, 0), value=0.0)
        Bpr = F.pad(Br[:, :-s, :], (0, 0, s, 0), value=0.0)
        Bpi = F.pad(Bi[:, :-s, :], (0, 0, s, 0), value=0.0)

        # Associative composition: (A, B) <- (A * Ap, A * Bp + B)
        Br = Br + (Ar * Bpr - Ai * Bpi)
        Bi = Bi + (Ar * Bpi + Ai * Bpr)
        nAr = Ar * Apr - Ai * Api
        nAi = Ar * Api + Ai * Apr
        Ar, Ai = nAr, nAi

    # Apply left Dirichlet boundary condition: h_t = A_prefix[t] * h_init + B_prefix[t]
    hr = (Ar * h_init_r - Ai * h_init_i) + Br
    hi = (Ar * h_init_i + Ai * h_init_r) + Bi
    return hr, hi


class CausalComplexKoggeStoneScan1D(nn.Module):
    """Exact O(log T) strictly causal 1D parallel complex associative SSM (`Complex-KS-SSM`).

    Solves `h_t = a_t * h_{t-1} + b_t` with:
      - `a_t = rho_t * exp(i * omega_t)`, `rho_t = max_decay * sigmoid(tau_t) < 1` (BIBO stable!),
      - `b_t = sigmoid(zeta_t) * (tanh(u_r) + i * tanh(u_i))`,
      - learnable left Dirichlet boundary state `h_{-1} = h_init` (init `1 + 0i`),
      - exact FP32 Kogge-Stone associative scan in `ceil(log2(T))` parallel steps,
      - zero-initialized U(1)-covariant radial residual gate (`scan_gate = 0` -> exact identity at step 0!),
      - strict zero future-token leakage (`0.0` change for any perturbation at `t' > t`).
    """

    def __init__(
        self,
        complex_dim: int,
        scan_channels: int = 32,
        max_decay: float = 0.9995,
        use_complex_out: bool = True,
    ) -> None:
        super().__init__()
        self.D_c = int(complex_dim)
        self.C = int(scan_channels)
        self.max_decay = float(max_decay)
        if not (0.0 < self.max_decay < 1.0):
            raise ValueError(f"max_decay must be in (0, 1), got {self.max_decay}.")

        self.in_norm = ComplexRMSNorm(self.D_c)
        self.in_proj = nn.Linear(2 * self.D_c, 5 * self.C)
        nn.init.normal_(self.in_proj.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.in_proj.bias)
        with torch.no_grad():
            C = self.C
            # Multi-timescale retention init spanning short-term (~0.62) to long-range (~0.993)
            self.in_proj.bias[C : 2 * C] = torch.linspace(0.5, 5.0, C)
            # Mildly selective emission gate init
            self.in_proj.bias[2 * C : 3 * C] = -1.5

        # Learnable left Dirichlet boundary state h_{-1} = 1 + 0i (enables instant parity/holonomy!)
        self.h_init_r = nn.Parameter(torch.ones(1, 1, self.C))
        self.h_init_i = nn.Parameter(torch.zeros(1, 1, self.C))

        # Per-channel learnable radial gain after phase-preserving soft norm (Theorem 4 Eq. 12)
        self.out_gain = nn.Parameter(torch.ones(1, 1, self.C))
        self.use_complex_out = bool(use_complex_out)
        if self.use_complex_out:
            self.out_proj: nn.Module = FusedComplexLinearV6(self.C, self.D_c, bias=False)
        else:
            self.out_proj = nn.Linear(2 * self.C, 2 * self.D_c, bias=False)

        # Zero-init U(1)-invariant radial residual gate -> exact identity at step 0!
        self.scan_gate = nn.Parameter(torch.zeros(self.D_c))

    def compute_scan_components(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(ar, ai, br, bi, hr, hi)` in FP32 for verification and forward pass."""
        zn = self.in_norm(z)
        raw = self.in_proj(zn).float()  # [B, T, 5*C]
        omega, tau, zeta, ur, ui = raw.split(self.C, dim=-1)

        rho = self.max_decay * torch.sigmoid(tau)
        ar = rho * torch.cos(omega)
        ai = rho * torch.sin(omega)

        src = torch.sigmoid(zeta)
        br = src * torch.tanh(ur)
        bi = src * torch.tanh(ui)

        hr, hi = _kogge_stone_complex_scan_1d(
            ar, ai, br, bi, self.h_init_r.float(), self.h_init_i.float()
        )
        return ar, ai, br, bi, hr, hi

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Args: `z [B, T, 2*D_c]`. Returns: `[B, T, 2*D_c]`."""
        orig_dt = z.dtype
        _, _, _, _, hr, hi = self.compute_scan_components(z)
        # Per-channel phase-preserving soft normalization (prevents decay collapse at OOD length!)
        inv_r = torch.rsqrt(hr * hr + hi * hi + 1e-4) * self.out_gain.float()
        h = torch.cat([hr * inv_r, hi * inv_r], dim=-1).to(orig_dt)
        h = self.out_proj(h)
        g2 = torch.cat([self.scan_gate, self.scan_gate], dim=0).to(orig_dt).view(1, 1, -1)
        return z + g2 * h

    def exact_macs(self, seq_len: int) -> int:
        T = int(seq_len)
        steps = 0 if T <= 1 else math.ceil(math.log2(T))
        in_norm = 4 * T * self.D_c
        in_proj = T * (2 * self.D_c) * (5 * self.C)
        scan = T * self.C * (10 + 8 * steps + 4)
        out_norm = 4 * T * self.C
        out_proj = 4 * T * self.C * self.D_c
        gate = 2 * T * self.D_c
        return int(in_norm + in_proj + scan + out_norm + out_proj + gate)


class DirectionalComplexScan2D(nn.Module):
    """Exact 4-way directional (+x, -x, +y, -y) O(log S) 2D complex Kogge-Stone scan for Vision.

    Preserves vertical gravity (`+y != -y`) and horizontal orientation (`+x != -x`) by maintaining
    four distinct directional complex holonomy streams, normalized jointly via `ComplexRMSNorm`
    and injected via a zero-initialized residual gate (`scan_gate = 0` -> exact identity at init!).
    """

    def __init__(
        self,
        complex_dim: int,
        scan_channels: int = 16,
        max_decay: float = 0.995,
        use_complex_out: bool = True,
    ) -> None:
        super().__init__()
        self.D_c = int(complex_dim)
        self.C = int(scan_channels)
        self.max_decay = float(max_decay)
        if not (0.0 < self.max_decay < 1.0):
            raise ValueError(f"max_decay must be in (0, 1), got {self.max_decay}.")

        self.in_norm = ComplexRMSNorm(self.D_c)
        # 4 independent directions (+x, -x, +y, -y), each with 5*C parameters
        self.in_proj = nn.Linear(2 * self.D_c, 4 * 5 * self.C)
        nn.init.normal_(self.in_proj.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.in_proj.bias)
        with torch.no_grad():
            C = self.C
            for d in range(4):
                base = d * 5 * C
                self.in_proj.bias[base + C : base + 2 * C] = torch.linspace(0.5, 3.8, C)
                self.in_proj.bias[base + 2 * C : base + 3 * C] = -1.0

        # 4 distinct directional boundary states (vacuum-zero init so empty rows emit zero noise!)
        self.h_init_r = nn.Parameter(torch.zeros(4, 1, 1, self.C))
        self.h_init_i = nn.Parameter(torch.zeros(4, 1, 1, self.C))

        self.out_gain = nn.Parameter(torch.ones(1, 1, 4 * self.C))
        self.use_complex_out = bool(use_complex_out)
        if self.use_complex_out:
            self.out_proj: nn.Module = FusedComplexLinearV6(4 * self.C, self.D_c, bias=False)
        else:
            self.out_proj = nn.Linear(8 * self.C, 2 * self.D_c, bias=False)

        # Zero-init residual gate -> exact identity at step 0!
        self.scan_gate = nn.Parameter(torch.zeros(self.D_c))

    def _prep_dir(self, raw_d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        omega, tau, zeta, ur, ui = raw_d.split(self.C, dim=-1)
        rho = self.max_decay * torch.sigmoid(tau)
        ar = rho * torch.cos(omega)
        ai = rho * torch.sin(omega)
        src = torch.sigmoid(zeta)
        br = src * torch.tanh(ur)
        bi = src * torch.tanh(ui)
        return ar, ai, br, bi

    def forward(
        self,
        z: torch.Tensor,
        height: Optional[int] = None,
        width: Optional[int] = None,
    ) -> torch.Tensor:
        """Args: `z [B, H*W, 2*D_c]`. Returns: `[B, H*W, 2*D_c]`."""
        B, N, _ = z.shape
        if height is None or width is None:
            side = int(math.isqrt(N))
            if side * side != N:
                raise ValueError(f"Cannot infer square (H, W) from N={N}; pass height and width.")
            H, W = side, side
        else:
            H, W = int(height), int(width)
            if H * W != N:
                raise ValueError(f"H*W ({H*W}) != N ({N}).")

        orig_dt = z.dtype
        C = self.C
        zn = self.in_norm(z)
        raw = self.in_proj(zn).float().view(B, H, W, 4, 5 * C)

        ar0, ai0, br0, bi0 = self._prep_dir(raw[:, :, :, 0, :])
        ar1, ai1, br1, bi1 = self._prep_dir(raw[:, :, :, 1, :])
        ar2, ai2, br2, bi2 = self._prep_dir(raw[:, :, :, 2, :])
        ar3, ai3, br3, bi3 = self._prep_dir(raw[:, :, :, 3, :])

        # Batch horizontal (+x, -x) into ONE vectorized scan call (2x fewer CUDA launches!)
        ar_x = torch.cat([ar0.reshape(B * H, W, C), torch.flip(ar1, dims=(2,)).reshape(B * H, W, C)], dim=0)
        ai_x = torch.cat([ai0.reshape(B * H, W, C), torch.flip(ai1, dims=(2,)).reshape(B * H, W, C)], dim=0)
        br_x = torch.cat([br0.reshape(B * H, W, C), torch.flip(br1, dims=(2,)).reshape(B * H, W, C)], dim=0)
        bi_x = torch.cat([bi0.reshape(B * H, W, C), torch.flip(bi1, dims=(2,)).reshape(B * H, W, C)], dim=0)
        hir_x = torch.cat(
            [self.h_init_r[0].float().expand(B * H, 1, C), self.h_init_r[1].float().expand(B * H, 1, C)],
            dim=0,
        )
        hii_x = torch.cat(
            [self.h_init_i[0].float().expand(B * H, 1, C), self.h_init_i[1].float().expand(B * H, 1, C)],
            dim=0,
        )

        # Batch vertical (+y, -y) into ONE vectorized scan call (or fuse with x when H == W!)
        ar2_t = ar2.transpose(1, 2).contiguous()
        ai2_t = ai2.transpose(1, 2).contiguous()
        br2_t = br2.transpose(1, 2).contiguous()
        bi2_t = bi2.transpose(1, 2).contiguous()
        ar3_t = torch.flip(ar3.transpose(1, 2), dims=(2,)).contiguous()
        ai3_t = torch.flip(ai3.transpose(1, 2), dims=(2,)).contiguous()
        br3_t = torch.flip(br3.transpose(1, 2), dims=(2,)).contiguous()
        bi3_t = torch.flip(bi3.transpose(1, 2), dims=(2,)).contiguous()

        ar_y = torch.cat([ar2_t.reshape(B * W, H, C), ar3_t.reshape(B * W, H, C)], dim=0)
        ai_y = torch.cat([ai2_t.reshape(B * W, H, C), ai3_t.reshape(B * W, H, C)], dim=0)
        br_y = torch.cat([br2_t.reshape(B * W, H, C), br3_t.reshape(B * W, H, C)], dim=0)
        bi_y = torch.cat([bi2_t.reshape(B * W, H, C), bi3_t.reshape(B * W, H, C)], dim=0)
        hir_y = torch.cat(
            [self.h_init_r[2].float().expand(B * W, 1, C), self.h_init_r[3].float().expand(B * W, 1, C)],
            dim=0,
        )
        hii_y = torch.cat(
            [self.h_init_i[2].float().expand(B * W, 1, C), self.h_init_i[3].float().expand(B * W, 1, C)],
            dim=0,
        )

        if H == W:
            # Fused 4-way single Kogge-Stone scan (4x fewer kernel launches on square grids!)
            hr_all, hi_all = _kogge_stone_complex_scan_1d(
                torch.cat([ar_x, ar_y], dim=0),
                torch.cat([ai_x, ai_y], dim=0),
                torch.cat([br_x, br_y], dim=0),
                torch.cat([bi_x, bi_y], dim=0),
                torch.cat([hir_x, hir_y], dim=0),
                torch.cat([hii_x, hii_y], dim=0),
            )
            hr0, hr1, hr2, hr3 = hr_all.chunk(4, dim=0)
            hi0, hi1, hi2, hi3 = hi_all.chunk(4, dim=0)
        else:
            hr_x, hi_x = _kogge_stone_complex_scan_1d(ar_x, ai_x, br_x, bi_x, hir_x, hii_x)
            hr_y, hi_y = _kogge_stone_complex_scan_1d(ar_y, ai_y, br_y, bi_y, hir_y, hii_y)
            hr0, hr1 = hr_x.chunk(2, dim=0)
            hi0, hi1 = hi_x.chunk(2, dim=0)
            hr2, hr3 = hr_y.chunk(2, dim=0)
            hi2, hi3 = hi_y.chunk(2, dim=0)

        hr0, hi0 = hr0.view(B, H, W, C), hi0.view(B, H, W, C)
        hr1 = torch.flip(hr1.view(B, H, W, C), dims=(2,))
        hi1 = torch.flip(hi1.view(B, H, W, C), dims=(2,))
        hr2 = hr2.view(B, W, H, C).transpose(1, 2).contiguous()
        hi2 = hi2.view(B, W, H, C).transpose(1, 2).contiguous()
        hr3 = torch.flip(hr3.view(B, W, H, C), dims=(2,)).transpose(1, 2).contiguous()
        hi3 = torch.flip(hi3.view(B, W, H, C), dims=(2,)).transpose(1, 2).contiguous()

        # Pack [all 4 real streams, all 4 imag streams] with per-channel phase-preserving soft norm
        h_re = torch.cat([hr0, hr1, hr2, hr3], dim=-1).reshape(B, N, 4 * C)
        h_im = torch.cat([hi0, hi1, hi2, hi3], dim=-1).reshape(B, N, 4 * C)
        inv_r = torch.rsqrt(h_re * h_re + h_im * h_im + 1e-3) * self.out_gain.float()
        h = torch.cat([h_re * inv_r, h_im * inv_r], dim=-1).to(orig_dt)
        h = self.out_proj(h)
        g2 = torch.cat([self.scan_gate, self.scan_gate], dim=0).to(orig_dt).view(1, 1, -1)
        return z + g2 * h

    def exact_macs(self, height: int, width: int) -> int:
        H, W = int(height), int(width)
        N = H * W
        steps_x = 0 if W <= 1 else math.ceil(math.log2(W))
        steps_y = 0 if H <= 1 else math.ceil(math.log2(H))
        in_norm = 4 * N * self.D_c
        in_proj = N * (2 * self.D_c) * (20 * self.C)
        scan_x = 2 * N * self.C * (10 + 8 * steps_x + 4)
        scan_y = 2 * N * self.C * (10 + 8 * steps_y + 4)
        out_norm = 4 * N * (4 * self.C)
        out_proj = 4 * N * (4 * self.C) * self.D_c
        gate = 2 * N * self.D_c
        return int(in_norm + in_proj + scan_x + scan_y + out_norm + out_proj + gate)


# ---------------------------------------------------------------------------
# 3. Unified Hermitian CTC Attention (Language | Vision | Games | Math Graphs)
# ---------------------------------------------------------------------------


class UnifiedHermitianCTCAttention(nn.Module):
    """One clean complex-phase attention module spanning Language, Vision, Games, and Math.

    Supported `mode` values:
      - `"causal_1d_rope"`: Strictly causal (`j <= i`) 1D-RoPE complex Hermitian CTC (Language).
      - `"directional_2d_rope"`: Gravity-preserving 2D axial RoPE complex Hermitian CTC (Vision).
      - `"d4_isotropic"`: Strictly D4-equivariant 10-channel geometric phase + bias (Games / PDEs).
      - `"graph_sn"`: Strictly S_N permutation-equivariant relational graph phase + bias (Math / ASTs).

    Degenerate-limit theorem:
      In `"causal_1d_rope"` and `"directional_2d_rope"`, setting `eta -> 0, lam -> 0` (either via
      `eta_override=0.0, lam_override=0.0` or `ctc_eta_logit=-40, ctc_lambda_raw=-40`) reduces
      this module identically to standard real Softmax + 1D/2D split-half RoPE attention!
    """

    VALID_MODES = ("causal_1d_rope", "directional_2d_rope", "d4_isotropic", "graph_sn")

    def __init__(
        self,
        complex_dim: int,
        num_heads: int = 4,
        mode: str = "causal_1d_rope",
        use_qk_rmsnorm: bool = True,
        use_complex_linear: bool = True,
        use_meta_context: bool = False,
        meta_dim: int = 8,
        rel_dim: int = 10,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"mode must be one of {self.VALID_MODES}, got '{mode}'.")
        if complex_dim % num_heads != 0:
            raise ValueError(
                f"complex_dim ({complex_dim}) must be divisible by num_heads ({num_heads})."
            )
        self.D_c = int(complex_dim)
        self.H = int(num_heads)
        self.d_h = self.D_c // self.H
        self.mode = mode
        self.use_qk_rmsnorm = bool(use_qk_rmsnorm)
        self.use_complex_linear = bool(use_complex_linear)
        self.use_meta_context = bool(use_meta_context)
        self.rel_dim = int(rel_dim)
        self.scale = 1.0 / math.sqrt(2.0 * float(self.d_h))

        if self.mode == "directional_2d_rope" and self.d_h < 2:
            raise ValueError(
                f"directional_2d_rope requires head_complex_dim >= 2, got {self.d_h}."
            )

        # Projections: U(1)-covariant complex linear (half params!) OR unconstrained real linear
        if self.use_complex_linear:
            self.qkv_proj: nn.Module = FusedComplexLinearV6(self.D_c, 3 * self.D_c, bias=False)
            self.o_proj: nn.Module = FusedComplexLinearV6(
                self.D_c, self.D_c, bias=False, std_scale=residual_scale
            )
        else:
            self.qkv_proj = nn.Linear(2 * self.D_c, 6 * self.D_c, bias=False)
            self.o_proj = nn.Linear(2 * self.D_c, 2 * self.D_c, bias=False)
            std = 1.0 / math.sqrt(2.0 * float(self.D_c))
            nn.init.normal_(self.qkv_proj.weight, mean=0.0, std=std)
            nn.init.normal_(self.o_proj.weight, mean=0.0, std=std * residual_scale)

        if self.use_qk_rmsnorm:
            self.q_norm: Optional[OmniComplexQKRMSNorm] = OmniComplexQKRMSNorm(self.H, self.d_h)
            self.k_norm: Optional[OmniComplexQKRMSNorm] = OmniComplexQKRMSNorm(self.H, self.d_h)
        else:
            self.q_norm = None
            self.k_norm = None

        # Geometric pairwise parameters only for D4-isotropic and S_N graph modes
        if self.mode in ("d4_isotropic", "graph_sn"):
            self.geo_bias_w: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.H, self.rel_dim))
            self.geo_phase_w: Optional[nn.Parameter] = nn.Parameter(
                torch.randn(self.H, min(4, self.rel_dim)) * 0.12
            )
            self.gamma_raw: Optional[nn.Parameter] = nn.Parameter(torch.linspace(-1.2, 0.6, self.H))
        else:
            self.register_parameter("geo_bias_w", None)
            self.register_parameter("geo_phase_w", None)
            self.register_parameter("gamma_raw", None)

        # Hermitian CTC per-head phase & modulus coupling parameters
        self.ctc_lambda_raw = nn.Parameter(torch.full((self.H,), -0.5))
        self.ctc_eta_logit = nn.Parameter(torch.zeros(self.H))

        # Optional zero-init episode/context meta-modulation
        if self.use_meta_context:
            self.meta_mod: Optional[nn.Linear] = nn.Linear(int(meta_dim), 2 * self.H)
            nn.init.zeros_(self.meta_mod.weight)
            nn.init.zeros_(self.meta_mod.bias)
        else:
            self.meta_mod = None

    def _project_qkv(
        self, z: torch.Tensor
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        B, N, _ = z.shape
        H, d_h = self.H, self.d_h
        qkv = self.qkv_proj(z)  # [B, N, 6*D_c]
        qkv_r, qkv_i = qkv.chunk(2, dim=-1)
        qr, kr, vr = qkv_r.chunk(3, dim=-1)
        qi, ki, vi = qkv_i.chunk(3, dim=-1)

        qr = qr.view(B, N, H, d_h).transpose(1, 2)
        qi = qi.view(B, N, H, d_h).transpose(1, 2)
        kr = kr.view(B, N, H, d_h).transpose(1, 2)
        ki = ki.view(B, N, H, d_h).transpose(1, 2)
        vr = vr.view(B, N, H, d_h).transpose(1, 2)
        vi = vi.view(B, N, H, d_h).transpose(1, 2)
        return qr, qi, kr, ki, vr, vi

    def forward(
        self,
        z: torch.Tensor,
        *,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        rel_geom: Optional[torch.Tensor] = None,
        node_mask: Optional[torch.Tensor] = None,
        meta_context: Optional[torch.Tensor] = None,
        eta_override: Optional[float] = None,
        lam_override: Optional[float] = None,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass across all 4 gauge modes.

        Args:
            z: `[B, N, 2*D_c]` packed `[real, imag]`.
            rope_cos, rope_sin: `[1, 1, N, d_h]` for `"causal_1d_rope"` / `"directional_2d_rope"`.
            rel_geom: `[K, N, N]` or `[B, K, N, N]` for `"d4_isotropic"` / `"graph_sn"`.
            node_mask: optional `[B, N]` bool mask (`True` = valid token).
            meta_context: optional `[B, meta_dim]` or `[B, N, meta_dim]` zero-init modulation.
            eta_override: optional scalar override in `[0, 1]` (e.g., `0.0` for degenerate limit).
            lam_override: optional scalar override `>= 0` (e.g., `0.0` for degenerate limit).
            return_weights: if True, returns `(out, wr, wi)` where `wr, wi` have shape `[B, H, N, N]`.
        """
        B, N, _ = z.shape
        H, d_h, D_c = self.H, self.d_h, self.D_c
        orig_dt = z.dtype

        qr, qi, kr, ki, vr, vi = self._project_qkv(z)

        if self.q_norm is not None and self.k_norm is not None:
            qr, qi = self.q_norm(qr, qi)
            kr, ki = self.k_norm(kr, ki)

        # Apply diagonal U(1)^{d_h} RoPE gauge transport in 1D causal or 2D directional modes
        if self.mode in ("causal_1d_rope", "directional_2d_rope"):
            if rope_cos is None or rope_sin is None:
                raise ValueError(f"mode='{self.mode}' requires rope_cos and rope_sin.")
            cos_n = rope_cos[:, :, :N, :]
            sin_n = rope_sin[:, :, :N, :]
            qr, qi = apply_complex_rope(qr, qi, cos_n, sin_n)
            kr, ki = apply_complex_rope(kr, ki, cos_n, sin_n)

        # Complex Hermitian affinity A = (1 / sqrt(2*d_h)) * Q_tilde * conj(K_tilde)
        # Re(A) = (qr·kr + qi·ki) * scale  == EXACT real split-half RoPE dot product!
        # Im(A) = (qi·kr - qr·ki) * scale  == EXACT symplectic quadrature form!
        qr_s = qr * self.scale
        qi_s = qi * self.scale
        q_ri = torch.cat([qr_s, qi_s], dim=-1)       # [B, H, N, 2*d_h]
        k_ri = torch.cat([kr, ki], dim=-1)           # [B, H, N, 2*d_h]
        k_symp = torch.cat([-ki, kr], dim=-1)        # [B, H, N, 2*d_h]

        sr = torch.matmul(q_ri, k_ri.transpose(-2, -1)).float()
        si = torch.matmul(q_ri, k_symp.transpose(-2, -1)).float()

        # Pairwise geometry bias & scalar phase for D4-isotropic / S_N graph modes
        if self.mode in ("d4_isotropic", "graph_sn"):
            if rel_geom is None:
                raise ValueError(f"mode='{self.mode}' requires rel_geom.")
            assert (
                self.geo_bias_w is not None
                and self.geo_phase_w is not None
                and self.gamma_raw is not None
            )
            gf = rel_geom.float()
            p_k = self.geo_phase_w.shape[1]
            gamma = F.softplus(self.gamma_raw.float()).view(1, H, 1, 1)
            if gf.dim() == 3:
                bias_b = torch.einsum("hk,kij->hij", self.geo_bias_w.float(), gf).unsqueeze(0)
                bias_b = bias_b - gamma * gf[0].view(1, 1, N, N)
                phi = torch.einsum("hk,kij->hij", self.geo_phase_w.float(), gf[:p_k]).unsqueeze(0)
            else:
                bias_b = torch.einsum("hk,bkij->bhij", self.geo_bias_w.float(), gf)
                bias_b = bias_b - gamma * gf[:, 0].unsqueeze(1)
                phi = torch.einsum("hk,bkij->bhij", self.geo_phase_w.float(), gf[:, :p_k])
            cos_p = torch.cos(phi)
            sin_p = torch.sin(phi)
            ar = sr * cos_p - si * sin_p
            ai = sr * sin_p + si * cos_p
        else:
            ar = sr
            ai = si
            bias_b = None

        # Per-head (or meta-modulated) CTC parameters (lambda >= 0, eta in [0, 1])
        lam_logit = self.ctc_lambda_raw.float().view(1, H, 1, 1)
        eta_logit = self.ctc_eta_logit.float().view(1, H, 1, 1)
        if self.meta_mod is not None and meta_context is not None:
            mm = self.meta_mod(meta_context.to(self.meta_mod.weight.dtype)).float()
            if mm.dim() == 2:
                d_eta, d_lam = mm.chunk(2, dim=-1)
                eta_logit = eta_logit + 0.5 * torch.tanh(d_eta).view(B, H, 1, 1)
                lam_logit = lam_logit + 0.5 * torch.tanh(d_lam).view(B, H, 1, 1)
            else:
                # Token-level causal meta_context [B, N, meta_dim]
                d_eta, d_lam = mm.chunk(2, dim=-1)
                eta_logit = eta_logit + 0.5 * torch.tanh(d_eta).transpose(1, 2).unsqueeze(-1)
                lam_logit = lam_logit + 0.5 * torch.tanh(d_lam).transpose(1, 2).unsqueeze(-1)

        lam = (
            torch.full((1, H, 1, 1), float(lam_override), device=z.device, dtype=torch.float32)
            if lam_override is not None
            else F.softplus(lam_logit)
        )
        eta = (
            torch.full((1, H, 1, 1), float(eta_override), device=z.device, dtype=torch.float32)
            if eta_override is not None
            else torch.sigmoid(eta_logit)
        )

        a_mag = torch.sqrt(ar * ar + ai * ai + 1e-4)
        logits = ar + lam * a_mag
        if bias_b is not None:
            logits = logits + bias_b

        causal_mask: Optional[torch.Tensor] = None
        if self.mode == "causal_1d_rope":
            causal_mask = torch.ones((N, N), device=z.device, dtype=torch.bool).tril()
            logits = logits.masked_fill(~causal_mask.view(1, 1, N, N), -1e9)
        if node_mask is not None:
            logits = logits.masked_fill(~node_mask[:, None, None, :], -1e9)

        m = F.softmax(logits, dim=-1)
        inv_mag = eta / a_mag
        wr = m * ((1.0 - eta) + ar * inv_mag)
        wi = m * (ai * inv_mag)

        if causal_mask is not None:
            cm = causal_mask.view(1, 1, N, N)
            wr = wr.masked_fill(~cm, 0.0)
            wi = wi.masked_fill(~cm, 0.0)

        # Symplectic complex value transport: (wr + i wi) * (vr + i vi)
        v_ri = torch.cat([vr, vi], dim=-1)
        v_nivr = torch.cat([-vi, vr], dim=-1)
        out_ri = torch.matmul(wr.to(orig_dt), v_ri) + torch.matmul(wi.to(orig_dt), v_nivr)
        mr, mi = out_ri.chunk(2, dim=-1)

        m_re = mr.transpose(1, 2).contiguous().view(B, N, D_c)
        m_im = mi.transpose(1, 2).contiguous().view(B, N, D_c)
        out = self.o_proj(torch.cat([m_re, m_im], dim=-1))
        if return_weights:
            return out, wr, wi
        return out

    def exact_macs(self, num_tokens: int) -> int:
        N = int(num_tokens)
        D_c, H, d_h = self.D_c, self.H, self.d_h
        qkv_macs = 4 * N * D_c * (3 * D_c)
        o_macs = 4 * N * D_c * D_c
        qk_norm_macs = (8 * N * D_c) if self.use_qk_rmsnorm else 0
        rope_macs = (8 * N * D_c) if self.mode in ("causal_1d_rope", "directional_2d_rope") else 0
        qkt_macs = 4 * H * N * N * d_h
        geo_macs = (14 * H * N * N) if self.mode in ("d4_isotropic", "graph_sn") else 0
        ctc_macs = 10 * H * N * N
        wv_macs = 4 * H * N * N * d_h
        return int(
            qkv_macs + o_macs + qk_norm_macs + rope_macs + qkt_macs + geo_macs + ctc_macs + wv_macs
        )


class OmniHopfBlock(nn.Module):
    """Pre-ComplexRMSNorm UnifiedHermitianCTCAttention + ComplexSwiGLU Transformer block."""

    def __init__(
        self,
        complex_dim: int,
        num_heads: int,
        hidden_complex: int,
        mode: str = "causal_1d_rope",
        use_qk_rmsnorm: bool = True,
        use_complex_linear: bool = True,
        use_meta_context: bool = False,
        meta_dim: int = 8,
        rel_dim: int = 10,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.norm1 = ComplexRMSNorm(complex_dim)
        self.attn = UnifiedHermitianCTCAttention(
            complex_dim=complex_dim,
            num_heads=num_heads,
            mode=mode,
            use_qk_rmsnorm=use_qk_rmsnorm,
            use_complex_linear=use_complex_linear,
            use_meta_context=use_meta_context,
            meta_dim=meta_dim,
            rel_dim=rel_dim,
            residual_scale=residual_scale,
        )
        self.norm2 = ComplexRMSNorm(complex_dim) if use_complex_linear else RealRMSNorm(2 * complex_dim)
        self.use_complex_linear = bool(use_complex_linear)
        if self.use_complex_linear:
            self.ffn: nn.Module = ComplexSwiGLUV6(
                complex_dim=complex_dim,
                hidden_complex=hidden_complex,
                residual_scale=residual_scale,
            )
            # Sparse radial gating threshold (prevents always-open silu(|z| >= 0)!)
            with torch.no_grad():
                self.ffn.gate_bias.fill_(-1.0)
        else:
            self.ffn = RealSwiGLU(
                embed_dim=2 * complex_dim,
                mlp_hidden=2 * hidden_complex,
                residual_scale=residual_scale,
            )

    def forward(
        self,
        z: torch.Tensor,
        *,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        rel_geom: Optional[torch.Tensor] = None,
        node_mask: Optional[torch.Tensor] = None,
        stiffness: Optional[torch.Tensor] = None,
        meta_context: Optional[torch.Tensor] = None,
        eta_override: Optional[float] = None,
        lam_override: Optional[float] = None,
    ) -> torch.Tensor:
        h = self.attn(
            self.norm1(z),
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            rel_geom=rel_geom,
            node_mask=node_mask,
            meta_context=meta_context,
            eta_override=eta_override,
            lam_override=lam_override,
        )
        assert isinstance(h, torch.Tensor)
        if stiffness is not None:
            z = z + stiffness * h
            z = z + stiffness * self.ffn(self.norm2(z))
        else:
            z = z + h
            z = z + self.ffn(self.norm2(z))
        return z

    def exact_macs(self, num_tokens: int) -> int:
        norm_macs = 8 * int(num_tokens) * self.attn.D_c
        ffn_macs = (
            self.ffn.exact_non_linear_macs(num_tokens)
            if isinstance(self.ffn, ComplexSwiGLUV6)
            else self.ffn.exact_macs(num_tokens)
        )
        return int(norm_macs + self.attn.exact_macs(num_tokens) + ffn_macs)


# ---------------------------------------------------------------------------
# 4. Autoregressive Language Models: OmniHopfLM vs. Iso-MAC StandardGPTBaseline
# ---------------------------------------------------------------------------


@dataclass
class OmniHopfLMConfig:
    """Configuration for unified causal language model `OmniHopfLM`."""

    vocab_size: int = 256
    max_seq_len: int = 256
    complex_dim: int = 64          # real embed_dim = 2 * complex_dim
    num_layers: int = 4
    num_heads: int = 4
    ffn_mult: float = 2.0          # hidden_complex = max(8, round(complex_dim * ffn_mult))
    use_causal_scan: bool = True
    scan_channels: int = 32
    use_mid_scan: bool = False
    use_qk_rmsnorm: bool = True
    use_complex_linear: bool = False  # True -> U(1) 2x param-compressed; False -> exact Llama/GPT superset!
    rope_theta: float = 10000.0
    exit_layer: Optional[int] = None
    max_deliberation_steps: int = 3
    use_meta_context: bool = False
    meta_dim: int = 8
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}.")
        if self.complex_dim % self.num_heads != 0:
            raise ValueError(
                f"complex_dim ({self.complex_dim}) must be divisible by num_heads ({self.num_heads})."
            )
        if self.max_deliberation_steps < 1:
            raise ValueError(
                f"max_deliberation_steps must be >= 1, got {self.max_deliberation_steps}."
            )

    @property
    def embed_dim(self) -> int:
        return 2 * self.complex_dim

    @property
    def head_complex_dim(self) -> int:
        return self.complex_dim // self.num_heads

    @property
    def hidden_complex(self) -> int:
        return max(8, int(round(self.complex_dim * self.ffn_mult)))

    @property
    def resolved_exit_layer(self) -> int:
        if self.exit_layer is not None:
            return max(1, min(self.num_layers, int(self.exit_layer)))
        if self.num_layers <= 1:
            return 1
        return max(1, min(self.num_layers - 1, self.num_layers // 2))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OmniHopfLMOutput:
    """Autoregressive output with mid-layer metacognitive tap & adaptive deliberation stats."""

    logits: torch.Tensor                  # [B, T, V]
    mid_logits: torch.Tensor              # [B, T, V] from L // 2 early-exit tap
    mid_entropy: torch.Tensor             # [B, T] strictly causal normalized entropy in [0, 1]
    final_entropy: torch.Tensor           # [B, T] strictly causal normalized entropy in [0, 1]
    deliberation_steps_used: int = 1
    early_exit_frac: float = 0.0
    delib_frac: float = 0.0


class OmniHopfLM(nn.Module):
    """Unified Causal Language Model: Causal Complex KS-SSM + 1D-RoPE Hermitian CTC + Adaptive Compute.

    Guarantees:
      - Exact zero future-token leakage across embedding, causal scan, all L attention layers,
        L // 2 mid-layer tap, Dirichlet stiffness, and T = 1..3 recurrent latent deliberation.
      - Exact zero-init identity on causal scans (`scan_gate = 0`) and recurrent deliberation
        (`delib_alpha = 0` -> `T = 1 == T = 3` at initialization).
    """

    def __init__(self, cfg: Optional[OmniHopfLMConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or OmniHopfLMConfig()
        c = self.cfg
        D_c = c.complex_dim
        d_real = c.embed_dim

        self.token_embed = nn.Embedding(c.vocab_size, d_real)
        nn.init.normal_(self.token_embed.weight, mean=0.0, std=0.02)

        # Optional O(log T) strictly causal complex associative scan stem
        self.causal_scan: Optional[CausalComplexKoggeStoneScan1D] = (
            CausalComplexKoggeStoneScan1D(
                complex_dim=D_c,
                scan_channels=c.scan_channels,
                use_complex_out=c.use_complex_linear,
            )
            if c.use_causal_scan
            else None
        )
        self.mid_scan: Optional[CausalComplexKoggeStoneScan1D] = (
            CausalComplexKoggeStoneScan1D(
                complex_dim=D_c,
                scan_channels=c.scan_channels,
                use_complex_out=c.use_complex_linear,
            )
            if c.use_mid_scan
            else None
        )

        # Dirichlet boundary context anchoring stiffness parameter (zero overhead when mask=None)
        self.kappa_raw = nn.Parameter(torch.tensor(0.0))

        # L blocks of causal 1D-RoPE Hermitian CTC + ComplexSwiGLU
        res_scale = 1.0 / math.sqrt(2.0 * float(c.num_layers))
        self.blocks = nn.ModuleList(
            [
                OmniHopfBlock(
                    complex_dim=D_c,
                    num_heads=c.num_heads,
                    hidden_complex=c.hidden_complex,
                    mode="causal_1d_rope",
                    use_qk_rmsnorm=c.use_qk_rmsnorm,
                    use_complex_linear=c.use_complex_linear,
                    use_meta_context=c.use_meta_context,
                    meta_dim=c.meta_dim,
                    residual_scale=res_scale,
                )
                for _ in range(c.num_layers)
            ]
        )

        # Token-level Mid-Layer (L // 2) Metacognitive Early-Exit Tap (strictly pointwise!)
        self.mid_norm = ComplexRMSNorm(D_c)
        self.mid_lm_head = nn.Linear(d_real, c.vocab_size, bias=False)
        nn.init.normal_(self.mid_lm_head.weight, mean=0.0, std=0.02)

        # Zero-init Recurrent Latent Deliberation (T = 1..max_deliberation_steps)
        self.delib_inj = FusedComplexLinearV6(D_c, D_c, bias=False, std_scale=0.25)
        self.delib_alpha = nn.Parameter(torch.zeros(max(1, c.max_deliberation_steps - 1)))

        self.final_norm = ComplexRMSNorm(D_c)
        self.lm_head = nn.Linear(d_real, c.vocab_size, bias=False)
        if c.tie_weights:
            self.lm_head.weight = self.token_embed.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

        cos, sin = build_1d_rope_cache(c.head_complex_dim, c.max_seq_len, rope_theta=c.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len <= self.rope_cos.shape[2]:
            return self.rope_cos[:, :, :seq_len, :], self.rope_sin[:, :, :seq_len, :]
        return build_1d_rope_cache(
            self.cfg.head_complex_dim, seq_len, rope_theta=self.cfg.rope_theta, device=device
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        deliberation_steps: int = 1,
        dirichlet_mask: Optional[torch.Tensor] = None,
        meta_context: Optional[torch.Tensor] = None,
        eta_override: Optional[float] = None,
        lam_override: Optional[float] = None,
    ) -> OmniHopfLMOutput:
        """Strictly causal autoregressive forward pass.

        Args:
            input_ids: `[B, T]` integer token indices.
            deliberation_steps: `T >= 1` recurrent latent thinking steps (`1` = standard single pass).
            dirichlet_mask: optional `[B, T]` float in `[0, 1]` pinning verified context tokens.
            meta_context: optional `[B, meta_dim]` or `[B, T, meta_dim]` zero-init modulation.
        """
        B, T = input_ids.shape
        cos, sin = self._get_rope(T, input_ids.device)

        z = self.token_embed(input_ids)  # [B, T, 2*D_c]
        stiffness: Optional[torch.Tensor] = None
        if dirichlet_mask is not None:
            kappa = (0.75 * torch.sigmoid(self.kappa_raw)).to(z.dtype)
            stiffness = 1.0 - kappa * dirichlet_mask.clamp(0.0, 1.0).unsqueeze(-1).to(z.dtype)

        if self.causal_scan is not None:
            z = self.causal_scan(z)
        z_anchor = z

        exit_idx = self.cfg.resolved_exit_layer
        mid_logits: Optional[torch.Tensor] = None

        for i, blk in enumerate(self.blocks):
            z = blk(
                z,
                rope_cos=cos,
                rope_sin=sin,
                stiffness=stiffness,
                meta_context=meta_context,
                eta_override=eta_override,
                lam_override=lam_override,
            )
            if (i + 1) == exit_idx:
                mid_logits = self.mid_lm_head(self.mid_norm(z))
                if self.mid_scan is not None:
                    z = self.mid_scan(z)

        assert mid_logits is not None

        # Zero-init strictly causal recurrent latent deliberation (T = 1..max_deliberation_steps)
        T_delib = max(1, int(deliberation_steps))
        for s in range(1, T_delib):
            h_in = z + self.delib_inj(z_anchor)
            h_d = self.blocks[-1](
                h_in,
                rope_cos=cos,
                rope_sin=sin,
                stiffness=stiffness,
                meta_context=meta_context,
                eta_override=eta_override,
                lam_override=lam_override,
            )
            a_idx = min(s - 1, self.delib_alpha.numel() - 1)
            alpha_s = torch.tanh(self.delib_alpha[a_idx]).to(z.dtype)
            if stiffness is not None:
                z = z + stiffness * alpha_s * (h_d - z)
            else:
                z = z + alpha_s * (h_d - z)

        logits = self.lm_head(self.final_norm(z))
        return OmniHopfLMOutput(
            logits=logits,
            mid_logits=mid_logits,
            mid_entropy=_normalized_entropy(mid_logits),
            final_entropy=_normalized_entropy(logits),
            deliberation_steps_used=T_delib,
        )

    @torch.no_grad()
    def forward_adaptive(
        self,
        input_ids: torch.Tensor,
        *,
        exit_entropy_threshold: float = 0.25,
        delib_entropy_threshold: float = 0.65,
        max_deliberation_steps: Optional[int] = None,
        dirichlet_mask: Optional[torch.Tensor] = None,
        meta_context: Optional[torch.Tensor] = None,
    ) -> OmniHopfLMOutput:
        """Strictly causal token-level adaptive inference (L/2 early exit + high-entropy T=2..3)."""
        T_max = max(
            1,
            int(
                max_deliberation_steps
                if max_deliberation_steps is not None
                else self.cfg.max_deliberation_steps
            ),
        )
        B, T = input_ids.shape
        cos, sin = self._get_rope(T, input_ids.device)

        z = self.token_embed(input_ids)
        stiffness: Optional[torch.Tensor] = None
        if dirichlet_mask is not None:
            kappa = (0.75 * torch.sigmoid(self.kappa_raw)).to(z.dtype)
            stiffness = 1.0 - kappa * dirichlet_mask.clamp(0.0, 1.0).unsqueeze(-1).to(z.dtype)

        if self.causal_scan is not None:
            z = self.causal_scan(z)
        z_anchor = z

        exit_idx = self.cfg.resolved_exit_layer
        for i in range(exit_idx):
            z = self.blocks[i](
                z, rope_cos=cos, rope_sin=sin, stiffness=stiffness, meta_context=meta_context
            )

        mid_logits = self.mid_lm_head(self.mid_norm(z))
        mid_ent = _normalized_entropy(mid_logits)  # [B, T], strictly causal!
        early_mask = mid_ent < float(exit_entropy_threshold)
        early_exit_frac = float(early_mask.float().mean().item())

        # If ALL tokens in batch are confident at L // 2, skip upper blocks completely!
        if bool(early_mask.all().item()):
            return OmniHopfLMOutput(
                logits=mid_logits,
                mid_logits=mid_logits,
                mid_entropy=mid_ent,
                final_entropy=mid_ent,
                deliberation_steps_used=0,
                early_exit_frac=1.0,
                delib_frac=0.0,
            )

        if self.mid_scan is not None:
            z = self.mid_scan(z)
        for i in range(exit_idx, len(self.blocks)):
            z = self.blocks[i](
                z, rope_cos=cos, rope_sin=sin, stiffness=stiffness, meta_context=meta_context
            )

        base_logits = self.lm_head(self.final_norm(z))
        base_ent = _normalized_entropy(base_logits)
        delib_mask = (~early_mask) & (base_ent > float(delib_entropy_threshold))
        delib_frac = float(delib_mask.float().mean().item())
        steps_used = 1

        if T_max > 1 and bool(delib_mask.any().item()):
            dm = delib_mask.unsqueeze(-1).to(z.dtype)
            for s in range(1, T_max):
                h_d = self.blocks[-1](
                    z + self.delib_inj(z_anchor),
                    rope_cos=cos,
                    rope_sin=sin,
                    stiffness=stiffness,
                    meta_context=meta_context,
                )
                a_idx = min(s - 1, self.delib_alpha.numel() - 1)
                alpha_s = torch.tanh(self.delib_alpha[a_idx]).to(z.dtype)
                step_delta = alpha_s * (h_d - z)
                if stiffness is not None:
                    step_delta = stiffness * step_delta
                z = z + dm * step_delta
            steps_used = T_max
            deep_logits = self.lm_head(self.final_norm(z))
        else:
            deep_logits = base_logits

        final_logits = torch.where(early_mask.unsqueeze(-1), mid_logits, deep_logits)
        return OmniHopfLMOutput(
            logits=final_logits,
            mid_logits=mid_logits,
            mid_entropy=mid_ent,
            final_entropy=_normalized_entropy(final_logits),
            deliberation_steps_used=steps_used,
            early_exit_frac=early_exit_frac,
            delib_frac=delib_frac,
        )

    def exact_mac_breakdown(self, seq_len: int, deliberation_steps: int = 1) -> dict[str, int]:
        T = int(seq_len)
        scan_macs = self.causal_scan.exact_macs(T) if self.causal_scan is not None else 0
        if self.mid_scan is not None:
            scan_macs += self.mid_scan.exact_macs(T)
        blocks_macs = sum(b.exact_macs(T) for b in self.blocks)
        extra_delib = max(0, int(deliberation_steps) - 1)
        delib_macs = extra_delib * (
            self.delib_inj.macs_for_tokens(T) + self.blocks[-1].exact_macs(T)
        )
        mid_head_macs = T * self.cfg.embed_dim * self.cfg.vocab_size
        final_head_macs = T * self.cfg.embed_dim * self.cfg.vocab_size
        total = scan_macs + blocks_macs + delib_macs + mid_head_macs + final_head_macs
        return {
            "scan_macs": int(scan_macs),
            "blocks_macs": int(blocks_macs),
            "deliberation_macs": int(delib_macs),
            "mid_head_macs": int(mid_head_macs),
            "lm_head_macs": int(final_head_macs),
            "total_macs": int(total),
            "total_macs_no_mid_tap": int(total - mid_head_macs),
        }

    def exact_total_macs(self, seq_len: int, deliberation_steps: int = 1) -> int:
        return self.exact_mac_breakdown(seq_len, deliberation_steps=deliberation_steps)["total_macs"]


@dataclass
class StandardGPTConfig:
    """Configuration for strong modern Llama/GPT baseline (1D-RoPE + SwiGLU + QK-RMSNorm)."""

    vocab_size: int = 256
    max_seq_len: int = 256
    embed_dim: int = 128
    num_layers: int = 4
    num_heads: int = 4
    mlp_hidden: int = 384
    use_qk_rmsnorm: bool = True
    rope_theta: float = 10000.0
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.embed_dim % self.num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")
        if (self.embed_dim // self.num_heads) % 2 != 0:
            raise ValueError("head_dim must be even for 1D-RoPE.")

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.num_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StandardCausalRoPEAttention(nn.Module):
    """Canonical Llama/GPT causal 1D-RoPE Softmax attention with QK-RMSNorm and Flash/SDPA."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        use_qk_rmsnorm: bool = True,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.D = int(embed_dim)
        self.H = int(num_heads)
        self.d_head = self.D // self.H
        self.use_qk_rmsnorm = bool(use_qk_rmsnorm)

        self.qkv_proj = nn.Linear(self.D, 3 * self.D, bias=False)
        self.o_proj = nn.Linear(self.D, self.D, bias=False)
        std = 1.0 / math.sqrt(float(self.D))
        nn.init.normal_(self.qkv_proj.weight, mean=0.0, std=std)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=std * residual_scale)

        self.q_norm = RealQKRMSNorm(self.H, self.d_head) if self.use_qk_rmsnorm else None
        self.k_norm = RealQKRMSNorm(self.H, self.d_head) if self.use_qk_rmsnorm else None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.H, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.H, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.H, self.d_head).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_split_half_rope(q, cos[:, :, :T, :], sin[:, :, :T, :])
        k = apply_split_half_rope(k, cos[:, :, :T, :], sin[:, :, :T, :])
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out)

    def exact_macs(self, seq_len: int) -> int:
        T, D = int(seq_len), self.D
        proj = 4 * T * D * D
        qk_norm = (4 * T * D) if self.use_qk_rmsnorm else 0
        rope = 4 * T * D
        attn = 2 * T * T * D
        return int(proj + qk_norm + rope + attn)


class StandardGPTBaseline(nn.Module):
    """Strong modern Llama/GPT baseline (1D-RoPE + SwiGLU + QK-RMSNorm) with exact MAC accounting."""

    def __init__(self, cfg: Optional[StandardGPTConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or StandardGPTConfig()
        c = self.cfg

        self.token_embed = nn.Embedding(c.vocab_size, c.embed_dim)
        nn.init.normal_(self.token_embed.weight, mean=0.0, std=0.02)

        res_scale = 1.0 / math.sqrt(2.0 * float(c.num_layers))
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm1": RealRMSNorm(c.embed_dim),
                        "attn": StandardCausalRoPEAttention(
                            c.embed_dim,
                            c.num_heads,
                            use_qk_rmsnorm=c.use_qk_rmsnorm,
                            residual_scale=res_scale,
                        ),
                        "norm2": RealRMSNorm(c.embed_dim),
                        "ffn": RealSwiGLU(c.embed_dim, c.mlp_hidden, residual_scale=res_scale),
                    }
                )
                for _ in range(c.num_layers)
            ]
        )
        self.final_norm = RealRMSNorm(c.embed_dim)
        self.lm_head = nn.Linear(c.embed_dim, c.vocab_size, bias=False)
        if c.tie_weights:
            self.lm_head.weight = self.token_embed.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

        cos, sin = build_1d_rope_cache(c.head_dim // 2, c.max_seq_len, rope_theta=c.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, T = input_ids.shape
        if T <= self.rope_cos.shape[2]:
            cos, sin = self.rope_cos[:, :, :T, :], self.rope_sin[:, :, :T, :]
        else:
            cos, sin = build_1d_rope_cache(
                self.cfg.head_dim // 2, T, rope_theta=self.cfg.rope_theta, device=input_ids.device
            )
        h = self.token_embed(input_ids)
        for blk in self.blocks:
            h = h + blk["attn"](blk["norm1"](h), cos, sin)
            h = h + blk["ffn"](blk["norm2"](h))
        return self.lm_head(self.final_norm(h))

    def exact_mac_breakdown(self, seq_len: int) -> dict[str, int]:
        T = int(seq_len)
        blocks_macs = 0
        for blk in self.blocks:
            blocks_macs += 4 * T * self.cfg.embed_dim
            blocks_macs += blk["attn"].exact_macs(T)
            blocks_macs += blk["ffn"].exact_macs(T)
        lm_head_macs = T * self.cfg.embed_dim * self.cfg.vocab_size
        return {
            "blocks_macs": int(blocks_macs),
            "lm_head_macs": int(lm_head_macs),
            "total_macs": int(blocks_macs + lm_head_macs),
        }

    def exact_total_macs(self, seq_len: int) -> int:
        return self.exact_mac_breakdown(seq_len)["total_macs"]


def match_gpt_to_omnihopf_budget(
    omni_cfg: OmniHopfLMConfig,
    seq_len: int,
    include_mid_tap_in_budget: bool = False,
) -> StandardGPTConfig:
    """Build an honest iso-MAC `StandardGPTConfig` with `gpt.total_macs >= omni.total_macs`."""
    omni = OmniHopfLM(omni_cfg)
    bd = omni.exact_mac_breakdown(seq_len)
    target = bd["total_macs"] if include_mid_tap_in_budget else bd["total_macs_no_mid_tap"]

    d = omni_cfg.embed_dim
    best_mlp = max(16, int(round(omni_cfg.hidden_complex * 2)))
    # Round up in steps of 8 until StandardGPTBaseline >= target MACs
    while True:
        cand_cfg = StandardGPTConfig(
            vocab_size=omni_cfg.vocab_size,
            max_seq_len=omni_cfg.max_seq_len,
            embed_dim=d,
            num_layers=omni_cfg.num_layers,
            num_heads=omni_cfg.num_heads,
            mlp_hidden=best_mlp,
            use_qk_rmsnorm=omni_cfg.use_qk_rmsnorm,
            rope_theta=omni_cfg.rope_theta,
            tie_weights=omni_cfg.tie_weights,
        )
        if StandardGPTBaseline(cand_cfg).exact_total_macs(seq_len) >= target:
            return cand_cfg
        best_mlp += 8


# ---------------------------------------------------------------------------
# 5. Vision Transformers: OmniHopfViT vs. Iso-MAC StandardViTBaseline
# ---------------------------------------------------------------------------


class IsotropicD4PatchEmbed(nn.Module):
    """Exact D4-equivariant patch embedding (averages p x p kernel over all 8 D4 symmetries)."""

    def __init__(self, in_channels: int, out_channels: int, patch_size: int) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.patch_size = int(patch_size)
        self.weight = nn.Parameter(
            torch.randn(self.out_channels, self.in_channels, self.patch_size, self.patch_size)
            * (1.0 / math.sqrt(float(self.in_channels * self.patch_size * self.patch_size)))
        )
        self.bias = nn.Parameter(torch.zeros(self.out_channels))

    def _d4_symmetrized_weight(self) -> torch.Tensor:
        w = self.weight
        acc = w
        for k in (1, 2, 3):
            acc = acc + torch.rot90(w, k, dims=(-2, -1))
        wf = torch.flip(w, dims=(-1,))
        acc = acc + wf
        for k in (1, 2, 3):
            acc = acc + torch.rot90(wf, k, dims=(-2, -1))
        return acc * 0.125

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_sym = self._d4_symmetrized_weight().to(x.dtype)
        return F.conv2d(x, w_sym, self.bias.to(x.dtype), stride=self.patch_size)


@dataclass
class OmniHopfViTConfig:
    """Configuration for unified 2D Vision Transformer `OmniHopfViT`."""

    image_size: int = 32
    patch_size: int = 4
    in_channels: int = 3
    num_classes: int = 10
    complex_dim: int = 64          # d_real = 2 * complex_dim
    num_layers: int = 6
    num_heads: int = 4
    ffn_mult: float = 2.0
    attn_mode: str = "directional_2d_rope"  # "directional_2d_rope" | "d4_isotropic"
    use_directional_scan: bool = True
    scan_channels: int = 16
    use_qk_rmsnorm: bool = True
    use_complex_linear: Optional[bool] = None  # Auto: False in directional_2d_rope, True in d4_isotropic
    rope_theta: float = 100.0
    exit_layer: Optional[int] = None
    max_deliberation_steps: int = 3
    use_meta_context: bool = False
    meta_dim: int = 8

    def __post_init__(self) -> None:
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size ({self.image_size}) must be divisible by patch_size ({self.patch_size})."
            )
        if self.attn_mode not in ("directional_2d_rope", "d4_isotropic"):
            raise ValueError(
                f"attn_mode must be 'directional_2d_rope' or 'd4_isotropic', got '{self.attn_mode}'."
            )
        if self.complex_dim % self.num_heads != 0:
            raise ValueError(
                f"complex_dim ({self.complex_dim}) must be divisible by num_heads ({self.num_heads})."
            )
        if self.use_complex_linear is None:
            self.use_complex_linear = self.attn_mode == "d4_isotropic"

    @property
    def embed_dim(self) -> int:
        return 2 * self.complex_dim

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        g = self.grid_size
        return g * g

    @property
    def head_complex_dim(self) -> int:
        return self.complex_dim // self.num_heads

    @property
    def hidden_complex(self) -> int:
        return max(8, int(round(self.complex_dim * self.ffn_mult)))

    @property
    def resolved_exit_layer(self) -> int:
        if self.exit_layer is not None:
            return max(1, min(self.num_layers, int(self.exit_layer)))
        if self.num_layers <= 1:
            return 1
        return max(1, min(self.num_layers - 1, self.num_layers // 2))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OmniHopfViTOutput:
    """Vision output with mid-layer metacognitive early-exit tap and adaptive telemetry."""

    logits: torch.Tensor                  # [B, num_classes]
    mid_logits: torch.Tensor              # [B, num_classes] from L // 2 tap
    mid_entropy: torch.Tensor             # [B] normalized entropy in [0, 1]
    final_entropy: torch.Tensor           # [B] normalized entropy in [0, 1]
    deliberation_steps_used: int = 1
    early_exit_frac: float = 0.0
    delib_frac: float = 0.0


class OmniHopfViT(nn.Module):
    """Unified Vision Transformer uniting directional gravity-aware vision and exact D4 isotropy.

    - In `attn_mode="directional_2d_rope"` (default for natural images like CIFAR-10 / ImageNet):
      uses directional patch stem + optional 4-way `DirectionalComplexScan2D` (+x, -x, +y, -y) +
      2D axial directional RoPE Hermitian CTC blocks -> strictly distinguishes upright vs upside-down!
    - In `attn_mode="d4_isotropic"` (games / microscopy / isotropic PDEs):
      uses `IsotropicD4PatchEmbed` + exact D4 pairwise geometry -> exact `< 1e-4` D4 invariance!
    """

    def __init__(self, cfg: Optional[OmniHopfViTConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or OmniHopfViTConfig()
        c = self.cfg
        D_c = c.complex_dim
        d_real = c.embed_dim
        self.is_d4 = c.attn_mode == "d4_isotropic"

        if self.is_d4:
            self.patch_embed: nn.Module = IsotropicD4PatchEmbed(
                c.in_channels, d_real, c.patch_size
            )
            self.dir_scan: Optional[DirectionalComplexScan2D] = None
        else:
            self.patch_embed = nn.Conv2d(
                c.in_channels, d_real, kernel_size=c.patch_size, stride=c.patch_size
            )
            self.dir_scan = (
                DirectionalComplexScan2D(
                    complex_dim=D_c,
                    scan_channels=c.scan_channels,
                    use_complex_out=c.use_complex_linear,
                )
                if c.use_directional_scan
                else None
            )

        res_scale = 1.0 / math.sqrt(2.0 * float(c.num_layers))
        self.blocks = nn.ModuleList(
            [
                OmniHopfBlock(
                    complex_dim=D_c,
                    num_heads=c.num_heads,
                    hidden_complex=c.hidden_complex,
                    mode=c.attn_mode,
                    use_qk_rmsnorm=c.use_qk_rmsnorm,
                    use_complex_linear=c.use_complex_linear,
                    use_meta_context=c.use_meta_context,
                    meta_dim=c.meta_dim,
                    residual_scale=res_scale,
                )
                for _ in range(c.num_layers)
            ]
        )

        # Mid-Layer (L // 2) Early-Exit Tap
        self.mid_norm = ComplexRMSNorm(D_c)
        self.mid_head = nn.Linear(d_real, c.num_classes)

        # Zero-init Recurrent Latent Deliberation (T = 1..max_deliberation_steps)
        self.delib_inj = FusedComplexLinearV6(D_c, D_c, bias=False, std_scale=0.25)
        self.delib_alpha = nn.Parameter(torch.zeros(max(1, c.max_deliberation_steps - 1)))

        self.final_norm = ComplexRMSNorm(D_c)
        self.head = nn.Linear(d_real, c.num_classes)

        if self.is_d4:
            self.register_buffer("d4_geom", build_d4_pairwise_geometry(c.grid_size), persistent=False)
            self.register_buffer("rope_cos", torch.empty(0), persistent=False)
            self.register_buffer("rope_sin", torch.empty(0), persistent=False)
        else:
            cos, sin = build_2d_directional_rope_cache(
                c.head_complex_dim, c.grid_size, c.grid_size, rope_theta=c.rope_theta
            )
            self.register_buffer("d4_geom", torch.empty(0), persistent=False)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def _get_spatial_geometry(
        self, h_p: int, w_p: int, device: torch.device
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.is_d4:
            if h_p != w_p:
                raise ValueError(f"d4_isotropic mode requires square patch grid, got {h_p}x{w_p}.")
            if h_p == self.cfg.grid_size:
                return None, None, self.d4_geom
            return None, None, build_d4_pairwise_geometry(h_p).to(device)
        if h_p == self.cfg.grid_size and w_p == self.cfg.grid_size:
            return self.rope_cos, self.rope_sin, None
        cos, sin = build_2d_directional_rope_cache(
            self.cfg.head_complex_dim, h_p, w_p, rope_theta=self.cfg.rope_theta, device=device
        )
        return cos, sin, None

    def forward(
        self,
        x: torch.Tensor,
        *,
        deliberation_steps: int = 1,
        meta_context: Optional[torch.Tensor] = None,
        eta_override: Optional[float] = None,
        lam_override: Optional[float] = None,
    ) -> OmniHopfViTOutput:
        """Args: `x [B, C, H, W]`."""
        feat = self.patch_embed(x)  # [B, 2*D_c, H_p, W_p]
        _, _, h_p, w_p = feat.shape
        cos, sin, geom = self._get_spatial_geometry(h_p, w_p, x.device)

        z = feat.flatten(2).transpose(1, 2).contiguous()  # [B, N, 2*D_c]
        if self.dir_scan is not None:
            z = self.dir_scan(z, height=h_p, width=w_p)
        z_anchor = z

        exit_idx = self.cfg.resolved_exit_layer
        mid_logits: Optional[torch.Tensor] = None
        for i, blk in enumerate(self.blocks):
            z = blk(
                z,
                rope_cos=cos,
                rope_sin=sin,
                rel_geom=geom,
                meta_context=meta_context,
                eta_override=eta_override,
                lam_override=lam_override,
            )
            if (i + 1) == exit_idx:
                mid_logits = self.mid_head(self.mid_norm(z).mean(dim=1))

        assert mid_logits is not None

        T_delib = max(1, int(deliberation_steps))
        for s in range(1, T_delib):
            h_d = self.blocks[-1](
                z + self.delib_inj(z_anchor),
                rope_cos=cos,
                rope_sin=sin,
                rel_geom=geom,
                meta_context=meta_context,
                eta_override=eta_override,
                lam_override=lam_override,
            )
            a_idx = min(s - 1, self.delib_alpha.numel() - 1)
            alpha_s = torch.tanh(self.delib_alpha[a_idx]).to(z.dtype)
            z = z + alpha_s * (h_d - z)

        logits = self.head(self.final_norm(z).mean(dim=1))
        return OmniHopfViTOutput(
            logits=logits,
            mid_logits=mid_logits,
            mid_entropy=_normalized_entropy(mid_logits),
            final_entropy=_normalized_entropy(logits),
            deliberation_steps_used=T_delib,
        )

    @torch.no_grad()
    def forward_adaptive(
        self,
        x: torch.Tensor,
        *,
        exit_entropy_threshold: float = 0.20,
        delib_entropy_threshold: float = 0.65,
        max_deliberation_steps: Optional[int] = None,
        meta_context: Optional[torch.Tensor] = None,
    ) -> OmniHopfViTOutput:
        """True sub-batch adaptive inference: confident images skip upper L/2 blocks completely!"""
        T_max = max(
            1,
            int(
                max_deliberation_steps
                if max_deliberation_steps is not None
                else self.cfg.max_deliberation_steps
            ),
        )
        feat = self.patch_embed(x)
        B, _, h_p, w_p = feat.shape
        cos, sin, geom = self._get_spatial_geometry(h_p, w_p, x.device)

        z = feat.flatten(2).transpose(1, 2).contiguous()
        if self.dir_scan is not None:
            z = self.dir_scan(z, height=h_p, width=w_p)
        z_anchor = z

        exit_idx = self.cfg.resolved_exit_layer
        for i in range(exit_idx):
            z = self.blocks[i](
                z, rope_cos=cos, rope_sin=sin, rel_geom=geom, meta_context=meta_context
            )

        mid_logits = self.mid_head(self.mid_norm(z).mean(dim=1))
        mid_ent = _normalized_entropy(mid_logits)
        early_mask = mid_ent < float(exit_entropy_threshold)
        early_frac = float(early_mask.float().mean().item())

        final_logits = mid_logits.clone()
        surv_idx = torch.nonzero(~early_mask, as_tuple=False).squeeze(-1)
        delib_frac = 0.0
        steps_used = 0 if surv_idx.numel() == 0 else 1

        if surv_idx.numel() > 0:
            z_s = z.index_select(0, surv_idx)
            za_s = z_anchor.index_select(0, surv_idx)
            mc_s = meta_context.index_select(0, surv_idx) if meta_context is not None else None
            for i in range(exit_idx, len(self.blocks)):
                z_s = self.blocks[i](
                    z_s, rope_cos=cos, rope_sin=sin, rel_geom=geom, meta_context=mc_s
                )
            deep_logits = self.head(self.final_norm(z_s).mean(dim=1))
            deep_ent = _normalized_entropy(deep_logits)

            delib_local = deep_ent > float(delib_entropy_threshold)
            delib_frac = float(delib_local.float().sum().item()) / float(max(1, B))

            if T_max > 1 and bool(delib_local.any().item()):
                d_idx = torch.nonzero(delib_local, as_tuple=False).squeeze(-1)
                z_d = z_s.index_select(0, d_idx)
                za_d = za_s.index_select(0, d_idx)
                mc_d = mc_s.index_select(0, d_idx) if mc_s is not None else None
                for s in range(1, T_max):
                    h_d = self.blocks[-1](
                        z_d + self.delib_inj(za_d),
                        rope_cos=cos,
                        rope_sin=sin,
                        rel_geom=geom,
                        meta_context=mc_d,
                    )
                    a_idx = min(s - 1, self.delib_alpha.numel() - 1)
                    alpha_s = torch.tanh(self.delib_alpha[a_idx]).to(z_d.dtype)
                    z_d = z_d + alpha_s * (h_d - z_d)
                deep_logits.index_copy_(0, d_idx, self.head(self.final_norm(z_d).mean(dim=1)))
                steps_used = T_max

            final_logits.index_copy_(0, surv_idx, deep_logits)

        return OmniHopfViTOutput(
            logits=final_logits,
            mid_logits=mid_logits,
            mid_entropy=mid_ent,
            final_entropy=_normalized_entropy(final_logits),
            deliberation_steps_used=steps_used,
            early_exit_frac=early_frac,
            delib_frac=delib_frac,
        )

    def exact_mac_breakdown(
        self,
        image_size: Optional[int] = None,
        deliberation_steps: int = 1,
    ) -> dict[str, int]:
        img = int(image_size if image_size is not None else self.cfg.image_size)
        g = img // self.cfg.patch_size
        N = g * g
        patch_macs = (
            self.cfg.in_channels * self.cfg.embed_dim * (self.cfg.patch_size ** 2) * N
        )
        scan_macs = self.dir_scan.exact_macs(g, g) if self.dir_scan is not None else 0
        blocks_macs = sum(b.exact_macs(N) for b in self.blocks)
        extra_delib = max(0, int(deliberation_steps) - 1)
        delib_macs = extra_delib * (
            self.delib_inj.macs_for_tokens(N) + self.blocks[-1].exact_macs(N)
        )
        mid_head_macs = self.cfg.embed_dim * self.cfg.num_classes
        head_macs = self.cfg.embed_dim * self.cfg.num_classes
        total = patch_macs + scan_macs + blocks_macs + delib_macs + mid_head_macs + head_macs
        return {
            "patch_macs": int(patch_macs),
            "scan_macs": int(scan_macs),
            "blocks_macs": int(blocks_macs),
            "deliberation_macs": int(delib_macs),
            "mid_head_macs": int(mid_head_macs),
            "head_macs": int(head_macs),
            "total_macs": int(total),
        }

    def exact_total_macs(
        self, image_size: Optional[int] = None, deliberation_steps: int = 1
    ) -> int:
        return self.exact_mac_breakdown(image_size, deliberation_steps=deliberation_steps)[
            "total_macs"
        ]


@dataclass
class StandardViTConfig:
    """Configuration for strong modern 2D-RoPE ViT baseline (QK-RMSNorm + SwiGLU)."""

    image_size: int = 32
    patch_size: int = 4
    in_channels: int = 3
    num_classes: int = 10
    embed_dim: int = 128
    num_layers: int = 6
    num_heads: int = 4
    mlp_hidden: int = 384
    use_qk_rmsnorm: bool = True
    rope_theta: float = 100.0

    def __post_init__(self) -> None:
        if self.image_size % self.patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size.")
        if self.embed_dim % self.num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")
        if (self.embed_dim // self.num_heads) % 4 != 0:
            raise ValueError("head_dim must be divisible by 4 for 2D axial RoPE.")

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.num_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Standard2DRoPEAttention(nn.Module):
    """Canonical 2D-RoPE ViT Softmax attention with QK-RMSNorm and Flash/SDPA."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        use_qk_rmsnorm: bool = True,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.D = int(embed_dim)
        self.H = int(num_heads)
        self.d_head = self.D // self.H
        self.use_qk_rmsnorm = bool(use_qk_rmsnorm)

        self.qkv_proj = nn.Linear(self.D, 3 * self.D, bias=False)
        self.o_proj = nn.Linear(self.D, self.D, bias=False)
        std = 1.0 / math.sqrt(float(self.D))
        nn.init.normal_(self.qkv_proj.weight, mean=0.0, std=std)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=std * residual_scale)

        self.q_norm = RealQKRMSNorm(self.H, self.d_head) if self.use_qk_rmsnorm else None
        self.k_norm = RealQKRMSNorm(self.H, self.d_head) if self.use_qk_rmsnorm else None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, N, self.H, self.d_head).transpose(1, 2)
        k = k.view(B, N, self.H, self.d_head).transpose(1, 2)
        v = v.view(B, N, self.H, self.d_head).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_split_half_rope(q, cos, sin)
        k = apply_split_half_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.o_proj(out)

    def exact_macs(self, num_tokens: int) -> int:
        N, D = int(num_tokens), self.D
        proj = 4 * N * D * D
        qk_norm = (4 * N * D) if self.use_qk_rmsnorm else 0
        rope = 4 * N * D
        attn = 2 * N * N * D
        return int(proj + qk_norm + rope + attn)


class StandardViTBaseline(nn.Module):
    """Strong modern 2D-RoPE ViT baseline (QK-RMSNorm + SwiGLU) with exact MAC accounting."""

    def __init__(self, cfg: Optional[StandardViTConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or StandardViTConfig()
        c = self.cfg

        self.patch_embed = nn.Conv2d(
            c.in_channels, c.embed_dim, kernel_size=c.patch_size, stride=c.patch_size
        )
        res_scale = 1.0 / math.sqrt(2.0 * float(c.num_layers))
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm1": RealRMSNorm(c.embed_dim),
                        "attn": Standard2DRoPEAttention(
                            c.embed_dim,
                            c.num_heads,
                            use_qk_rmsnorm=c.use_qk_rmsnorm,
                            residual_scale=res_scale,
                        ),
                        "norm2": RealRMSNorm(c.embed_dim),
                        "ffn": RealSwiGLU(c.embed_dim, c.mlp_hidden, residual_scale=res_scale),
                    }
                )
                for _ in range(c.num_layers)
            ]
        )
        self.final_norm = RealRMSNorm(c.embed_dim)
        self.head = nn.Linear(c.embed_dim, c.num_classes)

        cos, sin = build_2d_directional_rope_cache(
            c.head_dim // 2, c.grid_size, c.grid_size, rope_theta=c.rope_theta
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.patch_embed(x)
        _, _, h_p, w_p = feat.shape
        if h_p == self.cfg.grid_size and w_p == self.cfg.grid_size:
            cos, sin = self.rope_cos, self.rope_sin
        else:
            cos, sin = build_2d_directional_rope_cache(
                self.cfg.head_dim // 2, h_p, w_p, rope_theta=self.cfg.rope_theta, device=x.device
            )
        h = feat.flatten(2).transpose(1, 2).contiguous()
        for blk in self.blocks:
            h = h + blk["attn"](blk["norm1"](h), cos, sin)
            h = h + blk["ffn"](blk["norm2"](h))
        return self.head(self.final_norm(h).mean(dim=1))

    def exact_mac_breakdown(self, image_size: Optional[int] = None) -> dict[str, int]:
        img = int(image_size if image_size is not None else self.cfg.image_size)
        g = img // self.cfg.patch_size
        N = g * g
        patch_macs = self.cfg.in_channels * self.cfg.embed_dim * (self.cfg.patch_size ** 2) * N
        blocks_macs = 0
        for blk in self.blocks:
            blocks_macs += 4 * N * self.cfg.embed_dim
            blocks_macs += blk["attn"].exact_macs(N)
            blocks_macs += blk["ffn"].exact_macs(N)
        head_macs = self.cfg.embed_dim * self.cfg.num_classes
        return {
            "patch_macs": int(patch_macs),
            "blocks_macs": int(blocks_macs),
            "head_macs": int(head_macs),
            "total_macs": int(patch_macs + blocks_macs + head_macs),
        }

    def exact_total_macs(self, image_size: Optional[int] = None) -> int:
        return self.exact_mac_breakdown(image_size)["total_macs"]


def match_vit_to_omnihopf_budget(omni_cfg: OmniHopfViTConfig) -> StandardViTConfig:
    """Build an honest iso-MAC `StandardViTConfig` with `vit.total_macs >= omni.total_macs`."""
    omni = OmniHopfViT(omni_cfg)
    target = omni.exact_total_macs()
    best_mlp = max(16, int(round(omni_cfg.hidden_complex * 2)))
    while True:
        cand_cfg = StandardViTConfig(
            image_size=omni_cfg.image_size,
            patch_size=omni_cfg.patch_size,
            in_channels=omni_cfg.in_channels,
            num_classes=omni_cfg.num_classes,
            embed_dim=omni_cfg.embed_dim,
            num_layers=omni_cfg.num_layers,
            num_heads=omni_cfg.num_heads,
            mlp_hidden=best_mlp,
            use_qk_rmsnorm=omni_cfg.use_qk_rmsnorm,
            rope_theta=omni_cfg.rope_theta,
        )
        if StandardViTBaseline(cand_cfg).exact_total_macs() >= target:
            return cand_cfg
        best_mlp += 8


__all__ = [
    "build_1d_rope_cache",
    "build_2d_directional_rope_cache",
    "apply_complex_rope",
    "apply_split_half_rope",
    "CausalComplexKoggeStoneScan1D",
    "DirectionalComplexScan2D",
    "UnifiedHermitianCTCAttention",
    "OmniHopfBlock",
    "OmniHopfLMConfig",
    "OmniHopfLMOutput",
    "OmniHopfLM",
    "StandardGPTConfig",
    "StandardGPTBaseline",
    "match_gpt_to_omnihopf_budget",
    "OmniHopfViTConfig",
    "OmniHopfViTOutput",
    "OmniHopfViT",
    "StandardViTConfig",
    "StandardViTBaseline",
    "match_vit_to_omnihopf_budget",
]
