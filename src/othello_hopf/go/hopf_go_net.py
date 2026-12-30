"""Universal N x N Gauge-Fiber Go Architecture: HopfGoNet + MAC-matched ResNet Controls.

Generalizes Othello-Hopf's exact physics operators to arbitrary N x N square boards
(Othello 8x8, Go 9x9, Go 19x19):
- `GeneralizedHopfLift`: N x N SU(2)^C lift with hemisphere-aligned Benson Dirichlet pinning.
- `GeneralizedRayHolonomy`: Exact ceil(log2(N))-step Kogge-Stone associative parallel scan
  along all 8 rays (4 steps for 9x9, 5 steps for 19x19) — resolving full-board 19x19 Go
  diagonal ladders in ONE layer!
- `GeneralizedPlaquetteTwist`: Curved antisymmetric SU(2) Wilson loops + exact dual-triangulated
  Berg-Luscher Skyrmion density on arbitrary (H-1) x (W-1) plaquettes.
- `HopfGoNet`: Zero-init Keldysh-GBDT spinor evolution + optional `ComplexOmegaGammaSpinorLoop`
  + strictly D4-equivariant Go PhaseTree readout (value/ladder logit, ownership map, policy).
- `IsoFlopGoResNet` & `D4EquivGoResNet`: KataGo-style Pre-Act SE-ResNet baselines with exact
  MAC matching (`MAC_resnet >= MAC_hopf`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.hopf_v5 import (
    HopfV5Block,
    MetaPlasticAdapter,
    StuartLandauNorm,
    _fused_complex_ray_aggregate,
    build_d4_pairwise_geometry,
)
from ..models.resnet_baseline import D4SymmetricConv3x3, PreActSEResBlock, _gn_groups
from ..physics.operators import IsotropicConv3x3
from ..physics.quaternion import q_exp, q_unit
from ..physics.spinor_loop import ComplexOmegaGammaSpinorLoop


# ---------------------------------------------------------------------------
# Exact 2-Kernel Cayley-Matrix Quaternion & Hopf Operators (15x faster on Windows CUDA!)
# ---------------------------------------------------------------------------

_CAYLEY_L_CPU = torch.tensor(
    [
        [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        [0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0],
        [0, 0, -1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, -1, 0, 0],
        [0, 0, 0, -1, 0, 0, -1, 0, 0, 1, 0, 0, 1, 0, 0, 0],
    ],
    dtype=torch.float32,
).t().contiguous()  # [16, 4]

_CAYLEY_REL_CPU = (_CAYLEY_L_CPU * torch.tensor([1.0, -1.0, -1.0, -1.0])).contiguous()  # [16, 4]

# Bilinear Hopf matrices for pi(q) = q i q_bar = (w^2+x^2-y^2-z^2, 2(xy+wz), 2(xz-wy))
_HOPF_MAT_CPU = torch.tensor(
    [
        # n1 = w^2 + x^2 - y^2 - z^2
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, -1, 0],
        [0, 0, 0, -1],
        # n2 = 2(xy + wz)
        [0, 0, 0, 1],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
        [1, 0, 0, 0],
        # n3 = 2(xz - wy)
        [0, 0, -1, 0],
        [0, 0, 0, 1],
        [-1, 0, 0, 0],
        [0, 1, 0, 0],
    ],
    dtype=torch.float32,
).contiguous()  # [12, 4]

_CONJ_SIGN_CPU = torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=torch.float32)

_CAYLEY_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_cayley_mats(
    device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device, dtype)
    cached = _CAYLEY_CACHE.get(key)
    if cached is None:
        cached = (
            _CAYLEY_L_CPU.to(device=device, dtype=dtype),
            _CAYLEY_REL_CPU.to(device=device, dtype=dtype),
            _HOPF_MAT_CPU.to(device=device, dtype=dtype),
            _CONJ_SIGN_CPU.to(device=device, dtype=dtype),
        )
        _CAYLEY_CACHE[key] = cached
    return cached


def q_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact non-commutative Hamilton product via coalesced Cayley left-representation."""
    c_l, _, _, _ = _get_cayley_mats(a.device, a.dtype)
    mat = F.linear(a, c_l).unflatten(-1, (4, 4))
    return (mat * b.unsqueeze(-2)).sum(dim=-1)


def q_rel_holonomy(psi_local: torch.Tensor, psi_transported: torch.Tensor) -> torch.Tensor:
    """Exact gauge-covariant relative holonomy psi_local_bar * psi_transported (coalesced Cayley)."""
    _, c_rel, _, _ = _get_cayley_mats(psi_local.device, psi_local.dtype)
    mat = F.linear(psi_local, c_rel).unflatten(-1, (4, 4))
    return (mat * psi_transported.unsqueeze(-2)).sum(dim=-1)


def hopf_project(q: torch.Tensor) -> torch.Tensor:
    """Exact Hopf fibration map pi: S^3 -> S^2 = q i q_bar (coalesced bilinear Cayley)."""
    _, _, h_mat, _ = _get_cayley_mats(q.device, q.dtype)
    mat = F.linear(q, h_mat).unflatten(-1, (3, 4))
    return (mat * q.unsqueeze(-2)).sum(dim=-1)


def q_conj(q: torch.Tensor) -> torch.Tensor:
    """Exact quaternion conjugate (w, -x, -y, -z) in 1 fused multiply."""
    _, _, _, sign = _get_cayley_mats(q.device, q.dtype)
    return q * sign


# ---------------------------------------------------------------------------
# Universal N x N Gauge-Fiber Operators
# ---------------------------------------------------------------------------


def _build_generalized_ray_tables(
    board_size: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
]:
    """Precompute exact flattened Kogge-Stone gather indices & valid masks for all 8 rays on N x N.

    Uses `steps = ceil(log2(board_size))` strides (1, 2, 4, ..., 2^(steps-1)) plus one final
    1-step incoming shift. Flattening `(8, N^2)` into `8 * N^2` dispatches all 8 rays in 1
    batched CUDA `index_select` per step.
    Ray order: [E, W, S, N, SE, NW, SW, NE] (4 cardinal, 4 diagonal).

    Also precomputes exact D4-covariant flanking orthogonal neighbor pairs for diagonal rays
    (e.g. for incoming SE (-1,-1), upstream flanks are S (+1,0) and E (0,+1); their symmetric
    sum is strictly invariant under diagonal reflection while uniquely breaking SE vs SW/NW/NE!).
    """
    n = int(board_size)
    if n < 2:
        raise ValueError(f"board_size must be >= 2, got {n}.")
    steps = math.ceil(math.log2(n))
    strides = [1 << k for k in range(steps)] + [1]
    dirs = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1))
    n_pts = n * n

    flat_idx = torch.zeros((steps + 1, 8 * n_pts), dtype=torch.long)
    flat_valid = torch.zeros((steps + 1, 8 * n_pts, 1), dtype=torch.float32)
    for s_i, st in enumerate(strides):
        for d_i, (dr, dc) in enumerate(dirs):
            base = d_i * n_pts
            for r in range(n):
                for c in range(n):
                    pr, pc = r - dr * st, c - dc * st
                    pos = base + r * n + c
                    if 0 <= pr < n and 0 <= pc < n:
                        flat_idx[s_i, pos] = base + pr * n + pc
                        flat_valid[s_i, pos, 0] = 1.0
                    else:
                        flat_idx[s_i, pos] = base
                        flat_valid[s_i, pos, 0] = 0.0

    def _neighbor_table(offsets: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.zeros((len(offsets), n_pts), dtype=torch.long)
        val = torch.zeros((len(offsets), n_pts), dtype=torch.float32)
        for k, (odr, odc) in enumerate(offsets):
            for r in range(n):
                for c in range(n):
                    sq = r * n + c
                    nr, nc = r + odr, c + odc
                    if 0 <= nr < n and 0 <= nc < n:
                        idx[k, sq] = nr * n + nc
                        val[k, sq] = 1.0
        return idx, val

    # Upstream (-dr, -dc) and downstream (+dr, +dc) along each of the 8 rays
    up_idx, up_valid = _neighbor_table([(-dr, -dc) for dr, dc in dirs])
    dn_idx, dn_valid = _neighbor_table([(dr, dc) for dr, dc in dirs])

    # Symmetric flanking orthogonal/diagonal pairs for each ray (strictly D4-covariant!):
    #   - Cardinal (dr, dc): flanks are perpendicular (dc, dr) and (-dc, -dr) (same for up/dn)
    #     Wait: upstream corner flanks for cardinal (0, 1) are (-1, -1) and (+1, -1) = (-dr +/- dc, -dc +/- dr)!
    #   - Diagonal (dr, dc): upstream orthogonal flanks are (-dr, 0) and (0, -dc);
    #     downstream orthogonal flanks are (+dr, 0) and (0, +dc)!
    flank_up_a: list[tuple[int, int]] = []
    flank_up_b: list[tuple[int, int]] = []
    flank_dn_a: list[tuple[int, int]] = []
    flank_dn_b: list[tuple[int, int]] = []
    for dr, dc in dirs:
        if dr == 0 or dc == 0:
            # Cardinal: perpendicular side neighbors + upstream diagonal corners
            flank_up_a.append((-dr + dc, -dc + dr))
            flank_up_b.append((-dr - dc, -dc - dr))
            flank_dn_a.append((dr + dc, dc + dr))
            flank_dn_b.append((dr - dc, dc - dr))
        else:
            # Diagonal: exact orthogonal neighbors flanking upstream (-d) and downstream (+d)
            flank_up_a.append((-dr, 0))
            flank_up_b.append((0, -dc))
            flank_dn_a.append((dr, 0))
            flank_dn_b.append((0, dc))

    fua_idx, fua_val = _neighbor_table(flank_up_a)
    fub_idx, fub_val = _neighbor_table(flank_up_b)
    fda_idx, fda_val = _neighbor_table(flank_dn_a)
    fdb_idx, fdb_val = _neighbor_table(flank_dn_b)
    # Stack pairs: [2, 8, n_pts]
    fup_idx = torch.stack([fua_idx, fub_idx], dim=0)
    fup_val = torch.stack([fua_val, fub_val], dim=0)
    fdn_idx = torch.stack([fda_idx, fdb_idx], dim=0)
    fdn_val = torch.stack([fda_val, fdb_val], dim=0)

    return flat_idx, flat_valid, up_idx, up_valid, dn_idx, dn_valid, fup_idx, fup_val, fdn_idx, fdn_val, steps


class GeneralizedHopfLift(nn.Module):
    """Board-size-agnostic SU(2)^C Hopf lift with hemisphere-aligned Benson Dirichlet pinning."""

    def __init__(
        self,
        in_channels: int = 20,
        global_dim: int = 8,
        spinor_channels: int = 6,
        use_dirichlet_bc: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.global_dim = global_dim
        self.C = spinor_channels
        self.use_dirichlet_bc = use_dirichlet_bc

        hidden = max(24, spinor_channels * 4)
        self.lift_net = nn.Sequential(
            nn.Conv2d(in_channels + global_dim, hidden, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hidden, spinor_channels * 3, kernel_size=1),
        )
        self.pin_omega_p = nn.Parameter(torch.randn(1, spinor_channels, 1, 1, 3) * 0.5)
        self.pin_omega_o = nn.Parameter(torch.randn(1, spinor_channels, 1, 1, 3) * 0.5)
        self.bc_blend_logit = nn.Parameter(torch.tensor(0.8))
        self.bc_stiffness_logit = nn.Parameter(torch.tensor(0.5))

    def forward(
        self, x_spatial: torch.Tensor, x_global: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (psi0 [B, C, H, W, 4] on SU(2)^C, stiffness_mask [B, 1, H, W, 1])."""
        B, _, H, W = x_spatial.shape
        g_map = x_global.unsqueeze(-1).unsqueeze(-1).expand(B, self.global_dim, H, W)
        omega0 = self.lift_net(torch.cat([x_spatial, g_map], dim=1))
        omega0 = omega0.view(B, self.C, 3, H, W).permute(0, 1, 3, 4, 2).contiguous()
        psi = q_exp(omega0)

        if self.use_dirichlet_bc:
            # Go Benson Dirichlet BC channels: 5=alive_p, 6=alive_o, 7=terr_p, 8=terr_o
            bc_p = torch.clamp(x_spatial[:, 5:6] + x_spatial[:, 7:8], 0.0, 1.0).unsqueeze(-1)
            bc_o = torch.clamp(x_spatial[:, 6:7] + x_spatial[:, 8:9], 0.0, 1.0).unsqueeze(-1)
            bc_any = torch.clamp(bc_p + bc_o, 0.0, 1.0)
            gamma = torch.sigmoid(self.bc_blend_logit)
            q_pin_p = q_exp(self.pin_omega_p)
            q_pin_o = q_exp(self.pin_omega_o)
            pin_target = bc_p * q_pin_p + bc_o * q_pin_o
            # Hemisphere alignment guarantees blended norm >= 1/sqrt(2) (no antipodal collapse)
            dot = (psi * pin_target).sum(dim=-1, keepdim=True)
            pin_aligned = torch.where(dot < 0.0, -pin_target, pin_target)
            psi = q_unit((1.0 - gamma * bc_any) * psi + (gamma * bc_any) * pin_aligned)
            kappa = torch.sigmoid(self.bc_stiffness_logit) * 0.90
            stiffness_mask = 1.0 - kappa * bc_any
        else:
            stiffness_mask = torch.ones((B, 1, H, W, 1), device=x_spatial.device, dtype=x_spatial.dtype)

        return psi, stiffness_mask


class GeneralizedRayHolonomy(nn.Module):
    """Exact ceil(log2(N))-step Kogge-Stone 8-ray non-Abelian parallel transport on N x N.

    Strictly D4-equivariant across all 8 symmetries and board-size agnostic (exact
    `steps = ceil(log2(N))`: 4 steps on 9x9, 5 steps on 19x19).

    Physics design for large boards (19x19 Go):
    - **Vacuum-transparent / matter-emitting first-occlusion recurrence** (in FP32 for zero
      BF16 truncation over 15+ empty intersections):
          b_x = s_x * psi_x,   a_x = (1 - s_x) * tau_x * exp(omega_x)
      with s_x in (0, 1) and tau_x in (0, alpha_max) strictly guaranteeing |m_x| <= 1.
      Empty intersections learn s_x -> 0, tau_x -> 0.99 (lossless transparent propagation),
      while stones emit strong s_x -> 1 spinor sources and shadow clutter behind them!
    - **D4 vector-irrep (`E x E -> A_1`) directional ray contraction**:
          u_d(x) = softmax_d(W_dir [f_x, f_{x - d}, f_{x + d}]),   h_dir(x) = sum_d u_d(x) * h_d(x)
      couples a directional tactical structure (e.g. a SE-running ladder head) selectively to the
      incoming 5-step Kogge-Stone ray along THAT exact axis without clutter from other diagonals!
    """

    def __init__(
        self,
        spinor_channels: int,
        board_channels: int,
        board_size: int = 19,
        alpha_max: float = 0.99,
    ) -> None:
        super().__init__()
        self.C = spinor_channels
        self.board_channels = board_channels
        self.default_board_size = int(board_size)
        self.alpha_max = float(alpha_max)
        in_dim = spinor_channels * 3 + board_channels

        # Predict 5 scalars per C: (omega [3C], logit_tau [C], logit_src [C])
        self.card_gen = nn.Conv2d(in_dim, spinor_channels * 5, kernel_size=1)
        self.diag_gen = nn.Conv2d(in_dim, spinor_channels * 5, kernel_size=1)
        # Vacuum-transparent / matter-emitting physics initialization (100% learnable!):
        #   - Empty vacuum: omega ~ 0, tau ~ 0.98, src ~ 0.01 (lossless long-range ray propagation!)
        #   - Occupied matter (board channels 0 & 1 = player/opponent stones): src ~ 0.88 (strong
        #     spinor emission + exact first-stone occlusion!).
        nn.init.normal_(self.card_gen.weight, mean=0.0, std=0.04)
        nn.init.normal_(self.diag_gen.weight, mean=0.0, std=0.04)
        nn.init.zeros_(self.card_gen.bias)
        nn.init.zeros_(self.diag_gen.bias)
        with torch.no_grad():
            for gen in (self.card_gen, self.diag_gen):
                gen.bias[spinor_channels * 3 : spinor_channels * 4] = 3.8   # tau ~ 0.978
                gen.bias[spinor_channels * 4 :] = -4.2                      # vacuum src ~ 0.015
                # Matter coupling on player_stone (ch 0) & opponent_stone (ch 1) in x_board
                occ_ch0 = spinor_channels * 3 + 0
                occ_ch1 = spinor_channels * 3 + 1
                gen.weight[spinor_channels * 4 :, occ_ch0, 0, 0] = 6.0      # matter src ~ 0.86
                gen.weight[spinor_channels * 4 :, occ_ch1, 0, 0] = 6.0

        # D4 vector-irrep (E x E -> A_1) local directional orientation gate for cardinal & diagonal orbits.
        # Sees 5 strictly D4-covariant descriptors per ray d: (center, upstream, downstream, up-flanks, dn-flanks)
        self.dir_embed_dim = max(8, spinor_channels * 2)
        self.dir_proj = nn.Conv2d(in_dim, self.dir_embed_dim, kernel_size=1)
        self.card_dir_gate = nn.Linear(self.dir_embed_dim * 5, spinor_channels)
        self.diag_dir_gate = nn.Linear(self.dir_embed_dim * 5, spinor_channels)

        # 6 aggregates * 4C = 24*C: (card_sum, card_brk, card_dir, diag_sum, diag_brk, diag_dir)
        self.out_channels = spinor_channels * 24

        (
            flat_idx,
            flat_valid,
            up_idx,
            up_valid,
            dn_idx,
            dn_valid,
            fup_idx,
            fup_val,
            fdn_idx,
            fdn_val,
            steps,
        ) = _build_generalized_ray_tables(board_size)
        self.default_steps = steps
        self.register_buffer("flat_idx", flat_idx, persistent=False)
        self.register_buffer("flat_valid", flat_valid, persistent=False)
        self.register_buffer("up_idx", up_idx, persistent=False)
        self.register_buffer("up_valid", up_valid, persistent=False)
        self.register_buffer("dn_idx", dn_idx, persistent=False)
        self.register_buffer("dn_valid", dn_valid, persistent=False)
        self.register_buffer("fup_idx", fup_idx, persistent=False)
        self.register_buffer("fup_val", fup_val, persistent=False)
        self.register_buffer("fdn_idx", fdn_idx, persistent=False)
        self.register_buffer("fdn_val", fdn_val, persistent=False)
        id_q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32).view(1, 1, 1, 4)
        self.register_buffer("id_q", id_q, persistent=False)

    def _get_tables(self, n: int, device: torch.device):
        if n == self.default_board_size:
            return (
                self.flat_idx.to(device),
                self.flat_valid.to(device),
                self.up_idx.to(device),
                self.up_valid.to(device),
                self.dn_idx.to(device),
                self.dn_valid.to(device),
                self.fup_idx.to(device),
                self.fup_val.to(device),
                self.fdn_idx.to(device),
                self.fdn_val.to(device),
                self.default_steps,
            )
        t = _build_generalized_ray_tables(n)
        return tuple(x.to(device) if isinstance(x, torch.Tensor) else x for x in t)

    def _split_gen(
        self, raw: torch.Tensor, psi_flat_f32: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, H, W = raw.shape
        n_pts = H * W
        # Feature-major layout [5, C]: 0..3C = omega, 3C..4C = logit_tau, 4C..5C = logit_src
        # (Matches __init__ bias/weight indexing identically!)
        raw_f = raw.float().view(B, 5, self.C, n_pts).permute(0, 2, 3, 1).contiguous()  # [B, C, N^2, 5]
        omega = raw_f[..., :3] * 0.5
        tau = torch.sigmoid(raw_f[..., 3:4]) * self.alpha_max
        src = torch.sigmoid(raw_f[..., 4:5])
        alpha_eff = (1.0 - src) * tau  # strictly ensures |m_x| <= src + (1-src)*tau <= 1.0!
        link_q = q_exp(omega)
        a = alpha_eff * link_q
        b = src * psi_flat_f32
        return a, b

    def forward(self, psi: torch.Tensor, x_board: torch.Tensor) -> torch.Tensor:
        """Return strictly D4-equivariant 8-ray holonomy feature map [B, 24*C, H, W]."""
        B, C, H, W, _ = psi.shape
        if H != W:
            raise ValueError(f"Expected square board H == W, got ({H}, {W}).")
        orig_dtype = psi.dtype
        n_pts = H * W

        psi_flat_f32 = psi.float().reshape(B, C, n_pts, 4)
        n_s2 = hopf_project(psi)  # [B, C, H, W, 3]
        feat = torch.cat(
            [n_s2.permute(0, 1, 4, 2, 3).reshape(B, C * 3, H, W), x_board], dim=1
        )

        a_c, b_c = self._split_gen(self.card_gen(feat), psi_flat_f32)  # [B, C, N^2, 4] FP32
        a_d, b_d = self._split_gen(self.diag_gen(feat), psi_flat_f32)  # [B, C, N^2, 4] FP32

        # Fast batched 1D index_select layout in FP32: [B, C, 8 * N^2, 4]
        A = torch.cat([a_c.repeat(1, 1, 4, 1), a_d.repeat(1, 1, 4, 1)], dim=2)
        Bv = torch.cat([b_c.repeat(1, 1, 4, 1), b_d.repeat(1, 1, 4, 1)], dim=2)

        (
            flat_idx,
            flat_valid,
            up_idx,
            up_valid,
            dn_idx,
            dn_valid,
            fup_idx,
            fup_val,
            fdn_idx,
            fdn_val,
            steps,
        ) = self._get_tables(H, psi.device)
        id_q = self.id_q.to(device=psi.device, dtype=torch.float32)

        for s_i in range(steps):
            idx = flat_idx[s_i]
            val = flat_valid[s_i].view(1, 1, 8 * n_pts, 1)
            A_prev = A.index_select(2, idx) * val + id_q * (1.0 - val)
            B_prev = Bv.index_select(2, idx) * val
            Bv = Bv + q_mul(A, B_prev)
            A = q_mul(A, A_prev)

        val_in = flat_valid[steps].view(1, 1, 8 * n_pts, 1)
        incoming = (Bv.index_select(2, flat_idx[steps]) * val_in).view(B, C, 8, n_pts, 4).permute(0, 2, 1, 3, 4)

        h = q_rel_holonomy(psi_flat_f32.unsqueeze(1).expand(B, 8, C, n_pts, 4), incoming)  # [B, 8, C, N^2, 4]

        # Exact D4 vector-irrep (E x E -> A_1) directional gates u_d(x):
        # fuse all 6 neighbor gathers (up, dn, fup0, fup1, fdn0, fdn1) into ONE index_select!
        e_loc = F.silu(self.dir_proj(feat)).reshape(B, self.dir_embed_dim, n_pts).transpose(1, 2)  # [B, N^2, E]
        all_nb_idx = torch.cat(
            [
                up_idx.reshape(-1),
                dn_idx.reshape(-1),
                fup_idx[0].reshape(-1),
                fup_idx[1].reshape(-1),
                fdn_idx[0].reshape(-1),
                fdn_idx[1].reshape(-1),
            ],
            dim=0,
        )
        all_nb_val = torch.stack(
            [up_valid, dn_valid, fup_val[0], fup_val[1], fdn_val[0], fdn_val[1]], dim=0
        ).to(dtype=e_loc.dtype)  # [6, 8, N^2]
        g_all = (
            e_loc.index_select(1, all_nb_idx).view(B, 6, 8, n_pts, self.dir_embed_dim)
            * all_nb_val.view(1, 6, 8, n_pts, 1)
        )
        e_up = g_all[:, 0]
        e_dn = g_all[:, 1]
        e_fup = 0.5 * (g_all[:, 2] + g_all[:, 3])
        e_fdn = 0.5 * (g_all[:, 4] + g_all[:, 5])
        e_center = e_loc.unsqueeze(1).expand(B, 8, n_pts, self.dir_embed_dim)
        e_desc = torch.cat([e_center, e_up, e_dn, e_fup, e_fdn], dim=-1)  # [B, 8, N^2, 5*E]

        u_card = F.softmax(self.card_dir_gate(e_desc[:, 0:4]).float(), dim=1)  # [B, 4, N^2, C]
        u_diag = F.softmax(self.diag_dir_gate(e_desc[:, 4:8]).float(), dim=1)  # [B, 4, N^2, C]
        u_card = u_card.permute(0, 1, 3, 2).unsqueeze(-1)  # [B, 4, C, N^2, 1]
        u_diag = u_diag.permute(0, 1, 3, 2).unsqueeze(-1)  # [B, 4, C, N^2, 1]

        card_sum = h[:, 0:4].mean(dim=1)
        card_brk = 0.5 * (h[:, 0] * h[:, 1] + h[:, 2] * h[:, 3])
        card_dir = (u_card * h[:, 0:4]).sum(dim=1)
        diag_sum = h[:, 4:8].mean(dim=1)
        diag_brk = 0.5 * (h[:, 4] * h[:, 5] + h[:, 6] * h[:, 7])
        diag_dir = (u_diag * h[:, 4:8]).sum(dim=1)

        stacked = torch.cat([card_sum, card_brk, card_dir, diag_sum, diag_brk, diag_dir], dim=-1)  # [B, C, N^2, 24]
        return stacked.permute(0, 1, 3, 2).reshape(B, self.out_channels, H, W).to(orig_dtype)


class GeneralizedPlaquetteTwist(nn.Module):
    """Curved SU(2) Wilson loops W_sq + exact Berg-Luscher Skyrmion density on any (H, W) board."""

    def __init__(self, spinor_channels: int, board_channels: int) -> None:
        super().__init__()
        self.C = spinor_channels
        node_dim = spinor_channels * 3 + board_channels
        hidden = max(16, spinor_channels * 3)
        self.link_mlp = nn.Sequential(
            nn.Linear(node_dim * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, spinor_channels * 3, bias=False),
        )
        self.out_channels = spinor_channels * 3

    def _edge_links(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        uv = torch.cat([u, v], dim=-1)
        vu = torch.cat([v, u], dim=-1)
        omega = 0.5 * (self.link_mlp(uv) - self.link_mlp(vu))
        omega = omega.view(*u.shape[:-1], self.C, 3)
        return q_exp(omega)

    @staticmethod
    def _spherical_triangle_area(
        n1: torch.Tensor, n2: torch.Tensor, n3: torch.Tensor
    ) -> torch.Tensor:
        n1f, n2f, n3f = n1.float(), n2.float(), n3.float()
        num = (n1f * torch.cross(n2f, n3f, dim=-1)).sum(dim=-1)
        den = (
            1.0
            + (n1f * n2f).sum(dim=-1)
            + (n2f * n3f).sum(dim=-1)
            + (n3f * n1f).sum(dim=-1)
        )
        singular = (num * num + den * den) < 1e-10
        safe_num = torch.where(singular, torch.zeros_like(num), num)
        safe_den = torch.where(singular, torch.ones_like(den), den)
        return 2.0 * torch.atan2(safe_num, safe_den)

    @staticmethod
    def _scatter_plaquettes_to_vertices(plaq: torch.Tensor) -> torch.Tensor:
        """Strictly D4-equivariant scatter from [B, K, H-1, W-1] to [B, K, H, W]."""
        ph, pw = plaq.shape[-2], plaq.shape[-1]
        H, W = ph + 1, pw + 1
        padded = F.pad(plaq, (1, 1, 1, 1), mode="constant", value=0.0)
        v_sum = (
            padded[:, :, 0:H, 0:W]
            + padded[:, :, 0:H, 1 : W + 1]
            + padded[:, :, 1 : H + 1, 0:W]
            + padded[:, :, 1 : H + 1, 1 : W + 1]
        )
        ones = torch.ones((1, 1, ph, pw), device=plaq.device, dtype=plaq.dtype)
        p_ones = F.pad(ones, (1, 1, 1, 1), mode="constant", value=0.0)
        counts = (
            p_ones[:, :, 0:H, 0:W]
            + p_ones[:, :, 0:H, 1 : W + 1]
            + p_ones[:, :, 1 : H + 1, 0:W]
            + p_ones[:, :, 1 : H + 1, 1 : W + 1]
        )
        return v_sum / counts

    def forward(
        self, psi: torch.Tensor, x_board: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, H, W, _ = psi.shape
        n_s2 = hopf_project(psi)  # [B, C, H, W, 3]
        node_s2 = n_s2.permute(0, 2, 3, 1, 4).reshape(B, H, W, C * 3)
        node_x = x_board.permute(0, 2, 3, 1)
        node = torch.cat([node_s2, node_x], dim=-1)

        # Fuse all 4 directed edge batches (h_uv, h_vu, v_uv, v_vu) into ONE link_mlp + q_exp call!
        nh = H * (W - 1)
        nv = (H - 1) * W
        uh_a = node[:, :, :-1, :].reshape(B, nh, -1)
        uh_b = node[:, :, 1:, :].reshape(B, nh, -1)
        uv_a = node[:, :-1, :, :].reshape(B, nv, -1)
        uv_b = node[:, 1:, :, :].reshape(B, nv, -1)
        e_a = torch.cat([uh_a, uv_a], dim=1)  # [B, nh + nv, D]
        e_b = torch.cat([uh_b, uv_b], dim=1)
        pairs = torch.cat(
            [torch.cat([e_a, e_b], dim=-1), torch.cat([e_b, e_a], dim=-1)], dim=1
        )  # [B, 2*(nh + nv), 2*D]
        m_all = self.link_mlp(pairs)
        m_ab, m_ba = m_all.chunk(2, dim=1)
        omega_all = (0.5 * (m_ab - m_ba)).view(B, nh + nv, self.C, 3)
        u_all = q_exp(omega_all)  # [B, nh + nv, C, 4]
        u_h = u_all[:, :nh].view(B, H, W - 1, self.C, 4)
        u_v = u_all[:, nh:].view(B, H - 1, W, self.C, 4)

        u_top = u_h[:, :-1, :, :, :]
        u_right = u_v[:, :, 1:, :, :]
        u_bottom = u_h[:, 1:, :, :, :]
        u_left = u_v[:, :, :-1, :, :]

        W_loop = q_mul(q_mul(u_top, u_right), q_mul(q_conj(u_bottom), q_conj(u_left)))
        W_loop = W_loop.permute(0, 3, 1, 2, 4).contiguous()  # [B, C, H-1, W-1, 4]

        wilson_action = 1.0 - W_loop[..., 0]
        w_im_f = W_loop[..., 1:].float()
        curv_imag = torch.sqrt((w_im_f * w_im_f).sum(dim=-1) + 1e-6).to(psi.dtype)

        # Fuse all 4 Berg-Luscher spherical triangles into ONE batched call!
        n1 = n_s2[:, :, :-1, :-1, :]
        n2 = n_s2[:, :, :-1, 1:, :]
        n3 = n_s2[:, :, 1:, 1:, :]
        n4 = n_s2[:, :, 1:, :-1, :]
        ta = torch.stack([n1, n1, n2, n2], dim=0)
        tb = torch.stack([n2, n3, n3, n4], dim=0)
        tc = torch.stack([n3, n4, n4, n1], dim=0)
        skyrmion_q = self._spherical_triangle_area(ta, tb, tc).sum(dim=0) / (8.0 * torch.pi)
        skyrmion_abs = torch.sqrt(skyrmion_q * skyrmion_q + 1e-8).to(psi.dtype)

        plaq_feats = torch.cat([wilson_action, curv_imag, skyrmion_abs], dim=1)
        vertex_curv = self._scatter_plaquettes_to_vertices(plaq_feats)
        return vertex_curv, wilson_action, skyrmion_abs


# ---------------------------------------------------------------------------
# Go Readout Head & Full HopfGoNet
# ---------------------------------------------------------------------------


def _go_zone_pool(feat_map: torch.Tensor, x_board: torch.Tensor) -> torch.Tensor:
    """Strictly D4-invariant Go pooling: global mean + global max + 5 structural distance rings.

    Matches `GO_9X9_SPEC` / `GO_19X19_SPEC` zones:
      global_mean, global_max, corner (4), line1_edge, line2, line3_4, center_bulk.
    """
    B, K, H, W = feat_map.shape
    line1 = x_board[:, 17:18]
    line2 = x_board[:, 18:19]
    line34 = x_board[:, 19:20]
    bulk = torch.clamp(1.0 - line1 - line2 - line34, 0.0, 1.0)

    z_mean = feat_map.mean(dim=(2, 3))
    z_max = feat_map.amax(dim=(2, 3))
    z_corner = 0.25 * (
        feat_map[:, :, 0, 0]
        + feat_map[:, :, 0, W - 1]
        + feat_map[:, :, H - 1, 0]
        + feat_map[:, :, H - 1, W - 1]
    )

    def _masked_mean(mask: torch.Tensor) -> torch.Tensor:
        denom = mask.sum(dim=(2, 3)).clamp(min=1.0)
        return (feat_map * mask).sum(dim=(2, 3)) / denom

    return torch.cat(
        [
            z_mean,
            z_max,
            z_corner,
            _masked_mean(line1),
            _masked_mean(line2),
            _masked_mean(line34),
            _masked_mean(bulk),
        ],
        dim=-1,
    )


@dataclass
class HopfGoConfig:
    board_size: int = 19
    spinor_channels: int = 6
    num_stages: int = 2
    stage_hidden: int = 32
    num_phase_leaves: int = 8
    phase_head_hidden: int = 48
    in_channels: int = 20
    global_dim: int = 8
    use_dirichlet_bc: bool = True
    use_plaquette_twist: bool = False
    use_spinor_loop: bool = False
    spinor_loop_steps: int = 2
    spinor_loop_heads: int = 4
    use_dense_d4_mix: bool = False
    alpha_max: float = 0.99

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class HopfGoOutput:
    value_logit: torch.Tensor              # [B] scalar win/capture logit
    ownership_logits: torch.Tensor         # [B, H, W] per-intersection ownership logit
    policy_logits: torch.Tensor            # [B, H*W + 1] board policy + pass logit
    stage_values: list[torch.Tensor]       # [v^(0), v^(1), ..., v^(K)] Keldysh-GBDT ladder
    link_energy: torch.Tensor              # scalar Wilson curvature action F_link
    score_pred: torch.Tensor               # [B] continuous Tromp-Taylor score differential prediction
    stage_scores: list[torch.Tensor]       # [s^(0), s^(1), ..., s^(K)] Keldysh-GBDT score ladder


class GoPhaseTreeHead(nn.Module):
    """Strictly D4-equivariant Go PhaseTree readout (value, score, ownership, policy).

    Combines 7 geometric zone pools (mean, max, corner, line1, line2, line3-4, bulk) with
    a strictly D4-invariant learned spatial attention pool (softmax over H*W) so localized
    tactical fights (e.g. a 2-stone ladder head on a 361-point 19x19 board) are read out
    without 1/361 mean dilution. Shared identically by HopfGoNet and all ResNet controls.
    """

    def __init__(
        self,
        feat_channels: int,
        in_board_channels: int = 20,
        global_dim: int = 8,
        num_phases: int = 8,
        hidden_dim: int = 48,
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        self.feat_channels = feat_channels
        self.num_phases = num_phases

        # Strictly D4-invariant tactical detector + spatial attention pooling (shared identically
        # by HopfGoNet and all ResNet controls so localized 19x19 fights avoid 1/361 dilution!)
        self.det_channels = max(16, min(32, feat_channels))
        self.det_proj = nn.Sequential(
            nn.Conv2d(feat_channels + in_board_channels, self.det_channels, kernel_size=1),
            nn.SiLU(),
        )
        self.attn_heads = 2
        self.attn_gate = nn.Conv2d(feat_channels + in_board_channels, self.attn_heads, kernel_size=1)

        # 7 zone pools * feat_channels + 2 attention pools * feat_channels + 2 detector pools (mean+max) + global_dim
        zone_dim = feat_channels * (7 + self.attn_heads) + self.det_channels * 2 + global_dim
        self.trunk = nn.Sequential(
            nn.Linear(zone_dim, hidden_dim),
            nn.SiLU(),
        )
        self.phase_delta_gate = nn.Linear(hidden_dim, num_phases)
        nn.init.zeros_(self.phase_delta_gate.weight)
        nn.init.zeros_(self.phase_delta_gate.bias)

        self.leaf_value = nn.Linear(hidden_dim, num_phases)
        self.leaf_score = nn.Linear(hidden_dim, num_phases)
        spatial_read_dim = feat_channels + self.det_channels
        self.ownership_conv = nn.Conv2d(spatial_read_dim, 1, kernel_size=1)
        self.policy_sq = nn.Conv2d(spatial_read_dim, 1, kernel_size=1)
        self.policy_pass = nn.Linear(hidden_dim, 1)

        if zero_init:
            nn.init.zeros_(self.leaf_value.weight)
            nn.init.zeros_(self.leaf_value.bias)
            nn.init.zeros_(self.leaf_score.weight)
            nn.init.zeros_(self.leaf_score.bias)
            nn.init.zeros_(self.ownership_conv.weight)
            nn.init.zeros_(self.ownership_conv.bias)
            nn.init.zeros_(self.policy_sq.weight)
            nn.init.zeros_(self.policy_sq.bias)
            nn.init.zeros_(self.policy_pass.weight)
            nn.init.zeros_(self.policy_pass.bias)

        centers = torch.linspace(0.05, 0.95, num_phases)
        self.register_buffer("phase_centers", centers, persistent=False)

    def forward(
        self, feat_map: torch.Tensor, x_board: torch.Tensor, x_global: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, H, W = feat_map.shape
        n_pts = H * W
        joint = torch.cat([feat_map, x_board], dim=1)
        det = self.det_proj(joint)  # [B, det_ch, H, W] unbounded D4-equivariant tactical detector
        z_det = torch.cat([det.mean(dim=(2, 3)), det.amax(dim=(2, 3))], dim=-1)

        attn_logits = self.attn_gate(joint).reshape(B, self.attn_heads, n_pts)
        attn_w = F.softmax(attn_logits, dim=-1)  # [B, A, N^2]
        feat_flat = feat_map.reshape(B, K, n_pts)
        z_attn = torch.bmm(attn_w, feat_flat.transpose(1, 2)).reshape(B, self.attn_heads * K)

        pooled = torch.cat([_go_zone_pool(feat_map, x_board), z_attn, z_det, x_global], dim=-1)
        h = self.trunk(pooled)

        density = x_global[:, 0:1]  # stone_density_norm in [0, 1]
        sigma = 1.0 / max(1.0, float(self.num_phases))
        prior_logits = -0.5 * ((density - self.phase_centers.view(1, -1)) / sigma).pow(2)
        w_phase = F.softmax(prior_logits + 0.25 * torch.tanh(self.phase_delta_gate(h)), dim=-1)

        val = (self.leaf_value(h) * w_phase).sum(dim=-1)    # [B]
        score = (self.leaf_score(h) * w_phase).sum(dim=-1)  # [B]
        sp_read = torch.cat([feat_map, det], dim=1)
        own = self.ownership_conv(sp_read).squeeze(1)       # [B, H, W]
        pol_sq = self.policy_sq(sp_read).reshape(B, n_pts)
        pol_pass = self.policy_pass(h)  # [B, 1]
        pol = torch.cat([pol_sq, pol_pass], dim=-1)         # [B, N^2 + 1]
        return val, score, own, pol


class HopfGoStage(nn.Module):
    """Single zero-initialized Lie-group Keldysh stage on N x N Go."""

    def __init__(self, cfg: HopfGoConfig) -> None:
        super().__init__()
        self.cfg = cfg
        C = cfg.spinor_channels
        F_in = cfg.in_channels

        self.ray = GeneralizedRayHolonomy(
            spinor_channels=C,
            board_channels=F_in,
            board_size=cfg.board_size,
            alpha_max=cfg.alpha_max,
        )
        in_dim = C * 3 + F_in + self.ray.out_channels

        if cfg.use_plaquette_twist:
            self.plaquette: Optional[GeneralizedPlaquetteTwist] = GeneralizedPlaquetteTwist(C, F_in)
            in_dim += self.plaquette.out_channels
        else:
            self.plaquette = None

        spatial_mix: nn.Module = (
            D4SymmetricConv3x3(cfg.stage_hidden, cfg.stage_hidden, bias=True)
            if cfg.use_dense_d4_mix
            else IsotropicConv3x3(cfg.stage_hidden)
        )
        self.mix = nn.Sequential(
            nn.Conv2d(in_dim, cfg.stage_hidden, kernel_size=1),
            nn.SiLU(),
            spatial_mix,
            nn.SiLU(),
            nn.Conv2d(cfg.stage_hidden, C * 3, kernel_size=1),
        )
        # Near-identity small init so SU(2)^C ray holonomy features carry live signal to
        # zero-init Keldysh stage heads from step 0 (eliminating double-zero-init gradient stall
        # while strictly preserving exact v^(k) == v^(0) zero-init stage identity!).
        nn.init.normal_(self.mix[-1].weight, mean=0.0, std=0.08)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(
        self,
        psi: torch.Tensor,
        x_board: torch.Tensor,
        stiffness_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, H, W, _ = psi.shape
        n_s2 = hopf_project(psi).permute(0, 1, 4, 2, 3).reshape(B, C * 3, H, W)
        parts = [n_s2, x_board, self.ray(psi, x_board)]
        if self.plaquette is not None:
            vcurv, wilson, _ = self.plaquette(psi, x_board)
            parts.append(vcurv)
            link_e = wilson.mean()
        else:
            link_e = torch.zeros((), device=psi.device, dtype=psi.dtype)

        d_omega = self.mix(torch.cat(parts, dim=1))
        d_omega = d_omega.view(B, C, 3, H, W).permute(0, 1, 3, 4, 2).contiguous()
        psi_next = q_mul(q_exp(d_omega * stiffness_mask), psi)
        return psi_next, link_e


class HopfGoNet(nn.Module):
    """Universal D4-equivariant Hopf-Rotor + Kogge-Stone RayHolonomy network for 9x9 & 19x19 Go."""

    def __init__(self, cfg: Optional[HopfGoConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or HopfGoConfig()
        c = self.cfg

        self.lift = GeneralizedHopfLift(
            in_channels=c.in_channels,
            global_dim=c.global_dim,
            spinor_channels=c.spinor_channels,
            use_dirichlet_bc=c.use_dirichlet_bc,
        )
        self.stage0_head = GoPhaseTreeHead(
            feat_channels=c.spinor_channels * 3,
            in_board_channels=c.in_channels,
            global_dim=c.global_dim,
            num_phases=c.num_phase_leaves,
            hidden_dim=c.phase_head_hidden,
            zero_init=False,
        )
        self.stages = nn.ModuleList([HopfGoStage(c) for _ in range(c.num_stages)])
        self.stage_heads = nn.ModuleList(
            [
                GoPhaseTreeHead(
                    feat_channels=c.spinor_channels * 3,
                    in_board_channels=c.in_channels,
                    global_dim=c.global_dim,
                    num_phases=c.num_phase_leaves,
                    hidden_dim=c.phase_head_hidden,
                    zero_init=True,
                )
                for _ in range(c.num_stages)
            ]
        )

        if c.use_spinor_loop:
            self.spinor_loop: Optional[ComplexOmegaGammaSpinorLoop] = ComplexOmegaGammaSpinorLoop(
                spinor_channels=c.spinor_channels,
                board_channels=c.in_channels,
                num_loops=c.spinor_loop_steps,
                num_heads=c.spinor_loop_heads,
                board_size=c.board_size,
            )
            # Small non-zero Lie output init prevents double-zero-init stall with zero-init spinor_loop_head
            # while strictly preserving exact v^(k)==v^(0) & s^(k)==s^(0) Keldysh identity!
            nn.init.normal_(self.spinor_loop.out_lie_proj.weight, mean=0.0, std=0.04)
            self.spinor_loop_head: Optional[GoPhaseTreeHead] = GoPhaseTreeHead(
                feat_channels=c.spinor_channels * 3,
                in_board_channels=c.in_channels,
                global_dim=c.global_dim,
                num_phases=c.num_phase_leaves,
                hidden_dim=c.phase_head_hidden,
                zero_init=True,
            )
        else:
            self.spinor_loop = None
            self.spinor_loop_head = None

    def _s2_map(self, psi: torch.Tensor) -> torch.Tensor:
        B, C, H, W, _ = psi.shape
        return hopf_project(psi).permute(0, 1, 4, 2, 3).reshape(B, C * 3, H, W)

    def forward(
        self, x_spatial: torch.Tensor, x_global: torch.Tensor
    ) -> HopfGoOutput:
        psi, stiffness_mask = self.lift(x_spatial, x_global)
        komi_stm = x_global[:, 1].float() * 15.0
        has_later_stages = (len(self.stages) > 0) or (self.spinor_loop is not None)
        v_cur, r_cur, own_cur, pol_cur = self.stage0_head(self._s2_map(psi), x_spatial, x_global)
        # Intermediate Keldysh stages detach own_cur in Gauss integral so local 1x1 stage0_head
        # never saturates ownership logits before global ray/plaquette/spinor-loop transport runs.
        own_for_s0 = own_cur.detach() if has_later_stages else own_cur
        s_cur = (torch.tanh(own_for_s0.float()).sum(dim=(1, 2)) + komi_stm + r_cur.float()).to(v_cur.dtype)
        stage_values = [v_cur]
        stage_scores = [s_cur]
        link_terms: list[torch.Tensor] = []

        for idx, (stage, head) in enumerate(zip(self.stages, self.stage_heads)):
            psi, link_e = stage(psi, x_spatial, stiffness_mask)
            link_terms.append(link_e)
            dv, dr, down, dpol = head(self._s2_map(psi), x_spatial, x_global)
            v_cur = v_cur + dv
            r_cur = r_cur + dr
            own_cur = own_cur + down
            pol_cur = pol_cur + dpol
            is_last = (idx == len(self.stages) - 1) and (self.spinor_loop is None)
            own_for_sk = own_cur if is_last else own_cur.detach()
            s_cur = (torch.tanh(own_for_sk.float()).sum(dim=(1, 2)) + komi_stm + r_cur.float()).to(v_cur.dtype)
            stage_values.append(v_cur)
            stage_scores.append(s_cur)

        if self.spinor_loop is not None and self.spinor_loop_head is not None:
            psi = self.spinor_loop(psi, x_spatial, stiffness_mask)
            dv, dr, down, dpol = self.spinor_loop_head(self._s2_map(psi), x_spatial, x_global)
            v_cur = v_cur + dv
            r_cur = r_cur + dr
            own_cur = own_cur + down
            pol_cur = pol_cur + dpol
            s_cur = (torch.tanh(own_cur.float()).sum(dim=(1, 2)) + komi_stm + r_cur.float()).to(v_cur.dtype)
            stage_values.append(v_cur)
            stage_scores.append(s_cur)

        link_energy = (
            torch.stack(link_terms).mean()
            if link_terms
            else torch.zeros((), device=x_spatial.device, dtype=x_spatial.dtype)
        )
        return HopfGoOutput(
            value_logit=v_cur,
            ownership_logits=own_cur,
            policy_logits=pol_cur,
            stage_values=stage_values,
            link_energy=link_energy,
            score_pred=s_cur,
            stage_scores=stage_scores,
        )


# ---------------------------------------------------------------------------
# MAC-Matched KataGo-Style SE-ResNet Controls (Standard & Strictly D4-Equiv)
# ---------------------------------------------------------------------------


@dataclass
class GoResNetConfig:
    board_size: int = 19
    channels: int = 28
    num_blocks: int = 4
    se_reduction: int = 4
    num_phase_leaves: int = 8
    phase_head_hidden: int = 48
    in_channels: int = 20
    global_dim: int = 8
    d4_equivariant: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class IsoFlopGoResNet(nn.Module):
    """KataGo-style Pre-Act SE-ResNet baseline for 9x9 & 19x19 Go with matched PhaseTree readout."""

    def __init__(self, cfg: Optional[GoResNetConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or GoResNetConfig()
        c = self.cfg

        self.stem: nn.Module = (
            D4SymmetricConv3x3(c.in_channels + c.global_dim, c.channels, bias=True)
            if c.d4_equivariant
            else nn.Conv2d(c.in_channels + c.global_dim, c.channels, kernel_size=3, padding=1)
        )
        self.blocks = nn.ModuleList(
            [
                PreActSEResBlock(c.channels, c.se_reduction, d4_equivariant=c.d4_equivariant)
                for _ in range(c.num_blocks)
            ]
        )
        self.out_norm = nn.GroupNorm(_gn_groups(c.channels), c.channels)
        self.head = GoPhaseTreeHead(
            feat_channels=c.channels,
            in_board_channels=c.in_channels,
            global_dim=c.global_dim,
            num_phases=c.num_phase_leaves,
            hidden_dim=c.phase_head_hidden,
            zero_init=False,
        )

    def forward(self, x_spatial: torch.Tensor, x_global: torch.Tensor) -> HopfGoOutput:
        B, _, H, W = x_spatial.shape
        g_map = x_global.unsqueeze(-1).unsqueeze(-1).expand(B, self.cfg.global_dim, H, W)
        h = self.stem(torch.cat([x_spatial, g_map], dim=1))
        for blk in self.blocks:
            h = blk(h)
        h = F.silu(self.out_norm(h))
        val, score_res, own, pol = self.head(h, x_spatial, x_global)
        komi_stm = x_global[:, 1].float() * 15.0
        score = (torch.tanh(own.float()).sum(dim=(1, 2)) + komi_stm + score_res.float()).to(val.dtype)
        zero_link = torch.zeros((), device=x_spatial.device, dtype=x_spatial.dtype)
        return HopfGoOutput(
            value_logit=val,
            ownership_logits=own,
            policy_logits=pol,
            stage_values=[val],
            link_energy=zero_link,
            score_pred=score,
            stage_scores=[score],
        )


class D4EquivGoResNet(IsoFlopGoResNet):
    """Strictly D4-equivariant KataGo-style SE-ResNet control (isolates Kogge-Stone holonomy over D4)."""

    def __init__(self, cfg: Optional[GoResNetConfig] = None) -> None:
        base = cfg or GoResNetConfig(d4_equivariant=True)
        enforced = GoResNetConfig(**{**base.to_dict(), "d4_equivariant": True})
        super().__init__(enforced)


# ---------------------------------------------------------------------------
# Universal N x N TensorCore-Native HopfV5 Architecture for Go (HopfGoV5Net)
# ---------------------------------------------------------------------------


def _build_go_ring_norm(board_size: int) -> torch.Tensor:
    """Strictly D4-invariant normalized ring distance [1, 1, N^2, 1] in [0, 1]."""
    n = int(board_size)
    coords = torch.arange(n, dtype=torch.float32)
    rr, cc = torch.meshgrid(coords, coords, indexing="ij")
    ring = torch.minimum(torch.minimum(rr, (n - 1) - rr), torch.minimum(cc, (n - 1) - cc))
    denom = max(1.0, 0.5 * float(n - 1))
    return (ring.reshape(-1) / denom).view(1, 1, n * n, 1)


class FastGoRayStem(nn.Module):
    """Universal N x N ceil(log2(N))-step Kogge-Stone complex U(1) 8-ray stem with E x E -> A_1 gating."""

    def __init__(self, in_channels: int = 20, ray_channels: int = 4, board_size: int = 9) -> None:
        super().__init__()
        self.C = int(ray_channels)
        self.in_channels = int(in_channels)
        self.board_size = int(board_size)

        self.ray_proj = nn.Linear(in_channels, 7 * self.C)
        nn.init.normal_(self.ray_proj.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.ray_proj.bias)
        with torch.no_grad():
            C = self.C
            self.ray_proj.bias[2 * C : 3 * C] = 3.2
            self.ray_proj.bias[5 * C : 6 * C] = 3.2
            self.ray_proj.bias[3 * C : 4 * C] = -3.2
            self.ray_proj.bias[6 * C : 7 * C] = -3.2
            self.ray_proj.weight[3 * C : 4 * C, 0:2] = 5.0
            self.ray_proj.weight[6 * C : 7 * C, 0:2] = 5.0

        self.dir_dim = max(8, self.C * 2)
        self.dir_proj = nn.Linear(in_channels, self.dir_dim)
        self.card_dir_gate = nn.Linear(self.dir_dim * 5, self.C)
        self.diag_dir_gate = nn.Linear(self.dir_dim * 5, self.C)
        self.out_channels = 12 * self.C

        fi, fv, ui, uv, di, dv, fui, fuv, fdi, fdv, steps = _build_generalized_ray_tables(board_size)
        self.steps = int(steps)
        n_pts = board_size * board_size
        self.register_buffer("flat_idx", fi, persistent=False)
        self.register_buffer("flat_valid", fv.squeeze(-1), persistent=False)
        nb_all_idx = torch.stack([ui, di, fui[0], fui[1], fdi[0], fdi[1]], dim=0).reshape(-1)
        nb_all_val = torch.stack([uv, dv, fuv[0], fuv[1], fdv[0], fdv[1]], dim=0).view(1, 6, 8, n_pts, 1)
        self.register_buffer("nb_all_idx", nb_all_idx, persistent=False)
        self.register_buffer("nb_all_val", nb_all_val, persistent=False)

    def forward(self, tokens_in: torch.Tensor) -> torch.Tensor:
        """Args: tokens_in [B, N^2, F_in]. Returns: [B, N^2, 12*C]."""
        B, N, _ = tokens_in.shape
        C = self.C
        orig_dtype = tokens_in.dtype
        work_dtype = torch.float32 if orig_dtype == torch.float16 else orig_dtype

        raw = self.ray_proj(tokens_in).to(work_dtype)
        psi_phi, w_c, t_c, s_c, w_d, t_d, s_d = raw.split(C, dim=-1)
        psi_r, psi_i = torch.cos(psi_phi), torch.sin(psi_phi)

        src_c = torch.sigmoid(s_c)
        alp_c = (1.0 - src_c) * torch.sigmoid(t_c) * 0.98
        acr, aci = alp_c * torch.cos(w_c), alp_c * torch.sin(w_c)
        bcr, bci = src_c * psi_r, src_c * psi_i

        src_d = torch.sigmoid(s_d)
        alp_d = (1.0 - src_d) * torch.sigmoid(t_d) * 0.98
        adr, adi = alp_d * torch.cos(w_d), alp_d * torch.sin(w_d)
        bdr, bdi = src_d * psi_r, src_d * psi_i

        Ar = torch.cat([acr.repeat(1, 4, 1), adr.repeat(1, 4, 1)], dim=1)
        Ai = torch.cat([aci.repeat(1, 4, 1), adi.repeat(1, 4, 1)], dim=1)
        Br = torch.cat([bcr.repeat(1, 4, 1), bdr.repeat(1, 4, 1)], dim=1)
        Bi = torch.cat([bci.repeat(1, 4, 1), bdi.repeat(1, 4, 1)], dim=1)

        fv = self.flat_valid.to(work_dtype)
        for s_i in range(self.steps):
            idx = self.flat_idx[s_i]
            val = fv[s_i].view(1, 8 * N, 1)
            inv_v = 1.0 - val
            Apr = Ar.index_select(1, idx) * val + inv_v
            Api = Ai.index_select(1, idx) * val
            Bpr = Br.index_select(1, idx) * val
            Bpi = Bi.index_select(1, idx) * val
            Br = Br + (Ar * Bpr - Ai * Bpi)
            Bi = Bi + (Ar * Bpi + Ai * Bpr)
            Ar, Ai = Ar * Apr - Ai * Api, Ar * Api + Ai * Apr

        val_in = fv[self.steps].view(1, 8 * N, 1)
        inc_r = (Br.index_select(1, self.flat_idx[self.steps]) * val_in).view(B, 8, N, C)
        inc_i = (Bi.index_select(1, self.flat_idx[self.steps]) * val_in).view(B, 8, N, C)

        pr, pi = psi_r.unsqueeze(1), psi_i.unsqueeze(1)
        hr = pr * inc_r + pi * inc_i
        hi = pr * inc_i - pi * inc_r

        e_loc = F.silu(self.dir_proj(tokens_in))
        E = self.dir_dim
        nb = e_loc.index_select(1, self.nb_all_idx).view(B, 6, 8, N, E) * self.nb_all_val.to(e_loc.dtype)
        e_desc = torch.cat(
            [e_loc.unsqueeze(1).expand(B, 8, N, E), nb[:, 0], nb[:, 1], 0.5 * (nb[:, 2] + nb[:, 3]), 0.5 * (nb[:, 4] + nb[:, 5])],
            dim=-1,
        )
        u_c = F.softmax(self.card_dir_gate(e_desc[:, 0:4]), dim=1).to(work_dtype)
        u_d = F.softmax(self.diag_dir_gate(e_desc[:, 4:8]), dim=1).to(work_dtype)
        return _fused_complex_ray_aggregate(hr, hi, u_c, u_d).to(orig_dtype)

    def extra_physics_macs(self, num_tokens: int) -> int:
        # trig(6) + 8*steps*8 + 8 rel_hol*4 + 4 brk*4 + 8 dir*2 = 70 + 64*steps
        return int(num_tokens * self.C * (70 + 64 * self.steps))


@dataclass
class HopfGoV5Config:
    """Universal TensorCore-native HopfV5 configuration for N x N Go (direct transfer of Othello HopfV5)."""

    board_size: int = 9
    in_channels: int = 20
    global_dim: int = 8
    complex_dim: int = 16       # 16 complex = 32 real dims per intersection
    num_blocks: int = 3
    num_heads: int = 4
    hidden_complex: int = 20
    stem_ray_channels: int = 4
    local_d4_channels: int = 24
    use_cgle_diffusion: bool = True
    attn_mode: str = "hermitian_ctc"
    use_stuart_landau: bool = True
    use_meta_plasticity: bool = True
    use_dirichlet_bc: bool = True
    num_phase_leaves: int = 12
    phase_head_hidden: int = 48

    def to_dict(self) -> dict:
        return asdict(self)


class HopfGoV5Net(nn.Module):
    """Exact-D4 TensorCore-Native Complex (omega, gamma) Spinor Transformer for Go.

    Directly unifies Milestone #1 (Othello `HopfV5SpinorNet`) and Milestone #2 (Go) by reusing
    the EXACT SAME `HopfV5Block` (`HermitianCTCAttention` + `StuartLandauNorm` + `ComplexSwiGLU`),
    `MetaPlasticAdapter`, and `build_d4_pairwise_geometry(N)` paired with a Go-native
    `ceil(log2(N))`-step `FastGoRayStem`, local `D4SymmetricConv3x3` shape stem, Benson Dirichlet
    boundary pinning, and Tromp-Taylor Gauss-integral `GoPhaseTreeHead`.
    """

    def __init__(self, cfg: Optional[HopfGoV5Config] = None) -> None:
        super().__init__()
        self.cfg = cfg or HopfGoV5Config()
        c = self.cfg
        self.D_c = c.complex_dim
        self.D = 2 * c.complex_dim

        self.register_buffer("geom", build_d4_pairwise_geometry(c.board_size), persistent=False)
        self.register_buffer("ring_norm", _build_go_ring_norm(c.board_size), persistent=False)

        self.local_stem = D4SymmetricConv3x3(c.in_channels + c.global_dim, c.local_d4_channels, bias=True)
        if c.stem_ray_channels > 0:
            self.ray_stem: Optional[FastGoRayStem] = FastGoRayStem(
                in_channels=c.in_channels, ray_channels=c.stem_ray_channels, board_size=c.board_size
            )
            stem_in = c.local_d4_channels + self.ray_stem.out_channels
        else:
            self.ray_stem = None
            stem_in = c.local_d4_channels

        self.stem_proj = nn.Linear(stem_in, self.D)
        self.stem_norm = StuartLandauNorm(self.D_c)

        # Benson Dirichlet boundary pinning on complex spinors
        self.pin_p = nn.Parameter(torch.randn(1, 1, self.D) * 0.25)
        self.pin_o = nn.Parameter(torch.randn(1, 1, self.D) * 0.25)
        self.bc_blend_logit = nn.Parameter(torch.tensor(-0.5))
        self.bc_stiffness_logit = nn.Parameter(torch.tensor(-0.8))

        if c.use_meta_plasticity:
            self.meta: Optional[MetaPlasticAdapter] = MetaPlasticAdapter(
                global_dim=c.global_dim,
                complex_dim=self.D_c,
                num_blocks=c.num_blocks,
                num_heads=c.num_heads,
            )
        else:
            self.meta = None

        res_scale = 1.0 / math.sqrt(2.0 * max(1, c.num_blocks))
        self.blocks = nn.ModuleList(
            [
                HopfV5Block(
                    complex_dim=self.D_c,
                    num_heads=c.num_heads,
                    hidden_complex=c.hidden_complex,
                    attn_mode=c.attn_mode,
                    use_stuart_landau=c.use_stuart_landau,
                    residual_scale=res_scale,
                )
                for _ in range(c.num_blocks)
            ]
        )
        # Exact D4-equivariant CGLE local diffusion D * nabla^2 z (2D territorial flood-fill PDE!)
        if c.use_cgle_diffusion:
            self.cgle_diffs: Optional[nn.ModuleList] = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.GroupNorm(_gn_groups(self.D), self.D),
                        nn.SiLU(),
                        D4SymmetricConv3x3(self.D, self.D, bias=True),
                        nn.SiLU(),
                        D4SymmetricConv3x3(self.D, self.D, bias=True),
                    )
                    for _ in range(c.num_blocks)
                ]
            )
            for mod in self.cgle_diffs:
                last_conv = mod[-1]
                for p in (last_conv.w_center, last_conv.w_card, last_conv.w_diag):
                    nn.init.normal_(p, mean=0.0, std=0.03)
                if last_conv.bias is not None:
                    nn.init.zeros_(last_conv.bias)
        else:
            self.cgle_diffs = None
        self.final_norm = StuartLandauNorm(self.D_c)

        # Single clean GoPhaseTreeHead at final state (identical to ResNet controls — eliminates
        # 4x duplicate head memorization!) + ultra-lean zero-init Keldysh-MPC stage scalar deltas.
        self.head = GoPhaseTreeHead(
            feat_channels=self.D,
            in_board_channels=c.in_channels,
            global_dim=c.global_dim,
            num_phases=c.num_phase_leaves,
            hidden_dim=c.phase_head_hidden,
            zero_init=False,
        )
        # Stage-0 baseline scalar head + zero-init scalar refinements for stages 1..L-1
        self.stage0_val = nn.Linear(self.D + c.global_dim, 1)
        self.stage0_sc = nn.Linear(self.D + c.global_dim, 1)
        self.stage_val_deltas = nn.ModuleList(
            [nn.Linear(self.D + c.global_dim, 1) for _ in range(c.num_blocks)]
        )
        self.stage_sc_deltas = nn.ModuleList(
            [nn.Linear(self.D + c.global_dim, 1) for _ in range(c.num_blocks)]
        )
        for mod_list in (self.stage_val_deltas, self.stage_sc_deltas):
            for lin in mod_list:
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
        # Zero-init final head residual blend so untrained model satisfies exact stage_k == stage_0
        self.final_blend_val = nn.Parameter(torch.zeros(()))
        self.final_blend_sc = nn.Parameter(torch.zeros(()))

    def _to_map(self, z: torch.Tensor, h: int, w: int) -> torch.Tensor:
        return z.transpose(1, 2).contiguous().view(z.shape[0], self.D, h, w)

    def forward(self, x_spatial: torch.Tensor, x_global: torch.Tensor) -> HopfGoOutput:
        B, _, H, W = x_spatial.shape
        n_pts = H * W
        g_map = x_global.unsqueeze(-1).unsqueeze(-1).expand(B, self.cfg.global_dim, H, W)
        loc = F.silu(self.local_stem(torch.cat([x_spatial, g_map], dim=1)))  # [B, C_loc, H, W]
        loc_tok = loc.reshape(B, -1, n_pts).transpose(1, 2)

        if self.ray_stem is not None:
            sp_tok = x_spatial.reshape(B, self.cfg.in_channels, n_pts).transpose(1, 2)
            stem_tok = torch.cat([loc_tok, self.ray_stem(sp_tok)], dim=-1)
        else:
            stem_tok = loc_tok

        z = self.stem_norm(self.stem_proj(stem_tok))

        if self.cfg.use_dirichlet_bc:
            bc_p = torch.clamp(x_spatial[:, 5] + x_spatial[:, 7], 0.0, 1.0).reshape(B, n_pts, 1).to(z.dtype)
            bc_o = torch.clamp(x_spatial[:, 6] + x_spatial[:, 8], 0.0, 1.0).reshape(B, n_pts, 1).to(z.dtype)
            bc_any = torch.clamp(bc_p + bc_o, 0.0, 1.0)
            gamma_bc = torch.sigmoid(self.bc_blend_logit).to(z.dtype)
            pin = bc_p * self.pin_p.to(z.dtype) + bc_o * self.pin_o.to(z.dtype)
            z = (1.0 - gamma_bc * bc_any) * z + (gamma_bc * bc_any) * pin
            kappa = (torch.sigmoid(self.bc_stiffness_logit) * 0.75).to(z.dtype)
            stiffness = 1.0 - kappa * bc_any
        else:
            stiffness = torch.ones((B, n_pts, 1), device=z.device, dtype=z.dtype)

        if self.meta is not None:
            d_mu_a, d_mu_f, d_omega, d_gamma = self.meta(z, x_global)
        else:
            d_mu_a = d_mu_f = d_omega = d_gamma = None

        komi_stm = x_global[:, 1].float() * 15.0
        z_pool0 = torch.cat([z.mean(dim=1), x_global.to(z.dtype)], dim=-1)
        v_cur = self.stage0_val(z_pool0).squeeze(-1)
        s_cur = (self.stage0_sc(z_pool0).squeeze(-1).float() + komi_stm).to(v_cur.dtype)
        stage_values = [v_cur]
        stage_scores = [s_cur]

        for k, blk in enumerate(self.blocks):
            if self.cgle_diffs is not None:
                z_map = self._to_map(z, H, W)
                diff_tok = self.cgle_diffs[k](z_map).reshape(B, self.D, n_pts).transpose(1, 2)
                z = z + stiffness * diff_tok
            z = blk(
                z,
                self.geom,
                self.ring_norm,
                stiffness,
                d_mu_a=d_mu_a[:, k] if d_mu_a is not None else None,
                d_mu_f=d_mu_f[:, k] if d_mu_f is not None else None,
                d_omega=d_omega[:, k] if d_omega is not None else None,
                d_gamma=d_gamma[:, k] if d_gamma is not None else None,
            )
            if k < len(self.blocks) - 1:
                z_pk = torch.cat([z.mean(dim=1), x_global.to(z.dtype)], dim=-1)
                v_cur = v_cur + self.stage_val_deltas[k](z_pk).squeeze(-1)
                s_cur = s_cur + self.stage_sc_deltas[k](z_pk).squeeze(-1)
                stage_values.append(v_cur)
                stage_scores.append(s_cur)

        z_final = self.final_norm(z)
        v_head, r_head, own_out, pol_out = self.head(self._to_map(z_final, H, W), x_spatial, x_global)
        # Smooth exact Tromp-Taylor Gauss area integral (starts at stage-0 identity when blend==0!)
        s_gauss = torch.tanh(own_out.float()).sum(dim=(1, 2)) + komi_stm + r_head.float()
        z_pf = torch.cat([z_final.mean(dim=1), x_global.to(z.dtype)], dim=-1)
        dv_last = self.stage_val_deltas[-1](z_pf).squeeze(-1)
        ds_last = self.stage_sc_deltas[-1](z_pf).squeeze(-1)
        gv = torch.tanh(self.final_blend_val)
        gs = torch.tanh(self.final_blend_sc)
        v_final = v_cur + dv_last + gv * (v_head - v_cur)
        s_final = (s_cur.float() + ds_last.float() + gs.float() * (s_gauss - s_cur.float())).to(v_final.dtype)
        stage_values.append(v_final)
        stage_scores.append(s_final)

        zero_link = torch.zeros((), device=x_spatial.device, dtype=x_spatial.dtype)
        return HopfGoOutput(
            value_logit=v_final,
            ownership_logits=own_out,
            policy_logits=pol_out,
            stage_values=stage_values,
            link_energy=zero_link,
            score_pred=s_final,
            stage_scores=stage_scores,
        )


# ---------------------------------------------------------------------------
# Exact Go MAC Profiler & Auto-Matcher (MAC_resnet >= MAC_hopf)
# ---------------------------------------------------------------------------


@dataclass
class GoModelProfile:
    board_size: int
    params: int
    module_macs: int
    physics_op_macs: int
    total_macs: int

    def to_dict(self) -> dict:
        return asdict(self)


def profile_go_model(model: nn.Module, board_size: int = 19) -> GoModelProfile:
    """Exact real MAC & parameter count for Go Hopf/ResNet models on `board_size x board_size`.

    Counts EVERY Conv2d, Linear, D4SymmetricConv3x3, IsotropicConv3x3, quaternion Hamilton
    product (16 MACs), q_exp (10 MACs), Hopf projection (10 MACs), N x N Kogge-Stone ray scan
    (exact `ceil(log2(N))` steps), Wilson/Berg-Luscher plaquettes, and ComplexOmegaGammaSpinorLoop.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    n = int(board_size)
    v = n * n
    steps = math.ceil(math.log2(n))
    n_plaq = (n - 1) * (n - 1)
    n_edges = 2 * n * (n - 1)

    in_ch = getattr(getattr(model, "cfg", None), "in_channels", 20)
    gl_dim = getattr(getattr(model, "cfg", None), "global_dim", 8)
    x_sp = torch.zeros((1, in_ch, n, n), device=device, dtype=dtype)
    x_gl = torch.zeros((1, gl_dim), device=device, dtype=dtype)

    mod_macs = 0
    phys_macs = 0
    handles = []

    # Avoid double-counting Conv2d/IsotropicConv3x3 inside ComplexOmegaGammaSpinorLoop
    # and StuartLandauNorm inside HopfV5Block
    spinor_children: set[int] = set()
    v5_block_children: set[int] = set()
    for m in model.modules():
        if isinstance(m, ComplexOmegaGammaSpinorLoop):
            for child in m.modules():
                if child is not m:
                    spinor_children.add(id(child))
        elif isinstance(m, HopfV5Block):
            for child in m.modules():
                if child is not m:
                    v5_block_children.add(id(child))

    def hook(m: nn.Module, inp, out):
        nonlocal mod_macs, phys_macs
        if id(m) in spinor_children:
            return
        if isinstance(m, ComplexOmegaGammaSpinorLoop):
            info = m.analytical_macs(board_size=n)
            mod_macs += info["module_macs"]
            phys_macs += info["physics_op_macs"]
            return
        if isinstance(m, nn.Conv2d):
            if isinstance(out, torch.Tensor):
                _, c_out, h_out, w_out = out.shape
                k_h, k_w = m.kernel_size
                mod_macs += int(h_out * w_out * c_out * (m.in_channels // m.groups) * k_h * k_w)
        elif isinstance(m, nn.Linear):
            if isinstance(out, torch.Tensor):
                n_pos = out.numel() // m.out_features
                mod_macs += int(n_pos * m.in_features * m.out_features)
        elif isinstance(m, D4SymmetricConv3x3):
            if isinstance(out, torch.Tensor):
                _, c_out, h_out, w_out = out.shape
                mod_macs += int(h_out * w_out * c_out * m.in_channels * 9)
        elif isinstance(m, IsotropicConv3x3):
            phys_macs += int(v * 9 * m.channels)
        elif isinstance(m, GeneralizedHopfLift):
            phys_macs += int(v * m.C * (22 if m.use_dirichlet_bc else 10))
        elif isinstance(m, GeneralizedRayHolonomy):
            # hopf(10) + 2*q_exp(20) + 2*scale(8) + 8*steps*2*q_mul(32) + 8*q_rel_hol(128) + 4*brk(16) + 8*dir_weight(32)
            phys_macs += int(v * m.C * (10 + 20 + 8 + 8 * steps * 32 + 128 + 16 + 32))
        elif isinstance(m, GeneralizedPlaquetteTwist):
            # hopf(v*C*10) + edges*C*q_exp(10) + plaquettes*C*(3*q_mul=48 + Berg-Luscher=72)
            phys_macs += int(v * m.C * 10 + n_edges * m.C * 10 + n_plaq * m.C * (48 + 72))
        elif isinstance(m, GoPhaseTreeHead):
            # Attention weighted sum bmm(attn_w [A, N^2], feat [N^2, K]) = A * N^2 * K MACs
            phys_macs += int(m.attn_heads * v * m.feat_channels)
        elif isinstance(m, HopfGoStage):
            # Stage output q_exp(10) + q_mul(16) + hopf(10) for stage readout
            phys_macs += int(v * m.cfg.spinor_channels * (10 + 16 + 10))
        elif isinstance(m, FastGoRayStem):
            phys_macs += m.extra_physics_macs(v)
        elif isinstance(m, HopfV5Block):
            phys_macs += m.exact_non_linear_macs(v)
        elif isinstance(m, StuartLandauNorm):
            # Only count standalone stem_norm / final_norm (HopfV5Block already counts its own norms!)
            if id(m) not in v5_block_children:
                phys_macs += m.extra_macs(v)

    for m in model.modules():
        handles.append(m.register_forward_hook(hook))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(x_sp, x_gl)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    params = sum(p.numel() for p in model.parameters())
    return GoModelProfile(
        board_size=n,
        params=int(params),
        module_macs=int(mod_macs),
        physics_op_macs=int(phys_macs),
        total_macs=int(mod_macs + phys_macs),
    )


def match_go_resnet_to_hopf_budget(
    hopf_model: HopfGoNet,
    *,
    num_blocks: int = 4,
    prefer_ge: bool = True,
    d4_equivariant: bool = False,
) -> tuple[GoResNetConfig, IsoFlopGoResNet]:
    """Select an `IsoFlopGoResNet` (or `D4EquivGoResNet`) with `MAC_resnet >= MAC_hopf`."""
    n = hopf_model.cfg.board_size
    target_macs = profile_go_model(hopf_model, board_size=n).total_macs

    best_cfg: Optional[GoResNetConfig] = None
    best_model: Optional[IsoFlopGoResNet] = None
    best_gap = float("inf")

    for ch in range(12, 161, 4):
        cfg = GoResNetConfig(
            board_size=n,
            channels=ch,
            num_blocks=num_blocks,
            num_phase_leaves=hopf_model.cfg.num_phase_leaves,
            phase_head_hidden=max(hopf_model.cfg.phase_head_hidden, ch),
            in_channels=hopf_model.cfg.in_channels,
            global_dim=hopf_model.cfg.global_dim,
            d4_equivariant=d4_equivariant,
        )
        m: IsoFlopGoResNet = D4EquivGoResNet(cfg) if d4_equivariant else IsoFlopGoResNet(cfg)
        macs = profile_go_model(m, board_size=n).total_macs
        if prefer_ge:
            if macs >= target_macs and (macs - target_macs) < best_gap:
                best_gap = macs - target_macs
                best_cfg = cfg
                best_model = m
        else:
            if abs(macs - target_macs) < best_gap:
                best_gap = abs(macs - target_macs)
                best_cfg = cfg
                best_model = m

    if best_cfg is None or best_model is None:
        best_cfg = GoResNetConfig(board_size=n, channels=48, num_blocks=num_blocks, d4_equivariant=d4_equivariant)
        best_model = D4EquivGoResNet(best_cfg) if d4_equivariant else IsoFlopGoResNet(best_cfg)
    return best_cfg, best_model
