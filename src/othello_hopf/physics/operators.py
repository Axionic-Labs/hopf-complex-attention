"""First-principles gauge-fiber and topological soliton operators on the 8x8 Othello lattice.

All spatial operators are constructed to be strictly equivariant under D4 (4 rotations x 2 reflections):
- HopfBoundaryLift: lifts 15-channel D4 features + Dirichlet stability BC onto SU(2)^C.
- RayHolonomy: 8-ray non-Abelian parallel transport via 3-step associative Kogge-Stone scan.
- ChiralPerimeterInflow: bidirectional CW/CCW 28-square perimeter ring scan + isotropic bulk inflow.
- PlaquetteTwist: curved SU(2) Wilson loops W_sq + D4-symmetric Berg-Luscher Skyrmion density q_sq.
- AdaptiveZ2Soliton: vortex-criticality gated Z2 soliton refinement branch for hard tactical boards.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quaternion import hopf_project, q_conj, q_exp, q_mul, q_rel_holonomy, q_unit

# Clockwise 28-square perimeter ring indices (row, col) around the 8x8 Othello boundary
_PERIM_COORDS: list[tuple[int, int]] = (
    [(0, c) for c in range(8)]          # Top edge: a1..h1 (8)
    + [(r, 7) for r in range(1, 8)]     # Right edge: h2..h8 (7)
    + [(7, c) for c in range(6, -1, -1)]  # Bottom edge: g8..a8 (7)
    + [(r, 0) for r in range(6, 0, -1)]   # Left edge: a7..a2 (6)
)
PERIM_FLAT_IDX = [r * 8 + c for r, c in _PERIM_COORDS]


def _shift_2d(
    t: torch.Tensor, dr: int, dc: int, pad_identity_q: bool = False
) -> torch.Tensor:
    """Shift tensor of shape [..., 8, 8, 4] so out[r, c] = in[r - dr, c - dc].

    Out-of-bounds positions are padded with (0,0,0,0) or quaternion identity (1,0,0,0).
    """
    H, W = t.shape[-3], t.shape[-2]
    out = torch.zeros_like(t)
    if pad_identity_q:
        out[..., 0] = 1.0

    src_r0 = max(0, -dr)
    src_r1 = min(H, H - dr)
    dst_r0 = max(0, dr)
    dst_r1 = min(H, H + dr)

    src_c0 = max(0, -dc)
    src_c1 = min(W, W - dc)
    dst_c0 = max(0, dc)
    dst_c1 = min(W, W + dc)

    if src_r1 > src_r0 and src_c1 > src_c0:
        out[..., dst_r0:dst_r1, dst_c0:dst_c1, :] = t[..., src_r0:src_r1, src_c0:src_c1, :]
    return out


def _kogge_stone_ray_scan_2d(
    a: torch.Tensor, b: torch.Tensor, dr: int, dc: int
) -> torch.Tensor:
    """Exact 3-step Kogge-Stone associative parallel prefix scan along ray (dr, dc).

    Computes m[x] = b[x] + a[x] * m[x - (dr, dc)] on the 8x8 lattice in O(log 8) = 3 steps,
    then shifts by 1 step so the returned tensor at square x is the strictly INCOMING
    holonomy arriving at x from direction (-dr, -dc).
    """
    A = a
    B = b
    for stride in (1, 2, 4):
        A_prev = _shift_2d(A, dr * stride, dc * stride, pad_identity_q=True)
        B_prev = _shift_2d(B, dr * stride, dc * stride, pad_identity_q=False)
        B = B + q_mul(A, B_prev)
        A = q_mul(A, A_prev)
    # Shift by 1 step along (dr, dc) so square x receives strictly incoming ray state m[x - d]
    return _shift_2d(B, dr, dc, pad_identity_q=False)


def _kogge_stone_ring_scan_1d(
    a: torch.Tensor, b: torch.Tensor, direction: int
) -> torch.Tensor:
    """4-step cyclic Kogge-Stone associative scan around the 28-square perimeter ring.

    Covers distance 15 around the cyclic ring (2 full edges + corners) in 4 vectorized rolls.
    direction = +1 for CW, -1 for CCW. Returns strictly incoming perimeter holonomy.
    """
    A = a
    B = b
    for stride in (1, 2, 4, 8):
        shift = direction * stride
        A_prev = torch.roll(A, shifts=shift, dims=-2)
        B_prev = torch.roll(B, shifts=shift, dims=-2)
        B = B + q_mul(A, B_prev)
        A = q_mul(A, A_prev)
    return torch.roll(B, shifts=direction, dims=-2)


class IsotropicConv3x3(nn.Module):
    """Strictly D4-equivariant 3x3 depthwise-radial stencil (center, cardinal-4, diagonal-4)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.w_center = nn.Parameter(torch.ones(channels, 1, 1, 1))
        self.w_card = nn.Parameter(torch.full((channels, 1, 1, 1), 0.25))
        self.w_diag = nn.Parameter(torch.full((channels, 1, 1, 1), 0.125))
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Build symmetric 3x3 depthwise kernel [C, 1, 3, 3]
        c = self.w_center
        k = self.w_card
        d = self.w_diag
        row0 = torch.cat([d, k, d], dim=-1)
        row1 = torch.cat([k, c, k], dim=-1)
        row2 = torch.cat([d, k, d], dim=-1)
        kernel = torch.cat([row0, row1, row2], dim=-2)  # [C, 1, 3, 3]
        return F.conv2d(x, kernel, padding=1, groups=self.channels)


class HopfBoundaryLift(nn.Module):
    """Lifts board features + exact Dirichlet stability boundary (chi^bc) onto SU(2)^C.

    - Maps 15 spatial channels + 6 global features to Lie-algebra generators omega0 in su(2)^C.
    - Applies exact Dirichlet boundary pinning on provably unflippable discs (stable_P, stable_O)
      when `use_stability_bc=True`, anchoring their spinor orientation and producing a boundary
      stiffness mask `(1 - kappa * chi^bc)` for subsequent evolution stages.
    """

    def __init__(
        self,
        in_channels: int,
        global_dim: int,
        spinor_channels: int,
        use_stability_bc: bool = True,
        use_betti_parity: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.global_dim = global_dim
        self.C = spinor_channels
        self.use_stability_bc = use_stability_bc
        self.use_betti_parity = use_betti_parity

        hidden = max(32, spinor_channels * 4)
        self.lift_net = nn.Sequential(
            nn.Conv2d(in_channels + global_dim, hidden, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hidden, spinor_channels * 3, kernel_size=1),
        )
        # Learnable Dirichlet boundary anchor rotors for Player-stable & Opponent-stable discs
        self.pin_omega_p = nn.Parameter(torch.randn(1, spinor_channels, 1, 1, 3) * 0.5)
        self.pin_omega_o = nn.Parameter(torch.randn(1, spinor_channels, 1, 1, 3) * 0.5)
        self.bc_blend_logit = nn.Parameter(torch.tensor(0.8))
        self.bc_stiffness_logit = nn.Parameter(torch.tensor(0.5))

    def mask_ablation_inputs(
        self, x_spatial: torch.Tensor, x_global: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero out stability BC or Betti-0 parity channels cleanly when ablated."""
        if self.use_stability_bc and self.use_betti_parity:
            return x_spatial, x_global
        xs = x_spatial.clone()
        xg = x_global.clone()
        if not self.use_stability_bc:
            xs[:, 5:7] = 0.0
            xg[:, 4] = 0.0
        if not self.use_betti_parity:
            xs[:, 9:11] = 0.0
            xg[:, 1:3] = 0.0
        return xs, xg

    def forward(
        self, x_spatial: torch.Tensor, x_global: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (psi0 [B, C, 8, 8, 4], stiffness_mask [B, 1, 8, 8, 1], x_masked [B, F, 8, 8], g_masked [B, G])."""
        xs, xg = self.mask_ablation_inputs(x_spatial, x_global)
        B = xs.shape[0]
        g_map = xg.unsqueeze(-1).unsqueeze(-1).expand(B, self.global_dim, 8, 8)
        inp = torch.cat([xs, g_map], dim=1)
        omega0 = self.lift_net(inp)  # [B, 3C, 8, 8]
        omega0 = omega0.view(B, self.C, 3, 8, 8).permute(0, 1, 3, 4, 2).contiguous()
        psi = q_exp(omega0)  # [B, C, 8, 8, 4] on SU(2)^C

        if self.use_stability_bc:
            bc_p = xs[:, 5:6].unsqueeze(-1)  # [B, 1, 8, 8, 1]
            bc_o = xs[:, 6:7].unsqueeze(-1)  # [B, 1, 8, 8, 1]
            bc_any = torch.clamp(bc_p + bc_o, 0.0, 1.0)
            gamma = torch.sigmoid(self.bc_blend_logit)
            q_pin_p = q_exp(self.pin_omega_p)  # [1, C, 1, 1, 4]
            q_pin_o = q_exp(self.pin_omega_o)  # [1, C, 1, 1, 4]
            pin_target = bc_p * q_pin_p + bc_o * q_pin_o
            # Hemisphere-align pin_target to psi so antipodal rotors never cancel to 0 in NLERP!
            # Negating q leaves the Hopf projection pi(q) = q i q_bar strictly invariant.
            dot = (psi * pin_target).sum(dim=-1, keepdim=True)
            pin_aligned = torch.where(dot < 0.0, -pin_target, pin_target)
            psi = q_unit((1.0 - gamma * bc_any) * psi + (gamma * bc_any) * pin_aligned)
            kappa = torch.sigmoid(self.bc_stiffness_logit) * 0.85
            stiffness_mask = 1.0 - kappa * bc_any  # [B, 1, 8, 8, 1]
        else:
            stiffness_mask = torch.ones((B, 1, 8, 8, 1), device=xs.device, dtype=xs.dtype)

        return psi, stiffness_mask, xs, xg


def _build_ray_scan_tables() -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute exact gather indices [4, 8, 64] and valid masks [4, 8, 64, 1] for all 8 Othello rays.

    Steps 0, 1, 2 correspond to Kogge-Stone strides (1, 2, 4); step 3 is the final 1-step
    incoming shift. Ray order: [E, W, S, N, SE, NW, SW, NE] (4 cardinal, 4 diagonal).
    """
    dirs = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1))
    strides = (1, 2, 4, 1)
    idx = torch.zeros((4, 8, 64), dtype=torch.long)
    valid = torch.zeros((4, 8, 64, 1), dtype=torch.float32)
    for s_i, st in enumerate(strides):
        for d_i, (dr, dc) in enumerate(dirs):
            for r in range(8):
                for c in range(8):
                    pr, pc = r - dr * st, c - dc * st
                    sq = r * 8 + c
                    if 0 <= pr < 8 and 0 <= pc < 8:
                        idx[s_i, d_i, sq] = pr * 8 + pc
                        valid[s_i, d_i, sq, 0] = 1.0
                    else:
                        idx[s_i, d_i, sq] = 0
                        valid[s_i, d_i, sq, 0] = 0.0
    return idx, valid


def _build_ring_scan_tables(length: int = 28) -> torch.Tensor:
    """Precompute exact cyclic gather indices [5, 2, 28] for CW (+1) and CCW (-1) perimeter scans."""
    strides = (1, 2, 4, 8, 1)
    dirs = (1, -1)
    idx = torch.zeros((5, 2, length), dtype=torch.long)
    for s_i, st in enumerate(strides):
        for d_i, direction in enumerate(dirs):
            for pos in range(length):
                idx[s_i, d_i, pos] = (pos - direction * st) % length
    return idx


class RayHolonomy(nn.Module):
    """8-ray non-Abelian parallel transport via 3-step associative Kogge-Stone scan.

    Strictly D4-equivariant and fully batched across all 8 rays simultaneously (~8x fewer
    CUDA kernel launches than per-ray loops while remaining mathematically identical):
    - 4 cardinal rays (E, W, N, S) share connection generator parameters.
    - 4 diagonal rays (SE, NW, SW, NE) share connection generator parameters.
    - Outputs symmetric ray sums AND opposite-ray bracketing products (E*W + N*S, SE*NW + SW*NE)
      to capture Othello's exact two-sided ray flanking mechanics.
    """

    def __init__(self, spinor_channels: int, board_channels: int) -> None:
        super().__init__()
        self.C = spinor_channels
        in_dim = spinor_channels * 3 + board_channels
        # Predict (omega [3C], logit_alpha [C]) for cardinal and diagonal ray families
        self.card_gen = nn.Conv2d(in_dim, spinor_channels * 4, kernel_size=1)
        self.diag_gen = nn.Conv2d(in_dim, spinor_channels * 4, kernel_size=1)
        # Initialize transmission alpha around ~0.65 so multi-square rays propagate from step 0
        nn.init.zeros_(self.card_gen.bias)
        nn.init.zeros_(self.diag_gen.bias)
        with torch.no_grad():
            self.card_gen.bias[3::4] = 0.6
            self.diag_gen.bias[3::4] = 0.5
        self.out_channels = spinor_channels * 16  # 4 aggregates (card_sum, card_brk, diag_sum, diag_brk) * 4C

        ray_idx, ray_valid = _build_ray_scan_tables()
        self.register_buffer("ray_idx", ray_idx, persistent=False)        # [4, 8, 64]
        self.register_buffer("ray_valid", ray_valid, persistent=False)    # [4, 8, 64, 1]
        id_q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32).view(1, 1, 1, 1, 4)
        self.register_buffer("id_q", id_q, persistent=False)

    def _split_gen(
        self, raw: torch.Tensor, psi_flat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = raw.shape[0]
        raw = raw.view(B, self.C, 4, 64).permute(0, 1, 3, 2).contiguous()  # [B, C, 64, 4]
        omega = raw[..., :3] * 0.5
        alpha = torch.sigmoid(raw[..., 3:4]) * 0.92  # bounded < 1 for stable associative scan
        link_q = q_exp(omega)
        a = alpha * link_q
        b = (1.0 - alpha) * psi_flat
        return a, b

    def forward(self, psi: torch.Tensor, x_board: torch.Tensor) -> torch.Tensor:
        """Return D4-equivariant ray-holonomy feature map [B, 16*C, 8, 8]."""
        B = psi.shape[0]
        C = self.C
        psi_flat = psi.reshape(B, C, 64, 4)
        n_s2 = hopf_project(psi)  # [B, C, 8, 8, 3]
        feat = torch.cat(
            [n_s2.permute(0, 1, 4, 2, 3).reshape(B, C * 3, 8, 8), x_board], dim=1
        )

        a_c, b_c = self._split_gen(self.card_gen(feat), psi_flat)  # [B, C, 64, 4]
        a_d, b_d = self._split_gen(self.diag_gen(feat), psi_flat)  # [B, C, 64, 4]

        # Batch all 8 rays simultaneously: [B, 8, C, 64, 4]
        A = torch.cat([a_c.unsqueeze(1).expand(B, 4, C, 64, 4), a_d.unsqueeze(1).expand(B, 4, C, 64, 4)], dim=1)
        Bv = torch.cat([b_c.unsqueeze(1).expand(B, 4, C, 64, 4), b_d.unsqueeze(1).expand(B, 4, C, 64, 4)], dim=1)

        id_q = self.id_q.to(dtype=A.dtype)
        for s_i in range(3):
            idx = self.ray_idx[s_i].view(1, 8, 1, 64, 1).expand(B, 8, C, 64, 4)
            val = self.ray_valid[s_i].to(dtype=A.dtype).view(1, 8, 1, 64, 1)
            A_prev = A.gather(3, idx) * val + id_q * (1.0 - val)
            B_prev = Bv.gather(3, idx) * val
            Bv = Bv + q_mul(A, B_prev)
            A = q_mul(A, A_prev)

        # Final 1-step shift for strictly incoming ray holonomy across all 8 rays at once
        idx_in = self.ray_idx[3].view(1, 8, 1, 64, 1).expand(B, 8, C, 64, 4)
        val_in = self.ray_valid[3].to(dtype=Bv.dtype).view(1, 8, 1, 64, 1)
        incoming = Bv.gather(3, idx_in) * val_in

        h = q_rel_holonomy(psi_flat.unsqueeze(1).expand(B, 8, C, 64, 4), incoming)  # [B, 8, C, 64, 4]

        # Strictly D4-equivariant sums and opposite-ray bracketing interactions
        card_sum = h[:, 0:4].mean(dim=1)
        card_brk = 0.5 * (h[:, 0] * h[:, 1] + h[:, 2] * h[:, 3])
        diag_sum = h[:, 4:8].mean(dim=1)
        diag_brk = 0.5 * (h[:, 4] * h[:, 5] + h[:, 6] * h[:, 7])

        stacked = torch.cat([card_sum, card_brk, diag_sum, diag_brk], dim=-1)  # [B, C, 64, 16]
        return stacked.permute(0, 1, 3, 2).reshape(B, self.out_channels, 8, 8)


class ChiralPerimeterInflow(nn.Module):
    """Bidirectional (CW/CCW) 28-square perimeter transport + D4-equivariant bulk-boundary inflow.

    Combines symmetric (polar) perimeter current 0.5*(J_cw + J_ccw) with reflection-invariant
    chiral edge asymmetry |J_cw - J_ccw|, scatters back to the boundary, and diffuses inward
    into adjacent X-squares and interior bulk via an isotropic 3x3 bulk-boundary inflow stencil.
    """

    def __init__(self, spinor_channels: int, board_channels: int) -> None:
        super().__init__()
        self.C = spinor_channels
        in_dim = spinor_channels * 3 + board_channels
        self.ring_gen = nn.Linear(in_dim, spinor_channels * 4)
        nn.init.zeros_(self.ring_gen.bias)
        with torch.no_grad():
            self.ring_gen.bias[3::4] = 0.7
        self.out_channels = spinor_channels * 8  # J_sym (4C) + J_chiral (4C)
        self.inflow_conv = IsotropicConv3x3(self.out_channels)
        self.register_buffer(
            "perim_idx", torch.tensor(PERIM_FLAT_IDX, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "ring_idx", _build_ring_scan_tables(len(PERIM_FLAT_IDX)), persistent=False
        )

    def forward(self, psi: torch.Tensor, x_board: torch.Tensor) -> torch.Tensor:
        """Return D4-equivariant perimeter + bulk-inflow features [B, 8*C, 8, 8]."""
        B = psi.shape[0]
        C = self.C
        n_s2 = hopf_project(psi).permute(0, 1, 4, 2, 3).reshape(B, C * 3, 64)
        xb_flat = x_board.reshape(B, x_board.shape[1], 64)
        feat_flat = torch.cat([n_s2, xb_flat], dim=1)  # [B, F, 64]

        # Extract the 28-square clockwise perimeter ring
        perim_feat = feat_flat[:, :, self.perim_idx].transpose(1, 2)  # [B, 28, F]
        psi_flat = psi.reshape(B, C, 64, 4)
        psi_ring = psi_flat[:, :, self.perim_idx, :]  # [B, C, 28, 4]

        raw = self.ring_gen(perim_feat).view(B, 28, C, 4).permute(0, 2, 1, 3).contiguous()
        omega = raw[..., :3] * 0.5
        alpha = torch.sigmoid(raw[..., 3:4]) * 0.90
        a = alpha * q_exp(omega)
        b = (1.0 - alpha) * psi_ring

        # Batch CW and CCW directions together: [B, 2, C, 28, 4]
        A = a.unsqueeze(1).expand(B, 2, C, 28, 4)
        Bv = b.unsqueeze(1).expand(B, 2, C, 28, 4)
        for s_i in range(4):
            idx = self.ring_idx[s_i].view(1, 2, 1, 28, 1).expand(B, 2, C, 28, 4)
            A_prev = A.gather(3, idx)
            B_prev = Bv.gather(3, idx)
            Bv = Bv + q_mul(A, B_prev)
            A = q_mul(A, A_prev)
        idx_in = self.ring_idx[4].view(1, 2, 1, 28, 1).expand(B, 2, C, 28, 4)
        h_both = q_rel_holonomy(psi_ring.unsqueeze(1).expand(B, 2, C, 28, 4), Bv.gather(3, idx_in))
        h_cw, h_ccw = h_both[:, 0], h_both[:, 1]

        j_sym = 0.5 * (h_cw + h_ccw)  # [B, C, 28, 4]
        diff_f = (h_cw - h_ccw).float()
        j_chiral = torch.sqrt(diff_f.pow(2) + 1e-6).to(psi.dtype)  # reflection-invariant chiral magnitude
        j_ring = torch.cat([j_sym, j_chiral], dim=-1)  # [B, C, 28, 8]
        j_ring = j_ring.permute(0, 1, 3, 2).reshape(B, self.out_channels, 28)

        # Scatter perimeter currents back to 8x8 board and run isotropic bulk-boundary inflow
        grid = torch.zeros((B, self.out_channels, 64), device=psi.device, dtype=psi.dtype)
        grid[:, :, self.perim_idx] = j_ring
        grid_2d = grid.view(B, self.out_channels, 8, 8)
        return self.inflow_conv(grid_2d)


class PlaquetteTwist(nn.Module):
    """Non-Abelian SU(2) Wilson loops W_sq + D4-symmetric Berg-Luscher Skyrmion density q_sq.

    Constructs genuinely curved lattice gauge links via antisymmetric endpoint maps:
        a(u, v) = f(u, v) - f(v, u)  ==>  U(v, u) = exp(-a(u, v)) = conj(U(u, v))
    so every 2x2 plaquette Wilson loop W_sq = U_top * U_right * conj(U_bottom) * conj(U_left)
    has strictly D4-invariant scalar curvature invariants:
        - Wilson / Z2 vortex action: 1 - Re(W_sq) in [0, 2]
        - Non-Abelian curvature norm: ||Im(W_sq)||
        - Exact dual-triangulated Berg-Luscher lattice Skyrmion density: |q_sq|
    """

    def __init__(self, spinor_channels: int, board_channels: int) -> None:
        super().__init__()
        self.C = spinor_channels
        node_dim = spinor_channels * 3 + board_channels
        # Shared link generator f(u, v) = W_u u + W_v v -> antisymmetrized f(u,v) - f(v,u)
        # Note: a pure linear map f(u,v)-f(v,u) would only depend on (u - v), which is flat/exact!
        # Using a nonlinear hidden MLP on concat(u, v) makes a(u, v) = g(u, v) - g(v, u) genuinely curved!
        hidden = max(24, spinor_channels * 3)
        self.link_mlp = nn.Sequential(
            nn.Linear(node_dim * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, spinor_channels * 3, bias=False),
        )
        self.out_channels = spinor_channels * 3  # [1 - Re(W), ||Im(W)||, |q_skyrmion|] per channel

    def _edge_links(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Antisymmetric curved SU(2) link rotor U(u -> v) satisfying U(v -> u) = conj(U(u -> v))."""
        uv = torch.cat([u, v], dim=-1)
        vu = torch.cat([v, u], dim=-1)
        omega = 0.5 * (self.link_mlp(uv) - self.link_mlp(vu))
        omega = omega.view(*u.shape[:-1], self.C, 3)
        return q_exp(omega)  # [..., C, 4]

    @staticmethod
    def _spherical_triangle_area(
        n1: torch.Tensor, n2: torch.Tensor, n3: torch.Tensor
    ) -> torch.Tensor:
        """Exact Van Oosterom-Strackee / Berg-Luscher signed solid angle Omega in [-2*pi, 2*pi]
        on S^2 for spherical triangle (n1, n2, n3). Computed in FP32 for AMP stability.
        """
        n1f, n2f, n3f = n1.float(), n2.float(), n3.float()
        cross = torch.cross(n2f, n3f, dim=-1)
        num = (n1f * cross).sum(dim=-1)
        den = (
            1.0
            + (n1f * n2f).sum(dim=-1)
            + (n2f * n3f).sum(dim=-1)
            + (n3f * n1f).sum(dim=-1)
        )
        # Guard atan2 ONLY at genuine antipodal singularity (num^2 + den^2 -> 0), NOT den == 0!
        singular = (num * num + den * den) < 1e-10
        safe_num = torch.where(singular, torch.zeros_like(num), num)
        safe_den = torch.where(singular, torch.ones_like(den), den)
        return 2.0 * torch.atan2(safe_num, safe_den)

    @staticmethod
    def _scatter_plaquettes_to_vertices(plaq: torch.Tensor) -> torch.Tensor:
        """D4-equivariant scatter from [B, K, 7, 7] plaquettes to [B, K, 8, 8] vertices."""
        # Each square (r, c) averages over its incident plaquettes (1 at corners, 2 at edges, 4 interior)
        padded = F.pad(plaq, (1, 1, 1, 1), mode="constant", value=0.0)  # [B, K, 9, 9]
        # Sum 2x2 windows over padded 9x9 -> exact 8x8 vertex sum
        v_sum = (
            padded[:, :, 0:8, 0:8]
            + padded[:, :, 0:8, 1:9]
            + padded[:, :, 1:9, 0:8]
            + padded[:, :, 1:9, 1:9]
        )
        # Exact incident count matrix: corners=1, edges=2, interior=4
        ones = torch.ones((1, 1, 7, 7), device=plaq.device, dtype=plaq.dtype)
        p_ones = F.pad(ones, (1, 1, 1, 1), mode="constant", value=0.0)
        counts = (
            p_ones[:, :, 0:8, 0:8]
            + p_ones[:, :, 0:8, 1:9]
            + p_ones[:, :, 1:9, 0:8]
            + p_ones[:, :, 1:9, 1:9]
        )
        return v_sum / counts

    def forward(
        self, psi: torch.Tensor, x_board: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns:
        - vertex_curv [B, 3*C, 8, 8]: D4-equivariant plaquette invariants scattered to squares
        - wilson_action [B, C, 7, 7]: 1 - Re(W_sq) in [0, 2] (Z2 vortex detector + F_link energy)
        - skyrmion_abs [B, C, 7, 7]: |q_sq| exact Berg-Luscher topological charge magnitude
        """
        B = psi.shape[0]
        n_s2 = hopf_project(psi)  # [B, C, 8, 8, 3]
        node_s2 = n_s2.permute(0, 2, 3, 1, 4).reshape(B, 8, 8, self.C * 3)
        node_x = x_board.permute(0, 2, 3, 1)  # [B, 8, 8, F]
        node = torch.cat([node_s2, node_x], dim=-1)  # [B, 8, 8, node_dim]

        # Curved SU(2) links on horizontal (8x7) and vertical (7x8) lattice edges
        u_h = self._edge_links(node[:, :, :-1, :], node[:, :, 1:, :])  # [B, 8, 7, C, 4]
        u_v = self._edge_links(node[:, :-1, :, :], node[:, 1:, :, :])  # [B, 7, 8, C, 4]

        # 2x2 plaquette Wilson loop W_sq = U_top * U_right * conj(U_bottom) * conj(U_left)
        u_top = u_h[:, :-1, :, :, :]       # (r, c) -> (r, c+1)
        u_right = u_v[:, :, 1:, :, :]      # (r, c+1) -> (r+1, c+1)
        u_bottom = u_h[:, 1:, :, :, :]     # (r+1, c) -> (r+1, c+1)
        u_left = u_v[:, :, :-1, :, :]      # (r, c) -> (r+1, c)

        W = q_mul(q_mul(u_top, u_right), q_mul(q_conj(u_bottom), q_conj(u_left)))  # [B, 7, 7, C, 4]
        W = W.permute(0, 3, 1, 2, 4).contiguous()  # [B, C, 7, 7, 4]

        wilson_action = 1.0 - W[..., 0]  # [B, C, 7, 7] in [0, 2]
        w_im_f = W[..., 1:].float()
        curv_imag = torch.sqrt((w_im_f * w_im_f).sum(dim=-1) + 1e-6).to(psi.dtype)  # [B, C, 7, 7]

        # Dual-triangulated Berg-Luscher exact Skyrmion density on S^2 (100% D4-invariant |q|)
        # Each triangulation sums two signed solid angles Omega_1 + Omega_2 (total / 4*pi);
        # averaging both diagonals divides by 2 * 4*pi = 8*pi.
        n1 = n_s2[:, :, :-1, :-1, :]  # top-left
        n2 = n_s2[:, :, :-1, 1:, :]   # top-right
        n3 = n_s2[:, :, 1:, 1:, :]    # bottom-right
        n4 = n_s2[:, :, 1:, :-1, :]   # bottom-left

        q_diag1 = self._spherical_triangle_area(n1, n2, n3) + self._spherical_triangle_area(n1, n3, n4)
        q_diag2 = self._spherical_triangle_area(n2, n3, n4) + self._spherical_triangle_area(n2, n4, n1)
        skyrmion_q = (q_diag1 + q_diag2) / (8.0 * torch.pi)  # FP32 [B, C, 7, 7]
        skyrmion_abs = torch.sqrt(skyrmion_q * skyrmion_q + 1e-8).to(psi.dtype)

        plaq_feats = torch.cat([wilson_action, curv_imag, skyrmion_abs], dim=1)  # [B, 3C, 7, 7]
        vertex_curv = self._scatter_plaquettes_to_vertices(plaq_feats)
        return vertex_curv, wilson_action, skyrmion_abs


class AdaptiveZ2Soliton(nn.Module):
    """Criticality-gated Z2 topological soliton refinement branch for hard tactical boards.

    Computes a D4-invariant criticality score from plaquette Wilson vortex density, Skyrmion
    charge, laminar stage disagreement |d^(K) - d^(K-1)|, and global context.
    Produces a soft gate g_z2 in (0, 1) (with optional hard early-exit skip during search)
    and a zero-initialized high-twist Lie-group update weighted by local vortex curvature.
    """

    def __init__(
        self,
        spinor_channels: int,
        board_channels: int,
        global_dim: int,
        hidden_dim: int = 48,
    ) -> None:
        super().__init__()
        self.C = spinor_channels

        # Criticality gate MLP: [mean/max wilson_action (2), mean/max skyrmion (2), stage_disagreement (1), global (6)]
        crit_in = 5 + global_dim
        self.crit_mlp = nn.Sequential(
            nn.Linear(crit_in, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        # Initialize bias around -1.1 so initial activation rate starts near ~25% (hard subset!)
        nn.init.constant_(self.crit_mlp[-1].bias, -1.1)

        # Soliton vortex-weighted cross-ray + local twist refinement
        self.soliton_ray = RayHolonomy(spinor_channels, board_channels)
        in_dim = spinor_channels * 3 + self.soliton_ray.out_channels + spinor_channels * 3 + board_channels
        self.twist_mlp = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, kernel_size=1),
            nn.SiLU(),
            IsotropicConv3x3(hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, spinor_channels * 3, kernel_size=1),
        )
        # Zero-init final twist layer so soliton branch starts as exact identity!
        nn.init.zeros_(self.twist_mlp[-1].weight)
        nn.init.zeros_(self.twist_mlp[-1].bias)

    def compute_gate(
        self,
        wilson_action: torch.Tensor,
        skyrmion_abs: torch.Tensor,
        stage_disagreement: torch.Tensor,
        x_global: torch.Tensor,
    ) -> torch.Tensor:
        """Compute D4-invariant soliton gate g_z2 of shape [B, 1]."""
        w_mean = wilson_action.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(-1)
        w_max = wilson_action.amax(dim=(1, 2, 3)).unsqueeze(-1)
        s_mean = skyrmion_abs.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(-1)
        s_max = skyrmion_abs.amax(dim=(1, 2, 3)).unsqueeze(-1)
        dis = stage_disagreement.abs().view(-1, 1) / 10.0
        crit_feat = torch.cat([w_mean, w_max, s_mean, s_max, dis, x_global], dim=-1)
        return torch.sigmoid(self.crit_mlp(crit_feat))

    def forward(
        self,
        psi: torch.Tensor,
        x_board: torch.Tensor,
        vertex_curv: torch.Tensor,
        wilson_action: torch.Tensor,
        skyrmion_abs: torch.Tensor,
        stage_disagreement: torch.Tensor,
        stiffness_mask: torch.Tensor,
        x_global: torch.Tensor,
        skip_threshold: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Returns (psi_soliton [B, C, 8, 8, 4], gate_z2 [B, 1], active_mask [B] | None).

        Produces the pure un-gated soliton sector state psi_sol so the F_BV multi-sector
        mixture loss cleanly differentiates laminar (r=0) vs soliton (r=1) predictions without
        O(g^2) triple-gating collapse. During eval with `skip_threshold`, executes ONLY on
        per-board active samples so batch composition never alters individual predictions.
        """
        gate = self.compute_gate(wilson_action, skyrmion_abs, stage_disagreement, x_global)

        # Per-board deterministic active-sample filtering during inference
        if skip_threshold is not None and not self.training:
            active = gate.squeeze(-1) >= skip_threshold
            if not bool(active.any().item()):
                return psi, gate, active
            if not bool(active.all().item()):
                psi_act = psi[active]
                xb_act = x_board[active]
                vc_act = vertex_curv[active]
                sm_act = stiffness_mask[active]
                ba = psi_act.shape[0]
                n_s2_a = hopf_project(psi_act).permute(0, 1, 4, 2, 3).reshape(ba, self.C * 3, 8, 8)
                ray_a = self.soliton_ray(psi_act, xb_act)
                d_omega_a = self.twist_mlp(torch.cat([n_s2_a, ray_a, vc_act, xb_act], dim=1))
                d_omega_a = d_omega_a.view(ba, self.C, 3, 8, 8).permute(0, 1, 3, 4, 2).contiguous()
                psi_sol_a = q_mul(q_exp(d_omega_a * sm_act), psi_act)
                psi_sol = psi.clone()
                psi_sol[active] = psi_sol_a
                return psi_sol, gate, active

        B = psi.shape[0]
        n_s2 = hopf_project(psi).permute(0, 1, 4, 2, 3).reshape(B, self.C * 3, 8, 8)
        ray_feat = self.soliton_ray(psi, x_board)

        inp = torch.cat([n_s2, ray_feat, vertex_curv, x_board], dim=1)
        d_omega = self.twist_mlp(inp)  # [B, 3C, 8, 8]
        d_omega = d_omega.view(B, self.C, 3, 8, 8).permute(0, 1, 3, 4, 2).contiguous()

        # Pure un-gated soliton evolution modulated only by Dirichlet boundary stiffness
        psi_sol = q_mul(q_exp(d_omega * stiffness_mask), psi)
        return psi_sol, gate, None
