"""Looped Complex (omega, gamma) Spinor Transformer block with exact D4 equivariance.

Implements a weight-tied, continuous-time-derived Schwinger-Keldysh spinor loop uniting:
- Isometric Cayley-Dickson lift from unit SU(2)^C quaternions to C two-component complex
  spinors Psi in C^{2C} (retaining both dynamical radial amplitude r = ||Psi|| and phase).
- Exact closed-form Stuart-Landau local propagator Phi_SL(Psi; gamma_eff, omega, beta) with
  Woinowsky-Krieger nonlocal cohesive restorative stiffening (breaking Derrick's 2D
  instability and removing any need for ad-hoc LayerNorm/RMSNorm).
- Strictly D4-invariant relative complex (omega, gamma) propagator P_{h,uv} = exp(-gamma + i*theta)
  driving phase-coherent Hermitian CTC attention (supporting both constructive and active
  destructive phase interference while guaranteeing contraction sum_v |A_{uv}| <= 1).
- Strictly D4-equivariant complex CGLE diffusive-dispersive Laplacian (D_r + i*D_i) nabla^2 Psi.
- Zero-initialized Lie-group SU(2)^C interface preserving exact Keldysh-GBDT stage identity
  and exact unit-rotor preservation under FP32, BF16, and FP16 AMP.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .operators import IsotropicConv3x3
from .quaternion import q_exp, q_mul


def _phi1_nonpos(z: torch.Tensor) -> torch.Tensor:
    """Exact FP32-safe phi_1(z) = (exp(z) - 1) / z for z <= 0 (always in (0, 1], never overflows).

    Uses double-where 4th-order Taylor expansion near z == 0 so forward and backward
    are exact and strictly NaN-free under FP32, BF16, and FP16 AMP.
    """
    zc = z.float()
    small = zc.abs() < 1e-3
    safe_z = torch.where(small, -torch.ones_like(zc), zc)
    taylor = 1.0 + zc * (0.5 + zc * ((1.0 / 6.0) + zc * (1.0 / 24.0)))
    exact = torch.expm1(safe_z) / safe_z
    return torch.where(small, taylor, exact)


def stuart_landau_step(
    psi_re: torch.Tensor,
    psi_im: torch.Tensor,
    gamma: torch.Tensor,
    omega: torch.Tensor,
    beta: torch.Tensor,
    dt: float = 0.5,
    beta_nl: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact closed-form Stuart-Landau spinor propagator with optional nonlocal cohesion.

    Solves dPsi/dt = (-(gamma + beta_nl * mean(rho)) + i*omega - beta*rho) * Psi
    analytically over step dt, where rho = ||Psi||_{C^2}^2 is the SU(2)-invariant
    two-component spinor density.

    Uses the overflow-free sign-split identity in u = 2 * gamma_eff * dt so every
    exponential argument is strictly <= 0 for ALL gamma_eff in (-inf, +inf):
      - u >= 0 (damped):        exp(-u/2) / sqrt(1 + 2*beta*dt*phi1(-u)*rho)
      - u <  0 (supercritical): 1 / sqrt(exp(u) + 2*beta*dt*phi1(u)*rho)

    Args:
        psi_re, psi_im: [B, C, 2, H, W] real and imaginary parts of C complex 2-spinors.
        gamma, omega, beta: [B, C, 1, H, W] local damping (real), frequency (real),
            and cubic saturation (strictly positive).
        dt: integration step size > 0.
        beta_nl: optional [1, C, 1, 1, 1] nonnegative Woinowsky-Krieger nonlocal cohesive
            stiffening coefficient coupled to D4-invariant global mean density rho_bar.

    Returns:
        (out_re, out_im) of shape [B, C, 2, H, W] in the input dtype.
    """
    orig_dtype = psi_re.dtype
    pr = psi_re.float()
    pi = psi_im.float()
    gf = gamma.float()
    wf = omega.float()
    bf = beta.float().clamp(min=1e-4)

    # Exact SU(2)-invariant spinor density rho = |z_1|^2 + |z_2|^2
    rho = (pr * pr + pi * pi).sum(dim=2, keepdim=True)  # [B, C, 1, H, W]

    if beta_nl is not None:
        # Strictly D4-invariant global mean density (Woinowsky-Krieger cohesive stiffening)
        rho_bar = rho.mean(dim=(3, 4), keepdim=True)
        gamma_eff = gf + beta_nl.float() * rho_bar
    else:
        gamma_eff = gf

    u = 2.0 * gamma_eff * dt
    pos = u >= 0.0
    neg_abs_u = -u.abs()  # strictly <= 0 everywhere -> exp(neg_abs_u) in (0, 1] always!
    phi_val = _phi1_nonpos(neg_abs_u)  # strictly in (0, 1] everywhere
    sat_term = (2.0 * bf * dt * phi_val * rho).clamp(min=0.0)

    scale_damped = torch.exp(0.5 * neg_abs_u) / torch.sqrt(1.0 + sat_term)
    scale_gain = torch.rsqrt((torch.exp(neg_abs_u) + sat_term).clamp(min=1e-12))
    scale = torch.where(pos, scale_damped, scale_gain)

    phase = wf * dt
    cos_p = torch.cos(phase)
    sin_p = torch.sin(phase)

    out_re = scale * (cos_p * pr - sin_p * pi)
    out_im = scale * (sin_p * pr + cos_p * pi)
    return out_re.to(orig_dtype), out_im.to(orig_dtype)


def build_d4_relative_geometry(board_size: int, device: torch.device | None = None) -> torch.Tensor:
    """Build exact [6, N, N] (N = board_size^2) strictly D4-invariant pairwise geometry.

    Every feature depends solely on the unordered multiset {|dr|, |dc|}, guaranteeing
    phi_rel(g(u), g(v)) == phi_rel(u, v) for all 8 elements g in D4:
      0: d2           = sqrt(dr^2 + dc^2) / (sqrt(2) * (S - 1))     [>= 0, 0 on diag]
      1: d1           = (|dr| + |dc|) / (2 * (S - 1))               [>= 0, 0 on diag]
      2: d_inf_offray = (1 - card - diag) * max(|dr|, |dc|) / (S-1) [>= 0, 0 on diag]
      3: delta_card   = 1[(dr == 0 or dc == 0) and u != v]
      4: delta_diag   = 1[(|dr| == |dc|) and u != v]
      5: delta_keima  = 1[{|dr|, |dc|} == {1, 2}]
    """
    S = board_size
    if S < 2:
        raise ValueError(f"board_size must be >= 2, got {S}.")
    coords = torch.arange(S, device=device, dtype=torch.float32)
    rr, cc = torch.meshgrid(coords, coords, indexing="ij")
    r_flat = rr.reshape(-1)  # [N]
    c_flat = cc.reshape(-1)  # [N]

    adr = (r_flat[:, None] - r_flat[None, :]).abs()
    adc = (c_flat[:, None] - c_flat[None, :]).abs()
    denom = float(S - 1)

    not_self = (adr + adc) > 0.5
    d2 = torch.sqrt(adr * adr + adc * adc) / (math.sqrt(2.0) * denom)
    d1 = (adr + adc) / (2.0 * denom)
    d_inf = torch.maximum(adr, adc) / denom

    delta_card = (((adr < 0.5) | (adc < 0.5)) & not_self).float()
    delta_diag = (((adr - adc).abs() < 0.5) & not_self).float()
    delta_keima = (
        (((adr - 1.0).abs() < 0.5) & ((adc - 2.0).abs() < 0.5))
        | (((adr - 2.0).abs() < 0.5) & ((adc - 1.0).abs() < 0.5))
    ).float()
    d_inf_offray = (1.0 - delta_card - delta_diag).clamp(min=0.0) * d_inf

    return torch.stack([d2, d1, d_inf_offray, delta_card, delta_diag, delta_keima], dim=0)


class _ComplexConv1x1(nn.Module):
    """Exact pointwise complex linear map (W_r + i W_i)(x_r + i x_i) on [B, D, H, W]."""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = True) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.re = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)
        self.im = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)
        # Complex Glorot scaling (variance split cleanly across Re and Im)
        scale = 1.0 / math.sqrt(2.0 * in_channels)
        nn.init.normal_(self.re.weight, mean=0.0, std=scale)
        nn.init.normal_(self.im.weight, mean=0.0, std=scale)
        if bias:
            nn.init.zeros_(self.re.bias)
            nn.init.zeros_(self.im.bias)

    def forward(
        self, x_re: torch.Tensor, x_im: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out_re = self.re(x_re) - self.im(x_im)
        out_im = self.re(x_im) + self.im(x_re)
        return out_re, out_im


class _ComplexIsotropicDiff3x3(nn.Module):
    """Strictly D4-equivariant complex CGLE diffusive-dispersive stencil (D_r + i D_i) nabla^2."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.diff_re = IsotropicConv3x3(channels)
        self.diff_im = IsotropicConv3x3(channels)
        # Initialize as mild zero-sum Laplacian diffusion (Re) + tiny dispersion (Im)
        with torch.no_grad():
            self.diff_re.w_center.fill_(-0.04)
            self.diff_re.w_card.fill_(0.008)
            self.diff_re.w_diag.fill_(0.002)
            self.diff_im.w_center.fill_(-0.01)
            self.diff_im.w_card.fill_(0.002)
            self.diff_im.w_diag.fill_(0.0005)

    def forward(
        self, x_re: torch.Tensor, x_im: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out_re = self.diff_re(x_re) - self.diff_im(x_im)
        out_im = self.diff_re(x_im) + self.diff_im(x_re)
        return out_re, out_im


class ComplexOmegaGammaSpinorLoop(nn.Module):
    """Strictly D4-equivariant weight-tied Looped Complex (omega, gamma) Spinor Transformer.

    Interfaces cleanly with `HopfOthelloNet` (takes `psi [B, C, H, W, 4]` on SU(2)^C,
    `x_board [B, F, H, W]`, optional `stiffness_mask [B, 1, H, W, 1]`, and returns
    updated unit rotors `psi_out [B, C, H, W, 4]` on SU(2)^C) while remaining fully
    board-size agnostic across any square lattice (Othello 8x8, Go 9x9, Go 19x19).
    """

    def __init__(
        self,
        spinor_channels: int = 8,
        board_channels: int = 15,
        num_loops: int = 4,
        num_heads: int = 4,
        dt: float = 0.5,
        board_size: int = 8,
        gamma_max: float = 1.5,
        beta_min: float = 0.05,
        enable_nonlocal_cohesion: bool = True,
    ) -> None:
        super().__init__()
        if spinor_channels < 1:
            raise ValueError(f"spinor_channels must be >= 1, got {spinor_channels}.")
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}.")
        complex_channels = 2 * spinor_channels  # exact H^C ~= C^{2C} bijection
        if complex_channels % num_heads != 0:
            raise ValueError(
                f"2 * spinor_channels ({complex_channels}) must be divisible by "
                f"num_heads ({num_heads})."
            )

        self.C = spinor_channels
        self.D_c = complex_channels
        self.board_channels = board_channels
        self.num_loops = num_loops
        self.num_heads = num_heads
        self.head_dim = complex_channels // num_heads
        self.dt = float(dt)
        self.default_board_size = board_size
        self.gamma_max = float(gamma_max)
        self.beta_min = float(beta_min)
        self.enable_nonlocal_cohesion = enable_nonlocal_cohesion

        # 1. External sensory / board drive I^{ext} = I_r + i I_i (computed once outside loop)
        self.board_drive = nn.Conv2d(board_channels, 2 * complex_channels, kernel_size=1)
        nn.init.normal_(self.board_drive.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.board_drive.bias)

        # 2. Local complex oscillator (gamma_x, omega_x, beta_x) per C^2 spinor
        self.local_osc_net = nn.Conv2d(spinor_channels + board_channels, 3 * spinor_channels, kernel_size=1)
        nn.init.normal_(self.local_osc_net.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.local_osc_net.bias)

        # Multi-band base frequencies (theta-to-gamma spectrum) & near-critical damping
        self.base_gamma = nn.Parameter(torch.linspace(0.02, 0.15, spinor_channels).view(1, spinor_channels, 1, 1, 1))
        self.base_omega = nn.Parameter(torch.linspace(0.20, 2.40, spinor_channels).view(1, spinor_channels, 1, 1, 1))
        self.base_beta_raw = nn.Parameter(torch.full((1, spinor_channels, 1, 1, 1), -0.5))
        if enable_nonlocal_cohesion:
            self.beta_nl_raw = nn.Parameter(torch.full((1, spinor_channels, 1, 1, 1), -2.0))
        else:
            self.register_parameter("beta_nl_raw", None)

        # 3. Weight-tied Complex (omega, gamma) Phase-Coherent CTC Spinor Attention
        self.q_proj = _ComplexConv1x1(complex_channels, complex_channels, bias=False)
        self.k_proj = _ComplexConv1x1(complex_channels, complex_channels, bias=False)
        self.v_proj = _ComplexConv1x1(complex_channels, complex_channels, bias=False)
        self.o_proj = _ComplexConv1x1(complex_channels, complex_channels, bias=True)

        # D4-invariant relative propagator parameters: 3 non-negative damping coeffs, 5 phase freqs
        self.rel_gamma_raw = nn.Parameter(torch.linspace(-1.0, 0.5, num_heads).view(num_heads, 1).repeat(1, 3))
        self.rel_omega = nn.Parameter(torch.linspace(0.25, 2.0, num_heads).view(num_heads, 1).repeat(1, 5) * 0.5)
        self.log_tau = nn.Parameter(torch.zeros(num_heads, 1, 1))

        # 4. Complex CGLE diffusive-dispersive Laplacian
        self.cgle_diff = _ComplexIsotropicDiff3x3(complex_channels)

        # 5. Zero-initialized Keldysh-compatible readout back to su(2)^C
        self.out_lie_proj = nn.Conv2d(2 * complex_channels + spinor_channels, 3 * spinor_channels, kernel_size=1)
        nn.init.zeros_(self.out_lie_proj.weight)
        nn.init.zeros_(self.out_lie_proj.bias)

        # Cached D4-invariant pairwise geometry buffer for default board size
        self.register_buffer(
            "rel_geom_default",
            build_d4_relative_geometry(board_size),
            persistent=False,
        )

    def _get_rel_geom(self, board_size: int, device: torch.device) -> torch.Tensor:
        if board_size == self.default_board_size:
            return self.rel_geom_default.to(device=device)
        return build_d4_relative_geometry(board_size, device=device)

    def _compute_relative_propagator(
        self, board_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute strictly D4-invariant complex propagator P_{h,uv} = exp(-gamma + i*theta).

        Always evaluated in FP32 for exact trigonometric/exponential stability.
        Returns (P_re, P_im, cos_theta, sin_theta), each of shape [1, H, N, N] (FP32).
        """
        geom = self._get_rel_geom(board_size, device=device)  # [6, N, N] FP32
        # Damping features: [d2, d1, d_inf_offray] (all >= 0, zero on diagonal)
        g_coeff = F.softplus(self.rel_gamma_raw.float())  # [H, 3] >= 0
        gamma_uv = torch.einsum("hk,kij->hij", g_coeff, geom[:3])  # [H, N, N] >= 0

        # Phase features: [d2, d1, delta_card, delta_diag, delta_keima]
        phase_feats = torch.cat([geom[:2], geom[3:]], dim=0)  # [5, N, N]
        theta_uv = torch.einsum("hk,kij->hij", self.rel_omega.float(), phase_feats)  # [H, N, N]

        decay = torch.exp((-gamma_uv).clamp(-15.0, 0.0))
        cos_t = torch.cos(theta_uv)
        sin_t = torch.sin(theta_uv)
        p_re = decay * cos_t
        p_im = decay * sin_t
        return (
            p_re.unsqueeze(0),
            p_im.unsqueeze(0),
            cos_t.unsqueeze(0),
            sin_t.unsqueeze(0),
        )

    def _complex_ctc_attention(
        self,
        psi_re: torch.Tensor,
        psi_im: torch.Tensor,
        p_re: torch.Tensor,
        p_im: torch.Tensor,
        cos_t: torch.Tensor,
        sin_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gauge-covariant phase-coherent Complex (omega, gamma) CTC Spinor Attention.

        Computes:
            Z_{h,uv} = (1 / sqrt(d_h)) * Q_{h,u}^dagger * P_{h,uv} * K_{h,v}
            A_{h,uv} = softmax_v(|Z_{h,uv}| / tau_h) * (Z_{h,uv} / sqrt(|Z_{h,uv}|^2 + eps^2))
            M_{h,u}  = sum_v (A_{h,uv} * exp(i * theta_{h,uv})) * V_{h,v}

        Returns (msg_re, msg_im, neg_real_fraction).
        """
        B, D_c, H_sz, W_sz = psi_re.shape
        N = H_sz * W_sz
        n_heads = self.num_heads
        d_h = self.head_dim
        orig_dtype = psi_re.dtype

        q_re, q_im = self.q_proj(psi_re, psi_im)
        k_re, k_im = self.k_proj(psi_re, psi_im)
        v_re, v_im = self.v_proj(psi_re, psi_im)

        # Reshape to [B, H, N, d_h]
        def _split_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, n_heads, d_h, N).transpose(2, 3).contiguous()

        qh_r, qh_i = _split_heads(q_re).float(), _split_heads(q_im).float()
        kh_r, kh_i = _split_heads(k_re).float(), _split_heads(k_im).float()
        vh_r, vh_i = _split_heads(v_re).float(), _split_heads(v_im).float()

        # Exact Hermitian inner product S_{uv} = (1 / sqrt(d_h)) sum_m conj(Q_{u,m}) * K_{v,m}
        # conj(a + i b) * (c + i d) = (a c + b d) + i (a d - b c)
        inv_sqrt_d = 1.0 / math.sqrt(float(d_h))
        s_re = (torch.matmul(qh_r, kh_r.transpose(-2, -1)) + torch.matmul(qh_i, kh_i.transpose(-2, -1))) * inv_sqrt_d
        s_im = (torch.matmul(qh_r, kh_i.transpose(-2, -1)) - torch.matmul(qh_i, kh_r.transpose(-2, -1))) * inv_sqrt_d

        # Propagated complex coherence Z_{uv} = P_{uv} * S_{uv}
        z_re = p_re * s_re - p_im * s_im
        z_im = p_re * s_im + p_im * s_re

        # Phase-preserving CTC coherence weight A_{uv} = w_{uv} * (Z_{uv} / sqrt(|Z|^2 + eps^2))
        z_mag = torch.sqrt(z_re * z_re + z_im * z_im + 1e-6)
        tau = torch.exp(self.log_tau.float().clamp(-2.0, 2.0)).unsqueeze(0)  # [1, H, 1, 1]
        w_mag = F.softmax(z_mag / tau, dim=-1)  # [B, H, N, N], sums to 1

        # Unit phase direction in complex disk D (0 at Z=0, +1 in-phase, -1 anti-phase!)
        a_re = w_mag * (z_re / z_mag)
        a_im = w_mag * (z_im / z_mag)

        # Diagnostic: fraction of coherence mass exhibiting destructive (negative-real) phase
        with torch.no_grad():
            neg_real_frac = (a_re < 0.0).float().mean()

        # Fuse phase transport exp(i * theta_{uv}) into effective attention kernel A_eff = A * exp(i*theta)
        aeff_re = a_re * cos_t - a_im * sin_t
        aeff_im = a_re * sin_t + a_im * cos_t

        # Complex message aggregation M_u = sum_v A_eff_{uv} * V_v
        m_re = torch.matmul(aeff_re, vh_r) - torch.matmul(aeff_im, vh_i)
        m_im = torch.matmul(aeff_re, vh_i) + torch.matmul(aeff_im, vh_r)

        # Merge heads back to [B, D_c, H_sz, W_sz]
        m_re = m_re.transpose(2, 3).contiguous().view(B, D_c, H_sz, W_sz).to(orig_dtype)
        m_im = m_im.transpose(2, 3).contiguous().view(B, D_c, H_sz, W_sz).to(orig_dtype)

        out_re, out_im = self.o_proj(m_re, m_im)
        return out_re, out_im, neg_real_frac

    def forward(
        self,
        psi: torch.Tensor,
        x_board: torch.Tensor,
        stiffness_mask: torch.Tensor | None = None,
        num_loops: int | None = None,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, object]]:
        """Run T weight-tied Complex (omega, gamma) Spinor Loop iterations.

        Args:
            psi: [B, C, H, W, 4] unit spinors on SU(2)^C (H == W).
            x_board: [B, F, H, W] D4-equivariant spatial board features.
            stiffness_mask: optional [B, 1, H, W, 1] Dirichlet boundary stiffness (1 - kappa * chi^bc).
            num_loops: optional override for loop iterations T (enables adaptive compute depth!).
            return_diagnostics: if True, returns (psi_out, diagnostics_dict).

        Returns:
            psi_out [B, C, H, W, 4] on SU(2)^C (or tuple with diagnostics dict).
        """
        B, C, H_sz, W_sz, Q = psi.shape
        if H_sz != W_sz:
            raise ValueError(f"Expected square board H == W, got ({H_sz}, {W_sz}).")
        if C != self.C or Q != 4:
            raise ValueError(f"Expected psi shape [B, {self.C}, H, W, 4], got {tuple(psi.shape)}.")

        T = self.num_loops if num_loops is None else int(num_loops)
        orig_dtype = psi.dtype

        if stiffness_mask is None:
            stiff_5d = torch.ones((B, 1, H_sz, W_sz, 1), device=psi.device, dtype=orig_dtype)
        else:
            stiff_5d = stiffness_mask
        stiff_4d = stiff_5d.squeeze(-1)  # [B, 1, H, W]

        # Exact isometric Cayley-Dickson lift H^C -> C^{2C}: (w, x, y, z) -> ((w + i x), (y + i z))
        pw, px, py, pz = psi.unbind(dim=-1)  # each [B, C, H, W]
        cur_re = torch.stack([pw, py], dim=2).reshape(B, self.D_c, H_sz, W_sz)
        cur_im = torch.stack([px, pz], dim=2).reshape(B, self.D_c, H_sz, W_sz)

        # Compute external sensory drive & D4-invariant relative propagator ONCE outside loop
        drive = self.board_drive(x_board)
        drive_re, drive_im = drive.chunk(2, dim=1)  # each [B, D_c, H, W]
        p_re, p_im, cos_t, sin_t = self._compute_relative_propagator(H_sz, device=psi.device)

        beta_nl = (
            F.softplus(self.beta_nl_raw) if self.beta_nl_raw is not None else None
        )

        traj_re: list[torch.Tensor] = [cur_re] if return_diagnostics else []
        traj_im: list[torch.Tensor] = [cur_im] if return_diagnostics else []
        neg_fracs: list[torch.Tensor] = []
        last_gamma = self.base_gamma
        last_omega = self.base_omega

        for _ in range(T):
            # View as C two-component complex spinors [B, C, 2, H, W]
            sp_re = cur_re.view(B, C, 2, H_sz, W_sz)
            sp_im = cur_im.view(B, C, 2, H_sz, W_sz)

            # SU(2)-invariant spinor amplitude r_x = sqrt(|z_1|^2 + |z_2|^2 + eps)
            rho = (sp_re.float().pow(2) + sp_im.float().pow(2)).sum(dim=2)  # [B, C, H, W]
            amp = torch.sqrt(rho + 1e-6).to(orig_dtype)

            # State-dependent local (gamma_x, omega_x, beta_x) per C^2 spinor
            osc_raw = self.local_osc_net(torch.cat([amp, x_board], dim=1))
            dg, dw, db = osc_raw.chunk(3, dim=1)  # each [B, C, H, W]
            gamma_x = self.gamma_max * torch.tanh(
                (self.base_gamma + dg.unsqueeze(2)) / self.gamma_max
            )
            omega_x = self.base_omega + dw.unsqueeze(2)
            beta_x = F.softplus(self.base_beta_raw + db.unsqueeze(2)) + self.beta_min
            last_gamma, last_omega = gamma_x, omega_x

            # Step A: Exact closed-form Stuart-Landau + Woinowsky-Krieger cohesive propagation
            loc_re, loc_im = stuart_landau_step(
                sp_re, sp_im, gamma_x, omega_x, beta_x, dt=self.dt, beta_nl=beta_nl
            )
            loc_re_flat = loc_re.reshape(B, self.D_c, H_sz, W_sz)
            loc_im_flat = loc_im.reshape(B, self.D_c, H_sz, W_sz)

            # Step B: Phase-coherent Complex (omega, gamma) CTC Spinor Attention + CGLE Laplacian
            attn_re, attn_im, neg_frac = self._complex_ctc_attention(
                loc_re_flat, loc_im_flat, p_re, p_im, cos_t, sin_t
            )
            if return_diagnostics:
                neg_fracs.append(neg_frac)
            diff_re, diff_im = self.cgle_diff(loc_re_flat, loc_im_flat)

            # Dirichlet-stiffness-modulated loop update
            step_scale = self.dt * stiff_4d
            cur_re = loc_re_flat + step_scale * (attn_re + diff_re + drive_re)
            cur_im = loc_im_flat + step_scale * (attn_im + diff_im + drive_im)

            if return_diagnostics:
                traj_re.append(cur_re)
                traj_im.append(cur_im)

        # Extract D4-equivariant real + amplitude observables and apply zero-init SU(2)^C update
        final_sp_re = cur_re.view(B, C, 2, H_sz, W_sz)
        final_sp_im = cur_im.view(B, C, 2, H_sz, W_sz)
        final_amp = torch.sqrt(
            (final_sp_re.float().pow(2) + final_sp_im.float().pow(2)).sum(dim=2) + 1e-6
        ).to(orig_dtype)  # [B, C, H, W]

        readout_in = torch.cat([cur_re, cur_im, final_amp], dim=1)  # [B, 2*D_c + C, H, W]
        d_omega = self.out_lie_proj(readout_in)  # [B, 3C, H, W]
        d_omega = d_omega.view(B, C, 3, H_sz, W_sz).permute(0, 1, 3, 4, 2).contiguous()
        d_omega = d_omega * stiff_5d
        psi_out = q_mul(q_exp(d_omega), psi)

        if not return_diagnostics:
            return psi_out

        diag: dict[str, object] = {
            "trajectory_psi_re": traj_re,
            "trajectory_psi_im": traj_im,
            "mean_amplitude": final_amp.mean().detach(),
            "max_amplitude": final_amp.max().detach(),
            "coherence_neg_real_fraction": (
                torch.stack(neg_fracs).mean().detach()
                if neg_fracs
                else torch.zeros((), device=psi.device)
            ),
            "gamma_mean": last_gamma.mean().detach(),
            "omega_abs_mean": last_omega.abs().mean().detach(),
        }
        return psi_out, diag

    def analytical_macs(
        self,
        board_size: int | None = None,
        num_loops: int | None = None,
    ) -> dict[str, int]:
        """Exact analytical real MAC breakdown matching `othello_hopf.bench.profiler`.

        Counts every real multiply-accumulate honestly:
        - 1 complex multiply = 4 real MACs (all Conv2d inside _ComplexConv1x1 counted).
        - 1 quaternion Hamilton product (q_mul) = 16 real MACs; q_exp = 10 real MACs.
        - Complex QK^dagger and A_eff V matmuls = 4 * H * V^2 * d_h real MACs each.
        - Complex propagator P_{h,uv} * S_{h,uv} + CTC phase normalization + A*exp(i*theta)
          = 12 * H * V^2 real MACs per loop step.
        """
        S = self.default_board_size if board_size is None else int(board_size)
        T = self.num_loops if num_loops is None else int(num_loops)
        V = S * S
        C = self.C
        D_c = self.D_c
        F_in = self.board_channels
        H = self.num_heads
        d_h = self.head_dim

        # One-time Conv2d MACs (outside loop): board_drive + out_lie_proj
        one_time_conv = V * F_in * (2 * D_c) + V * (2 * D_c + C) * (3 * C)
        # One-time physics MACs: relative propagator (3+5=8 per head*V^2) + q_exp(10) + q_mul(16) + final_amp(4)
        one_time_phys = 8 * H * V * V + V * C * (10 + 16 + 4)

        # Per-loop Conv2d MACs:
        #   - local_osc_net: V * (C + F_in) * (3 * C)
        #   - q, k, v, o _ComplexConv1x1: 4 modules * 4 real convs * V * D_c^2 = 16 * V * D_c^2
        per_loop_conv = V * (C + F_in) * (3 * C) + 16 * V * D_c * D_c

        # Per-loop physics MACs:
        #   - Complex QK^dagger matmul: 4 * H * V^2 * d_h
        #   - Complex P*S (4) + CTC phase norm (4) + A*exp(i*theta) (4) = 12 * H * V^2
        #   - Complex A_eff V matmul: 4 * H * V^2 * d_h
        #   - Complex CGLE IsotropicConv3x3: 4 real depthwise 3x3 convs = 36 * V * D_c
        #   - Closed-form Stuart-Landau + spinor density rho + rotation = 14 * V * D_c
        per_loop_phys = (
            8 * H * V * V * d_h
            + 12 * H * V * V
            + 36 * V * D_c
            + 14 * V * D_c
        )

        module_macs = one_time_conv + T * per_loop_conv
        physics_op_macs = one_time_phys + T * per_loop_phys
        total_macs = module_macs + physics_op_macs
        params = sum(p.numel() for p in self.parameters())

        return {
            "params": int(params),
            "module_macs": int(module_macs),
            "physics_op_macs": int(physics_op_macs),
            "one_time_macs": int(one_time_conv + one_time_phys),
            "per_loop_macs": int(per_loop_conv + per_loop_phys),
            "total_macs": int(total_macs),
        }
