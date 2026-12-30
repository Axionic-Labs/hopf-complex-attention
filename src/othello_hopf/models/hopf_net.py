"""HopfOthelloNet: Zero-init Keldysh-GBDT spinor evolution + 15-leaf PhaseTreeHead + Adaptive Z2 Solitons."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..game.features import GLOBAL_FEATURES, SPATIAL_CHANNELS
from ..physics.operators import (
    AdaptiveZ2Soliton,
    ChiralPerimeterInflow,
    HopfBoundaryLift,
    IsotropicConv3x3,
    PlaquetteTwist,
    RayHolonomy,
)
from ..physics.quaternion import hopf_project, q_exp, q_mul
from ..physics.spinor_loop import ComplexOmegaGammaSpinorLoop


@dataclass
class HopfConfig:
    """Configuration & operator ablation switches for HopfOthelloNet."""

    spinor_channels: int = 8
    num_stages: int = 4
    stage_hidden: int = 48
    num_phase_leaves: int = 15
    phase_head_hidden: int = 48
    in_channels: int = SPATIAL_CHANNELS
    global_dim: int = GLOBAL_FEATURES

    # First-principles operator & input ablation toggles (Phase 1 accuracy-per-MAC tests)
    use_ray_holonomy: bool = True
    use_chiral_perimeter: bool = True
    use_plaquette_twist: bool = True
    use_z2_soliton: bool = True
    use_stability_bc: bool = True
    use_betti_parity: bool = True
    use_keldysh_ladder: bool = True

    # v4 Brain-Lagrangian Looped Complex (omega, gamma) Spinor Transformer stage
    use_spinor_loop: bool = False
    spinor_loops: int = 4
    spinor_heads: int = 4
    spinor_dt: float = 0.5

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class HopfOutput:
    """Structured multi-stage output supporting Keldysh-MPC early exit and F_BV training."""

    disc_diff: torch.Tensor                # Final continuous disc differential [B] (clamped at eval)
    wdl_logits: torch.Tensor               # Final WDL logits [B, 3] (Loss, Draw, Win)
    policy_logits: torch.Tensor            # Final policy logits [B, 65] (64 squares + pass)
    stage_disc_diffs: list[torch.Tensor]   # [v^(0), v^(1), ..., v^(K), (optional v^(Z2))]
    stage_wdl_logits: list[torch.Tensor]   # Matching WDL logits per stage
    stage_policy_logits: list[torch.Tensor]
    gate_z2: torch.Tensor                  # Soliton criticality gate [B, 1]
    link_energy: torch.Tensor              # Scalar mean Wilson link action F_link
    laminar_disc_diff: torch.Tensor        # v^(K) before Z2 soliton correction [B]
    soliton_disc_diff: torch.Tensor        # Pure un-gated soliton sector v^(K) + delta_z2 [B]
    is_keldysh_ladder: bool = True         # True when stage_disc_diffs are additive residuals


class PhaseTreeHead(nn.Module):
    """15-leaf phase-routed D4-invariant readout (1 leaf per 4 empties) + D4-equivariant policy.

    Pools Hopf-projected S^2 spinor fields over 5 D4-invariant Othello geometric zones
    (global, corners, C/X danger squares, perimeter edges, interior bulk) so the value readout
    is strictly D4-invariant while policy logits are strictly D4-equivariant.
    """

    def __init__(
        self,
        spinor_channels: int,
        global_dim: int,
        num_phases: int = 15,
        hidden_dim: int = 48,
        zero_init: bool = False,
        include_policy: bool = True,
    ) -> None:
        super().__init__()
        self.C = spinor_channels
        self.num_phases = num_phases
        self.include_policy = include_policy

        # 6 D4-invariant zone pools of Hopf S^2 field (3C each: global, corners, C, X, edge, bulk) + global_dim
        zone_dim = spinor_channels * 3 * 6 + global_dim
        self.trunk = nn.Sequential(
            nn.Linear(zone_dim, hidden_dim),
            nn.SiLU(),
        )
        # Learnable soft residual routing adjustment across the 15 phase leaves
        self.phase_delta_gate = nn.Linear(hidden_dim, num_phases)
        nn.init.zeros_(self.phase_delta_gate.weight)
        nn.init.zeros_(self.phase_delta_gate.bias)

        # Per-phase leaf outputs: 1 disc diff + 3 WDL logits = 4 outputs per leaf
        self.leaf_head = nn.Linear(hidden_dim, num_phases * 4)
        if zero_init:
            nn.init.zeros_(self.leaf_head.weight)
            nn.init.zeros_(self.leaf_head.bias)

        if include_policy:
            self.policy_sq = nn.Conv2d(spinor_channels * 3, 1, kernel_size=1)
            self.policy_pass = nn.Linear(hidden_dim, 1)
            if zero_init:
                nn.init.zeros_(self.policy_sq.weight)
                nn.init.zeros_(self.policy_sq.bias)
                nn.init.zeros_(self.policy_pass.weight)
                nn.init.zeros_(self.policy_pass.bias)

        # Phase bucket centers across 0..60 empties
        centers = torch.linspace(2.0, 58.0, num_phases)
        self.register_buffer("phase_centers", centers, persistent=False)

    def _zone_pool(self, s2_map: torch.Tensor, x_board: torch.Tensor) -> torch.Tensor:
        """Strictly D4-invariant pooling across 6 Othello structural orbits (global, corners, C, X, edge, bulk)."""
        # s2_map: [B, 3C, 8, 8]
        corner_m = x_board[:, 11:12]  # 4 corners
        c_m = x_board[:, 12:13]       # 8 C-squares
        x_m = x_board[:, 13:14]       # 4 X-squares
        edge_m = x_board[:, 14:15]    # 28 perimeter squares
        bulk_m = 1.0 - edge_m         # 36 interior squares

        z_global = s2_map.mean(dim=(2, 3))
        z_corner = (s2_map * corner_m).sum(dim=(2, 3)) / 4.0
        z_c = (s2_map * c_m).sum(dim=(2, 3)) / 8.0
        z_x = (s2_map * x_m).sum(dim=(2, 3)) / 4.0
        z_edge = (s2_map * edge_m).sum(dim=(2, 3)) / 28.0
        z_bulk = (s2_map * bulk_m).sum(dim=(2, 3)) / 36.0
        return torch.cat([z_global, z_corner, z_c, z_x, z_edge, z_bulk], dim=-1)

    def _phase_weights(self, h: torch.Tensor, x_global: torch.Tensor) -> torch.Tensor:
        empties = x_global[:, 0:1] * 60.0  # [B, 1]
        sigma = 60.0 / max(1.0, float(self.num_phases))
        # Soft Gaussian phase-tree prior centered at every 4 empties + learned local modulation
        prior_logits = -0.5 * ((empties - self.phase_centers.view(1, -1)) / sigma).pow(2)
        logits = prior_logits + 0.25 * torch.tanh(self.phase_delta_gate(h))
        return F.softmax(logits, dim=-1)  # [B, num_phases]

    def forward(
        self, psi: torch.Tensor, x_board: torch.Tensor, x_global: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        B = psi.shape[0]
        s2_map = hopf_project(psi).permute(0, 1, 4, 2, 3).reshape(B, self.C * 3, 8, 8)
        pooled = torch.cat([self._zone_pool(s2_map, x_board), x_global], dim=-1)
        h = self.trunk(pooled)
        w_phase = self._phase_weights(h, x_global)  # [B, P]

        leaf_out = self.leaf_head(h).view(B, self.num_phases, 4)
        out = (leaf_out * w_phase.unsqueeze(-1)).sum(dim=1)  # [B, 4]
        disc_delta = out[:, 0]
        wdl_delta = out[:, 1:4]

        policy_delta: Optional[torch.Tensor] = None
        if self.include_policy:
            sq_logits = self.policy_sq(s2_map).reshape(B, 64)
            pass_logit = self.policy_pass(h)  # [B, 1]
            policy_delta = torch.cat([sq_logits, pass_logit], dim=-1)
        return disc_delta, wdl_delta, policy_delta


class KeldyshGaugeStage(nn.Module):
    """Single zero-initialized Lie-group Keldysh evolution stage on SU(2)^C.

    Combines RayHolonomy, ChiralPerimeterInflow, and PlaquetteTwist into a D4-equivariant
    Lie-algebra rotation update delta_omega in su(2)^C (zero-initialized at output!),
    advancing psi^(k) = exp(stiffness * delta_omega) * psi^(k-1).
    """

    def __init__(self, cfg: HopfConfig) -> None:
        super().__init__()
        self.cfg = cfg
        C = cfg.spinor_channels
        F_in = cfg.in_channels

        in_dim = C * 3 + F_in  # Hopf S^2 field + board features
        if cfg.use_ray_holonomy:
            self.ray = RayHolonomy(C, F_in)
            in_dim += self.ray.out_channels
        else:
            self.ray = None

        if cfg.use_chiral_perimeter:
            self.perimeter = ChiralPerimeterInflow(C, F_in)
            in_dim += self.perimeter.out_channels
        else:
            self.perimeter = None

        if cfg.use_plaquette_twist:
            self.plaquette = PlaquetteTwist(C, F_in)
            in_dim += self.plaquette.out_channels
        else:
            self.plaquette = None

        self.mix = nn.Sequential(
            nn.Conv2d(in_dim, cfg.stage_hidden, kernel_size=1),
            nn.SiLU(),
            IsotropicConv3x3(cfg.stage_hidden),
            nn.SiLU(),
            nn.Conv2d(cfg.stage_hidden, C * 3, kernel_size=1),
        )
        # Strict zero-init: guarantees stage k starts as exact identity on SU(2)^C!
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(
        self,
        psi: torch.Tensor,
        x_board: torch.Tensor,
        stiffness_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (psi_next, vertex_curv, wilson_action, skyrmion_abs)."""
        B = psi.shape[0]
        C = self.cfg.spinor_channels
        n_s2 = hopf_project(psi).permute(0, 1, 4, 2, 3).reshape(B, C * 3, 8, 8)
        parts = [n_s2, x_board]

        if self.ray is not None:
            parts.append(self.ray(psi, x_board))
        if self.perimeter is not None:
            parts.append(self.perimeter(psi, x_board))
        if self.plaquette is not None:
            vertex_curv, wilson_action, skyrmion_abs = self.plaquette(psi, x_board)
            parts.append(vertex_curv)
        else:
            vertex_curv = torch.zeros((B, C * 3, 8, 8), device=psi.device, dtype=psi.dtype)
            wilson_action = torch.zeros((B, C, 7, 7), device=psi.device, dtype=psi.dtype)
            skyrmion_abs = torch.zeros((B, C, 7, 7), device=psi.device, dtype=psi.dtype)

        d_omega = self.mix(torch.cat(parts, dim=1))
        d_omega = d_omega.view(B, C, 3, 8, 8).permute(0, 1, 3, 4, 2).contiguous()
        d_omega = d_omega * stiffness_mask
        psi_next = q_mul(q_exp(d_omega), psi)
        return psi_next, vertex_curv, wilson_action, skyrmion_abs


class HopfOthelloNet(nn.Module):
    """Complete Phase-1 Hopf-Rotor + Keldysh-GBDT + Adaptive Z2 Soliton Othello Architecture.

    Supports:
    - Exact D4 equivariance (value invariant & policy equivariant under all 8 symmetries).
    - Zero-init Keldysh-GBDT additive stage ladder v^(0) -> v^(1) -> ... -> v^(K) -> v^(Z2).
    - Early-exit stage evaluation `max_stage` for Keldysh-MPC search pruning.
    - Criticality-gated Z2 soliton refinement with optional inference skip threshold.
    """

    def __init__(self, cfg: Optional[HopfConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or HopfConfig()
        c = self.cfg

        self.lift = HopfBoundaryLift(
            in_channels=c.in_channels,
            global_dim=c.global_dim,
            spinor_channels=c.spinor_channels,
            use_stability_bc=c.use_stability_bc,
            use_betti_parity=c.use_betti_parity,
        )
        self.stage0_head = PhaseTreeHead(
            spinor_channels=c.spinor_channels,
            global_dim=c.global_dim,
            num_phases=c.num_phase_leaves,
            hidden_dim=c.phase_head_hidden,
            zero_init=False,
            include_policy=True,
        )

        self.stages = nn.ModuleList([KeldyshGaugeStage(c) for _ in range(c.num_stages)])
        self.stage_heads = nn.ModuleList(
            [
                PhaseTreeHead(
                    spinor_channels=c.spinor_channels,
                    global_dim=c.global_dim,
                    num_phases=c.num_phase_leaves,
                    hidden_dim=c.phase_head_hidden,
                    zero_init=c.use_keldysh_ladder,
                    include_policy=True,
                )
                for _ in range(c.num_stages)
            ]
        )

        if c.use_spinor_loop:
            self.spinor_loop = ComplexOmegaGammaSpinorLoop(
                spinor_channels=c.spinor_channels,
                board_channels=c.in_channels,
                num_loops=c.spinor_loops,
                num_heads=c.spinor_heads,
                dt=c.spinor_dt,
            )
            self.spinor_loop_head = PhaseTreeHead(
                spinor_channels=c.spinor_channels,
                global_dim=c.global_dim,
                num_phases=c.num_phase_leaves,
                hidden_dim=c.phase_head_hidden,
                zero_init=c.use_keldysh_ladder,
                include_policy=True,
            )
        else:
            self.spinor_loop = None
            self.spinor_loop_head = None

        if c.use_z2_soliton:
            self.z2_soliton = AdaptiveZ2Soliton(
                spinor_channels=c.spinor_channels,
                board_channels=c.in_channels,
                global_dim=c.global_dim,
                hidden_dim=c.stage_hidden,
            )
            self.z2_head = PhaseTreeHead(
                spinor_channels=c.spinor_channels,
                global_dim=c.global_dim,
                num_phases=c.num_phase_leaves,
                hidden_dim=c.phase_head_hidden,
                zero_init=True,
                include_policy=True,
            )
        else:
            self.z2_soliton = None
            self.z2_head = None

    def forward(
        self,
        x_spatial: torch.Tensor,
        x_global: torch.Tensor,
        max_stage: Optional[int] = None,
        soliton_skip_threshold: Optional[float] = None,
    ) -> HopfOutput:
        """Forward pass up to `max_stage` (0 = lift only, 1..K = Keldysh stages, None = full + Z2)."""
        psi, stiffness_mask, xs, xg = self.lift(x_spatial, x_global)
        d_cur, wdl_cur, pol_cur = self.stage0_head(psi, xs, xg)
        assert pol_cur is not None

        stage_discs = [d_cur]
        stage_wdls = [wdl_cur]
        stage_pols = [pol_cur]

        n_run = self.cfg.num_stages if max_stage is None else min(max_stage, self.cfg.num_stages)
        link_energies: list[torch.Tensor] = []

        B = xs.shape[0]
        C = self.cfg.spinor_channels
        last_vcurv = torch.zeros((B, C * 3, 8, 8), device=xs.device, dtype=xs.dtype)
        last_wilson = torch.zeros((B, C, 7, 7), device=xs.device, dtype=xs.dtype)
        last_skyrm = torch.zeros((B, C, 7, 7), device=xs.device, dtype=xs.dtype)

        prev_d = d_cur
        for k in range(n_run):
            psi, last_vcurv, last_wilson, last_skyrm = self.stages[k](psi, xs, stiffness_mask)
            link_energies.append(last_wilson.mean())
            dd, dw, dp = self.stage_heads[k](psi, xs, xg)
            assert dp is not None
            prev_d = d_cur
            if self.cfg.use_keldysh_ladder:
                d_cur = d_cur + dd
                wdl_cur = wdl_cur + dw
                pol_cur = pol_cur + dp
            else:
                d_cur, wdl_cur, pol_cur = dd, dw, dp
            stage_discs.append(d_cur)
            stage_wdls.append(wdl_cur)
            stage_pols.append(pol_cur)

        n_laminar_stages = self.cfg.num_stages + (1 if self.spinor_loop is not None else 0)
        run_spinor_loop = (
            self.spinor_loop is not None
            and self.spinor_loop_head is not None
            and (max_stage is None or max_stage > self.cfg.num_stages)
        )
        if run_spinor_loop:
            psi = self.spinor_loop(psi, xs, stiffness_mask)
            dd_l, dw_l, dp_l = self.spinor_loop_head(psi, xs, xg)
            assert dp_l is not None
            prev_d = d_cur
            if self.cfg.use_keldysh_ladder:
                d_cur = d_cur + dd_l
                wdl_cur = wdl_cur + dw_l
                pol_cur = pol_cur + dp_l
            else:
                d_cur, wdl_cur, pol_cur = dd_l, dw_l, dp_l
            stage_discs.append(d_cur)
            stage_wdls.append(wdl_cur)
            stage_pols.append(pol_cur)

        laminar_disc = d_cur
        soliton_disc = d_cur
        gate_z2 = torch.zeros((B, 1), device=xs.device, dtype=xs.dtype)

        run_soliton = (
            self.z2_soliton is not None
            and self.z2_head is not None
            and (max_stage is None or max_stage > n_laminar_stages)
        )
        if run_soliton:
            stage_disagreement = d_cur - prev_d
            psi_sol, gate_z2, active_mask = self.z2_soliton(
                psi=psi,
                x_board=xs,
                vertex_curv=last_vcurv,
                wilson_action=last_wilson,
                skyrmion_abs=last_skyrm,
                stage_disagreement=stage_disagreement,
                stiffness_mask=stiffness_mask,
                x_global=xg,
                skip_threshold=soliton_skip_threshold,
            )
            if active_mask is None:
                dd_z, dw_z, dp_z = self.z2_head(psi_sol, xs, xg)
                assert dp_z is not None
                soliton_disc = laminar_disc + dd_z
                g_1d = gate_z2.squeeze(-1)
                d_cur = laminar_disc + g_1d * dd_z
                wdl_cur = wdl_cur + gate_z2 * dw_z
                pol_cur = pol_cur + gate_z2 * dp_z
            elif bool(active_mask.any().item()):
                # Per-board deterministic active-sample evaluation during inference!
                dd_a, dw_a, dp_a = self.z2_head(psi_sol[active_mask], xs[active_mask], xg[active_mask])
                assert dp_a is not None
                g_a = gate_z2[active_mask]
                soliton_disc = laminar_disc.clone()
                soliton_disc[active_mask] = laminar_disc[active_mask] + dd_a
                d_cur = laminar_disc.clone()
                d_cur[active_mask] = laminar_disc[active_mask] + g_a.squeeze(-1) * dd_a
                wdl_cur = wdl_cur.clone()
                wdl_cur[active_mask] = wdl_cur[active_mask] + g_a * dw_a
                pol_cur = pol_cur.clone()
                pol_cur[active_mask] = pol_cur[active_mask] + g_a * dp_a
            stage_discs.append(d_cur)
            stage_wdls.append(wdl_cur)
            stage_pols.append(pol_cur)

        link_energy = (
            torch.stack(link_energies).mean()
            if link_energies
            else torch.zeros((), device=xs.device, dtype=xs.dtype)
        )

        # Avoid zeroing training gradients if a prediction temporarily exceeds [-64, 64]
        out_disc = d_cur if self.training else d_cur.clamp(-64.0, 64.0)
        out_lam = laminar_disc if self.training else laminar_disc.clamp(-64.0, 64.0)
        out_sol = soliton_disc if self.training else soliton_disc.clamp(-64.0, 64.0)

        return HopfOutput(
            disc_diff=out_disc,
            wdl_logits=wdl_cur,
            policy_logits=pol_cur,
            stage_disc_diffs=stage_discs,
            stage_wdl_logits=stage_wdls,
            stage_policy_logits=stage_pols,
            gate_z2=gate_z2,
            link_energy=link_energy,
            laminar_disc_diff=out_lam,
            soliton_disc_diff=out_sol,
            is_keldysh_ladder=self.cfg.use_keldysh_ladder,
        )
