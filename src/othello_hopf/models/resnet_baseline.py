"""Iso-FLOP Pre-Act SE-ResNet baseline with matched 15-leaf PhaseTree readout."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..game.features import GLOBAL_FEATURES, SPATIAL_CHANNELS
from .hopf_net import HopfOthelloNet, HopfOutput


@dataclass
class ResNetConfig:
    channels: int = 48
    num_blocks: int = 4
    se_reduction: int = 4
    num_phase_leaves: int = 15
    phase_head_hidden: int = 64
    in_channels: int = SPATIAL_CHANNELS
    global_dim: int = GLOBAL_FEATURES
    use_stability_bc: bool = True
    use_betti_parity: bool = True
    d4_equivariant: bool = False  # Strictly D4-equivariant radial 3x3 conv control (isolates gauge/soliton gain over D4!)

    def to_dict(self) -> dict:
        return asdict(self)


def _gn_groups(channels: int) -> int:
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class D4SymmetricConv3x3(nn.Module):
    """Strictly D4-equivariant full-channel 3x3 convolution (3 radial orbits: center, cardinal-4, diagonal-4).

    Uses identical 3x3 Conv2d MACs as standard Conv2d(in, out, 3, padding=1) while enforcing exact
    rotational + reflectional equivariance across all 8 elements of D4. Serves as the gold-standard
    scientific control separating pure D4 symmetry from gauge holonomy and complex (omega, gamma) dynamics.
    """

    def __init__(self, in_channels: int, out_channels: int, bias: bool = True) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        scale = (2.0 / (9.0 * in_channels)) ** 0.5
        self.w_center = nn.Parameter(torch.randn(out_channels, in_channels, 1, 1) * scale)
        self.w_card = nn.Parameter(torch.randn(out_channels, in_channels, 1, 1) * scale)
        self.w_diag = nn.Parameter(torch.randn(out_channels, in_channels, 1, 1) * scale)
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c, k, d = self.w_center, self.w_card, self.w_diag
        row0 = torch.cat([d, k, d], dim=-1)
        row1 = torch.cat([k, c, k], dim=-1)
        row2 = torch.cat([d, k, d], dim=-1)
        kernel = torch.cat([row0, row1, row2], dim=-2)  # [C_out, C_in, 3, 3]
        return F.conv2d(x, kernel, bias=self.bias, padding=1)


class PreActSEResBlock(nn.Module):
    """Strong KataGo/AlphaZero-style pre-activation residual block with Squeeze-and-Excitation."""

    def __init__(self, channels: int, se_reduction: int = 4, d4_equivariant: bool = False) -> None:
        super().__init__()
        gn = _gn_groups(channels)
        self.norm1 = nn.GroupNorm(gn, channels)
        self.conv1: nn.Module = (
            D4SymmetricConv3x3(channels, channels, bias=False)
            if d4_equivariant
            else nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        )
        self.norm2 = nn.GroupNorm(gn, channels)
        self.conv2: nn.Module = (
            D4SymmetricConv3x3(channels, channels, bias=False)
            if d4_equivariant
            else nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        )

        se_mid = max(8, channels // se_reduction)
        self.se = nn.Sequential(
            nn.Linear(channels * 2, se_mid),
            nn.SiLU(),
            nn.Linear(se_mid, channels * 2),
        )
        nn.init.zeros_(self.se[-1].weight)
        nn.init.zeros_(self.se[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        # Global mean + max SE conditioning (KataGo-style)
        g_mean = h.mean(dim=(2, 3))
        g_max = h.amax(dim=(2, 3))
        se_out = self.se(torch.cat([g_mean, g_max], dim=-1))
        scale, bias = se_out.chunk(2, dim=-1)
        h = h * (1.0 + torch.tanh(scale)).unsqueeze(-1).unsqueeze(-1) + bias.unsqueeze(-1).unsqueeze(-1)
        return x + h


class IsoFlopResNet(nn.Module):
    """Iso-FLOP ConvNet/SE-ResNet baseline receiving the exact same 15-channel + global inputs
    and 15-leaf phase-routed continuous disc-diff + WDL + policy head as HopfOthelloNet.
    """

    def __init__(self, cfg: Optional[ResNetConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or ResNetConfig()
        c = self.cfg

        self.stem: nn.Module = (
            D4SymmetricConv3x3(c.in_channels + c.global_dim, c.channels, bias=True)
            if c.d4_equivariant
            else nn.Conv2d(c.in_channels + c.global_dim, c.channels, kernel_size=3, padding=1)
        )
        self.blocks = nn.ModuleList(
            [PreActSEResBlock(c.channels, c.se_reduction, d4_equivariant=c.d4_equivariant) for _ in range(c.num_blocks)]
        )
        self.out_norm = nn.GroupNorm(_gn_groups(c.channels), c.channels)

        # Matched 15-leaf PhaseTree readout with identical 6-zone pooling (global, corner, C, X, edge, bulk)
        zone_dim = c.channels * 6 + c.global_dim
        self.trunk = nn.Sequential(
            nn.Linear(zone_dim, c.phase_head_hidden),
            nn.SiLU(),
        )
        self.phase_delta_gate = nn.Linear(c.phase_head_hidden, c.num_phase_leaves)
        nn.init.zeros_(self.phase_delta_gate.weight)
        nn.init.zeros_(self.phase_delta_gate.bias)

        self.leaf_head = nn.Linear(c.phase_head_hidden, c.num_phase_leaves * 4)
        self.policy_sq = nn.Conv2d(c.channels, 1, kernel_size=1)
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

    def forward(
        self,
        x_spatial: torch.Tensor,
        x_global: torch.Tensor,
        max_stage: Optional[int] = None,
        soliton_skip_threshold: Optional[float] = None,
    ) -> HopfOutput:
        xs, xg = self._mask_inputs(x_spatial, x_global)
        B = xs.shape[0]
        g_map = xg.unsqueeze(-1).unsqueeze(-1).expand(B, self.cfg.global_dim, 8, 8)
        h = self.stem(torch.cat([xs, g_map], dim=1))
        for blk in self.blocks:
            h = blk(h)
        h = F.silu(self.out_norm(h))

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


def match_resnet_to_hopf_budget(
    hopf_model: HopfOthelloNet,
    num_blocks: Optional[int] = None,
    prefer_ge: bool = True,
    d4_equivariant: bool = False,
) -> tuple[ResNetConfig, IsoFlopResNet]:
    """Automatically choose an IsoFlopResNet (or strictly D4-equivariant control) whose exact MAC
    budget matches (or slightly exceeds) the given HopfOthelloNet's full MAC count.
    """
    from ..bench.profiler import profile_model

    target_macs = profile_model(hopf_model).total_macs
    n_blk = num_blocks if num_blocks is not None else max(3, hopf_model.cfg.num_stages)

    best_cfg: Optional[ResNetConfig] = None
    best_model: Optional[IsoFlopResNet] = None
    best_gap = float("inf")

    for ch in range(16, 193, 4):
        cfg = ResNetConfig(
            channels=ch,
            num_blocks=n_blk,
            num_phase_leaves=hopf_model.cfg.num_phase_leaves,
            phase_head_hidden=max(48, ch),
            use_stability_bc=hopf_model.cfg.use_stability_bc,
            use_betti_parity=hopf_model.cfg.use_betti_parity,
            d4_equivariant=d4_equivariant,
        )
        m = IsoFlopResNet(cfg)
        macs = profile_model(m).total_macs
        gap = abs(macs - target_macs)
        if prefer_ge:
            if macs >= target_macs and (macs - target_macs) < best_gap:
                best_gap = macs - target_macs
                best_cfg = cfg
                best_model = m
        else:
            if gap < best_gap:
                best_gap = gap
                best_cfg = cfg
                best_model = m

    if best_cfg is None or best_model is None:
        best_cfg = ResNetConfig(channels=64, num_blocks=n_blk)
        best_model = IsoFlopResNet(best_cfg)
    return best_cfg, best_model
