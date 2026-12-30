"""Boundary-Value Free Energy (F_BV) + Schwinger-Keldysh (S_SK) Multi-Stage Loss.

Implements:
- Exact continuous disc-differential Huber/SmoothL1 loss on d in [-64, +64].
- Win/Draw/Loss (WDL) cross-entropy loss.
- Legal-move masked policy cross-entropy loss (when best-move / search policy targets exist).
- Keldysh-GBDT detached intermediate stage calibration (prevents Stage-2 regression while
  making every stage v^(0) -> v^(1) -> ... -> v^(K) a calibrated MPC value predictor).
- Multi-sector F_BV log-sum-exp mixture loss over laminar (r=0) and Z2 soliton (r=1) sectors,
  with a soft target budget encouraging Z2 solitons to fire on the hardest ~25% tactical boards.
- Yang-Mills Wilson link action regularization F_link from S_SK.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.hopf_net import HopfOutput


@dataclass
class FreeEnergyConfig:
    huber_beta: float = 2.0            # SmoothL1 transition in exact disc units
    wdl_weight: float = 2.0            # Weight on WDL cross-entropy relative to disc Huber
    policy_weight: float = 0.75        # Weight on best-move policy CE (when targets available)
    stage_aux_weight: float = 0.60     # Total weight on intermediate Keldysh-GBDT stages (sharpens s0/s1 MPC!)
    mixture_bv_weight: float = 0.40    # F_BV multi-sector log-sum-exp mixture term
    mixture_sigma: float = 2.5         # Temperature scale (discs) in p_out(y | s_r)
    z2_target_rate: float = 0.25       # Target mean soliton activation rate (hardest 25%)
    z2_budget_weight: float = 0.50     # Gentle penalty toward target activation rate
    link_action_weight: float = 0.02   # S_SK Yang-Mills Wilson link regularization F_link
    detach_intermediate_stages: bool = True


def disc_diff_to_wdl_target(disc_target: torch.Tensor) -> torch.Tensor:
    """Convert exact disc differential in [-64, +64] to class index: 0=Loss, 1=Draw, 2=Win."""
    wdl = torch.ones_like(disc_target, dtype=torch.long)
    wdl = torch.where(disc_target < -0.5, torch.zeros_like(wdl), wdl)
    wdl = torch.where(disc_target > 0.5, torch.full_like(wdl, 2), wdl)
    return wdl


class KeldyshFreeEnergyLoss(nn.Module):
    """Unified F_BV + S_SK training objective for both HopfOthelloNet and IsoFlopResNet."""

    def __init__(self, cfg: Optional[FreeEnergyConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or FreeEnergyConfig()

    def _masked_policy_ce(
        self,
        logits: torch.Tensor,
        target_move: torch.Tensor,
        legal_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # target_move in [0..64] (64 = pass), or -100 to ignore
        valid = target_move >= 0
        if not valid.any():
            # Keep policy head connected in autograd graph for DDP(find_unused_parameters=False)
            return logits.sum() * 0.0
        lg = logits[valid]
        tm = target_move[valid]
        if legal_mask is not None:
            lm = legal_mask[valid]
            # Always unmask the target move itself in case of edge cases
            lm = lm.clone()
            lm.scatter_(1, tm.unsqueeze(1), True)
            lg = lg.masked_fill(~lm, -1e4)
        return F.cross_entropy(lg, tm)

    def forward(
        self,
        out: HopfOutput,
        disc_target: torch.Tensor,
        policy_target: Optional[torch.Tensor] = None,
        legal_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        c = self.cfg
        wdl_target = disc_diff_to_wdl_target(disc_target)

        # 1. Final prediction loss (end-to-end Keldysh trajectory)
        final_disc_loss = F.smooth_l1_loss(out.disc_diff, disc_target, beta=c.huber_beta)
        final_wdl_loss = F.cross_entropy(out.wdl_logits, wdl_target)
        final_pol_loss = (
            self._masked_policy_ce(out.policy_logits, policy_target, legal_mask)
            if policy_target is not None
            else out.policy_logits.sum() * 0.0
        )

        total = final_disc_loss + c.wdl_weight * final_wdl_loss + c.policy_weight * final_pol_loss

        # 2. Keldysh-GBDT intermediate stage calibration
        n_stages = len(out.stage_disc_diffs)
        stage_aux_loss = torch.zeros((), device=disc_target.device, dtype=disc_target.dtype)
        if n_stages > 1 and c.stage_aux_weight > 0.0:
            per_stage_losses = []
            # Stage 0: base predictor directly after HopfBoundaryLift
            d0 = out.stage_disc_diffs[0]
            w0 = out.stage_wdl_logits[0]
            p0 = out.stage_policy_logits[0]
            l0 = F.smooth_l1_loss(d0, disc_target, beta=c.huber_beta) + 0.5 * c.wdl_weight * F.cross_entropy(w0, wdl_target)
            if policy_target is not None:
                l0 = l0 + 0.3 * c.policy_weight * self._masked_policy_ce(p0, policy_target, legal_mask)
            per_stage_losses.append(l0)

            # Intermediate stages 1 .. n_stages-2: detached residual boosting ONLY when ladder is additive!
            for k in range(1, n_stages - 1):
                dk = out.stage_disc_diffs[k]
                wk = out.stage_wdl_logits[k]
                if c.detach_intermediate_stages and out.is_keldysh_ladder:
                    prev_d = out.stage_disc_diffs[k - 1]
                    prev_w = out.stage_wdl_logits[k - 1]
                    dk_cal = prev_d.detach() + (dk - prev_d)
                    wk_cal = prev_w.detach() + (wk - prev_w)
                else:
                    dk_cal, wk_cal = dk, wk
                lk = (
                    F.smooth_l1_loss(dk_cal, disc_target, beta=c.huber_beta)
                    + 0.5 * c.wdl_weight * F.cross_entropy(wk_cal, wdl_target)
                    + 0.0 * out.stage_policy_logits[k].sum()
                )
                per_stage_losses.append(lk)

            stage_aux_loss = torch.stack(per_stage_losses).mean()
            total = total + c.stage_aux_weight * stage_aux_loss

        # 3. F_BV multi-sector log-sum-exp mixture loss over laminar (r=0) and pure un-gated Z2 soliton (r=1)
        bv_mix_loss = torch.zeros((), device=disc_target.device, dtype=disc_target.dtype)
        z2_budget_loss = torch.zeros((), device=disc_target.device, dtype=disc_target.dtype)
        has_soliton = out.gate_z2.requires_grad or float(out.gate_z2.abs().max().item()) > 0.0
        if has_soliton and c.mixture_bv_weight > 0.0:
            g = out.gate_z2.squeeze(-1).clamp(1e-4, 1.0 - 1e-4)  # [B]
            err_lam = F.smooth_l1_loss(out.laminar_disc_diff, disc_target, beta=c.huber_beta, reduction="none")
            err_sol = F.smooth_l1_loss(out.soliton_disc_diff, disc_target, beta=c.huber_beta, reduction="none")
            log_p_lam = torch.log(1.0 - g) - err_lam / c.mixture_sigma
            log_p_sol = torch.log(g) - err_sol / c.mixture_sigma
            # -ln( (1-g) p_lam + g p_sol ) scaled back to disc units
            bv_mix_loss = (-torch.logaddexp(log_p_lam, log_p_sol) * c.mixture_sigma).mean()
            z2_budget_loss = (g.mean() - c.z2_target_rate).pow(2)
            total = total + c.mixture_bv_weight * bv_mix_loss + c.z2_budget_weight * z2_budget_loss

        # 4. S_SK Yang-Mills link action F_link
        link_loss = out.link_energy
        if c.link_action_weight > 0.0:
            total = total + c.link_action_weight * link_loss

        with torch.no_grad():
            metrics = {
                "loss_total": float(total.item()),
                "loss_disc": float(final_disc_loss.item()),
                "loss_wdl": float(final_wdl_loss.item()),
                "loss_pol": float(final_pol_loss.item()),
                "loss_stage_aux": float(stage_aux_loss.item()),
                "loss_bv_mix": float(bv_mix_loss.item()),
                "link_energy": float(link_loss.item()),
                "mae_final": float((out.disc_diff - disc_target).abs().mean().item()),
                "mae_laminar": float((out.laminar_disc_diff - disc_target).abs().mean().item()),
                "z2_gate_mean": float(out.gate_z2.mean().item()),
            }
            for idx, sd in enumerate(out.stage_disc_diffs):
                metrics[f"mae_s{idx}"] = float((sd.clamp(-64.0, 64.0) - disc_target).abs().mean().item())

        return total, metrics
