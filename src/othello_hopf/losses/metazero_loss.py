"""MetaZero-F_BV Loss & Analytical Variational Planning Primitives (Division 1).

Clean-room PyTorch implementation (ZERO `@torch.jit.script`, 100% `torch.compile`-ready,
BF16/FP32 AMP-safe, and strictly `DDP(find_unused_parameters=False)`-safe):

1. `compute_fbv_improved_policy` (Theorem 1):
   Exact Boundary-Value Free-Energy variational minimizer
   `pi*(a|s) proportional to pi_theta(a|s) * exp((Q_FBV(s,a) - lambda_LCB * sigma_eff(s,a)) / tau)`.
2. `compute_gumbel_svoi_policy_target` (Theorem 2):
   Low-budget (`16-64` sims) Gumbel-SVoI completed-Q policy improvement target guaranteeing
   monotonic improvement without leaking raw PUCT exploration noise.
3. `compute_exact_anchored_td_voi` (Theorem 3):
   Variance-weighted exact-anchored retrograde `TD(lambda_VoI)` smoother fusing `Ex20+WDL27`
   exact endgame scores with midgame search posteriors by inverse epistemic variance.
4. `MetaZeroLossConfig` & `MetaZeroLoss`:
   Unified multi-head training loss supervising `HopfV6MetaNet` (and duck-typed `HopfV6Net`) with:
   - Exp-1 calibrated distributional value loss (`w_huber=1.0`, `w_hl_gauss=0.25`, `w_wdl=1.0`),
   - Metacognitive epistemic calibration GNLL (`gnll_detach_mean=True`) against both realized
     error and root search surprise,
   - Playout-cap (`has_policy`) masked `F_BV` policy KL + auxiliary opp-policy + Go ownership,
   - Mid-layer (`L/2`) metacognitive self-distillation sharpening early-exit speed & calibration,
   - Optional per-sample Importance-Sampling weights (`is_weights [B]`) for Epistemic Priority Replay.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .v6_loss import hl_gauss_target_probs


# ---------------------------------------------------------------------------
# 1. Analytical Variational Policy & Retrograde Target Primitives (Theorems 1-3)
# ---------------------------------------------------------------------------


def _safe_legal_mask(
    logits: torch.Tensor, legal_mask: Optional[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(safe_mask, raw_mask)` guaranteeing at least one True entry per row."""
    if legal_mask is None:
        ones = torch.ones_like(logits, dtype=torch.bool)
        return ones, ones
    raw = legal_mask.to(device=logits.device, dtype=torch.bool)
    has_any = raw.any(dim=-1, keepdim=True)
    safe = torch.where(has_any, raw, torch.ones_like(raw))
    return safe, raw


def compute_fbv_improved_policy(
    prior_logits: torch.Tensor,
    completed_q: torch.Tensor,
    sigma_eff: Optional[torch.Tensor],
    legal_mask: Optional[torch.Tensor],
    tau: float = 1.0,
    lcb_lambda: float = 0.25,
) -> torch.Tensor:
    """Exact Theorem 1 variational policy minimizer of the `F_BV` free-energy objective.

    Computes:
        `pi*(a | s) = softmax_{a in A(s)}( log pi_theta(a | s) + (Q_tilde(s,a) - max Q_tilde) / tau )`
    where `Q_tilde(s, a) = completed_q(s, a) - lcb_lambda * sigma_eff(s, a)`.

    Args:
        prior_logits: `[..., A]` neural prior logits.
        completed_q: `[..., A]` completed `F_BV`-backed action values.
        sigma_eff: Optional `[..., A]` non-negative epistemic std per action.
        legal_mask: Optional `[..., A]` boolean legal-action mask.
        tau: KL regularization temperature `tau_meta > 0`.
        lcb_lambda: Risk-aversion LCB multiplier `lambda_LCB >= 0`.

    Returns:
        `[..., A]` improved probability distribution (strictly 0 on illegal actions).
    """
    if tau <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}.")

    orig_dtype = prior_logits.dtype if prior_logits.is_floating_point() else torch.float32
    logits_f = prior_logits.float()
    q_f = completed_q.to(device=logits_f.device, dtype=torch.float32)
    safe_lm, raw_lm = _safe_legal_mask(logits_f, legal_mask)

    neg_inf = torch.tensor(-1e9, device=logits_f.device, dtype=torch.float32)
    masked_prior = torch.where(safe_lm, logits_f, neg_inf)
    prior_log_probs = F.log_softmax(masked_prior, dim=-1)

    if sigma_eff is not None and lcb_lambda != 0.0:
        sig_f = sigma_eff.to(device=logits_f.device, dtype=torch.float32).clamp_min(0.0)
        q_tilde = q_f - float(lcb_lambda) * sig_f
    else:
        q_tilde = q_f

    q_masked = torch.where(safe_lm, q_tilde, neg_inf)
    q_max = q_masked.amax(dim=-1, keepdim=True)
    # Center by max legal Q_tilde for overflow-free exponentiation (exact invariance!)
    imp_logits = torch.where(
        safe_lm, prior_log_probs + (q_tilde - q_max) / float(tau), neg_inf
    )
    probs = F.softmax(imp_logits, dim=-1)

    if legal_mask is not None:
        has_any = raw_lm.any(dim=-1, keepdim=True)
        probs = torch.where(raw_lm, probs, torch.zeros_like(probs))
        probs = torch.where(has_any, probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12), probs)
    return probs.to(orig_dtype)


def compute_gumbel_svoi_policy_target(
    prior_logits: torch.Tensor,
    visit_counts: torch.Tensor,
    q_fbv: torch.Tensor,
    v_mix: Optional[torch.Tensor],
    legal_mask: Optional[torch.Tensor],
    c_visit: float = 50.0,
    c_scale: float = 1.0,
    *,
    value_scale: float = 1.0,
    sigma_eff: Optional[torch.Tensor] = None,
    lcb_lambda: float = 0.0,
) -> torch.Tensor:
    """Exact Theorem 2 Gumbel-SVoI completed-Q policy improvement target (`16-64` sims).

    Unvisited legal actions receive the baseline value `v_mix` (preserving exact conditional prior
    ratios on unvisited moves), while visited actions use `q_fbv` (optionally LCB-adjusted):
        `completedQ(a) = q_fbv(a) if N(a) > 0 else v_mix`
        `pi_G-SVoI(a)  = softmax_legal( log pi_theta(a) + (c_visit + max_b N(b)) * (c_scale / value_scale) * (completedQ(a) - v_mix) )`

    Args:
        prior_logits: `[..., A]` neural prior logits.
        visit_counts: `[..., A]` non-negative root visit counts `N(s, a)`.
        q_fbv: `[..., A]` `F_BV`-backed action values for visited moves.
        v_mix: Optional `[...]` (or `[..., 1]`) mixed baseline value. If `None`, automatically
            computes the exact visited-set prior expectation `E_{pi_theta}[q_fbv | N > 0]`.
        legal_mask: Optional `[..., A]` boolean legal-action mask.
        c_visit: Gumbel visit-offset constant (`> 0`, default `50.0`).
        c_scale: Q-logit scaling slope (`> 0`, default `1.0`).
        value_scale: Normalization scale of `q_fbv` (e.g. `1.0` for `[-1, 1]`, `64.0` for Othello discs).
        sigma_eff: Optional `[..., A]` epistemic std per action for LCB adjustment on visited arms.
        lcb_lambda: Risk-aversion LCB weight on visited arms (default `0.0`).

    Returns:
        `[..., A]` improved probability target strictly supported on `legal_mask`.
    """
    if c_visit < 0.0 or c_scale <= 0.0 or value_scale <= 0.0:
        raise ValueError(
            f"Require c_visit >= 0, c_scale > 0, value_scale > 0; got "
            f"c_visit={c_visit}, c_scale={c_scale}, value_scale={value_scale}."
        )

    orig_dtype = prior_logits.dtype if prior_logits.is_floating_point() else torch.float32
    logits_f = prior_logits.float()
    dev = logits_f.device
    vis_f = visit_counts.to(device=dev, dtype=torch.float32).clamp_min(0.0)
    q_f = q_fbv.to(device=dev, dtype=torch.float32)
    safe_lm, raw_lm = _safe_legal_mask(logits_f, legal_mask)

    neg_inf = torch.tensor(-1e9, device=dev, dtype=torch.float32)
    masked_prior = torch.where(safe_lm, logits_f, neg_inf)
    prior_log_probs = F.log_softmax(masked_prior, dim=-1)
    prior_probs = F.softmax(masked_prior, dim=-1)

    visited = (vis_f > 0.0) & safe_lm
    if sigma_eff is not None and lcb_lambda != 0.0:
        sig_f = sigma_eff.to(device=dev, dtype=torch.float32).clamp_min(0.0)
        q_vis = q_f - float(lcb_lambda) * sig_f
    else:
        q_vis = q_f

    if v_mix is None:
        vis_w = prior_probs * visited.float()
        vis_w_sum = vis_w.sum(dim=-1, keepdim=True)
        v_mix_e = torch.where(
            vis_w_sum > 1e-8,
            (vis_w * q_vis).sum(dim=-1, keepdim=True) / vis_w_sum.clamp_min(1e-8),
            torch.zeros_like(vis_w_sum),
        )
    else:
        vm = torch.as_tensor(v_mix, device=dev, dtype=torch.float32)
        if vm.ndim == logits_f.ndim - 1:
            v_mix_e = vm.unsqueeze(-1)
        elif vm.ndim == 0:
            v_mix_e = vm.view(*([1] * logits_f.ndim))
        else:
            v_mix_e = vm

    completed_q = torch.where(visited, q_vis, v_mix_e)
    max_visit = (vis_f * safe_lm.float()).amax(dim=-1, keepdim=True)
    slope = (float(c_visit) + max_visit) * (float(c_scale) / float(value_scale))

    # Subtracting v_mix_e shifts logits by a row constant (exact softmax invariance) while
    # giving unvisited actions an exact 0.0 logit shift and preventing float overflow.
    adv = completed_q - v_mix_e
    adv_masked = torch.where(safe_lm, slope * adv, neg_inf)
    adv_shift = adv_masked.amax(dim=-1, keepdim=True).clamp_min(0.0)
    imp_logits = torch.where(safe_lm, prior_log_probs + (slope * adv - adv_shift), neg_inf)
    probs = F.softmax(imp_logits, dim=-1)

    if legal_mask is not None:
        has_any = raw_lm.any(dim=-1, keepdim=True)
        probs = torch.where(raw_lm, probs, torch.zeros_like(probs))
        probs = torch.where(has_any, probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12), probs)
    return probs.to(orig_dtype)


def compute_exact_anchored_td_voi(
    search_values: torch.Tensor,
    search_stds: torch.Tensor,
    exact_anchor_value: Union[float, torch.Tensor],
    exact_anchor_idx: Union[int, torch.Tensor],
    base_lambda: float = 0.80,
    *,
    tau_step: Optional[Union[float, torch.Tensor]] = None,
    player_signs: Optional[torch.Tensor] = None,
    return_stds: bool = False,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Exact Theorem 3 variance-weighted exact-anchored retrograde `TD(lambda_VoI)` target builder.

    For plies `t >= exact_anchor_idx`, sets `G_t = exact_anchor_value` with zero variance (`S_t^2 = 0`).
    Stepping backward for `t = min(exact_anchor_idx, T) - 1, ..., 0`:
        `lambda_t = base_lambda * sigma_t^2 / (sigma_t^2 + S_{t+1}^2 + tau_step^2)`
        `G_t      = (1 - lambda_t) * v_t + lambda_t * G_{t+1}`
        `S_t^2    = (1 - lambda_t)^2 * sigma_t^2 + lambda_t^2 * (S_{t+1}^2 + tau_step^2)`

    Args:
        search_values: `[T]` or `[B, T]` midgame search value estimates (in a shared canonical
            frame if `player_signs is None`, or in player-to-move frame if `player_signs` is given).
        search_stds: `[T]` or `[B, T]` positive epistemic stds `sigma_t` per ply.
        exact_anchor_value: Scalar or `[B]` exact endgame score `z_ex` (in canonical frame when
            `player_signs` is provided, or matching `search_values`'s frame when `player_signs is None`).
        exact_anchor_idx: Int or `[B]` earliest ply index `t_ex in [0, T]` where the exact oracle
            triggers (`t_ex == T` uses `exact_anchor_value` as exact terminal boundary after ply `T-1`).
        base_lambda: Base trace weight `lambda_0 in (0, 1]` (default `0.80`).
        tau_step: Single-ply move/exploration drift std `tau_step >= 0`. If `None`, auto-scales
            per trajectory to `0.5 * median(search_stds)` (clamped `>= 1e-3`).
        player_signs: Optional `[T]` or `[B, T]` signs in `{-1, +1}` converting player-to-move
            values to canonical frame and back (handles Othello passes & alternating turns exactly).
        return_stds: If `True`, returns `(targets, target_stds)`; otherwise returns `targets`.

    Returns:
        Retrograde targets `[T]` / `[B, T]` (and optionally propagated target stds `S_t`).
    """
    if not (0.0 < float(base_lambda) <= 1.0):
        raise ValueError(f"base_lambda must be in (0, 1], got {base_lambda}.")

    orig_dtype = search_values.dtype if search_values.is_floating_point() else torch.float32
    squeeze_batch = search_values.ndim == 1
    if search_values.ndim == 1:
        v = search_values.float().unsqueeze(0)
        s = search_stds.to(device=v.device, dtype=torch.float32).unsqueeze(0)
        ps = player_signs.to(device=v.device, dtype=torch.float32).unsqueeze(0) if player_signs is not None else None
    elif search_values.ndim == 2:
        v = search_values.float()
        s = search_stds.to(device=v.device, dtype=torch.float32)
        ps = player_signs.to(device=v.device, dtype=torch.float32) if player_signs is not None else None
    else:
        raise ValueError(f"Expected 1D [T] or 2D [B, T] search_values, got shape {tuple(search_values.shape)}.")

    B, T = v.shape
    dev = v.device
    if T == 0:
        empty = torch.empty_like(search_values)
        return (empty, empty.clone()) if return_stds else empty

    # Convert to canonical frame if player_signs provided
    u = v * ps if ps is not None else v
    sig_sq = s.clamp_min(1e-5).pow(2)

    z_ex = torch.as_tensor(exact_anchor_value, device=dev, dtype=torch.float32).reshape(-1)
    if z_ex.numel() == 1:
        z_ex = z_ex.expand(B)
    anchor_idx = torch.as_tensor(exact_anchor_idx, device=dev, dtype=torch.long).reshape(-1)
    if anchor_idx.numel() == 1:
        anchor_idx = anchor_idx.expand(B)
    anchor_idx = anchor_idx.clamp(0, T)

    if tau_step is None:
        med_std = s.clamp_min(1e-5).median(dim=-1).values
        tau_sq = (0.5 * med_std).clamp_min(1e-3).pow(2).unsqueeze(-1).expand(B, T)  # [B, T]
    else:
        ts = torch.as_tensor(tau_step, device=dev, dtype=torch.float32).clamp_min(0.0)
        if ts.ndim == 0 or (ts.ndim == 1 and ts.numel() == 1):
            tau_sq = ts.reshape(1, 1).pow(2).expand(B, T)
        elif ts.ndim == 1 and not squeeze_batch and ts.numel() == B:
            tau_sq = ts.pow(2).unsqueeze(-1).expand(B, T)
        elif ts.ndim == 1 and ts.numel() == T:
            tau_sq = ts.pow(2).unsqueeze(0).expand(B, T)
        elif ts.ndim == 2 and tuple(ts.shape) == (B, T):
            tau_sq = ts.pow(2)
        else:
            raise ValueError(
                f"tau_step must be scalar, [B], [T], or [B, T]; got shape {tuple(ts.shape)} for (B={B}, T={T})."
            )

    lam0 = float(base_lambda)
    targets_can = torch.empty((B, T), device=dev, dtype=torch.float32)
    vars_out = torch.empty((B, T), device=dev, dtype=torch.float32)

    # Boundary state at ply T: exact terminal value with zero variance
    g_next = z_ex.clone()
    var_next = torch.zeros((B,), device=dev, dtype=torch.float32)

    for t in range(T - 1, -1, -1):
        is_exact = t >= anchor_idx  # [B] bool
        s2_t = sig_sq[:, t]
        fut_var = var_next + tau_sq[:, t]
        denom = (s2_t + fut_var).clamp_min(1e-12)
        lam_t = lam0 * (s2_t / denom)

        g_td = (1.0 - lam_t) * u[:, t] + lam_t * g_next
        var_td = (1.0 - lam_t).pow(2) * s2_t + lam_t.pow(2) * fut_var

        g_cur = torch.where(is_exact, z_ex, g_td)
        var_cur = torch.where(is_exact, torch.zeros_like(var_td), var_td)

        targets_can[:, t] = g_cur
        vars_out[:, t] = var_cur
        g_next = g_cur
        var_next = var_cur

    targets_out = targets_can * ps if ps is not None else targets_can
    stds_out = torch.sqrt(vars_out.clamp_min(0.0))

    if squeeze_batch:
        targets_out = targets_out.squeeze(0)
        stds_out = stds_out.squeeze(0)

    targets_out = targets_out.to(orig_dtype)
    stds_out = stds_out.to(orig_dtype)
    return (targets_out, stds_out) if return_stds else targets_out


def compute_low_variance_value_target(
    search_disc: torch.Tensor,
    search_std: torch.Tensor,
    exact_final_disc: Union[float, torch.Tensor],
    ply: Union[int, torch.Tensor],
    temp_drop_ply: int = 8,
    td_blend: float = 0.70,
    lambda_base: float = 0.96,
    player_signs: Optional[torch.Tensor] = None,
    *,
    exact_anchor_idx: Optional[Union[int, torch.Tensor]] = None,
    exact_endgame_ply: Optional[int] = None,
    tau_step: Optional[Union[float, torch.Tensor]] = None,
    early_td_blend: float = 0.95,
    explore_drift_scale: float = 1.0,
) -> torch.Tensor:
    """KataGo-inspired low-variance value target combining exact-anchored `TD(lambda_VoI)` with
    exploratory-ply variance reduction.

    Addresses self-play value-calibration drift (`L17 Val MAE`) caused by early-ply exploratory
    sampling (`ply < temp_drop_ply`) injecting off-policy blunder noise into `exact_final_disc`:
      1. **Exact Endgame Authority**: plies at or beyond the exact endgame threshold
         (`t >= exact_anchor_idx`, `ply >= exact_endgame_ply`, or `search_std <= 1e-4`) return
         100% exact `exact_final_disc` with zero bias and zero variance.
      2. **Greedy Midgame (`ply >= temp_drop_ply`)**: runs `compute_exact_anchored_td_voi` with
         high `lambda_base` (default `0.96`) and blends `td_blend * td_voi + (1 - td_blend) * exact`
         (`td_blend = 0.70-0.75`), dominating noisy Monte-Carlo outcomes while anchoring smoothly
         to exact retrograde endgame truth.
      3. **Early Exploratory Plies (`ply < temp_drop_ply`)**: inflates single-ply off-policy
         transition drift `tau_step` inside `TD(lambda_VoI)` by both exploratory proximity and
         realized canonical value jump `|u_{t+1} - u_t|` (closing the Kalman trace gate across
         exploratory blunders) AND smoothly ramps `eff_td_blend` up toward `early_td_blend`
         (default `0.95`), down-weighting noisy raw `exact_final_disc` on early exploratory plies.

    Args:
        search_disc: `[T]` or `[B, T]` search value estimates (in canonical frame if
            `player_signs is None`, or in player-to-move frame if `player_signs` is given).
        search_std: `[T]` or `[B, T]` non-negative epistemic stds per ply.
        exact_final_disc: Exact game outcome — scalar, `[B]` (canonical frame), or `[T]` / `[B, T]`
            (matching `search_disc`'s frame, e.g. per-sample `MetaZeroSample["exact_final_disc"]`).
        ply: Game ply index per step — scalar start ply `int`, `[T]`, or `[B, T]`.
        temp_drop_ply: Ply below which moves were sampled with high temperature (default `8`).
        td_blend: Weight on `TD(lambda_VoI)` vs raw `exact_final_disc` on greedy midgame plies
            (default `0.70`).
        lambda_base: Base trace weight `lambda_0 in (0, 1]` passed to `compute_exact_anchored_td_voi`
            (default `0.96`).
        player_signs: Optional `[T]` or `[B, T]` signs in `{-1, +1}` mapping player-to-move frame
            to canonical frame (handles Othello passes & alternating turns cleanly).
        exact_anchor_idx: Optional index `t_ex in [0, T]` (int or `[B]`) marking exact endgame plies.
        exact_endgame_ply: Optional ply threshold (`ply >= exact_endgame_ply`) marking exact endgame plies.
        tau_step: Optional base greedy single-ply drift std (scalar, `[B]`, `[T]`, or `[B, T]`).
        early_td_blend: Maximum TD blend weight at `ply = 0` (default `0.95`).
        explore_drift_scale: Multiplier on early-ply exploratory Kalman drift gating (default `1.0`;
            set `0.0` to disable exploratory drift gating while retaining `eff_td_blend` ramping).

    Returns:
        Low-variance value targets with the exact same shape and floating dtype as `search_disc`.
    """
    if not (0.0 <= float(td_blend) <= 1.0):
        raise ValueError(f"td_blend must be in [0, 1], got {td_blend}.")
    if not (0.0 <= float(early_td_blend) <= 1.0):
        raise ValueError(f"early_td_blend must be in [0, 1], got {early_td_blend}.")
    if not (0.0 < float(lambda_base) <= 1.0):
        raise ValueError(f"lambda_base must be in (0, 1], got {lambda_base}.")
    if int(temp_drop_ply) < 0:
        raise ValueError(f"temp_drop_ply must be >= 0, got {temp_drop_ply}.")

    orig_dtype = search_disc.dtype if search_disc.is_floating_point() else torch.float32
    squeeze_batch = search_disc.ndim == 1
    if search_disc.ndim == 1:
        v = search_disc.float().unsqueeze(0)
        s = search_std.to(device=v.device, dtype=torch.float32).unsqueeze(0)
        ps = player_signs.to(device=v.device, dtype=torch.float32).unsqueeze(0) if player_signs is not None else None
    elif search_disc.ndim == 2:
        v = search_disc.float()
        s = search_std.to(device=v.device, dtype=torch.float32)
        ps = player_signs.to(device=v.device, dtype=torch.float32) if player_signs is not None else None
    else:
        raise ValueError(f"Expected 1D [T] or 2D [B, T] search_disc, got shape {tuple(search_disc.shape)}.")

    B, T = v.shape
    dev = v.device
    if T == 0:
        return torch.empty_like(search_disc)

    u = v * ps if ps is not None else v

    # Resolve `ply` into `[B, T]` float tensor
    if isinstance(ply, int):
        ply_t = (int(ply) + torch.arange(T, device=dev, dtype=torch.float32)).unsqueeze(0).expand(B, T)
    else:
        pt = torch.as_tensor(ply, device=dev, dtype=torch.float32)
        if pt.ndim == 0 or (pt.ndim == 1 and pt.numel() == 1):
            ply_t = (pt.reshape(1) + torch.arange(T, device=dev, dtype=torch.float32)).unsqueeze(0).expand(B, T)
        elif pt.ndim == 1 and pt.numel() == T:
            ply_t = pt.unsqueeze(0).expand(B, T)
        elif pt.ndim == 2 and tuple(pt.shape) == (B, T):
            ply_t = pt
        else:
            raise ValueError(f"ply must be int, [T], or [B, T]; got shape {tuple(pt.shape)} for (B={B}, T={T}).")

    # Resolve `exact_final_disc` into canonical anchor `z_ex_can [B]` & native-frame `exact_per_ply [B, T]`
    ef = torch.as_tensor(exact_final_disc, device=dev, dtype=torch.float32)
    if ef.ndim == 0 or (ef.ndim == 1 and ef.numel() == 1):
        z_ex_can = ef.reshape(1).expand(B)
        exact_per_ply = (z_ex_can.unsqueeze(-1) * ps) if ps is not None else z_ex_can.unsqueeze(-1).expand(B, T)
    elif ef.ndim == 1 and not squeeze_batch and ef.numel() == B:
        z_ex_can = ef
        exact_per_ply = (z_ex_can.unsqueeze(-1) * ps) if ps is not None else z_ex_can.unsqueeze(-1).expand(B, T)
    elif ef.ndim == 1 and squeeze_batch and ef.numel() == T:
        ef_2d = ef.unsqueeze(0)
        exact_per_ply = ef_2d
        z_ex_can = (ef_2d * ps)[:, -1] if ps is not None else ef_2d[:, -1]
    elif ef.ndim == 2 and tuple(ef.shape) == (B, T):
        exact_per_ply = ef
        z_ex_can = (ef * ps)[:, -1] if ps is not None else ef[:, -1]
    else:
        raise ValueError(
            f"exact_final_disc shape {tuple(ef.shape)} incompatible with search_disc shape {tuple(search_disc.shape)}."
        )

    # Determine exact-solved endgame mask `is_exact [B, T]` and retrograde `anchor_idx [B]`
    t_grid = torch.arange(T, device=dev, dtype=torch.long).unsqueeze(0).expand(B, T)
    if exact_anchor_idx is not None:
        a_idx = torch.as_tensor(exact_anchor_idx, device=dev, dtype=torch.long).reshape(-1)
        if a_idx.numel() == 1:
            a_idx = a_idx.expand(B)
        anchor_idx = a_idx.clamp(0, T)
        is_exact = t_grid >= anchor_idx.unsqueeze(-1)
    elif exact_endgame_ply is not None:
        is_exact = ply_t >= float(exact_endgame_ply)
        big_t = torch.full((B, T), T, device=dev, dtype=torch.long)
        anchor_idx = torch.where(is_exact, t_grid, big_t).amin(dim=-1)
    else:
        is_exact = s <= 1e-4
        if bool(is_exact.any().item()):
            # Anchor at earliest index of trailing exact-solved suffix (or T if terminal isn't exact)
            not_exact = (~is_exact).to(torch.long)
            last_non_exact = torch.where(not_exact > 0, t_grid, torch.full_like(t_grid, -1)).amax(dim=-1)
            anchor_idx = (last_non_exact + 1).clamp(0, T)
        else:
            anchor_idx = torch.full((B,), T, device=dev, dtype=torch.long)

    # Construct base greedy per-ply drift `tau_base [B, T]`
    if tau_step is None:
        # Median over non-exact plies when available so exact 0-std plies don't collapse tau_base
        s_non_exact = torch.where(is_exact, torch.full_like(s, float("nan")), s.clamp_min(1e-5))
        med_std = torch.nanmedian(s_non_exact, dim=-1).values
        fallback_med = s.clamp_min(1e-5).median(dim=-1).values
        med_std = torch.where(torch.isfinite(med_std), med_std, fallback_med)
        tau_base = (0.5 * med_std).clamp_min(1e-3).unsqueeze(-1).expand(B, T)
    else:
        ts = torch.as_tensor(tau_step, device=dev, dtype=torch.float32).clamp_min(0.0)
        if ts.ndim == 0 or (ts.ndim == 1 and ts.numel() == 1):
            tau_base = ts.reshape(1, 1).expand(B, T)
        elif ts.ndim == 1 and not squeeze_batch and ts.numel() == B:
            tau_base = ts.unsqueeze(-1).expand(B, T)
        elif ts.ndim == 1 and ts.numel() == T:
            tau_base = ts.unsqueeze(0).expand(B, T)
        elif ts.ndim == 2 and tuple(ts.shape) == (B, T):
            tau_base = ts
        else:
            raise ValueError(
                f"tau_step must be scalar, [B], [T], or [B, T]; got shape {tuple(ts.shape)} for (B={B}, T={T})."
            )

    # Inflate single-ply Kalman drift on early exploratory plies (`ply < temp_drop_ply`)
    # using both exploratory proximity and observed canonical jump |u_{t+1} - u_t|.
    tdp = int(temp_drop_ply)
    if tdp > 0:
        is_early = ply_t < float(tdp)
        early_frac = ((float(tdp) - ply_t) / float(tdp)).clamp(0.0, 1.0)
    else:
        is_early = torch.zeros((B, T), device=dev, dtype=torch.bool)
        early_frac = torch.zeros((B, T), device=dev, dtype=torch.float32)

    if tdp > 0 and float(explore_drift_scale) > 0.0:
        u_next = torch.empty_like(u)
        if T > 1:
            u_next[:, :-1] = u[:, 1:]
        u_next[:, -1] = z_ex_can
        step_jump = (u_next - u).abs()
        tau_explore = float(explore_drift_scale) * torch.sqrt(
            (4.0 * early_frac).pow(2) + (step_jump * is_early.float()).pow(2)
        )
        tau_mat = torch.where(is_early, torch.sqrt(tau_base.pow(2) + tau_explore.pow(2)), tau_base)
    else:
        tau_mat = tau_base

    # Compute exact-anchored TD(lambda_VoI)
    td_voi = compute_exact_anchored_td_voi(
        v,
        s,
        z_ex_can,
        anchor_idx,
        base_lambda=float(lambda_base),
        tau_step=tau_mat,
        player_signs=ps,
        return_stds=False,
    )

    # Blend TD(lambda_VoI) with raw exact_final_disc, ramping down raw exact_final_disc
    # weight on early exploratory plies (`ply < temp_drop_ply`).
    high_blend = max(float(td_blend), float(early_td_blend))
    eff_td_blend = float(td_blend) + (high_blend - float(td_blend)) * early_frac
    blended = eff_td_blend * td_voi + (1.0 - eff_td_blend) * exact_per_ply

    # Guarantee 100% exact endgame targets on all exact-solved plies
    out = torch.where(is_exact, exact_per_ply, blended)
    if squeeze_batch:
        out = out.squeeze(0)
    return out.to(orig_dtype)


# ---------------------------------------------------------------------------
# 2. Weighted / Masked Helpers (AMP-Safe & DDP Zero-Unused-Param Safe)
# ---------------------------------------------------------------------------


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Compute weighted mean over `[B]` with strict zero-anchor when weights sum to 0."""
    w = weights.float().clamp_min(0.0)
    w_sum = w.sum()
    if float(w_sum.detach().item()) <= 1e-8:
        return 0.0 * values.float().sum()
    return (values.float() * w).sum() / w_sum.clamp_min(1e-8) + 0.0 * values.float().sum()


def _weighted_policy_kl(
    logits: torch.Tensor,
    target: Optional[torch.Tensor],
    *,
    legal_mask: Optional[torch.Tensor] = None,
    sample_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weighted legal-masked policy KL (soft targets) or NLL (hard targets) with DDP zero-anchor.

    For soft targets `p`, returns true KL divergence `sum_a p_a (log p_a - log q_a) >= 0`
    (identical gradients to cross-entropy w.r.t. `logits`, strictly non-negative).
    """
    logits_f = logits.float()
    zero_anchor = 0.0 * logits_f.sum()
    if target is None:
        z = torch.zeros((), device=logits.device, dtype=torch.float32)
        return zero_anchor, z, z

    safe_lm, _ = _safe_legal_mask(logits_f, legal_mask)
    neg_inf = torch.tensor(-1e4, device=logits.device, dtype=torch.float32)
    masked_logits = torch.where(safe_lm, logits_f, neg_inf)
    log_probs = F.log_softmax(masked_logits, dim=-1)

    sw = sample_weights.to(device=logits.device, dtype=torch.float32).clamp_min(0.0)

    if target.ndim == 1:
        tgt = target.to(device=logits.device, dtype=torch.long)
        valid = (tgt >= 0) & (sw > 0.0)
        eff_w = sw * valid.float()
        if float(eff_w.sum().detach().item()) <= 1e-8:
            z = torch.zeros((), device=logits.device, dtype=torch.float32)
            return zero_anchor, z, z
        safe_tgt = tgt.clamp_min(0)
        nll = -log_probs.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
        loss = (nll * eff_w).sum() / eff_w.sum().clamp_min(1e-8) + zero_anchor
        with torch.no_grad():
            preds = masked_logits.argmax(dim=-1)
            acc = ((preds == safe_tgt).float() * valid.float()).sum() / valid.float().sum().clamp_min(1.0)
            v_cnt = valid.float().sum()
        return loss, acc, v_cnt

    # Soft target distribution `[B, A]`
    tgt_p = target.to(device=logits.device, dtype=torch.float32).clamp_min(0.0)
    if legal_mask is not None:
        tgt_p = tgt_p * safe_lm.float()
    row_sum = tgt_p.sum(dim=-1)
    valid = (row_sum > 1e-6) & (sw > 0.0)
    eff_w = sw * valid.float()
    if float(eff_w.sum().detach().item()) <= 1e-8:
        z = torch.zeros((), device=logits.device, dtype=torch.float32)
        return zero_anchor, z, z

    p_norm = tgt_p / row_sum.clamp_min(1e-7).unsqueeze(-1)
    # True KL(p || q) = sum p * (log(p) - log(q)) >= 0
    log_p = torch.where(p_norm > 1e-12, torch.log(p_norm.clamp_min(1e-12)), torch.zeros_like(p_norm))
    kl_row = (p_norm * (log_p - log_probs)).sum(dim=-1).clamp_min(0.0)
    loss = (kl_row * eff_w).sum() / eff_w.sum().clamp_min(1e-8) + zero_anchor
    with torch.no_grad():
        preds = masked_logits.argmax(dim=-1)
        best = p_norm.argmax(dim=-1)
        acc = ((preds == best).float() * valid.float()).sum() / valid.float().sum().clamp_min(1.0)
        v_cnt = valid.float().sum()
    return loss, acc, v_cnt


def _wdl_probs_from_target(
    y: torch.Tensor,
    wdl_target: Optional[torch.Tensor],
    draw_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(wdl_soft_probs [B, 3], wdl_hard_cls [B])`."""
    if wdl_target is None:
        cls = torch.ones_like(y, dtype=torch.long)
        cls = torch.where(y < -draw_threshold, torch.zeros_like(cls), cls)
        cls = torch.where(y > draw_threshold, torch.full_like(cls, 2), cls)
        return F.one_hot(cls, num_classes=3).float(), cls
    if wdl_target.ndim == 1:
        cls = wdl_target.to(device=y.device, dtype=torch.long)
        return F.one_hot(cls.clamp(0, 2), num_classes=3).float(), cls
    probs = wdl_target.to(device=y.device, dtype=torch.float32).clamp_min(0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-7)
    return probs, probs.argmax(dim=-1)


# ---------------------------------------------------------------------------
# 3. Unified MetaZeroLossConfig & MetaZeroLoss
# ---------------------------------------------------------------------------


@dataclass
class MetaZeroLossConfig:
    """Hyperparameters & Exp-1 calibrated weights for `MetaZeroLoss`."""

    # Distributional & calibration parameters
    sigma_bins: float = 1.5
    huber_beta: float = 2.0
    draw_threshold: float = 0.5
    min_std: float = 0.25
    max_std: float = 64.0
    gnll_detach_mean: bool = True

    # Exp-1 calibrated primary head weights
    w_huber: float = 1.0
    w_hl_gauss: float = 0.25
    w_wdl: float = 1.0
    w_gnll: float = 0.15
    w_policy: float = 1.0
    w_opp_policy: float = 0.25
    w_ownership: float = 0.5
    ownership_loss_type: str = "bce"  # "bce" | "mse"

    # Epistemic calibration against root search surprise |v_search - v_prior|
    surprise_var_blend: float = 0.35

    # Mid-layer (L/2) metacognitive self-distillation weights
    w_mid_total: float = 0.35
    w_mid_huber: float = 1.0
    w_mid_gnll: float = 0.25
    w_mid_wdl: float = 0.8
    w_mid_policy: float = 1.0
    mid_teacher_value_blend: float = 0.25
    mid_teacher_wdl_blend: float = 0.50
    mid_gap_var_blend: float = 0.35

    def __post_init__(self) -> None:
        if self.sigma_bins <= 0.0:
            raise ValueError(f"sigma_bins must be > 0, got {self.sigma_bins}.")
        if self.ownership_loss_type not in ("bce", "mse"):
            raise ValueError(
                f"ownership_loss_type must be 'bce' or 'mse', got '{self.ownership_loss_type}'."
            )
        for name in ("surprise_var_blend", "mid_teacher_value_blend", "mid_teacher_wdl_blend", "mid_gap_var_blend"):
            val = float(getattr(self, name))
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {val}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MetaZeroLoss(nn.Module):
    """Unified MetaZero-F_BV RL + Metacognitive Self-Distillation Loss (`HopfV6MetaNet` & `HopfV6Net`)."""

    def __init__(self, cfg: Optional[MetaZeroLossConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or MetaZeroLossConfig()

    def forward(
        self,
        out: Any,
        value_target: torch.Tensor,
        *,
        wdl_target: Optional[torch.Tensor] = None,
        policy_target: Optional[torch.Tensor] = None,
        legal_mask: Optional[torch.Tensor] = None,
        has_policy: Optional[torch.Tensor] = None,
        opp_policy_target: Optional[torch.Tensor] = None,
        opp_legal_mask: Optional[torch.Tensor] = None,
        ownership_target: Optional[torch.Tensor] = None,
        search_surprise: Optional[torch.Tensor] = None,
        is_weights: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        c = self.cfg
        dev = out.value_mean.device
        y = value_target.to(device=dev, dtype=torch.float32).reshape(-1)
        B = y.shape[0]

        v_mean = out.value_mean.float()
        v_std = out.value_std.float().clamp(min=c.min_std, max=c.max_std)

        # Importance-sampling weights `[B]` (Epistemic Priority Replay bias correction)
        if is_weights is None:
            w_is = torch.ones((B,), device=dev, dtype=torch.float32)
        else:
            w_is = is_weights.to(device=dev, dtype=torch.float32).reshape(B).clamp_min(0.0)

        # ------------------------------------------------------------------
        # 1. Exact-Anchored Distributional Value Loss (HL-Gauss + Huber + WDL)
        # ------------------------------------------------------------------
        dist_logits = (
            out.disc_dist_logits
            if getattr(out, "disc_dist_logits", None) is not None
            else getattr(out, "score_dist_logits", None)
        )
        bin_centers = getattr(out, "score_bin_centers", None)
        if dist_logits is not None and bin_centers is not None:
            dist_f = dist_logits.float()
            hl_probs = hl_gauss_target_probs(y, bin_centers.to(dev), sigma_bins=c.sigma_bins)
            hl_row = -(hl_probs * F.log_softmax(dist_f, dim=-1)).sum(dim=-1)
            loss_hl = _weighted_mean(hl_row, w_is)
        else:
            loss_hl = torch.zeros((), device=dev, dtype=torch.float32)

        huber_row = F.smooth_l1_loss(v_mean, y, beta=c.huber_beta, reduction="none")
        loss_huber = _weighted_mean(huber_row, w_is)

        wdl_f = out.wdl_logits.float()
        wdl_probs_tgt, wdl_cls = _wdl_probs_from_target(y, wdl_target, c.draw_threshold)
        wdl_row = -(wdl_probs_tgt * F.log_softmax(wdl_f, dim=-1)).sum(dim=-1)
        loss_wdl = _weighted_mean(wdl_row, w_is)
        with torch.no_grad():
            wdl_acc = (wdl_f.argmax(dim=-1) == wdl_cls).float().mean()

        # ------------------------------------------------------------------
        # 2. Metacognitive Epistemic Calibration Loss (GNLL + Search Surprise)
        # ------------------------------------------------------------------
        mu_for_nll = v_mean.detach() if c.gnll_detach_mean else v_mean
        realized_err_sq = (y - mu_for_nll).pow(2)
        if search_surprise is not None and c.surprise_var_blend > 0.0:
            surp_sq = search_surprise.to(device=dev, dtype=torch.float32).reshape(B).pow(2)
            b_s = float(c.surprise_var_blend)
            target_var = (1.0 - b_s) * realized_err_sq + b_s * surp_sq
        else:
            target_var = realized_err_sq
        gnll_row = 0.5 * (target_var / v_std.pow(2) + 2.0 * torch.log(v_std))
        loss_gnll = _weighted_mean(gnll_row, w_is)

        # ------------------------------------------------------------------
        # 3. F_BV Improved Policy KL (Playout-Cap Masked) + Opp-Policy + Go Own
        # ------------------------------------------------------------------
        if has_policy is not None:
            pol_mask_b = has_policy.to(device=dev, dtype=torch.float32).reshape(B).clamp(0.0, 1.0)
        else:
            pol_mask_b = torch.ones((B,), device=dev, dtype=torch.float32)
        pol_weights = w_is * pol_mask_b

        loss_pol, pol_acc, pol_valid_cnt = _weighted_policy_kl(
            out.policy_logits,
            policy_target,
            legal_mask=legal_mask,
            sample_weights=pol_weights,
        )

        opp_logits = getattr(out, "opp_policy_logits", None)
        if opp_logits is not None:
            loss_opp, opp_acc, _ = _weighted_policy_kl(
                opp_logits,
                opp_policy_target,
                legal_mask=opp_legal_mask,
                sample_weights=w_is,
            )
        else:
            loss_opp = torch.zeros((), device=dev, dtype=torch.float32)
            opp_acc = torch.zeros((), device=dev, dtype=torch.float32)

        own_logits = getattr(out, "ownership_logits", None)
        if own_logits is not None:
            own_f = own_logits.float()
            if ownership_target is not None:
                own_t = ownership_target.to(device=dev, dtype=torch.float32)
                if c.ownership_loss_type == "bce":
                    own_p = 0.5 * (own_t.clamp(-1.0, 1.0) + 1.0)
                    own_row = F.binary_cross_entropy_with_logits(
                        own_f, own_p, reduction="none"
                    ).mean(dim=(-2, -1))
                else:
                    own_row = F.mse_loss(
                        torch.tanh(own_f), own_t.clamp(-1.0, 1.0), reduction="none"
                    ).mean(dim=(-2, -1))
                loss_own = _weighted_mean(own_row, w_is)
            else:
                loss_own = 0.0 * own_f.sum()
        else:
            loss_own = torch.zeros((), device=dev, dtype=torch.float32)

        final_total = (
            c.w_huber * loss_huber
            + c.w_hl_gauss * loss_hl
            + c.w_wdl * loss_wdl
            + c.w_gnll * loss_gnll
            + c.w_policy * loss_pol
            + c.w_opp_policy * loss_opp
            + c.w_ownership * loss_own
        )

        # ------------------------------------------------------------------
        # 4. Mid-Layer (L/2) Metacognitive Self-Distillation (HopfV6MetaNet)
        # ------------------------------------------------------------------
        mid_v = getattr(out, "mid_value_mean", None)
        mid_std = getattr(out, "mid_value_std", None)
        mid_wdl = getattr(out, "mid_wdl_logits", None)
        mid_pol = getattr(out, "mid_policy_logits", None)

        has_mid = (
            mid_v is not None
            and mid_std is not None
            and mid_wdl is not None
            and mid_pol is not None
        )

        if has_mid:
            mv = mid_v.float()
            ms = mid_std.float().clamp(min=c.min_std, max=c.max_std)
            mwdl = mid_wdl.float()

            # Distill blend of exact-anchored target and deep backbone mean into L/2 value
            b_v = float(c.mid_teacher_value_blend)
            mid_y = (1.0 - b_v) * y + b_v * v_mean.detach()
            loss_mid_huber = _weighted_mean(
                F.smooth_l1_loss(mv, mid_y, beta=c.huber_beta, reduction="none"), w_is
            )

            # Calibrate L/2 std against BOTH realized error AND mid-vs-deep discrepancy!
            mv_det = mv.detach() if c.gnll_detach_mean else mv
            b_g = float(c.mid_gap_var_blend)
            mid_err_sq = (1.0 - b_g) * (y - mv_det).pow(2) + b_g * (v_mean.detach() - mv_det).pow(2)
            loss_mid_gnll = _weighted_mean(
                0.5 * (mid_err_sq / ms.pow(2) + 2.0 * torch.log(ms)), w_is
            )

            # Distill deep WDL posterior blended with ground-truth WDL
            deep_wdl_probs = F.softmax(wdl_f.detach(), dim=-1)
            b_w = float(c.mid_teacher_wdl_blend)
            mid_wdl_tgt = (1.0 - b_w) * wdl_probs_tgt + b_w * deep_wdl_probs
            loss_mid_wdl = _weighted_mean(
                -(mid_wdl_tgt * F.log_softmax(mwdl, dim=-1)).sum(dim=-1), w_is
            )

            # Distill search's improved policy pi_FBV on full-cap rows AND detached deep policy
            # on fast-cap rows (so L/2 policy sharpens on 100% of positions!).
            safe_lm, _ = _safe_legal_mask(out.policy_logits.float(), legal_mask)
            neg_inf = torch.tensor(-1e4, device=dev, dtype=torch.float32)
            deep_pol_probs = F.softmax(
                torch.where(safe_lm, out.policy_logits.detach().float(), neg_inf), dim=-1
            )

            if policy_target is not None:
                if policy_target.ndim == 1:
                    tgt_i = policy_target.to(device=dev, dtype=torch.long)
                    valid_i = (tgt_i >= 0) & (pol_mask_b > 0.5)
                    tgt_soft = F.one_hot(
                        tgt_i.clamp_min(0), num_classes=deep_pol_probs.shape[-1]
                    ).float()
                    mid_pol_tgt = torch.where(valid_i.unsqueeze(-1), tgt_soft, deep_pol_probs)
                else:
                    tgt_p = policy_target.to(device=dev, dtype=torch.float32).clamp_min(0.0)
                    tgt_p = tgt_p * safe_lm.float()
                    r_sum = tgt_p.sum(dim=-1)
                    valid_p = (r_sum > 1e-6) & (pol_mask_b > 0.5)
                    tgt_norm = tgt_p / r_sum.clamp_min(1e-7).unsqueeze(-1)
                    mid_pol_tgt = torch.where(valid_p.unsqueeze(-1), tgt_norm, deep_pol_probs)
            else:
                mid_pol_tgt = deep_pol_probs

            loss_mid_pol, mid_pol_acc, _ = _weighted_policy_kl(
                mid_pol,
                mid_pol_tgt,
                legal_mask=legal_mask,
                sample_weights=w_is,
            )

            mid_total = (
                c.w_mid_huber * loss_mid_huber
                + c.w_mid_gnll * loss_mid_gnll
                + c.w_mid_wdl * loss_mid_wdl
                + c.w_mid_policy * loss_mid_pol
            )
            total = final_total + c.w_mid_total * mid_total
        else:
            total = final_total

        with torch.no_grad():
            metrics: dict[str, float] = {
                "loss_total": float(total.item()),
                "loss_final": float(final_total.item()),
                "loss_huber": float(loss_huber.item()),
                "loss_hl_gauss": float(loss_hl.item()),
                "loss_wdl": float(loss_wdl.item()),
                "loss_gnll": float(loss_gnll.item()),
                "loss_policy": float(loss_pol.item()),
                "loss_opp_policy": float(loss_opp.item()),
                "loss_ownership": float(loss_own.item()),
                "value_mae": float((v_mean - y).abs().mean().item()),
                "wdl_acc": float(wdl_acc.item()),
                "policy_top1": float(pol_acc.item()),
                "policy_valid_frac": float(pol_valid_cnt.item()) / max(1.0, float(B)),
                "opp_policy_top1": float(opp_acc.item()),
                "mean_std": float(v_std.mean().item()),
            }
            if has_mid:
                metrics.update(
                    {
                        "loss_mid_total": float(mid_total.item()),
                        "loss_mid_huber": float(loss_mid_huber.item()),
                        "loss_mid_gnll": float(loss_mid_gnll.item()),
                        "loss_mid_wdl": float(loss_mid_wdl.item()),
                        "loss_mid_policy": float(loss_mid_pol.item()),
                        "mid_value_mae": float((mv - y).abs().mean().item()),
                        "mid_mean_std": float(ms.mean().item()),
                        "mid_policy_top1": float(mid_pol_acc.item()),
                    }
                )
        return total, metrics
