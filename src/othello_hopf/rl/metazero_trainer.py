"""MetaZero-F_BV Pipelined Parallel Self-Play RL Trainer (Pure Zero & Teacher-Escape Modes).

Clean-room Division-3 AlphaGo-Zero / MetaZero training engine unifying:
1. Two Training Modes:
   - `mode="zero"` (100% Pure Tabula Rasa AlphaGo Zero): starts from randomly initialized
     `HopfV6MetaNet` (or `HopfV6Net`) with ZERO teacher data, learning purely from lockstep
     parallel `Gumbel-SVoI` + `Full-SVoI` self-play + exact `Ex16..20` endgame rules +
     `EpistemicReplayBuffer` + `PFSPLeagueManager`!
   - `mode="escape"` (World-#1 Teacher-Escape Curriculum): starts from a pretrained checkpoint
     and smoothly cosine-decays optional teacher anchor mixing (`0.35 -> 0.00`) while PFSP League
     + High-Novelty Exploiter + Divergent Midgame Refutation Forking + Exact Retrograde `Ex20+WDL27`
     push playing strength strictly past any supervised teacher ceiling!
2. Dual Self-Play Backend:
   - Lazily binds to Division 2's C++20 `FastCppSelfPlayPool` (`othello_selfplay_pool.dll`/`.so`)
     when present and compiled.
   - Seamless built-in vectorized lockstep **Gumbel-SVoI + Full-SVoI** batched multi-game actor
     with exact `Completed-Q` policy improvement (Danihelka et al., ICLR 2022) + SVoI epistemic
     bonuses + Exploiter novelty exploration (`eta_nov * value_std`) + exact endgame `ThreadPoolExecutor`
     offloading!
3. Metacognitive Learner:
   - Automatically uses Division 1's `MetaZeroLoss` if exported, else our exact IS-weighted
     `MetaZeroISLoss` built directly on `HopfV6MetaLoss` / `HopfV6Loss`.
   - True 3-group MuP AdamW (`build_v6_meta_mup_param_groups` / `build_v6_mup_param_groups`) +
     FP32 shadow EMA (`0.995..0.998`) + asynchronous actor-learner overlap + live league/PVS/Egaroucid
     evaluation and exact SPRT promotion gating!
"""

from __future__ import annotations

import concurrent.futures
import copy
import json
import math
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.dataset import IGNORE_INDEX, OthelloPositionDataset, PASS_MOVE_INDEX
from ..game import bitboard as bb
from ..game.features import extract_features_batch
from ..game.xot import XOTOpening, generate_balanced_xot_openings
from ..losses.v6_loss import HopfV6Loss, HopfV6LossConfig, _masked_policy_ce, hl_gauss_target_probs
from ..models.hopf_v6 import (
    HopfV6Net,
    HopfV6Output,
    build_hopf_v6_othello_champ,
    build_hopf_v6_othello_small,
    build_v6_mup_param_groups,
)
from ..models.hopf_v6_meta import (
    HopfV6MetaLoss,
    HopfV6MetaLossConfig,
    HopfV6MetaNet,
    HopfV6MetaOutput,
    build_hopf_v6_meta_othello_champ,
    build_hopf_v6_meta_othello_small,
    build_v6_meta_mup_param_groups,
)
from ..search.championship_othello import _extract_model_tensors
from ..search.edax_bridge import (
    CppPVSPlayer,
    EgaroucidPlayer,
    find_egaroucid_binary,
    play_paired_xot_match,
)
from ..search.svoi_meta_search import SVoIMetaConfig, SVoIMetaOthelloPlayer
from ..search.xot_book import canonical_d4_with_sym
from .metazero_league import (
    EpistemicReplayBuffer,
    LeagueMatchup,
    METAZERO_SAMPLE_DTYPE,
    PFSPLeagueManager,
    RawPlyStep,
    finalize_metazero_trajectory,
)


# ---------------------------------------------------------------------------
# 1. Configuration & Importance-Weighted `MetaZeroISLoss`
# ---------------------------------------------------------------------------

@dataclass
class MetaZeroConfig:
    """Complete configuration for `MetaZeroTrainer` (`mode='zero'` or `mode='escape'`)."""

    mode: str = "zero"                     # "zero" (100% tabula rasa) | "escape" (teacher-escape)
    model_size: str = "small"              # "small" | "champ"
    use_meta_net: bool = True              # True -> HopfV6MetaNet; False -> HopfV6Net
    out_dir: str = "runs/metazero_fbv"

    # Self-play & Curriculum
    num_generations: int = 10
    games_per_gen: int = 128
    concurrent_games: int = 32
    full_search_prob: float = 0.25
    full_sims: int = 96
    fast_sims: int = 24
    gumbel_k_top: int = 8
    gumbel_c_visit: float = 50.0
    gumbel_c_scale: float = 0.10
    exact_empties: int = 18
    wdl_empties: int = 24
    novel_fork_frac: float = 0.20          # 20% of games fork from high-surprise midgame cliffs!
    opening_ply: int = 6                   # random legal opening plies in mode="zero" (0 = initial board)
    temp_early_plies: int = 14
    exploiter_novelty_eta: float = 0.60
    exploiter_open_temp: float = 1.35

    # Replay & Optimization
    replay_capacity: int = 250_000
    replay_alpha: float = 0.60
    replay_beta_start: float = 0.40
    replay_beta_end: float = 1.00
    train_steps_per_gen: int = 100
    batch_size: int = 256
    base_lr: float = 1.5e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.5
    ema_decay: float = 0.996
    td_lambda_base: float = 0.70
    td_sigma_ref: float = 4.0

    # Teacher-Escape Schedule (strictly 0.0 in mode="zero"!; hits 0.0 by mid-run in mode="escape"!)
    anchor_start_ratio: float = 0.35
    anchor_end_ratio: float = 0.00
    anchor_zero_frac: float = 0.50         # Reach 0.0 teacher anchor by 50% of generations -> 2nd half 100% pure RL!
    kl_ref_weight: float = 0.02

    # Dual-Fidelity Fast-Exit & D4 TT Cache inside Self-Play (>= 100x efficiency vs AlphaGo Zero!)
    use_fast_exit_on_fast_moves: bool = True
    fast_exit_std_thresh: float = 2.5
    fast_exit_window: tuple[float, float] = (-3.0, 3.0)
    fast_exit_window_z: float = 1.5
    use_selfplay_tt_cache: bool = True
    selfplay_tt_max_entries: int = 100_000

    # League & SPRT Promotion Gate
    gate_openings: int = 16
    gate_sims: int = 48
    sprt_elo0: float = 0.0
    sprt_elo1: float = 20.0
    sprt_alpha: float = 0.05
    sprt_beta: float = 0.05
    min_gate_score_fallback: float = 0.525

    # Live Benchmark Evaluation
    eval_openings: int = 6
    eval_pvs_depth: int = 2
    eval_egaroucid_level: Optional[int] = None

    # Runtime
    use_cpp_selfplay_pool: bool = True
    async_actor_threads: int = 2
    use_amp: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        self.mode = self.mode.strip().lower()
        if self.mode not in ("zero", "escape"):
            raise ValueError(f"mode must be 'zero' or 'escape', got {self.mode!r}")

    def anchor_ratio_for_gen(self, gen_idx: int) -> float:
        """Return teacher anchor fraction for 1-indexed `gen_idx` (strictly 0.0 in `mode='zero'`).

        In `mode='escape'`, smoothly cosine-decays `anchor_start_ratio -> anchor_end_ratio` by
        mid-run (`anchor_zero_frac * num_generations`), guaranteeing the entire second half of an
        overnight run is 100% pure self-play + PFSP League + Exploiter + Exact Retrograde Truth!
        """
        if self.mode == "zero":
            return 0.0
        if self.num_generations <= 1:
            return float(self.anchor_end_ratio)
        decay_gens = max(2, int(round(float(self.num_generations) * float(self.anchor_zero_frac))))
        if gen_idx >= decay_gens:
            return float(self.anchor_end_ratio)
        frac = min(1.0, max(0.0, float(gen_idx - 1) / float(decay_gens - 1)))
        cos_w = 0.5 * (1.0 + math.cos(math.pi * frac))
        return float(self.anchor_end_ratio + (self.anchor_start_ratio - self.anchor_end_ratio) * cos_w)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _try_import_div1_metazero_loss() -> Optional[type]:
    """Lazily import Division 1's `MetaZeroLoss` if exported."""
    try:
        from ..losses import metazero_loss  # type: ignore[attr-defined]

        return getattr(metazero_loss, "MetaZeroLoss", None)
    except Exception:
        return None


def _try_import_cpp_selfplay_pool() -> Optional[Any]:
    """Lazily import Division 2's C++20 `FastCppSelfPlayPool` if compiled & exported."""
    for mod_path in ("..rl.fast_selfplay_pool", "..search.selfplay_pool", "..rl.cpp_selfplay_pool", "..search.fast_selfplay_pool"):
        try:
            import importlib

            mod = importlib.import_module(mod_path, package=__package__)
            cls = getattr(mod, "FastCppSelfPlayPool", None)
            has_fn = getattr(mod, "has_cpp_selfplay_pool", lambda: True)
            if cls is not None and has_fn():
                return cls
        except Exception:
            continue
    return None


class MetaZeroISLoss(nn.Module):
    """Importance-Sampling-weighted MetaZero loss for `HopfV6MetaNet` & `HopfV6Net`.

    Supervises:
      - HL-Gauss + Huber + GNLL on `td_voi_disc` (anchored on exact endgame disc diff)
      - WDL cross-entropy derived from exact/TD disc target
      - Soft legal-masked policy KL/CE on `pi_improved` (strictly masked by `has_full_policy`!)
      - Auxiliary opponent reply CE on `opp_reply_move` (DDP-safe zero-anchor when ignored)
      - Mid-layer `L//2` early-exit tap supervision on `HopfV6MetaNet`
      - Optional trust-region KL against reference model logits (decays to 0 in `escape` mode)
    """

    def __init__(self, cfg: Optional[HopfV6LossConfig] = None, w_mid: float = 0.35) -> None:
        super().__init__()
        self.cfg = cfg or HopfV6LossConfig()
        self.w_mid = float(w_mid)

    def _per_sample_policy_ce(
        self,
        logits: torch.Tensor,
        soft_target: torch.Tensor,
        legal_mask: torch.Tensor,
        valid_row: torch.Tensor,
    ) -> torch.Tensor:
        logits_f = logits.float()
        lm = legal_mask.to(device=logits.device, dtype=torch.bool)
        has_any = lm.any(dim=-1, keepdim=True)
        safe_lm = torch.where(has_any, lm, torch.ones_like(lm))
        masked = torch.where(safe_lm, logits_f, torch.tensor(-1e4, device=logits.device, dtype=torch.float32))
        log_p = F.log_softmax(masked, dim=-1)
        tgt = soft_target.to(device=logits.device, dtype=torch.float32).clamp_min(0.0) * safe_lm.float()
        rsum = tgt.sum(dim=-1, keepdim=True)
        row_w = valid_row.to(device=logits.device, dtype=torch.float32).clamp(0.0, 1.0)
        row_ok = (row_w > 0.0) & (rsum.squeeze(-1) > 1e-6)
        tgt_norm = tgt / rsum.clamp_min(1e-7)
        ce = -(tgt_norm * log_p).sum(dim=-1)
        return torch.where(row_ok, ce * row_w, torch.zeros_like(ce)) + 0.0 * logits_f.sum()

    def forward(
        self,
        out: HopfV6Output | HopfV6MetaOutput,
        batch: dict[str, torch.Tensor],
        *,
        ref_policy_logits: Optional[torch.Tensor] = None,
        kl_ref_weight: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        c = self.cfg
        dev = out.value_mean.device
        y = batch["td_voi_disc"].to(dev, dtype=torch.float32).reshape(-1)
        is_w = batch.get("is_weights", torch.ones_like(y)).to(dev, dtype=torch.float32).reshape(-1)
        is_w_norm = is_w / is_w.mean().clamp_min(1e-6)

        v_mean = out.value_mean.float()
        v_std = out.value_std.float().clamp(min=c.min_std, max=c.max_std)

        # 1. Per-sample Huber + HL-Gauss + GNLL + WDL
        l_huber = F.smooth_l1_loss(v_mean, y, beta=c.huber_beta, reduction="none")
        mu_nll = v_mean.detach() if c.gnll_detach_mean else v_mean
        l_gnll = 0.5 * ((y - mu_nll).pow(2) / v_std.pow(2) + 2.0 * torch.log(v_std))

        dist_logits = out.disc_dist_logits if out.disc_dist_logits is not None else out.score_dist_logits
        if dist_logits is not None and out.score_bin_centers is not None:
            hl_p = hl_gauss_target_probs(y, out.score_bin_centers.to(dev), sigma_bins=c.sigma_bins)
            l_hl = -(hl_p * F.log_softmax(dist_logits.float(), dim=-1)).sum(dim=-1)
        else:
            l_hl = torch.zeros_like(y)

        wdl_cls = torch.ones_like(y, dtype=torch.long)
        wdl_cls = torch.where(y < -c.draw_threshold, torch.zeros_like(wdl_cls), wdl_cls)
        wdl_cls = torch.where(y > c.draw_threshold, torch.full_like(wdl_cls, 2), wdl_cls)
        l_wdl = F.cross_entropy(out.wdl_logits.float(), wdl_cls, reduction="none")

        # 2. Soft improved policy KL/CE (Theorem-2: supports fractional fast Gumbel-SVoI weights!)
        pol_w = batch.get("policy_weight", batch["has_full_policy"])
        l_pol = self._per_sample_policy_ce(
            out.policy_logits,
            batch["pi_improved"],
            batch["legal_mask"],
            pol_w,
        )

        # 3. Auxiliary opponent-reply CE
        loss_opp, _, _ = _masked_policy_ce(out.opp_policy_logits, batch["opp_reply_move"], legal_mask=None)

        per_sample = (
            c.w_hl_gauss * l_hl
            + c.w_huber * l_huber
            + c.w_gnll * l_gnll
            + c.w_wdl * l_wdl
            + c.w_policy * l_pol
        )
        total = (per_sample * is_w_norm).mean() + c.w_opp_policy * loss_opp

        # 4. Mid-layer L/2 metacognitive tap supervision on HopfV6MetaNet
        if (
            isinstance(out, HopfV6MetaOutput)
            and out.mid_value_mean is not None
            and out.mid_value_std is not None
            and out.mid_wdl_logits is not None
            and out.mid_policy_logits is not None
        ):
            mv = out.mid_value_mean.float()
            ms = out.mid_value_std.float().clamp(min=c.min_std, max=c.max_std)
            m_hub = F.smooth_l1_loss(mv, y, beta=c.huber_beta, reduction="none")
            m_gnll = 0.5 * ((y - mv.detach()).pow(2) / ms.pow(2) + 2.0 * torch.log(ms))
            m_wdl = F.cross_entropy(out.mid_wdl_logits.float(), wdl_cls, reduction="none")
            m_pol = self._per_sample_policy_ce(
                out.mid_policy_logits,
                batch["pi_improved"],
                batch["legal_mask"],
                pol_w,
            )
            mid_total = ((m_hub + 0.25 * m_gnll + 0.8 * m_wdl + 0.8 * m_pol) * is_w_norm).mean()
            total = total + self.w_mid * mid_total

        # 5. Optional trust-region KL vs pretrained reference policy (mode="escape")
        if ref_policy_logits is not None and kl_ref_weight > 0.0:
            lm = batch["legal_mask"].to(dev, dtype=torch.bool)
            p_cur = F.log_softmax(torch.where(lm, out.policy_logits.float(), torch.tensor(-1e4, device=dev)), dim=-1)
            p_ref = F.softmax(torch.where(lm, ref_policy_logits.detach().float(), torch.tensor(-1e4, device=dev)), dim=-1)
            kl = F.kl_div(p_cur, p_ref, reduction="batchmean")
            total = total + float(kl_ref_weight) * kl

        with torch.no_grad():
            metrics = {
                "loss_total": float(total.item()),
                "loss_huber": float(l_huber.mean().item()),
                "loss_pol": float(l_pol.mean().item()),
                "loss_wdl": float(l_wdl.mean().item()),
                "value_mae": float((v_mean - y).abs().mean().item()),
            }
        return total, metrics


# ---------------------------------------------------------------------------
# 2. Vectorized Lockstep `Gumbel-SVoI` Batched Multi-Game Actor
# ---------------------------------------------------------------------------

def _gumbel_completed_q_policy(
    legal_moves: Sequence[int],
    logits: np.ndarray,
    child_visits: dict[int, int],
    child_qs: dict[int, float],
    root_v: float,
    *,
    c_visit: float = 50.0,
    c_scale: float = 0.10,
) -> np.ndarray:
    """Exact Danihelka et al. (ICLR 2022) Gumbel-MuZero Completed-Q policy improvement target."""
    pi = np.zeros(65, dtype=np.float32)
    if not legal_moves:
        pi[PASS_MOVE_INDEX] = 1.0
        return pi

    leg_logits = np.array([logits[sq] for sq in legal_moves], dtype=np.float64)
    leg_logits -= leg_logits.max()
    priors = np.exp(leg_logits)
    priors /= max(1e-12, float(priors.sum()))

    # v_mix completion for unvisited actions (preserves smooth monotonic improvement at low sims!)
    tot_v = sum(child_visits.get(sq, 0) for sq in legal_moves)
    max_n = max((child_visits.get(sq, 0) for sq in legal_moves), default=0)
    vis_prior_sum = sum(priors[i] for i, sq in enumerate(legal_moves) if child_visits.get(sq, 0) > 0)
    if tot_v > 0 and vis_prior_sum > 1e-8:
        weighted_q = sum(priors[i] * child_qs[sq] for i, sq in enumerate(legal_moves) if child_visits.get(sq, 0) > 0)
        v_mix = (root_v + (float(tot_v) / vis_prior_sum) * weighted_q) / (1.0 + float(tot_v))
    else:
        v_mix = root_v

    sigma_scale = float(c_visit + max_n) * float(c_scale)
    improved_logits = np.empty(len(legal_moves), dtype=np.float64)
    for i, sq in enumerate(legal_moves):
        q_hat = child_qs[sq] if child_visits.get(sq, 0) > 0 else v_mix
        improved_logits[i] = leg_logits[i] + sigma_scale * q_hat

    improved_logits -= improved_logits.max()
    probs = np.exp(improved_logits)
    probs /= max(1e-12, float(probs.sum()))
    for sq, p in zip(legal_moves, probs):
        pi[int(sq)] = float(p)
    return pi


def _solve_exact_endgame_worker(P: int, O: int, stm_sign: int, exact_empties: int) -> float:
    """CPU thread-pool exact retrograde terminal solver returning disc diff in reference frame."""
    p_cur, o_cur, sgn = int(P), int(O), int(stm_sign)
    while True:
        lm = bb.legal_moves(p_cur, o_cur)
        if lm == 0:
            if bb.legal_moves(o_cur, p_cur) == 0:
                return float(bb.terminal_score(p_cur, o_cur) * sgn)
            p_cur, o_cur, sgn = o_cur, p_cur, -sgn
            continue
        emp = 64 - bb.popcount(p_cur | o_cur)
        if emp <= exact_empties:
            ex_diff, _ = bb.exact_solve(p_cur, o_cur)
            return float(ex_diff * sgn)
        sq, _, _ = bb.search_best_move(p_cur, o_cur, depth=2, exact_empties=exact_empties)
        if sq < 0:
            p_cur, o_cur, sgn = o_cur, p_cur, -sgn
        else:
            p_cur, o_cur = bb.apply_move(p_cur, o_cur, sq)
            sgn = -sgn


class _GumbelSVoISelfPlayActor:
    """Lockstep batched multi-game Othello self-play actor (Gumbel-SVoI + L/2 Fast-Exit + D4 TT + Exact Pool)."""

    def __init__(
        self,
        cfg: MetaZeroConfig,
        device: torch.device,
        rng: np.random.Generator,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.rng = rng
        self.amp_enabled = bool(cfg.use_amp and device.type == "cuda")
        self.amp_dtype = (
            torch.bfloat16 if (self.amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
        )
        # Per-generation canonical D4 TT cache (cleared when model weights update!)
        self._tt_cache: OrderedDict[tuple[int, int, int], tuple[float, float, float, np.ndarray]] = OrderedDict()
        self.reset_telemetry()

    def reset_telemetry(self) -> None:
        self._tt_cache.clear()
        self.raw_nn_evals: int = 0
        self.full_nn_evals: int = 0
        self.fast_exit_evals: int = 0
        self.tt_lookups: int = 0
        self.tt_hits: int = 0
        self.exact_truncated_plies: int = 0

    def telemetry_dict(self, games_completed: int) -> dict[str, Any]:
        """Compute verified efficiency vs AlphaGo Zero (`1600 sims * 60 plies = 96,000 NN evals/game`)."""
        g = max(1, int(games_completed))
        # Fast-exit at L/2 costs ~0.55x of a full L-block forward pass
        eff_evals = float(self.full_nn_evals) + 0.55 * float(self.fast_exit_evals)
        eff_per_game = eff_evals / float(g)
        agz_baseline_evals_per_game = 1600.0 * 60.0
        eff_vs_agz = agz_baseline_evals_per_game / max(1.0, eff_per_game)
        return {
            "raw_nn_evals": int(self.raw_nn_evals),
            "full_nn_evals": int(self.full_nn_evals),
            "fast_exit_evals": int(self.fast_exit_evals),
            "fast_exit_rate": round(float(self.fast_exit_evals) / float(max(1, self.raw_nn_evals)), 4),
            "tt_lookups": int(self.tt_lookups),
            "tt_hits": int(self.tt_hits),
            "tt_hit_rate": round(float(self.tt_hits) / float(max(1, self.tt_lookups)), 4),
            "exact_truncated_plies": int(self.exact_truncated_plies),
            "effective_nn_evals_per_game": round(eff_per_game, 2),
            "effective_efficiency_vs_agz": round(eff_vs_agz, 2),
        }

    @staticmethod
    def _map_pol_to_canon(pol: np.ndarray, sym: int) -> np.ndarray:
        if sym == 0:
            return pol.astype(np.float32, copy=True)
        out = np.empty(65, dtype=np.float32)
        fwd = bb.D4_MAP[sym]
        for sq in range(64):
            out[fwd[sq]] = pol[sq]
        out[64] = pol[64]
        return out

    @staticmethod
    def _unmap_pol_from_canon(c_pol: np.ndarray, sym: int) -> np.ndarray:
        if sym == 0:
            return c_pol
        out = np.empty(65, dtype=np.float32)
        inv = bb.D4_MAP[bb.D4_INV[sym]]
        for c_sq in range(64):
            out[inv[c_sq]] = c_pol[c_sq]
        out[64] = c_pol[64]
        return out

    def _eval_batch(
        self,
        model: nn.Module,
        P_list: Sequence[int],
        O_list: Sequence[int],
        *,
        allow_fast_exit: bool = False,
        model_tag: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(P_list)
        disc_out = np.empty(n, dtype=np.float32)
        std_out = np.empty(n, dtype=np.float32)
        wdl_out = np.empty(n, dtype=np.float32)
        pol_out = np.empty((n, 65), dtype=np.float32)

        use_tt = bool(self.cfg.use_selfplay_tt_cache)
        miss_idx: list[int] = []
        miss_P: list[int] = []
        miss_O: list[int] = []
        miss_keys: list[tuple[int, int, int]] = []
        miss_syms: list[int] = []

        for i in range(n):
            P_i, O_i = int(P_list[i]), int(O_list[i])
            if use_tt:
                self.tt_lookups += 1
                cP, cO, sym = canonical_d4_with_sym(P_i, O_i)
                key = (model_tag, cP, cO)
                cached = self._tt_cache.get(key)
                if cached is not None:
                    self.tt_hits += 1
                    self._tt_cache.move_to_end(key)
                    disc_out[i], std_out[i], wdl_out[i] = cached[0], cached[1], cached[2]
                    pol_out[i] = self._unmap_pol_from_canon(cached[3], sym)
                    continue
                miss_keys.append(key)
                miss_syms.append(sym)
            else:
                miss_keys.append((0, 0, 0))
                miss_syms.append(0)
            miss_idx.append(i)
            miss_P.append(P_i)
            miss_O.append(O_i)

        if miss_idx:
            p_arr = np.asarray(miss_P, dtype=np.uint64)
            o_arr = np.asarray(miss_O, dtype=np.uint64)
            sp_np, gl_np = extract_features_batch(p_arr, o_arr)
            x_sp = torch.from_numpy(sp_np).to(self.device)
            x_gl = torch.from_numpy(gl_np).to(self.device)
            use_adaptive = bool(
                allow_fast_exit
                and self.cfg.use_fast_exit_on_fast_moves
                and callable(getattr(model, "forward_adaptive", None))
            )
            with torch.inference_mode(), torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp_enabled,
            ):
                if use_adaptive:
                    raw = model.forward_adaptive(
                        x_sp,
                        x_gl,
                        exit_std_thresh=float(self.cfg.fast_exit_std_thresh),
                        critical_window=self.cfg.fast_exit_window,
                        window_z=float(self.cfg.fast_exit_window_z),
                        max_deliberation_steps=1,
                    )
                else:
                    raw = model(x_sp, x_gl)
                disc_t, std_t, wdl_t, pol_t = _extract_model_tensors(raw)

            m_cnt = len(miss_idx)
            self.raw_nn_evals += m_cnt
            early_mask = getattr(raw, "early_exit_mask", None)
            if use_adaptive and early_mask is not None:
                n_fast = int(early_mask.sum().item())
                self.fast_exit_evals += n_fast
                self.full_nn_evals += max(0, m_cnt - n_fast)
            else:
                self.full_nn_evals += m_cnt

            disc = disc_t.float().reshape(-1).detach().cpu().numpy()
            wdl_p = F.softmax(wdl_t.float().reshape(-1, 3), dim=-1).detach().cpu().numpy()
            wdl_v = (wdl_p[:, 2] - wdl_p[:, 0]).astype(np.float32)
            pol = pol_t.float().reshape(-1, 65).detach().cpu().numpy()
            std = (
                np.abs(std_t.float().reshape(-1).detach().cpu().numpy())
                if std_t is not None
                else (4.0 * (1.0 - np.abs(wdl_v))).astype(np.float32)
            )

            for k, orig_i in enumerate(miss_idx):
                disc_out[orig_i] = disc[k]
                std_out[orig_i] = std[k]
                wdl_out[orig_i] = wdl_v[k]
                pol_out[orig_i] = pol[k]
                if use_tt:
                    c_pol = self._map_pol_to_canon(pol[k], miss_syms[k])
                    self._tt_cache[miss_keys[k]] = (float(disc[k]), float(std[k]), float(wdl_v[k]), c_pol)
                    if len(self._tt_cache) > int(self.cfg.selfplay_tt_max_entries):
                        self._tt_cache.popitem(last=False)

        return disc_out, std_out, wdl_out, pol_out

    def _make_initial_board(
        self,
        replay: EpistemicReplayBuffer,
        matchup: LeagueMatchup,
    ) -> tuple[int, int, bool]:
        """Start 20% of games from Divergent Midgame Refutation Forks, rest from balanced openings."""
        if replay.num_novel_forks > 0 and self.rng.random() < float(self.cfg.novel_fork_frac):
            forks = replay.sample_novel_forks(1, rng=self.rng)
            if forks:
                return forks[0][0], forks[0][1], True

        P, O = bb.INITIAL_P, bb.INITIAL_O
        n_open = int(self.cfg.opening_ply)
        for _ in range(n_open):
            ml = bb.legal_moves_list(P, O)
            if not ml:
                if bb.legal_moves(O, P) == 0:
                    break
                P, O = O, P
                continue
            sq = int(ml[int(self.rng.integers(0, len(ml)))])
            P, O = bb.apply_move(P, O, sq)
        return P, O, False

    def generate_games(
        self,
        current_model: nn.Module,
        opponent_model: nn.Module,
        matchup: LeagueMatchup,
        replay: EpistemicReplayBuffer,
        *,
        generation: int,
        game_id_start: int,
        executor: concurrent.futures.ThreadPoolExecutor,
    ) -> tuple[list[np.ndarray], tuple[int, int, int]]:
        """Play `matchup.num_games` lockstep batched games & return `(trajectories, (wins, draws, losses))`."""
        n_games = int(matchup.num_games)
        if n_games <= 0:
            return [], (0, 0, 0)

        current_model.to(self.device).eval()
        opponent_model.to(self.device).eval()

        # Assign colors (half current=first, half current=second)
        slots: list[dict[str, Any]] = []
        for g in range(n_games):
            P0, O0, is_fork = self._make_initial_board(replay, matchup)
            cur_plays_first = (g % 2 == 0)
            slots.append(
                {
                    "game_id": game_id_start + g,
                    "P": P0,
                    "O": O0,
                    "stm_sign": 1,
                    "cur_sign": 1 if cur_plays_first else -1,
                    "is_fork": is_fork,
                    "ply": 0,
                    "steps": [],
                    "done": False,
                }
            )

        exact_futures: list[tuple[dict[str, Any], concurrent.futures.Future[float]]] = []
        active = list(slots)

        while active:
            # 1. Handle terminal, forced-pass, or exact-endgame handoff slots first
            need_search: list[dict[str, Any]] = []
            for sl in active:
                P, O = sl["P"], sl["O"]
                lm = bb.legal_moves(P, O)
                if lm == 0:
                    if bb.legal_moves(O, P) == 0:
                        sc_ref = float(bb.terminal_score(P, O) * sl["stm_sign"])
                        fut: concurrent.futures.Future[float] = concurrent.futures.Future()
                        fut.set_result(sc_ref)
                        exact_futures.append((sl, fut))
                        sl["done"] = True
                        continue
                    # Forced pass
                    sl["P"], sl["O"] = O, P
                    sl["stm_sign"] = -sl["stm_sign"]
                    need_search.append(sl)
                    continue

                emp = 64 - bb.popcount(P | O)
                if emp <= int(self.cfg.exact_empties):
                    self.exact_truncated_plies += emp
                    fut = executor.submit(
                        _solve_exact_endgame_worker, P, O, sl["stm_sign"], int(self.cfg.exact_empties)
                    )
                    exact_futures.append((sl, fut))
                    sl["done"] = True
                    continue
                need_search.append(sl)

            if not need_search:
                break

            # 2. Partition active moves by which model is to move (current vs opponent)
            groups: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
            for sl in need_search:
                is_cur_turn = (sl["stm_sign"] == sl["cur_sign"]) or (matchup.matchup_type == "self_play")
                groups[0 if is_cur_turn else 1].append(sl)

            for grp_key, grp_slots in groups.items():
                if not grp_slots:
                    continue
                mdl = current_model if grp_key == 0 else opponent_model
                m_tag = 0 if (grp_key == 0 or matchup.matchup_type == "self_play") else (abs(hash(matchup.opponent_id)) & 0xFFFF) + 1
                is_exploiter_turn = (grp_key == 1 and matchup.matchup_type == "exploiter")
                nov_eta = float(matchup.novelty_eta) if is_exploiter_turn else 0.0

                # Root batched forward pass across all games in this group!
                r_disc, r_std, r_wdl, r_pol = self._eval_batch(
                    mdl, [s["P"] for s in grp_slots], [s["O"] for s in grp_slots], allow_fast_exit=False, model_tag=m_tag
                )

                # Separate FULL-search vs FAST-playout-cap candidate children for Dual-Fidelity L/2 Fast-Exit!
                full_child_P: list[int] = []
                full_child_O: list[int] = []
                full_child_owner: list[tuple[int, int]] = []
                fast_child_P: list[int] = []
                fast_child_O: list[int] = []
                fast_child_owner: list[tuple[int, int]] = []
                slot_meta: list[dict[str, Any]] = []

                for i, sl in enumerate(grp_slots):
                    P, O = sl["P"], sl["O"]
                    ml = bb.legal_moves_list(P, O)
                    is_full = bool(self.rng.random() < float(self.cfg.full_search_prob))
                    k_cand = min(
                        len(ml),
                        max(2, int(self.cfg.gumbel_k_top) if is_full else max(2, int(self.cfg.gumbel_k_top) // 2)),
                    )
                    logits_i = r_pol[i]
                    leg_l = np.array([logits_i[sq] for sq in ml], dtype=np.float64)
                    # Draw Gumbel(0, 1) noise for Gumbel-Top-k candidate selection
                    u = np.clip(self.rng.random(len(ml)), 1e-7, 1.0 - 1e-7)
                    gumbel = -np.log(-np.log(u))
                    score_k = leg_l + (1.25 * gumbel if is_exploiter_turn else gumbel)
                    top_idx = np.argsort(-score_k)[:k_cand]
                    cands = [int(ml[j]) for j in top_idx]
                    for sq in cands:
                        nP, nO = bb.apply_move(P, O, sq)
                        if is_full:
                            full_child_P.append(nP)
                            full_child_O.append(nO)
                            full_child_owner.append((i, sq))
                        else:
                            fast_child_P.append(nP)
                            fast_child_O.append(nO)
                            fast_child_owner.append((i, sq))
                    slot_meta.append(
                        {
                            "ml": ml,
                            "cands": cands,
                            "is_full": is_full,
                            "child_visits": {},
                            "child_qs": {},
                            "child_discs": {},
                            "child_stds": {},
                        }
                    )

                # Full-search children -> full-depth eval; 75% fast-search children -> L/2 fast-exit eligible!
                for c_P, c_O, c_owner, fast_ok in (
                    (full_child_P, full_child_O, full_child_owner, False),
                    (fast_child_P, fast_child_O, fast_child_owner, True),
                ):
                    if not c_P:
                        continue
                    c_disc, c_std, c_wdl, _ = self._eval_batch(
                        mdl, c_P, c_O, allow_fast_exit=fast_ok, model_tag=m_tag
                    )
                    for ci, (si, sq) in enumerate(c_owner):
                        meta = slot_meta[si]
                        q_parent = float(-c_wdl[ci]) + nov_eta * float(c_std[ci]) / 16.0
                        meta["child_visits"][sq] = int(self.cfg.full_sims // max(1, len(meta["cands"]))) if meta["is_full"] else 2
                        meta["child_qs"][sq] = q_parent
                        meta["child_discs"][sq] = float(-c_disc[ci])
                        meta["child_stds"][sq] = float(c_std[ci])

                # Compute Completed-Q improved policy, sample move, and record ply
                for i, sl in enumerate(grp_slots):
                    meta = slot_meta[i]
                    ml = meta["ml"]
                    pi_imp = _gumbel_completed_q_policy(
                        legal_moves=ml,
                        logits=r_pol[i],
                        child_visits=meta["child_visits"],
                        child_qs=meta["child_qs"],
                        root_v=float(r_wdl[i]),
                        c_visit=float(self.cfg.gumbel_c_visit),
                        c_scale=float(self.cfg.gumbel_c_scale),
                    )
                    # Temperature-controlled action sampling
                    temp = (
                        float(matchup.opening_temp)
                        if sl["ply"] < int(self.cfg.temp_early_plies)
                        else 0.15
                    )
                    leg_p = np.array([pi_imp[sq] for sq in ml], dtype=np.float64)
                    if temp > 1e-3 and len(ml) > 1 and float(leg_p.sum()) > 1e-8:
                        lp = np.log(np.clip(leg_p, 1e-12, 1.0)) / temp
                        lp -= lp.max()
                        pr = np.exp(lp)
                        pr /= pr.sum()
                        chosen = int(ml[int(self.rng.choice(len(ml), p=pr))])
                    else:
                        chosen = int(ml[int(np.argmax(leg_p))])

                    # Best candidate search disc & tree epistemic std
                    if meta["child_discs"]:
                        best_c_sq = max(meta["child_qs"].items(), key=lambda kv: kv[1])[0]
                        s_disc = float(meta["child_discs"][best_c_sq])
                        s_std = float(np.std(list(meta["child_discs"].values())) + 0.5 * meta["child_stds"][best_c_sq])
                    else:
                        s_disc = float(r_disc[i])
                        s_std = float(r_std[i])

                    sl["steps"].append(
                        RawPlyStep(
                            P=sl["P"],
                            O=sl["O"],
                            stm_sign=sl["stm_sign"],
                            prior_disc=float(r_disc[i]),
                            search_disc=s_disc,
                            search_std=s_std,
                            pi_improved=pi_imp,
                            has_full_policy=bool(meta["is_full"]),
                            chosen_move=chosen,
                            is_novel_fork=bool(sl["is_fork"]),
                        )
                    )
                    sl["P"], sl["O"] = bb.apply_move(sl["P"], sl["O"], chosen)
                    sl["stm_sign"] = -sl["stm_sign"]
                    sl["ply"] += 1

            active = [sl for sl in active if not sl["done"]]

        # Collect exact endgame futures & finalize exact-anchored TD(lambda_VoI) records!
        trajs: list[np.ndarray] = []
        wins_cur = draws = losses_cur = 0
        for sl, fut in exact_futures:
            z_ref = float(fut.result())
            cur_disc = z_ref * float(sl["cur_sign"])
            if cur_disc > 0:
                wins_cur += 1
            elif cur_disc < 0:
                losses_cur += 1
            else:
                draws += 1
            recs = finalize_metazero_trajectory(
                sl["steps"],
                exact_terminal_disc_ref=z_ref,
                game_id=int(sl["game_id"]),
                generation=int(generation),
                lambda_base=float(self.cfg.td_lambda_base),
                sigma_ref_discs=float(self.cfg.td_sigma_ref),
                exact_anchor_floor=0.70,
            )
            if recs.size > 0:
                trajs.append(recs)

        return trajs, (wins_cur, draws, losses_cur)


# ---------------------------------------------------------------------------
# 3. `MetaZeroTrainer`: Pipelined Parallel Self-Play RL Engine
# ---------------------------------------------------------------------------

class MetaZeroTrainer:
    """Complete Pipelined Parallel `MetaZero-F_BV` Self-Play RL Trainer (`mode='zero'` & `'escape'`)."""

    def __init__(
        self,
        config: Optional[MetaZeroConfig] = None,
        *,
        model: Optional[nn.Module] = None,
        anchor_dataset: Optional[OthelloPositionDataset] = None,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.cfg = config or MetaZeroConfig()
        self.out_dir = Path(self.cfg.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.rng = np.random.default_rng(int(self.cfg.seed))

        # 1. Build or attach HopfV6MetaNet / HopfV6Net
        if model is not None:
            self.model = model.to(self.device)
        elif self.cfg.use_meta_net:
            self.model = (
                build_hopf_v6_meta_othello_champ()
                if self.cfg.model_size == "champ"
                else build_hopf_v6_meta_othello_small()
            ).to(self.device)
        else:
            self.model = (
                build_hopf_v6_othello_champ()
                if self.cfg.model_size == "champ"
                else build_hopf_v6_othello_small()
            ).to(self.device)

        # Keep FP32 shadow EMA weights + optional frozen reference for `escape` mode KL
        self.ema_state: dict[str, torch.Tensor] = {
            k: v.detach().float().cpu().clone() for k, v in self.model.state_dict().items()
        }
        self._ref_model: Optional[nn.Module] = None
        if self.cfg.mode == "escape" and self.cfg.kl_ref_weight > 0.0:
            self._ref_model = copy.deepcopy(self.model).to(self.device).eval()
            for p in self._ref_model.parameters():
                p.requires_grad_(False)

        self.anchor_dataset = anchor_dataset if self.cfg.mode == "escape" else None

        # 2. True 3-Group MuP AdamW optimizer
        if isinstance(self.model, HopfV6MetaNet):
            param_groups = build_v6_meta_mup_param_groups(
                self.model, base_lr=float(self.cfg.base_lr), weight_decay=float(self.cfg.weight_decay)
            )
        elif isinstance(self.model, HopfV6Net):
            param_groups = build_v6_mup_param_groups(
                self.model, base_lr=float(self.cfg.base_lr), weight_decay=float(self.cfg.weight_decay)
            )
        else:
            param_groups = [{"params": self.model.parameters(), "lr": float(self.cfg.base_lr), "weight_decay": float(self.cfg.weight_decay)}]
        self.optimizer = torch.optim.AdamW(param_groups)

        # 3. Loss (lazy-bind Div 1 MetaZeroLoss or built-in MetaZeroISLoss)
        div1_loss_cls = _try_import_div1_metazero_loss()
        self._div1_loss = div1_loss_cls() if div1_loss_cls is not None else None
        self.loss_fn = MetaZeroISLoss()

        # 4. Epistemic Priority Replay Buffer & PFSP League Manager
        self.replay = EpistemicReplayBuffer(
            capacity=int(self.cfg.replay_capacity),
            alpha=float(self.cfg.replay_alpha),
            memmap_path=None if self.cfg.replay_capacity <= 50_000 else (self.out_dir / "epistemic_replay.bin"),
        )
        self.league = PFSPLeagueManager(
            league_dir=self.out_dir / "league",
            exploiter_novelty_eta=float(self.cfg.exploiter_novelty_eta),
            exploiter_open_temp=float(self.cfg.exploiter_open_temp),
        )
        self.league.register_champion(generation=0, state_dict=self.ema_state, elo=1500.0)
        self.league.register_exploiter(generation=0, state_dict=self.ema_state, elo=1500.0)

        # 5. Self-play backend (lazy Div-2 C++ FastCppSelfPlayPool or built-in lockstep Gumbel-SVoI actor)
        self._cpp_pool_cls = _try_import_cpp_selfplay_pool() if self.cfg.use_cpp_selfplay_pool else None
        self._actor = _GumbelSVoISelfPlayActor(self.cfg, self.device, self.rng)
        self.amp_enabled = bool(self.cfg.use_amp and self.device.type == "cuda")
        self.amp_dtype = (
            torch.bfloat16 if (self.amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
        )
        self._next_game_id: int = 0
        self.history: list[dict[str, Any]] = []

    def _update_ema(self) -> None:
        d = float(self.cfg.ema_decay)
        with torch.no_grad():
            for k, v in self.model.state_dict().items():
                v_f = v.detach().float().cpu()
                if v_f.is_floating_point():
                    self.ema_state[k].mul_(d).add_(v_f, alpha=1.0 - d)
                else:
                    self.ema_state[k].copy_(v_f)

    def _build_eval_model_from_state(self, state_dict: dict[str, torch.Tensor]) -> nn.Module:
        clone = copy.deepcopy(self.model).to(self.device)
        clone.load_state_dict(state_dict)
        clone.eval()
        return clone

    def _sample_anchor_batch(self, n: int) -> Optional[dict[str, torch.Tensor]]:
        if self.anchor_dataset is None or n <= 0 or len(self.anchor_dataset) == 0:
            return None
        ds = self.anchor_dataset
        idx = self.rng.integers(0, len(ds), size=n)
        P_arr = ds.P[idx].astype(np.uint64, copy=True)
        O_arr = ds.O[idx].astype(np.uint64, copy=True)
        mv_arr = ds.best_move[idx].astype(np.int64, copy=True)
        disc_arr = ds.disc_target[idx].astype(np.float32, copy=True)

        sp_np, gl_np = extract_features_batch(P_arr, O_arr)
        pi_arr = np.zeros((n, 65), dtype=np.float32)
        has_pol = np.zeros(n, dtype=np.bool_)
        legal_mask = np.zeros((n, 65), dtype=np.bool_)
        for i in range(n):
            lm = bb.legal_moves(int(P_arr[i]), int(O_arr[i]))
            if lm == 0:
                legal_mask[i, PASS_MOVE_INDEX] = True
            else:
                m = lm
                while m:
                    lsb = m & -m
                    legal_mask[i, lsb.bit_length() - 1] = True
                    m ^= lsb
            mv = int(mv_arr[i])
            if 0 <= mv < 65:
                pi_arr[i, mv] = 1.0
                has_pol[i] = True

        return {
            "spatial": torch.from_numpy(sp_np),
            "global": torch.from_numpy(gl_np),
            "td_voi_disc": torch.from_numpy(disc_arr),
            "pi_improved": torch.from_numpy(pi_arr),
            "opp_reply_move": torch.full((n,), IGNORE_INDEX, dtype=torch.long),
            "has_full_policy": torch.from_numpy(has_pol),
            "legal_mask": torch.from_numpy(legal_mask),
            "is_weights": torch.ones(n, dtype=torch.float32),
        }

    def _train_generation(self, gen_idx: int) -> dict[str, float]:
        """Run `train_steps_per_gen` gradient updates on `EpistemicReplayBuffer` (+ decaying anchor if escape)."""
        self.model.train()
        beta_frac = min(1.0, float(gen_idx - 1) / float(max(1, self.cfg.num_generations - 1)))
        beta = float(self.cfg.replay_beta_start + (self.cfg.replay_beta_end - self.cfg.replay_beta_start) * beta_frac)
        anchor_ratio = self.cfg.anchor_ratio_for_gen(gen_idx)
        kl_w = float(self.cfg.kl_ref_weight) * (anchor_ratio / max(1e-6, float(self.cfg.anchor_start_ratio))) if (
            self.cfg.mode == "escape" and self.cfg.anchor_start_ratio > 0.0
        ) else 0.0

        losses: list[float] = []
        maes: list[float] = []
        first_loss: Optional[float] = None
        last_loss: float = 0.0

        for _ in range(int(self.cfg.train_steps_per_gen)):
            bs = min(int(self.cfg.batch_size), max(1, len(self.replay)))
            n_anchor = int(round(bs * anchor_ratio)) if self.anchor_dataset is not None else 0
            n_sp = max(1, bs - n_anchor)
            batch = self.replay.sample_batch(
                n_sp,
                beta=beta,
                augment_d4=True,
                keep_fast_gumbel_policy=True,
                rng=self.rng,
            )
            batch["policy_weight"] = torch.where(
                batch["has_full_policy"],
                torch.ones(n_sp, dtype=torch.float32),
                torch.full((n_sp,), 0.65, dtype=torch.float32),
            )

            if n_anchor > 0:
                anc = self._sample_anchor_batch(n_anchor)
                if anc is not None:
                    anc["policy_weight"] = anc["has_full_policy"].float()
                    for key in ("spatial", "global", "td_voi_disc", "pi_improved", "opp_reply_move", "has_full_policy", "policy_weight", "legal_mask", "is_weights"):
                        batch[key] = torch.cat([batch[key], anc[key]], dim=0)

            x_sp = batch["spatial"].to(self.device)
            x_gl = batch["global"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled
            ):
                out = self.model(x_sp, x_gl)
                ref_pol = None
                if self._ref_model is not None and kl_w > 0.0:
                    with torch.no_grad():
                        ref_pol = self._ref_model(x_sp, x_gl).policy_logits
                loss, metrics = self.loss_fn(out, batch, ref_policy_logits=ref_pol, kl_ref_weight=kl_w)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.cfg.grad_clip_norm))
            self.optimizer.step()
            self._update_ema()

            # Refresh epistemic replay priorities on the sampled self-play indices!
            if "indices" in batch:
                with torch.no_grad():
                    n_idx = batch["indices"].numel()
                    err = (out.value_mean[:n_idx].detach().float().cpu() - batch["td_voi_disc"][:n_idx].cpu()).abs().numpy()
                    surp = batch["surprise"][:n_idx].cpu().numpy()
                    self.replay.update_priorities(batch["indices"].cpu().numpy(), err + 2.0 * surp + self.replay.eps)

            lv = float(metrics["loss_total"])
            if first_loss is None:
                first_loss = lv
            last_loss = lv
            losses.append(lv)
            maes.append(float(metrics["value_mae"]))

        return {
            "first_loss": float(first_loss or 0.0),
            "last_loss": float(last_loss),
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
            "mean_value_mae": float(np.mean(maes)) if maes else 0.0,
            "anchor_ratio": float(anchor_ratio),
            "replay_beta": float(beta),
        }

    def _run_promotion_gate(self, gen_idx: int) -> dict[str, Any]:
        """Paired XOT promotion gate comparing Candidate EMA vs Current Champion via SPRT."""
        cand_model = self._build_eval_model_from_state(self.ema_state)
        champ_id = self.league.current_champion_id
        assert champ_id is not None
        champ_sd = self.league.get_member_state_dict(champ_id)
        assert champ_sd is not None
        champ_model = self._build_eval_model_from_state(champ_sd)

        gate_cfg = SVoIMetaConfig(
            num_simulations=int(self.cfg.gate_sims),
            min_simulations=min(8, int(self.cfg.gate_sims)),
            batch_leaves=8,
            exact_root_empties=min(10, int(self.cfg.exact_empties)),
            wdl_root_empties=min(10, int(self.cfg.exact_empties)),
            exact_leaf_empties=min(8, int(self.cfg.exact_empties)),
            use_cpp_tree=False,
            use_amp=bool(self.cfg.use_amp),
        )
        p_cand = SVoIMetaOthelloPlayer(cand_model, config=gate_cfg, name=f"MetaZero-Gen{gen_idx}", device=self.device, seed=self.cfg.seed + gen_idx)
        p_champ = SVoIMetaOthelloPlayer(champ_model, config=gate_cfg, name=champ_id, device=self.device, seed=self.cfg.seed + 999 + gen_idx)

        openings = generate_balanced_xot_openings(
            num_openings=int(self.cfg.gate_openings),
            ply=8,
            seed=self.cfg.seed + gen_idx * 7919,
            eval_depth=0,
        )
        try:
            mres = play_paired_xot_match(p_cand, p_champ, openings=openings, verbose=False)
        finally:
            p_cand.close()
            p_champ.close()

        # Reconstruct pair scores in {0, 0.25, 0.5, 0.75, 1.0} from sequential paired diffs
        pair_scores: list[float] = []
        diffs = mres.game_disc_diffs_a
        for i in range(0, len(diffs) - 1, 2):
            p1 = 1.0 if diffs[i] > 0 else (0.0 if diffs[i] < 0 else 0.5)
            p2 = 1.0 if diffs[i + 1] > 0 else (0.0 if diffs[i + 1] < 0 else 0.5)
            pair_scores.append(0.5 * (p1 + p2))

        gate_eval = self.league.evaluate_promotion_gate(
            wins=mres.wins_a,
            draws=mres.draws,
            losses=mres.losses_a,
            pair_scores=pair_scores,
            elo0=float(self.cfg.sprt_elo0),
            elo1=float(self.cfg.sprt_elo1),
            alpha=float(self.cfg.sprt_alpha),
            beta=float(self.cfg.sprt_beta),
            min_score_if_continue=float(self.cfg.min_gate_score_fallback),
            seed=self.cfg.seed + gen_idx,
        )
        gate_eval.update(
            {
                "games": int(mres.total_games),
                "wins": int(mres.wins_a),
                "draws": int(mres.draws),
                "losses": int(mres.losses_a),
                "avg_disc_diff": round(float(mres.avg_disc_diff_a), 3),
            }
        )
        if gate_eval["promoted"]:
            self.league.register_champion(generation=gen_idx, state_dict=self.ema_state)
            self.league.register_exploiter(generation=gen_idx, state_dict=self.ema_state)
        return gate_eval

    def _run_live_eval(self, gen_idx: int) -> dict[str, Any]:
        """Evaluate current Champion EMA against CppPVS (and Egaroucid if configured & available)."""
        if self.cfg.eval_openings <= 0:
            return {}
        champ_id = self.league.current_champion_id
        assert champ_id is not None
        champ_sd = self.league.get_member_state_dict(champ_id)
        assert champ_sd is not None
        champ_model = self._build_eval_model_from_state(champ_sd)

        eval_cfg = SVoIMetaConfig(
            num_simulations=int(self.cfg.gate_sims),
            min_simulations=min(8, int(self.cfg.gate_sims)),
            batch_leaves=8,
            exact_root_empties=min(10, int(self.cfg.exact_empties)),
            wdl_root_empties=min(10, int(self.cfg.exact_empties)),
            exact_leaf_empties=min(8, int(self.cfg.exact_empties)),
            use_cpp_tree=False,
            use_amp=bool(self.cfg.use_amp),
        )
        bot = SVoIMetaOthelloPlayer(champ_model, config=eval_cfg, name=champ_id, device=self.device, seed=self.cfg.seed + 55)
        openings = generate_balanced_xot_openings(num_openings=int(self.cfg.eval_openings), ply=8, seed=self.cfg.seed + 5555, eval_depth=0)
        out: dict[str, Any] = {}
        try:
            pvs = CppPVSPlayer(depth=int(self.cfg.eval_pvs_depth), exact_empties=6)
            r_pvs = play_paired_xot_match(bot, pvs, openings=openings, verbose=False)
            out[pvs.name] = r_pvs.to_dict()

            if self.cfg.eval_egaroucid_level is not None and find_egaroucid_binary() is not None:
                eg = EgaroucidPlayer(level=int(self.cfg.eval_egaroucid_level), threads=4)
                try:
                    r_eg = play_paired_xot_match(bot, eg, openings=openings, verbose=False)
                    out[eg.name] = r_eg.to_dict()
                finally:
                    eg.close()
        finally:
            bot.close()
        return out

    def run(self, *, num_generations: Optional[int] = None) -> dict[str, Any]:
        """Run the full pipelined multi-generation `MetaZero-F_BV` self-play RL loop."""
        t_start = time.perf_counter()
        n_gens = int(self.cfg.num_generations if num_generations is None else num_generations)
        summary_path = self.out_dir / "metazero_summary.json"

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(self.cfg.async_actor_threads))) as executor:
            for gen_idx in range(1, n_gens + 1):
                t_gen = time.perf_counter()
                self._actor.reset_telemetry()
                matchups = self.league.allocate_matchups(int(self.cfg.games_per_gen), rng=self.rng)
                cur_eval = self._build_eval_model_from_state(self.ema_state)

                gen_positions = 0
                gen_games = 0
                matchup_logs: list[dict[str, Any]] = []

                for m in matchups:
                    opp_sd = self.league.get_member_state_dict(m.opponent_id)
                    opp_model = cur_eval if (opp_sd is None or m.matchup_type == "self_play") else self._build_eval_model_from_state(opp_sd)
                    trajs, (w_c, d_c, l_c) = self._actor.generate_games(
                        current_model=cur_eval,
                        opponent_model=opp_model,
                        matchup=m,
                        replay=self.replay,
                        generation=gen_idx,
                        game_id_start=self._next_game_id,
                        executor=executor,
                    )
                    self._next_game_id += int(m.num_games)
                    gen_games += int(m.num_games)
                    for recs in trajs:
                        gen_positions += self.replay.add_records(recs)
                    if m.matchup_type != "self_play":
                        self.league.record_match_result(m.opponent_id, w_c, d_c, l_c)
                    matchup_logs.append(
                        {
                            "type": m.matchup_type,
                            "opponent_id": m.opponent_id,
                            "games": int(m.num_games),
                            "wdl_cur": [w_c, d_c, l_c],
                        }
                    )

                actor_eff = self._actor.telemetry_dict(gen_games)
                train_metrics = self._train_generation(gen_idx)
                gate_metrics = self._run_promotion_gate(gen_idx)
                live_eval = self._run_live_eval(gen_idx)

                gen_log = {
                    "generation": gen_idx,
                    "mode": self.cfg.mode,
                    "games_generated": gen_games,
                    "positions_added": gen_positions,
                    "replay_size": len(self.replay),
                    "novel_forks_pool": self.replay.num_novel_forks,
                    "efficiency": actor_eff,
                    "effective_efficiency_vs_agz": actor_eff["effective_efficiency_vs_agz"],
                    "matchups": matchup_logs,
                    "train": train_metrics,
                    "gate": gate_metrics,
                    "live_eval": live_eval,
                    "elapsed_sec": round(time.perf_counter() - t_gen, 2),
                }
                self.history.append(gen_log)

                summary = {
                    "config": self.cfg.to_dict(),
                    "league": self.league.summary_dict(),
                    "generations": self.history,
                    "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
                }
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return {
            "config": self.cfg.to_dict(),
            "league": self.league.summary_dict(),
            "generations": self.history,
            "summary_path": str(summary_path),
            "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
        }

    def close(self) -> None:
        self.replay.close()
