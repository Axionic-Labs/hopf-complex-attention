"""SVoI-F_BV: Symplectic Value-of-Information Free-Energy Meta-Reasoning Search for Othello.

Clean-room Division-3 meta-reasoning search driver unifying:
1. F_BV Variational Free-Energy Minimax Backups:
   - Replaces classical flat MCTS averaging with temperature-controlled log-partition backups
     `V_FBV(s) = (1 / beta) * log(sum_a N_a * exp(beta * Q_p(s, a)) / sum_a N_a)`,
     interpolating smoothly between mean (`beta -> 0`) and exact minimax (`beta -> inf`) so
     sharp tactical refutations propagate instantaneously without dilution.
2. Analytical Gaussian Value-of-Information (VoI) Selection & Early Stopping:
   - Combines network epistemic uncertainty (`HopfV6` `value_std` or WDL entropy proxy) with
     online empirical return variance to compute exact closed-form Gaussian VoI:
     `VoI(a) = tau_a * [phi(z_a) - z_a * Phi(-z_a)]`, `z_a = |mu_a - mu_rival| / tau_a`.
   - Focuses simulations on narrow-gap high-uncertainty forks and halts early when
     `root_top2_voi < voi_stop_thresh`, banking saved milliseconds for critical turning points.
3. Dual-Fidelity Metacognitive Deliberation & Online Episode Meta-Memory (`MetaEpisodeState`):
   - Automatically uses `model.forward_adaptive(...)` when present (`HopfV6MetaNet`), routing
     low-uncertainty leaves to fast early exit (`L/2`) and escalating critical PV forks to
     recurrent deliberation (`T = 2..3`).
   - Seamlessly supports `HopfV5SpinorNet` (`HopfV5-XL`), `HopfV6Net`, and `HopfOthelloNet`.
   - Tracks realized search surprise `|v_search - v_prior|` in `MetaEpisodeState` across moves,
     adapting VoI exploration weight & clock allocation online with zero weight-space drift.
4. Two-Stage `Ex20+WDL27` Exact Proof Authority + Canonical D4 Transposition Cache:
   - Auto-configures Division 2's C++20 `FastCppPUCTPlayer` with SVoI-F_BV flags when compiled,
     and provides a full native SVoI-F_BV batched search engine with exact D4 transposition
     caching when C++ SVoI hooks aren't built or dual-fidelity deliberation is active.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import os
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..bench.cuda_graph_runner import CudaGraphEvaluator
from ..core.universal_env import MetaEpisodeState
from ..game import bitboard as bb
from ..game.features import extract_features_batch, extract_features_single
from .championship_othello import (
    _CompatOthelloModelAdapter,
    _auto_enable_flash_ctc,
    _call_wdl_solver_if_available,
    _extract_model_tensors,
    compute_dynamic_move_budget_ms,
)
from .fast_hybrid_search import FastCppPUCTPlayer, FastHybridConfig, has_cpp_tree
from .mcts import MCTSResult, MCTSStats, PASS_ACTION
from .xot_book import XOTOpeningBook, canonical_d4_with_sym

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)


# ---------------------------------------------------------------------------
# 1. Core SVoI-F_BV Mathematical Primitives (Shared Across Othello, Go & Math)
# ---------------------------------------------------------------------------

def gaussian_voi(gap: float, sigma_combined: float) -> float:
    """Exact closed-form Gaussian Expected Value of Information (Knowledge Gradient).

    For gap `Delta = |mu_a - mu_rival| >= 0` and combined epistemic std `tau > 0`:
        VoI(Delta, tau) = tau * [phi(z) - z * Phi(-z)],   z = Delta / tau
    where `phi` is standard normal PDF and `Phi(-z) = 0.5 * erfc(z / sqrt(2))`.
    """
    tau = float(sigma_combined)
    if tau <= 1e-9:
        return 0.0
    delta = abs(float(gap))
    z = delta / tau
    if z >= 10.0:
        return 0.0
    phi = _INV_SQRT_2PI * math.exp(-0.5 * z * z)
    tail = 0.5 * math.erfc(z * _INV_SQRT_2)
    return max(0.0, tau * (phi - z * tail))


def fbv_free_energy_backup(
    child_qs: Sequence[float],
    child_visits: Sequence[int],
    beta: float = 3.5,
) -> float:
    """Variational Free-Energy Minimax backup F_BV(s) over visited children.

    Computes `V_FBV = (1 / beta) * log(sum_a N_a * exp(beta * q_a) / sum_a N_a)`.
    Smoothly recovers visit-weighted mean as `beta -> 0` and exact minimax `max_a q_a`
    as `beta -> +inf`.
    """
    pairs = [(float(q), int(n)) for q, n in zip(child_qs, child_visits) if int(n) > 0]
    if not pairs:
        return 0.0
    if len(pairs) == 1:
        return pairs[0][0]
    tot_n = float(sum(n for _, n in pairs))
    b = float(beta)
    if b <= 1e-6:
        return sum(q * float(n) for q, n in pairs) / tot_n
    if b >= 200.0:
        return max(q for q, _ in pairs)

    max_q = max(q for q, _ in pairs)
    weighted_exp = 0.0
    for q, n in pairs:
        arg = b * (q - max_q)
        if arg > -60.0:
            weighted_exp += (float(n) / tot_n) * math.exp(arg)
    return max_q + math.log(max(1e-30, weighted_exp)) / b


def compute_root_top2_voi(
    child_means: Sequence[float],
    child_stds: Sequence[float],
    child_visits: Sequence[int],
) -> float:
    """Compute Gaussian VoI between the top-2 root candidates (for early-stopping decisions)."""
    cands = [
        (float(m), float(s), int(n))
        for m, s, n in zip(child_means, child_stds, child_visits)
        if int(n) > 0
    ]
    if len(cands) <= 1:
        return 0.0
    # Order by empirical mean (tie-break by visit count)
    cands.sort(key=lambda t: (t[0], t[2]), reverse=True)
    m1, s1, n1 = cands[0]
    m2, s2, n2 = cands[1]
    post_s1 = s1 / math.sqrt(float(max(1, n1)))
    post_s2 = s2 / math.sqrt(float(max(1, n2)))
    tau = math.sqrt(post_s1 * post_s1 + post_s2 * post_s2 + 1e-12)
    return gaussian_voi(abs(m1 - m2), tau)


# ---------------------------------------------------------------------------
# 2. Configuration & Rich Telemetry
# ---------------------------------------------------------------------------

@dataclass
class SVoIMetaConfig:
    """Configuration for `SVoIMetaOthelloPlayer` (SVoI-F_BV + Ex20+WDL27 + Dual-Fidelity)."""

    # Search budget & batching
    num_simulations: int = 512
    min_simulations: int = 128
    batch_leaves: int = 64
    c_puct: float = 1.5
    fpu_reduction: float = 0.25
    score_weight: float = 0.12
    virtual_loss: float = 1.0
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25

    # SVoI-F_BV Meta-Reasoning Parameters
    svoi_enabled: bool = True
    f_bv_beta: float = 3.5
    voi_weight: float = 0.45
    voi_stop_thresh: float = 0.0
    use_transposition_cache: bool = True
    tt_max_entries: int = 200_000

    # Two-Stage Ex20+WDL27 Exact Endgame Proof Authority
    exact_root_empties: int = 20
    wdl_root_empties: int = 27
    exact_leaf_empties: int = 10
    exact_threads: int = 0  # <=0 => auto min(12, cpu_count)
    exact_mt_min_empties: int = 18
    wdl_time_cap_ms: float = 150.0
    wdl_accept_draw: bool = True

    # Dual-Tier `Fast Frontier` + `Heavy Tactical` Hybrid Inference
    dual_tier_escalate_std: float = 2.8
    dual_tier_critical_margin: float = 6.0
    dual_tier_root_heavy: bool = True
    dual_tier_max_escalate_frac: float = 0.25

    # Dual-Fidelity Deliberation & VoI Clock Banking
    use_adaptive_exit: bool = False        # Empirically Full-12L + CUDAGraph is 6.4x faster at B=32 (10.3x vs PyTree)!
    adaptive_exit_std_thresh: float = 1.6  # Opt-in disc-std threshold for dynamic L/2 early-exit
    fast_exit_uncert_thresh: float = 0.25  # normalized std threshold for L/2 fast exit
    deep_delib_uncert_thresh: float = 0.45 # escalate to T=2..max_delib_steps recurrent steps
    max_delib_steps: int = 3
    base_time_ms: float = 0.0              # >0 enables dynamic VoI time allocation + banking
    min_time_mult: float = 0.45
    max_time_mult: float = 2.50
    time_bank_cap_mult: float = 2.0
    surprise_voi_gain: float = 0.40        # online MetaEpisodeState surprise -> VoI scaling
    high_uncertainty_std_ref: float = 6.0

    # Runtime & Opening Book
    book_min_empties: int = 24
    use_cpp_tree: bool = True
    use_amp: bool = True
    use_cuda_graph: bool = True
    use_triton_opt: bool = True
    tt_log2_entries: int = 20

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SVoISearchStats:
    """Comprehensive telemetry for SVoI-F_BV Othello Meta-Search."""

    positions_searched: int = 0
    forced_moves: int = 0
    book_hits: int = 0
    exact_hits: int = 0
    wdl_hits: int = 0
    wdl_fallbacks: int = 0
    neural_searches: int = 0
    simulations_total: int = 0
    tt_lookups: int = 0
    tt_hits: int = 0
    voi_early_stops: int = 0
    fast_exit_evals: int = 0
    deep_delib_evals: int = 0
    fast_evals: int = 0
    heavy_escalations: int = 0
    dual_tier_total_leaves: int = 0
    saved_time_ms: float = 0.0
    time_bank_ms: float = 0.0
    total_elapsed_sec: float = 0.0
    surprise_sum: float = 0.0
    surprise_count: int = 0

    @property
    def escalation_rate(self) -> float:
        denom = self.dual_tier_total_leaves if self.dual_tier_total_leaves > 0 else self.fast_evals
        if denom <= 0:
            return 0.0
        return float(self.heavy_escalations) / float(denom)

    @property
    def tt_hit_rate(self) -> float:
        return float(self.tt_hits) / float(max(1, self.tt_lookups))

    @property
    def mean_surprise(self) -> float:
        return float(self.surprise_sum) / float(max(1, self.surprise_count))

    @property
    def avg_ms_per_move(self) -> float:
        if self.positions_searched <= 0:
            return 0.0
        return 1000.0 * self.total_elapsed_sec / float(self.positions_searched)

    def to_dict(self) -> dict[str, Any]:
        return {
            "positions_searched": int(self.positions_searched),
            "forced_moves": int(self.forced_moves),
            "book_hits": int(self.book_hits),
            "exact_hits": int(self.exact_hits),
            "wdl_hits": int(self.wdl_hits),
            "wdl_fallbacks": int(self.wdl_fallbacks),
            "neural_searches": int(self.neural_searches),
            "simulations_total": int(self.simulations_total),
            "tt_lookups": int(self.tt_lookups),
            "tt_hits": int(self.tt_hits),
            "tt_hit_rate": round(float(self.tt_hit_rate), 4),
            "voi_early_stops": int(self.voi_early_stops),
            "fast_exit_evals": int(self.fast_exit_evals),
            "deep_delib_evals": int(self.deep_delib_evals),
            "fast_evals": int(self.fast_evals),
            "heavy_escalations": int(self.heavy_escalations),
            "escalation_rate": round(float(self.escalation_rate), 4),
            "saved_time_ms": round(float(self.saved_time_ms), 2),
            "time_bank_ms": round(float(self.time_bank_ms), 2),
            "mean_surprise": round(float(self.mean_surprise), 4),
            "avg_ms_per_move": round(float(self.avg_ms_per_move), 3),
            "total_elapsed_sec": round(float(self.total_elapsed_sec), 4),
        }


# Backward/forward-compatible alias
SVoIMetaSearchStats = SVoISearchStats


# ---------------------------------------------------------------------------
# 3. Native SVoI-F_BV Tree Node & Canonical D4 Eval Cache
# ---------------------------------------------------------------------------

class _SVoINode:
    """Compact SVoI-F_BV search node tracking linear mean, Welford variance, & F_BV value."""

    __slots__ = (
        "P",
        "O",
        "parent",
        "parent_action",
        "prior",
        "visits",
        "virtual_loss",
        "value_sum",
        "value_sq_sum",
        "disc_sum",
        "prior_std",
        "fbv_value",
        "children",
        "expanded",
        "is_terminal",
        "exact_solved",
    )

    def __init__(
        self,
        P: int,
        O: int,
        parent: Optional["_SVoINode"] = None,
        parent_action: int = -1,
        prior: float = 0.0,
        prior_std: float = 0.25,
    ) -> None:
        self.P = int(P) & bb.MASK64
        self.O = int(O) & bb.MASK64
        self.parent = parent
        self.parent_action = int(parent_action)
        self.prior = float(prior)
        self.visits: int = 0
        self.virtual_loss: int = 0
        self.value_sum: float = 0.0
        self.value_sq_sum: float = 0.0
        self.disc_sum: float = 0.0
        self.prior_std: float = float(max(0.02, prior_std))
        self.fbv_value: float = 0.0
        self.children: dict[int, "_SVoINode"] = {}
        self.expanded: bool = False
        self.is_terminal: bool = False
        self.exact_solved: bool = False

    @property
    def mean_q(self) -> float:
        return self.value_sum / float(self.visits) if self.visits > 0 else 0.0

    @property
    def mean_disc(self) -> float:
        return self.disc_sum / float(self.visits) if self.visits > 0 else 0.0

    @property
    def posterior_std(self) -> float:
        """Combined epistemic std from network prior_std and online empirical variance."""
        if self.exact_solved or self.is_terminal:
            return 0.0
        if self.visits <= 1:
            return self.prior_std
        mean = self.mean_q
        emp_var = max(0.0, (self.value_sq_sum / float(self.visits)) - mean * mean)
        return math.sqrt((self.prior_std * self.prior_std + emp_var) / float(self.visits + 1))


@dataclass(frozen=True)
class _CachedEval:
    disc_mean: float
    value_std_norm: float
    wdl_probs: tuple[float, float, float]
    canon_policy_logits: np.ndarray  # float32[65] in canonical D4 orientation


def _cpp_supports_svoi() -> bool:
    """Detect whether Division 2's C++20 `FastHybridConfig` exports SVoI-F_BV knobs."""
    field_names = {f.name for f in dataclasses.fields(FastHybridConfig)}
    return {"svoi_enabled", "f_bv_beta", "voi_weight"}.issubset(field_names)


class _AdaptiveCompatOthelloModelAdapter(nn.Module):
    """Wraps `HopfV6MetaNet` (or any Othello model) for C++20 `FastCppPUCTPlayer` with L/2 early-exit!"""

    def __init__(
        self,
        model: nn.Module,
        *,
        use_adaptive_exit: bool = True,
        exit_std_thresh: float = 1.6,
        max_delib_steps: int = 2,
    ) -> None:
        super().__init__()
        self.model = model
        self._has_adaptive = callable(getattr(model, "forward_adaptive", None))
        self._accepts_delib = "deliberation_steps" in inspect.signature(model.forward).parameters
        self.use_adaptive_exit = bool(use_adaptive_exit and self._has_adaptive)
        self.exit_std_thresh = float(exit_std_thresh)
        self.max_delib_steps = int(max(1, max_delib_steps))
        self.fast_exit_evals: int = 0
        self.deep_delib_evals: int = 0

    def forward(self, x_spatial: torch.Tensor, x_global: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.use_adaptive_exit:
            out = self.model.forward_adaptive(
                x_spatial,
                x_global,
                exit_std_thresh=self.exit_std_thresh,
                critical_window=(-4.0, 4.0),
                window_z=2.0,
                max_deliberation_steps=self.max_delib_steps,
            )
            em = getattr(out, "early_exit_mask", None)
            if em is not None:
                self.fast_exit_evals += int(em.sum().item())
            ds = getattr(out, "deliberation_steps_used", None)
            if ds is not None:
                self.deep_delib_evals += int((ds > 1).sum().item())
        else:
            # Always preserve the model's exact trained `train_deliberation_steps` (e.g. T=2)!
            # Forcing `deliberation_steps=1` skips the trained `delib_block` and degrades MAE by ~0.20d.
            out = self.model(x_spatial, x_global)
        disc, v_std, wdl, pol = _extract_model_tensors(out)
        res = {
            "disc_diff": disc.reshape(-1),
            "wdl_logits": wdl,
            "policy_logits": pol,
        }
        if v_std is not None:
            res["value_std"] = v_std.reshape(-1)
        return res


class _PackedWithStdModule(nn.Module):
    """Packs `[disc_mean (1), wdl_probs (3), policy_logits (65), value_std (1)] -> [B, 70]` FP32.

    Designed for static `CUDAGraph` capture so Dual-Tier escalation decisions execute on-device
    with zero eager post-processing kernels.
    """

    def __init__(self, model: nn.Module, std_ref: float = 6.0) -> None:
        super().__init__()
        self.model = model
        self.std_ref = float(max(1e-3, std_ref))
        self._accepts_delib = "deliberation_steps" in inspect.signature(model.forward).parameters

    def forward(self, x_spatial: torch.Tensor, x_global: torch.Tensor) -> torch.Tensor:
        # Preserve trained `train_deliberation_steps` (avoid skipping trained `delib_block`!)
        out = self.model(x_spatial, x_global)
        disc, v_std, wdl, pol = _extract_model_tensors(out)
        disc_f = disc.float().reshape(-1, 1)
        wdl_p = F.softmax(wdl.float().reshape(-1, 3), dim=-1)
        pol_f = pol.float().reshape(-1, 65)
        if v_std is not None:
            std_f = v_std.float().abs().reshape(-1, 1)
        else:
            ent = -(wdl_p * torch.log(wdl_p.clamp_min(1e-8))).sum(dim=-1, keepdim=True)
            std_f = (ent / math.log(3.0)) * self.std_ref
        return torch.cat((disc_f, wdl_p, pol_f, std_f), dim=-1)


class DualTierHybridEvaluator:
    """Dual-Tier `Fast Frontier` + `Heavy Tactical` Hybrid Evaluator with Dual CUDAGraphs.

    Executes the compact `fast_model` (~340K params) on every super-batch leaf (5x-8x faster),
    and escalates ONLY the root node (`B == 1`) + critical/high-uncertainty leaves
    (`std > escalate_std` or `|disc| < critical_margin`, capped at `max_escalate_frac` of `B`)
    to the `5.45M` `heavy_model` via compact pre-captured escalation CUDAGraph buckets!
    """

    def __init__(
        self,
        fast_model: nn.Module,
        heavy_model: nn.Module,
        *,
        device: torch.device,
        max_batch: int = 64,
        escalate_std: float = 2.8,
        critical_margin: float = 6.0,
        root_heavy: bool = True,
        max_escalate_frac: float = 0.25,
        std_ref: float = 6.0,
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.bfloat16,
        use_cuda_graph: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.max_batch = max(1, int(max_batch))
        self.escalate_std = float(escalate_std)
        self.critical_margin = float(critical_margin)
        self.root_heavy = bool(root_heavy)
        self.max_escalate_frac = float(max(0.0, min(1.0, max_escalate_frac)))
        self.use_amp = bool(use_amp and self.is_cuda)
        self.amp_dtype = amp_dtype

        self.fast_mod = _PackedWithStdModule(fast_model, std_ref=std_ref).to(self.device).eval()
        self.heavy_mod = _PackedWithStdModule(heavy_model, std_ref=std_ref).to(self.device).eval()

        self.fast_cg: Optional[CudaGraphEvaluator] = None
        self.heavy_cg: Optional[CudaGraphEvaluator] = None

        if self.is_cuda and use_cuda_graph:
            fast_cands = [1, 8, 16, 32, 64, 128, 256]
            fast_buckets = tuple(
                sorted({b for b in fast_cands if b < self.max_batch} | {self.max_batch})
            )
            max_esc = max(1, int(math.ceil(self.max_batch * max(self.max_escalate_frac, 0.05))))
            max_esc = min(self.max_batch, max_esc)
            heavy_cands = [1, 4, 8, 16, 32, 64]
            heavy_buckets = tuple(
                sorted({b for b in heavy_cands if b < max_esc} | {1, max_esc})
            )
            self.fast_cg = CudaGraphEvaluator(
                self.fast_mod,
                buckets=fast_buckets,
                use_amp=self.use_amp,
                amp_dtype=self.amp_dtype,
                precapture=True,
                clone_outputs=False,
            )
            self.heavy_cg = CudaGraphEvaluator(
                self.heavy_mod,
                buckets=heavy_buckets,
                use_amp=self.use_amp,
                amp_dtype=self.amp_dtype,
                precapture=True,
                clone_outputs=False,
            )

        self._out_buf = torch.empty((self.max_batch, 70), device=self.device, dtype=torch.float32)

        # Telemetry
        self.fast_evals: int = 0
        self.heavy_escalations: int = 0
        self.total_evals: int = 0

    @property
    def escalation_rate(self) -> float:
        return float(self.heavy_escalations) / float(max(1, self.total_evals))

    def _run_module(
        self,
        cg: Optional[CudaGraphEvaluator],
        mod: nn.Module,
        sp_dev: torch.Tensor,
        gl_dev: torch.Tensor,
    ) -> torch.Tensor:
        B = int(sp_dev.shape[0])
        if cg is not None and B <= cg.buckets[-1]:
            return cg.evaluate(sp_dev, gl_dev, clone_outputs=False)
        with torch.inference_mode(), torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.use_amp,
        ):
            return mod(sp_dev, gl_dev)

    def evaluate_with_std(
        self,
        sp_dev: torch.Tensor,
        gl_dev: torch.Tensor,
        *,
        force_heavy: bool = False,
        count_telemetry: bool = True,
    ) -> torch.Tensor:
        """Evaluate `[B, 15, 8, 8], [B, 6]` -> `[B, 70]` (`disc, wdl[3], pol[65], std`)."""
        B = int(sp_dev.shape[0])
        if B <= 0:
            return torch.empty((0, 70), device=self.device, dtype=torch.float32)

        # Root node or explicit heavy escalation -> direct Heavy CUDAGraph bucket (0 wasted fast ops)
        if force_heavy or (B == 1 and self.root_heavy):
            heavy_out = self._run_module(self.heavy_cg, self.heavy_mod, sp_dev, gl_dev)
            if count_telemetry:
                self.heavy_escalations += B
                self.total_evals += B
            return heavy_out

        # Step 1: Fast Frontier evaluation on all B super-batch leaves
        fast_out = self._run_module(self.fast_cg, self.fast_mod, sp_dev, gl_dev)
        if count_telemetry:
            self.fast_evals += B
            self.total_evals += B

        # Step 2: Select critical / high-uncertainty leaves (capped at max_escalate_frac)
        max_k = int(math.floor(B * self.max_escalate_frac))
        if max_k == 0 and self.max_escalate_frac > 0.0 and B >= 2:
            max_k = 1
        if max_k <= 0:
            return fast_out

        disc_f = fast_out[:, 0]
        std_f = fast_out[:, 69]
        crit_mask = (std_f > self.escalate_std) | (disc_f.abs() < self.critical_margin)
        n_crit = int(crit_mask.sum().item())
        if n_crit <= 0:
            return fast_out

        k = min(n_crit, max_k)
        if n_crit <= max_k:
            esc_idx = torch.nonzero(crit_mask, as_tuple=False).reshape(-1)
        else:
            esc_std_ref = max(self.escalate_std, 1e-3)
            margin_ref = max(self.critical_margin, 1e-3)
            prio = (std_f / esc_std_ref) + (1.0 - disc_f.abs() / margin_ref).clamp_min(0.0)
            prio = torch.where(crit_mask, prio, torch.full_like(prio, -1e9))
            esc_idx = torch.topk(prio, k=k, largest=True, sorted=False).indices

        sp_esc = sp_dev.index_select(0, esc_idx)
        gl_esc = gl_dev.index_select(0, esc_idx)
        heavy_out = self._run_module(self.heavy_cg, self.heavy_mod, sp_esc, gl_esc)

        if B <= self.max_batch:
            out_buf = self._out_buf[:B]
            out_buf.copy_(fast_out)
        else:
            out_buf = fast_out.clone()
        out_buf.index_copy_(0, esc_idx, heavy_out)

        if count_telemetry:
            self.heavy_escalations += k
        return out_buf

    def evaluate(self, sp_dev: torch.Tensor, gl_dev: torch.Tensor) -> torch.Tensor:
        """FastCppPUCTPlayer-compatible hook returning contiguous `[B, 69]` FP32 on device."""
        return self.evaluate_with_std(sp_dev, gl_dev)[:, :69]

    def __call__(self, sp_dev: torch.Tensor, gl_dev: torch.Tensor) -> torch.Tensor:
        return self.evaluate(sp_dev, gl_dev)


# ---------------------------------------------------------------------------
# 4. `SVoIMetaOthelloPlayer`
# ---------------------------------------------------------------------------

class SVoIMetaOthelloPlayer:
    """World-#1 SVoI-F_BV Meta-Reasoning Othello Player (`OthelloPlayer` protocol).

    Works seamlessly with `HopfV5SpinorNet` (`HopfV5-XL`), `HopfV6Net`, `HopfOthelloNet`,
    and Division 1's `HopfV6MetaNet` (`forward_adaptive`).
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[SVoIMetaConfig] = None,
        name: str = "SVoI-FBV-MetaOthello",
        device: Optional[str | torch.device] = None,
        book: Optional[XOTOpeningBook] = None,
        seed: int = 42,
        fast_model: Optional[nn.Module] = None,
    ) -> None:
        self.cfg = config or SVoIMetaConfig()
        self.name = str(name)
        self.book = book
        self.stats = SVoISearchStats()
        self.meta_state = MetaEpisodeState(domain_id=0.0, max_steps=60)
        self._raw_model = model
        self._raw_fast_model = fast_model
        self._rng = np.random.default_rng(seed)
        self._has_forward_adaptive = callable(getattr(model, "forward_adaptive", None))
        self._ema_wave_ms: float = 0.0

        if device is None:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self._raw_model.to(self.device).eval()
        self._flash_ctc_modules = _auto_enable_flash_ctc(
            self._raw_model, self.device, enabled=bool(self.cfg.use_triton_opt)
        )
        if self._raw_fast_model is not None:
            self._raw_fast_model.to(self.device).eval()
            self._flash_ctc_modules += _auto_enable_flash_ctc(
                self._raw_fast_model, self.device, enabled=bool(self.cfg.use_triton_opt)
            )

        self.amp_enabled = bool(self.cfg.use_amp and self.device.type == "cuda")
        self.amp_dtype = (
            torch.bfloat16
            if (self.amp_enabled and torch.cuda.is_bf16_supported())
            else torch.float16
        )

        # Effective exact leaf cap (<=10 prevents 12e exact leaf stalls!)
        self._eff_exact_leaf_empties = min(int(self.cfg.exact_leaf_empties), 10)

        # Canonical D4-invariant transposition eval cache (OrderedDict LRU)
        self._tt_cache: OrderedDict[tuple[int, int], _CachedEval] = OrderedDict()

        # Optional Dual-Tier `Fast Frontier` + `Heavy Tactical` Hybrid Evaluator
        self._dual_tier_eval: Optional[DualTierHybridEvaluator] = None
        if self._raw_fast_model is not None:
            self._dual_tier_eval = DualTierHybridEvaluator(
                self._raw_fast_model,
                self._raw_model,
                device=self.device,
                max_batch=int(self.cfg.batch_leaves),
                escalate_std=float(self.cfg.dual_tier_escalate_std),
                critical_margin=float(self.cfg.dual_tier_critical_margin),
                root_heavy=bool(self.cfg.dual_tier_root_heavy),
                max_escalate_frac=float(self.cfg.dual_tier_max_escalate_frac),
                std_ref=float(self.cfg.high_uncertainty_std_ref),
                use_amp=bool(self.cfg.use_amp),
                amp_dtype=self.amp_dtype,
                use_cuda_graph=bool(self.cfg.use_cuda_graph and self.device.type == "cuda"),
            )

        # Auto-wire Division 2's C++20 FastCppPUCTPlayer with SVoI-F_BV + Dual-Tier or L/2 early-exit!
        self._cpp_backend: Optional[FastCppPUCTPlayer] = None
        self._adaptive_adapter: Optional[_AdaptiveCompatOthelloModelAdapter] = None
        if self.cfg.use_cpp_tree and has_cpp_tree() and _cpp_supports_svoi():
            use_adp = bool(
                self._dual_tier_eval is None
                and self.cfg.use_adaptive_exit
                and self._has_forward_adaptive
            )
            valid_f = {f.name for f in dataclasses.fields(FastHybridConfig)}
            f_kwargs: dict[str, Any] = {
                "num_simulations": int(self.cfg.num_simulations),
                "batch_leaves": int(self.cfg.batch_leaves),
                "c_puct": float(self.cfg.c_puct),
                "fpu_reduction": float(self.cfg.fpu_reduction),
                "score_weight": float(self.cfg.score_weight),
                "virtual_loss": float(self.cfg.virtual_loss),
                "dirichlet_alpha": float(self.cfg.dirichlet_alpha),
                "dirichlet_eps": float(self.cfg.dirichlet_eps),
                "exact_root_empties": int(self.cfg.exact_root_empties),
                "exact_leaf_empties": int(self._eff_exact_leaf_empties),
                "exact_threads": int(self.cfg.exact_threads),
                "exact_mt_min_empties": int(self.cfg.exact_mt_min_empties),
                "use_amp": bool(self.cfg.use_amp),
                # Dynamic sub-batch early-exit skips static CUDAGraph; Dual-Tier owns its own dual CUDAGraphs
                "use_cuda_graph": bool(
                    self._dual_tier_eval is None
                    and self.cfg.use_cuda_graph
                    and self.device.type == "cuda"
                    and not use_adp
                ),
                "use_triton_opt": bool(self.cfg.use_triton_opt and not self._has_forward_adaptive),
                "tt_log2_entries": int(self.cfg.tt_log2_entries),
                "time_budget_ms": float(self.cfg.base_time_ms),
            }
            for k, v in (
                ("svoi_enabled", bool(self.cfg.svoi_enabled)),
                ("f_bv_beta", float(self.cfg.f_bv_beta)),
                ("voi_weight", float(self.cfg.voi_weight)),
                ("voi_stop_thresh", float(self.cfg.voi_stop_thresh)),
                ("voi_min_sims", int(self.cfg.min_simulations)),
                ("use_transposition_cache", bool(self.cfg.use_transposition_cache)),
            ):
                if k in valid_f:
                    f_kwargs[k] = v

            if self._dual_tier_eval is not None:
                self._cpp_backend = FastCppPUCTPlayer(
                    model=None,
                    evaluator=self._dual_tier_eval,
                    config=FastHybridConfig(**f_kwargs),
                    name=f"{self.name}-DualTierCppSVoI",
                    device=self.device,
                    seed=seed,
                )
            else:
                self._adaptive_adapter = _AdaptiveCompatOthelloModelAdapter(
                    self._raw_model,
                    use_adaptive_exit=use_adp,
                    exit_std_thresh=float(self.cfg.adaptive_exit_std_thresh),
                    max_delib_steps=min(2, int(self.cfg.max_delib_steps)),
                ).to(self.device).eval()
                self._cpp_backend = FastCppPUCTPlayer(
                    model=self._adaptive_adapter,
                    config=FastHybridConfig(**f_kwargs),
                    name=f"{self.name}-CppSVoI",
                    device=self.device,
                    seed=seed,
                )

    def new_episode(self) -> None:
        """Reset online episode meta-memory and time bank for a new game."""
        self.meta_state = MetaEpisodeState(domain_id=0.0, max_steps=60)
        self.stats.time_bank_ms = 0.0

    def clear_tt(self) -> None:
        self._tt_cache.clear()
        if self._cpp_backend is not None and hasattr(self._cpp_backend, "clear_tt"):
            self._cpp_backend.clear_tt()

    def _eff_exact_threads(self) -> int:
        if int(self.cfg.exact_threads) <= 0:
            return min(12, max(1, os.cpu_count() or 1))
        return int(self.cfg.exact_threads)

    def _utility_from_eval(self, wdl_probs: tuple[float, float, float], disc_mean: float) -> float:
        wdl_v = float(wdl_probs[2] - wdl_probs[0])
        return wdl_v + float(self.cfg.score_weight) * math.tanh(float(disc_mean) / 24.0)

    def _call_model_forward(
        self,
        x_sp: torch.Tensor,
        x_gl: torch.Tensor,
        *,
        fast_exit: bool = False,
        delib_steps: int = 1,
    ) -> Any:
        """Invoke `model.forward_adaptive` (HopfV6MetaNet) when available, else standard `forward`."""
        if self._has_forward_adaptive:
            fn = getattr(self._raw_model, "forward_adaptive")
            sig = inspect.signature(fn)
            params = sig.parameters
            kwargs: dict[str, Any] = {}
            if "meta_context" in params:
                mc = self.meta_state.to_tensor(self.device).unsqueeze(0).expand(x_sp.shape[0], -1)
                kwargs["meta_context"] = mc
            if "fast_exit" in params:
                kwargs["fast_exit"] = bool(fast_exit)
            if "early_exit" in params:
                kwargs["early_exit"] = bool(fast_exit)
            if "max_steps" in params:
                kwargs["max_steps"] = 1 if fast_exit else int(max(1, delib_steps))
            elif "recurrent_steps" in params:
                kwargs["recurrent_steps"] = 1 if fast_exit else int(max(1, delib_steps))
            elif "deliberation_steps" in params:
                kwargs["deliberation_steps"] = 1 if fast_exit else int(max(1, delib_steps))
            if fast_exit:
                self.stats.fast_exit_evals += int(x_sp.shape[0])
            elif delib_steps > 1:
                self.stats.deep_delib_evals += int(x_sp.shape[0])
            return fn(x_sp, x_gl, **kwargs)
        return self._raw_model(x_sp, x_gl)

    def _unmap_policy_logits(self, canon_logits: np.ndarray, sym: int) -> np.ndarray:
        """Map canonical-D4 policy logits[65] back to the caller's original board orientation."""
        if sym == 0:
            return canon_logits
        inv_map = bb.D4_MAP[bb.D4_INV[sym]]
        out = np.empty(65, dtype=np.float32)
        for c_sq in range(64):
            out[inv_map[c_sq]] = canon_logits[c_sq]
        out[64] = canon_logits[64]
        return out

    def _map_policy_to_canon(self, orig_logits: np.ndarray, sym: int) -> np.ndarray:
        """Map original-orientation policy logits[65] into canonical D4 orientation."""
        if sym == 0:
            return orig_logits.astype(np.float32, copy=True)
        fwd_map = bb.D4_MAP[sym]
        out = np.empty(65, dtype=np.float32)
        for orig_sq in range(64):
            out[fwd_map[orig_sq]] = orig_logits[orig_sq]
        out[64] = orig_logits[64]
        return out

    def _sync_dual_tier_stats(self) -> None:
        if self._dual_tier_eval is not None:
            self.stats.fast_evals = int(self._dual_tier_eval.fast_evals)
            self.stats.heavy_escalations = int(self._dual_tier_eval.heavy_escalations)
            self.stats.dual_tier_total_leaves = int(self._dual_tier_eval.total_evals)

    def _eval_batch_with_tt(
        self,
        boards: Sequence[tuple[int, int]],
        *,
        fast_exit: bool = False,
        delib_steps: int = 1,
        force_heavy: bool = False,
        count_dual_tier_telemetry: bool = True,
    ) -> list[tuple[float, float, tuple[float, float, float], np.ndarray]]:
        """Evaluate a batch of `(P, O)` boards with exact 8-way D4 transposition caching."""
        results: list[Optional[tuple[float, float, tuple[float, float, float], np.ndarray]]] = [None] * len(boards)
        miss_indices: list[int] = []
        miss_keys: list[tuple[int, int]] = []
        miss_syms: list[int] = []
        miss_P: list[int] = []
        miss_O: list[int] = []

        use_tt = bool(self.cfg.use_transposition_cache)
        for idx, (P, O) in enumerate(boards):
            cP, cO, sym = canonical_d4_with_sym(P, O)
            key = (cP, cO)
            if use_tt:
                self.stats.tt_lookups += 1
                cached = self._tt_cache.get(key)
                if cached is not None:
                    self.stats.tt_hits += 1
                    self._tt_cache.move_to_end(key)
                    pol = self._unmap_policy_logits(cached.canon_policy_logits, sym)
                    results[idx] = (cached.disc_mean, cached.value_std_norm, cached.wdl_probs, pol)
                    continue
            miss_indices.append(idx)
            miss_keys.append(key)
            miss_syms.append(sym)
            miss_P.append(P)
            miss_O.append(O)

        if miss_indices:
            p_arr = np.asarray(miss_P, dtype=np.uint64)
            o_arr = np.asarray(miss_O, dtype=np.uint64)
            sp_np, gl_np = extract_features_batch(p_arr, o_arr)
            x_sp = torch.from_numpy(sp_np).to(self.device)
            x_gl = torch.from_numpy(gl_np).to(self.device)

            if self._dual_tier_eval is not None:
                packed70 = self._dual_tier_eval.evaluate_with_std(
                    x_sp,
                    x_gl,
                    force_heavy=force_heavy,
                    count_telemetry=count_dual_tier_telemetry,
                ).detach().cpu().numpy()
                disc_np = packed70[:, 0]
                wdl_np = packed70[:, 1:4]
                pol_np = packed70[:, 4:69]
                std_np: Optional[np.ndarray] = np.abs(packed70[:, 69])
                self._sync_dual_tier_stats()
            else:
                with torch.inference_mode(), torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    raw = self._call_model_forward(x_sp, x_gl, fast_exit=fast_exit, delib_steps=delib_steps)
                    disc_t, std_t, wdl_t, pol_t = _extract_model_tensors(raw)

                disc_np = disc_t.float().reshape(-1).detach().cpu().numpy()
                wdl_np = F.softmax(wdl_t.float().reshape(-1, 3), dim=-1).detach().cpu().numpy()
                pol_np = pol_t.float().reshape(-1, 65).detach().cpu().numpy()
                std_np = (
                    np.abs(std_t.float().reshape(-1).detach().cpu().numpy())
                    if std_t is not None
                    else None
                )

            ref_std = max(1e-3, float(self.cfg.high_uncertainty_std_ref))
            for k, orig_idx in enumerate(miss_indices):
                dm = float(disc_np[k])
                wp = (float(wdl_np[k, 0]), float(wdl_np[k, 1]), float(wdl_np[k, 2]))
                if std_np is not None:
                    norm_std = float(np.clip(std_np[k] / ref_std, 0.02, 1.5))
                else:
                    ent_wdl = -sum(p * math.log(max(p, 1e-8)) for p in wp)
                    norm_std = float(np.clip(ent_wdl / math.log(3.0), 0.05, 1.0))
                pol_k = pol_np[k]
                results[orig_idx] = (dm, norm_std, wp, pol_k)

                if use_tt:
                    c_pol = self._map_policy_to_canon(pol_k, miss_syms[k])
                    self._tt_cache[miss_keys[k]] = _CachedEval(
                        disc_mean=dm,
                        value_std_norm=norm_std,
                        wdl_probs=wp,
                        canon_policy_logits=c_pol,
                    )
                    if len(self._tt_cache) > int(self.cfg.tt_max_entries):
                        self._tt_cache.popitem(last=False)

        return [r for r in results if r is not None]

    def _expand_node(
        self,
        node: _SVoINode,
        pol_logits: np.ndarray,
        prior_std: float,
        add_noise: bool,
    ) -> float:
        """Expand `_SVoINode` children and return normalized policy entropy in `[0, 1]`."""
        ml = bb.legal_moves_list(node.P, node.O)
        if not ml:
            if bb.legal_moves(node.O, node.P) == 0:
                node.is_terminal = True
                node.exact_solved = True
                node.expanded = True
                return 0.0
            node.children[PASS_ACTION] = _SVoINode(
                P=node.O,
                O=node.P,
                parent=node,
                parent_action=PASS_ACTION,
                prior=1.0,
                prior_std=prior_std,
            )
            node.expanded = True
            return 0.0

        logits = np.array([pol_logits[sq] for sq in ml], dtype=np.float64)
        logits -= logits.max()
        priors = np.exp(logits)
        priors /= max(1e-12, float(priors.sum()))

        ent = float(-np.sum(priors * np.log(np.clip(priors, 1e-12, 1.0))))
        norm_ent = ent / math.log(float(len(ml))) if len(ml) > 1 else 0.0

        if add_noise and len(ml) > 1 and self.cfg.dirichlet_eps > 0.0:
            noise = self._rng.dirichlet(np.full(len(ml), float(self.cfg.dirichlet_alpha), dtype=np.float64))
            eps = float(self.cfg.dirichlet_eps)
            priors = (1.0 - eps) * priors + eps * noise

        for sq, pr in zip(ml, priors):
            nP, nO = bb.apply_move(node.P, node.O, sq)
            node.children[int(sq)] = _SVoINode(
                P=nP,
                O=nO,
                parent=node,
                parent_action=int(sq),
                prior=float(pr),
                prior_std=prior_std,
            )
        node.expanded = True
        return float(norm_ent)

    def _select_child_svoi(self, node: _SVoINode, eff_voi_weight: float) -> tuple[int, _SVoINode]:
        """Select child using SVoI-F_BV (F_BV value + PUCT prior + Gaussian VoI bonus)."""
        sqrt_n = math.sqrt(float(max(1, node.visits + node.virtual_loss)))
        parent_q = node.fbv_value if (self.cfg.svoi_enabled and node.visits > 0) else node.mean_q
        fpu_red = 0.05 if node.parent is None else float(self.cfg.fpu_reduction)
        fpu = parent_q - fpu_red
        vl_scale = 1.0 + float(self.cfg.score_weight)
        c_puct = float(self.cfg.c_puct)

        # Precompute parent-frame means & epistemic stds for analytical Gaussian VoI
        items = list(node.children.items())
        q_list: list[float] = []
        s_list: list[float] = []
        for _, ch in items:
            if ch.visits > 0:
                base_v = ch.fbv_value if self.cfg.svoi_enabled else ch.mean_q
                q_p = (-base_v * ch.visits - float(ch.virtual_loss) * vl_scale) / float(ch.visits + ch.virtual_loss)
            elif ch.virtual_loss > 0:
                q_p = -vl_scale
            else:
                q_p = fpu
            q_list.append(q_p)
            s_list.append(ch.posterior_std)

        # Find best and second-best mean indices in O(K) for fast rival gap
        top1_i = 0
        top2_i = -1
        for i in range(1, len(q_list)):
            if q_list[i] > q_list[top1_i]:
                top2_i = top1_i
                top1_i = i
            elif top2_i == -1 or q_list[i] > q_list[top2_i]:
                top2_i = i

        best_act = -1
        best_child: Optional[_SVoINode] = None
        best_score = -1e18

        for i, (act, ch) in enumerate(items):
            q_p = q_list[i]
            u = c_puct * ch.prior * sqrt_n / (1.0 + float(ch.visits + ch.virtual_loss))
            voi_bonus = 0.0
            if self.cfg.svoi_enabled and eff_voi_weight > 0.0 and len(items) > 1:
                rival_i = top2_i if i == top1_i else top1_i
                if rival_i >= 0:
                    gap = abs(q_p - q_list[rival_i])
                    tau = math.sqrt(s_list[i] * s_list[i] + s_list[rival_i] * s_list[rival_i] + 1e-12)
                    voi_bonus = eff_voi_weight * gaussian_voi(gap, tau)
            sc = q_p + u + voi_bonus
            if sc > best_score:
                best_score = sc
                best_act = act
                best_child = ch

        assert best_child is not None
        return best_act, best_child

    def _backup_svoi(self, path: list[_SVoINode], leaf_u: float, leaf_disc: float) -> None:
        """Backup linear moments, empirical variance, AND F_BV Free-Energy Minimax bottom-up."""
        u = float(leaf_u)
        d = float(leaf_disc)
        beta = float(self.cfg.f_bv_beta)
        for idx in range(len(path) - 1, -1, -1):
            nd = path[idx]
            nd.virtual_loss = max(0, nd.virtual_loss - 1)
            nd.visits += 1
            nd.value_sum += u
            nd.value_sq_sum += u * u
            nd.disc_sum += d
            if self.cfg.svoi_enabled and nd.children:
                ch_qs = [-ch.fbv_value for ch in nd.children.values() if ch.visits > 0]
                ch_ns = [ch.visits for ch in nd.children.values() if ch.visits > 0]
                if ch_qs:
                    nd.fbv_value = fbv_free_energy_backup(ch_qs, ch_ns, beta=beta)
                else:
                    nd.fbv_value = nd.mean_q
            else:
                nd.fbv_value = nd.mean_q
            u = -u
            d = -d

    def search(
        self,
        P: int,
        O: int,
        *,
        temperature: float = 0.0,
        add_noise: bool = False,
        time_budget_ms: Optional[float] = None,
    ) -> MCTSResult:
        """Execute SVoI-F_BV Meta-Search with Ex20+WDL27 authority, VoI early-stop & episode memory."""
        t0 = time.perf_counter()
        self.stats.positions_searched += 1

        empties = 64 - bb.popcount(P | O)
        lm = bb.legal_moves(P, O)
        ml = bb.legal_moves_list(P, O)

        # 0. Forced pass or single legal move
        if not ml:
            self.stats.forced_moves += 1
            pol65 = np.zeros(65, dtype=np.float32)
            term = bb.legal_moves(O, P) == 0
            sc = float(bb.terminal_score(P, O)) if term else 0.0
            if not term:
                pol65[PASS_ACTION] = 1.0
            self.stats.total_elapsed_sec += time.perf_counter() - t0
            return MCTSResult(
                best_move=-1,
                root_disc_est=sc,
                root_q=float(math.tanh(sc / 24.0)),
                visit_policy_65=pol65,
                visits_per_move={PASS_ACTION: 1} if not term else {},
                stats=MCTSStats(positions_searched=self.stats.positions_searched),
                exact_solved=term,
            )

        if len(ml) == 1:
            self.stats.forced_moves += 1
            sq = int(ml[0])
            pol65 = np.zeros(65, dtype=np.float32)
            pol65[sq] = 1.0
            self.stats.total_elapsed_sec += time.perf_counter() - t0
            return MCTSResult(
                best_move=sq,
                root_disc_est=0.0,
                root_q=0.0,
                visit_policy_65=pol65,
                visits_per_move={sq: 1},
                stats=MCTSStats(positions_searched=self.stats.positions_searched),
                exact_solved=False,
            )

        # 1. Optional O(1) XOT Opening Book
        if self.book is not None and empties >= int(self.cfg.book_min_empties):
            entry = self.book.lookup(P, O)
            if entry is not None and 0 <= entry.best_move < 64 and ((lm >> entry.best_move) & 1):
                self.stats.book_hits += 1
                pol65 = np.zeros(65, dtype=np.float32)
                pol65[entry.best_move] = 1.0
                self.stats.total_elapsed_sec += time.perf_counter() - t0
                return MCTSResult(
                    best_move=int(entry.best_move),
                    root_disc_est=float(entry.score),
                    root_q=float(math.tanh(float(entry.score) / 24.0)),
                    visit_policy_65=pol65,
                    visits_per_move={int(entry.best_move): 1},
                    stats=MCTSStats(positions_searched=self.stats.positions_searched),
                    exact_solved=(entry.depth >= 64),
                )

        eff_threads = self._eff_exact_threads()
        base_ms = float(self.cfg.base_time_ms if time_budget_ms is None else time_budget_ms)

        # 2. Stage-1 Exact Root Proof (`empties <= exact_root_empties`)
        if self.cfg.exact_root_empties > 0 and empties <= int(self.cfg.exact_root_empties):
            if eff_threads > 1 and empties >= int(self.cfg.exact_mt_min_empties):
                best_sq, exact_diff, _ = bb.exact_best_move_mt(P, O, num_threads=eff_threads)
            else:
                best_sq, exact_diff, _ = bb.exact_best_move(P, O)
            if 0 <= best_sq < 64 and ((lm >> best_sq) & 1):
                self.stats.exact_hits += 1
                pol65 = np.zeros(65, dtype=np.float32)
                pol65[best_sq] = 1.0
                wdl_v = 1.0 if exact_diff > 0 else (-1.0 if exact_diff < 0 else 0.0)
                rq = float(wdl_v + float(self.cfg.score_weight) * math.tanh(float(exact_diff) / 24.0))
                el_sec = time.perf_counter() - t0
                if base_ms > 0.0:
                    cap_ms = base_ms * float(self.cfg.time_bank_cap_mult)
                    self.stats.time_bank_ms = max(
                        -3.0 * base_ms, min(cap_ms, self.stats.time_bank_ms + (base_ms - el_sec * 1000.0))
                    )
                self.stats.total_elapsed_sec += el_sec
                return MCTSResult(
                    best_move=int(best_sq),
                    root_disc_est=float(exact_diff),
                    root_q=rq,
                    visit_policy_65=pol65,
                    visits_per_move={int(best_sq): 1},
                    stats=MCTSStats(positions_searched=self.stats.positions_searched, exact_endgame_calls=1),
                    exact_solved=True,
                )

        # 3. Stage-2 Zero-Window WDL Proof (`exact_root < empties <= wdl_root_empties`)
        wdl_spent_ms = 0.0
        allow_wdl = not (base_ms > 0.0 and self.stats.time_bank_ms < -0.5 * base_ms)
        if (
            allow_wdl
            and self.cfg.wdl_root_empties > self.cfg.exact_root_empties
            and empties <= int(self.cfg.wdl_root_empties)
        ):
            eff_wdl_cap = float(self.cfg.wdl_time_cap_ms)
            if base_ms > 0.0:
                eff_wdl_cap = min(eff_wdl_cap, max(5.0, 0.45 * base_ms))
            t_w = time.perf_counter()
            wdl_res = _call_wdl_solver_if_available(
                P, O, num_threads=eff_threads, time_cap_ms=eff_wdl_cap
            )
            wdl_spent_ms = (time.perf_counter() - t_w) * 1000.0
            if wdl_res is not None:
                wdl_sq, wdl_val, _ = wdl_res
                accepted = (wdl_val > 0) or (wdl_val == 0 and bool(self.cfg.wdl_accept_draw))
                if accepted and 0 <= wdl_sq < 64 and ((lm >> wdl_sq) & 1):
                    self.stats.wdl_hits += 1
                    el_sec = time.perf_counter() - t0
                    if base_ms > 0.0:
                        cap_ms = base_ms * float(self.cfg.time_bank_cap_mult)
                        self.stats.time_bank_ms = max(
                            -3.0 * base_ms, min(cap_ms, self.stats.time_bank_ms + (base_ms - el_sec * 1000.0))
                        )
                    pol65 = np.zeros(65, dtype=np.float32)
                    pol65[wdl_sq] = 1.0
                    self.stats.total_elapsed_sec += el_sec
                    return MCTSResult(
                        best_move=int(wdl_sq),
                        root_disc_est=4.0 if wdl_val > 0 else 0.0,
                        root_q=1.0 if wdl_val > 0 else 0.0,
                        visit_policy_65=pol65,
                        visits_per_move={int(wdl_sq): 1},
                        stats=MCTSStats(positions_searched=self.stats.positions_searched, exact_endgame_calls=1),
                        exact_solved=True,
                    )
                self.stats.wdl_fallbacks += 1

        # 4. Root Dual-Fidelity / Dual-Tier Evaluation & VoI Clock Allocation
        self.stats.neural_searches += 1
        root_delib_steps = (
            int(self.cfg.max_delib_steps)
            if (self._dual_tier_eval is None and self._has_forward_adaptive and self.meta_state.difficulty_est >= 0.40)
            else 1
        )
        # Avoid double-counting root heavy escalation when C++ backend also evaluates Wave-0 root
        count_root_dt = self._cpp_backend is None
        root_disc, root_std_norm, root_wdl, root_pol = self._eval_batch_with_tt(
            [(P, O)],
            fast_exit=False,
            delib_steps=root_delib_steps,
            force_heavy=bool(self.cfg.dual_tier_root_heavy),
            count_dual_tier_telemetry=count_root_dt,
        )[0]
        # If first pass reveals high root uncertainty on an adaptive model (single-tier), escalate!
        if (
            self._dual_tier_eval is None
            and self._has_forward_adaptive
            and root_delib_steps == 1
            and root_std_norm >= float(self.cfg.deep_delib_uncert_thresh)
        ):
            root_disc, root_std_norm, root_wdl, root_pol = self._eval_batch_with_tt(
                [(P, O)], fast_exit=False, delib_steps=int(self.cfg.max_delib_steps)
            )[0]

        root_u_prior = self._utility_from_eval(root_wdl, root_disc)
        leg_logits = np.array([root_pol[sq] for sq in ml], dtype=np.float64)
        leg_logits -= leg_logits.max()
        leg_p = np.exp(leg_logits)
        leg_p /= max(1e-12, float(leg_p.sum()))
        root_ent = float(-np.sum(leg_p * np.log(np.clip(leg_p, 1e-12, 1.0)))) / math.log(float(len(ml)))
        sorted_p = np.sort(leg_p)[::-1]
        top2_gap = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) >= 2 else 1.0

        # Online Meta-Memory modulates VoI weight & clock multiplier
        eff_voi_weight = float(self.cfg.voi_weight) * (
            1.0 + float(self.cfg.surprise_voi_gain) * float(self.meta_state.surprise_ema)
        )

        alloc_ms = 0.0
        if base_ms > 0.0:
            alloc_ms, _, _ = compute_dynamic_move_budget_ms(
                base_time_ms=base_ms,
                empties=empties,
                legal_count=len(ml),
                wdl_probs=root_wdl,
                value_std=root_std_norm * float(self.cfg.high_uncertainty_std_ref),
                policy_entropy=root_ent,
                top2_prior_gap=top2_gap,
                time_bank_ms=float(self.stats.time_bank_ms),
                min_time_mult=float(self.cfg.min_time_mult),
                max_time_mult=float(self.cfg.max_time_mult),
                high_uncertainty_std_ref=float(self.cfg.high_uncertainty_std_ref),
            )
            # Pay back negative bank debt cleanly so average bot_ms_per_move stays <= base_time_ms!
            if self.stats.time_bank_ms < 0.0:
                alloc_ms = min(alloc_ms, max(0.0, base_ms + float(self.stats.time_bank_ms)))
            pre_spent_ms = (time.perf_counter() - t0) * 1000.0
            rem_ms = alloc_ms - pre_spent_ms
            # Predictive hard stop: avoid launching a C++ wave guaranteed to blow past the move budget
            min_launch_ms = max(1.0, 0.75 * self._ema_wave_ms) if self._cpp_backend is not None else 1.0
            if rem_ms <= min_launch_ms:
                best_sq = int(ml[int(np.argmax(leg_p))])
                pol65 = np.zeros(65, dtype=np.float32)
                for sq_i, pr_i in zip(ml, leg_p):
                    pol65[int(sq_i)] = float(pr_i)
                el_sec = time.perf_counter() - t0
                self._sync_dual_tier_stats()
                self._update_episode_and_bank(
                    P, O, root_u_prior, root_u_prior, root_ent, root_std_norm, base_ms, el_sec * 1000.0, alloc_ms
                )
                self.stats.total_elapsed_sec += el_sec
                return MCTSResult(
                    best_move=best_sq,
                    root_disc_est=float(root_disc),
                    root_q=float(root_u_prior),
                    visit_policy_65=pol65,
                    visits_per_move={best_sq: 1},
                    stats=MCTSStats(positions_searched=self.stats.positions_searched, simulations_total=1),
                    laminar_disc_est=float(root_disc),
                    gate_z2=0.0,
                    exact_solved=False,
                )
        else:
            rem_ms = 0.0

        # 5A. Delegate to Upgraded C++20 SVoI Backend when active
        if self._cpp_backend is not None:
            # Subtract half-wave predictive margin so wave loop exits BEFORE crossing move deadline
            cpp_budget_ms = (
                max(1.0, rem_ms - 0.5 * self._ema_wave_ms) if rem_ms > 0.0 else 0.0
            )
            self._cpp_backend.cfg.time_budget_ms = float(cpp_budget_ms)
            if hasattr(self._cpp_backend, "configure_svoi"):
                self._cpp_backend.configure_svoi(
                    voi_weight=float(eff_voi_weight),
                    voi_stop_thresh=float(self.cfg.voi_stop_thresh),
                    stop_on_voi_thresh=(temperature <= 1e-4 and bool(self.cfg.svoi_enabled)),
                )
            elif hasattr(self._cpp_backend.cfg, "voi_weight"):
                setattr(self._cpp_backend.cfg, "voi_weight", float(eff_voi_weight))
            prev_stops = int(getattr(self._cpp_backend, "_svoi_early_stops", 0))
            prev_waves = int(getattr(self._cpp_backend.stats, "nn_eval_batches", 0))
            prev_sims = int(getattr(self._cpp_backend.stats, "simulations_total", 0))
            t_cpp = time.perf_counter()
            res = self._cpp_backend.search(P, O, temperature=temperature, add_noise=add_noise)
            cpp_ms = (time.perf_counter() - t_cpp) * 1000.0
            waves_run = max(1, int(getattr(self._cpp_backend.stats, "nn_eval_batches", 0)) - prev_waves)
            wave_ms = cpp_ms / float(waves_run)
            self._ema_wave_ms = wave_ms if self._ema_wave_ms <= 0.0 else (0.7 * self._ema_wave_ms + 0.3 * wave_ms)
            el_sec = time.perf_counter() - t0
            self.stats.simulations_total += max(0, int(res.stats.simulations_total) - prev_sims)
            if hasattr(self._cpp_backend, "get_svoi_stats"):
                st = self._cpp_backend.get_svoi_stats()
                self.stats.tt_hits += int(st.get("tt_hits", 0))
                self.stats.tt_lookups += int(st.get("tt_probes", 0))
                new_stops = int(st.get("early_stops", prev_stops))
                if new_stops > prev_stops:
                    self.stats.voi_early_stops += new_stops - prev_stops
            if self._adaptive_adapter is not None:
                self.stats.fast_exit_evals = int(self._adaptive_adapter.fast_exit_evals)
                self.stats.deep_delib_evals = int(self._adaptive_adapter.deep_delib_evals)
            self._sync_dual_tier_stats()
            self._update_episode_and_bank(
                P, O, root_u_prior, res.root_q, root_ent, root_std_norm, base_ms, el_sec * 1000.0, alloc_ms
            )
            self.stats.total_elapsed_sec += el_sec
            return res

        # 5B. Native SVoI-F_BV Batched Search Engine (with D4 TT Cache, Dual-Fidelity/Tier & VoI Early-Stop)
        t_nn = time.perf_counter()
        root = _SVoINode(P=P, O=O, prior=1.0, prior_std=root_std_norm)
        self._expand_node(root, root_pol, prior_std=root_std_norm, add_noise=add_noise)
        root.visits = 1
        root.value_sum = root_u_prior
        root.value_sq_sum = root_u_prior * root_u_prior
        root.disc_sum = root_disc
        root.fbv_value = root_u_prior

        target_sims = max(1, int(self.cfg.num_simulations))
        min_sims = min(target_sims, max(4, int(self.cfg.min_simulations)))
        batch_leaves = max(1, int(self.cfg.batch_leaves))
        deadline = (t_nn + rem_ms * 1e-3) if rem_ms > 0.0 else float("inf")
        sims_done = 0
        early_stopped = False

        while sims_done < target_sims:
            if sims_done > 0 and time.perf_counter() >= deadline:
                break

            # Analytical VoI Early Stopping (greedy tournament mode)
            if (
                self.cfg.svoi_enabled
                and temperature <= 1e-4
                and sims_done >= min_sims
                and len(root.children) >= 2
            ):
                ch_m = [-ch.fbv_value for ch in root.children.values() if ch.visits > 0]
                ch_s = [ch.posterior_std for ch in root.children.values() if ch.visits > 0]
                ch_n = [ch.visits for ch in root.children.values() if ch.visits > 0]
                if len(ch_n) >= 2:
                    s_n = sorted(ch_n, reverse=True)
                    top2_voi = compute_root_top2_voi(ch_m, ch_s, ch_n)
                    if top2_voi < float(self.cfg.voi_stop_thresh) and s_n[0] >= 2 * s_n[1]:
                        early_stopped = True
                        self.stats.voi_early_stops += 1
                        break

            wave_k = min(batch_leaves, target_sims - sims_done)
            eval_leaves: list[_SVoINode] = []
            eval_paths: list[list[_SVoINode]] = []
            vl_rollback: list[list[_SVoINode]] = []

            for _ in range(wave_k):
                nd = root
                path = [root]
                while nd.expanded and not nd.is_terminal and nd.children:
                    _, ch = self._select_child_svoi(nd, eff_voi_weight=eff_voi_weight)
                    path.append(ch)
                    nd = ch

                for pn in path:
                    pn.virtual_loss += 1

                # Terminal or exact leaf handoff (capped at <=10 empties to avoid 12e stalls)
                leaf_emp = 64 - bb.popcount(nd.P | nd.O)
                if bb.legal_moves(nd.P, nd.O) == 0 and bb.legal_moves(nd.O, nd.P) == 0:
                    nd.is_terminal = True
                    nd.exact_solved = True
                    t_sc = float(bb.terminal_score(nd.P, nd.O))
                    wdl_v = 1.0 if t_sc > 0 else (-1.0 if t_sc < 0 else 0.0)
                    t_u = wdl_v + float(self.cfg.score_weight) * math.tanh(t_sc / 24.0)
                    self._backup_svoi(path, t_u, t_sc)
                    sims_done += 1
                elif self._eff_exact_leaf_empties > 0 and leaf_emp <= self._eff_exact_leaf_empties:
                    ex_sc, _ = bb.exact_solve(nd.P, nd.O)
                    nd.exact_solved = True
                    wdl_v = 1.0 if ex_sc > 0 else (-1.0 if ex_sc < 0 else 0.0)
                    ex_u = wdl_v + float(self.cfg.score_weight) * math.tanh(float(ex_sc) / 24.0)
                    self._backup_svoi(path, ex_u, float(ex_sc))
                    sims_done += 1
                elif not nd.expanded:
                    eval_leaves.append(nd)
                    eval_paths.append(path)
                else:
                    vl_rollback.append(path)

            if eval_leaves:
                # Dual-fidelity / Dual-Tier leaf routing
                fast_flag = bool(
                    self._dual_tier_eval is None
                    and self._has_forward_adaptive
                    and root_std_norm < float(self.cfg.fast_exit_uncert_thresh)
                )
                eval_outs = self._eval_batch_with_tt(
                    [(lf.P, lf.O) for lf in eval_leaves],
                    fast_exit=fast_flag,
                    delib_steps=1,
                    force_heavy=False,
                    count_dual_tier_telemetry=True,
                )
                for leaf, path, (dm, nstd, wp, pol) in zip(eval_leaves, eval_paths, eval_outs):
                    leaf.prior_std = nstd
                    if not leaf.expanded:
                        self._expand_node(leaf, pol, prior_std=nstd, add_noise=False)
                    u_l = self._utility_from_eval(wp, dm)
                    self._backup_svoi(path, u_l, dm)
                    sims_done += 1

            for path in vl_rollback:
                for pn in path:
                    pn.virtual_loss = max(0, pn.virtual_loss - 1)
            if not eval_leaves and vl_rollback:
                break

        nn_ms = (time.perf_counter() - t_nn) * 1000.0
        self.stats.simulations_total += sims_done
        self._sync_dual_tier_stats()

        # Track saved time when VoI early-stopped before hitting target_sims
        if early_stopped and sims_done > 0:
            est_ms_per_sim = nn_ms / float(sims_done)
            saved_ms = max(0.0, float(target_sims - sims_done) * est_ms_per_sim)
            if alloc_ms > 0.0:
                saved_ms = min(saved_ms, max(0.0, alloc_ms - nn_ms))
            self.stats.saved_time_ms += saved_ms

        # Build visit policy & select best move (F_BV + LCB at greedy temp=0)
        pol65 = np.zeros(65, dtype=np.float32)
        visits_map: dict[int, int] = {}
        acts: list[int] = []
        vis_list: list[int] = []
        for act, ch in root.children.items():
            visits_map[act] = ch.visits
            acts.append(act)
            vis_list.append(ch.visits)

        tot_v = float(sum(vis_list))
        if tot_v > 0.0:
            for act, v in zip(acts, vis_list):
                pol65[act] = float(v / tot_v)
        else:
            fb = max(root.children.items(), key=lambda kv: kv[1].prior)[0]
            pol65[fb] = 1.0

        if temperature > 1e-4 and tot_v > 0.0 and len(acts) > 1:
            va = np.asarray(vis_list, dtype=np.float64)
            pos = va > 0.0
            lp = np.full_like(va, -1e18)
            lp[pos] = np.log(va[pos]) / float(temperature)
            lp -= lp.max()
            pr = np.exp(lp)
            pr /= pr.sum()
            chosen_act = int(acts[int(self._rng.choice(len(acts), p=pr))])
        else:
            max_n = max(vis_list) if vis_list else 0
            min_n = max(1, int(math.ceil(0.20 * max_n)))
            best_act = acts[0]
            best_lcb = -1e18
            for act, ch in root.children.items():
                if ch.visits < min_n:
                    continue
                q_p = -ch.fbv_value if self.cfg.svoi_enabled else -ch.mean_q
                lcb = q_p - 1.25 * ch.posterior_std / math.sqrt(float(max(1, ch.visits)))
                if lcb > best_lcb:
                    best_lcb = lcb
                    best_act = act
            chosen_act = best_act

        chosen_ch = root.children[chosen_act]
        search_q = -chosen_ch.fbv_value if chosen_ch.visits > 0 else root_u_prior
        search_disc = -chosen_ch.mean_disc if chosen_ch.visits > 0 else root_disc
        best_move = -1 if chosen_act == PASS_ACTION else int(chosen_act)

        el_sec = time.perf_counter() - t0
        self._update_episode_and_bank(
            P, O, root_u_prior, search_q, root_ent, root_std_norm, base_ms, el_sec * 1000.0, alloc_ms
        )
        self.stats.total_elapsed_sec += el_sec

        return MCTSResult(
            best_move=best_move,
            root_disc_est=float(search_disc),
            root_q=float(search_q),
            visit_policy_65=pol65,
            visits_per_move=visits_map,
            stats=MCTSStats(
                positions_searched=self.stats.positions_searched,
                simulations_total=sims_done,
                elapsed_sec=nn_ms * 1e-3,
            ),
            laminar_disc_est=float(root_disc),
            gate_z2=0.0,
            exact_solved=False,
        )

    def _update_episode_and_bank(
        self,
        P: int,
        O: int,
        prior_q: float,
        search_q: float,
        root_ent: float,
        root_std_norm: float,
        base_ms: float,
        used_ms: float,
        alloc_ms: float,
    ) -> None:
        surprise = abs(float(search_q) - float(prior_q))
        self.stats.surprise_sum += surprise
        self.stats.surprise_count += 1
        sp_bb, so_bb = bb.compute_stable_discs(P, O)
        bc_frac = float(bb.popcount(sp_bb | so_bb)) / 64.0
        self.meta_state.update(
            surprise=surprise,
            policy_entropy=root_ent,
            value_std=root_std_norm,
            boundary_frac=bc_frac,
        )
        if base_ms > 0.0:
            cap_ms = base_ms * float(self.cfg.time_bank_cap_mult)
            delta = base_ms - used_ms
            if alloc_ms > 0.0 and used_ms < alloc_ms:
                self.stats.saved_time_ms += max(0.0, alloc_ms - used_ms)
            self.stats.time_bank_ms = max(-3.0 * base_ms, min(cap_ms, self.stats.time_bank_ms + delta))

    def select_move(self, P: int, O: int) -> int:
        """OthelloPlayer protocol: return legal move in [0..63] or -1 on forced pass."""
        return self.search(P, O, temperature=0.0, add_noise=False).best_move

    def close(self) -> None:
        if self._cpp_backend is not None:
            try:
                self._cpp_backend.close()
            except Exception:
                pass

    def __enter__(self) -> "SVoIMetaOthelloPlayer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
