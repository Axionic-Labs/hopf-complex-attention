"""MetaZero-F_BV Core RL Infrastructure: Epistemic Priority Replay, PFSP League, SPRT & TD(lambda_VoI).

Clean-room Division-3 self-play RL engine components:
1. `EpistemicReplayBuffer`:
   - Compact `np.memmap`-backed (or RAM-backed) circular ring buffer storing `MetaZeroSample`
     records (`P, O, exact_final_disc, td_voi_disc, search_disc, search_std, surprise,
     pi_improved[65], opp_reply_move, has_full_policy, is_novel_fork, priority, game_id,
     generation`).
   - Prioritized Epistemic Sampling `p_i ∝ (|exact_disc - prior_disc| + 2.0 * surprise + eps)^alpha`
     with exact normalized Importance-Sampling weights `w_i = (N * P(i))^(-beta) / max_w`.
   - Exact 8-way D4 symmetry augmentation across `(P, O)`, `pi_improved[65]`, and `opp_reply_move`
     using C++20 `extract_features_batch`.
   - Curated Divergent Midgame Refutation Fork Pool (`sample_novel_forks(k)`) for Go-Explore
     forking from discovered tactical cliffs (`empties in [24..48]`, `surprise >= 3.5d`).
2. `PFSPLeagueManager` & Exact `SPRT`:
   - Elo-rated league of Historical Champions + High-Novelty Exploiter.
   - Schedules 70% Current vs. Current / 20% Current vs. PFSP Historical Champions
     (`p_opp ∝ (1 - winrate)^p`) / 10% Current vs. High-Novelty Exploiter.
   - Exact Wald SPRT (`elo0=0, elo1=20, alpha=0.05, beta=0.05`) + paired-opening bootstrap
     promotion gating.
3. Exact-Anchored `TD(lambda_VoI)` Trajectory Finalizer (`finalize_metazero_trajectory`):
   - Variance-weighted exact-anchored retrograde value backup smoothly trusting exact `Ex20+WDL24`
     endgame outcomes when midgame tree variance is high, and blending confident low-variance
     midgame search estimates when tree variance is low.
"""

from __future__ import annotations

import json
import math
import os
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

from ..data.dataset import IGNORE_INDEX, PASS_MOVE_INDEX
from ..game import bitboard as bb
from ..game.features import extract_features_batch
from ..search.edax_bridge import _score_to_elo
from ..search.xot_book import canonical_d4_with_sym


# ---------------------------------------------------------------------------
# 1. Compact Packed `MetaZeroSample` Record Schema (184 Bytes / Position)
# ---------------------------------------------------------------------------

METAZERO_SAMPLE_DTYPE = np.dtype(
    [
        ("P", "<u8"),
        ("O", "<u8"),
        ("exact_final_disc", "<f4"),
        ("td_voi_disc", "<f4"),
        ("search_disc", "<f4"),
        ("search_std", "<f4"),
        ("prior_disc", "<f4"),
        ("surprise", "<f4"),
        ("pi_improved", "<f2", (65,)),
        ("opp_reply_move", "<i2"),
        ("has_full_policy", "u1"),
        ("is_novel_fork", "u1"),
        ("priority", "<f4"),
        ("game_id", "<i4"),
        ("generation", "<i4"),
    ],
    align=False,
)
METAZERO_RECORD_BYTES: int = int(METAZERO_SAMPLE_DTYPE.itemsize)


@dataclass
class MetaZeroSample:
    """Typed single self-play training record matching `METAZERO_SAMPLE_DTYPE`."""

    P: int
    O: int
    exact_final_disc: float
    td_voi_disc: float
    search_disc: float
    search_std: float
    prior_disc: float
    surprise: float
    pi_improved: np.ndarray        # float32[65]
    opp_reply_move: int = IGNORE_INDEX
    has_full_policy: bool = True
    is_novel_fork: bool = False
    priority: float = 1.0
    game_id: int = 0
    generation: int = 0

    def to_structured(self) -> np.ndarray:
        arr = np.zeros(1, dtype=METAZERO_SAMPLE_DTYPE)
        arr["P"][0] = np.uint64(self.P & bb.MASK64)
        arr["O"][0] = np.uint64(self.O & bb.MASK64)
        arr["exact_final_disc"][0] = np.float32(self.exact_final_disc)
        arr["td_voi_disc"][0] = np.float32(self.td_voi_disc)
        arr["search_disc"][0] = np.float32(self.search_disc)
        arr["search_std"][0] = np.float32(max(0.0, self.search_std))
        arr["prior_disc"][0] = np.float32(self.prior_disc)
        arr["surprise"][0] = np.float32(max(0.0, self.surprise))
        pi = np.asarray(self.pi_improved, dtype=np.float32).reshape(65)
        s = float(pi.sum())
        if s > 1e-8:
            pi = pi / s
        arr["pi_improved"][0] = pi.astype(np.float16)
        arr["opp_reply_move"][0] = np.int16(self.opp_reply_move)
        arr["has_full_policy"][0] = np.uint8(1 if self.has_full_policy else 0)
        arr["is_novel_fork"][0] = np.uint8(1 if self.is_novel_fork else 0)
        arr["priority"][0] = np.float32(max(1e-4, self.priority))
        arr["game_id"][0] = np.int32(self.game_id)
        arr["generation"][0] = np.int32(self.generation)
        return arr


def compute_epistemic_priority(
    exact_final_disc: float | np.ndarray,
    prior_disc: float | np.ndarray,
    surprise: float | np.ndarray,
    *,
    eps: float = 0.25,
) -> float | np.ndarray:
    """Epistemic priority score `|exact_disc - prior_disc| + 2.0 * surprise + eps`."""
    val = np.abs(np.asarray(exact_final_disc, dtype=np.float32) - np.asarray(prior_disc, dtype=np.float32))
    surp = np.maximum(0.0, np.asarray(surprise, dtype=np.float32))
    out = val + 2.0 * surp + float(max(1e-4, eps))
    if np.ndim(exact_final_disc) == 0 and np.ndim(prior_disc) == 0 and np.ndim(surprise) == 0:
        return float(out)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Exact-Anchored `TD(lambda_VoI)` Trajectory Finalizer
# ---------------------------------------------------------------------------

@dataclass
class RawPlyStep:
    """Single midgame ply collected during self-play before terminal exact anchoring."""

    P: int
    O: int
    stm_sign: int                  # +1 if same player as reference frame (ply 0), -1 if opponent
    prior_disc: float              # neural prior disc estimate from current stm's view
    search_disc: float             # root search disc estimate from current stm's view
    search_std: float              # root epistemic std (in discs)
    pi_improved: np.ndarray        # float32[65] improved policy (Gumbel Completed-Q or SVoI visits)
    has_full_policy: bool
    chosen_move: int               # 0..63 or 64 (pass)
    is_novel_fork: bool = False


def finalize_metazero_trajectory(
    steps: Sequence[RawPlyStep],
    exact_terminal_disc_ref: float,
    *,
    game_id: int = 0,
    generation: int = 0,
    lambda_base: float = 0.70,
    lambda_min: float = 0.35,
    sigma_ref_discs: float = 4.0,
    exact_anchor_floor: float = 0.0,
    priority_eps: float = 0.25,
) -> np.ndarray:
    """Convert raw self-play plies into exact-anchored `TD(lambda_VoI)` `METAZERO_SAMPLE_DTYPE` records.

    Args:
        steps: Chronological `RawPlyStep` list (`stm_sign` tracks side-to-move polarity cleanly
            even across forced passes!).
        exact_terminal_disc_ref: Exact terminal disc diff in `[-64, +64]` from the reference frame
            (`stm_sign == +1`).
        lambda_base: Base TD trace weight when midgame search variance is small.
        sigma_ref_discs: Variance scale controlling how quickly high search uncertainty
            (`search_std^2 >> sigma_ref_discs^2`) pushes `lambda_VoI -> 1.0` (exact endgame anchor!).

    Returns:
        Structured `np.ndarray` of shape `(len(steps),)` with dtype `METAZERO_SAMPLE_DTYPE`.
    """
    T = len(steps)
    if T == 0:
        return np.empty(0, dtype=METAZERO_SAMPLE_DTYPE)

    out = np.zeros(T, dtype=METAZERO_SAMPLE_DTYPE)
    z_ref = float(np.clip(exact_terminal_disc_ref, -64.0, 64.0))
    sig_ref_sq = max(1e-4, float(sigma_ref_discs) ** 2)
    lam_b = float(np.clip(lambda_base, 0.0, 1.0))
    lam_lo = float(np.clip(lambda_min, 0.0, lam_b))

    # Backward exact-anchored TD(lambda_VoI) in consistent reference frame
    g_ref = z_ref
    td_targets_ref = np.empty(T, dtype=np.float32)
    for t in range(T - 1, -1, -1):
        st = steps[t]
        sgn = 1.0 if int(st.stm_sign) >= 0 else -1.0
        v_search_ref = float(st.search_disc) * sgn
        var_tree = float(max(0.0, st.search_std)) ** 2
        # Adaptive lambda_VoI: high tree variance -> trust exact anchor (lambda -> 1.0)!
        frac = var_tree / (var_tree + sig_ref_sq)
        lam_voi = float(np.clip(lam_b + (1.0 - lam_b) * frac, lam_lo, 1.0))
        if t == T - 1:
            g_ref = (1.0 - lam_voi) * v_search_ref + lam_voi * z_ref
        else:
            g_ref = (1.0 - lam_voi) * v_search_ref + lam_voi * g_ref
        # Optional exact-anchor convex floor prevents exponential washout across 40+ midgame plies
        ef = float(np.clip(exact_anchor_floor, 0.0, 1.0))
        blended_ref = ef * z_ref + (1.0 - ef) * g_ref if ef > 0.0 else g_ref
        td_targets_ref[t] = np.float32(np.clip(blended_ref, -64.0, 64.0))

    for t, st in enumerate(steps):
        sgn = 1.0 if int(st.stm_sign) >= 0 else -1.0
        exact_stm = float(z_ref * sgn)
        td_stm = float(td_targets_ref[t] * sgn)
        surprise = abs(float(st.search_disc) - float(st.prior_disc))
        prio = float(compute_epistemic_priority(exact_stm, st.prior_disc, surprise, eps=priority_eps))

        # Auxiliary opponent reply move (only if next ply belongs to the opposing side!)
        opp_mv = IGNORE_INDEX
        if t + 1 < T and int(steps[t + 1].stm_sign) != int(st.stm_sign):
            cm = int(steps[t + 1].chosen_move)
            if 0 <= cm <= 64:
                opp_mv = cm

        pi = np.asarray(st.pi_improved, dtype=np.float32).reshape(65)
        pi_sum = float(pi.sum())
        if pi_sum > 1e-8:
            pi = pi / pi_sum

        out["P"][t] = np.uint64(st.P & bb.MASK64)
        out["O"][t] = np.uint64(st.O & bb.MASK64)
        out["exact_final_disc"][t] = np.float32(exact_stm)
        out["td_voi_disc"][t] = np.float32(td_stm)
        out["search_disc"][t] = np.float32(st.search_disc)
        out["search_std"][t] = np.float32(max(0.0, st.search_std))
        out["prior_disc"][t] = np.float32(st.prior_disc)
        out["surprise"][t] = np.float32(surprise)
        out["pi_improved"][t] = pi.astype(np.float16)
        out["opp_reply_move"][t] = np.int16(opp_mv)
        out["has_full_policy"][t] = np.uint8(1 if st.has_full_policy else 0)
        out["is_novel_fork"][t] = np.uint8(1 if st.is_novel_fork else 0)
        out["priority"][t] = np.float32(max(1e-4, prio))
        out["game_id"][t] = np.int32(game_id)
        out["generation"][t] = np.int32(generation)

    return out


# ---------------------------------------------------------------------------
# 3. `EpistemicReplayBuffer`: Memmap/RAM Ring + Priority IS + Exact D4 + Novel Forks
# ---------------------------------------------------------------------------

_D4_PERM_65 = np.zeros((8, 65), dtype=np.int64)
for _s in range(8):
    for _sq in range(64):
        _D4_PERM_65[_s, _sq] = bb.D4_MAP[_s][_sq]
    _D4_PERM_65[_s, 64] = 64


class EpistemicReplayBuffer:
    """Prioritized Epistemic Replay Buffer with exact IS weights, 8-way D4 aug, & Go-Explore Fork Pool."""

    def __init__(
        self,
        capacity: int = 200_000,
        *,
        alpha: float = 0.6,
        eps: float = 0.25,
        memmap_path: Optional[str | Path] = None,
        fork_min_empties: int = 24,
        fork_max_empties: int = 48,
        fork_surprise_thresh: float = 3.5,
        max_novel_forks: int = 20_000,
    ) -> None:
        self.capacity = max(16, int(capacity))
        self.alpha = float(max(0.0, alpha))
        self.eps = float(max(1e-4, eps))
        self.fork_min_empties = int(fork_min_empties)
        self.fork_max_empties = int(fork_max_empties)
        self.fork_surprise_thresh = float(fork_surprise_thresh)
        self.max_novel_forks = max(16, int(max_novel_forks))

        self.memmap_path: Optional[Path] = None
        if memmap_path is not None:
            p = Path(memmap_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self.memmap_path = p
            self._buf: np.ndarray = np.memmap(
                p, dtype=METAZERO_SAMPLE_DTYPE, mode="w+", shape=(self.capacity,)
            )
        else:
            self._buf = np.zeros(self.capacity, dtype=METAZERO_SAMPLE_DTYPE)

        self._priorities = np.zeros(self.capacity, dtype=np.float64)
        self._head: int = 0
        self._size: int = 0
        self.total_added: int = 0

        # Canonical D4-deduplicated Divergent Midgame Refutation Fork Pool: (cP, cO) -> (P, O, surprise)
        self._novel_forks: OrderedDict[tuple[int, int], tuple[int, int, float]] = OrderedDict()

    def __len__(self) -> int:
        return self._size

    @property
    def num_novel_forks(self) -> int:
        return len(self._novel_forks)

    def add_sample(self, sample: MetaZeroSample) -> None:
        self.add_records(sample.to_structured())

    def add_records(self, records: np.ndarray) -> int:
        """Append structured `METAZERO_SAMPLE_DTYPE` records into circular buffer & update Fork Pool."""
        arr = np.ascontiguousarray(records, dtype=METAZERO_SAMPLE_DTYPE).reshape(-1)
        n = int(arr.size)
        if n == 0:
            return 0

        # Ensure strictly positive priorities
        prios = arr["priority"].astype(np.float64)
        invalid_p = (~np.isfinite(prios)) | (prios <= 0.0)
        if np.any(invalid_p):
            recomp = compute_epistemic_priority(
                arr["exact_final_disc"][invalid_p],
                arr["prior_disc"][invalid_p],
                arr["surprise"][invalid_p],
                eps=self.eps,
            )
            prios[invalid_p] = recomp
            arr["priority"][invalid_p] = recomp.astype(np.float32)

        # Circular write (handles wrapping cleanly even if n > capacity)
        if n >= self.capacity:
            arr = arr[-self.capacity :]
            prios = prios[-self.capacity :]
            n = self.capacity
            self._buf[:] = arr
            self._priorities[:] = prios
            self._head = 0
            self._size = self.capacity
        else:
            end = self._head + n
            if end <= self.capacity:
                self._buf[self._head : end] = arr
                self._priorities[self._head : end] = prios
            else:
                first = self.capacity - self._head
                self._buf[self._head :] = arr[:first]
                self._priorities[self._head :] = prios[:first]
                rem = n - first
                self._buf[:rem] = arr[first:]
                self._priorities[:rem] = prios[first:]
            self._head = end % self.capacity
            self._size = min(self.capacity, self._size + n)

        self.total_added += n

        # Curate Divergent Midgame Refutation Fork Pool (`empties in [24..48]`, `surprise >= thresh`)
        surp_arr = arr["surprise"]
        cand_idx = np.flatnonzero(surp_arr >= self.fork_surprise_thresh)
        for idx in cand_idx:
            p_i = int(arr["P"][idx])
            o_i = int(arr["O"][idx])
            emp = 64 - bb.popcount(p_i | o_i)
            if self.fork_min_empties <= emp <= self.fork_max_empties and bb.legal_moves(p_i, o_i) != 0:
                cP, cO, _ = canonical_d4_with_sym(p_i, o_i)
                key = (cP, cO)
                s_val = float(surp_arr[idx])
                prev = self._novel_forks.get(key)
                if prev is None or s_val > prev[2]:
                    self._novel_forks[key] = (p_i, o_i, s_val)
                    self._novel_forks.move_to_end(key)
                    if len(self._novel_forks) > self.max_novel_forks:
                        self._novel_forks.popitem(last=False)

        return n

    def sample_novel_forks(
        self,
        k: int,
        rng: Optional[np.random.Generator] = None,
    ) -> list[tuple[int, int, float]]:
        """Sample up to `k` high-surprise midgame cliff positions `(P, O, surprise)` weighted by surprise."""
        if k <= 0 or not self._novel_forks:
            return []
        gen = rng if rng is not None else np.random.default_rng()
        items = list(self._novel_forks.values())
        weights = np.array([max(0.1, it[2]) for it in items], dtype=np.float64)
        probs = weights / weights.sum()
        count = min(int(k), len(items))
        chosen = gen.choice(len(items), size=count, replace=(k > len(items)), p=probs)
        return [items[int(i)] for i in chosen]

    def update_priorities(self, indices: np.ndarray | Sequence[int], new_priorities: np.ndarray | Sequence[float]) -> None:
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        pr = np.maximum(self.eps, np.asarray(new_priorities, dtype=np.float64).reshape(-1))
        valid = (idx >= 0) & (idx < self._size)
        if np.any(valid):
            self._priorities[idx[valid]] = pr[valid]
            self._buf["priority"][idx[valid]] = pr[valid].astype(np.float32)

    def sample_batch(
        self,
        batch_size: int,
        *,
        beta: float = 0.4,
        augment_d4: bool = True,
        keep_fast_gumbel_policy: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> dict[str, torch.Tensor]:
        """Sample a prioritized epistemic batch with exact IS weights & exact 8-way D4 augmentation."""
        if self._size <= 0:
            raise ValueError("Cannot sample from an empty EpistemicReplayBuffer.")
        gen = rng if rng is not None else np.random.default_rng()
        b = int(batch_size)
        n = self._size

        # Exact prioritized epistemic distribution P(i) = p_i^alpha / sum_j p_j^alpha
        raw_p = np.maximum(1e-6, self._priorities[:n])
        if self.alpha > 0.0:
            scaled = np.power(raw_p, self.alpha)
            probs = scaled / float(scaled.sum())
            # Fast O(B log N) inverse-CDF sampling (works smoothly even at N = 500K+)
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            u = gen.random(b)
            indices = np.searchsorted(cdf, u, side="right")
            indices = np.clip(indices, 0, n - 1).astype(np.int64)
            chosen_probs = probs[indices]
        else:
            indices = gen.integers(0, n, size=b, dtype=np.int64)
            chosen_probs = np.full(b, 1.0 / float(n), dtype=np.float64)

        # Exact normalized Importance-Sampling weights: w_i = (N * P(i))^(-beta) / max_w
        b_exp = float(max(0.0, beta))
        if b_exp > 0.0:
            is_w = np.power(float(n) * np.maximum(1e-12, chosen_probs), -b_exp)
            is_w = (is_w / max(1e-12, float(is_w.max()))).astype(np.float32)
        else:
            is_w = np.ones(b, dtype=np.float32)

        recs = np.array(self._buf[indices], copy=True)
        P_arr = recs["P"].astype(np.uint64, copy=True)
        O_arr = recs["O"].astype(np.uint64, copy=True)
        pi_arr = recs["pi_improved"].astype(np.float32, copy=True)
        opp_mv = recs["opp_reply_move"].astype(np.int64, copy=True)
        has_pol = recs["has_full_policy"].astype(np.bool_, copy=True)

        # Exact 8-way D4 symmetry augmentation on (P, O), pi_improved[65], and opp_reply_move!
        if augment_d4:
            syms = gen.integers(0, 8, size=b)
            pi_aug = np.empty_like(pi_arr)
            for i in range(b):
                s = int(syms[i])
                if s == 0:
                    pi_aug[i] = pi_arr[i]
                    continue
                P_arr[i] = np.uint64(bb.transform_bitboard(int(P_arr[i]), s))
                O_arr[i] = np.uint64(bb.transform_bitboard(int(O_arr[i]), s))
                # Forward-scatter original square probabilities to their D4-mapped target squares
                pi_aug[i].fill(0.0)
                pi_aug[i, _D4_PERM_65[s]] = pi_arr[i]
                om = int(opp_mv[i])
                if 0 <= om < 64:
                    opp_mv[i] = int(bb.D4_MAP[s][om])
            pi_arr = pi_aug

        # C++20 vectorized feature extraction + exact legal mask
        sp_np, gl_np = extract_features_batch(P_arr, O_arr)
        legal_mask = np.zeros((b, 65), dtype=np.bool_)
        for i in range(b):
            lm = bb.legal_moves(int(P_arr[i]), int(O_arr[i]))
            if lm == 0:
                legal_mask[i, PASS_MOVE_INDEX] = True
            else:
                m = lm
                while m:
                    lsb = m & -m
                    legal_mask[i, lsb.bit_length() - 1] = True
                    m ^= lsb

        # Zero out policy distribution on fast-search rows unless Theorem-2 Gumbel-SVoI
        # Completed-Q policy targets are explicitly retained (`keep_fast_gumbel_policy=True`).
        if not keep_fast_gumbel_policy:
            pi_arr[~has_pol] = 0.0

        return {
            "spatial": torch.from_numpy(sp_np),
            "global": torch.from_numpy(gl_np),
            "exact_final_disc": torch.from_numpy(recs["exact_final_disc"].astype(np.float32, copy=True)),
            "td_voi_disc": torch.from_numpy(recs["td_voi_disc"].astype(np.float32, copy=True)),
            "search_disc": torch.from_numpy(recs["search_disc"].astype(np.float32, copy=True)),
            "search_std": torch.from_numpy(recs["search_std"].astype(np.float32, copy=True)),
            "surprise": torch.from_numpy(recs["surprise"].astype(np.float32, copy=True)),
            "pi_improved": torch.from_numpy(pi_arr),
            "opp_reply_move": torch.from_numpy(opp_mv),
            "has_full_policy": torch.from_numpy(has_pol),
            "legal_mask": torch.from_numpy(legal_mask),
            "is_weights": torch.from_numpy(is_w),
            "indices": torch.from_numpy(indices),
            "game_id": torch.from_numpy(recs["game_id"].astype(np.int64, copy=True)),
        }

    def close(self) -> None:
        if isinstance(self._buf, np.memmap):
            try:
                self._buf.flush()
            except Exception:
                pass
            mm = getattr(self._buf, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# 4. Exact SPRT (Sequential Probability Ratio Test) & `PFSPLeagueManager`
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SPRTResult:
    """Wald Sequential Probability Ratio Test outcome for promotion gating."""

    llr: float
    lower_bound: float
    upper_bound: float
    decision: str          # "accept" | "reject" | "continue"
    score_rate: float
    elo_est: float
    total_games: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_sprt_llr(
    wins: int,
    draws: int,
    losses: int,
    *,
    elo0: float = 0.0,
    elo1: float = 20.0,
    alpha: float = 0.05,
    beta: float = 0.05,
) -> SPRTResult:
    """Exact variance-normalized trinomial SPRT (Fishtest / AlphaZero / KataGo standard).

    Tests `H0: Elo <= elo0` vs `H1: Elo >= elo1` with Type-I error `alpha` and Type-II error `beta`.
    """
    n = int(wins) + int(draws) + int(losses)
    lower = math.log(float(beta) / (1.0 - float(alpha)))
    upper = math.log((1.0 - float(beta)) / float(alpha))
    if n <= 0:
        return SPRTResult(0.0, lower, upper, "continue", 0.5, 0.0, 0)

    s_emp = (float(wins) + 0.5 * float(draws)) / float(n)
    s0 = 1.0 / (1.0 + math.pow(10.0, -float(elo0) / 400.0))
    s1 = 1.0 / (1.0 + math.pow(10.0, -float(elo1) / 400.0))

    # Empirical trinomial score variance with conservative small-sample Bernoulli floor
    p_w = float(wins) / float(n)
    p_d = float(draws) / float(n)
    p_l = float(losses) / float(n)
    emp_var = p_w * (1.0 - s_emp) ** 2 + p_d * (0.5 - s_emp) ** 2 + p_l * (0.0 - s_emp) ** 2
    var_floor = 0.04 if n < 10 else 1e-4
    var_s = max(var_floor, emp_var)

    # Exact Gaussian/trinomial LLR = N * [(s_emp - s0)^2 - (s_emp - s1)^2] / (2 * var_s)
    # = N * (s1 - s0) * (2 * s_emp - s0 - s1) / (2 * var_s)
    llr = float(n) * (s1 - s0) * (2.0 * s_emp - s0 - s1) / (2.0 * var_s)

    if llr >= upper:
        decision = "accept"
    elif llr <= lower:
        decision = "reject"
    else:
        decision = "continue"

    eps = 0.5 / float(n + 1)
    elo_est = _score_to_elo(s_emp, eps=eps)
    return SPRTResult(
        llr=float(llr),
        lower_bound=float(lower),
        upper_bound=float(upper),
        decision=decision,
        score_rate=float(s_emp),
        elo_est=float(elo_est),
        total_games=n,
    )


@dataclass
class LeagueMember:
    """Single Elo-rated member of the PFSP League (Champion, Historical, or Exploiter)."""

    member_id: str
    role: str                  # "champion" | "historical" | "exploiter"
    generation: int
    elo: float = 1500.0
    wins_vs_cur: int = 0       # how often CURRENT beat THIS member
    draws_vs_cur: int = 0
    losses_vs_cur: int = 0
    checkpoint_path: Optional[str] = None

    @property
    def games_vs_cur(self) -> int:
        return self.wins_vs_cur + self.draws_vs_cur + self.losses_vs_cur

    @property
    def cur_winrate_against(self) -> float:
        g = self.games_vs_cur
        if g <= 0:
            return 0.5
        return (float(self.wins_vs_cur) + 0.5 * float(self.draws_vs_cur)) / float(g)

    def to_dict(self) -> dict[str, Any]:
        return {
            "member_id": self.member_id,
            "role": self.role,
            "generation": int(self.generation),
            "elo": round(float(self.elo), 2),
            "games_vs_cur": int(self.games_vs_cur),
            "cur_winrate_against": round(float(self.cur_winrate_against), 4),
            "checkpoint_path": self.checkpoint_path,
        }


@dataclass(frozen=True)
class LeagueMatchup:
    """Scheduled self-play matchup allocation."""

    matchup_type: str      # "self_play" | "pfsp_historical" | "exploiter"
    opponent_id: str
    num_games: int
    novelty_eta: float = 0.0
    opening_temp: float = 1.0


class PFSPLeagueManager:
    """Prioritized Fictitious Self-Play (PFSP) League + Exploiter + SPRT Promotion Manager."""

    def __init__(
        self,
        league_dir: Optional[str | Path] = None,
        *,
        self_play_frac: float = 0.70,
        pfsp_frac: float = 0.20,
        exploiter_frac: float = 0.10,
        pfsp_power: float = 2.0,
        elo_k_factor: float = 24.0,
        max_historical: int = 24,
        exploiter_novelty_eta: float = 0.60,
        exploiter_open_temp: float = 1.35,
    ) -> None:
        self.league_dir = Path(league_dir) if league_dir is not None else None
        if self.league_dir is not None:
            self.league_dir.mkdir(parents=True, exist_ok=True)
        self.self_play_frac = float(self_play_frac)
        self.pfsp_frac = float(pfsp_frac)
        self.exploiter_frac = float(exploiter_frac)
        self.pfsp_power = float(max(0.0, pfsp_power))
        self.elo_k_factor = float(elo_k_factor)
        self.max_historical = max(2, int(max_historical))
        self.exploiter_novelty_eta = float(exploiter_novelty_eta)
        self.exploiter_open_temp = float(exploiter_open_temp)

        self.members: dict[str, LeagueMember] = {}
        self._state_dicts: dict[str, dict[str, torch.Tensor]] = {}
        self.current_champion_id: Optional[str] = None
        self.exploiter_id: Optional[str] = None

    def register_champion(
        self,
        generation: int,
        *,
        state_dict: Optional[dict[str, torch.Tensor]] = None,
        checkpoint_path: Optional[str | Path] = None,
        elo: Optional[float] = None,
    ) -> LeagueMember:
        """Promote a new Champion and archive the previous Champion into the PFSP historical pool."""
        prev_elo = 1500.0
        if self.current_champion_id is not None and self.current_champion_id in self.members:
            prev = self.members[self.current_champion_id]
            prev.role = "historical"
            prev_elo = prev.elo

        mid = f"champ_gen{generation:03d}"
        ckpt_str: Optional[str] = None
        if checkpoint_path is not None:
            ckpt_str = str(Path(checkpoint_path).resolve())
        elif self.league_dir is not None and state_dict is not None:
            out_p = self.league_dir / f"{mid}.pt"
            torch.save({"member_id": mid, "generation": generation, "state_dict": state_dict}, out_p)
            ckpt_str = str(out_p.resolve())

        member = LeagueMember(
            member_id=mid,
            role="champion",
            generation=int(generation),
            elo=prev_elo if elo is None else float(elo),
            checkpoint_path=ckpt_str,
        )
        self.members[mid] = member
        if state_dict is not None:
            self._state_dicts[mid] = {k: v.detach().cpu().clone() for k, v in state_dict.items()}
        self.current_champion_id = mid

        # Reset historical vs-current trackers for the new champion lineage
        for m in self.members.values():
            if m.role == "historical":
                m.wins_vs_cur = m.draws_vs_cur = m.losses_vs_cur = 0

        # Prune oldest historical champions if pool exceeds max_historical (keep Gen 0 anchor + strongest!)
        hist = self.historical_members()
        if len(hist) > self.max_historical:
            hist_sorted = sorted(hist, key=lambda x: (x.generation == 0, x.elo), reverse=True)
            for drop in hist_sorted[self.max_historical :]:
                self.members.pop(drop.member_id, None)
                self._state_dicts.pop(drop.member_id, None)

        return member

    def register_exploiter(
        self,
        generation: int,
        *,
        state_dict: Optional[dict[str, torch.Tensor]] = None,
        checkpoint_path: Optional[str | Path] = None,
        elo: float = 1500.0,
    ) -> LeagueMember:
        """Register or refresh the active High-Novelty Exploiter targeting Champion blind spots."""
        mid = f"exploiter_gen{generation:03d}"
        ckpt_str = str(Path(checkpoint_path).resolve()) if checkpoint_path is not None else None
        if ckpt_str is None and self.league_dir is not None and state_dict is not None:
            out_p = self.league_dir / f"{mid}.pt"
            torch.save({"member_id": mid, "generation": generation, "state_dict": state_dict}, out_p)
            ckpt_str = str(out_p.resolve())

        member = LeagueMember(
            member_id=mid,
            role="exploiter",
            generation=int(generation),
            elo=float(elo),
            checkpoint_path=ckpt_str,
        )
        self.members[mid] = member
        if state_dict is not None:
            self._state_dicts[mid] = {k: v.detach().cpu().clone() for k, v in state_dict.items()}
        self.exploiter_id = mid
        return member

    def historical_members(self) -> list[LeagueMember]:
        return [m for m in self.members.values() if m.role == "historical"]

    def get_member_state_dict(self, member_id: str) -> Optional[dict[str, torch.Tensor]]:
        if member_id in self._state_dicts:
            return self._state_dicts[member_id]
        m = self.members.get(member_id)
        if m is not None and m.checkpoint_path and Path(m.checkpoint_path).is_file():
            payload = torch.load(m.checkpoint_path, map_location="cpu", weights_only=False)
            return payload.get("state_dict", payload)
        return None

    def sample_pfsp_opponent(
        self,
        rng: Optional[np.random.Generator] = None,
    ) -> Optional[LeagueMember]:
        """PFSP loss-weighted sampling: `P(opp) ∝ (1 - cur_winrate_against_opp)^p`."""
        hist = self.historical_members()
        if not hist:
            return None
        gen = rng if rng is not None else np.random.default_rng()
        # Harder historical champions (lower current winrate) get higher sampling weight!
        weights = np.array(
            [math.pow(max(0.05, 1.0 - m.cur_winrate_against), self.pfsp_power) for m in hist],
            dtype=np.float64,
        )
        probs = weights / float(weights.sum())
        idx = int(gen.choice(len(hist), p=probs))
        return hist[idx]

    def allocate_matchups(
        self,
        total_games: int,
        rng: Optional[np.random.Generator] = None,
    ) -> list[LeagueMatchup]:
        """Schedule 70% Current vs Current / 20% PFSP Historical / 10% High-Novelty Exploiter."""
        n = max(1, int(total_games))
        cur_id = self.current_champion_id or "current"
        hist = self.historical_members()
        exp_id = self.exploiter_id or cur_id

        n_pfsp = int(round(n * self.pfsp_frac)) if hist else 0
        n_exp = int(round(n * self.exploiter_frac))
        if n >= 3 and n_exp == 0 and self.exploiter_frac > 0.0:
            n_exp = 1
        n_self = max(0, n - n_pfsp - n_exp)
        if n_self == 0 and n > 0:
            n_self = 1
            if n_pfsp > 0:
                n_pfsp -= 1
            elif n_exp > 0:
                n_exp -= 1

        plan: list[LeagueMatchup] = []
        if n_self > 0:
            plan.append(LeagueMatchup("self_play", cur_id, n_self, novelty_eta=0.0, opening_temp=1.0))

        if n_pfsp > 0 and hist:
            gen = rng if rng is not None else np.random.default_rng()
            counts: dict[str, int] = {}
            for _ in range(n_pfsp):
                opp = self.sample_pfsp_opponent(rng=gen)
                assert opp is not None
                counts[opp.member_id] = counts.get(opp.member_id, 0) + 1
            for opp_id, cnt in counts.items():
                plan.append(LeagueMatchup("pfsp_historical", opp_id, cnt, novelty_eta=0.0, opening_temp=1.0))

        if n_exp > 0:
            plan.append(
                LeagueMatchup(
                    "exploiter",
                    exp_id,
                    n_exp,
                    novelty_eta=self.exploiter_novelty_eta,
                    opening_temp=self.exploiter_open_temp,
                )
            )
        return plan

    def record_match_result(
        self,
        opponent_id: str,
        wins_cur: int,
        draws: int,
        losses_cur: int,
    ) -> None:
        """Record Current-vs-Opponent match outcome and update Elo ratings cleanly."""
        if self.current_champion_id is None or opponent_id not in self.members:
            return
        cur = self.members[self.current_champion_id]
        opp = self.members[opponent_id]
        if cur.member_id == opp.member_id:
            return

        opp.wins_vs_cur += int(wins_cur)
        opp.draws_vs_cur += int(draws)
        opp.losses_vs_cur += int(losses_cur)

        tot = int(wins_cur) + int(draws) + int(losses_cur)
        if tot <= 0:
            return
        score_cur = (float(wins_cur) + 0.5 * float(draws)) / float(tot)
        expected_cur = 1.0 / (1.0 + math.pow(10.0, (opp.elo - cur.elo) / 400.0))
        delta = self.elo_k_factor * (score_cur - expected_cur)
        cur.elo += delta
        opp.elo -= delta

    def evaluate_promotion_gate(
        self,
        wins: int,
        draws: int,
        losses: int,
        *,
        pair_scores: Optional[Sequence[float]] = None,
        elo0: float = 0.0,
        elo1: float = 20.0,
        alpha: float = 0.05,
        beta: float = 0.05,
        min_score_if_continue: float = 0.525,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run exact Wald SPRT + paired-opening bootstrap 95% Elo CI promotion decision."""
        sprt = compute_sprt_llr(wins, draws, losses, elo0=elo0, elo1=elo1, alpha=alpha, beta=beta)
        boot_ci = (sprt.elo_est, sprt.elo_est)
        if pair_scores is not None and len(pair_scores) > 1:
            arr = np.asarray(pair_scores, dtype=np.float64)
            n_p = arr.size
            eps = 0.5 / float(2 * n_p + 1)
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, n_p, size=(2000, n_p))
            means = arr[idx].mean(axis=1)
            elos = np.array([_score_to_elo(float(m), eps=eps) for m in means], dtype=np.float64)
            lo, hi = np.percentile(elos, [2.5, 97.5])
            boot_ci = (float(lo), float(hi))

        if sprt.decision == "accept":
            promoted = True
        elif sprt.decision == "reject":
            promoted = False
        else:
            # Fixed-length finite gate fallback: require BOTH score >= min_score AND non-negative LLR
            promoted = bool(sprt.score_rate >= float(min_score_if_continue) and sprt.llr > 0.0)

        return {
            "promoted": promoted,
            "sprt": sprt.to_dict(),
            "bootstrap_elo_ci95": [round(boot_ci[0], 2), round(boot_ci[1], 2)],
        }

    def summary_dict(self) -> dict[str, Any]:
        return {
            "current_champion_id": self.current_champion_id,
            "exploiter_id": self.exploiter_id,
            "num_members": len(self.members),
            "members": [m.to_dict() for m in sorted(self.members.values(), key=lambda x: x.generation)],
        }
