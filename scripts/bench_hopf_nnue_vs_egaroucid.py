#!/usr/bin/env python3
"""Strict Equal-Wall-Clock Paired XOT Gauntlet: `Hopf-NNUE` & `HopfV6+Hopf-NNUE Hybrid` vs `Egaroucid 7.8.2 SIMD` & `HopfV6MetaNet-Champ`.

Division 4 — Evaluation, Parity & Adversarial Red-Team Lead.

Brutally honest, zero-cheating tournament harness featuring:
1. **Strict Equal-Wall-Clock Closed-Loop Calibration (`clock_ratio <= 1.00`)**:
   - Fixed-level Egaroucid matchups (`eg_l10`, `eg_l12`, `eg_l15`, `eg_l18`, `hybrid_eg_l15`, ...):
     launches official `Egaroucid 7.8.2 SIMD` with `-l <level> -t <threads> -nobook -quiet`,
     measures Egaroucid's live `opp_ms` on every move (seeded by a 4-position pre-match probe on
     disjoint boards), and paces `Hopf-NNUE` / `HopfV6HybridPlayer` via a closed-loop debt-aware
     controller targeting `clock_ratio <= clock_target` (default `0.93`, strictly `<= 1.00`).
   - Timed wall-clock Egaroucid matchups (`eg_200ms`, `eg_500ms`, `hybrid_eg_200ms`, `eg_1s`, ...):
     runs official `Egaroucid 7.8.2 SIMD` in calibrated `-time` + `settime X <rem_sec>` mode
     (`EgaroucidPlayer(time_per_move_sec=...)`) AND enforces the same live closed-loop controller
     so `bot_ms_per_move <= opp_ms_per_move` (`clock_ratio <= 1.00`) holds empirically!
   - `hopfv6_mcts` matchup:
     pits `Hopf-NNUE` directly against local `HopfV6MetaNet-Champ` (`ema_best_ep7.pt`, STRICT
     `deliberation_steps=2` guard — NEVER `1`!, Pure PUCT `f_bv_beta=0.0`, `voi_stop_thresh=0.0`)
     at equal wall-clock `ms/move` on the exact same machine to quantify exact Option C NPS speedup
     and Elo gain!
2. **Gold-Standard Paired Statistics**:
   - Deterministic balanced 8-ply XOT openings shared identically across all matchups in a run.
   - `10,000`-resample non-parametric paired bootstrap 95% Elo CI over paired `(opening_id)` scores
     `{1.0, 0.75, 0.5, 0.25, 0.0}` (`WW, WD, DD_WL, LD, LL`) — identical to our World-#1
     certification gauntlet — plus analytical 95% CI, pentanomial z-test, and exact McNemar p-value.
   - Atomic JSON persistence after EVERY completed matchup so long runs never lose data.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _gxx = shutil.which("g++")
    if _gxx:
        try:
            os.add_dll_directory(str(Path(_gxx).parent))
        except OSError:
            pass

import othello_hopf.core  # noqa: E402,F401
from othello_hopf.game import bitboard as bb  # noqa: E402
from othello_hopf.game.xot import XOTOpening, generate_balanced_xot_openings  # noqa: E402
from othello_hopf.models.hopf_v6 import HopfV6Config  # noqa: E402
from othello_hopf.models.hopf_v6_meta import HopfV6MetaConfig, HopfV6MetaNet  # noqa: E402
from othello_hopf.search.edax_bridge import (  # noqa: E402
    EgaroucidPlayer,
    OthelloPlayer,
    compute_elo_and_ci95,
    find_egaroucid_binary,
)
from othello_hopf.search.fast_hybrid_search import has_cpp_tree  # noqa: E402
from othello_hopf.search.hopf_nnue_engine import (  # noqa: E402
    HopfNNUEPlayer,
    HopfV6HybridPlayer,
)
from othello_hopf.search.svoi_meta_search import SVoIMetaConfig, SVoIMetaOthelloPlayer  # noqa: E402

try:
    from othello_hopf.kernels.triton_flash_ctc import TRITON_AVAILABLE as _TRITON_FLASH_OK
except Exception:
    _TRITON_FLASH_OK = False


DEFAULT_HNNUE = _ROOT / "runs" / "hopf_nnue_v1" / "hopf_nnue_v1_mpc.hnnue"
DEFAULT_CKPT = (
    _ROOT / "runs" / "metazero_world1_v3_run018" / "phase2b_super_foundation" / "ema_best_ep7.pt"
)
DEFAULT_OUTPUT = _ROOT / "runs" / "hopf_nnue_v1" / "hopf_nnue_vs_egaroucid_report.json"
DEFAULT_MATCHUPS = (
    "eg_l10,eg_l12,eg_l15,eg_l18,eg_200ms,eg_500ms,hopfv6_mcts,hybrid_eg_l15,hybrid_eg_200ms"
)


# ---------------------------------------------------------------------------
# 1. Gold-Standard Paired Bootstrap (10,000 Resamples) & Pentanomial Stats
# ---------------------------------------------------------------------------


def compute_paired_bootstrap_elo_ci95(
    pair_scores: Sequence[float],
    *,
    n_boot: int = 10_000,
    seed: int = 2026,
) -> tuple[float, float]:
    """Vectorized 10,000-resample non-parametric paired bootstrap 95% Elo CI (identical to cert gauntlet)."""
    n_pairs = len(pair_scores)
    if n_pairs <= 1:
        return 0.0, 0.0
    arr = np.asarray(pair_scores, dtype=np.float64)
    eps = 0.5 / float(2 * n_pairs + 1)
    rng = np.random.default_rng(int(seed))

    n_b = max(100, int(n_boot))
    chunk = 2000
    means_all = np.empty(n_b, dtype=np.float64)
    pos = 0
    while pos < n_b:
        cur = min(chunk, n_b - pos)
        idx = rng.integers(0, n_pairs, size=(cur, n_pairs))
        means_all[pos : pos + cur] = arr[idx].mean(axis=1)
        pos += cur

    p_clamped = np.clip(means_all, eps, 1.0 - eps)
    elos = -400.0 * np.log10(1.0 / p_clamped - 1.0)
    lo, hi = np.percentile(elos, [2.5, 97.5])
    return float(lo), float(hi)


def _exact_two_sided_binomial_p(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    m = min(int(k), int(n) - int(k))
    if 2 * m == n:
        return 1.0
    if n > 4000:
        z = max(0.0, abs(float(k) - 0.5 * float(n)) - 0.5) / math.sqrt(0.25 * float(n))
        return float(min(1.0, math.erfc(z / math.sqrt(2.0))))
    log_half_n = -float(n) * math.log(2.0)
    lg_n1 = math.lgamma(float(n) + 1.0)
    tail = 0.0
    for j in range(m + 1):
        tail += math.exp(
            lg_n1 - math.lgamma(float(j) + 1.0) - math.lgamma(float(n - j) + 1.0) + log_half_n
        )
    return float(min(1.0, 2.0 * tail))


def compute_pentanomial_pvalues(pair_outcomes: dict[str, int]) -> dict[str, float]:
    """Compute exact two-sided pentanomial z-test and exact paired McNemar binomial p-value."""
    ww = int(pair_outcomes.get("WW", 0))
    wd = int(pair_outcomes.get("WD", 0))
    dd_wl = int(pair_outcomes.get("DD_WL", 0))
    ld = int(pair_outcomes.get("LD", 0))
    ll = int(pair_outcomes.get("LL", 0))
    n_pairs = ww + wd + dd_wl + ld + ll
    if n_pairs <= 0:
        return {"pentanomial_z": 0.0, "p_value_pentanomial": 1.0, "p_value_mcnemar": 1.0}

    scores = np.asarray(
        [1.0] * ww + [0.75] * wd + [0.5] * dd_wl + [0.25] * ld + [0.0] * ll,
        dtype=np.float64,
    )
    mu = float(scores.mean())
    var_sample = float(np.var(scores, ddof=1)) if n_pairs > 1 else 0.0
    var_floor = 0.25 / float(n_pairs + 2)
    se = math.sqrt(max(var_sample, var_floor) / float(n_pairs))
    z_pent = (mu - 0.5) / max(1e-12, se)
    p_pent = float(min(1.0, math.erfc(abs(z_pent) / math.sqrt(2.0))))

    b = ww + wd
    c = ll + ld
    p_mc = _exact_two_sided_binomial_p(min(b, c), b + c)
    return {
        "pentanomial_z": round(float(z_pent), 4),
        "p_value_pentanomial": float(p_pent),
        "p_value_mcnemar": float(p_mc),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _close_quietly(obj: Any) -> None:
    fn = getattr(obj, "close", None)
    if callable(fn):
        try:
            fn()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 2. Strict Closed-Loop Equal-Wall-Clock Controller (`clock_ratio <= 1.00`)
# ---------------------------------------------------------------------------


class SafeEgaroucidPlayer(EgaroucidPlayer):
    """Deadlock-free `EgaroucidPlayer` subclass suppressing Egaroucid's `> ` stderr prompt.

    `Egaroucid_for_Console_7_8_2_SIMD.exe` emits `> ` to `stderr` for every command even under
    `-quiet`. With `stderr=subprocess.PIPE`, Windows' 4 KB anonymous pipe buffer fills after
    ~950-1000 moves (~32 games) and deadlocks both processes permanently. Routing `stderr` to
    `subprocess.DEVNULL` eliminates the pipe deadlock completely across arbitrary match lengths.
    """

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        cwd = self.egaroucid_bin.parent
        self._proc = subprocess.Popen(
            self._build_cmd(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=str(cwd),
            text=True,
            bufsize=1,
        )
        return self._proc


class EqualClockController:
    """Closed-loop per-move wall-clock controller targeting `clock_ratio` cleanly in `[0.88, 0.99] <= 1.00`.

    Tracks live cumulative `(bot_total_ms, bot_moves)` and `(opp_total_ms, opp_moves)` plus an
    exponential moving average `opp_ema_ms` of non-forced opponent thinking times and `eff_ratio_ema`
    (measured `dt_ms / requested_ms`). Reinvests saved endgame headroom cleanly while guaranteeing
    empirical `clock_ratio = bot_ms_per_move / opp_ms_per_move <= 1.00`.
    """

    def __init__(
        self,
        *,
        initial_opp_ms: float,
        clock_target: float = 0.95,
        fixed_bot_ms: Optional[int] = None,
        min_move_ms: int = 1,
        max_move_ms: int = 10_000,
        ema_alpha: float = 0.15,
    ) -> None:
        self.initial_opp_ms = max(1.0, float(initial_opp_ms))
        self.clock_target = float(max(0.25, min(0.98, clock_target)))
        self.fixed_bot_ms = int(fixed_bot_ms) if fixed_bot_ms is not None else None
        self.min_move_ms = max(1, int(min_move_ms))
        self.max_move_ms = max(self.min_move_ms, int(max_move_ms))
        self.ema_alpha = float(ema_alpha)

        self.opp_ema_ms: float = self.initial_opp_ms
        self.overshoot_ema: float = 0.95
        self.bot_total_ms: float = 0.0
        self.bot_moves: int = 0
        self.opp_total_ms: float = 0.0
        self.opp_moves: int = 0

    @property
    def bot_avg_ms(self) -> float:
        return self.bot_total_ms / float(self.bot_moves) if self.bot_moves > 0 else 0.0

    @property
    def opp_avg_ms(self) -> float:
        return self.opp_total_ms / float(self.opp_moves) if self.opp_moves > 0 else self.initial_opp_ms

    @property
    def clock_ratio(self) -> float:
        o = self.opp_avg_ms
        return (self.bot_avg_ms / o) if (self.opp_moves > 0 and o > 1e-9) else 0.0

    def record_opp_move(self, dt_ms: float, *, forced: bool) -> None:
        self.opp_total_ms += float(dt_ms)
        self.opp_moves += 1
        if not forced:
            a = self.ema_alpha
            self.opp_ema_ms = (1.0 - a) * self.opp_ema_ms + a * max(0.5, float(dt_ms))

    def record_bot_move(self, dt_ms: float, requested_ms: Optional[float] = None) -> None:
        self.bot_total_ms += float(dt_ms)
        self.bot_moves += 1
        if requested_ms is not None and requested_ms >= 3.0 and dt_ms > 0.5:
            ratio = max(0.70, min(2.0, float(dt_ms) / float(requested_ms)))
            self.overshoot_ema = 0.85 * self.overshoot_ema + 0.15 * ratio

    def next_bot_budget_float_ms(self) -> float:
        if self.fixed_bot_ms is not None:
            return float(max(1, self.fixed_bot_ms))

        if self.opp_moves >= 4:
            ref_opp = 0.75 * self.opp_avg_ms + 0.25 * self.opp_ema_ms
        elif self.opp_moves > 0:
            w = float(self.opp_moves) / 4.0
            ref_opp = w * self.opp_avg_ms + (1.0 - w) * self.initial_opp_ms
        else:
            ref_opp = self.initial_opp_ms

        target_per_move = self.clock_target * ref_opp

        # Closed-loop cumulative pacing: trim immediately if running hot; gently reinvest saved endgame bank
        if self.bot_moves >= 2 and self.opp_moves >= 2:
            allowed_cum = self.clock_target * self.opp_avg_ms * float(self.bot_moves + 1)
            remaining_headroom = allowed_cum - self.bot_total_ms
            if remaining_headroom < target_per_move:
                budget = max(0.05, remaining_headroom)
            else:
                surplus = remaining_headroom - target_per_move
                budget = target_per_move + min(0.35 * target_per_move, 0.25 * surplus)
        else:
            budget = target_per_move

        compensated = budget / max(0.75, self.overshoot_ema)
        cap_hi = min(float(self.max_move_ms), max(0.05, 1.45 * target_per_move))
        return float(max(0.05, min(cap_hi, compensated)))

    def next_bot_budget_ms(self) -> int:
        return int(max(self.min_move_ms, int(math.floor(self.next_bot_budget_float_ms()))))


def _probe_opponent_ms(
    opp: OthelloPlayer,
    *,
    num_probes: int = 4,
    seed: int = 999_001,
) -> float:
    """Measure opponent's average non-forced thinking time on disjoint midgame probe boards."""
    probe_ops = generate_balanced_xot_openings(
        num_openings=max(2, num_probes),
        ply=8,
        seed=seed,
        eval_depth=0,
    )
    # Warm up 1 move (amortizes one-time binary startup / CUDA Graph warmup)
    _ = opp.select_move(bb.INITIAL_P, bb.INITIAL_O)

    rng = np.random.default_rng(seed)
    times_ms: list[float] = []
    for idx, op in enumerate(probe_ops[:num_probes]):
        P, O = op.P, op.O
        # Advance 8..22 random plies to sample authentic midgame branching factor
        extra_plies = 8 + (idx * 4) % 16
        for _ in range(extra_plies):
            ml = bb.legal_moves_list(P, O)
            if not ml:
                if bb.legal_moves(O, P) == 0:
                    break
                P, O = O, P
                continue
            P, O = bb.apply_move(P, O, int(ml[int(rng.integers(0, len(ml)))]))
        if len(bb.legal_moves_list(P, O)) < 2:
            P, O = op.P, op.O
        t0 = time.perf_counter()
        _ = opp.select_move(P, O)
        times_ms.append(1000.0 * (time.perf_counter() - t0))

    if hasattr(opp, "new_episode"):
        opp.new_episode()  # type: ignore[attr-defined]
    return float(np.median(times_ms)) if times_ms else 50.0


# ---------------------------------------------------------------------------
# 3. `HopfV6MetaNet-Champ` Loader (STRICT RUN-017 `deliberation_steps=2` Guard!)
# ---------------------------------------------------------------------------


class _StrictT2Wrapper(nn.Module):
    """Wraps `HopfV6MetaNet` so EVERY forward pass strictly executes `deliberation_steps=2`.

    Explicitly omits `forward_adaptive` so `SVoIMetaOthelloPlayer` NEVER drops to `T=1` or `L/2`
    early exit on either root probes or C++20 PUCT CUDAGraph leaf batches.
    """

    def __init__(self, model: HopfV6MetaNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, x_spatial: torch.Tensor, x_global: torch.Tensor) -> Any:
        return self.model(x_spatial, x_global, deliberation_steps=2)


def load_hopf_v6_champ(
    ckpt_path: Path,
    device: torch.device,
) -> HopfV6MetaNet:
    """Load `HopfV6MetaNet-Champ` (`ema_best_ep7.pt`) with strict `deliberation_steps=2` guard."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"HopfV6MetaNet checkpoint not found: {ckpt_path}")

    if hasattr(torch._C, "_jit_override_can_fuse_on_gpu"):
        torch._C._jit_override_can_fuse_on_gpu(False)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg = dict(ck["config"])
    base_raw = dict(raw_cfg.get("base", raw_cfg))
    base_raw["use_flash_ctc"] = bool(_TRITON_FLASH_OK and device.type == "cuda")

    valid_b = {f.name for f in dataclasses.fields(HopfV6Config)}
    b_cfg = HopfV6Config(**{k: v for k, v in base_raw.items() if k in valid_b})

    valid_m = {f.name for f in dataclasses.fields(HopfV6MetaConfig) if f.name != "base"}
    m_cfg = HopfV6MetaConfig(base=b_cfg, **{k: v for k, v in raw_cfg.items() if k in valid_m})

    # CRITICAL RUN-017 GUARD: NEVER run at deliberation_steps=1!
    if int(m_cfg.train_deliberation_steps) != 2:
        raise RuntimeError(
            f"RUN-017 GUARD FAILED: expected train_deliberation_steps == 2, "
            f"got {m_cfg.train_deliberation_steps} in {ckpt_path}"
        )

    model = HopfV6MetaNet(m_cfg)
    sd = ck.get("state_dict", ck.get("ema_state", ck))
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()

    # Warmup & verify deliberation_steps_used == 2 on actual forward pass
    with torch.inference_mode():
        xs = torch.zeros((4, 15, 8, 8), device=device, dtype=torch.float32)
        xg = torch.zeros((4, 6), device=device, dtype=torch.float32)
        use_amp = device.type == "cuda"
        amp_dt = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
            out = model(xs, xg, deliberation_steps=2)
        if use_amp:
            torch.cuda.synchronize()
        steps_used = out.deliberation_steps_used.detach().cpu().tolist()
        if not all(int(s) == 2 for s in steps_used):
            raise RuntimeError(
                f"RUN-017 GUARD FAILED: expected deliberation_steps_used == [2, ...], got {steps_used}"
            )

    return model


def build_hopf_v6_pure_puct_player(
    v6_model: HopfV6MetaNet,
    *,
    device: torch.device,
    move_ms: float,
    exact_empties: int,
    wdl_empties: int,
    exact_threads: int,
    batch_leaves: int = 32,
    seed: int = 2026,
) -> SVoIMetaOthelloPlayer:
    """Build `HopfV6MetaNet-Champ` Pure PUCT (`T=2`, `f_bv_beta=0.0`, `voi_stop_thresh=0.0`)."""
    strict_t2 = _StrictT2Wrapper(v6_model).to(device).eval()
    cfg = SVoIMetaConfig(
        num_simulations=16384,  # high cap so exact wall-clock `base_time_ms` controls moves
        min_simulations=32,
        batch_leaves=int(batch_leaves),
        c_puct=1.5,
        fpu_reduction=0.25,
        score_weight=0.12,
        svoi_enabled=False,
        f_bv_beta=0.0,
        voi_weight=0.0,
        voi_stop_thresh=0.0,
        use_transposition_cache=True,
        use_adaptive_exit=False,
        exact_root_empties=int(exact_empties),
        wdl_root_empties=int(wdl_empties),
        exact_leaf_empties=10,
        exact_threads=int(exact_threads),
        wdl_time_cap_ms=min(400.0, max(50.0, 0.45 * float(move_ms))),
        base_time_ms=float(move_ms),
        min_time_mult=1.0,
        max_time_mult=1.0,
        use_cpp_tree=has_cpp_tree(),
        use_amp=(device.type == "cuda"),
        use_cuda_graph=(device.type == "cuda"),
        use_triton_opt=False,
    )
    return SVoIMetaOthelloPlayer(
        strict_t2,
        config=cfg,
        name=f"HopfV6MetaNet-Champ-T2-PUCT-{int(round(move_ms))}ms",
        device=device,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# 4. Matchup Parsing & Core Paired XOT Game Execution Loop
# ---------------------------------------------------------------------------

_EG_LEVEL_RE = re.compile(r"^(hybrid_)?eg_l(\d+)$", re.IGNORECASE)
_EG_TIME_MS_RE = re.compile(r"^(hybrid_)?eg_(\d+(?:\.\d+)?)ms$", re.IGNORECASE)
_EG_TIME_S_RE = re.compile(r"^(hybrid_)?eg_(\d+(?:\.\d+)?)s$", re.IGNORECASE)


def parse_matchup_spec(spec: str) -> dict[str, Any]:
    """Parse a matchup string (optional `@<pairs>` suffix) into structured metadata."""
    raw = spec.strip().lower()
    pairs_override: Optional[int] = None
    if "@" in raw:
        base_s, _, p_tok = raw.partition("@")
        s = base_s.strip()
        pairs_override = int(p_tok.strip())
        if pairs_override < 1:
            raise ValueError(f"Invalid @pairs override in {spec!r}")
    else:
        s = raw

    if s == "hopfv6_mcts":
        return {"spec": s, "bot_kind": "nnue", "opp_kind": "hopfv6_mcts", "param": None, "pairs": pairs_override}
    if s == "hybrid_hopfv6_mcts":
        return {"spec": s, "bot_kind": "hybrid", "opp_kind": "hopfv6_mcts", "param": None, "pairs": pairs_override}
    if s == "nnue_nompc":
        return {"spec": s, "bot_kind": "nnue", "opp_kind": "nnue_nompc", "param": None, "pairs": pairs_override}

    m = _EG_LEVEL_RE.match(s)
    if m:
        return {
            "spec": s,
            "bot_kind": "hybrid" if m.group(1) else "nnue",
            "opp_kind": "egaroucid_level",
            "param": int(m.group(2)),
            "pairs": pairs_override,
        }

    m = _EG_TIME_MS_RE.match(s)
    if m:
        return {
            "spec": s,
            "bot_kind": "hybrid" if m.group(1) else "nnue",
            "opp_kind": "egaroucid_time",
            "param": float(m.group(2)) / 1000.0,
            "pairs": pairs_override,
        }

    m = _EG_TIME_S_RE.match(s)
    if m:
        return {
            "spec": s,
            "bot_kind": "hybrid" if m.group(1) else "nnue",
            "opp_kind": "egaroucid_time",
            "param": float(m.group(2)),
            "pairs": pairs_override,
        }

    raise ValueError(
        f"Unsupported matchup spec: {spec!r}. Expected forms: "
        "eg_l<N>, eg_<T>ms, eg_<T>s, hopfv6_mcts, hybrid_eg_l<N>, hybrid_eg_<T>ms, hybrid_hopfv6_mcts, nnue_nompc "
        "(optional @<pairs> suffix)."
    )


def _adaptive_exact_horizons(budget_f_ms: float, max_exact: int, max_wdl: int) -> tuple[int, int]:
    """Scale exact/WDL horizons safely to `budget_f_ms` so exact_solve_root NEVER times out to depth-1."""
    if budget_f_ms <= 20.0:
        cap_ex, cap_wdl = 14, 18
    elif budget_f_ms <= 100.0:
        cap_ex, cap_wdl = 16, 20
    elif budget_f_ms <= 350.0:
        cap_ex, cap_wdl = 18, 22
    else:
        cap_ex, cap_wdl = 20, 26
    eff_ex = min(int(max_exact), cap_ex)
    eff_wdl = max(eff_ex, min(int(max_wdl), cap_wdl))
    return eff_ex, eff_wdl


def _select_bot_move_budgeted(
    bot: HopfNNUEPlayer | HopfV6HybridPlayer,
    P: int,
    O: int,
    budget_f_ms: float,
    *,
    max_threads: int,
    adaptive_exact: bool = True,
) -> int:
    """Invoke `bot.select_move` with strict per-move budget & timeout-safe adaptive exact horizons."""
    orig_ex = bot.exact_empties
    orig_wdl = bot.wdl_empties
    orig_threads = bot.num_threads

    # Sub-millisecond regime (e.g., Egaroucid L1..L4 averaging < 1.0 ms/move):
    # `search_time` has a 1ms integer minimum, so drop to fast fixed-depth search to strictly obey clock_ratio <= 1.00!
    if budget_f_ms < 1.0 and isinstance(bot, HopfNNUEPlayer):
        orig_fd = bot.fixed_depth
        if budget_f_ms < 0.15:
            bot.fixed_depth = 1
        elif budget_f_ms < 0.30:
            bot.fixed_depth = 2
        elif budget_f_ms < 0.55:
            bot.fixed_depth = 3
        else:
            bot.fixed_depth = 4
        bot.exact_empties = min(orig_ex, 10)
        bot.wdl_empties = min(orig_wdl, 12)
        bot.num_threads = 1
        try:
            return int(bot.select_move(P, O, time_limit_ms=0))
        finally:
            bot.fixed_depth = orig_fd
            bot.exact_empties = orig_ex
            bot.wdl_empties = orig_wdl
            bot.num_threads = orig_threads

    budget_ms = max(1, int(math.floor(budget_f_ms)))
    if adaptive_exact:
        bot.exact_empties, bot.wdl_empties = _adaptive_exact_horizons(budget_f_ms, orig_ex, orig_wdl)

    # On ultra-fast budgets (<=5ms), using <= max_threads avoids Win32 thread-spawn overhead blowing clock_ratio
    if budget_ms <= 2:
        bot.num_threads = 1
    elif budget_ms <= 5:
        bot.num_threads = min(orig_threads, 2)
    else:
        bot.num_threads = max_threads
    try:
        return int(bot.select_move(P, O, time_limit_ms=budget_ms))
    finally:
        bot.exact_empties = orig_ex
        bot.wdl_empties = orig_wdl
        bot.num_threads = orig_threads


def _play_single_clocked_game(
    bot: HopfNNUEPlayer | HopfV6HybridPlayer,
    opp: OthelloPlayer,
    clock: EqualClockController,
    start_P: int,
    start_O: int,
    *,
    bot_is_first: bool,
    max_threads: int,
    adaptive_exact: bool = True,
) -> int:
    """Play one complete Othello game from `(start_P, start_O)` under strict closed-loop clock control."""
    bot.clear_tt()
    if hasattr(opp, "clear_tt"):
        opp.clear_tt()  # type: ignore[attr-defined]
    if hasattr(opp, "new_episode"):
        opp.new_episode()  # type: ignore[attr-defined]
    elif hasattr(opp, "reset_time_bank"):
        opp.reset_time_bank()  # type: ignore[attr-defined]

    P, O = int(start_P), int(start_O)
    first_to_move = True

    while True:
        lm = bb.legal_moves(P, O)
        if lm == 0:
            if bb.legal_moves(O, P) == 0:
                sc_stm = bb.terminal_score(P, O)
                sc_first = sc_stm if first_to_move else -sc_stm
                return int(sc_first if bot_is_first else -sc_first)
            P, O = O, P
            first_to_move = not first_to_move
            continue

        forced = (lm & (lm - 1)) == 0
        is_bot_turn = first_to_move == bot_is_first

        if is_bot_turn:
            budget_f = 0.1 if forced else clock.next_bot_budget_float_ms()
            t0 = time.perf_counter()
            sq = _select_bot_move_budgeted(
                bot, P, O, budget_f, max_threads=max_threads, adaptive_exact=adaptive_exact
            )
            dt_ms = 1000.0 * (time.perf_counter() - t0)
            clock.record_bot_move(dt_ms, requested_ms=None if forced else budget_f)
            actor_name = bot.name
        else:
            t0 = time.perf_counter()
            sq = int(opp.select_move(P, O))
            dt_ms = 1000.0 * (time.perf_counter() - t0)
            clock.record_opp_move(dt_ms, forced=forced)
            actor_name = opp.name

        if sq < 0 or sq >= 64 or not ((lm >> sq) & 1):
            raise ValueError(
                f"Player {actor_name!r} returned illegal move {sq} ({bb.sq_to_str(sq)}) "
                f"on board P={P:#x}, O={O:#x}"
            )

        P, O = bb.apply_move(P, O, sq)
        first_to_move = not first_to_move


def run_single_matchup(
    parsed: dict[str, Any],
    *,
    args: argparse.Namespace,
    openings: Sequence[XOTOpening],
    egaroucid_bin: Optional[Path],
    v6_model: Optional[HopfV6MetaNet],
    device: torch.device,
) -> dict[str, Any]:
    """Execute one full paired XOT matchup and return its complete telemetry dictionary."""
    spec = parsed["spec"]
    bot_kind = parsed["bot_kind"]
    opp_kind = parsed["opp_kind"]
    param = parsed["param"]
    t_match_start = time.perf_counter()

    # 1. Build Opponent
    opp: OthelloPlayer
    owns_opp = True
    opp_control_mode = "fixed_level"

    if opp_kind == "egaroucid_level":
        if egaroucid_bin is None:
            raise FileNotFoundError(
                "Egaroucid 7.8.2 SIMD binary not found; pass --egaroucid-bin or place under third_party/egaroucid/."
            )
        lvl = int(param)
        opp = SafeEgaroucidPlayer(
            level=lvl,
            egaroucid_bin=egaroucid_bin,
            threads=int(args.threads),
            use_book=False,
            name=f"Egaroucid-7.8.2-L{lvl}-t{args.threads}",
        )
        opp_control_mode = f"fixed_level_L{lvl}"
    elif opp_kind == "egaroucid_time":
        if egaroucid_bin is None:
            raise FileNotFoundError(
                "Egaroucid 7.8.2 SIMD binary not found; pass --egaroucid-bin or place under third_party/egaroucid/."
            )
        sec = float(param)
        opp = SafeEgaroucidPlayer(
            level=60,
            egaroucid_bin=egaroucid_bin,
            threads=int(args.threads),
            use_book=False,
            time_per_move_sec=sec,
            name=f"Egaroucid-7.8.2-{int(round(sec * 1000))}ms-t{args.threads}",
        )
        opp_control_mode = f"wall_clock_{int(round(sec * 1000))}ms"
    elif opp_kind == "hopfv6_mcts":
        if v6_model is None:
            raise RuntimeError("HopfV6MetaNet model must be loaded for hopfv6_mcts matchup.")
        v6_ex, v6_wdl = (
            _adaptive_exact_horizons(float(args.hopfv6_ms), int(args.exact_empties), int(args.wdl_empties))
            if not args.no_adaptive_exact
            else (int(args.exact_empties), int(args.wdl_empties))
        )
        opp = build_hopf_v6_pure_puct_player(
            v6_model,
            device=device,
            move_ms=float(args.hopfv6_ms),
            exact_empties=v6_ex,
            wdl_empties=v6_wdl,
            exact_threads=int(args.threads),
            batch_leaves=int(args.hopfv6_batch_leaves),
            seed=int(args.seed) + 77,
        )
        opp_control_mode = f"hopfv6_t2_pure_puct_{int(round(args.hopfv6_ms))}ms"
    elif opp_kind == "nnue_nompc":
        nompc_ms = int(args.fixed_bot_ms or args.nompc_ms)
        opp_ex, opp_wdl = (
            _adaptive_exact_horizons(float(nompc_ms), int(args.exact_empties), int(args.wdl_empties))
            if not args.no_adaptive_exact
            else (int(args.exact_empties), int(args.wdl_empties))
        )
        opp = HopfNNUEPlayer(
            args.hnnue,
            time_limit_ms=nompc_ms,
            num_threads=int(args.threads),
            tt_mb=int(args.tt_mb),
            use_mpc=False,
            mpc_z=float(args.mpc_z),
            exact_empties=opp_ex,
            wdl_empties=opp_wdl,
            name=f"HopfNNUE-NoMPC-{nompc_ms}ms-{args.threads}T",
        )
        opp_control_mode = f"mpc_ablation_{nompc_ms}ms"
    else:
        raise ValueError(f"Unknown opp_kind: {opp_kind}")

    # 2. Build Bot (`HopfNNUEPlayer` or `HopfV6HybridPlayer`)
    use_mpc = not bool(args.no_mpc)
    bot: HopfNNUEPlayer | HopfV6HybridPlayer
    if bot_kind == "hybrid":
        if v6_model is None:
            raise RuntimeError("HopfV6MetaNet model must be loaded for hybrid_* matchup.")
        bot = HopfV6HybridPlayer(
            args.hnnue,
            v6_model=v6_model,
            device=device,
            time_limit_ms=int(args.fixed_bot_ms or 100),
            num_threads=int(args.threads),
            tt_mb=int(args.tt_mb),
            use_mpc=use_mpc,
            mpc_z=float(args.mpc_z),
            exact_empties=int(args.exact_empties),
            wdl_empties=int(args.wdl_empties),
            tactical_band_discs=float(args.hybrid_band),
            v6_weight=float(args.hybrid_v6_weight),
            deliberation_steps=2,  # ALWAYS T=2, NEVER 1!
            v6_reserve_ms=14,
            use_bf16=(device.type == "cuda"),
            name=f"HopfV6Hybrid-T2-{'MPC' if use_mpc else 'NoMPC'}-{args.threads}T",
        )
    else:
        bot = HopfNNUEPlayer(
            args.hnnue,
            time_limit_ms=int(args.fixed_bot_ms or 100),
            num_threads=int(args.threads),
            tt_mb=int(args.tt_mb),
            use_mpc=use_mpc,
            mpc_z=float(args.mpc_z),
            exact_empties=int(args.exact_empties),
            wdl_empties=int(args.wdl_empties),
            name=f"HopfNNUE-{'MPC' if use_mpc else 'NoMPC'}-{args.threads}T",
        )

    try:
        # 3. Calibrate initial opponent ms/move on disjoint probe boards
        if args.fixed_bot_ms is not None:
            init_opp_ms = float(args.fixed_bot_ms)
        elif opp_kind == "egaroucid_time":
            # Probe real Egaroucid timing so calibrated settime offset is measured honestly
            probed = _probe_opponent_ms(opp, num_probes=4, seed=int(args.seed) + 90_001)
            init_opp_ms = min(probed, float(param) * 1000.0)
        elif opp_kind == "hopfv6_mcts":
            probed = _probe_opponent_ms(opp, num_probes=3, seed=int(args.seed) + 90_002)
            init_opp_ms = min(probed, float(args.hopfv6_ms))
        elif opp_kind == "nnue_nompc":
            init_opp_ms = float(args.fixed_bot_ms or args.nompc_ms)
        else:
            init_opp_ms = _probe_opponent_ms(opp, num_probes=4, seed=int(args.seed) + 90_003)

        clock = EqualClockController(
            initial_opp_ms=init_opp_ms,
            clock_target=float(args.clock_target),
            fixed_bot_ms=args.fixed_bot_ms,
        )

        # Warm up bot cleanly on 1 throwaway move before resetting stats
        _ = bot.select_move(bb.INITIAL_P, bb.INITIAL_O, time_limit_ms=5)
        bot.reset_stats()
        bot.clear_tt()

        print(
            f"\n[{spec}] {bot.name} vs {opp.name} | {len(openings)} paired openings ({2 * len(openings)}g) | "
            f"probe_opp={init_opp_ms:.1f}ms/mv | clock_target={args.clock_target:.2f}x | "
            f"MPC={'ON' if use_mpc else 'OFF'}(z={args.mpc_z}) | Ex{args.exact_empties}/WDL{args.wdl_empties}",
            flush=True,
        )

        wins = draws = losses = 0
        disc_diffs: list[int] = []
        pair_scores: list[float] = []
        pair_outcomes: dict[str, int] = {"WW": 0, "WD": 0, "DD_WL": 0, "LD": 0, "LL": 0}
        use_adapt_ex = not bool(args.no_adaptive_exact)

        for idx, op in enumerate(openings):
            d1 = _play_single_clocked_game(
                bot,
                opp,
                clock,
                op.P,
                op.O,
                bot_is_first=True,
                max_threads=int(args.threads),
                adaptive_exact=use_adapt_ex,
            )
            d2 = _play_single_clocked_game(
                bot,
                opp,
                clock,
                op.P,
                op.O,
                bot_is_first=False,
                max_threads=int(args.threads),
                adaptive_exact=use_adapt_ex,
            )

            for d in (d1, d2):
                disc_diffs.append(d)
                if d > 0:
                    wins += 1
                elif d < 0:
                    losses += 1
                else:
                    draws += 1

            pts = (1.0 if d1 > 0 else (0.0 if d1 < 0 else 0.5)) + (
                1.0 if d2 > 0 else (0.0 if d2 < 0 else 0.5)
            )
            pair_scores.append(0.5 * pts)
            if pts == 2.0:
                pair_outcomes["WW"] += 1
            elif pts == 1.5:
                pair_outcomes["WD"] += 1
            elif pts == 1.0:
                pair_outcomes["DD_WL"] += 1
            elif pts == 0.5:
                pair_outcomes["LD"] += 1
            else:
                pair_outcomes["LL"] += 1

            if (idx + 1) % max(1, int(args.log_every)) == 0 or (idx + 1) == len(openings):
                g_done = 2 * (idx + 1)
                sc_pct = 100.0 * (wins + 0.5 * draws) / float(g_done)
                print(
                    f"  [{spec} pair {idx + 1:2d}/{len(openings)}] {wins}-{draws}-{losses} "
                    f"({sc_pct:5.1f}%) | clock: bot={clock.bot_avg_ms:6.1f}ms vs opp={clock.opp_avg_ms:6.1f}ms "
                    f"({clock.clock_ratio:.3f}x) | depth={bot.avg_depth:.2f} | "
                    f"NPS={((1000.0 * bot.total_nodes / max(1e-6, clock.bot_total_ms)) / 1e6):.2f}M",
                    flush=True,
                )

        total_games = wins + draws + losses
        score_rate = (wins + 0.5 * draws) / float(max(1, total_games))
        score_pct = 100.0 * score_rate
        avg_disc = float(np.mean(disc_diffs)) if disc_diffs else 0.0

        elo, elo_lo_ana, elo_hi_ana = compute_elo_and_ci95(pair_scores, wins, draws, losses)
        elo_lo_boot, elo_hi_boot = compute_paired_bootstrap_elo_ci95(
            pair_scores, n_boot=int(args.bootstrap_resamples), seed=int(args.seed)
        )
        pvals = compute_pentanomial_pvalues(pair_outcomes)

        bot_ms = clock.bot_avg_ms
        opp_ms = clock.opp_avg_ms
        c_ratio = clock.clock_ratio
        bot_nps = (
            1000.0 * float(bot.total_nodes) / clock.bot_total_ms
            if clock.bot_total_ms > 1e-6
            else 0.0
        )
        exact_rate = float(bot.exact_moves) / float(max(1, clock.bot_moves))
        total_wall_s = time.perf_counter() - t_match_start

        result: dict[str, Any] = {
            "matchup": spec,
            "bot_name": bot.name,
            "opp_name": opp.name,
            "control_mode": opp_control_mode,
            "pairs": len(openings),
            "games": total_games,
            "wins": int(wins),
            "draws": int(draws),
            "losses": int(losses),
            "score_pct": round(score_pct, 2),
            "score_rate": round(score_rate, 5),
            "avg_disc_diff": round(avg_disc, 3),
            "elo": round(float(elo), 2),
            "elo_ci95_low": round(float(elo_lo_boot), 2),
            "elo_ci95_high": round(float(elo_hi_boot), 2),
            "elo_ci95_analytical": [round(float(elo_lo_ana), 2), round(float(elo_hi_ana), 2)],
            "bootstrap_resamples": int(args.bootstrap_resamples),
            "pair_outcomes": pair_outcomes,
            "pentanomial_z": pvals["pentanomial_z"],
            "p_value_pentanomial": pvals["p_value_pentanomial"],
            "p_value_mcnemar": pvals["p_value_mcnemar"],
            "bot_ms_per_move": round(float(bot_ms), 3),
            "opp_ms_per_move": round(float(opp_ms), 3),
            "clock_ratio": round(float(c_ratio), 4),
            "clock_fair_le_100": bool(c_ratio <= 1.00 + 1e-6),
            "bot_avg_depth": round(float(bot.avg_depth), 2),
            "bot_nps": round(float(bot_nps), 1),
            "bot_total_nodes": int(bot.total_nodes),
            "bot_moves": int(clock.bot_moves),
            "opp_moves": int(clock.opp_moves),
            "exact_moves": int(bot.exact_moves),
            "exact_move_rate": round(float(exact_rate), 4),
            "exact_move_pct": round(100.0 * exact_rate, 2),
            "probe_opp_ms": round(float(init_opp_ms), 2),
            "threads": int(args.threads),
            "use_mpc": bool(use_mpc),
            "mpc_z": float(args.mpc_z),
            "exact_empties": int(args.exact_empties),
            "wdl_empties": int(args.wdl_empties),
            "total_wall_s": round(float(total_wall_s), 2),
        }

        if isinstance(bot, HopfV6HybridPlayer):
            result["hybrid_stats"] = {
                "v6_blends": int(bot.v6_blends),
                "v6_overrides": int(bot.v6_overrides),
                "v6_override_pct": round(
                    100.0 * float(bot.v6_overrides) / float(max(1, bot.v6_blends)), 2
                ),
                "v6_ms_total": round(float(bot.v6_ms), 2),
                "tactical_band_discs": float(args.hybrid_band),
                "v6_weight": float(args.hybrid_v6_weight),
                "deliberation_steps": 2,
            }

        if opp_kind == "hopfv6_mcts" and isinstance(opp, SVoIMetaOthelloPlayer):
            opp_sims = int(opp.stats.simulations_total)
            opp_sps = (
                1000.0 * float(opp_sims) / clock.opp_total_ms
                if clock.opp_total_ms > 1e-6
                else 0.0
            )
            result["hopfv6_opp_stats"] = {
                "deliberation_steps": 2,
                "f_bv_beta": 0.0,
                "voi_stop_thresh": 0.0,
                "simulations_total": opp_sims,
                "sims_per_sec": round(float(opp_sps), 1),
                "nnue_nps_over_v6_sps": round(float(bot_nps / max(1.0, opp_sps)), 1),
                "raw_stats": opp.stats.to_dict(),
            }

        print(
            f"[RESULT {spec}] {wins}-{draws}-{losses} ({score_pct:.1f}%) | "
            f"Elo={elo:+.1f} [95% boot CI: {elo_lo_boot:+.1f}, {elo_hi_boot:+.1f}] | "
            f"pairs={pair_outcomes} | clock={bot_ms:.1f}/{opp_ms:.1f}ms ({c_ratio:.3f}x, fair={c_ratio <= 1.00}) | "
            f"depth={bot.avg_depth:.2f} | NPS={bot_nps / 1e6:.2f}M | exact={100.0 * exact_rate:.1f}% | "
            f"wall={total_wall_s:.1f}s",
            flush=True,
        )
        return result
    finally:
        _close_quietly(bot)
        if owns_opp:
            _close_quietly(opp)


# ---------------------------------------------------------------------------
# 5. CLI & Orchestrator
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Strict Equal-Wall-Clock Paired XOT Gauntlet: Hopf-NNUE & HopfV6+Hopf-NNUE Hybrid "
            "vs Official Egaroucid 7.8.2 SIMD & HopfV6MetaNet-Champ (T=2 Pure PUCT)."
        )
    )
    p.add_argument(
        "--hnnue",
        type=Path,
        default=DEFAULT_HNNUE,
        help="Path to trained HOPFNNU1 (.hnnue) weights file.",
    )
    p.add_argument(
        "--ckpt",
        type=Path,
        default=DEFAULT_CKPT,
        help="Path to HopfV6MetaNet-Champ checkpoint (ALWAYS deliberation_steps=2, NEVER 1!).",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=8,
        help="Thread count for BOTH Hopf-NNUE and Egaroucid 7.8.2 SIMD (default: 8).",
    )
    p.add_argument(
        "--pairs",
        type=int,
        default=20,
        help="Number of paired balanced 8-ply XOT openings per matchup (default: 20 = 40 games).",
    )
    p.add_argument(
        "--matchups",
        type=str,
        default=DEFAULT_MATCHUPS,
        help=(
            "Comma-separated matchups to run (e.g. "
            "eg_l10,eg_l12,eg_l15,eg_l18,eg_200ms,eg_500ms,hopfv6_mcts,hybrid_eg_l15,hybrid_eg_200ms)."
        ),
    )
    p.add_argument("--mpc-z", type=float, default=1.9, help="Multi-ProbCut z-threshold (default: 1.9).")
    p.add_argument("--no-mpc", action="store_true", default=False, help="Disable Multi-ProbCut (for MPC ablation).")
    p.add_argument("--exact-empties", type=int, default=20, help="Exact endgame full-solve horizon (default: 20).")
    p.add_argument("--wdl-empties", type=int, default=26, help="WDL endgame horizon (default: 26).")
    p.add_argument("--tt-mb", type=int, default=128, help="Hopf-NNUE transposition table size in MB (default: 128).")
    p.add_argument(
        "--clock-target",
        type=float,
        default=0.95,
        help="Target bot_ms / opp_ms ratio for strict equal-wall-clock controller (default: 0.95 <= 1.00).",
    )
    p.add_argument(
        "--fixed-bot-ms",
        type=int,
        default=None,
        help="Optional fixed ms/move override for Hopf-NNUE (default: None = live equal-wall-clock).",
    )
    p.add_argument(
        "--nompc-ms",
        type=int,
        default=40,
        help="Per-move wall-clock budget (ms) for No-MPC opponent in nnue_nompc ablation (default: 40).",
    )
    p.add_argument(
        "--no-adaptive-exact",
        action="store_true",
        default=False,
        help="Disable budget-adaptive exact_empties/wdl_empties throttling.",
    )
    p.add_argument(
        "--hopfv6-ms",
        type=float,
        default=150.0,
        help="Per-move wall-clock budget in ms for HopfV6MetaNet-Champ Pure PUCT in hopfv6_mcts (default: 150.0).",
    )
    p.add_argument("--hopfv6-batch-leaves", type=int, default=32, help="Batch leaves for HopfV6 PUCT (default: 32).")
    p.add_argument("--hybrid-band", type=float, default=1.25, help="Tactical band (discs) for HopfV6HybridPlayer.")
    p.add_argument("--hybrid-v6-weight", type=float, default=0.35, help="HopfV6 blend weight for HopfV6HybridPlayer.")
    p.add_argument("--egaroucid-bin", type=Path, default=None, help="Optional explicit path to Egaroucid binary.")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--seed", type=int, default=20261231, help="Deterministic XOT opening & bootstrap seed.")
    p.add_argument("--bootstrap-resamples", type=int, default=10_000, help="Paired bootstrap resamples (default: 10000).")
    p.add_argument("--log-every", type=int, default=5, help="Print intermediate progress every N pairs.")
    p.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSON report path.",
    )
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    args = parse_args(argv)
    t_all = time.perf_counter()

    if not Path(args.hnnue).is_file():
        raise FileNotFoundError(
            f"Trained Hopf-NNUE weights not found at {args.hnnue}. "
            "Wait for Wave-2 training/MPC calibration to finish or pass --hnnue <path>."
        )

    raw_specs = [tok.strip() for tok in str(args.matchups).split(",") if tok.strip()]
    if not raw_specs:
        raise ValueError("No matchups specified via --matchups.")
    parsed_matchups = [parse_matchup_spec(s) for s in raw_specs]

    needs_eg = any(m["opp_kind"].startswith("egaroucid") for m in parsed_matchups)
    needs_v6 = any(m["bot_kind"] == "hybrid" or m["opp_kind"] == "hopfv6_mcts" for m in parsed_matchups)

    eg_bin = find_egaroucid_binary(args.egaroucid_bin) if needs_eg else None
    if needs_eg and eg_bin is None:
        raise FileNotFoundError(
            "Egaroucid 7.8.2 SIMD binary not discovered. Pass --egaroucid-bin or verify third_party/egaroucid/."
        )

    device = torch.device(
        "cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu"
    )
    # Generate deterministic balanced 8-ply XOT openings shared identically across ALL matchups
    max_pairs = max([int(args.pairs)] + [int(m["pairs"]) for m in parsed_matchups if m["pairs"] is not None])
    openings = generate_balanced_xot_openings(
        num_openings=max_pairs,
        ply=8,
        seed=int(args.seed),
        eval_depth=2 if max_pairs <= 4 else 4,
        max_abs_eval=3.0,
    )
    if len(openings) < max_pairs:
        openings.extend(
            generate_balanced_xot_openings(
                num_openings=max_pairs - len(openings),
                ply=8,
                seed=int(args.seed) + 10_000,
                eval_depth=0,
            )
        )
    openings = openings[:max_pairs]

    # Defer GPU HopfV6 loading until first matchup that needs GPU (zero contention during CPU matchups!)
    v6_model: Optional[HopfV6MetaNet] = None

    print("=" * 92, flush=True)
    print(
        f"HOPF-NNUE vs EGAROUCID 7.8.2 SIMD & HOPFV6-CHAMP GAUNTLET | "
        f"hnnue={Path(args.hnnue).name} | threads={args.threads} | max_pairs={len(openings)} ({2 * len(openings)}g) | "
        f"MPC={'OFF' if args.no_mpc else f'ON(z={args.mpc_z})'} | Ex{args.exact_empties}/WDL{args.wdl_empties} "
        f"(adaptive={'OFF' if args.no_adaptive_exact else 'ON'})",
        flush=True,
    )
    matchup_labels = [
        f"{m['spec']}@{m['pairs'] or int(args.pairs)}" for m in parsed_matchups
    ]
    print(f"Matchups: {matchup_labels}", flush=True)
    print("=" * 92, flush=True)

    report: dict[str, Any] = {
        "benchmark": "hopf_nnue_vs_egaroucid_gauntlet",
        "hnnue": str(Path(args.hnnue).resolve()),
        "ckpt": str(Path(args.ckpt).resolve()) if needs_v6 else None,
        "egaroucid_bin": str(eg_bin) if eg_bin is not None else None,
        "device": str(device),
        "config": {
            "threads": int(args.threads),
            "default_pairs": int(args.pairs),
            "max_pairs": len(openings),
            "use_mpc": not bool(args.no_mpc),
            "mpc_z": float(args.mpc_z),
            "exact_empties": int(args.exact_empties),
            "wdl_empties": int(args.wdl_empties),
            "adaptive_exact": not bool(args.no_adaptive_exact),
            "tt_mb": int(args.tt_mb),
            "clock_target": float(args.clock_target),
            "fixed_bot_ms": args.fixed_bot_ms,
            "nompc_ms": int(args.nompc_ms),
            "hopfv6_ms": float(args.hopfv6_ms),
            "hybrid_band": float(args.hybrid_band),
            "hybrid_v6_weight": float(args.hybrid_v6_weight),
            "seed": int(args.seed),
            "bootstrap_resamples": int(args.bootstrap_resamples),
            "opening_moves": [op.move_str for op in openings],
        },
        "matchups": {},
        "summary_table": [],
    }

    out_path = Path(args.output).resolve()
    for pm in parsed_matchups:
        if (pm["bot_kind"] == "hybrid" or pm["opp_kind"] == "hopfv6_mcts") and v6_model is None:
            print(f"\n[init] Loading HopfV6MetaNet-Champ ({args.ckpt}) on {device} (STRICT T=2)...", flush=True)
            v6_model = load_hopf_v6_champ(Path(args.ckpt), device)
            print("[init] HopfV6MetaNet-Champ verified with deliberation_steps=2!", flush=True)

        m_pairs = int(pm["pairs"]) if pm["pairs"] is not None else int(args.pairs)
        res = run_single_matchup(
            pm,
            args=args,
            openings=openings[:m_pairs],
            egaroucid_bin=eg_bin,
            v6_model=v6_model,
            device=device,
        )
        report["matchups"][pm["spec"]] = res
        report["summary_table"].append(
            {
                "matchup": res["matchup"],
                "W-D-L": f"{res['wins']}-{res['draws']}-{res['losses']}",
                "score_pct": res["score_pct"],
                "elo": res["elo"],
                "elo_ci95": [res["elo_ci95_low"], res["elo_ci95_high"]],
                "bot_ms": res["bot_ms_per_move"],
                "opp_ms": res["opp_ms_per_move"],
                "clock_ratio": res["clock_ratio"],
                "bot_avg_depth": res["bot_avg_depth"],
                "bot_nps": res["bot_nps"],
                "exact_move_pct": res["exact_move_pct"],
            }
        )
        report["total_wall_s"] = round(time.perf_counter() - t_all, 2)
        _atomic_write_json(out_path, report)

    print("\n" + "=" * 92, flush=True)
    print(f"GAUNTLET COMPLETE in {report['total_wall_s']:.1f}s -> {out_path}", flush=True)
    print("=" * 92, flush=True)
    for row in report["summary_table"]:
        print(
            f"  {row['matchup']:<16s} | {row['W-D-L']:<9s} ({row['score_pct']:5.1f}%) | "
            f"Elo={row['elo']:+6.1f} [{row['elo_ci95'][0]:+6.1f}, {row['elo_ci95'][1]:+6.1f}] | "
            f"clock={row['bot_ms']:6.1f}/{row['opp_ms']:6.1f}ms ({row['clock_ratio']:.3f}x) | "
            f"d={row['bot_avg_depth']:4.1f} | {row['bot_nps']/1e6:5.2f}MNPS | ex={row['exact_move_pct']:4.1f}%",
            flush=True,
        )
    print("=" * 92, flush=True)
    return report


if __name__ == "__main__":
    main()
