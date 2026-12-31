#!/usr/bin/env python3
"""Multi-ProbCut (MPC) Linear Regression Calibrator & `.hnnue` Table Patcher.

Division 3 — RL, Search & Distillation Corpus Lead.

Evaluates fixed-depth alpha-beta searches (with MPC disabled during calibration to avoid
self-referential bias, and strictly ascending depth passes with TT clears between passes to
eliminate TT depth leakage!) on held-out validation boards from `distill_corpus.npz`, fits
exact per-stage OLS regressions:

    v_deep = a * v_shallow + b + eps,    eps ~ N(0, sigma^2)

across all 15 game stages (`0..14`) and canonical `HOPFNNU1` depth pairs (`DEFAULT_MPC_PAIRS`
or custom `--pairs`), extrapolates any deeper pairs above `--max-cal-depth` via an empirical
per-stage variance law, saves full diagnostics to `runs/hopf_nnue_v1/mpc_calibration.json`,
and writes the calibrated MPC table directly into a CRC32-verified `.hnnue` file via
`othello_hopf.models.hopf_nnue.export_hnnue`.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from othello_hopf.game import bitboard as bb  # noqa: E402
from othello_hopf.models.hopf_nnue import (  # noqa: E402
    DEFAULT_MPC_PAIRS,
    NUM_STAGES,
    SCORE_SCALE,
    HopfNNUEQuantized,
    MpcEntry,
    export_hnnue,
    load_hnnue,
    stage_from_disc_count,
)

_POPCNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)

EXTENDED_MPC_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (1, 5),
    (2, 6),
    (3, 7),
    (4, 8),
    (3, 9),
    (4, 10),
    (5, 11),
    (4, 12),
    (5, 13),
    (6, 14),
    (6, 16),
    (6, 18),
    (8, 20),
    (8, 22),
)


# ---------------------------------------------------------------------------
# Engine Evaluators: `HopfNNUEEngine` (Wave 2 C++20) + Pure-Python Reference
# ---------------------------------------------------------------------------


class _CppHopfNNUEAdapter:
    """Adaptive wrapper over `othello_hopf.search.hopf_nnue_engine.HopfNNUEEngine`.

    Uses `inspect.signature` so it binds cleanly to Wave 2's C++20 `HopfNNUEEngine`
    regardless of minor keyword naming differences, always disabling MPC during
    calibration searches and clearing the TT between depth passes.
    """

    def __init__(self, hnnue_path: Path, threads: int = 1) -> None:
        mod = importlib.import_module("othello_hopf.search.hopf_nnue_engine")
        cls = getattr(mod, "HopfNNUEEngine", None)
        if cls is None:
            raise ImportError(
                "Module `othello_hopf.search.hopf_nnue_engine` does not define `HopfNNUEEngine`."
            )

        sig = inspect.signature(cls.__init__)
        params = sig.parameters
        kwargs: dict[str, Any] = {}
        for k in ("use_mpc", "enable_mpc", "mpc_enabled"):
            if k in params:
                kwargs[k] = False
        for k in ("threads", "num_threads"):
            if k in params:
                kwargs[k] = int(threads)
        for k in ("exact_empties", "exact_endgame_empties"):
            if k in params:
                kwargs[k] = 0

        # Pass hnnue_path positionally if accepted, else via recognized keyword
        path_arg_names = ("hnnue_path", "weights_path", "model_path", "path")
        pos_params = [
            p
            for name, p in params.items()
            if name != "self"
            and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if pos_params and pos_params[0].name in path_arg_names:
            self.engine = cls(str(hnnue_path), **kwargs)
        else:
            for k in path_arg_names:
                if k in params:
                    kwargs[k] = str(hnnue_path)
                    break
            else:
                self.engine = cls(str(hnnue_path), **kwargs)
                self._bind_methods()
                return
            self.engine = cls(**kwargs)

        self._bind_methods()

    def _bind_methods(self) -> None:
        self._clear_tt_fn = None
        for name in ("clear_tt", "reset_tt", "clear_cache"):
            fn = getattr(self.engine, name, None)
            if callable(fn):
                self._clear_tt_fn = fn
                break

        self._static_eval_fn = None
        for name in ("eval_static", "evaluate_static", "eval_board", "evaluate", "eval"):
            fn = getattr(self.engine, name, None)
            if callable(fn):
                self._static_eval_fn = fn
                break

        self._search_fn = None
        for name in (
            "search_fixed_depth",
            "search_depth",
            "eval_depth",
            "search_best_move",
            "search",
        ):
            fn = getattr(self.engine, name, None)
            if callable(fn):
                self._search_fn = fn
                break

        if self._search_fn is None:
            raise AttributeError(
                "HopfNNUEEngine exposes none of: search_fixed_depth, search_depth, "
                "eval_depth, search_best_move, search."
            )
        self._search_params = inspect.signature(self._search_fn).parameters

    def clear_tt(self) -> None:
        if self._clear_tt_fn is not None:
            self._clear_tt_fn()

    @staticmethod
    def _extract_score_discs(raw: Any) -> float:
        if isinstance(raw, (int, float, np.floating, np.integer)):
            val = float(raw)
        elif hasattr(raw, "score_discs"):
            val = float(raw.score_discs)
        elif hasattr(raw, "score"):
            val = float(raw.score)
        elif hasattr(raw, "value"):
            val = float(raw.value)
        elif hasattr(raw, "score_q8"):
            val = float(raw.score_q8) / float(SCORE_SCALE)
        elif isinstance(raw, dict):
            if "score_discs" in raw:
                val = float(raw["score_discs"])
            elif "score" in raw:
                val = float(raw["score"])
            elif "value" in raw:
                val = float(raw["value"])
            elif "score_q8" in raw:
                val = float(raw["score_q8"]) / float(SCORE_SCALE)
            else:
                raise KeyError(f"Unrecognized search result dict keys: {list(raw.keys())}")
        elif isinstance(raw, (tuple, list)) and len(raw) >= 2:
            # Standard tuple convention: (best_move, score, [nodes, ...])
            val = float(raw[1])
        else:
            raise TypeError(f"Unsupported search return value: {type(raw)!r} ({raw!r})")
        # Safety check: if engine returned Q8 integer scale outside [-64, 64]
        if abs(val) > 64.5 and abs(val) <= 16384.5:
            val = val / float(SCORE_SCALE)
        return float(max(-64.0, min(64.0, val)))

    def eval_at_depth(self, P: int, O: int, depth: int) -> float:
        d = int(depth)
        if d <= 0 and self._static_eval_fn is not None:
            return self._extract_score_discs(self._static_eval_fn(int(P), int(O)))

        kwargs: dict[str, Any] = {}
        for k in ("use_mpc", "enable_mpc", "mpc_enabled"):
            if k in self._search_params:
                kwargs[k] = False
        for k in ("exact_empties", "exact_endgame_empties", "exact_depth"):
            if k in self._search_params:
                kwargs[k] = 0
        for k in ("time_limit_ms", "time_budget_ms"):
            if k in self._search_params:
                kwargs[k] = 0

        if "depth" in self._search_params:
            raw = self._search_fn(int(P), int(O), depth=d, **kwargs)
        else:
            raw = self._search_fn(int(P), int(O), d, **kwargs)
        return self._extract_score_discs(raw)

    def close(self) -> None:
        fn = getattr(self.engine, "close", None)
        if callable(fn):
            fn()


class _PythonReferenceHopfNNUEAdapter:
    """Bit-exact pure-Python reference alpha-beta evaluator over `HopfNNUEQuantized`.

    Intended for Wave-1 verification / unit testing before C++20 `HopfNNUEEngine` is built.
    Uses `HopfNNUEQuantized` incremental accumulator + alpha-beta with zero MPC.
    """

    def __init__(self, qmodel: HopfNNUEQuantized) -> None:
        self.qmodel = qmodel

    def clear_tt(self) -> None:
        return None

    def _ab(self, P: int, O: int, depth: int, alpha: float, beta: float, prev_passed: bool) -> float:
        if depth <= 0:
            return float(self.qmodel.eval_int16_reference(P, O)) / float(SCORE_SCALE)
        moves = bb.legal_moves_list(P, O)
        if not moves:
            if prev_passed or bb.legal_moves(O, P) == 0:
                return float(bb.terminal_score(P, O))
            return -self._ab(O, P, depth, -beta, -alpha, True)
        best = -65.0
        for sq in moves:
            nP, nO = bb.apply_move(P, O, sq)
            v = -self._ab(nP, nO, depth - 1, -beta, -alpha, False)
            if v > best:
                best = v
            if v > alpha:
                alpha = v
                if alpha >= beta:
                    break
        return best

    def eval_at_depth(self, P: int, O: int, depth: int) -> float:
        return float(max(-64.0, min(64.0, self._ab(int(P), int(O), int(depth), -65.0, 65.0, False))))

    def close(self) -> None:
        return None


def _build_engine_adapter(
    hnnue_path: Path,
    qmodel: HopfNNUEQuantized,
    *,
    backend: str = "auto",
    threads: int = 1,
) -> tuple[Any, str]:
    mode = backend.strip().lower()
    if mode in ("auto", "cpp"):
        try:
            return _CppHopfNNUEAdapter(hnnue_path, threads=threads), "cpp_hopf_nnue_engine"
        except Exception as exc:
            if mode == "cpp":
                raise
            print(
                f"[mpc-cal] Warning: C++20 HopfNNUEEngine unavailable ({exc}); "
                f"falling back to pure-Python reference evaluator.",
                flush=True,
            )
    return _PythonReferenceHopfNNUEAdapter(qmodel), "python_reference_fallback"


# ---------------------------------------------------------------------------
# OLS Linear Regression & Conservative Extrapolation for Deeper Pairs
# ---------------------------------------------------------------------------


def fit_mpc_ols(
    v_shallow: np.ndarray,
    v_deep: np.ndarray,
    *,
    min_samples: int = 10,
    min_sigma: float = 0.50,
    max_sigma: float = 20.0,
) -> dict[str, Any]:
    """Fit exact OLS `v_deep ≈ a * v_shallow + b` and unbiased residual std `sigma`."""
    x = np.asarray(v_shallow, dtype=np.float64)
    y = np.asarray(v_deep, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    n = int(x.shape[0])

    if n < min_samples:
        return {
            "ok": False,
            "n": n,
            "a": 1.0,
            "b": 0.0,
            "sigma": 4.0,
            "sigma_raw": 4.0,
            "r2": 0.0,
            "pearson_r": 0.0,
            "mae_residual": 0.0,
            "p95_abs_residual": 0.0,
        }

    x_mean = float(x.mean())
    y_mean = float(y.mean())
    dx = x - x_mean
    dy = y - y_mean
    sxx = float(np.dot(dx, dx))
    syy = float(np.dot(dy, dy))
    sxy = float(np.dot(dx, dy))

    if sxx < 1e-8:
        a_raw = 1.0
        b_raw = float(y_mean - x_mean)
    else:
        a_raw = sxy / sxx
        b_raw = y_mean - a_raw * x_mean

    a = float(max(0.50, min(1.50, a_raw)))
    b = float(max(-6.0, min(6.0, b_raw)))

    res = y - (a * x + b)
    sse = float(np.dot(res, res))
    dof = max(1, n - 2)
    sigma_raw = math.sqrt(sse / float(dof))
    sigma = float(max(min_sigma, min(max_sigma, sigma_raw)))

    r2 = 1.0 - (sse / syy) if syy > 1e-8 else 0.0
    pearson_r = sxy / math.sqrt(max(1e-12, sxx * syy)) if (sxx > 1e-8 and syy > 1e-8) else 0.0

    return {
        "ok": True,
        "n": n,
        "a": round(a, 5),
        "b": round(b, 5),
        "sigma": round(sigma, 5),
        "a_raw": round(float(a_raw), 5),
        "b_raw": round(float(b_raw), 5),
        "sigma_raw": round(float(sigma_raw), 5),
        "r2": round(float(r2), 5),
        "pearson_r": round(float(pearson_r), 5),
        "mae_residual": round(float(np.abs(res).mean()), 5),
        "p95_abs_residual": round(float(np.percentile(np.abs(res), 95)), 5),
    }


def _extrapolate_pair(
    d_shallow: int,
    d_deep: int,
    direct_fits: list[tuple[int, int, dict[str, Any]]],
    stage: int,
) -> dict[str, Any]:
    """Conservatively extrapolate `(a, b, sigma)` for pairs deeper than `--max-cal-depth`."""
    delta_d = max(1, int(d_deep) - int(d_shallow))
    if not direct_fits:
        stage_factor = 1.0 - 0.03 * stage
        sig = round(float((1.8 + 0.35 * delta_d) * stage_factor), 5)
        return {
            "a": 1.0,
            "b": 0.0,
            "sigma": max(0.50, sig),
            "method": "fallback_default",
            "n": 0,
            "r2": None,
        }

    # Weighted average of directly fitted slopes/intercepts; conservative linear variance growth in delta_d
    deltas = np.array([max(1, dd - ds) for ds, dd, _ in direct_fits], dtype=np.float64)
    sigmas = np.array([float(rec["sigma"]) for _, _, rec in direct_fits], dtype=np.float64)
    slopes = np.array([float(rec["a"]) for _, _, rec in direct_fits], dtype=np.float64)
    biases = np.array([float(rec["b"]) for _, _, rec in direct_fits], dtype=np.float64)

    a_est = float(np.clip(np.median(slopes), 0.85, 1.15))
    b_est = float(np.clip(np.median(biases), -2.0, 2.0))

    if len(np.unique(deltas)) >= 2:
        # Fit sigma(delta_d) = c0 + c1 * delta_d with non-negative growth slope c1 >= 0.15
        dm = float(deltas.mean())
        sm = float(sigmas.mean())
        c1 = float(np.dot(deltas - dm, sigmas - sm) / max(1e-8, float(np.dot(deltas - dm, deltas - dm))))
        c1 = max(0.15, min(1.25, c1))
        c0 = max(0.5, sm - c1 * dm)
        sig_est = c0 + c1 * float(delta_d)
    else:
        base_d = float(deltas.mean())
        base_s = float(sigmas.mean())
        # Conservative sqrt-to-linear variance scaling with depth gap
        sig_est = base_s * math.sqrt(float(delta_d) / max(1.0, base_d))

    # Slightly inflate extrapolated sigma (+5%) for extra pruning safety on deeper cuts
    sig_est = float(np.clip(sig_est * 1.05, max(0.50, float(sigmas.max())), 20.0))
    return {
        "a": round(a_est, 5),
        "b": round(b_est, 5),
        "sigma": round(sig_est, 5),
        "method": "extrapolated_from_direct",
        "n": 0,
        "r2": None,
    }


def _parse_pairs(spec: str) -> list[tuple[int, int]]:
    s = spec.strip().lower()
    if s == "default":
        return list(DEFAULT_MPC_PAIRS)
    if s == "extended":
        return list(EXTENDED_MPC_PAIRS)
    pairs: list[tuple[int, int]] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        sep = "->" if "->" in tok else ":"
        parts = tok.split(sep)
        if len(parts) != 2:
            raise ValueError(f"Invalid MPC pair token {tok!r}; expected 'd_shallow:d_deep' or 'd_shallow->d_deep'.")
        ds, dd = int(parts[0].strip()), int(parts[1].strip())
        if ds < 0 or dd <= ds:
            raise ValueError(f"Invalid MPC depth pair ({ds}, {dd}); require 0 <= d_shallow < d_deep.")
        pairs.append((ds, dd))
    if not pairs:
        raise ValueError("No valid MPC pairs parsed.")
    return pairs


# ---------------------------------------------------------------------------
# Main Calibration Driver
# ---------------------------------------------------------------------------


def calibrate_mpc(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    hnnue_path = Path(args.hnnue)
    corpus_path = Path(args.corpus)
    out_json = Path(args.out_json)

    if not hnnue_path.exists():
        raise FileNotFoundError(f"Input .hnnue file not found: {hnnue_path}")
    if not corpus_path.exists():
        raise FileNotFoundError(f"Distillation corpus .npz not found: {corpus_path}")

    pairs = _parse_pairs(args.pairs)
    max_cal_depth = int(args.max_cal_depth)
    direct_pairs = [(ds, dd) for ds, dd in pairs if dd <= max_cal_depth]
    needed_depths = sorted({d for ds, dd in direct_pairs for d in (ds, dd)})

    # 1. Load & verify input `.hnnue`
    qmodel = load_hnnue(hnnue_path)
    engine, backend_name = _build_engine_adapter(
        hnnue_path, qmodel, backend=args.backend, threads=int(args.threads)
    )

    print(
        f"[mpc-cal] Loaded {hnnue_path} (backend={backend_name}, pairs={len(pairs)}, "
        f"direct_depths={needed_depths}, max_cal_depth={max_cal_depth})",
        flush=True,
    )

    # 2. Load validation split from `distill_corpus.npz` and stratify by stage `0..14`
    npz = np.load(corpus_path)
    P_all = np.ascontiguousarray(npz["P"], dtype=np.uint64)
    O_all = np.ascontiguousarray(npz["O"], dtype=np.uint64)
    if "is_val" in npz.files and not args.use_all_splits:
        mask = npz["is_val"] == 1
        P_val = P_all[mask]
        O_val = O_all[mask]
    else:
        P_val = P_all
        O_val = O_all

    occ_bytes = (P_val | O_val).view(np.uint8).reshape(-1, 8)
    discs_val = _POPCNT8[occ_bytes].sum(axis=1).astype(np.int32)
    stages_val = np.array([stage_from_disc_count(int(d)) for d in discs_val], dtype=np.int32)

    # Also keep train boards for stage 0 fallback ONLY if stage 0 has 0 val boards (all 19 ply 0..3 roots live in train)
    occ_all = (P_all | O_all).view(np.uint8).reshape(-1, 8)
    discs_all = _POPCNT8[occ_all].sum(axis=1).astype(np.int32)
    stages_all = np.array([stage_from_disc_count(int(d)) for d in discs_all], dtype=np.int32)

    rng = np.random.default_rng(int(args.seed))
    samples_per_stage = max(10, int(args.samples_per_stage))

    stage_boards: dict[int, tuple[np.ndarray, np.ndarray, str]] = {}
    for st in range(NUM_STAGES):
        idx = np.nonzero(stages_val == st)[0]
        src_tag = "val"
        if len(idx) == 0:
            # Stage 0 (ply 0..3) has only 19 canonical Othello boards total, all placed in train
            idx_tr = np.nonzero(stages_all == st)[0]
            if len(idx_tr) > 0:
                chosen = idx_tr if len(idx_tr) <= samples_per_stage else rng.choice(idx_tr, size=samples_per_stage, replace=False)
                stage_boards[st] = (P_all[chosen], O_all[chosen], "canonical_opening_roots")
                continue
        if len(idx) > samples_per_stage:
            chosen = rng.choice(idx, size=samples_per_stage, replace=False)
        else:
            chosen = idx
        stage_boards[st] = (P_val[chosen], O_val[chosen], src_tag)

    # 3. Evaluate all sampled boards in STRICTLY ASCENDING depth order (zero TT depth leakage!)
    depth_evals: dict[int, dict[int, np.ndarray]] = {st: {} for st in range(NUM_STAGES)}
    total_evals = 0

    try:
        for depth in needed_depths:
            td0 = time.perf_counter()
            engine.clear_tt()
            depth_boards = 0
            for st in range(NUM_STAGES):
                Ps, Os, _ = stage_boards[st]
                n_s = int(Ps.shape[0])
                if n_s == 0:
                    depth_evals[st][depth] = np.empty(0, dtype=np.float32)
                    continue
                vals = np.empty(n_s, dtype=np.float32)
                for i in range(n_s):
                    vals[i] = engine.eval_at_depth(int(Ps[i]), int(Os[i]), depth)
                depth_evals[st][depth] = vals
                depth_boards += n_s
            total_evals += depth_boards
            dt_d = time.perf_counter() - td0
            print(
                f"  [depth={depth:2d}] evaluated {depth_boards:5d} boards across {NUM_STAGES} stages "
                f"in {dt_d:6.2f}s ({depth_boards / max(1e-6, dt_d):7.1f} boards/s)",
                flush=True,
            )
    finally:
        engine.close()

    # 4. Fit exact OLS per (stage, pair) and extrapolate deeper pairs cleanly
    calibrated_entries: list[MpcEntry] = []
    stage_reports: dict[str, list[dict[str, Any]]] = {}

    # First pass: compute direct OLS fits per stage
    direct_by_stage: dict[int, dict[tuple[int, int], dict[str, Any]]] = {st: {} for st in range(NUM_STAGES)}
    for st in range(NUM_STAGES):
        for ds, dd in direct_pairs:
            xs = depth_evals[st].get(ds, np.empty(0, dtype=np.float32))
            ys = depth_evals[st].get(dd, np.empty(0, dtype=np.float32))
            fit = fit_mpc_ols(xs, ys, min_samples=int(args.min_samples))
            if fit["ok"]:
                fit["method"] = "ols_direct"
                direct_by_stage[st][(ds, dd)] = fit

    # Borrow nearest calibrated neighbor stage if any stage had too few samples (e.g., stage 0)
    def _nearest_stage_fits(st: int) -> tuple[int, dict[tuple[int, int], dict[str, Any]]]:
        for rad in range(1, NUM_STAGES):
            for cand in (st + rad, st - rad):
                if 0 <= cand < NUM_STAGES and len(direct_by_stage[cand]) > 0:
                    return cand, direct_by_stage[cand]
        return st, {}

    print("\n" + "=" * 92)
    print(f"{'Stage':>5} | {'Pair':>7} | {'N':>5} | {'a':>8} | {'b':>8} | {'sigma':>8} | {'R^2':>7} | {'Method'}")
    print("-" * 92)

    for st in range(NUM_STAGES):
        s_key = f"stage_{st:02d}"
        stage_reports[s_key] = []
        stage_direct_list = [(ds, dd, rec) for (ds, dd), rec in direct_by_stage[st].items()]

        for ds, dd in pairs:
            if (ds, dd) in direct_by_stage[st]:
                rec = dict(direct_by_stage[st][(ds, dd)])
            elif (ds, dd) in direct_pairs:
                # Too few samples in this stage -> borrow from nearest populated stage
                nb_st, nb_map = _nearest_stage_fits(st)
                if (ds, dd) in nb_map:
                    rec = dict(nb_map[(ds, dd)])
                    rec["method"] = f"borrowed_stage_{nb_st:02d}"
                else:
                    rec = _extrapolate_pair(ds, dd, stage_direct_list, st)
            else:
                # Pair deeper than max_cal_depth -> extrapolate from this stage's direct OLS fits
                if stage_direct_list:
                    rec = _extrapolate_pair(ds, dd, stage_direct_list, st)
                else:
                    nb_st, nb_map = _nearest_stage_fits(st)
                    nb_list = [(k[0], k[1], v) for k, v in nb_map.items()]
                    rec = _extrapolate_pair(ds, dd, nb_list, st)
                    rec["method"] = f"extrapolated_from_stage_{nb_st:02d}"

            entry = MpcEntry(
                d_shallow=int(ds),
                d_deep=int(dd),
                stage=int(st),
                a=float(rec["a"]),
                b=float(rec["b"]),
                sigma=float(rec["sigma"]),
            )
            calibrated_entries.append(entry)

            rec_out = {
                "stage": int(st),
                "d_shallow": int(ds),
                "d_deep": int(dd),
                "n": int(rec.get("n", 0)),
                "a": float(rec["a"]),
                "b": float(rec["b"]),
                "sigma": float(rec["sigma"]),
                "r2": rec.get("r2"),
                "pearson_r": rec.get("pearson_r"),
                "mae_residual": rec.get("mae_residual"),
                "p95_abs_residual": rec.get("p95_abs_residual"),
                "method": str(rec["method"]),
            }
            stage_reports[s_key].append(rec_out)

            if args.print_all or rec["method"] == "ols_direct":
                r2_str = f"{rec_out['r2']:7.4f}" if rec_out["r2"] is not None else "    n/a"
                print(
                    f"{st:5d} | {ds:2d}->{dd:<3d} | {rec_out['n']:5d} | "
                    f"{rec_out['a']:8.4f} | {rec_out['b']:+8.4f} | {rec_out['sigma']:8.4f} | "
                    f"{r2_str} | {rec_out['method']}"
                )

    print("=" * 92 + "\n", flush=True)

    # 5. Patch & export CRC32-verified `.hnnue` via `export_hnnue`
    if args.in_place:
        out_hnnue = hnnue_path
    elif args.out_hnnue:
        out_hnnue = Path(args.out_hnnue)
    else:
        out_hnnue = hnnue_path.with_name(f"{hnnue_path.stem}_mpc{hnnue_path.suffix}")

    tmp_hnnue = out_hnnue.with_suffix(out_hnnue.suffix + ".tmp")
    written_bytes = export_hnnue(qmodel, tmp_hnnue, mpc_table=calibrated_entries)
    os.replace(tmp_hnnue, out_hnnue)

    # Round-trip integrity verification (magic, header, CRC32, exact MPC count & values)
    reloaded = load_hnnue(out_hnnue)
    assert len(reloaded.mpc_table) == len(calibrated_entries), (
        f"MPC round-trip count mismatch: {len(reloaded.mpc_table)} != {len(calibrated_entries)}"
    )
    for e_exp, e_got in zip(calibrated_entries, reloaded.mpc_table):
        assert (e_exp.d_shallow, e_exp.d_deep, e_exp.stage) == (
            e_got.d_shallow,
            e_got.d_deep,
            e_got.stage,
        )
        assert abs(e_exp.a - e_got.a) < 1e-5 and abs(e_exp.b - e_got.b) < 1e-5 and abs(e_exp.sigma - e_got.sigma) < 1e-5

    elapsed = time.perf_counter() - t0
    direct_sigmas = [
        r["sigma"]
        for rows in stage_reports.values()
        for r in rows
        if r["method"] == "ols_direct"
    ]
    direct_r2s = [
        r["r2"]
        for rows in stage_reports.values()
        for r in rows
        if r["method"] == "ols_direct" and r["r2"] is not None
    ]

    report = {
        "schema_version": "hopf_nnue_mpc_cal_v1",
        "input_hnnue": str(hnnue_path.resolve()),
        "output_hnnue": str(out_hnnue.resolve()),
        "output_hnnue_bytes": int(written_bytes),
        "corpus_path": str(corpus_path.resolve()),
        "backend": backend_name,
        "config": {
            "pairs": [[int(ds), int(dd)] for ds, dd in pairs],
            "max_cal_depth": max_cal_depth,
            "samples_per_stage": samples_per_stage,
            "min_samples": int(args.min_samples),
            "threads": int(args.threads),
            "seed": int(args.seed),
            "in_place": bool(args.in_place),
        },
        "summary": {
            "total_mpc_entries": len(calibrated_entries),
            "direct_ols_entries": len(direct_sigmas),
            "extrapolated_or_borrowed_entries": len(calibrated_entries) - len(direct_sigmas),
            "total_fixed_depth_evals": int(total_evals),
            "mean_direct_sigma": round(float(np.mean(direct_sigmas)), 4) if direct_sigmas else None,
            "mean_direct_r2": round(float(np.mean(direct_r2s)), 4) if direct_r2s else None,
            "hnnue_crc32_roundtrip_verified": True,
            "elapsed_sec": round(elapsed, 2),
        },
        "stage_sample_counts": {
            f"stage_{st:02d}": {"n_boards": int(stage_boards[st][0].shape[0]), "source": stage_boards[st][2]}
            for st in range(NUM_STAGES)
        },
        "mpc_table_by_stage": stage_reports,
        "mpc_entries_flat": [asdict(e) for e in calibrated_entries],
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp_json, out_json)

    print(
        f"[DONE] Calibrated {len(calibrated_entries)} MPC entries "
        f"({len(direct_sigmas)} direct OLS, mean sigma={report['summary']['mean_direct_sigma']}, "
        f"mean R^2={report['summary']['mean_direct_r2']}) in {elapsed:.2f}s.\n"
        f"  JSON report : {out_json}\n"
        f"  Patched file: {out_hnnue} ({written_bytes:,} bytes, CRC32 verified)",
        flush=True,
    )
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Calibrate Hopf-NNUE Multi-ProbCut (a, b, sigma) table and patch .hnnue binary."
    )
    p.add_argument("--hnnue", type=str, required=True, help="Path to trained HOPFNNU1 (.hnnue) file.")
    p.add_argument(
        "--corpus",
        type=str,
        default="runs/hopf_nnue_v1/distill_corpus.npz",
        help="Path to distillation corpus .npz (uses is_val==1 split).",
    )
    p.add_argument(
        "--out-json",
        type=str,
        default="runs/hopf_nnue_v1/mpc_calibration.json",
        help="Output path for calibration JSON report.",
    )
    p.add_argument(
        "--out-hnnue",
        type=str,
        default="",
        help="Output path for MPC-patched .hnnue file (default: <stem>_mpc.hnnue unless --in-place).",
    )
    p.add_argument(
        "--in-place",
        action="store_true",
        help="Atomically overwrite --hnnue in place with the calibrated MPC table.",
    )
    p.add_argument(
        "--pairs",
        type=str,
        default="default",
        help="MPC depth pairs: 'default' (16 HOPFNNU1 pairs), 'extended' (adds 0:2, 3:5), or '0:2,1:3,...'.",
    )
    p.add_argument(
        "--max-cal-depth",
        type=int,
        default=8,
        help="Maximum d_deep to evaluate directly (deeper pairs extrapolated smoothly per stage).",
    )
    p.add_argument(
        "--samples-per-stage",
        type=int,
        default=400,
        help="Validation boards sampled per game stage (0..14).",
    )
    p.add_argument(
        "--min-samples",
        type=int,
        default=15,
        help="Minimum valid boards required for direct OLS fit in a stage.",
    )
    p.add_argument("--threads", type=int, default=1, help="Threads passed to HopfNNUEEngine.")
    p.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=("auto", "cpp", "python"),
        help="Search backend: 'auto' (prefers Wave-2 C++20 HopfNNUEEngine), 'cpp', or 'python'.",
    )
    p.add_argument("--use-all-splits", action="store_true", help="Use all rows instead of is_val==1 only.")
    p.add_argument("--print-all", action="store_true", help="Print extrapolated entries as well as direct OLS.")
    p.add_argument("--seed", type=int, default=2026, help="Deterministic sampling seed.")
    return p.parse_args()


if __name__ == "__main__":
    calibrate_mpc(parse_args())
