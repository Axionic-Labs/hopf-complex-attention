"""Parallel Simultaneous Perturbation Stochastic Approximation (SPSA) Search Hyperparameter Tuner.

Jointly optimizes `(c_puct, fpu_reduction, score_weight, mpc_z)` directly via paired XOT matches
against either:
  1. Direct Head-to-Head SPSA (`theta+` vs `theta-`, Fishtest/Stockfish gold standard), OR
  2. External / Anchor Opponent SPSA (`theta+` vs Opp and `theta-` vs Opp on identical paired
     XOT openings using Common Random Numbers, supporting `EdaxPlayer`, `EgaroucidPlayer`,
     `CppPVSPlayer`, or an anchor checkpoint, with optional parallel worker execution).

Includes Spall (1998) decaying `(a_k, c_k)` schedules, parameter clamping, Polyak-Ruppert running
averages, convergence telemetry, and crash-proof atomic JSON checkpointing & resume.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..game.xot import XOTOpening, generate_balanced_xot_openings, load_xot_file
from .edax_bridge import OthelloPlayer, play_paired_xot_match
from .fast_hybrid_search import FastCppPUCTPlayer, FastHybridConfig, has_cpp_tree
from .mcts import BatchedPUCTPlayer, MCTSConfig


@dataclass
class SPSAParams:
    """Tunable search hyperparameter vector (active C++20 PUCT params + optional Python MPC)."""

    c_puct: float = 1.50
    fpu_reduction: float = 0.25
    score_weight: float = 0.12
    mpc_z: float = 2.00

    def to_vector(self) -> np.ndarray:
        return np.array(
            [self.c_puct, self.fpu_reduction, self.score_weight, self.mpc_z],
            dtype=np.float64,
        )

    @classmethod
    def from_vector(cls, vec: Sequence[float] | np.ndarray) -> SPSAParams:
        return cls(
            c_puct=float(vec[0]),
            fpu_reduction=float(vec[1]),
            score_weight=float(vec[2]),
            mpc_z=float(vec[3]) if len(vec) >= 4 else 2.00,
        )

    def to_dict(self, active_params: Optional[Sequence[str]] = None) -> dict[str, float]:
        full = {
            "c_puct": round(float(self.c_puct), 5),
            "fpu_reduction": round(float(self.fpu_reduction), 5),
            "score_weight": round(float(self.score_weight), 5),
            "mpc_z": round(float(self.mpc_z), 5),
        }
        if active_params is None:
            return full
        return {k: full[k] for k in active_params if k in full}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SPSAParams:
        return cls(
            c_puct=float(data.get("c_puct", 1.50)),
            fpu_reduction=float(data.get("fpu_reduction", 0.25)),
            score_weight=float(data.get("score_weight", 0.12)),
            mpc_z=float(data.get("mpc_z", 2.00)),
        )


DEFAULT_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "c_puct": (0.50, 4.00),
    "fpu_reduction": (0.00, 0.80),
    "score_weight": (0.00, 0.50),
    "mpc_z": (0.80, 4.00),
}

# Natural per-parameter perturbation amplitudes matching Othello search sensitivity
DEFAULT_PARAM_SCALES: dict[str, float] = {
    "c_puct": 0.20,
    "fpu_reduction": 0.06,
    "score_weight": 0.05,
    "mpc_z": 0.25,
}

_PARAM_NAMES = ("c_puct", "fpu_reduction", "score_weight", "mpc_z")
DEFAULT_ACTIVE_PARAMS: tuple[str, ...] = ("c_puct", "fpu_reduction", "score_weight")


@dataclass
class SPSAConfig:
    """Configuration for Spall SPSA search hyperparameter optimization."""

    num_iterations: int = 40
    openings_per_iter: int = 16       # 32 paired games per match evaluation
    a0: float = 0.25                  # Initial dimensionless ascent step (scaled by param_scales)
    c0: float = 1.00                  # Initial perturbation scale multiplier
    alpha: float = 0.602              # Spall step-size decay exponent
    gamma: float = 0.101              # Spall perturbation decay exponent
    stability_A: Optional[float] = None  # Defaults to 0.1 * num_iterations
    max_step_frac: float = 0.50       # Max update per iter in units of param_scales
    disc_blend: float = 0.15          # Smooth disc-diff tie-breaker weight in objective
    polyak_start_frac: float = 0.25   # Start Polyak-Ruppert averaging after 25% burn-in
    num_workers: int = 1              # >1 evaluates theta+ & theta- matches concurrently
    # Focus SPSA strictly on active C++20 PUCT params (drops dead `mpc_z` random-walk variance!)
    active_params: tuple[str, ...] = DEFAULT_ACTIVE_PARAMS
    bounds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_PARAM_BOUNDS)
    )
    scales: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_PARAM_SCALES))
    xot_file: Optional[str] = None
    checkpoint_path: Optional[str] = None
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["active_params"] = list(self.active_params)
        d["bounds"] = {k: [float(v[0]), float(v[1])] for k, v in self.bounds.items()}
        return d


@dataclass
class SPSAResult:
    """Final output & trajectory of an SPSA tuning run."""

    initial_params: SPSAParams
    final_params: SPSAParams
    polyak_params: SPSAParams
    best_params: SPSAParams
    best_objective: float
    iterations_completed: int
    elapsed_sec: float
    active_params: tuple[str, ...] = DEFAULT_ACTIVE_PARAMS
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_params": list(self.active_params),
            "initial_params": self.initial_params.to_dict(self.active_params),
            "final_params": self.final_params.to_dict(self.active_params),
            "polyak_params": self.polyak_params.to_dict(self.active_params),
            "best_params": self.best_params.to_dict(self.active_params),
            "best_objective": round(float(self.best_objective), 5),
            "iterations_completed": int(self.iterations_completed),
            "elapsed_sec": round(float(self.elapsed_sec), 3),
            "history": self.history,
        }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


def _close_player_if_needed(player: Any) -> None:
    close_fn = getattr(player, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def make_default_puct_factory(
    model: nn.Module,
    device: str | torch.device = "auto",
    num_simulations: int = 128,
    batch_leaves: int = 32,
    exact_root_empties: int = 16,
    exact_leaf_empties: int = 12,
    use_cpp_tree: bool = True,
    use_cuda_graph: bool = True,
    use_triton_opt: bool = True,
    use_amp: bool = True,
    base_name: str = "SPSA-PUCT",
) -> Callable[[SPSAParams, int], OthelloPlayer]:
    """Build a standard `player_factory(params, seed)` mapping `SPSAParams` to a PUCT player."""
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if str(device) == "auto"
        else torch.device(device)
    )

    def _factory(params: SPSAParams, seed: int) -> OthelloPlayer:
        name = f"{base_name}(cp={params.c_puct:.2f},fpu={params.fpu_reduction:.2f},sw={params.score_weight:.2f})"
        if use_cpp_tree and has_cpp_tree():
            eff_root = max(0, int(exact_root_empties))
            eff_leaf = min(max(0, int(exact_leaf_empties)), eff_root) if eff_root > 0 else 0
            fcfg = FastHybridConfig(
                num_simulations=num_simulations,
                batch_leaves=batch_leaves,
                c_puct=params.c_puct,
                fpu_reduction=params.fpu_reduction,
                score_weight=params.score_weight,
                exact_root_empties=eff_root,
                exact_leaf_empties=eff_leaf,
                use_amp=use_amp,
                use_cuda_graph=use_cuda_graph,
                use_triton_opt=use_triton_opt,
            )
            return FastCppPUCTPlayer(model=model, config=fcfg, name=name, device=dev, seed=seed)

        mcfg = MCTSConfig(
            num_simulations=num_simulations,
            batch_leaves=batch_leaves,
            c_puct=params.c_puct,
            fpu_reduction=params.fpu_reduction,
            score_weight=params.score_weight,
            mpc_margin=max(0.5, params.mpc_z * 2.5),
            exact_endgame_empties=exact_root_empties,
            use_amp=use_amp,
        )
        return BatchedPUCTPlayer(model=model, config=mcfg, name=name, device=dev, seed=seed)

    return _factory


class SPSASearchTuner:
    """Simultaneous Perturbation Stochastic Approximation tuner for Othello search parameters."""

    def __init__(
        self,
        player_factory: Callable[[SPSAParams, int], OthelloPlayer],
        initial_params: Optional[SPSAParams] = None,
        config: Optional[SPSAConfig] = None,
        opponent_factory: Optional[Callable[[int], OthelloPlayer]] = None,
    ) -> None:
        self.player_factory = player_factory
        self.initial_params = initial_params or SPSAParams()
        self.cfg = config or SPSAConfig()
        self.opponent_factory = opponent_factory

        self._lo = np.array([self.cfg.bounds[k][0] for k in _PARAM_NAMES], dtype=np.float64)
        self._hi = np.array([self.cfg.bounds[k][1] for k in _PARAM_NAMES], dtype=np.float64)
        self._scales = np.array([self.cfg.scales[k] for k in _PARAM_NAMES], dtype=np.float64)
        self._active_params = tuple(k for k in self.cfg.active_params if k in _PARAM_NAMES)
        if not self._active_params:
            raise ValueError(f"active_params must contain at least one valid parameter from {_PARAM_NAMES}")
        self._active_mask = np.array([k in self._active_params for k in _PARAM_NAMES], dtype=bool)
        if np.any(self._lo >= self._hi):
            raise ValueError(f"Invalid SPSA bounds: {self.cfg.bounds}")

    def _clamp(self, vec: np.ndarray) -> np.ndarray:
        return np.clip(vec, self._lo, self._hi)

    def _objective_from_match(self, score_rate: float, avg_disc_diff: float) -> float:
        return float(score_rate + self.cfg.disc_blend * math.tanh(avg_disc_diff / 16.0))

    def _sample_iter_openings(self, iter_idx: int, loaded_pool: Optional[list[XOTOpening]]) -> list[XOTOpening]:
        n_op = max(1, int(self.cfg.openings_per_iter))
        op_seed = int(self.cfg.seed) + 10_007 * (iter_idx + 1)
        if loaded_pool is not None:
            rng = np.random.default_rng(op_seed)
            if len(loaded_pool) >= n_op:
                idxs = rng.choice(len(loaded_pool), size=n_op, replace=False)
                return [loaded_pool[int(i)] for i in idxs]
            return [loaded_pool[int(rng.integers(0, len(loaded_pool)))] for _ in range(n_op)]

        ops = generate_balanced_xot_openings(
            num_openings=n_op, ply=8, seed=op_seed, eval_depth=2, max_abs_eval=3.5
        )
        if len(ops) < n_op:
            ops.extend(
                generate_balanced_xot_openings(
                    num_openings=n_op - len(ops), ply=8, seed=op_seed + 5000, eval_depth=0
                )
            )
        return ops

    def _eval_against_opponent(
        self,
        params: SPSAParams,
        openings: Sequence[XOTOpening],
        seed: int,
    ) -> tuple[float, dict[str, Any]]:
        assert self.opponent_factory is not None
        player = self.player_factory(params, seed)
        opp = self.opponent_factory(seed + 100)
        try:
            res = play_paired_xot_match(player, opp, openings=openings, seed=seed, verbose=False)
        finally:
            _close_player_if_needed(player)
            _close_player_if_needed(opp)
        obj = self._objective_from_match(res.score_rate_a, res.avg_disc_diff_a)
        return obj, res.to_dict(include_games=False)

    def _eval_pair_difference(
        self,
        p_plus: SPSAParams,
        p_minus: SPSAParams,
        openings: Sequence[XOTOpening],
        iter_idx: int,
    ) -> tuple[float, float, float, dict[str, Any]]:
        """Evaluate `(obj_plus, obj_minus, delta_obj, match_details)` on identical openings."""
        iter_seed = int(self.cfg.seed) + 1000 * (iter_idx + 1)

        if self.opponent_factory is None:
            # Direct Head-to-Head: theta+ vs theta- (half the games, zero opponent bias!)
            pl_plus = self.player_factory(p_plus, iter_seed + 1)
            pl_minus = self.player_factory(p_minus, iter_seed + 2)
            try:
                res = play_paired_xot_match(
                    pl_plus, pl_minus, openings=openings, seed=iter_seed, verbose=False
                )
            finally:
                _close_player_if_needed(pl_plus)
                _close_player_if_needed(pl_minus)

            obj_plus = self._objective_from_match(res.score_rate_a, res.avg_disc_diff_a)
            obj_minus = self._objective_from_match(1.0 - res.score_rate_a, -res.avg_disc_diff_a)
            delta = obj_plus - obj_minus
            return obj_plus, obj_minus, delta, {"mode": "head_to_head", "match": res.to_dict(include_games=False)}

        # External / Anchor Opponent with Common Random Numbers (identical openings!)
        if self.cfg.num_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f_plus = pool.submit(self._eval_against_opponent, p_plus, openings, iter_seed + 1)
                f_minus = pool.submit(self._eval_against_opponent, p_minus, openings, iter_seed + 2)
                obj_plus, m_plus = f_plus.result()
                obj_minus, m_minus = f_minus.result()
        else:
            obj_plus, m_plus = self._eval_against_opponent(p_plus, openings, iter_seed + 1)
            obj_minus, m_minus = self._eval_against_opponent(p_minus, openings, iter_seed + 2)

        return (
            obj_plus,
            obj_minus,
            obj_plus - obj_minus,
            {"mode": "vs_opponent", "plus_match": m_plus, "minus_match": m_minus},
        )

    def tune(self, verbose: bool = True, resume: bool = False) -> SPSAResult:
        """Run SPSA optimization loop with atomic JSON checkpointing after every iteration."""
        t0 = time.perf_counter()
        c = self.cfg
        rng = np.random.default_rng(c.seed)
        A = float(c.stability_A) if c.stability_A is not None else max(1.0, 0.1 * float(c.num_iterations))

        loaded_pool = load_xot_file(c.xot_file) if c.xot_file is not None else None

        theta = self._clamp(self.initial_params.to_vector())
        best_theta = theta.copy()
        best_obj = -1e9
        history: list[dict[str, Any]] = []
        start_iter = 0

        polyak_sum = np.zeros_like(theta)
        polyak_count = 0
        polyak_start = int(math.floor(c.num_iterations * c.polyak_start_frac))

        ckpt_path = Path(c.checkpoint_path) if c.checkpoint_path is not None else None
        if resume and ckpt_path is not None and ckpt_path.exists():
            with open(ckpt_path, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
            history = list(saved.get("history", []))
            start_iter = len(history)
            if "current_params" in saved:
                theta = self._clamp(SPSAParams.from_dict(saved["current_params"]).to_vector())
            if "best_params" in saved:
                best_theta = self._clamp(SPSAParams.from_dict(saved["best_params"]).to_vector())
            best_obj = float(saved.get("best_objective", -1e9))
            # Advance RNG deterministically past resumed iterations
            n_act_dim = int(self._active_mask.sum())
            for _ in range(start_iter):
                rng.choice((-1.0, 1.0), size=n_act_dim)

        n_act_dim = int(self._active_mask.sum())
        for k in range(start_iter, c.num_iterations):
            ck_scalar = float(c.c0) / ((k + 1.0) ** float(c.gamma))
            ak_scalar = float(c.a0) / ((k + 1.0 + A) ** float(c.alpha))

            # Simultaneous Rademacher perturbation strictly over active parameters!
            delta_dir = np.zeros(len(_PARAM_NAMES), dtype=np.float64)
            delta_dir[self._active_mask] = rng.choice((-1.0, 1.0), size=n_act_dim)
            c_vec = ck_scalar * self._scales

            theta_plus = self._clamp(theta + c_vec * delta_dir)
            theta_minus = self._clamp(theta - c_vec * delta_dir)
            p_plus = SPSAParams.from_vector(theta_plus)
            p_minus = SPSAParams.from_vector(theta_minus)

            openings = self._sample_iter_openings(k, loaded_pool)
            obj_plus, obj_minus, delta_obj, details = self._eval_pair_difference(
                p_plus, p_minus, openings, k
            )

            # Dimensionless SPSA gradient estimate & clipped ascent step (inactive params stay frozen)
            g_hat = (delta_obj / max(1e-6, 2.0 * ck_scalar)) * delta_dir
            raw_step = ak_scalar * g_hat
            clipped_step = np.clip(raw_step, -c.max_step_frac, c.max_step_frac) * self._scales
            clipped_step[~self._active_mask] = 0.0
            theta = self._clamp(theta + clipped_step)

            if obj_plus >= obj_minus and obj_plus > best_obj:
                best_obj = obj_plus
                best_theta = theta_plus.copy()
            elif obj_minus > obj_plus and obj_minus > best_obj:
                best_obj = obj_minus
                best_theta = theta_minus.copy()

            if k >= polyak_start:
                polyak_sum += theta
                polyak_count += 1
            polyak_vec = (polyak_sum / float(polyak_count)) if polyak_count > 0 else theta.copy()

            cur_p = SPSAParams.from_vector(theta)
            entry = {
                "iter": k + 1,
                "a_k": round(ak_scalar, 5),
                "c_k": round(ck_scalar, 5),
                "delta_dir": [int(x) for x in delta_dir[self._active_mask].tolist()],
                "obj_plus": round(obj_plus, 5),
                "obj_minus": round(obj_minus, 5),
                "delta_obj": round(delta_obj, 5),
                "params": cur_p.to_dict(self._active_params),
                "polyak_params": SPSAParams.from_vector(polyak_vec).to_dict(self._active_params),
                "details": details,
            }
            history.append(entry)

            if verbose:
                p_str = " ".join(f"{name}={getattr(cur_p, name):.3f}" for name in self._active_params)
                print(
                    f"[SPSA] iter {k + 1:02d}/{c.num_iterations:02d} | "
                    f"dObj={delta_obj:+.4f} (y+={obj_plus:.3f}, y-={obj_minus:.3f}) | {p_str}"
                )

            if ckpt_path is not None:
                _atomic_write_json(
                    ckpt_path,
                    {
                        "config": c.to_dict(),
                        "active_params": list(self._active_params),
                        "initial_params": self.initial_params.to_dict(self._active_params),
                        "current_params": cur_p.to_dict(self._active_params),
                        "polyak_params": SPSAParams.from_vector(polyak_vec).to_dict(self._active_params),
                        "best_params": SPSAParams.from_vector(best_theta).to_dict(self._active_params),
                        "best_objective": round(float(best_obj), 5),
                        "iterations_completed": len(history),
                        "history": history,
                    },
                )

        final_polyak = (polyak_sum / float(polyak_count)) if polyak_count > 0 else theta.copy()
        return SPSAResult(
            initial_params=self.initial_params,
            final_params=SPSAParams.from_vector(theta),
            polyak_params=SPSAParams.from_vector(final_polyak),
            best_params=SPSAParams.from_vector(best_theta),
            best_objective=float(best_obj if best_obj > -1e8 else 0.0),
            iterations_completed=len(history),
            elapsed_sec=time.perf_counter() - t0,
            active_params=self._active_params,
            history=history,
        )
