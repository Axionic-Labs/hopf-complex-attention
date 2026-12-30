"""Data-Driven Adaptive Keldysh-MPC & PUCT Calibration (`PhaseResidualCalibrator` & `MetaSearchPolicy`).

Replaces hand-tuned Multi-ProbCut margins and static PUCT constants with statistically calibrated
phase- & criticality-conditioned policies measured directly from validation residuals:
- `PhaseResidualCalibrator`: runs ONE single batched validation pass over any `HopfOutput`-producing
  model (`HopfOthelloNet`, `HopfV5SpinorNet`, `IsoFlopResNet`, `VanillaRoPETransformer`) to measure
  empirical per-stage, per-phase-bucket residual standard deviation `sigma(k, empties)` and
  hard-25% Z2 soliton surprise.
- `MetaSearchPolicy`: outputs statistically calibrated `mpc_stage(empties)`,
  `mpc_margin(empties) = z_alpha * sigma(k, empties)`, criticality-modulated `c_puct(empties, criticality)`,
  and move-budget-aware `exact_endgame_threshold(ms_per_move)` grounded in measured C++20 endgame
  solver speeds (`14e=3ms, 16e=23ms, 18e=238ms, 20e=613ms`).
- Fully serializable to/from JSON (`save()` / `load()`).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data.dataset import OthelloBatchCollator, OthelloPositionDataset

# Default 6 Othello phase buckets covering [0..60] empties:
# [0..10], [11..20], [21..30], [31..40], [41..50], [51..60]
DEFAULT_PHASE_BUCKETS: tuple[tuple[int, int], ...] = (
    (0, 10),
    (11, 20),
    (21, 30),
    (31, 40),
    (41, 50),
    (51, 60),
)

# Measured C++20 exact endgame solver latency anchors (ms) on local CPU:
# 14e=3ms, 16e=23ms, 18e=238ms, 20e=613ms (+ log-linear extrapolation for 10e..24e)
DEFAULT_ENDGAME_SOLVE_MS: dict[int, float] = {
    10: 0.15,
    12: 0.60,
    14: 3.0,
    16: 23.0,
    18: 238.0,
    20: 613.0,
    22: 2400.0,
    24: 9500.0,
}


@dataclass
class SearchDecision:
    """Unified adaptive search control decision for a single board state."""

    empties: int
    phase_bucket: str
    mpc_stage: int
    mpc_margin: float
    expected_sigma: float
    c_puct: float
    criticality: float
    exact_endgame_threshold: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _interpolate_endgame_ms(
    empties: int,
    anchors: dict[int, float],
) -> float:
    """Log-linear interpolation/extrapolation of C++20 exact endgame latency (ms)."""
    if empties <= 0:
        return 0.0
    keys = sorted(anchors.keys())
    if empties in anchors:
        return float(anchors[empties])
    if empties < keys[0]:
        k0, k1 = keys[0], keys[1]
        log_slope = (math.log(anchors[k1]) - math.log(anchors[k0])) / float(k1 - k0)
        return float(math.exp(math.log(anchors[k0]) + log_slope * float(empties - k0)))
    if empties > keys[-1]:
        k0, k1 = keys[-2], keys[-1]
        log_slope = (math.log(anchors[k1]) - math.log(anchors[k0])) / float(k1 - k0)
        return float(math.exp(math.log(anchors[k1]) + log_slope * float(empties - k1)))

    # Bracket empties between adjacent anchor keys
    for i in range(len(keys) - 1):
        k0, k1 = keys[i], keys[i + 1]
        if k0 < empties < k1:
            t = float(empties - k0) / float(k1 - k0)
            log_v = (1.0 - t) * math.log(anchors[k0]) + t * math.log(anchors[k1])
            return float(math.exp(log_v))
    return float(anchors[keys[-1]])


@dataclass
class MetaSearchPolicy:
    """Calibrated phase- & criticality-conditioned search policy (JSON-serializable).

    Key calibration tables have shape `[num_stages][num_phase_buckets]`:
    - `sigma_mpc`: monotonic non-increasing stage-to-final Keldysh residual std (discs),
      strictly positive for every `(stage, bucket)`.
    - `sigma_true`: empirical stage-to-ground-truth residual std (discs).
    - `stage_mae`: empirical stage-to-ground-truth MAE (discs).
    - `hard25_soliton_surprise`: RMS `|v_final - v_laminar|` on hardest-25% boards per phase bucket.
    """

    model_name: str
    num_stages: int
    phase_buckets: list[list[int]]               # [[lo, hi], ...]
    bucket_counts: list[int]                     # validation boards per bucket
    sigma_mpc: list[list[float]]                 # [num_stages][num_buckets], strictly > 0
    sigma_true: list[list[float]]                # [num_stages][num_buckets], strictly > 0
    stage_mae: list[list[float]]                 # [num_stages][num_buckets]
    global_sigma_mpc: list[float]                # [num_stages]
    global_sigma_true: list[float]               # [num_stages]
    hard25_laminar_mae: list[float]              # [num_buckets]
    hard25_final_mae: list[float]                # [num_buckets]
    hard25_soliton_lift: list[float]             # [num_buckets]
    hard25_soliton_surprise: list[float]         # [num_buckets]
    z2_gate_p75: list[float]                     # [num_buckets]
    z2_gate_hard25_mean: list[float]             # [num_buckets]
    global_hard25_soliton_surprise: float = 0.0
    global_hard25_soliton_lift: float = 0.0

    # Statistical Keldysh-MPC control parameters
    z_alpha: float = 2.0                         # ~97.7% one-sided statistical safety bound
    max_useful_margin: float = 8.0               # Prefer deeper stage if shallow margin > this
    criticality_margin_boost: float = 0.35       # Extra margin fraction on high-criticality nodes

    # Adaptive PUCT exploration parameters
    c_puct_base: float = 1.5
    c_puct_min: float = 0.85
    c_puct_max: float = 3.0
    c_puct_crit_gain: float = 0.40

    # C++20 exact endgame solver latency curve & budget safety headroom
    endgame_solve_ms: dict[int, float] = field(
        default_factory=lambda: dict(DEFAULT_ENDGAME_SOLVE_MS)
    )
    endgame_budget_safety: float = 0.75
    min_endgame_empties: int = 10
    max_endgame_empties: int = 24
    metadata: dict[str, Any] = field(default_factory=dict)

    def _bucket_index(self, empties: int) -> int:
        e = int(empties)
        for idx, (lo, hi) in enumerate(self.phase_buckets):
            if lo <= e <= hi:
                return idx
        if e < self.phase_buckets[0][0]:
            return 0
        return len(self.phase_buckets) - 1

    def _clamp_stage(self, stage: int) -> int:
        return max(0, min(int(stage), self.num_stages - 1))

    def phase_bucket_label(self, empties: int) -> str:
        lo, hi = self.phase_buckets[self._bucket_index(empties)]
        return f"{lo:02d}-{hi:02d}e"

    def sigma(self, stage: int, empties: int) -> float:
        """Return calibrated positive Keldysh-MPC residual std `sigma(stage, empties)` (discs)."""
        k = self._clamp_stage(stage)
        b = self._bucket_index(empties)
        return float(self.sigma_mpc[k][b])

    def sigma_vs_target(self, stage: int, empties: int) -> float:
        """Return calibrated positive stage-vs-ground-truth residual std (discs)."""
        k = self._clamp_stage(stage)
        b = self._bucket_index(empties)
        return float(self.sigma_true[k][b])

    def mpc_stage(self, empties: int) -> int:
        """Select the optimal Keldysh early-exit screening stage for `empties`.

        Avoids blind stage-0/1 over-pruning by selecting the earliest true Keldysh stage `k >= 1`
        whose statistical margin `z_alpha * sigma(k, empties)` is tight enough to prune safely.
        """
        if self.num_stages <= 1:
            return 0
        max_early = self.num_stages - 2  # Strictly earlier than final output stage
        if max_early <= 0:
            return 0

        b = self._bucket_index(empties)
        for k in range(1, max_early + 1):
            sk = float(self.sigma_mpc[k][b])
            margin_k = self.z_alpha * sk
            if margin_k <= self.max_useful_margin:
                return k
        return max_early

    def compute_criticality(
        self,
        empties: int,
        stage_uncertainty: float = 0.0,
        z2_gate: float = 0.0,
    ) -> float:
        """Normalize `(stage_uncertainty, z2_gate)` into a dimensionless tactical criticality score."""
        b = self._bucket_index(empties)
        k_ref = self.mpc_stage(empties)
        sig_ref = max(0.25, float(self.sigma_mpc[k_ref][b]))
        norm_unc = max(0.0, float(stage_uncertainty)) / sig_ref

        gate_p75 = max(0.10, float(self.z2_gate_p75[b]))
        norm_gate = max(0.0, float(z2_gate)) / gate_p75
        # Smoothly cap combined criticality in [0.0, 2.0]
        return float(min(2.0, 0.5 * norm_unc + 0.5 * norm_gate))

    def mpc_margin(
        self,
        empties: int,
        stage: Optional[int] = None,
        stage_uncertainty: float = 0.0,
        z2_gate: float = 0.0,
    ) -> float:
        """Compute statistically calibrated Keldysh-MPC pruning margin `z_alpha * sigma(k, empties)`.

        When `stage_uncertainty > 0` or `z2_gate > 0`, widens the margin proportionally to guard
        tactical soliton positions against false cutoffs.
        """
        k = self.mpc_stage(empties) if stage is None else self._clamp_stage(stage)
        base_margin = float(self.z_alpha) * self.sigma(k, empties)
        if stage_uncertainty <= 0.0 and z2_gate <= 0.0:
            return base_margin
        crit = self.compute_criticality(empties, stage_uncertainty=stage_uncertainty, z2_gate=z2_gate)
        return float(base_margin * (1.0 + self.criticality_margin_boost * min(1.5, crit)))

    def c_puct(
        self,
        empties: int,
        criticality: float = 0.0,
        stage_uncertainty: float = 0.0,
        z2_gate: float = 0.0,
    ) -> float:
        """Phase- & criticality-conditioned PUCT exploration constant.

        Higher exploration on critical midgame tactical forks (`empties ~ 20..42`),
        sharper exploitation in quiet or late-endgame positions.
        """
        e = float(max(0, min(60, int(empties))))
        # Smooth midgame tactical peak centered around 32 empties
        phase_factor = 0.80 + 0.35 * math.exp(-0.5 * ((e - 32.0) / 12.0) ** 2)

        eff_crit = max(0.0, float(criticality))
        if stage_uncertainty > 0.0 or z2_gate > 0.0:
            eff_crit = max(
                eff_crit,
                self.compute_criticality(empties, stage_uncertainty=stage_uncertainty, z2_gate=z2_gate),
            )

        val = self.c_puct_base * phase_factor * (1.0 + self.c_puct_crit_gain * min(1.5, eff_crit))
        return float(max(self.c_puct_min, min(self.c_puct_max, val)))

    def exact_endgame_threshold(self, ms_per_move: float) -> int:
        """Auto-select C++20 exact endgame solver handoff threshold from target move budget (ms)."""
        if ms_per_move <= 0.0:
            return 0
        safe_budget = float(ms_per_move) * float(self.endgame_budget_safety)
        anchors = {int(k): float(v) for k, v in self.endgame_solve_ms.items()}

        chosen = 0
        for empties in range(self.min_endgame_empties, self.max_endgame_empties + 1):
            est_ms = _interpolate_endgame_ms(empties, anchors)
            if est_ms <= safe_budget:
                chosen = empties
            else:
                break
        return chosen

    def decide(
        self,
        empties: int,
        stage_uncertainty: float = 0.0,
        z2_gate: float = 0.0,
        ms_per_move: Optional[float] = None,
    ) -> SearchDecision:
        """Compute complete calibrated search parameters for a board state."""
        stage = self.mpc_stage(empties)
        sig = self.sigma(stage, empties)
        crit = self.compute_criticality(empties, stage_uncertainty=stage_uncertainty, z2_gate=z2_gate)
        margin = self.mpc_margin(
            empties, stage=stage, stage_uncertainty=stage_uncertainty, z2_gate=z2_gate
        )
        cpuct = self.c_puct(
            empties, criticality=crit, stage_uncertainty=stage_uncertainty, z2_gate=z2_gate
        )
        eg_thresh = (
            self.exact_endgame_threshold(ms_per_move) if ms_per_move is not None else None
        )
        return SearchDecision(
            empties=int(empties),
            phase_bucket=self.phase_bucket_label(empties),
            mpc_stage=stage,
            mpc_margin=round(margin, 4),
            expected_sigma=round(sig, 4),
            c_puct=round(cpuct, 4),
            criticality=round(crit, 4),
            exact_endgame_threshold=eg_thresh,
        )

    def format_calibration_table(self) -> str:
        """Format a crisp human-readable phase × stage sigma(k, empties) calibration table."""
        stage_cols = " | ".join(f"sig_s{k:>1d}" for k in range(self.num_stages))
        header = (
            f"{'Phase':<8} | {'N':>5} | {stage_cols} | "
            f"{'k*':>2} | {'Margin':>6} | {'H25_Surp':>8} | {'H25_Lift':>8} | {'c_puct(q/c)':>11}"
        )
        sep = "-" * len(header)
        lines = [
            f"MetaSearchPolicy Calibration Table ({self.model_name}, z_alpha={self.z_alpha:.2f}):",
            sep,
            header,
            sep,
        ]
        for b, (lo, hi) in enumerate(self.phase_buckets):
            mid_e = (lo + hi) // 2
            sig_vals = " | ".join(f"{self.sigma_mpc[k][b]:>6.3f}" for k in range(self.num_stages))
            k_star = self.mpc_stage(mid_e)
            marg = self.mpc_margin(mid_e, stage=k_star)
            cp_q = self.c_puct(mid_e, criticality=0.0)
            cp_c = self.c_puct(mid_e, criticality=1.0)
            lines.append(
                f"{lo:02d}-{hi:02d}e  | {self.bucket_counts[b]:>5d} | {sig_vals} | "
                f"{k_star:>2d} | {marg:>6.2f} | {self.hard25_soliton_surprise[b]:>8.3f} | "
                f"{self.hard25_soliton_lift[b]:>+8.3f} | {cp_q:4.2f} / {cp_c:4.2f}"
            )
        lines.append(sep)
        eg_line = ", ".join(
            f"{ms}ms->{self.exact_endgame_threshold(ms)}e"
            for ms in (50, 250, 1000)
        )
        lines.append(
            f"Global hard-25% soliton surprise={self.global_hard25_soliton_surprise:.3f}d "
            f"(lift={self.global_hard25_soliton_lift:+.3f}d) | Exact endgame thresholds: {eg_line}"
        )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Ensure JSON object keys are strings for endgame_solve_ms
        d["endgame_solve_ms"] = {str(k): float(v) for k, v in self.endgame_solve_ms.items()}
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MetaSearchPolicy:
        raw = dict(data)
        if "endgame_solve_ms" in raw:
            raw["endgame_solve_ms"] = {
                int(k): float(v) for k, v in raw["endgame_solve_ms"].items()
            }
        return cls(**raw)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
        return out

    @classmethod
    def load(cls, path: str | Path) -> MetaSearchPolicy:
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


class PhaseResidualCalibrator:
    """Single-pass batched validation residual calibrator producing a `MetaSearchPolicy`.

    Works uniformly on `HopfOthelloNet`, `HopfV5SpinorNet` (or any multi-stage model returning
    `HopfOutput`), `IsoFlopResNet`, and `VanillaRoPETransformer`.
    """

    def __init__(
        self,
        phase_buckets: Sequence[tuple[int, int]] = DEFAULT_PHASE_BUCKETS,
        z_alpha: float = 2.0,
        shrinkage_prior_n: float = 10.0,
        min_sigma: float = 0.25,
        endgame_solve_ms: Optional[dict[int, float]] = None,
        use_amp: bool = True,
    ) -> None:
        self.phase_buckets = [tuple(b) for b in phase_buckets]
        self.z_alpha = float(z_alpha)
        self.shrinkage_prior_n = float(shrinkage_prior_n)
        self.min_sigma = float(min_sigma)
        self.endgame_solve_ms = (
            dict(endgame_solve_ms) if endgame_solve_ms is not None else dict(DEFAULT_ENDGAME_SOLVE_MS)
        )
        self.use_amp = bool(use_amp)

    def _shrunk_rms(
        self,
        residuals: np.ndarray,
        global_rms: float,
        floor: float,
    ) -> float:
        n = int(residuals.size)
        if n == 0:
            return float(max(floor, global_rms))
        var_local = float(np.mean(residuals.astype(np.float64) ** 2))
        n0 = self.shrinkage_prior_n
        shrunk = math.sqrt((n * var_local + n0 * (global_rms ** 2)) / (n + n0))
        return float(max(floor, shrunk))

    def calibrate(
        self,
        model: nn.Module,
        val_dataset: OthelloPositionDataset,
        device: Optional[str | torch.device] = None,
        batch_size: int = 256,
        model_name: Optional[str] = None,
    ) -> MetaSearchPolicy:
        """Run one batched validation pass to build a statistically calibrated `MetaSearchPolicy`."""
        if len(val_dataset) == 0:
            raise ValueError("Cannot calibrate MetaSearchPolicy on an empty validation dataset.")

        if device is None:
            try:
                dev = next(model.parameters()).device
            except StopIteration:
                dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device)

        amp_enabled = bool(self.use_amp) and (dev.type == "cuda")
        amp_dtype = (
            torch.bfloat16
            if (amp_enabled and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        non_blocking = dev.type == "cuda"

        loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=OthelloBatchCollator(augment_d4=False),
            pin_memory=(dev.type == "cuda"),
        )

        was_training = model.training
        model.eval()

        empties_list: list[np.ndarray] = []
        target_list: list[np.ndarray] = []
        hardness_list: list[np.ndarray] = []
        final_list: list[np.ndarray] = []
        laminar_list: list[np.ndarray] = []
        gate_list: list[np.ndarray] = []
        stage_chunks: list[list[np.ndarray]] = []

        try:
            with torch.inference_mode():
                for batch in loader:
                    x_sp = batch["spatial"].to(dev, non_blocking=non_blocking)
                    x_gl = batch["global"].to(dev, non_blocking=non_blocking)
                    with torch.amp.autocast(
                        device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled
                    ):
                        out = model(x_sp, x_gl)

                    emp = np.rint(batch["global"][:, 0].numpy() * 60.0).astype(np.int32)
                    empties_list.append(emp)
                    target_list.append(batch["disc_target"].numpy().astype(np.float32))
                    hardness_list.append(batch["hardness"].numpy().astype(np.float32))
                    final_list.append(out.disc_diff.detach().float().cpu().numpy().reshape(-1))
                    laminar_list.append(
                        out.laminar_disc_diff.detach().float().cpu().numpy().reshape(-1)
                    )
                    gate_list.append(out.gate_z2.detach().float().cpu().numpy().reshape(-1))

                    st_list = out.stage_disc_diffs
                    if not stage_chunks:
                        stage_chunks = [[] for _ in range(len(st_list))]
                    for k, st in enumerate(st_list):
                        stage_chunks[k].append(
                            st.detach().float().clamp(-64.0, 64.0).cpu().numpy().reshape(-1)
                        )
        finally:
            if was_training:
                model.train()

        empties = np.concatenate(empties_list)
        y_true = np.concatenate(target_list)
        hardness = np.concatenate(hardness_list)
        v_final = np.concatenate(final_list)
        v_laminar = np.concatenate(laminar_list)
        gate_z2 = np.concatenate(gate_list)
        stage_preds = [np.concatenate(chunks) for chunks in stage_chunks]

        num_stages = len(stage_preds)
        num_buckets = len(self.phase_buckets)

        # Global stage statistics for Empirical Bayes shrinkage
        global_sigma_true: list[float] = []
        global_sigma_mpc_raw: list[float] = []
        for k in range(num_stages):
            err_true = stage_preds[k] - y_true
            g_true = max(self.min_sigma, float(math.sqrt(float(np.mean(err_true.astype(np.float64) ** 2)))))
            global_sigma_true.append(g_true)

            if num_stages == 1:
                g_mpc = g_true
            elif k < num_stages - 1:
                err_mpc = v_final - stage_preds[k]
                g_mpc = max(
                    self.min_sigma,
                    float(math.sqrt(float(np.mean(err_mpc.astype(np.float64) ** 2)))),
                )
            else:
                # Final stage has zero stage-to-final jump; use calibrated positive floor
                g_mpc = max(0.15, min(self.min_sigma, 0.25 * g_true))
            global_sigma_mpc_raw.append(g_mpc)

        # Enforce monotonic non-increasing global envelope across stages
        global_sigma_mpc = list(global_sigma_mpc_raw)
        for k in range(num_stages - 2, -1, -1):
            global_sigma_mpc[k] = max(global_sigma_mpc[k], global_sigma_mpc[k + 1])

        sigma_true = [[0.0] * num_buckets for _ in range(num_stages)]
        sigma_mpc = [[0.0] * num_buckets for _ in range(num_stages)]
        stage_mae = [[0.0] * num_buckets for _ in range(num_stages)]
        bucket_counts: list[int] = []

        # Hard-25% soliton surprise stats (global + per bucket)
        use_hardness = float(hardness.max()) > 1e-6
        global_score = hardness if use_hardness else np.abs(v_laminar - y_true)
        g_thr = float(np.percentile(global_score, 75.0))
        g_h25 = global_score >= g_thr
        g_lam_mae_h25 = float(np.abs(v_laminar[g_h25] - y_true[g_h25]).mean())
        g_fin_mae_h25 = float(np.abs(v_final[g_h25] - y_true[g_h25]).mean())
        g_sol_lift_h25 = g_lam_mae_h25 - g_fin_mae_h25
        g_sol_surp_h25 = float(
            math.sqrt(float(np.mean((v_final[g_h25] - v_laminar[g_h25]).astype(np.float64) ** 2)))
        )
        g_gate_p75 = float(np.percentile(gate_z2, 75.0))
        g_gate_h25 = float(gate_z2[g_h25].mean())

        hard25_lam_mae: list[float] = []
        hard25_fin_mae: list[float] = []
        hard25_lift: list[float] = []
        hard25_surp: list[float] = []
        z2_p75_list: list[float] = []
        z2_h25_list: list[float] = []

        for b, (lo, hi) in enumerate(self.phase_buckets):
            mask = (empties >= lo) & (empties <= hi)
            cnt = int(mask.sum())
            bucket_counts.append(cnt)

            for k in range(num_stages):
                err_t = (stage_preds[k][mask] - y_true[mask]) if cnt > 0 else np.empty((0,), dtype=np.float32)
                sigma_true[k][b] = self._shrunk_rms(err_t, global_sigma_true[k], self.min_sigma)
                stage_mae[k][b] = (
                    float(np.abs(err_t).mean())
                    if cnt > 0
                    else float(np.abs(stage_preds[k] - y_true).mean())
                )

                if num_stages == 1:
                    sigma_mpc[k][b] = sigma_true[k][b]
                elif k < num_stages - 1:
                    err_m = (
                        (v_final[mask] - stage_preds[k][mask])
                        if cnt > 0
                        else np.empty((0,), dtype=np.float32)
                    )
                    sigma_mpc[k][b] = self._shrunk_rms(err_m, global_sigma_mpc[k], self.min_sigma)
                else:
                    sigma_mpc[k][b] = max(0.15, min(self.min_sigma, 0.25 * sigma_true[k][b]))

            # Enforce strict monotonic non-increasing stage envelope inside every phase bucket
            for k in range(num_stages - 2, -1, -1):
                sigma_mpc[k][b] = max(sigma_mpc[k][b], sigma_mpc[k + 1][b])

            if cnt >= 4:
                b_score = hardness[mask] if use_hardness else np.abs(v_laminar[mask] - y_true[mask])
                b_thr = float(np.percentile(b_score, 75.0))
                b_h25 = b_score >= b_thr
                lam_b = v_laminar[mask][b_h25]
                fin_b = v_final[mask][b_h25]
                yt_b = y_true[mask][b_h25]
                l_mae = float(np.abs(lam_b - yt_b).mean())
                f_mae = float(np.abs(fin_b - yt_b).mean())
                surp = float(math.sqrt(float(np.mean((fin_b - lam_b).astype(np.float64) ** 2))))
                hard25_lam_mae.append(round(l_mae, 4))
                hard25_fin_mae.append(round(f_mae, 4))
                hard25_lift.append(round(l_mae - f_mae, 4))
                hard25_surp.append(round(surp, 4))
                z2_p75_list.append(round(float(np.percentile(gate_z2[mask], 75.0)), 4))
                z2_h25_list.append(round(float(gate_z2[mask][b_h25].mean()), 4))
            else:
                hard25_lam_mae.append(round(g_lam_mae_h25, 4))
                hard25_fin_mae.append(round(g_fin_mae_h25, 4))
                hard25_lift.append(round(g_sol_lift_h25, 4))
                hard25_surp.append(round(g_sol_surp_h25, 4))
                z2_p75_list.append(round(g_gate_p75, 4))
                z2_h25_list.append(round(g_gate_h25, 4))

        return MetaSearchPolicy(
            model_name=model_name or model.__class__.__name__,
            num_stages=num_stages,
            phase_buckets=[[int(lo), int(hi)] for lo, hi in self.phase_buckets],
            bucket_counts=bucket_counts,
            sigma_mpc=[[round(v, 5) for v in row] for row in sigma_mpc],
            sigma_true=[[round(v, 5) for v in row] for row in sigma_true],
            stage_mae=[[round(v, 5) for v in row] for row in stage_mae],
            global_sigma_mpc=[round(v, 5) for v in global_sigma_mpc],
            global_sigma_true=[round(v, 5) for v in global_sigma_true],
            hard25_laminar_mae=hard25_lam_mae,
            hard25_final_mae=hard25_fin_mae,
            hard25_soliton_lift=hard25_lift,
            hard25_soliton_surprise=hard25_surp,
            z2_gate_p75=z2_p75_list,
            z2_gate_hard25_mean=z2_h25_list,
            global_hard25_soliton_surprise=round(g_sol_surp_h25, 4),
            global_hard25_soliton_lift=round(g_sol_lift_h25, 4),
            z_alpha=self.z_alpha,
            endgame_solve_ms=dict(self.endgame_solve_ms),
            metadata={
                "val_positions": int(len(val_dataset)),
                "val_games": int(np.unique(val_dataset.game_id).size),
                "shrinkage_prior_n": self.shrinkage_prior_n,
                "min_sigma": self.min_sigma,
            },
        )
