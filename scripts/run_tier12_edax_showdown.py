#!/usr/bin/env python
"""Tier 1 & 2 Championship Evaluation Showdown: Equal-Sims H2H, Equal-Wall-Clock H2H & 3-Arch Edax Ladder.

Supports all three publication-grade evaluation modes for Heavy checkpoints (`HopfV5-Heavy`,
`VanillaRoPE-Heavy`, `IsoFlopResNet-Heavy`):
  - Mode A (`h2h_sims`): High-power 200-game paired XOT equal-sims head-to-head (`--sims 512`,
    `--exact-root 20`) with exact paired McNemar / sign tests + paired-opening bootstrap 95% Elo CI.
  - Mode B (`h2h_time`): Equal-wall-clock head-to-head (`--time-budget-ms 150`) that empirically
    calibrates each architecture's simulation count on the live device (optionally applying
    `optimize_hopf_v5_for_inference` from `othello_hopf.kernels.triton_hopf_v5` when available)
    so every player spends matched ms/move before running paired XOT matches.
  - Mode C (`edax_ladder`): Full 3-architecture Edax calibration ladder (`--edax-levels 5 8 10 12 15`)
    on identical unseen XOT openings against Edax 4.6/4.7 (or automatic `CppPVSPlayer` fallback
    when no Edax binary is available), printing a comparative Edax-Elo matrix.

Every completed match is persisted atomically to `--out` so overnight/Colab runs are crash-proof
and resumable via `--resume`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

# Allow direct invocation from repository root without editable install
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _gxx = shutil.which("g++")
    if _gxx:
        try:
            os.add_dll_directory(str(Path(_gxx).parent))
        except OSError:
            pass

from othello_hopf.game import bitboard as bb, has_cpp_core  # noqa: E402
from othello_hopf.game.xot import (  # noqa: E402
    XOTOpening,
    generate_balanced_xot_openings,
    load_xot_file,
)
from othello_hopf.models.hopf_v5 import HopfV5SpinorNet  # noqa: E402
from othello_hopf.search.edax_bridge import (  # noqa: E402
    CppPVSPlayer,
    EdaxPlayer,
    MatchResult,
    compute_elo_and_ci95,
    find_edax_binary,
    play_paired_xot_match,
)
from othello_hopf.search.fast_hybrid_search import (  # noqa: E402
    FastCppPUCTPlayer,
    FastHybridConfig,
    has_cpp_tree,
    load_model_checkpoint,
)
from othello_hopf.search.mcts import BatchedPUCTPlayer, MCTSConfig  # noqa: E402

try:
    from othello_hopf.kernels.triton_hopf_v5 import optimize_hopf_v5_for_inference
except Exception:  # pragma: no cover - optional Triton/CUDA optimization module
    optimize_hopf_v5_for_inference = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 1. Exact Paired McNemar / Sign Significance & Non-Parametric Bootstrap CI
# ---------------------------------------------------------------------------

def _score_to_elo(score_rate: float, eps: float) -> float:
    p = max(eps, min(1.0 - eps, float(score_rate)))
    val = -400.0 * math.log10(1.0 / p - 1.0)
    return 0.0 if val == 0.0 else val


def _exact_two_sided_binomial_p(k: int, n: int) -> float:
    """Exact two-sided binomial p-value for H0: p = 0.5 (stable via log-gamma)."""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    log2_n = n * math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    tail = 0.0
    for i in range(0, m + 1):
        log_pmf = lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2_n
        tail += math.exp(log_pmf)
    return float(min(1.0, 2.0 * tail))


@dataclass
class PairedSignificance:
    """Statistical significance summary for a paired XOT match."""

    num_openings: int
    total_games: int
    elo_diff_a: float
    analytical_elo_ci95: list[float]
    bootstrap_elo_ci95: list[float]
    bootstrap_disc_ci95: list[float]
    pair_wins_a: int
    pair_ties: int
    pair_losses_a: int
    mcnemar_chi2: float
    mcnemar_p_value: float
    exact_pair_sign_p_value: float
    significant_p05: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_paired_significance(
    game_disc_diffs_a: Sequence[int],
    n_boot: int = 4000,
    seed: int = 42,
) -> PairedSignificance:
    """Compute exact paired McNemar / sign p-value and paired-opening bootstrap 95% Elo CI.

    Expects `game_disc_diffs_a` ordered as `[g1_op0, g2_op0, g1_op1, g2_op1, ...]` from A's view.
    """
    diffs = np.asarray(game_disc_diffs_a, dtype=np.int32).reshape(-1)
    n_games = int(diffs.size)
    if n_games == 0 or n_games % 2 != 0:
        raise ValueError(f"Expected positive even number of paired games, got {n_games}")

    n_pairs = n_games // 2
    pair_diffs = diffs.reshape(n_pairs, 2)  # [K, 2]
    game_pts = np.where(pair_diffs > 0, 1.0, np.where(pair_diffs < 0, 0.0, 0.5))
    pair_scores = game_pts.mean(axis=1)  # in {0, 0.25, 0.5, 0.75, 1.0}

    wins_a = int(np.sum(diffs > 0))
    draws = int(np.sum(diffs == 0))
    losses_a = int(np.sum(diffs < 0))
    elo_diff, elo_lo, elo_hi = compute_elo_and_ci95(pair_scores.tolist(), wins_a, draws, losses_a)

    # Discordant opening pairs (pair_score > 0.5 vs < 0.5): exact McNemar / sign test
    pair_wins_a = int(np.sum(pair_scores > 0.5))
    pair_ties = int(np.sum(pair_scores == 0.5))
    pair_losses_a = int(np.sum(pair_scores < 0.5))
    n_disc = pair_wins_a + pair_losses_a
    if n_disc > 0:
        chi2 = (max(0.0, abs(pair_wins_a - pair_losses_a) - 1.0) ** 2) / float(n_disc)
        mcnemar_p = float(math.erfc(math.sqrt(chi2 / 2.0)))
        exact_p = _exact_two_sided_binomial_p(pair_wins_a, n_disc)
    else:
        chi2 = 0.0
        mcnemar_p = 1.0
        exact_p = 1.0

    # Paired-opening non-parametric bootstrap (resamples K opening pairs with replacement)
    rng = np.random.default_rng(seed)
    eps = 0.5 / float(n_games + 1)
    idx = rng.integers(0, n_pairs, size=(n_boot, n_pairs))
    boot_scores = pair_scores[idx].mean(axis=1)
    boot_discs = pair_diffs[idx].mean(axis=(1, 2))
    boot_elos = np.array([_score_to_elo(float(s), eps=eps) for s in boot_scores], dtype=np.float64)

    b_elo_lo, b_elo_hi = np.percentile(boot_elos, [2.5, 97.5])
    b_disc_lo, b_disc_hi = np.percentile(boot_discs, [2.5, 97.5])
    sig_05 = bool(exact_p < 0.05)

    return PairedSignificance(
        num_openings=n_pairs,
        total_games=n_games,
        elo_diff_a=round(float(elo_diff), 2),
        analytical_elo_ci95=[round(float(elo_lo), 2), round(float(elo_hi), 2)],
        bootstrap_elo_ci95=[round(float(b_elo_lo), 2), round(float(b_elo_hi), 2)],
        bootstrap_disc_ci95=[round(float(b_disc_lo), 3), round(float(b_disc_hi), 3)],
        pair_wins_a=pair_wins_a,
        pair_ties=pair_ties,
        pair_losses_a=pair_losses_a,
        mcnemar_chi2=round(float(chi2), 4),
        mcnemar_p_value=round(float(mcnemar_p), 6),
        exact_pair_sign_p_value=round(float(exact_p), 6),
        significant_p05=sig_05,
    )


# ---------------------------------------------------------------------------
# 2. Equal-Wall-Clock Simulation Calibrator (with optional Triton Optimization)
# ---------------------------------------------------------------------------

@dataclass
class WallClockCalibration:
    """Empirical wall-clock simulation budget calibration for one architecture."""

    model_name: str
    target_ms_per_move: float
    calibrated_sims: int
    measured_ms_per_move: float
    measured_sims_per_sec: float
    triton_optimized: bool
    batch_leaves: int
    pilot_timings_ms: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def solve_calibrated_sims(
    pilot_timings: Sequence[tuple[int, float]],
    target_ms: float,
    min_sims: int = 32,
    max_sims: int = 4096,
    step: int = 16,
) -> int:
    """Fit an affine latency model `T(S) = overhead + slope * S` to empirical `(sims, ms)` probes
    and solve cleanly for the aligned simulation count matching `target_ms`.
    """
    if target_ms <= 0.0:
        raise ValueError(f"target_ms must be > 0, got {target_ms}")
    valid = [(int(s), float(ms)) for s, ms in pilot_timings if s > 0 and ms > 0.0]
    if not valid:
        raise ValueError("pilot_timings must contain at least one positive (sims, ms) sample.")

    valid.sort(key=lambda x: x[0])
    if len(valid) == 1 or valid[0][0] == valid[-1][0]:
        s0, t0 = valid[0]
        raw_sims = float(s0) * (float(target_ms) / max(1e-6, t0))
    else:
        xs = np.array([v[0] for v in valid], dtype=np.float64)
        ys = np.array([v[1] for v in valid], dtype=np.float64)
        # Least-squares affine fit: y = a + b * x
        x_mean = float(xs.mean())
        y_mean = float(ys.mean())
        denom = float(np.sum((xs - x_mean) ** 2))
        slope = float(np.sum((xs - x_mean) * (ys - y_mean)) / denom) if denom > 0.0 else 0.0
        intercept = y_mean - slope * x_mean

        if slope <= 1e-6:
            # Degenerate flat timing: fall back to highest-sim ratio
            s_hi, t_hi = valid[-1]
            raw_sims = float(s_hi) * (float(target_ms) / max(1e-6, t_hi))
        elif intercept < 0.0 or intercept >= 0.85 * target_ms:
            # Guard against noisy negative or dominating intercept: pure through-origin slope
            slope_origin = float(np.sum(xs * ys) / np.sum(xs * xs))
            raw_sims = float(target_ms) / max(1e-6, slope_origin)
        else:
            raw_sims = (float(target_ms) - intercept) / slope

    clamped = max(float(min_sims), min(float(max_sims), raw_sims))
    align = max(1, int(step))
    snapped = int(round(clamped / float(align)) * align)
    return max(int(min_sims), min(int(max_sims), snapped))


def _sample_midgame_calibration_boards(num_boards: int = 6, seed: int = 1234) -> list[tuple[int, int]]:
    """Sample realistic midgame boards (~32-44 empties) above exact endgame threshold."""
    openings = generate_balanced_xot_openings(
        num_openings=max(num_boards, 8), ply=8, seed=seed, eval_depth=2, max_abs_eval=3.5
    )
    rng = np.random.default_rng(seed)
    boards: list[tuple[int, int]] = []
    for op in openings:
        P, O = op.P, op.O
        extra_plies = int(rng.integers(10, 22))
        for _ in range(extra_plies):
            ml = bb.legal_moves_list(P, O)
            if not ml:
                if bb.legal_moves(O, P) == 0:
                    break
                P, O = O, P
                continue
            P, O = bb.apply_move(P, O, ml[int(rng.integers(0, len(ml)))])
        if bb.legal_moves(P, O) != 0 and (64 - bb.popcount(P | O)) >= 26:
            boards.append((P, O))
        if len(boards) >= num_boards:
            break
    if not boards:
        boards = [(bb.INITIAL_P, bb.INITIAL_O)]
    return boards


def _make_puct_player(
    model: nn.Module,
    name: str,
    device: torch.device,
    sims: int,
    batch_leaves: int,
    exact_root_empties: int,
    exact_leaf_empties: int,
    use_cpp_tree: bool,
    use_cuda_graph: bool,
    use_amp: bool,
    seed: int,
    exact_threads: int = 0,
) -> FastCppPUCTPlayer | BatchedPUCTPlayer:
    if use_cpp_tree and has_cpp_tree():
        eff_root = max(0, int(exact_root_empties))
        eff_leaf = min(max(0, int(exact_leaf_empties)), eff_root) if eff_root > 0 else 0
        fcfg = FastHybridConfig(
            num_simulations=int(sims),
            batch_leaves=int(batch_leaves),
            exact_root_empties=eff_root,
            exact_leaf_empties=eff_leaf,
            exact_threads=int(exact_threads),
            use_amp=use_amp,
            use_cuda_graph=use_cuda_graph,
        )
        return FastCppPUCTPlayer(model=model, config=fcfg, name=name, device=device, seed=seed)

    mcfg = MCTSConfig(
        num_simulations=int(sims),
        batch_leaves=int(batch_leaves),
        exact_endgame_empties=max(0, int(exact_root_empties)),
        use_amp=use_amp,
    )
    return BatchedPUCTPlayer(model=model, config=mcfg, name=name, device=device, seed=seed)


def maybe_optimize_for_inference(
    model: nn.Module,
    device: torch.device,
    enable_triton_opt: bool = True,
) -> tuple[nn.Module, bool]:
    """Apply `optimize_hopf_v5_for_inference` when available on CUDA for `HopfV5SpinorNet`."""
    if (
        not enable_triton_opt
        or optimize_hopf_v5_for_inference is None
        or device.type != "cuda"
        or not isinstance(model, HopfV5SpinorNet)
    ):
        return model, False
    try:
        opt_model = optimize_hopf_v5_for_inference(model)
        return (opt_model if opt_model is not None else model), True
    except Exception as exc:  # pragma: no cover - defensive fallback on unsupported GPU/triton
        print(f"  [warn] optimize_hopf_v5_for_inference skipped ({exc}); using eager/CUDA-graph model.")
        return model, False


def calibrate_sims_for_wall_clock(
    model: nn.Module,
    model_name: str,
    target_ms_per_move: float,
    device: torch.device,
    batch_leaves: int = 32,
    use_cpp_tree: bool = True,
    use_cuda_graph: bool = True,
    use_amp: bool = True,
    triton_optimized: bool = False,
    pilot_sims: Sequence[int] = (64, 256),
    min_sims: int = 32,
    max_sims: int = 4096,
    num_probe_boards: int = 6,
    seed: int = 1234,
) -> WallClockCalibration:
    """Empirically calibrate `sims` on the live device so average search time matches `target_ms_per_move`."""
    probe_boards = _sample_midgame_calibration_boards(num_boards=num_probe_boards, seed=seed)
    align_step = max(8, min(32, int(batch_leaves)))

    def _measure_ms(sims: int) -> float:
        player = _make_puct_player(
            model=model,
            name=f"{model_name}-cal-{sims}",
            device=device,
            sims=sims,
            batch_leaves=batch_leaves,
            exact_root_empties=0,  # Pure midgame neural search timing
            exact_leaf_empties=0,
            use_cpp_tree=use_cpp_tree,
            use_cuda_graph=use_cuda_graph,
            use_amp=use_amp,
            seed=seed,
        )
        try:
            # Warmup capture/caches on first board
            player.search(probe_boards[0][0], probe_boards[0][1])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for P, O in probe_boards:
                player.search(P, O)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
        finally:
            if isinstance(player, FastCppPUCTPlayer):
                player.close()
        return (dt / float(len(probe_boards))) * 1000.0

    pilot_results: list[tuple[int, float]] = []
    pilot_map: dict[str, float] = {}
    for s in pilot_sims:
        s_clamped = max(min_sims, min(max_sims, int(s)))
        ms = _measure_ms(s_clamped)
        pilot_results.append((s_clamped, ms))
        pilot_map[str(s_clamped)] = round(ms, 3)

    cal_sims = solve_calibrated_sims(
        pilot_results,
        target_ms=target_ms_per_move,
        min_sims=min_sims,
        max_sims=max_sims,
        step=align_step,
    )
    measured_ms = _measure_ms(cal_sims)
    pilot_map[f"verify_{cal_sims}"] = round(measured_ms, 3)

    # Single proportional refinement pass if initial verification is >12% off target
    if abs(measured_ms - target_ms_per_move) / max(1e-6, target_ms_per_move) > 0.12:
        refined = solve_calibrated_sims(
            pilot_results + [(cal_sims, measured_ms)],
            target_ms=target_ms_per_move,
            min_sims=min_sims,
            max_sims=max_sims,
            step=align_step,
        )
        if refined != cal_sims:
            cal_sims = refined
            measured_ms = _measure_ms(cal_sims)
            pilot_map[f"refined_{cal_sims}"] = round(measured_ms, 3)

    sims_per_sec = float(cal_sims) / max(1e-6, measured_ms / 1000.0)
    return WallClockCalibration(
        model_name=model_name,
        target_ms_per_move=float(target_ms_per_move),
        calibrated_sims=int(cal_sims),
        measured_ms_per_move=round(float(measured_ms), 2),
        measured_sims_per_sec=round(float(sims_per_sec), 1),
        triton_optimized=bool(triton_optimized),
        batch_leaves=int(batch_leaves),
        pilot_timings_ms=pilot_map,
    )


# ---------------------------------------------------------------------------
# 3. Crash-Proof Atomic JSON Persistence & Formatting Helpers
# ---------------------------------------------------------------------------

def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


def format_edax_ladder_matrix(
    model_names: Sequence[str],
    edax_levels: Sequence[int],
    ladder_results: dict[str, dict[str, Any]],
    engine_label: str,
) -> str:
    col_w = 24
    hdr_cols = " | ".join(f"{name:>{col_w}}" for name in model_names)
    header = f"{f'{engine_label} Level':<12} | {hdr_cols}"
    sep = "-" * len(header)
    lines = [
        "\n" + "=" * len(header),
        f"Tier-1/2 Full Architecture {engine_label} Calibration Matrix (Elo | Score% | W-D-L)",
        sep,
        header,
        sep,
    ]
    for lvl in edax_levels:
        lkey = f"L{lvl}"
        cells = []
        for name in model_names:
            rec = ladder_results.get(name, {}).get(lkey)
            if rec is None:
                cells.append(f"{'n/a':>{col_w}}")
            else:
                cell = (
                    f"{rec['elo_diff_a']:+6.1f} ({rec['score_rate_a'] * 100:4.1f}% "
                    f"{rec['wins_a']}-{rec['draws']}-{rec['losses_a']})"
                )
                cells.append(f"{cell:>{col_w}}")
        lines.append(f"{lkey:<12} | " + " | ".join(cells))
    lines.append("=" * len(header))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. CLI & Tournament Execution
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tier 1 & 2 Championship Showdown: Equal-Sims H2H, Equal-Wall-Clock H2H & 3-Arch Edax Ladder."
    )
    parser.add_argument(
        "--hopf-ckpt",
        type=str,
        default=None,
        help="Path to HopfV5-Heavy checkpoint (e.g. runs/stage2_egaroucid_scale/checkpoints/hopf_v5_heavy_ema_best.pt).",
    )
    parser.add_argument(
        "--rope-ckpt",
        type=str,
        default=None,
        help="Path to VanillaRoPE-Heavy checkpoint.",
    )
    parser.add_argument(
        "--resnet-ckpt",
        type=str,
        default=None,
        help="Path to IsoFlopResNet-Heavy checkpoint.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("h2h_sims", "h2h_time", "edax_ladder"),
        default=["h2h_sims", "h2h_time", "edax_ladder"],
        help="Showdown modes to execute (default: all three).",
    )

    # Mode A: High-Power Equal-Sims H2H
    parser.add_argument(
        "--head-to-head-openings",
        type=int,
        default=100,
        help="Paired XOT openings for equal-sims H2H (100 = 200 paired games; default: 100).",
    )
    parser.add_argument("--sims", type=int, default=512, help="Simulations/move for equal-sims & Edax modes (default: 512).")
    parser.add_argument("--batch-leaves", type=int, default=32, help="Virtual-loss leaf batch size (default: 32).")
    parser.add_argument("--exact-root", type=int, default=20, help="Exact C++20 root endgame empties (default: 20).")
    parser.add_argument("--exact-leaf", type=int, default=16, help="Exact C++20 leaf endgame empties (default: 16).")
    parser.add_argument("--exact-threads", type=int, default=0, help="YBWC exact solver threads for >=18e (0=auto up to 12; 1=single-thread).")

    # Mode B: Equal-Wall-Clock H2H
    parser.add_argument(
        "--time-budget-ms",
        type=float,
        default=150.0,
        help="Target wall-clock ms/move for equal-wall-clock H2H calibration (default: 150.0).",
    )
    parser.add_argument(
        "--wall-clock-openings",
        type=int,
        default=None,
        help="Paired XOT openings for equal-wall-clock H2H (defaults to --head-to-head-openings).",
    )
    parser.add_argument(
        "--cal-probe-boards",
        type=int,
        default=6,
        help="Number of midgame probe boards for live GPU wall-clock calibration (default: 6).",
    )
    parser.add_argument(
        "--triton-opt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply `optimize_hopf_v5_for_inference` on CUDA when available (default: True).",
    )

    # Mode C: Full 3-Architecture Edax Ladder
    parser.add_argument(
        "--edax-levels",
        nargs="+",
        type=int,
        default=[5, 8, 10, 12, 15],
        help="Edax depth levels for the 3-architecture calibration ladder (default: 5 8 10 12 15).",
    )
    parser.add_argument(
        "--edax-openings",
        type=int,
        default=30,
        help="Paired XOT openings per Edax level (30 = 60 paired games; default: 30).",
    )
    parser.add_argument("--edax-bin", type=str, default=None, help="Optional explicit path to Edax 4.6/4.7 binary.")
    parser.add_argument("--edax-threads", type=int, default=2, help="Threads for Edax engine (default: 2).")
    parser.add_argument("--edax-book", action="store_true", help="Enable Edax opening book (default: off).")

    # Shared openings, persistence, device
    parser.add_argument("--xot-file", type=str, default=None, help="Optional XOT openings file.")
    parser.add_argument("--bootstrap-samples", type=int, default=4000, help="Bootstrap resamples for 95% Elo CI.")
    parser.add_argument(
        "--out",
        type=str,
        default="runs/tier12_showdown/showdown_report.json",
        help="Output JSON report path (saved incrementally after every match).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing --out JSON report, skipping already-completed matches.",
    )
    parser.add_argument("--no-cpp-tree", action="store_true", help="Force Python BatchedPUCTPlayer fallback.")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA BF16/FP16 AMP.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, or cpu.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for unseen XOT openings.")
    parser.add_argument("--verbose", action="store_true", help="Print per-opening game scores.")
    return parser.parse_args(argv)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _load_openings(num_openings: int, xot_file: Optional[str], seed: int) -> list[XOTOpening]:
    if xot_file is not None:
        loaded = load_xot_file(xot_file, max_openings=num_openings)
        if not loaded:
            raise ValueError(f"No openings found in {xot_file}")
        return loaded
    ops = generate_balanced_xot_openings(
        num_openings=num_openings, ply=8, seed=seed, eval_depth=4, max_abs_eval=3.0
    )
    if len(ops) < num_openings:
        ops.extend(
            generate_balanced_xot_openings(
                num_openings=num_openings - len(ops), ply=8, seed=seed + 10_000, eval_depth=0
            )
        )
    return ops


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    device = _resolve_device(args.device)
    use_amp = not args.no_amp
    use_cpp_tree = (not args.no_cpp_tree) and has_cpp_tree()
    use_cuda_graph = (not args.no_cuda_graph) and (device.type == "cuda")
    out_path = Path(args.out)

    # Collect requested checkpoints (defaulting to Stage-2 Heavy paths if none passed)
    ckpt_specs: list[tuple[str, str]] = []
    if args.hopf_ckpt:
        ckpt_specs.append(("HopfV5-Heavy", args.hopf_ckpt))
    if args.rope_ckpt:
        ckpt_specs.append(("VanillaRoPE-Heavy", args.rope_ckpt))
    if args.resnet_ckpt:
        ckpt_specs.append(("IsoFlopResNet-Heavy", args.resnet_ckpt))

    if not ckpt_specs:
        default_dir = Path("runs/stage2_egaroucid_scale/checkpoints")
        for label, fname in (
            ("HopfV5-Heavy", "hopf_v5_heavy_ema_best.pt"),
            ("VanillaRoPE-Heavy", "rope_transformer_heavy_ema_best.pt"),
            ("IsoFlopResNet-Heavy", "iso_flop_resnet_heavy_ema_best.pt"),
        ):
            cand = default_dir / fname
            if cand.exists():
                ckpt_specs.append((label, str(cand)))
        if not ckpt_specs:
            raise ValueError(
                "No checkpoints specified. Pass --hopf-ckpt, --rope-ckpt, and/or --resnet-ckpt."
            )

    loaded_models: dict[str, nn.Module] = {}
    model_meta: dict[str, dict[str, Any]] = {}
    triton_flags: dict[str, bool] = {}

    for label, ckpt_path in ckpt_specs:
        model, ckpt = load_model_checkpoint(ckpt_path, device=device)
        model, opt_applied = maybe_optimize_for_inference(
            model, device=device, enable_triton_opt=args.triton_opt
        )
        loaded_models[label] = model
        triton_flags[label] = opt_applied
        model_meta[label] = {
            "checkpoint": str(ckpt_path),
            "model_type": ckpt.get("model_type"),
            "profile": ckpt.get("profile", {}),
            "triton_optimized": opt_applied,
        }

    model_names = list(loaded_models.keys())

    # Initialize or resume report JSON
    if args.resume and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as fh:
            report: dict[str, Any] = json.load(fh)
        print(f"[showdown] Resuming from existing report: {out_path}")
    else:
        report = {}

    report["settings"] = {
        "modes": list(args.modes),
        "device": str(device),
        "cpp_core": has_cpp_core(),
        "cpp_tree": use_cpp_tree,
        "cuda_graph": use_cuda_graph,
        "amp": use_amp,
        "sims": int(args.sims),
        "batch_leaves": int(args.batch_leaves),
        "exact_root": int(args.exact_root),
        "exact_leaf": int(args.exact_leaf),
        "head_to_head_openings": int(args.head_to_head_openings),
        "wall_clock_openings": int(args.wall_clock_openings or args.head_to_head_openings),
        "time_budget_ms": float(args.time_budget_ms),
        "edax_levels": [int(x) for x in args.edax_levels],
        "edax_openings": int(args.edax_openings),
        "seed": int(args.seed),
    }
    report["models"] = model_meta
    report.setdefault("equal_sims_h2h", {})
    report.setdefault("wall_clock_calibrations", {})
    report.setdefault("equal_wall_clock_h2h", {})
    report.setdefault("edax_ladder", {})
    atomic_write_json(out_path, report)

    print(
        f"[showdown] models={model_names} | modes={args.modes} | device={device} | "
        f"cpp_tree={use_cpp_tree} | cuda_graph={use_cuda_graph}"
    )

    pairs = [(model_names[i], model_names[j]) for i in range(len(model_names)) for j in range(i + 1, len(model_names))]

    # ------------------------------------------------------------------
    # Mode A: High-Power Equal-Sims Head-to-Head
    # ------------------------------------------------------------------
    if "h2h_sims" in args.modes and pairs:
        h2h_openings = _load_openings(args.head_to_head_openings, args.xot_file, seed=args.seed + 100)
        print(
            f"\n[Mode A: Equal-Sims H2H] {len(h2h_openings)} openings "
            f"({2 * len(h2h_openings)} paired games/match) @ {args.sims} sims, "
            f"exact=({args.exact_root}r/{args.exact_leaf}l)"
        )
        for name_a, name_b in pairs:
            mkey = f"{name_a}_vs_{name_b}"
            if args.resume and mkey in report["equal_sims_h2h"]:
                print(f"  [skip-resume] {mkey} already completed.")
                continue

            pa = _make_puct_player(
                loaded_models[name_a],
                name=f"{name_a}-s{args.sims}",
                device=device,
                sims=args.sims,
                batch_leaves=args.batch_leaves,
                exact_root_empties=args.exact_root,
                exact_leaf_empties=args.exact_leaf,
                use_cpp_tree=use_cpp_tree,
                use_cuda_graph=use_cuda_graph,
                use_amp=use_amp,
                seed=args.seed + 1,
                exact_threads=args.exact_threads,
            )
            pb = _make_puct_player(
                loaded_models[name_b],
                name=f"{name_b}-s{args.sims}",
                device=device,
                sims=args.sims,
                batch_leaves=args.batch_leaves,
                exact_root_empties=args.exact_root,
                exact_leaf_empties=args.exact_leaf,
                use_cpp_tree=use_cpp_tree,
                use_cuda_graph=use_cuda_graph,
                use_amp=use_amp,
                seed=args.seed + 2,
                exact_threads=args.exact_threads,
            )
            try:
                res = play_paired_xot_match(pa, pb, openings=h2h_openings, seed=args.seed, verbose=args.verbose)
                sig = compute_paired_significance(
                    res.game_disc_diffs_a, n_boot=args.bootstrap_samples, seed=args.seed
                )
                stats_a = pa.stats.to_dict()
                stats_b = pb.stats.to_dict()
            finally:
                if isinstance(pa, FastCppPUCTPlayer):
                    pa.close()
                if isinstance(pb, FastCppPUCTPlayer):
                    pb.close()

            print("  " + res.summary_str())
            print(
                f"    McNemar p={sig.mcnemar_p_value:.4g} (exact sign p={sig.exact_pair_sign_p_value:.4g}) | "
                f"Bootstrap 95% Elo CI=[{sig.bootstrap_elo_ci95[0]:+.1f}, {sig.bootstrap_elo_ci95[1]:+.1f}] | "
                f"pairs W-T-L={sig.pair_wins_a}-{sig.pair_ties}-{sig.pair_losses_a}"
            )
            report["equal_sims_h2h"][mkey] = {
                **res.to_dict(include_games=True),
                "significance": sig.to_dict(),
                "player_a_stats": stats_a,
                "player_b_stats": stats_b,
            }
            atomic_write_json(out_path, report)

    # ------------------------------------------------------------------
    # Mode B: Equal-Wall-Clock Head-to-Head
    # ------------------------------------------------------------------
    if "h2h_time" in args.modes and pairs:
        wc_openings_n = args.wall_clock_openings or args.head_to_head_openings
        wc_openings = _load_openings(wc_openings_n, args.xot_file, seed=args.seed + 200)
        print(
            f"\n[Mode B: Equal-Wall-Clock H2H] target={args.time_budget_ms:.1f} ms/move | "
            f"{len(wc_openings)} openings ({2 * len(wc_openings)} paired games/match)"
        )

        # Calibrate simulation count per model so each spends matched ms/move
        calibrations: dict[str, WallClockCalibration] = {}
        for label in model_names:
            if args.resume and label in report["wall_clock_calibrations"]:
                cal_d = report["wall_clock_calibrations"][label]
                cal = WallClockCalibration(**cal_d)
                print(
                    f"  [cal-resume] {label}: {cal.calibrated_sims} sims "
                    f"({cal.measured_ms_per_move:.1f} ms/move, {cal.measured_sims_per_sec:.0f} sims/s)"
                )
            else:
                cal = calibrate_sims_for_wall_clock(
                    model=loaded_models[label],
                    model_name=label,
                    target_ms_per_move=args.time_budget_ms,
                    device=device,
                    batch_leaves=args.batch_leaves,
                    use_cpp_tree=use_cpp_tree,
                    use_cuda_graph=use_cuda_graph,
                    use_amp=use_amp,
                    triton_optimized=triton_flags[label],
                    pilot_sims=(32, 128) if device.type == "cpu" else (64, 256),
                    num_probe_boards=args.cal_probe_boards,
                    seed=args.seed + 333,
                )
                print(
                    f"  [cal] {label}: target={args.time_budget_ms:.1f}ms -> "
                    f"sims={cal.calibrated_sims} ({cal.measured_ms_per_move:.1f} ms/move, "
                    f"{cal.measured_sims_per_sec:.0f} sims/s, triton={cal.triton_optimized})"
                )
                report["wall_clock_calibrations"][label] = cal.to_dict()
                atomic_write_json(out_path, report)
            calibrations[label] = cal

        for name_a, name_b in pairs:
            mkey = f"{name_a}_vs_{name_b}"
            if args.resume and mkey in report["equal_wall_clock_h2h"]:
                print(f"  [skip-resume] {mkey} already completed.")
                continue

            sims_a = calibrations[name_a].calibrated_sims
            sims_b = calibrations[name_b].calibrated_sims
            pa = _make_puct_player(
                loaded_models[name_a],
                name=f"{name_a}-{int(args.time_budget_ms)}ms(s{sims_a})",
                device=device,
                sims=sims_a,
                batch_leaves=args.batch_leaves,
                exact_root_empties=args.exact_root,
                exact_leaf_empties=args.exact_leaf,
                use_cpp_tree=use_cpp_tree,
                use_cuda_graph=use_cuda_graph,
                use_amp=use_amp,
                seed=args.seed + 11,
                exact_threads=args.exact_threads,
            )
            pb = _make_puct_player(
                loaded_models[name_b],
                name=f"{name_b}-{int(args.time_budget_ms)}ms(s{sims_b})",
                device=device,
                sims=sims_b,
                batch_leaves=args.batch_leaves,
                exact_root_empties=args.exact_root,
                exact_leaf_empties=args.exact_leaf,
                use_cpp_tree=use_cpp_tree,
                use_cuda_graph=use_cuda_graph,
                use_amp=use_amp,
                seed=args.seed + 12,
                exact_threads=args.exact_threads,
            )
            try:
                res = play_paired_xot_match(pa, pb, openings=wc_openings, seed=args.seed, verbose=args.verbose)
                sig = compute_paired_significance(
                    res.game_disc_diffs_a, n_boot=args.bootstrap_samples, seed=args.seed + 1
                )
                stats_a = pa.stats.to_dict()
                stats_b = pb.stats.to_dict()
            finally:
                if isinstance(pa, FastCppPUCTPlayer):
                    pa.close()
                if isinstance(pb, FastCppPUCTPlayer):
                    pb.close()

            print("  " + res.summary_str())
            print(
                f"    McNemar p={sig.mcnemar_p_value:.4g} (exact sign p={sig.exact_pair_sign_p_value:.4g}) | "
                f"Bootstrap 95% Elo CI=[{sig.bootstrap_elo_ci95[0]:+.1f}, {sig.bootstrap_elo_ci95[1]:+.1f}]"
            )
            report["equal_wall_clock_h2h"][mkey] = {
                **res.to_dict(include_games=True),
                "calibrated_sims_a": sims_a,
                "calibrated_sims_b": sims_b,
                "significance": sig.to_dict(),
                "player_a_stats": stats_a,
                "player_b_stats": stats_b,
            }
            atomic_write_json(out_path, report)

    # ------------------------------------------------------------------
    # Mode C: Full 3-Architecture Edax Calibration Ladder
    # ------------------------------------------------------------------
    if "edax_ladder" in args.modes:
        edax_openings = _load_openings(args.edax_openings, args.xot_file, seed=args.seed + 300)
        edax_bin = find_edax_binary(args.edax_bin)
        engine_label = "Edax" if edax_bin is not None else "CppPVS-Fallback"
        report["edax_ladder_engine"] = {
            "engine": engine_label,
            "edax_bin": str(edax_bin) if edax_bin is not None else None,
            "num_openings": len(edax_openings),
        }
        print(
            f"\n[Mode C: 3-Arch {engine_label} Ladder] levels={args.edax_levels} | "
            f"{len(edax_openings)} identical unseen openings ({2 * len(edax_openings)} games/cell)"
        )

        for label in model_names:
            report["edax_ladder"].setdefault(label, {})
            pa = _make_puct_player(
                loaded_models[label],
                name=f"{label}-s{args.sims}",
                device=device,
                sims=args.sims,
                batch_leaves=args.batch_leaves,
                exact_root_empties=args.exact_root,
                exact_leaf_empties=args.exact_leaf,
                use_cpp_tree=use_cpp_tree,
                use_cuda_graph=use_cuda_graph,
                use_amp=use_amp,
                seed=args.seed + 50,
                exact_threads=args.exact_threads,
            )
            try:
                for lvl in args.edax_levels:
                    lkey = f"L{lvl}"
                    if args.resume and lkey in report["edax_ladder"][label]:
                        print(f"  [skip-resume] {label} vs {engine_label}-{lkey} already completed.")
                        continue

                    pa.reset_stats()
                    if edax_bin is not None:
                        opp: EdaxPlayer | CppPVSPlayer = EdaxPlayer(
                            level=lvl,
                            edax_bin=edax_bin,
                            threads=args.edax_threads,
                            use_book=args.edax_book,
                            name=f"Edax-L{lvl}",
                        )
                    else:
                        pvs_d = max(1, min(int(lvl), 6))
                        opp = CppPVSPlayer(
                            depth=pvs_d, exact_empties=min(12, pvs_d * 2), name=f"CppPVS-d{pvs_d}"
                        )

                    try:
                        res = play_paired_xot_match(
                            pa, opp, openings=edax_openings, seed=args.seed, verbose=args.verbose
                        )
                        sig = compute_paired_significance(
                            res.game_disc_diffs_a, n_boot=args.bootstrap_samples, seed=args.seed + lvl
                        )
                    finally:
                        if isinstance(opp, EdaxPlayer):
                            opp.close()

                    print("  " + res.summary_str())
                    report["edax_ladder"][label][lkey] = {
                        **res.to_dict(include_games=True),
                        "engine": engine_label,
                        "level": int(lvl),
                        "significance": sig.to_dict(),
                        "player_a_stats": pa.stats.to_dict(),
                    }
                    atomic_write_json(out_path, report)
            finally:
                if isinstance(pa, FastCppPUCTPlayer):
                    pa.close()

        print(format_edax_ladder_matrix(model_names, args.edax_levels, report["edax_ladder"], engine_label))

    report["total_elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    atomic_write_json(out_path, report)
    print(f"\n[showdown] Saved crash-proof showdown report to {out_path} ({report['total_elapsed_sec']:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
