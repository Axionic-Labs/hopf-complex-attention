#!/usr/bin/env python3
"""Official 1,000-Game Uncontested World-#1 Othello Certification Gauntlet (4x H100 Sharded).

100% Clean-Room Original Engineering — Publication- & Tournament-Grade Verification Harness:
  1. 4-GPU Parallel Sharding:
     Splits N paired XOT games (default 1,000 = 500 balanced 8-ply XOT openings x 2 colors =
     250 games/GPU across 4x H100s) across `--opponents edax:21,egaroucid:21,egaroucid:1s,egaroucid:5s,egaroucid:15s`.
  2. World-#1 Engine Stack:
     Runs `SVoIMetaOthelloPlayer` with auto Triton Flash-CTC, `batch_leaves=64`, configurable
     `Ex20+WDL28` (up to `Ex24+WDL30`), optional Dual-Tier `Fast Frontier` net (`--fast-ckpt`),
     SPSA params (`--spsa-file`), and deep canonical D4 XOT opening book (`--book-file`).
  3. Strict Equal-Clock Audit (`bot_ms_per_move <= opp_ms_per_move`):
     Uses calibrated per-move `EgaroucidPlayer(time_per_move_sec=...)` for `1s`/`5s`/`15s`
     and `TimedEdaxPlayer` for timed Edax controls; enforces strict `bot_ms <= opp_ms` for
     wall-clock certification and reports exact move-level timings on every opponent.
  4. Complete Third-Party Verifiable Transcript Archival:
     Writes every single game's opening bitboards, move sequence, exact disc diff, and per-side
     millisecond timings to `<out_dir>/transcripts/<opp>_games.jsonl`.
  5. Gold-Standard Paired Statistics:
     Computes exact pentanomial outcomes (`WW, WD, WL_DD, LD, LL`), analytical + 10,000-resample
     paired bootstrap 95% Elo CI, exact two-sided pentanomial z-test & exact binomial McNemar
     p-value, and Fishtest-standard pentanomial Wald SPRT (`H1: +20 Elo` vs `H0: 0 Elo`,
     `alpha=beta=0.05`) emitting a crisp `WORLD_NUMBER_1_CERTIFIED` boolean verdict.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
for _p in (_SRC, _ROOT / "scripts"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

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
from othello_hopf.models import hopf_v6_meta as _V6_META_MOD  # noqa: E402
from othello_hopf.models.hopf_v6 import HopfV6Config  # noqa: E402
from othello_hopf.models.hopf_v6_meta import (  # noqa: E402
    HopfV6MetaConfig,
    HopfV6MetaNet,
    build_hopf_v6_meta_othello_champ,
    build_hopf_v6_meta_othello_small,
)
from othello_hopf.search.championship_othello import TimedEdaxPlayer  # noqa: E402
from othello_hopf.search.edax_bridge import (  # noqa: E402
    CppPVSPlayer,
    EdaxPlayer,
    EgaroucidPlayer,
    OthelloPlayer,
    _score_to_elo,
    compute_elo_and_ci95,
    find_edax_binary,
    find_egaroucid_binary,
)
from othello_hopf.search.svoi_meta_search import SVoIMetaConfig, SVoIMetaOthelloPlayer  # noqa: E402


def _lazy_import(mod_name: str) -> Any:
    try:
        return importlib.import_module(mod_name)
    except Exception:
        return None


_BOOK_MOD = _lazy_import("othello_hopf.search.xot_book")

_CERT_TIERS: dict[str, dict[str, Any]] = {
    "tiny": {
        "complex_dim": 16,
        "num_blocks": 2,
        "num_heads": 2,
        "ffn_mult": 2.0,
        "stem_ray_channels": 2,
        "head_hidden": 32,
        "num_phase_leaves": 15,
    },
    "small": {
        "complex_dim": 32,
        "num_blocks": 3,
        "num_heads": 4,
        "ffn_mult": 2.0,
        "stem_ray_channels": 4,
        "head_hidden": 64,
        "num_phase_leaves": 15,
    },
    "fast": {
        "complex_dim": 48,
        "num_blocks": 4,
        "num_heads": 6,
        "ffn_mult": 2.5,
        "stem_ray_channels": 6,
        "head_hidden": 64,
        "num_phase_leaves": 30,
    },
    "heavy": {
        "complex_dim": 64,
        "num_blocks": 6,
        "num_heads": 8,
        "ffn_mult": 2.5,
        "stem_ray_channels": 8,
        "head_hidden": 96,
        "num_phase_leaves": 30,
    },
    "champ": {
        "complex_dim": 128,
        "num_blocks": 12,
        "num_heads": 16,
        "ffn_mult": 3.0,
        "stem_ray_channels": 12,
        "head_hidden": 160,
        "num_phase_leaves": 30,
    },
}


# ---------------------------------------------------------------------------
# Gold-Standard Pentanomial Statistics: SPRT, 10K Paired Bootstrap, z & McNemar
# ---------------------------------------------------------------------------


def _elo_to_logistic_score(elo: float) -> float:
    return 1.0 / (1.0 + math.pow(10.0, -float(elo) / 400.0))


def pair_outcomes_to_scores(pair_outcomes: dict[str, int]) -> list[float]:
    """Exact 1-to-1 bijection from pentanomial counts to paired opening scores in {0, 0.25, 0.5, 0.75, 1}."""
    return (
        [1.0] * int(pair_outcomes.get("WW", 0))
        + [0.75] * int(pair_outcomes.get("WD", 0))
        + [0.5] * int(pair_outcomes.get("WL_DD", 0))
        + [0.25] * int(pair_outcomes.get("LD", 0))
        + [0.0] * int(pair_outcomes.get("LL", 0))
    )


def compute_pentanomial_sprt(
    pair_outcomes: dict[str, int],
    *,
    elo0: float = 0.0,
    elo1: float = 20.0,
    alpha: float = 0.05,
    beta: float = 0.05,
) -> dict[str, Any]:
    """Fishtest-standard pentanomial Wald Generalized SPRT (`H1: +elo1` vs `H0: elo0`).

    Uses the exact profile log-likelihood ratio over paired opening scores
    `x in {0.0, 0.25, 0.5, 0.75, 1.0}` (cancelling opening imbalance cleanly):
        `LLR = (N / 2) * ln((sigma^2 + (mu_hat - mu0)^2) / (sigma^2 + (mu_hat - mu1)^2))`
    with a small Jeffreys variance floor `0.25 / (N + 2)` to remain strictly finite on sweeps.
    """
    if elo1 <= elo0:
        raise ValueError(f"Require elo1 > elo0, got elo0={elo0}, elo1={elo1}.")
    if not (0.0 < alpha < 0.5 and 0.0 < beta < 0.5):
        raise ValueError(f"Require alpha, beta in (0, 0.5), got alpha={alpha}, beta={beta}.")

    counts = np.array(
        [
            int(pair_outcomes.get("LL", 0)),
            int(pair_outcomes.get("LD", 0)),
            int(pair_outcomes.get("WL_DD", 0)),
            int(pair_outcomes.get("WD", 0)),
            int(pair_outcomes.get("WW", 0)),
        ],
        dtype=np.float64,
    )
    n_pairs = int(round(float(counts.sum())))
    upper = math.log((1.0 - float(beta)) / float(alpha))
    lower = math.log(float(beta) / (1.0 - float(alpha)))

    if n_pairs <= 0:
        return {
            "elo0": float(elo0),
            "elo1": float(elo1),
            "alpha": float(alpha),
            "beta": float(beta),
            "num_pairs": 0,
            "llr": 0.0,
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
            "decision": "INCONCLUSIVE",
        }

    xs = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    probs = counts / float(n_pairs)
    mu_hat = float(np.dot(probs, xs))
    var_emp = float(np.dot(probs, (xs - mu_hat) ** 2))
    # Regularized variance prevents division-by-zero on 100% sweeps while staying asymptotically exact
    var_reg = max(var_emp, 0.25 / float(n_pairs + 2))

    mu0 = _elo_to_logistic_score(elo0)
    mu1 = _elo_to_logistic_score(elo1)
    num = var_reg + (mu_hat - mu0) ** 2
    den = var_reg + (mu_hat - mu1) ** 2
    llr = 0.5 * float(n_pairs) * math.log(max(1e-15, num) / max(1e-15, den))

    if llr >= upper:
        decision = "ACCEPT_H1"
    elif llr <= lower:
        decision = "ACCEPT_H0"
    else:
        decision = "INCONCLUSIVE"

    return {
        "elo0": float(elo0),
        "elo1": float(elo1),
        "alpha": float(alpha),
        "beta": float(beta),
        "num_pairs": n_pairs,
        "pair_mean": round(mu_hat, 5),
        "pair_std": round(math.sqrt(max(0.0, var_emp)), 5),
        "llr": round(float(llr), 4),
        "lower_bound": round(lower, 4),
        "upper_bound": round(upper, 4),
        "decision": decision,
    }


def compute_paired_bootstrap_elo_ci95(
    pair_scores: Sequence[float],
    *,
    n_boot: int = 10_000,
    seed: int = 2026,
) -> tuple[float, float]:
    """Vectorized 10,000-resample non-parametric paired bootstrap 95% Elo CI (chunked low-RAM)."""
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
    """Exact two-sided Binomial(n, 0.5) p-value computed in log-space (zero scipy dependency)."""
    if n <= 0:
        return 1.0
    m = min(int(k), int(n) - int(k))
    if 2 * m == n:
        return 1.0
    if n > 4000:
        # Continuity-corrected normal approximation for huge n
        z = max(0.0, abs(float(k) - 0.5 * float(n)) - 0.5) / math.sqrt(0.25 * float(n))
        return float(min(1.0, math.erfc(z / math.sqrt(2.0))))

    log_half_n = -float(n) * math.log(2.0)
    lg_n1 = math.lgamma(float(n) + 1.0)
    tail = 0.0
    for j in range(m + 1):
        log_pmf = lg_n1 - math.lgamma(float(j) + 1.0) - math.lgamma(float(n - j) + 1.0) + log_half_n
        tail += math.exp(log_pmf)
    return float(min(1.0, 2.0 * tail))


def compute_pentanomial_z_and_mcnemar(pair_outcomes: dict[str, int]) -> dict[str, float]:
    """Compute exact two-sided pentanomial z-test AND exact paired McNemar/sign p-value."""
    ww = int(pair_outcomes.get("WW", 0))
    wd = int(pair_outcomes.get("WD", 0))
    wldd = int(pair_outcomes.get("WL_DD", 0))
    ld = int(pair_outcomes.get("LD", 0))
    ll = int(pair_outcomes.get("LL", 0))
    n_pairs = ww + wd + wldd + ld + ll

    if n_pairs <= 0:
        return {
            "pentanomial_z": 0.0,
            "p_value_pentanomial": 1.0,
            "mcnemar_pos_pairs": 0.0,
            "mcnemar_neg_pairs": 0.0,
            "mcnemar_chi2": 0.0,
            "p_value_mcnemar": 1.0,
        }

    scores = np.asarray(pair_outcomes_to_scores(pair_outcomes), dtype=np.float64)
    mu = float(scores.mean())
    if n_pairs > 1:
        var_sample = float(np.var(scores, ddof=1))
    else:
        var_sample = 0.0
    # Regularized floor avoids infinite z on tiny sweeps while preserving exact SE for n >= 2
    var_floor = 0.25 / float(n_pairs + 2)
    se = math.sqrt(max(var_sample, var_floor) / float(n_pairs))
    z_pent = (mu - 0.5) / max(1e-12, se)
    p_pent = float(min(1.0, math.erfc(abs(z_pent) / math.sqrt(2.0))))

    # Paired McNemar / discordance test: winning pairs (WW + WD) vs losing pairs (LL + LD)
    b = ww + wd
    c = ll + ld
    m = b + c
    chi2_mc = (max(0.0, abs(float(b - c)) - 1.0) ** 2) / float(max(1, m))
    p_mc = _exact_two_sided_binomial_p(min(b, c), m)

    return {
        "pentanomial_z": round(float(z_pent), 4),
        "p_value_pentanomial": float(p_pent),
        "mcnemar_pos_pairs": float(b),
        "mcnemar_neg_pairs": float(c),
        "mcnemar_chi2": round(float(chi2_mc), 4),
        "p_value_mcnemar": float(p_mc),
    }


def evaluate_world1_certification(
    matches: Sequence[dict[str, Any]],
    *,
    clock_slack: float = 1.00,
    require_official_egaroucid: bool = True,
) -> dict[str, Any]:
    """Evaluate strict `WORLD_NUMBER_1_CERTIFIED` boolean verdict across all gauntlet matches."""
    per_match: list[dict[str, Any]] = []
    reasons: list[str] = []
    completed = [m for m in matches if m.get("status") == "completed" and int(m.get("games", 0)) > 0]
    official_completed = [
        m for m in completed if str(m.get("spec", "")).lower().startswith(("egaroucid:", "edax:"))
    ]
    egaroucid_completed = [
        m for m in completed if str(m.get("spec", "")).lower().startswith("egaroucid:")
    ]

    for m in completed:
        spec = str(m.get("spec", m.get("opponent", "")))
        ctrl = str(m.get("control_mode", ""))
        elo = float(m.get("elo_diff", 0.0))
        ci_b = m.get("elo_ci95_bootstrap", [0.0, 0.0])
        ci_lo = float(ci_b[0]) if len(ci_b) >= 2 else 0.0
        p_pent = float(m.get("p_value_pentanomial", 1.0))
        sprt_dec = str((m.get("sprt") or {}).get("decision", "INCONCLUSIVE"))
        bot_ms = float(m.get("bot_ms_per_move", 0.0))
        opp_ms = float(m.get("opp_ms_per_move", 0.0))
        c_ratio = float(m.get("clock_ratio", 0.0))

        # Strict equal-clock check (`bot_ms <= opp_ms * clock_slack`)
        bot_le_opp = bool(opp_ms > 1e-9 and bot_ms <= opp_ms * float(clock_slack) + 1e-9)
        equal_clock_required = ctrl == "wall_clock"
        equal_clock_pass = bot_le_opp if equal_clock_required else True

        elo_pass = bool(elo > 0.0 and ci_lo > 0.0)
        stat_pass = bool(p_pent < 0.05 and sprt_dec == "ACCEPT_H1")
        match_ok = bool(elo_pass and stat_pass and equal_clock_pass)

        if not match_ok:
            fails = []
            if not elo_pass:
                fails.append(f"Elo={elo:+.1f} CI95_lo={ci_lo:+.1f}<=0")
            if not stat_pass:
                fails.append(f"p_pent={p_pent:.4g}, SPRT={sprt_dec}")
            if not equal_clock_pass:
                fails.append(
                    f"CLOCK_VIOLATION({bot_ms:.1f}ms > {opp_ms:.1f}ms, ratio={c_ratio:.3f}x > {clock_slack:.2f}x)"
                )
            reasons.append(f"{spec}: FAIL ({'; '.join(fails)})")
        else:
            reasons.append(
                f"{spec}: PASS (Elo={elo:+.1f} [{ci_lo:+.1f}, {float(ci_b[1]):+.1f}], "
                f"SPRT={sprt_dec}, clock={c_ratio:.3f}x)"
            )

        per_match.append(
            {
                "spec": spec,
                "opponent": str(m.get("opponent", spec)),
                "control_mode": ctrl,
                "elo_pass": elo_pass,
                "stat_pass": stat_pass,
                "bot_ms_le_opp_ms": bot_le_opp,
                "equal_clock_required": equal_clock_required,
                "equal_clock_pass": equal_clock_pass,
                "match_certified": match_ok,
            }
        )

    if not completed:
        certified = False
        reasons.append("No completed matches.")
    elif require_official_egaroucid and not egaroucid_completed:
        certified = False
        reasons.append("No completed official Egaroucid match (cannot certify World #1 without Egaroucid).")
    else:
        target_specs = {str(m.get("spec", "")) for m in (official_completed if require_official_egaroucid else completed)}
        target_checks = [c for c in per_match if c["spec"] in target_specs]
        certified = bool(target_checks) and all(c["match_certified"] for c in target_checks)

    return {
        "WORLD_NUMBER_1_CERTIFIED": bool(certified),
        "clock_slack": float(clock_slack),
        "completed_matches": len(completed),
        "official_egaroucid_matches": len(egaroucid_completed),
        "per_match_checks": per_match,
        "certification_reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Helpers: IO, Model Loading, Opponent Construction, Recorded Game Loop
# ---------------------------------------------------------------------------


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


def _detect_triton_ok(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    fmod = _lazy_import("othello_hopf.kernels.triton_flash_ctc")
    return bool(fmod is not None and getattr(fmod, "TRITON_AVAILABLE", False))


def _load_meta_model(
    tier: str,
    *,
    ckpt_path: Optional[Path] = None,
    use_flash_ctc: bool = False,
) -> HopfV6MetaNet:
    if ckpt_path is not None and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_cfg = dict(ck.get("config", {}))
        base_raw = raw_cfg.get("base", raw_cfg)
        valid_b = {f.name for f in dataclasses.fields(HopfV6Config)}
        b_dict = {k: v for k, v in base_raw.items() if k in valid_b}
        if "use_flash_ctc" in valid_b:
            b_dict["use_flash_ctc"] = bool(use_flash_ctc)
        b_cfg = HopfV6Config(**b_dict)
        valid_m = {f.name for f in dataclasses.fields(HopfV6MetaConfig) if f.name != "base"}
        m_cfg = HopfV6MetaConfig(base=b_cfg, **{k: v for k, v in raw_cfg.items() if k in valid_m})
        model = HopfV6MetaNet(m_cfg)
        sd = ck.get("state_dict", ck.get("ema_state", ck))
        model.load_state_dict(sd, strict=False)
        return model

    tkey = tier.strip().lower()
    if tkey == "champ":
        return build_hopf_v6_meta_othello_champ(use_flash_ctc=use_flash_ctc)
    if tkey == "fast":
        fast_builder = getattr(_V6_META_MOD, "build_hopf_v6_meta_othello_fast", None)
        if callable(fast_builder):
            return fast_builder(use_flash_ctc=use_flash_ctc)
    if tkey == "small":
        return build_hopf_v6_meta_othello_small(use_flash_ctc=use_flash_ctc)
    spec = _CERT_TIERS.get(tkey, _CERT_TIERS["tiny"])
    b_cfg = HopfV6Config(
        domain="othello",
        board_size=8,
        complex_dim=int(spec["complex_dim"]),
        num_blocks=int(spec["num_blocks"]),
        num_heads=int(spec["num_heads"]),
        ffn_mult=float(spec["ffn_mult"]),
        stem_ray_channels=int(spec["stem_ray_channels"]),
        use_perimeter_stem=True,
        use_stability_bc=True,
        use_betti_parity=True,
        attn_mode="hermitian_ctc",
        use_qk_rmsnorm=True,
        use_flash_ctc=bool(use_flash_ctc),
        num_phase_leaves=int(spec["num_phase_leaves"]),
        head_hidden=int(spec["head_hidden"]),
        num_dist_bins=129,
        score_min=-64.0,
        score_max=64.0,
    )
    return HopfV6MetaNet(HopfV6MetaConfig(base=b_cfg))


def _make_svoi_player(
    model: HopfV6MetaNet,
    config: SVoIMetaConfig,
    *,
    device: torch.device,
    name: str,
    seed: int,
    book: Any = None,
    fast_model: Optional[HopfV6MetaNet] = None,
) -> SVoIMetaOthelloPlayer:
    kwargs: dict[str, Any] = {
        "config": config,
        "device": device,
        "name": name,
        "seed": seed,
    }
    if book is not None:
        kwargs["book"] = book
    if fast_model is not None:
        params = inspect.signature(SVoIMetaOthelloPlayer.__init__).parameters
        if "fast_model" in params:
            kwargs["fast_model"] = fast_model
    return SVoIMetaOthelloPlayer(model, **kwargs)


def build_certification_opponent(
    spec: str,
    *,
    threads: int = 4,
    edax_bin: Optional[str | Path] = None,
    egaroucid_bin: Optional[str | Path] = None,
) -> tuple[Optional[OthelloPlayer], str, bool]:
    """Build official certification opponent using calibrated per-move `EgaroucidPlayer(time_per_move_sec=...)`."""
    kind, _, val = spec.strip().partition(":")
    kind = kind.strip().lower()
    val = val.strip().lower()

    if kind == "edax":
        resolved = find_edax_binary(edax_bin)
        if resolved is None:
            return None, "binary_missing", False
        if val.endswith("s"):
            sec = float(val[:-1])
            return TimedEdaxPlayer(move_time_sec=sec, edax_bin=resolved, threads=threads, use_book=False), "wall_clock", True
        lvl = int(val)
        return EdaxPlayer(level=lvl, edax_bin=resolved, threads=threads, use_book=False, name=f"Edax-L{lvl}(t={threads})"), "fixed_level", True

    if kind == "egaroucid":
        resolved = find_egaroucid_binary(egaroucid_bin)
        if resolved is None:
            return None, "binary_missing", False
        if val.endswith("s"):
            sec = float(val[:-1])
            # Uses Division 3's calibrated per-move `settime X <rem_sec>` inside `EgaroucidPlayer`!
            return (
                EgaroucidPlayer(
                    level=60,
                    egaroucid_bin=resolved,
                    threads=threads,
                    use_book=False,
                    time_per_move_sec=sec,
                    name=f"Egaroucid-{sec:g}s(t={threads})",
                ),
                "wall_clock",
                True,
            )
        lvl = int(val)
        return (
            EgaroucidPlayer(
                level=lvl,
                egaroucid_bin=resolved,
                threads=threads,
                use_book=False,
                name=f"Egaroucid-L{lvl}(t={threads})",
            ),
            "fixed_level",
            True,
        )

    if kind == "pvs":
        depth = int(val)
        return CppPVSPlayer(depth=depth, exact_empties=10, name=f"CppPVS-d{depth}"), "fixed_depth", True

    raise ValueError(f"Unsupported certification opponent spec: {spec!r}")


def _generate_certification_openings(num_openings: int, seed: int, smoke: bool = False) -> list[XOTOpening]:
    op_list = generate_balanced_xot_openings(
        num_openings=num_openings,
        ply=8,
        seed=seed,
        eval_depth=0 if smoke else (2 if num_openings <= 16 else 4),
        max_abs_eval=3.0,
    )
    if len(op_list) < num_openings:
        op_list.extend(
            generate_balanced_xot_openings(
                num_openings=num_openings - len(op_list),
                ply=8,
                seed=seed + 10_000,
                eval_depth=0,
            )
        )
    return op_list[:num_openings]


def _play_recorded_othello_game(
    player_first: OthelloPlayer,
    player_second: OthelloPlayer,
    start_P: int,
    start_O: int,
    *,
    bot_is_first: bool,
) -> dict[str, Any]:
    """Play one complete game, strictly validating legality and recording move transcript & clocks."""
    P, O = int(start_P), int(start_O)
    first_to_move = True
    moves: list[str] = []
    bot_sec = 0.0
    bot_moves = 0
    opp_sec = 0.0
    opp_moves = 0

    for pl in (player_first, player_second):
        if hasattr(pl, "new_episode"):
            pl.new_episode()  # type: ignore[attr-defined]
        elif hasattr(pl, "reset_time_bank"):
            pl.reset_time_bank()  # type: ignore[attr-defined]

    while True:
        lm = bb.legal_moves(P, O)
        if lm == 0:
            if bb.legal_moves(O, P) == 0:
                sc_stm = bb.terminal_score(P, O)
                sc_first = sc_stm if first_to_move else -sc_stm
                disc_bot = sc_first if bot_is_first else -sc_first
                break
            moves.append("ps")
            P, O = O, P
            first_to_move = not first_to_move
            continue

        is_bot_turn = (first_to_move == bot_is_first)
        actor = player_first if first_to_move else player_second
        t0 = time.perf_counter()
        sq = int(actor.select_move(P, O))
        dt = time.perf_counter() - t0
        if sq < 0 or sq >= 64 or not ((lm >> sq) & 1):
            raise ValueError(f"Player {actor.name!r} returned illegal move {sq}")

        if is_bot_turn:
            bot_sec += dt
            bot_moves += 1
        else:
            opp_sec += dt
            opp_moves += 1
        moves.append(bb.sq_to_str(sq))
        P, O = bb.apply_move(P, O, sq)
        first_to_move = not first_to_move

    res_bot = "W" if disc_bot > 0 else ("L" if disc_bot < 0 else "D")
    return {
        "disc_diff_bot": int(disc_bot),
        "result_bot": res_bot,
        "moves": moves,
        "bot_time_ms": round(1000.0 * bot_sec, 3),
        "bot_moves": int(bot_moves),
        "opp_time_ms": round(1000.0 * opp_sec, 3),
        "opp_moves": int(opp_moves),
        "bot_elapsed_sec": float(bot_sec),
        "opp_elapsed_sec": float(opp_sec),
    }


# ---------------------------------------------------------------------------
# Shard Worker & Exact Multi-Shard + JSONL Transcript Merger
# ---------------------------------------------------------------------------


def _run_worker_shard(args: argparse.Namespace) -> None:
    if hasattr(torch._C, "_jit_override_can_fuse_on_gpu"):
        torch._C._jit_override_can_fuse_on_gpu(False)

    out_path = Path(args.worker_out).resolve()
    tr_path = Path(args.worker_transcript_out).resolve()
    tr_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    rank = int(args.worker_rank)
    world = max(1, int(args.worker_world_size))
    total_games = 8 if args.smoke else int(args.games)
    total_openings = max(1, total_games // 2)
    op_seed = int(args.seed) + 5050

    all_ops = _generate_certification_openings(total_openings, seed=op_seed, smoke=bool(args.smoke))
    indexed_my_ops = [(idx, op) for idx, op in enumerate(all_ops) if (idx % world) == rank]
    if not indexed_my_ops:
        tr_path.write_text("", encoding="utf-8")
        _atomic_write_json(
            out_path,
            {
                "opponent": str(args.worker_opponent),
                "spec": str(args.worker_opponent),
                "status": "empty_shard",
                "games": 0,
                "rank": rank,
                "world": world,
            },
        )
        return

    opp_threads = (
        1
        if args.smoke
        else (
            int(args.opp_threads)
            if args.opp_threads is not None
            else max(2, min(8, (os.cpu_count() or 16) // max(1, int(args.num_gpus))))
        )
    )
    opp_player, control_mode, owns_opp = build_certification_opponent(
        args.worker_opponent,
        threads=opp_threads,
        edax_bin=args.edax_bin,
        egaroucid_bin=args.egaroucid_bin,
    )
    if opp_player is None:
        tr_path.write_text("", encoding="utf-8")
        _atomic_write_json(
            out_path,
            {
                "opponent": str(args.worker_opponent),
                "spec": str(args.worker_opponent),
                "control_mode": control_mode,
                "status": "skipped_binary_not_found",
                "games": 0,
                "rank": rank,
                "world": world,
            },
        )
        return

    triton_ok = _detect_triton_ok(device)
    eff_tier = "tiny" if args.smoke else str(args.tier)
    model = _load_meta_model(eff_tier, ckpt_path=args.ckpt, use_flash_ctc=triton_ok).to(device).eval()
    fast_model = (
        _load_meta_model("fast", ckpt_path=args.fast_ckpt, use_flash_ctc=triton_ok).to(device).eval()
        if (args.fast_ckpt is not None and Path(args.fast_ckpt).exists())
        else None
    )

    c_puct, fpu_red, score_w = 1.50, 0.25, 0.12
    if args.spsa_file is not None and Path(args.spsa_file).exists():
        try:
            sp = json.loads(Path(args.spsa_file).read_text(encoding="utf-8")).get("polyak_params", {})
            c_puct = float(sp.get("c_puct", c_puct))
            fpu_red = float(sp.get("fpu_reduction", fpu_red))
            score_w = float(sp.get("score_weight", score_w))
        except Exception:
            pass

    book_obj = None
    if args.book_file is not None and Path(args.book_file).exists() and _BOOK_MOD is not None:
        book_cls = getattr(_BOOK_MOD, "XOTOpeningBook", None)
        if book_cls is not None:
            try:
                book_obj = book_cls.load(args.book_file)
            except Exception:
                book_obj = None

    ex_root = 6 if args.smoke else int(args.exact_endgame)
    wdl_root = 8 if args.smoke else int(args.wdl_endgame)
    ex_leaf = 4 if args.smoke else int(args.exact_leaf_empties)
    batch_leaves = 8 if args.smoke else int(args.batch_leaves)
    exact_threads = (
        1
        if args.smoke
        else (
            int(args.exact_threads)
            if args.exact_threads is not None
            else max(4, (os.cpu_count() or 16) // max(1, int(args.num_gpus)))
        )
    )

    opp_spec = str(args.worker_opponent).strip().lower()
    _, _, opp_val = opp_spec.partition(":")
    base_time_ms = 0.0
    eff_sims = 8 if args.smoke else int(args.sims)
    wdl_cap_ms = 250.0
    if opp_val.endswith("s") and not args.smoke:
        try:
            sec = float(opp_val[:-1])
            # Scale slightly below 1.00 (default 0.95) so average bot_ms stays strictly <= opp_ms!
            base_time_ms = sec * 1000.0 * float(args.bot_time_scale)
            eff_sims = 131072
            wdl_cap_ms = min(3500.0, max(200.0, sec * 350.0))
            wdl_root = max(wdl_root, 28 if sec >= 4.5 else 27)
        except ValueError:
            pass

    bot = _make_svoi_player(
        model,
        config=SVoIMetaConfig(
            num_simulations=eff_sims,
            batch_leaves=batch_leaves,
            c_puct=c_puct,
            fpu_reduction=fpu_red,
            score_weight=score_w,
            exact_root_empties=ex_root,
            wdl_root_empties=wdl_root,
            wdl_time_cap_ms=wdl_cap_ms,
            exact_leaf_empties=ex_leaf,
            exact_threads=exact_threads,
            base_time_ms=base_time_ms,
            use_adaptive_exit=False,
            use_cpp_tree=(not args.smoke),
            use_amp=(device.type == "cuda"),
            use_cuda_graph=(device.type == "cuda" and not args.smoke),
        ),
        device=device,
        book=book_obj,
        name=f"MetaZero-F_BV-{eff_tier.upper()}",
        seed=int(args.seed) + rank,
        fast_model=fast_model,
    )

    wins = draws = losses = 0
    disc_sum = 0.0
    bot_sec_tot = 0.0
    opp_sec_tot = 0.0
    bot_moves_tot = 0
    opp_moves_tot = 0
    pair_outcomes = {"WW": 0, "WD": 0, "WL_DD": 0, "LD": 0, "LL": 0}
    transcript_lines: list[str] = []

    try:
        for op_idx, op in indexed_my_ops:
            g1 = _play_recorded_othello_game(bot, opp_player, op.P, op.O, bot_is_first=True)
            g2 = _play_recorded_othello_game(opp_player, bot, op.P, op.O, bot_is_first=False)

            d1, d2 = int(g1["disc_diff_bot"]), int(g2["disc_diff_bot"])
            for g_in_pair, g_rec in enumerate((g1, g2)):
                d = int(g_rec["disc_diff_bot"])
                disc_sum += float(d)
                if d > 0:
                    wins += 1
                elif d < 0:
                    losses += 1
                else:
                    draws += 1
                bot_sec_tot += float(g_rec["bot_elapsed_sec"])
                opp_sec_tot += float(g_rec["opp_elapsed_sec"])
                bot_moves_tot += int(g_rec["bot_moves"])
                opp_moves_tot += int(g_rec["opp_moves"])

                transcript_lines.append(
                    json.dumps(
                        {
                            "opening_idx": int(op_idx),
                            "game_in_pair": int(g_in_pair),
                            "bot_color": "Black" if g_in_pair == 0 else "White",
                            "opening_P": int(op.P),
                            "opening_O": int(op.O),
                            "opening_moves": [bb.sq_to_str(int(m)) for m in getattr(op, "moves", ())],
                            "moves": g_rec["moves"],
                            "disc_diff_bot": d,
                            "result_bot": g_rec["result_bot"],
                            "bot_time_ms": g_rec["bot_time_ms"],
                            "bot_moves": g_rec["bot_moves"],
                            "opp_time_ms": g_rec["opp_time_ms"],
                            "opp_moves": g_rec["opp_moves"],
                            "bot_name": bot.name,
                            "opponent_name": opp_player.name,
                            "spec": str(args.worker_opponent),
                            "shard_rank": rank,
                        }
                    )
                )

            pts = (1.0 if d1 > 0 else (0.0 if d1 < 0 else 0.5)) + (
                1.0 if d2 > 0 else (0.0 if d2 < 0 else 0.5)
            )
            if pts == 2.0:
                pair_outcomes["WW"] += 1
            elif pts == 1.5:
                pair_outcomes["WD"] += 1
            elif pts == 1.0:
                pair_outcomes["WL_DD"] += 1
            elif pts == 0.5:
                pair_outcomes["LD"] += 1
            else:
                pair_outcomes["LL"] += 1
    finally:
        _close_quietly(bot)
        if owns_opp:
            _close_quietly(opp_player)

    tr_tmp = tr_path.with_suffix(".jsonl.tmp")
    tr_tmp.write_text("\n".join(transcript_lines) + ("\n" if transcript_lines else ""), encoding="utf-8")
    os.replace(tr_tmp, tr_path)

    total_g = wins + draws + losses
    bot_ms = 1000.0 * bot_sec_tot / float(max(1, bot_moves_tot))
    opp_ms = 1000.0 * opp_sec_tot / float(max(1, opp_moves_tot))
    payload = {
        "opponent": opp_player.name,
        "spec": str(args.worker_opponent),
        "control_mode": control_mode,
        "status": "completed",
        "rank": rank,
        "world": world,
        "games": int(total_g),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "disc_sum": float(disc_sum),
        "avg_disc_diff": round(disc_sum / float(max(1, total_g)), 4),
        "bot_elapsed_sec": float(bot_sec_tot),
        "bot_moves": int(bot_moves_tot),
        "bot_ms_per_move": round(float(bot_ms), 3),
        "opp_elapsed_sec": float(opp_sec_tot),
        "opp_moves": int(opp_moves_tot),
        "opp_ms_per_move": round(float(opp_ms), 3),
        "pair_outcomes": pair_outcomes,
        "fast_frontier_used": bool(fast_model is not None),
        "book_used": bool(book_obj is not None),
        "exact_endgame": int(ex_root),
        "wdl_endgame": int(wdl_root),
        "transcript_shard": str(tr_path),
    }
    _atomic_write_json(out_path, payload)
    print(
        f"[cert-shard r={rank}/{world}] vs {opp_player.name}: {wins}-{draws}-{losses} "
        f"(disc={payload['avg_disc_diff']:+.2f}, bot={bot_ms:.1f}ms, opp={opp_ms:.1f}ms)",
        flush=True,
    )


def merge_certification_shards(
    shard_json_files: Sequence[Path],
    shard_jsonl_files: Sequence[Path],
    *,
    out_json: Path,
    out_transcript_jsonl: Path,
    opp_spec: str,
    elo0: float = 0.0,
    elo1: float = 20.0,
    sprt_alpha: float = 0.05,
    sprt_beta: float = 0.05,
    n_boot: int = 10_000,
    clock_slack: float = 1.00,
    seed: int = 2026,
) -> dict[str, Any]:
    """Merge multi-GPU certification shards + JSONL transcripts with exact pentanomial stats."""
    loaded: list[dict[str, Any]] = []
    for sf in shard_json_files:
        if sf.exists():
            try:
                loaded.append(json.loads(sf.read_text(encoding="utf-8")))
            except Exception:
                continue

    # Merge & deterministically sort JSONL game transcripts by (opening_idx, game_in_pair)
    records: list[dict[str, Any]] = []
    for tf in shard_jsonl_files:
        if tf.exists():
            for line in tf.read_text(encoding="utf-8").splitlines():
                line_s = line.strip()
                if not line_s:
                    continue
                try:
                    records.append(json.loads(line_s))
                except Exception:
                    continue
    records.sort(key=lambda r: (int(r.get("opening_idx", 0)), int(r.get("game_in_pair", 0))))
    out_transcript_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tr_tmp = out_transcript_jsonl.with_suffix(".jsonl.tmp")
    tr_tmp.write_text(
        "\n".join(json.dumps(r) for r in records) + ("\n" if records else ""),
        encoding="utf-8",
    )
    os.replace(tr_tmp, out_transcript_jsonl)

    completed = [d for d in loaded if d.get("status") == "completed" and int(d.get("games", 0)) > 0]
    if not completed:
        fallback = next((d for d in loaded if d.get("status") != "empty_shard"), None)
        res_skip = fallback or {
            "opponent": opp_spec,
            "spec": opp_spec,
            "control_mode": "unknown",
            "status": "no_completed_shards",
            "games": 0,
        }
        res_skip["transcript_path"] = str(out_transcript_jsonl)
        res_skip["transcript_games"] = len(records)
        _atomic_write_json(out_json, res_skip)
        return res_skip

    first = completed[0]
    wins = sum(int(d.get("wins", 0)) for d in completed)
    draws = sum(int(d.get("draws", 0)) for d in completed)
    losses = sum(int(d.get("losses", 0)) for d in completed)
    total_g = wins + draws + losses
    score_rate = (wins + 0.5 * draws) / float(max(1, total_g))

    disc_sum = sum(
        float(d["disc_sum"]) if "disc_sum" in d else float(d.get("avg_disc_diff", 0.0)) * int(d.get("games", 0))
        for d in completed
    )
    avg_disc = disc_sum / float(max(1, total_g))

    po_keys = ("WW", "WD", "WL_DD", "LD", "LL")
    pair_outcomes = {k: sum(int((d.get("pair_outcomes") or {}).get(k, 0)) for d in completed) for k in po_keys}
    pair_scores = pair_outcomes_to_scores(pair_outcomes)

    elo, elo_lo_ana, elo_hi_ana = compute_elo_and_ci95(pair_scores, wins, draws, losses)
    boot_lo, boot_hi = compute_paired_bootstrap_elo_ci95(pair_scores, n_boot=n_boot, seed=seed)
    z_mc = compute_pentanomial_z_and_mcnemar(pair_outcomes)
    sprt = compute_pentanomial_sprt(
        pair_outcomes, elo0=elo0, elo1=elo1, alpha=sprt_alpha, beta=sprt_beta
    )

    bot_sec = sum(float(d.get("bot_elapsed_sec", 0.0)) for d in completed)
    opp_sec = sum(float(d.get("opp_elapsed_sec", 0.0)) for d in completed)
    bot_moves = sum(int(d.get("bot_moves", 0)) for d in completed)
    opp_moves = sum(int(d.get("opp_moves", 0)) for d in completed)
    if bot_moves <= 0:
        bot_ms = float(np.mean([float(d.get("bot_ms_per_move", 0.0)) for d in completed]))
    else:
        bot_ms = 1000.0 * bot_sec / float(bot_moves)
    if opp_moves <= 0:
        opp_ms = float(np.mean([float(d.get("opp_ms_per_move", 0.0)) for d in completed]))
    else:
        opp_ms = 1000.0 * opp_sec / float(opp_moves)
    clock_ratio = (bot_ms / opp_ms) if opp_ms > 1e-9 else 0.0
    bot_ms_le_opp_ms = bool(opp_ms > 1e-9 and bot_ms <= opp_ms * float(clock_slack) + 1e-9)

    merged: dict[str, Any] = {
        "opponent": str(first.get("opponent", opp_spec)),
        "spec": str(first.get("spec", opp_spec)),
        "control_mode": str(first.get("control_mode", "fixed_level")),
        "status": "completed",
        "games": int(total_g),
        "num_pairs": len(pair_scores),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "score_rate": round(float(score_rate), 5),
        "avg_disc_diff": round(float(avg_disc), 4),
        "elo_diff": round(float(elo), 2),
        "elo_ci95_analytical": [round(float(elo_lo_ana), 2), round(float(elo_hi_ana), 2)],
        "elo_ci95_bootstrap": [round(float(boot_lo), 2), round(float(boot_hi), 2)],
        "bootstrap_resamples": int(n_boot),
        "pair_outcomes": pair_outcomes,
        "pentanomial_z": z_mc["pentanomial_z"],
        "p_value_pentanomial": z_mc["p_value_pentanomial"],
        "mcnemar_pos_pairs": int(z_mc["mcnemar_pos_pairs"]),
        "mcnemar_neg_pairs": int(z_mc["mcnemar_neg_pairs"]),
        "mcnemar_chi2": z_mc["mcnemar_chi2"],
        "p_value_mcnemar": z_mc["p_value_mcnemar"],
        "sprt": sprt,
        "bot_elapsed_sec": round(float(bot_sec), 3),
        "bot_moves": int(bot_moves),
        "bot_ms_per_move": round(float(bot_ms), 3),
        "opp_elapsed_sec": round(float(opp_sec), 3),
        "opp_moves": int(opp_moves),
        "opp_ms_per_move": round(float(opp_ms), 3),
        "clock_ratio": round(float(clock_ratio), 4),
        "bot_ms_le_opp_ms": bot_ms_le_opp_ms,
        "num_shards": len(completed),
        "fast_frontier_used": any(bool(d.get("fast_frontier_used", False)) for d in completed),
        "book_used": any(bool(d.get("book_used", False)) for d in completed),
        "exact_endgame": int(first.get("exact_endgame", 20)),
        "wdl_endgame": int(first.get("wdl_endgame", 28)),
        "transcript_path": str(out_transcript_jsonl),
        "transcript_games": len(records),
    }
    _atomic_write_json(out_json, merged)
    return merged


# ---------------------------------------------------------------------------
# Main 4-GPU Certification Orchestrator
# ---------------------------------------------------------------------------


def run_certification(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    transcripts_dir = out_dir / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)

    opponents = (
        ["pvs:1"]
        if args.smoke
        else [tok.strip() for tok in str(args.opponents).split(",") if tok.strip()]
    )
    total_games = 8 if args.smoke else int(args.games)
    # In `--smoke`, run 2 parallel shards on CPU so real sharding + merge + JSONL sorting are verified!
    eff_shards = (
        2
        if args.smoke
        else max(1, min(int(args.num_gpus), max(1, total_games // 2)))
    )
    eff_device = "cpu" if args.smoke else str(args.device)
    eff_tier = "tiny" if args.smoke else str(args.tier)

    if args.dry_run:
        plan = {
            "dry_run": True,
            "ckpt": str(args.ckpt) if args.ckpt else None,
            "fast_ckpt": str(args.fast_ckpt) if args.fast_ckpt else None,
            "tier": eff_tier,
            "num_gpus": int(args.num_gpus),
            "shards_per_opponent": eff_shards,
            "games_per_opponent": total_games,
            "games_per_shard": total_games // max(1, eff_shards),
            "opponents": opponents,
            "exact_endgame": int(args.exact_endgame),
            "wdl_endgame": int(args.wdl_endgame),
            "exact_leaf_empties": int(args.exact_leaf_empties),
            "batch_leaves": int(args.batch_leaves),
            "sims": int(args.sims),
            "bot_time_scale": float(args.bot_time_scale),
            "clock_slack": float(args.clock_slack),
            "bootstrap_resamples": int(args.bootstrap_resamples),
            "sprt": {"elo0": args.elo0, "elo1": args.elo1, "alpha": args.sprt_alpha, "beta": args.sprt_beta},
            "out_dir": str(out_dir),
        }
        plan_path = out_dir / "certification_dry_run_plan.json"
        _atomic_write_json(plan_path, plan)
        print(json.dumps(plan, indent=2), flush=True)
        return plan

    t0 = time.perf_counter()
    py = sys.executable
    matches: list[dict[str, Any]] = []

    print("=" * 94, flush=True)
    print(
        f"OFFICIAL WORLD-#1 CERTIFICATION GAUNTLET | {total_games}g/opp x {len(opponents)} opps | "
        f"shards={eff_shards} | tier={eff_tier} | Ex{args.exact_endgame}+WDL{args.wdl_endgame}",
        flush=True,
    )
    print("=" * 94, flush=True)

    for idx_opp, opp_spec in enumerate(opponents):
        slug = opp_spec.replace(":", "_").replace(".", "p")
        shard_dir = out_dir / f".shards_{slug}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / f"eval_{slug}.json"
        out_jsonl = transcripts_dir / f"{slug}_games.jsonl"

        procs: list[subprocess.Popen[Any]] = []
        shard_jsons: list[Path] = []
        shard_jsonls: list[Path] = []

        for r in range(eff_shards):
            sj = shard_dir / f"shard_{r}.json"
            st = shard_dir / f"shard_{r}.jsonl"
            env = os.environ.copy()
            if eff_device != "cpu" and torch.cuda.is_available():
                env["CUDA_VISIBLE_DEVICES"] = str(r % max(1, int(args.num_gpus)))
            cmd = [
                py, "-u", str(Path(__file__).resolve()),
                "--worker-shard",
                "--tier", eff_tier,
                "--num-gpus", str(args.num_gpus),
                "--games", str(total_games),
                "--sims", str(args.sims),
                "--exact-endgame", str(args.exact_endgame),
                "--wdl-endgame", str(args.wdl_endgame),
                "--exact-leaf-empties", str(args.exact_leaf_empties),
                "--batch-leaves", str(args.batch_leaves),
                "--bot-time-scale", f"{args.bot_time_scale:.4f}",
                "--worker-rank", str(r),
                "--worker-world-size", str(eff_shards),
                "--worker-opponent", opp_spec,
                "--worker-out", str(sj),
                "--worker-transcript-out", str(st),
                "--device", eff_device,
                "--seed", str(int(args.seed) + idx_opp * 1009),
            ]
            if args.ckpt is not None:
                cmd.extend(["--ckpt", str(args.ckpt)])
            if args.fast_ckpt is not None:
                cmd.extend(["--fast-ckpt", str(args.fast_ckpt)])
            if args.spsa_file is not None:
                cmd.extend(["--spsa-file", str(args.spsa_file)])
            if args.book_file is not None:
                cmd.extend(["--book-file", str(args.book_file)])
            if args.edax_bin is not None:
                cmd.extend(["--edax-bin", str(args.edax_bin)])
            if args.egaroucid_bin is not None:
                cmd.extend(["--egaroucid-bin", str(args.egaroucid_bin)])
            if args.opp_threads is not None:
                cmd.extend(["--opp-threads", str(args.opp_threads)])
            if args.exact_threads is not None:
                cmd.extend(["--exact-threads", str(args.exact_threads)])
            if args.smoke:
                cmd.append("--smoke")

            procs.append(subprocess.Popen(cmd, env=env))
            shard_jsons.append(sj)
            shard_jsonls.append(st)

        for p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Certification shard for {opp_spec!r} exited with rc={rc}")

        merged = merge_certification_shards(
            shard_jsons,
            shard_jsonls,
            out_json=out_json,
            out_transcript_jsonl=out_jsonl,
            opp_spec=opp_spec,
            elo0=float(args.elo0),
            elo1=float(args.elo1),
            sprt_alpha=float(args.sprt_alpha),
            sprt_beta=float(args.sprt_beta),
            n_boot=int(args.bootstrap_resamples),
            clock_slack=float(args.clock_slack),
            seed=int(args.seed) + idx_opp * 1009,
        )
        matches.append(merged)
        if merged.get("status") == "completed":
            ci = merged["elo_ci95_bootstrap"]
            sp = merged["sprt"]
            print(
                f"[CERT] {merged['opponent']:<24s} | {merged['wins']:3d}-{merged['draws']:3d}-{merged['losses']:3d} "
                f"({merged['score_rate']*100:5.1f}%) | Elo={merged['elo_diff']:+6.1f} [{ci[0]:+6.1f},{ci[1]:+6.1f}] | "
                f"p_pent={merged['p_value_pentanomial']:.2e} p_mc={merged['p_value_mcnemar']:.2e} | "
                f"SPRT={sp['decision']} (LLR={sp['llr']:+.2f}) | "
                f"clock={merged['bot_ms_per_move']:.1f}/{merged['opp_ms_per_move']:.1f}ms ({merged['clock_ratio']:.2f}x)",
                flush=True,
            )
        else:
            print(f"[CERT] {opp_spec:<24s} | status={merged.get('status')}", flush=True)

    verdict = evaluate_world1_certification(
        matches,
        clock_slack=float(args.clock_slack),
        require_official_egaroucid=(not args.smoke),
    )

    report = {
        "campaign": "world1_certification_gauntlet",
        "ckpt": str(args.ckpt) if args.ckpt else None,
        "fast_ckpt": str(args.fast_ckpt) if args.fast_ckpt else None,
        "spsa_file": str(args.spsa_file) if args.spsa_file else None,
        "book_file": str(args.book_file) if args.book_file else None,
        "tier": eff_tier,
        "games_per_opponent": total_games,
        "shards_per_opponent": eff_shards,
        "exact_endgame": int(args.exact_endgame),
        "wdl_endgame": int(args.wdl_endgame),
        "bootstrap_resamples": int(args.bootstrap_resamples),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "WORLD_NUMBER_1_CERTIFIED": verdict["WORLD_NUMBER_1_CERTIFIED"],
        "verdict": verdict,
        "matches": matches,
    }
    report_path = out_dir / "certification_report.json"
    _atomic_write_json(report_path, report)

    print("=" * 94, flush=True)
    print(
        f"VERDICT: WORLD_NUMBER_1_CERTIFIED = {report['WORLD_NUMBER_1_CERTIFIED']} "
        f"(elapsed={report['elapsed_sec']:.1f}s) -> {report_path}",
        flush=True,
    )
    for rline in verdict["certification_reasons"]:
        print(f"  - {rline}", flush=True)
    print("=" * 94, flush=True)
    return report


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Official 4-GPU Sharded 1,000-Game Uncontested World-#1 Othello Certification Gauntlet."
    )
    p.add_argument("--ckpt", type=Path, default=None, help="Path to champion `HopfV6MetaNet` checkpoint.")
    p.add_argument("--fast-ckpt", type=Path, default=None, help="Optional Fast Frontier Net (`fast_frontier.pt`) for Dual-Tier search.")
    p.add_argument("--tier", type=str, default="champ", choices=("tiny", "small", "fast", "heavy", "champ"))
    p.add_argument(
        "--opponents",
        type=str,
        default="edax:21,egaroucid:21,egaroucid:1s,egaroucid:5s,egaroucid:15s",
        help="Comma-separated official opponent specs.",
    )
    p.add_argument("--games", type=int, default=1000, help="Paired XOT games per opponent (1000 = 500 openings x 2 colors).")
    p.add_argument("--num-gpus", type=int, default=4, help="Number of parallel GPU shards (default 4 on 4x H100).")
    p.add_argument("--sims", type=int, default=4096, help="MCTS simulations for fixed-level opponents.")
    p.add_argument("--exact-endgame", type=int, default=20, help="Exact score endgame horizon (20..24).")
    p.add_argument("--wdl-endgame", type=int, default=28, help="Exact WDL endgame horizon (27..30).")
    p.add_argument("--exact-leaf-empties", type=int, default=10, help="Leaf exact-solver cap.")
    p.add_argument("--batch-leaves", type=int, default=64, help="GPU super-batch leaf size.")
    p.add_argument("--bot-time-scale", type=float, default=0.95, help="Wall-clock target multiplier ensuring strict bot_ms <= opp_ms.")
    p.add_argument("--clock-slack", type=float, default=1.00, help="Strict equal-clock ratio cap (default 1.00 => bot_ms <= opp_ms).")
    p.add_argument("--spsa-file", type=Path, default=None)
    p.add_argument("--book-file", type=Path, default=None)
    p.add_argument("--edax-bin", type=Path, default=None)
    p.add_argument("--egaroucid-bin", type=Path, default=None)
    p.add_argument("--opp-threads", type=int, default=None)
    p.add_argument("--exact-threads", type=int, default=None)

    # Gold-standard statistical thresholds
    p.add_argument("--elo0", type=float, default=0.0, help="SPRT H0 Elo.")
    p.add_argument("--elo1", type=float, default=20.0, help="SPRT H1 Elo (+20 Elo superiority).")
    p.add_argument("--sprt-alpha", type=float, default=0.05)
    p.add_argument("--sprt-beta", type=float, default=0.05)
    p.add_argument("--bootstrap-resamples", type=int, default=10_000)

    p.add_argument("--out-dir", type=Path, default=_ROOT / "runs" / "world1_certification_1000g")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--seed", type=int, default=202604)
    p.add_argument("--smoke", action="store_true", default=False, help="Fast 8g 2-shard CPU smoke test vs pvs:1 (<10s).")
    p.add_argument("--dry-run", action="store_true", default=False)

    # Internal shard worker flags
    p.add_argument("--worker-shard", action="store_true", default=False)
    p.add_argument("--worker-rank", type=int, default=0)
    p.add_argument("--worker-world-size", type=int, default=1)
    p.add_argument("--worker-opponent", type=str, default="")
    p.add_argument("--worker-out", type=Path, default=None)
    p.add_argument("--worker-transcript-out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> Any:
    args = parse_args(argv)
    if args.worker_shard:
        return _run_worker_shard(args)
    return run_certification(args)


if __name__ == "__main__":
    main()
