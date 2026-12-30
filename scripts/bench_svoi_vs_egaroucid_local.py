#!/usr/bin/env python3
"""Strict Equal-Wall-Clock Empirical Proof Harness: `SVoI-F_BV` vs Flat PUCT & Official Egaroucid 7.8.2.

100% Clean-Room Original Engineering — Division 4 Evaluation & Adversarial Red-Team Lead.

Rigorous 2-Part Local Proof on Frozen `HopfV5-XL` Weights (`hopf_v5_xl_rl_champion_best.pt`):
  - **Test A (Pure Algorithm Isolation):**
    `SVoIMetaOthelloPlayer` (`SVoI-F_BV`: C++20 D4-Canonical Transposition-DAG + F_BV Minimax +
    Exact [L, U] Pruning + Analytical Bayes-VoI + `Ex18+WDL24` + VoI Early-Stop Time Banking)
    vs. Track-1 Flat `FastCppPUCTPlayer` (`Ex18`, flat clock) on paired unseen XOT openings at
    identical per-move wall-clock budget (default `150 ms/move`).
    Logs W-D-L, Elo + 95% paired bootstrap CI, `clock_ratio = ms_svoi / ms_flat`, transposition
    hit rate %, VoI early-stop rate %, and WDL24 proof hits.
  - **Test B (Direct Local Showdown vs Official `Egaroucid 7.8.2 SIMD`, `-nobook`):**
    Runs BOTH Track-1 Flat `HopfV5-XL` AND `SVoI-F_BV` `HopfV5-XL` on the EXACT SAME paired
    unseen XOT openings against official `Egaroucid 7.8.2 L12 / L15` (auto-discovered via
    `find_egaroucid_binary()`), computing exact Elo lift vs Egaroucid AND auditing `bot_ms <= opp_ms`.

Windows RTX 4050 Move-1 Hygiene:
  Calls `torch._C._jit_override_can_fuse_on_gpu(False)` + `optimize_hopf_v5_for_inference(raw_model)`
  with explicit dummy warmup so Move-1 latency is ~1s instead of ~150s!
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
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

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
from othello_hopf.models.hopf_v5_xl import build_hopf_v5_tier  # noqa: E402
from othello_hopf.search.championship_othello import (  # noqa: E402
    ChampionshipOthelloConfig,
    ChampionshipOthelloPlayer,
    run_championship_gauntlet,
)
from othello_hopf.search.edax_bridge import (  # noqa: E402
    EgaroucidPlayer,
    find_egaroucid_binary,
)
from othello_hopf.search.fast_hybrid_search import (  # noqa: E402
    FastCppPUCTPlayer,
    FastHybridConfig,
    has_cpp_tree,
    load_model_checkpoint,
)

try:
    from othello_hopf.kernels.triton_hopf_v5 import optimize_hopf_v5_for_inference  # noqa: E402
except Exception:
    optimize_hopf_v5_for_inference = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Lazy Discovery of Peer `SVoIMetaOthelloPlayer` (Graceful Fallback If Pending)
# ---------------------------------------------------------------------------

_SVOI_CANDIDATE_MODULES: tuple[str, ...] = (
    "othello_hopf.search.svoi_meta_search",
    "othello_hopf.search.svoi_meta",
    "othello_hopf.search.svoi_search",
    "othello_hopf.search.svoi_othello",
    "othello_hopf.search.championship_othello",
    "othello_hopf.meta.svoi_meta_search",
    "othello_hopf.meta.svoi_search",
)


def _discover_svoi_player_classes() -> tuple[Optional[type], Optional[type], str]:
    """Lazily locate `(SVoIMetaOthelloPlayer, SVoIConfigClass, module_path)`."""
    for mod_name in _SVOI_CANDIDATE_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        player_cls = getattr(mod, "SVoIMetaOthelloPlayer", None)
        if player_cls is not None:
            cfg_cls = (
                getattr(mod, "SVoIMetaOthelloConfig", None)
                or getattr(mod, "SVoIMetaConfig", None)
                or getattr(mod, "SVoIConfig", None)
                or getattr(mod, "SVoISearchConfig", None)
            )
            return player_cls, cfg_cls, mod_name
    return None, None, "fallback_championship_othello"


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


def _two_sided_win_pvalue(wins: int, draws: int, losses: int) -> float:
    n = wins + draws + losses
    if n <= 0:
        return 1.0
    p = (wins + 0.5 * draws) / float(n)
    var = (wins * (1.0 - p) ** 2 + draws * (0.5 - p) ** 2 + losses * (0.0 - p) ** 2) / max(1.0, float(n))
    se = math.sqrt(max(1e-12, var / float(n)))
    z = abs(p - 0.5) / se
    return float(math.erfc(z / math.sqrt(2.0)))


def _extract_svoi_telemetry(player: Any) -> dict[str, Any]:
    """Extract normalized SVoI telemetry (transposition hit %, VoI early-stop %, WDL hits)."""
    raw: dict[str, Any] = {}
    stats_obj = getattr(player, "stats", None)
    if stats_obj is not None:
        if callable(getattr(stats_obj, "to_dict", None)):
            raw = dict(stats_obj.to_dict())
        elif dataclasses.is_dataclass(stats_obj):
            raw = dataclasses.asdict(stats_obj)
        elif hasattr(stats_obj, "__dict__"):
            raw = {k: v for k, v in vars(stats_obj).items() if isinstance(v, (int, float, str, bool))}
    elif callable(getattr(player, "get_stats", None)):
        raw = dict(player.get_stats())

    # Also aggregate C++20 MC-DAG SVoI counters from `player._cpp_backend` when delegated
    cpp_b = getattr(player, "_cpp_backend", None)
    cpp_tt_hits = int(getattr(cpp_b, "_svoi_total_tt_hits", 0)) if cpp_b is not None else 0
    cpp_tt_probes = int(getattr(cpp_b, "_svoi_total_tt_probes", 0)) if cpp_b is not None else 0
    cpp_pruned = int(getattr(cpp_b, "_svoi_total_pruned_edges", 0)) if cpp_b is not None else 0
    cpp_es = int(getattr(cpp_b, "_svoi_early_stops", 0)) if cpp_b is not None else 0

    # 1. Transposition-DAG hit rate (%)
    py_tt_hits = int(raw.get("tt_hits", raw.get("dag_hits", raw.get("transposition_hits", 0))))
    py_tt_lookups = int(raw.get("tt_lookups", raw.get("dag_lookups", raw.get("transposition_lookups", 0))))
    tot_tt_hits = py_tt_hits + cpp_tt_hits
    tot_tt_probes = py_tt_lookups + cpp_tt_probes
    if tot_tt_probes > 0:
        tt_pct = 100.0 * float(tot_tt_hits) / float(tot_tt_probes)
    elif "transposition_hit_rate_pct" in raw:
        tt_pct = float(raw["transposition_hit_rate_pct"])
    elif "tt_hit_rate" in raw:
        val = float(raw["tt_hit_rate"])
        tt_pct = val * 100.0 if val <= 1.0 else val
    else:
        tt_pct = 0.0

    # 2. VoI early-stop rate (%)
    es_cnt = int(raw.get("voi_early_stops", raw.get("early_stops", 0))) + cpp_es
    n_search = int(raw.get("neural_searches", raw.get("positions_searched", 0)))
    if n_search > 0 and es_cnt > 0:
        es_pct = 100.0 * float(es_cnt) / float(n_search)
    elif "voi_early_stop_rate_pct" in raw:
        es_pct = float(raw["voi_early_stop_rate_pct"])
    else:
        es_pct = 0.0

    # 3. WDL24 proof hits & exact hits
    wdl_hits = int(raw.get("wdl_hits", raw.get("wdl_root_hits", raw.get("wdl_proof_hits", raw.get("wdl24_hits", 0)))))
    exact_hits = int(raw.get("exact_hits", raw.get("exact_root_hits", 0)))
    neural_searches = n_search

    return {
        "transposition_hit_rate_pct": round(tt_pct, 2),
        "tt_hits": tot_tt_hits,
        "tt_probes": tot_tt_probes,
        "pruned_edges": cpp_pruned,
        "voi_early_stop_rate_pct": round(es_pct, 2),
        "voi_early_stops": es_cnt,
        "wdl24_proof_hits": wdl_hits,
        "exact_root_hits": exact_hits,
        "neural_searches": neural_searches,
        "raw_stats": raw,
    }


# ---------------------------------------------------------------------------
# Frozen HopfV5-XL Loader + Windows RTX 4050 Move-1 Warmup
# ---------------------------------------------------------------------------


def load_frozen_xl_model(
    ckpt_path: Path,
    device: torch.device,
    *,
    smoke_tiny: bool = False,
) -> tuple[torch.nn.Module, str]:
    """Load frozen `HopfV5-XL` weights with Windows JIT-fuser disable & Triton/BF16 warmup."""
    if hasattr(torch._C, "_jit_override_can_fuse_on_gpu"):
        torch._C._jit_override_can_fuse_on_gpu(False)

    if smoke_tiny or not ckpt_path.exists():
        # Fast fallback only if explicitly requested or checkpoint missing
        raw_model = build_hopf_v5_tier("fast").to(device).eval()
        tag = "HopfV5-Fast(smoke_fallback)"
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "config" in ckpt and "model_type" in ckpt:
            raw_model, _ = load_model_checkpoint(ckpt_path, device=device)
        else:
            state = ckpt.get("ema_state", ckpt.get("state_dict", ckpt.get("model_state", ckpt)))
            raw_model = build_hopf_v5_tier("xl").to(device).eval()
            raw_model.load_state_dict(state, strict=True)
        tag = f"HopfV5-XL({ckpt_path.name})"

    if device.type == "cuda" and optimize_hopf_v5_for_inference is not None:
        try:
            opt_m = optimize_hopf_v5_for_inference(raw_model)
            if opt_m is not None:
                raw_model = opt_m
        except Exception as exc:
            print(f"[warmup] optimize_hopf_v5_for_inference fallback ({exc})", flush=True)

    # Explicit 2-step warmup to keep Windows Move-1 latency ~1s
    raw_model.eval()
    with torch.no_grad():
        x_sp = torch.zeros((4, 15, 8, 8), device=device, dtype=torch.float32)
        x_gl = torch.zeros((4, 6), device=device, dtype=torch.float32)
        use_amp = device.type == "cuda"
        amp_dt = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
            for _ in range(2):
                raw_model(x_sp, x_gl)
        if use_amp:
            torch.cuda.synchronize()

    return raw_model, tag


def build_svoi_player(
    model: torch.nn.Module,
    *,
    device: torch.device,
    move_ms: float,
    exact_root: int,
    wdl_root: int,
    exact_threads: int,
    max_sims: int,
    seed: int,
) -> tuple[Any, str]:
    """Build native `SVoIMetaOthelloPlayer` when installed, else `ChampionshipOthelloPlayer` fallback."""
    player_cls, cfg_cls, src_mod = _discover_svoi_player_classes()

    if player_cls is not None:
        try:
            if cfg_cls is not None and dataclasses.is_dataclass(cfg_cls):
                valid = {f.name for f in dataclasses.fields(cfg_cls)}
                cand = {
                    "num_simulations": int(max_sims),
                    "max_simulations": int(max_sims),
                    "batch_leaves": 32,
                    "base_time_ms": float(move_ms),
                    "time_budget_ms": float(move_ms),
                    "move_time_ms": float(move_ms),
                    "exact_root_empties": int(exact_root),
                    "exact_score_empties": int(exact_root),
                    "wdl_root_empties": int(wdl_root),
                    "exact_wdl_empties": int(wdl_root),
                    "exact_leaf_empties": min(12, max(0, int(exact_root) - 2)) if exact_root > 0 else 0,
                    "exact_threads": int(exact_threads),
                    "wdl_time_cap_ms": max(150.0, float(move_ms) * 2.0),
                    "use_transposition_dag": True,
                    "use_d4_transpositions": True,
                    "use_voi_early_stop": True,
                    "use_time_banking": True,
                    "use_amp": (device.type == "cuda"),
                    "use_cuda_graph": (device.type == "cuda"),
                    "use_triton_opt": (device.type == "cuda"),
                }
                cfg_obj = cfg_cls(**{k: v for k, v in cand.items() if k in valid})
                sig = inspect.signature(player_cls.__init__)
                kw: dict[str, Any] = {}
                if "config" in sig.parameters:
                    kw["config"] = cfg_obj
                elif "cfg" in sig.parameters:
                    kw["cfg"] = cfg_obj
                if "device" in sig.parameters:
                    kw["device"] = device
                if "name" in sig.parameters:
                    kw["name"] = f"SVoI-F_BV_Ex{exact_root}_WDL{wdl_root}"
                if "seed" in sig.parameters:
                    kw["seed"] = seed
                return player_cls(model, **kw), f"native_svoi_meta ({src_mod})"
            return player_cls(model, device=device, name=f"SVoI-F_BV_Ex{exact_root}_WDL{wdl_root}"), f"native_svoi_meta ({src_mod})"
        except Exception as exc:
            print(f"[warn] Native SVoIMetaOthelloPlayer init failed ({exc}); falling back to ChampionshipOthelloPlayer.", flush=True)

    # Graceful fallback (explicitly tagged in report so zero silent misattribution!)
    leaf_e = min(12, max(0, int(exact_root) - 2)) if exact_root > 0 else 0
    fb_cfg = ChampionshipOthelloConfig(
        num_simulations=int(max_sims),
        batch_leaves=32,
        exact_root_empties=int(exact_root),
        wdl_root_empties=int(wdl_root),
        exact_leaf_empties=leaf_e,
        exact_threads=int(exact_threads),
        wdl_time_cap_ms=max(150.0, float(move_ms) * 2.0),
        base_time_ms=float(move_ms),
        use_cpp_tree=has_cpp_tree(),
        use_amp=(device.type == "cuda"),
        use_cuda_graph=(device.type == "cuda"),
        use_triton_opt=False,
    )
    return (
        ChampionshipOthelloPlayer(
            model,
            config=fb_cfg,
            device=device,
            name=f"SVoI_Fallback_Ex{exact_root}_WDL{wdl_root}",
            seed=seed,
        ),
        "fallback_championship_othello",
    )


def build_flat_track1_player(
    model: torch.nn.Module,
    *,
    device: torch.device,
    move_ms: float,
    exact_root: int,
    exact_threads: int,
    max_sims: int,
    seed: int,
) -> FastCppPUCTPlayer:
    """Build Track-1 Flat `FastCppPUCTPlayer` baseline (`Ex18`, NO WDL24, flat clock)."""
    leaf_e = min(12, max(0, int(exact_root) - 2)) if exact_root > 0 else 0
    return FastCppPUCTPlayer(
        model,
        config=FastHybridConfig(
            num_simulations=int(max_sims),
            batch_leaves=32,
            exact_root_empties=int(exact_root),
            exact_leaf_empties=leaf_e,
            exact_threads=int(exact_threads),
            time_budget_ms=float(move_ms),
            use_amp=(device.type == "cuda"),
            use_cuda_graph=(device.type == "cuda"),
            use_triton_opt=False,
        ),
        device=device,
        name=f"Track1_Flat_Ex{exact_root}",
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Main 2-Test Strict Equal-Wall-Clock Proof Harness
# ---------------------------------------------------------------------------


def _make_unseen_openings(num_games: int, seed: int) -> list[XOTOpening]:
    n_open = max(1, int(num_games) // 2)
    ops = generate_balanced_xot_openings(
        num_openings=n_open,
        ply=8,
        seed=seed,
        eval_depth=2 if n_open <= 4 else 4,
        max_abs_eval=3.0,
    )
    if len(ops) < n_open:
        ops.extend(
            generate_balanced_xot_openings(
                num_openings=n_open - len(ops),
                ply=8,
                seed=seed + 10_000,
                eval_depth=0,
            )
        )
    return ops[:n_open]


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    if args.smoke:
        if args.device == "auto":
            args.device = "cpu"
        args.num_games_a = min(args.num_games_a, 2)
        args.num_games_b = min(args.num_games_b, 2)
        args.move_ms = min(args.move_ms, 30.0)
        args.max_sims = min(args.max_sims, 16)
        args.exact_root = min(args.exact_root, 8)
        args.wdl_root = min(args.wdl_root, 10)
        args.exact_threads = 2
        args.egaroucid_levels = args.egaroucid_levels_smoke
        args.smoke_tiny = True

    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 86, flush=True)
    print(
        f"SVoI-F_BV Strict Equal-Wall-Clock Local Proof Harness | device={device} | "
        f"move_ms={args.move_ms:.1f} | Ex{args.exact_root}+WDL{args.wdl_root} | smoke={args.smoke}",
        flush=True,
    )
    print("=" * 86, flush=True)

    # Load frozen weights identically for BOTH players (zero weight advantage!)
    t_load = time.perf_counter()
    model_a, model_tag = load_frozen_xl_model(Path(args.ckpt), device, smoke_tiny=args.smoke_tiny)
    model_b, _ = load_frozen_xl_model(Path(args.ckpt), device, smoke_tiny=args.smoke_tiny)
    load_sec = round(time.perf_counter() - t_load, 2)
    print(f"[init] Loaded frozen model {model_tag} x2 + warmup in {load_sec}s", flush=True)

    player_svoi, svoi_backend = build_svoi_player(
        model_a,
        device=device,
        move_ms=args.move_ms,
        exact_root=args.exact_root,
        wdl_root=args.wdl_root,
        exact_threads=args.exact_threads,
        max_sims=args.max_sims,
        seed=args.seed,
    )
    player_flat = build_flat_track1_player(
        model_b,
        device=device,
        move_ms=args.move_ms,
        exact_root=args.exact_root,
        exact_threads=args.exact_threads,
        max_sims=args.max_sims,
        seed=args.seed + 1,
    )
    print(f"[init] SVoI backend: {svoi_backend} | Player A={player_svoi.name} | Player B={player_flat.name}", flush=True)

    report: dict[str, Any] = {
        "benchmark": "svoi_vs_egaroucid_local",
        "smoke": bool(args.smoke),
        "device": str(device),
        "model": model_tag,
        "ckpt": str(args.ckpt),
        "svoi_backend": svoi_backend,
        "config": {
            "move_ms": float(args.move_ms),
            "exact_root": int(args.exact_root),
            "wdl_root": int(args.wdl_root),
            "exact_threads": int(args.exact_threads),
            "max_sims": int(args.max_sims),
            "num_games_a": int(args.num_games_a),
            "num_games_b": int(args.num_games_b),
            "egaroucid_levels": args.egaroucid_levels,
            "seed": int(args.seed),
        },
        "load_and_warmup_sec": load_sec,
    }

    try:
        # -------------------------------------------------------------------
        # TEST A: Pure Algorithm Isolation (SVoI-F_BV vs Track-1 Flat PUCT)
        # -------------------------------------------------------------------
        if not args.skip_test_a:
            print(
                f"\n--- TEST A: Pure Algorithm Isolation ({args.num_games_a}g paired unseen XOT @ {args.move_ms:.0f}ms/mv) ---",
                flush=True,
            )
            ops_a = _make_unseen_openings(args.num_games_a, seed=args.seed)
            rep_a = run_championship_gauntlet(
                player_svoi,
                opponents=[player_flat],
                openings=ops_a,
                seed=args.seed,
                verbose=True,
            )
            m_a = rep_a["matches"][0]
            m_a["p_value_two_sided"] = round(
                _two_sided_win_pvalue(int(m_a["wins"]), int(m_a["draws"]), int(m_a["losses"])), 6
            )
            m_a["clock_fair_le_105"] = bool(float(m_a.get("clock_ratio", 0.0)) <= 1.05)
            telem_a = _extract_svoi_telemetry(player_svoi)
            report["test_a_pure_algo_isolation"] = {
                "match": m_a,
                "svoi_telemetry": telem_a,
            }
            print(
                f"[Test A] {m_a['wins']}-{m_a['draws']}-{m_a['losses']} | "
                f"Elo={m_a['elo_diff']:+.1f} boot95={m_a['elo_ci95_bootstrap']} p={m_a['p_value_two_sided']:.4g} | "
                f"clock_ratio={m_a['clock_ratio']:.3f}x | TT_hit={telem_a['transposition_hit_rate_pct']:.1f}% | "
                f"VoI_early_stop={telem_a['voi_early_stop_rate_pct']:.1f}% | WDL_hits={telem_a['wdl24_proof_hits']}",
                flush=True,
            )

        # -------------------------------------------------------------------
        # TEST B: Direct Showdown vs Official Egaroucid 7.8.2 SIMD (-nobook)
        # -------------------------------------------------------------------
        eg_bin = find_egaroucid_binary(args.egaroucid_bin)
        if args.skip_test_b:
            report["test_b_vs_egaroucid"] = {"status": "skipped_by_flag"}
        elif eg_bin is None:
            report["test_b_vs_egaroucid"] = {
                "status": "skipped_egaroucid_not_found",
                "hint": "Place Egaroucid_for_Console_7_8_2_SIMD.exe in third_party/egaroucid/bin or pass --egaroucid-bin.",
            }
            print("\n[Test B] Egaroucid binary not found; skipped cleanly.", flush=True)
        else:
            levels = [int(tok.strip()) for tok in str(args.egaroucid_levels).split(",") if tok.strip()]
            ops_b = _make_unseen_openings(args.num_games_b, seed=args.seed + 7777)
            print(
                f"\n--- TEST B: Official Egaroucid Showdown ({eg_bin.name}, -nobook, levels={levels}, {len(ops_b)*2}g/level) ---",
                flush=True,
            )
            level_results: list[dict[str, Any]] = []
            for lvl in levels:
                eg_opp_flat = EgaroucidPlayer(
                    level=lvl,
                    egaroucid_bin=eg_bin,
                    threads=args.egaroucid_threads,
                    use_book=False,
                    name=f"Egaroucid-7.8.2-L{lvl}(nobook,t={args.egaroucid_threads})",
                )
                eg_opp_svoi = EgaroucidPlayer(
                    level=lvl,
                    egaroucid_bin=eg_bin,
                    threads=args.egaroucid_threads,
                    use_book=False,
                    name=f"Egaroucid-7.8.2-L{lvl}(nobook,t={args.egaroucid_threads})",
                )
                try:
                    rep_flat = run_championship_gauntlet(
                        player_flat,
                        opponents=[eg_opp_flat],
                        openings=ops_b,
                        seed=args.seed + lvl,
                        verbose=True,
                    )
                    rep_svoi = run_championship_gauntlet(
                        player_svoi,
                        opponents=[eg_opp_svoi],
                        openings=ops_b,
                        seed=args.seed + lvl,
                        verbose=True,
                    )
                finally:
                    _close_quietly(eg_opp_flat)
                    _close_quietly(eg_opp_svoi)

                mf = rep_flat["matches"][0]
                ms = rep_svoi["matches"][0]
                mf["p_value_two_sided"] = round(_two_sided_win_pvalue(mf["wins"], mf["draws"], mf["losses"]), 6)
                ms["p_value_two_sided"] = round(_two_sided_win_pvalue(ms["wins"], ms["draws"], ms["losses"]), 6)
                mf["bot_ms_le_opp_ms"] = bool(float(mf["bot_ms_per_move"]) <= float(mf["opp_ms_per_move"]))
                ms["bot_ms_le_opp_ms"] = bool(float(ms["bot_ms_per_move"]) <= float(ms["opp_ms_per_move"]))
                delta_elo = round(float(ms["elo_diff"]) - float(mf["elo_diff"]), 2)
                delta_score = round(float(ms["score_rate"]) - float(mf["score_rate"]), 4)
                entry = {
                    "egaroucid_level": lvl,
                    "egaroucid_bin": str(eg_bin),
                    "openings_paired": len(ops_b),
                    "flat_vs_egaroucid": mf,
                    "svoi_vs_egaroucid": ms,
                    "svoi_minus_flat_elo": delta_elo,
                    "svoi_minus_flat_score_rate": delta_score,
                    "svoi_telemetry_cumulative": _extract_svoi_telemetry(player_svoi),
                }
                level_results.append(entry)
                print(
                    f"[Test B L{lvl}] Flat={mf['elo_diff']:+.1f} ({mf['bot_ms_per_move']:.1f} vs {mf['opp_ms_per_move']:.1f}ms) | "
                    f"SVoI={ms['elo_diff']:+.1f} ({ms['bot_ms_per_move']:.1f} vs {ms['opp_ms_per_move']:.1f}ms, "
                    f"bot<=opp:{ms['bot_ms_le_opp_ms']}) | Delta={delta_elo:+.1f} Elo",
                    flush=True,
                )

            report["test_b_vs_egaroucid"] = {
                "status": "completed",
                "egaroucid_bin": str(eg_bin),
                "levels": level_results,
            }
    finally:
        _close_quietly(player_svoi)
        _close_quietly(player_flat)

    report["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_json = out_dir / "svoi_vs_egaroucid_report.json"
    _atomic_write_json(out_json, report)
    print(f"\n[done] Saved strict proof report -> {out_json} ({report['total_elapsed_sec']}s)", flush=True)
    return report


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Strict Equal-Wall-Clock Proof Harness: SVoI-F_BV vs Flat PUCT & Egaroucid 7.8.2.")
    p.add_argument(
        "--ckpt",
        type=str,
        default=str(_ROOT / "runs" / "tier3_4xh100_6hr" / "checkpoints" / "hopf_v5_xl_rl_champion_best.pt"),
    )
    p.add_argument("--out-dir", type=Path, default=_ROOT / "runs" / "local_track2_experiments" / "svoi_vs_egaroucid_local")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--move-ms", type=float, default=150.0, help="Identical per-move clock budget in ms.")
    p.add_argument("--max-sims", type=int, default=4096)
    p.add_argument("--exact-root", type=int, default=18)
    p.add_argument("--wdl-root", type=int, default=24)
    p.add_argument("--exact-threads", type=int, default=8)
    p.add_argument("--num-games-a", type=int, default=40, help="Paired games for Test A (SVoI vs Flat).")
    p.add_argument("--num-games-b", type=int, default=40, help="Paired games per Egaroucid level for Test B.")
    p.add_argument("--egaroucid-levels", type=str, default="12,15")
    p.add_argument("--egaroucid-levels-smoke", type=str, default="6")
    p.add_argument("--egaroucid-threads", type=int, default=4)
    p.add_argument("--egaroucid-bin", type=Path, default=None)
    p.add_argument("--skip-test-a", action="store_true", default=False)
    p.add_argument("--skip-test-b", action="store_true", default=False)
    p.add_argument("--smoke", action="store_true", default=False, help="Fast 2-game CPU smoke verification.")
    p.add_argument("--smoke-tiny", action="store_true", default=False, help="Use tiny fast model for CPU smoke.")
    p.add_argument("--seed", type=int, default=20261228)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    return run_benchmark(parse_args(argv))


if __name__ == "__main__":
    main()
