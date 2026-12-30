#!/usr/bin/env python3
"""Multi-GPU Sharded Deep 14-18-Ply Retrograde XOT Opening Book Builder.

Builds a championship canonical D4-invariant lossless-line XOT opening book across up to
10,784+ balanced XOT openings using parallel `SVoIMetaOthelloPlayer` GPU workers
(Flash-CTC + B=64 + CUDAGraph), merges all GPU shards via `XOTOpeningBook.merge_books`,
runs full topological retrograde negamax DAG backup, and writes compact `.xbook` + JSON
summary telemetry.

Examples:
    # Fast CPU verification (< 10s, exercises 2-shard merge + retrograde DAG + .xbook I/O):
    python scripts/build_grandmaster_xot_book.py --smoke --out runs/smoke_book/smoke.xbook

    # Full 4x H100 16-ply Grandmaster XOT book (8-ply XOT + 8 expanded plies = 16-ply):
    python scripts/build_grandmaster_xot_book.py \
        --ckpt runs/run017/phase3_champ.pt \
        --num-gpus 4 --openings 10784 --expand-plies 8 \
        --sims 1024 --batch-leaves 64 --deviation-margin 2.5 \
        --out runs/grandmaster_xot_book/xot_16ply.xbook
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
import torch.multiprocessing as mp
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from othello_hopf.game.xot import (  # noqa: E402
    XOTOpening,
    generate_balanced_xot_openings,
    load_xot_file,
)
from othello_hopf.search.svoi_meta_search import (  # noqa: E402
    SVoIMetaConfig,
    SVoIMetaOthelloPlayer,
)
from othello_hopf.search.xot_book import (  # noqa: E402
    XOTOpeningBook,
    canonical_d4_with_sym,
)


# ---------------------------------------------------------------------------
# 1. Universal Checkpoint Loader (HopfV6MetaNet / HopfV6 / HopfV5 / Baseline)
# ---------------------------------------------------------------------------

def _strip_state_dict_prefixes(sd: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in sd.items():
        nk = k
        for pref in ("_orig_mod.", "module."):
            if nk.startswith(pref):
                nk = nk[len(pref) :]
        out[nk] = v
    return out


def load_book_model(
    ckpt_path: Optional[str | Path],
    device: str | torch.device,
    *,
    use_flash_ctc: bool = True,
    smoke_tiny: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load any Othello lab checkpoint cleanly (or build a tiny `HopfV6MetaNet` for `--smoke`)."""
    dev = torch.device(device)
    eff_flash = bool(use_flash_ctc and dev.type == "cuda")

    if ckpt_path is None:
        if not smoke_tiny:
            raise ValueError("`--ckpt` is required unless `--smoke` is set.")
        from othello_hopf.models.hopf_v6 import HopfV6Config
        from othello_hopf.models.hopf_v6_meta import HopfV6MetaConfig, HopfV6MetaNet

        torch.manual_seed(20261229)
        base_cfg = HopfV6Config(
            domain="othello",
            board_size=8,
            complex_dim=24,
            num_blocks=2,
            num_heads=4,
            ffn_mult=2.0,
            stem_ray_channels=4,
            use_perimeter_stem=True,
            use_stability_bc=True,
            use_betti_parity=True,
            attn_mode="hermitian_ctc",
            use_qk_rmsnorm=True,
            use_flash_ctc=eff_flash,
            num_phase_leaves=4,
            head_hidden=48,
            num_dist_bins=129,
            score_min=-64.0,
            score_max=64.0,
        )
        model = HopfV6MetaNet(HopfV6MetaConfig(base=base_cfg)).to(dev).eval()
        return model, {"model_type": "hopf_v6_meta_smoke_tiny"}

    p = Path(ckpt_path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    mtype = str(ck.get("model_type", "")).lower()
    raw_cfg = dict(ck.get("config", {}))

    sd_raw = ck.get("ema_state_dict") or ck.get("ema_state") or ck.get("state_dict") or ck
    if not isinstance(sd_raw, dict):
        raise ValueError(f"Unrecognized checkpoint state dict in {p}")
    sd = _strip_state_dict_prefixes(sd_raw)

    def _filter(cls: type, d: dict[str, Any]) -> dict[str, Any]:
        valid = {f.name for f in dataclasses.fields(cls)}
        return {k: v for k, v in d.items() if k in valid}

    # Detect HopfV6MetaNet via model_type or nested `base` config
    if "v6_meta" in mtype or "metanet" in mtype or ("base" in raw_cfg and isinstance(raw_cfg["base"], dict)):
        from othello_hopf.models.hopf_v6 import HopfV6Config
        from othello_hopf.models.hopf_v6_meta import HopfV6MetaConfig, HopfV6MetaNet

        base_raw = dict(raw_cfg.get("base", raw_cfg))
        b_dict = _filter(HopfV6Config, base_raw)
        if "use_flash_ctc" in {f.name for f in dataclasses.fields(HopfV6Config)}:
            b_dict["use_flash_ctc"] = eff_flash
        b_cfg = HopfV6Config(**b_dict)
        m_dict = {k: v for k, v in raw_cfg.items() if k != "base"}
        m_cfg = HopfV6MetaConfig(base=b_cfg, **_filter(HopfV6MetaConfig, m_dict))
        model = HopfV6MetaNet(m_cfg)
        model.load_state_dict(sd, strict=False)
    elif "v6" in mtype:
        from othello_hopf.models.hopf_v6 import HopfV6Config, HopfV6Net

        b_dict = _filter(HopfV6Config, raw_cfg)
        if "use_flash_ctc" in {f.name for f in dataclasses.fields(HopfV6Config)}:
            b_dict["use_flash_ctc"] = eff_flash
        model = HopfV6Net(HopfV6Config(**b_dict))
        model.load_state_dict(sd, strict=False)
    else:
        from othello_hopf.search.fast_hybrid_search import load_model_checkpoint

        model, ck = load_model_checkpoint(p, device=dev)
        return model, ck

    model.to(dev).eval()
    return model, ck


# ---------------------------------------------------------------------------
# 2. Opening Loading / Generation (Up to 10,784+ Unique Canonical D4 XOTs)
# ---------------------------------------------------------------------------

def load_or_generate_openings(
    *,
    xot_file: Optional[str | Path],
    num_openings: int,
    seed: int,
    opening_eval_depth: int,
    max_abs_eval: float = 3.0,
) -> list[XOTOpening]:
    """Load openings from an XOT transcript file or generate balanced canonical 8-ply XOTs."""
    if xot_file is not None:
        raw = load_xot_file(xot_file, max_openings=num_openings if num_openings > 0 else None)
    else:
        # Fast balanced generation for large suites (10,784+ openings)
        raw = generate_balanced_xot_openings(
            num_openings=num_openings,
            ply=8,
            seed=seed,
            eval_depth=opening_eval_depth,
            max_abs_eval=max_abs_eval,
        )
        if len(raw) < num_openings:
            # Top up without PVS filter if strict balance filter hit max_attempts
            extra = generate_balanced_xot_openings(
                num_openings=num_openings - len(raw),
                ply=8,
                seed=seed + 100_003,
                eval_depth=0,
            )
            raw.extend(extra)

    # Deduplicate modulo exact D4 symmetry so shards never duplicate canonical root openings
    seen: set[tuple[int, int]] = set()
    unique: list[XOTOpening] = []
    for op in raw:
        cp, co, _ = canonical_d4_with_sym(op.P, op.O)
        if (cp, co) not in seen:
            seen.add((cp, co))
            unique.append(op)
    return unique


# ---------------------------------------------------------------------------
# 3. Parallel GPU / CPU Shard Worker
# ---------------------------------------------------------------------------

def _atomic_save_compact(book: XOTOpeningBook, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    book.save_compact(tmp)
    os.replace(tmp, path)
    return path


def _atomic_write_json(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def _run_book_shard(worker_cfg: dict[str, Any]) -> dict[str, Any]:
    """Build one canonical D4 lossless-line opening book shard on a dedicated GPU or CPU."""
    shard_id = int(worker_cfg["shard_id"])
    device_str = str(worker_cfg["device"])
    dev = torch.device(device_str)
    is_cuda = dev.type == "cuda"
    if is_cuda:
        torch.cuda.set_device(dev)

    t0 = time.perf_counter()
    model, ck_meta = load_book_model(
        worker_cfg["ckpt"],
        device=dev,
        use_flash_ctc=bool(worker_cfg["use_flash_ctc"]),
        smoke_tiny=bool(worker_cfg["smoke"]),
    )
    fast_model: Optional[nn.Module] = None
    if worker_cfg.get("fast_ckpt"):
        fast_model, _ = load_book_model(
            worker_cfg["fast_ckpt"],
            device=dev,
            use_flash_ctc=bool(worker_cfg["use_flash_ctc"]),
            smoke_tiny=False,
        )

    svoi_cfg = SVoIMetaConfig(
        num_simulations=int(worker_cfg["sims"]),
        min_simulations=min(24, max(4, int(worker_cfg["sims"]) // 4)),
        batch_leaves=int(worker_cfg["batch_leaves"]),
        svoi_enabled=True,
        f_bv_beta=float(worker_cfg["f_bv_beta"]),
        voi_weight=float(worker_cfg["voi_weight"]),
        voi_stop_thresh=float(worker_cfg["voi_stop_thresh"]),
        use_transposition_cache=True,
        exact_root_empties=int(worker_cfg["exact_root_empties"]),
        wdl_root_empties=int(worker_cfg["wdl_root_empties"]),
        exact_leaf_empties=int(worker_cfg["exact_leaf_empties"]),
        use_cpp_tree=True,
        use_amp=bool(worker_cfg["use_amp"] and is_cuda),
        use_cuda_graph=bool(worker_cfg["use_cuda_graph"] and is_cuda),
        use_triton_opt=bool(worker_cfg["use_flash_ctc"] and is_cuda),
        dirichlet_eps=0.0,  # Pure deterministic evaluation (zero exploration noise in book!)
    )
    player = SVoIMetaOthelloPlayer(
        model=model,
        config=svoi_cfg,
        name=f"BookWorker-s{shard_id}",
        device=dev,
        seed=int(worker_cfg["seed"]) + shard_id * 9973,
        fast_model=fast_model,
    )

    shard_openings = [
        XOTOpening(moves=tuple(m), P=int(p), O=int(o), eval_score=float(ev))
        for m, p, o, ev in worker_cfg["openings_ser"]
    ]

    book = XOTOpeningBook(
        metadata={
            "shard_id": shard_id,
            "device": device_str,
            "model_type": str(ck_meta.get("model_type", "unknown")),
            "sims": int(worker_cfg["sims"]),
            "expand_plies": int(worker_cfg["expand_plies"]),
            "deviation_margin": float(worker_cfg["deviation_margin"]),
        }
    )

    def _log_progress(info: dict[str, Any]) -> None:
        print(
            f"[book shard {shard_id} | {device_str}] "
            f"eval={info['nodes_evaluated']} | canon={info['total_canonical_nodes']} | "
            f"frontier={info['frontier_size']} | transp={info['transpositions_hit']} | "
            f"max_ply={info['max_ply_reached']} | {info['entries_per_sec']:.1f} nodes/s",
            flush=True,
        )

    try:
        exp_stats = book.expand_lossless_frontier(
            shard_openings,
            player=player,
            max_expand_plies=int(worker_cfg["expand_plies"]),
            max_nodes=int(worker_cfg["max_nodes"]),
            deviation_margin=float(worker_cfg["deviation_margin"]),
            max_branch_per_node=int(worker_cfg["max_branch"]),
            base_depth=max(1, int(worker_cfg["base_depth"])),
            backup_interval=int(worker_cfg["backup_interval"]),
            progress_cb=_log_progress if bool(worker_cfg.get("verbose", True)) else None,
        )
        search_stats = player.stats.to_dict()
    finally:
        if hasattr(player, "close"):
            player.close()

    shard_path = Path(worker_cfg["shard_path"])
    _atomic_save_compact(book, shard_path)
    elapsed = time.perf_counter() - t0
    return {
        "shard_id": shard_id,
        "device": device_str,
        "shard_path": str(shard_path),
        "openings_assigned": len(shard_openings),
        "unique_nodes": len(book),
        "elapsed_sec": round(float(elapsed), 4),
        "expansion_stats": exp_stats,
        "search_stats": search_stats,
    }


def _spawn_entry(worker_cfg: dict[str, Any], out_queue: Any) -> None:
    report = _run_book_shard(worker_cfg)
    out_queue.put(report)


# ---------------------------------------------------------------------------
# 4. Orchestrator & CLI
# ---------------------------------------------------------------------------

def build_grandmaster_book(args: argparse.Namespace) -> dict[str, Any]:
    """Orchestrate multi-shard lossless-line expansion, merge, retrograde backup & summary."""
    t_total = time.perf_counter()

    smoke = bool(args.smoke)
    num_openings = int(args.openings)
    expand_plies = int(args.expand_plies)
    sims = int(args.sims)
    batch_leaves = int(args.batch_leaves)
    max_nodes = int(args.max_nodes)
    backup_interval = int(args.backup_interval)

    if smoke:
        # Crisp CPU smoke defaults (< 10s end-to-end) exercising 2-shard merge + retrograde DAG!
        if args.openings == 10784:
            num_openings = 8
        if args.expand_plies == 8:
            expand_plies = 3
        if args.sims == 1024:
            sims = 12
        if args.batch_leaves == 64:
            batch_leaves = 8
        if args.max_nodes == 0:
            max_nodes = 28
        backup_interval = 10

    opening_eval_depth = 0 if smoke else int(args.opening_eval_depth)
    openings = load_or_generate_openings(
        xot_file=args.xot_file,
        num_openings=num_openings,
        seed=int(args.seed),
        opening_eval_depth=opening_eval_depth,
        max_abs_eval=float(args.opening_max_eval),
    )

    avail_gpus = 0 if (smoke or args.cpu) else (torch.cuda.device_count() if torch.cuda.is_available() else 0)
    if smoke:
        num_shards = 2
        shard_devices = ["cpu", "cpu"]
    elif avail_gpus >= 1:
        num_shards = max(1, min(int(args.num_gpus), avail_gpus))
        shard_devices = [f"cuda:{i}" for i in range(num_shards)]
    else:
        num_shards = max(1, int(args.cpu_shards))
        shard_devices = ["cpu"] * num_shards

    if max_nodes <= 0:
        # Sensible full-book default (~8x opening count across lossless lines)
        max_nodes = max(len(openings) * 8, 2048)
    nodes_per_shard = max(len(openings) // max(1, num_shards) + 1, (max_nodes + num_shards - 1) // num_shards)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = out_path.parent / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    # Interleaved sharding preserves balanced opening difficulty across all shards
    worker_cfgs: list[dict[str, Any]] = []
    for s_idx in range(num_shards):
        slice_ops = openings[s_idx::num_shards]
        if not slice_ops:
            continue
        ser_ops = [(list(op.moves), int(op.P), int(op.O), float(op.eval_score)) for op in slice_ops]
        worker_cfgs.append(
            {
                "shard_id": s_idx,
                "device": shard_devices[s_idx],
                "ckpt": str(args.ckpt) if args.ckpt else None,
                "fast_ckpt": str(args.fast_ckpt) if args.fast_ckpt else None,
                "smoke": smoke,
                "openings_ser": ser_ops,
                "sims": sims,
                "batch_leaves": batch_leaves,
                "expand_plies": expand_plies,
                "max_nodes": nodes_per_shard,
                "deviation_margin": float(args.deviation_margin),
                "max_branch": int(args.max_branch),
                "base_depth": max(1, int(args.base_depth)),
                "f_bv_beta": float(args.f_bv_beta),
                "voi_weight": float(args.voi_weight),
                "voi_stop_thresh": float(args.voi_stop_thresh),
                "exact_root_empties": int(args.exact_root_empties),
                "wdl_root_empties": int(args.wdl_root_empties),
                "exact_leaf_empties": int(args.exact_leaf_empties),
                "use_flash_ctc": not bool(args.no_flash_ctc),
                "use_cuda_graph": not bool(args.no_cuda_graph),
                "use_amp": not bool(args.no_amp),
                "backup_interval": backup_interval,
                "seed": int(args.seed),
                "shard_path": str(shard_dir / f"shard_{s_idx}.xbook"),
                "verbose": not bool(args.quiet),
            }
        )

    print(
        f"[grandmaster-book] Building deep XOT book | openings={len(openings)} | "
        f"expand_plies=+{expand_plies} (target ~{8 + expand_plies}-ply) | "
        f"sims={sims} (B={batch_leaves}) | margin={args.deviation_margin}d | "
        f"shards={len(worker_cfgs)} ({shard_devices[:len(worker_cfgs)]})",
        flush=True,
    )

    shard_reports: list[dict[str, Any]] = []
    use_spawn = (len(worker_cfgs) > 1) and (avail_gpus >= 2) and (not smoke)
    if use_spawn:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = []
        for wcfg in worker_cfgs:
            p = ctx.Process(target=_spawn_entry, args=(wcfg, q))
            p.start()
            procs.append(p)
        for _ in procs:
            shard_reports.append(q.get())
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Book shard worker exited with code {p.exitcode}")
        shard_reports.sort(key=lambda r: int(r["shard_id"]))
    else:
        for wcfg in worker_cfgs:
            shard_reports.append(_run_book_shard(wcfg))

    # Reload all shards & merge canonical D4 DAGs with full topological retrograde negamax backup!
    t_merge = time.perf_counter()
    shard_books = [XOTOpeningBook.load_compact(r["shard_path"]) for r in shard_reports]
    merged_book = XOTOpeningBook.merge_books(shard_books, run_retrograde=True)
    merge_elapsed = time.perf_counter() - t_merge

    total_elapsed = max(1e-9, time.perf_counter() - t_total)
    total_nodes_eval = sum(int(r["expansion_stats"]["nodes_evaluated"]) for r in shard_reports)
    internal_transp = sum(int(r["expansion_stats"]["transpositions_hit"]) for r in shard_reports)
    merge_stats = dict(merged_book.metadata.get("merge_stats", {}))

    merged_book.metadata.update(
        {
            "builder": "build_grandmaster_xot_book.py",
            "smoke": smoke,
            "ckpt": str(args.ckpt) if args.ckpt else None,
            "num_openings": len(openings),
            "expand_plies": expand_plies,
            "sims": sims,
            "batch_leaves": batch_leaves,
            "deviation_margin": float(args.deviation_margin),
            "max_branch": int(args.max_branch),
            "num_shards": len(shard_reports),
            "seed": int(args.seed),
        }
    )
    _atomic_save_compact(merged_book, out_path)
    book_bytes = out_path.stat().st_size

    book_stats = merged_book.summary_stats(openings=openings)
    summary = {
        "book_path": str(out_path.resolve()),
        "book_file_bytes": int(book_bytes),
        "bytes_per_node": round(float(book_bytes) / float(max(1, len(merged_book))), 2),
        "unique_canonical_nodes": int(book_stats["unique_canonical_nodes"]),
        "total_nodes_evaluated": int(total_nodes_eval),
        "total_shard_entries": int(merge_stats.get("input_entries_sum", len(merged_book))),
        "transpositions_merged": int(merge_stats.get("transpositions_merged", 0)),
        "internal_transpositions_hit": int(internal_transp),
        "retrograde_updates_post_merge": int(merge_stats.get("retrograde_updates", 0)),
        "min_ply_depth": int(book_stats["min_ply_depth"]),
        "max_ply_depth": int(book_stats["max_ply_depth"]),
        "avg_search_depth": float(book_stats["avg_search_depth"]),
        "avg_margin_to_best": float(book_stats["avg_margin_to_best"]),
        "ply_histogram": book_stats["ply_histogram"],
        "root_score_stats": book_stats["root_score_stats"],
        "elapsed_sec": round(float(total_elapsed), 4),
        "merge_elapsed_sec": round(float(merge_elapsed), 4),
        "entries_per_sec": round(float(total_nodes_eval) / float(total_elapsed), 2),
        "shard_reports": shard_reports,
        "config": {
            "smoke": smoke,
            "num_openings": len(openings),
            "expand_plies": expand_plies,
            "sims": sims,
            "batch_leaves": batch_leaves,
            "deviation_margin": float(args.deviation_margin),
            "max_branch": int(args.max_branch),
            "num_shards": len(shard_reports),
            "devices": shard_devices[: len(shard_reports)],
        },
    }

    summary_path = (
        Path(args.summary_out)
        if args.summary_out
        else out_path.with_name(out_path.stem + "_summary.json")
    )
    _atomic_write_json(summary, summary_path)

    print(
        f"[grandmaster-book] DONE -> {out_path} ({book_bytes:,} B, {summary['bytes_per_node']:.1f} B/node) | "
        f"canon_nodes={summary['unique_canonical_nodes']:,} | "
        f"transp_merged={summary['transpositions_merged']:,} (internal={internal_transp:,}) | "
        f"max_ply={summary['max_ply_depth']} | {summary['entries_per_sec']:.1f} entries/s | "
        f"elapsed={summary['elapsed_sec']:.2f}s | summary={summary_path}",
        flush=True,
    )
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build a multi-GPU sharded deep 14-18-ply lossless retrograde XOT opening book."
    )
    p.add_argument("--ckpt", type=str, default=None, help="Path to trained model checkpoint.")
    p.add_argument("--fast-ckpt", type=str, default=None, help="Optional Fast Frontier model for Dual-Tier.")
    p.add_argument("--xot-file", type=str, default=None, help="Path to XOT 8-ply transcript file (e.g. 10,784 XOTs).")
    p.add_argument("--openings", type=int, default=10784, help="Number of balanced 8-ply XOT openings.")
    p.add_argument("--opening-eval-depth", type=int, default=2, help="PVS balance filter depth when generating XOTs.")
    p.add_argument("--opening-max-eval", type=float, default=3.0, help="Max |eval| filter for balanced XOT openings.")
    p.add_argument("--expand-plies", type=int, default=8, help="Plies to expand below 8-ply XOT roots (8 -> 16-ply).")
    p.add_argument("--max-nodes", type=int, default=0, help="Total node evaluation cap across shards (0=auto).")
    p.add_argument("--sims", type=int, default=1024, help="SVoI-F_BV simulations per evaluated node.")
    p.add_argument("--batch-leaves", type=int, default=64, help="GPU wave batch size (64 for H100 saturation).")
    p.add_argument("--deviation-margin", type=float, default=2.5, help="Lossless-line regret threshold in discs.")
    p.add_argument("--max-branch", type=int, default=4, help="Max lossless candidate moves expanded per node.")
    p.add_argument("--base-depth", type=int, default=12, help="Nominal depth tag for evaluated neural leaves.")
    p.add_argument("--num-gpus", type=int, default=4, help="Number of parallel GPU shard workers.")
    p.add_argument("--cpu-shards", type=int, default=1, help="Number of CPU shards if no CUDA GPU.")
    p.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    p.add_argument("--exact-root-empties", type=int, default=20)
    p.add_argument("--wdl-root-empties", type=int, default=27)
    p.add_argument("--exact-leaf-empties", type=int, default=10)
    p.add_argument("--f-bv-beta", type=float, default=3.5)
    p.add_argument("--voi-weight", type=float, default=0.45)
    p.add_argument("--voi-stop-thresh", type=float, default=0.025)
    p.add_argument("--backup-interval", type=int, default=500, help="Periodic retrograde refresh cadence.")
    p.add_argument("--no-flash-ctc", action="store_true", help="Disable Flash-CTC Triton acceleration.")
    p.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDAGraph capture.")
    p.add_argument("--no-amp", action="store_true", help="Disable BF16/FP16 autocast.")
    p.add_argument("--smoke", action="store_true", help="Fast CPU smoke mode (< 10s, 2-shard merge).")
    p.add_argument("--quiet", action="store_true", help="Suppress periodic shard progress logs.")
    p.add_argument(
        "--out",
        type=str,
        default="runs/grandmaster_xot_book/xot_16ply.xbook",
        help="Output compact `.xbook` path.",
    )
    p.add_argument("--summary-out", type=str, default=None, help="Optional JSON summary output path.")
    p.add_argument("--seed", type=int, default=20261229)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    build_grandmaster_book(args)


if __name__ == "__main__":
    main()
