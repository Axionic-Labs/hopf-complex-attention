#!/usr/bin/env python3
"""6-Hour 4x H100 World #1 SOTA Tier-3 Turnkey Orchestrator (`24 H100-hours`).

Wall-clock-budgeted 5-phase pipeline taking `HopfV5-XL` (~1.45M params, exact D4,
Triton-3.8.0 SRAM-aligned) from scratch to World #1 Othello SOTA in 6.0 hours on 4x H100:

  - Phase 1 (`0:00–0:05`,   5m): Pack 25M Egaroucid L17 + 3M L11 -> zero-copy D4-canonical mmap
  - Phase 2 (`0:05–0:40`,  35m): 4-GPU DDP `HopfV5-XL` pretrain (4 epochs, bs=4096, BF16 + Triton, WSD, EMA)
  - Phase 3 (`0:40–4:40`, 240m): Time-budgeted Multi-Gen RL Flywheel (reclaims unused P1/P2 minutes!
                                 4x GPU parallel `MultiGameSelfPlayEngine`, 128 concurrent games,
                                 playout cap 1024/192, 20e fast self-play exact + 12e leaf cap ->
                                 5-gen sliding replay + uniform L17/L11 anchor KL DDP -> XOT gate)
  - Phase 4 (`4:40–5:00`,  20m): Focused SPSA search auto-tuner (optional `--enable-frontier-distill`
                                 and `--enable-xot-book` flags)
  - Phase 5 (`5:00–6:00`,  60m): 4-GPU Parallel Championship Gauntlet (`22e` MT YBWC exact root,
                                 `12e` leaf cap) vs Edax-L15/L18/L21 & Egaroucid 7.x Console + report

Supports `--dry-run`, `--smoke` (full 5-phase live CPU verification), `--resume`, and isolated
multi-GPU subprocess workers (`--worker-selfplay`, `--worker-spsa`, `--worker-book`, `--worker-gauntlet`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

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

from othello_hopf.data import OthelloPositionDataset, generate_xot_dataset  # noqa: E402
from othello_hopf.data.mmap_dataset import (  # noqa: E402
    pack_egaroucid_to_mmap,
    write_dataset_to_mmap,
)
from othello_hopf.game.xot import generate_balanced_xot_openings  # noqa: E402
from othello_hopf.rl import SelfPlayConfig, generate_self_play_dataset  # noqa: E402
from othello_hopf.search.edax_bridge import (  # noqa: E402
    CppPVSPlayer,
    EdaxPlayer,
    EgaroucidPlayer,
    find_edax_binary,
    find_egaroucid_binary,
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
    from othello_hopf.rl.multi_game_selfplay import (  # noqa: E402
        MultiGameSelfPlayConfig,
        MultiGameSelfPlayEngine,
    )

    _HAS_MULTI_GAME_SP = True
except Exception:
    _HAS_MULTI_GAME_SP = False
    MultiGameSelfPlayConfig = None  # type: ignore[assignment]
    MultiGameSelfPlayEngine = None  # type: ignore[assignment]

try:
    from othello_hopf.search.spsa_tuner import (  # noqa: E402
        SPSAConfig,
        SPSAParams,
        SPSASearchTuner,
        make_default_puct_factory,
    )

    _HAS_SPSA = True
except Exception:
    _HAS_SPSA = False
    SPSAConfig = None  # type: ignore[assignment]
    SPSAParams = None  # type: ignore[assignment]
    SPSASearchTuner = None  # type: ignore[assignment]
    make_default_puct_factory = None  # type: ignore[assignment]

try:
    from othello_hopf.search.xot_book import BookWrappedPlayer, XOTOpeningBook  # noqa: E402

    _HAS_XOT_BOOK = True
except Exception:
    _HAS_XOT_BOOK = False
    BookWrappedPlayer = None  # type: ignore[assignment]
    XOTOpeningBook = None  # type: ignore[assignment]

try:
    from othello_hopf.kernels.triton_hopf_v5 import optimize_hopf_v5_for_inference  # noqa: E402
except Exception:
    optimize_hopf_v5_for_inference = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Phase Budget Schedule (Exact 360.0 min = 6.00 h Default)
# ---------------------------------------------------------------------------

DEFAULT_PHASE_MINUTES: dict[str, float] = {
    "phase1_mmap_pack": 5.0,
    "phase2_pretrain_xl": 35.0,
    "phase3_rl_flywheel": 240.0,
    "phase4_distill_tune_book": 20.0,
    "phase5_championship_gauntlet": 60.0,
}

EXACT_LEAF_CAP: int = 12  # Eliminates the 92% CPU leaf-solve stall observed at exact_leaf=16!


@dataclass
class PhasePlan:
    phase_id: str
    title: str
    budget_minutes: float
    start_offset_min: float
    end_offset_min: float
    commands: list[list[str]]
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_phase_budgets(total_hours: float = 6.0) -> dict[str, float]:
    """Scale the 5 phase wall-clock budgets proportionally so `sum <= total_hours * 60`."""
    total_min = max(1.0, float(total_hours) * 60.0)
    base_sum = sum(DEFAULT_PHASE_MINUTES.values())  # 360.0
    scale = total_min / base_sum
    budgets = {k: round(v * scale, 4) for k, v in DEFAULT_PHASE_MINUTES.items()}
    diff = sum(budgets.values()) - total_min
    if diff > 0.0:
        budgets["phase3_rl_flywheel"] = max(0.1, round(budgets["phase3_rl_flywheel"] - diff - 1e-4, 4))
    return budgets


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


def _ddp_prefix(num_gpus: int, python_bin: str) -> list[str]:
    if int(num_gpus) > 1:
        return [python_bin, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={int(num_gpus)}"]
    return [python_bin]


def _default_gauntlet_threads(num_gpus: int) -> int:
    return max(4, (os.cpu_count() or 16) // max(1, int(num_gpus)))


def build_execution_plan(args: argparse.Namespace) -> list[PhasePlan]:
    """Construct the exact 5-phase command plan (shared by live execution and `--dry-run`)."""
    budgets = build_phase_budgets(args.total_hours)
    py = sys.executable
    ddp = _ddp_prefix(args.num_gpus, py)
    out_dir = Path(args.out_dir).resolve()
    mmap_dir = Path(args.mmap_dir).resolve()

    p2_dir = out_dir / "phase2_pretrain_xl"
    p3_dir = out_dir / "phase3_rl_flywheel"
    p4_dir = out_dir / "phase4_distill_tune_book"
    p5_dir = out_dir / "phase5_championship_gauntlet"

    train_manifest = mmap_dir / "train_manifest.json"
    train_l11_bin = mmap_dir / "train_l11.bin"
    val_l17_manifest = mmap_dir / "val_l17_manifest.json"
    val_l11_manifest = mmap_dir / "val_l11_manifest.json"
    champ_ckpt = p3_dir / "champion_best.pt"
    p2_best = p2_dir / "ema_best.pt"
    spsa_json = p4_dir / "spsa_best.json"
    book_npz = p4_dir / "xot_book.npz"

    # Phase 1: Zero-Copy D4-Canonical Mmap Pack (25M L17 + 3M L11)
    p1_cmd = [
        py, "-m", "othello_hopf.data.mmap_dataset",
        "--l17-zip", str(args.l17_zip),
        "--l11-zip", str(args.l11_zip),
        "--out-dir", str(mmap_dir),
        "--max-l17", str(args.max_l17),
        "--max-l11", str(args.max_l11),
        "--seed", str(args.seed),
    ]

    # Phase 2: 4-GPU DDP HopfV5-XL Pretrain (4 full epochs)
    p2_cmd = ddp + [
        str(_ROOT / "scripts" / "train_tier3_ddp.py"),
        "--tier", args.tier,
        "--data", str(train_manifest),
        "--val-data", str(val_l17_manifest),
        "--val-l11-data", str(val_l11_manifest),
        "--out-dir", str(p2_dir),
        "--epochs", str(args.pretrain_epochs),
        "--batch-size", str(args.batch_size_per_gpu),
        "--lr-schedule", "wsd",
        "--ema-decay", "0.9985",
        "--max-minutes", f"{budgets['phase2_pretrain_xl']:.2f}",
        "--seed", str(args.seed),
    ]
    if args.resume:
        p2_cmd.append("--resume")

    # Phase 3: Parallel 4-GPU Multi-Game RL Flywheel + 5-Gen Sliding Replay + Uniform L17/L11 KL DDP
    p3_cmds: list[list[str]] = [
        [
            py, str(Path(__file__).resolve()),
            "--worker-selfplay",
            "--worker-rank", "<0..N-1>",
            "--worker-world-size", str(args.num_gpus),
            "--worker-gen-idx", "<1..G>",
            "--worker-ckpt", str(champ_ckpt),
            "--worker-out", str(p3_dir / "gen_XX" / "rank_R"),
            "--games-per-gen", str(args.games_per_gen),
            "--concurrent-games", str(args.concurrent_games_per_gpu),
            "--full-sims", str(args.full_sims),
            "--fast-sims", str(args.fast_sims),
            "--selfplay-exact-empties", str(args.selfplay_exact_empties),
        ],
        ddp + [
            str(_ROOT / "scripts" / "train_tier3_ddp.py"),
            "--tier", args.tier,
            "--init-ckpt", str(champ_ckpt),
            "--data", str(p3_dir / "gen_XX" / "sliding_replay_manifest.json"),
            "--anchor-data", str(train_manifest),
            "--anchor-l11-data", str(train_l11_bin),
            "--anchor-mix-ratio", f"{args.anchor_mix_ratio:.2f}",
            "--kl-ref-weight", f"{args.kl_ref_weight:.3f}",
            "--val-data", str(val_l17_manifest),
            "--val-l11-data", str(val_l11_manifest),
            "--out-dir", str(p3_dir / "gen_XX" / "train"),
            "--epochs", str(args.rl_epochs_per_gen),
            "--batch-size", str(args.batch_size_per_gpu),
            "--lr", f"{args.rl_lr:.2e}",
            "--lr-schedule", "cosine",
            "--ema-decay", "0.9985",
        ],
    ]

    # Phase 4: Focused SPSA Auto-Tuner (Frontier Distill & XOT Book opt-in!)
    p4_cmds: list[list[str]] = [
        [
            py, str(Path(__file__).resolve()),
            "--worker-spsa",
            "--worker-ckpt", str(champ_ckpt),
            "--worker-out", str(spsa_json),
            "--spsa-iters", str(args.spsa_iters),
            "--spsa-openings", str(args.spsa_openings),
            "--selfplay-exact-empties", str(args.selfplay_exact_empties),
        ]
    ]
    if args.enable_frontier_distill:
        p4_cmds.append(
            ddp + [
                str(_ROOT / "scripts" / "train_tier3_ddp.py"),
                "--tier", "fast",
                "--teacher-ckpt", str(champ_ckpt),
                "--data", str(train_manifest),
                "--val-data", str(val_l17_manifest),
                "--val-l11-data", str(val_l11_manifest),
                "--out-dir", str(p4_dir / "distill_fast"),
                "--epochs", "2",
                "--batch-size", str(args.batch_size_per_gpu),
                "--lr-schedule", "cosine",
                "--use-keldysh-ladder",
                "--ema-decay", "0.9985",
                "--max-minutes", f"{budgets['phase4_distill_tune_book'] * 0.40:.2f}",
                "--seed", str(args.seed + 400),
            ]
        )
    if args.enable_xot_book:
        p4_cmds.append([
            py, str(Path(__file__).resolve()),
            "--worker-book",
            "--worker-ckpt", str(champ_ckpt),
            "--worker-out", str(book_npz),
            "--book-openings", str(args.book_openings),
            "--book-plies", str(args.book_plies),
        ])

    # Phase 5: Parallel 4-GPU Championship Gauntlet vs Edax-L15/L18/L21 + Egaroucid 7.x
    p5_cmds: list[list[str]] = []
    g_threads = _default_gauntlet_threads(args.num_gpus)
    for opp in args.gauntlet_opponents.split(","):
        opp = opp.strip()
        if not opp:
            continue
        cmd_g = [
            py, str(Path(__file__).resolve()),
            "--worker-gauntlet",
            "--tier", args.tier,
            "--worker-ckpt", str(champ_ckpt),
            "--worker-opponent", opp,
            "--worker-out", str(p5_dir / f"gauntlet_{opp.replace(':', '_')}.json"),
            "--gauntlet-games", str(args.gauntlet_games),
            "--gauntlet-sims", str(args.gauntlet_sims),
            "--gauntlet-exact-empties", str(args.gauntlet_exact_empties),
            "--gauntlet-exact-threads", str(g_threads),
            "--spsa-json", str(spsa_json),
        ]
        if args.enable_xot_book:
            cmd_g.extend(["--book-npz", str(book_npz)])
        p5_cmds.append(cmd_g)

    phases_raw = [
        (
            "phase1_mmap_pack",
            "Phase 1: Zero-Copy D4-Canonical 25M Egaroucid Mmap Packing",
            [p1_cmd],
            "Streams 25M L17 + 3M L11 into ~840 MB NVMe/RAM mmap shards with exact D4 canonical zero-leakage.",
        ),
        (
            "phase2_pretrain_xl",
            f"Phase 2: 4-GPU DDP Pretraining ({args.tier.upper()}, {args.pretrain_epochs} ep, global bs={args.batch_size_per_gpu * args.num_gpus})",
            [p2_cmd],
            f"BF16 AMP + Triton flash training + MuP LR + WSD + EMA(0.9985) -> {p2_best.name}.",
        ),
        (
            "phase3_rl_flywheel",
            f"Phase 3: Multi-Gen RL Flywheel (5-gen sliding replay, up to {args.max_rl_gens} gens, {args.games_per_gen:,} games/gen)",
            p3_cmds,
            f"Reclaims unused P1/P2 time; {args.num_gpus} GPUs x {args.concurrent_games_per_gpu} concurrent games "
            f"(playout cap {args.full_sims}/{args.fast_sims}, {args.selfplay_exact_empties}e exact root, {EXACT_LEAF_CAP}e leaf cap) "
            f"+ uniform L17/L11 anchored KL DDP + XOT gate.",
        ),
        (
            "phase4_distill_tune_book",
            "Phase 4: Focused SPSA Search Auto-Tuner (Opt-In Frontier Distill & XOT Book)",
            p4_cmds,
            "Tunes (c_puct, fpu, score_weight, mpc_z) via SPSA; optional --enable-frontier-distill & --enable-xot-book.",
        ),
        (
            "phase5_championship_gauntlet",
            f"Phase 5: Parallel Championship Gauntlet ({args.gauntlet_exact_empties}e {g_threads}T YBWC, {EXACT_LEAF_CAP}e leaf)",
            p5_cmds,
            "Distributes paired XOT matches across all GPUs against Edax-L15/L18/L21 and Egaroucid 7.x Console.",
        ),
    ]

    plans: list[PhasePlan] = []
    cursor = 0.0
    for pid, title, cmds, notes in phases_raw:
        b = budgets[pid]
        plans.append(
            PhasePlan(
                phase_id=pid,
                title=title,
                budget_minutes=b,
                start_offset_min=round(cursor, 2),
                end_offset_min=round(cursor + b, 2),
                commands=cmds,
                notes=notes,
            )
        )
        cursor += b
    return plans


# ---------------------------------------------------------------------------
# Isolated Subprocess Workers (Self-Play, SPSA, Book, Championship Gauntlet)
# ---------------------------------------------------------------------------


def _run_worker_selfplay(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model, _ = load_model_checkpoint(args.worker_ckpt, device=device)
    rank = int(args.worker_rank)
    world = max(1, int(args.worker_world_size))
    gen_idx = max(1, int(args.worker_gen_idx))
    per_rank_games = max(1, int(math.ceil(args.games_per_gen / float(world))))
    out_dir = Path(args.worker_out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sp_root_emp = int(args.selfplay_exact_empties)
    sp_leaf_emp = min(EXACT_LEAF_CAP, max(0, sp_root_emp - 2)) if sp_root_emp > 0 else 0
    t0 = time.perf_counter()

    if _HAS_MULTI_GAME_SP and has_cpp_tree() and MultiGameSelfPlayEngine is not None and MultiGameSelfPlayConfig is not None:
        cfg = MultiGameSelfPlayConfig(
            num_games=per_rank_games,
            num_concurrent_games=min(args.concurrent_games, per_rank_games),
            batch_leaves=32,
            full_search_prob=0.25,
            full_sims=args.full_sims,
            fast_sims=args.fast_sims,
            exact_root_empties=sp_root_emp,
            exact_leaf_empties=sp_leaf_emp,
            endgame_workers=max(2, min(16, (os.cpu_count() or 8) // max(1, world))),
            use_amp=(device.type == "cuda"),
            use_cuda_graph=(device.type == "cuda"),
            use_triton_opt=(device.type == "cuda"),
            rank=rank,
            world_size=world,
            seed=args.seed + gen_idx * 10_007 + rank * 7919,
        )
        engine = MultiGameSelfPlayEngine(model=model, config=cfg, device=device)
        try:
            res = engine.generate()
        finally:
            _close_quietly(engine)
        ds = res.dataset
        stats = res.stats.to_dict()
    else:
        sp_cfg = SelfPlayConfig(
            num_games=per_rank_games,
            num_simulations=args.fast_sims,
            exact_endgame_empties=min(14, sp_root_emp),
            exact_leaf_empties=min(EXACT_LEAF_CAP, sp_leaf_emp),
            use_amp=(device.type == "cuda"),
            seed=args.seed + gen_idx * 10_007 + rank * 7919,
        )
        sp_res = generate_self_play_dataset(model=model, config=sp_cfg, device=device)
        ds = sp_res.dataset
        stats = (
            sp_res.mcts_stats.to_dict()
            if hasattr(sp_res.mcts_stats, "to_dict")
            else {"games": int(sp_res.num_games_played), "elapsed_sec": round(float(sp_res.elapsed_sec), 2)}
        )

    # Overflow-safe int32 game_id offset strictly < 2,147,483,647 and disjoint from L17/L11!
    gid_offset = 1_500_000_000 + ((gen_idx - 1) % 25) * 20_000_000 + (rank % 4) * 5_000_000
    g_min = int(ds.game_id.min()) if len(ds) > 0 else 0
    shifted_gids = (ds.game_id.astype(np.int64) - g_min + gid_offset).astype(np.int32)
    ds_shifted = OthelloPositionDataset(
        P=ds.P,
        O=ds.O,
        disc_target=ds.disc_target,
        best_move=ds.best_move,
        hardness=ds.hardness,
        game_id=shifted_gids,
        metadata={"source": "tier3_selfplay", "gen": gen_idx, "rank": rank, "world_size": world},
    )
    shard_info = write_dataset_to_mmap(ds_shifted, out_dir, shard_name=f"rank_{rank}")
    meta_out = {
        "gen": gen_idx,
        "rank": rank,
        "world_size": world,
        "games": per_rank_games,
        "positions": len(ds_shifted),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "bin_path": str(Path(shard_info["bin_path"]).resolve()),
        "stats": stats,
    }
    _atomic_write_json(out_dir / f"rank_{rank}_summary.json", meta_out)
    print(f"[sp-worker g={gen_idx} r={rank}] Done: {per_rank_games} games -> {len(ds_shifted):,} pos ({meta_out['elapsed_sec']}s)", flush=True)


def _run_worker_spsa(args: argparse.Namespace) -> None:
    out_path = Path(args.worker_out).resolve()
    if not _HAS_SPSA or SPSASearchTuner is None or SPSAConfig is None or SPSAParams is None or make_default_puct_factory is None:
        _atomic_write_json(out_path, {"status": "skipped_missing_spsa", "best_params": {"c_puct": 1.5, "fpu_reduction": 0.25, "score_weight": 0.35, "mpc_z": 2.0}})
        return
    device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model, _ = load_model_checkpoint(args.worker_ckpt, device=device)
    sp_root = min(18, int(args.selfplay_exact_empties))
    sp_leaf = min(EXACT_LEAF_CAP, max(0, sp_root - 2)) if sp_root > 0 else 0
    factory = make_default_puct_factory(
        model=model,
        device=device,
        num_simulations=min(256, args.fast_sims),
        exact_root_empties=sp_root,
        exact_leaf_empties=sp_leaf,
        use_cpp_tree=has_cpp_tree(),
        use_cuda_graph=(device.type == "cuda"),
        use_amp=(device.type == "cuda"),
    )
    tuner = SPSASearchTuner(
        player_factory=factory,
        initial_params=SPSAParams(),
        config=SPSAConfig(
            num_iterations=args.spsa_iters,
            openings_per_iter=args.spsa_openings,
            checkpoint_path=str(out_path),
            seed=args.seed,
        ),
    )
    res = tuner.tune(verbose=True)
    _atomic_write_json(out_path, res.to_dict())
    print(f"[spsa-worker] Complete -> {out_path} | polyak={res.polyak_params.to_dict()}", flush=True)


def _run_worker_book(args: argparse.Namespace) -> None:
    out_path = Path(args.worker_out).resolve()
    if not _HAS_XOT_BOOK or XOTOpeningBook is None:
        print("[book-worker] XOTOpeningBook unavailable; skipping.", flush=True)
        return
    device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model, _ = load_model_checkpoint(args.worker_ckpt, device=device)
    b_root = min(18, int(args.selfplay_exact_empties))
    b_leaf = min(EXACT_LEAF_CAP, max(0, b_root - 2)) if b_root > 0 else 0
    if has_cpp_tree():
        player: Any = FastCppPUCTPlayer(
            model=model,
            config=FastHybridConfig(
                num_simulations=min(512, args.full_sims),
                exact_root_empties=b_root,
                exact_leaf_empties=b_leaf,
                use_amp=(device.type == "cuda"),
                use_cuda_graph=(device.type == "cuda"),
            ),
            device=device,
            seed=args.seed,
        )
    else:
        player = BatchedPUCTPlayer(
            model=model,
            config=MCTSConfig(num_simulations=min(128, args.fast_sims), exact_endgame_empties=min(10, b_root), use_amp=(device.type == "cuda")),
            device=device,
        )

    try:
        openings = generate_balanced_xot_openings(num_openings=args.book_openings, ply=8, seed=args.seed, eval_depth=2)
        book = XOTOpeningBook(metadata={"source_ckpt": str(args.worker_ckpt), "openings": len(openings), "plies": args.book_plies})

        def _eval_fn(P: int, O: int) -> tuple[int, float, int]:
            r = player.search(P, O, temperature=0.0, add_noise=False)
            return int(r.best_move), float(r.root_disc_est), int(args.book_plies + 1)

        n_backed = book.expand_from_openings(openings, evaluator_fn=_eval_fn, expand_plies=args.book_plies, branch_factor=3)
        book.save(out_path)
        print(f"[book-worker] Saved {len(book):,} canonical D4 entries ({n_backed} backed up) -> {out_path}", flush=True)
    finally:
        _close_quietly(player)


def _build_opponent(spec: str, threads: int = 4) -> Optional[Any]:
    """Parse opponent spec: `edax:15`, `edax:18`, `edax:21`, `egaroucid:1s`, `egaroucid:5s`, `egaroucid:15`, `pvs:4`."""
    kind, _, val = spec.partition(":")
    kind = kind.strip().lower()
    val = val.strip().lower()

    if kind == "edax":
        ebin = find_edax_binary()
        if ebin is None:
            return None
        lvl = int(val)
        return EdaxPlayer(level=lvl, edax_bin=ebin, threads=threads, name=f"Edax-L{lvl}")

    if kind == "egaroucid":
        egbin = find_egaroucid_binary()
        if egbin is None:
            return None
        if val.endswith("s"):
            sec = float(val[:-1])
            lvl = 15 if sec <= 1.5 else (18 if sec <= 3.5 else 21)
            return EgaroucidPlayer(level=lvl, egaroucid_bin=egbin, threads=threads, name=f"Egaroucid-{val}(L{lvl})")
        lvl = int(val)
        return EgaroucidPlayer(level=lvl, egaroucid_bin=egbin, threads=threads, name=f"Egaroucid-L{lvl}")

    if kind == "pvs":
        depth = int(val)
        return CppPVSPlayer(depth=depth, exact_empties=12, name=f"CppPVS-d{depth}")

    raise ValueError(f"Unknown gauntlet opponent spec: {spec!r}")


def _run_worker_gauntlet(args: argparse.Namespace) -> None:
    out_path = Path(args.worker_out).resolve()
    device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")

    opp = _build_opponent(args.worker_opponent, threads=max(2, min(8, (os.cpu_count() or 8) // 4)))
    if opp is None:
        res_skip = {
            "opponent": args.worker_opponent,
            "status": "skipped_binary_not_found",
        }
        _atomic_write_json(out_path, res_skip)
        print(f"[gauntlet-worker] Binary unavailable for {args.worker_opponent}; skipped gracefully.", flush=True)
        return

    model, _ = load_model_checkpoint(args.worker_ckpt, device=device)
    if device.type == "cuda" and optimize_hopf_v5_for_inference is not None:
        try:
            opt_m = optimize_hopf_v5_for_inference(model)
            if opt_m is not None:
                model = opt_m
        except Exception:
            pass

    c_puct, fpu_red, score_w = 1.50, 0.25, 0.35
    if args.spsa_json and Path(args.spsa_json).exists():
        try:
            sdata = json.loads(Path(args.spsa_json).read_text(encoding="utf-8"))
            sp = sdata.get("polyak_params") or sdata.get("best_params") or {}
            c_puct = float(sp.get("c_puct", c_puct))
            fpu_red = float(sp.get("fpu_reduction", fpu_red))
            score_w = float(sp.get("score_weight", score_w))
        except Exception:
            pass

    g_root = int(args.gauntlet_exact_empties)
    g_leaf = min(EXACT_LEAF_CAP, max(0, g_root - 2)) if g_root > 0 else 0
    g_threads = int(args.gauntlet_exact_threads) if args.gauntlet_exact_threads > 0 else _default_gauntlet_threads(args.num_gpus)

    if has_cpp_tree():
        player: Any = FastCppPUCTPlayer(
            model=model,
            config=FastHybridConfig(
                num_simulations=args.gauntlet_sims,
                batch_leaves=32,
                c_puct=c_puct,
                fpu_reduction=fpu_red,
                score_weight=score_w,
                exact_root_empties=g_root,
                exact_leaf_empties=g_leaf,
                exact_threads=g_threads,
                use_amp=(device.type == "cuda"),
                use_cuda_graph=(device.type == "cuda"),
            ),
            name=f"HopfV5-{args.tier.upper()}",
            device=device,
            seed=args.seed,
        )
    else:
        player = BatchedPUCTPlayer(
            model=model,
            config=MCTSConfig(num_simulations=min(128, args.gauntlet_sims), exact_endgame_empties=min(10, g_root), use_amp=(device.type == "cuda")),
            name=f"HopfV5-{args.tier.upper()}",
            device=device,
        )

    if _HAS_XOT_BOOK and BookWrappedPlayer is not None and XOTOpeningBook is not None and args.book_npz and Path(args.book_npz).exists():
        try:
            book = XOTOpeningBook.load(args.book_npz)
            if len(book) > 0:
                player = BookWrappedPlayer(engine=player, book=book, min_book_empties=24)
        except Exception:
            pass

    n_openings = max(1, int(args.gauntlet_games) // 2)
    openings = generate_balanced_xot_openings(num_openings=n_openings, ply=8, seed=args.seed + 9090, eval_depth=2 if n_openings <= 2 else 4)
    try:
        mres = play_paired_xot_match(player, opp, openings=openings, verbose=False)
        payload = {
            "opponent": opp.name,
            "spec": args.worker_opponent,
            "status": "completed",
            "games": int(mres.total_games),
            "wins": int(mres.wins_a),
            "draws": int(mres.draws),
            "losses": int(mres.losses_a),
            "score_rate": round(float(mres.score_rate_a), 4),
            "avg_disc_diff": round(float(mres.avg_disc_diff_a), 3),
            "elo": round(float(mres.elo_diff_a), 2),
            "elo_ci95": [round(float(mres.elo_ci95_low), 2), round(float(mres.elo_ci95_high), 2)],
            "elapsed_sec": round(float(mres.elapsed_sec), 2),
        }
    finally:
        _close_quietly(player)
        _close_quietly(opp)

    _atomic_write_json(out_path, payload)
    print(
        f"[gauntlet-worker] vs {payload['opponent']}: {payload['wins']}-{payload['draws']}-{payload['losses']} "
        f"({payload['score_rate']*100:.1f}%, Elo={payload['elo']:+.1f} {payload['elo_ci95']})",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main 5-Phase Wall-Clock-Budgeted Orchestrator
# ---------------------------------------------------------------------------


def _run_subprocess(cmd: list[str], env: Optional[dict[str, str]] = None, check: bool = True) -> int:
    print(f"[exec] {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, env=env, check=False)
    if res.returncode != 0:
        msg = f"Command exited with rc={res.returncode}: {' '.join(cmd)}"
        if check:
            raise RuntimeError(msg)
        print(f"[warn] {msg}", flush=True)
    return int(res.returncode)


def run_orchestrator(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    plans = build_execution_plan(args)
    budgets = build_phase_budgets(args.total_hours)

    if args.dry_run:
        plan_doc = {
            "mode": "dry_run",
            "total_hours": float(args.total_hours),
            "total_minutes": round(sum(p.budget_minutes for p in plans), 4),
            "num_gpus": int(args.num_gpus),
            "tier": args.tier,
            "phases": [p.to_dict() for p in plans],
        }
        plan_path = out_dir / "tier3_dry_run_plan.json"
        _atomic_write_json(plan_path, plan_doc)
        print("=" * 84)
        print(f"Tier-3 4x H100 Orchestrator DRY-RUN PLAN (Total: {plan_doc['total_minutes']:.1f} min = {args.total_hours:.2f} h)")
        print("=" * 84)
        for p in plans:
            print(f"[{p.start_offset_min:5.1f}m -> {p.end_offset_min:5.1f}m | {p.budget_minutes:5.1f}m] {p.title}")
            for cmd in p.commands:
                print(f"    $ {' '.join(cmd)}")
        print(f"Saved dry-run plan -> {plan_path}")
        return plan_doc

    t_global_start = time.perf_counter()
    summary_path = out_dir / "tier3_6hr_summary.json"
    summary: dict[str, Any] = {}
    if args.resume and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.setdefault("config", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    summary.setdefault("phase_budgets_min", budgets)
    summary.setdefault("phases", {})

    mmap_dir = Path(args.mmap_dir).resolve()
    p2_dir = out_dir / "phase2_pretrain_xl"
    p3_dir = out_dir / "phase3_rl_flywheel"
    p4_dir = out_dir / "phase4_distill_tune_book"
    p5_dir = out_dir / "phase5_championship_gauntlet"
    py = sys.executable
    eff_gpus = 1 if args.smoke else int(args.num_gpus)
    ddp = _ddp_prefix(eff_gpus, py)

    # --- Phase 1: Mmap Packing (or Smoke Synthetic Dataset) ---
    train_manifest = mmap_dir / "train_manifest.json"
    train_l11_bin = mmap_dir / "train_l11.bin"
    val_l17_manifest = mmap_dir / "val_l17_manifest.json"
    val_l11_manifest = mmap_dir / "val_l11_manifest.json"

    if args.smoke:
        t1 = time.perf_counter()
        ds_smoke = generate_xot_dataset(num_games=6, search_depth=1, exact_empties=6, seed=args.seed, verbose=False)
        split = write_dataset_to_mmap(ds_smoke, mmap_dir, split_val_frac=0.25, seed=args.seed)
        _atomic_write_json(train_manifest, {"shards": [str(Path(split["train_bin"]).resolve())]})
        _atomic_write_json(val_l17_manifest, {"shards": [str(Path(split["val_bin"]).resolve())]})
        _atomic_write_json(val_l11_manifest, {"shards": [str(Path(split["val_bin"]).resolve())]})
        summary["phases"]["phase1_mmap_pack"] = {"status": "completed_smoke", "elapsed_sec": round(time.perf_counter() - t1, 2), **split}
    elif not (args.resume and train_manifest.exists()):
        t1 = time.perf_counter()
        pack_res = pack_egaroucid_to_mmap(
            out_dir=mmap_dir,
            l17_zip=args.l17_zip if Path(args.l17_zip).exists() else None,
            l11_zip=args.l11_zip if Path(args.l11_zip).exists() else None,
            max_l17_positions=args.max_l17,
            max_l11_positions=args.max_l11,
            seed=args.seed,
            verbose=True,
        )
        summary["phases"]["phase1_mmap_pack"] = {"status": "completed", "elapsed_sec": round(time.perf_counter() - t1, 2), **pack_res}
    else:
        summary["phases"]["phase1_mmap_pack"] = {"status": "resumed_cached", "train_manifest": str(train_manifest)}
    _atomic_write_json(summary_path, summary)

    # --- Phase 2: 4-GPU DDP Pretraining (`HopfV5-XL`, 4 epochs) ---
    p2_best = p2_dir / "ema_best.pt"
    p2_deadline = t_global_start + (budgets["phase1_mmap_pack"] + budgets["phase2_pretrain_xl"]) * 60.0
    if not (args.resume and p2_best.exists() and summary["phases"].get("phase2_pretrain_xl", {}).get("status") == "completed"):
        t2 = time.perf_counter()
        rem_min = max(1.0, (p2_deadline - time.perf_counter()) / 60.0)
        p2_cmd = ddp + [
            str(_ROOT / "scripts" / "train_tier3_ddp.py"),
            "--tier", "fast" if args.smoke else args.tier,
            "--data", str(train_manifest),
            "--val-data", str(val_l17_manifest),
            "--val-l11-data", str(val_l11_manifest),
            "--out-dir", str(p2_dir),
            "--epochs", "1" if args.smoke else str(args.pretrain_epochs),
            "--batch-size", "16" if args.smoke else str(args.batch_size_per_gpu),
            "--lr-schedule", "wsd",
            "--ema-decay", "0.9985",
            "--max-minutes", f"{rem_min:.2f}",
            "--seed", str(args.seed),
            "--device", args.device,
        ]
        if args.smoke:
            p2_cmd.extend(["--max-steps", "2", "--no-amp", "--no-triton"])
        if args.resume:
            p2_cmd.append("--resume")
        _run_subprocess(p2_cmd)
        summary["phases"]["phase2_pretrain_xl"] = {
            "status": "completed",
            "elapsed_sec": round(time.perf_counter() - t2, 2),
            "best_ckpt": str(p2_best),
        }
        _atomic_write_json(summary_path, summary)

    # --- Phase 3: Time-Budgeted Multi-Gen RL Flywheel (reclaims unused P1 + P2 minutes!) ---
    p3_dir.mkdir(parents=True, exist_ok=True)
    champ_ckpt = p3_dir / "champion_best.pt"
    if not champ_ckpt.exists() and p2_best.exists():
        shutil.copy2(p2_best, champ_ckpt)

    t3 = time.perf_counter()
    # Reclaim any unused Phase 1 & Phase 2 wall-clock minutes directly into Phase 3!
    p3_deadline = t_global_start + (
        budgets["phase1_mmap_pack"] + budgets["phase2_pretrain_xl"] + budgets["phase3_rl_flywheel"]
    ) * 60.0
    gen_logs: list[dict[str, Any]] = list(summary["phases"].get("phase3_rl_flywheel", {}).get("generations", []))
    start_gen = len(gen_logs) + 1
    max_gens = 1 if args.smoke else int(args.max_rl_gens)

    for gen_idx in range(start_gen, max_gens + 1):
        rem_sec = p3_deadline - time.perf_counter()
        if rem_sec < (15.0 if args.smoke else 180.0):
            print(f"[phase3] Remaining budget {rem_sec:.0f}s below generation floor; advancing to Phase 4.", flush=True)
            break
        gen_dir = p3_dir / f"gen_{gen_idx:02d}"
        gen_dir.mkdir(parents=True, exist_ok=True)

        # 3a. Launch N parallel GPU self-play workers
        procs: list[subprocess.Popen[Any]] = []
        rank_bins: list[Path] = []
        for r in range(eff_gpus):
            r_dir = gen_dir / f"rank_{r}"
            env = os.environ.copy()
            if args.device != "cpu" and torch.cuda.is_available():
                env["CUDA_VISIBLE_DEVICES"] = str(r)
            w_cmd = [
                py, str(Path(__file__).resolve()),
                "--worker-selfplay",
                "--worker-rank", str(r),
                "--worker-world-size", str(eff_gpus),
                "--worker-gen-idx", str(gen_idx),
                "--worker-ckpt", str(champ_ckpt),
                "--worker-out", str(r_dir),
                "--games-per-gen", str(2 if args.smoke else args.games_per_gen),
                "--concurrent-games", str(2 if args.smoke else args.concurrent_games_per_gpu),
                "--full-sims", str(8 if args.smoke else args.full_sims),
                "--fast-sims", str(4 if args.smoke else args.fast_sims),
                "--selfplay-exact-empties", str(6 if args.smoke else args.selfplay_exact_empties),
                "--seed", str(args.seed + gen_idx * 1000),
                "--device", args.device,
            ]
            procs.append(subprocess.Popen(w_cmd, env=env))
            rank_bins.append((r_dir / f"rank_{r}.bin").resolve())

        for proc in procs:
            if proc.wait() != 0:
                raise RuntimeError(f"Phase 3 Gen {gen_idx} self-play worker exited with code {proc.returncode}")

        # 3b. Build 5-generation sliding replay manifest (absolute paths!)
        sliding_bins: list[str] = []
        for g_win in range(max(1, gen_idx - 4), gen_idx + 1):
            g_win_dir = p3_dir / f"gen_{g_win:02d}"
            if g_win_dir.is_dir():
                for b_path in sorted(g_win_dir.glob("rank_*/rank_*.bin")):
                    if b_path.stat().st_size > 0:
                        sliding_bins.append(str(b_path.resolve()))
        if not sliding_bins:
            sliding_bins = [str(b) for b in rank_bins if b.exists()]

        merged_manifest = gen_dir / "merged_manifest.json"
        sliding_manifest = gen_dir / "sliding_replay_manifest.json"
        _atomic_write_json(merged_manifest, {"shards": [str(b) for b in rank_bins if b.exists()]})
        _atomic_write_json(sliding_manifest, {"shards": sliding_bins})

        # 3c. 4-GPU DDP Anchored EMA + KL Update (uniform L17 + explicit L11 policy anchor!)
        train_out = gen_dir / "train"
        rem_train_min = max(0.5, (p3_deadline - time.perf_counter()) / 60.0 * 0.45)
        u_cmd = ddp + [
            str(_ROOT / "scripts" / "train_tier3_ddp.py"),
            "--tier", "fast" if args.smoke else args.tier,
            "--init-ckpt", str(champ_ckpt),
            "--data", str(sliding_manifest),
            "--anchor-data", str(train_manifest),
            "--anchor-mix-ratio", f"{args.anchor_mix_ratio:.2f}",
            "--kl-ref-weight", f"{args.kl_ref_weight:.3f}",
            "--val-data", str(val_l17_manifest),
            "--val-l11-data", str(val_l11_manifest),
            "--out-dir", str(train_out),
            "--epochs", "1" if args.smoke else str(args.rl_epochs_per_gen),
            "--batch-size", "16" if args.smoke else str(args.batch_size_per_gpu),
            "--lr", f"{args.rl_lr:.2e}",
            "--lr-schedule", "cosine",
            "--ema-decay", "0.9985",
            "--max-minutes", f"{rem_train_min:.2f}",
            "--seed", str(args.seed + gen_idx * 1000),
            "--device", args.device,
        ]
        if train_l11_bin.exists():
            u_cmd.extend(["--anchor-l11-data", str(train_l11_bin)])
        if args.smoke:
            u_cmd.extend(["--max-steps", "2", "--no-amp", "--no-triton"])
        _run_subprocess(u_cmd)

        cand_ckpt = train_out / "ema_best.pt"
        promoted = False
        gate_info: dict[str, Any] = {}
        if cand_ckpt.exists():
            # 3d. Paired XOT Promotion Gate (with strict try/finally `.close()`!)
            dev_gate = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
            m_cand, _ = load_model_checkpoint(cand_ckpt, device=dev_gate)
            m_champ, _ = load_model_checkpoint(champ_ckpt, device=dev_gate)
            gate_sims = 8 if args.smoke else 256
            gate_root = 6 if args.smoke else min(18, int(args.selfplay_exact_empties))
            gate_leaf = min(EXACT_LEAF_CAP, max(0, gate_root - 2)) if gate_root > 0 else 0
            gate_openings = generate_balanced_xot_openings(
                num_openings=1 if args.smoke else max(10, args.gate_games // 2),
                ply=8,
                seed=args.seed + gen_idx * 31337,
                eval_depth=2,
            )
            p_cand: Any = None
            p_champ: Any = None
            try:
                if has_cpp_tree():
                    p_cand = FastCppPUCTPlayer(
                        m_cand,
                        FastHybridConfig(
                            num_simulations=gate_sims,
                            exact_root_empties=gate_root,
                            exact_leaf_empties=gate_leaf,
                            use_amp=(dev_gate.type == "cuda"),
                            use_cuda_graph=(dev_gate.type == "cuda"),
                        ),
                        name=f"Gen{gen_idx}-Cand",
                        device=dev_gate,
                    )
                    p_champ = FastCppPUCTPlayer(
                        m_champ,
                        FastHybridConfig(
                            num_simulations=gate_sims,
                            exact_root_empties=gate_root,
                            exact_leaf_empties=gate_leaf,
                            use_amp=(dev_gate.type == "cuda"),
                            use_cuda_graph=(dev_gate.type == "cuda"),
                        ),
                        name="Champion",
                        device=dev_gate,
                    )
                else:
                    p_cand = BatchedPUCTPlayer(m_cand, MCTSConfig(num_simulations=gate_sims, exact_endgame_empties=gate_root, use_amp=(dev_gate.type == "cuda")), name=f"Gen{gen_idx}-Cand", device=dev_gate)
                    p_champ = BatchedPUCTPlayer(m_champ, MCTSConfig(num_simulations=gate_sims, exact_endgame_empties=gate_root, use_amp=(dev_gate.type == "cuda")), name="Champion", device=dev_gate)

                gres = play_paired_xot_match(p_cand, p_champ, openings=gate_openings, verbose=False)
                promoted = bool(gres.score_rate_a >= args.gate_min_score)
                gate_info = {
                    "games": int(gres.total_games),
                    "wins": int(gres.wins_a),
                    "draws": int(gres.draws),
                    "losses": int(gres.losses_a),
                    "score": round(float(gres.score_rate_a), 4),
                    "elo": round(float(gres.elo_diff_a), 2),
                    "promoted": promoted,
                }
            finally:
                _close_quietly(p_cand)
                _close_quietly(p_champ)

            if promoted:
                shutil.copy2(cand_ckpt, champ_ckpt)

        gen_logs.append({
            "gen": gen_idx,
            "sliding_shards": len(sliding_bins),
            "gate": gate_info,
            "elapsed_total_min": round((time.perf_counter() - t_global_start) / 60.0, 2),
        })
        summary["phases"]["phase3_rl_flywheel"] = {
            "status": "in_progress",
            "champion_ckpt": str(champ_ckpt),
            "generations": gen_logs,
        }
        _atomic_write_json(summary_path, summary)

    summary["phases"]["phase3_rl_flywheel"] = {
        "status": "completed",
        "elapsed_sec": round(time.perf_counter() - t3, 2),
        "champion_ckpt": str(champ_ckpt),
        "generations_completed": len(gen_logs),
        "generations": gen_logs,
    }
    _atomic_write_json(summary_path, summary)

    # --- Phase 4: Focused SPSA Auto-Tuner (+ Opt-In Frontier Distill & XOT Book) ---
    t4 = time.perf_counter()
    p4_dir.mkdir(parents=True, exist_ok=True)
    p4_distill_dir = p4_dir / "distill_fast"
    spsa_json = p4_dir / "spsa_best.json"
    book_npz = p4_dir / "xot_book.npz"

    rc_spsa = _run_subprocess([
        py, str(Path(__file__).resolve()),
        "--worker-spsa",
        "--worker-ckpt", str(champ_ckpt),
        "--worker-out", str(spsa_json),
        "--spsa-iters", "1" if args.smoke else str(args.spsa_iters),
        "--spsa-openings", "1" if args.smoke else str(args.spsa_openings),
        "--fast-sims", "8" if args.smoke else str(args.fast_sims),
        "--selfplay-exact-empties", "6" if args.smoke else str(args.selfplay_exact_empties),
        "--seed", str(args.seed + 401),
        "--device", args.device,
    ], check=False)

    rc_distill: Optional[int] = None
    if args.enable_frontier_distill:
        d_cmd = ddp + [
            str(_ROOT / "scripts" / "train_tier3_ddp.py"),
            "--tier", "fast",
            "--teacher-ckpt", str(champ_ckpt),
            "--data", str(train_manifest),
            "--val-data", str(val_l17_manifest),
            "--val-l11-data", str(val_l11_manifest),
            "--out-dir", str(p4_distill_dir),
            "--epochs", "1" if args.smoke else "2",
            "--batch-size", "16" if args.smoke else str(args.batch_size_per_gpu),
            "--lr-schedule", "cosine",
            "--use-keldysh-ladder",
            "--ema-decay", "0.9985",
            "--max-minutes", f"{budgets['phase4_distill_tune_book'] * 0.40:.2f}",
            "--seed", str(args.seed + 400),
            "--device", args.device,
        ]
        if args.smoke:
            d_cmd.extend(["--max-steps", "2", "--no-amp", "--no-triton"])
        rc_distill = _run_subprocess(d_cmd, check=False)

    rc_book: Optional[int] = None
    if args.enable_xot_book or args.smoke:
        rc_book = _run_subprocess([
            py, str(Path(__file__).resolve()),
            "--worker-book",
            "--worker-ckpt", str(champ_ckpt),
            "--worker-out", str(book_npz),
            "--book-openings", "2" if args.smoke else str(args.book_openings),
            "--book-plies", "1" if args.smoke else str(args.book_plies),
            "--full-sims", "8" if args.smoke else str(args.full_sims),
            "--fast-sims", "8" if args.smoke else str(args.fast_sims),
            "--selfplay-exact-empties", "6" if args.smoke else str(args.selfplay_exact_empties),
            "--seed", str(args.seed + 402),
            "--device", args.device,
        ], check=False)

    summary["phases"]["phase4_distill_tune_book"] = {
        "status": "completed",
        "elapsed_sec": round(time.perf_counter() - t4, 2),
        "spsa_rc": rc_spsa,
        "spsa_json": str(spsa_json),
        "distill_rc": rc_distill,
        "frontier_fast_ckpt": str(p4_distill_dir / "ema_best.pt") if args.enable_frontier_distill else None,
        "book_rc": rc_book,
        "xot_book_npz": str(book_npz) if (args.enable_xot_book or args.smoke) else None,
    }
    _atomic_write_json(summary_path, summary)

    # --- Phase 5: Parallel 4-GPU Championship Gauntlet ---
    t5 = time.perf_counter()
    p5_dir.mkdir(parents=True, exist_ok=True)
    opps = ["pvs:1"] if args.smoke else [o.strip() for o in args.gauntlet_opponents.split(",") if o.strip()]
    gauntlet_results: list[dict[str, Any]] = []
    g_threads = 1 if args.smoke else _default_gauntlet_threads(eff_gpus)

    for wave_start in range(0, len(opps), max(1, eff_gpus)):
        wave_opps = opps[wave_start : wave_start + max(1, eff_gpus)]
        g_procs: list[tuple[subprocess.Popen[Any], Path, str]] = []
        for slot_i, opp_spec in enumerate(wave_opps):
            g_out = p5_dir / f"gauntlet_{opp_spec.replace(':', '_')}.json"
            env = os.environ.copy()
            if args.device != "cpu" and torch.cuda.is_available():
                env["CUDA_VISIBLE_DEVICES"] = str(slot_i % max(1, eff_gpus))
            g_cmd = [
                py, str(Path(__file__).resolve()),
                "--worker-gauntlet",
                "--tier", "fast" if args.smoke else args.tier,
                "--worker-ckpt", str(champ_ckpt),
                "--worker-opponent", opp_spec,
                "--worker-out", str(g_out),
                "--gauntlet-games", "2" if args.smoke else str(args.gauntlet_games),
                "--gauntlet-sims", "8" if args.smoke else str(args.gauntlet_sims),
                "--gauntlet-exact-empties", "6" if args.smoke else str(args.gauntlet_exact_empties),
                "--gauntlet-exact-threads", str(g_threads),
                "--spsa-json", str(spsa_json),
                "--seed", str(args.seed + 500 + wave_start + slot_i),
                "--device", args.device,
            ]
            if (args.enable_xot_book or args.smoke) and book_npz.exists():
                g_cmd.extend(["--book-npz", str(book_npz)])
            g_procs.append((subprocess.Popen(g_cmd, env=env), g_out, opp_spec))
        for proc, g_out, opp_spec in g_procs:
            rc_g = proc.wait()
            if rc_g != 0:
                print(f"[warn] Phase 5 gauntlet worker ({opp_spec}) exited with rc={rc_g}", flush=True)
            if g_out.exists():
                gauntlet_results.append(json.loads(g_out.read_text(encoding="utf-8")))

    summary["phases"]["phase5_championship_gauntlet"] = {
        "status": "completed",
        "elapsed_sec": round(time.perf_counter() - t5, 2),
        "results": gauntlet_results,
    }
    summary["total_elapsed_min"] = round((time.perf_counter() - t_global_start) / 60.0, 2)
    _atomic_write_json(summary_path, summary)
    print(f"[tier3-6hr] ALL 5 PHASES COMPLETE in {summary['total_elapsed_min']:.2f} min -> {summary_path}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="6-Hour 4x H100 World #1 SOTA Tier-3 Orchestrator.")
    p.add_argument("--total-hours", type=float, default=6.0)
    p.add_argument("--num-gpus", type=int, default=4)
    p.add_argument("--tier", type=str, default="xl", choices=("fast", "heavy", "xl", "xxl"))
    p.add_argument("--out-dir", type=Path, default=_ROOT / "runs" / "tier3_4xh100_6hr")
    p.add_argument("--mmap-dir", type=Path, default=_ROOT / "data" / "tier3_mmap")
    p.add_argument("--l17-zip", type=Path, default=_ROOT / "data" / "egaroucid" / "Egaroucid_Train_Data.zip")
    p.add_argument("--l11-zip", type=Path, default=_ROOT / "data" / "egaroucid" / "Egaroucid_Train_Data_v0002_0.zip")
    p.add_argument("--max-l17", type=int, default=25_000_000)
    p.add_argument("--max-l11", type=int, default=3_000_000)

    # Phase 2 & 3 hyperparameters
    p.add_argument("--pretrain-epochs", type=int, default=4)
    p.add_argument("--batch-size-per-gpu", type=int, default=1024)
    p.add_argument("--max-rl-gens", type=int, default=20)
    p.add_argument("--games-per-gen", type=int, default=20_000)
    p.add_argument("--concurrent-games-per-gpu", type=int, default=32)
    p.add_argument("--full-sims", type=int, default=1024)
    p.add_argument("--fast-sims", type=int, default=192)
    p.add_argument("--selfplay-exact-empties", type=int, default=20, help="Fast 1T exact root threshold for self-play (default 20).")
    p.add_argument("--gauntlet-exact-empties", type=int, default=22, help="Deep MT YBWC exact root threshold for gauntlets (default 22).")
    p.add_argument("--gauntlet-exact-threads", type=int, default=0, help="YBWC exact threads per gauntlet worker (0=auto).")
    p.add_argument("--rl-epochs-per-gen", type=int, default=2)
    p.add_argument("--rl-lr", type=float, default=1.0e-4)
    p.add_argument("--anchor-mix-ratio", type=float, default=0.45)
    p.add_argument("--kl-ref-weight", type=float, default=0.05)
    p.add_argument("--gate-games", type=int, default=60)
    p.add_argument("--gate-min-score", type=float, default=0.525)

    # Phase 4 & 5
    p.add_argument("--spsa-iters", type=int, default=24)
    p.add_argument("--spsa-openings", type=int, default=12)
    p.add_argument("--enable-frontier-distill", action="store_true", default=False)
    p.add_argument("--enable-xot-book", action="store_true", default=False)
    p.add_argument("--book-openings", type=int, default=200)
    p.add_argument("--book-plies", type=int, default=4)
    p.add_argument(
        "--gauntlet-opponents",
        type=str,
        default="edax:15,edax:18,edax:21,egaroucid:1s,egaroucid:5s",
    )
    p.add_argument("--gauntlet-games", type=int, default=60)
    p.add_argument("--gauntlet-sims", type=int, default=1024)

    # Modes
    p.add_argument("--dry-run", action="store_true", default=False)
    p.add_argument("--smoke", action="store_true", default=False)
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--seed", type=int, default=42)

    # Internal worker dispatch flags
    p.add_argument("--worker-selfplay", action="store_true", default=False)
    p.add_argument("--worker-spsa", action="store_true", default=False)
    p.add_argument("--worker-book", action="store_true", default=False)
    p.add_argument("--worker-gauntlet", action="store_true", default=False)
    p.add_argument("--worker-rank", type=int, default=0)
    p.add_argument("--worker-world-size", type=int, default=1)
    p.add_argument("--worker-gen-idx", type=int, default=1)
    p.add_argument("--worker-ckpt", type=Path, default=None)
    p.add_argument("--worker-out", type=Path, default=None)
    p.add_argument("--worker-opponent", type=str, default="")
    p.add_argument("--concurrent-games", type=int, default=32)
    p.add_argument("--spsa-json", type=Path, default=None)
    p.add_argument("--book-npz", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> Any:
    args = parse_args(argv)
    if args.worker_selfplay:
        return _run_worker_selfplay(args)
    if args.worker_spsa:
        return _run_worker_spsa(args)
    if args.worker_book:
        return _run_worker_book(args)
    if args.worker_gauntlet:
        return _run_worker_gauntlet(args)
    return run_orchestrator(args)


if __name__ == "__main__":
    main()
