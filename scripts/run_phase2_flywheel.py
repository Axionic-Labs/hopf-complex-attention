#!/usr/bin/env python
"""Turnkey Multi-Generation Phase-2 Self-Play Flywheel Orchestrator (Gen 0 -> Gen G).

Powered by pure C++20 `FastCppPUCTPlayer` (`othello_tree.dll` + BF16 CUDA Graphs):
  Gen g = 1..G:
    1. Self-play `games_per_gen` balanced 8-ply XOT games (`FastCppPUCTPlayer`, exact retrograde
       endgame backpropagation at `exact_root_empties` / `exact_leaf_empties`, and hard-example
       soliton mining `hardness = |v_laminar - v_target|`); save `gen{g}_selfplay.npz`.
    2. Build sliding 2-generation self-play replay window + supervised `--anchor-data` mix
       (`anchor_mix_ratio`) and fine-tune candidate under F_BV + S_SK (BF16 AMP, `2x` hard-soliton
       oversampling, `stage_aux_weight`); save `gen{g}_candidate.pt`.
    3. Run paired XOT promotion gate (`2 * gate_openings` games via `FastCppPUCTPlayer`) vs
       current champion; promote if `score_rate >= promote_score_rate` (default `0.52`).
    4. Track current champion on a fixed unseen XOT benchmark suite (`2 * bench_openings` games)
       against `CppPVS-d4`, `CppPVS-d5`, `CppPVS-d6`, and optional `--bench-ckpt` (equal sims)
       to record a clean Generation-by-Generation Elo Learning Curve.
    5. Atomically write `flywheel_summary.json` after EVERY generation so nothing is ever lost.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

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

from othello_hopf.data import (  # noqa: E402
    OthelloPositionDataset,
    load_npz_dataset,
    save_npz_dataset,
)
from othello_hopf.game import has_cpp_core  # noqa: E402
from othello_hopf.game.xot import (  # noqa: E402
    XOTOpening,
    generate_balanced_xot_openings,
)
from othello_hopf.rl import (  # noqa: E402
    SelfPlayConfig,
    finetune_on_selfplay,
    generate_self_play_dataset,
    run_paired_xot_gate,
)
from othello_hopf.search.edax_bridge import (  # noqa: E402
    CppPVSPlayer,
    play_paired_xot_match,
)
from othello_hopf.search.fast_hybrid_search import (  # noqa: E402
    FastCppPUCTPlayer,
    FastHybridConfig,
    has_cpp_tree,
    load_model_checkpoint,
)
from othello_hopf.search.mcts import BatchedPUCTPlayer, MCTSConfig  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Multi-Generation Phase-2 Self-Play Flywheel (Gen 0 -> Gen G)."
    )
    parser.add_argument(
        "--init-ckpt",
        type=str,
        required=True,
        help="Path to Gen-0 initial checkpoint (e.g. runs/run003_v5/hopf_v5_best.pt).",
    )
    parser.add_argument(
        "--anchor-data",
        type=str,
        default=None,
        help="Optional supervised anchor .npz dataset blended during fine-tuning to prevent forgetting.",
    )
    parser.add_argument("--generations", type=int, default=3, help="Number of RL generations (default: 3).")
    parser.add_argument("--games-per-gen", type=int, default=400, help="Self-play XOT games/gen (default: 400).")
    parser.add_argument("--sims", type=int, default=256, help="MCTS simulations/move in self-play (default: 256).")
    parser.add_argument("--batch-leaves", type=int, default=32, help="Virtual-loss leaf batch size (default: 32).")
    parser.add_argument(
        "--exact-root-empties",
        type=int,
        default=18,
        help="Exact C++20 root endgame solver threshold in empties (default: 18).",
    )
    parser.add_argument(
        "--exact-leaf-empties",
        type=int,
        default=14,
        help="Exact C++20 in-tree leaf endgame solver threshold in empties (default: 14).",
    )
    parser.add_argument("--finetune-epochs", type=int, default=6, help="Fine-tuning epochs/gen (default: 6).")
    parser.add_argument("--finetune-lr", type=float, default=6e-4, help="Fine-tuning AdamW LR (default: 6e-4).")
    parser.add_argument("--finetune-batch-size", type=int, default=128, help="Fine-tuning batch size (default: 128).")
    parser.add_argument(
        "--stage-aux-weight",
        type=float,
        default=0.25,
        help="Keldysh-GBDT intermediate stage auxiliary loss weight (default: 0.25).",
    )
    parser.add_argument(
        "--soliton-oversample",
        type=float,
        default=2.0,
        help="Priority sampling multiplier for mined hard solitons (default: 2.0).",
    )
    parser.add_argument(
        "--soliton-threshold",
        type=float,
        default=4.0,
        help="Hard-example soliton mining threshold |v_laminar - v_target| in discs (default: 4.0).",
    )
    parser.add_argument(
        "--anchor-mix-ratio",
        type=float,
        default=0.35,
        help="Supervised anchor mix ratio during fine-tuning (default: 0.35).",
    )
    parser.add_argument(
        "--replay-window",
        type=int,
        default=2,
        help="Number of recent self-play generations kept in sliding replay buffer (default: 2).",
    )
    parser.add_argument(
        "--gate-openings",
        type=int,
        default=30,
        help="Paired XOT openings for candidate promotion gate (2 games/opening; default: 30 = 60 games).",
    )
    parser.add_argument("--gate-sims", type=int, default=256, help="Simulations/move in gate match (default: 256).")
    parser.add_argument(
        "--promote-score-rate",
        type=float,
        default=0.52,
        help="Minimum paired XOT score rate to promote candidate to champion (default: 0.52).",
    )
    parser.add_argument(
        "--bench-openings",
        type=int,
        default=20,
        help="Fixed unseen XOT openings per benchmark opponent (2 games/opening; default: 20 = 40 games).",
    )
    parser.add_argument(
        "--bench-sims",
        type=int,
        default=None,
        help="Simulations/move in benchmark suite (defaults to --gate-sims).",
    )
    parser.add_argument(
        "--bench-ckpt",
        type=str,
        default=None,
        help="Optional fixed baseline checkpoint (e.g. transformer_best.pt) to track Elo against at equal sims.",
    )
    parser.add_argument("--xot-file", type=str, default=None, help="Optional XOT openings file for self-play.")
    parser.add_argument("--no-cpp-tree", action="store_true", help="Force Python BatchedPUCTPlayer fallback.")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture in search.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA BF16/FP16 AMP.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="runs/phase2_flywheel",
        help="Output directory for self-play datasets, checkpoints, and flywheel_summary.json.",
    )
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, or cpu.")
    parser.add_argument("--seed", type=int, default=42, help="Master random seed (default: 42).")
    parser.add_argument("--quiet", action="store_true", help="Reduce per-game progress logs.")
    return parser.parse_args(argv)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp_path, path)


def _merge_sliding_replay(datasets: Sequence[OthelloPositionDataset]) -> OthelloPositionDataset:
    """Concatenate sliding-window self-play generations with strictly disjoint `game_id`s."""
    if len(datasets) == 1:
        return datasets[0]

    Ps: list[np.ndarray] = []
    Os: list[np.ndarray] = []
    discs: list[np.ndarray] = []
    moves: list[np.ndarray] = []
    hards: list[np.ndarray] = []
    gids: list[np.ndarray] = []

    offset = 0
    for ds in datasets:
        if len(ds) == 0:
            continue
        Ps.append(ds.P)
        Os.append(ds.O)
        discs.append(ds.disc_target)
        moves.append(ds.best_move)
        hards.append(ds.hardness)
        min_g = int(ds.game_id.min())
        shifted = ds.game_id.astype(np.int64) - min_g + offset
        gids.append(shifted.astype(np.int32))
        offset = int(shifted.max()) + 1

    return OthelloPositionDataset(
        P=np.concatenate(Ps),
        O=np.concatenate(Os),
        disc_target=np.concatenate(discs),
        best_move=np.concatenate(moves),
        hardness=np.concatenate(hards),
        game_id=np.concatenate(gids),
        metadata={"source": "sliding_replay_window", "num_generations_merged": len(datasets)},
    )


def _make_eval_player(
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
) -> FastCppPUCTPlayer | BatchedPUCTPlayer:
    if use_cpp_tree and has_cpp_tree():
        eff_root = max(0, int(exact_root_empties))
        eff_leaf = min(max(0, int(exact_leaf_empties)), eff_root) if eff_root > 0 else 0
        fcfg = FastHybridConfig(
            num_simulations=sims,
            batch_leaves=batch_leaves,
            exact_root_empties=eff_root,
            exact_leaf_empties=eff_leaf,
            use_amp=use_amp,
            use_cuda_graph=use_cuda_graph,
        )
        return FastCppPUCTPlayer(model=model, config=fcfg, name=name, device=device, seed=seed)

    mcfg = MCTSConfig(
        num_simulations=sims,
        batch_leaves=batch_leaves,
        exact_endgame_empties=exact_root_empties,
        use_amp=use_amp,
    )
    return BatchedPUCTPlayer(model=model, config=mcfg, name=name, device=device, seed=seed)


def evaluate_champion_benchmark(
    champion_model: nn.Module,
    champion_label: str,
    bench_openings: Sequence[XOTOpening],
    device: torch.device,
    bench_sims: int,
    batch_leaves: int,
    exact_root_empties: int,
    exact_leaf_empties: int,
    use_cpp_tree: bool,
    use_cuda_graph: bool,
    use_amp: bool,
    bench_model: Optional[nn.Module] = None,
    bench_model_name: Optional[str] = None,
    seed: int = 9000,
    verbose: bool = False,
) -> dict[str, Any]:
    """Evaluate `champion_model` on the fixed unseen XOT suite vs CppPVS-d4/d5/d6 & optional bench ckpt."""
    t0 = time.perf_counter()
    champ_player = _make_eval_player(
        model=champion_model,
        name=champion_label,
        device=device,
        sims=bench_sims,
        batch_leaves=batch_leaves,
        exact_root_empties=exact_root_empties,
        exact_leaf_empties=exact_leaf_empties,
        use_cpp_tree=use_cpp_tree,
        use_cuda_graph=use_cuda_graph,
        use_amp=use_amp,
        seed=seed,
    )

    bench_player: Optional[FastCppPUCTPlayer | BatchedPUCTPlayer] = None
    results: dict[str, Any] = {}

    try:
        opponents: list[tuple[str, Any]] = [
            ("CppPVS-d4", CppPVSPlayer(depth=4, exact_empties=10, name="CppPVS-d4")),
            ("CppPVS-d5", CppPVSPlayer(depth=5, exact_empties=10, name="CppPVS-d5")),
            ("CppPVS-d6", CppPVSPlayer(depth=6, exact_empties=12, name="CppPVS-d6")),
        ]
        if bench_model is not None:
            b_label = bench_model_name or "BenchBaseline"
            bench_player = _make_eval_player(
                model=bench_model,
                name=b_label,
                device=device,
                sims=bench_sims,
                batch_leaves=batch_leaves,
                exact_root_empties=exact_root_empties,
                exact_leaf_empties=exact_leaf_empties,
                use_cpp_tree=use_cpp_tree,
                use_cuda_graph=use_cuda_graph,
                use_amp=use_amp,
                seed=seed + 17,
            )
            opponents.append((b_label, bench_player))

        for opp_key, opp in opponents:
            champ_player.reset_stats()
            if isinstance(opp, (FastCppPUCTPlayer, BatchedPUCTPlayer)):
                opp.reset_stats()
            match_res = play_paired_xot_match(
                player_a=champ_player,
                player_b=opp,
                openings=bench_openings,
                seed=seed,
                verbose=verbose,
            )
            print("    [BENCH] " + match_res.summary_str())
            results[opp_key] = {
                **match_res.to_dict(include_games=False),
                "champion_stats": champ_player.stats.to_dict(),
            }
    finally:
        if isinstance(champ_player, FastCppPUCTPlayer):
            champ_player.close()
        if isinstance(bench_player, FastCppPUCTPlayer):
            bench_player.close()

    return {
        "matches": results,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _print_learning_curve(summary: dict[str, Any], bench_key_extra: Optional[str]) -> None:
    cols = ["CppPVS-d4", "CppPVS-d5", "CppPVS-d6"]
    if bench_key_extra:
        cols.append(bench_key_extra)

    col_hdr = " | ".join(f"{c:>18}" for c in cols)
    header = f"{'Gen':<6} | {'Gate':<18} | {'Status':<8} | {col_hdr}"
    sep = "-" * len(header)
    print("\n" + "=" * len(header))
    print("Phase-2 Self-Play Flywheel — Generation-by-Generation Elo Learning Curve")
    print(sep)
    print(header)
    print(sep)

    for entry in summary["generations"]:
        g_lbl = f"Gen {entry['generation']}"
        if entry["generation"] == 0:
            gate_str = "init baseline"
            status_str = "INIT"
        else:
            gate = entry["gate"]
            gate_str = f"{gate['score_rate_a'] * 100:5.1f}% ({gate['elo_diff_a']:+5.0f})"
            status_str = "PROMOTED" if gate["promoted"] else "HELD"

        bm = entry["benchmark"]["matches"]
        b_cells = []
        for c in cols:
            if c in bm:
                m = bm[c]
                b_cells.append(f"{m['elo_diff_a']:+6.1f} ({m['score_rate_a'] * 100:4.1f}%)")
            else:
                b_cells.append(f"{'n/a':>18}")
        print(f"{g_lbl:<6} | {gate_str:<18} | {status_str:<8} | " + " | ".join(f"{x:>18}" for x in b_cells))
    print("=" * len(header) + "\n")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_all = time.perf_counter()
    device = _resolve_device(args.device)
    use_amp = not args.no_amp
    use_cpp_tree = (not args.no_cpp_tree) and has_cpp_tree()
    use_cuda_graph = (not args.no_cuda_graph) and (device.type == "cuda")
    bench_sims = args.bench_sims if args.bench_sims is not None else args.gate_sims

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "flywheel_summary.json"

    # Load Gen-0 initial champion
    champion_model, init_ckpt = load_model_checkpoint(args.init_ckpt, device=device)
    model_type = str(init_ckpt.get("model_type", "hopf")).lower()
    cfg_dict = dict(init_ckpt.get("config", {}))
    champion_ckpt_path = out_dir / "champion_best.pt"
    shutil.copyfile(args.init_ckpt, champion_ckpt_path)

    # Load optional supervised anchor dataset
    anchor_ds: Optional[OthelloPositionDataset] = None
    if args.anchor_data is not None:
        anchor_ds = load_npz_dataset(args.anchor_data)

    # Load optional benchmark baseline checkpoint (e.g. transformer_best.pt)
    bench_model: Optional[nn.Module] = None
    bench_model_name: Optional[str] = None
    if args.bench_ckpt is not None:
        bench_model, b_ckpt = load_model_checkpoint(args.bench_ckpt, device=device)
        b_type = str(b_ckpt.get("model_type", "baseline"))
        bench_model_name = f"{b_type}:{Path(args.bench_ckpt).stem}"

    # Fixed unseen XOT benchmark openings (disjoint seed from self-play & gate!)
    bench_openings = generate_balanced_xot_openings(
        num_openings=args.bench_openings,
        ply=8,
        seed=args.seed + 777_000,
        eval_depth=4,
        max_abs_eval=3.0,
    )
    if len(bench_openings) < args.bench_openings:
        extra = generate_balanced_xot_openings(
            num_openings=args.bench_openings - len(bench_openings),
            ply=8,
            seed=args.seed + 888_000,
            eval_depth=0,
        )
        bench_openings.extend(extra)

    print(
        f"[flywheel] init={args.init_ckpt} ({model_type}) | device={device} | "
        f"cpp_core={has_cpp_core()} | cpp_tree={use_cpp_tree} | cuda_graph={use_cuda_graph} | "
        f"gens={args.generations} | games/gen={args.games_per_gen} | sims={args.sims} | "
        f"exact=({args.exact_root_empties}r/{args.exact_leaf_empties}l)"
    )
    if anchor_ds is not None:
        print(
            f"[flywheel] anchor_data={args.anchor_data} ({len(anchor_ds):,} pos, "
            f"mix_ratio={args.anchor_mix_ratio:.2f})"
        )
    if bench_model_name is not None:
        print(f"[flywheel] bench_ckpt={args.bench_ckpt} -> {bench_model_name} (equal {bench_sims} sims)")

    summary: dict[str, Any] = {
        "config": {
            "init_ckpt": str(args.init_ckpt),
            "model_type": model_type,
            "model_config": cfg_dict,
            "anchor_data": args.anchor_data,
            "generations": int(args.generations),
            "games_per_gen": int(args.games_per_gen),
            "sims": int(args.sims),
            "batch_leaves": int(args.batch_leaves),
            "exact_root_empties": int(args.exact_root_empties),
            "exact_leaf_empties": int(args.exact_leaf_empties),
            "finetune_epochs": int(args.finetune_epochs),
            "finetune_lr": float(args.finetune_lr),
            "finetune_batch_size": int(args.finetune_batch_size),
            "stage_aux_weight": float(args.stage_aux_weight),
            "soliton_oversample": float(args.soliton_oversample),
            "soliton_threshold": float(args.soliton_threshold),
            "anchor_mix_ratio": float(args.anchor_mix_ratio),
            "replay_window": int(args.replay_window),
            "gate_openings": int(args.gate_openings),
            "gate_sims": int(args.gate_sims),
            "promote_score_rate": float(args.promote_score_rate),
            "bench_openings": int(len(bench_openings)),
            "bench_sims": int(bench_sims),
            "bench_ckpt": args.bench_ckpt,
            "bench_model_name": bench_model_name,
            "device": str(device),
            "use_cpp_tree": bool(use_cpp_tree),
            "use_cuda_graph": bool(use_cuda_graph),
            "use_amp": bool(use_amp),
            "seed": int(args.seed),
        },
        "champion_generation": 0,
        "champion_checkpoint": str(champion_ckpt_path),
        "generations": [],
    }

    # --- Gen 0: Baseline Benchmark ---
    print(f"\n[flywheel] === Gen 0: Evaluating initial champion on {len(bench_openings)} unseen XOT openings ===")
    gen0_bench = evaluate_champion_benchmark(
        champion_model=champion_model,
        champion_label=f"{model_type}-Gen0",
        bench_openings=bench_openings,
        device=device,
        bench_sims=bench_sims,
        batch_leaves=args.batch_leaves,
        exact_root_empties=args.exact_root_empties,
        exact_leaf_empties=args.exact_leaf_empties,
        use_cpp_tree=use_cpp_tree,
        use_cuda_graph=use_cuda_graph,
        use_amp=use_amp,
        bench_model=bench_model,
        bench_model_name=bench_model_name,
        seed=args.seed + 9000,
        verbose=False,
    )
    last_bench = gen0_bench
    summary["generations"].append(
        {
            "generation": 0,
            "checkpoint": str(args.init_ckpt),
            "promoted": True,
            "benchmark": gen0_bench,
            "elapsed_total_sec": round(time.perf_counter() - t_all, 2),
        }
    )
    _atomic_write_json(summary_path, summary)

    # Sliding window of recent self-play datasets
    replay_window: list[OthelloPositionDataset] = []

    for gen in range(1, args.generations + 1):
        t_gen = time.perf_counter()
        print(f"\n[flywheel] ================= GENERATION {gen}/{args.generations} =================")

        # 1. Self-Play Generation + Exact Retrograde Labeling + Hard-Example Soliton Mining
        sp_cfg = SelfPlayConfig(
            num_games=args.games_per_gen,
            num_simulations=args.sims,
            batch_leaves=args.batch_leaves,
            exact_endgame_empties=args.exact_root_empties,
            exact_leaf_empties=args.exact_leaf_empties,
            use_cpp_tree=use_cpp_tree,
            use_cuda_graph=use_cuda_graph,
            stage_aux_weight=args.stage_aux_weight,
            soliton_hard_threshold=args.soliton_threshold,
            xot_file=args.xot_file,
            seed=args.seed + 1000 * gen,
            use_amp=use_amp,
        )
        sp_res = generate_self_play_dataset(
            model=champion_model,
            config=sp_cfg,
            device=device,
            verbose=not args.quiet,
        )
        sp_npz_path = save_npz_dataset(sp_res.dataset, out_dir / f"gen{gen}_selfplay.npz")
        sp_sum = sp_res.summary()
        print(
            f"  [Gen {gen} Self-Play] {sp_sum['num_positions']:,} pos "
            f"(exact={sp_sum['exact_endgame_positions']:,}, mid={sp_sum['midgame_positions']:,}) | "
            f"soliton_hard={sp_sum['soliton_hard_count']:,} ({sp_sum['soliton_hard_fraction'] * 100:.1f}%) | "
            f"sims/s={sp_sum['mcts_stats']['sims_per_sec']:.0f} | saved={sp_npz_path.name} ({sp_sum['elapsed_sec']:.1f}s)"
        )

        # Update sliding 2-generation replay window
        replay_window.append(sp_res.dataset)
        if len(replay_window) > max(1, int(args.replay_window)):
            replay_window = replay_window[-max(1, int(args.replay_window)) :]
        merged_replay = _merge_sliding_replay(replay_window)

        # 2. Fine-Tune Candidate on Sliding Replay + Supervised Anchor Mix
        cand_ckpt_path = out_dir / f"gen{gen}_candidate.pt"
        candidate_model, ft_info = finetune_on_selfplay(
            model=champion_model,
            model_type=model_type,
            model_cfg_dict=cfg_dict,
            dataset=merged_replay,
            device=device,
            epochs=args.finetune_epochs,
            batch_size=args.finetune_batch_size,
            lr=args.finetune_lr,
            soliton_hard_threshold=args.soliton_threshold,
            soliton_oversample=args.soliton_oversample,
            stage_aux_weight=args.stage_aux_weight,
            anchor_dataset=anchor_ds,
            anchor_mix_ratio=args.anchor_mix_ratio,
            use_amp=use_amp,
            seed=args.seed + 100 * gen,
            save_ckpt_path=cand_ckpt_path,
            verbose=not args.quiet,
        )

        # 3. Paired XOT Promotion Gate via FastCppPUCTPlayer
        print(
            f"  [Gen {gen} Gate] {2 * args.gate_openings} paired XOT games "
            f"({args.gate_sims} sims, exact={args.exact_root_empties}r/{args.exact_leaf_empties}l)..."
        )
        gate_res, promoted = run_paired_xot_gate(
            candidate_model=candidate_model,
            base_model=champion_model,
            device=device,
            num_openings=args.gate_openings,
            num_simulations=args.gate_sims,
            batch_leaves=args.batch_leaves,
            exact_endgame_empties=args.exact_root_empties,
            exact_leaf_empties=args.exact_leaf_empties,
            use_cpp_tree=use_cpp_tree,
            use_cuda_graph=use_cuda_graph,
            promote_threshold=args.promote_score_rate,
            seed=args.seed + 50_000 * gen,
            verbose=False,
        )
        print("    [GATE] " + gate_res.summary_str())
        print(
            f"    [VERDICT] {'PROMOTED -> new champion!' if promoted else 'HELD (champion unchanged)'} "
            f"(threshold >= {args.promote_score_rate * 100:.1f}%)"
        )

        if promoted:
            champion_model = candidate_model
            promoted_ckpt_path = out_dir / f"gen{gen}_promoted.pt"
            shutil.copyfile(cand_ckpt_path, promoted_ckpt_path)
            shutil.copyfile(cand_ckpt_path, champion_ckpt_path)
            summary["champion_generation"] = gen
            summary["champion_checkpoint"] = str(champion_ckpt_path)

            # 4. Evaluate newly promoted champion on fixed unseen XOT benchmark suite
            print(f"  [Gen {gen} Benchmark] Evaluating promoted Gen-{gen} champion on unseen XOT suite...")
            gen_bench = evaluate_champion_benchmark(
                champion_model=champion_model,
                champion_label=f"{model_type}-Gen{gen}",
                bench_openings=bench_openings,
                device=device,
                bench_sims=bench_sims,
                batch_leaves=args.batch_leaves,
                exact_root_empties=args.exact_root_empties,
                exact_leaf_empties=args.exact_leaf_empties,
                use_cpp_tree=use_cpp_tree,
                use_cuda_graph=use_cuda_graph,
                use_amp=use_amp,
                bench_model=bench_model,
                bench_model_name=bench_model_name,
                seed=args.seed + 9000,
                verbose=False,
            )
            last_bench = gen_bench
        else:
            gen_bench = copy.deepcopy(last_bench)
            gen_bench["carried_from_generation"] = summary["champion_generation"]

        gen_entry = {
            "generation": gen,
            "self_play_npz": str(sp_npz_path),
            "self_play": sp_sum,
            "replay_positions": int(len(merged_replay)),
            "candidate_checkpoint": str(cand_ckpt_path),
            "finetune": ft_info,
            "gate": {
                **gate_res.to_dict(include_games=False),
                "promoted": bool(promoted),
                "promote_threshold": float(args.promote_score_rate),
            },
            "benchmark": gen_bench,
            "active_champion_generation": summary["champion_generation"],
            "generation_elapsed_sec": round(time.perf_counter() - t_gen, 2),
            "elapsed_total_sec": round(time.perf_counter() - t_all, 2),
        }
        summary["generations"].append(gen_entry)

        # 5. Atomic incremental write after every generation
        _atomic_write_json(summary_path, summary)
        _print_learning_curve(summary, bench_model_name)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(
        f"[flywheel] Complete! Final champion: Gen {summary['champion_generation']} "
        f"({summary['champion_checkpoint']}) | Summary: {summary_path} | "
        f"Total time: {(time.perf_counter() - t_all) / 60.0:.1f} min"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
