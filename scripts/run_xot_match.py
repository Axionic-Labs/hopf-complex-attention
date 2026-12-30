#!/usr/bin/env python
"""Paired XOT tournament CLI for HopfOthelloNet, IsoFlopResNet, C++ PVS, and Edax 4.6."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

# Allow running directly from repository root without editable install
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _gxx = shutil.which("g++")
    if _gxx:
        os.add_dll_directory(str(Path(_gxx).parent))

from othello_hopf.game import (  # noqa: E402
    generate_balanced_xot_openings,
    has_cpp_core,
    load_xot_file,
)
from othello_hopf.models import (  # noqa: E402
    HopfConfig,
    HopfOthelloNet,
    HopfV5Config,
    HopfV5SpinorNet,
    IsoFlopResNet,
    ResNetConfig,
    TransformerConfig,
    VanillaRoPETransformer,
)
from othello_hopf.search import (  # noqa: E402
    CppPVSPlayer,
    EdaxPlayer,
    MatchResult,
    NeuralOthelloPlayer,
    OthelloPlayer,
    play_paired_xot_match,
)


def _filter_dataclass_kwargs(cls: type, raw: dict[str, Any]) -> dict[str, Any]:
    valid_keys = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in raw.items() if k in valid_keys}


def load_model_from_checkpoint(
    ckpt_path: str | Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a HopfOthelloNet or IsoFlopResNet from the shared Phase-1 checkpoint schema.

    Expected checkpoint dict schema:
        {"model_type": "hopf" | "resnet", "config": dict, "state_dict": dict,
         "metrics": dict, "profile": dict}
    """
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt: dict[str, Any] = torch.load(path, map_location=device, weights_only=False)
    model_type = str(ckpt["model_type"]).lower()
    cfg_dict = dict(ckpt.get("config", {}))

    if model_type == "hopf":
        cfg = HopfConfig(**_filter_dataclass_kwargs(HopfConfig, cfg_dict))
        model: nn.Module = HopfOthelloNet(cfg)
    elif model_type in ("hopf_v5", "hopfv5"):
        cfg = HopfV5Config(**_filter_dataclass_kwargs(HopfV5Config, cfg_dict))
        model = HopfV5SpinorNet(cfg)
    elif model_type in ("resnet", "d4_resnet"):
        cfg = ResNetConfig(**_filter_dataclass_kwargs(ResNetConfig, cfg_dict))
        model = IsoFlopResNet(cfg)
    elif model_type == "transformer":
        cfg = TransformerConfig(**_filter_dataclass_kwargs(TransformerConfig, cfg_dict))
        model = VanillaRoPETransformer(cfg)
    else:
        raise ValueError(f"Unsupported checkpoint model_type={model_type!r} in {path}")

    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def _make_neural_player(
    ckpt_path: str | Path,
    device: torch.device,
    args: argparse.Namespace,
    label_override: Optional[str] = None,
) -> tuple[NeuralOthelloPlayer, dict[str, Any]]:
    model, ckpt = load_model_from_checkpoint(ckpt_path, device)
    model_type = str(ckpt["model_type"]).lower()
    stem = Path(ckpt_path).stem
    mpc_tag = (
        f"-mpc{args.mpc_stage}"
        if (args.keldysh_mpc and model_type in ("hopf", "hopf_v5", "hopfv5") and (args.depth >= 2 or args.mpc_at_1ply))
        else ""
    )
    eg_tag = f"-eg{args.exact_endgame_empties}" if args.exact_endgame_empties > 0 else ""
    name = label_override or f"{model_type}:{stem}-d{args.depth}{mpc_tag}{eg_tag}"

    player = NeuralOthelloPlayer(
        model=model,
        name=name,
        depth=args.depth,
        device=device,
        use_keldysh_mpc=args.keldysh_mpc,
        mpc_stage=args.mpc_stage,
        mpc_margin=args.mpc_margin,
        mpc_at_1ply=args.mpc_at_1ply,
        soliton_skip_threshold=args.soliton_skip_threshold,
        exact_endgame_empties=args.exact_endgame_empties,
        use_amp=not args.no_amp,
    )
    meta = {
        "name": name,
        "checkpoint": str(ckpt_path),
        "model_type": model_type,
        "config": ckpt.get("config", {}),
        "metrics": ckpt.get("metrics", {}),
        "profile": ckpt.get("profile", {}),
    }
    return player, meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run paired XOT Othello tournaments for Hopf, ResNet, C++ PVS, and Edax 4.6."
    )
    parser.add_argument("--hopf-ckpt", type=str, default=None, help="Path to HopfOthelloNet checkpoint.")
    parser.add_argument("--resnet-ckpt", type=str, default=None, help="Path to IsoFlopResNet checkpoint.")
    parser.add_argument("--ckpt-a", type=str, default=None, help="Optional generic checkpoint A.")
    parser.add_argument("--ckpt-b", type=str, default=None, help="Optional generic checkpoint B.")

    parser.add_argument("--pvs-depth", type=int, default=None, help="Run against C++ PVS at this depth.")
    parser.add_argument(
        "--pvs-exact-empties",
        type=int,
        default=10,
        help="Exact endgame empties for C++ PVS opponent (default: 10).",
    )

    parser.add_argument("--edax-level", type=int, default=None, help="Run against Edax 4.6 at this level.")
    parser.add_argument(
        "--edax-bin",
        type=str,
        default=None,
        help="Optional explicit path to Edax 4.6 binary (auto-discovered if omitted).",
    )
    parser.add_argument("--edax-threads", type=int, default=1, help="Threads for Edax 4.6 (default: 1).")
    parser.add_argument("--edax-book", action="store_true", help="Allow Edax opening book (default: off).")

    parser.add_argument(
        "--depth",
        type=int,
        choices=(0, 1, 2),
        default=1,
        help="Neural search ply depth: 0=policy, 1=1-ply, 2=2-ply NegaMax (default: 1).",
    )
    mpc_grp = parser.add_mutually_exclusive_group()
    mpc_grp.add_argument(
        "--keldysh-mpc",
        dest="keldysh_mpc",
        action="store_true",
        default=True,
        help="Enable native Keldysh-MPC early exit on Hopf models (default: enabled).",
    )
    mpc_grp.add_argument(
        "--no-keldysh-mpc",
        dest="keldysh_mpc",
        action="store_false",
        help="Disable Keldysh-MPC early exit.",
    )
    parser.add_argument("--mpc-stage", type=int, default=2, help="Shallow stage for Keldysh-MPC at 2-ply (default: 2).")
    parser.add_argument("--mpc-margin", type=float, default=6.0, help="Keldysh-MPC margin in discs (default: 6.0).")
    parser.add_argument("--mpc-at-1ply", action="store_true", help="Also apply Keldysh-MPC pruning at 1-ply (default: off).")
    parser.add_argument(
        "--soliton-skip-threshold",
        type=float,
        default=None,
        help="Optional Z2 soliton skip threshold during inference.",
    )
    parser.add_argument(
        "--exact-endgame-empties",
        type=int,
        default=0,
        help="Optional C++ exact endgame solver handoff empties for neural players (default: 0 = pure NN).",
    )
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA AMP autocast during search.")

    parser.add_argument(
        "--games",
        type=int,
        default=None,
        help="Total paired games to play (2 games per opening; overrides --num-openings).",
    )
    parser.add_argument(
        "--num-openings",
        "--openings",
        dest="num_openings",
        type=int,
        default=20,
        help="Number of XOT openings (each played twice swapping colors; default: 20 = 40 games).",
    )
    parser.add_argument("--xot-file", type=str, default=None, help="Optional XOT openings file.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for XOT openings (default: 42).")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, or cpu (default: auto).")
    parser.add_argument(
        "--out",
        "--json-out",
        dest="out",
        type=str,
        default=None,
        help="Optional path to save JSON tournament report.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print per-opening results.")
    return parser.parse_args(argv)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = _resolve_device(args.device)

    num_openings = max(1, args.games // 2) if args.games is not None else max(1, args.num_openings)
    if args.xot_file is not None:
        openings = load_xot_file(args.xot_file, max_openings=num_openings)
        if not openings:
            raise ValueError(f"No openings loaded from {args.xot_file}")
    else:
        openings = generate_balanced_xot_openings(
            num_openings=num_openings,
            ply=8,
            seed=args.seed,
            eval_depth=4,
            max_abs_eval=3.0,
        )

    neural_players: list[NeuralOthelloPlayer] = []
    player_meta: dict[str, dict[str, Any]] = {}
    edax_player: Optional[EdaxPlayer] = None
    pvs_player: Optional[CppPVSPlayer] = None

    try:
        hopf_player: Optional[NeuralOthelloPlayer] = None
        resnet_player: Optional[NeuralOthelloPlayer] = None
        player_a_generic: Optional[NeuralOthelloPlayer] = None
        player_b_generic: Optional[NeuralOthelloPlayer] = None

        if args.hopf_ckpt is not None:
            hopf_player, meta = _make_neural_player(args.hopf_ckpt, device, args)
            neural_players.append(hopf_player)
            player_meta[hopf_player.name] = meta

        if args.resnet_ckpt is not None:
            resnet_player, meta = _make_neural_player(args.resnet_ckpt, device, args)
            neural_players.append(resnet_player)
            player_meta[resnet_player.name] = meta

        if args.ckpt_a is not None:
            player_a_generic, meta = _make_neural_player(args.ckpt_a, device, args)
            neural_players.append(player_a_generic)
            player_meta[player_a_generic.name] = meta

        if args.ckpt_b is not None:
            player_b_generic, meta = _make_neural_player(args.ckpt_b, device, args)
            neural_players.append(player_b_generic)
            player_meta[player_b_generic.name] = meta

        if args.pvs_depth is not None:
            pvs_player = CppPVSPlayer(depth=args.pvs_depth, exact_empties=args.pvs_exact_empties)

        if args.edax_level is not None:
            edax_player = EdaxPlayer(
                level=args.edax_level,
                edax_bin=args.edax_bin,
                threads=args.edax_threads,
                use_book=args.edax_book,
            )

        # Build scheduled paired matchups
        matchups: list[tuple[OthelloPlayer, OthelloPlayer]] = []
        if hopf_player is not None and resnet_player is not None:
            matchups.append((hopf_player, resnet_player))
        if player_a_generic is not None and player_b_generic is not None:
            matchups.append((player_a_generic, player_b_generic))

        engine_opponents: list[OthelloPlayer] = []
        if pvs_player is not None:
            engine_opponents.append(pvs_player)
        if edax_player is not None:
            engine_opponents.append(edax_player)

        for np_player in neural_players:
            for opp in engine_opponents:
                matchups.append((np_player, opp))

        if not matchups and pvs_player is not None and edax_player is not None:
            matchups.append((pvs_player, edax_player))

        if not matchups:
            raise ValueError(
                "No valid matchup specified. Provide at least two players using "
                "--hopf-ckpt, --resnet-ckpt, --ckpt-a/--ckpt-b, --pvs-depth, or --edax-level."
            )

        print(
            f"[run_xot_match] device={device} | cpp_core={has_cpp_core()} | "
            f"openings={len(openings)} ({2 * len(openings)} paired games/match) | "
            f"depth={args.depth} | keldysh_mpc={args.keldysh_mpc} (stage={args.mpc_stage}, margin={args.mpc_margin})"
        )

        results: list[MatchResult] = []
        match_reports: list[dict[str, Any]] = []

        for pa, pb in matchups:
            if isinstance(pa, NeuralOthelloPlayer):
                pa.reset_stats()
            if isinstance(pb, NeuralOthelloPlayer):
                pb.reset_stats()

            res = play_paired_xot_match(
                player_a=pa,
                player_b=pb,
                openings=openings,
                seed=args.seed,
                verbose=args.verbose,
            )
            results.append(res)
            print("  " + res.summary_str())

            stats_a = pa.stats.to_dict() if isinstance(pa, NeuralOthelloPlayer) else None
            stats_b = pb.stats.to_dict() if isinstance(pb, NeuralOthelloPlayer) else None
            if stats_a is not None:
                print(
                    f"    {pa.name} stats: pos={stats_a['positions_searched']} "
                    f"leaves={stats_a['leaves_total']} "
                    f"mpc_pruned={stats_a['leaves_pruned_keldysh_mpc']} "
                    f"({stats_a['mpc_prune_rate'] * 100.0:.1f}%) "
                    f"exact_eg={stats_a['exact_endgame_calls']}"
                )
            if stats_b is not None:
                print(
                    f"    {pb.name} stats: pos={stats_b['positions_searched']} "
                    f"leaves={stats_b['leaves_total']} "
                    f"mpc_pruned={stats_b['leaves_pruned_keldysh_mpc']} "
                    f"({stats_b['mpc_prune_rate'] * 100.0:.1f}%) "
                    f"exact_eg={stats_b['exact_endgame_calls']}"
                )

            entry = res.to_dict(include_games=True)
            entry["player_a_search_stats"] = stats_a
            entry["player_b_search_stats"] = stats_b
            match_reports.append(entry)

        if args.out is not None:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "settings": {
                    "device": str(device),
                    "cpp_core": has_cpp_core(),
                    "num_openings": len(openings),
                    "games_per_match": 2 * len(openings),
                    "seed": args.seed,
                    "xot_file": args.xot_file,
                    "depth": args.depth,
                    "keldysh_mpc": args.keldysh_mpc,
                    "mpc_stage": args.mpc_stage,
                    "mpc_margin": args.mpc_margin,
                    "soliton_skip_threshold": args.soliton_skip_threshold,
                    "exact_endgame_empties": args.exact_endgame_empties,
                    "amp": not args.no_amp,
                },
                "players": player_meta,
                "matches": match_reports,
            }
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            print(f"[run_xot_match] Saved JSON tournament report to {out_path}")

    finally:
        if edax_player is not None:
            edax_player.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
