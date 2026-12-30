"""Local Experiment 4: Pure Search Elo Audit of Track-2 Ex18+WDL24 + Dynamic Clock on Frozen HopfV5-XL.

Holds the trained 4x H100 `HopfV5-XL` RL champion weights (`hopf_v5_xl_rl_champion_best.pt`) 100%
IDENTICAL for both players and runs a strict equal-wall-clock paired XOT match on local RTX 4050:
  - Player A (Track-2 Championship): `ChampionshipOthelloPlayer` with `Ex18+WDL24` 8T YBWC +
    dynamic midgame time allocator (`0.5x..2.2x` with time banking, `base_time_ms=120.0`).
  - Player B (Track-1 Baseline):     `FastCppPUCTPlayer` with `exact_root=18` (NO WDL24),
    flat `120.0 ms/move` hard clock.

Logs exact W-D-L, Elo + 95% analytical & paired bootstrap CIs, exact `ms_A / ms_B` clock ratio,
WDL24 hit count, and per-move latencies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from othello_hopf.models.hopf_v5_xl import build_hopf_v5_tier
from othello_hopf.search.championship_othello import (
    ChampionshipOthelloConfig,
    ChampionshipOthelloPlayer,
    run_championship_gauntlet,
)
from othello_hopf.search.fast_hybrid_search import FastCppPUCTPlayer, FastHybridConfig


def main() -> None:
    ap = argparse.ArgumentParser(description="Local Exp 4: Frozen HopfV5-XL Ex18+WDL24 + Dynamic Clock vs Flat Track-1.")
    ap.add_argument("--ckpt", type=str, default="runs/tier3_4xh100_6hr/checkpoints/hopf_v5_xl_rl_champion_best.pt")
    ap.add_argument("--num-games", type=int, default=40)
    ap.add_argument("--move-ms", type=float, default=120.0)
    ap.add_argument("--exact-root", type=int, default=18)
    ap.add_argument("--wdl-root", type=int, default=24)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=str, default="runs/local_track2_experiments/exp4_wdl24_wallclock")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Exp 4: Frozen HopfV5-XL Track-2 (Ex{args.exact_root}+WDL{args.wdl_root}+DynClock) vs Track-1 (Ex{args.exact_root}+Flat) | {args.num_games}g @ {args.move_ms}ms ===", flush=True)

    if hasattr(torch._C, "_jit_override_can_fuse_on_gpu"):
        torch._C._jit_override_can_fuse_on_gpu(False)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ckpt.get("ema_state", ckpt.get("state_dict", ckpt.get("model_state", ckpt)))

    model_a = build_hopf_v5_tier("xl").to(device).eval()
    model_a.load_state_dict(state, strict=True)
    model_b = build_hopf_v5_tier("xl").to(device).eval()
    model_b.load_state_dict(state, strict=True)

    player_a = ChampionshipOthelloPlayer(
        model_a,
        config=ChampionshipOthelloConfig(
            num_simulations=4096,  # cap high so dynamic wall-clock budget drives search!
            batch_leaves=32,
            exact_root_empties=args.exact_root,
            wdl_root_empties=args.wdl_root,
            exact_leaf_empties=12,
            exact_threads=8,
            wdl_time_cap_ms=max(200.0, args.move_ms * 2.0),
            base_time_ms=args.move_ms,
            use_cuda_graph=(device.type == "cuda"),
            use_triton_opt=True,
        ),
        device=device,
        name=f"Track2_Ex{args.exact_root}_WDL{args.wdl_root}_Dyn",
    )

    player_b = FastCppPUCTPlayer(
        model_b,
        config=FastHybridConfig(
            num_simulations=4096,
            batch_leaves=32,
            exact_root_empties=args.exact_root,
            exact_leaf_empties=12,
            exact_threads=8,
            time_budget_ms=args.move_ms,
            use_cuda_graph=(device.type == "cuda"),
            use_triton_opt=True,
        ),
        device=device,
        name=f"Track1_Ex{args.exact_root}_Flat",
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_championship_gauntlet(
        player_a,
        opponents=[player_b],
        num_openings=max(1, args.num_games // 2),
        seed=args.seed,
        out_json=out_dir / "exp4_results.json",
        verbose=True,
    )
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    res["track2_search_stats"] = player_a.stats.to_dict()
    (out_dir / "exp4_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n=== EXP 4 SUMMARY ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
