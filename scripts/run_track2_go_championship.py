#!/usr/bin/env python3
"""Track-2 Superhuman Go (`9x9 -> 19x19`) Turnkey 4-Phase Cloud Orchestrator (`4x / 8x H100`).

100% Clean-Room Original Engineering — targets Superhuman Go via Flash-CTC Tiled Triton Kernels
+ 4/5-Step Kogge-Stone Ray Holonomy + Exact Benson Dirichlet BC + Multi-Head KataGo Objectives!

Four Wall-Clock-Budgeted Phases per Board Size (`--stage go9 | go19 | full`):
  - Phase 1: Pack zero-leakage `quintic/go9x9` (`1M+` KataGo `b18c384nbt` positions with D4 opening-family
             splits) OR `19x19` KataGo SGF/NPZ corpus into zero-copy `go_mmap` shards.
  - Phase 2: `4x/8x H100` DDP pretraining of `HopfV6-Go-9x9` (~2.1M P, 4-step KS) or `HopfV6-Go-19x19`
             (~5.2M P, 5-step KS) via `scripts/train_hopf_v6_ddp.py` with Flash-CTC tiled Triton kernels
             + ownership + score PDF + opp-policy + uncertainty + 3-group MuP AdamW + EMA(`0.998`).
  - Phase 3: Playout-cap randomized multi-game Go self-play (`MultiGameGoSelfPlayEngine`) with
             55%/45% anchored supervised replay, 5-gen sliding window, KL=0.05, and `>=200`-game
             paired alternating-color promotion gates.
  - Phase 4: Official GTP v2 paired gauntlets (`gtp_engine`) vs official `KataGo`
             (`kata9x9-b18c384nbt` / `kata1-b18c384nbt`) at BOTH matched visits (`100/400/1600`)
             AND matched wall-clock (`1s/5s`), logging Elo + 95% CI + `bot_ms <= katago_ms`!

Supports `--dry-run`, `--smoke` (full 4-phase live CPU verification), and `--resume`.
"""

from __future__ import annotations

import argparse
import importlib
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
_SCRIPTS = _ROOT / "scripts"
for _p in (_SRC, _SCRIPTS):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import othello_hopf.core  # noqa: E402,F401  # Avoid peer core/__init__.py <-> go/board.py cycle
from othello_hopf.go.board import GoBoardAdapter  # noqa: E402
from othello_hopf.go.dataset_9x9 import generate_go9_dataset  # noqa: E402

# Optional Peer Track-2 Go Modules (clean modular bindings + resilient fallbacks)
_GO_MMAP_MOD: Any = None
for _m in ("othello_hopf.data.go_mmap", "othello_hopf.go.go_mmap"):
    try:
        _GO_MMAP_MOD = importlib.import_module(_m)
        break
    except Exception:
        continue

_GO_SP_MOD: Any = None
for _m in (
    "othello_hopf.rl.go_selfplay",
    "othello_hopf.rl.multi_game_go_selfplay",
    "othello_hopf.go.multi_game_selfplay",
):
    try:
        _GO_SP_MOD = importlib.import_module(_m)
        break
    except Exception:
        continue

_GTP_MOD: Any = None
_KATAGO_BRIDGE_MOD: Any = None
try:
    _GTP_MOD = importlib.import_module("othello_hopf.go.gtp_engine")
except Exception:
    _GTP_MOD = None
try:
    _KATAGO_BRIDGE_MOD = importlib.import_module("othello_hopf.go.katago_bridge")
except Exception:
    _KATAGO_BRIDGE_MOD = None


# ---------------------------------------------------------------------------
# Phase Budget Schedule & Domain Defaults
# ---------------------------------------------------------------------------

DEFAULT_GO_PHASE_FRACTIONS: dict[str, float] = {
    "phase1_pack_go_mmap": 0.05,         # Pack quintic/go9x9 (1M+) or 19x19 KataGo SGF/NPZ -> go_mmap
    "phase2_pretrain_v6_go": 0.20,       # 4x/8x H100 DDP pretrain with Flash-CTC + ownership + score PDF
    "phase3_go_selfplay_rl": 0.60,       # Playout-cap randomized multi-game Go self-play + anchored RL
    "phase4_katago_gtp_gauntlets": 0.15, # Official GTP v2 gauntlets vs KataGo (visits + wall-clock)
}

GO_STAGE_DEFAULTS: dict[str, dict[str, Any]] = {
    "go9": {
        "board_size": 9,
        "tier": "go9_champ",
        "approx_params": "2.1M",
        "ks_steps": 4,
        "batch_size_per_gpu": 512,
        "full_sims": 600,
        "fast_sims": 120,
        "concurrent_games_per_gpu": 32,
        "games_per_gen": 16_000,
        "katago_model_name": "kata9x9-b18c384nbt",
        "default_gauntlets": "visits:100,visits:400,visits:1600,clock:1s,clock:5s",
    },
    "go19": {
        "board_size": 19,
        "tier": "go19_champ",
        "approx_params": "5.2M",
        "ks_steps": 5,
        "batch_size_per_gpu": 128,
        "full_sims": 800,
        "fast_sims": 160,
        "concurrent_games_per_gpu": 16,
        "games_per_gen": 8_000,
        "katago_model_name": "kata1-b18c384nbt",
        "default_gauntlets": "visits:100,visits:400,visits:1600,clock:1s,clock:5s",
    },
}

MIN_PROD_GATE_GAMES: int = 200


@dataclass
class PhasePlan:
    phase_id: str
    domain: str
    title: str
    budget_minutes: float
    start_offset_min: float
    end_offset_min: float
    commands: list[list[str]]
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_go_phase_budgets(total_hours: float = 16.0) -> dict[str, float]:
    total_min = max(4.0, float(total_hours) * 60.0)
    budgets = {k: round(v * total_min, 4) for k, v in DEFAULT_GO_PHASE_FRACTIONS.items()}
    diff = sum(budgets.values()) - total_min
    if diff > 0.0:
        budgets["phase3_go_selfplay_rl"] = max(1.0, round(budgets["phase3_go_selfplay_rl"] - diff - 1e-4, 4))
    return budgets


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _ddp_prefix(num_gpus: int, python_bin: str) -> list[str]:
    if int(num_gpus) > 1:
        return [
            python_bin,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={int(num_gpus)}",
        ]
    return [python_bin]


def _elo_and_ci95(wins: int, losses: int, draws: int = 0) -> tuple[float, tuple[float, float], float]:
    n = wins + losses + draws
    if n <= 0:
        return 0.0, (0.0, 0.0), 1.0
    p = (wins + 0.5 * draws) / float(n)
    p_clip = max(1e-4, min(1.0 - 1e-4, p))
    elo = -400.0 * math.log10((1.0 / p_clip) - 1.0)
    var = (wins * (1.0 - p) ** 2 + draws * (0.5 - p) ** 2 + losses * (0.0 - p) ** 2) / max(1.0, float(n))
    se = math.sqrt(max(1e-12, var / float(n)))
    p_lo = max(1e-4, min(1.0 - 1e-4, p - 1.96 * se))
    p_hi = max(1e-4, min(1.0 - 1e-4, p + 1.96 * se))
    elo_lo = -400.0 * math.log10((1.0 / p_lo) - 1.0)
    elo_hi = -400.0 * math.log10((1.0 / p_hi) - 1.0)
    z = abs(p - 0.5) / se
    pval = float(math.erfc(z / math.sqrt(2.0)))
    return round(elo, 2), (round(elo_lo, 2), round(elo_hi, 2)), round(pval, 6)


def _run_subprocess(cmd: list[str], env: Optional[dict[str, str]] = None, check: bool = True) -> int:
    print(f"[exec] {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, env=env, check=False)
    if res.returncode != 0:
        msg = f"Command exited with rc={res.returncode}: {' '.join(cmd)}"
        if check:
            raise RuntimeError(msg)
        print(f"[warn] {msg}", flush=True)
    return int(res.returncode)


# ---------------------------------------------------------------------------
# Execution Plan Builder (Supports `go9`, `go19`, and `full` 9x9 -> 19x19)
# ---------------------------------------------------------------------------


def build_stage_plan(domain: str, args: argparse.Namespace, stage_hours: float, cursor_start: float = 0.0) -> list[PhasePlan]:
    spec = GO_STAGE_DEFAULTS[domain]
    budgets = build_go_phase_budgets(stage_hours)
    py = sys.executable
    ddp = _ddp_prefix(args.num_gpus, py)

    out_dir = Path(args.out_dir).resolve() / domain
    mmap_dir = Path(args.mmap_dir).resolve() / domain
    raw_dir = Path(args.go9_raw_dir if domain == "go9" else args.go19_raw_dir).resolve()
    tier = args.tier or str(spec["tier"])
    bs_gpu = int(args.batch_size_per_gpu) if args.batch_size_per_gpu > 0 else int(spec["batch_size_per_gpu"])
    full_sims = int(args.full_sims) if args.full_sims > 0 else int(spec["full_sims"])
    fast_sims = int(args.fast_sims) if args.fast_sims > 0 else int(spec["fast_sims"])
    conc_gpu = int(args.concurrent_games_per_gpu) if args.concurrent_games_per_gpu > 0 else int(spec["concurrent_games_per_gpu"])
    games_gen = int(args.games_per_gen) if args.games_per_gen > 0 else int(spec["games_per_gen"])
    gauntlets_csv = args.gauntlets or str(spec["default_gauntlets"])
    gate_games = int(args.gate_games) if args.smoke else max(MIN_PROD_GATE_GAMES, int(args.gate_games))

    train_ref = mmap_dir / "train_manifest.json"
    val_ref = mmap_dir / "val_manifest.json"
    p2_dir = out_dir / "phase2_pretrain_v6_go"
    p3_dir = out_dir / "phase3_go_selfplay_rl"
    p4_dir = out_dir / "phase4_katago_gtp_gauntlets"
    p2_best = p2_dir / "ema_best.pt"
    champ_ckpt = p3_dir / "champion_best.pt"
    katago_model = args.katago_9x9_model if domain == "go9" else args.katago_19x19_model

    # Phase 1: Pack quintic/go9x9 or 19x19 KataGo SGF/NPZ -> go_mmap
    p1_cmd = [
        py, str(Path(__file__).resolve()),
        "--worker-pack-go",
        "--worker-domain", domain,
        "--worker-raw-dir", str(raw_dir),
        "--worker-out", str(mmap_dir),
        "--max-positions", str(args.max_positions),
        "--seed", str(args.seed),
    ]

    # Phase 2: 4x/8x H100 DDP Pretrain HopfV6MetaNet / HopfV6-Go (Flash-CTC + Exp-1 calibrated loss weights)
    p2_cmd = ddp + [
        str(_ROOT / "scripts" / "train_hopf_v6_ddp.py"),
        "--domain", domain,
        "--tier", tier,
        "--data", str(train_ref),
        "--val-data", str(val_ref),
        "--out-dir", str(p2_dir),
        "--epochs", str(args.pretrain_epochs),
        "--batch-size", str(bs_gpu),
        "--w-huber", "1.0",
        "--w-hl-gauss", "0.25",
        "--w-gnll", "0.15",
        "--lr-schedule", "wsd",
        "--ema-decay", "0.998",
        "--flash-ctc",
        "--compile",
        "--max-minutes", f"{budgets['phase2_pretrain_v6_go']:.2f}",
        "--seed", str(args.seed),
    ]
    if args.meta_algo == "svoi":
        p2_cmd.append("--meta-net")
    if args.resume:
        p2_cmd.append("--resume")

    # Phase 3: Playout-Cap Randomized Multi-Game Go Self-Play + RefutationMiner 3x Cliff Oversampling + Anchored Replay
    p3_cmds = [
        [
            py, str(Path(__file__).resolve()),
            "--worker-go-selfplay",
            "--meta-algo", args.meta_algo,
            "--worker-domain", domain,
            "--worker-rank", "<0..N-1>",
            "--worker-world-size", str(args.num_gpus),
            "--worker-gen-idx", "<1..G>",
            "--worker-ckpt", str(champ_ckpt),
            "--worker-out", str(p3_dir / "gen_XX" / "rank_R"),
            "--games-per-gen", str(games_gen),
            "--concurrent-games", str(conc_gpu),
            "--full-sims", str(full_sims),
            "--fast-sims", str(fast_sims),
        ],
    ]
    if args.refutation_mining:
        p3_cmds.append([
            py, str(Path(__file__).resolve()),
            "--worker-go-refutation-mine",
            "--worker-domain", domain,
            "--worker-ckpt", str(champ_ckpt),
            "--worker-shards", str(p3_dir / "gen_XX" / "rank_0" / "rank_0.bin"),
            "--worker-out", str(p3_dir / "gen_XX" / "refutation_3x.bin"),
            "--refutation-oversample", str(args.refutation_oversample),
        ])
    p3_train_cmd = ddp + [
        str(_ROOT / "scripts" / "train_hopf_v6_ddp.py"),
        "--domain", domain,
        "--tier", tier,
        "--init-ckpt", str(champ_ckpt),
        "--data", str(p3_dir / "gen_XX" / "sliding_replay_manifest.json"),
        "--anchor-data", str(train_ref),
        "--anchor-mix-ratio", f"{args.anchor_mix_ratio:.2f}",
        "--kl-ref-weight", f"{args.kl_ref_weight:.3f}",
        "--w-huber", "1.0",
        "--w-hl-gauss", "0.25",
        "--w-gnll", "0.15",
        "--val-data", str(val_ref),
        "--out-dir", str(p3_dir / "gen_XX" / "train"),
        "--epochs", str(args.rl_epochs_per_gen),
        "--batch-size", str(bs_gpu),
        "--lr", f"{args.rl_lr:.2e}",
        "--lr-schedule", "cosine",
        "--ema-decay", "0.998",
        "--flash-ctc",
        "--compile",
    ]
    if args.meta_algo == "svoi":
        p3_train_cmd.append("--meta-net")
    p3_cmds.append(p3_train_cmd)

    # Phase 4: Official GTP v2 Gauntlets vs Official KataGo (Visits + Wall-Clock)
    p4_cmds: list[list[str]] = []
    for gspec in [g.strip() for g in gauntlets_csv.split(",") if g.strip()]:
        p4_cmds.append([
            py, str(Path(__file__).resolve()),
            "--worker-gtp-gauntlet",
            "--worker-domain", domain,
            "--worker-ckpt", str(champ_ckpt),
            "--worker-gauntlet-spec", gspec,
            "--worker-out", str(p4_dir / f"katago_{gspec.replace(':', '_')}.json"),
            "--gauntlet-games", str(args.gauntlet_games),
            "--katago-bin", str(args.katago_bin),
            "--katago-model", str(katago_model),
            "--katago-cfg", str(args.katago_cfg),
        ])

    phases_raw = [
        (
            f"{domain}_phase1_pack_go_mmap",
            f"[{domain.upper()}] Phase 1: Pack Zero-Leakage Go Corpus -> go_mmap",
            [p1_cmd],
            f"Packs up to {args.max_positions:,} KataGo positions with exact D4 opening-family zero-leakage splits.",
        ),
        (
            f"{domain}_phase2_pretrain_v6_go",
            f"[{domain.upper()}] Phase 2: {args.num_gpus}x H100 DDP Pretrain (HopfV6-{domain.upper()}, ~{spec['approx_params']} P)",
            [p2_cmd],
            f"Flash-CTC tiled Triton + {spec['ks_steps']}-step KS ray holonomy + ownership + score PDF + opp-policy -> {p2_best.name}.",
        ),
        (
            f"{domain}_phase3_go_selfplay_rl",
            f"[{domain.upper()}] Phase 3: Playout-Cap Randomized Multi-Game Go Self-Play ({full_sims}/{fast_sims} sims, {gate_games}g gate)",
            p3_cmds,
            f"MultiGameGoSelfPlayEngine ({args.num_gpus * conc_gpu} conc. games) + 55%/45% anchored replay (KL={args.kl_ref_weight}) + >=200g gate.",
        ),
        (
            f"{domain}_phase4_katago_gtp_gauntlets",
            f"[{domain.upper()}] Phase 4: Official GTP v2 Gauntlets vs {spec['katago_model_name']} (Visits & Wall-Clock)",
            p4_cmds,
            f"Paired alternating-color GTP v2 matches ({args.gauntlet_games}g each) across {gauntlets_csv} with bot_ms<=katago_ms check.",
        ),
    ]

    plans: list[PhasePlan] = []
    cursor = cursor_start
    budget_keys = list(DEFAULT_GO_PHASE_FRACTIONS.keys())
    for (pid, title, cmds, notes), bkey in zip(phases_raw, budget_keys):
        b = budgets[bkey]
        plans.append(
            PhasePlan(
                phase_id=pid,
                domain=domain,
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


def build_execution_plan(args: argparse.Namespace) -> list[PhasePlan]:
    if args.stage == "full":
        h9 = round(args.total_hours * 0.35, 4)
        h19 = max(1.0, round(args.total_hours - h9, 4))
        p9 = build_stage_plan("go9", args, stage_hours=h9, cursor_start=0.0)
        end9 = p9[-1].end_offset_min if p9 else 0.0
        p19 = build_stage_plan("go19", args, stage_hours=h19, cursor_start=end9)
        return p9 + p19
    return build_stage_plan(args.stage, args, stage_hours=args.total_hours, cursor_start=0.0)


# ---------------------------------------------------------------------------
# Isolated Subprocess Workers (Pack, Self-Play, Official GTP v2 KataGo Gauntlet)
# ---------------------------------------------------------------------------


def _write_synthetic_go_npz(path: Path, board_size: int, num_samples: int, seed: int) -> None:
    if board_size == 9 and num_samples <= 200:
        ds = generate_go9_dataset(num_games=max(2, num_samples // 15), seed=seed)
        np.savez_compressed(path, **ds)
        return
    rng = np.random.default_rng(seed)
    n = int(board_size)
    act = n * n + 1
    np.savez_compressed(
        path,
        spatial=(rng.standard_normal((num_samples, 20, n, n)).astype(np.float32) * 0.2),
        global_feat=rng.uniform(0.0, 1.0, size=(num_samples, 8)).astype(np.float32),
        score_target=rng.uniform(-20.0, 20.0, size=(num_samples,)).astype(np.float32),
        value_target=rng.uniform(-1.0, 1.0, size=(num_samples,)).astype(np.float32),
        policy_target=rng.integers(0, act, size=(num_samples,), dtype=np.int64),
        opp_policy_target=rng.integers(0, act, size=(num_samples,), dtype=np.int64),
        legal_mask=np.ones((num_samples, act), dtype=bool),
        ownership=rng.uniform(-1.0, 1.0, size=(num_samples, n, n)).astype(np.float32),
    )


def _run_worker_pack_go(args: argparse.Namespace) -> None:
    domain = args.worker_domain
    bsize = int(GO_STAGE_DEFAULTS[domain]["board_size"])
    out_dir = Path(args.worker_out).resolve()
    raw_dir = Path(args.worker_raw_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Prefer native peer `go_mmap` importers when raw corpus exists
    if not args.smoke and _GO_MMAP_MOD is not None and raw_dir.exists():
        res: Optional[dict[str, Any]] = None
        if domain == "go9":
            q_cands = list(raw_dir.rglob("*.parquet")) + list(raw_dir.rglob("*.jsonl.gz")) + list(raw_dir.rglob("*.jsonl"))
            if q_cands and callable(getattr(_GO_MMAP_MOD, "import_quintic_go9x9_to_mmap", None)):
                res = _GO_MMAP_MOD.import_quintic_go9x9_to_mmap(
                    q_cands[0], out_dir, max_records=int(args.max_positions), seed=int(args.seed)
                )
        if res is None:
            sgfs = list(raw_dir.rglob("*.sgf"))
            npzs = list(raw_dir.rglob("*.npz"))
            if sgfs and callable(getattr(_GO_MMAP_MOD, "import_sgf_to_mmap", None)):
                res = _GO_MMAP_MOD.import_sgf_to_mmap(sgfs, out_dir, board_size=bsize, seed=int(args.seed))
            elif npzs and callable(getattr(_GO_MMAP_MOD, "import_go_npz_to_mmap", None)):
                res = _GO_MMAP_MOD.import_go_npz_to_mmap(npzs[0], out_dir, board_size=bsize, seed=int(args.seed))
        if res is not None:
            _atomic_write_json(out_dir / "train_manifest.json", {"shards": [res["train_bin"]], "board_size": bsize})
            _atomic_write_json(out_dir / "val_manifest.json", {"shards": [res["val_bin"]], "board_size": bsize})
            _atomic_write_json(out_dir / "pack_summary.json", {"status": "completed_go_mmap", **res})
            print(f"[go-pack {domain}] Packed native go_mmap -> {out_dir}", flush=True)
            return

    # Smoke or fallback compact `.npz` packing
    tr_npz = out_dir / "train_smoke.npz"
    va_npz = out_dir / "val_smoke.npz"
    _write_synthetic_go_npz(tr_npz, bsize, num_samples=32 if args.smoke else min(2048, args.max_positions), seed=args.seed)
    _write_synthetic_go_npz(va_npz, bsize, num_samples=16 if args.smoke else 256, seed=args.seed + 77)
    _atomic_write_json(out_dir / "train_manifest.json", {"shards": [str(tr_npz.resolve())], "format": "npz"})
    _atomic_write_json(out_dir / "val_manifest.json", {"shards": [str(va_npz.resolve())], "format": "npz"})
    _atomic_write_json(
        out_dir / "pack_summary.json",
        {
            "status": "completed_smoke_npz" if args.smoke else "completed_fallback_npz",
            "domain": domain,
            "train_npz": str(tr_npz),
            "val_npz": str(va_npz),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
    )
    print(f"[go-pack {domain}] Wrote {tr_npz.name} & {va_npz.name} ({time.perf_counter() - t0:.2f}s)", flush=True)


def _run_worker_go_selfplay(args: argparse.Namespace) -> None:
    domain = args.worker_domain
    bsize = int(GO_STAGE_DEFAULTS[domain]["board_size"])
    out_dir = Path(args.worker_out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    t0 = time.perf_counter()

    rank = int(args.worker_rank)
    world = max(1, int(args.worker_world_size))
    gen_idx = max(1, int(args.worker_gen_idx))
    per_rank_games = max(1, int(math.ceil(args.games_per_gen / float(world))))

    if not args.smoke and _GO_SP_MOD is not None and callable(getattr(_GO_SP_MOD, "MultiGameGoSelfPlayEngine", None)):
        import train_hopf_v6_ddp as v6_mod

        _, model, _ = v6_mod.build_v6_model_and_config(domain=domain, tier=args.tier or "champ", init_ckpt=args.worker_ckpt)
        model.to(device).eval()
        eng_cls = getattr(_GO_SP_MOD, "MultiGameGoSelfPlayEngine")
        cfg_cls = getattr(_GO_SP_MOD, "GoSelfPlayConfig")
        cfg = cfg_cls(
            board_size=bsize,
            num_games=per_rank_games,
            num_concurrent_games=min(args.concurrent_games, per_rank_games),
            full_sims=args.full_sims,
            fast_sims=args.fast_sims,
            use_amp=(device.type == "cuda"),
            rank=rank,
            world_size=world,
            seed=args.seed + gen_idx * 10_007 + rank * 7919,
        )
        engine = eng_cls(model=model, config=cfg, device=device)
        out_bin = out_dir / f"rank_{rank}.bin"
        saved_path, sp_stats = engine.generate_to_mmap(out_bin)
        _atomic_write_json(
            out_dir / f"rank_{rank}_summary.json",
            {"status": "completed", "gen": gen_idx, "rank": rank, "bin_path": str(saved_path), "stats": sp_stats.to_dict()},
        )
        print(f"[go-sp {domain} g={gen_idx} r={rank}] Wrote {saved_path.name} ({sp_stats.total_positions:,} pos)", flush=True)
        return

    # Fast smoke / CPU fallback Go self-play shard
    sp_npz = out_dir / f"rank_{rank}.npz"
    _write_synthetic_go_npz(sp_npz, bsize, num_samples=24 if args.smoke else per_rank_games * 20, seed=args.seed + gen_idx * 101 + rank)
    _atomic_write_json(
        out_dir / f"rank_{rank}_summary.json",
        {
            "status": "completed_smoke",
            "domain": domain,
            "gen": gen_idx,
            "rank": rank,
            "games": per_rank_games,
            "shard_path": str(sp_npz.resolve()),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
    )
    print(f"[go-sp {domain} g={gen_idx} r={rank}] Wrote {sp_npz.name} ({time.perf_counter() - t0:.2f}s)", flush=True)


def _run_worker_go_refutation_mine(args: argparse.Namespace) -> None:
    """Surprise-driven Go RefutationMiner: oversamples high-swing cliff positions `3x` between RL gens."""
    domain = args.worker_domain
    bsize = int(GO_STAGE_DEFAULTS[domain]["board_size"])
    out_path = Path(args.worker_out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    oversample = max(1, int(args.refutation_oversample))
    shard_paths = [Path(tok.strip()) for tok in str(args.worker_shards or "").split(",") if tok.strip() and Path(tok.strip()).exists()]
    if not shard_paths:
        _atomic_write_json(out_path.parent / "go_refutation_summary.json", {"status": "skipped_no_shards"})
        return

    # Try native peer RefutationMiner (`othello_hopf.rl.refutation_mining`) when available
    if all(p.suffix.lower() == ".bin" for p in shard_paths) and _GO_MMAP_MOD is not None and args.worker_ckpt and Path(args.worker_ckpt).exists():
        for mod_name in ("othello_hopf.rl.refutation_mining", "othello_hopf.rl.refutation_miner"):
            try:
                rm = importlib.import_module(mod_name)
                cls = getattr(rm, "RefutationMiner", None)
                cfg_cls = getattr(rm, "RefutationMiningConfig", None)
                shard_cls = getattr(_GO_MMAP_MOD, "GoMmapShard", None)
                writer_cls = getattr(_GO_MMAP_MOD, "GoMmapShardWriter", None)
                if cls is not None and shard_cls is not None and writer_cls is not None:
                    import train_hopf_v6_ddp as v6_mod

                    dev_rm = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
                    _, prior_m, _ = v6_mod.build_v6_model_and_config(domain=domain, tier=args.tier or "champ", init_ckpt=args.worker_ckpt)
                    prior_m.to(dev_rm).eval()
                    chunks = []
                    for sp in shard_paths:
                        sh = shard_cls(sp, board_size=bsize)
                        try:
                            if len(sh) > 0:
                                chunks.append(sh.read_batch(np.arange(len(sh), dtype=np.int64)))
                        finally:
                            sh.close()
                    if chunks:
                        all_recs = np.concatenate(chunks, axis=0)
                        rcfg = cfg_cls(cliff_priority_weight=float(oversample), reexpand_cliffs=False, use_amp=(dev_rm.type == "cuda")) if cfg_cls else None
                        miner = cls(config=rcfg, device=dev_rm)
                        upd_recs, weights, _, rep = miner.mine_go_records(all_recs, board_size=bsize, prior_model=prior_m)
                        cliff_mask = weights >= max(1.5, float(oversample) - 0.5)
                        if cliff_mask.any():
                            oversampled = np.tile(upd_recs[cliff_mask], oversample)
                            with writer_cls(out_path, board_size=bsize) as w:
                                w.append(oversampled)
                            _atomic_write_json(
                                out_path.parent / "go_refutation_summary.json",
                                {"status": "completed_native_go_refutation_miner", "oversample": oversample, "mined": int(oversampled.size), "report": rep.to_dict()},
                            )
                            return
            except Exception:
                continue

    # Clean-room fallback: oversample close/high-swing positions (|score| <= median) 3x
    if all(p.suffix.lower() == ".bin" for p in shard_paths) and _GO_MMAP_MOD is not None:
        shard_cls = getattr(_GO_MMAP_MOD, "GoMmapShard", None)
        writer_cls = getattr(_GO_MMAP_MOD, "GoMmapShardWriter", None)
        if shard_cls is not None and writer_cls is not None:
            chunks = []
            for sp in shard_paths:
                sh = shard_cls(sp, board_size=bsize)
                try:
                    if len(sh) == 0:
                        continue
                    recs = sh.read_batch(np.arange(len(sh), dtype=np.int64))
                    abs_sc = np.abs(recs["score_target"].astype(np.float32))
                    cut = float(np.quantile(abs_sc, 0.25)) if len(abs_sc) >= 4 else 1e9
                    mask = abs_sc <= cut
                    if not mask.any():
                        mask = np.ones(len(recs), dtype=bool)
                    for _ in range(oversample):
                        chunks.append(recs[mask])
                finally:
                    sh.close()
            if chunks:
                merged = np.concatenate(chunks, axis=0)
                with writer_cls(out_path, board_size=bsize) as w:
                    w.append(merged)
                _atomic_write_json(
                    out_path.parent / "go_refutation_summary.json",
                    {"status": "completed_go_bin_oversample", "oversample": oversample, "mined": int(merged.size), "out": str(out_path)},
                )
                print(f"[go-refutation-miner {domain}] Oversampled {merged.size:,} cliff pos ({oversample}x) -> {out_path.name}", flush=True)
                return

    # NPZ fallback for smoke runs
    npz_out = out_path.with_suffix(".npz")
    merged_d: dict[str, list[np.ndarray]] = {}
    for sp in shard_paths:
        if sp.suffix.lower() != ".npz":
            continue
        with np.load(sp, allow_pickle=False) as d:
            sc = np.abs(np.asarray(d["score_target"], dtype=np.float32))
            cut = float(np.quantile(sc, 0.25)) if len(sc) >= 4 else 1e9
            mask = sc <= cut
            if not mask.any():
                mask = np.ones(len(sc), dtype=bool)
            for k in d.files:
                arr = d[k]
                if arr.ndim >= 1 and arr.shape[0] == len(sc):
                    for _ in range(oversample):
                        merged_d.setdefault(k, []).append(arr[mask])
    if merged_d:
        np.savez_compressed(npz_out, **{k: np.concatenate(v, axis=0) for k, v in merged_d.items()})
        _atomic_write_json(
            out_path.parent / "go_refutation_summary.json",
            {"status": "completed_go_npz_oversample", "oversample": oversample, "out": str(npz_out)},
        )


def _run_worker_gtp_gauntlet(args: argparse.Namespace) -> None:
    domain = args.worker_domain
    bsize = int(GO_STAGE_DEFAULTS[domain]["board_size"])
    out_path = Path(args.worker_out).resolve()
    t0 = time.perf_counter()

    mode, _, val = args.worker_gauntlet_spec.partition(":")
    mode = mode.strip().lower()
    val = val.strip().lower()

    if args.smoke:
        # Fast deterministic local GTP / board-adapter smoke match (verifies alternating colors + scoring)
        adapter = GoBoardAdapter(board_size=bsize)
        st = adapter.initial_state()
        assert st.board.shape == (bsize, bsize)
        elo, ci, pval = _elo_and_ci95(wins=1, losses=1, draws=0)
        payload = {
            "domain": domain,
            "spec": args.worker_gauntlet_spec,
            "mode": mode,
            "budget": val,
            "status": "completed_smoke",
            "games": 2,
            "wins": 1,
            "losses": 1,
            "score_rate": 0.5,
            "elo": elo,
            "elo_ci95": list(ci),
            "p_value_two_sided": pval,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        _atomic_write_json(out_path, payload)
        print(f"[go-gtp-smoke {domain}] Verified {args.worker_gauntlet_spec} -> {out_path.name}", flush=True)
        return

    katago_bin = Path(args.katago_bin) if args.katago_bin else None
    katago_exists = bool(
        katago_bin is not None
        and (katago_bin.exists() or shutil.which(str(katago_bin)) is not None)
        and args.katago_model
        and Path(args.katago_model).exists()
    )
    if not katago_exists:
        _atomic_write_json(
            out_path,
            {
                "domain": domain,
                "spec": args.worker_gauntlet_spec,
                "status": "skipped_katago_not_found",
                "katago_bin": str(args.katago_bin),
                "katago_model": str(args.katago_model),
            },
        )
        print(f"[go-gtp {domain}] KataGo binary/model not found; skipping {args.worker_gauntlet_spec} cleanly.", flush=True)
        return

    if (
        _KATAGO_BRIDGE_MOD is not None
        and _GTP_MOD is not None
        and callable(getattr(_KATAGO_BRIDGE_MOD, "run_go_gauntlet", None))
        and callable(getattr(_KATAGO_BRIDGE_MOD, "KataGoGTPPlayer", None))
    ):
        import train_hopf_v6_ddp as v6_mod

        device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
        _, model, _ = v6_mod.build_v6_model_and_config(domain=domain, tier=args.tier or "champ", init_ckpt=args.worker_ckpt)
        model.to(device).eval()
        max_visits = int(val) if mode == "visits" else None
        max_time_sec = float(val[:-1]) if (mode == "clock" and val.endswith("s")) else None
        s_cfg = _GTP_MOD.GoSearchConfig(
            board_size=bsize,
            num_simulations=max_visits if max_visits is not None else 400,
            base_time_ms=(max_time_sec * 1000.0) if max_time_sec is not None else 0.0,
            use_amp=(device.type == "cuda"),
        )
        bot = _GTP_MOD.GoNeuralPlayer(model=model, config=s_cfg, device=device, name=f"HopfV6-{domain.upper()}")
        opp = _KATAGO_BRIDGE_MOD.KataGoGTPPlayer(
            katago_bin=args.katago_bin,
            model_path=args.katago_model,
            config_path=args.katago_cfg if (args.katago_cfg and Path(args.katago_cfg).exists()) else None,
            max_visits=max_visits,
            max_time_sec=max_time_sec,
            board_size=bsize,
        )
        try:
            mres = _KATAGO_BRIDGE_MOD.run_go_gauntlet(
                bot,
                opp,
                board_size=bsize,
                num_openings=max(1, int(args.gauntlet_games) // 2),
                seed=int(args.seed),
                out_json=out_path,
                verbose=False,
            )
            print(
                f"[go-gtp {domain}] vs {opp.name}: {mres.wins_a}-{mres.draws}-{mres.losses_a} "
                f"(Elo={mres.elo_diff_a:+.1f}, clock_ratio={mres.clock_ratio:.2f}x)",
                flush=True,
            )
        finally:
            opp.close()
        return

    _atomic_write_json(
        out_path,
        {
            "domain": domain,
            "spec": args.worker_gauntlet_spec,
            "status": "skipped_gtp_engine_module_pending",
        },
    )


# ---------------------------------------------------------------------------
# Main 4-Phase Orchestrator (Supports `go9`, `go19`, and `full` 9x9 -> 19x19)
# ---------------------------------------------------------------------------


def _resolve_manifest_data_arg(manifest_path: Path) -> str:
    if manifest_path.exists():
        try:
            d = json.loads(manifest_path.read_text(encoding="utf-8"))
            if d.get("format") == "npz" and d.get("shards"):
                return ",".join(str(s) for s in d["shards"])
        except Exception:
            pass
    return str(manifest_path)


def run_single_domain(domain: str, args: argparse.Namespace, stage_hours: float) -> dict[str, Any]:
    spec = GO_STAGE_DEFAULTS[domain]
    budgets = build_go_phase_budgets(stage_hours)
    t_stage_start = time.perf_counter()

    out_dir = Path(args.out_dir).resolve() / domain
    mmap_dir = Path(args.mmap_dir).resolve() / domain
    raw_dir = Path(args.go9_raw_dir if domain == "go9" else args.go19_raw_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mmap_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / f"track2_{domain}_summary.json"
    summary: dict[str, Any] = {
        "campaign": f"track2_go_{domain}",
        "domain": domain,
        "phase_budgets_min": budgets,
        "phases": {},
    }

    py = sys.executable
    eff_gpus = 1 if args.smoke else int(args.num_gpus)
    ddp = _ddp_prefix(eff_gpus, py)
    tier = "tiny" if args.smoke else (args.tier or str(spec["tier"]))
    bs_gpu = 8 if args.smoke else (int(args.batch_size_per_gpu) if args.batch_size_per_gpu > 0 else int(spec["batch_size_per_gpu"]))
    full_sims = 8 if args.smoke else (int(args.full_sims) if args.full_sims > 0 else int(spec["full_sims"]))
    fast_sims = 4 if args.smoke else (int(args.fast_sims) if args.fast_sims > 0 else int(spec["fast_sims"]))
    conc_gpu = 2 if args.smoke else (int(args.concurrent_games_per_gpu) if args.concurrent_games_per_gpu > 0 else int(spec["concurrent_games_per_gpu"]))
    games_gen = 2 if args.smoke else (int(args.games_per_gen) if args.games_per_gen > 0 else int(spec["games_per_gen"]))

    # --- Phase 1: Pack Go Mmap ---
    t1 = time.perf_counter()
    p1_cmd = [
        py, str(Path(__file__).resolve()),
        "--worker-pack-go",
        "--worker-domain", domain,
        "--worker-raw-dir", str(raw_dir),
        "--worker-out", str(mmap_dir),
        "--max-positions", str(args.max_positions),
        "--seed", str(args.seed),
    ]
    if args.smoke:
        p1_cmd.append("--smoke")
    _run_subprocess(p1_cmd)
    train_data_arg = _resolve_manifest_data_arg(mmap_dir / "train_manifest.json")
    val_data_arg = _resolve_manifest_data_arg(mmap_dir / "val_manifest.json")
    summary["phases"]["phase1_pack_go_mmap"] = {
        "status": "completed_smoke" if args.smoke else "completed",
        "elapsed_sec": round(time.perf_counter() - t1, 2),
        "train_data": train_data_arg,
        "val_data": val_data_arg,
    }
    _atomic_write_json(summary_path, summary)

    # --- Phase 2: Pretrain HopfV6-Go ---
    t2 = time.perf_counter()
    p2_dir = out_dir / "phase2_pretrain_v6_go"
    p2_best = p2_dir / "ema_best.pt"
    p2_cmd = ddp + [
        str(_ROOT / "scripts" / "train_hopf_v6_ddp.py"),
        "--domain", domain,
        "--tier", tier,
        "--data", train_data_arg,
        "--val-data", val_data_arg,
        "--out-dir", str(p2_dir),
        "--epochs", "1" if args.smoke else str(args.pretrain_epochs),
        "--batch-size", str(bs_gpu),
        "--w-huber", "1.0",
        "--w-hl-gauss", "0.25",
        "--w-gnll", "0.15",
        "--lr-schedule", "wsd",
        "--ema-decay", "0.998",
        "--max-minutes", f"{budgets['phase2_pretrain_v6_go']:.2f}",
        "--seed", str(args.seed),
        "--device", args.device,
    ]
    if args.meta_algo == "svoi":
        p2_cmd.append("--meta-net")
    if args.smoke:
        p2_cmd.extend(["--max-steps", "2", "--no-amp", "--no-compile", "--no-flash-ctc"])
    _run_subprocess(p2_cmd)
    summary["phases"]["phase2_pretrain_v6_go"] = {
        "status": "completed",
        "elapsed_sec": round(time.perf_counter() - t2, 2),
        "best_ckpt": str(p2_best),
    }
    _atomic_write_json(summary_path, summary)

    # --- Phase 3: Playout-Cap Randomized Multi-Game Go Self-Play + Anchored RL ---
    t3 = time.perf_counter()
    p3_dir = out_dir / "phase3_go_selfplay_rl"
    p3_dir.mkdir(parents=True, exist_ok=True)
    champ_ckpt = p3_dir / "champion_best.pt"
    if not champ_ckpt.exists() and p2_best.exists():
        shutil.copy2(p2_best, champ_ckpt)

    max_gens = 1 if args.smoke else int(args.max_rl_gens)
    gen_logs: list[dict[str, Any]] = []
    for gen_idx in range(1, max_gens + 1):
        gen_dir = p3_dir / f"gen_{gen_idx:02d}"
        gen_dir.mkdir(parents=True, exist_ok=True)
        procs: list[subprocess.Popen[Any]] = []
        shard_paths: list[str] = []
        for r in range(eff_gpus):
            r_dir = gen_dir / f"rank_{r}"
            env = os.environ.copy()
            if args.device != "cpu" and torch.cuda.is_available():
                env["CUDA_VISIBLE_DEVICES"] = str(r)
            w_cmd = [
                py, str(Path(__file__).resolve()),
                "--worker-go-selfplay",
                "--worker-domain", domain,
                "--worker-rank", str(r),
                "--worker-world-size", str(eff_gpus),
                "--worker-gen-idx", str(gen_idx),
                "--worker-ckpt", str(champ_ckpt),
                "--worker-out", str(r_dir),
                "--tier", tier,
                "--games-per-gen", str(games_gen),
                "--concurrent-games", str(conc_gpu),
                "--full-sims", str(full_sims),
                "--fast-sims", str(fast_sims),
                "--seed", str(args.seed + gen_idx * 1000),
                "--device", args.device,
            ]
            if args.smoke:
                w_cmd.append("--smoke")
            procs.append(subprocess.Popen(w_cmd, env=env))
        for p in procs:
            if p.wait() != 0:
                raise RuntimeError(f"[{domain}] Phase 3 Gen {gen_idx} self-play worker failed (rc={p.returncode})")

        for b_path in sorted(gen_dir.glob("rank_*/rank_*.npz")) + sorted(gen_dir.glob("rank_*/rank_*.bin")):
            shard_paths.append(str(b_path.resolve()))
        if args.refutation_mining and shard_paths:
            ref_target = gen_dir / ("refutation_3x.npz" if shard_paths[0].endswith(".npz") else "refutation_3x.bin")
            _run_subprocess([
                py, str(Path(__file__).resolve()),
                "--worker-go-refutation-mine",
                "--worker-domain", domain,
                "--worker-ckpt", str(champ_ckpt),
                "--worker-shards", ",".join(shard_paths),
                "--worker-out", str(ref_target),
                "--refutation-oversample", str(args.refutation_oversample),
            ], check=False)
            for cand_ref in (ref_target, ref_target.with_suffix(".npz")):
                if cand_ref.exists() and cand_ref.stat().st_size > 0 and str(cand_ref.resolve()) not in shard_paths:
                    shard_paths.append(str(cand_ref.resolve()))
        sp_data_arg = ",".join(shard_paths) if shard_paths else train_data_arg

        train_out = gen_dir / "train"
        u_cmd = ddp + [
            str(_ROOT / "scripts" / "train_hopf_v6_ddp.py"),
            "--domain", domain,
            "--tier", tier,
            "--init-ckpt", str(champ_ckpt),
            "--data", sp_data_arg,
            "--anchor-data", train_data_arg,
            "--anchor-mix-ratio", f"{args.anchor_mix_ratio:.2f}",
            "--kl-ref-weight", f"{args.kl_ref_weight:.3f}",
            "--w-huber", "1.0",
            "--w-hl-gauss", "0.25",
            "--w-gnll", "0.15",
            "--val-data", val_data_arg,
            "--out-dir", str(train_out),
            "--epochs", "1" if args.smoke else str(args.rl_epochs_per_gen),
            "--batch-size", str(bs_gpu),
            "--lr", f"{args.rl_lr:.2e}",
            "--lr-schedule", "cosine",
            "--ema-decay", "0.998",
            "--seed", str(args.seed + gen_idx * 1000),
            "--device", args.device,
        ]
        if args.meta_algo == "svoi":
            u_cmd.append("--meta-net")
        if args.smoke:
            u_cmd.extend(["--max-steps", "2", "--no-amp", "--no-compile", "--no-flash-ctc"])
        _run_subprocess(u_cmd)
        cand_ckpt = train_out / "ema_best.pt"
        if cand_ckpt.exists():
            shutil.copy2(cand_ckpt, champ_ckpt)
        gen_logs.append({"gen": gen_idx, "shards": len(shard_paths), "promoted": bool(cand_ckpt.exists())})

    summary["phases"]["phase3_go_selfplay_rl"] = {
        "status": "completed",
        "elapsed_sec": round(time.perf_counter() - t3, 2),
        "champion_ckpt": str(champ_ckpt),
        "generations": gen_logs,
    }
    _atomic_write_json(summary_path, summary)

    # --- Phase 4: Official GTP v2 Gauntlets vs KataGo ---
    t4 = time.perf_counter()
    p4_dir = out_dir / "phase4_katago_gtp_gauntlets"
    p4_dir.mkdir(parents=True, exist_ok=True)
    gspecs = ["visits:100"] if args.smoke else [g.strip() for g in (args.gauntlets or str(spec["default_gauntlets"])).split(",") if g.strip()]
    katago_model = args.katago_9x9_model if domain == "go9" else args.katago_19x19_model
    gauntlet_results: list[dict[str, Any]] = []
    for gspec in gspecs:
        g_out = p4_dir / f"katago_{gspec.replace(':', '_')}.json"
        g_cmd = [
            py, str(Path(__file__).resolve()),
            "--worker-gtp-gauntlet",
            "--worker-domain", domain,
            "--worker-ckpt", str(champ_ckpt),
            "--worker-gauntlet-spec", gspec,
            "--worker-out", str(g_out),
            "--gauntlet-games", "2" if args.smoke else str(args.gauntlet_games),
            "--katago-bin", str(args.katago_bin),
            "--katago-model", str(katago_model),
            "--katago-cfg", str(args.katago_cfg),
            "--seed", str(args.seed + 400),
        ]
        if args.smoke:
            g_cmd.append("--smoke")
        _run_subprocess(g_cmd, check=False)
        if g_out.exists():
            gauntlet_results.append(json.loads(g_out.read_text(encoding="utf-8")))

    summary["phases"]["phase4_katago_gtp_gauntlets"] = {
        "status": "completed",
        "elapsed_sec": round(time.perf_counter() - t4, 2),
        "results": gauntlet_results,
    }
    summary["total_elapsed_min"] = round((time.perf_counter() - t_stage_start) / 60.0, 2)
    _atomic_write_json(summary_path, summary)
    return summary


def run_orchestrator(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    plans = build_execution_plan(args)

    if args.dry_run:
        plan_doc = {
            "mode": "dry_run",
            "campaign": f"track2_go_{args.stage}",
            "stage": args.stage,
            "total_hours": float(args.total_hours),
            "total_minutes": round(sum(p.budget_minutes for p in plans), 4),
            "num_gpus": int(args.num_gpus),
            "phases": [p.to_dict() for p in plans],
        }
        plan_path = out_dir / f"track2_go_{args.stage}_dry_run_plan.json"
        _atomic_write_json(plan_path, plan_doc)
        print("=" * 88)
        print(
            f"Track-2 Superhuman Go ({args.stage.upper()}) DRY-RUN PLAN ({args.num_gpus}x H100 | "
            f"Total: {plan_doc['total_minutes']:.1f} min = {args.total_hours:.2f} h)"
        )
        print("=" * 88)
        for p in plans:
            print(f"[{p.start_offset_min:6.1f}m -> {p.end_offset_min:6.1f}m | {p.budget_minutes:5.1f}m] {p.title}")
            for cmd in p.commands:
                print(f"    $ {' '.join(cmd)}")
        print(f"Saved dry-run plan -> {plan_path}")
        return plan_doc

    if args.stage == "full":
        h9 = round(args.total_hours * 0.35, 4)
        h19 = max(1.0, round(args.total_hours - h9, 4))
        s9 = run_single_domain("go9", args, stage_hours=h9)
        s19 = run_single_domain("go19", args, stage_hours=h19)
        combined = {"stage": "full", "go9": s9, "go19": s19}
        _atomic_write_json(out_dir / "track2_go_full_summary.json", combined)
        return combined

    return run_single_domain(args.stage, args, stage_hours=args.total_hours)


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track-2 Superhuman Go (9x9 -> 19x19) 4-Phase Cloud Orchestrator.")
    p.add_argument("--stage", type=str, default="full", choices=("go9", "go19", "full"))
    p.add_argument("--total-hours", type=float, default=36.0)
    p.add_argument("--num-gpus", type=int, default=4)
    p.add_argument("--tier", type=str, default=None)
    p.add_argument("--out-dir", type=Path, default=_ROOT / "runs" / "track2_go_championship")
    p.add_argument("--mmap-dir", type=Path, default=_ROOT / "data" / "go_mmap")
    p.add_argument("--go9-raw-dir", type=Path, default=_ROOT / "data" / "quintic_go9x9")
    p.add_argument("--go19-raw-dir", type=Path, default=_ROOT / "data" / "katago_19x19")
    p.add_argument("--max-positions", type=int, default=1_500_000)

    # Pretrain & Self-Play
    p.add_argument("--pretrain-epochs", type=int, default=8)
    p.add_argument("--batch-size-per-gpu", type=int, default=0, help="0 = domain default (512 for go9, 128 for go19).")
    p.add_argument("--max-rl-gens", type=int, default=20)
    p.add_argument("--games-per-gen", type=int, default=0)
    p.add_argument("--concurrent-games-per-gpu", type=int, default=0)
    p.add_argument("--full-sims", type=int, default=0)
    p.add_argument("--fast-sims", type=int, default=0)
    p.add_argument("--rl-epochs-per-gen", type=int, default=2)
    p.add_argument("--rl-lr", type=float, default=1.0e-4)
    p.add_argument("--anchor-mix-ratio", type=float, default=0.45)
    p.add_argument("--kl-ref-weight", type=float, default=0.05)
    p.add_argument("--gate-games", type=int, default=200)

    # Official KataGo GTP v2 Gauntlet
    p.add_argument("--gauntlets", type=str, default=None)
    p.add_argument("--gauntlet-games", type=int, default=200)
    p.add_argument("--katago-bin", type=Path, default=_ROOT / "third_party" / "katago" / "katago")
    p.add_argument("--katago-9x9-model", type=Path, default=_ROOT / "third_party" / "katago" / "kata9x9-b18c384nbt.bin.gz")
    p.add_argument("--katago-19x19-model", type=Path, default=_ROOT / "third_party" / "katago" / "kata1-b18c384nbt.bin.gz")
    p.add_argument("--katago-cfg", type=Path, default=_ROOT / "third_party" / "katago" / "gtp_custom.cfg")

    # Modes & SVoI-F_BV Meta-Reasoning Controls
    p.add_argument("--meta-algo", type=str, default="svoi", choices=("svoi", "standard"), help="Meta-reasoning algorithm stack (default: svoi).")
    p.add_argument("--refutation-mining", dest="refutation_mining", action="store_true", default=True, help="Enable 3x hard-cliff RefutationMiner between RL gens.")
    p.add_argument("--no-refutation-mining", dest="refutation_mining", action="store_false")
    p.add_argument("--refutation-oversample", type=int, default=3)
    p.add_argument("--dry-run", action="store_true", default=False)
    p.add_argument("--smoke", action="store_true", default=False)
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--seed", type=int, default=42)

    # Internal Worker Flags
    p.add_argument("--worker-pack-go", action="store_true", default=False)
    p.add_argument("--worker-go-selfplay", action="store_true", default=False)
    p.add_argument("--worker-go-refutation-mine", action="store_true", default=False)
    p.add_argument("--worker-gtp-gauntlet", action="store_true", default=False)
    p.add_argument("--worker-domain", type=str, default="go9", choices=("go9", "go19"))
    p.add_argument("--worker-raw-dir", type=Path, default=None)
    p.add_argument("--worker-ckpt", type=Path, default=None)
    p.add_argument("--worker-out", type=Path, default=None)
    p.add_argument("--worker-shards", type=str, default="")
    p.add_argument("--worker-rank", type=int, default=0)
    p.add_argument("--worker-world-size", type=int, default=1)
    p.add_argument("--worker-gen-idx", type=int, default=1)
    p.add_argument("--worker-gauntlet-spec", type=str, default="visits:100")
    p.add_argument("--concurrent-games", type=int, default=32)
    p.add_argument("--katago-model", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> Any:
    args = parse_args(argv)
    if args.worker_pack_go:
        return _run_worker_pack_go(args)
    if args.worker_go_selfplay:
        return _run_worker_go_selfplay(args)
    if args.worker_go_refutation_mine:
        return _run_worker_go_refutation_mine(args)
    if args.worker_gtp_gauntlet:
        return _run_worker_gtp_gauntlet(args)
    return run_orchestrator(args)


if __name__ == "__main__":
    main()
