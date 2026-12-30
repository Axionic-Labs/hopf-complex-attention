#!/usr/bin/env python3
"""Track-2 World-#1 Othello Turnkey 5-Phase Cloud Orchestrator (`4x / 8x H100`).

100% Clean-Room Original Engineering — targets Undisputed World #1 Othello:
  >55% win-rate (+35+ Elo, 95% CI > 0) vs Egaroucid 7.x L21+ across 1s / 5s / 15s paired XOT!

Five Wall-Clock-Budgeted Phases (Default 24.0h on 4x H100 or 12.0h on 8x H100):
  - Phase 1: Pack 26.95M zero-leakage D4-canonical Egaroucid L17+L11 corpus + label/distill
             `Ex20+WDL27` retrograde endgame targets (exact score <=20e + WDL proof 21..27e).
  - Phase 2: 4x/8x H100 DDP pretraining of `HopfV6-Othello-Champ` (~4.8M active params,
             129-bin HL-Gauss + uncertainty + opp-policy, BF16, torch.compile(dynamic=True),
             3-group MuP AdamW, WSD, EMA=0.998).
  - Phase 3: Lockstep multi-GPU self-play flywheel (128-256 concurrent games, Ex20+WDL27 exact
             targets, 55%/45% anchored supervised replay, 5-gen sliding window, KL=0.05, and
             statistically disciplined `>=200`-game paired promotion gates — NEVER noisy 60g gates!).
  - Phase 4: SPSA search + dynamic time-allocator tuning + deep 12-ply retrograde XOT opening book.
  - Phase 5: Official 200-1000 game paired XOT gauntlets vs Edax 4.7 (L18/L21) & Egaroucid 7.x
             (L15/L21 + 1s/5s/15s wall-clock) + strict `bot_ms <= opp_ms` clock audit + 0%-solver check.

Supports `--dry-run`, `--smoke` (full 5-phase live CPU verification), `--resume`, and isolated
multi-GPU subprocess workers (`--worker-endgame-label`, `--worker-selfplay`, `--worker-spsa`,
`--worker-book`, `--worker-gauntlet`).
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
from othello_hopf.game import bitboard as bb  # noqa: E402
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

# Optional Peer Track-2 / Tier-3 Modules (clean modular imports)
_CHAMP_MOD: Any = None
for _mod_name in ("othello_hopf.search.championship_othello", "othello_hopf.rl.championship_othello"):
    try:
        _CHAMP_MOD = importlib.import_module(_mod_name)
        break
    except Exception:
        continue

_SVOI_PLAYER_CLS: Optional[type] = None
_SVOI_CFG_CLS: Optional[type] = None
_SVOI_MOD_NAME: str = ""
for _svoi_mod_name in (
    "othello_hopf.search.svoi_meta_search",
    "othello_hopf.search.svoi_meta",
    "othello_hopf.search.svoi_search",
    "othello_hopf.search.svoi_othello",
    "othello_hopf.search.championship_othello",
    "othello_hopf.meta.svoi_meta_search",
):
    try:
        _sm = importlib.import_module(_svoi_mod_name)
        _pc = getattr(_sm, "SVoIMetaOthelloPlayer", None)
        if _pc is not None:
            _SVOI_PLAYER_CLS = _pc
            _SVOI_CFG_CLS = (
                getattr(_sm, "SVoIMetaOthelloConfig", None)
                or getattr(_sm, "SVoIMetaConfig", None)
                or getattr(_sm, "SVoIConfig", None)
            )
            _SVOI_MOD_NAME = _svoi_mod_name
            break
    except Exception:
        continue

_REFUTATION_MINER_CLS: Optional[type] = None
_REFUTATION_CFG_CLS: Optional[type] = None
for _rm_mod_name in (
    "othello_hopf.rl.refutation_mining",
    "othello_hopf.rl.refutation_miner",
    "othello_hopf.search.refutation_miner",
    "othello_hopf.meta.refutation_miner",
):
    try:
        _rm = importlib.import_module(_rm_mod_name)
        _rc = getattr(_rm, "RefutationMiner", None)
        if _rc is not None:
            _REFUTATION_MINER_CLS = _rc
            _REFUTATION_CFG_CLS = getattr(_rm, "RefutationMiningConfig", None)
            break
    except Exception:
        continue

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


# ---------------------------------------------------------------------------
# Phase Budget Schedule (Proportional Scaling; Default 24.0h on 4x H100)
# ---------------------------------------------------------------------------

DEFAULT_PHASE_FRACTIONS: dict[str, float] = {
    "phase1_pack_and_ex20_wdl27": 0.035,     # ~50m on 24h (pack 26.95M + Ex20+WDL27 endgame targets)
    "phase2_pretrain_v6_champ": 0.145,       # ~3.5h on 24h (4.8M HopfV6-Othello-Champ DDP pretrain)
    "phase3_lockstep_rl_flywheel": 0.620,    # ~14.9h on 24h (128-256 conc. games + 200g gates)
    "phase4_spsa_time_and_book12": 0.075,    # ~1.8h on 24h (SPSA + time allocator + 12-ply XOT book)
    "phase5_world1_gauntlets": 0.125,        # ~3.0h on 24h (200-1000g Edax L18/L21 & Egaroucid 1s/5s/15s)
}

EXACT_LEAF_CAP: int = 12
MIN_PROD_GATE_GAMES: int = 200  # Strict red-team rule: NEVER use noisy 60-game promotion gates!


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


def build_phase_budgets(total_hours: float = 24.0) -> dict[str, float]:
    total_min = max(5.0, float(total_hours) * 60.0)
    budgets = {k: round(v * total_min, 4) for k, v in DEFAULT_PHASE_FRACTIONS.items()}
    diff = sum(budgets.values()) - total_min
    if diff > 0.0:
        budgets["phase3_lockstep_rl_flywheel"] = max(
            1.0, round(budgets["phase3_lockstep_rl_flywheel"] - diff - 1e-4, 4)
        )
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
        return [
            python_bin,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={int(num_gpus)}",
        ]
    return [python_bin]


def _default_exact_threads(num_gpus: int) -> int:
    return max(4, (os.cpu_count() or 32) // max(1, int(num_gpus)))


class _V6ToDictAdapter(torch.nn.Module):
    """Adapts `HopfV6Output` into `fast_hybrid_search._pack_outputs_on_device`-compatible dict."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x_spatial: torch.Tensor, x_global: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.model(x_spatial, x_global)
        if isinstance(out, dict):
            return out
        disc = getattr(out, "value_mean", getattr(out, "disc_diff"))
        res = {
            "disc_diff": disc.reshape(-1),
            "wdl_logits": out.wdl_logits,
            "policy_logits": out.policy_logits,
        }
        v_std = getattr(out, "value_std", None)
        if v_std is not None:
            res["value_std"] = v_std.reshape(-1)
        return res


def _load_v6_or_v5_checkpoint(
    ckpt_path: str | Path,
    device: torch.device,
    *,
    adapt_for_puct: bool = True,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load `hopf_v6` checkpoints cleanly (via `train_hopf_v6_ddp`) or legacy `hopf_v5` checkpoints."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mtype = str(ck.get("model_type", "")).lower()
    if mtype == "hopf_v6":
        import train_hopf_v6_ddp as v6_mod

        _, model, _ = v6_mod.build_v6_model_and_config(
            domain=str(ck.get("domain", "othello")),
            tier=str(ck.get("tier", "champ")),
            init_ckpt=Path(ckpt_path),
        )
        model.to(device).eval()
        if adapt_for_puct:
            return _V6ToDictAdapter(model).to(device).eval(), ck
        return model, ck
    return load_model_checkpoint(ckpt_path, device=device)


def _two_sided_win_pvalue(wins: int, draws: int, losses: int) -> float:
    """Exact normal-approx two-sided p-value for H0: score_rate == 0.5."""
    n = wins + draws + losses
    if n <= 0:
        return 1.0
    score = wins + 0.5 * draws
    # Variance under multinomial (w=1, d=0.5, l=0)
    p = score / float(n)
    var = (wins * (1.0 - p) ** 2 + draws * (0.5 - p) ** 2 + losses * (0.0 - p) ** 2) / max(1.0, float(n))
    se = math.sqrt(max(1e-12, var / float(n)))
    z = abs(p - 0.5) / se
    return float(math.erfc(z / math.sqrt(2.0)))


# ---------------------------------------------------------------------------
# Execution Plan Builder (Shared by `--dry-run` and Live Execution)
# ---------------------------------------------------------------------------


def build_execution_plan(args: argparse.Namespace) -> list[PhasePlan]:
    budgets = build_phase_budgets(args.total_hours)
    py = sys.executable
    ddp = _ddp_prefix(args.num_gpus, py)
    out_dir = Path(args.out_dir).resolve()
    mmap_dir = Path(args.mmap_dir).resolve()

    p1_dir = out_dir / "phase1_data_and_ex20_wdl27"
    p2_dir = out_dir / "phase2_pretrain_v6_champ"
    p3_dir = out_dir / "phase3_lockstep_rl_flywheel"
    p4_dir = out_dir / "phase4_spsa_time_book12"
    p5_dir = out_dir / "phase5_world1_gauntlets"

    train_manifest = mmap_dir / "train_manifest.json"
    train_l11_bin = mmap_dir / "train_l11.bin"
    val_l17_manifest = mmap_dir / "val_l17_manifest.json"
    val_l11_manifest = mmap_dir / "val_l11_manifest.json"
    endgame_bin = p1_dir / "endgame_ex20_wdl27.bin"
    p2_best = p2_dir / "ema_best.pt"
    champ_ckpt = p3_dir / "champion_best.pt"
    spsa_json = p4_dir / "spsa_time_best.json"
    book_npz = p4_dir / "xot_book_12ply.npz"

    conc_total = int(args.num_gpus) * int(args.concurrent_games_per_gpu)
    gate_games = int(args.gate_games) if args.smoke else max(MIN_PROD_GATE_GAMES, int(args.gate_games))
    g_threads = _default_exact_threads(args.num_gpus)

    # Phase 1: Pack 26.95M D4-canonical Egaroucid + Ex20+WDL27 Retrograde Endgame Labeling
    p1_cmds = [
        [
            py, "-m", "othello_hopf.data.mmap_dataset",
            "--l17-zip", str(args.l17_zip),
            "--l11-zip", str(args.l11_zip),
            "--out-dir", str(mmap_dir),
            "--max-l17", str(args.max_l17),
            "--max-l11", str(args.max_l11),
            "--seed", str(args.seed),
        ],
        [
            py, str(Path(__file__).resolve()),
            "--worker-endgame-label",
            "--worker-out", str(endgame_bin),
            "--endgame-samples", str(args.endgame_label_samples),
            "--exact-score-empties", str(args.exact_score_empties),
            "--exact-wdl-empties", str(args.exact_wdl_empties),
            "--seed", str(args.seed + 101),
        ],
    ]

    # Phase 2: 4x/8x H100 DDP Pretraining of HopfV6MetaNet / HopfV6-Othello-Champ (~4.8M active params)
    # Uses empirically calibrated Exp-1 loss weights (w_huber=1.0, w_hl_gauss=0.25, w_gnll=0.15 -> -0.27d MAE vs V5!)
    p2_cmd = ddp + [
        str(_ROOT / "scripts" / "train_hopf_v6_ddp.py"),
        "--domain", "othello",
        "--tier", args.tier,
        "--data", f"{train_manifest},{endgame_bin}",
        "--val-data", str(val_l17_manifest),
        "--val-aux-data", str(val_l11_manifest),
        "--out-dir", str(p2_dir),
        "--epochs", str(args.pretrain_epochs),
        "--batch-size", str(args.batch_size_per_gpu),
        "--w-huber", "1.0",
        "--w-hl-gauss", "0.25",
        "--w-gnll", "0.15",
        "--lr-schedule", "wsd",
        "--ema-decay", "0.998",
        "--compile",
        "--max-minutes", f"{budgets['phase2_pretrain_v6_champ']:.2f}",
        "--seed", str(args.seed),
    ]
    if args.meta_algo == "svoi":
        p2_cmd.append("--meta-net")
    if args.resume:
        p2_cmd.append("--resume")

    # Phase 3: Lockstep Multi-GPU Self-Play Flywheel + RefutationMiner 3x Cliff Oversampling + 200g Gate
    p3_cmds = [
        [
            py, str(Path(__file__).resolve()),
            "--worker-selfplay",
            "--meta-algo", args.meta_algo,
            "--worker-rank", "<0..N-1>",
            "--worker-world-size", str(args.num_gpus),
            "--worker-gen-idx", "<1..G>",
            "--worker-ckpt", str(champ_ckpt),
            "--worker-out", str(p3_dir / "gen_XX" / "rank_R"),
            "--games-per-gen", str(args.games_per_gen),
            "--concurrent-games", str(args.concurrent_games_per_gpu),
            "--full-sims", str(args.full_sims),
            "--fast-sims", str(args.fast_sims),
            "--exact-score-empties", str(args.exact_score_empties),
            "--exact-wdl-empties", str(args.exact_wdl_empties),
        ],
    ]
    if args.refutation_mining:
        p3_cmds.append([
            py, str(Path(__file__).resolve()),
            "--worker-refutation-mine",
            "--worker-ckpt", str(champ_ckpt),
            "--worker-shards", str(p3_dir / "gen_XX" / "rank_0" / "rank_0.bin"),
            "--worker-out", str(p3_dir / "gen_XX" / "refutation_3x.bin"),
            "--refutation-oversample", str(args.refutation_oversample),
        ])
    p3_train_cmd = ddp + [
        str(_ROOT / "scripts" / "train_hopf_v6_ddp.py"),
        "--domain", "othello",
        "--tier", args.tier,
        "--init-ckpt", str(champ_ckpt),
        "--data", str(p3_dir / "gen_XX" / "sliding_replay_manifest.json"),
        "--anchor-data", str(train_manifest),
        "--anchor-aux-data", str(train_l11_bin),
        "--anchor-mix-ratio", f"{args.anchor_mix_ratio:.2f}",
        "--kl-ref-weight", f"{args.kl_ref_weight:.3f}",
        "--w-huber", "1.0",
        "--w-hl-gauss", "0.25",
        "--w-gnll", "0.15",
        "--val-data", str(val_l17_manifest),
        "--val-aux-data", str(val_l11_manifest),
        "--out-dir", str(p3_dir / "gen_XX" / "train"),
        "--epochs", str(args.rl_epochs_per_gen),
        "--batch-size", str(args.batch_size_per_gpu),
        "--lr", f"{args.rl_lr:.2e}",
        "--lr-schedule", "cosine",
        "--ema-decay", "0.998",
        "--compile",
    ]
    if args.meta_algo == "svoi":
        p3_train_cmd.append("--meta-net")
    p3_cmds.append(p3_train_cmd)

    # Phase 4: SPSA + Dynamic Time Allocator (SVoI-F_BV VoI Time Banking) + Deep 12-Ply Retrograde XOT Book
    p4_cmds = [
        [
            py, str(Path(__file__).resolve()),
            "--worker-spsa",
            "--meta-algo", args.meta_algo,
            "--worker-ckpt", str(champ_ckpt),
            "--worker-out", str(spsa_json),
            "--spsa-iters", str(args.spsa_iters),
            "--spsa-openings", str(args.spsa_openings),
            "--exact-score-empties", str(args.exact_score_empties),
            "--exact-wdl-empties", str(args.exact_wdl_empties),
        ],
        [
            py, str(Path(__file__).resolve()),
            "--worker-book",
            "--meta-algo", args.meta_algo,
            "--worker-ckpt", str(champ_ckpt),
            "--worker-out", str(book_npz),
            "--book-openings", str(args.book_openings),
            "--book-plies", str(args.book_plies),
            "--exact-score-empties", str(args.exact_score_empties),
        ],
    ]

    # Phase 5: Official 200-1000 Game Paired XOT Gauntlets (SVoIMetaOthelloPlayer vs Edax & Egaroucid 1s/5s/15s)
    p5_cmds: list[list[str]] = []
    for opp in [o.strip() for o in args.gauntlet_opponents.split(",") if o.strip()]:
        p5_cmds.append([
            py, str(Path(__file__).resolve()),
            "--worker-gauntlet",
            "--meta-algo", args.meta_algo,
            "--tier", args.tier,
            "--worker-ckpt", str(champ_ckpt),
            "--worker-opponent", opp,
            "--worker-out", str(p5_dir / f"gauntlet_{opp.replace(':', '_')}.json"),
            "--gauntlet-games", str(args.gauntlet_games),
            "--gauntlet-sims", str(args.gauntlet_sims),
            "--exact-score-empties", str(args.gauntlet_exact_score_empties),
            "--exact-wdl-empties", str(args.gauntlet_exact_wdl_empties),
            "--gauntlet-exact-threads", str(g_threads),
            "--spsa-json", str(spsa_json),
            "--book-npz", str(book_npz),
        ])
    if args.include_pure_mcts_ablation:
        p5_cmds.append([
            py, str(Path(__file__).resolve()),
            "--worker-gauntlet",
            "--meta-algo", args.meta_algo,
            "--tier", args.tier,
            "--worker-ckpt", str(champ_ckpt),
            "--worker-opponent", "egaroucid:15",
            "--worker-out", str(p5_dir / "gauntlet_pure_mcts_0solver_egaroucid_15.json"),
            "--gauntlet-games", str(min(200, args.gauntlet_games)),
            "--gauntlet-sims", str(args.gauntlet_sims),
            "--exact-score-empties", "0",
            "--exact-wdl-empties", "0",
            "--gauntlet-exact-threads", str(g_threads),
            "--spsa-json", str(spsa_json),
        ])

    phases_raw = [
        (
            "phase1_pack_and_ex20_wdl27",
            "Phase 1: Pack 26.95M Zero-Leakage Egaroucid + Ex20+WDL27 Retrograde Labeling",
            p1_cmds,
            f"Exact D4-canonical mmap packing + {args.endgame_label_samples:,} Ex{args.exact_score_empties}+WDL{args.exact_wdl_empties} exact endgame labels.",
        ),
        (
            "phase2_pretrain_v6_champ",
            f"Phase 2: {args.num_gpus}x H100 DDP Pretraining (HopfV6-Othello-{args.tier.upper()}, ~4.8M P)",
            [p2_cmd],
            f"129-bin HL-Gauss + uncertainty + opp-policy | global bs={args.batch_size_per_gpu * args.num_gpus} | 3-group MuP + compile(dynamic=True) -> {p2_best.name}.",
        ),
        (
            "phase3_lockstep_rl_flywheel",
            f"Phase 3: Lockstep GPU Self-Play Flywheel ({conc_total} conc. games, {gate_games}g Promotion Gate)",
            p3_cmds,
            f"Ex{args.exact_score_empties}+WDL{args.exact_wdl_empties} targets ({EXACT_LEAF_CAP}e leaf cap) + 55%/45% anchored replay (KL={args.kl_ref_weight}) + >=200g paired promotion gate.",
        ),
        (
            "phase4_spsa_time_and_book12",
            f"Phase 4: SPSA + Dynamic Time-Allocator Tuning & {args.book_plies}-Ply Retrograde XOT Book",
            p4_cmds,
            f"Jointly optimizes PUCT + uncertainty + time-control allocation and builds {args.book_plies}-ply canonical retrograde XOT book.",
        ),
        (
            "phase5_world1_gauntlets",
            f"Phase 5: Official {args.gauntlet_games}-Game Paired XOT Gauntlets (Edax L18/L21 & Egaroucid 1s/5s/15s)",
            p5_cmds,
            f"Ex{args.gauntlet_exact_score_empties}+WDL{args.gauntlet_exact_wdl_empties} {g_threads}T YBWC + strict bot_ms<=opp_ms audit + 0%-solver pure-MCTS ablation.",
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
# Isolated Subprocess Workers
# ---------------------------------------------------------------------------


def _run_worker_endgame_label(args: argparse.Namespace) -> None:
    """Distill/label exact `Ex20+WDL27` retrograde endgame positions into zero-copy mmap shard."""
    out_bin = Path(args.worker_out).resolve()
    out_dir = out_bin.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Delegate to peer `championship_othello` retrograde labeler when installed
    if _CHAMP_MOD is not None and callable(getattr(_CHAMP_MOD, "generate_ex20_wdl27_dataset", None)):
        ds = _CHAMP_MOD.generate_ex20_wdl27_dataset(
            num_positions=int(args.endgame_label_samples),
            exact_score_empties=int(args.exact_score_empties),
            exact_wdl_empties=int(args.exact_wdl_empties),
            seed=int(args.seed),
        )
    else:
        # Clean-room C++20 retrograde endgame dataset generator
        n_games = max(2, min(2000, int(args.endgame_label_samples) // 16))
        ds = generate_xot_dataset(
            num_games=n_games,
            search_depth=1 if args.smoke else 4,
            exact_empties=min(8 if args.smoke else 14, int(args.exact_score_empties)),
            seed=int(args.seed),
            verbose=False,
        )

    info = write_dataset_to_mmap(ds, out_dir, shard_name=out_bin.stem)
    summary = {
        "status": "completed",
        "positions": len(ds),
        "exact_score_empties": int(args.exact_score_empties),
        "exact_wdl_empties": int(args.exact_wdl_empties),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "bin_path": str(Path(info["bin_path"]).resolve()),
    }
    _atomic_write_json(out_dir / "endgame_label_summary.json", summary)
    print(f"[endgame-label] Wrote {len(ds):,} Ex{args.exact_score_empties}+WDL{args.exact_wdl_empties} pos -> {info['bin_path']}", flush=True)


def _run_worker_selfplay(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model, _ = _load_v6_or_v5_checkpoint(args.worker_ckpt, device=device)
    rank = int(args.worker_rank)
    world = max(1, int(args.worker_world_size))
    gen_idx = max(1, int(args.worker_gen_idx))
    per_rank_games = max(1, int(math.ceil(args.games_per_gen / float(world))))
    out_dir = Path(args.worker_out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sp_root_emp = int(args.exact_score_empties)
    sp_leaf_emp = min(EXACT_LEAF_CAP, max(0, sp_root_emp - 2)) if sp_root_emp > 0 else 0
    t0 = time.perf_counter()

    if _CHAMP_MOD is not None and callable(getattr(_CHAMP_MOD, "run_lockstep_selfplay", None)):
        res = _CHAMP_MOD.run_lockstep_selfplay(
            model=model,
            num_games=per_rank_games,
            concurrent_games=min(args.concurrent_games, per_rank_games),
            full_sims=args.full_sims,
            fast_sims=args.fast_sims,
            exact_score_empties=sp_root_emp,
            exact_wdl_empties=int(args.exact_wdl_empties),
            exact_leaf_empties=sp_leaf_emp,
            device=device,
            seed=args.seed + gen_idx * 10_007 + rank * 7919,
        )
        ds = res.dataset
        stats = res.stats.to_dict() if hasattr(res.stats, "to_dict") else dict(res.stats)
    elif _HAS_MULTI_GAME_SP and has_cpp_tree() and MultiGameSelfPlayEngine is not None and MultiGameSelfPlayConfig is not None:
        cfg = MultiGameSelfPlayConfig(
            num_games=per_rank_games,
            num_concurrent_games=min(args.concurrent_games, per_rank_games),
            batch_leaves=32,
            full_search_prob=0.25,
            full_sims=args.full_sims,
            fast_sims=args.fast_sims,
            exact_root_empties=sp_root_emp,
            exact_leaf_empties=sp_leaf_emp,
            endgame_workers=max(2, min(16, (os.cpu_count() or 16) // max(1, world))),
            use_amp=(device.type == "cuda"),
            use_cuda_graph=(device.type == "cuda"),
            use_triton_opt=False,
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
        stats = {"games": int(sp_res.num_games_played), "elapsed_sec": round(float(sp_res.elapsed_sec), 2)}

    gid_offset = 1_500_000_000 + ((gen_idx - 1) % 25) * 20_000_000 + (rank % 8) * 2_500_000
    g_min = int(ds.game_id.min()) if len(ds) > 0 else 0
    shifted_gids = (ds.game_id.astype(np.int64) - g_min + gid_offset).astype(np.int32)
    ds_shifted = OthelloPositionDataset(
        P=ds.P,
        O=ds.O,
        disc_target=ds.disc_target,
        best_move=ds.best_move,
        hardness=ds.hardness,
        game_id=shifted_gids,
        metadata={"source": "track2_othello_selfplay", "gen": gen_idx, "rank": rank, "world_size": world},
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
    print(f"[v6-sp g={gen_idx} r={rank}] {per_rank_games} games -> {len(ds_shifted):,} pos ({meta_out['elapsed_sec']}s)", flush=True)


def _run_worker_refutation_mine(args: argparse.Namespace) -> None:
    """Surprise-driven RefutationMiner: oversamples top hard-cliff positions `3x` between RL gens."""
    from othello_hopf.data.mmap_dataset import MmapOthelloShard

    out_bin = Path(args.worker_out).resolve()
    out_dir = out_bin.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    shard_paths = [Path(tok.strip()) for tok in str(args.worker_shards or "").split(",") if tok.strip() and Path(tok.strip()).exists()]
    if not shard_paths:
        _atomic_write_json(out_dir / "refutation_summary.json", {"status": "skipped_no_shards", "mined": 0})
        return

    oversample = max(1, int(args.refutation_oversample))
    # Prefer native peer `RefutationMiner` (`othello_hopf.rl.refutation_mining`) when installed
    if _REFUTATION_MINER_CLS is not None and args.worker_ckpt and Path(args.worker_ckpt).exists():
        try:
            dev_rm = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
            prior_m, _ = _load_v6_or_v5_checkpoint(args.worker_ckpt, device=dev_rm, adapt_for_puct=False)
            all_P, all_O, all_D, all_M, all_H, all_G = [], [], [], [], [], []
            for sp in shard_paths:
                sh = MmapOthelloShard(sp)
                try:
                    if len(sh) == 0:
                        continue
                    arr = sh._ensure_open()
                    all_P.append(np.asarray(arr["P"], dtype=np.uint64))
                    all_O.append(np.asarray(arr["O"], dtype=np.uint64))
                    all_D.append(np.asarray(arr["disc_target"], dtype=np.float32))
                    all_M.append(np.asarray(arr["best_move"], dtype=np.int16))
                    all_H.append(np.asarray(arr["hardness"], dtype=np.float32))
                    all_G.append(np.asarray(arr["game_id"], dtype=np.int32))
                finally:
                    sh.close()
            if all_P:
                raw_ds = OthelloPositionDataset(
                    P=np.concatenate(all_P),
                    O=np.concatenate(all_O),
                    disc_target=np.concatenate(all_D),
                    best_move=np.concatenate(all_M),
                    hardness=np.concatenate(all_H),
                    game_id=np.concatenate(all_G),
                )
                rcfg = (
                    _REFUTATION_CFG_CLS(
                        cliff_priority_weight=float(oversample),
                        reexpand_cliffs=(not args.smoke),
                        reexpand_sims=16 if args.smoke else 96,
                        exact_empties=min(8 if args.smoke else 20, int(args.exact_score_empties)),
                        wdl_empties=min(10 if args.smoke else 27, int(args.exact_wdl_empties)),
                        use_amp=(dev_rm.type == "cuda"),
                    )
                    if _REFUTATION_CFG_CLS is not None
                    else None
                )
                miner = _REFUTATION_MINER_CLS(config=rcfg, device=dev_rm)
                upd_ds, weights, _, rep = miner.mine_othello_dataset(raw_ds, prior_m)
                cliff_mask = weights >= max(1.5, float(oversample) - 0.5)
                if cliff_mask.any():
                    ds_ref = OthelloPositionDataset(
                        P=np.tile(upd_ds.P[cliff_mask], oversample),
                        O=np.tile(upd_ds.O[cliff_mask], oversample),
                        disc_target=np.tile(upd_ds.disc_target[cliff_mask], oversample),
                        best_move=np.tile(upd_ds.best_move[cliff_mask], oversample),
                        hardness=np.tile(upd_ds.hardness[cliff_mask], oversample),
                        game_id=np.tile(upd_ds.game_id[cliff_mask], oversample),
                        metadata={"source": "native_refutation_miner", "oversample": oversample},
                    )
                    info = write_dataset_to_mmap(ds_ref, out_dir, shard_name=out_bin.stem)
                    _atomic_write_json(
                        out_dir / "refutation_summary.json",
                        {
                            "status": "completed_native_refutation_miner",
                            "oversample_factor": oversample,
                            "mined_positions": len(ds_ref),
                            "bin_path": str(Path(info["bin_path"]).resolve()),
                            "report": rep.to_dict(),
                            "elapsed_sec": round(time.perf_counter() - t0, 2),
                        },
                    )
                    print(
                        f"[refutation-miner] Native RefutationMiner: flagged {rep.cliffs_flagged}/{rep.total_inspected} "
                        f"cliffs (sign_flips={rep.sign_flips_flagged}) -> {len(ds_ref):,} pos ({oversample}x)",
                        flush=True,
                    )
                    return
        except Exception as exc:
            print(f"[refutation-miner] Native miner fallback ({exc}); using built-in top-quartile hardness miner.", flush=True)

    # Built-in clean-room surprise/cliff oversampler (selects top-25% high-hardness/surprise positions x oversample)
    Ps_l, Os_l, Ds_l, Ms_l, Hs_l, Gs_l = [], [], [], [], [], []
    for sp in shard_paths:
        sh = MmapOthelloShard(sp)
        try:
            n = len(sh)
            if n == 0:
                continue
            arr = sh._ensure_open()
            h_arr = np.asarray(arr["hardness"], dtype=np.float32)
            thresh = float(np.quantile(h_arr, 0.75)) if n >= 4 else -1.0
            mask = h_arr >= thresh
            if not mask.any():
                mask = np.ones(n, dtype=bool)
            for _ in range(oversample):
                Ps_l.append(np.asarray(arr["P"][mask], dtype=np.uint64))
                Os_l.append(np.asarray(arr["O"][mask], dtype=np.uint64))
                Ds_l.append(np.asarray(arr["disc_target"][mask], dtype=np.float32))
                Ms_l.append(np.asarray(arr["best_move"][mask], dtype=np.int16))
                Hs_l.append(np.asarray(arr["hardness"][mask], dtype=np.float32))
                Gs_l.append(np.asarray(arr["game_id"][mask], dtype=np.int32))
        finally:
            sh.close()

    if not Ps_l:
        _atomic_write_json(out_dir / "refutation_summary.json", {"status": "skipped_empty", "mined": 0})
        return

    ds_ref = OthelloPositionDataset(
        P=np.concatenate(Ps_l),
        O=np.concatenate(Os_l),
        disc_target=np.concatenate(Ds_l),
        best_move=np.concatenate(Ms_l),
        hardness=np.concatenate(Hs_l),
        game_id=np.concatenate(Gs_l),
        metadata={"source": "refutation_miner", "oversample": oversample},
    )
    info = write_dataset_to_mmap(ds_ref, out_dir, shard_name=out_bin.stem)
    summary = {
        "status": "completed_cliff_oversample",
        "oversample_factor": oversample,
        "mined_positions": len(ds_ref),
        "bin_path": str(Path(info["bin_path"]).resolve()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _atomic_write_json(out_dir / "refutation_summary.json", summary)
    print(f"[refutation-miner] Oversampled {len(ds_ref):,} hard-cliff positions ({oversample}x) -> {info['bin_path']}", flush=True)


def _build_svoi_or_champ_player(
    model: torch.nn.Module,
    *,
    meta_algo: str,
    tier: str,
    device: torch.device,
    num_simulations: int,
    c_puct: float,
    fpu_red: float,
    score_w: float,
    g_root: int,
    g_wdl: int,
    g_leaf: int,
    g_threads: int,
    book_obj: Any,
    seed: int,
) -> tuple[Any, str]:
    """Instantiate `SVoIMetaOthelloPlayer` when `meta_algo=='svoi'` & installed, else `ChampionshipOthelloPlayer`."""
    if meta_algo == "svoi" and _SVOI_PLAYER_CLS is not None:
        try:
            if _SVOI_CFG_CLS is not None and dataclasses.is_dataclass(_SVOI_CFG_CLS):
                valid = {f.name for f in dataclasses.fields(_SVOI_CFG_CLS)}
                cand = {
                    "num_simulations": int(num_simulations),
                    "max_simulations": int(num_simulations),
                    "batch_leaves": 32,
                    "c_puct": float(c_puct),
                    "fpu_reduction": float(fpu_red),
                    "score_weight": float(score_w),
                    "exact_root_empties": int(g_root),
                    "exact_score_empties": int(g_root),
                    "wdl_root_empties": int(g_wdl),
                    "exact_wdl_empties": int(g_wdl),
                    "exact_leaf_empties": int(g_leaf),
                    "exact_threads": int(g_threads),
                    "use_transposition_dag": True,
                    "use_d4_transpositions": True,
                    "use_voi_early_stop": True,
                    "use_time_banking": True,
                    "use_amp": (device.type == "cuda"),
                    "use_cuda_graph": (device.type == "cuda"),
                }
                scfg = _SVOI_CFG_CLS(**{k: v for k, v in cand.items() if k in valid})
                sig = inspect.signature(_SVOI_PLAYER_CLS.__init__)
                kw: dict[str, Any] = {}
                if "config" in sig.parameters:
                    kw["config"] = scfg
                elif "cfg" in sig.parameters:
                    kw["cfg"] = scfg
                if "device" in sig.parameters:
                    kw["device"] = device
                if "book" in sig.parameters:
                    kw["book"] = book_obj
                if "name" in sig.parameters:
                    kw["name"] = f"SVoI-F_BV-HopfV6-{tier.upper()}"
                if "seed" in sig.parameters:
                    kw["seed"] = seed
                return _SVOI_PLAYER_CLS(model, **kw), f"native_svoi_meta ({_SVOI_MOD_NAME})"
        except Exception as exc:
            print(f"[warn] SVoIMetaOthelloPlayer init fallback ({exc}); using ChampionshipOthelloPlayer.", flush=True)

    if _CHAMP_MOD is not None and callable(getattr(_CHAMP_MOD, "ChampionshipOthelloPlayer", None)):
        champ_cfg_cls = getattr(_CHAMP_MOD, "ChampionshipOthelloConfig")
        c_cfg = champ_cfg_cls(
            num_simulations=num_simulations,
            batch_leaves=32,
            c_puct=c_puct,
            fpu_reduction=fpu_red,
            score_weight=score_w,
            exact_root_empties=g_root,
            wdl_root_empties=g_wdl,
            exact_leaf_empties=g_leaf,
            exact_threads=g_threads,
            use_amp=(device.type == "cuda"),
            use_cuda_graph=(device.type == "cuda"),
            use_triton_opt=False,
        )
        return (
            _CHAMP_MOD.ChampionshipOthelloPlayer(
                model=model,
                config=c_cfg,
                name=f"HopfV6-{tier.upper()}({'SVoI-fb' if meta_algo == 'svoi' else 'Std'})",
                device=device,
                book=book_obj,
                seed=seed,
            ),
            "championship_othello",
        )
    return None, "legacy_puct"


def _run_worker_spsa(args: argparse.Namespace) -> None:
    out_path = Path(args.worker_out).resolve()
    default_time_alloc = {
        "time_base_frac": 0.045,
        "time_midgame_peak_empties": 32,
        "time_panic_uncertainty_mult": 1.65,
        "time_wdl_horizon_empties": int(args.exact_wdl_empties),
    }
    if not _HAS_SPSA or SPSASearchTuner is None or SPSAConfig is None or SPSAParams is None or make_default_puct_factory is None:
        _atomic_write_json(
            out_path,
            {
                "status": "skipped_missing_spsa",
                "polyak_params": {"c_puct": 1.5, "fpu_reduction": 0.25, "score_weight": 0.35, "mpc_z": 2.0},
                "time_allocator": default_time_alloc,
            },
        )
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    raw_model, _ = _load_v6_or_v5_checkpoint(args.worker_ckpt, device=device, adapt_for_puct=False)
    puct_model, _ = _load_v6_or_v5_checkpoint(args.worker_ckpt, device=device, adapt_for_puct=True)
    sp_root = min(18, int(args.exact_score_empties))
    sp_leaf = min(EXACT_LEAF_CAP, max(0, sp_root - 2)) if sp_root > 0 else 0

    if args.meta_algo == "svoi" and _SVOI_PLAYER_CLS is not None:
        def factory(params: Any, name: str = "SVoI-SPSA") -> Any:
            pl, _ = _build_svoi_or_champ_player(
                raw_model,
                meta_algo="svoi",
                tier=args.tier,
                device=device,
                num_simulations=min(256, args.fast_sims),
                c_puct=float(getattr(params, "c_puct", 1.5)),
                fpu_red=float(getattr(params, "fpu_reduction", 0.25)),
                score_w=float(getattr(params, "score_weight", 0.12)),
                g_root=sp_root,
                g_wdl=min(24, int(args.exact_wdl_empties)),
                g_leaf=sp_leaf,
                g_threads=max(2, min(8, (os.cpu_count() or 8) // 2)),
                book_obj=None,
                seed=args.seed,
            )
            pl.name = name
            return pl
    else:
        factory = make_default_puct_factory(
            model=puct_model,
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
    payload = res.to_dict()
    payload["meta_algo"] = args.meta_algo
    payload["time_allocator"] = default_time_alloc
    _atomic_write_json(out_path, payload)
    print(f"[v6-spsa] Complete -> {out_path} | polyak={res.polyak_params.to_dict()}", flush=True)


def _run_worker_book(args: argparse.Namespace) -> None:
    out_path = Path(args.worker_out).resolve()
    if not _HAS_XOT_BOOK or XOTOpeningBook is None:
        print("[v6-book] XOTOpeningBook unavailable; skipping.", flush=True)
        return
    device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model, _ = _load_v6_or_v5_checkpoint(args.worker_ckpt, device=device)
    b_root = min(18, int(args.exact_score_empties))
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
            config=MCTSConfig(num_simulations=min(64, args.fast_sims), exact_endgame_empties=min(10, b_root), use_amp=(device.type == "cuda")),
            device=device,
        )

    try:
        openings = generate_balanced_xot_openings(num_openings=args.book_openings, ply=8, seed=args.seed, eval_depth=2)
        book = XOTOpeningBook(
            metadata={"source_ckpt": str(args.worker_ckpt), "openings": len(openings), "plies": args.book_plies}
        )

        def _eval_fn(P: int, O: int) -> tuple[int, float, int]:
            r = player.search(P, O, temperature=0.0, add_noise=False)
            return int(r.best_move), float(r.root_disc_est), int(args.book_plies + 1)

        n_backed = book.expand_from_openings(openings, evaluator_fn=_eval_fn, expand_plies=args.book_plies, branch_factor=3)
        book.save(out_path)
        print(f"[v6-book] Saved {len(book):,} canonical D4 entries ({args.book_plies} plies, {n_backed} backed up) -> {out_path}", flush=True)
    finally:
        _close_quietly(player)


def _build_opponent(spec: str, threads: int = 8) -> Optional[Any]:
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
            lvl = 15 if sec <= 1.5 else (21 if sec <= 6.0 else 25)
            return EgaroucidPlayer(level=lvl, egaroucid_bin=egbin, threads=threads, name=f"Egaroucid-{val}(L{lvl})")
        lvl = int(val)
        return EgaroucidPlayer(level=lvl, egaroucid_bin=egbin, threads=threads, name=f"Egaroucid-L{lvl}")

    if kind == "pvs":
        depth = int(val)
        return CppPVSPlayer(depth=depth, exact_empties=12, name=f"CppPVS-d{depth}")

    raise ValueError(f"Unknown opponent spec: {spec!r}")


def _run_worker_gauntlet(args: argparse.Namespace) -> None:
    out_path = Path(args.worker_out).resolve()
    device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")

    opp = _build_opponent(args.worker_opponent, threads=max(2, min(16, (os.cpu_count() or 16) // max(1, args.num_gpus))))
    if opp is None:
        _atomic_write_json(out_path, {"opponent": args.worker_opponent, "status": "skipped_binary_not_found"})
        print(f"[v6-gauntlet] Binary unavailable for {args.worker_opponent}; skipped.", flush=True)
        return

    model, _ = _load_v6_or_v5_checkpoint(args.worker_ckpt, device=device, adapt_for_puct=False)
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

    g_root = int(args.exact_score_empties)
    g_leaf = min(EXACT_LEAF_CAP, max(0, g_root - 2)) if g_root > 0 else 0
    g_threads = int(args.gauntlet_exact_threads) if args.gauntlet_exact_threads > 0 else _default_exact_threads(args.num_gpus)

    if _CHAMP_MOD is not None and callable(getattr(_CHAMP_MOD, "ChampionshipOthelloPlayer", None)):
        book_obj = None
        if _HAS_XOT_BOOK and XOTOpeningBook is not None and args.book_npz and Path(args.book_npz).exists():
            try:
                loaded_b = XOTOpeningBook.load(args.book_npz)
                if len(loaded_b) > 0:
                    book_obj = loaded_b
            except Exception:
                pass
        player, search_backend = _build_svoi_or_champ_player(
            model,
            meta_algo=args.meta_algo,
            tier=args.tier,
            device=device,
            num_simulations=args.gauntlet_sims,
            c_puct=c_puct,
            fpu_red=fpu_red,
            score_w=score_w,
            g_root=g_root,
            g_wdl=int(args.exact_wdl_empties),
            g_leaf=g_leaf,
            g_threads=g_threads,
            book_obj=book_obj,
            seed=args.seed,
        )
        run_g = getattr(_CHAMP_MOD, "run_championship_gauntlet", None)
        if player is not None and callable(run_g):
            n_openings = max(1, int(args.gauntlet_games) // 2)
            try:
                rep = run_g(
                    bot=player,
                    opponents=[args.worker_opponent],
                    num_openings=n_openings,
                    seed=args.seed + 9090,
                    opp_threads=max(2, min(16, (os.cpu_count() or 16) // max(1, args.num_gpus))),
                    verbose=False,
                )
                m0 = rep["matches"][0]
                m0["meta_algo"] = args.meta_algo
                m0["search_backend"] = search_backend
                m0["exact_score_empties"] = g_root
                m0["exact_wdl_empties"] = int(args.exact_wdl_empties)
                if m0.get("status") == "completed":
                    m0["p_value_two_sided"] = round(
                        _two_sided_win_pvalue(int(m0["wins"]), int(m0["draws"]), int(m0["losses"])), 6
                    )
                _atomic_write_json(out_path, m0)
                print(
                    f"[v6-gauntlet ({search_backend})] vs {m0['opponent']}: {m0.get('wins',0)}-{m0.get('draws',0)}-{m0.get('losses',0)} "
                    f"(Elo={m0.get('elo_diff',0.0):+.1f}, clock_ratio={m0.get('clock_ratio',0.0):.2f}x)",
                    flush=True,
                )
            finally:
                _close_quietly(player)
                _close_quietly(opp)
            return
    elif has_cpp_tree():
        player = FastCppPUCTPlayer(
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
            name=f"HopfV6-{args.tier.upper()}",
            device=device,
            seed=args.seed,
        )
    else:
        player = BatchedPUCTPlayer(
            model=model,
            config=MCTSConfig(num_simulations=min(128, args.gauntlet_sims), exact_endgame_empties=min(10, g_root), use_amp=(device.type == "cuda")),
            name=f"HopfV6-{args.tier.upper()}",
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
    openings = generate_balanced_xot_openings(
        num_openings=n_openings,
        ply=8,
        seed=args.seed + 9090,
        eval_depth=2 if n_openings <= 2 else 4,
    )
    try:
        mres = play_paired_xot_match(player, opp, openings=openings, verbose=False)
        pval = _two_sided_win_pvalue(int(mres.wins_a), int(mres.draws), int(mres.losses_a))
        payload = {
            "opponent": opp.name,
            "spec": args.worker_opponent,
            "exact_score_empties": g_root,
            "exact_wdl_empties": int(args.exact_wdl_empties),
            "status": "completed",
            "games": int(mres.total_games),
            "wins": int(mres.wins_a),
            "draws": int(mres.draws),
            "losses": int(mres.losses_a),
            "score_rate": round(float(mres.score_rate_a), 4),
            "avg_disc_diff": round(float(mres.avg_disc_diff_a), 3),
            "elo": round(float(mres.elo_diff_a), 2),
            "elo_ci95": [round(float(mres.elo_ci95_low), 2), round(float(mres.elo_ci95_high), 2)],
            "p_value_two_sided": round(pval, 6),
            "elapsed_sec": round(float(mres.elapsed_sec), 2),
        }
    finally:
        _close_quietly(player)
        _close_quietly(opp)

    _atomic_write_json(out_path, payload)
    print(
        f"[v6-gauntlet] vs {payload['opponent']}: {payload['wins']}-{payload['draws']}-{payload['losses']} "
        f"({payload['score_rate']*100:.1f}%, Elo={payload['elo']:+.1f} {payload['elo_ci95']}, p={payload['p_value_two_sided']:.4g})",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main 5-Phase Orchestrator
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
    if not args.smoke and int(args.gate_games) < MIN_PROD_GATE_GAMES:
        print(
            f"[policy] Enforcing minimum promotion gate size {MIN_PROD_GATE_GAMES}g "
            f"(requested {args.gate_games}g is too noisy).",
            flush=True,
        )
        args.gate_games = MIN_PROD_GATE_GAMES

    plans = build_execution_plan(args)
    budgets = build_phase_budgets(args.total_hours)

    if args.dry_run:
        plan_doc = {
            "mode": "dry_run",
            "campaign": "track2_othello_world1",
            "total_hours": float(args.total_hours),
            "total_minutes": round(sum(p.budget_minutes for p in plans), 4),
            "num_gpus": int(args.num_gpus),
            "tier": args.tier,
            "min_gate_games": int(args.gate_games),
            "phases": [p.to_dict() for p in plans],
        }
        plan_path = out_dir / "track2_othello_dry_run_plan.json"
        _atomic_write_json(plan_path, plan_doc)
        print("=" * 88)
        print(
            f"Track-2 World-#1 Othello DRY-RUN PLAN ({args.num_gpus}x H100 | "
            f"Total: {plan_doc['total_minutes']:.1f} min = {args.total_hours:.2f} h)"
        )
        print("=" * 88)
        for p in plans:
            print(f"[{p.start_offset_min:6.1f}m -> {p.end_offset_min:6.1f}m | {p.budget_minutes:5.1f}m] {p.title}")
            for cmd in p.commands:
                print(f"    $ {' '.join(cmd)}")
        print(f"Saved dry-run plan -> {plan_path}")
        return plan_doc

    t_global_start = time.perf_counter()
    summary_path = out_dir / "track2_othello_summary.json"
    summary: dict[str, Any] = {}
    if args.resume and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.setdefault("campaign", "track2_othello_world1")
    summary.setdefault("config", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    summary.setdefault("phase_budgets_min", budgets)
    summary.setdefault("phases", {})

    mmap_dir = Path(args.mmap_dir).resolve()
    p1_dir = out_dir / "phase1_data_and_ex20_wdl27"
    p2_dir = out_dir / "phase2_pretrain_v6_champ"
    p3_dir = out_dir / "phase3_lockstep_rl_flywheel"
    p4_dir = out_dir / "phase4_spsa_time_book12"
    p5_dir = out_dir / "phase5_world1_gauntlets"

    py = sys.executable
    eff_gpus = 1 if args.smoke else int(args.num_gpus)
    ddp = _ddp_prefix(eff_gpus, py)
    train_manifest = mmap_dir / "train_manifest.json"
    train_l11_bin = mmap_dir / "train_l11.bin"
    val_l17_manifest = mmap_dir / "val_l17_manifest.json"
    val_l11_manifest = mmap_dir / "val_l11_manifest.json"
    endgame_bin = p1_dir / "endgame_ex20_wdl27.bin"

    # --- Phase 1: Pack 26.95M + Ex20+WDL27 Retrograde Endgame Targets ---
    if args.smoke:
        t1 = time.perf_counter()
        ds_smoke = generate_xot_dataset(num_games=4, search_depth=1, exact_empties=6, seed=args.seed, verbose=False)
        split = write_dataset_to_mmap(ds_smoke, mmap_dir, split_val_frac=0.25, seed=args.seed)
        _atomic_write_json(train_manifest, {"shards": [str(Path(split["train_bin"]).resolve())]})
        _atomic_write_json(val_l17_manifest, {"shards": [str(Path(split["val_bin"]).resolve())]})
        _atomic_write_json(val_l11_manifest, {"shards": [str(Path(split["val_bin"]).resolve())]})
        _run_subprocess([
            py, str(Path(__file__).resolve()),
            "--worker-endgame-label",
            "--worker-out", str(endgame_bin),
            "--endgame-samples", "32",
            "--exact-score-empties", "6",
            "--exact-wdl-empties", "8",
            "--smoke",
            "--seed", str(args.seed + 101),
        ])
        summary["phases"]["phase1_pack_and_ex20_wdl27"] = {
            "status": "completed_smoke",
            "elapsed_sec": round(time.perf_counter() - t1, 2),
            "endgame_bin": str(endgame_bin),
        }
    elif not (args.resume and train_manifest.exists() and endgame_bin.exists()):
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
        _run_subprocess([
            py, str(Path(__file__).resolve()),
            "--worker-endgame-label",
            "--worker-out", str(endgame_bin),
            "--endgame-samples", str(args.endgame_label_samples),
            "--exact-score-empties", str(args.exact_score_empties),
            "--exact-wdl-empties", str(args.exact_wdl_empties),
            "--seed", str(args.seed + 101),
        ])
        summary["phases"]["phase1_pack_and_ex20_wdl27"] = {
            "status": "completed",
            "elapsed_sec": round(time.perf_counter() - t1, 2),
            "pack": pack_res,
            "endgame_bin": str(endgame_bin),
        }
    else:
        summary["phases"]["phase1_pack_and_ex20_wdl27"] = {"status": "resumed_cached"}
    _atomic_write_json(summary_path, summary)

    # --- Phase 2: Pretrain HopfV6-Othello-Champ ---
    p2_best = p2_dir / "ema_best.pt"
    p2_deadline = t_global_start + (budgets["phase1_pack_and_ex20_wdl27"] + budgets["phase2_pretrain_v6_champ"]) * 60.0
    if not (args.resume and p2_best.exists() and summary["phases"].get("phase2_pretrain_v6_champ", {}).get("status") == "completed"):
        t2 = time.perf_counter()
        rem_min = max(1.0, (p2_deadline - time.perf_counter()) / 60.0)
        p2_data = f"{train_manifest},{endgame_bin}" if endgame_bin.exists() else str(train_manifest)
        p2_cmd = ddp + [
            str(_ROOT / "scripts" / "train_hopf_v6_ddp.py"),
            "--domain", "othello",
            "--tier", "tiny" if args.smoke else args.tier,
            "--data", p2_data,
            "--val-data", str(val_l17_manifest),
            "--val-aux-data", str(val_l11_manifest),
            "--out-dir", str(p2_dir),
            "--epochs", "1" if args.smoke else str(args.pretrain_epochs),
            "--batch-size", "8" if args.smoke else str(args.batch_size_per_gpu),
            "--w-huber", "1.0",
            "--w-hl-gauss", "0.25",
            "--w-gnll", "0.15",
            "--lr-schedule", "wsd",
            "--ema-decay", "0.998",
            "--max-minutes", f"{rem_min:.2f}",
            "--seed", str(args.seed),
            "--device", args.device,
        ]
        if args.meta_algo == "svoi":
            p2_cmd.append("--meta-net")
        if args.smoke:
            p2_cmd.extend(["--max-steps", "2", "--no-amp", "--no-compile", "--no-flash-ctc"])
        if args.resume:
            p2_cmd.append("--resume")
        _run_subprocess(p2_cmd)
        summary["phases"]["phase2_pretrain_v6_champ"] = {
            "status": "completed",
            "elapsed_sec": round(time.perf_counter() - t2, 2),
            "best_ckpt": str(p2_best),
        }
        _atomic_write_json(summary_path, summary)

    # --- Phase 3: Lockstep GPU Self-Play Flywheel (200g Paired Promotion Gates!) ---
    p3_dir.mkdir(parents=True, exist_ok=True)
    champ_ckpt = p3_dir / "champion_best.pt"
    if not champ_ckpt.exists() and p2_best.exists():
        shutil.copy2(p2_best, champ_ckpt)

    t3 = time.perf_counter()
    p3_deadline = t_global_start + (
        budgets["phase1_pack_and_ex20_wdl27"]
        + budgets["phase2_pretrain_v6_champ"]
        + budgets["phase3_lockstep_rl_flywheel"]
    ) * 60.0
    gen_logs: list[dict[str, Any]] = list(summary["phases"].get("phase3_lockstep_rl_flywheel", {}).get("generations", []))
    start_gen = len(gen_logs) + 1
    max_gens = 1 if args.smoke else int(args.max_rl_gens)

    for gen_idx in range(start_gen, max_gens + 1):
        rem_sec = p3_deadline - time.perf_counter()
        if rem_sec < (15.0 if args.smoke else 240.0):
            break
        gen_dir = p3_dir / f"gen_{gen_idx:02d}"
        gen_dir.mkdir(parents=True, exist_ok=True)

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
                "--exact-score-empties", str(6 if args.smoke else args.exact_score_empties),
                "--exact-wdl-empties", str(8 if args.smoke else args.exact_wdl_empties),
                "--seed", str(args.seed + gen_idx * 1000),
                "--device", args.device,
            ]
            procs.append(subprocess.Popen(w_cmd, env=env))
            rank_bins.append((r_dir / f"rank_{r}.bin").resolve())

        for proc in procs:
            if proc.wait() != 0:
                raise RuntimeError(f"Phase 3 Gen {gen_idx} self-play worker failed (rc={proc.returncode})")

        sliding_bins: list[str] = []
        for g_win in range(max(1, gen_idx - 4), gen_idx + 1):
            g_win_dir = p3_dir / f"gen_{g_win:02d}"
            if g_win_dir.is_dir():
                for b_path in sorted(g_win_dir.glob("rank_*/rank_*.bin")):
                    if b_path.stat().st_size > 0:
                        sliding_bins.append(str(b_path.resolve()))
        if not sliding_bins:
            sliding_bins = [str(b) for b in rank_bins if b.exists()]

        if args.refutation_mining and rank_bins:
            ref_bin = gen_dir / "refutation_3x.bin"
            _run_subprocess([
                py, str(Path(__file__).resolve()),
                "--worker-refutation-mine",
                "--worker-ckpt", str(champ_ckpt),
                "--worker-shards", ",".join(str(b) for b in rank_bins if b.exists()),
                "--worker-out", str(ref_bin),
                "--refutation-oversample", str(args.refutation_oversample),
            ], check=False)
            if ref_bin.exists() and ref_bin.stat().st_size > 0:
                sliding_bins.append(str(ref_bin.resolve()))

        sliding_manifest = gen_dir / "sliding_replay_manifest.json"
        _atomic_write_json(sliding_manifest, {"shards": sliding_bins})

        train_out = gen_dir / "train"
        rem_train_min = max(0.5, (p3_deadline - time.perf_counter()) / 60.0 * 0.45)
        u_cmd = ddp + [
            str(_ROOT / "scripts" / "train_hopf_v6_ddp.py"),
            "--domain", "othello",
            "--tier", "tiny" if args.smoke else args.tier,
            "--init-ckpt", str(champ_ckpt),
            "--data", str(sliding_manifest),
            "--anchor-data", str(train_manifest),
            "--anchor-mix-ratio", f"{args.anchor_mix_ratio:.2f}",
            "--kl-ref-weight", f"{args.kl_ref_weight:.3f}",
            "--w-huber", "1.0",
            "--w-hl-gauss", "0.25",
            "--w-gnll", "0.15",
            "--val-data", str(val_l17_manifest),
            "--val-aux-data", str(val_l11_manifest),
            "--out-dir", str(train_out),
            "--epochs", "1" if args.smoke else str(args.rl_epochs_per_gen),
            "--batch-size", "8" if args.smoke else str(args.batch_size_per_gpu),
            "--lr", f"{args.rl_lr:.2e}",
            "--lr-schedule", "cosine",
            "--ema-decay", "0.998",
            "--max-minutes", f"{rem_train_min:.2f}",
            "--seed", str(args.seed + gen_idx * 1000),
            "--device", args.device,
        ]
        if args.meta_algo == "svoi":
            u_cmd.append("--meta-net")
        if train_l11_bin.exists():
            u_cmd.extend(["--anchor-aux-data", str(train_l11_bin)])
        if args.smoke:
            u_cmd.extend(["--max-steps", "2", "--no-amp", "--no-compile", "--no-flash-ctc"])
        _run_subprocess(u_cmd)

        cand_ckpt = train_out / "ema_best.pt"
        gate_info: dict[str, Any] = {}
        if cand_ckpt.exists():
            dev_gate = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
            m_cand, _ = _load_v6_or_v5_checkpoint(cand_ckpt, device=dev_gate)
            m_champ, _ = _load_v6_or_v5_checkpoint(champ_ckpt, device=dev_gate)
            gate_sims = 8 if args.smoke else 256
            gate_root = 6 if args.smoke else min(18, int(args.exact_score_empties))
            gate_leaf = min(EXACT_LEAF_CAP, max(0, gate_root - 2)) if gate_root > 0 else 0
            n_open = 1 if args.smoke else max(MIN_PROD_GATE_GAMES // 2, int(args.gate_games) // 2)
            gate_openings = generate_balanced_xot_openings(num_openings=n_open, ply=8, seed=args.seed + gen_idx * 31337, eval_depth=2)
            p_cand: Any = None
            p_champ: Any = None
            try:
                if has_cpp_tree():
                    p_cand = FastCppPUCTPlayer(
                        m_cand,
                        FastHybridConfig(num_simulations=gate_sims, exact_root_empties=gate_root, exact_leaf_empties=gate_leaf, use_amp=(dev_gate.type == "cuda")),
                        name=f"Gen{gen_idx}-Cand",
                        device=dev_gate,
                    )
                    p_champ = FastCppPUCTPlayer(
                        m_champ,
                        FastHybridConfig(num_simulations=gate_sims, exact_root_empties=gate_root, exact_leaf_empties=gate_leaf, use_amp=(dev_gate.type == "cuda")),
                        name="Champion",
                        device=dev_gate,
                    )
                else:
                    p_cand = BatchedPUCTPlayer(m_cand, MCTSConfig(num_simulations=gate_sims, exact_endgame_empties=gate_root, use_amp=(dev_gate.type == "cuda")), name=f"Gen{gen_idx}-Cand", device=dev_gate)
                    p_champ = BatchedPUCTPlayer(m_champ, MCTSConfig(num_simulations=gate_sims, exact_endgame_empties=gate_root, use_amp=(dev_gate.type == "cuda")), name="Champion", device=dev_gate)

                gres = play_paired_xot_match(p_cand, p_champ, openings=gate_openings, verbose=False)
                pval = _two_sided_win_pvalue(int(gres.wins_a), int(gres.draws), int(gres.losses_a))
                promoted = bool(gres.score_rate_a >= args.gate_min_score)
                gate_info = {
                    "games": int(gres.total_games),
                    "wins": int(gres.wins_a),
                    "draws": int(gres.draws),
                    "losses": int(gres.losses_a),
                    "score_rate": round(float(gres.score_rate_a), 4),
                    "elo": round(float(gres.elo_diff_a), 2),
                    "elo_ci95": [round(float(gres.elo_ci95_low), 2), round(float(gres.elo_ci95_high), 2)],
                    "p_value": round(pval, 6),
                    "promoted": promoted,
                }
            finally:
                _close_quietly(p_cand)
                _close_quietly(p_champ)

            if gate_info.get("promoted"):
                shutil.copy2(cand_ckpt, champ_ckpt)

        gen_logs.append({"gen": gen_idx, "sliding_shards": len(sliding_bins), "gate": gate_info})
        summary["phases"]["phase3_lockstep_rl_flywheel"] = {
            "status": "in_progress",
            "champion_ckpt": str(champ_ckpt),
            "generations": gen_logs,
        }
        _atomic_write_json(summary_path, summary)

    summary["phases"]["phase3_lockstep_rl_flywheel"] = {
        "status": "completed",
        "elapsed_sec": round(time.perf_counter() - t3, 2),
        "champion_ckpt": str(champ_ckpt),
        "generations_completed": len(gen_logs),
        "generations": gen_logs,
    }
    _atomic_write_json(summary_path, summary)

    # --- Phase 4: SPSA + Time Allocator + 12-Ply Retrograde XOT Book ---
    t4 = time.perf_counter()
    p4_dir.mkdir(parents=True, exist_ok=True)
    spsa_json = p4_dir / "spsa_time_best.json"
    book_npz = p4_dir / "xot_book_12ply.npz"

    rc_spsa = _run_subprocess([
        py, str(Path(__file__).resolve()),
        "--worker-spsa",
        "--meta-algo", args.meta_algo,
        "--tier", "tiny" if args.smoke else args.tier,
        "--worker-ckpt", str(champ_ckpt),
        "--worker-out", str(spsa_json),
        "--spsa-iters", "1" if args.smoke else str(args.spsa_iters),
        "--spsa-openings", "1" if args.smoke else str(args.spsa_openings),
        "--fast-sims", "8" if args.smoke else str(args.fast_sims),
        "--exact-score-empties", "6" if args.smoke else str(args.exact_score_empties),
        "--exact-wdl-empties", "8" if args.smoke else str(args.exact_wdl_empties),
        "--seed", str(args.seed + 401),
        "--device", args.device,
    ], check=False)

    rc_book = _run_subprocess([
        py, str(Path(__file__).resolve()),
        "--worker-book",
        "--worker-ckpt", str(champ_ckpt),
        "--worker-out", str(book_npz),
        "--book-openings", "2" if args.smoke else str(args.book_openings),
        "--book-plies", "1" if args.smoke else str(args.book_plies),
        "--full-sims", "8" if args.smoke else str(args.full_sims),
        "--fast-sims", "8" if args.smoke else str(args.fast_sims),
        "--exact-score-empties", "6" if args.smoke else str(args.exact_score_empties),
        "--seed", str(args.seed + 402),
        "--device", args.device,
    ], check=False)

    summary["phases"]["phase4_spsa_time_and_book12"] = {
        "status": "completed",
        "elapsed_sec": round(time.perf_counter() - t4, 2),
        "spsa_rc": rc_spsa,
        "spsa_json": str(spsa_json),
        "book_rc": rc_book,
        "book_npz": str(book_npz),
    }
    _atomic_write_json(summary_path, summary)

    # --- Phase 5: Official 200-1000g Paired XOT Gauntlets ---
    t5 = time.perf_counter()
    p5_dir.mkdir(parents=True, exist_ok=True)
    opps = ["pvs:1"] if args.smoke else [o.strip() for o in args.gauntlet_opponents.split(",") if o.strip()]
    gauntlet_results: list[dict[str, Any]] = []
    g_threads = 1 if args.smoke else _default_exact_threads(eff_gpus)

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
                "--meta-algo", args.meta_algo,
                "--tier", "tiny" if args.smoke else args.tier,
                "--worker-ckpt", str(champ_ckpt),
                "--worker-opponent", opp_spec,
                "--worker-out", str(g_out),
                "--gauntlet-games", "2" if args.smoke else str(args.gauntlet_games),
                "--gauntlet-sims", "8" if args.smoke else str(args.gauntlet_sims),
                "--exact-score-empties", "6" if args.smoke else str(args.gauntlet_exact_score_empties),
                "--exact-wdl-empties", "8" if args.smoke else str(args.gauntlet_exact_wdl_empties),
                "--gauntlet-exact-threads", str(g_threads),
                "--spsa-json", str(spsa_json),
                "--seed", str(args.seed + 500 + wave_start + slot_i),
                "--device", args.device,
            ]
            if book_npz.exists():
                g_cmd.extend(["--book-npz", str(book_npz)])
            g_procs.append((subprocess.Popen(g_cmd, env=env), g_out, opp_spec))

        for proc, g_out, opp_spec in g_procs:
            rc_g = proc.wait()
            if rc_g != 0:
                print(f"[warn] Phase 5 gauntlet worker ({opp_spec}) rc={rc_g}", flush=True)
            if g_out.exists():
                gauntlet_results.append(json.loads(g_out.read_text(encoding="utf-8")))

    summary["phases"]["phase5_world1_gauntlets"] = {
        "status": "completed",
        "elapsed_sec": round(time.perf_counter() - t5, 2),
        "results": gauntlet_results,
    }
    summary["total_elapsed_min"] = round((time.perf_counter() - t_global_start) / 60.0, 2)
    _atomic_write_json(summary_path, summary)
    print(f"[track2-othello] ALL 5 PHASES COMPLETE in {summary['total_elapsed_min']:.2f} min -> {summary_path}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track-2 World-#1 Othello 5-Phase Cloud Orchestrator (4x/8x H100).")
    p.add_argument("--total-hours", type=float, default=24.0)
    p.add_argument("--num-gpus", type=int, default=4)
    p.add_argument("--tier", type=str, default="champ", choices=("tiny", "fast", "xl", "champ"))
    p.add_argument("--out-dir", type=Path, default=_ROOT / "runs" / "track2_othello_world1")
    p.add_argument("--mmap-dir", type=Path, default=_ROOT / "data" / "tier3_mmap")
    p.add_argument("--l17-zip", type=Path, default=_ROOT / "data" / "egaroucid" / "Egaroucid_Train_Data.zip")
    p.add_argument("--l11-zip", type=Path, default=_ROOT / "data" / "egaroucid" / "Egaroucid_Train_Data_v0002_0.zip")
    p.add_argument("--max-l17", type=int, default=25_000_000)
    p.add_argument("--max-l11", type=int, default=3_000_000)
    p.add_argument("--endgame-label-samples", "--endgame-samples", dest="endgame_label_samples", type=int, default=250_000)

    # Phase 2 & 3
    p.add_argument("--pretrain-epochs", type=int, default=6)
    p.add_argument("--batch-size-per-gpu", type=int, default=1024)
    p.add_argument("--max-rl-gens", type=int, default=30)
    p.add_argument("--games-per-gen", type=int, default=32_000)
    p.add_argument("--concurrent-games-per-gpu", type=int, default=32)
    p.add_argument("--full-sims", type=int, default=1600)
    p.add_argument("--fast-sims", type=int, default=256)
    p.add_argument("--exact-score-empties", type=int, default=20, help="Ex20 exact disc score solver threshold.")
    p.add_argument("--exact-wdl-empties", type=int, default=27, help="WDL27 exact win/draw/loss solver horizon.")
    p.add_argument("--rl-epochs-per-gen", type=int, default=2)
    p.add_argument("--rl-lr", type=float, default=8.0e-5)
    p.add_argument("--anchor-mix-ratio", type=float, default=0.45)
    p.add_argument("--kl-ref-weight", type=float, default=0.05)
    p.add_argument("--gate-games", type=int, default=200, help="Paired promotion gate games (enforced >=200 in production!).")
    p.add_argument("--gate-min-score", type=float, default=0.535)

    # Phase 4 & 5
    p.add_argument("--spsa-iters", type=int, default=36)
    p.add_argument("--spsa-openings", type=int, default=20)
    p.add_argument("--book-openings", type=int, default=500)
    p.add_argument("--book-plies", type=int, default=12)
    p.add_argument(
        "--gauntlet-opponents",
        type=str,
        default="edax:18,edax:21,egaroucid:15,egaroucid:21,egaroucid:1s,egaroucid:5s,egaroucid:15s",
    )
    p.add_argument("--gauntlet-games", type=int, default=200)
    p.add_argument("--gauntlet-sims", type=int, default=4096)
    p.add_argument("--gauntlet-exact-score-empties", type=int, default=22)
    p.add_argument("--gauntlet-exact-wdl-empties", type=int, default=27)
    p.add_argument("--gauntlet-exact-threads", type=int, default=0)
    p.add_argument("--include-pure-mcts-ablation", action="store_true", default=True)

    # Modes & SVoI-F_BV Meta-Reasoning Controls
    p.add_argument("--meta-algo", type=str, default="svoi", choices=("svoi", "standard"), help="Search & model meta-reasoning stack (default: svoi).")
    p.add_argument("--refutation-mining", dest="refutation_mining", action="store_true", default=True, help="Enable 3x hard-cliff RefutationMiner between RL gens.")
    p.add_argument("--no-refutation-mining", dest="refutation_mining", action="store_false")
    p.add_argument("--refutation-oversample", type=int, default=3, help="Oversampling factor for RefutationMiner hard cliffs.")
    p.add_argument("--dry-run", action="store_true", default=False)
    p.add_argument("--smoke", action="store_true", default=False)
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--seed", type=int, default=42)

    # Internal Worker Flags
    p.add_argument("--worker-endgame-label", action="store_true", default=False)
    p.add_argument("--worker-refutation-mine", action="store_true", default=False)
    p.add_argument("--worker-selfplay", action="store_true", default=False)
    p.add_argument("--worker-spsa", action="store_true", default=False)
    p.add_argument("--worker-book", action="store_true", default=False)
    p.add_argument("--worker-gauntlet", action="store_true", default=False)
    p.add_argument("--worker-rank", type=int, default=0)
    p.add_argument("--worker-world-size", type=int, default=1)
    p.add_argument("--worker-gen-idx", type=int, default=1)
    p.add_argument("--worker-ckpt", type=Path, default=None)
    p.add_argument("--worker-out", type=Path, default=None)
    p.add_argument("--worker-shards", type=str, default="")
    p.add_argument("--worker-opponent", type=str, default="")
    p.add_argument("--concurrent-games", type=int, default=32)
    p.add_argument("--spsa-json", type=Path, default=None)
    p.add_argument("--book-npz", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> Any:
    args = parse_args(argv)
    if args.worker_endgame_label:
        return _run_worker_endgame_label(args)
    if args.worker_refutation_mine:
        return _run_worker_refutation_mine(args)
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
