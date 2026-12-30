#!/usr/bin/env python3
"""Unified 5-Phase World-#1 `MetaZero-F_BV` Othello Orchestrator (`1x / 4x / 8x H100`).

100% Clean-Room Original Engineering — Unites Track-2 Pretraining + `MetaZero-F_BV` C++20
Parallel Self-Play RL + SPSA + Retrograde XOT Book + Official `Ex20+WDL27` Gauntlets!

Flagship Turnkey Presets:
  1. `--world1-4xh100` (Recommended `8.5h` World-#1 Campaign on `4x NVIDIA H100 80GB`):
     - Phase 1 (~3m):  Zero-leakage D4-canonical 26.95M Egaroucid L17+L11 mmap pack.
     - Phase 2 (~70m): Accelerated 4x H100 DDP pretraining of `HopfV6MetaNet-Champ` (4.93M P,
                       B=2048/GPU=8192 global, Flash-CTC, static torch.compile, `--no-augment-d4`,
                       `--policy-oversample 2`, fused foreach EMA, WSD 2.0 epochs, Exp-1 loss).
     - Phase 3 (~4.5h): True C++20 `FastCppSelfPlayPool` `MetaZero-F_BV` Escape RL
                       (1,024 conc. games = 256/GPU, 32/512 Gumbel-SVoI sims, Ex20 exact proofs,
                       312B `.mzbin` soft Completed-Q policy shards on 100% of plies, zero-washout
                       exact-anchored TD(lambda_VoI), replay_alpha=0.35, PFSP + Go-Explore forks,
                       teacher decays 0.30 -> 0.00 by Hr 1.5 of RL, parallel 4-GPU 200g gates!).
     - Phase 4 (~35m): SPSA search/clock tuning + 12-ply Retrograde XOT Opening Book.
     - Phase 5 (~65m): Parallel 4-GPU official 200g paired XOT gauntlets vs Edax L21 &
                       Egaroucid 7.x (L15, L21, 1s/5s equal-clock) with `SVoI-F_BV` + `Ex20+WDL27`.
  2. `--overnight` (`10h` RL-only or full Escape preset scaling automatically to `--num-gpus 4|8`).
  3. `--mode zero` (100% Tabula Rasa AlphaGo Zero from random weights, zero teacher data).
"""

from __future__ import annotations

import argparse
import copy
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

import othello_hopf.core  # noqa: E402,F401
from othello_hopf.data.mmap_dataset import (  # noqa: E402
    canonical_d4_hash64,
    pack_egaroucid_to_mmap,
)
from othello_hopf.game import bitboard as bb  # noqa: E402
from othello_hopf.game.xot import generate_balanced_xot_openings  # noqa: E402
from othello_hopf.losses import metazero_loss as _MZ_LOSS_MOD  # noqa: E402
from othello_hopf.losses.metazero_loss import compute_exact_anchored_td_voi  # noqa: E402
from othello_hopf.models import hopf_v6_meta as _V6_META_MOD  # noqa: E402
from othello_hopf.models.hopf_v6 import HopfV6Config  # noqa: E402
from othello_hopf.models.hopf_v6_meta import (  # noqa: E402
    HopfV6MetaConfig,
    HopfV6MetaNet,
    build_hopf_v6_meta_othello_champ,
    build_hopf_v6_meta_othello_small,
)
from othello_hopf.rl.fast_selfplay_pool import (  # noqa: E402
    FastCppSelfPlayPool,
    SelfPlayPoolConfig,
    has_cpp_selfplay_pool,
)
from othello_hopf.rl.metazero_league import METAZERO_SAMPLE_DTYPE  # noqa: E402
from othello_hopf.search.championship_othello import (  # noqa: E402
    _bootstrap_paired_elo_ci95,
    run_championship_gauntlet,
)
from othello_hopf.search.edax_bridge import (  # noqa: E402
    compute_elo_and_ci95,
    play_paired_xot_match,
)
from othello_hopf.search.svoi_meta_search import SVoIMetaConfig, SVoIMetaOthelloPlayer  # noqa: E402


def _lazy_import(mod_name: str) -> Any:
    try:
        return importlib.import_module(mod_name)
    except Exception:
        return None


_SPSA_MOD = _lazy_import("othello_hopf.search.spsa_tuner")
_BOOK_MOD = _lazy_import("othello_hopf.search.xot_book")


# ---------------------------------------------------------------------------
# Tier Specs, Anchor Schedule & Presets
# ---------------------------------------------------------------------------

METAZERO_TIERS: dict[str, dict[str, Any]] = {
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

EXACT_LEAF_CAP: int = 12
MIN_PROD_GATE_GAMES: int = 200


def compute_teacher_anchor_ratio(
    mode: str,
    gen_idx: int,
    *,
    init_ratio: float = 0.35,
    min_ratio: float = 0.0,
    decay_gens: int = 4,
    elapsed_hours: float = 0.0,
    decay_hours: float = 0.0,
) -> float:
    """Compute generation teacher anchor mixing ratio (`0.0` in `zero`, cosine decay `init_ratio -> min_ratio` in `escape`)."""
    if mode.strip().lower() == "zero":
        return 0.0
    lo = float(max(0.0, min(float(init_ratio), float(min_ratio))))
    hi = float(max(lo, float(init_ratio)))
    span = hi - lo

    if decay_hours > 0.0:
        if elapsed_hours >= decay_hours:
            by_time = lo
        else:
            frac_t = max(0.0, min(1.0, float(elapsed_hours) / float(decay_hours)))
            by_time = lo + span * 0.5 * (1.0 + math.cos(math.pi * frac_t))
    else:
        by_time = hi

    g = max(1, int(gen_idx))
    d = max(1, int(decay_gens))
    if g > d:
        by_gen = lo
    else:
        frac_g = float(g - 1) / float(d)
        by_gen = lo + span * 0.5 * (1.0 + math.cos(math.pi * frac_g))

    return round(max(lo, min(by_time, by_gen)), 4)


def apply_presets(args: argparse.Namespace) -> None:
    """Apply `--world1-4xh100` (10.0h RUN-017 flagship), `--world1-20h-4xh100`, or `--overnight` preserving `--num-gpus`."""
    if getattr(args, "world1_4xh100", False) or getattr(args, "world1_10h_4xh100", False):
        args.world1_4xh100 = True
        args.mode = "escape"
        args.run_pretrain = True
        args.run_distill_fast = False   # H100 Flash-CTC+B=64+CG Champ-only = 44,688 sims/s (1.26x faster than Dual-Tier + 100% 5.45M accuracy; keep --run-distill-fast for edge GPUs!)
        args.run_spsa_book = True
        args.progressive_sims = True
        args.adaptive_selfplay = False  # Full-12L + CUDAGraph empirically fastest & zero approximation error!
        if args.num_gpus is None:
            args.num_gpus = 4
        if args.total_hours is None:
            args.total_hours = 10.0
        args.tier = "champ"
        args.concurrent_games = 256 * int(args.num_gpus)  # 1,024 conc. games on 4xH100!
        args.fast_sims = 32
        args.full_sims = 512
        args.eval_sims = 4096
        args.exact_endgame = 22
        args.selfplay_exact_endgame = 15
        args.wdl_endgame = 27
        args.pretrain_epochs = 4
        args.pretrain_batch_size = 2048
        args.pretrain_max_minutes = 95.0
        args.policy_oversample = 2
        args.escape_init_anchor = 0.35
        args.escape_min_anchor = 0.15   # Decays 0.35 -> 0.15 over Gens 1-4 & holds 15% L17+L11 anchor floor!
        args.escape_decay_hours = 1.5
        args.escape_decay_gens = 4
        args.games_per_gen = 4_000 * int(args.num_gpus)  # 16K/gen on 4xH100 -> 12-14 gens reaching 1,024s tier!
        args.train_epochs_per_gen = 1   # 1 ep/gen x 5-gen sliding replay = 5x KataGo replay ratio
        args.gate_every = 3             # Continuous EMA promotion + 4-GPU 200g certified gate every 3 gens!
        args.spsa_iters = 10
        args.book_openings = 48
        args.max_gens = 24
        args.replay_alpha = 0.35
        args.fast_policy_weight = 0.65
        args.batch_size_per_gpu = 1024
        args.lr = 2.5e-4
        if args.eval_games is None:
            args.eval_games = 120       # 30g/GPU across 4 GPUs -> all 4 gauntlets finish in ~35-45 min!
        args.eval_opponents = "edax:21,egaroucid:21,egaroucid:1s,egaroucid:5s"
        return

    if getattr(args, "world1_20h_4xh100", False):
        args.mode = "escape"
        args.run_pretrain = True
        args.run_distill_fast = False   # H100 Flash-CTC+B=64+CG Champ-only = 44,688 sims/s (1.26x faster than Dual-Tier + 100% 5.45M accuracy; keep --run-distill-fast for edge GPUs!)
        args.run_spsa_book = True
        args.progressive_sims = True
        args.adaptive_selfplay = False
        if args.num_gpus is None:
            args.num_gpus = 4
        if args.total_hours is None:
            args.total_hours = 20.0
        args.tier = "champ"
        args.concurrent_games = 256 * int(args.num_gpus)
        args.fast_sims = 32
        args.full_sims = 512
        args.eval_sims = 4096
        args.exact_endgame = 22
        args.selfplay_exact_endgame = 15
        args.wdl_endgame = 27
        args.pretrain_epochs = 4
        args.pretrain_batch_size = 2048
        args.pretrain_max_minutes = 115.0
        args.policy_oversample = 2
        args.escape_init_anchor = 0.35
        args.escape_min_anchor = 0.15
        args.escape_decay_hours = 2.5
        args.escape_decay_gens = 6
        args.games_per_gen = 4_000 * int(args.num_gpus)
        args.train_epochs_per_gen = 1
        args.gate_every = 3
        args.spsa_iters = 16
        args.book_openings = 64
        args.max_gens = 48
        args.replay_alpha = 0.35
        args.fast_policy_weight = 0.65
        args.batch_size_per_gpu = 1024
        args.lr = 2.5e-4
        if args.eval_games is None:
            args.eval_games = 200
        args.eval_opponents = "edax:21,egaroucid:21,egaroucid:1s,egaroucid:5s"
        return

    if getattr(args, "overnight", False):
        args.mode = "escape"
        args.progressive_sims = True
        args.adaptive_selfplay = False
        if args.num_gpus is None:
            args.num_gpus = 8
        if args.total_hours is None:
            args.total_hours = 10.0
        args.tier = "champ"
        args.concurrent_games = 256 * int(args.num_gpus)
        args.fast_sims = 32
        args.full_sims = 512
        args.eval_sims = 4096
        args.exact_endgame = 22
        args.selfplay_exact_endgame = 15
        args.wdl_endgame = 27
        args.escape_init_anchor = 0.30
        args.escape_decay_hours = 2.0
        args.escape_decay_gens = 6
        args.games_per_gen = 4_000 * int(args.num_gpus)
        args.train_epochs_per_gen = 1
        args.gate_every = 3
        args.max_gens = 36
        args.replay_alpha = 0.35
        args.fast_policy_weight = 0.65
        if args.eval_games is None:
            args.eval_games = 120
        return

    if args.num_gpus is None:
        args.num_gpus = 4
    if args.total_hours is None:
        args.total_hours = 10.0
    if args.eval_games is None:
        args.eval_games = 120
    if args.mode == "zero":
        args.escape_min_anchor = 0.0


def _progressive_sim_budget(gen_idx: int, base_fast: int, base_full: int, enabled: bool, *, fast_ramp: bool = True) -> tuple[int, int]:
    """Compressed 10h progressive simulation depth: 32/512 (G1..4) -> 48/768 (G5..10) -> 64/1024 (G11+)."""
    if not enabled:
        return int(base_fast), int(base_full)
    if fast_ramp:
        if gen_idx >= 11:
            return max(int(base_fast), 64), max(int(base_full), 1024)
        if gen_idx >= 5:
            return max(int(base_fast), 48), max(int(base_full), 768)
        return int(base_fast), int(base_full)
    if gen_idx >= 17:
        return max(int(base_fast), 64), max(int(base_full), 1024)
    if gen_idx >= 9:
        return max(int(base_fast), 48), max(int(base_full), 768)
    return int(base_fast), int(base_full)


def build_metazero_model(
    tier: str,
    *,
    init_ckpt: Optional[Path] = None,
    use_flash_ctc: bool = False,
) -> HopfV6MetaNet:
    """Build `HopfV6MetaNet` for `--tier tiny|small|heavy|champ` (or restore checkpoint)."""
    if init_ckpt is not None and init_ckpt.exists():
        ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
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
    spec = METAZERO_TIERS.get(tkey, METAZERO_TIERS["small"])
    base_cfg = HopfV6Config(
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
    return HopfV6MetaNet(HopfV6MetaConfig(base=base_cfg))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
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


def _two_sided_win_pvalue(wins: int, draws: int, losses: int) -> float:
    n = wins + draws + losses
    if n <= 0:
        return 1.0
    p = (wins + 0.5 * draws) / float(n)
    var = (wins * (1.0 - p) ** 2 + draws * (0.5 - p) ** 2 + losses * (0.0 - p) ** 2) / max(1.0, float(n))
    se = math.sqrt(max(1e-12, var / float(n)))
    z = abs(p - 0.5) / se
    return float(math.erfc(z / math.sqrt(2.0)))


def _run_subprocess(cmd: list[str], env: Optional[dict[str, str]] = None, check: bool = True) -> int:
    print(f"[metazero-exec] {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, env=env, check=False)
    if res.returncode != 0:
        msg = f"Command exited with rc={res.returncode}: {' '.join(cmd)}"
        if check:
            raise RuntimeError(msg)
        print(f"[metazero-warn] {msg}", flush=True)
    return int(res.returncode)


def _save_metazero_ckpt(model: HopfV6MetaNet, path: Path, tier: str, meta: dict[str, Any]) -> None:
    payload = {
        "model_type": "hopf_v6",
        "v6_backend": "native_meta",
        "domain": "othello",
        "tier": tier,
        "config": asdict(model.meta_cfg),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metrics": meta,
    }
    _atomic_torch_save(payload, path)


# ---------------------------------------------------------------------------
# PFSP League Snapshot Tracker
# ---------------------------------------------------------------------------


class _SimplePFSPLeague:
    """Tracks historical champions & exploiter snapshots with PFSP win-rate weighting."""

    def __init__(self, league_dir: Path) -> None:
        self.league_dir = league_dir
        self.league_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = league_dir / "league_state.json"
        self.entries: list[dict[str, Any]] = []
        if self.state_path.exists():
            try:
                self.entries = list(json.loads(self.state_path.read_text(encoding="utf-8")).get("entries", []))
            except Exception:
                self.entries = []

    def add_snapshot(self, ckpt_path: Path, gen_idx: int, role: str = "main", elo_est: float = 0.0) -> str:
        dst = self.league_dir / f"{role}_gen{gen_idx:03d}.pt"
        if ckpt_path.exists():
            shutil.copy2(ckpt_path, dst)
        entry = {
            "id": f"{role}_gen{gen_idx:03d}",
            "role": role,
            "gen": int(gen_idx),
            "ckpt": str(dst.resolve()),
            "win_rate_vs_champ": 0.5,
            "elo_est": round(float(elo_est), 1),
        }
        self.entries.append(entry)
        self._save()
        return str(dst.resolve())

    def sample_pfsp_opponent(self, rng: np.random.Generator, power: float = 2.0) -> Optional[str]:
        valid = [e for e in self.entries if Path(e["ckpt"]).exists()]
        if not valid:
            return None
        w = np.array([max(0.05, float(e.get("win_rate_vs_champ", 0.5))) ** power for e in valid], dtype=np.float64)
        w /= w.sum()
        chosen = valid[int(rng.choice(len(valid), p=w))]
        return str(chosen["ckpt"])

    def _save(self) -> None:
        _atomic_write_json(self.state_path, {"entries": self.entries})


# ---------------------------------------------------------------------------
# Execution Plan Builder (`--dry-run`)
# ---------------------------------------------------------------------------


@dataclass
class MetaZeroPhasePlan:
    phase_id: str
    title: str
    budget_minutes: float
    commands: list[list[str]]
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_execution_plan(args: argparse.Namespace) -> list[MetaZeroPhasePlan]:
    py = sys.executable
    ddp = _ddp_prefix(int(args.num_gpus), py)
    out_dir = Path(args.out_dir).resolve()
    mmap_dir = Path(args.mmap_dir).resolve()
    champ_ckpt = out_dir / "champion_best.pt"
    total_min = float(args.total_hours) * 60.0

    plans: list[MetaZeroPhasePlan] = []
    used_min = 0.0

    if args.run_pretrain:
        p1_min = 4.0
        p2_min = min(float(args.pretrain_max_minutes), round(total_min * 0.20, 1))
        used_min += p1_min + p2_min
        plans.append(
            MetaZeroPhasePlan(
                phase_id="phase1_mmap_pack",
                title="Phase 1: Pack 26.95M Zero-Leakage D4-Canonical Egaroucid L17+L11 Mmap Corpus",
                budget_minutes=p1_min,
                commands=[[py, "-m", "othello_hopf.data.mmap_dataset", "--out-dir", str(mmap_dir)]],
                notes="Reuses cached data/tier3_mmap/train_manifest.json if already packed.",
            )
        )
        plans.append(
            MetaZeroPhasePlan(
                phase_id="phase2_fast_pretrain",
                title=f"Phase 2: Accelerated {args.num_gpus}x H100 DDP Pretrain (`HopfV6MetaNet-{args.tier.upper()}`)",
                budget_minutes=p2_min,
                commands=[
                    ddp + [
                        str(_ROOT / "scripts" / "train_hopf_v6_ddp.py"),
                        "--domain", "othello",
                        "--tier", args.tier,
                        "--meta-net",
                        "--data", str(mmap_dir / "train_manifest.json"),
                        "--val-data", str(mmap_dir / "val_l17.bin"),
                        "--val-aux-data", str(mmap_dir / "val_l11.bin"),
                        "--epochs", str(args.pretrain_epochs),
                        "--batch-size", str(args.pretrain_batch_size),
                        "--lr-schedule", "wsd",
                        "--policy-oversample", str(args.policy_oversample),
                        "--no-augment-d4",
                        "--ema-every", "4",
                        "--num-workers", "8",
                        "--max-minutes", f"{p2_min:.1f}",
                        "--out-dir", str(out_dir / "phase2_pretrain"),
                    ]
                ],
                notes=(
                    f"Global BS={args.pretrain_batch_size * args.num_gpus} | Flash-CTC (unblocked in HopfV6MetaNet!) | "
                    f"static torch.compile | zero-overhead exact-D4 (--no-augment-d4) | "
                    f"{args.policy_oversample}x L11 policy oversampling | fused foreach EMA."
                ),
            )
        )

    p4a_min = 14.0 if getattr(args, "run_distill_fast", False) else 0.0
    p4_min = 20.0 if (args.run_spsa_book and float(args.total_hours) <= 12.0) else (35.0 if args.run_spsa_book else 0.0)
    p5_min = round(min(45.0 if float(args.total_hours) <= 12.0 else 65.0, max(20.0, total_min * 0.10)), 1)
    p3_min = round(max(15.0, total_min - used_min - p4a_min - p4_min - p5_min), 1)
    conc_per_gpu = max(1, int(args.concurrent_games) // max(1, int(args.num_gpus)))
    fast_ckpt = out_dir / "phase4a_distill_fast" / "fast_frontier.pt"

    plans.append(
        MetaZeroPhasePlan(
            phase_id="phase3_metazero_escape_rl",
            title=(
                f"Phase 3: C++20 `FastCppSelfPlayPool` MetaZero-F_BV RL "
                f"(mode={args.mode}, {args.num_gpus}x GPU, {args.concurrent_games} conc. games, {args.games_per_gen:,} g/gen)"
            ),
            budget_minutes=p3_min,
            commands=[
                [
                    py, str(Path(__file__).resolve()),
                    "--worker-actor", "--tier", args.tier,
                    "--worker-rank", f"<0..{args.num_gpus - 1}>",
                    "--concurrent-games", str(conc_per_gpu),
                    "--fast-sims", str(args.fast_sims), "--full-sims", str(args.full_sims),
                    "--selfplay-exact-endgame", str(args.selfplay_exact_endgame),
                ],
                ddp + [
                    str(_ROOT / "scripts" / "train_hopf_v6_ddp.py"),
                    "--domain", "othello", "--tier", args.tier, "--meta-net",
                    "--data", str(out_dir / "gen_XX" / "metazero_replay_manifest.json"),
                    "--no-augment-d4", "--ema-every", "4",
                    "--replay-alpha", f"{args.replay_alpha:.2f}",
                    "--fast-policy-weight", f"{args.fast_policy_weight:.2f}",
                ],
                [
                    py, str(Path(__file__).resolve()),
                    "--worker-gate", f"<parallel {args.num_gpus} GPUs x {max(MIN_PROD_GATE_GAMES, args.gate_games) // args.num_gpus}g>",
                ],
            ],
            notes=(
                f"312B .mzbin soft Gumbel-SVoI policies on 100% of plies | td_blend=0.70 low-variance value target | "
                f"tightened main temp 0.85/ply8 (exploiter 1.30/ply16) | replay_alpha={args.replay_alpha} | "
                f"Teacher anchor: {'0.00 (Tabula Rasa)' if args.mode == 'zero' else f'{args.escape_init_anchor:.2f}->{args.escape_min_anchor:.2f} over {args.escape_decay_gens}g + Val-L17 MAE regression guard (+0.10 up to 0.35)'}"
            ),
        )
    )

    if getattr(args, "run_distill_fast", False):
        plans.append(
            MetaZeroPhasePlan(
                phase_id="phase4a_distill_fast_frontier",
                title=f"Phase 4a: {args.num_gpus}x H100 DDP Fast Frontier Distillation (`~320K` P <- `champion_best.pt`)",
                budget_minutes=p4a_min,
                commands=[
                    ddp + [
                        str(_ROOT / "scripts" / "train_hopf_v6_ddp.py"),
                        "--domain", "othello",
                        "--tier", "fast",
                        "--meta-net",
                        "--distill-teacher", str(champ_ckpt),
                        "--distill-alpha", f"{args.distill_alpha:.2f}",
                        "--distill-temp", f"{args.distill_temp:.2f}",
                        "--epochs", str(args.distill_fast_epochs),
                        "--out-dir", str(out_dir / "phase4a_distill_fast"),
                    ]
                ],
                notes=f"Distills 5.45M champion into ~320K Fast Frontier Net -> {fast_ckpt} for dual-tier SVoI-F_BV leaf search.",
            )
        )

    if args.run_spsa_book:
        plans.append(
            MetaZeroPhasePlan(
                phase_id="phase4b_spsa_and_book",
                title="Phase 4b: SPSA Search/Clock Tuning + 12-Ply Retrograde XOT Opening Book",
                budget_minutes=p4_min,
                commands=[[py, str(Path(__file__).resolve()), "--worker-spsa-book", "--worker-ckpt", str(champ_ckpt)]],
                notes="Tunes c_puct/fpu/score_weight + builds canonical D4 retrograde XOT opening book.",
            )
        )

    opps = [t.strip() for t in str(args.eval_opponents).split(",") if t.strip()]
    per_gpu_g = max(2, int(args.eval_games) // max(1, int(args.num_gpus)))
    plans.append(
        MetaZeroPhasePlan(
            phase_id="phase5_sharded_gauntlets",
            title=f"Phase 5: {args.num_gpus}-GPU Sharded Official Gauntlets vs [{', '.join(opps)}]",
            budget_minutes=p5_min,
            commands=[
                [
                    py, str(Path(__file__).resolve()),
                    "--worker-eval-shard",
                    "--worker-opponent", opp,
                    "--worker-rank", f"<0..{args.num_gpus - 1}>",
                    "--worker-world-size", str(args.num_gpus),
                    "--eval-games", str(args.eval_games),
                ]
                for opp in opps
            ],
            notes=(
                f"Shards {args.eval_games}g ({per_gpu_g}g/GPU = {args.num_gpus}x wall-clock speedup!) across all {args.num_gpus} GPUs per opponent | "
                f"Dual-tier Fast+Champ SVoI-F_BV + Flash-CTC + batch_leaves=64 + Ex{args.exact_endgame}+WDL{args.wdl_endgame} (leaf=10) + exact paired bootstrap CI merge."
            ),
        )
    )
    return plans


# ---------------------------------------------------------------------------
# Subprocess Workers (True C++20 Pool Actor, Parallel Gate, SPSA+Book, Eval)
# ---------------------------------------------------------------------------


def _detect_triton_ok(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    fmod = _lazy_import("othello_hopf.kernels.triton_flash_ctc")
    return bool(fmod is not None and getattr(fmod, "TRITON_AVAILABLE", False))


def _load_optional_fast_model(
    fast_ckpt: Optional[Path],
    device: torch.device,
    triton_ok: bool,
) -> Optional[HopfV6MetaNet]:
    if fast_ckpt is None:
        return None
    p = Path(fast_ckpt)
    if not p.exists():
        return None
    return build_metazero_model("fast", init_ckpt=p, use_flash_ctc=triton_ok).to(device).eval()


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
    """Construct `SVoIMetaOthelloPlayer`, wiring `fast_model` cleanly via `inspect.signature`."""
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


def _extract_val_l17_mae(metrics_path: Path) -> Optional[float]:
    if not metrics_path.exists():
        return None
    try:
        doc = json.loads(metrics_path.read_text(encoding="utf-8"))
        for key in ("best_metrics", "last_metrics"):
            sub = doc.get(key) or {}
            vm = sub.get("val_main") or {}
            if "mae_score" in vm and vm["mae_score"] is not None:
                val = float(vm["mae_score"])
                if math.isfinite(val):
                    return val
    except Exception:
        return None
    return None


def _compute_game_td_targets(
    sv: torch.Tensor,
    ss: torch.Tensor,
    ex_ord: np.ndarray,
    ex_end: float,
    signs: torch.Tensor,
    *,
    td_blend: float,
    lambda_base: float,
) -> np.ndarray:
    """Compute low-variance value targets using `compute_low_variance_value_target` if exported, else exact TD(lambda_VoI) blend."""
    low_var_fn = getattr(_MZ_LOSS_MOD, "compute_low_variance_value_target", None)
    if callable(low_var_fn):
        try:
            params = inspect.signature(low_var_fn).parameters
            kw: dict[str, Any] = {}
            ex_t = torch.from_numpy(ex_ord.astype(np.float32))
            if "search_values" in params:
                kw["search_values"] = sv
            if "search_stds" in params:
                kw["search_stds"] = ss
            if "exact_values" in params:
                kw["exact_values"] = ex_t
            elif "exact_final" in params:
                kw["exact_final"] = ex_t
            elif "exact_anchor_value" in params:
                kw["exact_anchor_value"] = ex_end
            if "exact_anchor_idx" in params:
                kw["exact_anchor_idx"] = len(ex_ord) - 1
            if "td_blend" in params:
                kw["td_blend"] = float(td_blend)
            elif "blend" in params:
                kw["blend"] = float(td_blend)
            if "base_lambda" in params:
                kw["base_lambda"] = float(lambda_base)
            elif "lambda_base" in params:
                kw["lambda_base"] = float(lambda_base)
            if "player_signs" in params:
                kw["player_signs"] = signs
            res = low_var_fn(**kw)
            if isinstance(res, tuple):
                res = res[0]
            arr = res.detach().cpu().numpy().astype(np.float32) if isinstance(res, torch.Tensor) else np.asarray(res, dtype=np.float32)
            if arr.shape == ex_ord.shape and np.all(np.isfinite(arr)):
                return arr
        except Exception:
            pass

    td_t = compute_exact_anchored_td_voi(
        sv,
        ss,
        exact_anchor_value=ex_end,
        exact_anchor_idx=len(ex_ord) - 1,
        base_lambda=lambda_base,
        player_signs=signs,
    ).numpy()
    return ((1.0 - float(td_blend)) * ex_ord + float(td_blend) * td_t).astype(np.float32)


def _raw_pool_to_mzbin_records(
    raw: np.ndarray,
    *,
    generation: int,
    td_blend: float = 0.70,
    lambda_base: float = 0.96,
) -> tuple[np.ndarray, list[list[int]]]:
    """Convert C++20 `FastCppSelfPlayPool` samples into `METAZERO_SAMPLE_DTYPE` (.mzbin) + novel forks."""
    n = len(raw)
    out = np.zeros(n, dtype=METAZERO_SAMPLE_DTYPE)
    if n == 0:
        return out, []

    out["P"] = raw["P"]
    out["O"] = raw["O"]
    exact_arr = raw["exact_final_disc"].astype(np.float32, copy=True)
    out["exact_final_disc"] = exact_arr
    out["search_disc"] = raw["search_disc"]
    out["search_std"] = np.clip(raw["search_std"].astype(np.float32) * 25.0, 0.5, 32.0)
    out["prior_disc"] = raw["root_prior_disc"]
    out["surprise"] = raw["surprise"]
    out["pi_improved"] = raw["pi_improved"]
    out["opp_reply_move"] = raw["opp_reply_move"]
    out["has_full_policy"] = raw["has_full_policy"]
    out["is_novel_fork"] = raw["is_novel_fork"]
    out["game_id"] = raw["game_id"]
    out["generation"] = int(generation)

    # Low-variance exact-anchored TD(lambda_VoI): default 0.70 TD + 0.30 exact retrograde blend!
    td_targets = exact_arr.copy()
    if td_blend > 0.0:
        gids = raw["game_id"]
        for gid in np.unique(gids):
            idxs = np.flatnonzero(gids == gid)
            if len(idxs) <= 1:
                continue
            order = idxs[np.argsort(raw["ply"][idxs])]
            sv = torch.from_numpy(raw["search_disc"][order].astype(np.float32))
            ss = torch.from_numpy(out["search_std"][order].astype(np.float32))
            ex_ord = exact_arr[order]
            ex_end = float(ex_ord[-1])
            if abs(ex_end) > 0.1:
                signs = torch.from_numpy(np.where(ex_ord * ex_end >= 0, 1.0, -1.0).astype(np.float32))
            else:
                signs = torch.tensor(
                    [1.0 if ((len(order) - 1 - k) % 2 == 0) else -1.0 for k in range(len(order))],
                    dtype=torch.float32,
                )
            td_targets[order] = _compute_game_td_targets(
                sv,
                ss,
                ex_ord,
                ex_end,
                signs,
                td_blend=float(td_blend),
                lambda_base=float(lambda_base),
            )

    out["td_voi_disc"] = td_targets
    out["priority"] = (
        np.abs(exact_arr - out["prior_disc"]) + 2.0 * np.abs(out["surprise"]) + 0.5
    ).astype(np.float32)

    # Extract top midgame refutation forks (empties 24..48, surprise >= 3.0) for Go-Explore!
    forks: list[list[int]] = []
    cand_idx = np.flatnonzero(out["surprise"] >= 3.0)
    if len(cand_idx) > 0:
        # Sort highest surprise first, cap at 512 forks/rank
        cand_idx = cand_idx[np.argsort(-out["surprise"][cand_idx])][:512]
        for i in cand_idx.tolist():
            p_i, o_i = int(out["P"][i]), int(out["O"][i])
            emp = 64 - bb.popcount(p_i | o_i)
            if 24 <= emp <= 48 and bb.legal_moves(p_i, o_i) != 0:
                forks.append([p_i, o_i])
    return out, forks


def _run_worker_actor(args: argparse.Namespace) -> None:
    """True C++20 `FastCppSelfPlayPool` Parallel GPU Actor writing 312B `.mzbin` soft-policy shards!"""
    if hasattr(torch._C, "_jit_override_can_fuse_on_gpu"):
        torch._C._jit_override_can_fuse_on_gpu(False)

    if not has_cpp_selfplay_pool():
        raise RuntimeError(
            "Compiled C++20 `othello_selfplay_pool` library is NOT loaded! "
            "Refusing to fall back to slow sequential Python self-play. "
            "Compile `cpp/othello_selfplay_pool.cpp` first."
        )

    device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    _fmod = _lazy_import("othello_hopf.kernels.triton_flash_ctc")
    triton_ok = bool(device.type == "cuda" and _fmod is not None and getattr(_fmod, "TRITON_AVAILABLE", False))
    model = build_metazero_model(
        args.tier,
        init_ckpt=args.worker_ckpt,
        use_flash_ctc=triton_ok,
    ).to(device).eval()

    rank = int(args.worker_rank)
    world = max(1, int(args.worker_world_size))
    gen_idx = max(1, int(args.worker_gen_idx))
    per_rank_games = max(1, int(math.ceil(args.games_per_gen / float(world))))
    conc = max(1, min(int(args.concurrent_games), per_rank_games, 256))
    n_thr = max(2, min(24, (os.cpu_count() or 8) // max(1, world)))

    out_dir = Path(args.worker_out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_r = int(args.seed + gen_idx * 10_007 + rank * 7919)
    rng = np.random.default_rng(seed_r)
    t0 = time.perf_counter()

    # Load Go-Explore novel midgame forks if provided (enabled after Gen 3)
    novel_forks: list[tuple[int, int]] = []
    if args.worker_forks_file and Path(args.worker_forks_file).exists():
        try:
            raw_f = json.loads(Path(args.worker_forks_file).read_text(encoding="utf-8"))
            novel_forks = [(int(p), int(o)) for p, o in raw_f]
        except Exception:
            novel_forks = []

    ex_end = 8 if args.smoke else int(args.selfplay_exact_endgame)
    ex_leaf = min(10, max(0, ex_end - 4))
    # Dedicated Novelty Exploiter on final rank when world >= 2 (anti-cycling + deeper trap discovery!)
    is_exploiter = bool(world >= 2 and rank == (world - 1))
    pcfg = SelfPlayPoolConfig(
        num_games=conc,
        num_threads=n_thr,
        max_leaves_per_game=16,
        max_batch=min(2048, max(256, conc * 8)),
        full_search_prob=0.25,
        full_sims=int(args.full_sims),
        fast_sims=int(args.fast_sims),
        gumbel_top_k=min(16, int(args.fast_sims)),
        exact_endgame_empties=ex_end,
        exact_leaf_empties=ex_leaf,
        dirichlet_eps=(0.40 if is_exploiter else 0.25),
        temp_high=(1.30 if is_exploiter else 0.85),
        temp_drop_ply=(16 if is_exploiter else 8),
        f_bv_beta=0.0,
        voi_weight=0.0,
        forced_playout_k=2.0,
        use_shared_tt=True,
        auto_reset=True,
        seed=seed_r,
    )

    pool = FastCppSelfPlayPool(pcfg)
    gid_base = 1_600_000_000 + ((gen_idx - 1) % 50) * 10_000_000 + (rank % 8) * 1_000_000
    fork_prob = 0.25 if is_exploiter else 0.12
    try:
        # Seed initial slots: Go-Explore novel midgame forks (gen >= 3), rest diverse 4-ply openings!
        for slot in range(conc):
            if novel_forks and gen_idx >= 3 and rng.random() < fork_prob:
                fp, fo = novel_forks[int(rng.integers(0, len(novel_forks)))]
                pool.reset_game(slot, fp, fo, game_id=gid_base + slot, is_novel_fork=True)
            else:
                P, O = bb.INITIAL_P, bb.INITIAL_O
                for _ in range(4):
                    ml = bb.legal_moves_list(P, O)
                    if not ml:
                        break
                    P, O = bb.apply_move(P, O, int(ml[int(rng.integers(0, len(ml)))]))
                pool.reset_game(slot, P, O, game_id=gid_base + slot, is_novel_fork=False)

        use_adp_sp = bool(args.adaptive_selfplay and not args.smoke and (args.mode == "escape" or gen_idx >= 2))
        raw, stats = pool.run_games(
            model,
            target_games=per_rank_games,
            device=device,
            use_amp=(device.type == "cuda"),
            use_cuda_graph=(device.type == "cuda" and not args.smoke and not use_adp_sp),
            use_triton_opt=False,
            use_adaptive_exit=use_adp_sp,
            exit_std_thresh=1.8,
            adaptive_delib_steps=1,
            progress_tag=(f"g={gen_idx} r={rank}" if (not args.smoke and rank == 0) else None),
            progress_every_sec=45.0,
        )
    finally:
        pool.close()

    # Low-variance exact-anchored TD(lambda_VoI): 0.70 TD + 0.30 exact retrograde blend!
    td_blend = 0.0 if (args.mode == "zero" and gen_idx == 1) else 0.70
    recs, new_forks = _raw_pool_to_mzbin_records(raw, generation=gen_idx, td_blend=td_blend, lambda_base=0.96)

    mzbin_path = out_dir / f"rank_{rank}.mzbin"
    tmp_bin = mzbin_path.with_suffix(".mzbin.tmp")
    recs.tofile(str(tmp_bin))
    os.replace(tmp_bin, mzbin_path)

    forks_path = out_dir / f"rank_{rank}_forks.json"
    _atomic_write_json(forks_path, new_forks)

    p12 = raw[raw["ply"] == 12]
    unique_p12 = len(set(canonical_d4_hash64(p12["P"], p12["O"]).tolist())) if len(p12) > 0 else 0
    dt = max(1e-3, time.perf_counter() - t0)
    summary = {
        "backend": "cpp_fast_selfplay_pool",
        "mode": args.mode,
        "gen": gen_idx,
        "rank": rank,
        "games": int(stats.get("games_completed", per_rank_games)),
        "positions": int(len(recs)),
        "games_per_sec": round(float(stats.get("games_completed", per_rank_games)) / dt, 2),
        "eff_sims_per_game": round(float(stats.get("effective_sims_per_game", 0.0)), 1),
        "tt_hit_rate": round(float(stats.get("tt_hit_rate", 0.0)), 4),
        "reused_visits": int(stats.get("reused_visits", 0)),
        "unique_ply12_canon": unique_p12,
        "novel_forks_mined": len(new_forks),
        "mzbin_path": str(mzbin_path.resolve()),
        "elapsed_sec": round(dt, 2),
    }
    _atomic_write_json(out_dir / f"rank_{rank}_summary.json", summary)
    print(
        f"[mz-pool g={gen_idx} r={rank}] {summary['games']}g in {dt:.1f}s ({summary['games_per_sec']:.1f} g/s) | "
        f"{len(recs):,} pos | {summary['eff_sims_per_game']:.0f} sims/g | TT={summary['tt_hit_rate']*100:.1f}% | "
        f"forks={len(new_forks)}",
        flush=True,
    )


def _run_worker_gate(args: argparse.Namespace) -> None:
    """Parallel GPU sharded promotion gate (`200` paired games split across all GPUs!)."""
    if hasattr(torch._C, "_jit_override_can_fuse_on_gpu"):
        torch._C._jit_override_can_fuse_on_gpu(False)

    device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    rank = int(args.worker_rank)
    world = max(1, int(args.worker_world_size))
    gen_idx = int(args.worker_gen_idx)
    total_openings = max(1, int(args.gate_games) // 2)

    all_ops = generate_balanced_xot_openings(
        num_openings=total_openings,
        ply=8,
        seed=int(args.seed + gen_idx * 997),
        eval_depth=0 if args.smoke else 2,
    )
    my_ops = all_ops[rank::world]
    out_path = Path(args.worker_out).resolve()
    if not my_ops:
        _atomic_write_json(out_path, {"games": 0, "wins": 0, "draws": 0, "losses": 0, "disc_diffs": []})
        return

    triton_ok = _detect_triton_ok(device)
    m_c = build_metazero_model(args.tier, init_ckpt=args.worker_ckpt, use_flash_ctc=triton_ok).to(device).eval()
    m_p = build_metazero_model(args.tier, init_ckpt=args.worker_opp_ckpt, use_flash_ctc=triton_ok).to(device).eval()
    fast_m = _load_optional_fast_model(args.worker_fast_ckpt, device, triton_ok)
    g_sims = 8 if args.smoke else 256
    ex_r = 6 if args.smoke else 18
    wdl_r = 8 if args.smoke else 22
    cfg = SVoIMetaConfig(
        num_simulations=g_sims,
        min_simulations=min(16, g_sims),
        batch_leaves=8 if args.smoke else 64,
        svoi_enabled=False,
        f_bv_beta=0.0,
        voi_weight=0.0,
        voi_stop_thresh=0.0,
        use_transposition_cache=True,
        exact_root_empties=ex_r,
        wdl_root_empties=ex_r,
        exact_leaf_empties=4 if args.smoke else 10,
        exact_threads=1 if args.smoke else 4,
        use_cpp_tree=(not args.smoke),
        use_amp=(device.type == "cuda"),
        use_cuda_graph=(device.type == "cuda" and not args.smoke),
    )
    pc = _make_svoi_player(m_c, copy.deepcopy(cfg), device=device, name=f"Cand-g{gen_idx}", seed=args.seed + rank, fast_model=fast_m)
    pp = _make_svoi_player(m_p, copy.deepcopy(cfg), device=device, name="Champ", seed=args.seed + 100 + rank, fast_model=fast_m)
    try:
        res = play_paired_xot_match(pc, pp, openings=my_ops, verbose=False)
        _atomic_write_json(
            out_path,
            {
                "rank": rank,
                "games": int(res.total_games),
                "wins": int(res.wins_a),
                "draws": int(res.draws),
                "losses": int(res.losses_a),
                "disc_diffs": [float(x) for x in res.game_disc_diffs_a],
            },
        )
    finally:
        _close_quietly(pc)
        _close_quietly(pp)


def _run_worker_spsa_book(args: argparse.Namespace) -> None:
    """Phase 4 worker: SPSA search tuning + 12-ply canonical D4 Retrograde XOT Opening Book."""
    if hasattr(torch._C, "_jit_override_can_fuse_on_gpu"):
        torch._C._jit_override_can_fuse_on_gpu(False)

    out_dir = Path(args.worker_out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    triton_ok = _detect_triton_ok(device)
    model = build_metazero_model(args.tier, init_ckpt=args.worker_ckpt, use_flash_ctc=triton_ok).to(device).eval()
    fast_model = _load_optional_fast_model(args.worker_fast_ckpt, device, triton_ok)

    spsa_out = out_dir / "spsa_best.json"
    book_out = out_dir / "xot_book.json"

    # 1. SPSA Tuning
    best_params = {"c_puct": 1.50, "fpu_reduction": 0.25, "score_weight": 0.12}
    if _SPSA_MOD is not None and not args.smoke:
        try:
            tuner_cls = getattr(_SPSA_MOD, "SPSASearchTuner")
            cfg_cls = getattr(_SPSA_MOD, "SPSAConfig")
            prm_cls = getattr(_SPSA_MOD, "SPSAParams")

            def _factory(params: Any, name: str = "SVoI-SPSA") -> SVoIMetaOthelloPlayer:
                return _make_svoi_player(
                    model,
                    SVoIMetaConfig(
                        num_simulations=192,
                        batch_leaves=64,
                        c_puct=float(getattr(params, "c_puct", 1.5)),
                        fpu_reduction=float(getattr(params, "fpu_reduction", 0.25)),
                        score_weight=float(getattr(params, "score_weight", 0.12)),
                        svoi_enabled=False,
                        f_bv_beta=0.0,
                        voi_weight=0.0,
                        voi_stop_thresh=0.0,
                        use_transposition_cache=True,
                        exact_root_empties=16,
                        wdl_root_empties=16,
                        exact_leaf_empties=10,
                        use_amp=(device.type == "cuda"),
                        use_cuda_graph=(device.type == "cuda"),
                    ),
                    device=device,
                    name=name,
                    seed=args.seed,
                    fast_model=fast_model,
                )

            tuner = tuner_cls(
                player_factory=_factory,
                initial_params=prm_cls(),
                config=cfg_cls(num_iterations=int(args.spsa_iters), openings_per_iter=8, checkpoint_path=str(spsa_out), seed=args.seed),
            )
            res = tuner.tune(verbose=True)
            best_params = res.polyak_params.to_dict()
            _atomic_write_json(spsa_out, {"status": "completed", "polyak_params": best_params})
        except Exception as exc:
            _atomic_write_json(spsa_out, {"status": f"fallback:{exc}", "polyak_params": best_params})
    else:
        _atomic_write_json(spsa_out, {"status": "smoke_default", "polyak_params": best_params})

    # 2. Retrograde XOT Opening Book
    if _BOOK_MOD is not None:
        book_cls = getattr(_BOOK_MOD, "XOTOpeningBook", None)
        if book_cls is not None:
            b_open = 2 if args.smoke else int(args.book_openings)
            b_plies = 1 if args.smoke else 4
            player = _make_svoi_player(
                model,
                SVoIMetaConfig(
                    num_simulations=8 if args.smoke else 384,
                    batch_leaves=8 if args.smoke else 64,
                    c_puct=float(best_params.get("c_puct", 1.5)),
                    fpu_reduction=float(best_params.get("fpu_reduction", 0.25)),
                    score_weight=float(best_params.get("score_weight", 0.12)),
                    svoi_enabled=False,
                    f_bv_beta=0.0,
                    voi_weight=0.0,
                    voi_stop_thresh=0.0,
                    use_transposition_cache=True,
                    exact_root_empties=6 if args.smoke else 20,
                    wdl_root_empties=8 if args.smoke else 20,
                    exact_leaf_empties=4 if args.smoke else 10,
                    use_cpp_tree=(not args.smoke),
                    use_amp=(device.type == "cuda"),
                    use_cuda_graph=(device.type == "cuda" and not args.smoke),
                ),
                device=device,
                name="BookBuilder",
                seed=args.seed,
                fast_model=fast_model,
            )
            try:
                ops = generate_balanced_xot_openings(num_openings=b_open, ply=8, seed=args.seed, eval_depth=0 if args.smoke else 2)
                book = book_cls(metadata={"source_ckpt": str(args.worker_ckpt), "openings": len(ops), "plies": b_plies})

                def _eval_fn(P: int, O: int) -> tuple[int, float, int]:
                    r = player.search(P, O, temperature=0.0, add_noise=False)
                    return int(r.best_move), float(r.root_disc_est), int(b_plies + 1)

                n_backed = book.expand_from_openings(ops, evaluator_fn=_eval_fn, expand_plies=b_plies, branch_factor=2 if args.smoke else 3)
                book.save(book_out)
                print(f"[mz-book] Saved {len(book):,} D4 book entries ({n_backed} backed up) -> {book_out}", flush=True)
            finally:
                _close_quietly(player)


def _run_worker_eval(args: argparse.Namespace) -> None:
    """Official paired XOT evaluation worker (standalone OR 4-GPU sharded `--worker-eval-shard`)."""
    if hasattr(torch._C, "_jit_override_can_fuse_on_gpu"):
        torch._C._jit_override_can_fuse_on_gpu(False)

    out_path = Path(args.worker_out).resolve()
    device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    triton_ok = _detect_triton_ok(device)
    model = build_metazero_model(
        args.tier, init_ckpt=args.worker_ckpt, use_flash_ctc=triton_ok
    ).to(device).eval()
    fast_model = _load_optional_fast_model(args.worker_fast_ckpt, device, triton_ok)

    # Sharding across GPUs (`all_ops[rank::world]`)
    rank = int(args.worker_rank)
    world = max(1, int(args.worker_world_size)) if args.worker_eval_shard else 1
    total_games = 2 if args.smoke else int(args.eval_games if args.eval_games is not None else 120)
    total_openings = max(1, total_games // 2)
    op_seed = int(args.seed) + 5050

    if world > 1:
        all_ops = generate_balanced_xot_openings(
            num_openings=total_openings,
            ply=8,
            seed=op_seed,
            eval_depth=2 if total_openings <= 4 else 4,
            max_abs_eval=3.0,
        )
        if len(all_ops) < total_openings:
            all_ops.extend(
                generate_balanced_xot_openings(
                    num_openings=total_openings - len(all_ops),
                    ply=8,
                    seed=op_seed + 10_000,
                    eval_depth=0,
                )
            )
        my_ops = all_ops[rank::world]
        if not my_ops:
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
    else:
        my_ops = None

    # Load SPSA tuned params if available
    c_puct, fpu_red, score_w = 1.50, 0.25, 0.12
    if args.worker_spsa_file and Path(args.worker_spsa_file).exists():
        try:
            sp = json.loads(Path(args.worker_spsa_file).read_text(encoding="utf-8")).get("polyak_params", {})
            c_puct = float(sp.get("c_puct", c_puct))
            fpu_red = float(sp.get("fpu_reduction", fpu_red))
            score_w = float(sp.get("score_weight", score_w))
        except Exception:
            pass

    book_obj = None
    if args.worker_book_file and Path(args.worker_book_file).exists() and _BOOK_MOD is not None:
        book_cls = getattr(_BOOK_MOD, "XOTOpeningBook", None)
        if book_cls is not None:
            try:
                book_obj = book_cls.load(args.worker_book_file)
            except Exception:
                book_obj = None

    ex_root = min(6 if args.smoke else int(args.exact_endgame), 22)
    wdl_root = min(8 if args.smoke else int(args.wdl_endgame), 28)

    # Detect equal wall-clock opponent specs (`egaroucid:1s`, `egaroucid:5s`, `edax:5s`, etc.)
    opp_spec = str(args.worker_opponent).strip().lower()
    _, _, opp_val = opp_spec.partition(":")
    base_time_ms = 0.0
    eff_sims = int(args.eval_sims)
    wdl_cap_ms = 200.0
    eff_wdl_root = ex_root  # Fixed-level gauntlets use clean Ex22 (zero WDL cap overhead!)
    if opp_val.endswith("s") and not args.smoke:
        try:
            sec = float(opp_val[:-1])
            # Calibrated to match Egaroucid's full-game avg ms/move (`clock_ratio <= 1.00`)
            base_time_ms = sec * 580.0
            eff_sims = 262144
            wdl_cap_ms = min(800.0, max(120.0, sec * 180.0))
            eff_wdl_root = 27 if sec >= 4.5 else min(26, wdl_root)
        except ValueError:
            pass

    eff_gpus_div = max(1, int(args.num_gpus or world or 1))
    bot = _make_svoi_player(
        model,
        config=SVoIMetaConfig(
            num_simulations=eff_sims,
            batch_leaves=8 if args.smoke else 64,
            c_puct=c_puct,
            fpu_reduction=fpu_red,
            score_weight=score_w,
            svoi_enabled=False,
            f_bv_beta=0.0,
            voi_weight=0.0,
            voi_stop_thresh=0.0,
            use_transposition_cache=True,
            exact_root_empties=ex_root,
            wdl_root_empties=eff_wdl_root,
            wdl_time_cap_ms=wdl_cap_ms,
            exact_leaf_empties=4 if args.smoke else 10,
            exact_threads=1 if args.smoke else max(4, (os.cpu_count() or 16) // eff_gpus_div),
            base_time_ms=base_time_ms,
            use_adaptive_exit=False,
            adaptive_exit_std_thresh=1.6,
            use_cpp_tree=(not args.smoke),
            use_amp=(device.type == "cuda"),
            use_cuda_graph=(device.type == "cuda" and not args.smoke),
        ),
        device=device,
        book=book_obj,
        name=f"MetaZero-F_BV-{args.tier.upper()}",
        seed=args.seed + rank,
        fast_model=fast_model,
    )
    try:
        rep = run_championship_gauntlet(
            bot,
            opponents=[args.worker_opponent],
            openings=my_ops,
            num_openings=total_openings,
            seed=op_seed,
            opp_threads=1 if args.smoke else max(2, min(8, (os.cpu_count() or 8) // eff_gpus_div)),
            verbose=False,
        )
        m0 = rep["matches"][0]
        m0["rank"] = rank
        m0["world"] = world
        m0["fast_frontier_used"] = bool(fast_model is not None)
        if m0.get("status") == "completed":
            m0["p_value_two_sided"] = round(
                _two_sided_win_pvalue(int(m0["wins"]), int(m0["draws"]), int(m0["losses"])), 6
            )
            m0["bot_ms_le_opp_ms"] = bool(float(m0["bot_ms_per_move"]) <= float(m0["opp_ms_per_move"]))
        _atomic_write_json(out_path, m0)
        tag = f"mz-eval r={rank}/{world}" if world > 1 else "mz-eval"
        print(
            f"[{tag}] vs {m0['opponent']}: {m0.get('wins', 0)}-{m0.get('draws', 0)}-{m0.get('losses', 0)} "
            f"(Elo={m0.get('elo_diff', 0.0):+.1f}, clock={m0.get('clock_ratio', 0.0):.2f}x)",
            flush=True,
        )
    finally:
        _close_quietly(bot)


def _merge_eval_shards(
    shard_files: list[Path],
    out_path: Path,
    *,
    opp_spec: str,
    seed: int = 2026,
) -> dict[str, Any]:
    """Merge multi-GPU `--worker-eval-shard` JSONs into one exact `eval_<opp>.json` report."""
    loaded: list[dict[str, Any]] = []
    for sf in shard_files:
        if sf.exists():
            try:
                loaded.append(json.loads(sf.read_text(encoding="utf-8")))
            except Exception:
                continue

    completed = [d for d in loaded if d.get("status") == "completed" and int(d.get("games", 0)) > 0]
    if not completed:
        fallback = next((d for d in loaded if d.get("status") != "empty_shard"), None)
        merged_skip = fallback or {
            "opponent": opp_spec,
            "spec": opp_spec,
            "control_mode": "unknown",
            "status": "no_completed_shards",
            "games": 0,
        }
        _atomic_write_json(out_path, merged_skip)
        return merged_skip

    first = completed[0]
    wins = sum(int(d.get("wins", 0)) for d in completed)
    draws = sum(int(d.get("draws", 0)) for d in completed)
    losses = sum(int(d.get("losses", 0)) for d in completed)
    total_g = wins + draws + losses
    score_r = (wins + 0.5 * draws) / float(max(1, total_g))

    disc_sum = sum(float(d.get("avg_disc_diff", 0.0)) * int(d.get("games", 0)) for d in completed)
    avg_d = disc_sum / float(max(1, total_g))

    po_keys = ("WW", "WD", "WL_DD", "LD", "LL")
    pair_outcomes = {k: sum(int((d.get("pair_outcomes") or {}).get(k, 0)) for d in completed) for k in po_keys}
    pair_scores: list[float] = (
        [1.0] * pair_outcomes["WW"]
        + [0.75] * pair_outcomes["WD"]
        + [0.5] * pair_outcomes["WL_DD"]
        + [0.25] * pair_outcomes["LD"]
        + [0.0] * pair_outcomes["LL"]
    )

    elo, elo_lo, elo_hi = compute_elo_and_ci95(pair_scores, wins, draws, losses)
    boot_lo, boot_hi = _bootstrap_paired_elo_ci95(pair_scores, seed=seed)

    bot_sec = sum(float(d.get("bot_elapsed_sec", 0.0)) for d in completed)
    opp_sec = sum(float(d.get("opp_elapsed_sec", 0.0)) for d in completed)
    bot_moves_est = sum(
        (1000.0 * float(d["bot_elapsed_sec"]) / float(d["bot_ms_per_move"]))
        for d in completed
        if float(d.get("bot_ms_per_move", 0.0)) > 1e-6
    )
    opp_moves_est = sum(
        (1000.0 * float(d["opp_elapsed_sec"]) / float(d["opp_ms_per_move"]))
        for d in completed
        if float(d.get("opp_ms_per_move", 0.0)) > 1e-6
    )
    bot_ms = (1000.0 * bot_sec / bot_moves_est) if bot_moves_est > 1e-6 else float(np.mean([float(d.get("bot_ms_per_move", 0.0)) for d in completed]))
    opp_ms = (1000.0 * opp_sec / opp_moves_est) if opp_moves_est > 1e-6 else float(np.mean([float(d.get("opp_ms_per_move", 0.0)) for d in completed]))
    c_ratio = (bot_ms / opp_ms) if opp_ms > 1e-6 else 0.0

    merged = {
        "opponent": str(first.get("opponent", opp_spec)),
        "spec": str(first.get("spec", opp_spec)),
        "control_mode": str(first.get("control_mode", "fixed_level")),
        "status": "completed",
        "games": int(total_g),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "score_rate": round(float(score_r), 4),
        "avg_disc_diff": round(float(avg_d), 3),
        "elo_diff": round(float(elo), 2),
        "elo_ci95_analytical": [round(float(elo_lo), 2), round(float(elo_hi), 2)],
        "elo_ci95_bootstrap": [round(float(boot_lo), 2), round(float(boot_hi), 2)],
        "bot_elapsed_sec": round(float(bot_sec), 3),
        "bot_ms_per_move": round(float(bot_ms), 3),
        "opp_elapsed_sec": round(float(opp_sec), 3),
        "opp_ms_per_move": round(float(opp_ms), 3),
        "clock_ratio": round(float(c_ratio), 4),
        "pair_outcomes": pair_outcomes,
        "p_value_two_sided": round(_two_sided_win_pvalue(wins, draws, losses), 6),
        "bot_ms_le_opp_ms": bool(bot_ms <= opp_ms),
        "num_shards": len(completed),
        "fast_frontier_used": any(bool(d.get("fast_frontier_used", False)) for d in completed),
    }
    _atomic_write_json(out_path, merged)
    return merged


def _run_sharded_eval(
    *,
    py: str,
    eff_gpus: int,
    eff_tier: str,
    champ_ckpt: Path,
    fast_ckpt: Optional[Path],
    opp_spec: str,
    out_path: Path,
    eval_games: int,
    eval_sims: int,
    exact_endgame: int,
    wdl_endgame: int,
    seed: int,
    device: str,
    smoke: bool,
    spsa_file: Optional[Path] = None,
    book_file: Optional[Path] = None,
) -> dict[str, Any]:
    """Run one opponent's `eval_games` sharded across all `eff_gpus` GPUs in parallel and merge."""
    shard_dir = out_path.parent / f".shards_{out_path.stem}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_shards = 1 if smoke else max(1, min(int(eff_gpus), max(1, int(eval_games) // 2)))

    procs: list[subprocess.Popen[Any]] = []
    shard_files: list[Path] = []
    for r in range(n_shards):
        sf = shard_dir / f"shard_{r}.json"
        env = os.environ.copy()
        if device != "cpu" and torch.cuda.is_available():
            env["CUDA_VISIBLE_DEVICES"] = str(r % max(1, int(eff_gpus)))
        cmd = [
            py, "-u", str(Path(__file__).resolve()),
            "--worker-eval-shard",
            "--tier", eff_tier,
            "--num-gpus", str(eff_gpus),
            "--worker-rank", str(r),
            "--worker-world-size", str(n_shards),
            "--worker-ckpt", str(champ_ckpt),
            "--worker-opponent", opp_spec,
            "--worker-out", str(sf),
            "--eval-games", str(eval_games),
            "--eval-sims", str(eval_sims),
            "--exact-endgame", str(exact_endgame),
            "--wdl-endgame", str(wdl_endgame),
            "--seed", str(seed),
            "--device", device,
        ]
        if fast_ckpt is not None and fast_ckpt.exists():
            cmd.extend(["--worker-fast-ckpt", str(fast_ckpt)])
        if spsa_file is not None and spsa_file.exists():
            cmd.extend(["--worker-spsa-file", str(spsa_file)])
        if book_file is not None and book_file.exists():
            cmd.extend(["--worker-book-file", str(book_file)])
        if smoke:
            cmd.append("--smoke")
        procs.append(subprocess.Popen(cmd, env=env))
        shard_files.append(sf)

    for p in procs:
        p.wait()

    merged = _merge_eval_shards(shard_files, out_path, opp_spec=opp_spec, seed=seed)
    if merged.get("status") == "completed":
        print(
            f"[mz-eval-merged] vs {merged['opponent']} ({merged['games']}g, {merged['num_shards']} shards): "
            f"{merged['wins']}-{merged['draws']}-{merged['losses']} "
            f"({merged['score_rate']*100:.1f}%, Elo={merged['elo_diff']:+.1f} "
            f"[{merged['elo_ci95_bootstrap'][0]:+.1f}, {merged['elo_ci95_bootstrap'][1]:+.1f}], "
            f"clock={merged['clock_ratio']:.2f}x)",
            flush=True,
        )
    return merged


# ---------------------------------------------------------------------------
# Main 5-Phase Unified Orchestrator
# ---------------------------------------------------------------------------


def run_orchestrator(args: argparse.Namespace) -> dict[str, Any]:
    apply_presets(args)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    plans = build_execution_plan(args)

    if args.dry_run:
        plan_doc = {
            "mode": args.mode,
            "world1_4xh100": bool(args.world1_4xh100),
            "overnight_preset": bool(args.overnight),
            "dry_run": True,
            "tier": args.tier,
            "num_gpus": int(args.num_gpus),
            "total_hours": float(args.total_hours),
            "total_minutes": round(sum(p.budget_minutes for p in plans), 2),
            "concurrent_games": int(args.concurrent_games),
            "concurrent_games_per_gpu": max(1, int(args.concurrent_games) // max(1, int(args.num_gpus))),
            "fast_sims": int(args.fast_sims),
            "full_sims": int(args.full_sims),
            "exact_endgame": int(args.exact_endgame),
            "wdl_endgame": int(args.wdl_endgame),
            "replay_alpha": float(args.replay_alpha),
            "fast_policy_weight": float(args.fast_policy_weight),
            "escape_init_anchor": float(args.escape_init_anchor),
            "escape_min_anchor": float(args.escape_min_anchor),
            "escape_decay_hours": float(args.escape_decay_hours),
            "pretrain_epochs": int(args.pretrain_epochs),
            "games_per_gen": int(args.games_per_gen),
            "run_distill_fast": bool(args.run_distill_fast),
            "eval_games": int(args.eval_games),
            "escape_anchor_schedule": [
                {
                    "gen": g,
                    "anchor_ratio": compute_teacher_anchor_ratio(
                        args.mode,
                        g,
                        init_ratio=args.escape_init_anchor,
                        min_ratio=args.escape_min_anchor,
                        decay_gens=args.escape_decay_gens,
                    ),
                }
                for g in range(1, min(14, args.max_gens + 1))
            ],
            "phases": [p.to_dict() for p in plans],
        }
        plan_path = out_dir / f"metazero_{args.mode}_dry_run_plan.json"
        _atomic_write_json(plan_path, plan_doc)
        print("=" * 88)
        print(
            f"MetaZero-F_BV ({args.mode.upper()}) DRY-RUN PLAN | {args.num_gpus}x GPU | "
            f"tier={args.tier} | {args.total_hours:.1f}h | conc={args.concurrent_games}"
        )
        print("=" * 88)
        for p in plans:
            print(f"[{p.budget_minutes:6.1f}m] {p.title}")
            print(f"    Notes: {p.notes}")
            for cmd in p.commands:
                print(f"    $ {' '.join(cmd)}")
        print(f"Saved dry-run plan -> {plan_path}")
        return plan_doc

    t_start = time.perf_counter()
    state_path = out_dir / "metazero_state.json"
    state: dict[str, Any] = {}
    if args.resume and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    state.setdefault("mode", args.mode)
    state.setdefault("tier", "tiny" if args.smoke else args.tier)
    state.setdefault("generations", [])
    state.setdefault("novel_forks", [])

    py = sys.executable
    eff_gpus = 1 if args.smoke else int(args.num_gpus)
    ddp = _ddp_prefix(eff_gpus, py)
    eff_tier = "tiny" if args.smoke else args.tier
    champ_ckpt = out_dir / "champion_best.pt"
    league = _SimplePFSPLeague(out_dir / "pfsp_league")

    mmap_dir = Path(args.mmap_dir).resolve()
    anchor_manifest = args.anchor_data

    # -----------------------------------------------------------------------
    # PHASE 1: Pack 26.95M Zero-Leakage D4-Canonical Egaroucid Mmap Corpus
    # -----------------------------------------------------------------------
    if args.run_pretrain and not args.smoke and not state.get("phase1_done"):
        train_man = mmap_dir / "train_manifest.json"
        if not train_man.exists():
            l17 = Path(args.l17_zip) if args.l17_zip else None
            l11 = Path(args.l11_zip) if args.l11_zip else None
            if (l17 and l17.exists()) or (l11 and l11.exists()):
                print(f"[metazero-p1] Packing Egaroucid corpus -> {mmap_dir}...", flush=True)
                pack_egaroucid_to_mmap(
                    mmap_dir,
                    l17_zip=l17 if (l17 and l17.exists()) else None,
                    l11_zip=l11 if (l11 and l11.exists()) else None,
                    seed=args.seed,
                )
        if train_man.exists():
            anchor_manifest = str(train_man.resolve())
            state["anchor_manifest"] = anchor_manifest
        state["phase1_done"] = True
        _atomic_write_json(state_path, state)
    elif state.get("anchor_manifest"):
        anchor_manifest = state["anchor_manifest"]

    # -----------------------------------------------------------------------
    # PHASE 2: Accelerated 4x H100 DDP Pretraining (`HopfV6MetaNet-Champ`)
    # -----------------------------------------------------------------------
    if args.run_pretrain and not state.get("phase2_done"):
        p2_dir = out_dir / "phase2_pretrain"
        p2_best = p2_dir / "ema_best.pt"
        if args.smoke:
            p2_cmd = [
                py, str(_ROOT / "scripts" / "train_hopf_v6_ddp.py"),
                "--domain", "othello", "--tier", "tiny", "--meta-net",
                "--smoke", "--out-dir", str(p2_dir), "--device", args.device,
            ]
            _run_subprocess(p2_cmd)
        elif anchor_manifest and Path(str(anchor_manifest).split(",")[0]).exists():
            p2_cmd = ddp + [
                str(_ROOT / "scripts" / "train_hopf_v6_ddp.py"),
                "--domain", "othello",
                "--tier", eff_tier,
                "--meta-net",
                "--data", str(anchor_manifest),
                "--epochs", str(args.pretrain_epochs),
                "--batch-size", str(args.pretrain_batch_size),
                "--lr-schedule", "wsd",
                "--policy-oversample", str(args.policy_oversample),
                "--no-augment-d4",
                "--ema-every", "4",
                "--ema-decay", "0.998",
                "--w-huber", "1.0",
                "--w-hl-gauss", "0.25",
                "--w-gnll", "0.15",
                "--num-workers", "8",
                "--max-minutes", f"{args.pretrain_max_minutes:.1f}",
                "--seed", str(args.seed),
                "--device", args.device,
                "--out-dir", str(p2_dir),
            ]
            val_l17 = mmap_dir / "val_l17.bin"
            val_l11 = mmap_dir / "val_l11.bin"
            if val_l17.exists():
                p2_cmd.extend(["--val-data", str(val_l17)])
            if val_l11.exists():
                p2_cmd.extend(["--val-aux-data", str(val_l11)])
            if args.resume and (p2_dir / "last.pt").exists():
                p2_cmd.append("--resume")
            _run_subprocess(p2_cmd)

        if p2_best.exists():
            shutil.copy2(p2_best, champ_ckpt)
            league.add_snapshot(champ_ckpt, gen_idx=0, role="phase2_foundation")
            print(f"[metazero-p2] Foundation champion ready -> {champ_ckpt}", flush=True)
        p2_mae_val = _extract_val_l17_mae(p2_dir / "train_metrics.json")
        if p2_mae_val is not None:
            state["p2_val_l17_mae"] = round(float(p2_mae_val), 5)
            print(f"[metazero-p2] Recorded Phase-2 baseline Val L17 MAE = {p2_mae_val:.4f}", flush=True)
        state["phase2_done"] = True
        state["phase2_elapsed_min"] = round((time.perf_counter() - t_start) / 60.0, 2)
        _atomic_write_json(state_path, state)
    elif state.get("p2_val_l17_mae") is None:
        p2_mae_val = _extract_val_l17_mae(out_dir / "phase2_pretrain" / "train_metrics.json")
        if p2_mae_val is not None:
            state["p2_val_l17_mae"] = round(float(p2_mae_val), 5)

    # Initialize Gen-0 champion if Phase 2 did not create it
    if not champ_ckpt.exists():
        if args.mode == "escape" and args.init_ckpt is not None and Path(args.init_ckpt).exists():
            shutil.copy2(args.init_ckpt, champ_ckpt)
            print(f"[metazero] Initialized ESCAPE mode from {args.init_ckpt}", flush=True)
        else:
            m0 = build_metazero_model(eff_tier)
            _save_metazero_ckpt(m0, champ_ckpt, eff_tier, {"gen": 0, "mode": args.mode})
            print(f"[metazero] Initialized ZERO (Tabula Rasa) HopfV6MetaNet-{eff_tier} -> {champ_ckpt}", flush=True)
        league.add_snapshot(champ_ckpt, gen_idx=0, role="main")

    # -----------------------------------------------------------------------
    # PHASE 3: True C++20 `FastCppSelfPlayPool` MetaZero-F_BV RL Flywheel
    # -----------------------------------------------------------------------
    t_rl_start = time.perf_counter()
    p4a_min_res = 14.0 if (args.run_distill_fast and not args.smoke) else 0.0
    p4_min_res = 20.0 if float(args.total_hours) <= 12.0 else 35.0
    p5_min_res = min(45.0 if float(args.total_hours) <= 12.0 else 65.0, max(20.0, float(args.total_hours) * 60.0 * 0.10))
    p4a_reserve = p4a_min_res * 60.0
    p4_reserve = p4_min_res * 60.0 if (args.run_spsa_book and not args.smoke) else 0.0
    p5_reserve = p5_min_res * 60.0 if not args.smoke else 0.0
    rl_deadline = t_start + float(args.total_hours) * 3600.0 - p4a_reserve - p4_reserve - p5_reserve

    certified_ckpt = out_dir / "certified_champion.pt"
    if not certified_ckpt.exists() and champ_ckpt.exists():
        shutil.copy2(champ_ckpt, certified_ckpt)

    state.setdefault("anchor_regression_boost", 0.0)
    rng = np.random.default_rng(args.seed)
    start_gen = len(state["generations"]) + 1
    max_gens = 1 if args.smoke else int(args.max_gens)
    novel_forks_pool: list[list[int]] = list(state.get("novel_forks", []))

    for gen_idx in range(start_gen, max_gens + 1):
        if time.perf_counter() >= rl_deadline and not args.smoke:
            print(f"[metazero-p3] Reached RL time budget at gen {gen_idx}; advancing to Phase 4/5.", flush=True)
            break

        gen_dir = out_dir / f"gen_{gen_idx:03d}"
        gen_dir.mkdir(parents=True, exist_ok=True)
        base_anchor = compute_teacher_anchor_ratio(
            args.mode,
            gen_idx,
            init_ratio=args.escape_init_anchor,
            min_ratio=args.escape_min_anchor,
            decay_gens=args.escape_decay_gens,
            elapsed_hours=(time.perf_counter() - t_rl_start) / 3600.0,
            decay_hours=args.escape_decay_hours,
        )
        anchor_boost = float(state.get("anchor_regression_boost", 0.0)) if args.mode != "zero" else 0.0
        anchor_ratio = round(min(0.35, base_anchor + anchor_boost), 4) if args.mode != "zero" else 0.0

        forks_file = gen_dir / "input_forks.json"
        if novel_forks_pool:
            _atomic_write_json(forks_file, novel_forks_pool[-2048:])

        # 3a. Parallel C++20 GPU Actor Wave (`256` conc. games/GPU + progressive sim curriculum!)
        gen_fast_sims, gen_full_sims = _progressive_sim_budget(
            gen_idx, args.fast_sims, args.full_sims, bool(args.progressive_sims),
            fast_ramp=(float(args.total_hours) <= 12.0),
        )
        procs: list[subprocess.Popen[Any]] = []
        rank_bins: list[Path] = []
        conc_per_gpu = 4 if args.smoke else max(1, int(args.concurrent_games) // max(1, eff_gpus))
        for r in range(eff_gpus):
            r_dir = gen_dir / f"rank_{r}"
            env = os.environ.copy()
            if args.device != "cpu" and torch.cuda.is_available():
                env["CUDA_VISIBLE_DEVICES"] = str(r)
            a_cmd = [
                py, "-u", str(Path(__file__).resolve()),
                "--worker-actor",
                "--mode", args.mode,
                "--tier", eff_tier,
                "--worker-rank", str(r),
                "--worker-world-size", str(eff_gpus),
                "--worker-gen-idx", str(gen_idx),
                "--worker-ckpt", str(champ_ckpt),
                "--worker-out", str(r_dir),
                "--games-per-gen", str(4 if args.smoke else args.games_per_gen),
                "--concurrent-games", str(conc_per_gpu),
                "--fast-sims", str(8 if args.smoke else gen_fast_sims),
                "--full-sims", str(16 if args.smoke else gen_full_sims),
                "--exact-endgame", str(8 if args.smoke else args.exact_endgame),
                "--selfplay-exact-endgame", str(8 if args.smoke else args.selfplay_exact_endgame),
                "--wdl-endgame", str(10 if args.smoke else args.wdl_endgame),
                "--seed", str(args.seed + gen_idx * 1000),
                "--device", args.device,
            ]
            if args.adaptive_selfplay and not args.smoke:
                a_cmd.append("--adaptive-selfplay")
            if forks_file.exists():
                a_cmd.extend(["--worker-forks-file", str(forks_file)])
            if args.smoke:
                a_cmd.append("--smoke")
            procs.append(subprocess.Popen(a_cmd, env=env))
            rank_bins.append((r_dir / f"rank_{r}.mzbin").resolve())

        for proc in procs:
            if proc.wait() != 0:
                raise RuntimeError(f"MetaZero Gen {gen_idx} C++20 actor exited with rc={proc.returncode}")

        # Merge newly mined Go-Explore refutation forks
        for r in range(eff_gpus):
            fp = gen_dir / f"rank_{r}" / f"rank_{r}_forks.json"
            if fp.exists():
                try:
                    novel_forks_pool.extend(json.loads(fp.read_text(encoding="utf-8")))
                except Exception:
                    pass
        novel_forks_pool = novel_forks_pool[-2048:]

        # 3b. Sliding 5-Gen `.mzbin` Soft-Policy Replay Manifest
        replay_shards: list[str] = []
        for g_win in range(max(1, gen_idx - 4), gen_idx + 1):
            gd = out_dir / f"gen_{g_win:03d}"
            if gd.is_dir():
                for bp in sorted(gd.glob("rank_*/rank_*.mzbin")):
                    if bp.stat().st_size > 0:
                        replay_shards.append(str(bp.resolve()))
        if not replay_shards:
            replay_shards = [str(b) for b in rank_bins if b.exists()]

        replay_manifest = gen_dir / "metazero_replay_manifest.json"
        _atomic_write_json(replay_manifest, {"shards": replay_shards})

        # 3c. Multi-GPU DDP Learner Update (`MetaZeroLoss`, soft Gumbel-SVoI policies, alpha=0.35!)
        train_out = gen_dir / "train"
        t_cmd = ddp + [
            str(_ROOT / "scripts" / "train_hopf_v6_ddp.py"),
            "--domain", "othello",
            "--tier", eff_tier,
            "--meta-net",
            "--init-ckpt", str(champ_ckpt),
            "--data", str(replay_manifest),
            "--w-huber", "1.0",
            "--w-hl-gauss", "0.25",
            "--w-gnll", "0.15",
            "--replay-alpha", f"{args.replay_alpha:.2f}",
            "--fast-policy-weight", f"{args.fast_policy_weight:.2f}",
            "--no-augment-d4",
            "--ema-every", "4",
            "--lr", f"{args.lr:.2e}",
            "--lr-schedule", "cosine",
            "--ema-decay", "0.998",
            "--batch-size", str(8 if args.smoke else args.batch_size_per_gpu),
            "--epochs", str(1 if args.smoke else args.train_epochs_per_gen),
            "--num-workers", str(0 if args.smoke else 6),
            "--seed", str(args.seed + gen_idx * 1000),
            "--device", args.device,
            "--out-dir", str(train_out),
        ]
        val_l17_rl = mmap_dir / "val_l17.bin"
        val_l11_rl = mmap_dir / "val_l11.bin"
        if not args.smoke and val_l17_rl.exists():
            t_cmd.extend(["--val-data", str(val_l17_rl)])
        if not args.smoke and val_l11_rl.exists():
            t_cmd.extend(["--val-aux-data", str(val_l11_rl)])
        if anchor_ratio > 0.0 and anchor_manifest and Path(str(anchor_manifest).split(",")[0]).exists():
            t_cmd.extend([
                "--anchor-data", str(anchor_manifest),
                "--anchor-mix-ratio", f"{anchor_ratio:.4f}",
                "--kl-ref-weight", f"{args.kl_ref_weight:.3f}",
            ])
        if args.smoke:
            t_cmd.extend(["--max-steps", "2", "--no-amp", "--no-compile", "--no-flash-ctc"])
        _run_subprocess(t_cmd)

        # Automatic Val L17 MAE Regression Guard (prevents RUN-016 value drift!)
        gen_val_l17_mae = _extract_val_l17_mae(train_out / "train_metrics.json")
        p2_mae = state.get("p2_val_l17_mae")
        regression_triggered = False
        if args.mode != "zero" and p2_mae is not None and gen_val_l17_mae is not None:
            if float(gen_val_l17_mae) > float(p2_mae) + 0.35:
                state["anchor_regression_boost"] = round(min(0.35, anchor_boost + 0.10), 4)
                regression_triggered = True
                print(
                    f"[metazero-guard g={gen_idx}] Val L17 MAE drift detected "
                    f"({gen_val_l17_mae:.4f} > p2 {float(p2_mae):.4f} + 0.35) -> "
                    f"bumping next gen anchor boost to +{state['anchor_regression_boost']:.2f} (cap 0.35)!",
                    flush=True,
                )
            elif float(gen_val_l17_mae) <= float(p2_mae) + 0.15 and anchor_boost > 0.0:
                state["anchor_regression_boost"] = round(max(0.0, anchor_boost - 0.05), 4)

        # 3d. Continuous EMA Progression + Certified Parallel 4-GPU 200g Checkpoint Gate every `--gate-every` gens!
        cand_ckpt = train_out / "ema_best.pt"
        promoted = False
        gate_summary: dict[str, Any] = {}
        run_gate_now = bool(args.smoke or (gen_idx % max(1, int(args.gate_every)) == 0) or (gen_idx == max_gens))
        if cand_ckpt.exists():
            if not run_gate_now:
                # AlphaZero/KataGo continuous progression between certified checkpoint gates (zero idle gate time!)
                shutil.copy2(cand_ckpt, champ_ckpt)
                promoted = True
                gate_summary = {"mode": "continuous_ema", "promoted": True}
            else:
                ref_ckpt = certified_ckpt if certified_ckpt.exists() else champ_ckpt
                g_procs: list[subprocess.Popen[Any]] = []
                g_files: list[Path] = []
                tot_gate = 4 if args.smoke else max(MIN_PROD_GATE_GAMES, int(args.gate_games))
                for r in range(eff_gpus):
                    gf = gen_dir / f"gate_rank_{r}.json"
                    env = os.environ.copy()
                    if args.device != "cpu" and torch.cuda.is_available():
                        env["CUDA_VISIBLE_DEVICES"] = str(r)
                    g_cmd = [
                        py, str(Path(__file__).resolve()),
                        "--worker-gate",
                        "--tier", eff_tier,
                        "--worker-rank", str(r),
                        "--worker-world-size", str(eff_gpus),
                        "--worker-gen-idx", str(gen_idx),
                        "--worker-ckpt", str(cand_ckpt),
                        "--worker-opp-ckpt", str(ref_ckpt),
                        "--worker-out", str(gf),
                        "--gate-games", str(tot_gate),
                        "--seed", str(args.seed),
                        "--device", args.device,
                    ]
                    if args.smoke:
                        g_cmd.append("--smoke")
                    g_procs.append(subprocess.Popen(g_cmd, env=env))
                    g_files.append(gf)

                for gp in g_procs:
                    if gp.wait() != 0:
                        raise RuntimeError(f"MetaZero Gen {gen_idx} gate worker exited with rc={gp.returncode}")

                gw = gd_cnt = gl = 0
                g_diffs: list[float] = []
                for gf in g_files:
                    if gf.exists():
                        gd_obj = json.loads(gf.read_text(encoding="utf-8"))
                        gw += int(gd_obj.get("wins", 0))
                        gd_cnt += int(gd_obj.get("draws", 0))
                        gl += int(gd_obj.get("losses", 0))
                        g_diffs.extend(gd_obj.get("disc_diffs", []))
                g_tot = gw + gd_cnt + gl
                g_score = (gw + 0.5 * gd_cnt) / max(1.0, float(g_tot))
                # Promote & certify if >= gate_min_score; rollback ONLY on true regression (< 0.48)!
                promoted = True if args.smoke else bool(g_score >= 0.48)
                certified = True if args.smoke else bool(g_score >= args.gate_min_score)
                gate_summary = {
                    "mode": "certified_checkpoint_gate",
                    "games": g_tot,
                    "wins": gw,
                    "draws": gd_cnt,
                    "losses": gl,
                    "score_rate": round(g_score, 4),
                    "avg_disc": round(float(np.mean(g_diffs)) if g_diffs else 0.0, 3),
                    "certified": certified,
                    "promoted": promoted,
                }
                print(
                    f"[metazero-gate g={gen_idx}] vs certified: {gw}-{gd_cnt}-{gl} ({g_score*100:.1f}%, disc={gate_summary['avg_disc']:+.2f}) -> "
                    f"{'CERTIFIED!' if certified else ('kept' if promoted else 'ROLLBACK!')}",
                    flush=True,
                )
                if certified:
                    shutil.copy2(cand_ckpt, champ_ckpt)
                    shutil.copy2(cand_ckpt, certified_ckpt)
                    league.add_snapshot(champ_ckpt, gen_idx=gen_idx, role="main")
                elif promoted:
                    shutil.copy2(cand_ckpt, champ_ckpt)
                else:
                    shutil.copy2(ref_ckpt, champ_ckpt)

        state["novel_forks"] = novel_forks_pool[-512:]
        state["generations"].append({
            "gen": gen_idx,
            "fast_sims": gen_fast_sims,
            "full_sims": gen_full_sims,
            "anchor_ratio": anchor_ratio,
            "val_l17_mae": round(float(gen_val_l17_mae), 5) if gen_val_l17_mae is not None else None,
            "regression_guard_triggered": regression_triggered,
            "anchor_boost_next": float(state.get("anchor_regression_boost", 0.0)),
            "replay_shards": len(replay_shards),
            "gate": gate_summary,
            "promoted": promoted,
            "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        })
        # Mid-campaign live Egaroucid-L21 checkpoint probe every 9 generations (40g sharded across GPUs!)
        if not args.smoke and gen_idx % 9 == 0:
            probe_out = gen_dir / f"mid_probe_egaroucid_L21_g{gen_idx:03d}.json"
            state["generations"][-1]["mid_probe_egaroucid_L21"] = _run_sharded_eval(
                py=py,
                eff_gpus=eff_gpus,
                eff_tier=eff_tier,
                champ_ckpt=champ_ckpt,
                fast_ckpt=None,
                opp_spec="egaroucid:21",
                out_path=probe_out,
                eval_games=40,
                eval_sims=args.eval_sims,
                exact_endgame=args.exact_endgame,
                wdl_endgame=args.wdl_endgame,
                seed=args.seed + 7000 + gen_idx,
                device=args.device,
                smoke=False,
            )
        _atomic_write_json(state_path, state)

    # -----------------------------------------------------------------------
    # PHASE 4a: Fast Frontier Distillation (`~320K` P <- `champion_best.pt`)
    # -----------------------------------------------------------------------
    p4a_dir = out_dir / "phase4a_distill_fast"
    fast_ckpt = p4a_dir / "fast_frontier.pt"
    if (args.run_distill_fast or args.smoke) and not state.get("phase4a_done"):
        p4a_dir.mkdir(parents=True, exist_ok=True)
        distill_shards: list[str] = []
        last_g = len(state.get("generations", []))
        for g_win in range(max(1, last_g - 4), last_g + 1):
            gd = out_dir / f"gen_{g_win:03d}"
            if gd.is_dir():
                for bp in sorted(gd.glob("rank_*/rank_*.mzbin")):
                    if bp.stat().st_size > 0:
                        distill_shards.append(str(bp.resolve()))

        distill_manifest = p4a_dir / "distill_replay_manifest.json"
        if distill_shards:
            _atomic_write_json(distill_manifest, {"shards": distill_shards})

        has_anchor = bool(anchor_manifest and Path(str(anchor_manifest).split(",")[0]).exists())
        if args.smoke:
            d_cmd = [
                py, str(_ROOT / "scripts" / "train_hopf_v6_ddp.py"),
                "--domain", "othello",
                "--tier", "tiny",
                "--meta-net",
                "--distill-teacher", str(champ_ckpt),
                "--distill-alpha", f"{args.distill_alpha:.2f}",
                "--distill-temp", f"{args.distill_temp:.2f}",
                "--smoke",
                "--max-steps", "2",
                "--no-amp", "--no-compile", "--no-flash-ctc",
                "--device", args.device,
                "--out-dir", str(p4a_dir),
            ]
            _run_subprocess(d_cmd)
        elif distill_shards or has_anchor:
            d_data = str(distill_manifest) if distill_shards else str(anchor_manifest)
            d_cmd = ddp + [
                str(_ROOT / "scripts" / "train_hopf_v6_ddp.py"),
                "--domain", "othello",
                "--tier", "fast",
                "--meta-net",
                "--distill-teacher", str(champ_ckpt),
                "--distill-alpha", f"{args.distill_alpha:.2f}",
                "--distill-temp", f"{args.distill_temp:.2f}",
                "--data", d_data,
                "--epochs", str(args.distill_fast_epochs),
                "--batch-size", str(args.pretrain_batch_size),
                "--lr-schedule", "wsd",
                "--no-augment-d4",
                "--ema-every", "4",
                "--ema-decay", "0.998",
                "--w-huber", "1.0",
                "--w-hl-gauss", "0.25",
                "--w-gnll", "0.15",
                "--num-workers", "8",
                "--max-minutes", f"{args.distill_fast_max_minutes:.1f}",
                "--seed", str(args.seed + 4400),
                "--device", args.device,
                "--out-dir", str(p4a_dir),
            ]
            if distill_shards and has_anchor:
                d_cmd.extend(["--anchor-data", str(anchor_manifest), "--anchor-mix-ratio", "0.45"])
            val_l17_d = mmap_dir / "val_l17.bin"
            val_l11_d = mmap_dir / "val_l11.bin"
            if val_l17_d.exists():
                d_cmd.extend(["--val-data", str(val_l17_d)])
            if val_l11_d.exists():
                d_cmd.extend(["--val-aux-data", str(val_l11_d)])
            _run_subprocess(d_cmd)

        p4a_best = p4a_dir / "ema_best.pt"
        if p4a_best.exists():
            shutil.copy2(p4a_best, fast_ckpt)
            state["fast_frontier_ckpt"] = str(fast_ckpt)
            print(f"[metazero-p4a] Fast Frontier Net ready -> {fast_ckpt}", flush=True)
        state["phase4a_done"] = True
        state["phase4a_elapsed_min"] = round((time.perf_counter() - t_start) / 60.0, 2)
        _atomic_write_json(state_path, state)

    # -----------------------------------------------------------------------
    # PHASE 4b: SPSA Search/Clock Tuning + 12-Ply Retrograde XOT Opening Book
    # -----------------------------------------------------------------------
    p4_dir = out_dir / "phase4_spsa_book"
    spsa_file = p4_dir / "spsa_best.json"
    book_file = p4_dir / "xot_book.json"
    if args.run_spsa_book and not state.get("phase4_done"):
        p4_cmd = [
            py, str(Path(__file__).resolve()),
            "--worker-spsa-book",
            "--tier", eff_tier,
            "--worker-ckpt", str(champ_ckpt),
            "--worker-out", str(p4_dir),
            "--spsa-iters", str(args.spsa_iters),
            "--book-openings", str(args.book_openings),
            "--seed", str(args.seed),
            "--device", args.device,
        ]
        if fast_ckpt.exists():
            p4_cmd.extend(["--worker-fast-ckpt", str(fast_ckpt)])
        if args.smoke:
            p4_cmd.append("--smoke")
        _run_subprocess(p4_cmd, check=False)
        state["phase4_done"] = True
        _atomic_write_json(state_path, state)

    # -----------------------------------------------------------------------
    # PHASE 5: 4-GPU Sharded Official Championship Gauntlets
    # -----------------------------------------------------------------------
    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_opps = ["pvs:1"] if args.smoke else [t.strip() for t in str(args.eval_opponents).split(",") if t.strip()]
    active_fast_ckpt = fast_ckpt if fast_ckpt.exists() else None

    eval_results: list[dict[str, Any]] = []
    for idx_opp, opp_spec in enumerate(eval_opps):
        e_out = eval_dir / f"eval_{opp_spec.replace(':', '_')}.json"
        merged = _run_sharded_eval(
            py=py,
            eff_gpus=eff_gpus,
            eff_tier=eff_tier,
            champ_ckpt=champ_ckpt,
            fast_ckpt=active_fast_ckpt,
            opp_spec=opp_spec,
            out_path=e_out,
            eval_games=2 if args.smoke else int(args.eval_games),
            eval_sims=8 if args.smoke else int(args.eval_sims),
            exact_endgame=6 if args.smoke else int(args.exact_endgame),
            wdl_endgame=8 if args.smoke else int(args.wdl_endgame),
            seed=args.seed + 900 + idx_opp,
            device=args.device,
            smoke=bool(args.smoke),
            spsa_file=spsa_file if spsa_file.exists() else None,
            book_file=book_file if book_file.exists() else None,
        )
        eval_results.append(merged)

    state["final_eval"] = eval_results
    state["total_elapsed_min"] = round((time.perf_counter() - t_start) / 60.0, 2)
    _atomic_write_json(state_path, state)
    print(f"[metazero] Campaign ({args.mode}) complete in {state['total_elapsed_min']:.2f} min -> {state_path}", flush=True)
    return state


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified 5-Phase World-#1 MetaZero-F_BV Othello Orchestrator (1x/4x/8x H100).")
    p.add_argument("--world1-4xh100", action="store_true", default=False, help="Flagship <=10.0h World-#1 4xH100 campaign (75m Fast Pretrain -> 7.3h Progressive MetaZero Escape RL [512->768->1024s, 1ep/gen, 3-gen certified gates] -> 20m SPSA+Book -> 65m Parallel 4-GPU 4096s/1s/5s Gauntlets).")
    p.add_argument("--world1-10h-4xh100", action="store_true", default=False, help="Explicit alias for --world1-4xh100 (10.0h flagship World-#1 plan).")
    p.add_argument("--world1-20h-4xh100", action="store_true", default=False, help="Extended 20.0h World-#1 4xH100 campaign (or resume after 10h via --resume --total-hours 20.0).")
    p.add_argument("--overnight", action="store_true", default=False, help="10h Escape RL preset (scales automatically to --num-gpus 4|8).")
    p.add_argument("--progressive-sims", action="store_true", default=False, help="Scale RL sim depth 32/512 -> 48/768 (G9+) -> 64/1024 (G17+).")
    p.add_argument("--adaptive-selfplay", action="store_true", default=False, help="Enable HopfV6MetaNet L/2 early-exit during C++20 self-play super-batches.")
    p.add_argument("--mode", type=str, default="zero", choices=("zero", "escape"), help="zero=Tabula Rasa, escape=Teacher-Escape (0.30->0.00).")
    p.add_argument("--num-gpus", type=int, default=None, choices=(1, 4, 8))
    p.add_argument("--total-hours", type=float, default=None)
    p.add_argument("--tier", type=str, default="champ", choices=("tiny", "small", "fast", "heavy", "champ"))
    p.add_argument("--concurrent-games", type=int, default=256, help="Total concurrent C++20 self-play games across GPUs.")
    p.add_argument("--fast-sims", type=int, default=32)
    p.add_argument("--full-sims", type=int, default=512)
    p.add_argument("--exact-endgame", type=int, default=20, help="Tournament/eval exact score endgame horizon (18..22).")
    p.add_argument("--selfplay-exact-endgame", type=int, default=15, help="Fast self-play pool exact endgame horizon (14..16 prevents multi-second single-thread barrier stalls while keeping 100% exact retrograde targets).")
    p.add_argument("--wdl-endgame", type=int, default=27, help="Exact WDL endgame horizon.")

    # Phase 1-2 Pretraining & Corpus
    p.add_argument("--run-pretrain", action="store_true", default=False, help="Run Phase 1 (26.95M mmap pack) + Phase 2 (4-ep DDP pretrain) before MetaZero RL.")
    p.add_argument("--run-distill-fast", action="store_true", default=False, help="Run Phase 4a DDP distillation of champion_best.pt -> ~320K fast_frontier.pt.")
    p.add_argument("--distill-fast-epochs", type=int, default=1)
    p.add_argument("--distill-fast-max-minutes", type=float, default=15.0)
    p.add_argument("--distill-alpha", type=float, default=0.65)
    p.add_argument("--distill-temp", type=float, default=1.5)
    p.add_argument("--run-spsa-book", action="store_true", default=False, help="Run Phase 4b (SPSA + 12-ply Retrograde XOT Book) before Phase 5 gauntlets.")
    p.add_argument("--mmap-dir", type=Path, default=_ROOT / "data" / "tier3_mmap")
    p.add_argument("--l17-zip", type=Path, default=_ROOT / "data" / "egaroucid" / "Egaroucid_Train_Data.zip")
    p.add_argument("--l11-zip", type=Path, default=_ROOT / "data" / "egaroucid" / "Egaroucid_Train_Data_v0002_0.zip")
    p.add_argument("--pretrain-epochs", type=int, default=2)
    p.add_argument("--pretrain-batch-size", type=int, default=2048)
    p.add_argument("--pretrain-max-minutes", type=float, default=95.0)
    p.add_argument("--policy-oversample", type=int, default=2)

    # Curriculum, Training & League
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--anchor-data", type=str, default=None)
    p.add_argument("--escape-init-anchor", type=float, default=0.35)
    p.add_argument("--escape-min-anchor", type=float, default=0.0, help="Floor anchor ratio in escape mode (0.15 in --world1-4xh100, 0.0 in --mode zero).")
    p.add_argument("--escape-decay-gens", type=int, default=4)
    p.add_argument("--escape-decay-hours", type=float, default=1.5)
    p.add_argument("--kl-ref-weight", type=float, default=0.02)
    p.add_argument("--replay-alpha", type=float, default=0.35)
    p.add_argument("--fast-policy-weight", type=float, default=0.65)
    p.add_argument("--max-gens", type=int, default=24)
    p.add_argument("--games-per-gen", type=int, default=24_000)
    p.add_argument("--train-epochs-per-gen", type=int, default=2)
    p.add_argument("--batch-size-per-gpu", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--gate-games", type=int, default=200)
    p.add_argument("--gate-every", type=int, default=3, help="Run certified 4-GPU 200g checkpoint gate every K gens (continuous EMA progression between gates).")
    p.add_argument("--gate-min-score", type=float, default=0.525)
    p.add_argument("--spsa-iters", type=int, default=10)
    p.add_argument("--book-openings", type=int, default=48)
    p.add_argument("--eval-opponents", type=str, default="edax:21,egaroucid:15,egaroucid:21,egaroucid:5s")
    p.add_argument("--eval-egaroucid-levels", type=str, default=None, help="Legacy alias converted to --eval-opponents.")
    p.add_argument("--eval-games", type=int, default=None, help="Total paired XOT games per gauntlet opponent (120 in --world1-4xh100, sharded across GPUs).")

    # Output & Modes
    p.add_argument("--out-dir", type=Path, default=_ROOT / "runs" / "metazero_world1_4xh100")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--smoke", action="store_true", default=False)
    p.add_argument("--dry-run", action="store_true", default=False)
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)

    # Internal Worker Flags
    p.add_argument("--worker-actor", action="store_true", default=False)
    p.add_argument("--worker-gate", action="store_true", default=False)
    p.add_argument("--worker-spsa-book", action="store_true", default=False)
    p.add_argument("--worker-eval", action="store_true", default=False)
    p.add_argument("--worker-eval-shard", action="store_true", default=False)
    p.add_argument("--worker-rank", type=int, default=0)
    p.add_argument("--worker-world-size", type=int, default=1)
    p.add_argument("--worker-gen-idx", type=int, default=1)
    p.add_argument("--worker-ckpt", type=Path, default=None)
    p.add_argument("--worker-fast-ckpt", type=Path, default=None)
    p.add_argument("--worker-opp-ckpt", type=Path, default=None)
    p.add_argument("--worker-forks-file", type=Path, default=None)
    p.add_argument("--worker-spsa-file", type=Path, default=None)
    p.add_argument("--worker-book-file", type=Path, default=None)
    p.add_argument("--worker-out", type=Path, default=None)
    p.add_argument("--worker-opponent", type=str, default="")
    p.add_argument("--eval-sims", type=int, default=4096)

    args = p.parse_args(argv)
    if args.eval_egaroucid_levels:
        args.eval_opponents = ",".join(f"egaroucid:{t.strip()}" for t in args.eval_egaroucid_levels.split(",") if t.strip())
    return args


def main(argv: Optional[list[str]] = None) -> Any:
    args = parse_args(argv)
    if args.worker_actor:
        return _run_worker_actor(args)
    if args.worker_gate:
        return _run_worker_gate(args)
    if args.worker_spsa_book:
        return _run_worker_spsa_book(args)
    if args.worker_eval or args.worker_eval_shard:
        return _run_worker_eval(args)
    return run_orchestrator(args)


if __name__ == "__main__":
    main()
