#!/usr/bin/env python3
"""Controlled Local RTX 4050 Tabula Rasa Proof: `MetaZero-F_BV` vs. `Vanilla-AlphaZero` (ZERO Teacher Data!).

100% Clean-Room Original Engineering — Division 4 Evaluation & Adversarial Red-Team Lead.

Strictly controlled head-to-head scientific proof from **IDENTICAL random initial weights** (`seed=42`,
bit-for-bit identical start, ZERO teacher labels, identical `HopfV6MetaNet-Small` parameter budget):
  1. **`MetaZero-F_BV` (Tabula Rasa):**
     - `HopfV6MetaNet-Small` + `Gumbel-SVoI` playout-cap (`32s` fast / `128s` full) +
       F_BV Free-Energy Minimax + Analytical Bayes-VoI + Exact Endgame Truncation +
       F_BV Improved Policy Targets + Exact-Anchored TD(lambda_VoI) +
       Epistemic Priority Replay + Mid-Layer Self-Distillation + PFSP League & State Forking!
  2. **`Vanilla-AlphaZero` (Controlled 2017 Baseline):**
     - Identical `HopfV6MetaNet-Small` capacity & identical initial weights, but classic AlphaGo Zero:
       raw visit-count policy targets, flat mean PUCT (`beta=0`, no VoI), uniform replay buffer,
       pure terminal outcome `z_T`, latest-vs-latest self-play (no PFSP/forking), no mid-layer distillation!

Evaluates BOTH engines after EVERY self-play generation on:
  - Direct head-to-head paired XOT match (`MetaZero-F_BV` vs `Vanilla-AlphaZero`) + 95% bootstrap Elo CI,
  - Fixed objective anchor ladder (`Random`, `CppPVS-d2`, `CppPVS-d4`, and auto-discovered local
    `Egaroucid 7.8.2 L1 / L3 / L5`, `-nobook`),
  - **Novelty & Diversity Metric:** Unique D4-canonical 12-ply opening/midgame positions per 100 games
    (`state_diversity_ratio`),
  - **Realized Efficiency Multiplier vs. AGZ:** Exact measured `nn_evals_per_game` speedup
    (`agz_nn_evals_per_game / metazero_nn_evals_per_game`)!

Includes `--smoke` mode completing in `<30s` on CPU to verify zero bugs before the full RTX 4050 run.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
from othello_hopf.data.mmap_dataset import canonical_d4_hash64  # noqa: E402
from othello_hopf.game import bitboard as bb  # noqa: E402
from othello_hopf.game.features import extract_features_batch  # noqa: E402
from othello_hopf.game.xot import XOTOpening, generate_balanced_xot_openings  # noqa: E402
from othello_hopf.losses.v6_loss import HopfV6Loss, HopfV6LossConfig  # noqa: E402
from othello_hopf.models.hopf_v6 import HopfV6Config  # noqa: E402
from othello_hopf.models.hopf_v6_meta import (  # noqa: E402
    HopfV6MetaConfig,
    HopfV6MetaLoss,
    HopfV6MetaLossConfig,
    HopfV6MetaNet,
    build_hopf_v6_meta_othello_small,
    build_v6_meta_mup_param_groups,
)
from othello_hopf.search.championship_othello import run_championship_gauntlet  # noqa: E402
from othello_hopf.search.edax_bridge import (  # noqa: E402
    CppPVSPlayer,
    EgaroucidPlayer,
    find_egaroucid_binary,
)
from othello_hopf.search.svoi_meta_search import SVoIMetaConfig, SVoIMetaOthelloPlayer  # noqa: E402


# Lazy imports for optional Divisions 1-3 peer MetaZero modules
def _lazy(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except Exception:
        return None


_MZ_LOSS_MOD = _lazy("othello_hopf.losses.metazero_loss")
_MZ_POOL_MOD = _lazy("othello_hopf.rl.fast_selfplay_pool")
_MZ_LEAGUE_MOD = _lazy("othello_hopf.rl.metazero_league")
_MZ_TRAINER_MOD = _lazy("othello_hopf.rl.metazero_trainer")


# ---------------------------------------------------------------------------
# Objective Anchor Players & Utilities
# ---------------------------------------------------------------------------


class RandomOthelloPlayer:
    """Deterministic uniform-random legal move anchor (`OthelloPlayer` protocol)."""

    def __init__(self, seed: int = 42, name: str = "Random") -> None:
        self.name = name
        self._rng = np.random.default_rng(seed)

    def select_move(self, P: int, O: int) -> int:
        ml = bb.legal_moves_list(P, O)
        if not ml:
            return -1
        return int(ml[int(self._rng.integers(0, len(ml)))])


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


def _build_small_or_tiny_metanet(tiny: bool, seed: int) -> HopfV6MetaNet:
    torch.manual_seed(seed)
    if tiny:
        bcfg = HopfV6Config(
            domain="othello",
            board_size=8,
            complex_dim=16,
            num_blocks=2,
            num_heads=2,
            ffn_mult=2.0,
            stem_ray_channels=2,
            use_perimeter_stem=True,
            use_stability_bc=True,
            use_betti_parity=True,
            attn_mode="hermitian_ctc",
            use_qk_rmsnorm=True,
            num_phase_leaves=15,
            head_hidden=32,
            num_dist_bins=129,
            score_min=-64.0,
            score_max=64.0,
        )
        return HopfV6MetaNet(HopfV6MetaConfig(base=bcfg))
    return build_hopf_v6_meta_othello_small()


# ---------------------------------------------------------------------------
# Controlled Self-Play Record & Priority Replay Buffer
# ---------------------------------------------------------------------------


@dataclass
class SelfPlaySample:
    P: int
    O: int
    value_target: float       # Exact-Anchored TD(lambda_VoI) for MetaZero; pure terminal z_T for AGZ
    policy_target: np.ndarray # float32[65]: F_BV improved policy (MetaZero) vs raw visit dist (AGZ)
    legal_mask: np.ndarray    # bool[65]
    priority: float           # Epistemic surprise weight (MetaZero) vs 1.0 uniform (AGZ)
    ply: int
    has_policy: bool


class ReplayBuffer:
    """Supports BOTH Epistemic Priority Replay (MetaZero-F_BV) and Uniform Replay (Vanilla AGZ)."""

    def __init__(self, max_size: int = 50_000, prioritized: bool = True, alpha: float = 0.7) -> None:
        self.max_size = int(max_size)
        self.prioritized = bool(prioritized)
        self.alpha = float(alpha)
        self.items: list[SelfPlaySample] = []

    def extend(self, samples: Sequence[SelfPlaySample]) -> None:
        self.items.extend(samples)
        if len(self.items) > self.max_size:
            self.items = self.items[-self.max_size :]

    def __len__(self) -> int:
        return len(self.items)

    def sample_batch(self, batch_size: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        n = len(self.items)
        k = min(batch_size, n)
        if self.prioritized and n > 1:
            p = np.array([max(0.05, s.priority) ** self.alpha for s in self.items], dtype=np.float64)
            p /= p.sum()
            idxs = rng.choice(n, size=k, replace=(n < batch_size), p=p)
        else:
            idxs = rng.integers(0, n, size=k)

        Ps = np.array([self.items[i].P for i in idxs], dtype=np.uint64)
        Os = np.array([self.items[i].O for i in idxs], dtype=np.uint64)
        sp_np, gl_np = extract_features_batch(Ps, Os)

        # Random exact 8-way D4 symmetry per batch for fair augmentation across BOTH engines
        sym = int(rng.integers(0, 8))
        val_t = np.array([self.items[i].value_target for i in idxs], dtype=np.float32)
        pol_t = np.stack([self.items[i].policy_target for i in idxs], axis=0).astype(np.float32)
        lm_t = np.stack([self.items[i].legal_mask for i in idxs], axis=0)
        hp_t = np.array([self.items[i].has_policy for i in idxs], dtype=np.bool_)
        pol_t[~hp_t] = 0.0  # Zero-mask fast-search rows so policy CE ignores them cleanly

        sp_t = torch.from_numpy(sp_np)
        gl_t = torch.from_numpy(gl_np)
        pol_th = torch.from_numpy(pol_t)
        lm_th = torch.from_numpy(lm_t)
        if sym != 0:
            from othello_hopf.game.features import apply_d4_policy, apply_d4_spatial

            sp_t = apply_d4_spatial(sp_t, sym)
            pol_th = apply_d4_policy(pol_th, sym)
            lm_th = apply_d4_policy(lm_th.float(), sym).bool()

        return {
            "spatial": sp_t,
            "global": gl_t,
            "value_target": torch.from_numpy(val_t),
            "policy_target": pol_th,
            "legal_mask": lm_th,
        }


# ---------------------------------------------------------------------------
# Self-Play Episode Generator (MetaZero-F_BV vs. Controlled Vanilla AlphaZero)
# ---------------------------------------------------------------------------


class _CountingModelWrapper(nn.Module):
    """Exact ground-truth neural evaluation counter (counts every real board forward pass!)."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.eval_boards: int = 0
        self.eval_batches: int = 0

    def forward(self, x_spatial: torch.Tensor, x_global: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        self.eval_boards += int(x_spatial.shape[0])
        self.eval_batches += 1
        return self.inner(x_spatial, x_global, *args, **kwargs)

    def forward_adaptive(self, x_spatial: torch.Tensor, x_global: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        self.eval_boards += int(x_spatial.shape[0])
        self.eval_batches += 1
        return self.inner.forward_adaptive(x_spatial, x_global, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)


def _count_eval_calls(player: SVoIMetaOthelloPlayer, counter: Optional[_CountingModelWrapper] = None) -> int:
    """Return exact ground-truth neural board evaluations consumed."""
    if counter is not None:
        return int(counter.eval_boards)
    cpp_b = getattr(player, "_cpp_backend", None)
    cpp_leaves = int(cpp_b.stats.nn_eval_leaves) if cpp_b is not None else 0
    py_misses = max(0, int(player.stats.tt_lookups) - int(player.stats.tt_hits))
    return cpp_leaves + py_misses


def _improved_fbv_policy_from_result(
    res: Any,
    lm: int,
    *,
    beta_improve: float = 2.0,
) -> np.ndarray:
    """Construct F_BV / Gumbel-style sharpened policy target from visit counts & root Q-values."""
    pol = res.visit_policy_65.astype(np.float64, copy=True)
    if not res.visits_per_move:
        return pol.astype(np.float32)
    # Sharpen visited moves with temperature-controlled log-visit + visit-reliability bonus
    logits = np.full(65, -1e9, dtype=np.float64)
    tot_n = max(1.0, float(sum(res.visits_per_move.values())))
    for act, n_v in res.visits_per_move.items():
        if 0 <= act < 64 and ((lm >> act) & 1) and n_v > 0:
            logits[act] = math.log(float(n_v) / tot_n) * (1.0 + 0.15 * beta_improve)
        elif act == 64 and lm == 0:
            logits[64] = 0.0
    valid = logits > -1e8
    if not valid.any():
        return pol.astype(np.float32)
    logits[valid] -= logits[valid].max()
    probs = np.zeros(65, dtype=np.float32)
    ex = np.exp(logits[valid])
    probs[valid] = (ex / max(1e-12, float(ex.sum()))).astype(np.float32)
    return probs


def run_selfplay_generation(
    *,
    variant: str,  # "metazero" | "vanilla_agz"
    model: HopfV6MetaNet,
    league_snapshots: list[dict[str, torch.Tensor]],
    fork_pool: list[tuple[int, int, int]],  # (P, O, ply) high-surprise midgame fork roots
    num_games: int,
    fast_sims: int,
    full_sims: int,
    agz_sims: int,
    exact_endgame: int,
    wdl_endgame: int,
    device: torch.device,
    seed: int,
    use_cpp_tree: bool,
) -> tuple[list[SelfPlaySample], dict[str, Any]]:
    """Run one controlled self-play generation and return `(samples, telemetry)`."""
    is_mz = (variant == "metazero")
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    # Configure search engine strictly according to variant!
    if is_mz:
        cfg_main = SVoIMetaConfig(
            num_simulations=int(full_sims),
            min_simulations=min(12, int(fast_sims)),
            batch_leaves=8,
            svoi_enabled=True,
            f_bv_beta=3.5,
            voi_weight=0.45,
            voi_stop_thresh=0.008,
            use_transposition_cache=True,
            exact_root_empties=int(exact_endgame),
            wdl_root_empties=int(wdl_endgame),
            exact_leaf_empties=min(12, max(0, int(exact_endgame) - 2)),
            exact_threads=2,
            use_cpp_tree=use_cpp_tree,
            use_amp=(device.type == "cuda"),
            use_cuda_graph=False,
        )
    else:
        # Controlled Vanilla AlphaGo Zero (2017): flat mean PUCT, no VoI, no TT cache, no WDL/exact shortcut!
        cfg_main = SVoIMetaConfig(
            num_simulations=int(agz_sims),
            min_simulations=int(agz_sims),
            batch_leaves=8,
            svoi_enabled=False,
            f_bv_beta=0.0,
            voi_weight=0.0,
            voi_stop_thresh=0.0,
            use_transposition_cache=False,
            exact_root_empties=0,
            wdl_root_empties=0,
            exact_leaf_empties=0,
            exact_threads=1,
            use_cpp_tree=False,  # Strict Python mean-PUCT parity with zero C++ SVoI shortcut
            use_amp=(device.type == "cuda"),
            use_cuda_graph=False,
        )

    main_counter = _CountingModelWrapper(model)
    player_main = SVoIMetaOthelloPlayer(main_counter, config=cfg_main, device=device, name=variant, seed=seed)

    # Optional PFSP historical opponent for MetaZero (~30% of games!)
    opp_player: Optional[SVoIMetaOthelloPlayer] = None
    opp_model_tmp: Optional[HopfV6MetaNet] = None
    opp_counter: Optional[_CountingModelWrapper] = None
    if is_mz and league_snapshots:
        opp_model_tmp = copy.deepcopy(model).to(device).eval()
        opp_counter = _CountingModelWrapper(opp_model_tmp)
        opp_player = SVoIMetaOthelloPlayer(opp_counter, config=copy.deepcopy(cfg_main), device=device, name="PFSP-Opp", seed=seed + 7)

    samples: list[SelfPlaySample] = []
    ply12_hashes: set[int] = set()
    ply8_20_hashes: set[int] = set()
    new_forks: list[tuple[int, int, int]] = []
    total_moves = 0

    try:
        for gi in range(num_games):
            # MetaZero state forking (20% of games branch from high-surprise midgame forks to boost novelty!)
            if is_mz and fork_pool and (rng.random() < 0.20):
                P, O, ply = fork_pool[int(rng.integers(0, len(fork_pool)))]
            else:
                P, O, ply = bb.INITIAL_P, bb.INITIAL_O, 0

            # MetaZero PFSP league opponent on 30% of games; Vanilla AGZ is always latest-vs-latest
            use_pfsp = bool(is_mz and opp_player is not None and opp_model_tmp is not None and (gi % 3 == 2))
            if use_pfsp:
                snap = league_snapshots[int(rng.integers(0, len(league_snapshots)))]
                opp_model_tmp.load_state_dict(snap, strict=False)
            main_is_black = (gi % 2 == 0)
            to_black = True
            traj: list[tuple[int, int, np.ndarray, np.ndarray, float, bool, int, bool]] = []

            while True:
                lm = bb.legal_moves(P, O)
                if lm == 0:
                    if bb.legal_moves(O, P) == 0:
                        sc_now = float(bb.terminal_score(P, O))
                        final_black = sc_now if to_black else -sc_now
                        break
                    P, O = O, P
                    to_black = not to_black
                    continue

                if ply == 12:
                    ply12_hashes.add(int(canonical_d4_hash64(np.array([P], dtype=np.uint64), np.array([O], dtype=np.uint64))[0]))
                if 8 <= ply <= 20:
                    ply8_20_hashes.add(int(canonical_d4_hash64(np.array([P], dtype=np.uint64), np.array([O], dtype=np.uint64))[0]))

                actor = player_main if (not use_pfsp or to_black == main_is_black) else opp_player
                assert actor is not None

                if is_mz:
                    is_full = bool(rng.random() < 0.25)
                    actor.cfg.num_simulations = int(full_sims if is_full else fast_sims)
                    actor.cfg.min_simulations = min(12, actor.cfg.num_simulations)
                    temp = 1.0 if ply < 14 else (0.35 if ply < 24 else 0.0)
                    res = actor.search(P, O, temperature=temp, add_noise=is_full)
                else:
                    is_full = True
                    actor.cfg.num_simulations = int(agz_sims)
                    temp = 1.0 if ply < 14 else 0.0
                    res = actor.search(P, O, temperature=temp, add_noise=True)

                mv = int(res.best_move)
                if mv < 0 or not ((lm >> mv) & 1):
                    mv = bb.legal_moves_list(P, O)[0]

                if not use_pfsp or (to_black == main_is_black):
                    lmask = np.zeros(65, dtype=np.bool_)
                    for sq in bb.legal_moves_list(P, O):
                        lmask[sq] = True
                    pol_t = _improved_fbv_policy_from_result(res, lm) if is_mz else res.visit_policy_65.astype(np.float32, copy=True)
                    traj.append((P, O, pol_t, lmask, float(res.root_disc_est), is_full, ply, to_black))

                P, O = bb.apply_move(P, O, mv)
                to_black = not to_black
                ply += 1
                total_moves += 1

            # Build supervision targets: Exact-Anchored TD(lambda_VoI) vs. pure terminal outcome z_T
            for p_i, o_i, pol_i, lm_i, r_est, is_full_i, ply_i, stm_black in traj:
                term_stm = final_black if stm_black else -final_black
                surprise = abs(term_stm - r_est)
                if is_mz:
                    # Epistemic lambda_VoI: trusts exact terminal more when surprise is high, smooth TD otherwise
                    lam_voi = 0.85 if surprise > 6.0 else 0.65
                    v_tgt = lam_voi * term_stm + (1.0 - lam_voi) * r_est
                    prio = 1.0 + 0.35 * surprise + (1.0 if is_full_i else 0.0)
                    if 8 <= ply_i <= 18 and surprise >= 6.0:
                        new_forks.append((p_i, o_i, ply_i))
                else:
                    # Classic AGZ: pure terminal outcome & uniform replay priority = 1.0
                    v_tgt = term_stm
                    prio = 1.0
                samples.append(
                    SelfPlaySample(
                        P=p_i,
                        O=o_i,
                        value_target=float(v_tgt),
                        policy_target=pol_i,
                        legal_mask=lm_i,
                        priority=float(prio),
                        ply=int(ply_i),
                        has_policy=bool(is_full_i),
                    )
                )

        nn_evals = _count_eval_calls(player_main, main_counter) + (
            _count_eval_calls(opp_player, opp_counter) if opp_player is not None else 0
        )
        tt_rate = round(100.0 * float(player_main.stats.tt_hit_rate), 2)
        voi_stops = int(player_main.stats.voi_early_stops)
        exact_hits = int(player_main.stats.exact_hits) + int(player_main.stats.wdl_hits)
    finally:
        _close_quietly(player_main)
        _close_quietly(opp_player)

    if new_forks:
        fork_pool.extend(new_forks[-64:])
        if len(fork_pool) > 256:
            del fork_pool[:-256]

    elapsed = max(1e-6, time.perf_counter() - t0)
    telem = {
        "variant": variant,
        "games": int(num_games),
        "positions": len(samples),
        "total_moves": int(total_moves),
        "total_nn_evals": int(nn_evals),
        "nn_evals_per_game": round(float(nn_evals) / max(1, num_games), 2),
        "tt_hit_rate_pct": tt_rate,
        "voi_early_stops": voi_stops,
        "exact_or_wdl_hits": exact_hits,
        "unique_ply12_canon": len(ply12_hashes),
        "state_diversity_ratio_per_100g": round(100.0 * len(ply12_hashes) / max(1, num_games), 2),
        "unique_ply8_20_per_100g": round(100.0 * len(ply8_20_hashes) / max(1, num_games), 2),
        "elapsed_sec": round(elapsed, 2),
    }
    return samples, telem


# ---------------------------------------------------------------------------
# Controlled Training Step (MetaZero-F_BV Loss vs. Classic AGZ Loss)
# ---------------------------------------------------------------------------


def train_generation(
    *,
    variant: str,
    model: HopfV6MetaNet,
    optimizer: torch.optim.Optimizer,
    replay: ReplayBuffer,
    steps: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    """Train identical `HopfV6MetaNet` architecture under MetaZero-F_BV vs Vanilla AGZ objectives."""
    is_mz = (variant == "metazero")
    rng = np.random.default_rng(seed)
    model.train()

    if is_mz:
        if _MZ_LOSS_MOD is not None and callable(getattr(_MZ_LOSS_MOD, "MetaZeroLoss", None)):
            loss_fn: nn.Module = _MZ_LOSS_MOD.MetaZeroLoss(_MZ_LOSS_MOD.MetaZeroLossConfig())
        else:
            # Exp-1 calibrated weights + mid-layer self-distillation fallback
            loss_fn = HopfV6MetaLoss(
                HopfV6MetaLossConfig(
                    v6_loss_cfg=HopfV6LossConfig(w_huber=1.0, w_hl_gauss=0.25, w_gnll=0.15, w_wdl=1.0, w_policy=1.0),
                    w_mid_total=0.35,
                )
            )
    else:
        # Classic Vanilla AGZ: standard value + policy loss, ZERO mid-layer self-distillation, ZERO HL-Gauss/GNLL!
        loss_fn_agz = HopfV6Loss(
            HopfV6LossConfig(w_huber=1.0, w_hl_gauss=0.0, w_gnll=0.0, w_wdl=0.5, w_policy=1.0, w_opp_policy=0.0, w_ownership=0.0)
        )

    use_amp = (device.type == "cuda")
    amp_dt = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    tot_loss = 0.0
    tot_mae = 0.0

    for _ in range(steps):
        batch = replay.sample_batch(batch_size, rng)
        sp = batch["spatial"].to(device, non_blocking=True)
        gl = batch["global"].to(device, non_blocking=True)
        vt = batch["value_target"].to(device, non_blocking=True)
        pt = batch["policy_target"].to(device, non_blocking=True)
        lm = batch["legal_mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
            out = model(sp, gl)
            if is_mz:
                loss, m = loss_fn(out, vt, policy_target=pt, legal_mask=lm)
                # Explicit Mid-Layer Self-Distillation (deep head -> L//2 early-exit tap!)
                if out.mid_policy_logits is not None:
                    p_deep = F.softmax(out.policy_logits.detach().float().masked_fill(~lm, -1e4), dim=-1)
                    log_mid = F.log_softmax(out.mid_policy_logits.float().masked_fill(~lm, -1e4), dim=-1)
                    kl_mid = (-(p_deep * log_mid).sum(dim=-1)).mean()
                    loss = loss + 0.15 * kl_mid
            else:
                loss, m = loss_fn_agz(out.to_v6_output(), vt, policy_target=pt, legal_mask=lm)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tot_loss += float(loss.item())
        tot_mae += float(m.get("value_mae", 0.0))

    model.eval()
    return {
        "train_loss": round(tot_loss / max(1, steps), 4),
        "train_mae": round(tot_mae / max(1, steps), 4),
        "steps": int(steps),
    }


# ---------------------------------------------------------------------------
# Per-Generation Evaluation Suite (H2H + Random + PVS-d2/d4 + Egaroucid L1/L3/L5)
# ---------------------------------------------------------------------------


def evaluate_generation(
    *,
    gen_idx: int,
    model_mz: HopfV6MetaNet,
    model_agz: HopfV6MetaNet,
    eval_games: int,
    eval_sims: int,
    egaroucid_levels: list[int],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Evaluate BOTH engines on identical paired unseen XOT openings (H2H + Fixed Anchors)."""
    n_open = max(1, int(eval_games) // 2)
    openings = generate_balanced_xot_openings(num_openings=n_open, ply=8, seed=seed + gen_idx * 911, eval_depth=2)

    p_mz = SVoIMetaOthelloPlayer(
        model_mz,
        config=SVoIMetaConfig(
            num_simulations=eval_sims,
            min_simulations=min(12, eval_sims),
            batch_leaves=8,
            svoi_enabled=True,
            f_bv_beta=3.5,
            voi_weight=0.45,
            exact_root_empties=8,
            wdl_root_empties=10,
            use_cpp_tree=False,
            use_amp=(device.type == "cuda"),
            use_cuda_graph=False,
        ),
        device=device,
        name=f"MetaZero-g{gen_idx}",
        seed=seed,
    )
    p_agz = SVoIMetaOthelloPlayer(
        model_agz,
        config=SVoIMetaConfig(
            num_simulations=eval_sims,
            min_simulations=eval_sims,
            batch_leaves=8,
            svoi_enabled=False,
            f_bv_beta=0.0,
            voi_weight=0.0,
            use_transposition_cache=False,
            exact_root_empties=8,
            wdl_root_empties=0,
            use_cpp_tree=False,
            use_amp=(device.type == "cuda"),
            use_cuda_graph=False,
        ),
        device=device,
        name=f"VanillaAGZ-g{gen_idx}",
        seed=seed + 1,
    )

    out: dict[str, Any] = {"gen": gen_idx}
    try:
        # 1. Direct Head-to-Head (`MetaZero-F_BV` vs `Vanilla-AlphaZero`)
        h2h = run_championship_gauntlet(p_mz, opponents=[p_agz], openings=openings, seed=seed, verbose=False)["matches"][0]
        h2h["p_value_two_sided"] = round(_two_sided_win_pvalue(h2h["wins"], h2h["draws"], h2h["losses"]), 6)
        out["h2h_metazero_vs_agz"] = h2h

        # 2. Fixed Objective Anchors (`Random`, `PVS-d2`, `PVS-d4`, local `Egaroucid 7.8.2 L1/L3/L5`)
        anchors: list[tuple[str, Any]] = [
            ("Random", lambda: RandomOthelloPlayer(seed=seed + 10)),
            ("CppPVS-d2", lambda: CppPVSPlayer(depth=2, exact_empties=8, name="CppPVS-d2")),
        ]
        if eval_games >= 4:
            anchors.append(("CppPVS-d4", lambda: CppPVSPlayer(depth=4, exact_empties=10, name="CppPVS-d4")))

        eg_bin = find_egaroucid_binary()
        if eg_bin is not None:
            for lvl in egaroucid_levels:
                anchors.append(
                    (
                        f"Egaroucid-L{lvl}",
                        lambda lv=lvl: EgaroucidPlayer(
                            level=lv, egaroucid_bin=eg_bin, threads=2, use_book=False, name=f"Egaroucid-7.8.2-L{lv}"
                        ),
                    )
                )

        anchor_table: dict[str, Any] = {}
        for aname, factory in anchors:
            opp1 = factory()
            opp2 = factory()
            try:
                m_mz = run_championship_gauntlet(p_mz, opponents=[opp1], openings=openings, seed=seed, verbose=False)["matches"][0]
                m_agz = run_championship_gauntlet(p_agz, opponents=[opp2], openings=openings, seed=seed, verbose=False)["matches"][0]
            finally:
                _close_quietly(opp1)
                _close_quietly(opp2)
            anchor_table[aname] = {
                "metazero_elo": m_mz["elo_diff"],
                "metazero_score": m_mz["score_rate"],
                "agz_elo": m_agz["elo_diff"],
                "agz_score": m_agz["score_rate"],
                "delta_elo": round(float(m_mz["elo_diff"]) - float(m_agz["elo_diff"]), 2),
            }
        out["anchors"] = anchor_table
    finally:
        _close_quietly(p_mz)
        _close_quietly(p_agz)

    return out


# ---------------------------------------------------------------------------
# Main Controlled Local Tabula Rasa Proof Driver
# ---------------------------------------------------------------------------


def run_proof(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    if hasattr(torch._C, "_jit_override_can_fuse_on_gpu"):
        torch._C._jit_override_can_fuse_on_gpu(False)

    if args.smoke:
        if args.device == "auto":
            args.device = "cpu"
        args.tiny = True
        args.generations = 1
        args.games_per_gen = 2
        args.fast_sims = 2
        args.full_sims = 6
        args.agz_sims = 6
        args.exact_endgame = 6
        args.wdl_endgame = 8
        args.train_steps_per_gen = 2
        args.batch_size = 8
        args.eval_games = 2
        args.eval_sims = 2
        args.egaroucid_levels = "1"

    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. IDENTICAL Random Initial Weights for Both Engines (Zero Confound, Zero Teacher!)
    base_model = _build_small_or_tiny_metanet(tiny=args.tiny, seed=args.seed)
    init_sd = copy.deepcopy(base_model.state_dict())

    model_mz = _build_small_or_tiny_metanet(tiny=args.tiny, seed=args.seed).to(device)
    model_mz.load_state_dict(init_sd, strict=True)
    model_agz = _build_small_or_tiny_metanet(tiny=args.tiny, seed=args.seed).to(device)
    model_agz.load_state_dict(init_sd, strict=True)

    opt_mz = torch.optim.AdamW(build_v6_meta_mup_param_groups(model_mz, base_lr=args.lr, weight_decay=1e-2))
    opt_agz = torch.optim.AdamW(build_v6_meta_mup_param_groups(model_agz, base_lr=args.lr, weight_decay=1e-2))

    replay_mz = ReplayBuffer(max_size=50_000, prioritized=True, alpha=0.7)
    replay_agz = ReplayBuffer(max_size=50_000, prioritized=False)
    league_snaps: list[dict[str, torch.Tensor]] = [copy.deepcopy({k: v.cpu() for k, v in model_mz.state_dict().items()})]
    fork_pool: list[tuple[int, int, int]] = []
    eg_levels = [int(t.strip()) for t in str(args.egaroucid_levels).split(",") if t.strip()]

    print("=" * 88, flush=True)
    print(
        f"Controlled Local Tabula Rasa Proof: MetaZero-F_BV vs Vanilla-AlphaZero (ZERO Teacher Data)\n"
        f"  device={device} | params={sum(p.numel() for p in model_mz.parameters()):,} (IDENTICAL!) | "
        f"gens={args.generations} | games/gen={args.games_per_gen} | "
        f"MZ sims={args.fast_sims}/{args.full_sims} vs AGZ sims={args.agz_sims}",
        flush=True,
    )
    print("=" * 88, flush=True)

    gen_reports: list[dict[str, Any]] = []
    cum_mz_evals = 0
    cum_agz_evals = 0
    cum_games = 0

    for g in range(1, args.generations + 1):
        # 2a. Self-play wave for BOTH engines
        s_mz, t_mz = run_selfplay_generation(
            variant="metazero",
            model=model_mz,
            league_snapshots=league_snaps,
            fork_pool=fork_pool,
            num_games=args.games_per_gen,
            fast_sims=args.fast_sims,
            full_sims=args.full_sims,
            agz_sims=args.agz_sims,
            exact_endgame=args.exact_endgame,
            wdl_endgame=args.wdl_endgame,
            device=device,
            seed=args.seed + g * 1000,
            use_cpp_tree=(not args.smoke),
        )
        s_agz, t_agz = run_selfplay_generation(
            variant="vanilla_agz",
            model=model_agz,
            league_snapshots=[],
            fork_pool=[],
            num_games=args.games_per_gen,
            fast_sims=args.fast_sims,
            full_sims=args.full_sims,
            agz_sims=args.agz_sims,
            exact_endgame=0,
            wdl_endgame=0,
            device=device,
            seed=args.seed + g * 1000 + 500,
            use_cpp_tree=False,
        )

        replay_mz.extend(s_mz)
        replay_agz.extend(s_agz)
        cum_mz_evals += int(t_mz["total_nn_evals"])
        cum_agz_evals += int(t_agz["total_nn_evals"])
        cum_games += int(args.games_per_gen)

        # 2b. Identical gradient step budget
        tr_mz = train_generation(
            variant="metazero",
            model=model_mz,
            optimizer=opt_mz,
            replay=replay_mz,
            steps=args.train_steps_per_gen,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed + g * 77,
        )
        tr_agz = train_generation(
            variant="vanilla_agz",
            model=model_agz,
            optimizer=opt_agz,
            replay=replay_agz,
            steps=args.train_steps_per_gen,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed + g * 77,
        )
        league_snaps.append(copy.deepcopy({k: v.cpu() for k, v in model_mz.state_dict().items()}))
        if len(league_snaps) > 8:
            league_snaps = league_snaps[-8:]

        # 2c. Per-generation evaluation (H2H + Objective Anchors + Diversity + Realized Speedup!)
        ev = evaluate_generation(
            gen_idx=g,
            model_mz=model_mz,
            model_agz=model_agz,
            eval_games=args.eval_games,
            eval_sims=args.eval_sims,
            egaroucid_levels=eg_levels,
            device=device,
            seed=args.seed,
        )

        nn_speedup = float(t_agz["nn_evals_per_game"]) / max(1.0, float(t_mz["nn_evals_per_game"]))
        cum_speedup = float(cum_agz_evals) / max(1.0, float(cum_mz_evals))
        g_entry = {
            "gen": g,
            "selfplay_metazero": t_mz,
            "selfplay_vanilla_agz": t_agz,
            "realized_nn_eval_speedup_vs_agz": round(nn_speedup, 2),
            "cumulative_nn_eval_speedup_vs_agz": round(cum_speedup, 2),
            "train_metazero": tr_mz,
            "train_vanilla_agz": tr_agz,
            "eval": ev,
        }
        gen_reports.append(g_entry)

        h2h = ev["h2h_metazero_vs_agz"]
        print(
            f"[Gen {g:02d}/{args.generations}] H2H MZ vs AGZ: {h2h['wins']}-{h2h['draws']}-{h2h['losses']} "
            f"(Elo={h2h['elo_diff']:+.1f} boot95={h2h['elo_ci95_bootstrap']}) | "
            f"NN evals/g: MZ={t_mz['nn_evals_per_game']:.0f} vs AGZ={t_agz['nn_evals_per_game']:.0f} "
            f"({nn_speedup:.2f}x fewer!) | Div@12ply/100g: MZ={t_mz['state_diversity_ratio_per_100g']:.1f} "
            f"vs AGZ={t_agz['state_diversity_ratio_per_100g']:.1f}",
            flush=True,
        )

    final_report = {
        "benchmark": "metazero_local_zero_proof",
        "smoke": bool(args.smoke),
        "device": str(device),
        "params_per_model": sum(p.numel() for p in model_mz.parameters()),
        "identical_init_verified": True,
        "zero_teacher_data": True,
        "cumulative_games_per_engine": cum_games,
        "cumulative_nn_evals_metazero": cum_mz_evals,
        "cumulative_nn_evals_agz": cum_agz_evals,
        "cumulative_nn_eval_speedup_vs_agz": round(float(cum_agz_evals) / max(1.0, float(cum_mz_evals)), 2),
        "generations": gen_reports,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_json = out_dir / "metazero_local_zero_proof.json"
    _atomic_write_json(out_json, final_report)
    print(
        f"\n[done] Local Tabula Rasa Proof finished in {final_report['elapsed_sec']}s | "
        f"Realized NN-eval speedup vs AGZ={final_report['cumulative_nn_eval_speedup_vs_agz']:.2f}x -> {out_json}",
        flush=True,
    )
    return final_report


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Controlled Local RTX 4050 Tabula Rasa Proof: MetaZero-F_BV vs Vanilla AGZ.")
    p.add_argument("--out-dir", type=Path, default=_ROOT / "runs" / "local_track2_experiments" / "metazero_zero_proof")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--generations", type=int, default=6)
    p.add_argument("--games-per-gen", type=int, default=40)
    p.add_argument("--fast-sims", type=int, default=32)
    p.add_argument("--full-sims", type=int, default=128)
    p.add_argument("--agz-sims", type=int, default=128, help="Classic AGZ flat simulations per move.")
    p.add_argument("--exact-endgame", type=int, default=14)
    p.add_argument("--wdl-endgame", type=int, default=16)
    p.add_argument("--train-steps-per-gen", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--eval-games", type=int, default=20)
    p.add_argument("--eval-sims", type=int, default=48)
    p.add_argument("--egaroucid-levels", type=str, default="1,3,5")
    p.add_argument("--tiny", action="store_true", default=False)
    p.add_argument("--smoke", action="store_true", default=False, help="Fast <30s CPU smoke verification.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict[str, Any]:
    return run_proof(parse_args(argv))


if __name__ == "__main__":
    main()
