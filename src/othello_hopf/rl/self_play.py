"""Phase-2 Exact-Endgame Retrograde Self-Play Flywheel with Hard-Example Soliton Mining.

Implements the closed-loop RL pipeline described in `docs/SELF_PLAY_FLYWHEEL.md`:
1. Starts each game from a unique balanced 8-ply XOT opening for maximal tactical diversity.
2. Plays midgame moves using pure C++20 `FastCppPUCTPlayer` (`othello_tree.dll` + CUDA Graphs
   at ~12k+ sims/sec when available) or `BatchedPUCTPlayer` fallback (temperature + Dirichlet
   exploration on early plies 8..16, low-temp/greedy afterward).
3. Hands off to the C++20 exact endgame solver at `empties <= exact_endgame_empties`, solving the
   entire remaining endgame trajectory 100% optimally and backpropagating exact retrograde disc
   targets (with off-policy minimax correction on exploratory plies).
4. Runs a fast batched laminar-only pass (supporting both `HopfOthelloNet` and `HopfV5SpinorNet`)
   to compute `hardness = |v_laminar - v_target|` and flags hard tactical solitons
   (`soliton_hard_mask = hardness > 4.0`) directly in the `OthelloPositionDataset` schema.
5. Performs exact D4 canonical deduplication while preserving `game_id` for zero-leakage splits,
   supports supervised anchor-dataset replay mixing during fine-tuning to prevent catastrophic
   forgetting, and saves checkpoints in the exact shared lab schema.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from ..bench.profiler import profile_model
from ..data.dataset import (
    IGNORE_INDEX,
    PASS_MOVE_INDEX,
    OthelloBatchCollator,
    OthelloPositionDataset,
    split_dataset_by_game,
)
from ..game import bitboard as bb
from ..game.features import extract_features_batch
from ..game.xot import XOTOpening, generate_balanced_xot_openings, load_xot_file
from ..losses.free_energy import FreeEnergyConfig, KeldyshFreeEnergyLoss, disc_diff_to_wdl_target
from ..models.hopf_net import HopfOthelloNet
from ..models.hopf_v5 import HopfV5SpinorNet
from ..search.edax_bridge import MatchResult, play_paired_xot_match
from ..search.fast_hybrid_search import FastCppPUCTPlayer, FastHybridConfig, has_cpp_tree
from ..search.mcts import BatchedPUCTPlayer, MCTSConfig, PASS_ACTION


@dataclass
class SelfPlayConfig:
    """Configuration for Phase-2 Exact-Endgame Retrograde Self-Play & Soliton Mining."""

    num_games: int = 32
    num_simulations: int = 64
    batch_leaves: int = 16
    c_puct: float = 1.5
    virtual_loss: float = 1.0
    score_weight: float = 0.35
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25

    # Exact endgame handoff thresholds:
    # - `exact_endgame_empties` = root exact handoff (empties <= threshold solved 100% exactly)
    # - `exact_leaf_empties`    = in-tree leaf exact handoff for FastCppPUCTPlayer
    exact_endgame_empties: int = 12
    exact_leaf_empties: int = 14
    exact_threads: int = 1  # >1 or <=0 (auto) activates C++20 YBWC MT exact solver at >=18 empties

    # C++20 arena tree & CUDA Graph acceleration (auto-falls back to BatchedPUCTPlayer if absent)
    use_cpp_tree: bool = True
    use_cuda_graph: bool = True

    # Native Keldysh-MPC screening inside Python BatchedPUCTPlayer
    use_keldysh_mpc: bool = False
    mpc_stage: int = 1
    mpc_margin: float = 6.0
    soliton_skip_threshold: Optional[float] = None

    # Loss calibration weight passed through to Phase-2 fine-tuning
    stage_aux_weight: float = 0.25

    # Temperature schedule: XOT starts at ply 8; high temp on plies 8..temp_drop_ply
    temp_high: float = 1.0
    temp_low: float = 0.0
    temp_drop_ply: int = 16

    # Retrograde exact-endgame backpropagation hyperparameters
    retrograde_blend_alpha: float = 0.50
    retrograde_gamma: float = 0.94

    # Hard-example soliton mining threshold (discs)
    soliton_hard_threshold: float = 4.0

    # Dataset filtering & hygiene
    min_empties: int = 2
    max_empties: int = 56
    deduplicate_d4: bool = True
    xot_file: Optional[str] = None
    seed: int = 42
    use_amp: bool = True
    laminar_eval_batch_size: int = 512

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SelfPlayResult:
    """Complete output of a Phase-2 self-play generation wave."""

    dataset: OthelloPositionDataset
    soliton_hard_mask: np.ndarray        # bool [N]: True where hardness > soliton_hard_threshold
    visit_policies: np.ndarray           # float32 [N, 65]: MCTS/exact visit policy distributions
    num_games_played: int
    exact_endgame_positions: int
    midgame_positions: int
    soliton_hard_count: int
    elapsed_sec: float
    mcts_stats: dict[str, int | float]

    @property
    def soliton_hard_fraction(self) -> float:
        n = len(self.dataset)
        return float(self.soliton_hard_count) / float(n) if n > 0 else 0.0

    def summary(self) -> dict[str, Any]:
        ds_sum = self.dataset.summary()
        return {
            **ds_sum,
            "num_games_played": int(self.num_games_played),
            "exact_endgame_positions": int(self.exact_endgame_positions),
            "midgame_positions": int(self.midgame_positions),
            "soliton_hard_count": int(self.soliton_hard_count),
            "soliton_hard_fraction": round(self.soliton_hard_fraction, 4),
            "elapsed_sec": round(self.elapsed_sec, 3),
            "games_per_min": round(
                (self.num_games_played / max(1e-6, self.elapsed_sec)) * 60.0, 2
            ),
            "positions_per_sec": round(
                len(self.dataset) / max(1e-6, self.elapsed_sec), 1
            ),
            "mcts_stats": self.mcts_stats,
        }


def evaluate_laminar_batch(
    model: nn.Module,
    Ps: Sequence[int] | np.ndarray,
    Os: Sequence[int] | np.ndarray,
    device: torch.device,
    use_amp: bool = True,
    batch_size: int = 512,
) -> np.ndarray:
    """Run a fast batched laminar-only forward pass to get `v_laminar` for soliton mining.

    - On `HopfV5SpinorNet`: stops at `max_stage = model.cfg.num_blocks` (skipping Z2 soliton).
    - On `HopfOthelloNet`: stops at `max_stage = n_laminar` (skipping `AdaptiveZ2Soliton`).
    - On single-sector baselines (`IsoFlopResNet`, `VanillaRoPETransformer`): returns `disc_diff`.
    """
    n = len(Ps)
    if n == 0:
        return np.empty((0,), dtype=np.float32)

    p_arr = np.asarray(Ps, dtype=np.uint64)
    o_arr = np.asarray(Os, dtype=np.uint64)
    out = np.empty((n,), dtype=np.float32)

    amp_enabled = bool(use_amp) and (device.type == "cuda")
    amp_dtype = (
        torch.bfloat16
        if (amp_enabled and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    is_hopf_v5 = isinstance(model, HopfV5SpinorNet)
    is_hopf = isinstance(model, HopfOthelloNet)
    laminar_stage: Optional[int] = None
    if is_hopf_v5:
        laminar_stage = int(model.cfg.num_blocks)
    elif is_hopf:
        laminar_stage = int(model.cfg.num_stages) + (
            1 if getattr(model, "spinor_loop", None) is not None else 0
        )

    was_training = model.training
    model.eval()
    non_blocking = device.type == "cuda"
    try:
        with torch.inference_mode():
            for start in range(0, n, max(1, int(batch_size))):
                end = min(n, start + max(1, int(batch_size)))
                sp_np, gl_np = extract_features_batch(p_arr[start:end], o_arr[start:end])
                x_sp = torch.from_numpy(sp_np).to(device, non_blocking=non_blocking)
                x_gl = torch.from_numpy(gl_np).to(device, non_blocking=non_blocking)
                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
                ):
                    if is_hopf_v5 or is_hopf:
                        res = model(x_sp, x_gl, max_stage=laminar_stage)
                        vals = res.laminar_disc_diff
                    else:
                        res = model(x_sp, x_gl)
                        vals = res.disc_diff
                out[start:end] = vals.float().cpu().numpy().reshape(-1)
    finally:
        if was_training:
            model.train()

    return np.clip(out, -64.0, 64.0)


@dataclass
class _TrajStep:
    P: int
    O: int
    empties: int
    side_sign: float          # +1.0 if opening side-to-move (Black), -1.0 otherwise
    mcts_disc: float          # MCTS root_disc_est (or exact_disc in endgame)
    target_move: int          # Improved MCTS argmax-visit move (or exact optimal move), 64=pass
    played_move: int          # Actually executed move (may differ when temp > 0), 64=pass
    visit_policy: np.ndarray  # float32 [65]
    is_exact: bool


def _load_or_generate_openings(
    num_games: int,
    xot_file: Optional[str | Path],
    seed: int,
) -> list[XOTOpening]:
    rng = np.random.default_rng(seed)
    if xot_file is not None:
        loaded = load_xot_file(xot_file)
        if not loaded:
            raise ValueError(f"No valid XOT openings found in {xot_file}")
        if len(loaded) >= num_games:
            idx = rng.choice(len(loaded), size=num_games, replace=False)
            return [loaded[int(i)] for i in idx]
        order = [loaded[i % len(loaded)] for i in range(num_games)]
        rng.shuffle(order)
        return order

    openings = generate_balanced_xot_openings(
        num_openings=num_games,
        ply=8,
        seed=seed,
        eval_depth=4,
        max_abs_eval=3.0,
    )
    if len(openings) < num_games:
        extra = generate_balanced_xot_openings(
            num_openings=num_games - len(openings),
            ply=8,
            seed=seed + 10_000,
            eval_depth=0,
        )
        openings.extend(extra)
    if not openings:
        openings = [XOTOpening(moves=(), P=bb.INITIAL_P, O=bb.INITIAL_O)]
    return openings


def _play_single_selfplay_game(
    player: FastCppPUCTPlayer | BatchedPUCTPlayer,
    opening: XOTOpening,
    cfg: SelfPlayConfig,
) -> tuple[list[_TrajStep], float]:
    """Play one self-play game from `opening`, solving exact endgame tail when empties <= threshold.

    Returns `(trajectory_steps, exact_terminal_opening_side_diff)`.
    """
    P, O = opening.P, opening.O
    ply = len(opening.moves)
    side_sign = 1.0  # +1.0 for side-to-move at start of opening
    steps: list[_TrajStep] = []

    while True:
        lm = bb.legal_moves(P, O)
        if lm == 0:
            if bb.legal_moves(O, P) == 0:
                term_stm = float(bb.terminal_score(P, O))
                return steps, side_sign * term_stm

            # Forced pass: record exact pass step when in exact endgame zone
            empties = 64 - bb.popcount(P | O)
            pol = np.zeros((65,), dtype=np.float32)
            pol[PASS_ACTION] = 1.0
            if cfg.exact_endgame_empties > 0 and empties <= cfg.exact_endgame_empties:
                if isinstance(player, FastCppPUCTPlayer):
                    _, opp_val, _ = player.exact_best_move(O, P)
                else:
                    opp_val, _ = bb.exact_solve(O, P)
                ex_disc = float(-opp_val)
                steps.append(
                    _TrajStep(
                        P=P,
                        O=O,
                        empties=empties,
                        side_sign=side_sign,
                        mcts_disc=ex_disc,
                        target_move=PASS_MOVE_INDEX,
                        played_move=PASS_MOVE_INDEX,
                        visit_policy=pol,
                        is_exact=True,
                    )
                )
            P, O = O, P
            side_sign = -side_sign
            continue

        empties = 64 - bb.popcount(P | O)
        in_exact_zone = cfg.exact_endgame_empties > 0 and empties <= cfg.exact_endgame_empties

        if in_exact_zone:
            # 100% mathematically exact endgame trajectory solve
            res = player.search(P, O, temperature=0.0, add_noise=False)
            chosen_sq = res.best_move
            target_sq = chosen_sq
            steps.append(
                _TrajStep(
                    P=P,
                    O=O,
                    empties=empties,
                    side_sign=side_sign,
                    mcts_disc=float(res.root_disc_est),
                    target_move=target_sq if 0 <= target_sq < 64 else IGNORE_INDEX,
                    played_move=chosen_sq,
                    visit_policy=res.visit_policy_65.copy(),
                    is_exact=True,
                )
            )
            P, O = bb.apply_move(P, O, chosen_sq)
            side_sign = -side_sign
            ply += 1
            continue

        # Midgame Batched PUCT-MCTS with early-ply temperature + Dirichlet noise
        is_early = ply <= cfg.temp_drop_ply
        temp = cfg.temp_high if is_early else cfg.temp_low
        res = player.search(P, O, temperature=temp, add_noise=is_early)
        chosen_sq = res.best_move

        # Improved policy target: argmax visit count (clean minimax target even when sampling!)
        if res.visits_per_move:
            target_sq = max(res.visits_per_move.items(), key=lambda kv: kv[1])[0]
        else:
            target_sq = chosen_sq

        steps.append(
            _TrajStep(
                P=P,
                O=O,
                empties=empties,
                side_sign=side_sign,
                mcts_disc=float(res.root_disc_est),
                target_move=target_sq if 0 <= target_sq <= PASS_MOVE_INDEX else IGNORE_INDEX,
                played_move=chosen_sq if 0 <= chosen_sq <= PASS_MOVE_INDEX else PASS_MOVE_INDEX,
                visit_policy=res.visit_policy_65.copy(),
                is_exact=False,
            )
        )

        P, O = bb.apply_move(P, O, chosen_sq)
        side_sign = -side_sign
        ply += 1


def _retrograde_backpropagate(
    steps: list[_TrajStep],
    exact_terminal_ref_diff: float,
    cfg: SelfPlayConfig,
) -> list[float]:
    """Compute exact-endgame retrograde + off-policy minimax-corrected disc targets.

    Walks backward from terminal -> opening:
    - Every state with `is_exact=True` (`empties <= exact_endgame_empties`) receives its 100%
      exact disc differential and re-anchors the retrograde trace cleanly.
    - Midgame on-policy steps (`played_move == target_move`) blend MCTS minimax value with the
      exponentially decayed exact retrograde value `alpha * gamma^(empties - exact_empties)`.
    - Midgame exploratory off-policy steps (`played_move != target_move`) use pure MCTS minimax
      value and reset the retrograde trace so exploratory blunders never poison earlier plies.
    """
    n = len(steps)
    targets = [0.0] * n
    retro_ref = float(exact_terminal_ref_diff)
    e_exact = max(0, int(cfg.exact_endgame_empties))
    alpha = float(max(0.0, min(1.0, cfg.retrograde_blend_alpha)))
    gamma = float(max(0.0, min(1.0, cfg.retrograde_gamma)))

    for idx in range(n - 1, -1, -1):
        st = steps[idx]
        if st.is_exact:
            tgt = float(max(-64.0, min(64.0, st.mcts_disc)))
            targets[idx] = tgt
            retro_ref = st.side_sign * tgt
        else:
            on_policy = st.played_move == st.target_move
            if on_policy and alpha > 0.0:
                dist = max(0, st.empties - e_exact)
                w_exact = alpha * (gamma ** dist)
                retro_stm = st.side_sign * retro_ref
                tgt = (1.0 - w_exact) * st.mcts_disc + w_exact * retro_stm
            else:
                # Off-policy exploratory move: minimax-correct and re-anchor trace
                tgt = st.mcts_disc
            tgt = float(max(-64.0, min(64.0, tgt)))
            targets[idx] = tgt
            retro_ref = st.side_sign * tgt

    return targets


def _build_selfplay_player(
    model: nn.Module,
    cfg: SelfPlayConfig,
    device: torch.device,
    evaluator: Optional[Any],
    name: str,
    seed: int,
) -> tuple[FastCppPUCTPlayer | BatchedPUCTPlayer, str]:
    """Instantiate `FastCppPUCTPlayer` (~150x faster) when available, else `BatchedPUCTPlayer`."""
    use_fast_cpp = (
        cfg.use_cpp_tree
        and has_cpp_tree()
        and evaluator is None
        and not cfg.use_keldysh_mpc
    )
    if use_fast_cpp:
        ex_root = max(0, int(cfg.exact_endgame_empties))
        ex_leaf = min(max(0, int(cfg.exact_leaf_empties)), ex_root) if ex_root > 0 else 0
        fcfg = FastHybridConfig(
            num_simulations=cfg.num_simulations,
            batch_leaves=cfg.batch_leaves,
            c_puct=cfg.c_puct,
            virtual_loss=cfg.virtual_loss,
            score_weight=cfg.score_weight,
            dirichlet_alpha=cfg.dirichlet_alpha,
            dirichlet_eps=cfg.dirichlet_eps,
            exact_root_empties=ex_root,
            exact_leaf_empties=ex_leaf,
            exact_threads=int(cfg.exact_threads),
            use_amp=cfg.use_amp,
            use_cuda_graph=cfg.use_cuda_graph,
        )
        player: FastCppPUCTPlayer | BatchedPUCTPlayer = FastCppPUCTPlayer(
            model=model,
            config=fcfg,
            name=name,
            device=device,
            seed=seed,
        )
        return player, "FastCppPUCTPlayer"

    mcts_cfg = MCTSConfig(
        num_simulations=cfg.num_simulations,
        batch_leaves=cfg.batch_leaves,
        c_puct=cfg.c_puct,
        virtual_loss=cfg.virtual_loss,
        score_weight=cfg.score_weight,
        dirichlet_alpha=cfg.dirichlet_alpha,
        dirichlet_eps=cfg.dirichlet_eps,
        exact_endgame_empties=cfg.exact_endgame_empties,
        use_keldysh_mpc=cfg.use_keldysh_mpc,
        mpc_stage=cfg.mpc_stage,
        mpc_margin=cfg.mpc_margin,
        soliton_skip_threshold=cfg.soliton_skip_threshold,
        use_amp=cfg.use_amp,
    )
    player = BatchedPUCTPlayer(
        model=model,
        config=mcts_cfg,
        name=name,
        device=device,
        evaluator=evaluator,
        seed=seed,
    )
    return player, "BatchedPUCTPlayer"


def generate_self_play_dataset(
    model: nn.Module,
    config: Optional[SelfPlayConfig] = None,
    device: Optional[str | torch.device] = None,
    evaluator: Optional[Any] = None,
    verbose: bool = False,
) -> SelfPlayResult:
    """Run one wave of Phase-2 Exact-Endgame Retrograde Self-Play + Hard-Example Soliton Mining."""
    t0 = time.perf_counter()
    cfg = config or SelfPlayConfig()

    if device is None:
        try:
            dev = next(model.parameters()).device
        except StopIteration:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
        model.to(dev)
    model.eval()

    player, engine_label = _build_selfplay_player(
        model=model,
        cfg=cfg,
        device=dev,
        evaluator=evaluator,
        name="SelfPlayPUCT",
        seed=cfg.seed,
    )

    bb.clear_tt()
    openings = _load_or_generate_openings(cfg.num_games, cfg.xot_file, cfg.seed)

    Ps: list[int] = []
    Os: list[int] = []
    disc_targets: list[float] = []
    best_moves: list[int] = []
    game_ids: list[int] = []
    visit_policies: list[np.ndarray] = []

    seen_d4: set[tuple[int, int]] = set()
    n_exact_pos = 0
    n_midgame_pos = 0

    try:
        for gid in range(cfg.num_games):
            op = openings[gid % len(openings)]
            steps, exact_term_diff = _play_single_selfplay_game(player, op, cfg)
            retro_targets = _retrograde_backpropagate(steps, exact_term_diff, cfg)

            for st, tgt in zip(steps, retro_targets):
                if not (cfg.min_empties <= st.empties <= cfg.max_empties):
                    continue
                if cfg.deduplicate_d4:
                    key = bb.canonical_d4_key(st.P, st.O)
                    if key in seen_d4:
                        continue
                    seen_d4.add(key)

                Ps.append(st.P)
                Os.append(st.O)
                disc_targets.append(float(tgt))
                best_moves.append(int(st.target_move))
                game_ids.append(gid)
                visit_policies.append(st.visit_policy)
                if st.is_exact:
                    n_exact_pos += 1
                else:
                    n_midgame_pos += 1

            if verbose and ((gid + 1) % max(1, cfg.num_games // 8) == 0 or (gid + 1) == cfg.num_games):
                dt = time.perf_counter() - t0
                print(
                    f"[self_play:{engine_label}] game {gid + 1}/{cfg.num_games} | "
                    f"pos={len(Ps)} (exact={n_exact_pos}, mid={n_midgame_pos}) | "
                    f"sims/s={player.stats.sims_per_sec:.0f} | elapsed={dt:.2f}s"
                )
        mcts_stats_dict = player.stats.to_dict()
    finally:
        if isinstance(player, FastCppPUCTPlayer):
            player.close()

    # Hard-Example Soliton Mining: fast batched laminar-only pass vs retrograde/exact targets
    v_laminar = evaluate_laminar_batch(
        model=model,
        Ps=Ps,
        Os=Os,
        device=dev,
        use_amp=cfg.use_amp,
        batch_size=cfg.laminar_eval_batch_size,
    )
    target_arr = np.asarray(disc_targets, dtype=np.float32)
    hardness = np.abs(v_laminar - target_arr).astype(np.float32)
    soliton_hard_mask = hardness > float(cfg.soliton_hard_threshold)
    soliton_hard_count = int(soliton_hard_mask.sum())

    vp_arr = (
        np.stack(visit_policies, axis=0).astype(np.float32)
        if visit_policies
        else np.empty((0, 65), dtype=np.float32)
    )

    elapsed = time.perf_counter() - t0
    metadata = {
        "source": "phase2_retrograde_self_play",
        "search_engine": engine_label,
        "config": cfg.to_dict(),
        "num_games_played": int(cfg.num_games),
        "exact_endgame_positions": int(n_exact_pos),
        "midgame_positions": int(n_midgame_pos),
        "soliton_hard_threshold": float(cfg.soliton_hard_threshold),
        "soliton_hard_count": int(soliton_hard_count),
        "soliton_hard_fraction": round(
            float(soliton_hard_count) / float(max(1, len(Ps))), 4
        ),
        "mean_hardness": round(float(hardness.mean()) if len(hardness) else 0.0, 4),
        "p75_hardness": round(
            float(np.percentile(hardness, 75.0)) if len(hardness) else 0.0, 4
        ),
        "mcts_stats": mcts_stats_dict,
        "elapsed_sec": round(elapsed, 3),
    }

    dataset = OthelloPositionDataset(
        P=Ps,
        O=Os,
        disc_target=target_arr,
        best_move=best_moves,
        hardness=hardness,
        game_id=game_ids,
        metadata=metadata,
    )

    return SelfPlayResult(
        dataset=dataset,
        soliton_hard_mask=soliton_hard_mask,
        visit_policies=vp_arr,
        num_games_played=cfg.num_games,
        exact_endgame_positions=n_exact_pos,
        midgame_positions=n_midgame_pos,
        soliton_hard_count=soliton_hard_count,
        elapsed_sec=elapsed,
        mcts_stats=mcts_stats_dict,
    )


# ---------------------------------------------------------------------------
# Phase-2 Fine-Tuning (with Anchor Replay & Soliton Priority) + Paired XOT Gate
# ---------------------------------------------------------------------------

def _concat_with_disjoint_gids(
    ds_a: OthelloPositionDataset,
    ds_b: OthelloPositionDataset,
) -> OthelloPositionDataset:
    gid_offset = int(ds_a.game_id.max()) + 1 if len(ds_a) > 0 else 0
    b_gids = ds_b.game_id.astype(np.int64) - (int(ds_b.game_id.min()) if len(ds_b) > 0 else 0) + gid_offset
    return OthelloPositionDataset(
        P=np.concatenate([ds_a.P, ds_b.P]),
        O=np.concatenate([ds_a.O, ds_b.O]),
        disc_target=np.concatenate([ds_a.disc_target, ds_b.disc_target]),
        best_move=np.concatenate([ds_a.best_move, ds_b.best_move]),
        hardness=np.concatenate([ds_a.hardness, ds_b.hardness]),
        game_id=np.concatenate([ds_a.game_id.astype(np.int32), b_gids.astype(np.int32)]),
    )


def finetune_on_selfplay(
    model: nn.Module,
    model_type: str,
    model_cfg_dict: dict[str, Any],
    dataset: OthelloPositionDataset,
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    val_frac: float = 0.15,
    soliton_hard_threshold: float = 4.0,
    soliton_oversample: float = 2.0,
    stage_aux_weight: float = 0.25,
    anchor_dataset: Optional[OthelloPositionDataset] = None,
    anchor_mix_ratio: float = 0.35,
    use_amp: bool = True,
    seed: int = 42,
    save_ckpt_path: Optional[str | Path] = None,
    verbose: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Fine-tune a candidate copy of `model` on Phase-2 self-play data (+ optional anchor replay).

    Supports `hopf`, `hopf_v5` (`HopfV5SpinorNet`), `resnet`, and `transformer` seamlessly:
    - Strict game-level `split_dataset_by_game` (zero within-game leakage).
    - Optional supervised `anchor_dataset` replay mixing (`anchor_mix_ratio`) to prevent
      catastrophic forgetting across self-play generations.
    - Priority `WeightedRandomSampler` focusing updates on mined hard solitons (`hardness > 4.0`).
    - Saves candidate checkpoint in the exact shared lab schema
      `{"model_type", "config", "state_dict", "metrics", "profile"}`.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Keep FP32 master weights on device for BF16/FP16 AMP numerical stability
    candidate = copy.deepcopy(model).float().to(device)
    train_ds, val_ds = split_dataset_by_game(dataset, val_frac=val_frac, seed=seed)
    if len(train_ds) == 0:
        raise ValueError("Empty train split in finetune_on_selfplay; generate more games.")

    anchor_train_ds: Optional[OthelloPositionDataset] = None
    anchor_val_ds: Optional[OthelloPositionDataset] = None
    eff_anchor_ratio = float(max(0.0, min(0.85, anchor_mix_ratio)))
    if anchor_dataset is not None and len(anchor_dataset) > 0 and eff_anchor_ratio > 0.0:
        anchor_train_ds, anchor_val_ds = split_dataset_by_game(
            anchor_dataset, val_frac=val_frac, seed=seed + 500
        )
        if len(anchor_train_ds) == 0:
            anchor_train_ds = anchor_dataset
            anchor_val_ds = None

    train_col = OthelloBatchCollator(augment_d4=True, seed=seed)
    val_col = OthelloBatchCollator(augment_d4=False, seed=seed + 1000)

    gen = torch.Generator()
    gen.manual_seed(seed)

    if anchor_train_ds is not None and len(anchor_train_ds) > 0:
        combined_train = _concat_with_disjoint_gids(train_ds, anchor_train_ds)
        sp_hard = train_ds.hardness > float(soliton_hard_threshold)
        sp_raw = np.where(sp_hard, max(1.0, float(soliton_oversample)), 1.0).astype(np.float64)
        sp_w = sp_raw * ((1.0 - eff_anchor_ratio) / float(sp_raw.sum()))
        anc_w = np.full((len(anchor_train_ds),), eff_anchor_ratio / float(len(anchor_train_ds)), dtype=np.float64)
        weights = np.concatenate([sp_w, anc_w])
        num_samples = max(len(train_ds), int(round(len(train_ds) / max(0.15, 1.0 - eff_anchor_ratio))))
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(weights),
            num_samples=num_samples,
            replacement=True,
            generator=gen,
        )
        train_loader = DataLoader(
            combined_train,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=train_col,
            pin_memory=(device.type == "cuda"),
        )
        n_train_effective = num_samples
    elif soliton_oversample > 1.0 and len(train_ds) > 0:
        hard_mask = train_ds.hardness > float(soliton_hard_threshold)
        weights = np.where(hard_mask, float(soliton_oversample), 1.0).astype(np.float64)
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(weights),
            num_samples=len(train_ds),
            replacement=True,
            generator=gen,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=train_col,
            pin_memory=(device.type == "cuda"),
        )
        n_train_effective = len(train_ds)
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=train_col,
            generator=gen,
            pin_memory=(device.type == "cuda"),
        )
        n_train_effective = len(train_ds)

    val_loader = (
        DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=val_col,
            pin_memory=(device.type == "cuda"),
        )
        if len(val_ds) > 0
        else None
    )
    anchor_val_loader = (
        DataLoader(
            anchor_val_ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=val_col,
            pin_memory=(device.type == "cuda"),
        )
        if anchor_val_ds is not None and len(anchor_val_ds) > 0
        else None
    )

    loss_fn = KeldyshFreeEnergyLoss(FreeEnergyConfig(stage_aux_weight=float(stage_aux_weight)))
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    amp_enabled = bool(use_amp) and (device.type == "cuda")
    amp_dtype = (
        torch.bfloat16
        if (amp_enabled and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    scaler = torch.amp.GradScaler(
        device="cuda", enabled=(amp_enabled and amp_dtype == torch.float16)
    )

    def _eval_loader(loader: DataLoader) -> tuple[float, float, float]:
        candidate.eval()
        v_mae = 0.0
        v_lam = 0.0
        v_wdl_ok = 0
        v_n = 0
        with torch.inference_mode():
            for batch in loader:
                x_sp = batch["spatial"].to(device, non_blocking=(device.type == "cuda"))
                x_gl = batch["global"].to(device, non_blocking=(device.type == "cuda"))
                y_disc = batch["disc_target"].to(device, non_blocking=(device.type == "cuda"))
                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
                ):
                    out = candidate(x_sp, x_gl)
                bs = int(y_disc.shape[0])
                v_mae += float((out.disc_diff.float() - y_disc.float()).abs().sum().item())
                v_lam += float((out.laminar_disc_diff.float() - y_disc.float()).abs().sum().item())
                wdl_pred = out.wdl_logits.argmax(dim=-1)
                wdl_tgt = disc_diff_to_wdl_target(y_disc)
                v_wdl_ok += int((wdl_pred == wdl_tgt).sum().item())
                v_n += bs
        denom = max(1, v_n)
        return v_mae / denom, v_lam / denom, v_wdl_ok / denom

    best_score = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in candidate.state_dict().items()}
    best_metrics: dict[str, float] = {}
    history: list[dict[str, float]] = []

    for ep in range(1, epochs + 1):
        candidate.train()
        tr_loss = 0.0
        tr_mae = 0.0
        tr_n = 0

        for batch in train_loader:
            x_sp = batch["spatial"].to(device, non_blocking=(device.type == "cuda"))
            x_gl = batch["global"].to(device, non_blocking=(device.type == "cuda"))
            y_disc = batch["disc_target"].to(device, non_blocking=(device.type == "cuda"))
            y_pol = batch["policy_target"].to(device, non_blocking=(device.type == "cuda"))
            lmask = batch["legal_mask"].to(device, non_blocking=(device.type == "cuda"))

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = candidate(x_sp, x_gl)
                loss, m = loss_fn(out, y_disc, y_pol, lmask)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1.0)
                optimizer.step()

            bs = int(y_disc.shape[0])
            tr_loss += float(loss.item()) * bs
            tr_mae += float(m["mae_final"]) * bs
            tr_n += bs

        scheduler.step()
        ep_metrics: dict[str, float] = {
            "epoch": float(ep),
            "train_loss": tr_loss / max(1, tr_n),
            "train_mae": tr_mae / max(1, tr_n),
        }

        if val_loader is not None:
            v_mae, v_lam, v_wdl = _eval_loader(val_loader)
            ep_metrics["val_mae"] = v_mae
            ep_metrics["val_mae_laminar"] = v_lam
            ep_metrics["val_wdl_acc"] = v_wdl
            score_key = v_mae
        else:
            score_key = ep_metrics["train_mae"]

        if anchor_val_loader is not None:
            anc_mae, _, anc_wdl = _eval_loader(anchor_val_loader)
            ep_metrics["anchor_val_mae"] = anc_mae
            ep_metrics["anchor_val_wdl_acc"] = anc_wdl
            if val_loader is not None:
                score_key = (1.0 - eff_anchor_ratio) * ep_metrics["val_mae"] + eff_anchor_ratio * anc_mae

        history.append(ep_metrics)
        if score_key < best_score:
            best_score = score_key
            best_metrics = dict(ep_metrics)
            best_state = {k: v.detach().cpu().clone() for k, v in candidate.state_dict().items()}

        if verbose:
            parts = [f"tr_mae={ep_metrics['train_mae']:.3f}"]
            if "val_mae" in ep_metrics:
                parts.append(
                    f"sp_val_mae={ep_metrics['val_mae']:.3f} "
                    f"(lam={ep_metrics['val_mae_laminar']:.3f}, wdl={ep_metrics['val_wdl_acc'] * 100.0:.1f}%)"
                )
            if "anchor_val_mae" in ep_metrics:
                parts.append(
                    f"anc_val_mae={ep_metrics['anchor_val_mae']:.3f} "
                    f"(wdl={ep_metrics['anchor_val_wdl_acc'] * 100.0:.1f}%)"
                )
            print(f"[finetune:{model_type}] ep {ep:02d}/{epochs:02d} | " + " | ".join(parts))

    candidate.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    candidate.eval()
    prof = profile_model(candidate).to_dict()

    if save_ckpt_path is not None:
        out_p = Path(save_ckpt_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_type": model_type,
                "config": dict(model_cfg_dict),
                "state_dict": best_state,
                "metrics": best_metrics,
                "profile": prof,
            },
            out_p,
        )

    return candidate, {
        "best_metrics": best_metrics,
        "history": history,
        "train_positions": int(len(train_ds)),
        "train_samples_per_epoch": int(n_train_effective),
        "val_positions": int(len(val_ds)),
        "anchor_train_positions": int(len(anchor_train_ds)) if anchor_train_ds is not None else 0,
        "anchor_val_positions": int(len(anchor_val_ds)) if anchor_val_ds is not None else 0,
        "stage_aux_weight": float(stage_aux_weight),
        "profile": prof,
    }


def run_paired_xot_gate(
    candidate_model: nn.Module,
    base_model: nn.Module,
    device: torch.device,
    num_openings: int = 6,
    num_simulations: int = 32,
    batch_leaves: int = 16,
    exact_endgame_empties: int = 10,
    exact_leaf_empties: Optional[int] = None,
    exact_threads: int = 1,
    use_cpp_tree: bool = True,
    use_cuda_graph: bool = True,
    promote_threshold: float = 0.50,
    openings: Optional[Sequence[XOTOpening]] = None,
    seed: int = 1001,
    verbose: bool = False,
) -> tuple[MatchResult, bool]:
    """Run a paired XOT promotion gate comparing `candidate_model` vs `base_model`.

    Automatically uses pure C++20 `FastCppPUCTPlayer` (~150x faster with CUDA Graphs) when
    `use_cpp_tree and has_cpp_tree()`, falling back cleanly to `BatchedPUCTPlayer`.
    Returns `(match_result, promoted)`.
    """
    use_fast = bool(use_cpp_tree and has_cpp_tree())
    cand_player: FastCppPUCTPlayer | BatchedPUCTPlayer
    base_player: FastCppPUCTPlayer | BatchedPUCTPlayer

    if use_fast:
        ex_root = max(0, int(exact_endgame_empties))
        ex_leaf = (
            min(ex_root, int(exact_leaf_empties))
            if exact_leaf_empties is not None
            else min(ex_root, 14)
        )
        fcfg = FastHybridConfig(
            num_simulations=num_simulations,
            batch_leaves=batch_leaves,
            exact_root_empties=ex_root,
            exact_leaf_empties=ex_leaf,
            exact_threads=int(exact_threads),
            use_cuda_graph=use_cuda_graph,
        )
        cand_player = FastCppPUCTPlayer(
            model=candidate_model, config=fcfg, name="Candidate-CppPUCT", device=device, seed=seed
        )
        base_player = FastCppPUCTPlayer(
            model=base_model, config=fcfg, name="Base-CppPUCT", device=device, seed=seed + 1
        )
    else:
        mcfg = MCTSConfig(
            num_simulations=num_simulations,
            batch_leaves=batch_leaves,
            exact_endgame_empties=exact_endgame_empties,
        )
        cand_player = BatchedPUCTPlayer(
            model=candidate_model, config=mcfg, name="Candidate-PUCT", device=device, seed=seed
        )
        base_player = BatchedPUCTPlayer(
            model=base_model, config=mcfg, name="Base-PUCT", device=device, seed=seed + 1
        )

    try:
        res = play_paired_xot_match(
            player_a=cand_player,
            player_b=base_player,
            openings=openings,
            num_openings=num_openings,
            seed=seed,
            verbose=verbose,
        )
    finally:
        if isinstance(cand_player, FastCppPUCTPlayer):
            cand_player.close()
        if isinstance(base_player, FastCppPUCTPlayer):
            base_player.close()

    if promote_threshold > 0.50:
        promoted = res.score_rate_a >= float(promote_threshold)
    else:
        promoted = (res.score_rate_a > 0.50) and (res.avg_disc_diff_a > 0.0)
    return res, promoted
