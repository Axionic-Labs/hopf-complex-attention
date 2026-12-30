"""Lockstep Multi-Game Go Self-Play Engine with KataGo Playout-Cap Randomization & Forced Playouts.

Clean-room Track-2 Go self-play flywheel (`9x9` & `19x19`):
1. Runs `num_concurrent_games` (`16..64` per GPU) independent Go MCTS trees in lockstep,
   collecting leaves from every active game into ONE contiguous GPU super-batch per wave
   (saturating H100 Tensor Cores with zero or near-zero virtual-loss distortion!).
2. KataGo Playout Cap Randomization (Wu 2019):
   - Full-search moves (`full_search_prob = 0.25`): `full_sims` with root Dirichlet noise +
     KataGo **Forced Playouts** (`floor(sqrt(k * P(a) * N_total))`) + **Policy Target Pruning**
     (subtracting forced visits before normalizing `policy_target`, marked `has_policy = True`).
   - Fast-search moves (`0.75`): `fast_sims` with zero root noise, marked `has_policy = False`
     (`policy_move = IGNORE_INDEX`), while still contributing exact terminal ownership, win,
     score, and auxiliary opponent-reply supervision!
3. Exact Terminal Tromp–Taylor Ownership + Auxiliary Opponent-Reply Labeling + Exact-Anchored
   TD(lambda) Value Backup, streaming directly into zero-copy `go_mmap` binary shards!
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..data.dataset import IGNORE_INDEX
from ..data.go_mmap import (
    GoMmapShardWriter,
    build_go_record,
    deduplicate_go_records_d4,
    make_go_record_dtype,
)
from ..go.board import GoBoardAdapter, GoState
from ..go.gtp_engine import (
    _PyGoNode,
    extract_go_raw_features,
    unpack_go_model_output,
)


# ---------------------------------------------------------------------------
# 1. Configuration & Throughput Statistics
# ---------------------------------------------------------------------------

@dataclass
class GoSelfPlayConfig:
    """Configuration for `MultiGameGoSelfPlayEngine` (`9x9` & `19x19` Go)."""

    board_size: int = 9
    komi: float = 7.0
    num_games: int = 64
    num_concurrent_games: int = 16
    batch_leaves_per_game: int = 1  # 1 => zero virtual loss per game; super-batch = num_concurrent_games!

    # KataGo Playout Cap Randomization
    full_search_prob: float = 0.25
    full_sims: int = 160
    fast_sims: int = 32

    # PUCT & Exploration
    c_puct: float = 1.5
    fpu_reduction: float = 0.20
    score_utility_weight: float = 0.25
    score_scale: float = 12.0
    dirichlet_alpha: float = 0.0  # <=0 => KataGo dynamic 10.83 / n_legal
    dirichlet_eps: float = 0.25

    # KataGo Forced Playouts & Policy Target Pruning (Wu 2019 Sec. 3.1)
    forced_playout_k: float = 2.0
    policy_target_pruning: bool = True

    # Temperature & Termination
    temp_early_moves: int = 16
    temp_mid_moves: int = 36
    temp_early: float = 1.0
    temp_mid: float = 0.35
    max_moves: int = 140  # 140 for 9x9, 420 for 19x19
    resign_winrate_threshold: float = 0.03
    resign_min_moves: int = 35
    resign_disable_prob: float = 0.10  # KataGo 10% no-resign calibration games

    # Target construction & sharding
    td_lambda: float = 0.85  # 1.0 = pure exact terminal outcome; <1.0 blends root search eval
    feature_mode: str = "full"  # "full" (20ch) or "raw" (8ch)
    dedup_d4: bool = False
    use_amp: bool = True
    seed: int = 42
    rank: int = 0
    world_size: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GoSelfPlayStats:
    """Self-play throughput and playout-cap telemetry."""

    games_completed: int = 0
    total_positions: int = 0
    full_search_positions: int = 0
    fast_search_positions: int = 0
    total_simulations: int = 0
    gpu_batches: int = 0
    gpu_leaves_total: int = 0
    forced_playout_selections: int = 0
    elapsed_sec: float = 0.0

    @property
    def avg_gpu_batch_size(self) -> float:
        return float(self.gpu_leaves_total) / float(max(1, self.gpu_batches))

    @property
    def games_per_sec(self) -> float:
        return float(self.games_completed) / max(1e-6, self.elapsed_sec)

    @property
    def sims_per_sec(self) -> float:
        return float(self.total_simulations) / max(1e-6, self.elapsed_sec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "games_completed": int(self.games_completed),
            "total_positions": int(self.total_positions),
            "full_search_positions": int(self.full_search_positions),
            "fast_search_positions": int(self.fast_search_positions),
            "total_simulations": int(self.total_simulations),
            "gpu_batches": int(self.gpu_batches),
            "gpu_leaves_total": int(self.gpu_leaves_total),
            "avg_gpu_batch_size": round(float(self.avg_gpu_batch_size), 2),
            "forced_playout_selections": int(self.forced_playout_selections),
            "elapsed_sec": round(float(self.elapsed_sec), 3),
            "games_per_sec": round(float(self.games_per_sec), 3),
            "sims_per_sec": round(float(self.sims_per_sec), 1),
        }


# ---------------------------------------------------------------------------
# 2. KataGo Forced Playouts & Policy Target Pruning Math
# ---------------------------------------------------------------------------

def forced_playout_target(prior: float, root_total_visits: int, k: float) -> int:
    """KataGo forced playout minimum visits `floor(sqrt(k * P(a) * N_total))`."""
    if k <= 0.0 or prior <= 0.0 or root_total_visits <= 0:
        return 0
    return int(math.floor(math.sqrt(float(k) * float(prior) * float(root_total_visits))))


def prune_policy_target_visits(
    root: _PyGoNode,
    num_actions: int,
    *,
    c_puct: float,
    forced_playout_k: float,
    apply_pruning: bool,
) -> np.ndarray:
    """Compute clean normalized `policy_target [N^2 + 1]` with KataGo policy target pruning.

    Removes up to `n_forced(a)` noisy forced visits from non-best moves whose PUCT score
    falls below the best move's PUCT score without those forced visits (Wu 2019 Sec. 3.1),
    preserving clean policy gradients under Dirichlet noise.
    """
    pol = np.zeros(num_actions, dtype=np.float32)
    if not root.children:
        return pol

    total_n = sum(ch.visits for ch in root.children.values())
    if total_n <= 0:
        best_a = max(root.children.items(), key=lambda kv: kv[1].prior)[0]
        pol[best_a] = 1.0
        return pol

    best_act, best_ch = max(
        root.children.items(),
        key=lambda kv: (kv[1].visits, -kv[1].q_value, kv[1].prior),
    )
    sqrt_n = math.sqrt(float(max(1, total_n)))
    best_puct = (-best_ch.q_value) + float(c_puct) * best_ch.prior * sqrt_n / (1.0 + float(best_ch.visits))

    adj_visits: dict[int, float] = {}
    for act, ch in root.children.items():
        v = float(ch.visits)
        if apply_pruning and act != best_act and ch.visits > 0 and forced_playout_k > 0.0:
            n_forced = forced_playout_target(ch.prior, total_n, forced_playout_k)
            if n_forced > 0:
                # Find largest reduction r in [0, min(n_forced, v)] keeping PUCT(act, v-r) <= best_puct
                q_p = -ch.q_value
                gap = best_puct - q_p
                if gap <= 1e-6:
                    r = 0.0
                else:
                    min_needed = max(0.0, (float(c_puct) * ch.prior * sqrt_n / gap) - 1.0)
                    r = max(0.0, min(float(n_forced), v - min_needed))
                v = max(0.0, v - r)
                if v <= 1.0 and ch.visits <= n_forced:
                    v = 0.0
        adj_visits[act] = v

    tot_adj = sum(adj_visits.values())
    if tot_adj <= 1e-8:
        pol[best_act] = 1.0
    else:
        for act, v in adj_visits.items():
            if v > 0.0:
                pol[act] = float(v / tot_adj)
    return pol


# ---------------------------------------------------------------------------
# 3. Per-Slot Concurrent Game & Tree State
# ---------------------------------------------------------------------------

@dataclass
class _PlyRecord:
    state: GoState
    policy_target: np.ndarray
    has_policy: bool
    chosen_action: int
    root_win: float
    root_score: float


class _GoGameSlot:
    """State machine for one concurrent self-play Go game & its active MCTS root."""

    def __init__(self, game_id: int, state: GoState, disable_resign: bool) -> None:
        self.game_id = int(game_id)
        self.state = state
        self.disable_resign = bool(disable_resign)
        self.traj: list[_PlyRecord] = []

        # Active move MCTS state
        self.root: Optional[_PyGoNode] = None
        self.root_score_est: float = 0.0
        self.is_full_search: bool = False
        self.target_sims: int = 0
        self.sims_done: int = 0
        self.resigned_winner: int = 0  # +1/-1 if resigned early, 0 otherwise


# ---------------------------------------------------------------------------
# 4. `MultiGameGoSelfPlayEngine`
# ---------------------------------------------------------------------------

class MultiGameGoSelfPlayEngine:
    """Lockstep multi-game GPU-batched Go self-play engine writing directly to `go_mmap`."""

    def __init__(
        self,
        model: Optional[nn.Module | Callable[..., Any]],
        config: Optional[GoSelfPlayConfig] = None,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.cfg = config or GoSelfPlayConfig()
        self.model = model
        self.adapter = GoBoardAdapter(board_size=int(self.cfg.board_size), komi=float(self.cfg.komi))
        eff_seed = int(self.cfg.seed) + 100_003 * int(self.cfg.rank)
        self._rng = np.random.default_rng(eff_seed)

        if device is not None:
            self.device = torch.device(device)
        elif isinstance(model, nn.Module):
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device("cpu")

        if isinstance(model, nn.Module):
            model.to(self.device).eval()

        self.amp_enabled = bool(self.cfg.use_amp and self.device.type == "cuda")
        self.amp_dtype = (
            torch.bfloat16
            if (self.amp_enabled and torch.cuda.is_bf16_supported())
            else torch.float16
        )

    def _eval_superbatch(self, states: Sequence[GoState]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b = len(states)
        num_actions = self.adapter.num_points + 1
        if self.model is None:
            pol = np.zeros((b, num_actions), dtype=np.float32)
            win = np.zeros((b,), dtype=np.float32)
            sc = np.zeros((b,), dtype=np.float32)
            for i, st in enumerate(states):
                sc_i = float(self.adapter.terminal_reward(st))
                sc[i] = sc_i
                win[i] = float(math.tanh(sc_i / 10.0))
                pol[i, self.adapter.pass_action] = -1.5
            return pol, win, sc

        if self.cfg.feature_mode == "raw":
            sps, gls = [], []
            for st in states:
                sp, gl = extract_go_raw_features(st, self.adapter)
                sps.append(sp)
                gls.append(gl)
            sp_np = np.stack(sps, axis=0)
            gl_np = np.stack(gls, axis=0)
        else:
            sp_np, gl_np = self.adapter.extract_features(states)

        x_sp = torch.from_numpy(sp_np).to(self.device)
        x_gl = torch.from_numpy(gl_np).to(self.device)
        with torch.inference_mode(), torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        ):
            raw = self.model(x_sp, x_gl)
        pol, win, sc, _ = unpack_go_model_output(raw, b, num_actions)
        return pol, win, sc

    def _leaf_utility(self, win_val: float, score_est: float, root_score_est: float) -> float:
        w = float(self.cfg.score_utility_weight)
        if w <= 0.0:
            return float(win_val)
        return float(win_val) + w * math.tanh((float(score_est) - float(root_score_est)) / max(1.0, float(self.cfg.score_scale)))

    def _expand_node(self, node: _PyGoNode, policy_logits: np.ndarray, add_noise: bool) -> None:
        legal_mask = self.adapter.legal_action_mask(node.state)
        legal_indices = np.flatnonzero(legal_mask)
        if len(legal_indices) == 0:
            legal_indices = np.array([self.adapter.pass_action], dtype=np.int64)
        logits = policy_logits[legal_indices].astype(np.float64)
        logits -= logits.max()
        priors = np.exp(logits)
        priors /= max(1e-12, float(priors.sum()))

        if add_noise and len(legal_indices) > 1 and self.cfg.dirichlet_eps > 0.0:
            alpha = (
                float(self.cfg.dirichlet_alpha)
                if self.cfg.dirichlet_alpha > 0.0
                else max(0.03, 10.83 / float(len(legal_indices)))
            )
            noise = self._rng.dirichlet(np.full(len(legal_indices), alpha, dtype=np.float64))
            eps = float(self.cfg.dirichlet_eps)
            priors = (1.0 - eps) * priors + eps * noise

        for act, pr in zip(legal_indices, priors):
            node.children[int(act)] = _PyGoNode(
                state=node.state,
                parent=node,
                parent_action=int(act),
                prior=float(pr),
            )
        node.expanded = True

    def _select_child(
        self,
        node: _PyGoNode,
        *,
        is_root: bool,
        use_forced_playouts: bool,
        stats: GoSelfPlayStats,
    ) -> tuple[int, _PyGoNode]:
        total_n = node.visits + node.virtual_loss
        if is_root and use_forced_playouts and self.cfg.forced_playout_k > 0.0 and total_n > 1:
            # KataGo forced playouts: force any already-visited noisy root child below floor(sqrt(k*P*N))
            best_forced_act = -1
            best_forced_child: Optional[_PyGoNode] = None
            best_deficit = 0
            for act, ch in node.children.items():
                cur_v = ch.visits + ch.virtual_loss
                if cur_v <= 0:
                    continue
                target = forced_playout_target(ch.prior, total_n, self.cfg.forced_playout_k)
                deficit = target - cur_v
                if deficit > best_deficit:
                    best_deficit = deficit
                    best_forced_act = act
                    best_forced_child = ch
            if best_forced_child is not None:
                stats.forced_playout_selections += 1
                return best_forced_act, best_forced_child

        sqrt_n = math.sqrt(float(max(1, total_n)))
        parent_q = (node.value_sum / float(node.visits)) if node.visits > 0 else 0.0
        fpu = parent_q - float(self.cfg.fpu_reduction)
        c_puct = float(self.cfg.c_puct)
        vl_scale = 1.0 + float(self.cfg.score_utility_weight)

        best_act = -1
        best_child: Optional[_PyGoNode] = None
        best_ucb = -1e18
        for act, ch in node.children.items():
            if ch.visits > 0:
                q_p = (-ch.value_sum - float(ch.virtual_loss) * vl_scale) / float(ch.visits + ch.virtual_loss)
            elif ch.virtual_loss > 0:
                q_p = -vl_scale
            else:
                q_p = fpu
            u = c_puct * ch.prior * sqrt_n / (1.0 + float(ch.visits + ch.virtual_loss))
            ucb = q_p + u
            if ucb > best_ucb:
                best_ucb = ucb
                best_act = act
                best_child = ch
        assert best_child is not None
        return best_act, best_child

    @staticmethod
    def _backup_path(path: list[_PyGoNode], leaf_util: float, leaf_score: float) -> None:
        u = float(leaf_util)
        sc = float(leaf_score)
        for node in reversed(path):
            node.virtual_loss = max(0, node.virtual_loss - 1)
            node.visits += 1
            node.value_sum += u
            node.score_sum += sc
            u = -u
            sc = -sc

    def _begin_move_search(self, slot: _GoGameSlot) -> None:
        is_full = bool(self._rng.random() < float(self.cfg.full_search_prob))
        slot.is_full_search = is_full
        slot.target_sims = int(self.cfg.full_sims) if is_full else int(self.cfg.fast_sims)
        slot.sims_done = 0
        slot.root = _PyGoNode(state=slot.state)
        slot.root_score_est = 0.0

    def _finish_move(self, slot: _GoGameSlot, stats: GoSelfPlayStats) -> bool:
        """Finalize one completed move search on `slot`. Returns True if game reached terminal."""
        assert slot.root is not None
        num_actions = self.adapter.num_points + 1
        pol_target = prune_policy_target_visits(
            slot.root,
            num_actions=num_actions,
            c_puct=float(self.cfg.c_puct),
            forced_playout_k=float(self.cfg.forced_playout_k) if slot.is_full_search else 0.0,
            apply_pruning=bool(self.cfg.policy_target_pruning and slot.is_full_search),
        )

        # Temperature schedule
        ply = slot.state.move_count
        if ply < int(self.cfg.temp_early_moves):
            temp = float(self.cfg.temp_early)
        elif ply < int(self.cfg.temp_mid_moves):
            temp = float(self.cfg.temp_mid)
        else:
            temp = 0.0

        acts = list(slot.root.children.keys())
        vis = np.array([slot.root.children[a].visits for a in acts], dtype=np.float64)
        if temp > 1e-4 and float(vis.sum()) > 0.0 and len(acts) > 1:
            pos = vis > 0.0
            lp = np.full_like(vis, -1e18)
            lp[pos] = np.log(vis[pos]) / temp
            lp -= lp.max()
            p = np.exp(lp)
            p /= p.sum()
            chosen = int(acts[int(self._rng.choice(len(acts), p=p))])
        else:
            chosen = max(
                slot.root.children.items(),
                key=lambda kv: (kv[1].visits, -kv[1].q_value, kv[1].prior),
            )[0]

        root_q = slot.root.value_sum / float(max(1, slot.root.visits))
        root_win = float(np.clip(0.5 * (root_q / (1.0 + float(self.cfg.score_utility_weight)) + 1.0), 0.0, 1.0))
        root_sc = float(slot.root.mean_score)

        # Record ply before advancing state
        slot.traj.append(
            _PlyRecord(
                state=slot.state,
                policy_target=pol_target,
                has_policy=slot.is_full_search,
                chosen_action=chosen,
                root_win=root_win,
                root_score=root_sc,
            )
        )
        if slot.is_full_search:
            stats.full_search_positions += 1
        else:
            stats.fast_search_positions += 1

        # Optional KataGo resignation (disabled on 10% calibration games)
        if (
            not slot.disable_resign
            and ply >= int(self.cfg.resign_min_moves)
            and root_win < float(self.cfg.resign_winrate_threshold)
        ):
            slot.resigned_winner = -slot.state.to_move
            slot.root = None
            return True

        slot.state = self.adapter.apply_action(slot.state, chosen)
        slot.root = None
        if self.adapter.is_terminal(slot.state) or slot.state.move_count >= int(self.cfg.max_moves):
            return True
        return False

    def _finalize_game_records(self, slot: _GoGameSlot) -> np.ndarray:
        """Backpropagate exact Tromp–Taylor ownership, TD(lambda) score/win, and opponent-reply labels."""
        n = self.adapter.board_size
        n_act = self.adapter.num_points + 1
        if not slot.traj:
            return np.empty(0, dtype=make_go_record_dtype(n))

        end_black = GoState(
            board_size=n,
            board=slot.state.board,
            to_move=1,
            komi=float(self.cfg.komi),
            consecutive_passes=2,
        )
        own_black = self.adapter.tromp_taylor_ownership(end_black)  # float32[N, N]
        score_black = float(self.adapter.terminal_reward(end_black))
        if slot.resigned_winner != 0:
            win_black = 1.0 if slot.resigned_winner > 0 else 0.0
        else:
            win_black = 1.0 if score_black > 1e-6 else (0.0 if score_black < -1e-6 else 0.5)

        # Backward exact-anchored TD(lambda) in Black frame
        lam = float(np.clip(self.cfg.td_lambda, 0.0, 1.0))
        T = len(slot.traj)
        td_win_black = np.empty(T, dtype=np.float32)
        td_sc_black = np.empty(T, dtype=np.float32)
        g_win = win_black
        g_sc = score_black
        for t in range(T - 1, -1, -1):
            rec = slot.traj[t]
            stm = rec.state.to_move
            rw_b = rec.root_win if stm == 1 else (1.0 - rec.root_win)
            rs_b = rec.root_score if stm == 1 else -rec.root_score
            if t == T - 1:
                g_win = win_black
                g_sc = score_black
            else:
                g_win = (1.0 - lam) * rw_b + lam * g_win
                g_sc = (1.0 - lam) * rs_b + lam * g_sc
            td_win_black[t] = float(g_win)
            td_sc_black[t] = float(g_sc)

        packed_list: list[np.ndarray] = []
        for t, rec in enumerate(slot.traj):
            stm = rec.state.to_move
            brel = (rec.state.board * np.int8(stm)).astype(np.int8)
            own_rel = own_black * float(stm)
            win_rel = float(td_win_black[t]) if stm == 1 else float(1.0 - td_win_black[t])
            sc_rel = float(td_sc_black[t]) * float(stm)

            # Auxiliary opponent-reply supervision from ply t + 1 (if played)
            if t + 1 < T:
                nxt = slot.traj[t + 1]
                opp_mv = int(nxt.chosen_action)
                opp_pol = nxt.policy_target if nxt.has_policy else None
                if opp_pol is None:
                    opp_pol = np.zeros(n_act, dtype=np.float32)
                    opp_pol[opp_mv] = 1.0
            else:
                opp_mv = IGNORE_INDEX
                opp_pol = None

            pol_mv = int(np.argmax(rec.policy_target)) if rec.has_policy else IGNORE_INDEX
            packed_list.append(
                build_go_record(
                    board_size=n,
                    board_rel=brel,
                    to_move=stm,
                    komi=float(self.cfg.komi),
                    ko_point=rec.state.ko_point,
                    last_move_1=rec.state.last_move_1,
                    last_move_2=rec.state.last_move_2,
                    consecutive_passes=rec.state.consecutive_passes,
                    ply=rec.state.move_count,
                    game_id=slot.game_id,
                    has_policy=rec.has_policy,
                    policy_move=pol_mv,
                    opp_policy_move=opp_mv,
                    policy_target=rec.policy_target if rec.has_policy else None,
                    opp_policy_target=opp_pol,
                    win_target=win_rel,
                    score_target=sc_rel,
                    ownership_target=own_rel,
                )
            )
        return np.concatenate(packed_list, axis=0)

    def _run_loop(
        self,
        *,
        writer: Optional[GoMmapShardWriter] = None,
    ) -> tuple[Optional[np.ndarray], GoSelfPlayStats]:
        t0 = time.perf_counter()
        stats = GoSelfPlayStats()
        total_games = int(self.cfg.num_games)
        n_conc = max(1, min(total_games, int(self.cfg.num_concurrent_games)))
        leaves_per_game = max(1, int(self.cfg.batch_leaves_per_game))
        gid_base = int(self.cfg.rank) * max(1, total_games)

        next_game_idx = 0
        active_slots: list[_GoGameSlot] = []
        collected: list[np.ndarray] = []

        def _spawn_slot() -> Optional[_GoGameSlot]:
            nonlocal next_game_idx
            if next_game_idx >= total_games:
                return None
            gid = gid_base + next_game_idx
            next_game_idx += 1
            st0 = self.adapter.initial_state(komi=float(self.cfg.komi))
            no_resign = bool(self._rng.random() < float(self.cfg.resign_disable_prob))
            sl = _GoGameSlot(game_id=gid, state=st0, disable_resign=no_resign)
            self._begin_move_search(sl)
            return sl

        for _ in range(n_conc):
            sl = _spawn_slot()
            if sl is not None:
                active_slots.append(sl)

        while active_slots:
            eval_states: list[GoState] = []
            # Each entry: (slot, path, is_root_init)
            eval_meta: list[tuple[_GoGameSlot, list[_PyGoNode], bool]] = []
            vl_rollback: list[list[_PyGoNode]] = []

            for slot in active_slots:
                assert slot.root is not None
                if not slot.root.expanded:
                    eval_states.append(slot.root.state)
                    eval_meta.append((slot, [slot.root], True))
                    continue

                rem = slot.target_sims - slot.sims_done
                k_wave = min(leaves_per_game, max(0, rem))
                for _ in range(k_wave):
                    node = slot.root
                    path = [slot.root]
                    while node.expanded and not node.is_terminal and node.children:
                        act, child = self._select_child(
                            node,
                            is_root=(node is slot.root),
                            use_forced_playouts=slot.is_full_search,
                            stats=stats,
                        )
                        if child.visits == 0 and child.virtual_loss == 0 and not child.expanded:
                            child.state = self.adapter.apply_action(node.state, act)
                            child.is_terminal = self.adapter.is_terminal(child.state)
                        path.append(child)
                        node = child

                    for pn in path:
                        pn.virtual_loss += 1

                    if node.is_terminal:
                        t_sc = float(self.adapter.terminal_reward(node.state))
                        t_win = 1.0 if t_sc > 1e-6 else (-1.0 if t_sc < -1e-6 else 0.0)
                        ref_sc = slot.root_score_est if node.state.to_move == slot.state.to_move else -slot.root_score_est
                        t_u = self._leaf_utility(t_win, t_sc, ref_sc)
                        self._backup_path(path, t_u, t_sc)
                        slot.sims_done += 1
                        stats.total_simulations += 1
                    elif not node.expanded:
                        eval_states.append(node.state)
                        eval_meta.append((slot, path, False))
                    else:
                        vl_rollback.append(path)

            if eval_states:
                pol_b, win_b, sc_b = self._eval_superbatch(eval_states)
                stats.gpu_batches += 1
                stats.gpu_leaves_total += len(eval_states)

                for i, (slot, path, is_root_init) in enumerate(eval_meta):
                    leaf = path[-1]
                    if is_root_init:
                        slot.root_score_est = float(sc_b[i])
                        self._expand_node(leaf, pol_b[i], add_noise=slot.is_full_search)
                        u0 = self._leaf_utility(float(win_b[i]), slot.root_score_est, slot.root_score_est)
                        leaf.visits = 1
                        leaf.value_sum = u0
                        leaf.score_sum = slot.root_score_est
                    else:
                        if not leaf.expanded:
                            self._expand_node(leaf, pol_b[i], add_noise=False)
                        ref_sc = slot.root_score_est if leaf.state.to_move == slot.state.to_move else -slot.root_score_est
                        u_l = self._leaf_utility(float(win_b[i]), float(sc_b[i]), ref_sc)
                        self._backup_path(path, u_l, float(sc_b[i]))
                        slot.sims_done += 1
                        stats.total_simulations += 1

            for path in vl_rollback:
                for pn in path:
                    pn.virtual_loss = max(0, pn.virtual_loss - 1)

            # Advance any slot that completed its move simulations
            next_active: list[_GoGameSlot] = []
            for slot in active_slots:
                if slot.sims_done >= slot.target_sims:
                    game_over = self._finish_move(slot, stats)
                    if game_over:
                        recs = self._finalize_game_records(slot)
                        stats.games_completed += 1
                        stats.total_positions += int(recs.size)
                        if writer is not None and not self.cfg.dedup_d4:
                            writer.append(recs)
                        else:
                            collected.append(recs)
                        fresh = _spawn_slot()
                        if fresh is not None:
                            next_active.append(fresh)
                    else:
                        self._begin_move_search(slot)
                        next_active.append(slot)
                else:
                    next_active.append(slot)
            active_slots = next_active

        stats.elapsed_sec = time.perf_counter() - t0
        if writer is not None and not self.cfg.dedup_d4:
            return None, stats

        merged = (
            np.concatenate(collected, axis=0)
            if collected
            else np.empty(0, dtype=make_go_record_dtype(self.adapter.board_size))
        )
        if self.cfg.dedup_d4 and merged.size > 0:
            merged = deduplicate_go_records_d4(merged, board_size=self.adapter.board_size, average_targets=True)
        if writer is not None:
            writer.append(merged)
            return None, stats
        return merged, stats

    def generate_records(self) -> tuple[np.ndarray, GoSelfPlayStats]:
        """Generate self-play games in memory -> `(structured_go_mmap_records, stats)`."""
        recs, stats = self._run_loop(writer=None)
        assert recs is not None
        return recs, stats

    def generate_to_mmap(self, out_path: str | Path) -> tuple[Path, GoSelfPlayStats]:
        """Stream self-play games directly into a zero-copy `go_mmap` binary shard."""
        with GoMmapShardWriter(out_path, board_size=self.adapter.board_size) as writer:
            _, stats = self._run_loop(writer=writer)
            saved = writer.close(metadata={"source": "go_selfplay", "stats": stats.to_dict()})
        return saved, stats
