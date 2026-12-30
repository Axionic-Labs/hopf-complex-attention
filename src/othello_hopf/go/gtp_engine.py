"""Go Championship Neural MCTS Driver & Full Official GTP v2 Engine (`9x9` & `19x19`).

Clean-room Track-2 Go module providing:
1. Official GTP v2 coordinate conversion (`vertex_to_action`, `action_to_vertex`, skipping `'I'`).
2. `GoSearchConfig`, `GoSearchResult`, & `GoNeuralPlayer`:
   - Wraps `HopfV6-Go`, `HopfGoV5Net`, `HopfGoNet`, `IsoFlopGoResNet`, or any duck-typed Go model
     supporting both 20-channel `GoBoardAdapter` features and 8-channel raw board planes.
   - Automatically connects to C++20 `FastGoTree` (`othello_hopf.go.fast_go`) when compiled, and
     falls back cleanly to an exact Batched Virtual-Loss PUCT-MCTS with KataGo score+winrate
     hybrid backups, dynamic time allocation, and resignation gating.
3. `GTPEngine` (also runnable as `python -m othello_hopf.go.gtp_engine`):
   - Full official Go Text Protocol v2 implementation:
     `protocol_version`, `name`, `version`, `list_commands`, `known_command`, `boardsize`,
     `clear_board`, `komi`, `play`, `genmove`, `showboard`, `final_score`, `time_settings`,
     `time_left`, `quit`.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, TextIO

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .board import GoBoardAdapter, GoState

# Standard GTP v2 column letters (skips 'I' by official Go convention)
GTP_COLUMNS = "ABCDEFGHJKLMNOPQRST"
RESIGN_ACTION = -2


# ---------------------------------------------------------------------------
# 1. Exact GTP v2 Coordinate & Color Utilities
# ---------------------------------------------------------------------------

def parse_gtp_color(token: str) -> int:
    """Parse GTP color token (`b`/`black` -> +1, `w`/`white` -> -1)."""
    s = token.strip().lower()
    if s in ("b", "black"):
        return 1
    if s in ("w", "white"):
        return -1
    raise ValueError(f"Invalid GTP color: {token!r}")


def format_gtp_color(color: int) -> str:
    return "B" if int(color) > 0 else "W"


def vertex_to_action(vertex: str, board_size: int) -> int:
    """Convert a GTP v2 vertex (e.g., `'D4'`, `'pass'`, `'resign'`) to action index.

    Row 0 in `GoState.board` corresponds to top rank (`board_size`), row `board_size - 1`
    corresponds to bottom rank (`1`). Returns `board_size**2` for pass and `RESIGN_ACTION` (-2)
    for resign.
    """
    s = vertex.strip().upper()
    if s == "PASS":
        return board_size * board_size
    if s == "RESIGN":
        return RESIGN_ACTION
    if len(s) < 2 or s[0] not in GTP_COLUMNS[:board_size]:
        raise ValueError(f"Invalid GTP vertex {vertex!r} for board_size={board_size}")
    col = GTP_COLUMNS.index(s[0])
    try:
        rank = int(s[1:])
    except ValueError as exc:
        raise ValueError(f"Invalid GTP rank in vertex {vertex!r}") from exc
    if not (1 <= rank <= board_size):
        raise ValueError(f"GTP rank {rank} out of bounds for board_size={board_size}")
    row = board_size - rank
    return row * board_size + col


def action_to_vertex(action: int, board_size: int) -> str:
    """Convert an action index (`0..N^2-1`, `N^2`=pass, `-2`=resign) to GTP v2 string."""
    if action == RESIGN_ACTION:
        return "resign"
    if action == board_size * board_size or action < 0:
        return "pass"
    row, col = divmod(int(action), board_size)
    if not (0 <= row < board_size and 0 <= col < board_size):
        raise ValueError(f"Action {action} out of bounds for board_size={board_size}")
    rank = board_size - row
    return f"{GTP_COLUMNS[col]}{rank}"


# ---------------------------------------------------------------------------
# 2. Duck-Typed Go Model Evaluation (HopfV6-Go, HopfGoV5Net, HopfGoNet, Raw/Full)
# ---------------------------------------------------------------------------

def extract_go_raw_features(state: GoState, adapter: GoBoardAdapter) -> tuple[np.ndarray, np.ndarray]:
    """Fast 8-channel spatial + 5-scalar global raw Go feature extractor (matches KataGo 9x9)."""
    n = state.board_size
    n_pts = n * n
    p_col = state.to_move
    o_col = -p_col
    b = state.board

    sp = np.zeros((8, n, n), dtype=np.float32)
    sp[0] = (b == p_col).astype(np.float32)
    sp[1] = (b == o_col).astype(np.float32)
    sp[2] = (b == 0).astype(np.float32)
    if 0 <= state.ko_point < n_pts:
        sp[3, state.ko_point // n, state.ko_point % n] = 1.0
    if 0 <= state.last_move_1 < n_pts:
        sp[4, state.last_move_1 // n, state.last_move_1 % n] = 1.0
    if 0 <= state.last_move_2 < n_pts:
        sp[5, state.last_move_2 // n, state.last_move_2 % n] = 1.0
    sp[6] = adapter._line1
    sp[7] = adapter._line2

    komi_stm = -state.komi if p_col == 1 else state.komi
    n_p = float(sp[0].sum())
    n_o = float(sp[1].sum())
    gl = np.array(
        [
            (n_p + n_o) / float(n_pts),
            komi_stm / 15.0,
            min(1.0, float(state.consecutive_passes)),
            1.0 if state.ko_point >= 0 else 0.0,
            (n_p - n_o) / float(n_pts),
        ],
        dtype=np.float32,
    )
    return sp, gl


def unpack_go_model_output(
    out: Any,
    batch_size: int,
    num_actions: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Duck-type Go model output into `(policy_logits [B, A], win_val [B] in [-1,1], score [B], ownership [B, N, N] | None)`.

    Supports `HopfGoOutput`, future `HopfV6GoOutput`, dicts, and tuples seamlessly.
    """
    if isinstance(out, dict):
        pol = torch.as_tensor(out["policy_logits"], dtype=torch.float32)
        if "value_logit" in out:
            win = torch.tanh(torch.as_tensor(out["value_logit"], dtype=torch.float32))
        elif "win_prob" in out:
            win = 2.0 * torch.as_tensor(out["win_prob"], dtype=torch.float32) - 1.0
        elif "value_mean" in out:
            win = torch.tanh(torch.as_tensor(out["value_mean"], dtype=torch.float32) / 10.0)
        else:
            win = torch.zeros(batch_size, dtype=torch.float32)
        sc = out.get("score_pred", out.get("score_mean"))
        score = torch.zeros(batch_size, dtype=torch.float32) if sc is None else torch.as_tensor(sc, dtype=torch.float32)
        own = out.get("ownership_logits", out.get("ownership"))
        own_np = None if own is None else torch.tanh(torch.as_tensor(own, dtype=torch.float32)).detach().cpu().numpy()
        return (
            pol.detach().cpu().numpy().reshape(batch_size, num_actions),
            win.detach().cpu().numpy().reshape(batch_size),
            score.detach().cpu().numpy().reshape(batch_size),
            own_np,
        )

    if hasattr(out, "policy_logits"):
        pol = torch.as_tensor(getattr(out, "policy_logits"), dtype=torch.float32)
        if hasattr(out, "value_logit") and getattr(out, "value_logit") is not None:
            win = torch.tanh(torch.as_tensor(getattr(out, "value_logit"), dtype=torch.float32))
        elif hasattr(out, "wdl_logits") and getattr(out, "wdl_logits") is not None:
            wp = F.softmax(torch.as_tensor(getattr(out, "wdl_logits"), dtype=torch.float32), dim=-1)
            win = wp[:, -1] - wp[:, 0]
        elif hasattr(out, "win_prob") and getattr(out, "win_prob") is not None:
            win = 2.0 * torch.as_tensor(getattr(out, "win_prob"), dtype=torch.float32) - 1.0
        else:
            win = torch.zeros(batch_size, dtype=torch.float32)

        sc_attr = getattr(out, "score_pred", getattr(out, "score_mean", None))
        if sc_attr is None:
            sc_attr = getattr(out, "value_mean", None)
        score = torch.zeros(batch_size, dtype=torch.float32) if sc_attr is None else torch.as_tensor(sc_attr, dtype=torch.float32)

        own_attr = getattr(out, "ownership_logits", getattr(out, "ownership", None))
        own_np = None if own_attr is None else torch.tanh(torch.as_tensor(own_attr, dtype=torch.float32)).detach().cpu().numpy()
        return (
            pol.detach().cpu().numpy().reshape(batch_size, num_actions),
            win.detach().cpu().numpy().reshape(batch_size),
            score.detach().cpu().numpy().reshape(batch_size),
            own_np,
        )

    if isinstance(out, (tuple, list)) and len(out) >= 2:
        pol = torch.as_tensor(out[0], dtype=torch.float32)
        win = torch.tanh(torch.as_tensor(out[1], dtype=torch.float32))
        score = torch.as_tensor(out[2], dtype=torch.float32) if len(out) >= 3 else torch.zeros(batch_size)
        return (
            pol.detach().cpu().numpy().reshape(batch_size, num_actions),
            win.detach().cpu().numpy().reshape(batch_size),
            score.detach().cpu().numpy().reshape(batch_size),
            None,
        )

    raise TypeError(f"Unsupported Go model output type: {type(out)!r}")


# ---------------------------------------------------------------------------
# 3. `GoNeuralPlayer`: C++20 `FastGoTree` + Pure-Python Batched PUCT Fallback
# ---------------------------------------------------------------------------

@dataclass
class GoSearchConfig:
    """Configuration for `GoNeuralPlayer` (9x9 & 19x19 Go PUCT-MCTS)."""

    board_size: int = 9
    num_simulations: int = 128
    batch_leaves: int = 8
    c_puct: float = 1.5
    fpu_reduction: float = 0.20
    virtual_loss: float = 1.0
    score_utility_weight: float = 0.25
    score_scale: float = 12.0
    dirichlet_alpha: float = 0.0  # <=0 => KataGo dynamic 10.83 / n_legal
    dirichlet_eps: float = 0.25
    base_time_ms: float = 0.0     # >0 => dynamic clock limit per move
    allow_resign: bool = True
    resign_winrate_threshold: float = 0.03
    resign_min_moves: int = 30
    feature_mode: str = "full"    # "full" (20ch GoBoardAdapter) or "raw" (8ch)
    use_cpp_tree: bool = True
    use_amp: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GoSearchResult:
    """Output of `GoNeuralPlayer.search(state)`."""

    best_action: int                 # 0..N^2-1, N^2=pass, or RESIGN_ACTION (-2)
    root_winrate: float              # in [0, 1] from side-to-move perspective
    root_score_est: float            # expected Chinese score diff from side-to-move
    visit_policy: np.ndarray         # float32[N^2 + 1]
    visits_per_action: dict[int, int]
    simulations_done: int
    elapsed_sec: float
    resigned: bool = False


class _PyGoNode:
    """Compact Python PUCT node used when C++20 `FastGoTree` DLL is unavailable."""

    __slots__ = (
        "state",
        "parent",
        "parent_action",
        "prior",
        "visits",
        "value_sum",
        "score_sum",
        "virtual_loss",
        "children",
        "expanded",
        "is_terminal",
    )

    def __init__(
        self,
        state: GoState,
        parent: Optional["_PyGoNode"] = None,
        parent_action: int = -1,
        prior: float = 0.0,
    ) -> None:
        self.state = state
        self.parent = parent
        self.parent_action = int(parent_action)
        self.prior = float(prior)
        self.visits: int = 0
        self.value_sum: float = 0.0
        self.score_sum: float = 0.0
        self.virtual_loss: int = 0
        self.children: dict[int, "_PyGoNode"] = {}
        self.expanded: bool = False
        self.is_terminal: bool = (state.consecutive_passes >= 2)

    @property
    def q_value(self) -> float:
        denom = self.visits + self.virtual_loss
        if denom <= 0:
            return 0.0
        return (self.value_sum - float(self.virtual_loss)) / float(denom)

    @property
    def mean_score(self) -> float:
        return self.score_sum / float(self.visits) if self.visits > 0 else 0.0


def _try_load_fast_go_tree() -> Optional[Any]:
    """Lazily import Division-2 C++20 `FastGoTree` if present & compiled."""
    try:
        from . import fast_go  # type: ignore[attr-defined]

        if hasattr(fast_go, "has_cpp_go_tree") and fast_go.has_cpp_go_tree():
            return getattr(fast_go, "FastGoTree", None)
    except Exception:
        return None
    return None


class GoNeuralPlayer:
    """Championship Go MCTS player supporting `9x9` & `19x19`, C++ `FastGoTree`, & Python fallback."""

    def __init__(
        self,
        model: Optional[nn.Module | Callable[..., Any]] = None,
        config: Optional[GoSearchConfig] = None,
        name: str = "HopfV6-Go",
        device: Optional[str | torch.device] = None,
        seed: int = 42,
    ) -> None:
        self.cfg = config or GoSearchConfig()
        self.name = str(name)
        self.model = model
        self.adapter = GoBoardAdapter(board_size=int(self.cfg.board_size))
        self._rng = np.random.default_rng(seed)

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

        # Optional C++20 FastGoTree hook (zero hard dependency if DLL isn't built yet)
        self._cpp_tree_cls = _try_load_fast_go_tree() if self.cfg.use_cpp_tree else None
        self._cpp_tree: Any = None
        if self._cpp_tree_cls is not None:
            try:
                self._cpp_tree = self._cpp_tree_cls(board_size=int(self.cfg.board_size))
            except Exception:
                self._cpp_tree = None

        # Dynamic clock state updated by GTP `time_settings` / `time_left`
        self.main_time_sec: float = 0.0
        self.byoyomi_time_sec: float = 0.0
        self.byoyomi_stones: int = 0
        self.time_left_sec: dict[int, float] = {1: 0.0, -1: 0.0}
        self.stones_left: dict[int, int] = {1: 0, -1: 0}
        self.total_elapsed_sec: float = 0.0
        self.moves_played: int = 0

    def reset_for_board(self, board_size: int) -> None:
        """Reconfigure player when GTP `boardsize` changes."""
        bs = int(board_size)
        if bs != self.adapter.board_size:
            self.cfg.board_size = bs
            self.adapter = GoBoardAdapter(board_size=bs)
            if self._cpp_tree_cls is not None:
                try:
                    self._cpp_tree = self._cpp_tree_cls(board_size=bs)
                except Exception:
                    self._cpp_tree = None

    def set_time_settings(self, main_time: float, byoyomi_time: float, byoyomi_stones: int) -> None:
        self.main_time_sec = max(0.0, float(main_time))
        self.byoyomi_time_sec = max(0.0, float(byoyomi_time))
        self.byoyomi_stones = max(0, int(byoyomi_stones))
        self.time_left_sec[1] = self.main_time_sec
        self.time_left_sec[-1] = self.main_time_sec
        self.stones_left[1] = 0
        self.stones_left[-1] = 0

    def set_time_left(self, color: int, seconds: float, stones: int) -> None:
        c = 1 if int(color) > 0 else -1
        self.time_left_sec[c] = max(0.0, float(seconds))
        self.stones_left[c] = max(0, int(stones))

    def _compute_move_time_ms(self, state: GoState, explicit_ms: Optional[float]) -> float:
        if explicit_ms is not None:
            return max(0.0, float(explicit_ms))
        if self.cfg.base_time_ms > 0.0:
            return float(self.cfg.base_time_ms)
        c = 1 if state.to_move > 0 else -1
        rem_s = self.time_left_sec.get(c, 0.0)
        st_l = self.stones_left.get(c, 0)
        if rem_s <= 0.0:
            return 0.0
        if st_l > 0:
            # In Canadian byoyomi: divide remaining time across required stones with 10% safety margin
            return max(10.0, 0.90 * (rem_s / float(st_l)) * 1000.0)
        est_rem_moves = max(12.0, (0.45 * self.adapter.num_points) - 0.5 * state.move_count)
        return max(10.0, (rem_s / est_rem_moves) * 1000.0)

    def _extract_batch_features(self, states: Sequence[GoState]) -> tuple[np.ndarray, np.ndarray]:
        if self.cfg.feature_mode == "raw":
            sps, gls = [], []
            for st in states:
                sp, gl = extract_go_raw_features(st, self.adapter)
                sps.append(sp)
                gls.append(gl)
            return np.stack(sps, axis=0), np.stack(gls, axis=0)
        return self.adapter.extract_features(states)

    def evaluate_states(self, states: Sequence[GoState]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate a batch of `GoState`s -> `(policy_logits [B, A], win_val [B], score_est [B])`."""
        b = len(states)
        num_actions = self.adapter.num_points + 1
        if self.model is None:
            # Uniform heuristic fallback for model-free GTP smoke testing
            pol = np.zeros((b, num_actions), dtype=np.float32)
            win = np.zeros((b,), dtype=np.float32)
            sc = np.zeros((b,), dtype=np.float32)
            for i, st in enumerate(states):
                sc_i = float(self.adapter.terminal_reward(st))
                sc[i] = sc_i
                win[i] = float(math.tanh(sc_i / 10.0))
                # Gently discourage premature pass while empty intersections remain
                pol[i, self.adapter.pass_action] = -2.0
            return pol, win, sc

        sp_np, gl_np = self._extract_batch_features(states)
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
        """KataGo hybrid winrate + centered score-margin utility in `[-1 - w, 1 + w]`."""
        w = float(self.cfg.score_utility_weight)
        if w <= 0.0:
            return float(win_val)
        centered = (float(score_est) - float(root_score_est)) / max(1.0, float(self.cfg.score_scale))
        return float(win_val) + w * math.tanh(centered)

    def _expand_node(
        self,
        node: _PyGoNode,
        policy_logits: np.ndarray,
        add_noise: bool = False,
    ) -> None:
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
                state=node.state,  # materialized lazily on first visit!
                parent=node,
                parent_action=int(act),
                prior=float(pr),
            )
        node.expanded = True

    def _select_child(self, node: _PyGoNode) -> tuple[int, _PyGoNode]:
        sqrt_n = math.sqrt(float(max(1, node.visits + node.virtual_loss)))
        parent_q = (node.value_sum / float(node.visits)) if node.visits > 0 else 0.0
        fpu = parent_q - float(self.cfg.fpu_reduction)
        c_puct = float(self.cfg.c_puct)
        vl_scale = 1.0 + float(self.cfg.score_utility_weight)

        best_act = -1
        best_child: Optional[_PyGoNode] = None
        best_ucb = -1e18

        for act, ch in node.children.items():
            # Child value is from child's perspective -> negate for parent!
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

    def search(
        self,
        state: GoState,
        *,
        temperature: float = 0.0,
        add_noise: bool = False,
        time_budget_ms: Optional[float] = None,
    ) -> GoSearchResult:
        """Run batched virtual-loss PUCT-MCTS from `state`."""
        t0 = time.perf_counter()
        if state.board_size != self.adapter.board_size:
            self.reset_for_board(state.board_size)

        num_actions = self.adapter.num_points + 1
        if self.adapter.is_terminal(state):
            sc = float(self.adapter.terminal_reward(state))
            wr = 1.0 if sc > 0 else (0.0 if sc < 0 else 0.5)
            pol = np.zeros(num_actions, dtype=np.float32)
            pol[self.adapter.pass_action] = 1.0
            return GoSearchResult(
                best_action=self.adapter.pass_action,
                root_winrate=wr,
                root_score_est=sc,
                visit_policy=pol,
                visits_per_action={self.adapter.pass_action: 1},
                simulations_done=0,
                elapsed_sec=time.perf_counter() - t0,
            )

        # Delegate to C++20 FastGoTree if available and exposing compatible `.search(...)`
        if self._cpp_tree is not None and hasattr(self._cpp_tree, "search"):
            try:
                res = self._cpp_tree.search(
                    state=state,
                    evaluator=self.evaluate_states,
                    num_simulations=int(self.cfg.num_simulations),
                    temperature=float(temperature),
                    add_noise=bool(add_noise),
                )
                if isinstance(res, GoSearchResult):
                    return res
            except Exception:
                pass

        # Pure-Python exact Batched Virtual-Loss PUCT-MCTS
        root = _PyGoNode(state=state)
        pol0, win0, sc0 = self.evaluate_states([state])
        root_score_est = float(sc0[0])
        root_util = self._leaf_utility(float(win0[0]), root_score_est, root_score_est)
        self._expand_node(root, pol0[0], add_noise=add_noise)
        root.visits = 1
        root.value_sum = root_util
        root.score_sum = root_score_est

        budget_ms = self._compute_move_time_ms(state, time_budget_ms)
        deadline = (t0 + budget_ms * 1e-3) if budget_ms > 0.0 else float("inf")
        target_sims = max(1, int(self.cfg.num_simulations))
        batch_leaves = max(1, int(self.cfg.batch_leaves))
        sims_done = 0

        while sims_done < target_sims:
            if sims_done > 0 and time.perf_counter() >= deadline:
                break
            wave_k = min(batch_leaves, target_sims - sims_done)
            pending_paths: list[list[_PyGoNode]] = []
            eval_nodes: list[_PyGoNode] = []
            eval_paths: list[list[_PyGoNode]] = []

            for _ in range(wave_k):
                node = root
                path = [root]
                while node.expanded and not node.is_terminal and node.children:
                    act, child = self._select_child(node)
                    # Lazily materialize child GoState on first traversal
                    if child.visits == 0 and child.virtual_loss == 0 and not child.expanded:
                        child.state = self.adapter.apply_action(node.state, act)
                        child.is_terminal = self.adapter.is_terminal(child.state)
                    path.append(child)
                    node = child

                for p_node in path:
                    p_node.virtual_loss += 1

                if node.is_terminal:
                    term_sc = float(self.adapter.terminal_reward(node.state))
                    term_win = 1.0 if term_sc > 1e-6 else (-1.0 if term_sc < -1e-6 else 0.0)
                    term_u = self._leaf_utility(
                        term_win,
                        term_sc,
                        root_score_est if node.state.to_move == state.to_move else -root_score_est,
                    )
                    self._backup_path(path, term_u, term_sc)
                    sims_done += 1
                else:
                    pending_paths.append(path)
                    if not node.expanded:
                        eval_nodes.append(node)
                        eval_paths.append(path)

            if eval_nodes:
                pol_b, win_b, sc_b = self.evaluate_states([n.state for n in eval_nodes])
                for idx, (leaf, path) in enumerate(zip(eval_nodes, eval_paths)):
                    if not leaf.expanded:
                        self._expand_node(leaf, pol_b[idx], add_noise=False)
                    ref_sc = root_score_est if leaf.state.to_move == state.to_move else -root_score_est
                    u_leaf = self._leaf_utility(float(win_b[idx]), float(sc_b[idx]), ref_sc)
                    self._backup_path(path, u_leaf, float(sc_b[idx]))
                    sims_done += 1
            elif pending_paths:
                # Duplicate in-flight leaf hit: release virtual loss cleanly
                for path in pending_paths:
                    for p_node in path:
                        p_node.virtual_loss = max(0, p_node.virtual_loss - 1)
                break

        # Build visit policy & select move
        visit_pol = np.zeros(num_actions, dtype=np.float32)
        visits_map: dict[int, int] = {}
        acts: list[int] = []
        vis_counts: list[int] = []
        for act, ch in root.children.items():
            visits_map[act] = ch.visits
            acts.append(act)
            vis_counts.append(ch.visits)

        vis_arr = np.asarray(vis_counts, dtype=np.float64)
        tot_v = float(vis_arr.sum())
        if tot_v > 0.0:
            for act, v in zip(acts, vis_counts):
                visit_pol[act] = float(v / tot_v)
        else:
            best_fallback = max(root.children.items(), key=lambda kv: kv[1].prior)[0]
            visit_pol[best_fallback] = 1.0

        if temperature > 1e-4 and tot_v > 0.0 and len(acts) > 1:
            pos = vis_arr > 0.0
            log_p = np.full_like(vis_arr, -1e18)
            log_p[pos] = np.log(vis_arr[pos]) / float(temperature)
            log_p -= log_p.max()
            probs = np.exp(log_p)
            probs /= probs.sum()
            best_action = int(acts[int(self._rng.choice(len(acts), p=probs))])
        else:
            # Pick highest-visit move (tie-break by child Q from root's perspective)
            best_action = max(
                root.children.items(),
                key=lambda kv: (kv[1].visits, -kv[1].q_value, kv[1].prior),
            )[0]

        root_q = root.value_sum / float(max(1, root.visits))
        root_winrate = float(np.clip(0.5 * (root_q / (1.0 + float(self.cfg.score_utility_weight)) + 1.0), 0.0, 1.0))
        root_sc_final = root.mean_score

        resigned = False
        if (
            self.cfg.allow_resign
            and temperature <= 1e-4
            and state.move_count >= int(self.cfg.resign_min_moves)
            and root_winrate < float(self.cfg.resign_winrate_threshold)
        ):
            resigned = True
            best_action = RESIGN_ACTION

        elapsed = time.perf_counter() - t0
        self.total_elapsed_sec += elapsed
        self.moves_played += 1

        return GoSearchResult(
            best_action=int(best_action),
            root_winrate=root_winrate,
            root_score_est=float(root_sc_final),
            visit_policy=visit_pol,
            visits_per_action=visits_map,
            simulations_done=sims_done,
            elapsed_sec=elapsed,
            resigned=resigned,
        )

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

    def select_move(self, state: GoState) -> int:
        return self.search(state, temperature=0.0, add_noise=False).best_action


# ---------------------------------------------------------------------------
# 4. Official GTP v2 Engine (`GTPEngine`)
# ---------------------------------------------------------------------------

SUPPORTED_GTP_COMMANDS: tuple[str, ...] = (
    "protocol_version",
    "name",
    "version",
    "list_commands",
    "known_command",
    "boardsize",
    "clear_board",
    "komi",
    "play",
    "genmove",
    "showboard",
    "final_score",
    "time_settings",
    "time_left",
    "quit",
)


class GTPEngine:
    """Full official Go Text Protocol v2 engine supporting both `9x9` and `19x19` Go."""

    def __init__(
        self,
        player: Optional[GoNeuralPlayer] = None,
        *,
        board_size: int = 9,
        komi: float = 7.0,
        engine_name: str = "HopfV6-Go",
        engine_version: str = "2.0.0",
    ) -> None:
        self.engine_name = str(engine_name)
        self.engine_version = str(engine_version)
        self.player = player or GoNeuralPlayer(
            model=None,
            config=GoSearchConfig(board_size=board_size, num_simulations=32, allow_resign=False),
            name=self.engine_name,
        )
        self.adapter = GoBoardAdapter(board_size=board_size, komi=komi)
        self.state = self.adapter.initial_state(komi=komi)
        self.komi = float(komi)

    def _format_ok(self, cmd_id: str, body: str = "") -> str:
        prefix = f"={cmd_id}" if cmd_id else "="
        return f"{prefix} {body}\n\n" if body else f"{prefix}\n\n"

    def _format_err(self, cmd_id: str, message: str) -> str:
        prefix = f"?{cmd_id}" if cmd_id else "?"
        return f"{prefix} {message}\n\n"

    def _render_board_ascii(self) -> str:
        n = self.adapter.board_size
        cols = " ".join(GTP_COLUMNS[:n])
        lines = [f"   {cols}"]
        for r in range(n):
            rank = n - r
            row_chars = []
            for c in range(n):
                v = int(self.state.board[r, c])
                row_chars.append("X" if v == 1 else ("O" if v == -1 else "."))
            lines.append(f"{rank:2d} " + " ".join(row_chars) + f" {rank:2d}")
        lines.append(f"   {cols}")
        return "\n".join(lines)

    def _format_final_score(self) -> str:
        black_view = GoState(
            board_size=self.adapter.board_size,
            board=self.state.board,
            to_move=1,
            komi=self.komi,
            consecutive_passes=2,
        )
        score_black = float(self.adapter.terminal_reward(black_view))
        if abs(score_black) < 1e-6:
            return "0"
        if score_black > 0.0:
            return f"B+{score_black:.1f}"
        return f"W+{-score_black:.1f}"

    def handle_line(self, raw_line: str) -> tuple[str, bool]:
        """Process one GTP v2 input line -> `(formatted_response, should_quit)`."""
        # Strip comments and control characters per GTP v2 spec
        line = raw_line.split("#", 1)[0].replace("\t", " ").strip()
        if not line:
            return "", False

        tokens = line.split()
        cmd_id = ""
        if tokens[0].isdigit():
            cmd_id = tokens[0]
            tokens = tokens[1:]
        if not tokens:
            return "", False

        cmd = tokens[0].lower()
        args = tokens[1:]

        if cmd == "protocol_version":
            return self._format_ok(cmd_id, "2"), False
        if cmd == "name":
            return self._format_ok(cmd_id, self.engine_name), False
        if cmd == "version":
            return self._format_ok(cmd_id, self.engine_version), False
        if cmd == "list_commands":
            return self._format_ok(cmd_id, "\n".join(SUPPORTED_GTP_COMMANDS)), False
        if cmd == "known_command":
            if len(args) != 1:
                return self._format_err(cmd_id, "syntax error"), False
            known = "true" if args[0].lower() in SUPPORTED_GTP_COMMANDS else "false"
            return self._format_ok(cmd_id, known), False
        if cmd == "boardsize":
            if len(args) != 1:
                return self._format_err(cmd_id, "syntax error"), False
            try:
                sz = int(args[0])
            except ValueError:
                return self._format_err(cmd_id, "unacceptable size"), False
            if sz not in (9, 19):
                return self._format_err(cmd_id, "unacceptable size"), False
            self.adapter = GoBoardAdapter(board_size=sz, komi=self.komi)
            self.player.reset_for_board(sz)
            self.state = self.adapter.initial_state(komi=self.komi)
            return self._format_ok(cmd_id), False
        if cmd == "clear_board":
            self.state = self.adapter.initial_state(komi=self.komi)
            return self._format_ok(cmd_id), False
        if cmd == "komi":
            if len(args) != 1:
                return self._format_err(cmd_id, "syntax error"), False
            try:
                self.komi = float(args[0])
            except ValueError:
                return self._format_err(cmd_id, "syntax error"), False
            self.state = GoState(
                board_size=self.state.board_size,
                board=self.state.board,
                to_move=self.state.to_move,
                komi=self.komi,
                ko_point=self.state.ko_point,
                consecutive_passes=self.state.consecutive_passes,
                last_move_1=self.state.last_move_1,
                last_move_2=self.state.last_move_2,
                move_count=self.state.move_count,
            )
            return self._format_ok(cmd_id), False
        if cmd == "play":
            if len(args) != 2:
                return self._format_err(cmd_id, "syntax error"), False
            try:
                color = parse_gtp_color(args[0])
                action = vertex_to_action(args[1], self.adapter.board_size)
            except ValueError as exc:
                return self._format_err(cmd_id, str(exc)), False
            if action == RESIGN_ACTION:
                return self._format_ok(cmd_id), False
            cur_state = self.state
            if cur_state.to_move != color:
                cur_state = GoState(
                    board_size=cur_state.board_size,
                    board=cur_state.board,
                    to_move=color,
                    komi=self.komi,
                    ko_point=-1,
                    consecutive_passes=cur_state.consecutive_passes,
                    last_move_1=cur_state.last_move_1,
                    last_move_2=cur_state.last_move_2,
                    move_count=cur_state.move_count,
                )
            if not self.adapter.is_legal(cur_state, action):
                return self._format_err(cmd_id, "illegal move"), False
            self.state = self.adapter.apply_action(cur_state, action)
            return self._format_ok(cmd_id), False
        if cmd == "genmove":
            if len(args) != 1:
                return self._format_err(cmd_id, "syntax error"), False
            try:
                color = parse_gtp_color(args[0])
            except ValueError as exc:
                return self._format_err(cmd_id, str(exc)), False
            cur_state = self.state
            if cur_state.to_move != color:
                cur_state = GoState(
                    board_size=cur_state.board_size,
                    board=cur_state.board,
                    to_move=color,
                    komi=self.komi,
                    ko_point=-1,
                    consecutive_passes=cur_state.consecutive_passes,
                    last_move_1=cur_state.last_move_1,
                    last_move_2=cur_state.last_move_2,
                    move_count=cur_state.move_count,
                )
            action = self.player.select_move(cur_state)
            if action == RESIGN_ACTION:
                return self._format_ok(cmd_id, "resign"), False
            if not self.adapter.is_legal(cur_state, action):
                action = self.adapter.pass_action
            self.state = self.adapter.apply_action(cur_state, action)
            return self._format_ok(cmd_id, action_to_vertex(action, self.adapter.board_size)), False
        if cmd == "showboard":
            return self._format_ok(cmd_id, "\n" + self._render_board_ascii()), False
        if cmd == "final_score":
            return self._format_ok(cmd_id, self._format_final_score()), False
        if cmd == "time_settings":
            if len(args) != 3:
                return self._format_err(cmd_id, "syntax error"), False
            try:
                self.player.set_time_settings(float(args[0]), float(args[1]), int(args[2]))
            except ValueError:
                return self._format_err(cmd_id, "syntax error"), False
            return self._format_ok(cmd_id), False
        if cmd == "time_left":
            if len(args) != 3:
                return self._format_err(cmd_id, "syntax error"), False
            try:
                color = parse_gtp_color(args[0])
                self.player.set_time_left(color, float(args[1]), int(args[2]))
            except ValueError:
                return self._format_err(cmd_id, "syntax error"), False
            return self._format_ok(cmd_id), False
        if cmd == "quit":
            return self._format_ok(cmd_id), True

        return self._format_err(cmd_id, f"unknown command: {cmd}"), False

    def run_stdio(
        self,
        in_stream: TextIO = sys.stdin,
        out_stream: TextIO = sys.stdout,
    ) -> None:
        """Main GTP v2 stdin/stdout event loop."""
        for line in in_stream:
            resp, should_quit = self.handle_line(line)
            if resp:
                out_stream.write(resp)
                out_stream.flush()
            if should_quit:
                break


def _cli_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HopfV6-Go Official GTP v2 Engine")
    parser.add_argument("--board-size", type=int, default=9, choices=[9, 19])
    parser.add_argument("--komi", type=float, default=7.0)
    parser.add_argument("--sims", type=int, default=128)
    parser.add_argument("--time-ms", type=float, default=0.0)
    parser.add_argument("--name", type=str, default="HopfV6-Go")
    parser.add_argument("--no-resign", action="store_true")
    args = parser.parse_args(argv)

    cfg = GoSearchConfig(
        board_size=args.board_size,
        num_simulations=args.sims,
        base_time_ms=args.time_ms,
        allow_resign=not args.no_resign,
    )
    player = GoNeuralPlayer(model=None, config=cfg, name=args.name)
    engine = GTPEngine(player=player, board_size=args.board_size, komi=args.komi, engine_name=args.name)
    engine.run_stdio()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli_main())
