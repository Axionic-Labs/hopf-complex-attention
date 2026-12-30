"""Batched Virtual-Loss PUCT-MCTS with Exact Endgame Handoff & Keldysh-MPC Value Prior.

Implements a high-throughput Othello PUCT-MCTS engine compatible with `OthelloPlayer`
and `play_paired_xot_match`, featuring:
- Virtual-loss batched leaf collection (`batch_leaves=16`+) for efficient BF16/CUDA-graph GPU eval.
- Exact C++20 forced-pass and double-pass game-over semantics at every tree node.
- Exact endgame handoff (`empties <= exact_endgame_empties`) via C++20 `exact_solve` /
  `search_best_move` at both root and expanded leaves (exact-solved nodes are cached in-tree so
  subsequent simulations never waste NN evaluations on solved endgames).
- Hybrid KataGo/Egaroucid Othello utility:
      u = (p_win - p_loss) + score_weight * tanh(disc_diff / 24.0)
  putting exact endgame scores and neural WDL+disc predictions on the exact same antisymmetric scale.
- Native Keldysh-MPC early-exit leaf screening + soliton-criticality-aware FPU modulation on
  `HopfOthelloNet`.
- Pluggable `evaluator` hook accepting either a raw `nn.Module` or an accelerated evaluator
  (such as a `CudaGraphEvaluator`).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..game import bitboard as bb
from ..game.features import extract_features_batch
from ..models.hopf_net import HopfOthelloNet, HopfOutput
from ..models.hopf_v5 import HopfV5SpinorNet

PASS_ACTION = 64


def exact_disc_to_utility(disc_diff: float, score_weight: float = 0.35) -> float:
    """Convert an exact disc differential in [-64, +64] into hybrid Othello utility.

    Strictly antisymmetric: `u(-d) == -u(d)`. Any win (>0) strictly beats draw (0) which
    strictly beats any loss (<0), while larger disc margins are monotonically preferred.
    """
    if disc_diff > 0.0:
        wdl_term = 1.0
    elif disc_diff < 0.0:
        wdl_term = -1.0
    else:
        wdl_term = 0.0
    return wdl_term + score_weight * math.tanh(disc_diff / 24.0)


def neural_to_utility(
    disc_diff: np.ndarray,
    wdl_probs: np.ndarray,
    score_weight: float = 0.35,
) -> np.ndarray:
    """Vectorized hybrid Othello utility from neural WDL probabilities `[B, 3]` (L, D, W)
    and continuous disc differential `[B]`.
    """
    wdl_val = wdl_probs[:, 2] - wdl_probs[:, 0]
    return (wdl_val + score_weight * np.tanh(disc_diff / 24.0)).astype(np.float64)


@dataclass
class MCTSConfig:
    """Configuration for Batched Virtual-Loss PUCT-MCTS with Exact Endgame Handoff."""

    num_simulations: int = 128
    batch_leaves: int = 16
    c_puct: float = 1.5
    virtual_loss: float = 1.0
    fpu_reduction: float = 0.25
    score_weight: float = 0.35

    # Self-play root Dirichlet exploration (disabled by default during evaluation)
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25

    # Exact C++20 endgame solver handoff (0 disables; 12-16 local, 20-24 championship)
    exact_endgame_empties: int = 12

    # Native Keldysh-MPC leaf screening & soliton-aware FPU (HopfOthelloNet only)
    use_keldysh_mpc: bool = False
    mpc_stage: int = 1
    mpc_margin: float = 6.0
    soliton_skip_threshold: Optional[float] = None
    soliton_fpu_scale: float = 0.5

    # Precision & batching
    use_amp: bool = True
    max_eval_batch: int = 512


@dataclass
class MCTSStats:
    """Runtime telemetry for batched PUCT-MCTS."""

    positions_searched: int = 0
    simulations_total: int = 0
    nn_eval_batches: int = 0
    nn_eval_leaves: int = 0
    leaves_pruned_keldysh_mpc: int = 0
    exact_endgame_calls: int = 0
    exact_cache_hits: int = 0
    terminal_hits: int = 0
    elapsed_sec: float = 0.0

    @property
    def mpc_prune_rate(self) -> float:
        if self.nn_eval_leaves <= 0:
            return 0.0
        return float(self.leaves_pruned_keldysh_mpc) / float(self.nn_eval_leaves)

    @property
    def sims_per_sec(self) -> float:
        if self.elapsed_sec <= 0.0:
            return 0.0
        return float(self.simulations_total) / float(self.elapsed_sec)

    @property
    def leaves_per_sec(self) -> float:
        if self.elapsed_sec <= 0.0:
            return 0.0
        return float(self.nn_eval_leaves) / float(self.elapsed_sec)

    def reset(self) -> None:
        self.positions_searched = 0
        self.simulations_total = 0
        self.nn_eval_batches = 0
        self.nn_eval_leaves = 0
        self.leaves_pruned_keldysh_mpc = 0
        self.exact_endgame_calls = 0
        self.exact_cache_hits = 0
        self.terminal_hits = 0
        self.elapsed_sec = 0.0

    def to_dict(self) -> dict[str, int | float]:
        return {
            "positions_searched": int(self.positions_searched),
            "simulations_total": int(self.simulations_total),
            "nn_eval_batches": int(self.nn_eval_batches),
            "nn_eval_leaves": int(self.nn_eval_leaves),
            "leaves_pruned_keldysh_mpc": int(self.leaves_pruned_keldysh_mpc),
            "mpc_prune_rate": round(self.mpc_prune_rate, 4),
            "exact_endgame_calls": int(self.exact_endgame_calls),
            "exact_cache_hits": int(self.exact_cache_hits),
            "terminal_hits": int(self.terminal_hits),
            "elapsed_sec": round(self.elapsed_sec, 4),
            "sims_per_sec": round(self.sims_per_sec, 1),
            "leaves_per_sec": round(self.leaves_per_sec, 1),
        }


@dataclass
class MCTSResult:
    """Structured result from `BatchedPUCTPlayer.search`."""

    best_move: int                       # Legal square in [0..63], or -1 for pass/terminal
    root_disc_est: float                 # Estimated/exact disc differential in [-64, +64]
    root_q: float                        # Estimated/exact hybrid utility from root P's view
    visit_policy_65: np.ndarray          # float32 [65] visit-count policy (index 64 = pass)
    visits_per_move: dict[int, int]      # Legal action (0..63 or 64) -> visit count
    stats: MCTSStats                     # Snapshot of cumulative player stats
    laminar_disc_est: float = 0.0        # Root laminar disc estimate (for soliton telemetry)
    gate_z2: float = 0.0                 # Root Z2 criticality gate (for soliton telemetry)
    exact_solved: bool = False           # True when root was solved 100% exactly by C++ core


class _MCTSNode:
    """Compact tree node representing a canonical player-relative board `(P, O)`."""

    __slots__ = (
        "P",
        "O",
        "empties",
        "legal_actions",
        "is_terminal",
        "is_pass_node",
        "is_expanded",
        "is_exact",
        "exact_disc",
        "exact_utility",
        "priors",
        "children",
        "N",
        "W_u",
        "W_disc",
        "in_flight",
        "total_in_flight",
        "value_u",
        "value_disc",
        "laminar_disc",
        "gate_z2",
    )

    def __init__(self, P: int, O: int) -> None:
        self.P: int = P
        self.O: int = O
        self.empties: int = 64 - bb.popcount(P | O)

        moves = bb.legal_moves_list(P, O)
        if moves:
            self.legal_actions: tuple[int, ...] = tuple(moves)
            self.is_terminal: bool = False
            self.is_pass_node: bool = False
        elif bb.legal_moves(O, P) != 0:
            self.legal_actions = (PASS_ACTION,)
            self.is_terminal = False
            self.is_pass_node = True
        else:
            self.legal_actions = ()
            self.is_terminal = True
            self.is_pass_node = False

        self.is_expanded: bool = self.is_terminal
        self.is_exact: bool = self.is_terminal
        self.exact_disc: float = float(bb.terminal_score(P, O)) if self.is_terminal else 0.0
        self.exact_utility: float = 0.0

        self.priors: Optional[np.ndarray] = None  # float64 aligned with self.legal_actions
        self.children: dict[int, _MCTSNode] = {}

        self.N: int = 0
        self.W_u: float = 0.0
        self.W_disc: float = 0.0
        self.in_flight: int = 0
        self.total_in_flight: int = 0

        self.value_u: float = 0.0
        self.value_disc: float = 0.0
        self.laminar_disc: float = 0.0
        self.gate_z2: float = 0.0


def _softmax_legal(logits_65: np.ndarray, legal_actions: tuple[int, ...]) -> np.ndarray:
    """Numerically stable masked softmax over `legal_actions`."""
    n = len(legal_actions)
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    if n == 1:
        return np.ones((1,), dtype=np.float64)
    sub = np.array([float(logits_65[a]) for a in legal_actions], dtype=np.float64)
    sub -= sub.max()
    exp_s = np.exp(sub)
    denom = float(exp_s.sum())
    if denom <= 0.0 or not math.isfinite(denom):
        return np.full((n,), 1.0 / float(n), dtype=np.float64)
    return exp_s / denom


def _to_numpy_f32(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def _unpack_eval_output(
    out: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize evaluator output into `(disc [B], wdl_probs [B,3], pol_logits [B,65], lam [B], gate [B])`."""
    if isinstance(out, HopfOutput):
        disc = _to_numpy_f32(out.disc_diff).reshape(-1)
        wdl_probs = _to_numpy_f32(F.softmax(out.wdl_logits.float(), dim=-1))
        pol = _to_numpy_f32(out.policy_logits)
        lam = _to_numpy_f32(out.laminar_disc_diff).reshape(-1)
        gate = _to_numpy_f32(out.gate_z2).reshape(-1)
        return disc, wdl_probs, pol, lam, gate

    if isinstance(out, dict):
        disc = _to_numpy_f32(out["disc_diff"]).reshape(-1)
        if "wdl_probs" in out:
            wdl_probs = _to_numpy_f32(out["wdl_probs"])
        else:
            wl = out["wdl_logits"]
            if isinstance(wl, torch.Tensor):
                wdl_probs = _to_numpy_f32(F.softmax(wl.float(), dim=-1))
            else:
                arr = np.asarray(wl, dtype=np.float32)
                arr = arr - arr.max(axis=-1, keepdims=True)
                e = np.exp(arr)
                wdl_probs = e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)
        pol = _to_numpy_f32(out["policy_logits"])
        lam = _to_numpy_f32(out["laminar_disc_diff"]).reshape(-1) if "laminar_disc_diff" in out else disc
        gate = _to_numpy_f32(out["gate_z2"]).reshape(-1) if "gate_z2" in out else np.zeros_like(disc)
        return disc, wdl_probs, pol, lam, gate

    if isinstance(out, (tuple, list)) and len(out) >= 3:
        disc = _to_numpy_f32(out[0]).reshape(-1)
        wl = out[1]
        if isinstance(wl, torch.Tensor):
            # Detect whether probabilities or logits (probs sum to ~1 and are in [0,1])
            wdl_probs = _to_numpy_f32(F.softmax(wl.float(), dim=-1))
        else:
            arr = np.asarray(wl, dtype=np.float32)
            if arr.min() >= 0.0 and np.allclose(arr.sum(axis=-1), 1.0, atol=1e-3):
                wdl_probs = arr
            else:
                arr = arr - arr.max(axis=-1, keepdims=True)
                e = np.exp(arr)
                wdl_probs = e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)
        pol = _to_numpy_f32(out[2])
        lam = _to_numpy_f32(out[3]).reshape(-1) if len(out) >= 4 else disc
        gate = _to_numpy_f32(out[4]).reshape(-1) if len(out) >= 5 else np.zeros_like(disc)
        return disc, wdl_probs, pol, lam, gate

    raise TypeError(f"Unsupported evaluator output type: {type(out)!r}")


class BatchedPUCTPlayer:
    """Batched Virtual-Loss PUCT-MCTS Othello player implementing the `OthelloPlayer` protocol.

    Accepts either a standard PyTorch `nn.Module` (`HopfOthelloNet` / `IsoFlopResNet`) or an
    optional accelerated `evaluator` hook (e.g. `CudaGraphEvaluator`) for ultra-fast batched
    BF16 GPU inference.
    """

    def __init__(
        self,
        model: Optional[nn.Module] = None,
        config: Optional[MCTSConfig] = None,
        name: str = "BatchedPUCT",
        device: Optional[str | torch.device] = None,
        evaluator: Optional[Callable[..., Any] | Any] = None,
        seed: Optional[int] = None,
    ) -> None:
        if model is None and evaluator is None:
            raise ValueError("Provide at least one of `model` or `evaluator`.")

        self.cfg = config or MCTSConfig()
        self.model = model
        self.evaluator = evaluator
        self.name = name
        self.stats = MCTSStats()
        self._rng = np.random.default_rng(seed)

        if device is not None:
            self.device = torch.device(device)
            if self.model is not None:
                self.model.to(self.device)
        elif self.model is not None:
            try:
                self.device = next(self.model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")
        elif self.evaluator is not None and hasattr(self.evaluator, "device"):
            self.device = torch.device(self.evaluator.device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.model is not None:
            self.model.eval()

        self.amp_enabled = bool(self.cfg.use_amp) and (self.device.type == "cuda")
        self.amp_dtype = (
            torch.bfloat16
            if (self.amp_enabled and torch.cuda.is_bf16_supported())
            else torch.float16
        )

        # Determine Keldysh-MPC support on raw HopfOthelloNet or CudaGraphEvaluator(HopfOthelloNet)
        self._supports_keldysh_mpc = False
        self._mpc_stage = int(self.cfg.mpc_stage)
        _mpc_model = (
            self.model
            if isinstance(self.model, (HopfOthelloNet, HopfV5SpinorNet))
            else getattr(self.evaluator, "model", None)
        )
        if isinstance(_mpc_model, (HopfOthelloNet, HopfV5SpinorNet)) and self.cfg.use_keldysh_mpc:
            mcfg = _mpc_model.cfg
            if isinstance(_mpc_model, HopfOthelloNet):
                n_lam = mcfg.num_stages + (1 if getattr(_mpc_model, "spinor_loop", None) is not None else 0)
            else:
                n_lam = mcfg.num_blocks
            if self._mpc_stage >= n_lam and n_lam > 0:
                self._mpc_stage = max(1, n_lam - 1)
            self._supports_keldysh_mpc = (self._mpc_stage < n_lam) or (
                self._mpc_stage == n_lam and mcfg.use_z2_soliton
            )

    def reset_stats(self) -> None:
        self.stats.reset()

    def _raw_eval_batch(
        self,
        Ps: Sequence[int],
        Os: Sequence[int],
        max_stage: Optional[int] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run one batched evaluation through `evaluator` or `model` (in BF16/AMP on CUDA)."""
        n = len(Ps)
        if n == 0:
            empty_1d = np.empty((0,), dtype=np.float32)
            return (
                empty_1d,
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 65), dtype=np.float32),
                empty_1d,
                empty_1d,
            )

        self.stats.nn_eval_batches += 1

        # Custom evaluator hook path (e.g. CudaGraphEvaluator)
        if self.evaluator is not None:
            if hasattr(self.evaluator, "evaluate_bitboards"):
                return _unpack_eval_output(self.evaluator.evaluate_bitboards(Ps, Os))
            if hasattr(self.evaluator, "eval_boards"):
                return _unpack_eval_output(self.evaluator.eval_boards(Ps, Os))

        p_arr = np.asarray(Ps, dtype=np.uint64)
        o_arr = np.asarray(Os, dtype=np.uint64)

        disc_out = np.empty((n,), dtype=np.float32)
        wdl_out = np.empty((n, 3), dtype=np.float32)
        pol_out = np.empty((n, 65), dtype=np.float32)
        lam_out = np.empty((n,), dtype=np.float32)
        gate_out = np.empty((n,), dtype=np.float32)

        non_blocking = self.device.type == "cuda"
        step = max(1, int(self.cfg.max_eval_batch))

        with torch.inference_mode():
            for start in range(0, n, step):
                end = min(n, start + step)
                sp_np, gl_np = extract_features_batch(p_arr[start:end], o_arr[start:end])
                x_sp = torch.from_numpy(sp_np).to(self.device, non_blocking=non_blocking)
                x_gl = torch.from_numpy(gl_np).to(self.device, non_blocking=non_blocking)

                if self.evaluator is not None:
                    if hasattr(self.evaluator, "evaluate"):
                        try:
                            raw = self.evaluator.evaluate(x_sp, x_gl, max_stage=max_stage)
                        except TypeError:
                            raw = self.evaluator.evaluate(x_sp, x_gl)
                    else:
                        try:
                            raw = self.evaluator(x_sp, x_gl, max_stage=max_stage)
                        except TypeError:
                            raw = self.evaluator(x_sp, x_gl)
                else:
                    assert self.model is not None
                    with torch.amp.autocast(
                        device_type=self.device.type,
                        dtype=self.amp_dtype,
                        enabled=self.amp_enabled,
                    ):
                        if isinstance(self.model, (HopfOthelloNet, HopfV5SpinorNet)):
                            raw = self.model(
                                x_sp,
                                x_gl,
                                max_stage=max_stage,
                                soliton_skip_threshold=(
                                    self.cfg.soliton_skip_threshold if max_stage is None else None
                                ),
                            )
                        else:
                            raw = self.model(x_sp, x_gl)

                d, w, p, lm, g = _unpack_eval_output(raw)
                disc_out[start:end] = d
                wdl_out[start:end] = w
                pol_out[start:end] = p
                lam_out[start:end] = lm
                gate_out[start:end] = g

        return disc_out, wdl_out, pol_out, lam_out, gate_out

    def _eval_leaves_with_keldysh_mpc(
        self,
        nodes: list[_MCTSNode],
        ref_discs: list[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate unexpanded leaves with optional native Keldysh-MPC early exit.

        Clearly decisive/refuted leaves whose shallow stage-`mpc_stage` disc estimate deviates
        by more than `mpc_margin` discs from their parent reference exit early without paying
        for late Keldysh stages or Z2 soliton refinement; contested PV leaves run the full net.
        """
        n = len(nodes)
        self.stats.nn_eval_leaves += n
        Ps = [nd.P for nd in nodes]
        Os = [nd.O for nd in nodes]

        if not self._supports_keldysh_mpc or n == 0:
            return self._raw_eval_batch(Ps, Os, max_stage=None)

        # Pass 1: Fast shallow Keldysh screen
        disc, wdl, pol, lam, gate = self._raw_eval_batch(Ps, Os, max_stage=self._mpc_stage)

        # Keep leaves within mpc_margin discs of parent's expected disc score
        margin = float(self.cfg.mpc_margin)
        survivors = [
            i for i in range(n) if abs(float(disc[i]) - float(ref_discs[i])) <= margin
        ]
        pruned = n - len(survivors)
        self.stats.leaves_pruned_keldysh_mpc += pruned

        if survivors:
            s_Ps = [Ps[i] for i in survivors]
            s_Os = [Os[i] for i in survivors]
            sd, sw, sp, sl, sg = self._raw_eval_batch(s_Ps, s_Os, max_stage=None)
            for j, idx in enumerate(survivors):
                disc[idx] = sd[j]
                wdl[idx] = sw[j]
                pol[idx] = sp[j]
                lam[idx] = sl[j]
                gate[idx] = sg[j]

        return disc, wdl, pol, lam, gate

    def _expand_node(
        self,
        node: _MCTSNode,
        disc: float,
        wdl_probs: np.ndarray,
        policy_logits: np.ndarray,
        laminar_disc: float,
        gate_z2: float,
        add_noise: bool = False,
    ) -> None:
        """Populate priors and neural value estimates on an unexpanded node."""
        priors = _softmax_legal(policy_logits, node.legal_actions)
        if add_noise and len(node.legal_actions) > 1 and self.cfg.dirichlet_eps > 0.0:
            noise = self._rng.dirichlet(
                np.full(len(node.legal_actions), self.cfg.dirichlet_alpha, dtype=np.float64)
            )
            eps = float(self.cfg.dirichlet_eps)
            priors = (1.0 - eps) * priors + eps * noise

        node.priors = priors
        node.value_disc = float(max(-64.0, min(64.0, disc)))
        wdl_val = float(wdl_probs[2] - wdl_probs[0])
        node.value_u = wdl_val + self.cfg.score_weight * math.tanh(node.value_disc / 24.0)
        node.laminar_disc = float(max(-64.0, min(64.0, laminar_disc)))
        node.gate_z2 = float(gate_z2)
        node.is_expanded = True

    def _select_child(self, node: _MCTSNode) -> tuple[int, _MCTSNode]:
        """Select the highest-PUCT legal child with virtual-loss awareness & soliton-modulated FPU."""
        assert node.priors is not None
        actions = node.legal_actions
        if len(actions) == 1:
            act = actions[0]
            child = node.children.get(act)
            if child is None:
                child = self._make_child(node, act)
                node.children[act] = child
            return act, child

        # Compute FPU from visited policy mass (KataGo-style), relaxed on high-Z2 tactical nodes
        visited_prior_sum = 0.0
        for idx, act in enumerate(actions):
            ch = node.children.get(act)
            if ch is not None and (ch.N + ch.in_flight) > 0:
                visited_prior_sum += float(node.priors[idx])

        parent_q = (node.W_u / float(node.N)) if node.N > 0 else node.value_u
        soliton_relief = 1.0 - self.cfg.soliton_fpu_scale * min(1.0, max(0.0, node.gate_z2))
        fpu_u = parent_q - self.cfg.fpu_reduction * soliton_relief * math.sqrt(
            max(0.0, visited_prior_sum)
        )

        sqrt_parent = math.sqrt(float(node.N + node.total_in_flight) + 1.0)
        c_puct = self.cfg.c_puct
        vloss = self.cfg.virtual_loss

        best_score = -1e18
        best_act = actions[0]
        best_child: Optional[_MCTSNode] = None

        for idx, act in enumerate(actions):
            prior = float(node.priors[idx])
            ch = node.children.get(act)
            if ch is None:
                q_parent = fpu_u
                denom = 1.0
            else:
                eff_n = ch.N + ch.in_flight
                if eff_n == 0:
                    q_parent = fpu_u
                elif ch.N == 0:
                    # Unexpanded node already in flight: penalize by virtual loss
                    q_parent = -vloss
                else:
                    # Child stores W_u from child's view; virtual loss is +vloss in child's view
                    # (so parent sees a lower Q value while in flight).
                    eff_w_child = ch.W_u + ch.in_flight * vloss
                    q_parent = -eff_w_child / float(eff_n)
                denom = 1.0 + float(eff_n)

            score = q_parent + c_puct * prior * (sqrt_parent / denom)
            if score > best_score:
                best_score = score
                best_act = act
                best_child = ch

        if best_child is None:
            best_child = self._make_child(node, best_act)
            node.children[best_act] = best_child
        return best_act, best_child

    def _make_child(self, node: _MCTSNode, action: int) -> _MCTSNode:
        if action == PASS_ACTION:
            return _MCTSNode(node.O, node.P)
        next_P, next_O = bb.apply_move(node.P, node.O, action)
        return _MCTSNode(next_P, next_O)

    def _solve_exact_node(self, node: _MCTSNode) -> None:
        """Solve a leaf node 100% exactly via C++20 `exact_solve` and cache in-tree."""
        if node.is_terminal:
            node.exact_utility = exact_disc_to_utility(node.exact_disc, self.cfg.score_weight)
            node.is_exact = True
            node.is_expanded = True
            return
        exact_val, _ = bb.exact_solve(node.P, node.O)
        self.stats.exact_endgame_calls += 1
        node.exact_disc = float(exact_val)
        node.exact_utility = exact_disc_to_utility(node.exact_disc, self.cfg.score_weight)
        node.value_disc = node.exact_disc
        node.value_u = node.exact_utility
        node.is_exact = True
        node.is_expanded = True

    @staticmethod
    def _backup_path(
        root: _MCTSNode,
        path: list[tuple[_MCTSNode, _MCTSNode]],
        leaf_u: float,
        leaf_disc: float,
    ) -> None:
        """Revert virtual losses along `path` and backpropagate alternating-sign `(u, disc)`."""
        cur_u = float(leaf_u)
        cur_d = float(leaf_disc)

        # Backup leaf -> ... -> root; every edge flips perspective by -1
        for parent, child in reversed(path):
            child.in_flight -= 1
            parent.total_in_flight -= 1
            child.N += 1
            child.W_u += cur_u
            child.W_disc += cur_d
            cur_u = -cur_u
            cur_d = -cur_d

        root.N += 1
        root.W_u += cur_u
        root.W_disc += cur_d

    def search(
        self,
        P: int,
        O: int,
        temperature: float = 0.0,
        add_noise: bool = False,
    ) -> MCTSResult:
        """Run Batched Virtual-Loss PUCT-MCTS from `(P, O)` and return full `MCTSResult`."""
        t0 = time.perf_counter()
        self.stats.positions_searched += 1

        root = _MCTSNode(P, O)
        visit_policy = np.zeros((65,), dtype=np.float32)

        # 1. Exact Terminal fast path
        if root.is_terminal:
            self.stats.terminal_hits += 1
            u_term = exact_disc_to_utility(root.exact_disc, self.cfg.score_weight)
            self.stats.elapsed_sec += time.perf_counter() - t0
            return MCTSResult(
                best_move=-1,
                root_disc_est=root.exact_disc,
                root_q=u_term,
                visit_policy_65=visit_policy,
                visits_per_move={},
                stats=self.stats,
                laminar_disc_est=root.exact_disc,
                gate_z2=0.0,
                exact_solved=True,
            )

        # 2. Exact Endgame Handoff at root (100% mathematically optimal move & score!)
        if self.cfg.exact_endgame_empties > 0 and root.empties <= self.cfg.exact_endgame_empties:
            self.stats.exact_endgame_calls += 1
            if root.is_pass_node:
                opp_val, _ = bb.exact_solve(O, P)
                ex_disc = float(-opp_val)
                visit_policy[PASS_ACTION] = 1.0
                self.stats.elapsed_sec += time.perf_counter() - t0
                return MCTSResult(
                    best_move=-1,
                    root_disc_est=ex_disc,
                    root_q=exact_disc_to_utility(ex_disc, self.cfg.score_weight),
                    visit_policy_65=visit_policy,
                    visits_per_move={PASS_ACTION: 1},
                    stats=self.stats,
                    laminar_disc_est=ex_disc,
                    gate_z2=0.0,
                    exact_solved=True,
                )

            best_sq, ex_disc_i, _ = bb.exact_best_move(P, O)
            ex_disc = float(ex_disc_i)
            if best_sq < 0:
                best_sq = root.legal_actions[0]
            visit_policy[best_sq] = 1.0
            visits_map = {a: (1 if a == best_sq else 0) for a in root.legal_actions}
            self.stats.elapsed_sec += time.perf_counter() - t0
            return MCTSResult(
                best_move=best_sq,
                root_disc_est=ex_disc,
                root_q=exact_disc_to_utility(ex_disc, self.cfg.score_weight),
                visit_policy_65=visit_policy,
                visits_per_move=visits_map,
                stats=self.stats,
                laminar_disc_est=ex_disc,
                gate_z2=0.0,
                exact_solved=True,
            )

        # 3. Expand root node via neural network (full precision, never MPC-pruned at root)
        self.stats.nn_eval_leaves += 1
        d0, w0, p0, lam0, g0 = self._raw_eval_batch([P], [O], max_stage=None)
        self._expand_node(
            root,
            disc=float(d0[0]),
            wdl_probs=w0[0],
            policy_logits=p0[0],
            laminar_disc=float(lam0[0]),
            gate_z2=float(g0[0]),
            add_noise=add_noise,
        )
        root.N = 1
        root.W_u = root.value_u
        root.W_disc = root.value_disc

        # Forced pass at midgame root: no branching choice to search, return exact pass policy
        if root.is_pass_node:
            visit_policy[PASS_ACTION] = 1.0
            self.stats.elapsed_sec += time.perf_counter() - t0
            return MCTSResult(
                best_move=-1,
                root_disc_est=root.value_disc,
                root_q=root.value_u,
                visit_policy_65=visit_policy,
                visits_per_move={PASS_ACTION: 1},
                stats=self.stats,
                laminar_disc_est=root.laminar_disc,
                gate_z2=root.gate_z2,
                exact_solved=False,
            )

        # 4. Virtual-Loss Batched PUCT Simulation Loop
        n_sims = max(1, int(self.cfg.num_simulations))
        batch_cap = max(1, int(self.cfg.batch_leaves))
        exact_thresh = int(self.cfg.exact_endgame_empties)
        sims_done = 0

        while sims_done < n_sims:
            rem = n_sims - sims_done
            # Cap wave 1 to root branching factor to eliminate unnecessary root-leaf collisions
            if sims_done == 0:
                cur_batch = min(batch_cap, rem, len(root.legal_actions))
            else:
                cur_batch = min(batch_cap, rem)

            immediate_backups: list[tuple[list[tuple[_MCTSNode, _MCTSNode]], float, float]] = []
            pending_nn: list[tuple[list[tuple[_MCTSNode, _MCTSNode]], _MCTSNode, float]] = []

            for _ in range(cur_batch):
                node = root
                path: list[tuple[_MCTSNode, _MCTSNode]] = []

                while node.is_expanded and not node.is_exact and not node.is_terminal:
                    _, child = self._select_child(node)
                    child.in_flight += 1
                    node.total_in_flight += 1
                    path.append((node, child))
                    node = child

                if node.is_terminal:
                    self.stats.terminal_hits += 1
                    if node.exact_utility == 0.0 and node.exact_disc != 0.0:
                        node.exact_utility = exact_disc_to_utility(
                            node.exact_disc, self.cfg.score_weight
                        )
                    immediate_backups.append((path, node.exact_utility, node.exact_disc))
                elif node.is_exact:
                    self.stats.exact_cache_hits += 1
                    immediate_backups.append((path, node.exact_utility, node.exact_disc))
                elif exact_thresh > 0 and node.empties <= exact_thresh:
                    self._solve_exact_node(node)
                    immediate_backups.append((path, node.exact_utility, node.exact_disc))
                else:
                    # Reference disc estimate from leaf's perspective (negated parent mean)
                    if path:
                        par = path[-1][0]
                        par_disc = (par.W_disc / float(par.N)) if par.N > 0 else par.value_disc
                        ref_disc = -par_disc
                    else:
                        ref_disc = root.value_disc
                    pending_nn.append((path, node, ref_disc))

            # Evaluate deduplicated unexpanded leaves in ONE batched GPU forward pass
            if pending_nn:
                unique_nodes: list[_MCTSNode] = []
                unique_refs: list[float] = []
                seen_ids: set[int] = set()
                for _, leaf, rdisc in pending_nn:
                    lid = id(leaf)
                    if lid not in seen_ids:
                        seen_ids.add(lid)
                        unique_nodes.append(leaf)
                        unique_refs.append(rdisc)

                disc_b, wdl_b, pol_b, lam_b, gate_b = self._eval_leaves_with_keldysh_mpc(
                    unique_nodes, unique_refs
                )
                for idx, leaf in enumerate(unique_nodes):
                    self._expand_node(
                        leaf,
                        disc=float(disc_b[idx]),
                        wdl_probs=wdl_b[idx],
                        policy_logits=pol_b[idx],
                        laminar_disc=float(lam_b[idx]),
                        gate_z2=float(gate_b[idx]),
                        add_noise=False,
                    )

                for path, leaf, _ in pending_nn:
                    self._backup_path(root, path, leaf.value_u, leaf.value_disc)

            for path, u_val, d_val in immediate_backups:
                self._backup_path(root, path, u_val, d_val)

            sims_done += cur_batch
            self.stats.simulations_total += cur_batch

        # 5. Assemble visit distribution & select root move
        actions = root.legal_actions
        visits_arr = np.zeros((len(actions),), dtype=np.float64)
        q_arr = np.full((len(actions),), -1e9, dtype=np.float64)
        visits_map: dict[int, int] = {}

        for idx, act in enumerate(actions):
            ch = root.children.get(act)
            v_cnt = ch.N if ch is not None else 0
            visits_arr[idx] = float(v_cnt)
            visits_map[act] = int(v_cnt)
            if ch is not None and ch.N > 0:
                q_arr[idx] = -ch.W_u / float(ch.N)
            elif root.priors is not None:
                q_arr[idx] = -1e6 + float(root.priors[idx])

        total_visits = float(visits_arr.sum())
        if total_visits > 0.0:
            probs = visits_arr / total_visits
        elif root.priors is not None:
            probs = root.priors.copy()
        else:
            probs = np.full((len(actions),), 1.0 / float(len(actions)), dtype=np.float64)

        for idx, act in enumerate(actions):
            visit_policy[act] = float(probs[idx])

        if temperature <= 1e-4:
            # Argmax visits, tie-broken by highest root-perspective Q value
            max_v = float(visits_arr.max())
            tied = np.flatnonzero(visits_arr >= max_v - 1e-9)
            best_idx = int(tied[int(np.argmax(q_arr[tied]))])
        else:
            # Temperature-scaled visit sampling (log-space for stability)
            positive = visits_arr > 0.0
            if np.any(positive):
                log_p = np.full_like(visits_arr, -1e18)
                log_p[positive] = np.log(visits_arr[positive]) / float(temperature)
                log_p -= log_p.max()
                samp = np.exp(log_p)
                samp /= samp.sum()
            else:
                samp = probs / probs.sum()
            best_idx = int(self._rng.choice(len(actions), p=samp))

        chosen_action = actions[best_idx]
        best_move = -1 if chosen_action == PASS_ACTION else int(chosen_action)

        # Minimax-sharpened root disc estimate when greedy, visit-weighted mean when sampling
        best_ch = root.children.get(chosen_action)
        if temperature <= 1e-4 and best_ch is not None and best_ch.N > 0:
            root_disc_est = float(max(-64.0, min(64.0, -best_ch.W_disc / float(best_ch.N))))
            root_q = float(-best_ch.W_u / float(best_ch.N))
        else:
            root_disc_est = float(max(-64.0, min(64.0, root.W_disc / float(max(1, root.N)))))
            root_q = float(root.W_u / float(max(1, root.N)))

        self.stats.elapsed_sec += time.perf_counter() - t0
        return MCTSResult(
            best_move=best_move,
            root_disc_est=root_disc_est,
            root_q=root_q,
            visit_policy_65=visit_policy,
            visits_per_move=visits_map,
            stats=self.stats,
            laminar_disc_est=root.laminar_disc,
            gate_z2=root.gate_z2,
            exact_solved=False,
        )

    def select_move(self, P: int, O: int) -> int:
        """OthelloPlayer protocol method: pick legal square in `[0..63]` or `-1` on forced pass."""
        moves = bb.legal_moves_list(P, O)
        if not moves:
            self.stats.positions_searched += 1
            return -1
        if len(moves) == 1:
            self.stats.positions_searched += 1
            return moves[0]
        return self.search(P, O, temperature=0.0, add_noise=False).best_move
