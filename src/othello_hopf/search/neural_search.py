"""Batched 1-ply and 2-ply neural NegaMax search with native Keldysh-MPC early exit & exact endgame handoff."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..game import bitboard as bb
from ..game.features import extract_features_batch
from ..models.hopf_net import HopfOthelloNet
from ..models.hopf_v5 import HopfV5SpinorNet


@dataclass
class SearchStats:
    """Instrumentation counters for neural search & native Keldysh-MPC pruning."""

    positions_searched: int = 0
    leaves_total: int = 0
    leaves_pruned_keldysh_mpc: int = 0
    exact_endgame_calls: int = 0

    @property
    def mpc_prune_rate(self) -> float:
        if self.leaves_total <= 0:
            return 0.0
        return float(self.leaves_pruned_keldysh_mpc) / float(self.leaves_total)

    def reset(self) -> None:
        self.positions_searched = 0
        self.leaves_total = 0
        self.leaves_pruned_keldysh_mpc = 0
        self.exact_endgame_calls = 0

    def to_dict(self) -> dict[str, int | float]:
        return {
            "positions_searched": int(self.positions_searched),
            "leaves_total": int(self.leaves_total),
            "leaves_pruned_keldysh_mpc": int(self.leaves_pruned_keldysh_mpc),
            "exact_endgame_calls": int(self.exact_endgame_calls),
            "mpc_prune_rate": round(self.mpc_prune_rate, 4),
        }


class NeuralOthelloPlayer:
    """1-ply and 2-ply batched NegaMax player with native Keldysh-MPC early exit.

    Features:
    - Exact 1-ply and 2-ply batched NegaMax (with exact forced-pass / double-turn semantics).
    - Native Keldysh-MPC early exit: screens all candidate leaves in a single batched pass
      using shallow Keldysh stage `max_stage=mpc_stage`, prunes branches & sibling leaves outside
      `mpc_margin` discs of the shallow minimax envelope, and runs full-stage + Z2 soliton
      refinement only on surviving PV leaves.
    - Optional `soliton_skip_threshold` for skipping Z2 refinement on laminar batches.
    - Optional C++20 exact endgame solver handoff when `empties <= exact_endgame_empties`.
    - Exact terminal score evaluation (terminal positions are never evaluated by the neural net).
    - Automatic Mixed Precision (AMP) on CUDA devices.
    """

    def __init__(
        self,
        model: nn.Module,
        name: str = "NeuralPlayer",
        depth: int = 1,
        device: Optional[str | torch.device] = None,
        use_keldysh_mpc: bool = True,
        mpc_stage: int = 2,
        mpc_margin: float = 6.0,
        mpc_at_1ply: bool = False,
        soliton_skip_threshold: Optional[float] = None,
        exact_endgame_empties: int = 0,
        use_amp: bool = True,
        batch_size: int = 512,
    ) -> None:
        if depth not in (0, 1, 2):
            raise ValueError(f"NeuralOthelloPlayer supports depth in (0, 1, 2), got {depth}")
        if mpc_stage < 0:
            raise ValueError(f"mpc_stage must be >= 0, got {mpc_stage}")
        if mpc_margin < 0.0:
            raise ValueError(f"mpc_margin must be >= 0.0, got {mpc_margin}")

        self.model = model
        self.name = name
        self.depth = int(depth)
        self.use_keldysh_mpc = bool(use_keldysh_mpc)
        self.mpc_stage = int(mpc_stage)
        self.mpc_margin = float(mpc_margin)
        self.mpc_at_1ply = bool(mpc_at_1ply)
        self.soliton_skip_threshold = soliton_skip_threshold
        self.exact_endgame_empties = int(exact_endgame_empties)
        self.batch_size = max(1, int(batch_size))
        self.stats = SearchStats()

        if device is None:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
            self.model.to(self.device)

        self.model.eval()
        self.amp_enabled = bool(use_amp) and (self.device.type == "cuda")
        self.amp_dtype = (
            torch.bfloat16
            if (self.amp_enabled and torch.cuda.is_bf16_supported())
            else torch.float16
        )

        # Keldysh-MPC only applies when the model actually has deeper stages beyond mpc_stage
        if isinstance(self.model, (HopfOthelloNet, HopfV5SpinorNet)) and self.use_keldysh_mpc:
            cfg = self.model.cfg
            if isinstance(self.model, HopfOthelloNet):
                n_lam = cfg.num_stages + (1 if getattr(self.model, "spinor_loop", None) is not None else 0)
            else:
                n_lam = cfg.num_blocks
            if self.mpc_stage >= n_lam and n_lam > 0:
                self.mpc_stage = max(1, n_lam - 1)
            has_deeper = (self.mpc_stage < n_lam) or (
                self.mpc_stage == n_lam and cfg.use_z2_soliton
            )
            self._supports_keldysh_mpc = has_deeper
        else:
            self._supports_keldysh_mpc = False

    def reset_stats(self) -> None:
        self.stats.reset()

    def evaluate_positions(
        self,
        Ps: Sequence[int] | np.ndarray,
        Os: Sequence[int] | np.ndarray,
        max_stage: Optional[int] = None,
    ) -> np.ndarray:
        """Evaluate a batch of non-terminal player-relative boards `(P, O)` into disc diffs `[N]`."""
        n = len(Ps)
        if n == 0:
            return np.empty((0,), dtype=np.float32)

        p_arr = np.asarray(Ps, dtype=np.uint64)
        o_arr = np.asarray(Os, dtype=np.uint64)
        out_scores = np.empty((n,), dtype=np.float32)

        non_blocking = self.device.type == "cuda"
        with torch.inference_mode():
            for start in range(0, n, self.batch_size):
                end = min(n, start + self.batch_size)
                sp_np, gl_np = extract_features_batch(p_arr[start:end], o_arr[start:end])
                x_sp = torch.from_numpy(sp_np).to(self.device, non_blocking=non_blocking)
                x_gl = torch.from_numpy(gl_np).to(self.device, non_blocking=non_blocking)
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled
                ):
                    res = self.model(
                        x_sp,
                        x_gl,
                        max_stage=max_stage,
                        soliton_skip_threshold=self.soliton_skip_threshold if max_stage is None else None,
                    )
                out_scores[start:end] = res.disc_diff.float().cpu().numpy()

        return out_scores

    def _select_move_policy(self, P: int, O: int, moves: list[int]) -> tuple[int, float]:
        sp_np, gl_np = extract_features_batch([P], [O])
        x_sp = torch.from_numpy(sp_np).to(self.device)
        x_gl = torch.from_numpy(gl_np).to(self.device)
        self.stats.leaves_total += 1
        with torch.inference_mode():
            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled
            ):
                res = self.model(
                    x_sp,
                    x_gl,
                    max_stage=None,
                    soliton_skip_threshold=self.soliton_skip_threshold,
                )
            logits = res.policy_logits[0].float().cpu().numpy()
            val = float(res.disc_diff[0].item())
        best_sq = max(moves, key=lambda sq: float(logits[sq]))
        return best_sq, val

    def _search_1ply(self, P: int, O: int, moves: list[int]) -> tuple[int, float]:
        n_moves = len(moves)
        exact_scores: dict[int, float] = {}
        leaf_move_idx: list[int] = []
        leaf_Ps: list[int] = []
        leaf_Os: list[int] = []
        leaf_signs: list[float] = []

        for idx, sq in enumerate(moves):
            p1, o1 = bb.apply_move(P, O, sq)
            lm1 = bb.legal_moves(p1, o1)
            if lm1 == 0:
                if bb.legal_moves(o1, p1) == 0:
                    # Terminal position: exact score from root P's view
                    exact_scores[idx] = float(-bb.terminal_score(p1, o1))
                else:
                    # Opponent forced to pass: root P moves again -> sign +1
                    leaf_move_idx.append(idx)
                    leaf_Ps.append(o1)
                    leaf_Os.append(p1)
                    leaf_signs.append(1.0)
            else:
                # Normal opponent turn -> sign -1
                leaf_move_idx.append(idx)
                leaf_Ps.append(p1)
                leaf_Os.append(o1)
                leaf_signs.append(-1.0)

        n_leaves = len(leaf_Ps)
        self.stats.leaves_total += n_leaves

        root_scores = np.full(n_moves, -1e9, dtype=np.float64)
        for idx, sc in exact_scores.items():
            root_scores[idx] = sc

        if n_leaves > 0:
            signs_arr = np.asarray(leaf_signs, dtype=np.float64)
            # At 1-ply (~8-12 moves), all children fit in one single GPU batch; pruning saves
            # zero wall-time while risking blunders unless explicitly requested via mpc_at_1ply=True.
            if self._supports_keldysh_mpc and self.mpc_at_1ply and n_leaves > 1:
                shallow_raw = self.evaluate_positions(leaf_Ps, leaf_Os, max_stage=self.mpc_stage)
                shallow_root = signs_arr * shallow_raw.astype(np.float64)

                best_shallow = float(shallow_root.max())
                if exact_scores:
                    best_shallow = max(best_shallow, max(exact_scores.values()))

                cutoff = best_shallow - self.mpc_margin
                survivor_pos = [k for k in range(n_leaves) if shallow_root[k] >= cutoff]

                # Ensure at least top-1 non-terminal survivor if no terminal move exceeds cutoff
                if not survivor_pos and not exact_scores:
                    survivor_pos = [int(np.argmax(shallow_root))]

                pruned = n_leaves - len(survivor_pos)
                self.stats.leaves_pruned_keldysh_mpc += pruned

                if survivor_pos:
                    surv_Ps = [leaf_Ps[k] for k in survivor_pos]
                    surv_Os = [leaf_Os[k] for k in survivor_pos]
                    full_raw = self.evaluate_positions(surv_Ps, surv_Os, max_stage=None)
                    for j, k in enumerate(survivor_pos):
                        root_scores[leaf_move_idx[k]] = float(signs_arr[k] * float(full_raw[j]))
            else:
                full_raw = self.evaluate_positions(leaf_Ps, leaf_Os, max_stage=None)
                for k in range(n_leaves):
                    root_scores[leaf_move_idx[k]] = float(signs_arr[k] * float(full_raw[k]))

        best_idx = int(np.argmax(root_scores))
        return moves[best_idx], float(root_scores[best_idx])

    def _search_2ply(self, P: int, O: int, moves: list[int]) -> tuple[int, float]:
        n_moves = len(moves)

        # Per root move metadata:
        # exact_root[a] is set if child is immediately terminal
        # agg_is_max[a]: False = opponent moves at ply 2 (minimize root score);
        #                True  = opponent passed so root moves again (maximize root score).
        exact_root: dict[int, float] = {}
        agg_is_max: list[bool] = [False] * n_moves
        branch_exact_vals: list[list[float]] = [[] for _ in range(n_moves)]
        branch_leaf_ids: list[list[int]] = [[] for _ in range(n_moves)]

        leaf_Ps: list[int] = []
        leaf_Os: list[int] = []
        leaf_signs: list[float] = []

        for a, sq1 in enumerate(moves):
            p1, o1 = bb.apply_move(P, O, sq1)
            m2_list = bb.legal_moves_list(p1, o1)
            if not m2_list:
                m2_self = bb.legal_moves_list(o1, p1)
                if not m2_self:
                    # Terminal at ply 1
                    exact_root[a] = float(-bb.terminal_score(p1, o1))
                    continue
                # Forced pass by opponent: root P moves again at ply 2 -> MAX over replies
                agg_is_max[a] = True
                for sq2 in m2_self:
                    p2, o2 = bb.apply_move(o1, p1, sq2)
                    # Now p2 is opponent, o2 is root P
                    lm2 = bb.legal_moves(p2, o2)
                    if lm2 == 0:
                        if bb.legal_moves(o2, p2) == 0:
                            branch_exact_vals[a].append(float(-bb.terminal_score(p2, o2)))
                        else:
                            # Opponent passes again -> root P to move at (o2, p2), sign +1
                            lid = len(leaf_Ps)
                            branch_leaf_ids[a].append(lid)
                            leaf_Ps.append(o2)
                            leaf_Os.append(p2)
                            leaf_signs.append(1.0)
                    else:
                        # Opponent to move at (p2, o2) -> sign -1
                        lid = len(leaf_Ps)
                        branch_leaf_ids[a].append(lid)
                        leaf_Ps.append(p2)
                        leaf_Os.append(o2)
                        leaf_signs.append(-1.0)
            else:
                # Normal opponent turn at ply 2 -> MIN over replies
                agg_is_max[a] = False
                for sq2 in m2_list:
                    p2, o2 = bb.apply_move(p1, o1, sq2)
                    # Now p2 is root P, o2 is opponent
                    lm2 = bb.legal_moves(p2, o2)
                    if lm2 == 0:
                        if bb.legal_moves(o2, p2) == 0:
                            branch_exact_vals[a].append(float(bb.terminal_score(p2, o2)))
                        else:
                            # Root P forced to pass -> opponent moves at (o2, p2), sign -1
                            lid = len(leaf_Ps)
                            branch_leaf_ids[a].append(lid)
                            leaf_Ps.append(o2)
                            leaf_Os.append(p2)
                            leaf_signs.append(-1.0)
                    else:
                        # Root P to move at (p2, o2) -> sign +1
                        lid = len(leaf_Ps)
                        branch_leaf_ids[a].append(lid)
                        leaf_Ps.append(p2)
                        leaf_Os.append(o2)
                        leaf_signs.append(1.0)

        n_leaves = len(leaf_Ps)
        self.stats.leaves_total += n_leaves

        if n_leaves == 0:
            root_scores = np.full(n_moves, -1e9, dtype=np.float64)
            for a in range(n_moves):
                if a in exact_root:
                    root_scores[a] = exact_root[a]
                elif branch_exact_vals[a]:
                    root_scores[a] = (
                        max(branch_exact_vals[a]) if agg_is_max[a] else min(branch_exact_vals[a])
                    )
            best_idx = int(np.argmax(root_scores))
            return moves[best_idx], float(root_scores[best_idx])

        signs_arr = np.asarray(leaf_signs, dtype=np.float64)

        if not self._supports_keldysh_mpc:
            full_raw = self.evaluate_positions(leaf_Ps, leaf_Os, max_stage=None)
            leaf_vals = signs_arr * full_raw.astype(np.float64)
            root_scores = np.full(n_moves, -1e9, dtype=np.float64)
            for a in range(n_moves):
                if a in exact_root:
                    root_scores[a] = exact_root[a]
                    continue
                vals = list(branch_exact_vals[a])
                vals.extend(float(leaf_vals[lid]) for lid in branch_leaf_ids[a])
                root_scores[a] = max(vals) if agg_is_max[a] else min(vals)
            best_idx = int(np.argmax(root_scores))
            return moves[best_idx], float(root_scores[best_idx])

        # --- Native 2-ply Batched Keldysh-MPC Early Exit ---
        # Pass 1: Fast shallow screen of all L grandchildren in one batch
        shallow_raw = self.evaluate_positions(leaf_Ps, leaf_Os, max_stage=self.mpc_stage)
        leaf_vals = signs_arr * shallow_raw.astype(np.float64)

        # Compute shallow minimax bound for each root move
        shallow_root = np.full(n_moves, -1e9, dtype=np.float64)
        for a in range(n_moves):
            if a in exact_root:
                shallow_root[a] = exact_root[a]
                continue
            vals = list(branch_exact_vals[a])
            vals.extend(float(leaf_vals[lid]) for lid in branch_leaf_ids[a])
            shallow_root[a] = max(vals) if agg_is_max[a] else min(vals)

        alpha_sh = float(shallow_root.max())
        root_cutoff = alpha_sh - self.mpc_margin

        # Dual Keldysh-MPC pruning:
        # 1) Prune whole root branches refuted below alpha_sh - mpc_margin.
        # 2) Within surviving root branches, prune sibling replies outside mpc_margin of branch extreme.
        surviving_branches: list[int] = []
        survivor_leaf_ids: list[int] = []

        for a in range(n_moves):
            if shallow_root[a] < root_cutoff:
                continue
            surviving_branches.append(a)
            if a in exact_root:
                continue
            lids = branch_leaf_ids[a]
            if not lids:
                continue

            b_extreme = float(shallow_root[a])
            kept_in_branch: list[int] = []
            if agg_is_max[a]:
                # Root maximizes: prune leaves far below branch max
                for lid in lids:
                    if leaf_vals[lid] >= b_extreme - self.mpc_margin:
                        kept_in_branch.append(lid)
                if not kept_in_branch and not branch_exact_vals[a]:
                    kept_in_branch.append(max(lids, key=lambda lid: float(leaf_vals[lid])))
            else:
                # Opponent minimizes: prune leaves far above branch min
                for lid in lids:
                    if leaf_vals[lid] <= b_extreme + self.mpc_margin:
                        kept_in_branch.append(lid)
                if not kept_in_branch and not branch_exact_vals[a]:
                    kept_in_branch.append(min(lids, key=lambda lid: float(leaf_vals[lid])))

            survivor_leaf_ids.extend(kept_in_branch)

        if not surviving_branches:
            surviving_branches = [int(np.argmax(shallow_root))]

        pruned_leaves = n_leaves - len(survivor_leaf_ids)
        self.stats.leaves_pruned_keldysh_mpc += pruned_leaves

        # Pass 2: Full Keldysh + Z2 refinement on surviving PV leaves only
        if survivor_leaf_ids:
            surv_Ps = [leaf_Ps[lid] for lid in survivor_leaf_ids]
            surv_Os = [leaf_Os[lid] for lid in survivor_leaf_ids]
            full_raw = self.evaluate_positions(surv_Ps, surv_Os, max_stage=None)
            for j, lid in enumerate(survivor_leaf_ids):
                leaf_vals[lid] = float(signs_arr[lid] * float(full_raw[j]))

        # Final minimax selection over surviving root branches
        best_a = surviving_branches[0]
        best_val = -1e9
        for a in surviving_branches:
            if a in exact_root:
                val = exact_root[a]
            else:
                vals = list(branch_exact_vals[a])
                vals.extend(float(leaf_vals[lid]) for lid in branch_leaf_ids[a])
                val = max(vals) if agg_is_max[a] else min(vals)
            if val > best_val:
                best_val = val
                best_a = a

        return moves[best_a], float(best_val)

    def select_move_with_score(self, P: int, O: int) -> tuple[int, float]:
        """Select the best legal move and return `(best_sq, estimated_disc_diff)`."""
        self.stats.positions_searched += 1

        moves = bb.legal_moves_list(P, O)
        if not moves:
            if bb.legal_moves(O, P) == 0:
                return -1, float(bb.terminal_score(P, O))
            return -1, 0.0

        empties = 64 - bb.popcount(P | O)
        if self.exact_endgame_empties > 0 and empties <= self.exact_endgame_empties:
            self.stats.exact_endgame_calls += 1
            best_sq, exact_score, _ = bb.exact_best_move(P, O)
            return best_sq, float(exact_score)

        if self.depth == 0:
            return self._select_move_policy(P, O, moves)
        if self.depth == 1:
            return self._search_1ply(P, O, moves)
        return self._search_2ply(P, O, moves)

    def select_move(self, P: int, O: int) -> int:
        """Select a legal move square in `[0..63]` (or `-1` if forced to pass)."""
        moves = bb.legal_moves_list(P, O)
        if not moves:
            self.stats.positions_searched += 1
            return -1
        if len(moves) == 1:
            self.stats.positions_searched += 1
            return moves[0]
        sq, _ = self.select_move_with_score(P, O)
        return sq
