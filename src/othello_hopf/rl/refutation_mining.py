"""Surprise-Driven Refutation Mining & Metacognitive Curriculum (`RefutationMiner`).

Clean-room Division-3 hard-example refutation engine across Othello (8x8) and Go (9x9/19x19):
1. Inspects completed self-play games or replay batches and automatically mines **tactical
   refutation cliffs** where:
   - Realized search surprise `|v_search - v_net_prior| >= surprise_thresh`
     (default `4.0` discs on Othello / `5.0` points on Go), OR
   - Exact endgame authority (`Ex20`/`WDL27` on Othello, exact Tromp–Taylor outcome on Go)
     flips the sign of the neural prior's WDL prediction!
2. Re-expands mined pivot positions with deeper SVoI-F_BV search + exact retrograde proof to
   compute high-precision `(refutation_value, refutation_policy, search_epistemic_std)` targets.
3. Emits a curriculum sampling priority vector (`3.0x` oversampling on tactical cliffs, `3.5x`
   on WDL sign-flip blunders, `1.0x` on nominal positions) while strictly preserving `game_id`
   metadata for zero-leakage train/val partitioning in `train_hopf_v6_ddp.py`!
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.dataset import IGNORE_INDEX, OthelloPositionDataset
from ..data.go_mmap import record_to_go_state
from ..game import bitboard as bb
from ..game.features import extract_features_batch
from ..go.board import GoBoardAdapter
from ..go.gtp_engine import GoNeuralPlayer, GoSearchConfig, extract_go_raw_features, unpack_go_model_output
from ..search.championship_othello import _call_wdl_solver_if_available, _extract_model_tensors
from ..search.svoi_meta_search import SVoIMetaConfig, SVoIMetaOthelloPlayer


# ---------------------------------------------------------------------------
# 1. Configuration & Mined Refutation Schema
# ---------------------------------------------------------------------------

@dataclass
class RefutationMiningConfig:
    """Hyperparameters for surprise-driven refutation mining and curriculum weighting."""

    othello_surprise_thresh: float = 4.0   # discs
    go_surprise_thresh: float = 5.0        # Tromp–Taylor points
    prior_wdl_confident_thresh: float = 0.15  # |p_win - p_loss| threshold for sign-flip detection
    cliff_priority_weight: float = 3.0     # sampling multiplier on high-surprise tactical cliffs
    sign_flip_priority_weight: float = 3.5 # sampling multiplier on exact WDL sign-flip blunders
    base_priority_weight: float = 1.0

    # Deeper re-expansion parameters
    reexpand_cliffs: bool = True
    reexpand_sims: int = 96
    max_reexpand_per_batch: int = 256
    exact_empties: int = 20
    wdl_empties: int = 27
    exact_threads: int = 1
    eval_batch_size: int = 256
    use_amp: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MinedRefutation:
    """Single mined tactical cliff with deeper SVoI-F_BV / exact refutation targets."""

    domain: str
    index: int
    game_id: int
    ply: int
    prior_value: float
    original_target: float
    surprise: float
    wdl_sign_flipped: bool
    refutation_value: float
    refutation_policy: np.ndarray
    refutation_best_move: int
    search_epistemic_std: float
    priority_weight: float
    exact_verified: bool


@dataclass
class RefutationBatchReport:
    """Summary statistics from mining a replay batch."""

    domain: str
    total_inspected: int
    cliffs_flagged: int
    sign_flips_flagged: int
    reexpanded_count: int
    mean_surprise_all: float
    mean_surprise_cliffs: float
    cliff_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 2. `RefutationMiner`
# ---------------------------------------------------------------------------

class RefutationMiner:
    """Surprise-driven refutation miner & curriculum priority generator (Othello + Go)."""

    def __init__(
        self,
        config: Optional[RefutationMiningConfig] = None,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.cfg = config or RefutationMiningConfig()
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.amp_enabled = bool(self.cfg.use_amp and self.device.type == "cuda")
        self.amp_dtype = (
            torch.bfloat16
            if (self.amp_enabled and torch.cuda.is_bf16_supported())
            else torch.float16
        )

    # -----------------------------------------------------------------------
    # Othello Refutation Mining (`OthelloPositionDataset`)
    # -----------------------------------------------------------------------

    def _eval_othello_priors(
        self,
        model: nn.Module,
        P_arr: np.ndarray,
        O_arr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batched neural prior readout -> `(prior_disc [N], prior_wdl_val [N], prior_std [N])`."""
        n = int(P_arr.size)
        prior_disc = np.empty(n, dtype=np.float32)
        prior_wdl = np.empty(n, dtype=np.float32)
        prior_std = np.empty(n, dtype=np.float32)

        model.to(self.device).eval()
        bs = max(1, int(self.cfg.eval_batch_size))
        for start in range(0, n, bs):
            end = min(n, start + bs)
            sp_np, gl_np = extract_features_batch(P_arr[start:end], O_arr[start:end])
            x_sp = torch.from_numpy(sp_np).to(self.device)
            x_gl = torch.from_numpy(gl_np).to(self.device)
            with torch.inference_mode(), torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp_enabled,
            ):
                raw = model(x_sp, x_gl)
                disc_t, std_t, wdl_t, _ = _extract_model_tensors(raw)

            d_np = disc_t.float().reshape(-1).detach().cpu().numpy()
            w_p = F.softmax(wdl_t.float().reshape(-1, 3), dim=-1).detach().cpu().numpy()
            prior_disc[start:end] = d_np
            prior_wdl[start:end] = w_p[:, 2] - w_p[:, 0]
            if std_t is not None:
                prior_std[start:end] = np.abs(std_t.float().reshape(-1).detach().cpu().numpy())
            else:
                prior_std[start:end] = 4.0 * (1.0 - np.abs(w_p[:, 2] - w_p[:, 0]))
        return prior_disc, prior_wdl, prior_std

    def mine_othello_dataset(
        self,
        dataset: OthelloPositionDataset,
        prior_model: nn.Module,
        *,
        search_player: Optional[SVoIMetaOthelloPlayer] = None,
        update_dataset_targets: bool = True,
    ) -> tuple[OthelloPositionDataset, np.ndarray, list[MinedRefutation], RefutationBatchReport]:
        """Mine tactical refutation cliffs on an `OthelloPositionDataset` with zero game_id leakage.

        Returns:
            `(refuted_dataset, sampling_weights [N], mined_refutations, report)`
            where `refuted_dataset.game_id` is bit-for-bit identical to `dataset.game_id`!
        """
        n = len(dataset)
        if n == 0:
            empty_w = np.empty(0, dtype=np.float32)
            rep = RefutationBatchReport("othello", 0, 0, 0, 0, 0.0, 0.0, 0.0)
            return dataset, empty_w, [], rep

        prior_disc, prior_wdl, _ = self._eval_othello_priors(prior_model, dataset.P, dataset.O)
        targets = dataset.disc_target.astype(np.float32)
        surprises = np.abs(targets - prior_disc)

        # Detect WDL sign flips (either against exact endgame proof or target disc sign!)
        sign_flips = np.zeros(n, dtype=np.bool_)
        exact_verified_flags = np.zeros(n, dtype=np.bool_)
        exact_override_disc = targets.copy()

        for i in range(n):
            p_i = int(dataset.P[i])
            o_i = int(dataset.O[i])
            emp = 64 - bb.popcount(p_i | o_i)
            t_val = float(targets[i])

            # Check exact/WDL endgame sign authority on late boards
            if emp <= int(self.cfg.exact_empties):
                ex_diff, _ = bb.exact_solve(p_i, o_i)
                t_val = float(ex_diff)
                exact_override_disc[i] = t_val
                exact_verified_flags[i] = True
                surprises[i] = abs(t_val - float(prior_disc[i]))
            elif emp <= int(self.cfg.wdl_empties):
                wdl_res = _call_wdl_solver_if_available(
                    p_i, o_i, num_threads=int(self.cfg.exact_threads), time_cap_ms=50.0
                )
                if wdl_res is not None and wdl_res[1] in (-1, 0, 1):
                    exact_verified_flags[i] = True
                    # Sign flip if WDL proof strictly opposes confident prior WDL
                    if (wdl_res[1] > 0 and prior_wdl[i] < -self.cfg.prior_wdl_confident_thresh) or (
                        wdl_res[1] < 0 and prior_wdl[i] > self.cfg.prior_wdl_confident_thresh
                    ):
                        sign_flips[i] = True

            if not sign_flips[i]:
                if (t_val > 1.0 and prior_wdl[i] < -self.cfg.prior_wdl_confident_thresh) or (
                    t_val < -1.0 and prior_wdl[i] > self.cfg.prior_wdl_confident_thresh
                ):
                    sign_flips[i] = True

        cliff_mask = (surprises >= float(self.cfg.othello_surprise_thresh)) | sign_flips

        # Build priority sampling weights (strictly aligned with dataset index & game_id)
        weights = np.full(n, float(self.cfg.base_priority_weight), dtype=np.float32)
        weights[cliff_mask] = float(self.cfg.cliff_priority_weight)
        weights[sign_flips] = max(float(self.cfg.cliff_priority_weight), float(self.cfg.sign_flip_priority_weight))

        # Copy arrays so we never mutate caller's input dataset unexpectedly
        new_disc = dataset.disc_target.copy()
        new_move = dataset.best_move.copy()
        new_hard = np.maximum(dataset.hardness.astype(np.float32), surprises.astype(np.float32))
        new_gid = dataset.game_id.copy()  # strictly preserved for zero-leakage splits!

        # Select top-K most surprising cliffs for deeper SVoI-F_BV re-expansion
        cliff_indices = np.flatnonzero(cliff_mask)
        if cliff_indices.size > int(self.cfg.max_reexpand_per_batch):
            order = np.argsort(-surprises[cliff_indices])[: int(self.cfg.max_reexpand_per_batch)]
            reexpand_indices = cliff_indices[order]
        else:
            reexpand_indices = cliff_indices

        owns_player = False
        reexp_player = search_player
        if self.cfg.reexpand_cliffs and reexpand_indices.size > 0 and reexp_player is None:
            reexp_player = SVoIMetaOthelloPlayer(
                model=prior_model,
                config=SVoIMetaConfig(
                    num_simulations=int(self.cfg.reexpand_sims),
                    min_simulations=min(16, int(self.cfg.reexpand_sims)),
                    batch_leaves=8,
                    exact_root_empties=int(self.cfg.exact_empties),
                    wdl_root_empties=int(self.cfg.wdl_empties),
                    exact_leaf_empties=min(12, int(self.cfg.exact_empties)),
                    exact_threads=int(self.cfg.exact_threads),
                    use_cpp_tree=False,
                    use_amp=bool(self.cfg.use_amp),
                ),
                name="RefutationReexpander",
                device=self.device,
            )
            owns_player = True

        mined: list[MinedRefutation] = []
        reexpanded_count = 0
        try:
            for idx_np in reexpand_indices:
                idx = int(idx_np)
                p_i = int(dataset.P[idx])
                o_i = int(dataset.O[idx])
                emp = 64 - bb.popcount(p_i | o_i)
                ply = 60 - emp

                ref_val = float(exact_override_disc[idx])
                ref_mv = int(dataset.best_move[idx])
                ref_pol = np.zeros(65, dtype=np.float32)
                if 0 <= ref_mv < 65:
                    ref_pol[ref_mv] = 1.0
                epistemic_std = float(abs(ref_val - float(prior_disc[idx])))
                ex_flag = bool(exact_verified_flags[idx])

                if self.cfg.reexpand_cliffs and reexp_player is not None:
                    res = reexp_player.search(p_i, o_i, temperature=0.0, add_noise=False)
                    reexpanded_count += 1
                    ref_pol = res.visit_policy_65.astype(np.float32, copy=True)
                    if res.exact_solved:
                        ref_val = float(res.root_disc_est)
                        ex_flag = True
                        epistemic_std = 0.0
                    else:
                        # Blend SVoI re-expansion value with original target (or exact override)
                        ref_val = 0.5 * float(exact_override_disc[idx]) + 0.5 * float(res.root_disc_est)
                        epistemic_std = float(
                            max(0.25, abs(float(res.root_disc_est) - float(prior_disc[idx])))
                        )
                    if res.best_move >= 0:
                        ref_mv = int(res.best_move)
                    elif bb.legal_moves(p_i, o_i) == 0 and bb.legal_moves(o_i, p_i) != 0:
                        ref_mv = 64

                if update_dataset_targets:
                    new_disc[idx] = np.float32(ref_val)
                    if 0 <= ref_mv < 65:
                        new_move[idx] = np.int16(ref_mv)
                    new_hard[idx] = np.float32(max(float(new_hard[idx]), abs(ref_val - float(prior_disc[idx]))))

                mined.append(
                    MinedRefutation(
                        domain="othello",
                        index=idx,
                        game_id=int(new_gid[idx]),
                        ply=int(ply),
                        prior_value=float(prior_disc[idx]),
                        original_target=float(targets[idx]),
                        surprise=float(surprises[idx]),
                        wdl_sign_flipped=bool(sign_flips[idx]),
                        refutation_value=float(ref_val),
                        refutation_policy=ref_pol,
                        refutation_best_move=int(ref_mv),
                        search_epistemic_std=float(epistemic_std),
                        priority_weight=float(weights[idx]),
                        exact_verified=ex_flag,
                    )
                )
        finally:
            if owns_player and reexp_player is not None:
                reexp_player.close()

        out_ds = OthelloPositionDataset(
            P=dataset.P.copy(),
            O=dataset.O.copy(),
            disc_target=new_disc,
            best_move=new_move,
            hardness=new_hard,
            game_id=new_gid,
        )
        report = RefutationBatchReport(
            domain="othello",
            total_inspected=n,
            cliffs_flagged=int(cliff_mask.sum()),
            sign_flips_flagged=int(sign_flips.sum()),
            reexpanded_count=reexpanded_count,
            mean_surprise_all=float(surprises.mean()),
            mean_surprise_cliffs=float(surprises[cliff_mask].mean()) if np.any(cliff_mask) else 0.0,
            cliff_fraction=float(cliff_mask.mean()),
        )
        return out_ds, weights, mined, report

    # -----------------------------------------------------------------------
    # Go Refutation Mining (`go_mmap` Structured Arrays)
    # -----------------------------------------------------------------------

    def mine_go_records(
        self,
        records: np.ndarray,
        board_size: int,
        prior_model: nn.Module,
        *,
        feature_mode: str = "full",
        search_player: Optional[GoNeuralPlayer] = None,
        update_record_targets: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, list[MinedRefutation], RefutationBatchReport]:
        """Mine tactical refutation cliffs on packed `go_mmap` records while preserving `game_id`."""
        n = int(records.size)
        if n == 0:
            return (
                records.copy(),
                np.empty(0, dtype=np.float32),
                [],
                RefutationBatchReport(f"go{board_size}", 0, 0, 0, 0, 0.0, 0.0, 0.0),
            )

        adapter = GoBoardAdapter(board_size=int(board_size))
        n_act = adapter.num_points + 1
        states = [record_to_go_state(records[i], board_size) for i in range(n)]

        # Evaluate neural priors in batches
        prior_score = np.empty(n, dtype=np.float32)
        prior_win = np.empty(n, dtype=np.float32)
        prior_model.to(self.device).eval()
        bs = max(1, int(self.cfg.eval_batch_size))
        for start in range(0, n, bs):
            end = min(n, start + bs)
            chunk = states[start:end]
            if feature_mode == "raw":
                sps, gls = zip(*(extract_go_raw_features(st, adapter) for st in chunk))
                sp_np, gl_np = np.stack(sps, axis=0), np.stack(gls, axis=0)
            else:
                sp_np, gl_np = adapter.extract_features(chunk)
            x_sp = torch.from_numpy(sp_np).to(self.device)
            x_gl = torch.from_numpy(gl_np).to(self.device)
            with torch.inference_mode(), torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp_enabled,
            ):
                raw = prior_model(x_sp, x_gl)
            _, win_b, sc_b, _ = unpack_go_model_output(raw, end - start, n_act)
            prior_win[start:end] = win_b  # in [-1, 1]
            prior_score[start:end] = sc_b

        target_score = records["score_target"].astype(np.float32)
        target_win_signed = 2.0 * records["win_target"].astype(np.float32) - 1.0
        surprises = np.abs(target_score - prior_score)
        sign_flips = (
            ((target_win_signed > 0.2) & (prior_win < -self.cfg.prior_wdl_confident_thresh))
            | ((target_win_signed < -0.2) & (prior_win > self.cfg.prior_wdl_confident_thresh))
        )
        cliff_mask = (surprises >= float(self.cfg.go_surprise_thresh)) | sign_flips

        weights = np.full(n, float(self.cfg.base_priority_weight), dtype=np.float32)
        weights[cliff_mask] = float(self.cfg.cliff_priority_weight)
        weights[sign_flips] = max(float(self.cfg.cliff_priority_weight), float(self.cfg.sign_flip_priority_weight))

        out_recs = records.copy()
        cliff_indices = np.flatnonzero(cliff_mask)
        if cliff_indices.size > int(self.cfg.max_reexpand_per_batch):
            order = np.argsort(-surprises[cliff_indices])[: int(self.cfg.max_reexpand_per_batch)]
            reexpand_indices = cliff_indices[order]
        else:
            reexpand_indices = cliff_indices

        reexp_player = search_player
        if self.cfg.reexpand_cliffs and reexpand_indices.size > 0 and reexp_player is None:
            reexp_player = GoNeuralPlayer(
                model=prior_model,
                config=GoSearchConfig(
                    board_size=board_size,
                    num_simulations=min(64, int(self.cfg.reexpand_sims)),
                    batch_leaves=4,
                    allow_resign=False,
                    feature_mode=feature_mode,
                    use_cpp_tree=False,
                    use_amp=bool(self.cfg.use_amp),
                ),
                name="GoRefutationReexpander",
                device=self.device,
            )

        mined: list[MinedRefutation] = []
        reexpanded_count = 0
        for idx_np in reexpand_indices:
            idx = int(idx_np)
            st = states[idx]
            ref_val = float(target_score[idx])
            ref_pol = records["policy_target"][idx].astype(np.float32).copy()
            ref_mv = int(records["policy_move"][idx])
            epistemic_std = float(abs(ref_val - float(prior_score[idx])))

            if self.cfg.reexpand_cliffs and reexp_player is not None:
                res = reexp_player.search(st, temperature=0.0, add_noise=False)
                reexpanded_count += 1
                ref_pol = res.visit_policy.astype(np.float32, copy=True)
                ref_mv = int(res.best_action) if res.best_action >= 0 else adapter.pass_action
                ref_val = 0.5 * float(target_score[idx]) + 0.5 * float(res.root_score_est)
                epistemic_std = float(max(0.25, abs(float(res.root_score_est) - float(prior_score[idx]))))

            if update_record_targets:
                out_recs["score_target"][idx] = np.float32(ref_val)
                if float(ref_pol.sum()) > 1e-6:
                    out_recs["policy_target"][idx] = ref_pol.astype(np.float16)
                    out_recs["has_policy"][idx] = 1
                    out_recs["policy_move"][idx] = np.int16(ref_mv)

            mined.append(
                MinedRefutation(
                    domain=f"go{board_size}",
                    index=idx,
                    game_id=int(out_recs["game_id"][idx]),
                    ply=int(out_recs["ply"][idx]),
                    prior_value=float(prior_score[idx]),
                    original_target=float(target_score[idx]),
                    surprise=float(surprises[idx]),
                    wdl_sign_flipped=bool(sign_flips[idx]),
                    refutation_value=float(ref_val),
                    refutation_policy=ref_pol,
                    refutation_best_move=int(ref_mv),
                    search_epistemic_std=float(epistemic_std),
                    priority_weight=float(weights[idx]),
                    exact_verified=False,
                )
            )

        report = RefutationBatchReport(
            domain=f"go{board_size}",
            total_inspected=n,
            cliffs_flagged=int(cliff_mask.sum()),
            sign_flips_flagged=int(sign_flips.sum()),
            reexpanded_count=reexpanded_count,
            mean_surprise_all=float(surprises.mean()),
            mean_surprise_cliffs=float(surprises[cliff_mask].mean()) if np.any(cliff_mask) else 0.0,
            cliff_fraction=float(cliff_mask.mean()),
        )
        return out_recs, weights, mined, report


def compute_curriculum_weights(
    surprises: np.ndarray,
    sign_flips: Optional[np.ndarray] = None,
    *,
    surprise_thresh: float = 4.0,
    cliff_weight: float = 3.0,
    sign_flip_weight: float = 3.5,
) -> np.ndarray:
    """Pure helper generating sampling weights (`1.0` nominal, `3.0x` cliff, `3.5x` sign flip)."""
    s = np.asarray(surprises, dtype=np.float32)
    w = np.ones_like(s, dtype=np.float32)
    w[s >= float(surprise_thresh)] = float(cliff_weight)
    if sign_flips is not None:
        sf = np.asarray(sign_flips, dtype=np.bool_)
        w[sf] = max(float(cliff_weight), float(sign_flip_weight))
    return w
