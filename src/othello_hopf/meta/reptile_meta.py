"""Task-Partitioned Reptile / FOMAML Meta-Learning for Othello Opening & Phase Regimes.

Provides:
- `OthelloTask`: strictly `game_id`-isolated tactical task cluster with disjoint support/query splits.
- `partition_tasks_by_regime`: partitions an `OthelloPositionDataset` into distinct
  `(phase_bucket × tactical_hardness_regime × opening_signature)` tasks with ZERO game leakage.
- `split_tasks_meta`: partitions tasks into disjoint `meta_train_tasks` and `meta_val_tasks`.
- `ReptileMetaTrainer`: BF16-safe (FP32 master weights + BF16/FP16 autocast) first-order Reptile
  and FOMAML meta-trainer using `KeldyshFreeEnergyLoss`, cosine meta-step schedule, and optional
  standard ERM warm-start.
- `train_erm_baseline`: matched-step standard ERM baseline over the exact same meta-train task pool.
- `evaluate_few_shot_adaptation`: evaluates zero-shot MAE and K-step adapted MAE on strictly
  held-out tasks while guaranteeing bit-for-bit restoration of original model weights.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data.dataset import (
    OthelloBatchCollator,
    OthelloPositionDataset,
    split_dataset_by_game,
)
from ..game import bitboard as bb
from ..losses.free_energy import FreeEnergyConfig, KeldyshFreeEnergyLoss, disc_diff_to_wdl_target

# Center 4x4 mask (d3..e6 region) used for opening structure signature
_CENTER16_MASK = 0x00003C3C3C3C0000


@dataclass
class OthelloTask:
    """A game-ID-isolated tactical distribution task with support/query splits."""

    task_id: int
    name: str
    phase_bucket: str
    hardness_regime: str
    opening_cluster: int
    dataset: OthelloPositionDataset
    support_ds: OthelloPositionDataset
    query_ds: OthelloPositionDataset
    game_ids: tuple[int, ...]

    def summary(self) -> dict[str, Any]:
        ds_sum = self.dataset.summary()
        return {
            "task_id": self.task_id,
            "name": self.name,
            "phase_bucket": self.phase_bucket,
            "hardness_regime": self.hardness_regime,
            "opening_cluster": self.opening_cluster,
            "num_games": len(self.game_ids),
            "num_positions": len(self.dataset),
            "support_positions": len(self.support_ds),
            "query_positions": len(self.query_ds),
            "mean_empties": round(float(ds_sum["mean_empties"]), 1),
            "mean_hardness": round(float(ds_sum["mean_hardness"]), 3),
        }


def _empties_array(dataset: OthelloPositionDataset) -> np.ndarray:
    occ = dataset.P | dataset.O
    return np.array([64 - int(x).bit_count() for x in occ], dtype=np.int32)


def _game_opening_signature(P: int, O: int) -> float:
    """Deterministic D4-invariant scalar opening signature combining center compaction & mobility."""
    cp, co = bb.canonical_d4_key(P, O)
    occ = cp | co
    center_ratio = bb.popcount(occ & _CENTER16_MASK) / max(1.0, float(bb.popcount(occ)))
    mob_sum = (bb.popcount(bb.legal_moves(cp, co)) + bb.popcount(bb.legal_moves(co, cp))) / 32.0
    # Mix structural features with a low-weight canonical bit hash for smooth tie-breaking
    hash_bits = ((cp ^ (co * 0x9E3779B97F4A7C15)) & 0xFFFF) / 65536.0
    return float(2.0 * center_ratio + 1.0 * mob_sum + 0.15 * hash_bits)


def _split_task_support_query(
    task_ds: OthelloPositionDataset,
    query_frac: float,
    seed: int,
) -> tuple[OthelloPositionDataset, OthelloPositionDataset]:
    """Split a task into disjoint support & query sets, strictly by game_id when >=2 games."""
    unique_gids = np.unique(task_ds.game_id)
    if unique_gids.size >= 2:
        sup, qry = split_dataset_by_game(task_ds, val_frac=query_frac, seed=seed)
        if len(sup) > 0 and len(qry) > 0:
            return sup, qry

    # Fallback only when a tiny task contains literally 1 game
    n = len(task_ds)
    if n <= 1:
        return task_ds, task_ds
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_q = max(1, min(n - 1, int(round(n * query_frac))))
    return task_ds.subset(perm[n_q:]), task_ds.subset(perm[:n_q])


def partition_tasks_by_regime(
    dataset: OthelloPositionDataset,
    num_tasks: int = 8,
    query_frac: float = 0.25,
    min_positions_per_task: int = 16,
    phase_specialization: bool = True,
    seed: int = 42,
) -> list[OthelloTask]:
    """Partition an `OthelloPositionDataset` into `num_tasks` game-ID-disjoint tactical tasks.

    Guarantees:
    1. Strict `game_id` isolation: no `game_id` ever appears in more than one task.
    2. Strategic regime diversity: games are clustered across
       `(tactical hardness regime × opening signature × phase focus)` so each task represents a
       distinct Othello distribution (quiet vs sharp, compact vs open, early/late midgame/endgame).
    3. Every task has its own internal `support_ds` and `query_ds` (also game-ID-disjoint
       whenever the task has >=2 games).
    """
    if len(dataset) == 0:
        raise ValueError("Cannot partition an empty dataset into meta-learning tasks.")
    if num_tasks < 1:
        raise ValueError(f"num_tasks must be >= 1, got {num_tasks}")

    empties = _empties_array(dataset)
    unique_games = np.unique(dataset.game_id)
    n_games = int(unique_games.size)
    eff_tasks = min(int(num_tasks), n_games)

    # Compute per-game regime descriptors: (opening_sig, mean_hardness, mean_empties)
    game_indices: dict[int, np.ndarray] = {}
    game_feats: list[tuple[int, float, float, float]] = []
    for g in unique_games:
        gid = int(g)
        idxs = np.flatnonzero(dataset.game_id == gid)
        game_indices[gid] = idxs
        # Earliest position in this game = maximum empties
        open_idx = int(idxs[int(np.argmax(empties[idxs]))])
        open_sig = _game_opening_signature(int(dataset.P[open_idx]), int(dataset.O[open_idx]))
        mean_hard = float(dataset.hardness[idxs].mean())
        mean_emp = float(empties[idxs].mean())
        game_feats.append((gid, mean_hard, open_sig, mean_emp))

    # Choose clean grid factors: hardness_bins x opening_bins x phase_bins ~= eff_tasks
    phase_specs: list[tuple[str, int, int]] = [
        ("early_midgame", 34, 60),
        ("late_midgame", 16, 35),
        ("endgame", 0, 17),
    ]
    if eff_tasks >= 6:
        n_hard = 2
        n_phase = 3 if phase_specialization else 1
        n_open = max(1, int(math.ceil(eff_tasks / float(n_hard * n_phase))))
    elif eff_tasks >= 4:
        n_hard = 2
        n_phase = 2 if phase_specialization else 1
        n_open = 1
        phase_specs = [("midgame", 22, 60), ("late_endgame", 0, 23)]
    else:
        n_hard = min(2, eff_tasks)
        n_phase = 1
        n_open = max(1, int(math.ceil(eff_tasks / float(n_hard))))
        phase_specs = [("all_phases", 0, 64)]

    # 1. Split games by tactical hardness quantile (quiet vs sharp)
    sorted_by_hard = sorted(game_feats, key=lambda x: (x[1], x[2], x[0]))
    hard_groups = [
        sorted_by_hard[i * n_games // n_hard : (i + 1) * n_games // n_hard]
        for i in range(n_hard)
    ]

    # 2. Sub-partition each hardness group by opening signature into target task cells
    raw_cells: list[tuple[str, int, tuple[str, int, int], list[int]]] = []
    hard_labels = ("quiet", "sharp") if n_hard == 2 else ("all",)

    # Distribute total eff_tasks across hardness groups proportionally
    tasks_per_hard = [
        max(1, (eff_tasks + (1 if h < (eff_tasks % n_hard) else 0)) // n_hard)
        for h in range(n_hard)
    ]

    for h_idx, h_group in enumerate(hard_groups):
        if not h_group:
            continue
        h_label = hard_labels[min(h_idx, len(hard_labels) - 1)]
        sub_count = min(tasks_per_hard[h_idx], len(h_group))
        # Sort by opening signature so adjacent games share opening geometry
        sorted_open = sorted(h_group, key=lambda x: (x[2], x[3], x[0]))
        for s_idx in range(sub_count):
            lo = s_idx * len(sorted_open) // sub_count
            hi = (s_idx + 1) * len(sorted_open) // sub_count
            chunk = sorted_open[lo:hi]
            if not chunk:
                continue
            p_spec = phase_specs[s_idx % len(phase_specs)]
            open_cluster = s_idx // len(phase_specs)
            raw_cells.append((h_label, open_cluster, p_spec, [c[0] for c in chunk]))

    tasks: list[OthelloTask] = []
    for tid, (h_label, open_cluster, (p_name, p_lo, p_hi), gids) in enumerate(raw_cells):
        all_idxs = np.concatenate([game_indices[g] for g in gids])
        if phase_specialization and p_name != "all_phases":
            p_mask = (empties[all_idxs] >= p_lo) & (empties[all_idxs] <= p_hi)
            cand_idxs = all_idxs[p_mask]
            # Keep phase slice only if it has enough positions AND preserves >=2 games when possible
            if (
                cand_idxs.size >= min_positions_per_task
                and (len(gids) < 2 or np.unique(dataset.game_id[cand_idxs]).size >= 2)
            ):
                chosen_idxs = cand_idxs
                eff_phase = p_name
            else:
                chosen_idxs = all_idxs
                eff_phase = "all_phases"
        else:
            chosen_idxs = all_idxs
            eff_phase = p_name

        task_ds = dataset.subset(chosen_idxs)
        sup_ds, qry_ds = _split_task_support_query(task_ds, query_frac=query_frac, seed=seed + tid)
        name = f"t{tid:02d}_{eff_phase}_{h_label}_open{open_cluster}"
        tasks.append(
            OthelloTask(
                task_id=tid,
                name=name,
                phase_bucket=eff_phase,
                hardness_regime=h_label,
                opening_cluster=open_cluster,
                dataset=task_ds,
                support_ds=sup_ds,
                query_ds=qry_ds,
                game_ids=tuple(sorted(int(g) for g in np.unique(task_ds.game_id))),
            )
        )

    return tasks


def split_tasks_meta(
    tasks: Sequence[OthelloTask],
    val_frac: float = 0.25,
    seed: int = 42,
) -> tuple[list[OthelloTask], list[OthelloTask]]:
    """Split tasks into strictly disjoint `meta_train_tasks` and `meta_val_tasks`."""
    n = len(tasks)
    if n < 2:
        raise ValueError(f"Need at least 2 tasks to split meta-train and meta-val, got {n}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, min(n - 1, int(round(n * val_frac))))
    val_idx = set(int(i) for i in perm[:n_val])
    train_tasks = [tasks[i] for i in range(n) if i not in val_idx]
    val_tasks = [tasks[i] for i in range(n) if i in val_idx]
    return train_tasks, val_tasks


# ---------------------------------------------------------------------------
# Internal Batched Eval & Inner-Loop Adaptation Helpers (BF16-Safe)
# ---------------------------------------------------------------------------

def _amp_config(device: torch.device, use_amp: bool) -> tuple[bool, torch.dtype]:
    enabled = bool(use_amp) and (device.type == "cuda")
    dtype = (
        torch.bfloat16
        if (enabled and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    return enabled, dtype


def _eval_dataset_metrics(
    model: nn.Module,
    dataset: OthelloPositionDataset,
    loss_fn: KeldyshFreeEnergyLoss,
    device: torch.device,
    batch_size: int = 128,
    use_amp: bool = True,
) -> dict[str, float]:
    if len(dataset) == 0:
        return {"mae": 0.0, "loss": 0.0, "wdl_acc": 0.0, "mae_laminar": 0.0}

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=OthelloBatchCollator(augment_d4=False),
    )
    amp_enabled, amp_dtype = _amp_config(device, use_amp)
    non_blocking = device.type == "cuda"

    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_abs = 0.0
    total_lam_abs = 0.0
    total_wdl_ok = 0
    total_n = 0

    try:
        with torch.inference_mode():
            for batch in loader:
                x_sp = batch["spatial"].to(device, non_blocking=non_blocking)
                x_gl = batch["global"].to(device, non_blocking=non_blocking)
                y_disc = batch["disc_target"].to(device, non_blocking=non_blocking)
                y_pol = batch["policy_target"].to(device, non_blocking=non_blocking)
                lmask = batch["legal_mask"].to(device, non_blocking=non_blocking)

                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
                ):
                    out = model(x_sp, x_gl)
                    loss, _ = loss_fn(out, y_disc, y_pol, lmask)

                bs = int(y_disc.shape[0])
                total_loss += float(loss.item()) * bs
                total_abs += float((out.disc_diff.float() - y_disc.float()).abs().sum().item())
                total_lam_abs += float(
                    (out.laminar_disc_diff.float() - y_disc.float()).abs().sum().item()
                )
                wdl_pred = out.wdl_logits.argmax(dim=-1)
                wdl_tgt = disc_diff_to_wdl_target(y_disc)
                total_wdl_ok += int((wdl_pred == wdl_tgt).sum().item())
                total_n += bs
    finally:
        if was_training:
            model.train()

    denom = max(1, total_n)
    return {
        "mae": total_abs / denom,
        "mae_laminar": total_lam_abs / denom,
        "loss": total_loss / denom,
        "wdl_acc": total_wdl_ok / denom,
    }


def _sample_task_batch(
    dataset: OthelloPositionDataset,
    batch_size: int,
    rng: np.random.Generator,
    collator: OthelloBatchCollator,
) -> dict[str, torch.Tensor]:
    n = len(dataset)
    replace = n < batch_size
    idxs = rng.choice(n, size=min(batch_size, n) if not replace else batch_size, replace=replace)
    items = [dataset[int(i)] for i in idxs]
    return collator(items)


def _snapshot_state_fp32(model: nn.Module) -> dict[str, torch.Tensor]:
    """Exact bit-for-bit clone of full model `state_dict` (preserving exact dtypes & devices)."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _restore_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    model.load_state_dict({k: v.clone() for k, v in state.items()}, strict=True)


# ---------------------------------------------------------------------------
# Reptile / FOMAML Meta-Trainer
# ---------------------------------------------------------------------------

@dataclass
class ReptileConfig:
    """Hyperparameters for BF16-safe Reptile / FOMAML Meta-Training."""

    algorithm: Literal["reptile", "fomaml"] = "reptile"
    meta_iters: int = 40
    meta_batch_size: int = 4
    inner_steps: int = 5
    inner_lr: float = 1e-3
    inner_optimizer: Literal["adamw", "sgd"] = "adamw"
    inner_weight_decay: float = 1e-4
    meta_lr: float = 0.20          # Initial Reptile beta (or outer AdamW LR for FOMAML, e.g. 1e-3)
    meta_lr_min: float = 0.02      # Final cosine-annealed meta step
    inner_batch_size: int = 64
    grad_clip: float = 1.0
    augment_d4: bool = True
    erm_warmstart_steps: int = 0
    erm_warmstart_lr: float = 1e-3
    eval_every: int = 10
    use_amp: bool = True
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MetaTrainReport:
    """Summary metrics and history from `ReptileMetaTrainer.train`."""

    algorithm: str
    meta_iters: int
    total_inner_steps: int
    initial_meta_val_loss: float
    final_meta_val_loss: float
    initial_meta_val_mae: float
    final_meta_val_mae: float
    elapsed_sec: float
    history: list[dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ReptileMetaTrainer:
    """BF16-safe first-order Reptile / FOMAML meta-trainer using `KeldyshFreeEnergyLoss`."""

    def __init__(
        self,
        model: nn.Module,
        config: Optional[ReptileConfig] = None,
        loss_config: Optional[FreeEnergyConfig] = None,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.cfg = config or ReptileConfig()
        self.loss_fn = KeldyshFreeEnergyLoss(loss_config or FreeEnergyConfig())

        if device is None:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Keep master weights strictly in FP32 so small meta-steps never underflow under BF16 autocast
        self.model = model.float().to(self.device)
        self.amp_enabled, self.amp_dtype = _amp_config(self.device, self.cfg.use_amp)
        self._scaler = torch.amp.GradScaler(
            device="cuda",
            enabled=(self.amp_enabled and self.amp_dtype == torch.float16),
        )

    def _cosine_meta_lr(self, step: int) -> float:
        t = max(0, min(step, max(1, self.cfg.meta_iters)))
        frac = 0.5 * (1.0 + math.cos(math.pi * float(t) / float(max(1, self.cfg.meta_iters))))
        return float(self.cfg.meta_lr_min + (self.cfg.meta_lr - self.cfg.meta_lr_min) * frac)

    def _make_inner_optimizer(self) -> torch.optim.Optimizer:
        if self.cfg.inner_optimizer == "sgd":
            return torch.optim.SGD(
                self.model.parameters(),
                lr=self.cfg.inner_lr,
                momentum=0.0,
                weight_decay=self.cfg.inner_weight_decay,
            )
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.inner_lr,
            weight_decay=self.cfg.inner_weight_decay,
        )

    def _inner_step(
        self,
        batch: dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
    ) -> float:
        non_blocking = self.device.type == "cuda"
        x_sp = batch["spatial"].to(self.device, non_blocking=non_blocking)
        x_gl = batch["global"].to(self.device, non_blocking=non_blocking)
        y_disc = batch["disc_target"].to(self.device, non_blocking=non_blocking)
        y_pol = batch["policy_target"].to(self.device, non_blocking=non_blocking)
        lmask = batch["legal_mask"].to(self.device, non_blocking=non_blocking)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled
        ):
            out = self.model(x_sp, x_gl)
            loss, _ = self.loss_fn(out, y_disc, y_pol, lmask)

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss encountered during meta inner step: {loss.item()}")

        if self._scaler.is_enabled():
            self._scaler.scale(loss).backward()
            if self.cfg.grad_clip > 0.0:
                self._scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self._scaler.step(optimizer)
            self._scaler.update()
        else:
            loss.backward()
            if self.cfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            optimizer.step()

        return float(loss.item())

    def _erm_warmstart(
        self,
        meta_train_tasks: Sequence[OthelloTask],
        rng: np.random.Generator,
        collator: OthelloBatchCollator,
        verbose: bool,
    ) -> None:
        if self.cfg.erm_warmstart_steps <= 0:
            return
        opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.erm_warmstart_lr,
            weight_decay=self.cfg.inner_weight_decay,
        )
        self.model.train()
        losses = []
        for _ in range(self.cfg.erm_warmstart_steps):
            task = meta_train_tasks[int(rng.integers(0, len(meta_train_tasks)))]
            batch = _sample_task_batch(task.support_ds, self.cfg.inner_batch_size, rng, collator)
            losses.append(self._inner_step(batch, opt))
        if verbose:
            print(
                f"[ReptileMetaTrainer] ERM warm-start ({self.cfg.erm_warmstart_steps} steps) | "
                f"mean_loss={float(np.mean(losses)):.3f}"
            )

    def _eval_meta_val_aggregate(
        self,
        meta_val_tasks: Sequence[OthelloTask],
    ) -> tuple[float, float]:
        if not meta_val_tasks:
            return 0.0, 0.0
        losses = []
        maes = []
        for task in meta_val_tasks:
            m = _eval_dataset_metrics(
                self.model,
                task.query_ds,
                self.loss_fn,
                self.device,
                batch_size=max(64, self.cfg.inner_batch_size),
                use_amp=self.cfg.use_amp,
            )
            losses.append(m["loss"])
            maes.append(m["mae"])
        return float(np.mean(losses)), float(np.mean(maes))

    def train(
        self,
        meta_train_tasks: Sequence[OthelloTask],
        meta_val_tasks: Optional[Sequence[OthelloTask]] = None,
        verbose: bool = True,
    ) -> MetaTrainReport:
        """Run Reptile or FOMAML meta-training across `meta_train_tasks`."""
        if not meta_train_tasks:
            raise ValueError("meta_train_tasks cannot be empty.")

        t0 = time.perf_counter()
        c = self.cfg
        rng = np.random.default_rng(c.seed)
        torch.manual_seed(c.seed)
        collator = OthelloBatchCollator(augment_d4=c.augment_d4, seed=c.seed)

        val_tasks = list(meta_val_tasks) if meta_val_tasks is not None else []
        init_val_loss, init_val_mae = self._eval_meta_val_aggregate(val_tasks)

        self._erm_warmstart(meta_train_tasks, rng, collator, verbose=verbose)

        outer_opt: Optional[torch.optim.Optimizer] = None
        if c.algorithm == "fomaml":
            outer_opt = torch.optim.AdamW(self.model.parameters(), lr=c.meta_lr, weight_decay=0.0)

        history: list[dict[str, float]] = []
        total_inner_steps = 0
        non_blocking = self.device.type == "cuda"

        for it in range(1, c.meta_iters + 1):
            beta = self._cosine_meta_lr(it - 1)
            meta_batch_n = min(c.meta_batch_size, len(meta_train_tasks))
            chosen_idx = rng.choice(len(meta_train_tasks), size=meta_batch_n, replace=False)

            base_params = {
                name: p.detach().float().clone()
                for name, p in self.model.named_parameters()
                if p.requires_grad
            }
            base_state = _snapshot_state_fp32(self.model)

            accum: dict[str, torch.Tensor] = {
                name: torch.zeros_like(val, dtype=torch.float32)
                for name, val in base_params.items()
            }
            iter_inner_losses: list[float] = []

            self.model.train()
            for ti in chosen_idx:
                task = meta_train_tasks[int(ti)]
                _restore_state(self.model, base_state)
                inner_opt = self._make_inner_optimizer()

                for _k in range(c.inner_steps):
                    batch = _sample_task_batch(task.support_ds, c.inner_batch_size, rng, collator)
                    l_val = self._inner_step(batch, inner_opt)
                    iter_inner_losses.append(l_val)
                    total_inner_steps += 1

                if c.algorithm == "reptile":
                    with torch.no_grad():
                        for name, p in self.model.named_parameters():
                            if name in accum:
                                accum[name].add_(p.detach().float() - base_params[name])
                else:
                    # First-Order MAML: gradient on task's held-out query batch at theta_i^(K)
                    q_batch = _sample_task_batch(task.query_ds, c.inner_batch_size, rng, collator)
                    x_sp = q_batch["spatial"].to(self.device, non_blocking=non_blocking)
                    x_gl = q_batch["global"].to(self.device, non_blocking=non_blocking)
                    y_disc = q_batch["disc_target"].to(self.device, non_blocking=non_blocking)
                    y_pol = q_batch["policy_target"].to(self.device, non_blocking=non_blocking)
                    lmask = q_batch["legal_mask"].to(self.device, non_blocking=non_blocking)

                    self.model.zero_grad(set_to_none=True)
                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled
                    ):
                        out_q = self.model(x_sp, x_gl)
                        q_loss, _ = self.loss_fn(out_q, y_disc, y_pol, lmask)
                    q_loss.backward()
                    with torch.no_grad():
                        for name, p in self.model.named_parameters():
                            if name in accum and p.grad is not None:
                                accum[name].add_(p.grad.detach().float())

            # Apply meta-update strictly in FP32
            _restore_state(self.model, base_state)
            inv_m = 1.0 / float(meta_batch_n)
            if c.algorithm == "reptile":
                with torch.no_grad():
                    for name, p in self.model.named_parameters():
                        if name in accum:
                            p.data.copy_(
                                (base_params[name] + beta * inv_m * accum[name]).to(p.dtype)
                            )
            else:
                assert outer_opt is not None
                for pg in outer_opt.param_groups:
                    pg["lr"] = beta
                outer_opt.zero_grad(set_to_none=True)
                for name, p in self.model.named_parameters():
                    if name in accum:
                        p.grad = (inv_m * accum[name]).to(p.dtype)
                if c.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), c.grad_clip)
                outer_opt.step()

            # Verify no NaNs/Infs crept into parameters
            for p in self.model.parameters():
                if not torch.isfinite(p).all():
                    raise FloatingPointError(f"Non-finite parameter after meta iter {it}")

            if it == 1 or it == c.meta_iters or (c.eval_every > 0 and it % c.eval_every == 0):
                v_loss, v_mae = self._eval_meta_val_aggregate(val_tasks)
                entry = {
                    "meta_iter": float(it),
                    "meta_lr": round(beta, 5),
                    "inner_loss": round(float(np.mean(iter_inner_losses)), 4),
                    "meta_val_loss": round(v_loss, 4),
                    "meta_val_mae": round(v_mae, 4),
                }
                history.append(entry)
                if verbose:
                    print(
                        f"[{c.algorithm.upper()}] iter {it:03d}/{c.meta_iters:03d} | "
                        f"beta={beta:.4f} | inner_loss={entry['inner_loss']:.3f} | "
                        f"meta_val_loss={v_loss:.3f} | meta_val_mae={v_mae:.3f}"
                    )

        final_val_loss, final_val_mae = self._eval_meta_val_aggregate(val_tasks)
        self.model.eval()
        return MetaTrainReport(
            algorithm=c.algorithm,
            meta_iters=c.meta_iters,
            total_inner_steps=total_inner_steps,
            initial_meta_val_loss=init_val_loss,
            final_meta_val_loss=final_val_loss,
            initial_meta_val_mae=init_val_mae,
            final_meta_val_mae=final_val_mae,
            elapsed_sec=time.perf_counter() - t0,
            history=history,
        )


def train_erm_baseline(
    model: nn.Module,
    meta_train_tasks: Sequence[OthelloTask],
    total_steps: int,
    lr: float = 1e-3,
    batch_size: int = 64,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    augment_d4: bool = True,
    use_amp: bool = True,
    seed: int = 42,
    device: Optional[str | torch.device] = None,
) -> nn.Module:
    """Train a matched-step standard ERM baseline copy on the pooled `meta_train_tasks`."""
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    erm = copy.deepcopy(model).float().to(dev)
    erm.train()

    # Pool support splits from all meta-train tasks (zero leakage from meta-val tasks)
    all_P = np.concatenate([t.support_ds.P for t in meta_train_tasks])
    all_O = np.concatenate([t.support_ds.O for t in meta_train_tasks])
    all_d = np.concatenate([t.support_ds.disc_target for t in meta_train_tasks])
    all_m = np.concatenate([t.support_ds.best_move for t in meta_train_tasks])
    all_h = np.concatenate([t.support_ds.hardness for t in meta_train_tasks])
    all_g = np.concatenate([t.support_ds.game_id for t in meta_train_tasks])
    pooled = OthelloPositionDataset(all_P, all_O, all_d, all_m, all_h, all_g)

    loss_fn = KeldyshFreeEnergyLoss(FreeEnergyConfig())
    opt = torch.optim.AdamW(erm.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps))
    amp_enabled, amp_dtype = _amp_config(dev, use_amp)
    scaler = torch.amp.GradScaler(
        device="cuda", enabled=(amp_enabled and amp_dtype == torch.float16)
    )

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    collator = OthelloBatchCollator(augment_d4=augment_d4, seed=seed)
    non_blocking = dev.type == "cuda"

    for _ in range(max(1, total_steps)):
        batch = _sample_task_batch(pooled, batch_size, rng, collator)
        x_sp = batch["spatial"].to(dev, non_blocking=non_blocking)
        x_gl = batch["global"].to(dev, non_blocking=non_blocking)
        y_disc = batch["disc_target"].to(dev, non_blocking=non_blocking)
        y_pol = batch["policy_target"].to(dev, non_blocking=non_blocking)
        lmask = batch["legal_mask"].to(dev, non_blocking=non_blocking)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
            out = erm(x_sp, x_gl)
            loss, _ = loss_fn(out, y_disc, y_pol, lmask)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip > 0.0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(erm.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(erm.parameters(), grad_clip)
            opt.step()
        sched.step()

    erm.eval()
    return erm


# ---------------------------------------------------------------------------
# Held-Out Few-Shot Adaptation Benchmark (Strict Bit-for-Bit Weight Restoration)
# ---------------------------------------------------------------------------

@dataclass
class FewShotEvalReport:
    """Zero-shot vs K-step few-shot adaptation performance across held-out unseen tasks."""

    k_steps: int
    inner_lr: float
    num_tasks: int
    mean_zero_shot_mae: float
    mean_adapted_mae: float
    mean_adaptation_gain: float
    mean_zero_shot_loss: float
    mean_adapted_loss: float
    mean_zero_shot_wdl_acc: float
    mean_adapted_wdl_acc: float
    mean_step_maes: list[float]
    per_task: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_few_shot_adaptation(
    model: nn.Module,
    heldout_tasks: Sequence[OthelloTask],
    k_steps: int = 5,
    inner_lr: float = 1e-3,
    batch_size: int = 64,
    inner_optimizer: Literal["adamw", "sgd"] = "adamw",
    grad_clip: float = 1.0,
    augment_d4: bool = False,
    use_amp: bool = True,
    seed: int = 42,
    device: Optional[str | torch.device] = None,
) -> FewShotEvalReport:
    """Evaluate zero-shot MAE and K-step few-shot adapted MAE on strictly held-out unseen tasks.

    Guarantees exact bit-for-bit restoration of `model`'s original weights & training mode
    after every task and upon return (even on exceptions).
    """
    if not heldout_tasks:
        raise ValueError("heldout_tasks cannot be empty.")

    dev = torch.device(device) if device is not None else next(model.parameters()).device
    loss_fn = KeldyshFreeEnergyLoss(FreeEnergyConfig())
    amp_enabled, amp_dtype = _amp_config(dev, use_amp)
    non_blocking = dev.type == "cuda"

    orig_state = _snapshot_state_fp32(model)
    orig_training = model.training

    per_task_rows: list[dict[str, Any]] = []
    step_mae_matrix: list[list[float]] = []

    try:
        for t_idx, task in enumerate(heldout_tasks):
            _restore_state(model, orig_state)
            task_rng = np.random.default_rng(seed + 97 * t_idx)
            collator = OthelloBatchCollator(augment_d4=augment_d4, seed=seed + 97 * t_idx)

            # 1. Zero-shot evaluation on held-out query set
            m0 = _eval_dataset_metrics(
                model, task.query_ds, loss_fn, dev, batch_size=max(64, batch_size), use_amp=use_amp
            )
            step_maes = [m0["mae"]]

            # 2. K inner-loop adaptation steps on task's support set
            if inner_optimizer == "sgd":
                opt: torch.optim.Optimizer = torch.optim.SGD(model.parameters(), lr=inner_lr)
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=inner_lr, weight_decay=1e-4)

            scaler = torch.amp.GradScaler(
                device="cuda", enabled=(amp_enabled and amp_dtype == torch.float16)
            )
            mk = m0
            for _step in range(max(0, k_steps)):
                model.train()
                batch = _sample_task_batch(task.support_ds, batch_size, task_rng, collator)
                x_sp = batch["spatial"].to(dev, non_blocking=non_blocking)
                x_gl = batch["global"].to(dev, non_blocking=non_blocking)
                y_disc = batch["disc_target"].to(dev, non_blocking=non_blocking)
                y_pol = batch["policy_target"].to(dev, non_blocking=non_blocking)
                lmask = batch["legal_mask"].to(dev, non_blocking=non_blocking)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled
                ):
                    out = model(x_sp, x_gl)
                    loss, _ = loss_fn(out, y_disc, y_pol, lmask)

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    if grad_clip > 0.0:
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip > 0.0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    opt.step()

                mk = _eval_dataset_metrics(
                    model, task.query_ds, loss_fn, dev, batch_size=max(64, batch_size), use_amp=use_amp
                )
                step_maes.append(mk["mae"])

            step_mae_matrix.append(step_maes)
            per_task_rows.append(
                {
                    "task_id": task.task_id,
                    "name": task.name,
                    "phase_bucket": task.phase_bucket,
                    "hardness_regime": task.hardness_regime,
                    "support_n": len(task.support_ds),
                    "query_n": len(task.query_ds),
                    "zero_shot_mae": round(m0["mae"], 4),
                    "adapted_mae": round(mk["mae"], 4),
                    "adaptation_gain": round(m0["mae"] - mk["mae"], 4),
                    "zero_shot_loss": round(m0["loss"], 4),
                    "adapted_loss": round(mk["loss"], 4),
                    "zero_shot_wdl_acc": round(m0["wdl_acc"], 4),
                    "adapted_wdl_acc": round(mk["wdl_acc"], 4),
                    "step_maes": [round(x, 4) for x in step_maes],
                }
            )
            # Clean restore after every task
            _restore_state(model, orig_state)
    finally:
        _restore_state(model, orig_state)
        model.train(orig_training)

    mean_zero_mae = float(np.mean([r["zero_shot_mae"] for r in per_task_rows]))
    mean_adap_mae = float(np.mean([r["adapted_mae"] for r in per_task_rows]))
    mean_zero_loss = float(np.mean([r["zero_shot_loss"] for r in per_task_rows]))
    mean_adap_loss = float(np.mean([r["adapted_loss"] for r in per_task_rows]))
    mean_zero_wdl = float(np.mean([r["zero_shot_wdl_acc"] for r in per_task_rows]))
    mean_adap_wdl = float(np.mean([r["adapted_wdl_acc"] for r in per_task_rows]))
    mean_steps = np.mean(np.asarray(step_mae_matrix, dtype=np.float64), axis=0).tolist()

    return FewShotEvalReport(
        k_steps=int(k_steps),
        inner_lr=float(inner_lr),
        num_tasks=len(per_task_rows),
        mean_zero_shot_mae=round(mean_zero_mae, 4),
        mean_adapted_mae=round(mean_adap_mae, 4),
        mean_adaptation_gain=round(mean_zero_mae - mean_adap_mae, 4),
        mean_zero_shot_loss=round(mean_zero_loss, 4),
        mean_adapted_loss=round(mean_adap_loss, 4),
        mean_zero_shot_wdl_acc=round(mean_zero_wdl, 4),
        mean_adapted_wdl_acc=round(mean_adap_wdl, 4),
        mean_step_maes=[round(float(x), 4) for x in mean_steps],
        per_task=per_task_rows,
    )
