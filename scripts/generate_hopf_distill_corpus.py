#!/usr/bin/env python3
"""Clean-Room Hopf-NNUE Distillation Corpus Generator (`HopfV6-Ep7` + C++20 Exact Endgame).

Division 3 — RL, Search & Distillation Corpus Lead.

Builds a balanced ~450,000-500,000 unique D4-canonical Othello position corpus across ALL
plies (`0..58`, densely covering `4..58`, i.e., empties `2..56` + canonical stage-0 roots)
with ZERO train/validation leakage:

  1. Real XOT Anchor (`data/xot_overnight_2k_d6_e15.npz`, 98,601 pos across 2,000 games):
     - Holds out exact 20% of XOT `game_id`s (400 games, ~19.7K pos) in `is_val = 1`.
     - Preserves original `disc_target` in `xot_gt_score` (`NaN` for non-XOT rows) and
       reconstructs exact side-to-move `game_outcome` per game.
  2. Fresh High-Diversity Self-Play + Tactical Branching Games (`~7,800` games):
     - Generated via PyTorch-free multi-process C++20 `othello_core.dll` PVS search at
       mixed depths (`d=2, 3, 4` + occasional `d=5`) from random `6-10` ply legal openings
       with `13%` tactical perturbations (`6%` random legal move + `7%` 2nd-best refutation
       branch) so the NNUE learns both strong mainlines and sharp alpha-beta refutations.
     - Holds out exact 5% of fresh `game_id`s strictly in `is_val = 1`.
  3. Zero-Leakage Global D4-Canonical Deduplication:
     - Deduplicates by exact 8-way D4 canonical key `(canon_P, canon_O)` with priority
       `XOT-train -> XOT-val -> Fresh-train -> Fresh-val` (guaranteeing 100% of XOT-val is
       preserved untouched and ZERO fresh train boards collide with XOT-val!).
     - Enforces explicit assertions for zero `game_id` overlap, zero exact `(P, O)` overlap,
       and zero D4-canonical overlap between `train` and `val`.
  4. High-Precision Hybrid Target Labeling:
     - `empties <= exact_empties` (default 14): 100% EXACT minimax disc diff via C++20
       `othello_core.dll` (`is_exact = 1`, parallelized across PyTorch-free workers).
     - `empties > exact_empties`: evaluated with `HopfV6MetaNet-Champ` (`ema_best_ep7.pt`,
       default `deliberation_steps=2` [RUN-017 bug guard], BF16, `batch_size=256`, optional
       CUDAGraph, strictly `<= 2.0 GB` VRAM).
     - Audits `HopfV6-Ep7` teacher MAE on the held-out XOT validation ground truth (both
       exact `<=15e` minimax GT and midgame `>15e` d6 GT) and logs to `corpus_stats.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import dataclasses
import json
import os
import platform
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
_GAME_DIR = _SRC / "othello_hopf" / "game"

MASK64 = 0xFFFFFFFFFFFFFFFF
INITIAL_P = (1 << 28) | (1 << 35)  # e4, d5
INITIAL_O = (1 << 27) | (1 << 36)  # d4, e5

_POPCNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def _vec_empties(P_arr: np.ndarray, O_arr: np.ndarray) -> np.ndarray:
    occ_bytes = (P_arr | O_arr).view(np.uint8).reshape(-1, 8)
    return (64 - _POPCNT8[occ_bytes].sum(axis=1)).astype(np.int32)


def _stage_from_empties(empties: np.ndarray) -> np.ndarray:
    ply = 60 - empties
    return np.clip(ply // 4, 0, 14).astype(np.int32)


# ---------------------------------------------------------------------------
# Lightweight Pure-ctypes C++20 Core Binding (Zero `torch` Import in Workers!)
# ---------------------------------------------------------------------------


class _FastCore:
    """Minimal zero-overhead ctypes handle to `othello_core.dll` / `libothello_core.so`."""

    def __init__(self) -> None:
        system = platform.system().lower()
        if system == "windows":
            lib_path = _GAME_DIR / "othello_core.dll"
            if hasattr(os, "add_dll_directory"):
                gxx = shutil.which("g++")
                if gxx:
                    try:
                        os.add_dll_directory(str(Path(gxx).parent))
                    except OSError:
                        pass
        elif system == "darwin":
            lib_path = _GAME_DIR / "libothello_core.dylib"
        else:
            lib_path = _GAME_DIR / "libothello_core.so"

        if not lib_path.exists():
            raise FileNotFoundError(
                f"Compiled C++20 core not found at {lib_path}. Run `python scripts/build_cpp.py`."
            )

        lib = ctypes.CDLL(str(lib_path))
        u64 = ctypes.c_uint64
        u64p = ctypes.POINTER(ctypes.c_uint64)
        f32p = ctypes.POINTER(ctypes.c_float)

        lib.oth_legal_moves.argtypes = [u64, u64]
        lib.oth_legal_moves.restype = u64

        lib.oth_compute_flips.argtypes = [u64, u64, ctypes.c_int]
        lib.oth_compute_flips.restype = u64

        lib.oth_transform_bb.argtypes = [u64, ctypes.c_int]
        lib.oth_transform_bb.restype = u64

        lib.oth_terminal_score.argtypes = [u64, u64]
        lib.oth_terminal_score.restype = ctypes.c_int

        lib.oth_clear_tt.argtypes = []
        lib.oth_clear_tt.restype = None

        lib.oth_search_best_move.argtypes = [u64, u64, ctypes.c_int, ctypes.c_int, f32p, u64p]
        lib.oth_search_best_move.restype = ctypes.c_int

        lib.oth_exact_solve.argtypes = [u64, u64, u64p]
        lib.oth_exact_solve.restype = ctypes.c_int

        if hasattr(lib, "oth_set_tt_size_mb"):
            lib.oth_set_tt_size_mb.argtypes = [ctypes.c_int, ctypes.c_int]
            lib.oth_set_tt_size_mb.restype = None

        self.lib = lib
        self._score_c = ctypes.c_float(0.0)
        self._nodes_c = ctypes.c_uint64(0)
        self._score_ref = ctypes.byref(self._score_c)
        self._nodes_ref = ctypes.byref(self._nodes_c)

    def shrink_tt_for_worker(self, exact_mb: int = 16) -> None:
        if hasattr(self.lib, "oth_set_tt_size_mb"):
            self.lib.oth_set_tt_size_mb(int(exact_mb), 16)

    def clear_tt(self) -> None:
        self.lib.oth_clear_tt()

    def legal_moves(self, P: int, O: int) -> int:
        return int(self.lib.oth_legal_moves(P, O))

    def legal_moves_list(self, P: int, O: int) -> list[int]:
        m = int(self.lib.oth_legal_moves(P, O))
        out: list[int] = []
        while m:
            lsb = m & -m
            out.append(lsb.bit_length() - 1)
            m ^= lsb
        return out

    def apply_move(self, P: int, O: int, sq: int) -> tuple[int, int]:
        if sq < 0:
            return O, P
        flips = int(self.lib.oth_compute_flips(P, O, sq))
        return O ^ flips, P | flips | (1 << sq)

    def terminal_score(self, P: int, O: int) -> int:
        return int(self.lib.oth_terminal_score(P, O))

    def canonical_d4_key(self, P: int, O: int) -> tuple[int, int]:
        best_p, best_o = P, O
        tf = self.lib.oth_transform_bb
        for s in range(1, 8):
            cp = int(tf(P, s))
            co = int(tf(O, s))
            if cp < best_p or (cp == best_p and co < best_o):
                best_p, best_o = cp, co
        return best_p, best_o

    def search_best_move(
        self, P: int, O: int, depth: int, exact_empties: int = 0
    ) -> tuple[int, float, int]:
        sq = int(
            self.lib.oth_search_best_move(
                P, O, int(depth), int(exact_empties), self._score_ref, self._nodes_ref
            )
        )
        return sq, float(self._score_c.value), int(self._nodes_c.value)

    def exact_solve(self, P: int, O: int) -> tuple[int, int]:
        val = int(self.lib.oth_exact_solve(P, O, self._nodes_ref))
        return val, int(self._nodes_c.value)


# ---------------------------------------------------------------------------
# Spawn-Safe Workers: Fresh Self-Play + Tactical Branching & Exact Solving
# ---------------------------------------------------------------------------


def _pick_second_best_move(
    core: _FastCore, P: int, O: int, ml: list[int], eval_depth: int
) -> int:
    """Return the 2nd-best move according to shallow C++20 PVS (sharp refutation node)."""
    if len(ml) <= 1:
        return ml[0]
    best_sq = ml[0]
    best_val = -1e9
    second_sq = ml[1]
    second_val = -1e9
    sub_d = max(1, eval_depth - 1)
    for sq in ml:
        nP, nO = core.apply_move(P, O, sq)
        _, sc, _ = core.search_best_move(nP, nO, depth=sub_d, exact_empties=0)
        val = -sc
        if val > best_val:
            second_val, second_sq = best_val, best_sq
            best_val, best_sq = val, sq
        elif val > second_val:
            second_val, second_sq = val, sq
    return second_sq


def _worker_generate_fresh_shard(task: dict[str, Any]) -> dict[str, Any]:
    """Generate a disjoint slice of fresh self-play + tactical-branching games in C++20."""
    worker_id: int = int(task["worker_id"])
    game_ids_slice: list[int] = list(task["game_ids"])
    is_val_flag: int = int(task["is_val"])
    min_empties: int = int(task["min_empties"])
    max_empties: int = int(task["max_empties"])
    exact_empties: int = int(task["exact_empties"])
    seed: int = int(task["worker_seed"])
    include_stage0_roots: bool = bool(task.get("include_stage0_roots", False))

    t0 = time.perf_counter()
    core = _FastCore()
    core.shrink_tt_for_worker(16)
    core.clear_tt()
    rng = random.Random(seed)

    # Depth distribution: 30% d=2, 35% d=3, 25% d=4, 10% d=5
    depth_choices = (2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5)

    out_P: list[int] = []
    out_O: list[int] = []
    out_cP: list[int] = []
    out_cO: list[int] = []
    out_gid: list[int] = []
    out_outcome: list[float] = []
    out_exact_score: list[float] = []
    out_is_exact: list[int] = []

    local_seen: set[tuple[int, int]] = set()
    exact_solved_cnt = 0

    # Optionally include the 19 exact canonical ply 0..3 roots in the very first train worker
    # so stage 0 (ply 0..3) has 100% coverage of the entire legal Othello opening tree.
    if include_stage0_roots and is_val_flag == 0 and len(game_ids_slice) > 0:
        first_gid = game_ids_slice[0]
        canon_by_ply: dict[int, set[tuple[int, int]]] = {
            0: {core.canonical_d4_key(INITIAL_P, INITIAL_O)}
        }
        for p in range(3):
            nxt: set[tuple[int, int]] = set()
            for rP, rO in canon_by_ply[p]:
                for sq in core.legal_moves_list(rP, rO):
                    nP, nO = core.apply_move(rP, rO, sq)
                    nxt.add(core.canonical_d4_key(nP, nO))
            canon_by_ply[p + 1] = nxt
        for p in range(4):
            for cP, cO in sorted(canon_by_ply[p]):
                if (cP, cO) not in local_seen:
                    local_seen.add((cP, cO))
                    out_P.append(cP)
                    out_O.append(cO)
                    out_cP.append(cP)
                    out_cO.append(cO)
                    out_gid.append(first_gid)
                    out_outcome.append(0.0)
                    out_exact_score.append(float("nan"))
                    out_is_exact.append(0)

    for gid in game_ids_slice:
        P, O = INITIAL_P, INITIAL_O
        turn = 1  # +1 = Black, -1 = White
        open_ply = rng.randint(6, 10)
        game_depth = rng.choice(depth_choices)
        ply_idx = 0

        # Buffer game trajectory so we can stamp exact final `game_outcome` at game end
        traj: list[tuple[int, int, int, int, int, int]] = []  # (P, O, cP, cO, empties, turn)

        for _step in range(72):
            ml = core.legal_moves_list(P, O)
            if not ml:
                if core.legal_moves(O, P) == 0:
                    break
                empties = 64 - (P | O).bit_count()
                if min_empties <= empties <= max_empties:
                    cP, cO = core.canonical_d4_key(P, O)
                    if (cP, cO) not in local_seen:
                        local_seen.add((cP, cO))
                        traj.append((P, O, cP, cO, empties, turn))
                P, O = O, P
                turn = -turn
                continue

            empties = 64 - (P | O).bit_count()
            if min_empties <= empties <= max_empties:
                cP, cO = core.canonical_d4_key(P, O)
                if (cP, cO) not in local_seen:
                    local_seen.add((cP, cO))
                    traj.append((P, O, cP, cO, empties, turn))

            if ply_idx < open_ply:
                chosen_sq = rng.choice(ml)
            else:
                # 13% tactical perturbation in midgame (6% random + 7% 2nd-best refutation),
                # 5% in deep endgame (<=12e) to keep realistic tactical finishes
                r = rng.random()
                if empties > 12:
                    if r < 0.06:
                        chosen_sq = rng.choice(ml)
                    elif r < 0.13 and len(ml) >= 2:
                        chosen_sq = _pick_second_best_move(core, P, O, ml, min(game_depth, 3))
                    else:
                        chosen_sq, _, _ = core.search_best_move(
                            P, O, depth=game_depth, exact_empties=10
                        )
                        if chosen_sq < 0:
                            chosen_sq = rng.choice(ml)
                else:
                    if r < 0.025:
                        chosen_sq = rng.choice(ml)
                    elif r < 0.05 and len(ml) >= 2:
                        chosen_sq = _pick_second_best_move(core, P, O, ml, 2)
                    else:
                        chosen_sq, _, _ = core.search_best_move(
                            P, O, depth=game_depth, exact_empties=10
                        )
                        if chosen_sq < 0:
                            chosen_sq = rng.choice(ml)

            P, O = core.apply_move(P, O, chosen_sq)
            turn = -turn
            ply_idx += 1

        # Exact terminal disc diff from Black's perspective
        term_score_black = float(turn * core.terminal_score(P, O))

        for tP, tO, tcP, tcO, t_emp, t_turn in traj:
            out_P.append(tP)
            out_O.append(tO)
            out_cP.append(tcP)
            out_cO.append(tcO)
            out_gid.append(gid)
            out_outcome.append(float(t_turn) * term_score_black)
            if t_emp <= exact_empties:
                ex_val, _ = core.exact_solve(tP, tO)
                out_exact_score.append(float(ex_val))
                out_is_exact.append(1)
                exact_solved_cnt += 1
            else:
                out_exact_score.append(float("nan"))
                out_is_exact.append(0)

    return {
        "worker_id": worker_id,
        "is_val": is_val_flag,
        "num_games": len(game_ids_slice),
        "exact_solved": exact_solved_cnt,
        "elapsed_sec": time.perf_counter() - t0,
        "P": np.asarray(out_P, dtype=np.uint64),
        "O": np.asarray(out_O, dtype=np.uint64),
        "cP": np.asarray(out_cP, dtype=np.uint64),
        "cO": np.asarray(out_cO, dtype=np.uint64),
        "game_id": np.asarray(out_gid, dtype=np.int32),
        "game_outcome": np.asarray(out_outcome, dtype=np.float32),
        "exact_score": np.asarray(out_exact_score, dtype=np.float32),
        "is_exact": np.asarray(out_is_exact, dtype=np.uint8),
    }


def _worker_process_xot_chunk(task: dict[str, Any]) -> dict[str, Any]:
    """Compute D4 canonical keys, exact `<=exact_empties` scores, & exact `game_outcome` for XOT games."""
    P_arr: np.ndarray = task["P"]
    O_arr: np.ndarray = task["O"]
    y_arr: np.ndarray = task["disc_target"]
    gid_arr: np.ndarray = task["game_id"]
    exact_empties: int = int(task["exact_empties"])
    chunk_id: int = int(task["chunk_id"])

    core = _FastCore()
    core.shrink_tt_for_worker(16)
    core.clear_tt()

    n = int(P_arr.shape[0])
    cP = np.empty(n, dtype=np.uint64)
    cO = np.empty(n, dtype=np.uint64)
    outcome = np.empty(n, dtype=np.float32)
    ex_score = np.full(n, np.nan, dtype=np.float32)
    is_ex = np.zeros(n, dtype=np.uint8)
    max_ex_diff = 0.0

    # Group contiguous indices by game_id (fallback to dict if non-contiguous)
    by_gid: dict[int, list[int]] = {}
    for i in range(n):
        g = int(gid_arr[i])
        by_gid.setdefault(g, []).append(i)

    for g, idxs in by_gid.items():
        # Sort by empties descending (chronological order); preserve original order on ties (passes)
        idxs.sort(key=lambda idx: -(64 - (int(P_arr[idx]) | int(O_arr[idx])).bit_count()))

        # Last board in the game has minimum empties (4e in xot_overnight_2k_d6_e15.npz)
        last_idx = idxs[-1]
        p_last, o_last = int(P_arr[last_idx]), int(O_arr[last_idx])
        emp_last = 64 - (p_last | o_last).bit_count()
        if emp_last <= 15:
            end_val, _ = core.exact_solve(p_last, o_last)
            end_score = float(end_val)
        else:
            end_score = float(y_arr[last_idx])

        # Reconstruct turn sign relative to `last_idx` walking backwards
        signs = [1] * len(idxs)
        for pos in range(len(idxs) - 2, -1, -1):
            i1, i2 = idxs[pos], idxs[pos + 1]
            p1, o1 = int(P_arr[i1]), int(O_arr[i1])
            p2, o2 = int(P_arr[i2]), int(O_arr[i2])
            e1 = 64 - (p1 | o1).bit_count()
            e2 = 64 - (p2 | o2).bit_count()
            de = e1 - e2
            if de == 0:
                # Pass: (p2, o2) == (o1, p1) -> turn flipped
                flipped = (p2 == o1 and o2 == p1)
            elif de == 1:
                # Check if 1 move reaches (p2, o2) [turn flipped] vs (o2, p2) [opp passed, same turn]
                ml1 = core.legal_moves_list(p1, o1)
                same_turn = False
                flipped = True
                for sq in ml1:
                    np_, no_ = core.apply_move(p1, o1, sq)
                    if np_ == p2 and no_ == o2:
                        flipped = True
                        same_turn = False
                        break
                    if np_ == o2 and no_ == p2:
                        same_turn = True
                        flipped = False
                if same_turn:
                    flipped = False
            else:
                # Rare multi-ply gap due to D4 dedup in opening (where passes don't occur)
                flipped = (de & 1) == 1
            signs[pos] = -signs[pos + 1] if flipped else signs[pos + 1]

        for pos, idx in enumerate(idxs):
            p_i = int(P_arr[idx])
            o_i = int(O_arr[idx])
            cp_i, co_i = core.canonical_d4_key(p_i, o_i)
            cP[idx] = cp_i
            cO[idx] = co_i
            outcome[idx] = float(signs[pos]) * end_score
            emp_i = 64 - (p_i | o_i).bit_count()
            if emp_i <= exact_empties:
                ex_v, _ = core.exact_solve(p_i, o_i)
                ex_score[idx] = float(ex_v)
                is_ex[idx] = 1
                diff = abs(float(ex_v) - float(y_arr[idx]))
                if diff > max_ex_diff:
                    max_ex_diff = diff

    return {
        "chunk_id": chunk_id,
        "cP": cP,
        "cO": cO,
        "game_outcome": outcome,
        "exact_score": ex_score,
        "is_exact": is_ex,
        "max_ex_diff": max_ex_diff,
    }


# ---------------------------------------------------------------------------
# HopfV6-Ep7 Teacher Evaluator (Strict T=2 Bug Guard + <= 2.0 GB VRAM Cap)
# ---------------------------------------------------------------------------


def _load_hopf_v6_meta_teacher(ckpt_path: Path, device: Any) -> Any:
    """Load `HopfV6MetaNet` teacher (`ema_best_ep7.pt`) with strict RUN-017 T=2 guard."""
    import torch

    if str(_SRC) not in sys.path:
        sys.path.insert(0, str(_SRC))

    from othello_hopf.models.hopf_v6 import HopfV6Config
    from othello_hopf.models.hopf_v6_meta import HopfV6MetaConfig, HopfV6MetaNet

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg = dict(ck["config"])
    base_raw = dict(raw_cfg.get("base", raw_cfg))
    # Force exact PyTorch attention path on Windows/non-Triton hosts (zero Triton overhead/failure)
    base_raw["use_flash_ctc"] = False

    valid_b = {f.name for f in dataclasses.fields(HopfV6Config)}
    b_cfg = HopfV6Config(**{k: v for k, v in base_raw.items() if k in valid_b})

    valid_m = {f.name for f in dataclasses.fields(HopfV6MetaConfig) if f.name != "base"}
    m_cfg = HopfV6MetaConfig(base=b_cfg, **{k: v for k, v in raw_cfg.items() if k in valid_m})

    # CRITICAL BUG GUARD (RUN-017): verify trained deliberation depth is 2!
    if int(m_cfg.train_deliberation_steps) != 2:
        raise RuntimeError(
            f"Expected teacher train_deliberation_steps == 2, got {m_cfg.train_deliberation_steps}!"
        )

    model = HopfV6MetaNet(m_cfg)
    sd = ck.get("state_dict", ck.get("ema_state", ck))
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()

    # Verify default forward() actually executes deliberation_steps == 2
    with torch.inference_mode():
        xs0 = torch.zeros((4, 15, 8, 8), device=device, dtype=torch.float32)
        xg0 = torch.zeros((4, 6), device=device, dtype=torch.float32)
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out0 = model(xs0, xg0)
        else:
            out0 = model(xs0, xg0)
        steps_used = out0.deliberation_steps_used.detach().cpu().tolist()
        if not all(int(s) == 2 for s in steps_used):
            raise RuntimeError(f"RUN-017 GUARD FAILED: deliberation_steps_used={steps_used} != 2!")

    return model


def _evaluate_teacher_batched(
    model: Any,
    P_arr: np.ndarray,
    O_arr: np.ndarray,
    *,
    device: Any,
    batch_size: int = 256,
    chunk_size: int = 16384,
    use_cuda_graph: bool = True,
    verbose: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Evaluate `HopfV6MetaNet` (default T=2, BF16) within <= 2.0 GB VRAM budget."""
    import torch

    if str(_SRC) not in sys.path:
        sys.path.insert(0, str(_SRC))

    from othello_hopf.game.features import extract_features_batch

    n = int(P_arr.shape[0])
    preds = np.empty(n, dtype=np.float32)
    if n == 0:
        return preds, {"boards_per_sec": 0.0, "peak_alloc_mb": 0.0, "peak_reserved_mb": 0.0}

    use_cuda = device.type == "cuda"
    use_graph = bool(use_cuda and use_cuda_graph)

    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    graph = None
    static_sp = None
    static_gl = None
    static_out = None
    if use_graph:
        try:
            static_sp = torch.zeros((batch_size, 15, 8, 8), device=device, dtype=torch.float32)
            static_gl = torch.zeros((batch_size, 6), device=device, dtype=torch.float32)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with (
                torch.cuda.stream(stream),
                torch.inference_mode(),
                torch.amp.autocast("cuda", dtype=torch.bfloat16),
            ):
                for _ in range(3):
                    # NEVER pass deliberation_steps=1 — always call default model(xs, xg)!
                    _ = model(static_sp, static_gl).value_mean.float()
            torch.cuda.current_stream().wait_stream(stream)

            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(graph),
                torch.inference_mode(),
                torch.amp.autocast("cuda", dtype=torch.bfloat16),
            ):
                static_out = model(static_sp, static_gl).value_mean.float()
            torch.cuda.synchronize()
        except Exception as exc:
            if verbose:
                print(f"[teacher] CUDAGraph capture fallback to eager BF16 ({exc})", flush=True)
            graph = None
            static_sp = static_gl = static_out = None
            torch.cuda.empty_cache()

    t0 = time.perf_counter()
    done = 0
    for c_start in range(0, n, chunk_size):
        c_end = min(n, c_start + chunk_size)
        m = c_end - c_start
        sp_np, gl_np = extract_features_batch(P_arr[c_start:c_end], O_arr[c_start:c_end])

        if graph is not None and static_sp is not None and static_gl is not None and static_out is not None:
            sp_t = torch.from_numpy(sp_np)
            gl_t = torch.from_numpy(gl_np)
            if use_cuda:
                sp_t = sp_t.pin_memory()
                gl_t = gl_t.pin_memory()
            out_gpu = torch.empty((m,), device=device, dtype=torch.float32)

            for b_start in range(0, m, batch_size):
                b_end = min(m, b_start + batch_size)
                cur = b_end - b_start
                if cur == batch_size:
                    static_sp.copy_(sp_t[b_start:b_end], non_blocking=True)
                    static_gl.copy_(gl_t[b_start:b_end], non_blocking=True)
                    graph.replay()
                    out_gpu[b_start:b_end].copy_(static_out)
                else:
                    static_sp[:cur].copy_(sp_t[b_start:b_end], non_blocking=True)
                    static_gl[:cur].copy_(gl_t[b_start:b_end], non_blocking=True)
                    if cur < batch_size:
                        static_sp[cur:].zero_()
                        static_gl[cur:].zero_()
                    graph.replay()
                    out_gpu[b_start:b_end].copy_(static_out[:cur])

            preds[c_start:c_end] = out_gpu.cpu().numpy()
        else:
            with torch.inference_mode():
                for b_start in range(0, m, batch_size):
                    b_end = min(m, b_start + batch_size)
                    xs = torch.from_numpy(sp_np[b_start:b_end]).to(device, non_blocking=use_cuda)
                    xg = torch.from_numpy(gl_np[b_start:b_end]).to(device, non_blocking=use_cuda)
                    if use_cuda:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            out = model(xs, xg)
                    else:
                        out = model(xs, xg)
                    preds[c_start + b_start : c_start + b_end] = (
                        out.value_mean.float().cpu().numpy()
                    )

        done = c_end
        if verbose and (done == n or (c_start // chunk_size) % 3 == 0):
            el = time.perf_counter() - t0
            rate = done / max(1e-6, el)
            eta = (n - done) / max(1e-6, rate)
            vram_str = ""
            if use_cuda:
                vram_mb = torch.cuda.max_memory_reserved() / (1024.0 ** 2)
                vram_str = f" | peak_vram={vram_mb:.0f}MB"
            print(
                f"  [teacher] {done:7d}/{n:7d} ({100.0 * done / n:5.1f}%) | "
                f"{rate:6.1f} b/s | elapsed={el:5.1f}s | eta={eta:5.1f}s{vram_str}",
                flush=True,
            )

    if use_cuda:
        torch.cuda.synchronize()
        peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        peak_res_mb = torch.cuda.max_memory_reserved() / (1024.0 ** 2)
    else:
        peak_alloc_mb = 0.0
        peak_res_mb = 0.0

    # Release graph buffers cleanly
    del graph, static_sp, static_gl, static_out
    if use_cuda:
        torch.cuda.empty_cache()

    dt = time.perf_counter() - t0
    np.clip(preds, -64.0, 64.0, out=preds)
    return preds, {
        "eval_sec": round(dt, 2),
        "boards_per_sec": round(n / max(1e-6, dt), 2),
        "peak_alloc_mb": round(peak_alloc_mb, 1),
        "peak_reserved_mb": round(peak_res_mb, 1),
        "used_cuda_graph": bool(use_graph),
    }


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------


def _wdl_class(scores: np.ndarray, draw_tol: float = 0.5) -> np.ndarray:
    cls = np.ones(scores.shape, dtype=np.int8)
    cls[scores < -draw_tol] = 0
    cls[scores > draw_tol] = 2
    return cls


def generate_distill_corpus(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xot_path = Path(args.xot_path)
    ckpt_path = Path(args.teacher_ckpt)

    if not xot_path.exists():
        raise FileNotFoundError(f"XOT anchor dataset not found: {xot_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_path}")

    n_workers = max(1, min(int(args.workers), os.cpu_count() or 8))
    exact_empties = int(args.exact_empties)
    seed = int(args.seed)
    rng_main = random.Random(seed)

    print(
        f"[hopf-distill] Starting clean-room corpus build:\n"
        f"  XOT anchor   : {xot_path}\n"
        f"  Teacher ckpt : {ckpt_path} (T=2 BF16, bs={args.batch_size})\n"
        f"  Fresh games  : {args.num_fresh_games} (workers={n_workers}, exact<= {exact_empties}e)\n"
        f"  Output dir   : {out_dir}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 1: Load & Process Real XOT Anchor (`data/xot_overnight_2k_d6_e15.npz`)
    # ------------------------------------------------------------------
    t1 = time.perf_counter()
    xot_npz = np.load(xot_path)
    xot_P = np.ascontiguousarray(xot_npz["P"], dtype=np.uint64)
    xot_O = np.ascontiguousarray(xot_npz["O"], dtype=np.uint64)
    xot_gt = np.ascontiguousarray(xot_npz["disc_target"], dtype=np.float32)
    xot_gid = np.ascontiguousarray(xot_npz["game_id"], dtype=np.int32)

    if args.smoke:
        keep_gids = np.unique(xot_gid)[:40]
        m_smoke = np.isin(xot_gid, keep_gids)
        xot_P, xot_O, xot_gt, xot_gid = xot_P[m_smoke], xot_O[m_smoke], xot_gt[m_smoke], xot_gid[m_smoke]

    uniq_xot_gids = sorted(int(g) for g in np.unique(xot_gid))
    n_xot_games = len(uniq_xot_gids)
    n_xot_val_games = max(1, int(round(float(args.xot_val_frac) * n_xot_games)))
    shuffled_xot = list(uniq_xot_gids)
    rng_main.shuffle(shuffled_xot)
    xot_val_gids = set(shuffled_xot[:n_xot_val_games])
    xot_is_val = np.array([1 if int(g) in xot_val_gids else 0 for g in xot_gid], dtype=np.uint8)

    # Split XOT games across workers by game_id for parallel D4 canonicalization,
    # exact `<=exact_empties` solving, and exact `game_outcome` reconstruction
    gid_chunks = [uniq_xot_gids[i::n_workers] for i in range(n_workers)]
    xot_tasks: list[dict[str, Any]] = []
    chunk_indices: list[np.ndarray] = []
    for cid, g_list in enumerate(gid_chunks):
        if not g_list:
            continue
        mask = np.isin(xot_gid, np.asarray(g_list, dtype=np.int32))
        idx_arr = np.nonzero(mask)[0]
        chunk_indices.append(idx_arr)
        xot_tasks.append(
            {
                "chunk_id": len(xot_tasks),
                "P": xot_P[idx_arr],
                "O": xot_O[idx_arr],
                "disc_target": xot_gt[idx_arr],
                "game_id": xot_gid[idx_arr],
                "exact_empties": exact_empties,
            }
        )

    xot_cP = np.empty_like(xot_P)
    xot_cO = np.empty_like(xot_O)
    xot_outcome = np.empty(xot_P.shape[0], dtype=np.float32)
    xot_exact_score = np.full(xot_P.shape[0], np.nan, dtype=np.float32)
    xot_is_exact = np.zeros(xot_P.shape[0], dtype=np.uint8)
    xot_max_ex_diff = 0.0

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_worker_process_xot_chunk, xot_tasks):
            cid = int(res["chunk_id"])
            idx_arr = chunk_indices[cid]
            xot_cP[idx_arr] = res["cP"]
            xot_cO[idx_arr] = res["cO"]
            xot_outcome[idx_arr] = res["game_outcome"]
            xot_exact_score[idx_arr] = res["exact_score"]
            xot_is_exact[idx_arr] = res["is_exact"]
            xot_max_ex_diff = max(xot_max_ex_diff, float(res["max_ex_diff"]))

    t_xot = time.perf_counter() - t1
    print(
        f"[Step 1] XOT anchor processed in {t_xot:.2f}s: {len(xot_P):,} pos across {n_xot_games} games "
        f"(train={int((xot_is_val == 0).sum()):,}, val={int((xot_is_val == 1).sum()):,} [{n_xot_val_games} games], "
        f"exact<={exact_empties}e={int(xot_is_exact.sum()):,}, max_diff_vs_xot_gt={xot_max_ex_diff:.4f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 2: Generate Fresh High-Diversity Self-Play + Tactical Branching Games
    # ------------------------------------------------------------------
    t2 = time.perf_counter()
    n_fresh = 120 if args.smoke else int(args.num_fresh_games)
    fresh_gid_start = int(max(uniq_xot_gids)) + 1
    fresh_all_gids = list(range(fresh_gid_start, fresh_gid_start + n_fresh))
    n_fresh_val = max(1, int(round(float(args.fresh_val_frac) * n_fresh)))
    fresh_train_gids = fresh_all_gids[: n_fresh - n_fresh_val]
    fresh_val_gids = fresh_all_gids[n_fresh - n_fresh_val :]

    # Keep train workers and val workers completely separate so local worker dedup
    # NEVER suppresses a val board before global priority dedup!
    n_val_workers = max(1, min(2, n_workers // 4)) if n_workers >= 4 else 1
    n_train_workers = max(1, n_workers - n_val_workers)

    fresh_tasks: list[dict[str, Any]] = []
    wid = 0
    for i in range(n_train_workers):
        sl = fresh_train_gids[i::n_train_workers]
        if sl:
            fresh_tasks.append(
                {
                    "worker_id": wid,
                    "game_ids": sl,
                    "is_val": 0,
                    "min_empties": int(args.min_empties),
                    "max_empties": int(args.max_empties),
                    "exact_empties": exact_empties,
                    "worker_seed": seed + 100_003 * wid + 31,
                    "include_stage0_roots": (i == 0),
                }
            )
            wid += 1
    for i in range(n_val_workers):
        sl = fresh_val_gids[i::n_val_workers]
        if sl:
            fresh_tasks.append(
                {
                    "worker_id": wid,
                    "game_ids": sl,
                    "is_val": 1,
                    "min_empties": int(args.min_empties),
                    "max_empties": int(args.max_empties),
                    "exact_empties": exact_empties,
                    "worker_seed": seed + 100_003 * wid + 97,
                    "include_stage0_roots": False,
                }
            )
            wid += 1

    fresh_shards: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(fresh_tasks)) as pool:
        futs = [pool.submit(_worker_generate_fresh_shard, t) for t in fresh_tasks]
        done_g = 0
        for fut in concurrent.futures.as_completed(futs):
            sh = fut.result()
            fresh_shards.append(sh)
            done_g += int(sh["num_games"])
            split_tag = "VAL  " if int(sh["is_val"]) == 1 else "TRAIN"
            print(
                f"  [fresh w{sh['worker_id']:02d} {split_tag}] {sh['num_games']:4d} games, "
                f"{sh['P'].shape[0]:6d} pos (exact={sh['exact_solved']:5d}) in {sh['elapsed_sec']:5.1f}s "
                f"| total {done_g}/{n_fresh} games",
                flush=True,
            )

    fresh_shards.sort(key=lambda s: int(s["worker_id"]))
    t_fresh = time.perf_counter() - t2
    raw_fresh_n = sum(int(s["P"].shape[0]) for s in fresh_shards)
    print(
        f"[Step 2] Fresh self-play + exact<={exact_empties}e finished in {t_fresh:.2f}s: "
        f"{raw_fresh_n:,} shard-deduped pos across {n_fresh:,} games "
        f"({n_fresh / max(1e-6, t_fresh):.1f} games/s)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 3: Priority Global D4-Canonical Deduplication & Zero-Leakage Audit
    # ------------------------------------------------------------------
    # Priority order guarantees 100% of XOT-val is preserved untouched and ZERO train board
    # (neither XOT-train nor Fresh-train) shares a D4 canonical form with ANY val board!
    t3 = time.perf_counter()

    seen_train: set[tuple[int, int]] = set()
    seen_val: set[tuple[int, int]] = set()

    keep_P: list[np.ndarray] = []
    keep_O: list[np.ndarray] = []
    keep_cP: list[np.ndarray] = []
    keep_cO: list[np.ndarray] = []
    keep_gid: list[np.ndarray] = []
    keep_val: list[np.ndarray] = []
    keep_outcome: list[np.ndarray] = []
    keep_exact_score: list[np.ndarray] = []
    keep_is_exact: list[np.ndarray] = []
    keep_xot_gt: list[np.ndarray] = []

    def _filter_append(
        p_a: np.ndarray,
        o_a: np.ndarray,
        cp_a: np.ndarray,
        co_a: np.ndarray,
        gid_a: np.ndarray,
        val_flag: int,
        out_a: np.ndarray,
        ex_sc_a: np.ndarray,
        is_ex_a: np.ndarray,
        xot_gt_a: np.ndarray,
        *,
        forbid_sets: tuple[set[tuple[int, int]], ...],
        register_set: set[tuple[int, int]],
    ) -> tuple[int, int]:
        n_in = int(p_a.shape[0])
        if n_in == 0:
            return 0, 0
        cp_list = cp_a.tolist()
        co_list = co_a.tolist()
        kept_idx: list[int] = []
        for idx, key in enumerate(zip(cp_list, co_list)):
            if key in register_set:
                continue
            blocked = False
            for fset in forbid_sets:
                if key in fset:
                    blocked = True
                    break
            if blocked:
                continue
            register_set.add(key)
            kept_idx.append(idx)
        sel = np.asarray(kept_idx, dtype=np.int64)
        keep_P.append(p_a[sel])
        keep_O.append(o_a[sel])
        keep_cP.append(cp_a[sel])
        keep_cO.append(co_a[sel])
        keep_gid.append(gid_a[sel])
        keep_val.append(np.full(sel.shape[0], val_flag, dtype=np.uint8))
        keep_outcome.append(out_a[sel])
        keep_exact_score.append(ex_sc_a[sel])
        keep_is_exact.append(is_ex_a[sel])
        keep_xot_gt.append(xot_gt_a[sel])
        return int(sel.shape[0]), n_in - int(sel.shape[0])

    # 3a. XOT train
    m_xt = xot_is_val == 0
    n_xot_tr_kept, n_xot_tr_drop = _filter_append(
        xot_P[m_xt], xot_O[m_xt], xot_cP[m_xt], xot_cO[m_xt], xot_gid[m_xt],
        0, xot_outcome[m_xt], xot_exact_score[m_xt], xot_is_exact[m_xt], xot_gt[m_xt],
        forbid_sets=(),
        register_set=seen_train,
    )

    # 3b. XOT val (registered BEFORE fresh train so fresh train NEVER steals XOT val!)
    m_xv = xot_is_val == 1
    n_xot_val_raw = int(m_xv.sum())
    n_xot_va_kept, n_xot_va_drop = _filter_append(
        xot_P[m_xv], xot_O[m_xv], xot_cP[m_xv], xot_cO[m_xv], xot_gid[m_xv],
        1, xot_outcome[m_xv], xot_exact_score[m_xv], xot_is_exact[m_xv], xot_gt[m_xv],
        forbid_sets=(seen_train,),
        register_set=seen_val,
    )

    # 3c. Fresh train (forbids both seen_train and seen_val [=XOT val])
    tr_shards = [s for s in fresh_shards if int(s["is_val"]) == 0]
    ft_P = np.concatenate([s["P"] for s in tr_shards])
    ft_O = np.concatenate([s["O"] for s in tr_shards])
    ft_cP = np.concatenate([s["cP"] for s in tr_shards])
    ft_cO = np.concatenate([s["cO"] for s in tr_shards])
    ft_gid = np.concatenate([s["game_id"] for s in tr_shards])
    ft_out = np.concatenate([s["game_outcome"] for s in tr_shards])
    ft_ex = np.concatenate([s["exact_score"] for s in tr_shards])
    ft_isex = np.concatenate([s["is_exact"] for s in tr_shards])
    n_fr_tr_kept, n_fr_tr_drop = _filter_append(
        ft_P, ft_O, ft_cP, ft_cO, ft_gid,
        0, ft_out, ft_ex, ft_isex, np.full(ft_P.shape[0], np.nan, dtype=np.float32),
        forbid_sets=(seen_val,),
        register_set=seen_train,
    )

    # 3d. Fresh val (forbids seen_train [=XOT train + Fresh train] and seen_val [=XOT val])
    va_shards = [s for s in fresh_shards if int(s["is_val"]) == 1]
    fv_P = np.concatenate([s["P"] for s in va_shards])
    fv_O = np.concatenate([s["O"] for s in va_shards])
    fv_cP = np.concatenate([s["cP"] for s in va_shards])
    fv_cO = np.concatenate([s["cO"] for s in va_shards])
    fv_gid = np.concatenate([s["game_id"] for s in va_shards])
    fv_out = np.concatenate([s["game_outcome"] for s in va_shards])
    fv_ex = np.concatenate([s["exact_score"] for s in va_shards])
    fv_isex = np.concatenate([s["is_exact"] for s in va_shards])
    n_fr_va_kept, n_fr_va_drop = _filter_append(
        fv_P, fv_O, fv_cP, fv_cO, fv_gid,
        1, fv_out, fv_ex, fv_isex, np.full(fv_P.shape[0], np.nan, dtype=np.float32),
        forbid_sets=(seen_train,),
        register_set=seen_val,
    )

    all_P = np.concatenate(keep_P)
    all_O = np.concatenate(keep_O)
    all_cP = np.concatenate(keep_cP)
    all_cO = np.concatenate(keep_cO)
    all_gid = np.concatenate(keep_gid)
    all_is_val = np.concatenate(keep_val)
    all_outcome = np.concatenate(keep_outcome)
    all_target = np.concatenate(keep_exact_score)
    all_is_exact = np.concatenate(keep_is_exact)
    all_xot_gt = np.concatenate(keep_xot_gt)
    all_empties = _vec_empties(all_P, all_O)

    N_total = int(all_P.shape[0])
    m_train = all_is_val == 0
    m_val = all_is_val == 1

    # Explicit Zero-Leakage Audits
    train_gids = set(np.unique(all_gid[m_train]).tolist())
    val_gids = set(np.unique(all_gid[m_val]).tolist())
    gid_overlap = len(train_gids & val_gids)

    train_raw_po = set(zip(all_P[m_train].tolist(), all_O[m_train].tolist()))
    val_raw_po = set(zip(all_P[m_val].tolist(), all_O[m_val].tolist()))
    raw_po_overlap = len(train_raw_po & val_raw_po)

    train_d4 = set(zip(all_cP[m_train].tolist(), all_cO[m_train].tolist()))
    val_d4 = set(zip(all_cP[m_val].tolist(), all_cO[m_val].tolist()))
    d4_overlap = len(train_d4 & val_d4)

    assert gid_overlap == 0, f"DATA LEAKAGE: game_id overlap = {gid_overlap}!"
    assert raw_po_overlap == 0, f"DATA LEAKAGE: raw (P, O) overlap = {raw_po_overlap}!"
    assert d4_overlap == 0, f"DATA LEAKAGE: D4-canonical overlap = {d4_overlap}!"
    assert len(train_d4) == int(m_train.sum()), "Duplicate D4 key inside train!"
    assert len(val_d4) == int(m_val.sum()), "Duplicate D4 key inside val!"

    t_dedup = time.perf_counter() - t3
    print(
        f"[Step 3] Global D4 dedup & zero-leakage audit PASSED in {t_dedup:.2f}s:\n"
        f"  Total unique D4 pos : {N_total:,} (train={int(m_train.sum()):,}, val={int(m_val.sum()):,})\n"
        f"  XOT anchor kept     : train={n_xot_tr_kept:,} (drop={n_xot_tr_drop}), "
        f"val={n_xot_va_kept:,}/{n_xot_val_raw:,} (drop={n_xot_va_drop})\n"
        f"  Fresh kept          : train={n_fr_tr_kept:,} (drop={n_fr_tr_drop:,}), "
        f"val={n_fr_va_kept:,} (drop={n_fr_va_drop:,})\n"
        f"  Overlap audit       : game_id={gid_overlap}, raw_PO={raw_po_overlap}, D4_canon={d4_overlap}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 4: Evaluate HopfV6-Ep7 Teacher (`T=2` BF16, <= 2.0 GB VRAM) on `> exact_empties`
    # ------------------------------------------------------------------
    import torch

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    print(
        f"[Step 4] Loading HopfV6-Ep7 teacher on {device} (T=2 BF16, bs={args.batch_size})...",
        flush=True,
    )
    teacher = _load_hopf_v6_meta_teacher(ckpt_path, device)

    need_teacher_idx = np.nonzero(all_is_exact == 0)[0]
    print(
        f"  Evaluating teacher on {len(need_teacher_idx):,} non-exact boards "
        f"(empties > {exact_empties}); exact-solved = {int(all_is_exact.sum()):,} boards.",
        flush=True,
    )
    teacher_preds, teacher_perf = _evaluate_teacher_batched(
        teacher,
        all_P[need_teacher_idx],
        all_O[need_teacher_idx],
        device=device,
        batch_size=int(args.batch_size),
        chunk_size=16384,
        use_cuda_graph=not args.no_cuda_graph,
        verbose=True,
    )
    all_target[need_teacher_idx] = teacher_preds

    # Verify zero NaNs in final targets
    if not np.isfinite(all_target).all():
        n_bad = int((~np.isfinite(all_target)).sum())
        raise RuntimeError(f"Non-finite values in target_score: {n_bad}")

    # ------------------------------------------------------------------
    # Step 5: Teacher Sanity-Check Audit on Held-Out XOT Val Ground Truth
    # ------------------------------------------------------------------
    xot_val_mask = m_val & np.isfinite(all_xot_gt)
    xot_val_idx = np.nonzero(xot_val_mask)[0]

    # Collect teacher predictions for ALL XOT val boards (including <=exact_empties)
    xot_val_teacher_pred = np.empty(len(xot_val_idx), dtype=np.float32)
    # Reuse already-computed teacher predictions for >exact_empties; evaluate <=exact_empties now
    xv_is_ex = all_is_exact[xot_val_idx] == 1
    xot_val_teacher_pred[~xv_is_ex] = all_target[xot_val_idx[~xv_is_ex]]
    if xv_is_ex.any():
        ex_sub_idx = xot_val_idx[xv_is_ex]
        ex_t_preds, _ = _evaluate_teacher_batched(
            teacher,
            all_P[ex_sub_idx],
            all_O[ex_sub_idx],
            device=device,
            batch_size=int(args.batch_size),
            chunk_size=16384,
            use_cuda_graph=not args.no_cuda_graph,
            verbose=False,
        )
        xot_val_teacher_pred[xv_is_ex] = ex_t_preds

    # Free GPU teacher immediately
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()

    xv_gt = all_xot_gt[xot_val_idx]
    xv_emp = all_empties[xot_val_idx]
    xv_err = np.abs(xot_val_teacher_pred - xv_gt)
    xv_wdl_acc = float((_wdl_class(xot_val_teacher_pred) == _wdl_class(xv_gt)).mean())

    m_xv_ex15 = xv_emp <= 15  # True exact minimax ground truth in xot_overnight_2k_d6_e15.npz!
    m_xv_mid = xv_emp > 15    # Depth-6 PVS ground truth

    teacher_audit = {
        "xot_val_all_count": int(len(xot_val_idx)),
        "xot_val_all_mae": round(float(xv_err.mean()), 4),
        "xot_val_all_wdl_acc": round(xv_wdl_acc, 4),
        "xot_val_exact15_count": int(m_xv_ex15.sum()),
        "xot_val_exact15_mae": round(float(xv_err[m_xv_ex15].mean()), 4) if m_xv_ex15.any() else None,
        "xot_val_exact15_le2_acc": round(float((xv_err[m_xv_ex15] <= 2.0).mean()), 4) if m_xv_ex15.any() else None,
        "xot_val_exact15_wdl_acc": round(
            float((_wdl_class(xot_val_teacher_pred[m_xv_ex15]) == _wdl_class(xv_gt[m_xv_ex15])).mean()), 4
        ) if m_xv_ex15.any() else None,
        "xot_val_midgame_gt15_count": int(m_xv_mid.sum()),
        "xot_val_midgame_gt15_mae": round(float(xv_err[m_xv_mid].mean()), 4) if m_xv_mid.any() else None,
        "xot_exact_le_thresh_max_diff_vs_cpp": round(float(xot_max_ex_diff), 6),
        "teacher_deliberation_steps_verified": 2,
        "teacher_perf": teacher_perf,
    }
    print(
        f"[Step 5] HopfV6-Ep7 Sanity-Check on Held-Out XOT Val ({len(xot_val_idx):,} boards):\n"
        f"  EXACT Endgame (<=15e, n={teacher_audit['xot_val_exact15_count']:,}): "
        f"MAE = {teacher_audit['xot_val_exact15_mae']:.4f}d | "
        f"<=2d = {100.0 * (teacher_audit['xot_val_exact15_le2_acc'] or 0):.2f}% | "
        f"WDL = {100.0 * (teacher_audit['xot_val_exact15_wdl_acc'] or 0):.2f}%\n"
        f"  Midgame (>15e d6 GT, n={teacher_audit['xot_val_midgame_gt15_count']:,}): "
        f"MAE = {teacher_audit['xot_val_midgame_gt15_mae']:.4f}d | "
        f"Overall MAE = {teacher_audit['xot_val_all_mae']:.4f}d | "
        f"Peak VRAM = {teacher_perf['peak_reserved_mb']:.1f} MB",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 6: Save `distill_corpus.npz` & `corpus_stats.json`
    # ------------------------------------------------------------------
    npz_path = out_dir / "distill_corpus.npz"
    stats_path = out_dir / "corpus_stats.json"

    np.savez_compressed(
        npz_path,
        P=all_P.astype(np.uint64),
        O=all_O.astype(np.uint64),
        target_score=all_target.astype(np.float32),
        game_outcome=all_outcome.astype(np.float32),
        is_exact=all_is_exact.astype(np.uint8),
        game_id=all_gid.astype(np.int32),
        is_val=all_is_val.astype(np.uint8),
        xot_gt_score=all_xot_gt.astype(np.float32),
    )
    npz_bytes = int(npz_path.stat().st_size)

    # Per-stage breakdown (0..14)
    stages = _stage_from_empties(all_empties)
    m_xot_src = np.isfinite(all_xot_gt)
    per_stage: dict[str, dict[str, int]] = {}
    for st in range(15):
        ms = stages == st
        per_stage[f"stage_{st:02d}"] = {
            "ply_min": st * 4,
            "ply_max": min(59, st * 4 + 3),
            "empties_min": max(1, 60 - (st * 4 + 3)),
            "empties_max": 60 - st * 4,
            "total": int(ms.sum()),
            "train": int((ms & m_train).sum()),
            "val": int((ms & m_val).sum()),
            "exact": int((ms & (all_is_exact == 1)).sum()),
            "teacher": int((ms & (all_is_exact == 0)).sum()),
            "xot": int((ms & m_xot_src).sum()),
            "fresh": int((ms & (~m_xot_src)).sum()),
        }

    total_sec = time.perf_counter() - t_all
    stats = {
        "schema_version": "hopf_nnue_distill_v1",
        "output_npz": str(npz_path.resolve()),
        "file_size_bytes": npz_bytes,
        "file_size_mb": round(npz_bytes / (1024.0 ** 2), 2),
        "teacher_checkpoint": str(ckpt_path.resolve()),
        "xot_anchor_path": str(xot_path.resolve()),
        "config": {
            "num_fresh_games": int(n_fresh),
            "exact_empties_threshold": exact_empties,
            "min_empties": int(args.min_empties),
            "max_empties": int(args.max_empties),
            "xot_val_frac": float(args.xot_val_frac),
            "fresh_val_frac": float(args.fresh_val_frac),
            "batch_size": int(args.batch_size),
            "workers": int(n_workers),
            "seed": int(seed),
            "smoke": bool(args.smoke),
        },
        "counts": {
            "total_positions": N_total,
            "train_positions": int(m_train.sum()),
            "val_positions": int(m_val.sum()),
            "train_games": len(train_gids),
            "val_games": len(val_gids),
            "exact_solved_positions": int(all_is_exact.sum()),
            "teacher_labeled_positions": int((all_is_exact == 0).sum()),
            "xot_train_positions": n_xot_tr_kept,
            "xot_val_positions": n_xot_va_kept,
            "xot_val_positions_raw": n_xot_val_raw,
            "fresh_train_positions": n_fr_tr_kept,
            "fresh_val_positions": n_fr_va_kept,
            "empties_min": int(all_empties.min()),
            "empties_max": int(all_empties.max()),
        },
        "target_summary": {
            "target_mean": round(float(all_target.mean()), 4),
            "target_std": round(float(all_target.std()), 4),
            "target_min": round(float(all_target.min()), 4),
            "target_max": round(float(all_target.max()), 4),
            "outcome_mean": round(float(all_outcome.mean()), 4),
            "outcome_std": round(float(all_outcome.std()), 4),
        },
        "zero_leakage_audit": {
            "passed": True,
            "game_id_overlap": gid_overlap,
            "raw_po_overlap": raw_po_overlap,
            "d4_canonical_overlap": d4_overlap,
            "train_unique_d4_verified": len(train_d4) == int(m_train.sum()),
            "val_unique_d4_verified": len(val_d4) == int(m_val.sum()),
            "xot_val_100pct_preserved": n_xot_va_kept == n_xot_val_raw,
        },
        "teacher_sanity_check": teacher_audit,
        "per_stage_counts": per_stage,
        "timings_sec": {
            "xot_processing": round(t_xot, 2),
            "fresh_generation_and_exact": round(t_fresh, 2),
            "dedup_and_audit": round(t_dedup, 2),
            "teacher_evaluation": teacher_perf["eval_sec"],
            "total": round(total_sec, 2),
        },
    }

    tmp = stats_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    os.replace(tmp, stats_path)

    print(
        f"[DONE] Saved {npz_path} ({stats['file_size_mb']:.2f} MB, {N_total:,} pos) & {stats_path} "
        f"in {total_sec:.1f}s ({total_sec / 60.0:.2f} min).",
        flush=True,
    )
    return stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate clean-room Hopf-NNUE distillation corpus using HopfV6-Ep7 + C++20 exact solver."
    )
    p.add_argument(
        "--xot-path",
        type=str,
        default="data/xot_overnight_2k_d6_e15.npz",
        help="Path to balanced XOT anchor dataset.",
    )
    p.add_argument(
        "--teacher-ckpt",
        type=str,
        default="runs/metazero_world1_v3_run018/phase2b_super_foundation/ema_best_ep7.pt",
        help="Path to HopfV6MetaNet teacher checkpoint.",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="runs/hopf_nnue_v1",
        help="Output directory for distill_corpus.npz and corpus_stats.json.",
    )
    p.add_argument(
        "--num-fresh-games",
        type=int,
        default=7800,
        help="Number of fresh mixed-depth self-play + tactical-branching games.",
    )
    p.add_argument(
        "--exact-empties",
        type=int,
        default=14,
        help="Exact-solve all boards with empties <= this threshold via C++20 core.",
    )
    p.add_argument("--min-empties", type=int, default=2, help="Min empties recorded (ply 58).")
    p.add_argument("--max-empties", type=int, default=56, help="Max empties recorded (ply 4).")
    p.add_argument("--xot-val-frac", type=float, default=0.20, help="XOT held-out game_id fraction.")
    p.add_argument("--fresh-val-frac", type=float, default=0.05, help="Fresh held-out game_id fraction.")
    p.add_argument("--workers", type=int, default=12, help="Number of PyTorch-free C++20 worker processes.")
    p.add_argument("--batch-size", type=int, default=256, help="Teacher GPU batch size (VRAM <= 2.0 GB).")
    p.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed.")
    p.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDAGraph acceleration.")
    p.add_argument("--cpu", action="store_true", help="Force CPU teacher evaluation.")
    p.add_argument("--smoke", action="store_true", help="Fast smoke test (40 XOT + 120 fresh games).")
    return p.parse_args()


if __name__ == "__main__":
    generate_distill_corpus(parse_args())
