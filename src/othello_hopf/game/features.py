"""15-channel D4-equivariant spatial features + 6 global scalars and exact D4 tensor ops."""

from __future__ import annotations

import ctypes
from typing import Sequence

import numpy as np
import torch

from . import bitboard as bb

SPATIAL_CHANNELS = 15
GLOBAL_FEATURES = 6

CHANNEL_NAMES = (
    "player_disc",
    "opponent_disc",
    "empty",
    "legal_player",
    "legal_opponent",
    "stable_player_bc",
    "stable_opponent_bc",
    "frontier_player",
    "frontier_opponent",
    "betti0_odd_hole",
    "betti0_hole_size_inv",
    "geom_corner",
    "geom_c_square",
    "geom_x_square",
    "geom_edge",
)

GLOBAL_FEATURE_NAMES = (
    "empties_norm",
    "global_parity",
    "beta0_odd_norm",
    "mobility_diff_norm",
    "stable_diff_norm",
    "disc_diff_norm",
)

_BIT_SHIFTS = np.arange(64, dtype=np.uint64)


def _bb_to_f32(val: int) -> np.ndarray:
    arr = np.uint64(val & bb.MASK64)
    return ((arr >> _BIT_SHIFTS) & np.uint64(1)).astype(np.float32)


def extract_features_single(P: int, O: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract (spatial [15, 8, 8], global [6]) float32 arrays for a single board."""
    sp, gl = extract_features_batch([P], [O])
    return sp[0], gl[0]


def extract_features_batch(
    Ps: Sequence[int] | np.ndarray, Os: Sequence[int] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Extract batched (spatial [N, 15, 8, 8], global [N, 6]) float32 features.

    Automatically uses the C++20 core when compiled (~100x faster than Python).
    """
    p_arr = np.ascontiguousarray(Ps, dtype=np.uint64)
    o_arr = np.ascontiguousarray(Os, dtype=np.uint64)
    n = int(p_arr.shape[0])
    spatial = np.empty((n, SPATIAL_CHANNELS, 8, 8), dtype=np.float32)
    glob = np.empty((n, GLOBAL_FEATURES), dtype=np.float32)

    if n == 0:
        return spatial, glob

    if bb._CPP_LIB is not None:
        bb._CPP_LIB.oth_extract_features_batch(
            p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            o_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            n,
            spatial.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            glob.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return spatial, glob

    # Exact pure-Python / NumPy fallback
    corner_f = _bb_to_f32(bb.CORNER_MASK)
    c_sq_f = _bb_to_f32(bb.C_SQUARE_MASK)
    x_sq_f = _bb_to_f32(bb.X_SQUARE_MASK)
    edge_f = _bb_to_f32(bb.EDGE_MASK)

    for i in range(n):
        P = int(p_arr[i])
        O = int(o_arr[i])
        occ = P | O
        empty = bb.MASK64 ^ occ
        lp = bb.legal_moves_py(P, O)
        lo = bb.legal_moves_py(O, P)
        sp_bb, so_bb = bb.compute_stable_discs_py(P, O)
        fp = bb.compute_frontier(P, empty)
        fo = bb.compute_frontier(O, empty)
        odd_mask, hole_inv, beta0_odd = bb.compute_empty_parity(empty)

        flat = spatial[i].reshape(SPATIAL_CHANNELS, 64)
        flat[0] = _bb_to_f32(P)
        flat[1] = _bb_to_f32(O)
        flat[2] = _bb_to_f32(empty)
        flat[3] = _bb_to_f32(lp)
        flat[4] = _bb_to_f32(lo)
        flat[5] = _bb_to_f32(sp_bb)
        flat[6] = _bb_to_f32(so_bb)
        flat[7] = _bb_to_f32(fp)
        flat[8] = _bb_to_f32(fo)
        flat[9] = _bb_to_f32(odd_mask)
        flat[10] = hole_inv
        flat[11] = corner_f
        flat[12] = c_sq_f
        flat[13] = x_sq_f
        flat[14] = edge_f

        empties = bb.popcount(empty)
        glob[i, 0] = empties / 60.0
        glob[i, 1] = float(empties & 1)
        glob[i, 2] = beta0_odd / 8.0
        glob[i, 3] = (bb.popcount(lp) - bb.popcount(lo)) / 16.0
        glob[i, 4] = (bb.popcount(sp_bb) - bb.popcount(so_bb)) / 32.0
        glob[i, 5] = (bb.popcount(P) - bb.popcount(O)) / 64.0

    return spatial, glob


def apply_d4_spatial(x: torch.Tensor, sym: int) -> torch.Tensor:
    """Apply exact D4 symmetry `sym in [0..7]` to tensor of shape `(..., 8, 8)`.

    Matches `bitboard.transform_bitboard(..., sym)` identically:
    0=id, 1=cw90, 2=180, 3=ccw90, 4..7=flipH then rot(sym-4).
    """
    sym &= 7
    if sym >= 4:
        x = torch.flip(x, dims=(-1,))
    rot = sym & 3
    if rot == 1:
        x = torch.rot90(x, k=-1, dims=(-2, -1))
    elif rot == 2:
        x = torch.rot90(x, k=2, dims=(-2, -1))
    elif rot == 3:
        x = torch.rot90(x, k=1, dims=(-2, -1))
    return x


def apply_d4_policy(logits: torch.Tensor, sym: int) -> torch.Tensor:
    """Apply exact D4 symmetry `sym in [0..7]` to policy tensor `(..., 65)` (64 squares + pass)."""
    sym &= 7
    if sym == 0:
        return logits
    board_part = logits[..., :64].reshape(*logits.shape[:-1], 8, 8)
    board_part = apply_d4_spatial(board_part, sym).reshape(*logits.shape[:-1], 64)
    if logits.shape[-1] == 65:
        return torch.cat([board_part, logits[..., 64:65]], dim=-1)
    return board_part
