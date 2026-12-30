"""Bitboard Othello core with automatic C++20 acceleration and exact pure-Python parity.

Conventions:
- Square index sq = row * 8 + col, with row in [0..7] (rank 1..8), col in [0..7] (file a..h).
- Canonical player-relative representation: (P, O) where P is side-to-move bitboard and O is opponent.
- Initial position: Black (P) at e4 (28), d5 (35); White (O) at d4 (27), e5 (36).
- Terminal score follows the official WOF / Edax / Egaroucid convention (winner receives empties).
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

MASK64 = 0xFFFFFFFFFFFFFFFF
FILE_A = 0x0101010101010101
FILE_H = 0x8080808080808080
NOT_A = MASK64 ^ FILE_A
NOT_H = MASK64 ^ FILE_H
RANK_1 = 0x00000000000000FF
RANK_8 = 0xFF00000000000000
EDGE_MASK = FILE_A | FILE_H | RANK_1 | RANK_8
CORNER_MASK = 0x8100000000000081
X_SQUARE_MASK = 0x0042000000004200
C_SQUARE_MASK = 0x4281000000008142

# Standard starting position (Black to move)
INITIAL_P = (1 << 28) | (1 << 35)  # e4, d5
INITIAL_O = (1 << 27) | (1 << 36)  # d4, e5

# Precomputed line masks for exact 4-axis stability
_ROW_MASKS = tuple(0xFF << (r * 8) for r in range(8))
_COL_MASKS = tuple(FILE_A << c for c in range(8))
_D1_MASKS: list[int] = [0] * 15
_D2_MASKS: list[int] = [0] * 15
for _r in range(8):
    for _c in range(8):
        _b = 1 << (_r * 8 + _c)
        _D1_MASKS[_r - _c + 7] |= _b
        _D2_MASKS[_r + _c] |= _b
_D1_MASKS_T = tuple(_D1_MASKS)
_D2_MASKS_T = tuple(_D2_MASKS)

# Exact D4 symmetry square lookup tables:
# 0=id, 1=cw90, 2=180, 3=ccw90, 4=flipH, 5=flipH+cw90 (anti-diag), 6=flipV, 7=transpose
D4_INV = (0, 3, 2, 1, 4, 5, 6, 7)
D4_MAP: list[list[int]] = [[0] * 64 for _ in range(8)]
for _r in range(8):
    for _c in range(8):
        _sq = _r * 8 + _c
        _coords = (
            (_r, _c),
            (_c, 7 - _r),
            (7 - _r, 7 - _c),
            (7 - _c, _r),
            (_r, 7 - _c),
            (7 - _c, 7 - _r),
            (7 - _r, _c),
            (_c, _r),
        )
        for _s, (_nr, _nc) in enumerate(_coords):
            D4_MAP[_s][_sq] = _nr * 8 + _nc


# ---------------------------------------------------------------------------
# Optional C++20 shared library loader
# ---------------------------------------------------------------------------

def _load_cpp_lib() -> Optional[ctypes.CDLL]:
    here = Path(__file__).resolve().parent
    system = platform.system().lower()
    if system == "windows":
        candidates = [here / "othello_core.dll"]
    elif system == "darwin":
        candidates = [here / "libothello_core.dylib"]
    else:
        candidates = [here / "libothello_core.so"]

    for path in candidates:
        if path.exists():
            if system == "windows" and hasattr(os, "add_dll_directory"):
                gxx = shutil.which("g++")
                if gxx:
                    try:
                        os.add_dll_directory(str(Path(gxx).parent))
                    except OSError:
                        pass
            try:
                lib = ctypes.CDLL(str(path))
            except OSError:
                continue
            u64 = ctypes.c_uint64
            u64p = ctypes.POINTER(ctypes.c_uint64)
            f32p = ctypes.POINTER(ctypes.c_float)

            lib.oth_legal_moves.argtypes = [u64, u64]
            lib.oth_legal_moves.restype = u64

            lib.oth_compute_flips.argtypes = [u64, u64, ctypes.c_int]
            lib.oth_compute_flips.restype = u64

            lib.oth_stable_discs.argtypes = [u64, u64, u64p, u64p]
            lib.oth_stable_discs.restype = None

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

            if hasattr(lib, "oth_exact_best_move"):
                lib.oth_exact_best_move.argtypes = [
                    u64,
                    u64,
                    ctypes.POINTER(ctypes.c_int),
                    u64p,
                ]
                lib.oth_exact_best_move.restype = ctypes.c_int

            if hasattr(lib, "oth_exact_best_move_mt"):
                lib.oth_exact_best_move_mt.argtypes = [
                    u64,
                    u64,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int),
                    u64p,
                ]
                lib.oth_exact_best_move_mt.restype = ctypes.c_int

            if hasattr(lib, "othello_solve_wdl_mt"):
                lib.othello_solve_wdl_mt.argtypes = [
                    u64,
                    u64,
                    ctypes.c_int32,
                    u64p,
                ]
                lib.othello_solve_wdl_mt.restype = ctypes.c_int32

            if hasattr(lib, "othello_solve_wdl_move_mt"):
                lib.othello_solve_wdl_move_mt.argtypes = [
                    u64,
                    u64,
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_int32),
                    u64p,
                ]
                lib.othello_solve_wdl_move_mt.restype = ctypes.c_int32

            if hasattr(lib, "oth_set_tt_size_mb"):
                lib.oth_set_tt_size_mb.argtypes = [ctypes.c_int, ctypes.c_int]
                lib.oth_set_tt_size_mb.restype = None

            if hasattr(lib, "oth_exact_solve_ordered"):
                lib.oth_exact_solve_ordered.argtypes = [
                    u64,
                    u64,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int8),
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int),
                    u64p,
                ]
                lib.oth_exact_solve_ordered.restype = ctypes.c_int

            if hasattr(lib, "othello_solve_wdl_ordered"):
                lib.othello_solve_wdl_ordered.argtypes = [
                    u64,
                    u64,
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_int8),
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_int32),
                    u64p,
                ]
                lib.othello_solve_wdl_ordered.restype = ctypes.c_int32

            lib.oth_extract_features_batch.argtypes = [u64p, u64p, ctypes.c_int, f32p, f32p]
            lib.oth_extract_features_batch.restype = None
            return lib
    return None


_CPP_LIB: Optional[ctypes.CDLL] = _load_cpp_lib()


def has_cpp_core() -> bool:
    """Return True if the compiled C++20 bitboard & solver core is active."""
    return _CPP_LIB is not None


def reload_cpp_core() -> bool:
    """Reload the compiled C++20 shared library (e.g. after running build_cpp.py)."""
    global _CPP_LIB
    _CPP_LIB = _load_cpp_lib()
    return _CPP_LIB is not None


# ---------------------------------------------------------------------------
# Pure-Python reference primitives (exact 64-bit unsigned arithmetic)
# ---------------------------------------------------------------------------

def popcount(x: int) -> int:
    return (x & MASK64).bit_count()


def _shift_e(x: int) -> int:
    return ((x & NOT_H) << 1) & MASK64


def _shift_w(x: int) -> int:
    return (x & NOT_A) >> 1


def _shift_s(x: int) -> int:
    return (x << 8) & MASK64


def _shift_n(x: int) -> int:
    return (x & MASK64) >> 8


def _shift_se(x: int) -> int:
    return ((x & NOT_H) << 9) & MASK64


def _shift_nw(x: int) -> int:
    return (x & NOT_A) >> 9


def _shift_sw(x: int) -> int:
    return ((x & NOT_A) << 7) & MASK64


def _shift_ne(x: int) -> int:
    return (x & NOT_H) >> 7


_SHIFTS = (_shift_e, _shift_w, _shift_s, _shift_n, _shift_se, _shift_nw, _shift_sw, _shift_ne)


def legal_moves_py(P: int, O: int) -> int:
    empty = MASK64 ^ (P | O)
    moves = 0
    for sfn in _SHIFTS:
        t = sfn(P) & O
        t |= sfn(t) & O
        t |= sfn(t) & O
        t |= sfn(t) & O
        t |= sfn(t) & O
        t |= sfn(t) & O
        moves |= sfn(t) & empty
    return moves


def compute_flips_py(P: int, O: int, sq: int) -> int:
    if sq < 0 or sq >= 64:
        return 0
    m = 1 << sq
    if (P | O) & m:
        return 0
    flips = 0
    for sfn in _SHIFTS:
        t = sfn(m) & O
        t |= sfn(t) & O
        t |= sfn(t) & O
        t |= sfn(t) & O
        t |= sfn(t) & O
        t |= sfn(t) & O
        if sfn(t) & P:
            flips |= t
    return flips


def _compute_stable_one_py(C: int, occ: int) -> int:
    if C == 0:
        return 0
    full_h = 0
    full_v = 0
    for rm in _ROW_MASKS:
        if (occ & rm) == rm:
            full_h |= rm
    for cm in _COL_MASKS:
        if (occ & cm) == cm:
            full_v |= cm
    full_d1 = 0
    full_d2 = 0
    for dm in _D1_MASKS_T:
        if (occ & dm) == dm:
            full_d1 |= dm
    for dm in _D2_MASKS_T:
        if (occ & dm) == dm:
            full_d2 |= dm

    base_h = full_h | FILE_A | FILE_H
    base_v = full_v | RANK_1 | RANK_8
    base_d1 = full_d1 | EDGE_MASK
    base_d2 = full_d2 | EDGE_MASK

    stable = C & base_h & base_v & base_d1 & base_d2
    while True:
        safe_h = base_h | _shift_e(stable) | _shift_w(stable)
        safe_v = base_v | _shift_s(stable) | _shift_n(stable)
        safe_d1 = base_d1 | _shift_se(stable) | _shift_nw(stable)
        safe_d2 = base_d2 | _shift_sw(stable) | _shift_ne(stable)
        nxt = stable | (C & safe_h & safe_v & safe_d1 & safe_d2)
        if nxt == stable:
            break
        stable = nxt
    return stable


def compute_stable_discs_py(P: int, O: int) -> tuple[int, int]:
    occ = P | O
    return _compute_stable_one_py(P, occ), _compute_stable_one_py(O, occ)


def compute_frontier(C: int, empty: int) -> int:
    adj = (
        _shift_e(empty)
        | _shift_w(empty)
        | _shift_s(empty)
        | _shift_n(empty)
        | _shift_se(empty)
        | _shift_nw(empty)
        | _shift_sw(empty)
        | _shift_ne(empty)
    )
    return C & adj


def compute_empty_parity(empty: int) -> tuple[int, np.ndarray, int]:
    """Exact 4-connected Betti-0 empty-component decomposition.

    Returns:
        odd_mask: bitboard of empty squares in odd-sized 4-connected regions.
        hole_inv: float32 array of shape (64,) with 1/size(component) on empties.
        beta0_odd: number of odd-sized empty connected components.
    """
    odd_mask = 0
    beta0_odd = 0
    hole_inv = np.zeros(64, dtype=np.float32)
    rem = empty & MASK64
    while rem:
        comp = rem & -rem
        while True:
            nxt = (comp | _shift_e(comp) | _shift_w(comp) | _shift_s(comp) | _shift_n(comp)) & rem
            if nxt == comp:
                break
            comp = nxt
        sz = comp.bit_count()
        if sz & 1:
            odd_mask |= comp
            beta0_odd += 1
        inv_sz = 1.0 / float(sz)
        bits = comp
        while bits:
            lsb = bits & -bits
            sq = lsb.bit_length() - 1
            hole_inv[sq] = inv_sz
            bits ^= lsb
        rem ^= comp
    return odd_mask, hole_inv, beta0_odd


# ---------------------------------------------------------------------------
# Public API (auto-dispatches to C++20 core when available)
# ---------------------------------------------------------------------------

def legal_moves(P: int, O: int) -> int:
    if _CPP_LIB is not None:
        return int(_CPP_LIB.oth_legal_moves(P, O))
    return legal_moves_py(P, O)


def legal_moves_list(P: int, O: int) -> list[int]:
    m = legal_moves(P, O)
    out: list[int] = []
    while m:
        lsb = m & -m
        out.append(lsb.bit_length() - 1)
        m ^= lsb
    return out


def compute_flips(P: int, O: int, sq: int) -> int:
    if _CPP_LIB is not None:
        return int(_CPP_LIB.oth_compute_flips(P, O, sq))
    return compute_flips_py(P, O, sq)


def apply_move(P: int, O: int, sq: int) -> tuple[int, int]:
    """Play square `sq` (or `-1` for pass) and return next player-relative `(next_P, next_O)`."""
    if sq == -1:
        return O, P
    flips = compute_flips(P, O, sq)
    if flips == 0:
        raise ValueError(f"Illegal move {sq} ({sq_to_str(sq)}) for board P={P:#x}, O={O:#x}")
    next_o = P | flips | (1 << sq)
    next_p = O ^ flips
    return next_p, next_o


def compute_stable_discs(P: int, O: int) -> tuple[int, int]:
    """Compute exact provably unflippable Dirichlet boundary bitboards (stable_P, stable_O)."""
    if _CPP_LIB is not None:
        sp = ctypes.c_uint64(0)
        so = ctypes.c_uint64(0)
        _CPP_LIB.oth_stable_discs(P, O, ctypes.byref(sp), ctypes.byref(so))
        return int(sp.value), int(so.value)
    return compute_stable_discs_py(P, O)


def transform_bitboard(bb: int, sym: int) -> int:
    sym &= 7
    if sym == 0:
        return bb & MASK64
    if _CPP_LIB is not None:
        return int(_CPP_LIB.oth_transform_bb(bb, sym))
    tbl = D4_MAP[sym]
    out = 0
    x = bb & MASK64
    while x:
        lsb = x & -x
        sq = lsb.bit_length() - 1
        out |= 1 << tbl[sq]
        x ^= lsb
    return out


def transform_square(sq: int, sym: int) -> int:
    if sq < 0 or sq >= 64:
        return sq
    return D4_MAP[sym & 7][sq]


def canonical_d4_key(P: int, O: int) -> tuple[int, int]:
    """Return lexicographically minimal (P, O) across all 8 D4 symmetries."""
    best = (P, O)
    for s in range(1, 8):
        cand = (transform_bitboard(P, s), transform_bitboard(O, s))
        if cand < best:
            best = cand
    return best


def terminal_score(P: int, O: int) -> int:
    p = popcount(P)
    o = popcount(O)
    e = 64 - p - o
    if p > o:
        return p - o + e
    if p < o:
        return p - o - e
    return 0


def is_terminal(P: int, O: int) -> bool:
    return legal_moves(P, O) == 0 and legal_moves(O, P) == 0


def clear_tt() -> None:
    if _CPP_LIB is not None:
        _CPP_LIB.oth_clear_tt()


def _heuristic_py(P: int, O: int) -> float:
    occ = P | O
    empty = MASK64 ^ occ
    empties = popcount(empty)
    if empties == 0:
        return float(terminal_score(P, O))
    mp = legal_moves_py(P, O)
    mo = legal_moves_py(O, P)
    if mp == 0 and mo == 0:
        return float(terminal_score(P, O))
    sp, so = compute_stable_discs_py(P, O)
    fp = compute_frontier(P, empty)
    fo = compute_frontier(O, empty)
    corner_diff = popcount(P & CORNER_MASK) - popcount(O & CORNER_MASK)
    score = (
        corner_diff * 6.0
        + (popcount(sp) - popcount(so)) * 1.75
        + (popcount(mp) - popcount(mo)) * 1.4
        + (popcount(fo) - popcount(fp)) * 0.5
        + (popcount(P) - popcount(O)) * (0.4 if empties <= 20 else -0.05)
    )
    return float(max(-64.0, min(64.0, score)))


def _alphabeta_py(P: int, O: int, depth: int, alpha: float, beta: float, prev_passed: bool) -> float:
    if depth <= 0 or popcount(P | O) == 64:
        return _heuristic_py(P, O)
    moves = legal_moves_list(P, O)
    if not moves:
        if prev_passed:
            return float(terminal_score(P, O))
        return -_alphabeta_py(O, P, depth, -beta, -alpha, True)
    best = -65.0
    for sq in moves:
        np_, no_ = apply_move(P, O, sq)
        v = -_alphabeta_py(np_, no_, depth - 1, -beta, -alpha, False)
        if v > best:
            best = v
        if v > alpha:
            alpha = v
            if alpha >= beta:
                break
    return best


def search_best_move(
    P: int, O: int, depth: int = 4, exact_empties: int = 10
) -> tuple[int, float, int]:
    """Run C++20 PVS + exact endgame solver (or Python fallback).

    Returns:
        (best_sq, score_in_discs, nodes_visited), where best_sq == -1 denotes pass/terminal.
    """
    if _CPP_LIB is not None:
        score = ctypes.c_float(0.0)
        nodes = ctypes.c_uint64(0)
        sq = int(
            _CPP_LIB.oth_search_best_move(
                P, O, depth, exact_empties, ctypes.byref(score), ctypes.byref(nodes)
            )
        )
        return sq, float(score.value), int(nodes.value)

    moves = legal_moves_list(P, O)
    if not moves:
        if is_terminal(P, O):
            return -1, float(terminal_score(P, O)), 1
        return -1, -_alphabeta_py(O, P, depth, -65.0, 65.0, True), 1
    best_sq = moves[0]
    best_val = -65.0
    alpha = -65.0
    for sq in moves:
        np_, no_ = apply_move(P, O, sq)
        v = -_alphabeta_py(np_, no_, depth - 1, -65.0, -alpha, False)
        if v > best_val:
            best_val = v
            best_sq = sq
        if v > alpha:
            alpha = v
    return best_sq, float(best_val), len(moves)


def exact_solve(P: int, O: int) -> tuple[int, int]:
    """Solve position exactly to terminal disc difference. Returns (exact_diff, nodes)."""
    if _CPP_LIB is not None:
        nodes = ctypes.c_uint64(0)
        val = int(_CPP_LIB.oth_exact_solve(P, O, ctypes.byref(nodes)))
        return val, int(nodes.value)
    val = int(round(_alphabeta_py(P, O, 64, -65.0, 65.0, False)))
    return val, 0


def exact_best_move(P: int, O: int) -> tuple[int, int, int]:
    """Solve position 100% exactly and return (best_sq, exact_diff, nodes).

    best_sq == -1 denotes pass or terminal. Uses the championship C++20 PVS/endgame
    solver with aspiration windows, 2M-entry TT, stability cutoffs, and unrolled
    last-4-empties solvers when available.
    """
    if _CPP_LIB is not None and hasattr(_CPP_LIB, "oth_exact_best_move"):
        score = ctypes.c_int(0)
        nodes = ctypes.c_uint64(0)
        sq = int(_CPP_LIB.oth_exact_best_move(P, O, ctypes.byref(score), ctypes.byref(nodes)))
        return sq, int(score.value), int(nodes.value)
    sq, score_f, nodes = search_best_move(P, O, depth=64, exact_empties=64)
    return sq, int(round(score_f)), nodes


def exact_best_move_mt(P: int, O: int, num_threads: int = 8) -> tuple[int, int, int]:
    """Multi-threaded YBWC exact endgame solver returning (best_sq, exact_diff, nodes)."""
    if _CPP_LIB is not None and hasattr(_CPP_LIB, "oth_exact_best_move_mt"):
        score = ctypes.c_int(0)
        nodes = ctypes.c_uint64(0)
        sq = int(
            _CPP_LIB.oth_exact_best_move_mt(
                P, O, int(num_threads), ctypes.byref(score), ctypes.byref(nodes)
            )
        )
        return sq, int(score.value), int(nodes.value)
    return exact_best_move(P, O)


def set_tt_size_mb(exact_mb: int = 128, wdl_mb: int = 128) -> None:
    """Configure C++20 lockless cluster TT capacities (16..512 MB each)."""
    if _CPP_LIB is not None and hasattr(_CPP_LIB, "oth_set_tt_size_mb"):
        _CPP_LIB.oth_set_tt_size_mb(int(exact_mb), int(wdl_mb))


def exact_solve_ordered(
    P: int,
    O: int,
    *,
    num_threads: int = 0,
    prior_order: Optional[Sequence[int]] = None,
    score_hint: Optional[int] = None,
    time_cap_ms: float = 0.0,
) -> tuple[int, int, int]:
    """Neural-prior & aspiration-hint exact endgame solver returning `(best_sq, exact_diff, nodes)`.

    - `prior_order`: optional root move priority sequence (`0..63`, best first).
    - `score_hint`: optional integer disc-diff hint (verified via exact narrow-window PVS;
      100% mathematically bit-exact even under arbitrarily wrong hints!).
    - `time_cap_ms`: optional hard cooperative deadline (`> 0`); returns `(-2, -999, nodes)` on timeout.
    """
    if _CPP_LIB is not None and hasattr(_CPP_LIB, "oth_exact_solve_ordered"):
        prior_ptr = None
        prior_len = 0
        if prior_order is not None and len(prior_order) > 0:
            arr = (ctypes.c_int8 * min(36, len(prior_order)))(
                *[int(m) for m in prior_order[:36]]
            )
            prior_ptr = arr
            prior_len = len(arr)
        use_hint = 1 if score_hint is not None else 0
        hint_i = int(round(score_hint)) if score_hint is not None else 0
        cap_ms = max(0, int(round(time_cap_ms)))
        score_c = ctypes.c_int(0)
        nodes_c = ctypes.c_uint64(0)
        sq = int(
            _CPP_LIB.oth_exact_solve_ordered(
                P,
                O,
                int(num_threads),
                prior_ptr,
                prior_len,
                hint_i,
                use_hint,
                cap_ms,
                ctypes.byref(score_c),
                ctypes.byref(nodes_c),
            )
        )
        return sq, int(score_c.value), int(nodes_c.value)
    return exact_best_move_mt(P, O, num_threads=max(1, int(num_threads) or 8))


def solve_wdl_ordered(
    P: int,
    O: int,
    *,
    num_threads: int = 0,
    prior_order: Optional[Sequence[int]] = None,
    score_hint: Optional[int] = None,
    time_cap_ms: float = 0.0,
) -> tuple[int, int, int]:
    """Neural-prior & two-pass aspiration WDL30 solver returning `(best_move, wdl, nodes)`.

    - `best_move` in `0..63` (or `64` for pass/terminal; `-1` on cooperative timeout).
    - `wdl` in `{-1, 0, +1}` (or `-2` on cooperative timeout when `time_cap_ms > 0`).
    """
    if _CPP_LIB is not None and hasattr(_CPP_LIB, "othello_solve_wdl_ordered"):
        prior_ptr = None
        prior_len = 0
        if prior_order is not None and len(prior_order) > 0:
            arr = (ctypes.c_int8 * min(36, len(prior_order)))(
                *[int(m) for m in prior_order[:36]]
            )
            prior_ptr = arr
            prior_len = len(arr)
        use_hint = 1 if score_hint is not None else 0
        hint_i = int(round(score_hint)) if score_hint is not None else 0
        cap_ms = max(0, int(round(time_cap_ms)))
        wdl_c = ctypes.c_int32(0)
        nodes_c = ctypes.c_uint64(0)
        mv = int(
            _CPP_LIB.othello_solve_wdl_ordered(
                P,
                O,
                int(num_threads),
                prior_ptr,
                prior_len,
                hint_i,
                use_hint,
                cap_ms,
                ctypes.byref(wdl_c),
                ctypes.byref(nodes_c),
            )
        )
        return mv, int(wdl_c.value), int(nodes_c.value)
    return solve_wdl_best_move(P, O, num_threads=num_threads)


def solve_wdl_exact(P: int, O: int, num_threads: int = 0) -> tuple[int, int]:
    """Zero-window WDL27/30 endgame solver returning exact (wdl, nodes) with wdl in {-1, 0, +1}.

    When ``num_threads <= 0``, auto-selects up to 8 hardware threads inside C++20 YBWC.
    """
    if _CPP_LIB is not None and hasattr(_CPP_LIB, "othello_solve_wdl_mt"):
        nodes = ctypes.c_uint64(0)
        wdl = int(
            _CPP_LIB.othello_solve_wdl_mt(
                P, O, int(num_threads), ctypes.byref(nodes)
            )
        )
        return wdl, int(nodes.value)
    score, nodes = exact_solve(P, O)
    return (1 if score > 0 else (-1 if score < 0 else 0)), nodes


def solve_wdl_best_move(
    P: int,
    O: int,
    num_threads: int = 0,
    time_cap_ms: float = 0.0,
    prior_order: Optional[Sequence[int]] = None,
    score_hint: Optional[int] = None,
) -> tuple[int, int, int]:
    """Zero-window WDL27/30 endgame solver returning (best_move, wdl, nodes).

    ``best_move`` is in ``0..63`` for a board square or ``64`` for pass/terminal (``-1`` on timeout);
    ``wdl`` is in ``{-1, 0, +1}`` for side-to-move (``-2`` on cooperative timeout).
    """
    if (
        (time_cap_ms > 0.0 or prior_order is not None or score_hint is not None)
        and _CPP_LIB is not None
        and hasattr(_CPP_LIB, "othello_solve_wdl_ordered")
    ):
        return solve_wdl_ordered(
            P,
            O,
            num_threads=num_threads,
            prior_order=prior_order,
            score_hint=score_hint,
            time_cap_ms=time_cap_ms,
        )
    if _CPP_LIB is not None and hasattr(_CPP_LIB, "othello_solve_wdl_move_mt"):
        wdl = ctypes.c_int32(0)
        nodes = ctypes.c_uint64(0)
        mv = int(
            _CPP_LIB.othello_solve_wdl_move_mt(
                P, O, int(num_threads), ctypes.byref(wdl), ctypes.byref(nodes)
            )
        )
        return mv, int(wdl.value), int(nodes.value)
    sq, score, nodes = exact_best_move_mt(P, O, num_threads=max(1, int(num_threads) or 8))
    wdl = 1 if score > 0 else (-1 if score < 0 else 0)
    return (64 if sq < 0 else sq), wdl, nodes


def sq_to_str(sq: int) -> str:
    if sq < 0:
        return "ps"
    return f"{'abcdefgh'[sq % 8]}{(sq // 8) + 1}"


def str_to_sq(text: str) -> int:
    s = text.strip().lower()
    if s in ("ps", "pa", "pass", "--", "-1"):
        return -1
    if len(s) != 2 or s[0] not in "abcdefgh" or s[1] not in "12345678":
        raise ValueError(f"Invalid Othello move string: {text!r}")
    col = ord(s[0]) - ord("a")
    row = int(s[1]) - 1
    return row * 8 + col


def board_to_ascii(P: int, O: int) -> str:
    moves = legal_moves(P, O)
    sp, so = compute_stable_discs(P, O)
    lines = ["  a b c d e f g h"]
    for r in range(8):
        row_chars = []
        for c in range(8):
            b = 1 << (r * 8 + c)
            if P & b:
                row_chars.append("X" if (sp & b) else "x")
            elif O & b:
                row_chars.append("O" if (so & b) else "o")
            elif moves & b:
                row_chars.append("*")
            else:
                row_chars.append(".")
        lines.append(f"{r + 1} " + " ".join(row_chars))
    lines.append(
        f"P(x/X)={popcount(P)} O(o/O)={popcount(O)} empties={64 - popcount(P | O)} "
        f"stable=({popcount(sp)},{popcount(so)}) moves={popcount(moves)}"
    )
    return "\n".join(lines)
