"""Hopf-NNUE (Dihedral-Equivariant Complex-Phase Quadrature NNUE) & HOPFNNU1 Codec.

100% clean-room implementation matching `cpp/othello_core.cpp` bitboard indexing
(`sq = r * 8 + c`, `0..63`) and exact Dirichlet boundary stability (`chi_bc`).

Key mathematical guarantees (proved in `docs/HOPF_NNUE_THEORY_SPEC.md`):
1. Exact `D_4` dihedral invariance (`0` integer discrepancy across all 8 transforms)
   via closed 42-instance `D_4` orbits (`F0..F9`, `114,696` states) and exact
   intra-family mirror tying.
2. Exact `Z_2` color-conjugation equivariance (`0` integer discrepancy between
   `(B, W, stm=0)` and `(W, B, stm=1)`) using absolute-color ternary indexing
   (`0=empty, 1=Black, 2=White`) so C++20 search performs O(flips) incremental
   `int16` accumulator updates with ZERO recomputation on turn switch.
3. Guaranteed overflow-free `int16` accumulation (`|acc_bias| <= 512`, `|E| <= 740`,
   so `512 + 43 * 740 = 32,332 < 32,767`) ensuring strict abelian commutativity
   and bit-exact `incremental == from_scratch` regardless of move order.
4. Hopf Complex-Phase Quadrature coupling `q[j] = (u[j] * v[j]) >> 8` (exact 6-op
   AVX2 `_mm256_mulhi_epi16(u << 4, v << 4)` equivalence for all `u, v in [-256, 255]`)
   plus 8 exact side-to-move global boundary-value features (mobility, potential
   mobility, `chi_bc` stability, disc differential, and `beta_0` empty parity).
5. Self-contained little-endian `HOPFNNU1` (`.hnnue`) binary format with CRC32
   integrity check and embedded Multi-ProbCut `(a, b, sigma)` calibration table.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from othello_hopf.game import bitboard as bb

# ---------------------------------------------------------------------------
# Architectural & Binary Format Constants (HOPFNNU1)
# ---------------------------------------------------------------------------

HOPF_NNUE_MAGIC: bytes = b"HOPFNNU1"
HOPF_NNUE_VERSION: int = 1
HEADER_SIZE: int = 64
HEADER_STRUCT = struct.Struct("<8sIHHHHHHHHHHIIII16s")
assert HEADER_STRUCT.size == HEADER_SIZE

MPC_ENTRY_SIZE: int = 16
MPC_ENTRY_STRUCT = struct.Struct("<BBBBfff")
assert MPC_ENTRY_STRUCT.size == MPC_ENTRY_SIZE

NUM_STAGES: int = 15
NUM_FAMILIES: int = 10
NUM_INSTANCES: int = 42
MAX_PATTERN_LEN: int = 10
MAX_SQ_INCIDENCE: int = 8

ACC_HALF_DIM: int = 32
ACC_DIM: int = 2 * ACC_HALF_DIM  # 64 = 32 Black + 32 White
GLOBAL_DIM: int = 8
MLP_IN_DIM: int = 3 * ACC_HALF_DIM + GLOBAL_DIM  # 104 = r_u(32) + r_v(32) + q(32) + g(8)
HIDDEN_DIM: int = 32

TOTAL_STATES: int = 114_696
NUM_E_ORBITS: int = 61_344
NUM_L_ORBITS: int = 30_505

# Fixed-point quantization scales (all powers of two for exact bit shifts)
ACC_SCALE: int = 128        # 2^7: acc_me, acc_opp, u, v, r_u, r_v, q, global_feats
W1_SCALE: int = 128         # 2^7: Layer-1 int16 weights
B1_SCALE: int = ACC_SCALE * W1_SCALE  # 16384 = 2^14: Layer-1 int32 biases
H1_SCALE: int = 128         # 2^7: Layer-1 clipped ReLU output [0..255]
W2_SCALE: int = 256         # 2^8: Layer-2 int16 weights
B2_SCALE: int = H1_SCALE * W2_SCALE   # 32768 = 2^15: Layer-2 int32 biases
SCORE_SCALE: int = 256      # 2^8: output score in 1/256 disc units
LIN_SCALE: int = SCORE_SCALE  # 256: direct stage-specific linear table L in 1/256 disc units

# Strict overflow-free quantization bounds
ACC_BIAS_MAX_INT16: int = 512   # 512 / 128 = 4.0
E_MAX_INT16: int = 740          # 512 + 43 * 740 = 32,332 < 32,767 (zero int16 wraparound!)
LIN_MAX_INT16: int = 32_767     # symmetric [-32767, +32767] so -L never overflows int16
W1_MAX_INT16: int = 32_767
W2_MAX_INT16: int = 32_767
SCORE_CLAMP_Q8: int = 64 * SCORE_SCALE  # 16,384 == +-64.0 discs

# Header flags bitmask
FLAG_D4_TIED: int = 1 << 0
FLAG_Z2_TIED: int = 1 << 1
FLAG_HAS_MPC_TABLE: int = 1 << 2

# Canonical 16 Multi-ProbCut (d_shallow, d_deep) depth pairs across 15 stages (240 entries)
DEFAULT_MPC_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 3),
    (2, 4),
    (1, 5),
    (2, 6),
    (3, 7),
    (4, 8),
    (3, 9),
    (4, 10),
    (5, 11),
    (4, 12),
    (5, 13),
    (6, 14),
    (6, 16),
    (6, 18),
    (8, 20),
    (8, 22),
)

# 64-bit bitboard constants matching `cpp/othello_core.cpp`
_MASK64 = bb.MASK64
_FILE_A = bb.FILE_A
_FILE_H = bb.FILE_H
_NOT_A = bb.NOT_A
_NOT_H = bb.NOT_H
_RANK_1 = bb.RANK_1
_RANK_8 = bb.RANK_8
_EDGE_MASK = bb.EDGE_MASK
_BIT_SHIFTS_U64 = np.arange(64, dtype=np.uint64)


# ---------------------------------------------------------------------------
# 10 Clean-Room Canonical D4-Orbit Pattern Families (F0..F9, 42 Instances)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PatternFamilySpec:
    family_id: int
    name: str
    length: int
    base_coords: tuple[tuple[int, int], ...]
    base_squares: tuple[int, ...]
    coset_syms: tuple[int, ...]
    mirror_perm: tuple[int, ...]
    offset: int
    num_states: int
    num_instances: int


_RAW_FAMILY_DEFS: tuple[tuple[str, tuple[tuple[int, int], ...], tuple[int, ...], tuple[int, ...]], ...] = (
    (
        "F0_edge2x",
        ((0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (1, 1), (1, 6)),
        (0, 1, 2, 3),
        (7, 6, 5, 4, 3, 2, 1, 0, 9, 8),
    ),
    (
        "F1_corner2x4",
        ((0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)),
        (0, 1, 2, 3, 4, 5, 6, 7),
        (0, 1, 2, 3, 4, 5, 6, 7),
    ),
    (
        "F2_corner3x3",
        ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)),
        (0, 1, 2, 3),
        (0, 3, 6, 1, 4, 7, 2, 5, 8),
    ),
    (
        "F3_row2",
        ((1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7)),
        (0, 1, 2, 3),
        (7, 6, 5, 4, 3, 2, 1, 0),
    ),
    (
        "F4_row3",
        ((2, 0), (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (2, 7)),
        (0, 1, 2, 3),
        (7, 6, 5, 4, 3, 2, 1, 0),
    ),
    (
        "F5_row4",
        ((3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (3, 5), (3, 6), (3, 7)),
        (0, 1, 2, 3),
        (7, 6, 5, 4, 3, 2, 1, 0),
    ),
    (
        "F6_diag8",
        ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7)),
        (0, 1),
        (7, 6, 5, 4, 3, 2, 1, 0),
    ),
    (
        "F7_diag7",
        ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)),
        (0, 1, 2, 3),
        (6, 5, 4, 3, 2, 1, 0),
    ),
    (
        "F8_diag6",
        ((0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7)),
        (0, 1, 2, 3),
        (5, 4, 3, 2, 1, 0),
    ),
    (
        "F9_diag5",
        ((0, 3), (1, 4), (2, 5), (3, 6), (4, 7)),
        (0, 1, 2, 3),
        (4, 3, 2, 1, 0),
    ),
)


@dataclass(frozen=True)
class HopfNNUETables:
    """Precomputed geometry, incidence, and `(D4 x Z2)` quotient orbit tables."""

    families: tuple[PatternFamilySpec, ...]
    instance_family: np.ndarray      # [42] int32
    instance_sym: np.ndarray         # [42] int32
    instance_offset: np.ndarray      # [42] int32
    instance_length: np.ndarray      # [42] int32
    instance_squares: np.ndarray     # [42, 10] uint8 (zero-padded for k >= L)
    instance_pow3: np.ndarray        # [42, 10] int32 (zero-padded for k >= L)
    sq_incidence_count: np.ndarray   # [64] uint8 (min=4, max=8)
    sq_incidence_inst: np.ndarray    # [64, 8] uint8
    sq_incidence_stride: np.ndarray  # [64, 8] int32 (3^k)
    mirror_global: np.ndarray        # [114696] int32: mu(g)
    swap_global: np.ndarray          # [114696] int32: kappa(g)
    orbit_B: np.ndarray              # [114696] int32 in [0, 61344)
    orbit_W: np.ndarray              # [114696] int32 in [0, 61344)
    lin_orbit: np.ndarray            # [114696] int32 in [0, 30505)
    lin_sign: np.ndarray             # [114696] int8 in {-1, 0, +1}


_TABLES_SINGLETON: Optional[HopfNNUETables] = None


def _build_hopf_nnue_tables() -> HopfNNUETables:
    families: list[PatternFamilySpec] = []
    inst_family = np.zeros(NUM_INSTANCES, dtype=np.int32)
    inst_sym = np.zeros(NUM_INSTANCES, dtype=np.int32)
    inst_offset = np.zeros(NUM_INSTANCES, dtype=np.int32)
    inst_length = np.zeros(NUM_INSTANCES, dtype=np.int32)
    inst_squares = np.zeros((NUM_INSTANCES, MAX_PATTERN_LEN), dtype=np.uint8)
    inst_pow3 = np.zeros((NUM_INSTANCES, MAX_PATTERN_LEN), dtype=np.int32)

    sq_inc_lists: list[list[tuple[int, int]]] = [[] for _ in range(64)]

    mirror_global = np.zeros(TOTAL_STATES, dtype=np.int32)
    swap_global = np.zeros(TOTAL_STATES, dtype=np.int32)
    orbit_B = np.zeros(TOTAL_STATES, dtype=np.int32)
    orbit_W = np.zeros(TOTAL_STATES, dtype=np.int32)
    lin_orbit = np.zeros(TOTAL_STATES, dtype=np.int32)
    lin_sign = np.zeros(TOTAL_STATES, dtype=np.int8)

    swap_digit_lut = np.array([0, 2, 1], dtype=np.int32)

    offset = 0
    inst_idx = 0
    next_e_orb = 0
    next_l_orb = 0

    for fid, (name, base_coords, coset_syms, mirror_perm) in enumerate(_RAW_FAMILY_DEFS):
        L = len(base_coords)
        n_states = 3 ** L
        base_sq = tuple(r * 8 + c for r, c in base_coords)
        spec = PatternFamilySpec(
            family_id=fid,
            name=name,
            length=L,
            base_coords=base_coords,
            base_squares=base_sq,
            coset_syms=coset_syms,
            mirror_perm=mirror_perm,
            offset=offset,
            num_states=n_states,
            num_instances=len(coset_syms),
        )
        families.append(spec)

        pow3 = [3 ** k for k in range(L)]
        for sym in coset_syms:
            inst_family[inst_idx] = fid
            inst_sym[inst_idx] = sym
            inst_offset[inst_idx] = offset
            inst_length[inst_idx] = L
            for k, q in enumerate(base_sq):
                tsq = bb.D4_MAP[sym][q]
                inst_squares[inst_idx, k] = tsq
                inst_pow3[inst_idx, k] = pow3[k]
                sq_inc_lists[tsq].append((inst_idx, pow3[k]))
            inst_idx += 1

        # Vectorized computation of mirror mu(s) and color-swap kappa(s) on [0..3^L)
        states = np.arange(n_states, dtype=np.int32)
        rem = states.copy()
        mu_local = np.zeros(n_states, dtype=np.int32)
        kap_local = np.zeros(n_states, dtype=np.int32)
        for k in range(L):
            d = rem % 3
            rem //= 3
            mu_local += d * pow3[mirror_perm[k]]
            kap_local += swap_digit_lut[d] * pow3[k]

        sl = slice(offset, offset + n_states)
        mirror_global[sl] = offset + mu_local
        swap_global[sl] = offset + kap_local

        # Canonical `(D4 x Z2)` orbits on (s, c) for E = (E_B, E_W):
        # Orbit of (s, 0) = {(s, 0), (mu[s], 0), (kap[s], 1), (mu[kap[s]], 1)}
        # Canonical key = min_{elem in orbit} (2 * state + channel)
        mukap_local = mu_local[kap_local]
        key_B = np.minimum(
            np.minimum(2 * states, 2 * mu_local),
            np.minimum(2 * kap_local + 1, 2 * mukap_local + 1),
        )
        key_W = np.minimum(
            np.minimum(2 * states + 1, 2 * mu_local + 1),
            np.minimum(2 * kap_local, 2 * mukap_local),
        )
        all_keys = np.concatenate([key_B, key_W])
        uniq_e, inv_e = np.unique(all_keys, return_inverse=True)
        orbit_B[sl] = next_e_orb + inv_e[:n_states].astype(np.int32)
        orbit_W[sl] = next_e_orb + inv_e[n_states:].astype(np.int32)
        next_e_orb += int(uniq_e.shape[0])

        # Canonical signed `(D4 x Z2)` orbits for antisymmetric L:
        # pos_rep = min(s, mu[s]), neg_rep = min(kap[s], mu[kap[s]])
        # If pos_rep == neg_rep: forced zero (lin_sign = 0, lin_orbit = 0).
        # Else canonical orbit key = min(pos_rep, neg_rep), sign = +1 if pos_rep < neg_rep else -1.
        pos_rep = np.minimum(states, mu_local)
        neg_rep = np.minimum(kap_local, mukap_local)
        nonzero_mask = pos_rep != neg_rep
        l_keys = np.minimum(pos_rep[nonzero_mask], neg_rep[nonzero_mask])
        uniq_l, inv_l = np.unique(l_keys, return_inverse=True)
        f_lin_orb = np.zeros(n_states, dtype=np.int32)
        f_lin_sgn = np.zeros(n_states, dtype=np.int8)
        f_lin_orb[nonzero_mask] = next_l_orb + inv_l.astype(np.int32)
        f_lin_sgn[nonzero_mask] = np.where(
            pos_rep[nonzero_mask] < neg_rep[nonzero_mask], 1, -1
        ).astype(np.int8)
        lin_orbit[sl] = f_lin_orb
        lin_sign[sl] = f_lin_sgn
        next_l_orb += int(uniq_l.shape[0])

        offset += n_states

    assert inst_idx == NUM_INSTANCES, f"Expected {NUM_INSTANCES} instances, got {inst_idx}"
    assert offset == TOTAL_STATES, f"Expected {TOTAL_STATES} states, got {offset}"
    assert next_e_orb == NUM_E_ORBITS, f"Expected {NUM_E_ORBITS} E orbits, got {next_e_orb}"
    assert next_l_orb == NUM_L_ORBITS, f"Expected {NUM_L_ORBITS} L orbits, got {next_l_orb}"

    sq_inc_count = np.zeros(64, dtype=np.uint8)
    sq_inc_inst = np.zeros((64, MAX_SQ_INCIDENCE), dtype=np.uint8)
    sq_inc_stride = np.zeros((64, MAX_SQ_INCIDENCE), dtype=np.int32)
    for sq in range(64):
        inc = sq_inc_lists[sq]
        assert len(inc) <= MAX_SQ_INCIDENCE, f"Square {sq} incidence {len(inc)} > {MAX_SQ_INCIDENCE}"
        sq_inc_count[sq] = len(inc)
        for j, (ii, st) in enumerate(inc):
            sq_inc_inst[sq, j] = ii
            sq_inc_stride[sq, j] = st

    return HopfNNUETables(
        families=tuple(families),
        instance_family=inst_family,
        instance_sym=inst_sym,
        instance_offset=inst_offset,
        instance_length=inst_length,
        instance_squares=inst_squares,
        instance_pow3=inst_pow3,
        sq_incidence_count=sq_inc_count,
        sq_incidence_inst=sq_inc_inst,
        sq_incidence_stride=sq_inc_stride,
        mirror_global=mirror_global,
        swap_global=swap_global,
        orbit_B=orbit_B,
        orbit_W=orbit_W,
        lin_orbit=lin_orbit,
        lin_sign=lin_sign,
    )


def get_hopf_nnue_tables() -> HopfNNUETables:
    """Return the cached singleton `HopfNNUETables`."""
    global _TABLES_SINGLETON
    if _TABLES_SINGLETON is None:
        _TABLES_SINGLETON = _build_hopf_nnue_tables()
    return _TABLES_SINGLETON


# ---------------------------------------------------------------------------
# Bitboard Primitives & Exact Global Boundary-Value Features
# (100% Bit-Exact Parity with `cpp/othello_core.cpp`)
# ---------------------------------------------------------------------------

def stage_from_disc_count(discs: int) -> int:
    """Map total disc count `[4..64]` to stage index `[0..14]`."""
    if discs <= 4:
        return 0
    s = (discs - 4) >> 2
    return 14 if s > 14 else s


def stage_from_bitboards(B: int, W: int) -> int:
    """Compute game stage `min(14, max(0, (popcount(B|W) - 4) // 4))`."""
    return stage_from_disc_count(((B | W) & _MASK64).bit_count())


def _adj8_mask_py(x: int) -> int:
    """8-connected neighbor mask of bitboard `x` (matches `cpp/othello_core.cpp`)."""
    x &= _MASK64
    return (
        (((x & _NOT_H) << 1) & _MASK64)
        | ((x & _NOT_A) >> 1)
        | ((x << 8) & _MASK64)
        | (x >> 8)
        | (((x & _NOT_H) << 9) & _MASK64)
        | ((x & _NOT_A) >> 9)
        | (((x & _NOT_A) << 7) & _MASK64)
        | ((x & _NOT_H) >> 7)
    )


def compute_potential_mobility_py(P: int, O: int) -> tuple[int, int]:
    """Return `(my_pot_mob, opp_pot_mob)` as empty squares 8-adjacent to opponent/me.

    Exact C++20 definition:
        empty = ~(P | O);
        my_pot_mob  = popcount(empty & adj8(O));
        opp_pot_mob = popcount(empty & adj8(P));
    """
    empty = _MASK64 ^ ((P | O) & _MASK64)
    my_pot = (empty & _adj8_mask_py(O)).bit_count()
    opp_pot = (empty & _adj8_mask_py(P)).bit_count()
    return my_pot, opp_pot


def compute_chi_bc_swar_py(P: int, O: int) -> tuple[int, int]:
    """Pure-Python line-by-line mirror of `othello::compute_stable_both` in `cpp/othello_core.cpp`.

    Uses branchless SWAR full rows/columns + 3-step Kogge-Stone full diagonals +
    exact 4-axis fixed-point Dirichlet boundary propagation.
    """
    P &= _MASK64
    O &= _MASK64
    if not P and not O:
        return 0, 0
    occ = P | O

    # 1. Branchless SWAR full rows
    full_h = occ
    full_h &= full_h >> 4
    full_h &= full_h >> 2
    full_h &= full_h >> 1
    full_h &= 0x0101010101010101
    full_h = (full_h * 0xFF) & _MASK64

    # 2. Branchless SWAR full columns
    full_v = occ
    full_v &= full_v >> 32
    full_v &= full_v >> 16
    full_v &= full_v >> 8
    full_v &= 0x00000000000000FF
    full_v = (full_v * 0x0101010101010101) & _MASK64

    # 3. Branchless 3-step Kogge-Stone full main (+9/-9) & anti (+7/-7) diagonals
    empty = _MASK64 ^ occ
    e9 = empty
    e9 |= (((e9 & _NOT_H) << 9) & _MASK64) | ((e9 & _NOT_A) >> 9)
    e9 |= (((e9 & 0x00003F3F3F3F3F3F) << 18) & _MASK64) | ((e9 & 0xFCFCFCFCFCFC0000) >> 18)
    e9 |= (((e9 & 0x000000000F0F0F0F) << 36) & _MASK64) | ((e9 & 0xF0F0F0F000000000) >> 36)
    full_d1 = _MASK64 ^ e9

    e7 = empty
    e7 |= (((e7 & _NOT_A) << 7) & _MASK64) | ((e7 & _NOT_H) >> 7)
    e7 |= (((e7 & 0x0000FCFCFCFCFCFC) << 14) & _MASK64) | ((e7 & 0x3F3F3F3F3F3F0000) >> 14)
    e7 |= (((e7 & 0x00000000F0F0F0F0) << 28) & _MASK64) | ((e7 & 0x0F0F0F0F00000000) >> 28)
    full_d2 = _MASK64 ^ e7

    base_h = full_h | _FILE_A | _FILE_H
    base_v = full_v | _RANK_1 | _RANK_8
    base_d1 = full_d1 | _EDGE_MASK
    base_d2 = full_d2 | _EDGE_MASK
    base_all = base_h & base_v & base_d1 & base_d2

    def _propagate(C: int) -> int:
        if not C:
            return 0
        stable = C & base_all
        if not stable:
            return 0
        while True:
            safe_h = base_h | (((stable & _NOT_H) << 1) & _MASK64) | ((stable & _NOT_A) >> 1)
            safe_v = base_v | ((stable << 8) & _MASK64) | (stable >> 8)
            safe_d1 = base_d1 | (((stable & _NOT_H) << 9) & _MASK64) | ((stable & _NOT_A) >> 9)
            safe_d2 = base_d2 | (((stable & _NOT_A) << 7) & _MASK64) | ((stable & _NOT_H) >> 7)
            nxt = stable | (C & safe_h & safe_v & safe_d1 & safe_d2)
            if nxt == stable:
                return stable
            stable = nxt

    return _propagate(P), _propagate(O)


def extract_global_features_int16(
    P: int, O: int, *, use_cpp_core: bool = True
) -> np.ndarray:
    """Extract the 8 exact side-to-move `int16` global boundary-value features.

    Layout (all scaled around `ACC_SCALE = 128`):
        g[0] = my_mob      * 8    (popcount(legal_moves(P, O)) * 8)
        g[1] = opp_mob     * 8    (popcount(legal_moves(O, P)) * 8)
        g[2] = my_pot_mob  * 4    (popcount(empty & adj8(O)) * 4)
        g[3] = opp_pot_mob * 4    (popcount(empty & adj8(P)) * 4)
        g[4] = my_chi_bc   * 4    (popcount(stable_P) * 4)
        g[5] = opp_chi_bc  * 4    (popcount(stable_O) * 4)
        g[6] = disc_diff   * 4    ((popcount(P) - popcount(O)) * 4)
        g[7] = +128 if (empties & 1) else -128   (beta_0 last-move parity)
    """
    P &= _MASK64
    O &= _MASK64
    if use_cpp_core and bb.has_cpp_core():
        my_mob = bb.legal_moves(P, O).bit_count()
        opp_mob = bb.legal_moves(O, P).bit_count()
        sp, so = bb.compute_stable_discs(P, O)
    else:
        my_mob = bb.legal_moves_py(P, O).bit_count()
        opp_mob = bb.legal_moves_py(O, P).bit_count()
        sp, so = compute_chi_bc_swar_py(P, O)

    my_pot, opp_pot = compute_potential_mobility_py(P, O)
    p_cnt = P.bit_count()
    o_cnt = O.bit_count()
    empties = 64 - (P | O).bit_count()

    return np.array(
        [
            my_mob * 8,
            opp_mob * 8,
            my_pot * 4,
            opp_pot * 4,
            sp.bit_count() * 4,
            so.bit_count() * 4,
            (p_cnt - o_cnt) * 4,
            128 if (empties & 1) else -128,
        ],
        dtype=np.int16,
    )


def extract_pattern_indices_single(B: int, W: int) -> np.ndarray:
    """Compute the 42 absolute-color global pattern indices `[42]` (`int32`) from `(B, W)`."""
    tbl = get_hopf_nnue_tables()
    b_u = np.uint64(B & _MASK64)
    w_u = np.uint64(W & _MASK64)
    digits = (
        ((b_u >> _BIT_SHIFTS_U64) & np.uint64(1)).astype(np.int32)
        + 2 * ((w_u >> _BIT_SHIFTS_U64) & np.uint64(1)).astype(np.int32)
    )
    return (
        tbl.instance_offset
        + (digits[tbl.instance_squares] * tbl.instance_pow3).sum(axis=-1, dtype=np.int32)
    ).astype(np.int32)


def extract_pattern_indices_batch(
    Bs: Sequence[int] | np.ndarray, Ws: Sequence[int] | np.ndarray
) -> np.ndarray:
    """Vectorized extraction of `[N, 42]` (`int32`) absolute-color pattern indices."""
    b_arr = np.ascontiguousarray(Bs, dtype=np.uint64)
    w_arr = np.ascontiguousarray(Ws, dtype=np.uint64)
    n = int(b_arr.shape[0])
    if n == 0:
        return np.empty((0, NUM_INSTANCES), dtype=np.int32)
    tbl = get_hopf_nnue_tables()
    digits = (
        ((b_arr[:, None] >> _BIT_SHIFTS_U64[None, :]) & np.uint64(1)).astype(np.int32)
        + 2 * ((w_arr[:, None] >> _BIT_SHIFTS_U64[None, :]) & np.uint64(1)).astype(np.int32)
    )  # [N, 64]
    gathered = digits[:, tbl.instance_squares]  # [N, 42, 10]
    return (
        tbl.instance_offset[None, :]
        + (gathered * tbl.instance_pow3[None, :, :]).sum(axis=-1, dtype=np.int32)
    ).astype(np.int32)


def extract_hopf_nnue_batch(
    Ps: Sequence[int] | np.ndarray,
    Os: Sequence[int] | np.ndarray,
    *,
    stm: Optional[Sequence[int] | np.ndarray] = None,
    absolute: bool = False,
    use_cpp_core: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract batched `(global_idx [N, 42] int32, global_feats [N, 8] float32, stages [N] int64)`.

    - If `absolute=False` (default, standard player-relative `(P, O)` datasets):
      treats `B = Ps, W = Os, stm = 0`.
    - If `absolute=True`:
      treats inputs as absolute `(Bs, Ws)` with side-to-move `stm` (`0=Black, 1=White`),
      computing the 8 global features from the side-to-move perspective.
    """
    a_arr = np.ascontiguousarray(Ps, dtype=np.uint64)
    b_arr = np.ascontiguousarray(Os, dtype=np.uint64)
    n = int(a_arr.shape[0])
    if n == 0:
        return (
            np.empty((0, NUM_INSTANCES), dtype=np.int32),
            np.empty((0, GLOBAL_DIM), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    global_idx = extract_pattern_indices_batch(a_arr, b_arr)
    g_i16 = np.empty((n, GLOBAL_DIM), dtype=np.int16)
    stages = np.empty((n,), dtype=np.int64)

    stm_arr: Optional[np.ndarray] = None
    if absolute:
        if stm is None:
            stm_arr = np.zeros(n, dtype=np.int64)
        else:
            stm_arr = np.ascontiguousarray(stm, dtype=np.int64)

    for i in range(n):
        u0 = int(a_arr[i])
        u1 = int(b_arr[i])
        if absolute and stm_arr is not None and int(stm_arr[i]) == 1:
            p_bb, o_bb = u1, u0
        else:
            p_bb, o_bb = u0, u1
        g_i16[i] = extract_global_features_int16(p_bb, o_bb, use_cpp_core=use_cpp_core)
        stages[i] = stage_from_bitboards(u0, u1)

    global_feats_f32 = g_i16.astype(np.float32) * (1.0 / float(ACC_SCALE))
    return global_idx, global_feats_f32, stages


# ---------------------------------------------------------------------------
# Multi-ProbCut (MPC) Table Representation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MpcEntry:
    """Single Multi-ProbCut regression record: `v_deep = a * v_shallow + b + N(0, sigma^2)`."""

    d_shallow: int
    d_deep: int
    stage: int
    a: float
    b: float
    sigma: float


def default_mpc_table() -> list[MpcEntry]:
    """Return a clean default 240-entry MPC table (`15` stages x `16` depth pairs)."""
    entries: list[MpcEntry] = []
    for stage in range(NUM_STAGES):
        # Conservative baseline sigma decreasing toward endgame until Wave-2 empirical fit
        stage_factor = 1.0 - 0.03 * stage
        for d_shallow, d_deep in DEFAULT_MPC_PAIRS:
            delta_d = max(1, d_deep - d_shallow)
            sigma = round(float((1.8 + 0.35 * delta_d) * stage_factor), 4)
            entries.append(
                MpcEntry(
                    d_shallow=int(d_shallow),
                    d_deep=int(d_deep),
                    stage=int(stage),
                    a=1.0,
                    b=0.0,
                    sigma=sigma,
                )
            )
    return entries


# ---------------------------------------------------------------------------
# Straight-Through Estimator (STE) Helpers for QAT
# ---------------------------------------------------------------------------

def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def _ste_quant(x: torch.Tensor, scale: int, qmin: int, qmax: int) -> torch.Tensor:
    s = float(scale)
    q = _ste_round(x * s).clamp(float(qmin), float(qmax))
    return q / s


# ---------------------------------------------------------------------------
# PyTorch Model: Exact (D4 x Z2) Quotient-Parameterized `HopfNNUE`
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HopfNNUEConfig:
    acc_half_dim: int = ACC_HALF_DIM
    hidden_dim: int = HIDDEN_DIM
    num_stages: int = NUM_STAGES
    global_dim: int = GLOBAL_DIM
    init_embed_std: float = 0.05
    init_lin_std: float = 0.0
    init_w1_std: float = 0.08
    init_w2_std: float = 0.10


class HopfNNUE(nn.Module):
    """Dihedral-Equivariant Complex-Phase Quadrature NNUE (`HOPFNNU1`).

    Symmetries are enforced EXACTLY BY CONSTRUCTION via quotient orbit indexing:
    - `E_canon` (`[61344, 32]`): exact `(D4 x Z2)` orbits of `(state, color_channel)`.
    - `L_canon` (`[15, 30505]`): exact signed `(D4 x Z2)` antisymmetric orbits.
    - `acc_bias` (`[32]`): color-shared spinor baseline.
    - Stage-conditioned Hopf Quadrature MLP (`104 -> 32 -> 1`, 15 stages).
    """

    def __init__(self, cfg: Optional[HopfNNUEConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or HopfNNUEConfig()
        if (
            self.cfg.acc_half_dim != ACC_HALF_DIM
            or self.cfg.hidden_dim != HIDDEN_DIM
            or self.cfg.num_stages != NUM_STAGES
            or self.cfg.global_dim != GLOBAL_DIM
        ):
            raise ValueError(
                "HOPFNNU1 requires fixed canonical dimensions "
                f"(acc_half_dim={ACC_HALF_DIM}, hidden_dim={HIDDEN_DIM}, "
                f"num_stages={NUM_STAGES}, global_dim={GLOBAL_DIM})"
            )

        tbl = get_hopf_nnue_tables()

        # Non-trainable quotient lookup buffers (automatically follow .to(device))
        self.register_buffer("orbit_B", torch.from_numpy(tbl.orbit_B.astype(np.int64)))
        self.register_buffer("orbit_W", torch.from_numpy(tbl.orbit_W.astype(np.int64)))
        self.register_buffer("lin_orbit", torch.from_numpy(tbl.lin_orbit.astype(np.int64)))
        self.register_buffer("lin_sign", torch.from_numpy(tbl.lin_sign.astype(np.float32)))

        # Free canonical trainable parameters (2,471,510 total)
        self.acc_bias = nn.Parameter(torch.zeros(ACC_HALF_DIM, dtype=torch.float32))
        self.E_canon = nn.Parameter(torch.empty(NUM_E_ORBITS, ACC_HALF_DIM, dtype=torch.float32))
        self.L_canon = nn.Parameter(torch.zeros(NUM_STAGES, NUM_L_ORBITS, dtype=torch.float32))

        self.W1 = nn.Parameter(torch.empty(NUM_STAGES, HIDDEN_DIM, MLP_IN_DIM, dtype=torch.float32))
        self.b1 = nn.Parameter(torch.zeros(NUM_STAGES, HIDDEN_DIM, dtype=torch.float32))
        self.W2 = nn.Parameter(torch.empty(NUM_STAGES, HIDDEN_DIM, dtype=torch.float32))
        self.b2 = nn.Parameter(torch.zeros(NUM_STAGES, dtype=torch.float32))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.zeros_(self.acc_bias)
        nn.init.normal_(self.E_canon, mean=0.0, std=self.cfg.init_embed_std)
        if self.cfg.init_lin_std > 0.0:
            nn.init.normal_(self.L_canon, mean=0.0, std=self.cfg.init_lin_std)
        else:
            nn.init.zeros_(self.L_canon)
        nn.init.normal_(self.W1, mean=0.0, std=self.cfg.init_w1_std)
        nn.init.zeros_(self.b1)
        nn.init.normal_(self.W2, mean=0.0, std=self.cfg.init_w2_std)
        nn.init.zeros_(self.b2)

    @torch.no_grad()
    def enforce_symmetries(self) -> None:
        """Clamp free canonical weights strictly inside overflow-free `HOPFNNU1` bounds.

        Note: Exact `D_4` mirror invariance and `Z_2` color-conjugation equivariance
        hold identically by quotient-orbit construction at every step; this method
        enforces the exact `int16` overflow-safety bounds during QAT/export.
        """
        self.acc_bias.clamp_(-ACC_BIAS_MAX_INT16 / ACC_SCALE, ACC_BIAS_MAX_INT16 / ACC_SCALE)
        self.E_canon.clamp_(-E_MAX_INT16 / ACC_SCALE, E_MAX_INT16 / ACC_SCALE)
        self.L_canon.clamp_(-LIN_MAX_INT16 / LIN_SCALE, LIN_MAX_INT16 / LIN_SCALE)
        self.W1.clamp_(-W1_MAX_INT16 / W1_SCALE, W1_MAX_INT16 / W1_SCALE)
        self.W2.clamp_(-W2_MAX_INT16 / W2_SCALE, W2_MAX_INT16 / W2_SCALE)

    def param_counts(self) -> dict[str, int]:
        """Return exact breakdown of canonical trainable and materialized `.hnnue` parameters."""
        c_acc_bias = int(self.acc_bias.numel())
        c_e = int(self.E_canon.numel())
        c_l = int(self.L_canon.numel())
        c_mlp = int(self.W1.numel() + self.b1.numel() + self.W2.numel() + self.b2.numel())
        c_total = c_acc_bias + c_e + c_l + c_mlp

        m_e = TOTAL_STATES * ACC_DIM
        m_l = NUM_STAGES * TOTAL_STATES
        m_total = c_acc_bias + m_e + m_l + c_mlp
        return {
            "canonical_total": c_total,
            "canonical_acc_bias": c_acc_bias,
            "canonical_E": c_e,
            "canonical_L": c_l,
            "canonical_mlp": c_mlp,
            "materialized_total": m_total,
            "materialized_acc_bias": c_acc_bias,
            "materialized_E": m_e,
            "materialized_L": m_l,
            "materialized_mlp": c_mlp,
        }

    def forward(
        self,
        global_idx: torch.Tensor,
        global_feats: torch.Tensor,
        stage: torch.Tensor,
        stm: Optional[torch.Tensor] = None,
        *,
        quant_aware: bool = False,
        clamp_output: bool = False,
    ) -> torch.Tensor:
        """Evaluate a batch of boards and return predicted disc differential `[B]`.

        Args:
            global_idx: `[B, 42]` int64/int32 absolute-color global pattern indices in `[0, 114696)`.
            global_feats: `[B, 8]` float32 global boundary-value features (already scaled by `1/128`).
            stage: `[B]` int64 stage indices in `[0..14]`.
            stm: Optional `[B]` int64/bool side-to-move (`0=Black, 1=White`). Defaults to all `0`
                 (player-relative `(P, O)` convention).
            quant_aware: If True, applies Straight-Through Estimator (STE) fake quantization
                 matching the exact `HOPFNNU1` fixed-point grid.
            clamp_output: If True, clamps output to `[-64.0, +64.0]`.
        """
        idx = global_idx.long()
        st = stage.long()

        if quant_aware:
            b_acc = _ste_quant(self.acc_bias, ACC_SCALE, -ACC_BIAS_MAX_INT16, ACC_BIAS_MAX_INT16)
            e_c = _ste_quant(self.E_canon, ACC_SCALE, -E_MAX_INT16, E_MAX_INT16)
            l_c = _ste_quant(self.L_canon, LIN_SCALE, -LIN_MAX_INT16, LIN_MAX_INT16)
            w1 = _ste_quant(self.W1, W1_SCALE, -W1_MAX_INT16, W1_MAX_INT16)
            b1 = _ste_quant(self.b1, B1_SCALE, -(1 << 30), (1 << 30) - 1)
            w2 = _ste_quant(self.W2, W2_SCALE, -W2_MAX_INT16, W2_MAX_INT16)
            b2 = _ste_quant(self.b2, B2_SCALE, -(1 << 30), (1 << 30) - 1)
        else:
            b_acc = self.acc_bias
            e_c = self.E_canon
            l_c = self.L_canon
            w1 = self.W1
            b1 = self.b1
            w2 = self.W2
            b2 = self.b2

        # 1. Shared spinor accumulators in absolute (B, W) coordinates
        orb_b = self.orbit_B[idx]  # [B, 42]
        orb_w = self.orbit_W[idx]  # [B, 42]
        acc_B = b_acc.unsqueeze(0) + F.embedding(orb_b, e_c).sum(dim=1)  # [B, 32]
        acc_W = b_acc.unsqueeze(0) + F.embedding(orb_w, e_c).sum(dim=1)  # [B, 32]

        if stm is None:
            acc_me, acc_opp = acc_B, acc_W
        else:
            is_w = stm.bool().unsqueeze(-1)
            acc_me = torch.where(is_w, acc_W, acc_B)
            acc_opp = torch.where(is_w, acc_B, acc_W)

        # 2. Hopf complex-phase quadrature feature vector [r_u(32), r_v(32), q(32), g(8)] = 104
        hi_clip = 255.0 / float(ACC_SCALE)
        u = acc_me.clamp(-2.0, hi_clip)
        v = acc_opp.clamp(-2.0, hi_clip)
        r_u = F.relu(u)
        r_v = F.relu(v)
        q = 0.5 * u * v
        if quant_aware:
            q = _ste_quant(q, ACC_SCALE, -255, 256)

        x = torch.cat([r_u, r_v, q, global_feats.to(dtype=u.dtype)], dim=-1)  # [B, 104]

        # 3. Stage-specific Hopf Quadrature MLP (104 -> 32 -> 1)
        w1_s = w1[st]  # [B, 32, 104]
        b1_s = b1[st]  # [B, 32]
        h1 = torch.bmm(w1_s, x.unsqueeze(-1)).squeeze(-1) + b1_s
        h1 = h1.clamp(0.0, hi_clip)
        if quant_aware:
            h1 = _ste_quant(h1, H1_SCALE, 0, 255)

        w2_s = w2[st]  # [B, 32]
        b2_s = b2[st]  # [B]
        v_mlp = (w2_s * h1).sum(dim=-1) + b2_s  # [B]

        # 4. Direct stage-specific antisymmetric linear residual
        l_orb = self.lin_orbit[idx]  # [B, 42]
        l_sgn = self.lin_sign[idx]   # [B, 42]
        v_lin = (l_c[st.unsqueeze(1), l_orb] * l_sgn).sum(dim=1)  # [B]
        if stm is not None:
            v_lin = torch.where(stm.bool(), -v_lin, v_lin)

        score = v_lin + v_mlp
        if clamp_output:
            score = score.clamp(-64.0, 64.0)
        return score

    @torch.no_grad()
    def eval_boards_float(
        self,
        Ps: Sequence[int] | np.ndarray,
        Os: Sequence[int] | np.ndarray,
        *,
        stm: Optional[Sequence[int] | np.ndarray] = None,
        absolute: bool = False,
        quant_aware: bool = False,
        clamp_output: bool = True,
        use_cpp_core: bool = True,
    ) -> np.ndarray:
        """Convenience batched float evaluation directly from uint64 bitboards."""
        device = self.acc_bias.device
        g_idx, g_feats, stages = extract_hopf_nnue_batch(
            Ps, Os, stm=stm, absolute=absolute, use_cpp_core=use_cpp_core
        )
        t_idx = torch.from_numpy(g_idx).to(device=device)
        t_gf = torch.from_numpy(g_feats).to(device=device)
        t_st = torch.from_numpy(stages).to(device=device)
        t_stm = None
        if absolute:
            if stm is None:
                t_stm = torch.zeros(len(stages), dtype=torch.int64, device=device)
            else:
                t_stm = torch.as_tensor(stm, dtype=torch.int64, device=device)
        out = self.forward(
            t_idx, t_gf, t_st, t_stm, quant_aware=quant_aware, clamp_output=clamp_output
        )
        return out.detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def eval_float(
        self,
        P: int,
        O: int,
        *,
        stm: int = 0,
        absolute: bool = False,
        quant_aware: bool = False,
        clamp_output: bool = True,
        use_cpp_core: bool = True,
    ) -> float:
        """Evaluate a single board in float32 (disc units in `[-64.0, +64.0]`)."""
        res = self.eval_boards_float(
            [P],
            [O],
            stm=[stm] if absolute else None,
            absolute=absolute,
            quant_aware=quant_aware,
            clamp_output=clamp_output,
            use_cpp_core=use_cpp_core,
        )
        return float(res[0])

    @torch.no_grad()
    def quantize_to_hopf_nnue(
        self, mpc_table: Optional[Sequence[MpcEntry]] = None
    ) -> "HopfNNUEQuantized":
        """Quantize canonical parameters first, then expand exact `(D4 x Z2)` tables.

        Quantizing canonical quotient orbits BEFORE materializing full tables guarantees
        bit-exact `D_4` invariance and `Z_2` equivariance even on halfway rounding ties.
        """
        tbl = get_hopf_nnue_tables()

        def _q_i16(t: torch.Tensor, scale: int, lo: int, hi: int) -> np.ndarray:
            arr = t.detach().cpu().numpy().astype(np.float64)
            q = np.rint(arr * float(scale))
            return np.clip(q, lo, hi).astype(np.int16)

        def _q_i32_bias(t: torch.Tensor, scale: int, half_round_offset: int) -> np.ndarray:
            arr = t.detach().cpu().numpy().astype(np.float64)
            q = np.rint(arr * float(scale)) + float(half_round_offset)
            return np.clip(q, -(1 << 30), (1 << 30) - 1).astype(np.int32)

        acc_bias_q = _q_i16(self.acc_bias, ACC_SCALE, -ACC_BIAS_MAX_INT16, ACC_BIAS_MAX_INT16)
        e_canon_q = _q_i16(self.E_canon, ACC_SCALE, -E_MAX_INT16, E_MAX_INT16)
        l_canon_q = _q_i16(self.L_canon, LIN_SCALE, -LIN_MAX_INT16, LIN_MAX_INT16)

        # Materialize full [114696, 64] E = [E_B, E_W] with bit-exact symmetry
        E_full = np.empty((TOTAL_STATES, ACC_DIM), dtype=np.int16)
        E_full[:, :ACC_HALF_DIM] = e_canon_q[tbl.orbit_B]
        E_full[:, ACC_HALF_DIM:] = e_canon_q[tbl.orbit_W]

        # Materialize full [15, 114696] L with bit-exact mirror invariance & color antisymmetry
        sgn_i16 = tbl.lin_sign.astype(np.int16)[None, :]  # [1, 114696]
        L_full = (l_canon_q[:, tbl.lin_orbit] * sgn_i16).astype(np.int16)

        W1_q = _q_i16(self.W1, W1_SCALE, -W1_MAX_INT16, W1_MAX_INT16)
        # Adding +64 (half LSB of `>> 7`) makes C++ arithmetic shift `>> 7` round-to-nearest!
        b1_q = _q_i32_bias(self.b1, B1_SCALE, 64)
        W2_q = _q_i16(self.W2, W2_SCALE, -W2_MAX_INT16, W2_MAX_INT16)
        b2_q = _q_i32_bias(self.b2, B2_SCALE, 64)

        mpc_list = list(mpc_table) if mpc_table is not None else default_mpc_table()
        flags = FLAG_D4_TIED | FLAG_Z2_TIED | (FLAG_HAS_MPC_TABLE if len(mpc_list) > 0 else 0)

        return HopfNNUEQuantized(
            acc_bias=np.ascontiguousarray(acc_bias_q, dtype=np.int16),
            E=np.ascontiguousarray(E_full, dtype=np.int16),
            L=np.ascontiguousarray(L_full, dtype=np.int16),
            W1=np.ascontiguousarray(W1_q, dtype=np.int16),
            b1=np.ascontiguousarray(b1_q, dtype=np.int32),
            W2=np.ascontiguousarray(W2_q, dtype=np.int16),
            b2=np.ascontiguousarray(b2_q, dtype=np.int32),
            mpc_table=mpc_list,
            flags=flags,
        )

    @torch.no_grad()
    def export_hnnue(
        self,
        path: Union[str, Path],
        mpc_table: Optional[Sequence[MpcEntry]] = None,
    ) -> int:
        """Quantize this model and write a bit-exact `HOPFNNU1` (`.hnnue`) binary file."""
        qmodel = self.quantize_to_hopf_nnue(mpc_table=mpc_table)
        return qmodel.export_hnnue(path)


# ---------------------------------------------------------------------------
# Bit-Exact `int16/int32` Reference Evaluator, Incremental Accumulator & Codec
# ---------------------------------------------------------------------------

@dataclass
class HopfNNUEAccumulator:
    """Mutable incremental state mirroring C++20 `HopfNNUEState` in search."""

    global_idx: np.ndarray  # [42] int32
    acc: np.ndarray         # [64] int16 ([0..31]=acc_B, [32..63]=acc_W)
    B: int                  # uint64 absolute Black bitboard
    W: int                  # uint64 absolute White bitboard
    discs: int              # popcount(B | W)

    def copy(self) -> "HopfNNUEAccumulator":
        return HopfNNUEAccumulator(
            global_idx=self.global_idx.copy(),
            acc=self.acc.copy(),
            B=self.B,
            W=self.W,
            discs=self.discs,
        )


class HopfNNUEQuantized:
    """Bit-exact `HOPFNNU1` integer model matching C++20 AVX2 with `0` discrepancy."""

    def __init__(
        self,
        *,
        acc_bias: np.ndarray,
        E: np.ndarray,
        L: np.ndarray,
        W1: np.ndarray,
        b1: np.ndarray,
        W2: np.ndarray,
        b2: np.ndarray,
        mpc_table: Optional[Sequence[MpcEntry]] = None,
        flags: int = FLAG_D4_TIED | FLAG_Z2_TIED | FLAG_HAS_MPC_TABLE,
    ) -> None:
        self.acc_bias = np.ascontiguousarray(acc_bias, dtype=np.int16)
        self.E = np.ascontiguousarray(E, dtype=np.int16)
        self.L = np.ascontiguousarray(L, dtype=np.int16)
        self.W1 = np.ascontiguousarray(W1, dtype=np.int16)
        self.b1 = np.ascontiguousarray(b1, dtype=np.int32)
        self.W2 = np.ascontiguousarray(W2, dtype=np.int16)
        self.b2 = np.ascontiguousarray(b2, dtype=np.int32)
        self.mpc_table: list[MpcEntry] = (
            list(mpc_table) if mpc_table is not None else default_mpc_table()
        )
        self.flags = int(flags)
        self._validate_shapes()

    def _validate_shapes(self) -> None:
        assert self.acc_bias.shape == (ACC_HALF_DIM,), self.acc_bias.shape
        assert self.E.shape == (TOTAL_STATES, ACC_DIM), self.E.shape
        assert self.L.shape == (NUM_STAGES, TOTAL_STATES), self.L.shape
        assert self.W1.shape == (NUM_STAGES, HIDDEN_DIM, MLP_IN_DIM), self.W1.shape
        assert self.b1.shape == (NUM_STAGES, HIDDEN_DIM), self.b1.shape
        assert self.W2.shape == (NUM_STAGES, HIDDEN_DIM), self.W2.shape
        assert self.b2.shape == (NUM_STAGES,), self.b2.shape

    def verify_symmetry_tables(self) -> None:
        """Assert bit-exact `D_4` mirror invariance, `Z_2` color tying, and int16 safety bounds."""
        tbl = get_hopf_nnue_tables()
        mu = tbl.mirror_global
        kap = tbl.swap_global

        # Overflow-free bounds
        assert int(np.max(np.abs(self.acc_bias.astype(np.int32)))) <= ACC_BIAS_MAX_INT16
        assert int(np.max(np.abs(self.E.astype(np.int32)))) <= E_MAX_INT16
        assert int(np.max(np.abs(self.L.astype(np.int32)))) <= LIN_MAX_INT16

        # D4 mirror invariance on E and L
        assert np.array_equal(self.E, self.E[mu]), "E violated D4 mirror invariance"
        assert np.array_equal(self.L, self.L[:, mu]), "L violated D4 mirror invariance"

        # Z2 color-conjugation equivariance on E = [E_B, E_W]
        E_B = self.E[:, :ACC_HALF_DIM]
        E_W = self.E[:, ACC_HALF_DIM:]
        assert np.array_equal(E_B[kap], E_W), "E_B[kappa] != E_W"
        assert np.array_equal(E_W[kap], E_B), "E_W[kappa] != E_B"

        # Z2 color-conjugation antisymmetry on L
        assert np.array_equal(self.L[:, kap], -self.L), "L[kappa] != -L"

    def init_accumulator(self, B: int, W: int) -> HopfNNUEAccumulator:
        """Initialize `(global_idx[42], acc[64])` from scratch for absolute `(B, W)`."""
        B &= _MASK64
        W &= _MASK64
        g_idx = extract_pattern_indices_single(B, W)
        acc = np.empty(ACC_DIM, dtype=np.int16)
        acc[:ACC_HALF_DIM] = self.acc_bias
        acc[ACC_HALF_DIM:] = self.acc_bias
        # Exact int16 addition (guaranteed zero wraparound because |bias| + 42*|E| <= 31,592 < 32,767)
        for i in range(NUM_INSTANCES):
            acc = (acc + self.E[g_idx[i]]).astype(np.int16)
        return HopfNNUEAccumulator(
            global_idx=g_idx,
            acc=acc,
            B=B,
            W=W,
            discs=(B | W).bit_count(),
        )

    def update_accumulator_square(
        self,
        state: HopfNNUEAccumulator,
        sq: int,
        old_digit: int,
        new_digit: int,
    ) -> None:
        """Incrementally update `state.global_idx` and `state.acc` for a single square change."""
        delta = int(new_digit) - int(old_digit)
        if delta == 0:
            return
        tbl = get_hopf_nnue_tables()
        cnt = int(tbl.sq_incidence_count[sq])
        insts = tbl.sq_incidence_inst[sq]
        strides = tbl.sq_incidence_stride[sq]
        acc = state.acc
        g_idx = state.global_idx
        E = self.E
        for j in range(cnt):
            ii = int(insts[j])
            old_g = int(g_idx[ii])
            new_g = old_g + delta * int(strides[j])
            # Exact int16 arithmetic (guaranteed zero overflow in any evaluation order!)
            acc = (acc - E[old_g] + E[new_g]).astype(np.int16)
            g_idx[ii] = new_g
        state.acc = acc

    def update_accumulator_move(
        self,
        state: HopfNNUEAccumulator,
        sq: int,
        flips: int,
        stm: int,
    ) -> None:
        """Incrementally apply move `sq` (`-1` = pass) by side `stm in {0=Black, 1=White}`."""
        if sq < 0:
            return
        flips &= _MASK64
        move_bit = 1 << sq
        if stm == 0:
            # Black plays: sq goes 0 -> 1, flips go 2 -> 1
            self.update_accumulator_square(state, sq, 0, 1)
            f = flips
            while f:
                lsb = f & -f
                fsq = lsb.bit_length() - 1
                self.update_accumulator_square(state, fsq, 2, 1)
                f ^= lsb
            state.B = (state.B | move_bit | flips) & _MASK64
            state.W = (state.W ^ flips) & _MASK64
        else:
            # White plays: sq goes 0 -> 2, flips go 1 -> 2
            self.update_accumulator_square(state, sq, 0, 2)
            f = flips
            while f:
                lsb = f & -f
                fsq = lsb.bit_length() - 1
                self.update_accumulator_square(state, fsq, 1, 2)
                f ^= lsb
            state.W = (state.W | move_bit | flips) & _MASK64
            state.B = (state.B ^ flips) & _MASK64
        state.discs += 1

    def undo_accumulator_move(
        self,
        state: HopfNNUEAccumulator,
        sq: int,
        flips: int,
        stm: int,
    ) -> None:
        """Exact reversible undo of `update_accumulator_move(state, sq, flips, stm)`."""
        if sq < 0:
            return
        flips &= _MASK64
        move_bit = 1 << sq
        if stm == 0:
            self.update_accumulator_square(state, sq, 1, 0)
            f = flips
            while f:
                lsb = f & -f
                fsq = lsb.bit_length() - 1
                self.update_accumulator_square(state, fsq, 1, 2)
                f ^= lsb
            state.B = (state.B ^ (move_bit | flips)) & _MASK64
            state.W = (state.W | flips) & _MASK64
        else:
            self.update_accumulator_square(state, sq, 2, 0)
            f = flips
            while f:
                lsb = f & -f
                fsq = lsb.bit_length() - 1
                self.update_accumulator_square(state, fsq, 2, 1)
                f ^= lsb
            state.W = (state.W ^ (move_bit | flips)) & _MASK64
            state.B = (state.B | flips) & _MASK64
        state.discs -= 1

    def eval_from_accumulator(
        self,
        state: HopfNNUEAccumulator,
        stm: int,
        *,
        use_cpp_core: bool = True,
    ) -> int:
        """Bit-exact `HOPFNNU1` evaluation from an incremental `HopfNNUEAccumulator`.

        Returns exact `score_q8` in `[-16384, +16384]` (`1/256` disc units).
        """
        stage = stage_from_disc_count(state.discs)

        # 1. Perspective selection
        if stm == 0:
            P, O = state.B, state.W
            acc_me = state.acc[:ACC_HALF_DIM]
            acc_opp = state.acc[ACC_HALF_DIM:]
        else:
            P, O = state.W, state.B
            acc_me = state.acc[ACC_HALF_DIM:]
            acc_opp = state.acc[:ACC_HALF_DIM]

        # 2. Clamped spinor components u, v in [-256, 255] and Hopf quadrature q = (u * v) >> 8
        u = np.clip(acc_me.astype(np.int32), -256, 255)
        v = np.clip(acc_opp.astype(np.int32), -256, 255)
        r_u = np.maximum(u, 0).astype(np.int16)
        r_v = np.maximum(v, 0).astype(np.int16)
        q = ((u * v) >> 8).astype(np.int16)

        # 3. 8 exact side-to-move global boundary-value features
        g = extract_global_features_int16(P, O, use_cpp_core=use_cpp_core)

        # Assemble 104-element int16 feature vector x
        x = np.empty(MLP_IN_DIM, dtype=np.int16)
        x[0:32] = r_u
        x[32:64] = r_v
        x[64:96] = q
        x[96:104] = g

        # 4. Stage MLP Layer 1: 104 -> 32 (exact int32 dot + b1, arithmetic shift >> 7, clamp [0, 255])
        x32 = x.astype(np.int32)
        w1_s = self.W1[stage].astype(np.int32)  # [32, 104]
        pre1 = self.b1[stage].astype(np.int32) + (w1_s @ x32)  # exact int32
        h1 = np.clip(pre1 >> 7, 0, 255).astype(np.int32)

        # 5. Stage MLP Layer 2: 32 -> 1 (exact int32 dot + b2, arithmetic shift >> 7 -> 1/256 disc units)
        w2_s = self.W2[stage].astype(np.int32)  # [32]
        mlp_raw = int(self.b2[stage]) + int(np.dot(w2_s, h1))
        v_mlp_q8 = mlp_raw >> 7

        # 6. Direct stage-specific antisymmetric linear residual (exact int32 sum)
        l_row = self.L[stage]
        v_lin = int(l_row[state.global_idx].astype(np.int32).sum())
        if stm == 1:
            v_lin = -v_lin

        # 7. Final clamped score in 1/256 disc units
        score_q8 = v_lin + v_mlp_q8
        if score_q8 > SCORE_CLAMP_Q8:
            return SCORE_CLAMP_Q8
        if score_q8 < -SCORE_CLAMP_Q8:
            return -SCORE_CLAMP_Q8
        return int(score_q8)

    def eval_int16_reference(
        self,
        P: int,
        O: int,
        *,
        stm: int = 0,
        absolute: bool = False,
        use_cpp_core: bool = True,
    ) -> int:
        """From-scratch bit-exact integer reference evaluation.

        Args:
            P, O: If `absolute=False` (default), player-relative `(me, opp)` evaluated as
                  `(B=P, W=O, stm=0)`. If `absolute=True`, absolute `(B, W)` with side `stm`.
        Returns:
            Exact integer score `score_q8` in `[-16384, +16384]` (`score_discs = score_q8 / 256.0`).
        """
        if absolute:
            B, W, eff_stm = P & _MASK64, O & _MASK64, int(stm) & 1
        else:
            B, W, eff_stm = P & _MASK64, O & _MASK64, 0
        state = self.init_accumulator(B, W)
        return self.eval_from_accumulator(state, eff_stm, use_cpp_core=use_cpp_core)

    def to_bytes(self) -> bytes:
        """Serialize to bit-exact little-endian `HOPFNNU1` bytes with CRC32 checksum."""
        payload_parts = [
            self.acc_bias.astype("<i2", copy=False).tobytes(),
            self.E.astype("<i2", copy=False).tobytes(),
            self.L.astype("<i2", copy=False).tobytes(),
            self.W1.astype("<i2", copy=False).tobytes(),
            self.b1.astype("<i4", copy=False).tobytes(),
            self.W2.astype("<i2", copy=False).tobytes(),
            self.b2.astype("<i4", copy=False).tobytes(),
            b"\x00\x00\x00\x00",  # 4-byte zero padding to align MPC table to 16 bytes
        ]
        for entry in self.mpc_table:
            payload_parts.append(
                MPC_ENTRY_STRUCT.pack(
                    int(entry.d_shallow),
                    int(entry.d_deep),
                    int(entry.stage),
                    0,
                    float(entry.a),
                    float(entry.b),
                    float(entry.sigma),
                )
            )
        payload = b"".join(payload_parts)
        crc32 = zlib.crc32(payload) & 0xFFFFFFFF

        flags = self.flags
        if len(self.mpc_table) > 0:
            flags |= FLAG_HAS_MPC_TABLE
        else:
            flags &= ~FLAG_HAS_MPC_TABLE

        header = HEADER_STRUCT.pack(
            HOPF_NNUE_MAGIC,
            HOPF_NNUE_VERSION,
            NUM_STAGES,
            NUM_FAMILIES,
            NUM_INSTANCES,
            ACC_HALF_DIM,
            HIDDEN_DIM,
            GLOBAL_DIM,
            SCORE_SCALE,
            ACC_SCALE,
            W1_SCALE,
            W2_SCALE,
            TOTAL_STATES,
            flags,
            len(self.mpc_table),
            crc32,
            b"\x00" * 16,
        )
        return header + payload

    def export_hnnue(self, path: Union[str, Path]) -> int:
        """Write bit-exact `HOPFNNU1` binary file and return total bytes written."""
        data = self.to_bytes()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(data)
        return len(data)

    save = export_hnnue

    @classmethod
    def from_bytes(cls, data: bytes) -> "HopfNNUEQuantized":
        """Deserialize and verify a `HOPFNNU1` binary buffer (magic, dims, size, CRC32)."""
        if len(data) < HEADER_SIZE:
            raise ValueError(f"HOPFNNU1 buffer too small: {len(data)} < {HEADER_SIZE}")

        (
            magic,
            version,
            num_stages,
            num_families,
            num_instances,
            acc_half_dim,
            hidden_dim,
            global_dim,
            score_scale,
            acc_scale,
            w1_scale,
            w2_scale,
            total_states,
            flags,
            mpc_count,
            expected_crc32,
            _reserved,
        ) = HEADER_STRUCT.unpack_from(data, 0)

        if magic != HOPF_NNUE_MAGIC:
            raise ValueError(f"Invalid HOPFNNU1 magic: {magic!r}")
        if version != HOPF_NNUE_VERSION:
            raise ValueError(f"Unsupported HOPFNNU1 version: {version}")
        if (
            num_stages != NUM_STAGES
            or num_families != NUM_FAMILIES
            or num_instances != NUM_INSTANCES
            or acc_half_dim != ACC_HALF_DIM
            or hidden_dim != HIDDEN_DIM
            or global_dim != GLOBAL_DIM
            or score_scale != SCORE_SCALE
            or acc_scale != ACC_SCALE
            or w1_scale != W1_SCALE
            or w2_scale != W2_SCALE
            or total_states != TOTAL_STATES
        ):
            raise ValueError("HOPFNNU1 header dimension/scale mismatch with v1 specification")

        payload = memoryview(data)[HEADER_SIZE:]
        actual_crc32 = zlib.crc32(payload) & 0xFFFFFFFF
        if actual_crc32 != expected_crc32:
            raise ValueError(
                f"HOPFNNU1 CRC32 mismatch: expected {expected_crc32:#010x}, got {actual_crc32:#010x}"
            )

        expected_size = (
            HEADER_SIZE
            + ACC_HALF_DIM * 2
            + TOTAL_STATES * ACC_DIM * 2
            + NUM_STAGES * TOTAL_STATES * 2
            + NUM_STAGES * HIDDEN_DIM * MLP_IN_DIM * 2
            + NUM_STAGES * HIDDEN_DIM * 4
            + NUM_STAGES * HIDDEN_DIM * 2
            + NUM_STAGES * 4
            + 4
            + mpc_count * MPC_ENTRY_SIZE
        )
        if len(data) != expected_size:
            raise ValueError(
                f"HOPFNNU1 size mismatch: expected {expected_size} bytes, got {len(data)}"
            )

        off = HEADER_SIZE

        def _take(shape: tuple[int, ...], dtype: str) -> np.ndarray:
            nonlocal off
            dt = np.dtype(dtype)
            n_elems = 1
            for s in shape:
                n_elems *= s
            n_bytes = n_elems * dt.itemsize
            arr = np.frombuffer(data, dtype=dt, count=n_elems, offset=off).reshape(shape).copy()
            off += n_bytes
            return arr

        acc_bias = _take((ACC_HALF_DIM,), "<i2").astype(np.int16)
        E = _take((TOTAL_STATES, ACC_DIM), "<i2").astype(np.int16)
        L = _take((NUM_STAGES, TOTAL_STATES), "<i2").astype(np.int16)
        W1 = _take((NUM_STAGES, HIDDEN_DIM, MLP_IN_DIM), "<i2").astype(np.int16)
        b1 = _take((NUM_STAGES, HIDDEN_DIM), "<i4").astype(np.int32)
        W2 = _take((NUM_STAGES, HIDDEN_DIM), "<i2").astype(np.int16)
        b2 = _take((NUM_STAGES,), "<i4").astype(np.int32)
        off += 4  # skip 4-byte MPC alignment padding

        mpc_entries: list[MpcEntry] = []
        for _ in range(mpc_count):
            d_s, d_d, stg, _res, a, b, sig = MPC_ENTRY_STRUCT.unpack_from(data, off)
            off += MPC_ENTRY_SIZE
            mpc_entries.append(
                MpcEntry(d_shallow=d_s, d_deep=d_d, stage=stg, a=a, b=b, sigma=sig)
            )
        assert off == len(data)

        return cls(
            acc_bias=acc_bias,
            E=E,
            L=L,
            W1=W1,
            b1=b1,
            W2=W2,
            b2=b2,
            mpc_table=mpc_entries,
            flags=flags,
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "HopfNNUEQuantized":
        """Load and validate a `HOPFNNU1` (`.hnnue`) binary file."""
        return cls.from_bytes(Path(path).read_bytes())


# ---------------------------------------------------------------------------
# Module-Level Codec Convenience API
# ---------------------------------------------------------------------------

def export_hnnue(
    model: Union[HopfNNUE, HopfNNUEQuantized],
    path: Union[str, Path],
    mpc_table: Optional[Sequence[MpcEntry]] = None,
) -> int:
    """Export either a `HopfNNUE` or `HopfNNUEQuantized` instance to `.hnnue`."""
    if isinstance(model, HopfNNUE):
        return model.export_hnnue(path, mpc_table=mpc_table)
    if mpc_table is not None:
        model = HopfNNUEQuantized(
            acc_bias=model.acc_bias,
            E=model.E,
            L=model.L,
            W1=model.W1,
            b1=model.b1,
            W2=model.W2,
            b2=model.b2,
            mpc_table=mpc_table,
            flags=model.flags,
        )
    return model.export_hnnue(path)


def load_hnnue(path: Union[str, Path]) -> HopfNNUEQuantized:
    """Load a `HOPFNNU1` (`.hnnue`) binary file."""
    return HopfNNUEQuantized.load(path)


__all__ = [
    "HOPF_NNUE_MAGIC",
    "HOPF_NNUE_VERSION",
    "HEADER_SIZE",
    "MPC_ENTRY_SIZE",
    "NUM_STAGES",
    "NUM_FAMILIES",
    "NUM_INSTANCES",
    "ACC_HALF_DIM",
    "ACC_DIM",
    "GLOBAL_DIM",
    "MLP_IN_DIM",
    "HIDDEN_DIM",
    "TOTAL_STATES",
    "NUM_E_ORBITS",
    "NUM_L_ORBITS",
    "ACC_SCALE",
    "W1_SCALE",
    "B1_SCALE",
    "H1_SCALE",
    "W2_SCALE",
    "B2_SCALE",
    "SCORE_SCALE",
    "LIN_SCALE",
    "ACC_BIAS_MAX_INT16",
    "E_MAX_INT16",
    "LIN_MAX_INT16",
    "SCORE_CLAMP_Q8",
    "FLAG_D4_TIED",
    "FLAG_Z2_TIED",
    "FLAG_HAS_MPC_TABLE",
    "DEFAULT_MPC_PAIRS",
    "PatternFamilySpec",
    "HopfNNUETables",
    "get_hopf_nnue_tables",
    "stage_from_disc_count",
    "stage_from_bitboards",
    "compute_potential_mobility_py",
    "compute_chi_bc_swar_py",
    "extract_global_features_int16",
    "extract_pattern_indices_single",
    "extract_pattern_indices_batch",
    "extract_hopf_nnue_batch",
    "MpcEntry",
    "default_mpc_table",
    "HopfNNUEConfig",
    "HopfNNUE",
    "HopfNNUEAccumulator",
    "HopfNNUEQuantized",
    "export_hnnue",
    "load_hnnue",
]
