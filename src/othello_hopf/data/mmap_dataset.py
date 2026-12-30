"""Zero-Copy Memory-Mapped Othello Dataset (`25M+` Positions for Multi-GPU DDP).

Stores compact binary structured arrays on NVMe/RAM-backed `.bin` files via `np.memmap`
plus companion `meta.json` manifests:

    RECORD_DTYPE (packed, little-endian, zero padding):
      - P:           uint64   (8 B)  side-to-move bitboard
      - O:           uint64   (8 B)  opponent bitboard
      - disc_target: float32  (4 B)  exact disc differential in [-64, +64]
      - best_move:   int16    (2 B)  [0..63], 64=pass, -100=IGNORE_INDEX
      - hardness:    float32  (4 B)  tactical hardness |deep - d1|
      - game_id:     int32    (4 B)  game identifier for zero-leakage splits
      Total = 30 bytes/record (~750 MB for 25,000,000 positions; shared zero-copy across
      all DDP ranks and DataLoader workers via OS page cache!).

Key features:
  1. `MmapOthelloShard` & `MmapShardWriter`: streaming O(chunk) RAM writer + fork/spawn-safe
     lazy `np.memmap` reader (re-opens automatically if PID changes across DataLoader workers).
  2. `MmapOthelloDataset(torch.utils.data.Dataset)`: unified multi-shard dataset implementing
     BOTH `__getitem__(idx)` and PyTorch 2.x vectorized `__getitems__(indices)` so batched
     reads slice `np.memmap` directly with zero Python per-record overhead.
  3. `MmapOthelloCollator`: vectorized C++20 `extract_features_batch` + exact 8-way D4
     augmentation achieving bit-for-bit parity with `OthelloBatchCollator`.
  4. `pack_egaroucid_to_mmap(...)`: streams up to 25M+ Egaroucid L17 (`Egaroucid_Train_Data.zip`)
     and 3M+ Egaroucid L11 (`Egaroucid_Train_Data_v0002_0.zip`) positions directly into
     zero-leakage train/val `.bin` mmap shards using deterministic 64-bit SplitMix64 `game_id`
     hashing (constant ~50 MB RAM!).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import time
import zipfile
from bisect import bisect_right
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..game import bitboard as bb
from ..game.features import GLOBAL_FEATURES, SPATIAL_CHANNELS, extract_features_batch
from .dataset import (
    IGNORE_INDEX,
    OthelloPositionDataset,
    PASS_MOVE_INDEX,
    PositionRecord,
)
from .egaroucid_fast import (
    _parse_l17_lines_vectorized,
    _replay_transcript_chunk,
)

# Exact packed structured record layout (little-endian, unaligned -> 30 bytes/position)
RECORD_DTYPE = np.dtype(
    [
        ("P", "<u8"),
        ("O", "<u8"),
        ("disc_target", "<f4"),
        ("best_move", "<i2"),
        ("hardness", "<f4"),
        ("game_id", "<i4"),
    ],
    align=False,
)
RECORD_BYTES: int = int(RECORD_DTYPE.itemsize)  # 30 bytes

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_U64_C1 = np.uint64(0x9E3779B97F4A7C15)
_U64_C2 = np.uint64(0xBF58476D1CE4E5B9)
_U64_C3 = np.uint64(0x94D049BB133111EB)


# ---------------------------------------------------------------------------
# Deterministic Zero-Leakage Game-ID Hashing
# ---------------------------------------------------------------------------


def _splitmix64_u64(x: np.ndarray) -> np.ndarray:
    """Vectorized 64-bit SplitMix64 bijection (overflow wraparound is intentional)."""
    with np.errstate(over="ignore"):
        z = np.asarray(x, dtype=np.uint64) + _U64_C1
        z = (z ^ (z >> np.uint64(30))) * _U64_C2
        z = (z ^ (z >> np.uint64(27))) * _U64_C3
        z = z ^ (z >> np.uint64(31))
    return z


def is_val_game_id(
    game_id: np.ndarray | int,
    val_frac: float,
    seed: int = 42,
) -> np.ndarray | bool:
    """Deterministically route `game_id` to validation with probability `val_frac`.

    Guarantees ZERO within-game leakage across streaming chunks, shards, and workers:
    every position sharing a `game_id` always maps to the exact same split.
    """
    vf = float(val_frac)
    if vf <= 0.0:
        if np.ndim(game_id) == 0:
            return False
        return np.zeros(np.asarray(game_id).shape, dtype=bool)
    if vf >= 1.0:
        if np.ndim(game_id) == 0:
            return True
        return np.ones(np.asarray(game_id).shape, dtype=bool)

    scalar = np.ndim(game_id) == 0
    g_arr = np.asarray(game_id, dtype=np.int64).reshape(-1)
    with np.errstate(over="ignore"):
        key = g_arr.astype(np.uint64) ^ (np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF) * _U64_C1)
    hashed = _splitmix64_u64(key)
    # Use top 53 bits for exact uniform float64 in [0, 1)
    u = (hashed >> np.uint64(11)).astype(np.float64) * (1.0 / float(1 << 53))
    mask = u < vf
    return bool(mask[0]) if scalar else mask.reshape(np.asarray(game_id).shape)


def _flip_h_u64(x: np.ndarray) -> np.ndarray:
    """Vectorized horizontal reflection (c <-> 7-c) on uint64 8x8 bitboards."""
    m1 = np.uint64(0x5555555555555555)
    m2 = np.uint64(0x3333333333333333)
    m4 = np.uint64(0x0F0F0F0F0F0F0F0F)
    y = ((x >> np.uint64(1)) & m1) | ((x & m1) << np.uint64(1))
    y = ((y >> np.uint64(2)) & m2) | ((y & m2) << np.uint64(2))
    y = ((y >> np.uint64(4)) & m4) | ((y & m4) << np.uint64(4))
    return y


def _flip_v_u64(x: np.ndarray) -> np.ndarray:
    """Vectorized vertical reflection (r <-> 7-r) via uint64 byte reversal."""
    return x.byteswap()


def _transpose_u64(x: np.ndarray) -> np.ndarray:
    """Vectorized main-diagonal transpose ((r, c) <-> (c, r)) via 3-step delta-swap."""
    t = (x ^ (x >> np.uint64(7))) & np.uint64(0x00AA00AA00AA00AA)
    y = x ^ t ^ (t << np.uint64(7))
    t = (y ^ (y >> np.uint64(14))) & np.uint64(0x0000CCCC0000CCCC)
    y = y ^ t ^ (t << np.uint64(14))
    t = (y ^ (y >> np.uint64(28))) & np.uint64(0x00000000F0F0F0F0)
    y = y ^ t ^ (t << np.uint64(28))
    return y


def canonical_d4_batch(P: np.ndarray, O: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact 8-way D4 canonicalization matching `bitboard.canonical_d4_key` bit-for-bit."""
    p0 = np.asarray(P, dtype=np.uint64)
    o0 = np.asarray(O, dtype=np.uint64)
    if p0.size == 0:
        return p0.copy(), o0.copy()

    p_h = _flip_h_u64(p0)
    o_h = _flip_h_u64(o0)
    p_v = _flip_v_u64(p0)
    o_v = _flip_v_u64(o0)
    p_hv = _flip_v_u64(p_h)
    o_hv = _flip_v_u64(o_h)

    pt0 = _transpose_u64(p0)
    ot0 = _transpose_u64(o0)
    pt_h = _flip_h_u64(pt0)
    ot_h = _flip_h_u64(ot0)
    pt_v = _flip_v_u64(pt0)
    ot_v = _flip_v_u64(ot0)
    pt_hv = _flip_v_u64(pt_h)
    ot_hv = _flip_v_u64(ot_h)

    best_p = p0.copy()
    best_o = o0.copy()
    for cand_p, cand_o in (
        (p_h, o_h),
        (p_v, o_v),
        (p_hv, o_hv),
        (pt0, ot0),
        (pt_h, ot_h),
        (pt_v, ot_v),
        (pt_hv, ot_hv),
    ):
        less = (cand_p < best_p) | ((cand_p == best_p) & (cand_o < best_o))
        best_p = np.where(less, cand_p, best_p)
        best_o = np.where(less, cand_o, best_o)
    return best_p, best_o


def canonical_d4_hash64(P: np.ndarray, O: np.ndarray) -> np.ndarray:
    """Strictly D4-invariant 64-bit SplitMix64 hash of canonical `(canon_P, canon_O)`."""
    cp, co = canonical_d4_batch(P, O)
    with np.errstate(over="ignore"):
        return _splitmix64_u64((cp * _U64_C1) ^ (co * _U64_C2))


def hash_board_game_id(P: np.ndarray, O: np.ndarray) -> np.ndarray:
    """Strictly D4-invariant positive int32 ID derived from exact 8-way canonical `(P, O)`.

    Guarantees all 8 rotations/reflections of any board map to the EXACT same `game_id`,
    eliminating D4-orbit leakage across train/val splits under 8-way D4 augmentation.
    """
    mixed = canonical_d4_hash64(P, O)
    return (mixed & np.uint64(0x3FFFFFFF)).astype(np.int32)  # [0, 1.07B) disjoint from L11 offset


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Streaming Writer & Zero-Copy Shard Reader
# ---------------------------------------------------------------------------


class MmapShardWriter:
    """Constant-RAM streaming binary writer for `MmapOthelloShard`."""

    def __init__(
        self,
        bin_path: str | Path,
        meta_path: Optional[str | Path] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.bin_path = Path(bin_path)
        self.bin_path.parent.mkdir(parents=True, exist_ok=True)
        self.meta_path = Path(meta_path) if meta_path is not None else self.bin_path.with_suffix(".meta.json")
        self.metadata: dict[str, Any] = dict(metadata) if metadata else {}
        self._tmp_bin = self.bin_path.with_suffix(self.bin_path.suffix + ".part")
        self._fh = open(self._tmp_bin, "wb", buffering=8 * 1024 * 1024)
        self.count: int = 0
        self.policy_count: int = 0
        self._closed: bool = False

    def append_arrays(
        self,
        P: np.ndarray,
        O: np.ndarray,
        disc_target: np.ndarray,
        best_move: Optional[np.ndarray] = None,
        hardness: Optional[np.ndarray] = None,
        game_id: Optional[np.ndarray] = None,
    ) -> int:
        if self._closed:
            raise RuntimeError("Cannot write to closed MmapShardWriter.")
        p_arr = np.asarray(P, dtype=np.uint64).reshape(-1)
        n = int(p_arr.size)
        if n == 0:
            return 0
        o_arr = np.asarray(O, dtype=np.uint64).reshape(-1)
        d_arr = np.asarray(disc_target, dtype=np.float32).reshape(-1)
        if o_arr.size != n or d_arr.size != n:
            raise ValueError(f"Mismatched array sizes: P={n}, O={o_arr.size}, disc={d_arr.size}")

        buf = np.empty(n, dtype=RECORD_DTYPE)
        buf["P"] = p_arr
        buf["O"] = o_arr
        buf["disc_target"] = d_arr
        if best_move is None:
            buf["best_move"] = IGNORE_INDEX
        else:
            m_arr = np.asarray(best_move, dtype=np.int16).reshape(-1)
            buf["best_move"] = m_arr
            self.policy_count += int(((m_arr >= 0) & (m_arr <= PASS_MOVE_INDEX)).sum())
        if hardness is None:
            buf["hardness"] = 0.0
        else:
            buf["hardness"] = np.asarray(hardness, dtype=np.float32).reshape(-1)
        if game_id is None:
            buf["game_id"] = np.arange(self.count, self.count + n, dtype=np.int32)
        else:
            buf["game_id"] = np.asarray(game_id, dtype=np.int32).reshape(-1)

        self._fh.write(buf.tobytes())
        self.count += n
        return n

    def close(self) -> dict[str, Any]:
        if self._closed:
            return self._build_meta()
        self._fh.flush()
        self._fh.close()
        os.replace(self._tmp_bin, self.bin_path)
        self._closed = True
        meta = self._build_meta()
        _atomic_write_json(self.meta_path, meta)
        return meta

    def _build_meta(self) -> dict[str, Any]:
        return {
            "format": "othello_mmap_v1",
            "bin_file": self.bin_path.name,
            "record_bytes": RECORD_BYTES,
            "num_positions": int(self.count),
            "policy_positions": int(self.policy_count),
            "policy_coverage": float(self.policy_count / max(1, self.count)),
            "bytes_on_disk": int(self.count * RECORD_BYTES),
            "fields": [
                {"name": name, "dtype": str(RECORD_DTYPE.fields[name][0])}
                for name in RECORD_DTYPE.names
            ],
            "metadata": self.metadata,
        }

    def __enter__(self) -> MmapShardWriter:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            try:
                self._fh.close()
            finally:
                if self._tmp_bin.exists():
                    self._tmp_bin.unlink()
            self._closed = True
        else:
            self.close()


class MmapOthelloShard:
    """Read-only zero-copy `np.memmap` shard with fork/spawn-safe lazy handle opening."""

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        if p.is_dir():
            meta_file = p / "meta.json"
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                bin_name = meta.get("bin_file", "data.bin")
                self.bin_path = p / bin_name
                self.meta_path = meta_file
                self.meta = meta
            else:
                self.bin_path = p / "data.bin"
                self.meta_path = p / "meta.json"
                self.meta = {}
        elif p.suffix == ".json":
            self.meta_path = p
            self.meta = json.loads(p.read_text(encoding="utf-8"))
            self.bin_path = p.parent / self.meta.get("bin_file", "data.bin")
        else:
            self.bin_path = p
            cand_meta = p.with_suffix(".meta.json")
            alt_meta = p.parent / "meta.json"
            if cand_meta.exists():
                self.meta_path = cand_meta
                self.meta = json.loads(cand_meta.read_text(encoding="utf-8"))
            elif alt_meta.exists():
                self.meta_path = alt_meta
                self.meta = json.loads(alt_meta.read_text(encoding="utf-8"))
            else:
                self.meta_path = cand_meta
                self.meta = {}

        if not self.bin_path.exists():
            raise FileNotFoundError(f"Mmap shard binary not found: {self.bin_path}")

        file_bytes = int(self.bin_path.stat().st_size)
        if file_bytes % RECORD_BYTES != 0:
            raise ValueError(
                f"Corrupt mmap shard {self.bin_path}: size={file_bytes} not a multiple of {RECORD_BYTES}"
            )
        self._num_records = file_bytes // RECORD_BYTES
        if "num_positions" in self.meta and int(self.meta["num_positions"]) != self._num_records:
            raise ValueError(
                f"Shard length mismatch for {self.bin_path}: meta says "
                f"{self.meta['num_positions']} vs file {self._num_records}"
            )

        self._mmap: Optional[np.memmap] = None
        self._pid: int = -1

    def _ensure_open(self) -> np.memmap:
        pid = os.getpid()
        if self._mmap is None or self._pid != pid:
            if self._num_records == 0:
                self._mmap = np.empty((0,), dtype=RECORD_DTYPE)  # type: ignore[assignment]
            else:
                self._mmap = np.memmap(
                    self.bin_path,
                    dtype=RECORD_DTYPE,
                    mode="r",
                    shape=(self._num_records,),
                )
            self._pid = pid
        return self._mmap

    def close(self) -> None:
        if self._mmap is not None:
            mm = getattr(self._mmap, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
            self._mmap = None
            self._pid = -1

    def __getstate__(self) -> dict[str, Any]:
        # Strip open memmap handle before pickling across DataLoader workers
        state = self.__dict__.copy()
        state["_mmap"] = None
        state["_pid"] = -1
        return state

    def __len__(self) -> int:
        return self._num_records

    @property
    def bytes_on_disk(self) -> int:
        return self._num_records * RECORD_BYTES

    def __getitem__(self, idx: int) -> PositionRecord:
        if idx < 0:
            idx += self._num_records
        if idx < 0 or idx >= self._num_records:
            raise IndexError(idx)
        rec = self._ensure_open()[idx]
        return PositionRecord(
            P=int(rec["P"]),
            O=int(rec["O"]),
            disc_target=float(rec["disc_target"]),
            best_move=int(rec["best_move"]),
            hardness=float(rec["hardness"]),
            game_id=int(rec["game_id"]),
        )

    def read_indices(self, indices: np.ndarray) -> dict[str, np.ndarray]:
        """Vectorized zero-copy structured read for an arbitrary index array."""
        mm = self._ensure_open()
        idx = np.asarray(indices, dtype=np.int64)
        rows = mm[idx]
        return {
            "P": np.ascontiguousarray(rows["P"], dtype=np.uint64),
            "O": np.ascontiguousarray(rows["O"], dtype=np.uint64),
            "disc_target": np.ascontiguousarray(rows["disc_target"], dtype=np.float32),
            "best_move": np.ascontiguousarray(rows["best_move"], dtype=np.int16),
            "hardness": np.ascontiguousarray(rows["hardness"], dtype=np.float32),
            "game_id": np.ascontiguousarray(rows["game_id"], dtype=np.int32),
        }

    def all_game_ids(self) -> np.ndarray:
        """Return view/copy of all int32 game_ids in the shard."""
        if self._num_records == 0:
            return np.zeros(0, dtype=np.int32)
        return np.asarray(self._ensure_open()["game_id"], dtype=np.int32)

    def to_memory_dataset(self) -> OthelloPositionDataset:
        """Load the entire shard into an in-memory `OthelloPositionDataset` (for small shards/tests)."""
        if self._num_records == 0:
            return OthelloPositionDataset(
                P=np.zeros(0, dtype=np.uint64),
                O=np.zeros(0, dtype=np.uint64),
                disc_target=np.zeros(0, dtype=np.float32),
                metadata=self.meta.get("metadata", {}),
            )
        mm = self._ensure_open()
        return OthelloPositionDataset(
            P=np.array(mm["P"], dtype=np.uint64, copy=True),
            O=np.array(mm["O"], dtype=np.uint64, copy=True),
            disc_target=np.array(mm["disc_target"], dtype=np.float32, copy=True),
            best_move=np.array(mm["best_move"], dtype=np.int16, copy=True),
            hardness=np.array(mm["hardness"], dtype=np.float32, copy=True),
            game_id=np.array(mm["game_id"], dtype=np.int32, copy=True),
            metadata=self.meta.get("metadata", {}),
        )

    def summary(self, max_sample: int = 200_000) -> dict[str, Any]:
        n = self._num_records
        if n == 0:
            return {"num_positions": 0, "bytes_on_disk": 0, "policy_coverage": 0.0}
        mm = self._ensure_open()
        step = max(1, n // max_sample)
        sub = mm[::step]
        has_pol = (sub["best_move"] >= 0) & (sub["best_move"] <= PASS_MOVE_INDEX)
        occ = np.asarray(sub["P"], dtype=np.uint64) | np.asarray(sub["O"], dtype=np.uint64)
        empties = 64 - _POPCOUNT_LUT[occ.view(np.uint8).reshape(-1, 8)].sum(axis=1)
        return {
            "bin_path": str(self.bin_path),
            "num_positions": n,
            "bytes_on_disk": self.bytes_on_disk,
            "mb_on_disk": round(self.bytes_on_disk / 1e6, 2),
            "policy_coverage": float(has_pol.mean()),
            "mean_abs_disc": float(np.abs(sub["disc_target"]).mean()),
            "mean_hardness": float(sub["hardness"].mean()),
            "mean_empties": float(empties.mean()),
        }


# ---------------------------------------------------------------------------
# Multi-Shard PyTorch Dataset (`__getitem__` + Fast Vectorized `__getitems__`)
# ---------------------------------------------------------------------------


def _resolve_shard_paths(paths: str | Path | Sequence[str | Path]) -> list[Path]:
    raw_list: list[Path]
    if isinstance(paths, (str, Path)):
        raw_list = [Path(paths)]
    else:
        raw_list = [Path(p) for p in paths]

    resolved: list[Path] = []
    for p in raw_list:
        if p.is_dir():
            manifest = p / "manifest.json"
            meta = p / "meta.json"
            if manifest.exists():
                mdata = json.loads(manifest.read_text(encoding="utf-8"))
                for s in mdata.get("shards", []):
                    sp = p / s if not Path(s).is_absolute() else Path(s)
                    if sp.exists():
                        resolved.append(sp)
            elif meta.exists():
                mdata = json.loads(meta.read_text(encoding="utf-8"))
                if "shards" in mdata:
                    for s in mdata["shards"]:
                        sp = p / s if not Path(s).is_absolute() else Path(s)
                        if sp.exists():
                            resolved.append(sp)
                else:
                    resolved.append(p)
            else:
                bins = sorted(p.glob("*.bin"))
                if not bins:
                    raise FileNotFoundError(f"No .bin shards found in directory: {p}")
                resolved.extend(bins)
        elif p.suffix == ".json":
            mdata = json.loads(p.read_text(encoding="utf-8"))
            if "shards" in mdata:
                for s in mdata["shards"]:
                    sp = p.parent / s if not Path(s).is_absolute() else Path(s)
                    if sp.exists():
                        resolved.append(sp)
            else:
                resolved.append(p)
        else:
            resolved.append(p)
    return resolved


class MmapOthelloDataset(Dataset):
    """Zero-copy multi-shard PyTorch Dataset over `MmapOthelloShard` files.

    Implements PyTorch 2.x `__getitems__(indices)` so DataLoader fetches whole batches
    via vectorized NumPy memmap slicing rather than per-item Python loops.
    """

    def __init__(self, shards: str | Path | Sequence[str | Path | MmapOthelloShard]) -> None:
        self.shards: list[MmapOthelloShard] = []
        if isinstance(shards, (str, Path)):
            for sp in _resolve_shard_paths(shards):
                sh = MmapOthelloShard(sp)
                if len(sh) > 0:
                    self.shards.append(sh)
        elif isinstance(shards, MmapOthelloShard):
            if len(shards) > 0:
                self.shards.append(shards)
        else:
            for item in shards:
                if isinstance(item, MmapOthelloShard):
                    if len(item) > 0:
                        self.shards.append(item)
                else:
                    for sp in _resolve_shard_paths(item):
                        sh = MmapOthelloShard(sp)
                        if len(sh) > 0:
                            self.shards.append(sh)

        self._lengths = [len(s) for s in self.shards]
        self._cum = np.cumsum(self._lengths, dtype=np.int64).tolist()
        self._total = int(self._cum[-1]) if self._cum else 0

    def __len__(self) -> int:
        return self._total

    @property
    def shard_lengths(self) -> list[int]:
        return list(self._lengths)

    @property
    def total_bytes(self) -> int:
        return sum(s.bytes_on_disk for s in self.shards)

    def close(self) -> None:
        for s in self.shards:
            s.close()

    def __getitem__(self, idx: int) -> PositionRecord:
        if idx < 0:
            idx += self._total
        if idx < 0 or idx >= self._total:
            raise IndexError(idx)
        s_idx = bisect_right(self._cum, idx)
        prev = self._cum[s_idx - 1] if s_idx > 0 else 0
        return self.shards[s_idx][idx - prev]

    def __getitems__(self, indices: Sequence[int]) -> dict[str, np.ndarray]:
        """Fast vectorized batch reader invoked automatically by PyTorch 2.x DataLoader."""
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = int(idx_arr.size)
        if bsz == 0:
            return {
                "P": np.zeros(0, dtype=np.uint64),
                "O": np.zeros(0, dtype=np.uint64),
                "disc_target": np.zeros(0, dtype=np.float32),
                "best_move": np.zeros(0, dtype=np.int16),
                "hardness": np.zeros(0, dtype=np.float32),
                "game_id": np.zeros(0, dtype=np.int32),
            }

        if len(self.shards) == 1:
            return self.shards[0].read_indices(idx_arr)

        out_P = np.empty(bsz, dtype=np.uint64)
        out_O = np.empty(bsz, dtype=np.uint64)
        out_D = np.empty(bsz, dtype=np.float32)
        out_M = np.empty(bsz, dtype=np.int16)
        out_H = np.empty(bsz, dtype=np.float32)
        out_G = np.empty(bsz, dtype=np.int32)

        cum_arr = np.asarray(self._cum, dtype=np.int64)
        shard_ids = np.searchsorted(cum_arr, idx_arr, side="right")
        for s_idx in np.unique(shard_ids):
            si = int(s_idx)
            mask = shard_ids == si
            prev = int(cum_arr[si - 1]) if si > 0 else 0
            local_idx = idx_arr[mask] - prev
            chunk = self.shards[si].read_indices(local_idx)
            out_P[mask] = chunk["P"]
            out_O[mask] = chunk["O"]
            out_D[mask] = chunk["disc_target"]
            out_M[mask] = chunk["best_move"]
            out_H[mask] = chunk["hardness"]
            out_G[mask] = chunk["game_id"]

        return {
            "P": out_P,
            "O": out_O,
            "disc_target": out_D,
            "best_move": out_M,
            "hardness": out_H,
            "game_id": out_G,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "num_shards": len(self.shards),
            "num_positions": self._total,
            "mb_on_disk": round(self.total_bytes / 1e6, 2),
            "shards": [s.summary() for s in self.shards],
        }


# ---------------------------------------------------------------------------
# Vectorized Mmap Collator (100% Parity with OthelloBatchCollator)
# ---------------------------------------------------------------------------


class MmapOthelloCollator:
    """High-throughput collator for `MmapOthelloDataset` & `OthelloPositionDataset`.

    Accepts EITHER:
      - A vectorized NumPy dict from `MmapOthelloDataset.__getitems__`, OR
      - A standard Python list of `PositionRecord` / tuples / dicts.

    Produces exact contract dict matching `OthelloBatchCollator`:
        `"spatial"`, `"global"`, `"disc_target"`, `"policy_target"`, `"legal_mask"`, `"hardness"`.
    """

    def __init__(self, augment_d4: bool = False, seed: Optional[int] = None) -> None:
        self.augment_d4 = bool(augment_d4)
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._worker_seeded_pid: int = -1

    def _get_rng(self) -> np.random.Generator:
        # Ensure multi-worker DataLoader forks get distinct RNG streams when seed is set
        pid = os.getpid()
        if self._worker_seeded_pid != pid:
            worker_info = torch.utils.data.get_worker_info()
            if worker_info is not None and self.seed is not None:
                self._rng = np.random.default_rng(int(self.seed) + 1009 * int(worker_info.id))
            elif worker_info is not None and self.seed is None:
                self._rng = np.random.default_rng()
            self._worker_seeded_pid = pid
        return self._rng

    def __call__(
        self,
        batch: dict[str, np.ndarray] | Sequence[PositionRecord | tuple | dict],
    ) -> dict[str, torch.Tensor]:
        if isinstance(batch, dict) and "P" in batch and isinstance(batch["P"], np.ndarray):
            Ps = np.ascontiguousarray(batch["P"], dtype=np.uint64).copy()
            Os = np.ascontiguousarray(batch["O"], dtype=np.uint64).copy()
            disc_targets = np.ascontiguousarray(batch["disc_target"], dtype=np.float32)
            raw_m = np.asarray(batch["best_move"], dtype=np.int64)
            policy_targets = np.where((raw_m >= 0) & (raw_m <= PASS_MOVE_INDEX), raw_m, IGNORE_INDEX)
            hardness = np.ascontiguousarray(batch["hardness"], dtype=np.float32)
            bsz = int(Ps.size)
        else:
            bsz = len(batch)
            if bsz == 0:
                return {
                    "spatial": torch.empty((0, SPATIAL_CHANNELS, 8, 8), dtype=torch.float32),
                    "global": torch.empty((0, GLOBAL_FEATURES), dtype=torch.float32),
                    "disc_target": torch.empty((0,), dtype=torch.float32),
                    "policy_target": torch.empty((0,), dtype=torch.int64),
                    "legal_mask": torch.empty((0, 65), dtype=torch.bool),
                    "hardness": torch.empty((0,), dtype=torch.float32),
                }
            Ps = np.empty(bsz, dtype=np.uint64)
            Os = np.empty(bsz, dtype=np.uint64)
            disc_targets = np.empty(bsz, dtype=np.float32)
            policy_targets = np.empty(bsz, dtype=np.int64)
            hardness = np.empty(bsz, dtype=np.float32)
            first = batch[0]
            if isinstance(first, dict):
                for i, item in enumerate(batch):
                    Ps[i] = np.uint64(int(item["P"]) & bb.MASK64)
                    Os[i] = np.uint64(int(item["O"]) & bb.MASK64)
                    disc_targets[i] = float(item["disc_target"])
                    mv = int(item.get("best_move", IGNORE_INDEX))
                    policy_targets[i] = mv if 0 <= mv <= PASS_MOVE_INDEX else IGNORE_INDEX
                    hardness[i] = float(item.get("hardness", 0.0))
            else:
                for i, item in enumerate(batch):
                    Ps[i] = np.uint64(int(item[0]) & bb.MASK64)
                    Os[i] = np.uint64(int(item[1]) & bb.MASK64)
                    disc_targets[i] = float(item[2])
                    mv = int(item[3])
                    policy_targets[i] = mv if 0 <= mv <= PASS_MOVE_INDEX else IGNORE_INDEX
                    hardness[i] = float(item[4])

        if bsz == 0:
            return {
                "spatial": torch.empty((0, SPATIAL_CHANNELS, 8, 8), dtype=torch.float32),
                "global": torch.empty((0, GLOBAL_FEATURES), dtype=torch.float32),
                "disc_target": torch.empty((0,), dtype=torch.float32),
                "policy_target": torch.empty((0,), dtype=torch.int64),
                "legal_mask": torch.empty((0, 65), dtype=torch.bool),
                "hardness": torch.empty((0,), dtype=torch.float32),
            }

        if self.augment_d4:
            rng = self._get_rng()
            syms = rng.integers(0, 8, size=bsz)
            # Only transform the 7/8 entries with sym != 0
            nz_idx = np.flatnonzero(syms)
            for i in nz_idx.tolist():
                sym = int(syms[i])
                Ps[i] = np.uint64(bb.transform_bitboard(int(Ps[i]), sym))
                Os[i] = np.uint64(bb.transform_bitboard(int(Os[i]), sym))
                mv = int(policy_targets[i])
                if 0 <= mv < 64:
                    policy_targets[i] = bb.transform_square(mv, sym)

        spatial_np, global_np = extract_features_batch(Ps, Os)
        sq_legal = spatial_np[:, 3].reshape(bsz, 64) > 0.5
        pass_legal = ~sq_legal.any(axis=1, keepdims=True)
        legal_mask_np = np.concatenate([sq_legal, pass_legal], axis=1)

        return {
            "spatial": torch.from_numpy(spatial_np),
            "global": torch.from_numpy(global_np),
            "disc_target": torch.from_numpy(disc_targets),
            "policy_target": torch.from_numpy(policy_targets),
            "legal_mask": torch.from_numpy(legal_mask_np),
            "hardness": torch.from_numpy(hardness),
        }


# ---------------------------------------------------------------------------
# Write In-Memory OthelloPositionDataset -> Mmap Shards
# ---------------------------------------------------------------------------


def write_dataset_to_mmap(
    dataset: OthelloPositionDataset,
    out_dir: str | Path,
    *,
    split_val_frac: float = 0.0,
    seed: int = 42,
    shard_name: str = "data",
) -> dict[str, Any]:
    """Serialize an `OthelloPositionDataset` to zero-copy `.bin` mmap shard(s) + `meta.json`.

    When `split_val_frac > 0`, splits strictly by deterministic hash of `game_id` into
    `train.bin` + `val.bin` with zero within-game leakage.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if split_val_frac <= 0.0:
        bin_path = out / f"{shard_name}.bin"
        meta_path = out / "meta.json" if shard_name == "data" else out / f"{shard_name}.meta.json"
        with MmapShardWriter(bin_path, meta_path=meta_path, metadata=dataset.metadata) as w:
            w.append_arrays(
                P=dataset.P,
                O=dataset.O,
                disc_target=dataset.disc_target,
                best_move=dataset.best_move,
                hardness=dataset.hardness,
                game_id=dataset.game_id,
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {"bin_path": str(bin_path), "meta_path": str(meta_path), "meta": meta}

    val_mask = np.asarray(is_val_game_id(dataset.game_id, split_val_frac, seed=seed), dtype=bool)
    train_mask = ~val_mask

    train_bin = out / "train.bin"
    val_bin = out / "val.bin"
    with MmapShardWriter(train_bin, metadata={**dataset.metadata, "split": "train"}) as wt:
        wt.append_arrays(
            P=dataset.P[train_mask],
            O=dataset.O[train_mask],
            disc_target=dataset.disc_target[train_mask],
            best_move=dataset.best_move[train_mask],
            hardness=dataset.hardness[train_mask],
            game_id=dataset.game_id[train_mask],
        )
    with MmapShardWriter(val_bin, metadata={**dataset.metadata, "split": "val"}) as wv:
        wv.append_arrays(
            P=dataset.P[val_mask],
            O=dataset.O[val_mask],
            disc_target=dataset.disc_target[val_mask],
            best_move=dataset.best_move[val_mask],
            hardness=dataset.hardness[val_mask],
            game_id=dataset.game_id[val_mask],
        )

    manifest = {
        "format": "othello_mmap_split_v1",
        "split_val_frac": float(split_val_frac),
        "seed": int(seed),
        "train_shard": train_bin.name,
        "val_shard": val_bin.name,
        "train_positions": int(train_mask.sum()),
        "val_positions": int(val_mask.sum()),
    }
    _atomic_write_json(out / "split_manifest.json", manifest)
    return {
        "train_bin": str(train_bin),
        "val_bin": str(val_bin),
        "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# Streaming 25M+ Egaroucid L17 + L11 Packer -> Zero-Copy Mmap Shards
# ---------------------------------------------------------------------------


def _iter_l17_chunks(
    zip_path: Path,
    *,
    max_positions: int,
    min_empties: int,
    max_empties: int,
    chunk_lines: int,
    seed: int,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Yield `(P, O, disc_target, game_id)` chunks streamed from `Egaroucid_Train_Data.zip`."""
    rng = random.Random(seed)
    with zipfile.ZipFile(zip_path, "r") as zf:
        txt_members = sorted(
            m for m in zf.namelist()
            if m.endswith(".txt") and not m.startswith("__MACOSX")
        )
        if not txt_members:
            raise ValueError(f"No .txt files found inside {zip_path}")

        n_files = len(txt_members)
        per_file_cap = max(1_000, int(np.ceil((max_positions * 1.15) / n_files)))
        emitted = 0

        for member in txt_members:
            if emitted >= max_positions:
                break
            file_kept = 0
            with zf.open(member, "r") as fh:
                buf: list[bytes] = []
                for line in fh:
                    buf.append(line)
                    if len(buf) >= chunk_lines:
                        P_c, O_c, D_c = _parse_l17_lines_vectorized(buf)
                        buf.clear()
                        if P_c.size == 0:
                            continue
                        occ = P_c | O_c
                        empties = 64 - _POPCOUNT_LUT[occ.view(np.uint8).reshape(-1, 8)].sum(axis=1)
                        keep = (empties >= min_empties) & (empties <= max_empties)
                        P_c, O_c, D_c = P_c[keep], O_c[keep], D_c[keep]
                        rem = min(per_file_cap - file_kept, max_positions - emitted)
                        if P_c.size > rem:
                            P_c, O_c, D_c = P_c[:rem], O_c[:rem], D_c[:rem]
                        if P_c.size > 0:
                            G_c = hash_board_game_id(P_c, O_c)
                            yield P_c, O_c, D_c, G_c
                            file_kept += int(P_c.size)
                            emitted += int(P_c.size)
                        if file_kept >= per_file_cap or emitted >= max_positions:
                            break
                if buf and file_kept < per_file_cap and emitted < max_positions:
                    P_c, O_c, D_c = _parse_l17_lines_vectorized(buf)
                    buf.clear()
                    if P_c.size > 0:
                        occ = P_c | O_c
                        empties = 64 - _POPCOUNT_LUT[occ.view(np.uint8).reshape(-1, 8)].sum(axis=1)
                        keep = (empties >= min_empties) & (empties <= max_empties)
                        P_c, O_c, D_c = P_c[keep], O_c[keep], D_c[keep]
                        rem = min(per_file_cap - file_kept, max_positions - emitted)
                        if P_c.size > rem:
                            P_c, O_c, D_c = P_c[:rem], O_c[:rem], D_c[:rem]
                        if P_c.size > 0:
                            G_c = hash_board_game_id(P_c, O_c)
                            yield P_c, O_c, D_c, G_c
                            emitted += int(P_c.size)
            _ = rng  # reserved for deterministic future subsampling extensions


def _isin_sorted_u64(arr: np.ndarray, sorted_ref: np.ndarray) -> np.ndarray:
    """Fast O(N log M) membership test for uint64 arrays against a sorted reference array."""
    if arr.size == 0 or sorted_ref.size == 0:
        return np.zeros(arr.shape, dtype=bool)
    pos = np.searchsorted(sorted_ref, arr)
    in_bounds = pos < sorted_ref.size
    out = np.zeros(arr.shape, dtype=bool)
    out[in_bounds] = sorted_ref[pos[in_bounds]] == arr[in_bounds]
    return out


def pack_egaroucid_to_mmap(
    out_dir: str | Path,
    *,
    l17_zip: Optional[str | Path] = None,
    l11_zip: Optional[str | Path] = None,
    max_l17_positions: int = 25_000_000,
    max_l11_positions: int = 3_000_000,
    max_l11_games: int = 120_000,
    val_l17_frac: float = 0.0025,
    val_l11_frac: float = 0.02,
    max_val_l17: int = 60_000,
    max_val_l11: int = 50_000,
    min_empties: int = 4,
    max_empties: int = 56,
    chunk_lines: int = 250_000,
    workers: Optional[int] = None,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Stream official Egaroucid L17 & L11 `.zip` archives into zero-copy train/val mmap shards.

    Zero-Leakage Guarantees:
      1. Every L17 board is canonicalized modulo exact 8-way D4 before hashing to `game_id`,
         so all 8 symmetric orientations always route to the identical split.
      2. L11 transcripts are split strictly at the `game_id` level AND cross-checked via 64-bit
         D4-canonical hashes against all held-out `val_l11` and `val_l17` boards so ZERO
         canonical position can overlap `(train_l17 U train_l11) ∩ (val_l17 U val_l11)`.
      3. Constant ~50–80 MB RAM even when packing 25M L17 + 3M L11 positions.
    """
    t0 = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_shards: list[str] = []
    stats: dict[str, Any] = {
        "out_dir": str(out),
        "record_bytes": RECORD_BYTES,
        "seed": int(seed),
        "d4_canonical_zero_leakage": True,
    }

    val_canon_hashes: set[int] = set()
    train_l11_hash_chunks: list[np.ndarray] = []
    l11_train_excluded = 0
    l17_train_excluded = 0
    l17_val_excluded = 0

    # --- 1. Stream Egaroucid L11 battle transcripts FIRST (<=3M pos) to build val/train hash sets ---
    if l11_zip is not None and Path(l11_zip).exists():
        z11 = Path(l11_zip)
        t11 = time.perf_counter()
        n_workers = workers or min(16, max(1, os.cpu_count() or 4))
        rng = random.Random(seed + 13)
        if verbose:
            print(
                f"[mmap-pack] Streaming up to {max_l11_positions:,} L11 positions "
                f"({max_l11_games:,} games, {n_workers} C++20 workers) from {z11.name}...",
                flush=True,
            )

        with zipfile.ZipFile(z11, "r") as zf:
            all_txts = sorted(
                m for m in zf.namelist()
                if m.endswith(".txt") and not m.startswith("__MACOSX")
            )
            if not all_txts:
                raise ValueError(f"No .txt transcript files found inside {z11}")

            folder_members: dict[int, list[str]] = {}
            fallback_members: list[str] = []
            for m in all_txts:
                parts = Path(m).parts
                n_val: Optional[int] = None
                for part in reversed(parts[:-1]):
                    if re.fullmatch(r"\d{1,2}", part):
                        n_val = int(part)
                        break
                if n_val is not None:
                    folder_members.setdefault(n_val, []).append(m)
                else:
                    fallback_members.append(m)

            tasks: list[tuple[str, int]] = []
            if folder_members:
                allowed = [n for n in (8, 9, 10, 11, 12, 14, 16, 18, 20, 22, 24) if n in folder_members]
                if not allowed:
                    allowed = sorted(folder_members.keys())
                for n_val in allowed:
                    mems = list(folder_members[n_val])
                    rng.shuffle(mems)
                    for m in mems:
                        tasks.append((m, n_val))
                rng.shuffle(tasks)
            else:
                rng.shuffle(fallback_members)
                tasks = [(m, 20) for m in fallback_members]

            tr_l11 = out / "train_l11.bin"
            va_l11 = out / "val_l11.bin"
            gid_cursor = 1_100_000_000  # Strictly disjoint from L17 [0, 1.07B)
            games_seen = 0
            pos_seen = 0
            val_written = 0

            # First pass on L11: collect val games & write val_l11, buffer train chunks until val hash set is ready
            # (or stream in batches: filter train against seen val_canon_hashes and vice versa)
            train_l11_seen_hashes: set[int] = set()
            with MmapShardWriter(tr_l11, metadata={"source": "egaroucid_l11", "split": "train"}) as wt, \
                 MmapShardWriter(va_l11, metadata={"source": "egaroucid_l11", "split": "val"}) as wv:
                batch_lines: list[str] = []
                batch_skips: list[int] = []

                def _flush_batch(lines_b: list[str], skips_b: list[int]) -> None:
                    nonlocal gid_cursor, pos_seen, val_written, l11_train_excluded
                    if not lines_b:
                        return
                    chunk_sz = max(100, int(np.ceil(len(lines_b) / n_workers)))
                    work = []
                    for i in range(0, len(lines_b), chunk_sz):
                        work.append((
                            lines_b[i : i + chunk_sz],
                            skips_b[i : i + chunk_sz],
                            gid_cursor + i,
                            min_empties,
                            min(52, max_empties),
                        ))
                    gid_cursor += len(lines_b)

                    if n_workers > 1 and len(work) > 1:
                        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
                            results = list(pool.map(_replay_transcript_chunk, work))
                    else:
                        results = [_replay_transcript_chunk(w) for w in work]

                    for p_c, o_c, d_c, m_c, g_c in results:
                        if p_c.size == 0:
                            continue
                        h64 = canonical_d4_hash64(p_c, o_c)
                        vmask = np.asarray(is_val_game_id(g_c, val_l11_frac, seed=seed), dtype=bool)
                        tmask = ~vmask

                        if vmask.any() and val_written < max_val_l11:
                            v_idx = np.flatnonzero(vmask)
                            # Exclude any val position whose canonical D4 board was already written to train
                            if train_l11_seen_hashes:
                                keep_v = np.fromiter(
                                    (int(h) not in train_l11_seen_hashes for h in h64[v_idx]),
                                    dtype=bool,
                                    count=v_idx.size,
                                )
                                v_idx = v_idx[keep_v]
                            if v_idx.size > 0:
                                wv.append_arrays(
                                    p_c[v_idx], o_c[v_idx], d_c[v_idx], best_move=m_c[v_idx], game_id=g_c[v_idx]
                                )
                                val_canon_hashes.update(int(x) for x in h64[v_idx].tolist())
                                val_written += int(v_idx.size)

                        if tmask.any() and pos_seen < max_l11_positions:
                            t_idx = np.flatnonzero(tmask)
                            if val_canon_hashes:
                                keep_t = np.fromiter(
                                    (int(h) not in val_canon_hashes for h in h64[t_idx]),
                                    dtype=bool,
                                    count=t_idx.size,
                                )
                                l11_train_excluded += int((~keep_t).sum())
                                t_idx = t_idx[keep_t]
                            if t_idx.size > 0:
                                wt.append_arrays(
                                    p_c[t_idx], o_c[t_idx], d_c[t_idx], best_move=m_c[t_idx], game_id=g_c[t_idx]
                                )
                                h_kept = h64[t_idx]
                                train_l11_hash_chunks.append(h_kept)
                                train_l11_seen_hashes.update(int(x) for x in h_kept.tolist())
                                pos_seen += int(t_idx.size)

                for m, skip_n in tasks:
                    if games_seen >= max_l11_games or pos_seen >= max_l11_positions:
                        break
                    with zf.open(m, "r") as fh:
                        flines = fh.read().decode("ascii", errors="ignore").splitlines()
                    rem_g = max_l11_games - games_seen
                    if len(flines) > rem_g:
                        flines = flines[:rem_g]
                    batch_lines.extend(flines)
                    batch_skips.extend([skip_n] * len(flines))
                    games_seen += len(flines)
                    if len(batch_lines) >= 20_000:
                        _flush_batch(batch_lines, batch_skips)
                        batch_lines.clear()
                        batch_skips.clear()
                        if verbose:
                            print(
                                f"  [mmap-pack:l11] games={games_seen:,} train={wt.count:,} "
                                f"val={wv.count:,} ({time.perf_counter() - t11:.1f}s)",
                                flush=True,
                            )
                if batch_lines:
                    _flush_batch(batch_lines, batch_skips)
            del train_l11_seen_hashes

        if wt.count > 0:
            train_shards.append(tr_l11.name)
        stats["l11"] = {
            "games_replayed": games_seen,
            "train_positions": wt.count,
            "val_positions": wv.count,
            "train_excluded_val_overlap": l11_train_excluded,
            "train_bin": str(tr_l11),
            "val_bin": str(va_l11),
            "elapsed_sec": round(time.perf_counter() - t11, 2),
        }
        _atomic_write_json(out / "val_l11_manifest.json", {"shards": [va_l11.name]})

    train_l11_sorted_h64 = (
        np.unique(np.concatenate(train_l11_hash_chunks))
        if train_l11_hash_chunks
        else np.zeros(0, dtype=np.uint64)
    )
    train_l11_hash_chunks.clear()

    # --- 2. Stream Egaroucid L17 (`Egaroucid_Train_Data.zip`, up to 25M) with D4 cross-exclusion ---
    if l17_zip is not None and Path(l17_zip).exists():
        z17 = Path(l17_zip)
        if verbose:
            print(
                f"[mmap-pack] Streaming up to {max_l17_positions:,} L17 positions from {z17.name} "
                f"(exact D4 canonical split + cross-val exclusion)...",
                flush=True,
            )
        t17 = time.perf_counter()
        tr_l17 = out / "train_l17.bin"
        va_l17 = out / "val_l17.bin"
        val_written = 0
        val_sorted_u64 = (
            np.sort(np.fromiter(val_canon_hashes, dtype=np.uint64, count=len(val_canon_hashes)))
            if val_canon_hashes
            else np.zeros(0, dtype=np.uint64)
        )
        val_dirty = False

        with MmapShardWriter(tr_l17, metadata={"source": "egaroucid_l17", "split": "train"}) as wt, \
             MmapShardWriter(va_l17, metadata={"source": "egaroucid_l17", "split": "val"}) as wv:
            for P_c, O_c, D_c, G_c in _iter_l17_chunks(
                z17,
                max_positions=max_l17_positions,
                min_empties=min_empties,
                max_empties=max_empties,
                chunk_lines=chunk_lines,
                seed=seed,
            ):
                h64 = canonical_d4_hash64(P_c, O_c)
                vmask = np.asarray(is_val_game_id(G_c, val_l17_frac, seed=seed), dtype=bool)
                tmask = ~vmask

                # Accept val_l17 positions strictly disjoint from train_l11
                if vmask.any() and val_written < max_val_l17:
                    v_idx = np.flatnonzero(vmask)
                    if train_l11_sorted_h64.size > 0:
                        in_tr11 = _isin_sorted_u64(h64[v_idx], train_l11_sorted_h64)
                        l17_val_excluded += int(in_tr11.sum())
                        v_idx = v_idx[~in_tr11]
                    v_idx = v_idx[: max(0, max_val_l17 - val_written)]
                    if v_idx.size > 0:
                        wv.append_arrays(P_c[v_idx], O_c[v_idx], D_c[v_idx], game_id=G_c[v_idx])
                        val_canon_hashes.update(int(x) for x in h64[v_idx].tolist())
                        val_written += int(v_idx.size)
                        val_dirty = True

                if val_dirty:
                    val_sorted_u64 = np.sort(
                        np.fromiter(val_canon_hashes, dtype=np.uint64, count=len(val_canon_hashes))
                    )
                    val_dirty = False

                # Filter train_l17 against ALL held-out val_l11 U val_l17 canonical hashes
                if tmask.any():
                    t_idx = np.flatnonzero(tmask)
                    if val_sorted_u64.size > 0:
                        in_val = _isin_sorted_u64(h64[t_idx], val_sorted_u64)
                        l17_train_excluded += int(in_val.sum())
                        t_idx = t_idx[~in_val]
                    if t_idx.size > 0:
                        wt.append_arrays(P_c[t_idx], O_c[t_idx], D_c[t_idx], game_id=G_c[t_idx])

                if verbose and (wt.count % 2_000_000) < P_c.size:
                    print(
                        f"  [mmap-pack:l17] train={wt.count:,} val={wv.count:,} "
                        f"(excl_tr={l17_train_excluded}, excl_val={l17_val_excluded}) "
                        f"({time.perf_counter() - t17:.1f}s)",
                        flush=True,
                    )
        if wt.count > 0:
            train_shards.insert(0, tr_l17.name)
        stats["l17"] = {
            "train_positions": wt.count,
            "val_positions": wv.count,
            "train_excluded_val_overlap": l17_train_excluded,
            "val_excluded_l11_train_overlap": l17_val_excluded,
            "train_bin": str(tr_l17),
            "val_bin": str(va_l17),
            "elapsed_sec": round(time.perf_counter() - t17, 2),
        }
        _atomic_write_json(out / "val_l17_manifest.json", {"shards": [va_l17.name]})

    stats["total_val_canonical_hashes"] = len(val_canon_hashes)
    _atomic_write_json(out / "train_manifest.json", {"shards": train_shards})
    stats["train_manifest"] = str(out / "train_manifest.json")
    stats["train_shards"] = train_shards
    stats["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    _atomic_write_json(out / "pack_summary.json", stats)
    if verbose:
        print(
            f"[mmap-pack] Complete in {stats['total_elapsed_sec']:.1f}s -> {out} "
            f"(train_shards={train_shards}, val_canon_hashes={len(val_canon_hashes):,})",
            flush=True,
        )
    return stats


# ---------------------------------------------------------------------------
# Standalone CLI for Phase-1 Packing on 4x H100
# ---------------------------------------------------------------------------


def _main_cli(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Pack Egaroucid L17/L11 archives into zero-copy mmap shards.")
    parser.add_argument("--l17-zip", type=Path, default=None)
    parser.add_argument("--l11-zip", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-l17", type=int, default=25_000_000)
    parser.add_argument("--max-l11", type=int, default=3_000_000)
    parser.add_argument("--max-l11-games", type=int, default=120_000)
    parser.add_argument("--val-l17-frac", type=float, default=0.0025)
    parser.add_argument("--val-l11-frac", type=float, default=0.02)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    pack_egaroucid_to_mmap(
        out_dir=args.out_dir,
        l17_zip=args.l17_zip,
        l11_zip=args.l11_zip,
        max_l17_positions=args.max_l17,
        max_l11_positions=args.max_l11,
        max_l11_games=args.max_l11_games,
        val_l17_frac=args.val_l17_frac,
        val_l11_frac=args.val_l11_frac,
        workers=args.workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    _main_cli()
