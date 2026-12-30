"""Zero-Copy Memory-Mapped Go Dataset (`9x9` & `19x19`) with Exact D4 Dedup & Multi-Format Importers.

Clean-room Track-2 Go data pipeline storing bit-packed Go positions and rich KataGo-style
multi-head supervision targets directly in `np.memmap` binary shards:
  - `board_packed`:      uint8[ceil(2 * N^2 / 8)] (2 bits/vertex: 0=empty, 1=player, 2=opponent)
  - `ko_point`:          int16 (-1 or 0..N^2-1)
  - `last_move_1`:       int16 (-1 or 0..N^2-1)
  - `last_move_2`:       int16 (-1 or 0..N^2-1)
  - `to_move`:           int8 (+1 Black, -1 White)
  - `consecutive_passes`: uint8
  - `komi`:              float32 (Black-frame komi)
  - `ply`:               int16
  - `game_id`:           int32 (zero-leakage split key)
  - `has_policy`:        uint8 (1=full-search policy valid, 0=playout-cap fast-search masked!)
  - `policy_move`:       int16 (0..N^2 or -100 IGNORE_INDEX)
  - `opp_policy_move`:   int16 (0..N^2 or -100 IGNORE_INDEX)
  - `policy_target`:     float16[N^2 + 1]
  - `opp_policy_target`: float16[N^2 + 1]
  - `win_target`:        float32 (in [0, 1] side-to-move)
  - `score_target`:      float32 (side-to-move Tromp–Taylor score diff)
  - `ownership_target`:  int8[N^2] (quantized round(own * 127) in [-127, +127])

Includes:
  - Exact 8-way D4 canonical board+ko hashing (`canonical_go_d4_hash64`, `canonical_go_d4_with_sym`)
  - Fork/spawn-safe `GoMmapShard`, `GoMmapShardWriter`, `GoMmapDataset` (`__getitem__` + `__getitems__`)
  - `GoMmapCollator` with exact 8-way D4 augmentation across board, policy, opp-policy, and ownership
  - Zero-leakage `split_go_records_by_game` (SplitMix64 `game_id` + cross-split D4 overlap scrub!)
  - Importers for HuggingFace `quintic/go9x9` (Parquet / JSONL / JSONL.GZ), standard SGF, and NPZ!
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
from bisect import bisect_right
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..go.board import GoBoardAdapter, GoState, _apply_d4_2d
from ..go.gtp_engine import extract_go_raw_features
from .dataset import IGNORE_INDEX
from .mmap_dataset import is_val_game_id


# ---------------------------------------------------------------------------
# 1. Compact Bit-Packed Go Record Layout & Exact 8-Way D4 Transforms
# ---------------------------------------------------------------------------

def packed_board_bytes(board_size: int) -> int:
    """Number of bytes to 2-bit-pack an `N x N` Go board (21 B for 9x9, 91 B for 19x19)."""
    return (2 * int(board_size) * int(board_size) + 7) // 8


def make_go_record_dtype(board_size: int) -> np.dtype:
    """Create the packed little-endian structured `np.dtype` for `board_size in {9, 19}`."""
    n = int(board_size)
    if n not in (9, 19):
        raise ValueError(f"Supported Go board sizes are 9 and 19, got {n}.")
    n_pts = n * n
    n_act = n_pts + 1
    n_pack = packed_board_bytes(n)
    return np.dtype(
        [
            ("board_packed", "u1", (n_pack,)),
            ("ko_point", "<i2"),
            ("last_move_1", "<i2"),
            ("last_move_2", "<i2"),
            ("to_move", "i1"),
            ("consecutive_passes", "u1"),
            ("komi", "<f4"),
            ("ply", "<i2"),
            ("game_id", "<i4"),
            ("has_policy", "u1"),
            ("policy_move", "<i2"),
            ("opp_policy_move", "<i2"),
            ("policy_target", "<f2", (n_act,)),
            ("opp_policy_target", "<f2", (n_act,)),
            ("win_target", "<f4"),
            ("score_target", "<f4"),
            ("ownership_target", "i1", (n_pts,)),
        ],
        align=False,
    )


def pack_board_rel(board_rel: np.ndarray) -> np.ndarray:
    """2-bit pack side-to-move relative board `int8[N, N]` (`+1`->1, `-1`->2, `0`->0)."""
    flat = np.asarray(board_rel, dtype=np.int8).reshape(-1)
    n_pts = flat.size
    codes = np.zeros(n_pts, dtype=np.uint8)
    codes[flat > 0] = 1
    codes[flat < 0] = 2
    n_pack = (2 * n_pts + 7) // 8
    pad_len = n_pack * 4 - n_pts
    if pad_len > 0:
        codes = np.pad(codes, (0, pad_len), mode="constant")
    groups = codes.reshape(n_pack, 4)
    packed = (
        groups[:, 0]
        | (groups[:, 1] << np.uint8(2))
        | (groups[:, 2] << np.uint8(4))
        | (groups[:, 3] << np.uint8(6))
    )
    return packed.astype(np.uint8, copy=False)


def unpack_board_rel(packed: np.ndarray, board_size: int) -> np.ndarray:
    """Unpack 2-bit packed Go board bytes into relative `int8[N, N]` (`+1` player, `-1` opp, `0` empty)."""
    n = int(board_size)
    n_pts = n * n
    p = np.asarray(packed, dtype=np.uint8).reshape(-1)
    c0 = p & np.uint8(3)
    c1 = (p >> np.uint8(2)) & np.uint8(3)
    c2 = (p >> np.uint8(4)) & np.uint8(3)
    c3 = (p >> np.uint8(6)) & np.uint8(3)
    codes = np.stack([c0, c1, c2, c3], axis=-1).reshape(-1)[:n_pts]
    out = np.zeros(n_pts, dtype=np.int8)
    out[codes == 1] = 1
    out[codes == 2] = -1
    return out.reshape(n, n)


def _d4_map_point(sq: int, board_size: int, sym: int) -> int:
    """Transform a vertex index `sq in [0..N^2-1]` under exact D4 symmetry `sym in [0..7]`."""
    n = int(board_size)
    if sq < 0 or sq >= n * n:
        return int(sq)
    r, c = divmod(int(sq), n)
    sym &= 7
    if sym >= 4:
        c = n - 1 - c
    rot = sym & 3
    if rot == 1:  # cw90
        r, c = c, n - 1 - r
    elif rot == 2:  # 180
        r, c = n - 1 - r, n - 1 - c
    elif rot == 3:  # ccw90
        r, c = n - 1 - c, r
    return r * n + c


def _build_d4_point_maps(board_size: int) -> np.ndarray:
    n = int(board_size)
    n_pts = n * n
    tbl = np.empty((8, n_pts), dtype=np.int32)
    for s in range(8):
        for sq in range(n_pts):
            tbl[s, sq] = _d4_map_point(sq, n, s)
    return tbl


_D4_PT_CACHE: dict[int, np.ndarray] = {}


def d4_point_map(board_size: int) -> np.ndarray:
    n = int(board_size)
    tbl = _D4_PT_CACHE.get(n)
    if tbl is None:
        tbl = _build_d4_point_maps(n)
        _D4_PT_CACHE[n] = tbl
    return tbl


def canonical_go_d4_with_sym(
    board_rel: np.ndarray,
    ko_point: int = -1,
) -> tuple[bytes, int, int]:
    """Return `(canon_key_bytes, canon_ko_point, best_sym)` over all 8 exact D4 symmetries.

    Unlike coarse boolean-ko keys, this transforms the exact `ko_point` vertex under `sym`
    so ko geometry is 100% D4-consistent.
    """
    arr = np.asarray(board_rel, dtype=np.int8)
    n = int(arr.shape[0])
    best_key: Optional[bytes] = None
    best_ko = -1
    best_sym = 0
    for s in range(8):
        t_board = _apply_d4_2d(arr, s)
        t_ko = _d4_map_point(ko_point, n, s) if 0 <= ko_point < n * n else -1
        key = t_board.tobytes() + int(t_ko).to_bytes(2, byteorder="little", signed=True)
        if best_key is None or key < best_key:
            best_key = key
            best_ko = t_ko
            best_sym = s
    assert best_key is not None
    return best_key, best_ko, best_sym


def canonical_go_d4_hash64(board_rel: np.ndarray, ko_point: int = -1) -> int:
    """Strictly 8-way D4-invariant 64-bit hash of `(board_rel, ko_point)`."""
    key, _, _ = canonical_go_d4_with_sym(board_rel, ko_point=ko_point)
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def build_go_record(
    *,
    board_size: int,
    board_rel: np.ndarray,
    to_move: int = 1,
    komi: float = 7.0,
    ko_point: int = -1,
    last_move_1: int = -1,
    last_move_2: int = -1,
    consecutive_passes: int = 0,
    ply: int = 0,
    game_id: int = 0,
    has_policy: bool = True,
    policy_move: int = IGNORE_INDEX,
    opp_policy_move: int = IGNORE_INDEX,
    policy_target: Optional[np.ndarray] = None,
    opp_policy_target: Optional[np.ndarray] = None,
    win_target: float = 0.5,
    score_target: float = 0.0,
    ownership_target: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Construct a single-element structured numpy array matching `make_go_record_dtype(board_size)`."""
    n = int(board_size)
    n_pts = n * n
    n_act = n_pts + 1
    dt = make_go_record_dtype(n)
    rec = np.zeros(1, dtype=dt)
    rec["board_packed"][0] = pack_board_rel(board_rel)
    rec["ko_point"][0] = int(ko_point)
    rec["last_move_1"][0] = int(last_move_1)
    rec["last_move_2"][0] = int(last_move_2)
    rec["to_move"][0] = 1 if int(to_move) >= 0 else -1
    rec["consecutive_passes"][0] = int(max(0, min(255, consecutive_passes)))
    rec["komi"][0] = float(komi)
    rec["ply"][0] = int(ply)
    rec["game_id"][0] = int(game_id)
    rec["has_policy"][0] = 1 if has_policy else 0

    if policy_target is not None:
        pt = np.asarray(policy_target, dtype=np.float32).reshape(n_act)
        s = float(pt.sum())
        if s > 1e-8:
            pt = pt / s
        rec["policy_target"][0] = pt.astype(np.float16)
        if policy_move == IGNORE_INDEX and has_policy and s > 1e-8:
            policy_move = int(np.argmax(pt))
    elif has_policy and 0 <= policy_move < n_act:
        rec["policy_target"][0, int(policy_move)] = np.float16(1.0)

    rec["policy_move"][0] = int(policy_move) if has_policy else int(IGNORE_INDEX)

    if opp_policy_target is not None:
        opt = np.asarray(opp_policy_target, dtype=np.float32).reshape(n_act)
        s2 = float(opt.sum())
        if s2 > 1e-8:
            opt = opt / s2
        rec["opp_policy_target"][0] = opt.astype(np.float16)
        if opp_policy_move == IGNORE_INDEX and s2 > 1e-8:
            opp_policy_move = int(np.argmax(opt))
    elif 0 <= opp_policy_move < n_act:
        rec["opp_policy_target"][0, int(opp_policy_move)] = np.float16(1.0)
    rec["opp_policy_move"][0] = int(opp_policy_move)

    rec["win_target"][0] = float(win_target)
    rec["score_target"][0] = float(score_target)
    if ownership_target is not None:
        own = np.clip(np.asarray(ownership_target, dtype=np.float32).reshape(n_pts), -1.0, 1.0)
        rec["ownership_target"][0] = np.rint(own * 127.0).astype(np.int8)
    return rec


def record_to_go_state(rec: np.void, board_size: int) -> GoState:
    """Reconstruct exact `GoState` from a packed `go_mmap` record."""
    n = int(board_size)
    to_move = 1 if int(rec["to_move"]) >= 0 else -1
    board_rel = unpack_board_rel(rec["board_packed"], n)
    board_abs = (board_rel * np.int8(to_move)).astype(np.int8)
    return GoState(
        board_size=n,
        board=board_abs,
        to_move=to_move,
        komi=float(rec["komi"]),
        ko_point=int(rec["ko_point"]),
        consecutive_passes=int(rec["consecutive_passes"]),
        last_move_1=int(rec["last_move_1"]),
        last_move_2=int(rec["last_move_2"]),
        move_count=int(rec["ply"]),
    )


# ---------------------------------------------------------------------------
# 2. Streaming Shard Writer, Fork-Safe Reader, Dataset & Collator
# ---------------------------------------------------------------------------

class GoMmapShardWriter:
    """Streaming constant-RAM binary shard writer for `9x9` or `19x19` Go records."""

    def __init__(self, path: str | Path, board_size: int, chunk_size: int = 16_384) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.board_size = int(board_size)
        self.dtype = make_go_record_dtype(self.board_size)
        self.chunk_size = max(256, int(chunk_size))
        self._buf: list[np.ndarray] = []
        self._buf_rows = 0
        self.total_written = 0
        self._fh = open(self.path, "wb")

    def append(self, records: np.ndarray) -> None:
        arr = np.ascontiguousarray(records, dtype=self.dtype).reshape(-1)
        if arr.size == 0:
            return
        self._buf.append(arr)
        self._buf_rows += int(arr.size)
        if self._buf_rows >= self.chunk_size:
            self.flush()

    def flush(self) -> None:
        if not self._buf:
            return
        merged = self._buf[0] if len(self._buf) == 1 else np.concatenate(self._buf, axis=0)
        self._fh.write(merged.tobytes())
        self.total_written += int(merged.size)
        self._buf.clear()
        self._buf_rows = 0

    def close(self, metadata: Optional[dict[str, Any]] = None) -> Path:
        self.flush()
        self._fh.close()
        meta = {
            "board_size": self.board_size,
            "num_records": int(self.total_written),
            "record_bytes": int(self.dtype.itemsize),
            "format": "go_mmap_v1",
        }
        if metadata:
            meta.update(metadata)
        meta_path = self.path.with_suffix(self.path.suffix + ".meta.json")
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return self.path

    def __enter__(self) -> "GoMmapShardWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._fh.closed:
            self.close()


class GoMmapShard:
    """Fork/spawn-safe zero-copy `np.memmap` reader for a single Go shard."""

    def __init__(self, path: str | Path, board_size: Optional[int] = None) -> None:
        self.path = Path(path).resolve()
        meta_path = self.path.with_suffix(self.path.suffix + ".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        if board_size is None:
            if "board_size" not in meta:
                raise ValueError(f"board_size required when {meta_path} is absent.")
            board_size = int(meta["board_size"])
        self.board_size = int(board_size)
        self.dtype = make_go_record_dtype(self.board_size)
        self.metadata = meta

        file_bytes = self.path.stat().st_size
        if file_bytes % self.dtype.itemsize != 0:
            raise ValueError(
                f"Corrupt Go mmap shard {self.path}: {file_bytes} bytes not divisible by {self.dtype.itemsize}"
            )
        self._length = file_bytes // self.dtype.itemsize
        self._pid: int = -1
        self._mmap: Optional[np.memmap] = None

    def __len__(self) -> int:
        return self._length

    def _get_mmap(self) -> np.memmap:
        pid = os.getpid()
        if self._mmap is None or self._pid != pid:
            self._mmap = np.memmap(self.path, dtype=self.dtype, mode="r", shape=(self._length,))
            self._pid = pid
        return self._mmap

    def read_single(self, idx: int) -> np.void:
        return self._get_mmap()[idx]

    def read_batch(self, indices: np.ndarray) -> np.ndarray:
        return np.array(self._get_mmap()[indices], copy=True)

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


class GoMmapDataset(Dataset):
    """Unified multi-shard zero-copy Go dataset supporting PyTorch 2.x vectorized `__getitems__`."""

    def __init__(
        self,
        paths: str | Path | Sequence[str | Path],
        board_size: Optional[int] = None,
    ) -> None:
        if isinstance(paths, (str, Path)):
            p = Path(paths)
            if p.suffix == ".json":
                manifest = json.loads(p.read_text(encoding="utf-8"))
                shard_paths = [Path(s) for s in manifest["shards"]]
                if board_size is None and "board_size" in manifest:
                    board_size = int(manifest["board_size"])
            else:
                shard_paths = [p]
        else:
            shard_paths = [Path(s) for s in paths]

        self.shards = [GoMmapShard(sp, board_size=board_size) for sp in shard_paths]
        if not self.shards:
            raise ValueError("GoMmapDataset requires at least one shard.")
        self.board_size = self.shards[0].board_size
        self.dtype = self.shards[0].dtype
        for sh in self.shards[1:]:
            if sh.board_size != self.board_size:
                raise ValueError(f"Mixed board sizes across Go shards: {self.board_size} vs {sh.board_size}")

        self._cum: list[int] = []
        tot = 0
        for sh in self.shards:
            tot += len(sh)
            self._cum.append(tot)
        self._total = tot

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, idx: int) -> np.void:
        if idx < 0:
            idx += self._total
        if not (0 <= idx < self._total):
            raise IndexError(idx)
        s_i = bisect_right(self._cum, idx)
        base = self._cum[s_i - 1] if s_i > 0 else 0
        return self.shards[s_i].read_single(idx - base)

    def __getitems__(self, indices: Sequence[int]) -> np.ndarray:
        idx_arr = np.asarray(indices, dtype=np.int64)
        idx_arr = np.where(idx_arr < 0, idx_arr + self._total, idx_arr)
        out = np.empty(idx_arr.size, dtype=self.dtype)
        if len(self.shards) == 1:
            return self.shards[0].read_batch(idx_arr)
        starts = [0] + self._cum[:-1]
        for s_i, (sh, st, en) in enumerate(zip(self.shards, starts, self._cum)):
            mask = (idx_arr >= st) & (idx_arr < en)
            if np.any(mask):
                out[mask] = sh.read_batch(idx_arr[mask] - st)
        return out

    def close(self) -> None:
        for sh in self.shards:
            sh.close()


class GoMmapCollator:
    """Vectorized collator converting `go_mmap` batches into training tensors with exact 8-way D4 aug."""

    def __init__(
        self,
        board_size: int = 9,
        *,
        feature_mode: str = "full",
        augment_d4: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        self.board_size = int(board_size)
        self.feature_mode = str(feature_mode)
        self.augment_d4 = bool(augment_d4)
        self.adapter = GoBoardAdapter(board_size=self.board_size)
        self._rng = np.random.default_rng(seed)
        self._pt_map = d4_point_map(self.board_size)

    def __call__(self, batch: np.ndarray | Sequence[np.void]) -> dict[str, torch.Tensor]:
        if isinstance(batch, np.ndarray):
            recs = batch
        else:
            recs = np.asarray(batch, dtype=make_go_record_dtype(self.board_size))
        b = int(recs.size)
        n = self.board_size
        n_pts = n * n
        n_act = n_pts + 1
        c_sp = 8 if self.feature_mode == "raw" else 20
        c_gl = 5 if self.feature_mode == "raw" else 8

        sp_out = np.empty((b, c_sp, n, n), dtype=np.float32)
        gl_out = np.empty((b, c_gl), dtype=np.float32)
        pol_out = np.empty((b, n_act), dtype=np.float32)
        opp_pol_out = np.empty((b, n_act), dtype=np.float32)
        pol_mv_out = np.empty((b,), dtype=np.int64)
        opp_mv_out = np.empty((b,), dtype=np.int64)
        has_pol_out = np.empty((b,), dtype=np.bool_)
        legal_out = np.empty((b, n_act), dtype=np.bool_)
        own_out = np.empty((b, n, n), dtype=np.float32)
        win_out = recs["win_target"].astype(np.float32, copy=True)
        score_out = recs["score_target"].astype(np.float32, copy=True)

        syms = self._rng.integers(0, 8, size=b) if self.augment_d4 else np.zeros(b, dtype=np.int64)

        for i in range(b):
            rec = recs[i]
            st = record_to_go_state(rec, n)
            if self.feature_mode == "raw":
                sp_i, gl_i = extract_go_raw_features(st, self.adapter)
            else:
                sp_i, gl_i = self.adapter.extract_features_single(st)
            leg_i = self.adapter.legal_action_mask(st)

            pt_i = rec["policy_target"].astype(np.float32)
            opt_i = rec["opp_policy_target"].astype(np.float32)
            own_i = (rec["ownership_target"].astype(np.float32) / 127.0).reshape(n, n)
            pmv = int(rec["policy_move"])
            omv = int(rec["opp_policy_move"])
            hp = bool(rec["has_policy"])

            s = int(syms[i])
            if s != 0:
                sp_i = _apply_d4_2d(sp_i, s)
                own_i = _apply_d4_2d(own_i, s)
                pt_i = self.adapter.apply_symmetry_policy(pt_i, s)
                opt_i = self.adapter.apply_symmetry_policy(opt_i, s)
                leg_i = self.adapter.apply_symmetry_policy(leg_i.astype(np.uint8), s).astype(np.bool_)
                if 0 <= pmv < n_pts:
                    pmv = int(self._pt_map[s, pmv])
                if 0 <= omv < n_pts:
                    omv = int(self._pt_map[s, omv])

            sp_out[i] = sp_i
            gl_out[i] = gl_i
            pol_out[i] = pt_i
            opp_pol_out[i] = opt_i
            pol_mv_out[i] = pmv if hp else IGNORE_INDEX
            opp_mv_out[i] = omv
            has_pol_out[i] = hp
            legal_out[i] = leg_i
            own_out[i] = own_i

        return {
            "spatial": torch.from_numpy(sp_out),
            "global": torch.from_numpy(gl_out),
            "policy_target": torch.from_numpy(pol_out),
            "opp_policy_target": torch.from_numpy(opp_pol_out),
            "policy_move": torch.from_numpy(pol_mv_out),
            "opp_policy_move": torch.from_numpy(opp_mv_out),
            "has_policy": torch.from_numpy(has_pol_out),
            "legal_mask": torch.from_numpy(legal_out),
            "win_target": torch.from_numpy(win_out),
            "score_target": torch.from_numpy(score_out),
            "ownership_target": torch.from_numpy(own_out),
        }


# ---------------------------------------------------------------------------
# 3. Zero-Leakage Game-Level Splitting + Exact D4 Canonical Deduplication
# ---------------------------------------------------------------------------

def deduplicate_go_records_d4(
    records: np.ndarray,
    board_size: int,
    *,
    average_targets: bool = True,
) -> np.ndarray:
    """Exact 8-way D4 canonical deduplication (optionally averaging soft/value targets!)."""
    if records.size == 0:
        return records
    n = int(board_size)
    n_pts = n * n
    n_act = n_pts + 1
    pt_map = d4_point_map(n)
    adapter = GoBoardAdapter(board_size=n)

    groups: dict[int, list[tuple[int, int]]] = {}
    for idx in range(records.size):
        rec = records[idx]
        brel = unpack_board_rel(rec["board_packed"], n)
        key, _, sym = canonical_go_d4_with_sym(brel, ko_point=int(rec["ko_point"]))
        h = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little", signed=False)
        groups.setdefault(h, []).append((idx, sym))

    out = np.empty(len(groups), dtype=records.dtype)
    for out_i, items in enumerate(groups.values()):
        idx0, sym0 = items[0]
        if not average_targets or len(items) == 1:
            out[out_i] = records[idx0]
            continue

        # Canonicalize all duplicates into the same D4 representative and average targets
        rec0 = records[idx0].copy()
        brel0 = _apply_d4_2d(unpack_board_rel(rec0["board_packed"], n), sym0)
        rec0["board_packed"] = pack_board_rel(brel0)
        ko0 = int(rec0["ko_point"])
        rec0["ko_point"] = int(pt_map[sym0, ko0]) if 0 <= ko0 < n_pts else -1
        lm1 = int(rec0["last_move_1"])
        rec0["last_move_1"] = int(pt_map[sym0, lm1]) if 0 <= lm1 < n_pts else -1
        lm2 = int(rec0["last_move_2"])
        rec0["last_move_2"] = int(pt_map[sym0, lm2]) if 0 <= lm2 < n_pts else -1

        pol_acc = np.zeros(n_act, dtype=np.float64)
        opp_acc = np.zeros(n_act, dtype=np.float64)
        own_acc = np.zeros((n, n), dtype=np.float64)
        win_acc = 0.0
        sc_acc = 0.0
        n_pol = 0
        n_opp = 0
        for idx, sym in items:
            r = records[idx]
            win_acc += float(r["win_target"])
            sc_acc += float(r["score_target"])
            own_i = (r["ownership_target"].astype(np.float64) / 127.0).reshape(n, n)
            own_acc += _apply_d4_2d(own_i, sym)
            if bool(r["has_policy"]):
                pol_acc += adapter.apply_symmetry_policy(r["policy_target"].astype(np.float64), sym)
                n_pol += 1
            opt = r["opp_policy_target"].astype(np.float64)
            if float(opt.sum()) > 1e-6:
                opp_acc += adapter.apply_symmetry_policy(opt, sym)
                n_opp += 1

        cnt = float(len(items))
        rec0["win_target"] = float(win_acc / cnt)
        rec0["score_target"] = float(sc_acc / cnt)
        rec0["ownership_target"] = np.rint(np.clip(own_acc.reshape(n_pts) / cnt, -1.0, 1.0) * 127.0).astype(np.int8)
        if n_pol > 0:
            pol_avg = pol_acc / float(n_pol)
            rec0["has_policy"] = 1
            rec0["policy_target"] = pol_avg.astype(np.float16)
            rec0["policy_move"] = int(np.argmax(pol_avg))
        else:
            rec0["has_policy"] = 0
            rec0["policy_move"] = IGNORE_INDEX
        if n_opp > 0:
            opp_avg = opp_acc / float(n_opp)
            rec0["opp_policy_target"] = opp_avg.astype(np.float16)
            rec0["opp_policy_move"] = int(np.argmax(opp_avg))
        out[out_i] = rec0

    return out


def split_go_records_by_game(
    records: np.ndarray,
    board_size: int,
    *,
    val_frac: float = 0.15,
    seed: int = 42,
    scrub_d4_cross_overlap: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Zero-leakage split by `game_id` + exact 8-way D4 cross-split overlap scrubbing."""
    if records.size == 0:
        return records, records, {"train": 0, "val": 0, "cross_overlap_scrubbed": 0}

    gids = records["game_id"].astype(np.int64)
    val_mask = np.asarray(is_val_game_id(gids, val_frac=val_frac, seed=seed), dtype=np.bool_)
    # Guarantee non-empty val/train when >=2 distinct games exist
    uniq = np.unique(gids)
    if uniq.size >= 2 and (not np.any(val_mask) or np.all(val_mask)):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(uniq)
        n_val = max(1, min(uniq.size - 1, int(round(uniq.size * val_frac))))
        val_set = set(int(g) for g in perm[:n_val])
        val_mask = np.array([int(g) in val_set for g in gids], dtype=np.bool_)

    train_recs = records[~val_mask]
    val_recs = records[val_mask]
    scrubbed = 0

    if scrub_d4_cross_overlap and train_recs.size > 0 and val_recs.size > 0:
        n = int(board_size)
        val_hashes = {
            canonical_go_d4_hash64(unpack_board_rel(r["board_packed"], n), ko_point=int(r["ko_point"]))
            for r in val_recs
        }
        keep = np.ones(train_recs.size, dtype=np.bool_)
        for i, r in enumerate(train_recs):
            h = canonical_go_d4_hash64(unpack_board_rel(r["board_packed"], n), ko_point=int(r["ko_point"]))
            if h in val_hashes:
                keep[i] = False
                scrubbed += 1
        train_recs = train_recs[keep]

    stats = {
        "train": int(train_recs.size),
        "val": int(val_recs.size),
        "cross_overlap_scrubbed": int(scrubbed),
    }
    return train_recs, val_recs, stats


# ---------------------------------------------------------------------------
# 4. Multi-Format Importers: NPZ, SGF, and HuggingFace `quintic/go9x9`
# ---------------------------------------------------------------------------

def import_go_npz_to_mmap(
    npz_path: str | Path,
    out_dir: str | Path,
    *,
    board_size: int = 9,
    komi: float = 7.0,
    val_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Import an existing Go `.npz` dataset (e.g., `dataset_9x9.py` format) into zero-copy mmap shards."""
    with np.load(Path(npz_path)) as z:
        sp = z["spatial"]
        n = int(sp.shape[-1])
        if n != board_size:
            board_size = n
        n_rec = int(sp.shape[0])
        sc = z["score_target"]
        win = z["win_target"]
        own = z["ownership"]
        pol_mv = z["policy_target"]
        gids = z["game_id"] if "game_id" in z.files else np.arange(n_rec, dtype=np.int32)
        plies = z["ply"] if "ply" in z.files else np.zeros(n_rec, dtype=np.int16)

    recs_list: list[np.ndarray] = []
    for i in range(n_rec):
        brel = np.zeros((board_size, board_size), dtype=np.int8)
        brel[sp[i, 0] > 0.5] = 1
        brel[sp[i, 1] > 0.5] = -1
        # Derive next-ply opponent reply within the same game when sequential
        opp_mv = IGNORE_INDEX
        if i + 1 < n_rec and int(gids[i + 1]) == int(gids[i]):
            opp_mv = int(pol_mv[i + 1])
        recs_list.append(
            build_go_record(
                board_size=board_size,
                board_rel=brel,
                to_move=1 if int(plies[i]) % 2 == 0 else -1,
                komi=komi,
                ply=int(plies[i]),
                game_id=int(gids[i]),
                has_policy=True,
                policy_move=int(pol_mv[i]),
                opp_policy_move=opp_mv,
                win_target=float(win[i]),
                score_target=float(sc[i]),
                ownership_target=own[i],
            )
        )
    all_recs = np.concatenate(recs_list, axis=0) if recs_list else np.empty(0, dtype=make_go_record_dtype(board_size))
    return _write_split_shards(all_recs, out_dir, board_size=board_size, val_frac=val_frac, seed=seed)


_SGF_PROP_RE = re.compile(r"([A-Z]{1,2})\[([^\]]*)\]")


def _parse_sgf_coord(coord: str, board_size: int) -> int:
    c = coord.strip().lower()
    if not c or (board_size == 19 and c == "tt"):
        return board_size * board_size
    if len(c) != 2:
        return board_size * board_size
    col = ord(c[0]) - ord("a")
    row = ord(c[1]) - ord("a")
    if not (0 <= row < board_size and 0 <= col < board_size):
        return board_size * board_size
    return row * board_size + col


def _iter_sgf_texts(paths: str | Path | Sequence[str | Path]) -> Iterator[str]:
    if isinstance(paths, (str, Path)):
        p = Path(paths)
        src_list = sorted(p.rglob("*.sgf")) if p.is_dir() else [p]
    else:
        src_list = [Path(x) for x in paths]
    for fp in src_list:
        raw = fp.read_text(encoding="utf-8", errors="ignore")
        # Split multi-game SGF collections cleanly
        for chunk in re.split(r"(?=\(\s*;)", raw):
            if ";" in chunk:
                yield chunk


def import_sgf_to_mmap(
    sgf_paths: str | Path | Sequence[str | Path],
    out_dir: str | Path,
    *,
    board_size: int = 9,
    default_komi: float = 7.0,
    val_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Import single or multi-game SGF files into zero-copy train/val `go_mmap` shards."""
    adapter = GoBoardAdapter(board_size=board_size, komi=default_komi)
    recs_list: list[np.ndarray] = []
    games_parsed = 0

    for gid, sgf_text in enumerate(_iter_sgf_texts(sgf_paths)):
        props = _SGF_PROP_RE.findall(sgf_text)
        sz = board_size
        komi = default_komi
        moves: list[tuple[int, int]] = []
        for key, val in props:
            if key == "SZ":
                try:
                    sz = int(val.strip())
                except ValueError:
                    pass
            elif key == "KM":
                try:
                    komi = float(val.strip())
                except ValueError:
                    pass
            elif key in ("B", "W"):
                color = 1 if key == "B" else -1
                moves.append((color, _parse_sgf_coord(val, sz)))

        if sz != board_size or not moves:
            continue

        st = adapter.initial_state(komi=komi)
        traj: list[tuple[GoState, int]] = []
        valid_game = True
        for color, act in moves:
            if st.to_move != color:
                st = GoState(
                    board_size=board_size,
                    board=st.board,
                    to_move=color,
                    komi=komi,
                    ko_point=-1,
                    consecutive_passes=st.consecutive_passes,
                    last_move_1=st.last_move_1,
                    last_move_2=st.last_move_2,
                    move_count=st.move_count,
                )
            if not adapter.is_legal(st, act):
                valid_game = False
                break
            traj.append((st, act))
            st = adapter.apply_action(st, act)

        if not valid_game or not traj:
            continue
        games_parsed += 1

        end_black = GoState(board_size=board_size, board=st.board, to_move=1, komi=komi, consecutive_passes=2)
        own_b = adapter.tromp_taylor_ownership(end_black)
        sc_b = float(adapter.terminal_reward(end_black))

        for t, (pos_st, act) in enumerate(traj):
            stm = float(pos_st.to_move)
            sc_rel = sc_b * stm
            win_rel = 1.0 if sc_rel > 1e-6 else (0.0 if sc_rel < -1e-6 else 0.5)
            own_rel = own_b * stm
            opp_act = traj[t + 1][1] if (t + 1 < len(traj)) else IGNORE_INDEX
            brel = (pos_st.board * np.int8(pos_st.to_move)).astype(np.int8)
            recs_list.append(
                build_go_record(
                    board_size=board_size,
                    board_rel=brel,
                    to_move=pos_st.to_move,
                    komi=komi,
                    ko_point=pos_st.ko_point,
                    last_move_1=pos_st.last_move_1,
                    last_move_2=pos_st.last_move_2,
                    consecutive_passes=pos_st.consecutive_passes,
                    ply=pos_st.move_count,
                    game_id=gid,
                    has_policy=True,
                    policy_move=act,
                    opp_policy_move=opp_act,
                    win_target=win_rel,
                    score_target=sc_rel,
                    ownership_target=own_rel,
                )
            )

    all_recs = np.concatenate(recs_list, axis=0) if recs_list else np.empty(0, dtype=make_go_record_dtype(board_size))
    res = _write_split_shards(all_recs, out_dir, board_size=board_size, val_frac=val_frac, seed=seed)
    res["games_parsed"] = games_parsed
    return res


def _iter_quintic_rows(path: Path) -> Iterator[dict[str, Any]]:
    suf = "".join(path.suffixes).lower()
    if suf.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            table = pq.read_table(path)
            for row in table.to_pylist():
                yield row
            return
        except ImportError:
            import pandas as pd  # type: ignore[import-not-found]

            df = pd.read_parquet(path)
            for row in df.to_dict(orient="records"):
                yield row
            return

    opener = gzip.open if suf.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                yield json.loads(s)


def import_quintic_go9x9_to_mmap(
    source_path: str | Path,
    out_dir: str | Path,
    *,
    komi: float = 7.0,
    val_frac: float = 0.15,
    max_records: Optional[int] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Import HuggingFace `quintic/go9x9` JSONL / JSONL.GZ / Parquet rows into `go_mmap` shards.

    Supports flexible column conventions (`board` 9x9 or 81-len list/string, `to_move`,
    `policy`/`policy_target`/`best_move`, `winrate`/`win_target`, `score`/`score_target`,
    `ownership`, `game_id`, `ply`).
    """
    n = 9
    n_pts = 81
    n_act = 82
    recs_list: list[np.ndarray] = []

    for idx, row in enumerate(_iter_quintic_rows(Path(source_path))):
        if max_records is not None and idx >= int(max_records):
            break
        raw_b = row.get("board", row.get("board_rel"))
        if isinstance(raw_b, str):
            chars = raw_b.replace("\n", "").replace(" ", "")
            arr = np.zeros(n_pts, dtype=np.int8)
            for sq, ch in enumerate(chars[:n_pts]):
                if ch in ("X", "B", "1"):
                    arr[sq] = 1
                elif ch in ("O", "W", "2", "-"):
                    arr[sq] = -1
            brel = arr.reshape(n, n)
        else:
            brel = np.asarray(raw_b, dtype=np.int8).reshape(n, n)

        to_move = int(row.get("to_move", 1))
        if "board" in row and "board_rel" not in row and to_move == -1:
            brel = (-brel).astype(np.int8)

        pol_raw = row.get("policy", row.get("policy_target"))
        pol_arr = None if pol_raw is None else np.asarray(pol_raw, dtype=np.float32).reshape(n_act)
        pmv = int(row.get("best_move", row.get("policy_move", IGNORE_INDEX)))
        opp_raw = row.get("opp_policy", row.get("opp_policy_target"))
        opp_arr = None if opp_raw is None else np.asarray(opp_raw, dtype=np.float32).reshape(n_act)
        omv = int(row.get("opp_move", row.get("opp_policy_move", IGNORE_INDEX)))

        win_v = float(row.get("win_target", row.get("winrate", 0.5)))
        sc_v = float(row.get("score_target", row.get("score", row.get("score_mean", 0.0))))
        own_raw = row.get("ownership", row.get("ownership_target"))
        own_arr = None if own_raw is None else np.asarray(own_raw, dtype=np.float32).reshape(n, n)

        gid_raw = row.get("game_id", idx)
        gid = int(gid_raw) if isinstance(gid_raw, (int, np.integer)) else (abs(hash(str(gid_raw))) & 0x7FFFFFFF)
        ply = int(row.get("ply", row.get("move_number", 0)))
        row_komi = float(row.get("komi", komi))

        recs_list.append(
            build_go_record(
                board_size=n,
                board_rel=brel,
                to_move=to_move,
                komi=row_komi,
                ko_point=int(row.get("ko_point", -1)),
                ply=ply,
                game_id=gid,
                has_policy=(pol_arr is not None or pmv >= 0),
                policy_move=pmv,
                opp_policy_move=omv,
                policy_target=pol_arr,
                opp_policy_target=opp_arr,
                win_target=win_v,
                score_target=sc_v,
                ownership_target=own_arr,
            )
        )

    all_recs = np.concatenate(recs_list, axis=0) if recs_list else np.empty(0, dtype=make_go_record_dtype(n))
    return _write_split_shards(all_recs, out_dir, board_size=n, val_frac=val_frac, seed=seed)


def _write_split_shards(
    all_recs: np.ndarray,
    out_dir: str | Path,
    *,
    board_size: int,
    val_frac: float,
    seed: int,
) -> dict[str, Any]:
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    train_r, val_r, split_stats = split_go_records_by_game(
        all_recs, board_size=board_size, val_frac=val_frac, seed=seed, scrub_d4_cross_overlap=True
    )
    train_bin = out_p / f"train_go{board_size}.bin"
    val_bin = out_p / f"val_go{board_size}.bin"
    with GoMmapShardWriter(train_bin, board_size=board_size) as w:
        w.append(train_r)
    with GoMmapShardWriter(val_bin, board_size=board_size) as w:
        w.append(val_r)
    return {
        "board_size": board_size,
        "train_bin": str(train_bin),
        "val_bin": str(val_bin),
        **split_stats,
    }
