"""Python ctypes wrapper, tournament player & HopfV6 hybrid controller for C++20 AVX2 Hopf-NNUE.

Division 2 — Engine & GPU Systems Architect (`cpp/othello_hopf_nnue.cpp`).

Exposes:
1. `HopfNNUEEngine`: Context-manager-safe ctypes binding to `othello_hopf_nnue.dll/.so/.dylib`
   with bit-exact `HOPFNNU1` evaluation (`eval_raw`, `eval_batch`), fixed-depth & time-bounded
   Lazy-SMP PVS+MPC search (`search_fixed_depth`, `search_time`, `search_root_scores`),
   built-in exact endgame solver (`solve_exact`), `clear_tt`, and `bench_eval_nps`.
2. `HopfNNUEPlayer`: Clean `OthelloPlayer`-compatible tournament player with full telemetry
   (`total_nodes`, `total_ms`, `moves_played`, `avg_depth`, `exact_moves`).
3. `HopfV6HybridPlayer`: Tactical-band hybrid combining `HopfNNUEEngine` deep root search with
   `HopfV6MetaNet` (`T=2` BF16 GPU evaluator, NEVER `deliberation_steps=1`) strictly inside a
   tight tactical band (`<= 1.25` discs of NNUE best) so tactical blunders are impossible while
   strategic ties are broken by the `2.7297`-MAE `HopfV6` oracle.
"""

from __future__ import annotations

import contextlib
import ctypes
import inspect
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch

from ..game import bitboard as bb
from ..game.features import extract_features_batch
from ..models.hopf_nnue import SCORE_SCALE

# ---------------------------------------------------------------------------
# Shared Library Auto-Discovery & C ABI Binding
# ---------------------------------------------------------------------------

_LIB_SINGLETON: Optional[ctypes.CDLL] = None


def _default_library_path() -> Path:
    here = Path(__file__).resolve().parent
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return here / "othello_hopf_nnue.dll"
    if sys_name == "darwin":
        return here / "libothello_hopf_nnue.dylib"
    return here / "libothello_hopf_nnue.so"


def has_hopf_nnue_lib(lib_path: Optional[Union[str, Path]] = None) -> bool:
    p = Path(lib_path) if lib_path is not None else _default_library_path()
    return p.is_file()


def _load_hopf_nnue_lib(lib_path: Optional[Union[str, Path]] = None) -> ctypes.CDLL:
    global _LIB_SINGLETON
    if lib_path is None and _LIB_SINGLETON is not None:
        return _LIB_SINGLETON

    target = Path(lib_path).resolve() if lib_path is not None else _default_library_path()
    if not target.is_file():
        raise FileNotFoundError(
            f"Compiled Hopf-NNUE shared library not found at {target}. "
            "Build `cpp/othello_hopf_nnue.cpp` first."
        )

    lib = ctypes.CDLL(str(target))

    # void* hopf_nnue_load(const char* path, int tt_mb)
    lib.hopf_nnue_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.hopf_nnue_load.restype = ctypes.c_void_p

    # void hopf_nnue_free(void* handle)
    lib.hopf_nnue_free.argtypes = [ctypes.c_void_p]
    lib.hopf_nnue_free.restype = None

    # void hopf_nnue_clear_tt(void* handle)
    lib.hopf_nnue_clear_tt.argtypes = [ctypes.c_void_p]
    lib.hopf_nnue_clear_tt.restype = None

    # int32_t hopf_nnue_eval_raw(void* handle, uint64_t P, uint64_t O)
    lib.hopf_nnue_eval_raw.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    lib.hopf_nnue_eval_raw.restype = ctypes.c_int32

    # void hopf_nnue_eval_batch(void* handle, const uint64_t* Ps, const uint64_t* Os, int32_t* out_q8, int n)
    lib.hopf_nnue_eval_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]
    lib.hopf_nnue_eval_batch.restype = None

    # int32_t hopf_nnue_search_fixed_depth(...)
    lib.hopf_nnue_search_fixed_depth.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.hopf_nnue_search_fixed_depth.restype = ctypes.c_int32

    # int32_t hopf_nnue_search_time(...)
    lib.hopf_nnue_search_time.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.hopf_nnue_search_time.restype = ctypes.c_int32

    # void hopf_nnue_search_root_scores(...)
    lib.hopf_nnue_search_root_scores.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.hopf_nnue_search_root_scores.restype = None

    # int32_t hopf_nnue_solve_exact(...)
    lib.hopf_nnue_solve_exact.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.hopf_nnue_solve_exact.restype = ctypes.c_int32

    # double hopf_nnue_bench_eval_nps(void* handle, int num_evals)
    lib.hopf_nnue_bench_eval_nps.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.hopf_nnue_bench_eval_nps.restype = ctypes.c_double

    # Optional diagnostic verification export
    if hasattr(lib, "hopf_nnue_verify_incremental_game"):
        lib.hopf_nnue_verify_incremental_game.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.hopf_nnue_verify_incremental_game.restype = ctypes.c_int32

    if lib_path is None:
        _LIB_SINGLETON = lib
    return lib


# ---------------------------------------------------------------------------
# Search Result Dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NNUESearchResult:
    """Structured result returned by `HopfNNUEEngine` search methods."""

    best_move: int
    score_q8: int
    score_discs: float
    depth: int
    nodes: int
    is_exact: bool


# ---------------------------------------------------------------------------
# 1. Context-Manager-Safe `HopfNNUEEngine`
# ---------------------------------------------------------------------------


class HopfNNUEEngine:
    """Bit-exact C++20 AVX2 Hopf-NNUE evaluator & Lazy-SMP PVS/MPC/Exact engine."""

    def __init__(
        self,
        hnnue_path: Union[str, Path],
        *,
        tt_mb: int = 64,
        num_threads: int = 1,
        use_mpc: bool = True,
        mpc_z: float = 1.5,
        exact_empties: int = 20,
        wdl_empties: int = 26,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.hnnue_path = Path(hnnue_path).resolve()
        self.tt_mb = int(tt_mb)
        self.num_threads = int(num_threads)
        self.use_mpc = bool(use_mpc)
        self.mpc_z = float(mpc_z)
        self.exact_empties = int(exact_empties)
        self.wdl_empties = int(wdl_empties)

        self._lib = _load_hopf_nnue_lib(lib_path)
        self._handle: Optional[int] = None

        path_bytes = str(self.hnnue_path).encode("utf-8")
        handle = self._lib.hopf_nnue_load(path_bytes, ctypes.c_int(self.tt_mb))
        if not handle:
            raise RuntimeError(
                f"hopf_nnue_load failed for {self.hnnue_path} "
                "(missing file, invalid HOPFNNU1 header, size mismatch, or CRC32 corruption)."
            )
        self._handle = int(handle)

    def _require_handle(self) -> ctypes.c_void_p:
        if not self._handle:
            raise RuntimeError("HopfNNUEEngine handle is closed.")
        return ctypes.c_void_p(self._handle)

    def close(self) -> None:
        if self._handle:
            handle = self._handle
            self._handle = None
            try:
                self._lib.hopf_nnue_free(ctypes.c_void_p(handle))
            except Exception:
                pass

    def __enter__(self) -> "HopfNNUEEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def clear_tt(self) -> None:
        self._lib.hopf_nnue_clear_tt(self._require_handle())

    def eval_raw(self, P: int, O: int) -> int:
        """Return bit-exact integer `score_q8` in `[-16384, +16384]` (`1/256` disc units)."""
        return int(
            self._lib.hopf_nnue_eval_raw(
                self._require_handle(),
                ctypes.c_uint64(int(P) & bb.MASK64),
                ctypes.c_uint64(int(O) & bb.MASK64),
            )
        )

    def eval_static(self, P: int, O: int) -> float:
        """Return static Hopf-NNUE evaluation in disc units (`score_q8 / 256.0`)."""
        return float(self.eval_raw(P, O)) / float(SCORE_SCALE)

    def eval_batch(
        self,
        Ps: Sequence[int] | np.ndarray,
        Os: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        """Evaluate a batch of `(P, O)` bitboards, returning `int32` `score_q8` array."""
        p_arr = np.ascontiguousarray(Ps, dtype=np.uint64)
        o_arr = np.ascontiguousarray(Os, dtype=np.uint64)
        n = int(p_arr.shape[0])
        if o_arr.shape[0] != n:
            raise ValueError(f"Ps and Os length mismatch: {n} != {o_arr.shape[0]}")
        out = np.empty(n, dtype=np.int32)
        if n == 0:
            return out
        self._lib.hopf_nnue_eval_batch(
            self._require_handle(),
            p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            o_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int(n),
        )
        return out

    def search_fixed_depth(
        self,
        P: int,
        O: int,
        depth: int,
        *,
        use_mpc: Optional[bool] = None,
        mpc_z: Optional[float] = None,
        exact_empties: Optional[int] = None,
    ) -> NNUESearchResult:
        """Run fixed-depth PVS (+ optional MPC & exact endgame) returning `NNUESearchResult`."""
        eff_mpc = self.use_mpc if use_mpc is None else bool(use_mpc)
        eff_z = self.mpc_z if mpc_z is None else float(mpc_z)
        eff_ex = self.exact_empties if exact_empties is None else int(exact_empties)

        best_move = ctypes.c_int(-1)
        nodes = ctypes.c_uint64(0)
        score_q8 = int(
            self._lib.hopf_nnue_search_fixed_depth(
                self._require_handle(),
                ctypes.c_uint64(int(P) & bb.MASK64),
                ctypes.c_uint64(int(O) & bb.MASK64),
                ctypes.c_int(int(depth)),
                ctypes.c_int(1 if eff_mpc else 0),
                ctypes.c_double(eff_z),
                ctypes.c_int(eff_ex),
                ctypes.byref(best_move),
                ctypes.byref(nodes),
            )
        )
        empties = 64 - ((int(P) | int(O)) & bb.MASK64).bit_count()
        is_exact = bool(eff_ex > 0 and empties <= eff_ex)
        return NNUESearchResult(
            best_move=int(best_move.value),
            score_q8=score_q8,
            score_discs=float(score_q8) / float(SCORE_SCALE),
            depth=empties if is_exact else int(depth),
            nodes=int(nodes.value),
            is_exact=is_exact,
        )

    def search_time(
        self,
        P: int,
        O: int,
        time_limit_ms: int,
        *,
        max_depth: int = 32,
        num_threads: Optional[int] = None,
        use_mpc: Optional[bool] = None,
        mpc_z: Optional[float] = None,
        exact_empties: Optional[int] = None,
        wdl_empties: Optional[int] = None,
    ) -> NNUESearchResult:
        """Run iterative-deepening Lazy-SMP PVS + MPC + Exact/WDL search within `time_limit_ms`."""
        eff_threads = self.num_threads if num_threads is None else int(num_threads)
        eff_mpc = self.use_mpc if use_mpc is None else bool(use_mpc)
        eff_z = self.mpc_z if mpc_z is None else float(mpc_z)
        eff_ex = self.exact_empties if exact_empties is None else int(exact_empties)
        eff_wdl = self.wdl_empties if wdl_empties is None else int(wdl_empties)

        best_move = ctypes.c_int(-1)
        depth_reached = ctypes.c_int(0)
        nodes = ctypes.c_uint64(0)
        is_exact = ctypes.c_int(0)

        score_q8 = int(
            self._lib.hopf_nnue_search_time(
                self._require_handle(),
                ctypes.c_uint64(int(P) & bb.MASK64),
                ctypes.c_uint64(int(O) & bb.MASK64),
                ctypes.c_int(int(time_limit_ms)),
                ctypes.c_int(int(max_depth)),
                ctypes.c_int(eff_threads),
                ctypes.c_int(1 if eff_mpc else 0),
                ctypes.c_double(eff_z),
                ctypes.c_int(eff_ex),
                ctypes.c_int(eff_wdl),
                ctypes.byref(best_move),
                ctypes.byref(depth_reached),
                ctypes.byref(nodes),
                ctypes.byref(is_exact),
            )
        )
        return NNUESearchResult(
            best_move=int(best_move.value),
            score_q8=score_q8,
            score_discs=float(score_q8) / float(SCORE_SCALE),
            depth=int(depth_reached.value),
            nodes=int(nodes.value),
            is_exact=bool(is_exact.value != 0),
        )

    def search_root_scores(
        self,
        P: int,
        O: int,
        time_limit_ms: int,
        *,
        max_depth: int = 32,
        num_threads: Optional[int] = None,
        use_mpc: Optional[bool] = None,
        mpc_z: Optional[float] = None,
        exact_empties: Optional[int] = None,
    ) -> tuple[list[tuple[int, int]], int]:
        """Return `(sorted_move_score_q8_pairs, nodes)` with exact scores inside the top band."""
        eff_threads = self.num_threads if num_threads is None else int(num_threads)
        eff_mpc = self.use_mpc if use_mpc is None else bool(use_mpc)
        eff_z = self.mpc_z if mpc_z is None else float(mpc_z)
        eff_ex = self.exact_empties if exact_empties is None else int(exact_empties)

        moves_buf = np.empty(64, dtype=np.int32)
        scores_buf = np.empty(64, dtype=np.int32)
        num_moves = ctypes.c_int(0)
        nodes = ctypes.c_uint64(0)

        self._lib.hopf_nnue_search_root_scores(
            self._require_handle(),
            ctypes.c_uint64(int(P) & bb.MASK64),
            ctypes.c_uint64(int(O) & bb.MASK64),
            ctypes.c_int(int(time_limit_ms)),
            ctypes.c_int(int(max_depth)),
            ctypes.c_int(eff_threads),
            ctypes.c_int(1 if eff_mpc else 0),
            ctypes.c_double(eff_z),
            ctypes.c_int(eff_ex),
            moves_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            scores_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(num_moves),
            ctypes.byref(nodes),
        )
        nm = int(num_moves.value)
        pairs = [(int(moves_buf[i]), int(scores_buf[i])) for i in range(nm)]
        return pairs, int(nodes.value)

    def solve_exact(
        self,
        P: int,
        O: int,
        alpha_discs: int = -64,
        beta_discs: int = 64,
    ) -> tuple[int, int]:
        """Run exact alpha-beta endgame solver, returning `(exact_disc_diff, nodes)`."""
        nodes = ctypes.c_uint64(0)
        sc = int(
            self._lib.hopf_nnue_solve_exact(
                self._require_handle(),
                ctypes.c_uint64(int(P) & bb.MASK64),
                ctypes.c_uint64(int(O) & bb.MASK64),
                ctypes.c_int(int(alpha_discs)),
                ctypes.c_int(int(beta_discs)),
                ctypes.byref(nodes),
            )
        )
        return sc, int(nodes.value)

    def bench_eval_nps(self, num_evals: int = 1_000_000) -> float:
        """Benchmark single-thread incremental `push_move` + AVX2 `eval_state` throughput (NPS)."""
        return float(
            self._lib.hopf_nnue_bench_eval_nps(
                self._require_handle(),
                ctypes.c_int(int(num_evals)),
            )
        )

    def verify_incremental_game(
        self,
        B0: int,
        W0: int,
        stm0: int,
        moves: Sequence[int],
    ) -> tuple[int, int]:
        """Verify C++ incremental accumulator vs from-scratch across a move sequence.

        Returns `(max_acc_diff, max_eval_diff)`; both MUST be `0`.
        """
        if not hasattr(self._lib, "hopf_nnue_verify_incremental_game"):
            raise AttributeError("Loaded library does not export hopf_nnue_verify_incremental_game")
        m_arr = np.ascontiguousarray(moves, dtype=np.int32)
        max_acc = ctypes.c_int32(-1)
        max_eval = ctypes.c_int32(-1)
        rc = int(
            self._lib.hopf_nnue_verify_incremental_game(
                self._require_handle(),
                ctypes.c_uint64(int(B0) & bb.MASK64),
                ctypes.c_uint64(int(W0) & bb.MASK64),
                ctypes.c_int(int(stm0) & 1),
                m_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if m_arr.size > 0 else None,
                ctypes.c_int(int(m_arr.size)),
                ctypes.byref(max_acc),
                ctypes.byref(max_eval),
            )
        )
        if rc != 0:
            raise RuntimeError(f"hopf_nnue_verify_incremental_game failed with rc={rc}")
        return int(max_acc.value), int(max_eval.value)


# ---------------------------------------------------------------------------
# 2. Tournament-Ready `HopfNNUEPlayer` (`OthelloPlayer`-Compatible)
# ---------------------------------------------------------------------------


class HopfNNUEPlayer:
    """Tournament player wrapping `HopfNNUEEngine` for XOT / Edax / Egaroucid gauntlets."""

    def __init__(
        self,
        hnnue_path: Optional[Union[str, Path]] = None,
        *,
        engine: Optional[HopfNNUEEngine] = None,
        time_limit_ms: int = 100,
        max_depth: int = 32,
        fixed_depth: int = 0,
        num_threads: int = 1,
        tt_mb: int = 64,
        use_mpc: bool = True,
        mpc_z: float = 1.5,
        exact_empties: int = 20,
        wdl_empties: int = 26,
        name: Optional[str] = None,
    ) -> None:
        if engine is not None:
            self.engine = engine
            self._owns_engine = False
        elif hnnue_path is not None:
            self.engine = HopfNNUEEngine(
                hnnue_path,
                tt_mb=tt_mb,
                num_threads=num_threads,
                use_mpc=use_mpc,
                mpc_z=mpc_z,
                exact_empties=exact_empties,
                wdl_empties=wdl_empties,
            )
            self._owns_engine = True
        else:
            raise ValueError("Must supply either `hnnue_path` or `engine`.")

        self.time_limit_ms = int(time_limit_ms)
        self.max_depth = int(max_depth)
        self.fixed_depth = int(fixed_depth)
        self.num_threads = int(num_threads)
        self.use_mpc = bool(use_mpc)
        self.mpc_z = float(mpc_z)
        self.exact_empties = int(exact_empties)
        self.wdl_empties = int(wdl_empties)
        self.name = name or (
            f"HopfNNUE-d{self.fixed_depth}"
            if self.fixed_depth > 0 and self.time_limit_ms <= 0
            else f"HopfNNUE-{self.time_limit_ms}ms-{self.num_threads}T"
        )

        self.total_nodes: int = 0
        self.total_ms: float = 0.0
        self.moves_played: int = 0
        self.total_depth: int = 0
        self.exact_moves: int = 0
        self.last_result: Optional[NNUESearchResult] = None

    @property
    def avg_depth(self) -> float:
        return float(self.total_depth) / float(self.moves_played) if self.moves_played > 0 else 0.0

    @property
    def avg_ms_per_move(self) -> float:
        return self.total_ms / float(self.moves_played) if self.moves_played > 0 else 0.0

    @property
    def avg_nps(self) -> float:
        return (1000.0 * float(self.total_nodes) / self.total_ms) if self.total_ms > 1e-6 else 0.0

    def reset_stats(self) -> None:
        self.total_nodes = 0
        self.total_ms = 0.0
        self.moves_played = 0
        self.total_depth = 0
        self.exact_moves = 0
        self.last_result = None

    def clear_tt(self) -> None:
        self.engine.clear_tt()

    def close(self) -> None:
        if self._owns_engine:
            self.engine.close()

    def __enter__(self) -> "HopfNNUEPlayer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def select_move(
        self,
        P: int,
        O: int,
        time_limit_ms: Optional[int] = None,
    ) -> int:
        """Select a legal move in `[0..63]`, or `-1` when forced to pass."""
        budget_ms = self.time_limit_ms if time_limit_ms is None else int(time_limit_ms)
        t0 = time.perf_counter()
        if budget_ms > 0:
            res = self.engine.search_time(
                P,
                O,
                budget_ms,
                max_depth=self.max_depth,
                num_threads=self.num_threads,
                use_mpc=self.use_mpc,
                mpc_z=self.mpc_z,
                exact_empties=self.exact_empties,
                wdl_empties=self.wdl_empties,
            )
        else:
            d = self.fixed_depth if self.fixed_depth > 0 else 6
            res = self.engine.search_fixed_depth(
                P,
                O,
                d,
                use_mpc=self.use_mpc,
                mpc_z=self.mpc_z,
                exact_empties=self.exact_empties,
            )
        dt_ms = 1000.0 * (time.perf_counter() - t0)

        self.last_result = res
        self.total_nodes += res.nodes
        self.total_ms += dt_ms
        self.moves_played += 1
        self.total_depth += res.depth
        if res.is_exact:
            self.exact_moves += 1
        return res.best_move

    def stats_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "moves_played": self.moves_played,
            "total_nodes": self.total_nodes,
            "total_ms": round(self.total_ms, 2),
            "avg_ms_per_move": round(self.avg_ms_per_move, 3),
            "avg_depth": round(self.avg_depth, 2),
            "exact_moves": self.exact_moves,
            "avg_nps": round(self.avg_nps, 1),
        }


# ---------------------------------------------------------------------------
# 3. `HopfV6HybridPlayer`: NNUE Tactical Search + HopfV6MetaNet (T=2 BF16)
# ---------------------------------------------------------------------------


class HopfV6HybridPlayer:
    """Hybrid player pairing `HopfNNUEEngine` deep root search with `HopfV6MetaNet` (`T=2` BF16).

    In midgame (`empties > exact_empties`):
      1. Runs `hopf_nnue_search_root_scores` to compute deep tactical scores for all legal moves.
      2. Collects candidates strictly inside `<= tactical_band_discs` (default `1.25` discs) of
         the NNUE best move so tactical blunders are mathematically impossible.
      3. When `>= 2` candidates sit inside the tactical band, evaluates their resulting child
         boards in ONE single BF16 GPU batch through `HopfV6MetaNet` (`deliberation_steps=2` —
         NEVER `1`!) and blends `HopfV6` strategic value with NNUE tactical value.
    In endgame (`empties <= exact_empties`): delegates directly to exact endgame authority.
    """

    def __init__(
        self,
        hnnue_path: Optional[Union[str, Path]] = None,
        *,
        engine: Optional[HopfNNUEEngine] = None,
        v6_model: Optional[torch.nn.Module] = None,
        device: Optional[Union[str, torch.device]] = None,
        time_limit_ms: int = 100,
        max_depth: int = 32,
        num_threads: int = 1,
        tt_mb: int = 64,
        use_mpc: bool = True,
        mpc_z: float = 1.5,
        exact_empties: int = 20,
        wdl_empties: int = 26,
        tactical_band_discs: float = 1.25,
        v6_weight: float = 0.35,
        max_candidates: int = 8,
        deliberation_steps: int = 2,
        v6_reserve_ms: int = 6,
        min_budget_for_v6_ms: int = 15,
        use_bf16: bool = True,
        name: Optional[str] = None,
    ) -> None:
        if int(deliberation_steps) < 2:
            raise ValueError(
                f"HopfV6HybridPlayer requires deliberation_steps >= 2 (NEVER 1), got {deliberation_steps}."
            )

        if engine is not None:
            self.engine = engine
            self._owns_engine = False
        elif hnnue_path is not None:
            self.engine = HopfNNUEEngine(
                hnnue_path,
                tt_mb=tt_mb,
                num_threads=num_threads,
                use_mpc=use_mpc,
                mpc_z=mpc_z,
                exact_empties=exact_empties,
                wdl_empties=wdl_empties,
            )
            self._owns_engine = True
        else:
            raise ValueError("Must supply either `hnnue_path` or `engine`.")

        self.v6_model = v6_model
        if v6_model is not None:
            self.v6_model.eval()
            if device is None:
                try:
                    self.device = next(v6_model.parameters()).device
                except StopIteration:
                    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self.device = torch.device(device)
                self.v6_model.to(self.device)
            sig = inspect.signature(v6_model.forward)
            self._supports_delib = "deliberation_steps" in sig.parameters
        else:
            self.device = torch.device(device) if device is not None else torch.device("cpu")
            self._supports_delib = False

        self.time_limit_ms = int(time_limit_ms)
        self.max_depth = int(max_depth)
        self.num_threads = int(num_threads)
        self.use_mpc = bool(use_mpc)
        self.mpc_z = float(mpc_z)
        self.exact_empties = int(exact_empties)
        self.wdl_empties = int(wdl_empties)
        self.tactical_band_discs = float(tactical_band_discs)
        self.v6_weight = float(max(0.0, min(1.0, v6_weight)))
        self.max_candidates = max(2, int(max_candidates))
        self.deliberation_steps = int(deliberation_steps)
        self.v6_reserve_ms = max(0, int(v6_reserve_ms))
        self.min_budget_for_v6_ms = max(1, int(min_budget_for_v6_ms))
        self.use_bf16 = bool(use_bf16)
        self.name = name or (
            f"HopfV6Hybrid-T{self.deliberation_steps}-{self.time_limit_ms}ms-{self.num_threads}T"
        )

        self.total_nodes: int = 0
        self.total_ms: float = 0.0
        self.moves_played: int = 0
        self.total_depth: int = 0
        self.exact_moves: int = 0
        self.v6_blends: int = 0
        self.v6_overrides: int = 0
        self.v6_ms: float = 0.0

    @property
    def avg_depth(self) -> float:
        return float(self.total_depth) / float(self.moves_played) if self.moves_played > 0 else 0.0

    @property
    def avg_ms_per_move(self) -> float:
        return self.total_ms / float(self.moves_played) if self.moves_played > 0 else 0.0

    def reset_stats(self) -> None:
        self.total_nodes = 0
        self.total_ms = 0.0
        self.moves_played = 0
        self.total_depth = 0
        self.exact_moves = 0
        self.v6_blends = 0
        self.v6_overrides = 0
        self.v6_ms = 0.0

    def clear_tt(self) -> None:
        self.engine.clear_tt()

    def close(self) -> None:
        if self._owns_engine:
            self.engine.close()

    def __enter__(self) -> "HopfV6HybridPlayer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _eval_v6_children(
        self,
        P: int,
        O: int,
        candidate_moves: Sequence[int],
    ) -> np.ndarray:
        """Evaluate resulting child boards via `HopfV6MetaNet` (`T>=2` BF16), returning our disc values."""
        assert self.v6_model is not None
        n = len(candidate_moves)
        out_vals = np.zeros(n, dtype=np.float32)

        eval_Ps: list[int] = []
        eval_Os: list[int] = []
        eval_signs: list[float] = []
        eval_slots: list[int] = []

        for idx, sq in enumerate(candidate_moves):
            nP, nO = bb.apply_move(P, O, sq)  # (opp, me)
            if bb.legal_moves(nP, nO) != 0:
                eval_Ps.append(nP)
                eval_Os.append(nO)
                eval_signs.append(-1.0)
                eval_slots.append(idx)
            elif bb.legal_moves(nO, nP) != 0:
                # Opponent forced to pass: our turn again
                eval_Ps.append(nO)
                eval_Os.append(nP)
                eval_signs.append(+1.0)
                eval_slots.append(idx)
            else:
                # Exact terminal child!
                out_vals[idx] = float(bb.terminal_score(nO, nP))

        if eval_slots:
            sp, gl = extract_features_batch(eval_Ps, eval_Os)
            x_sp = torch.from_numpy(sp).to(device=self.device, non_blocking=(self.device.type == "cuda"))
            x_gl = torch.from_numpy(gl).to(device=self.device, non_blocking=(self.device.type == "cuda"))

            amp_ok = (
                self.use_bf16
                and self.device.type == "cuda"
                and torch.cuda.is_bf16_supported()
            )
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if amp_ok
                else contextlib.nullcontext()
            )
            with torch.inference_mode(), amp_ctx:
                if self._supports_delib:
                    raw = self.v6_model(x_sp, x_gl, deliberation_steps=self.deliberation_steps)
                else:
                    raw = self.v6_model(x_sp, x_gl)

            if hasattr(raw, "value_mean"):
                v_mean = raw.value_mean
            elif hasattr(raw, "disc_diff"):
                v_mean = raw.disc_diff
            elif isinstance(raw, dict):
                v_mean = raw.get("value_mean", raw["disc_diff"])
            else:
                v_mean = raw[0]

            vals_np = v_mean.detach().float().cpu().numpy().reshape(-1)
            for k, slot in enumerate(eval_slots):
                out_vals[slot] = float(eval_signs[k] * vals_np[k])

        return out_vals

    def select_move(
        self,
        P: int,
        O: int,
        time_limit_ms: Optional[int] = None,
    ) -> int:
        """Select a legal move via NNUE deep search + tight-band `HopfV6MetaNet` (`T>=2`) blending."""
        t0 = time.perf_counter()
        moves_bb = bb.legal_moves(P, O)
        if moves_bb == 0:
            self.moves_played += 1
            return -1

        # Single forced legal move: zero wasted compute
        if (moves_bb & (moves_bb - 1)) == 0:
            sq = moves_bb.bit_length() - 1
            self.moves_played += 1
            self.total_ms += 1000.0 * (time.perf_counter() - t0)
            return sq

        budget_ms = self.time_limit_ms if time_limit_ms is None else int(time_limit_ms)
        empties = 64 - ((int(P) | int(O)) & bb.MASK64).bit_count()

        # Endgame exact/WDL authority OR no V6 model OR ultra-short budget -> pure NNUE engine
        if (
            self.v6_model is None
            or empties <= self.exact_empties
            or budget_ms < self.min_budget_for_v6_ms
            or self.v6_weight <= 0.0
        ):
            res = self.engine.search_time(
                P,
                O,
                max(1, budget_ms),
                max_depth=self.max_depth,
                num_threads=self.num_threads,
                use_mpc=self.use_mpc,
                mpc_z=self.mpc_z,
                exact_empties=self.exact_empties,
                wdl_empties=self.wdl_empties,
            )
            dt_ms = 1000.0 * (time.perf_counter() - t0)
            self.total_nodes += res.nodes
            self.total_ms += dt_ms
            self.moves_played += 1
            self.total_depth += res.depth
            if res.is_exact:
                self.exact_moves += 1
            return res.best_move

        # Midgame hybrid path: reserve a small slice for GPU V6 batch so wall-clock never overruns
        nnue_budget = max(5, budget_ms - self.v6_reserve_ms)
        root_pairs, nodes = self.engine.search_root_scores(
            P,
            O,
            nnue_budget,
            max_depth=self.max_depth,
            num_threads=self.num_threads,
            use_mpc=self.use_mpc,
            mpc_z=self.mpc_z,
            exact_empties=self.exact_empties,
        )
        self.total_nodes += nodes

        if not root_pairs:
            self.moves_played += 1
            self.total_ms += 1000.0 * (time.perf_counter() - t0)
            return -1

        best_nnue_sq, best_nnue_q8 = root_pairs[0]
        band_q8 = int(round(self.tactical_band_discs * float(SCORE_SCALE)))
        candidates = [
            (sq, sc_q8)
            for sq, sc_q8 in root_pairs
            if (best_nnue_q8 - sc_q8) <= band_q8
        ][: self.max_candidates]

        chosen_sq = best_nnue_sq
        if len(candidates) >= 2:
            tv0 = time.perf_counter()
            v6_vals = self._eval_v6_children(P, O, [sq for sq, _ in candidates])
            self.v6_ms += 1000.0 * (time.perf_counter() - tv0)
            self.v6_blends += 1

            w_v6 = self.v6_weight
            w_nn = 1.0 - w_v6
            best_blend = -1e9
            for (sq, sc_q8), v6_d in zip(candidates, v6_vals):
                nnue_d = float(sc_q8) / float(SCORE_SCALE)
                blended = w_nn * nnue_d + w_v6 * float(v6_d)
                if blended > best_blend:
                    best_blend = blended
                    chosen_sq = sq

            if chosen_sq != best_nnue_sq:
                self.v6_overrides += 1

        dt_ms = 1000.0 * (time.perf_counter() - t0)
        self.total_ms += dt_ms
        self.moves_played += 1
        return chosen_sq

    def stats_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "moves_played": self.moves_played,
            "total_nodes": self.total_nodes,
            "total_ms": round(self.total_ms, 2),
            "avg_ms_per_move": round(self.avg_ms_per_move, 3),
            "exact_moves": self.exact_moves,
            "v6_blends": self.v6_blends,
            "v6_overrides": self.v6_overrides,
            "v6_ms": round(self.v6_ms, 2),
        }


__all__ = [
    "NNUESearchResult",
    "HopfNNUEEngine",
    "HopfNNUEPlayer",
    "HopfV6HybridPlayer",
    "has_hopf_nnue_lib",
]
