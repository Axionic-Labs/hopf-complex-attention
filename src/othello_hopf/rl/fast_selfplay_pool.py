"""Fast C++20 Parallel Multi-Game Self-Play Pool (`FastCppSelfPlayPool`) for `MetaZero-F_BV`.

Zero-copy lockstep super-batch bridge connecting up to 256 concurrent C++20 SVoI-F_BV
Othello games (running across a persistent worker thread pool with a shared cross-game
262K-slot 8-way D4-canonical Zobrist transposition cache, Playout-Cap Randomization,
Gumbel-Top-k Sequential Halving, Forced Playouts + Policy Target Pruning, per-game
subtree reuse, and championship exact endgame solving) directly to ONE contiguous GPU
forward pass (`M <= 2048` leaves/wave) via pinned host buffers + optional `CUDAGraph`.

Includes `build_selfplay_pool_cpp()` for one-command Windows/Linux compilation and an
automatic pure-Python fallback if the compiled library is absent.
"""

from __future__ import annotations

import ctypes
import inspect
import math
import os
import platform
import random
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn

from ..bench.cuda_graph_runner import CudaGraphEvaluator
from ..game import bitboard as bb
from ..game.features import GLOBAL_FEATURES, SPATIAL_CHANNELS, extract_features_batch
from ..search.fast_hybrid_search import _PackedSearchModule, _pack_outputs_on_device
from ..search.mcts import PASS_ACTION

try:
    from ..kernels.triton_hopf_v5 import optimize_hopf_v5_for_inference
except Exception:  # pragma: no cover - optional Triton optimizer
    optimize_hopf_v5_for_inference = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 1. ABI Struct & Zero-Copy Structured NumPy Dtype (`MetaZeroSample`, 312 B)
# ---------------------------------------------------------------------------

class MetaZeroSampleC(ctypes.Structure):
    """Exact C ABI layout matching `metazero::MetaZeroSample` (`sizeof == 312`)."""

    _fields_ = [
        ("P", ctypes.c_uint64),
        ("O", ctypes.c_uint64),
        ("exact_final_disc", ctypes.c_float),
        ("search_disc", ctypes.c_float),
        ("search_std", ctypes.c_float),
        ("root_prior_disc", ctypes.c_float),
        ("surprise", ctypes.c_float),
        ("pi_improved", ctypes.c_float * 65),
        ("best_move", ctypes.c_int16),
        ("opp_reply_move", ctypes.c_int16),
        ("has_full_policy", ctypes.c_uint8),
        ("is_novel_fork", ctypes.c_uint8),
        ("ply", ctypes.c_uint8),
        ("pad0", ctypes.c_uint8),
        ("game_id", ctypes.c_int32),
        ("pad1", ctypes.c_int32),
    ]


assert ctypes.sizeof(MetaZeroSampleC) == 312, (
    f"Expected MetaZeroSampleC size 312, got {ctypes.sizeof(MetaZeroSampleC)}"
)

METAZERO_SAMPLE_DTYPE = np.dtype(
    [
        ("P", "<u8"),
        ("O", "<u8"),
        ("exact_final_disc", "<f4"),
        ("search_disc", "<f4"),
        ("search_std", "<f4"),
        ("root_prior_disc", "<f4"),
        ("surprise", "<f4"),
        ("pi_improved", "<f4", (65,)),
        ("best_move", "<i2"),
        ("opp_reply_move", "<i2"),
        ("has_full_policy", "<u1"),
        ("is_novel_fork", "<u1"),
        ("ply", "<u1"),
        ("pad0", "<u1"),
        ("game_id", "<i4"),
        ("pad1", "<i4"),
    ],
    align=False,
)
assert METAZERO_SAMPLE_DTYPE.itemsize == 312


# ---------------------------------------------------------------------------
# 2. Cross-Platform C++20 Builder & Shared Library Loader
# ---------------------------------------------------------------------------

def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_lib_name() -> str:
    sysname = platform.system().lower()
    if sysname == "windows":
        return "othello_selfplay_pool.dll"
    if sysname == "darwin":
        return "libothello_selfplay_pool.dylib"
    return "libothello_selfplay_pool.so"


def build_selfplay_pool_cpp(force: bool = False) -> Path:
    """Compile `cpp/othello_selfplay_pool.cpp` into `src/othello_hopf/rl/` and `cpp/`."""
    root = _repo_root()
    src = root / "cpp" / "othello_selfplay_pool.cpp"
    if not src.exists():
        raise FileNotFoundError(f"Missing C++20 source file: {src}")

    lib_name = _default_lib_name()
    rl_out = Path(__file__).resolve().parent / lib_name
    cpp_out = root / "cpp" / lib_name

    if not force and rl_out.exists() and rl_out.stat().st_mtime >= src.stat().st_mtime:
        return rl_out

    system = platform.system().lower()
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx:
        cmd = [
            cxx,
            "-std=c++20",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-shared",
            str(src),
            "-o",
            str(cpp_out),
        ]
        if system != "windows":
            cmd.insert(5, "-fPIC")
            cmd.append("-pthread")
        else:
            cmd.extend(["-static", "-static-libgcc", "-static-libstdc++"])
    elif system == "windows" and shutil.which("cl"):
        cmd = ["cl", "/std:c++20", "/O2", "/LD", str(src), f"/Fe:{cpp_out}"]
    else:
        raise RuntimeError("No C++20 compiler found (tried g++, clang++, cl).")

    subprocess.run(cmd, check=True)
    rl_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cpp_out, rl_out)
    return rl_out


def _bind_pool_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_f = ctypes.c_float
    c_u8 = ctypes.c_uint8
    c_i32 = ctypes.c_int32
    c_u64 = ctypes.c_uint64
    c_fp = ctypes.POINTER(ctypes.c_float)
    c_ip = ctypes.POINTER(ctypes.c_int)
    c_u64p = ctypes.POINTER(ctypes.c_uint64)

    lib.pool_sample_struct_size.argtypes = []
    lib.pool_sample_struct_size.restype = c_i

    lib.pool_create.argtypes = [c_i, c_i, c_i, c_u64]
    lib.pool_create.restype = c_vp

    lib.pool_destroy.argtypes = [c_vp]
    lib.pool_destroy.restype = None

    lib.pool_configure.argtypes = [
        c_vp,
        c_f,  # full_search_prob
        c_i,  # full_sims
        c_i,  # fast_sims
        c_i,  # gumbel_top_k
        c_i,  # exact_endgame_empties
        c_i,  # exact_leaf_empties
        c_f,  # c_puct
        c_f,  # fpu_reduction
        c_f,  # score_weight
        c_f,  # virtual_loss
        c_f,  # dirichlet_alpha
        c_f,  # dirichlet_eps
        c_f,  # f_bv_beta
        c_f,  # voi_weight
        c_f,  # voi_stop_thresh
        c_f,  # forced_playout_k
        c_f,  # temp_high
        c_i,  # temp_drop_ply
        c_i,  # use_shared_tt
        c_i,  # auto_reset
    ]
    lib.pool_configure.restype = None

    lib.pool_reset_game.argtypes = [c_vp, c_i, c_u64, c_u64, c_i32, c_u8]
    lib.pool_reset_game.restype = c_i

    lib.pool_clear_tt.argtypes = [c_vp]
    lib.pool_clear_tt.restype = None

    lib.pool_step_collect.argtypes = [c_vp, c_fp, c_fp, c_i]
    lib.pool_step_collect.restype = c_i

    if hasattr(lib, "pool_collect_superbatch"):
        lib.pool_collect_superbatch.argtypes = [c_vp, c_fp, c_fp, c_i]
        lib.pool_collect_superbatch.restype = c_i

    lib.pool_step_apply.argtypes = [c_vp, c_fp, c_i]
    lib.pool_step_apply.restype = c_i

    lib.pool_pop_completed_samples.argtypes = [c_vp, c_vp, c_i]
    lib.pool_pop_completed_samples.restype = c_i

    lib.pool_pending_samples_count.argtypes = [c_vp]
    lib.pool_pending_samples_count.restype = c_i

    lib.pool_get_finished_slots.argtypes = [c_vp, c_ip, c_i]
    lib.pool_get_finished_slots.restype = c_i

    lib.pool_get_stats.argtypes = [c_vp, c_u64p]
    lib.pool_get_stats.restype = None

    if hasattr(lib, "pool_get_extra_stats"):
        lib.pool_get_extra_stats.argtypes = [c_vp, c_u64p]
        lib.pool_get_extra_stats.restype = None

    sz = int(lib.pool_sample_struct_size())
    if sz != ctypes.sizeof(MetaZeroSampleC):
        raise RuntimeError(
            f"ABI mismatch: C++ sizeof(MetaZeroSample)={sz} != Python {ctypes.sizeof(MetaZeroSampleC)}"
        )
    return lib


def _load_pool_lib() -> Optional[ctypes.CDLL]:
    lib_name = _default_lib_name()
    candidates = [
        Path(__file__).resolve().parent / lib_name,
        _repo_root() / "cpp" / lib_name,
    ]
    for path in candidates:
        if path.exists():
            try:
                return _bind_pool_lib(ctypes.CDLL(str(path)))
            except OSError:
                continue
    return None


_POOL_LIB: Optional[ctypes.CDLL] = _load_pool_lib()


def has_cpp_selfplay_pool() -> bool:
    """Return True if the compiled C++20 `othello_selfplay_pool` library is loaded."""
    return _POOL_LIB is not None


def reload_cpp_selfplay_pool() -> bool:
    """Reload the compiled C++20 `othello_selfplay_pool` library."""
    global _POOL_LIB
    _POOL_LIB = _load_pool_lib()
    return _POOL_LIB is not None


# ---------------------------------------------------------------------------
# 3. Pool Configuration
# ---------------------------------------------------------------------------

@dataclass
class SelfPlayPoolConfig:
    """Configuration for `FastCppSelfPlayPool` (MetaZero-F_BV parallel RL)."""

    num_games: int = 64
    num_threads: int = 0  # 0 = auto (min(12, cpu_count))
    max_leaves_per_game: int = 16
    max_batch: int = 1024

    # Playout-Cap Randomization (Gumbel-SVoI Fast vs Full Forced-Playout SVoI-F_BV)
    full_search_prob: float = 0.25
    full_sims: int = 256
    fast_sims: int = 32
    gumbel_top_k: int = 16

    # Championship C++20 Exact Endgame Handoff (0 = full playout to terminal)
    exact_endgame_empties: int = 16
    exact_leaf_empties: int = 10

    # SVoI-F_BV Search Hyperparameters
    c_puct: float = 1.5
    fpu_reduction: float = 0.25
    score_weight: float = 0.12
    virtual_loss: float = 1.0
    dirichlet_alpha: float = 0.30
    dirichlet_eps: float = 0.25
    f_bv_beta: float = 2.5
    voi_weight: float = 0.30
    voi_stop_thresh: float = 0.0
    forced_playout_k: float = 2.0

    # Early-ply temperature schedule:
    # Sharper defaults (`temp_high=0.85, temp_drop_ply=8`) prevent exploratory blunder noise
    # from inflating raw `exact_final_disc` variance and drifting value calibration (L17 MAE)
    # on primary self-play ranks; dedicated exploiter ranks (e.g. rank 3 in 4-GPU DDP)
    # explicitly override to higher exploration (`temp_high=1.10, temp_drop_ply=14, dirichlet_eps=0.35`).
    temp_high: float = 0.85
    temp_drop_ply: int = 8

    # Shared Cross-Game D4 Transposition Cache & Slot Auto-Reset
    use_shared_tt: bool = True
    auto_reset: bool = True
    seed: int = 20261229


# ---------------------------------------------------------------------------
# 4. Automatic Pure-Python Fallback (When Compiled Binary Is Missing)
# ---------------------------------------------------------------------------

class _PurePythonSelfPlayPool:
    """Minimal deterministic pure-Python fallback implementing the exact same pool API."""

    def __init__(self, cfg: SelfPlayPoolConfig) -> None:
        self.cfg = cfg
        self._rng = random.Random(cfg.seed)
        self._next_gid = 1
        self._slots: list[dict[str, Any]] = []
        for s in range(cfg.num_games):
            self._slots.append(
                {
                    "P": bb.INITIAL_P,
                    "O": bb.INITIAL_O,
                    "side": 1,
                    "game_id": self._next_gid,
                    "ply": 0,
                    "is_novel_fork": 0,
                    "history": [],
                    "finished": False,
                }
            )
            self._next_gid += 1
        self._pending_slots: list[int] = []
        self._completed: list[np.void] = []
        self._stats = {
            "games_completed": 0,
            "samples_emitted": 0,
            "tt_hits": 0,
            "tt_probes": 0,
            "gpu_waves": 0,
            "exact_solves": 0,
            "total_sims": 0,
            "pruned_edges": 0,
            "reused_visits": 0,
            "full_mode_moves": 0,
            "fast_mode_moves": 0,
            "voi_early_stops": 0,
        }

    def configure(self, cfg: SelfPlayPoolConfig) -> None:
        self.cfg = cfg

    def reset_game(self, slot: int, P: int, O: int, game_id: int = -1, is_novel_fork: bool = False) -> int:
        if slot < 0 or slot >= len(self._slots):
            return -1
        gid = self._next_gid if game_id < 0 else int(game_id)
        if gid >= self._next_gid:
            self._next_gid = gid + 1
        self._slots[slot] = {
            "P": int(P) & bb.MASK64,
            "O": int(O) & bb.MASK64,
            "side": 1,
            "game_id": gid,
            "ply": 0,
            "is_novel_fork": 1 if is_novel_fork else 0,
            "history": [],
            "finished": False,
        }
        return 0

    def clear_tt(self) -> None:
        pass

    def _finish_slot(self, s: dict[str, Any], exact_diff_stm: int) -> None:
        black_diff = s["side"] * exact_diff_stm
        arr = np.zeros(len(s["history"]), dtype=METAZERO_SAMPLE_DTYPE)
        for idx, (rec, side_sign) in enumerate(s["history"]):
            rec["exact_final_disc"] = float(side_sign * black_diff)
            arr[idx] = rec
        for idx in range(len(arr)):
            self._completed.append(arr[idx])
        self._stats["games_completed"] += 1
        self._stats["samples_emitted"] += len(arr)
        s["history"].clear()
        if self.cfg.auto_reset:
            gid = self._next_gid
            self._next_gid += 1
            s.update(
                {
                    "P": bb.INITIAL_P,
                    "O": bb.INITIAL_O,
                    "side": 1,
                    "game_id": gid,
                    "ply": 0,
                    "is_novel_fork": 0,
                    "finished": False,
                }
            )
        else:
            s["finished"] = True

    def step_collect(self, sp_buf: np.ndarray, gl_buf: np.ndarray, max_batch: int) -> int:
        self._pending_slots.clear()
        boards: list[tuple[int, int]] = []
        for idx, s in enumerate(self._slots):
            if s["finished"]:
                continue
            while not s["finished"]:
                lm = bb.legal_moves(s["P"], s["O"])
                if lm == 0:
                    if bb.legal_moves(s["O"], s["P"]) == 0:
                        self._finish_slot(s, bb.terminal_score(s["P"], s["O"]))
                        continue
                    if s["history"]:
                        s["history"][-1][0]["opp_reply_move"] = PASS_ACTION
                    s["P"], s["O"] = s["O"], s["P"]
                    s["side"] = -s["side"]
                    s["ply"] += 1
                    continue
                if len(boards) < max_batch:
                    self._pending_slots.append(idx)
                    boards.append((s["P"], s["O"]))
                break
            if len(boards) >= max_batch:
                break
        if not boards:
            return 0
        ps = np.array([b[0] for b in boards], dtype=np.uint64)
        os_ = np.array([b[1] for b in boards], dtype=np.uint64)
        sp_np, gl_np = extract_features_batch(ps, os_)
        M = len(boards)
        sp_buf[:M] = sp_np
        gl_buf[:M] = gl_np
        self._stats["gpu_waves"] += 1
        return M

    def step_apply(self, packed_M_69: np.ndarray, M: int) -> int:
        for i, slot_idx in enumerate(self._pending_slots[:M]):
            s = self._slots[slot_idx]
            row = packed_M_69[i]
            disc = float(row[0])
            pol_logits = row[4:69]
            moves = bb.legal_moves_list(s["P"], s["O"])
            if not moves:
                continue
            lg = np.array([pol_logits[sq] for sq in moves], dtype=np.float64)
            lg -= lg.max()
            pr = np.exp(lg)
            pr /= pr.sum()
            is_full = self._rng.random() < self.cfg.full_search_prob
            if is_full:
                self._stats["full_mode_moves"] += 1
            else:
                self._stats["fast_mode_moves"] += 1
            chosen = moves[int(np.argmax(pr))]
            rec = np.zeros(1, dtype=METAZERO_SAMPLE_DTYPE)[0]
            rec["P"] = s["P"]
            rec["O"] = s["O"]
            rec["search_disc"] = disc
            rec["search_std"] = 0.3
            rec["root_prior_disc"] = disc
            rec["surprise"] = 0.0
            for sq, p_val in zip(moves, pr):
                rec["pi_improved"][sq] = float(p_val)
            rec["best_move"] = int(chosen)
            rec["opp_reply_move"] = -1
            rec["has_full_policy"] = 1 if is_full else 0
            rec["is_novel_fork"] = s["is_novel_fork"]
            rec["ply"] = s["ply"]
            rec["game_id"] = s["game_id"]
            if s["history"] and s["history"][-1][0]["opp_reply_move"] == -1:
                s["history"][-1][0]["opp_reply_move"] = int(chosen)
            s["history"].append((rec, s["side"]))
            s["P"], s["O"] = bb.apply_move(s["P"], s["O"], chosen)
            s["side"] = -s["side"]
            s["ply"] += 1
            self._stats["total_sims"] += 1
        self._pending_slots.clear()
        return sum(1 for s in self._slots if not s["finished"])

    def pop_completed_samples(self, max_samples: int) -> np.ndarray:
        n = min(max_samples, len(self._completed))
        if n <= 0:
            return np.empty(0, dtype=METAZERO_SAMPLE_DTYPE)
        out = np.array(self._completed[:n], dtype=METAZERO_SAMPLE_DTYPE)
        del self._completed[:n]
        return out

    def pending_samples_count(self) -> int:
        return len(self._completed)

    def get_finished_slots(self) -> list[int]:
        return [i for i, s in enumerate(self._slots) if s["finished"]]

    def get_stats(self) -> dict[str, int | float]:
        d = dict(self._stats)
        d["tt_hit_rate"] = 0.0
        d["effective_sims_per_game"] = float(d["total_sims"]) / float(max(1, d["games_completed"]))
        return d


# ---------------------------------------------------------------------------
# 5. Main Wrapper: `FastCppSelfPlayPool`
# ---------------------------------------------------------------------------

class _FastInferenceMetaWrapper(nn.Module):
    """Accelerates `HopfV6MetaNet` inside `FastCppSelfPlayPool` via L/2 early-exit or T=1 fast pass."""

    def __init__(
        self,
        model: nn.Module,
        *,
        use_adaptive_exit: bool = False,
        exit_std_thresh: float = 1.8,
        adaptive_delib_steps: int = 1,
    ) -> None:
        super().__init__()
        self.model = model
        self._has_adaptive = callable(getattr(model, "forward_adaptive", None))
        self._accepts_delib = "deliberation_steps" in inspect.signature(model.forward).parameters
        self.use_adaptive_exit = bool(use_adaptive_exit and self._has_adaptive)
        self.exit_std_thresh = float(exit_std_thresh)
        self.adaptive_delib_steps = int(max(1, adaptive_delib_steps))
        self.total_boards: int = 0
        self.early_exit_boards: int = 0

    def forward(self, x_spatial: torch.Tensor, x_global: torch.Tensor) -> Any:
        self.total_boards += int(x_spatial.shape[0])
        if self.use_adaptive_exit:
            out = self.model.forward_adaptive(
                x_spatial,
                x_global,
                exit_std_thresh=self.exit_std_thresh,
                critical_window=(-4.0, 4.0),
                window_z=2.0,
                max_deliberation_steps=self.adaptive_delib_steps,
            )
            em = getattr(out, "early_exit_mask", None)
            if em is not None:
                self.early_exit_boards += int(em.sum().item())
            return out
        # Always preserve the model's exact trained `train_deliberation_steps` (e.g. T=2)!
        return self.model(x_spatial, x_global)


class FastCppSelfPlayPool:
    """High-throughput C++20 parallel self-play pool for `MetaZero-F_BV`."""

    def __init__(
        self,
        config: Optional[SelfPlayPoolConfig] = None,
        *,
        pin_memory: Optional[bool] = None,
        allow_python_fallback: bool = True,
    ) -> None:
        self.cfg = config or SelfPlayPoolConfig()
        self.num_games = int(self.cfg.num_games)
        self.max_batch = int(max(1, self.cfg.max_batch))
        self.num_threads = (
            min(12, max(1, os.cpu_count() or 1))
            if int(self.cfg.num_threads) <= 0
            else int(self.cfg.num_threads)
        )

        self._lib = _POOL_LIB
        self._handle: Optional[int] = None
        self._py_fallback: Optional[_PurePythonSelfPlayPool] = None

        if self._lib is not None:
            self._handle = self._lib.pool_create(
                int(self.num_games),
                int(self.num_threads),
                int(self.cfg.max_leaves_per_game),
                ctypes.c_uint64(int(self.cfg.seed) & 0xFFFFFFFFFFFFFFFF),
            )
            self._sync_config()
        elif allow_python_fallback:
            self._py_fallback = _PurePythonSelfPlayPool(self.cfg)
        else:
            raise RuntimeError(
                "Compiled `othello_selfplay_pool` library not found. "
                "Call `build_selfplay_pool_cpp()` first."
            )

        use_pin = bool(torch.cuda.is_available()) if pin_memory is None else bool(pin_memory)
        self._pin_sp = torch.empty(
            (self.max_batch, SPATIAL_CHANNELS, 8, 8), dtype=torch.float32, pin_memory=use_pin
        )
        self._pin_gl = torch.empty(
            (self.max_batch, GLOBAL_FEATURES), dtype=torch.float32, pin_memory=use_pin
        )
        self._pin_out = torch.empty(
            (self.max_batch, 69), dtype=torch.float32, pin_memory=use_pin
        )
        self._sp_np = self._pin_sp.numpy()
        self._gl_np = self._pin_gl.numpy()
        self._out_np = self._pin_out.numpy()
        self._stats_buf = np.zeros((8,), dtype=np.uint64)
        self._extra_buf = np.zeros((4,), dtype=np.uint64)
        self._finished_buf = np.zeros((max(1, self.num_games),), dtype=np.int32)

    @property
    def is_cpp(self) -> bool:
        return self._handle is not None and self._lib is not None

    def close(self) -> None:
        if self._handle is not None and self._lib is not None:
            self._lib.pool_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "FastCppSelfPlayPool":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _sync_config(self) -> None:
        if self._handle is None or self._lib is None:
            if self._py_fallback is not None:
                self._py_fallback.configure(self.cfg)
            return
        c = self.cfg
        self._lib.pool_configure(
            self._handle,
            float(c.full_search_prob),
            int(c.full_sims),
            int(c.fast_sims),
            int(c.gumbel_top_k),
            int(c.exact_endgame_empties),
            int(c.exact_leaf_empties),
            float(c.c_puct),
            float(c.fpu_reduction),
            float(c.score_weight),
            float(c.virtual_loss),
            float(c.dirichlet_alpha),
            float(c.dirichlet_eps),
            float(c.f_bv_beta),
            float(c.voi_weight),
            float(c.voi_stop_thresh),
            float(c.forced_playout_k),
            float(c.temp_high),
            int(c.temp_drop_ply),
            1 if c.use_shared_tt else 0,
            1 if c.auto_reset else 0,
        )

    def configure(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            if not hasattr(self.cfg, k):
                raise AttributeError(f"Unknown SelfPlayPoolConfig field: {k}")
            setattr(self.cfg, k, v)
        self._sync_config()

    def reset_game(
        self,
        slot: int,
        P: int,
        O: int,
        game_id: int = -1,
        is_novel_fork: bool = False,
    ) -> int:
        """Seed `slot` with any legal board `(P, O)` (XOT opening or Go-Explore fork)."""
        if self._handle is not None and self._lib is not None:
            rc = int(
                self._lib.pool_reset_game(
                    self._handle,
                    int(slot),
                    ctypes.c_uint64(int(P) & bb.MASK64),
                    ctypes.c_uint64(int(O) & bb.MASK64),
                    ctypes.c_int32(int(game_id)),
                    ctypes.c_uint8(1 if is_novel_fork else 0),
                )
            )
            if rc != 0:
                raise ValueError(f"pool_reset_game failed for slot={slot} (rc={rc})")
            return rc
        assert self._py_fallback is not None
        return self._py_fallback.reset_game(slot, P, O, game_id=game_id, is_novel_fork=is_novel_fork)

    def clear_tt(self) -> None:
        """Clear both the shared cross-game D4 NN cache and all worker exact endgame TTs."""
        if self._handle is not None and self._lib is not None:
            self._lib.pool_clear_tt(self._handle)
        elif self._py_fallback is not None:
            self._py_fallback.clear_tt()

    def step_collect(self, max_batch: Optional[int] = None) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Collect up to `max_batch` uncached NN leaves across all active games in parallel."""
        mb = self.max_batch if max_batch is None else min(int(max_batch), self.max_batch)
        if self._handle is not None and self._lib is not None:
            M = int(
                self._lib.pool_step_collect(
                    self._handle,
                    self._sp_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self._gl_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    int(mb),
                )
            )
            return self._pin_sp[:M], self._pin_gl[:M], M
        assert self._py_fallback is not None
        M = self._py_fallback.step_collect(self._sp_np, self._gl_np, mb)
        return self._pin_sp[:M], self._pin_gl[:M], M

    def step_apply(self, packed_M_69: torch.Tensor | np.ndarray, M: int) -> int:
        """Apply packed `[M, 69]` (`disc, wdl_probs[3], policy_logits[65]`) back into all games."""
        if M <= 0:
            if self._handle is not None and self._lib is not None:
                return int(self._lib.pool_step_apply(self._handle, None, 0))
            assert self._py_fallback is not None
            return self._py_fallback.step_apply(self._out_np[:0], 0)

        if isinstance(packed_M_69, torch.Tensor):
            if packed_M_69.device.type != "cpu" or packed_M_69.dtype != torch.float32:
                self._pin_out[:M].copy_(packed_M_69[:M].float(), non_blocking=False)
                arr = self._out_np[:M]
            elif packed_M_69.data_ptr() == self._pin_out.data_ptr():
                arr = self._out_np[:M]
            else:
                arr = np.ascontiguousarray(packed_M_69[:M].detach().numpy(), dtype=np.float32)
        else:
            arr = np.ascontiguousarray(packed_M_69[:M], dtype=np.float32)

        if self._handle is not None and self._lib is not None:
            rc = int(
                self._lib.pool_step_apply(
                    self._handle,
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    int(M),
                )
            )
            if rc < 0:
                raise RuntimeError(f"pool_step_apply returned error {rc} for M={M}")
            return rc
        assert self._py_fallback is not None
        return self._py_fallback.step_apply(arr, M)

    def pending_samples_count(self) -> int:
        if self._handle is not None and self._lib is not None:
            return int(self._lib.pool_pending_samples_count(self._handle))
        assert self._py_fallback is not None
        return self._py_fallback.pending_samples_count()

    def pop_completed_samples(self, max_samples: int = 8192) -> np.ndarray:
        """Drain up to `max_samples` completed `MetaZeroSample`s into a zero-copy NumPy array."""
        if self._handle is not None and self._lib is not None:
            avail = self.pending_samples_count()
            cap = min(int(max_samples), avail)
            if cap <= 0:
                return np.empty(0, dtype=METAZERO_SAMPLE_DTYPE)
            buf = np.empty(cap, dtype=METAZERO_SAMPLE_DTYPE)
            n = int(
                self._lib.pool_pop_completed_samples(
                    self._handle,
                    ctypes.c_void_p(buf.ctypes.data),
                    int(cap),
                )
            )
            return buf[:n]
        assert self._py_fallback is not None
        return self._py_fallback.pop_completed_samples(max_samples)

    def pop_completed_samples_dict(self, max_samples: int = 8192) -> dict[str, np.ndarray]:
        """Convenience view returning completed samples as separate column NumPy arrays."""
        arr = self.pop_completed_samples(max_samples=max_samples)
        return {
            "P": arr["P"].copy(),
            "O": arr["O"].copy(),
            "exact_final_disc": arr["exact_final_disc"].copy(),
            "search_disc": arr["search_disc"].copy(),
            "search_std": arr["search_std"].copy(),
            "root_prior_disc": arr["root_prior_disc"].copy(),
            "surprise": arr["surprise"].copy(),
            "pi_improved": arr["pi_improved"].copy(),
            "best_move": arr["best_move"].copy(),
            "opp_reply_move": arr["opp_reply_move"].copy(),
            "has_full_policy": arr["has_full_policy"].copy(),
            "is_novel_fork": arr["is_novel_fork"].copy(),
            "ply": arr["ply"].copy(),
            "game_id": arr["game_id"].copy(),
        }

    def get_finished_slots(self) -> list[int]:
        if self._handle is not None and self._lib is not None:
            n = int(
                self._lib.pool_get_finished_slots(
                    self._handle,
                    self._finished_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    len(self._finished_buf),
                )
            )
            return [int(self._finished_buf[i]) for i in range(n)]
        assert self._py_fallback is not None
        return self._py_fallback.get_finished_slots()

    def get_stats(self) -> dict[str, int | float]:
        if self._handle is not None and self._lib is not None:
            self._lib.pool_get_stats(
                self._handle,
                self._stats_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            )
            if hasattr(self._lib, "pool_get_extra_stats"):
                self._lib.pool_get_extra_stats(
                    self._handle,
                    self._extra_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                )
            games = int(self._stats_buf[0])
            tt_hits = int(self._stats_buf[2])
            tt_probes = int(self._stats_buf[3])
            total_sims = int(self._stats_buf[6])
            reused = int(self._extra_buf[0])
            return {
                "games_completed": games,
                "samples_emitted": int(self._stats_buf[1]),
                "tt_hits": tt_hits,
                "tt_probes": tt_probes,
                "tt_hit_rate": float(tt_hits) / float(max(1, tt_probes)),
                "gpu_waves": int(self._stats_buf[4]),
                "exact_solves": int(self._stats_buf[5]),
                "total_sims": total_sims,
                "pruned_edges": int(self._stats_buf[7]),
                "reused_visits": reused,
                "full_mode_moves": int(self._extra_buf[1]),
                "fast_mode_moves": int(self._extra_buf[2]),
                "voi_early_stops": int(self._extra_buf[3]),
                "effective_sims_per_game": float(total_sims) / float(max(1, games)),
            }
        assert self._py_fallback is not None
        return self._py_fallback.get_stats()

    def run_games(
        self,
        model: nn.Module,
        target_games: int,
        *,
        device: str | torch.device = "cpu",
        use_amp: bool = True,
        use_cuda_graph: bool = True,
        use_triton_opt: bool = True,
        use_adaptive_exit: bool = False,
        exit_std_thresh: float = 1.8,
        adaptive_delib_steps: int = 1,
        precapture_graphs: bool = False,
        cuda_graph_buckets: Optional[tuple[int, ...]] = None,
        on_finished_slot: Optional[Callable[[int], Optional[tuple[int, int, int, bool]]]] = None,
        max_waves: int = 200000,
        progress_tag: Optional[str] = None,
        progress_every_sec: float = 60.0,
    ) -> tuple[np.ndarray, dict[str, int | float]]:
        """Run lockstep GPU/CPU self-play until `target_games` complete, returning all samples.

        If `use_adaptive_exit=True` and `model` exposes `forward_adaptive` (`HopfV6MetaNet`),
        routes clear low-uncertainty super-batch leaves through the `L/2` early-exit tap
        (`~1.6x-2.0x` GPU throughput multiplier on large models!).
        """
        dev = torch.device(device)
        is_cuda = dev.type == "cuda"
        model = model.to(dev).eval()

        eval_model: nn.Module = model
        if use_triton_opt and is_cuda and optimize_hopf_v5_for_inference is not None:
            try:
                if model.__class__.__name__.startswith("HopfV5"):
                    eval_model = optimize_hopf_v5_for_inference(model)
            except Exception:
                eval_model = model

        has_adaptive = callable(getattr(eval_model, "forward_adaptive", None))
        eff_adaptive = bool(use_adaptive_exit and has_adaptive)
        meta_wrap: Optional[_FastInferenceMetaWrapper] = None
        if eff_adaptive or ("deliberation_steps" in inspect.signature(eval_model.forward).parameters):
            meta_wrap = _FastInferenceMetaWrapper(
                eval_model,
                use_adaptive_exit=eff_adaptive,
                exit_std_thresh=exit_std_thresh,
                adaptive_delib_steps=adaptive_delib_steps,
            ).to(dev).eval()
            eval_model = meta_wrap

        packed_mod = _PackedSearchModule(eval_model).to(dev).eval()
        amp_dtype = (
            torch.bfloat16
            if (is_cuda and use_amp and torch.cuda.is_bf16_supported())
            else (torch.float16 if (is_cuda and use_amp) else torch.float32)
        )

        cg_eval: Optional[CudaGraphEvaluator] = None
        if is_cuda and use_cuda_graph and not eff_adaptive:
            if cuda_graph_buckets is None:
                cand = [32, 64, 128, 256, 512, 1024, 2048]
                buckets = tuple(sorted({b for b in cand if b <= self.max_batch} | {self.max_batch}))
            else:
                buckets = tuple(sorted(set(int(b) for b in cuda_graph_buckets if b >= 1)))
            try:
                cg_eval = CudaGraphEvaluator(
                    packed_mod,
                    device=dev,
                    buckets=buckets,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                )
            except Exception:
                cg_eval = None

        if precapture_graphs and cg_eval is not None:
            for bkt in cg_eval.buckets:
                cg_eval.capture_bucket(bkt, max_stage=None)
            torch.cuda.synchronize(dev)

        prev_auto_reset = self.cfg.auto_reset
        if on_finished_slot is not None and prev_auto_reset:
            self.configure(auto_reset=False)

        start_games = int(self.get_stats()["games_completed"])
        collected_chunks: list[np.ndarray] = []
        if is_cuda:
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        last_prog_t = t0

        try:
            for wave_idx in range(max_waves):
                # Drain completed samples periodically so the C++ queue stays compact
                if self.pending_samples_count() >= 2048:
                    chunk = self.pop_completed_samples(16384)
                    if len(chunk) > 0:
                        collected_chunks.append(chunk)

                done_games = int(self.get_stats()["games_completed"]) - start_games
                if progress_tag is not None and progress_every_sec > 0.0:
                    now_t = time.perf_counter()
                    if (now_t - last_prog_t) >= progress_every_sec:
                        st_now = self.get_stats()
                        el_now = max(1e-6, now_t - t0)
                        gps = float(done_games) / el_now
                        eta_s = float(max(0, target_games - done_games)) / max(1e-6, gps) if done_games > 0 else -1.0
                        print(
                            f"[mz-pool {progress_tag}] {done_games}/{target_games}g "
                            f"({100.0 * done_games / max(1, target_games):.1f}%) | "
                            f"{gps:.1f} g/s | waves={wave_idx} | "
                            f"TT={st_now.get('tt_hit_rate', 0.0) * 100.0:.1f}% | "
                            f"eta={eta_s:.0f}s",
                            flush=True,
                        )
                        last_prog_t = now_t
                if done_games >= target_games:
                    break

                if on_finished_slot is not None:
                    for sl in self.get_finished_slots():
                        spec = on_finished_slot(sl)
                        if spec is not None:
                            P_s, O_s, gid_s, novel_s = spec
                            self.reset_game(sl, P_s, O_s, game_id=gid_s, is_novel_fork=novel_s)

                sp_t, gl_t, M = self.step_collect()
                if M == 0:
                    if on_finished_slot is not None:
                        refilled = False
                        for sl in self.get_finished_slots():
                            spec = on_finished_slot(sl)
                            if spec is not None:
                                P_s, O_s, gid_s, novel_s = spec
                                self.reset_game(sl, P_s, O_s, game_id=gid_s, is_novel_fork=novel_s)
                                refilled = True
                        if refilled:
                            continue
                    break

                with torch.no_grad():
                    if cg_eval is not None and M <= cg_eval.buckets[-1]:
                        bkt = cg_eval._select_bucket(M)
                        key = (bkt, None)
                        entry = cg_eval._captured.get(key)
                        if entry is None and cg_eval.capture_bucket(bkt, max_stage=None):
                            entry = cg_eval._captured.get(key)
                        if entry is not None:
                            entry.static_sp[:M].copy_(sp_t, non_blocking=True)
                            entry.static_gl[:M].copy_(gl_t, non_blocking=True)
                            if M < entry.last_active_b:
                                entry.static_sp[M : entry.last_active_b].zero_()
                                entry.static_gl[M : entry.last_active_b].zero_()
                            entry.last_active_b = M
                            entry.graph.replay()
                            cg_eval.replay_count += 1
                            self._pin_out[:M].copy_(entry.static_out[:M], non_blocking=False)
                        else:
                            out_dev = cg_eval(sp_t, gl_t)
                            self._pin_out[:M].copy_(out_dev, non_blocking=False)
                    elif is_cuda:
                        sp_dev = sp_t.to(dev, non_blocking=True)
                        gl_dev = gl_t.to(dev, non_blocking=True)
                        with torch.amp.autocast(
                            device_type="cuda",
                            dtype=amp_dtype,
                            enabled=(use_amp and amp_dtype != torch.float32),
                        ):
                            out_dev = packed_mod(sp_dev, gl_dev)
                        self._pin_out[:M].copy_(out_dev, non_blocking=False)
                    else:
                        out_cpu = packed_mod(sp_t, gl_t)
                        self._pin_out[:M].copy_(out_cpu, non_blocking=False)

                self.step_apply(self._pin_out[:M], M)

            # Final drain of completed samples
            while self.pending_samples_count() > 0:
                chunk = self.pop_completed_samples(32768)
                if len(chunk) > 0:
                    collected_chunks.append(chunk)
        finally:
            if on_finished_slot is not None and prev_auto_reset:
                self.configure(auto_reset=True)

        elapsed = max(1e-9, time.perf_counter() - t0)
        samples = (
            np.concatenate(collected_chunks, axis=0)
            if collected_chunks
            else np.empty(0, dtype=METAZERO_SAMPLE_DTYPE)
        )
        stats = self.get_stats()
        delta_games = int(stats["games_completed"]) - start_games
        stats["run_elapsed_sec"] = elapsed
        stats["run_games"] = delta_games
        stats["run_samples"] = int(len(samples))
        stats["games_per_sec"] = float(delta_games) / elapsed
        stats["samples_per_sec"] = float(len(samples)) / elapsed
        if meta_wrap is not None and meta_wrap.total_boards > 0:
            stats["early_exit_rate"] = round(
                float(meta_wrap.early_exit_boards) / float(meta_wrap.total_boards), 4
            )
        else:
            stats["early_exit_rate"] = 0.0
        return samples, stats
