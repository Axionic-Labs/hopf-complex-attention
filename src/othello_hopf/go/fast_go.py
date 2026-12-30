"""Compiled C++20 Go Core & Flat-Arena PUCT-MCTS Wrapper (9x9 & 19x19) with Pure-Python Fallback.

Wraps:
  - ``cpp/go_core.cpp`` -> ``go_core.dll`` / ``libgo_core.so``:
      Incremental 384-bit liberty-bitset Go engine (capture, suicide, simple ko, positional superko),
      exact Tromp-Taylor scoring & ownership (+1 Black, -1 White, 0 dame), and batched strictly
      D4-equivariant 14-channel spatial + 6-scalar global feature extraction.
  - ``cpp/go_tree.cpp`` -> ``go_tree.dll`` / ``libgo_tree.so``:
      Flat-arena virtual-loss batched PUCT-MCTS with KataGo utility backup
      (``u = winrate + score_weight * tanh(score / 20)``), Dirichlet noise, forced playouts,
      LCB root move selection, and leak-free BFS subtree compaction.

Automatically falls back to pure-Python ``GoBoardAdapter`` when compiled libraries are absent.
"""

from __future__ import annotations

import ctypes
import math
import os
import platform
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence, Union

import numpy as np

if TYPE_CHECKING:
    from .board import GoBoardAdapter, GoState


def _get_go_board_types():
    import othello_hopf.core  # noqa: F401 (prevents pre-existing core<->go.board cycle)
    from .board import GoBoardAdapter, GoState

    return GoBoardAdapter, GoState

GO_SPATIAL_CHANNELS: int = 14
GO_GLOBAL_FEATURES: int = 6

_REPO_ROOT = Path(__file__).resolve().parents[3]
_GO_PKG_DIR = Path(__file__).resolve().parent
_CPP_DIR = _REPO_ROOT / "cpp"


def _lib_filename(stem: str) -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return f"{stem}.dll"
    if sys_name == "darwin":
        return f"lib{stem}.dylib"
    return f"lib{stem}.so"


def _add_windows_mingw_dir() -> None:
    if platform.system().lower() == "windows" and hasattr(os, "add_dll_directory"):
        gxx = shutil.which("g++")
        if gxx:
            try:
                os.add_dll_directory(str(Path(gxx).parent))
            except OSError:
                pass


def _find_library(stem: str) -> Optional[Path]:
    fname = _lib_filename(stem)
    for folder in (_GO_PKG_DIR, _CPP_DIR):
        p = folder / fname
        if p.exists():
            return p
    return None


def _load_go_core() -> Optional[ctypes.CDLL]:
    path = _find_library("go_core")
    if path is None:
        return None
    _add_windows_mingw_dir()
    try:
        lib = ctypes.CDLL(str(path))
    except OSError:
        return None

    vp = ctypes.c_void_p
    i8p = ctypes.POINTER(ctypes.c_int8)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    ip = ctypes.POINTER(ctypes.c_int)
    u64p = ctypes.POINTER(ctypes.c_uint64)
    f32p = ctypes.POINTER(ctypes.c_float)

    lib.go_create.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_int]
    lib.go_create.restype = vp

    lib.go_clone.argtypes = [vp]
    lib.go_clone.restype = vp

    lib.go_destroy.argtypes = [vp]
    lib.go_destroy.restype = None

    lib.go_reset.argtypes = [vp, ctypes.c_int, ctypes.c_float, ctypes.c_int]
    lib.go_reset.restype = None

    lib.go_set_from_array.argtypes = [
        vp, i8p, ctypes.c_int, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.go_set_from_array.restype = None

    lib.go_get_board.argtypes = [vp, i8p]
    lib.go_get_board.restype = None

    lib.go_get_meta.argtypes = [vp, ip, ip, ip, ip, ip, ip, u64p]
    lib.go_get_meta.restype = None

    lib.go_is_legal.argtypes = [vp, ctypes.c_int]
    lib.go_is_legal.restype = ctypes.c_int

    lib.go_legal_mask.argtypes = [vp, u8p]
    lib.go_legal_mask.restype = ctypes.c_int

    lib.go_play.argtypes = [vp, ctypes.c_int]
    lib.go_play.restype = ctypes.c_int

    lib.go_is_terminal.argtypes = [vp]
    lib.go_is_terminal.restype = ctypes.c_int

    lib.go_tromp_taylor_score.argtypes = [vp, i8p]
    lib.go_tromp_taylor_score.restype = ctypes.c_float

    lib.go_extract_features.argtypes = [vp, f32p, f32p]
    lib.go_extract_features.restype = None

    lib.go_extract_features_batch.argtypes = [ctypes.POINTER(vp), ctypes.c_int, f32p, f32p]
    lib.go_extract_features_batch.restype = None

    lib.go_random_playout_bench.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, u64p]
    lib.go_random_playout_bench.restype = ctypes.c_double
    return lib


def _load_go_tree() -> Optional[ctypes.CDLL]:
    path = _find_library("go_tree")
    if path is None:
        return None
    _add_windows_mingw_dir()
    try:
        lib = ctypes.CDLL(str(path))
    except OSError:
        return None

    vp = ctypes.c_void_p
    i8p = ctypes.POINTER(ctypes.c_int8)
    ip = ctypes.POINTER(ctypes.c_int)
    u64p = ctypes.POINTER(ctypes.c_uint64)
    f32p = ctypes.POINTER(ctypes.c_float)

    lib.go_tree_create.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_int]
    lib.go_tree_create.restype = vp

    lib.go_tree_destroy.argtypes = [vp]
    lib.go_tree_destroy.restype = None

    lib.go_tree_reset.argtypes = [
        vp, i8p, ctypes.c_int, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.go_tree_reset.restype = None

    lib.go_tree_advance_root.argtypes = [vp, ctypes.c_int]
    lib.go_tree_advance_root.restype = ctypes.c_int

    lib.go_tree_begin_search.argtypes = [
        vp, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_uint64,
    ]
    lib.go_tree_begin_search.restype = ctypes.c_int

    lib.go_tree_collect_wave.argtypes = [vp, f32p, f32p, ctypes.c_int]
    lib.go_tree_collect_wave.restype = ctypes.c_int

    lib.go_tree_apply_wave.argtypes = [vp, f32p, f32p, f32p, ctypes.c_int]
    lib.go_tree_apply_wave.restype = ctypes.c_int

    lib.go_tree_get_result.argtypes = [vp, ip, f32p, f32p, f32p, u64p]
    lib.go_tree_get_result.restype = None
    return lib


_GO_CORE_LIB: Optional[ctypes.CDLL] = _load_go_core()
_GO_TREE_LIB: Optional[ctypes.CDLL] = _load_go_tree()


def has_cpp_go_core() -> bool:
    return _GO_CORE_LIB is not None


def has_cpp_go_tree() -> bool:
    return _GO_TREE_LIB is not None


def reload_cpp_go() -> tuple[bool, bool]:
    global _GO_CORE_LIB, _GO_TREE_LIB
    _GO_CORE_LIB = _load_go_core()
    _GO_TREE_LIB = _load_go_tree()
    return (_GO_CORE_LIB is not None, _GO_TREE_LIB is not None)


def build_go_cpp() -> tuple[Path, Path]:
    """Compile ``cpp/go_core.cpp`` and ``cpp/go_tree.cpp`` for the active platform."""
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("No g++/clang++ compiler found on PATH.")
    sys_name = platform.system().lower()
    outputs: list[Path] = []
    for stem in ("go_core", "go_tree"):
        src = _CPP_DIR / f"{stem}.cpp"
        fname = _lib_filename(stem)
        out_cpp = _CPP_DIR / fname
        out_pkg = _GO_PKG_DIR / fname
        cmd = [cxx, "-std=c++20", "-O3", "-march=native", "-shared", str(src), "-o", str(out_cpp)]
        if sys_name != "windows":
            cmd.insert(4, "-fPIC")
            cmd.append("-pthread")
        else:
            cmd.extend(["-static", "-static-libgcc", "-static-libstdc++"])
        subprocess.run(cmd, check=True)
        shutil.copy2(out_cpp, out_pkg)
        outputs.append(out_cpp)
    reload_cpp_go()
    return outputs[0], outputs[1]


# ---------------------------------------------------------------------------
# Pure-Python 14-ch + 6-global Fallback Feature Extractor (Exact Parity)
# ---------------------------------------------------------------------------

def _extract_features_py(adapter: GoBoardAdapter, state: GoState) -> tuple[np.ndarray, np.ndarray]:
    N = adapter.board_size
    N2 = N * N
    flat = state.board.reshape(-1)
    c = state.to_move
    opp = -c

    sp = np.zeros((GO_SPATIAL_CHANNELS, N2), dtype=np.float32)
    chain_id, chain_colors, chain_stones, chain_libs = adapter._decompose_chains(flat)
    legal_board = adapter._legal_board_mask_for_color(
        flat, c, state.ko_point, chain_id, chain_colors, chain_libs
    )

    sp[0] = (flat == c).astype(np.float32)
    sp[1] = (flat == opp).astype(np.float32)
    sp[2] = (flat == 0).astype(np.float32)
    sp[3] = legal_board.astype(np.float32)

    for cid, (ccol, stones, libs) in enumerate(zip(chain_colors, chain_stones, chain_libs)):
        n_lib = len(libs)
        bucket = 0 if n_lib <= 1 else (1 if n_lib == 2 else 2)
        ch = (4 + bucket) if ccol == c else (7 + bucket)
        sp[ch, stones] = 1.0

    if 0 <= state.last_move_1 < N2:
        sp[10, state.last_move_1] = 1.0
    if 0 <= state.last_move_2 < N2:
        sp[11, state.last_move_2] = 1.0
    if 0 <= state.ko_point < N2:
        sp[12, state.ko_point] = 1.0

    rr, cc = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    denom = 0.5 * float(max(1, N - 1))
    bdist = np.minimum(np.minimum(rr, N - 1 - rr), np.minimum(cc, N - 1 - cc)).astype(np.float32) / denom
    sp[13] = bdist.reshape(-1)

    gl = np.array(
        [
            float(state.move_count) / float(N2),
            float((flat == c).sum()) / float(N2),
            float((flat == opp).sum()) / float(N2),
            1.0 if c == 1 else 0.0,
            float(state.komi) / 10.0,
            1.0 if state.consecutive_passes > 0 else 0.0,
        ],
        dtype=np.float32,
    )
    return sp.reshape(GO_SPATIAL_CHANNELS, N, N), gl


# ---------------------------------------------------------------------------
# FastGoBoard (C++20 Accelerated with Automatic Pure-Python Fallback)
# ---------------------------------------------------------------------------

class FastGoBoard:
    """High-throughput Go board (9x9 & 19x19) backed by ``go_core.dll`` or pure-Python fallback."""

    def __init__(
        self,
        board_size: int = 9,
        komi: float = 7.5,
        use_superko: bool = True,
        *,
        force_python: bool = False,
        _handle: Optional[int] = None,
        _py_state: Optional[GoState] = None,
    ) -> None:
        if board_size < 2 or board_size > 19:
            raise ValueError(f"board_size must be in [2, 19], got {board_size}.")
        self.board_size = int(board_size)
        self.n_pts = self.board_size * self.board_size
        self.pass_action = self.n_pts
        self.komi = float(komi)
        self.use_superko = bool(use_superko)

        self._lib: Optional[ctypes.CDLL] = None if force_python else _GO_CORE_LIB
        self._handle: Optional[int] = None
        self._py_adapter: Optional[GoBoardAdapter] = None
        self._py_state: Optional[GoState] = None

        if self._lib is not None:
            if _handle is not None:
                self._handle = _handle
            else:
                self._handle = int(self._lib.go_create(self.board_size, ctypes.c_float(self.komi), int(self.use_superko)))
        else:
            GoBoardAdapter, _ = _get_go_board_types()
            self._py_adapter = GoBoardAdapter(board_size=self.board_size, komi=self.komi)
            self._py_state = _py_state if _py_state is not None else self._py_adapter.initial_state(self.komi)

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if h is not None and lib is not None:
            try:
                lib.go_destroy(ctypes.c_void_p(h))
            except Exception:
                pass
            self._handle = None

    @property
    def is_cpp(self) -> bool:
        return self._handle is not None

    def clone(self) -> "FastGoBoard":
        if self._lib is not None and self._handle is not None:
            new_h = int(self._lib.go_clone(ctypes.c_void_p(self._handle)))
            return FastGoBoard(
                self.board_size,
                self.komi,
                self.use_superko,
                _handle=new_h,
            )
        assert self._py_state is not None
        return FastGoBoard(
            self.board_size,
            self.komi,
            self.use_superko,
            force_python=True,
            _py_state=self._py_state,
        )

    def reset(self, komi: Optional[float] = None, use_superko: Optional[bool] = None) -> None:
        if komi is not None:
            self.komi = float(komi)
        if use_superko is not None:
            self.use_superko = bool(use_superko)
        if self._lib is not None and self._handle is not None:
            self._lib.go_reset(
                ctypes.c_void_p(self._handle),
                self.board_size,
                ctypes.c_float(self.komi),
                int(self.use_superko),
            )
        else:
            assert self._py_adapter is not None
            self._py_state = self._py_adapter.initial_state(self.komi)

    @classmethod
    def from_go_state(
        cls, state: GoState, use_superko: bool = False, *, force_python: bool = False
    ) -> "FastGoBoard":
        b = cls(
            board_size=state.board_size,
            komi=state.komi,
            use_superko=use_superko,
            force_python=force_python,
        )
        if b._lib is not None and b._handle is not None:
            flat = np.ascontiguousarray(state.board.reshape(-1), dtype=np.int8)
            b._lib.go_set_from_array(
                ctypes.c_void_p(b._handle),
                flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                int(state.to_move),
                ctypes.c_float(state.komi),
                int(state.ko_point),
                int(state.consecutive_passes),
                int(state.last_move_1),
                int(state.last_move_2),
                int(state.move_count),
            )
        else:
            b._py_state = state
        return b

    def _meta(self) -> tuple[int, int, int, int, int, int, int]:
        if self._lib is not None and self._handle is not None:
            tm, ko, ps, l1, l2, pl = (ctypes.c_int(0) for _ in range(6))
            h = ctypes.c_uint64(0)
            self._lib.go_get_meta(
                ctypes.c_void_p(self._handle),
                ctypes.byref(tm),
                ctypes.byref(ko),
                ctypes.byref(ps),
                ctypes.byref(l1),
                ctypes.byref(l2),
                ctypes.byref(pl),
                ctypes.byref(h),
            )
            return tm.value, ko.value, ps.value, l1.value, l2.value, pl.value, int(h.value)
        assert self._py_state is not None
        s = self._py_state
        return s.to_move, s.ko_point, s.consecutive_passes, s.last_move_1, s.last_move_2, s.move_count, 0

    @property
    def to_move(self) -> int:
        return self._meta()[0]

    @property
    def ko_point(self) -> int:
        return self._meta()[1]

    @property
    def consecutive_passes(self) -> int:
        return self._meta()[2]

    @property
    def ply(self) -> int:
        return self._meta()[5]

    @property
    def state_hash(self) -> int:
        return self._meta()[6]

    def board_array(self) -> np.ndarray:
        if self._lib is not None and self._handle is not None:
            buf = np.empty(self.n_pts, dtype=np.int8)
            self._lib.go_get_board(
                ctypes.c_void_p(self._handle),
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            )
            return buf.reshape(self.board_size, self.board_size)
        assert self._py_state is not None
        return self._py_state.board.copy()

    def to_go_state(self) -> "GoState":
        if self._py_state is not None:
            return self._py_state
        _, GoState = _get_go_board_types()
        tm, ko, ps, l1, l2, pl, _ = self._meta()
        return GoState(
            board_size=self.board_size,
            board=self.board_array(),
            to_move=tm,
            komi=self.komi,
            ko_point=ko,
            consecutive_passes=ps,
            last_move_1=l1,
            last_move_2=l2,
            move_count=pl,
        )

    def is_legal(self, action: int) -> bool:
        if self._lib is not None and self._handle is not None:
            return bool(self._lib.go_is_legal(ctypes.c_void_p(self._handle), int(action)))
        assert self._py_adapter is not None and self._py_state is not None
        return self._py_adapter.is_legal(self._py_state, int(action))

    def legal_mask(self) -> np.ndarray:
        if self._lib is not None and self._handle is not None:
            out = np.empty(self.n_pts + 1, dtype=np.uint8)
            self._lib.go_legal_mask(
                ctypes.c_void_p(self._handle),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            return out.astype(np.bool_)
        assert self._py_adapter is not None and self._py_state is not None
        return self._py_adapter.legal_action_mask(self._py_state)

    def play(self, action: int) -> bool:
        if self._lib is not None and self._handle is not None:
            return bool(self._lib.go_play(ctypes.c_void_p(self._handle), int(action)))
        assert self._py_adapter is not None and self._py_state is not None
        if not self._py_adapter.is_legal(self._py_state, int(action)):
            return False
        self._py_state = self._py_adapter.apply_action(self._py_state, int(action))
        return True

    def is_terminal(self) -> bool:
        if self._lib is not None and self._handle is not None:
            return bool(self._lib.go_is_terminal(ctypes.c_void_p(self._handle)))
        assert self._py_adapter is not None and self._py_state is not None
        return self._py_adapter.is_terminal(self._py_state)

    def tromp_taylor_score(self) -> tuple[float, np.ndarray]:
        """Return ``(black_score, ownership_int8_NxN)`` with +1 Black, -1 White, 0 dame."""
        if self._lib is not None and self._handle is not None:
            own = np.empty(self.n_pts, dtype=np.int8)
            sc = float(
                self._lib.go_tromp_taylor_score(
                    ctypes.c_void_p(self._handle),
                    own.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                )
            )
            return sc, own.reshape(self.board_size, self.board_size)
        assert self._py_adapter is not None and self._py_state is not None
        own_rel = self._py_adapter.tromp_taylor_ownership(self._py_state)
        own_abs = (own_rel * float(self._py_state.to_move)).round().astype(np.int8)
        b_score = float(own_abs.sum()) - self.komi
        return b_score, own_abs

    def tromp_taylor_score_relative(self) -> float:
        """Exact Tromp-Taylor score relative to ``to_move``."""
        b_score, _ = self.tromp_taylor_score()
        return b_score if self.to_move == 1 else -b_score

    def extract_features(self) -> tuple[np.ndarray, np.ndarray]:
        """Extract strictly D4-equivariant ``(spatial[14, N, N], global[6])`` float32 features."""
        if self._lib is not None and self._handle is not None:
            sp = np.empty((GO_SPATIAL_CHANNELS, self.board_size, self.board_size), dtype=np.float32)
            gl = np.empty(GO_GLOBAL_FEATURES, dtype=np.float32)
            self._lib.go_extract_features(
                ctypes.c_void_p(self._handle),
                sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                gl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            return sp, gl
        assert self._py_adapter is not None and self._py_state is not None
        return _extract_features_py(self._py_adapter, self._py_state)


def extract_go_features_batch(boards: Sequence[FastGoBoard]) -> tuple[np.ndarray, np.ndarray]:
    """Extract batched contiguous ``float32 [B, 14, N, N]`` + ``[B, 6]`` features."""
    if not boards:
        raise ValueError("boards sequence must be non-empty.")
    B = len(boards)
    N = boards[0].board_size
    sp = np.empty((B, GO_SPATIAL_CHANNELS, N, N), dtype=np.float32)
    gl = np.empty((B, GO_GLOBAL_FEATURES), dtype=np.float32)

    if _GO_CORE_LIB is not None and all(b._handle is not None for b in boards):
        arr = (ctypes.c_void_p * B)(*(ctypes.c_void_p(b._handle) for b in boards))
        _GO_CORE_LIB.go_extract_features_batch(
            arr,
            B,
            sp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            gl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return sp, gl

    for i, b in enumerate(boards):
        sp[i], gl[i] = b.extract_features()
    return sp, gl


def benchmark_go_core_playouts(
    board_size: int = 9, num_games: int = 200, seed: int = 42
) -> dict[str, float]:
    """Measure pure C++20 Go playout throughput (moves/sec and games/sec)."""
    if _GO_CORE_LIB is not None:
        total_moves = ctypes.c_uint64(0)
        dt = float(
            _GO_CORE_LIB.go_random_playout_bench(
                int(board_size), int(num_games), ctypes.c_uint64(seed), ctypes.byref(total_moves)
            )
        )
        m = int(total_moves.value)
        return {
            "backend": 1.0,
            "games": float(num_games),
            "moves": float(m),
            "seconds": dt,
            "moves_per_sec": float(m) / max(1e-9, dt),
            "games_per_sec": float(num_games) / max(1e-9, dt),
        }
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    total_moves_py = 0
    for _ in range(num_games):
        b = FastGoBoard(board_size, 7.5, use_superko=False, force_python=True)
        for _ in range(board_size * board_size * 2):
            if b.is_terminal():
                break
            leg = np.flatnonzero(b.legal_mask()[:-1])
            act = int(rng.choice(leg)) if leg.size > 0 else b.pass_action
            b.play(act)
            total_moves_py += 1
    dt = time.perf_counter() - t0
    return {
        "backend": 0.0,
        "games": float(num_games),
        "moves": float(total_moves_py),
        "seconds": dt,
        "moves_per_sec": float(total_moves_py) / max(1e-9, dt),
        "games_per_sec": float(num_games) / max(1e-9, dt),
    }


# ---------------------------------------------------------------------------
# Flat-Arena C++20 Batched Virtual-Loss PUCT-MCTS Wrapper (`go_tree.dll`)
# ---------------------------------------------------------------------------

@dataclass
class GoSearchConfig:
    num_sims: int = 256
    batch_leaves: int = 16
    c_puct: float = 1.5
    fpu_reduction: float = 0.25
    score_weight: float = 0.15
    virtual_loss: float = 1.0
    dirichlet_alpha: float = 0.0
    dirichlet_eps: float = 0.0
    forced_playout_k: float = 0.0
    lcb_z: float = 2.0
    seed: int = 42


@dataclass
class GoSearchResult:
    best_move: int
    q_value: float
    score_est: float
    policy: np.ndarray  # float32[N^2 + 1]
    sims_done: int
    nn_leaves: int
    nn_waves: int
    terminal_hits: int
    arena_nodes: int
    subtree_reuses: int


def _to_f32_np(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return np.ascontiguousarray(x, dtype=np.float32)
    if hasattr(x, "detach"):
        return np.ascontiguousarray(x.detach().cpu().float().numpy(), dtype=np.float32)
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


class FastGoPUCTSearch:
    """Zero-copy C++20 Flat-Arena PUCT-MCTS engine for 9x9 and 19x19 Go."""

    def __init__(
        self,
        board_size: int = 9,
        komi: float = 7.5,
        use_superko: bool = True,
        max_batch: int = 64,
        *,
        force_python: bool = False,
    ) -> None:
        self.board_size = int(board_size)
        self.n_pts = self.board_size * self.board_size
        self.n_actions = self.n_pts + 1
        self.komi = float(komi)
        self.use_superko = bool(use_superko)
        self.max_batch = int(max(1, max_batch))

        self._lib: Optional[ctypes.CDLL] = None if force_python else _GO_TREE_LIB
        self._handle: Optional[int] = None
        if self._lib is not None:
            self._handle = int(
                self._lib.go_tree_create(self.board_size, ctypes.c_float(self.komi), int(self.use_superko))
            )

        # Pre-allocated contiguous zero-copy wave buffers
        self._spatial_buf = np.empty(
            (self.max_batch, GO_SPATIAL_CHANNELS, self.board_size, self.board_size), dtype=np.float32
        )
        self._global_buf = np.empty((self.max_batch, GO_GLOBAL_FEATURES), dtype=np.float32)
        self._policy_out = np.empty(self.n_actions, dtype=np.float32)
        self._stats_out = np.empty(6, dtype=np.uint64)

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if h is not None and lib is not None:
            try:
                lib.go_tree_destroy(ctypes.c_void_p(h))
            except Exception:
                pass
            self._handle = None

    @property
    def is_cpp(self) -> bool:
        return self._handle is not None

    def reset(self, board: Optional[Union[FastGoBoard, GoState]] = None) -> None:
        if self._lib is None or self._handle is None:
            return
        if board is None:
            self._lib.go_tree_reset(
                ctypes.c_void_p(self._handle),
                None, 1, ctypes.c_float(self.komi), -1, 0, -1, -1, 0,
            )
            return
        st = board.to_go_state() if isinstance(board, FastGoBoard) else board
        flat = np.ascontiguousarray(st.board.reshape(-1), dtype=np.int8)
        self._lib.go_tree_reset(
            ctypes.c_void_p(self._handle),
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            int(st.to_move),
            ctypes.c_float(st.komi),
            int(st.ko_point),
            int(st.consecutive_passes),
            int(st.last_move_1),
            int(st.last_move_2),
            int(st.move_count),
        )

    def advance_root(self, action: int) -> bool:
        """Advance tree root by ``action`` with leak-free BFS subtree compaction."""
        if self._lib is None or self._handle is None:
            return False
        return bool(self._lib.go_tree_advance_root(ctypes.c_void_p(self._handle), int(action)))

    def search(
        self,
        eval_fn: Callable[[np.ndarray, np.ndarray], tuple[Any, Any, Any]],
        board: Optional[Union[FastGoBoard, GoState]] = None,
        cfg: Optional[GoSearchConfig] = None,
        *,
        reuse_tree: bool = False,
    ) -> GoSearchResult:
        """Run batched virtual-loss PUCT-MCTS.

        Args:
            eval_fn: Callable receiving ``(spatial[B, 14, N, N], global[B, 6])`` float32
                and returning ``(winrate[B] in [-1,1], score[B], policy_logits[B, N^2+1])``.
            board: Root position (required unless ``reuse_tree=True`` after ``advance_root``).
            cfg: Search hyperparameters (defaults to ``GoSearchConfig()``).
            reuse_tree: When True, keeps the existing compacted subtree instead of resetting.
        """
        c = cfg or GoSearchConfig()
        if self._lib is None or self._handle is None:
            if board is None:
                raise ValueError("board is required for pure-Python fallback search.")
            return self._search_py_fallback(board, eval_fn, c)

        if not reuse_tree and board is not None:
            self.reset(board)

        batch_lim = min(self.max_batch, max(1, c.batch_leaves))
        done_root = int(
            self._lib.go_tree_begin_search(
                ctypes.c_void_p(self._handle),
                int(c.num_sims),
                int(batch_lim),
                ctypes.c_float(c.c_puct),
                ctypes.c_float(c.fpu_reduction),
                ctypes.c_float(c.score_weight),
                ctypes.c_float(c.virtual_loss),
                ctypes.c_float(c.dirichlet_alpha),
                ctypes.c_float(c.dirichlet_eps),
                ctypes.c_float(c.forced_playout_k),
                ctypes.c_float(c.lcb_z),
                ctypes.c_uint64(c.seed),
            )
        )

        if done_root == 0:
            sp_ptr = self._spatial_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            gl_ptr = self._global_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            while True:
                n = int(self._lib.go_tree_collect_wave(ctypes.c_void_p(self._handle), sp_ptr, gl_ptr, batch_lim))
                if n <= 0:
                    break
                wr, sc, pol = eval_fn(self._spatial_buf[:n], self._global_buf[:n])
                wr_np = _to_f32_np(wr).reshape(n)
                sc_np = _to_f32_np(sc).reshape(n)
                pol_np = _to_f32_np(pol).reshape(n, self.n_actions)
                self._lib.go_tree_apply_wave(
                    ctypes.c_void_p(self._handle),
                    wr_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    sc_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    pol_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    n,
                )

        best_mv = ctypes.c_int(self.n_pts)
        q_val = ctypes.c_float(0.0)
        sc_est = ctypes.c_float(0.0)
        self._lib.go_tree_get_result(
            ctypes.c_void_p(self._handle),
            ctypes.byref(best_mv),
            ctypes.byref(q_val),
            ctypes.byref(sc_est),
            self._policy_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._stats_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        return GoSearchResult(
            best_move=int(best_mv.value),
            q_value=float(q_val.value),
            score_est=float(sc_est.value),
            policy=self._policy_out.copy(),
            sims_done=int(self._stats_out[0]),
            nn_leaves=int(self._stats_out[1]),
            nn_waves=int(self._stats_out[2]),
            terminal_hits=int(self._stats_out[3]),
            arena_nodes=int(self._stats_out[4]),
            subtree_reuses=int(self._stats_out[5]),
        )

    def _search_py_fallback(
        self,
        board: Union[FastGoBoard, GoState],
        eval_fn: Callable[[np.ndarray, np.ndarray], tuple[Any, Any, Any]],
        c: GoSearchConfig,
    ) -> GoSearchResult:
        fb = board if isinstance(board, FastGoBoard) else FastGoBoard.from_go_state(board, force_python=True)
        sp, gl = fb.extract_features()
        wr, sc, pol = eval_fn(sp[None, ...], gl[None, ...])
        wr_f = float(_to_f32_np(wr).reshape(-1)[0])
        sc_f = float(_to_f32_np(sc).reshape(-1)[0])
        logits = _to_f32_np(pol).reshape(-1)
        lmask = fb.legal_mask()
        masked = np.where(lmask, logits, -1e9)
        ex = np.exp(masked - masked.max()) * lmask
        probs = (ex / max(1e-12, float(ex.sum()))).astype(np.float32)
        best_mv = int(np.argmax(probs))
        return GoSearchResult(
            best_move=best_mv,
            q_value=wr_f + c.score_weight * math.tanh(sc_f / 20.0),
            score_est=sc_f,
            policy=probs,
            sims_done=1,
            nn_leaves=1,
            nn_waves=1,
            terminal_hits=0,
            arena_nodes=1,
            subtree_reuses=0,
        )
