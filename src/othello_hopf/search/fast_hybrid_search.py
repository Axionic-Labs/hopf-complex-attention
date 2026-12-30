"""High-Throughput C++20 Arena-Allocated Batched PUCT-MCTS + GPU Zero-Copy Search Engine.

Moves the entire virtual-loss PUCT tree, bitboard move/flip generation, 15-channel + 6-global
feature extraction, and championship 16-20 empty exact endgame solver into standalone C++20
(`othello_tree.dll` / `libothello_tree.so`), communicating with PyTorch GPU (`CudaGraphEvaluator`
or BF16 `nn.Module`) over pre-allocated pinned zero-copy wave buffers with a single packed
GPU->CPU transfer per wave.
"""

from __future__ import annotations

import ctypes
import math
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..bench.cuda_graph_runner import CudaGraphEvaluator
from ..game import bitboard as bb
from ..game.features import GLOBAL_FEATURES, SPATIAL_CHANNELS
from ..models.hopf_net import HopfOutput
from ..models.hopf_v5 import HopfV5SpinorNet
from .mcts import MCTSConfig, MCTSResult, MCTSStats, PASS_ACTION

try:
    from ..kernels.triton_hopf_v5 import optimize_hopf_v5_for_inference
except Exception:  # pragma: no cover - optional Triton/algebraic optimizer
    optimize_hopf_v5_for_inference = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 1. Standalone C++20 `othello_tree` Shared Library Loader
# ---------------------------------------------------------------------------

def _tree_lib_path() -> Path:
    game_dir = Path(__file__).resolve().parents[1] / "game"
    system = platform.system().lower()
    if system == "windows":
        return game_dir / "othello_tree.dll"
    if system == "darwin":
        return game_dir / "libothello_tree.dylib"
    return game_dir / "libothello_tree.so"


def _load_tree_lib() -> Optional[ctypes.CDLL]:
    path = _tree_lib_path()
    if not path.exists():
        return None
    lib = ctypes.CDLL(str(path))
    vp = ctypes.c_void_p
    u64 = ctypes.c_uint64
    u64p = ctypes.POINTER(ctypes.c_uint64)
    i32 = ctypes.c_int
    i32p = ctypes.POINTER(ctypes.c_int)
    f32 = ctypes.c_float
    f32p = ctypes.POINTER(ctypes.c_float)

    lib.tree_create.argtypes = [i32]
    lib.tree_create.restype = vp

    lib.tree_destroy.argtypes = [vp]
    lib.tree_destroy.restype = None

    lib.tree_clear_tt.argtypes = [vp]
    lib.tree_clear_tt.restype = None

    lib.tree_begin_search.argtypes = [
        vp, u64, u64, i32, i32, i32, i32,
        f32, f32, f32, f32, f32, f32, u64,
    ]
    lib.tree_begin_search.restype = i32

    lib.tree_collect_wave.argtypes = [vp, f32p, f32p, i32]
    lib.tree_collect_wave.restype = i32

    lib.tree_apply_wave.argtypes = [vp, f32p, f32p, f32p, i32]
    lib.tree_apply_wave.restype = i32

    lib.tree_get_result.argtypes = [vp, i32p, f32p, f32p, f32p, u64p]
    lib.tree_get_result.restype = None

    lib.tree_was_exact_root.argtypes = [vp]
    lib.tree_was_exact_root.restype = i32

    if hasattr(lib, "tree_was_forced_unvalued"):
        lib.tree_was_forced_unvalued.argtypes = [vp]
        lib.tree_was_forced_unvalued.restype = i32

    if hasattr(lib, "tree_clear_tree"):
        lib.tree_clear_tree.argtypes = [vp]
        lib.tree_clear_tree.restype = None

    if hasattr(lib, "tree_reused_visits"):
        lib.tree_reused_visits.argtypes = [vp]
        lib.tree_reused_visits.restype = i32

    lib.tree_get_root_visits.argtypes = [vp, i32p, i32p, f32p]
    lib.tree_get_root_visits.restype = i32

    lib.tree_exact_best_move.argtypes = [vp, u64, u64, i32p, u64p]
    lib.tree_exact_best_move.restype = i32

    if hasattr(lib, "tree_set_svoi_config"):
        lib.tree_set_svoi_config.argtypes = [vp, i32, f32, f32, f32, i32]
        lib.tree_set_svoi_config.restype = None

    if hasattr(lib, "tree_get_svoi_stats"):
        lib.tree_get_svoi_stats.argtypes = [vp, u64p, u64p, u64p, f32p]
        lib.tree_get_svoi_stats.restype = None
    return lib


_TREE_LIB: Optional[ctypes.CDLL] = _load_tree_lib()


def has_cpp_tree() -> bool:
    """Return True if the compiled C++20 `othello_tree` library is loaded."""
    return _TREE_LIB is not None


def reload_cpp_tree() -> bool:
    """Reload `othello_tree` shared library (e.g., after running `scripts/build_tree.py`)."""
    global _TREE_LIB
    _TREE_LIB = _load_tree_lib()
    return _TREE_LIB is not None


# ---------------------------------------------------------------------------
# 2. Fast GPU Output Unpacker (Single Packed D2H Transfer per Wave!)
# ---------------------------------------------------------------------------

class _PackedSearchModule(nn.Module):
    """Fuses `softmax(wdl) + FP32 cast + concat([disc, wdl_probs, policy_logits])` INSIDE
    the captured `CUDAGraph` so every wave executes 0 eager post-processing kernels and
    performs a single `[n, 69]` GPU->CPU DMA copy.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x_spatial: torch.Tensor, x_global: torch.Tensor) -> torch.Tensor:
        return _pack_outputs_on_device(self.model(x_spatial, x_global))


def _pack_outputs_on_device(out: Any) -> torch.Tensor:
    """Pack `(disc [B], wdl_probs [B, 3], policy_logits [B, 65])` into one `[B, 69]` FP32 tensor."""
    if isinstance(out, torch.Tensor) and out.ndim == 2 and out.shape[1] == 69:
        return out if out.dtype == torch.float32 else out.float()
    if isinstance(out, HopfOutput) or (
        hasattr(out, "wdl_logits")
        and hasattr(out, "policy_logits")
        and (hasattr(out, "disc_diff") or hasattr(out, "value_mean"))
    ):
        raw_disc = out.disc_diff if hasattr(out, "disc_diff") else out.value_mean
        disc = raw_disc.float().reshape(-1, 1)
        wdl_p = F.softmax(out.wdl_logits.float(), dim=-1)
        pol = out.policy_logits.float()
        return torch.cat((disc, wdl_p, pol), dim=-1)

    if isinstance(out, dict):
        disc = torch.as_tensor(out["disc_diff"], dtype=torch.float32).reshape(-1, 1)
        if "wdl_probs" in out:
            wdl_p = torch.as_tensor(out["wdl_probs"], dtype=torch.float32)
        else:
            wdl_p = F.softmax(torch.as_tensor(out["wdl_logits"], dtype=torch.float32), dim=-1)
        pol = torch.as_tensor(out["policy_logits"], dtype=torch.float32)
        return torch.cat((disc, wdl_p, pol), dim=-1)

    if isinstance(out, (tuple, list)) and len(out) >= 3:
        disc = torch.as_tensor(out[0], dtype=torch.float32).reshape(-1, 1)
        wl = torch.as_tensor(out[1], dtype=torch.float32)
        wdl_p = F.softmax(wl, dim=-1)
        pol = torch.as_tensor(out[2], dtype=torch.float32)
        return torch.cat((disc, wdl_p, pol), dim=-1)

    raise TypeError(f"Unsupported model/evaluator output type: {type(out)!r}")


# ---------------------------------------------------------------------------
# 3. `FastCppPUCTPlayer`: C++20 Arena Tree + Zero-Copy Pinned GPU Bridge
# ---------------------------------------------------------------------------

@dataclass
class FastHybridConfig:
    """Configuration for `FastCppPUCTPlayer` (extends `MCTSConfig` with root/leaf exact thresholds)."""

    num_simulations: int = 128
    batch_leaves: int = 32
    c_puct: float = 1.5
    virtual_loss: float = 1.0
    fpu_reduction: float = 0.25
    score_weight: float = 0.12

    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25

    exact_root_empties: int = 16
    exact_leaf_empties: int = 12
    exact_threads: int = 1  # 1 = single-thread tree solver; >1 or <=0 (auto) uses C++20 YBWC MT solver for empties >= exact_mt_min_empties
    exact_mt_min_empties: int = 18

    use_amp: bool = True
    use_cuda_graph: bool = True
    use_triton_opt: bool = True
    precapture_graphs: bool = True
    cuda_graph_buckets: Optional[tuple[int, ...]] = None
    tt_log2_entries: int = 20  # 1M entries (16 MB) per session; 21 = 32 MB
    time_budget_ms: float = 0.0  # >0 enforces hard per-move wall-clock deadline across waves

    # SVoI-F_BV Meta-Reasoning Engine controls (off by default for 100% Track-1 compatibility)
    svoi_enabled: bool = False
    f_bv_beta: float = 3.0
    voi_weight: float = 0.25
    voi_stop_thresh: float = 0.0
    use_transposition_cache: bool = False
    stop_on_voi_thresh: bool = False
    voi_min_sims: int = 32

    @classmethod
    def from_mcts_config(
        cls,
        cfg: MCTSConfig,
        exact_leaf_empties: Optional[int] = None,
        use_cuda_graph: bool = True,
        cuda_graph_buckets: Optional[tuple[int, ...]] = None,
        tt_log2_entries: int = 20,
    ) -> "FastHybridConfig":
        ex_root = int(cfg.exact_endgame_empties)
        ex_leaf = min(ex_root, 12) if exact_leaf_empties is None else int(exact_leaf_empties)
        return cls(
            num_simulations=cfg.num_simulations,
            batch_leaves=cfg.batch_leaves,
            c_puct=cfg.c_puct,
            virtual_loss=cfg.virtual_loss,
            fpu_reduction=cfg.fpu_reduction,
            score_weight=cfg.score_weight,
            dirichlet_alpha=cfg.dirichlet_alpha,
            dirichlet_eps=cfg.dirichlet_eps,
            exact_root_empties=ex_root,
            exact_leaf_empties=ex_leaf,
            use_amp=cfg.use_amp,
            use_cuda_graph=use_cuda_graph,
            cuda_graph_buckets=cuda_graph_buckets,
            tt_log2_entries=tt_log2_entries,
        )


class FastCppPUCTPlayer:
    """Ultra-fast C++20 Arena PUCT-MCTS + Zero-Copy Pinned GPU / CUDAGraph Othello Player.

    Implements the `OthelloPlayer` protocol (`name`, `select_move(P, O)`) for direct drop-in
    use with `play_paired_xot_match`, supporting `HopfOthelloNet`, `HopfV5SpinorNet`,
    `IsoFlopResNet`, `VanillaRoPETransformer`, and `CudaGraphEvaluator`.
    """

    def __init__(
        self,
        model: Optional[nn.Module] = None,
        config: Optional[FastHybridConfig | MCTSConfig] = None,
        name: str = "FastCppPUCT",
        device: Optional[str | torch.device] = None,
        evaluator: Optional[CudaGraphEvaluator | Callable[..., Any]] = None,
        seed: int = 42,
        use_cuda_graph: Optional[bool] = None,
        exact_root_empties: Optional[int] = None,
        exact_leaf_empties: Optional[int] = None,
        exact_threads: Optional[int] = None,
        svoi_enabled: Optional[bool] = None,
        f_bv_beta: Optional[float] = None,
        voi_weight: Optional[float] = None,
        voi_stop_thresh: Optional[float] = None,
        use_transposition_cache: Optional[bool] = None,
        stop_on_voi_thresh: Optional[bool] = None,
    ) -> None:
        if model is None and evaluator is None:
            raise ValueError("Provide at least one of `model` or `evaluator`.")
        if _TREE_LIB is None:
            raise RuntimeError(
                f"C++20 tree library not found at {_tree_lib_path()}. "
                "Run `python scripts/build_tree.py` first."
            )

        if config is None:
            self.cfg = FastHybridConfig()
        elif isinstance(config, MCTSConfig):
            self.cfg = FastHybridConfig.from_mcts_config(config)
        else:
            self.cfg = config

        if use_cuda_graph is not None:
            self.cfg.use_cuda_graph = bool(use_cuda_graph)
        if exact_root_empties is not None:
            self.cfg.exact_root_empties = int(exact_root_empties)
        if exact_leaf_empties is not None:
            self.cfg.exact_leaf_empties = int(exact_leaf_empties)
        if exact_threads is not None:
            self.cfg.exact_threads = int(exact_threads)
        if svoi_enabled is not None:
            self.cfg.svoi_enabled = bool(svoi_enabled)
        if f_bv_beta is not None:
            self.cfg.f_bv_beta = float(f_bv_beta)
        if voi_weight is not None:
            self.cfg.voi_weight = float(voi_weight)
        if voi_stop_thresh is not None:
            self.cfg.voi_stop_thresh = float(voi_stop_thresh)
        if use_transposition_cache is not None:
            self.cfg.use_transposition_cache = bool(use_transposition_cache)
        if stop_on_voi_thresh is not None:
            self.cfg.stop_on_voi_thresh = bool(stop_on_voi_thresh)

        self._svoi_early_stops = 0
        self._svoi_total_tt_hits = 0
        self._svoi_total_tt_probes = 0
        self._svoi_total_pruned_edges = 0
        self._svoi_last_top2_voi = 0.0

        self.name = name
        self.model = model
        self.stats = MCTSStats()
        self._seed = int(seed)
        self._call_counter = 0
        self._rng = np.random.default_rng(seed)

        # Resolve device
        if device is not None:
            self.device = torch.device(device)
            if self.model is not None:
                self.model.to(self.device)
        elif self.model is not None:
            try:
                self.device = next(self.model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")
        elif evaluator is not None and hasattr(evaluator, "device"):
            self.device = torch.device(evaluator.device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.model is not None:
            self.model.eval()

        self.is_cuda = (self.device.type == "cuda") and torch.cuda.is_available()
        self.amp_enabled = bool(self.cfg.use_amp and self.is_cuda)
        self.amp_dtype = (
            torch.bfloat16
            if (self.amp_enabled and torch.cuda.is_bf16_supported())
            else torch.float16
        )

        # Auto-apply Triton/algebraic inference optimization for HopfV5SpinorNet
        self._infer_model: Optional[nn.Module] = self.model
        if (
            self.model is not None
            and evaluator is None
            and self.cfg.use_triton_opt
            and optimize_hopf_v5_for_inference is not None
            and isinstance(self.model, HopfV5SpinorNet)
        ):
            try:
                self._infer_model = optimize_hopf_v5_for_inference(
                    self.model,
                    use_triton=None if self.is_cuda else False,
                    use_cuda_graph=False,
                    amp_dtype=self.amp_dtype if self.amp_enabled else torch.float32,
                    inplace=False,
                )
            except Exception:
                self._infer_model = self.model

        # Configure evaluator (auto-wrap in fused `_PackedSearchModule` CudaGraphEvaluator on CUDA)
        self.max_batch = max(1, int(self.cfg.batch_leaves))
        self._outputs_prepacked = False
        if evaluator is not None:
            self.evaluator = evaluator
            self._is_cuda_graph_eval = isinstance(evaluator, CudaGraphEvaluator)
            self._outputs_prepacked = (
                self._is_cuda_graph_eval and isinstance(evaluator.model, _PackedSearchModule)
            )
        elif self.is_cuda and self.cfg.use_cuda_graph and self._infer_model is not None:
            buckets = self.cfg.cuda_graph_buckets or self._default_buckets(self.max_batch)
            packed_mod = _PackedSearchModule(self._infer_model).to(self.device).eval()
            self.evaluator = CudaGraphEvaluator(
                packed_mod,
                buckets=buckets,
                use_amp=self.amp_enabled,
                amp_dtype=self.amp_dtype,
                precapture=self.cfg.precapture_graphs,
                clone_outputs=False,
            )
            self._is_cuda_graph_eval = True
            self._outputs_prepacked = True
        else:
            self.evaluator = None
            self._is_cuda_graph_eval = False

        # Create native C++20 arena + per-session TT
        self._lib = _TREE_LIB
        self._handle = self._lib.tree_create(int(self.cfg.tt_log2_entries))
        if not self._handle:
            raise MemoryError("Failed to allocate native C++20 TreeSession.")
        self._sync_svoi_config()

        # Pre-allocate ZERO-COPY pinned host feature & packed-output buffers ONCE!
        if self.is_cuda:
            self._pin_sp = torch.empty(
                (self.max_batch, SPATIAL_CHANNELS, 8, 8), dtype=torch.float32, pin_memory=True
            )
            self._pin_gl = torch.empty(
                (self.max_batch, GLOBAL_FEATURES), dtype=torch.float32, pin_memory=True
            )
            self._pin_out = torch.empty((self.max_batch, 69), dtype=torch.float32, pin_memory=True)
        else:
            self._pin_sp = torch.empty((self.max_batch, SPATIAL_CHANNELS, 8, 8), dtype=torch.float32)
            self._pin_gl = torch.empty((self.max_batch, GLOBAL_FEATURES), dtype=torch.float32)
            self._pin_out = torch.empty((self.max_batch, 69), dtype=torch.float32)

        self._sp_np = self._pin_sp.numpy()
        self._gl_np = self._pin_gl.numpy()
        self._out_np = self._pin_out.numpy()
        self._sp_ptr = self._sp_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._gl_ptr = self._gl_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        # Pre-allocated contiguous host views for `tree_apply_wave`
        self._disc_buf = np.empty((self.max_batch,), dtype=np.float32)
        self._wdl_buf = np.empty((self.max_batch, 3), dtype=np.float32)
        self._pol_buf = np.empty((self.max_batch, 65), dtype=np.float32)
        self._disc_ptr = self._disc_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._wdl_ptr = self._wdl_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._pol_ptr = self._pol_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        # Pre-allocated result scratch buffers (sized for max 33+ legal Othello moves!)
        self._res_pol = np.empty((65,), dtype=np.float32)
        self._res_stats = np.empty((6,), dtype=np.uint64)
        self._root_acts = np.empty((36,), dtype=np.int32)
        self._root_visits = np.empty((36,), dtype=np.int32)
        self._root_qs = np.empty((36,), dtype=np.float32)

    @staticmethod
    def _default_buckets(max_batch: int) -> tuple[int, ...]:
        """Tight power-of-2 buckets minimizing wave-0 (1), wave-1 (8..16), & steady-state padding."""
        cands = [1, 8, 16, 32, 64, 128, 256, 512]
        out = [b for b in cands if b < max_batch]
        out.append(max_batch)
        return tuple(sorted(set(out)))

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.tree_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def reset_stats(self) -> None:
        self.stats.reset()
        self._svoi_early_stops = 0
        self._svoi_total_tt_hits = 0
        self._svoi_total_tt_probes = 0
        self._svoi_total_pruned_edges = 0
        self._svoi_last_top2_voi = 0.0

    def _sync_svoi_config(self) -> None:
        if self._handle and hasattr(self._lib, "tree_set_svoi_config"):
            self._lib.tree_set_svoi_config(
                self._handle,
                1 if self.cfg.svoi_enabled else 0,
                ctypes.c_float(self.cfg.f_bv_beta),
                ctypes.c_float(self.cfg.voi_weight),
                ctypes.c_float(self.cfg.voi_stop_thresh),
                1 if self.cfg.use_transposition_cache else 0,
            )

    def configure_svoi(
        self,
        *,
        svoi_enabled: Optional[bool] = None,
        f_bv_beta: Optional[float] = None,
        voi_weight: Optional[float] = None,
        voi_stop_thresh: Optional[float] = None,
        use_transposition_cache: Optional[bool] = None,
        stop_on_voi_thresh: Optional[bool] = None,
    ) -> None:
        """Dynamically update SVoI-F_BV C++20 engine controls."""
        if svoi_enabled is not None:
            self.cfg.svoi_enabled = bool(svoi_enabled)
        if f_bv_beta is not None:
            self.cfg.f_bv_beta = float(f_bv_beta)
        if voi_weight is not None:
            self.cfg.voi_weight = float(voi_weight)
        if voi_stop_thresh is not None:
            self.cfg.voi_stop_thresh = float(voi_stop_thresh)
        if use_transposition_cache is not None:
            self.cfg.use_transposition_cache = bool(use_transposition_cache)
        if stop_on_voi_thresh is not None:
            self.cfg.stop_on_voi_thresh = bool(stop_on_voi_thresh)
        self._sync_svoi_config()

    def get_svoi_stats(self) -> dict[str, int | float]:
        """Return per-search & cumulative SVoI-F_BV telemetry from C++20."""
        tt_hits = ctypes.c_uint64(0)
        tt_probes = ctypes.c_uint64(0)
        pruned = ctypes.c_uint64(0)
        top2_voi = ctypes.c_float(0.0)
        if self._handle and hasattr(self._lib, "tree_get_svoi_stats"):
            self._lib.tree_get_svoi_stats(
                self._handle,
                ctypes.byref(tt_hits),
                ctypes.byref(tt_probes),
                ctypes.byref(pruned),
                ctypes.byref(top2_voi),
            )
        hits = int(tt_hits.value)
        probes = int(tt_probes.value)
        return {
            "tt_hits": hits,
            "tt_probes": probes,
            "tt_hit_rate": float(hits) / float(max(1, probes)),
            "pruned_edges": int(pruned.value),
            "root_top2_voi": float(top2_voi.value),
            "total_tt_hits": int(self._svoi_total_tt_hits),
            "total_tt_probes": int(self._svoi_total_tt_probes),
            "total_pruned_edges": int(self._svoi_total_pruned_edges),
            "early_stops": int(self._svoi_early_stops),
        }

    def clear_tt(self) -> None:
        if self._handle:
            self._lib.tree_clear_tt(self._handle)
            if hasattr(self._lib, "tree_clear_tree"):
                self._lib.tree_clear_tree(self._handle)

    def clear_tree(self) -> None:
        if self._handle and hasattr(self._lib, "tree_clear_tree"):
            self._lib.tree_clear_tree(self._handle)

    @property
    def last_reused_visits(self) -> int:
        if self._handle and hasattr(self._lib, "tree_reused_visits"):
            return int(self._lib.tree_reused_visits(self._handle))
        return 0

    def exact_best_move(self, P: int, O: int) -> tuple[int, int, int]:
        """Direct access to the session's C++20 championship exact solver."""
        sc = ctypes.c_int(0)
        nd = ctypes.c_uint64(0)
        mv = int(
            self._lib.tree_exact_best_move(
                self._handle,
                ctypes.c_uint64(P & bb.MASK64),
                ctypes.c_uint64(O & bb.MASK64),
                ctypes.byref(sc),
                ctypes.byref(nd),
            )
        )
        return mv, int(sc.value), int(nd.value)

    def _eval_wave_gpu(self, n: int) -> None:
        """Evaluate `self._pin_sp[:n]` and `self._pin_gl[:n]` on GPU into `_disc/_wdl/_pol_buf`."""
        x_sp = self._pin_sp[:n]
        x_gl = self._pin_gl[:n]

        if self._is_cuda_graph_eval:
            assert isinstance(self.evaluator, CudaGraphEvaluator)
            with torch.no_grad():
                if self._outputs_prepacked and n <= self.evaluator.buckets[-1]:
                    # Ultra-fast direct pinned-DMA -> static graph buffer -> replay -> pinned D2H!
                    # Eliminates temporary GPU tensor allocation and double-copy on every wave.
                    bkt = self.evaluator._select_bucket(n)
                    key = (bkt, None)
                    entry = self.evaluator._captured.get(key)
                    if entry is None and self.evaluator.capture_bucket(bkt, max_stage=None):
                        entry = self.evaluator._captured.get(key)
                    if entry is not None:
                        entry.static_sp[:n].copy_(x_sp, non_blocking=True)
                        entry.static_gl[:n].copy_(x_gl, non_blocking=True)
                        if n < entry.last_active_b:
                            entry.static_sp[n : entry.last_active_b].zero_()
                            entry.static_gl[n : entry.last_active_b].zero_()
                        entry.last_active_b = n
                        entry.graph.replay()
                        self.evaluator.replay_count += 1
                        self._pin_out[:n].copy_(entry.static_out[:n], non_blocking=False)
                        view = self._out_np[:n]
                        self._disc_buf[:n] = view[:, 0]
                        self._wdl_buf[:n] = view[:, 1:4]
                        self._pol_buf[:n] = view[:, 4:69]
                        return
                raw = self.evaluator.evaluate(x_sp, x_gl, clone_outputs=False)
                packed = raw if self._outputs_prepacked else _pack_outputs_on_device(raw)
                # Single synchronized D2H copy of [n, 69] FP32 into pinned host buffer
                self._pin_out[:n].copy_(packed, non_blocking=False)
        elif self.evaluator is not None:
            sp_dev = x_sp.to(self.device, non_blocking=self.is_cuda)
            gl_dev = x_gl.to(self.device, non_blocking=self.is_cuda)
            with torch.inference_mode():
                raw = (
                    self.evaluator.evaluate(sp_dev, gl_dev)
                    if hasattr(self.evaluator, "evaluate")
                    else self.evaluator(sp_dev, gl_dev)
                )
                packed = _pack_outputs_on_device(raw)
                self._pin_out[:n].copy_(packed, non_blocking=False)
        else:
            assert self._infer_model is not None
            sp_dev = x_sp.to(self.device, non_blocking=self.is_cuda)
            gl_dev = x_gl.to(self.device, non_blocking=self.is_cuda)
            with torch.inference_mode(), torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp_enabled,
            ):
                raw = self._infer_model(sp_dev, gl_dev)
                packed = _pack_outputs_on_device(raw)
                self._pin_out[:n].copy_(packed, non_blocking=False)

        # Fast L1-cache de-interleave of [n, 69] -> contiguous buffers for C++
        view = self._out_np[:n]
        self._disc_buf[:n] = view[:, 0]
        self._wdl_buf[:n] = view[:, 1:4]
        self._pol_buf[:n] = view[:, 4:69]

    def search(
        self,
        P: int,
        O: int,
        temperature: float = 0.0,
        add_noise: bool = False,
    ) -> MCTSResult:
        """Run C++20 Arena Virtual-Loss Batched PUCT-MCTS from `(P, O)`."""
        t0 = time.perf_counter()
        self.stats.positions_searched += 1
        self._call_counter += 1

        # Tier-3 SOTA Multi-Threaded YBWC Exact Endgame Root Handoff (18..26 empties)
        empties = 64 - bb.popcount(P | O)
        eff_exact_threads = (
            min(12, max(1, os.cpu_count() or 1))
            if int(self.cfg.exact_threads) <= 0
            else int(self.cfg.exact_threads)
        )
        if (
            self.cfg.exact_root_empties > 0
            and empties <= self.cfg.exact_root_empties
            and empties >= self.cfg.exact_mt_min_empties
            and eff_exact_threads > 1
            and bb.has_cpp_core()
        ):
            ml = bb.legal_moves(P, O)
            pol65 = np.zeros((65,), dtype=np.float32)
            if ml == 0:
                if bb.legal_moves(O, P) == 0:
                    exact_diff = bb.terminal_score(P, O)
                else:
                    _, opp_diff, _ = bb.exact_best_move_mt(O, P, num_threads=eff_exact_threads)
                    exact_diff = -int(opp_diff)
                    pol65[PASS_ACTION] = 1.0
                best_move = -1
                visits_map = {PASS_ACTION: 1} if pol65[PASS_ACTION] > 0.0 else {}
            else:
                best_move, exact_diff, _ = bb.exact_best_move_mt(P, O, num_threads=eff_exact_threads)
                if 0 <= best_move < 64:
                    pol65[best_move] = 1.0
                    visits_map = {int(best_move): 1}
                else:
                    visits_map = {}

            wdl_val = 1.0 if exact_diff > 0 else (-1.0 if exact_diff < 0 else 0.0)
            root_q = float(wdl_val + float(self.cfg.score_weight) * math.tanh(float(exact_diff) / 24.0))
            self.stats.exact_endgame_calls += 1
            self.stats.elapsed_sec += time.perf_counter() - t0
            return MCTSResult(
                best_move=int(best_move),
                root_disc_est=float(exact_diff),
                root_q=root_q,
                visit_policy_65=pol65,
                visits_per_move=visits_map,
                stats=self.stats,
                laminar_disc_est=float(exact_diff),
                gate_z2=0.0,
                exact_solved=True,
            )

        self._sync_svoi_config()
        dir_eps = float(self.cfg.dirichlet_eps) if add_noise else 0.0
        wave_seed = (self._seed * 6364136223846793005 + self._call_counter) & 0xFFFFFFFFFFFFFFFF

        solved = int(
            self._lib.tree_begin_search(
                self._handle,
                ctypes.c_uint64(P & bb.MASK64),
                ctypes.c_uint64(O & bb.MASK64),
                int(self.cfg.num_simulations),
                self.max_batch,
                int(self.cfg.exact_root_empties),
                int(self.cfg.exact_leaf_empties),
                float(self.cfg.c_puct),
                float(self.cfg.fpu_reduction),
                float(self.cfg.score_weight),
                float(self.cfg.virtual_loss),
                float(self.cfg.dirichlet_alpha),
                dir_eps,
                ctypes.c_uint64(wave_seed),
            )
        )

        # Zero-copy C++20 <-> GPU wave loop
        if solved == 0:
            collect_fn = self._lib.tree_collect_wave
            apply_fn = self._lib.tree_apply_wave
            handle = self._handle
            sp_ptr = self._sp_ptr
            gl_ptr = self._gl_ptr
            disc_ptr = self._disc_ptr
            wdl_ptr = self._wdl_ptr
            pol_ptr = self._pol_ptr
            max_b = self.max_batch

            budget_sec = float(self.cfg.time_budget_ms) * 1e-3 if self.cfg.time_budget_ms > 0.0 else 0.0
            use_voi_stop = bool(
                self.cfg.stop_on_voi_thresh
                and self.cfg.voi_stop_thresh > 0.0
                and hasattr(self._lib, "tree_get_svoi_stats")
            )
            voi_thresh = float(self.cfg.voi_stop_thresh)
            voi_min_waves = max(2, int(math.ceil(float(self.cfg.voi_min_sims) / float(max(1, max_b)))))
            voi_get_fn = self._lib.tree_get_svoi_stats if use_voi_stop else None
            voi_c_tmp = ctypes.c_float(0.0)
            waves_done = 0
            while True:
                n = int(collect_fn(handle, sp_ptr, gl_ptr, max_b))
                if n <= 0:
                    break
                self._eval_wave_gpu(n)
                done = int(apply_fn(handle, disc_ptr, wdl_ptr, pol_ptr, n))
                waves_done += 1
                if done == 1:
                    break
                # Native VoI Early-Stop when root runner-up Expected Value of Information < thresh
                if use_voi_stop and waves_done >= voi_min_waves:
                    voi_get_fn(handle, None, None, None, ctypes.byref(voi_c_tmp))
                    if float(voi_c_tmp.value) < voi_thresh:
                        self._svoi_early_stops += 1
                        break
                # Enforce hard per-move wall-clock budget cleanly after root expansion (+ >=1 sim wave)
                if budget_sec > 0.0 and waves_done >= 2 and (time.perf_counter() - t0) >= budget_sec:
                    break

        best_mv_c = ctypes.c_int(-1)
        disc_c = ctypes.c_float(0.0)
        q_c = ctypes.c_float(0.0)
        self._lib.tree_get_result(
            self._handle,
            ctypes.byref(best_mv_c),
            ctypes.byref(disc_c),
            ctypes.byref(q_c),
            self._res_pol.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._res_stats.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        was_exact = bool(self._lib.tree_was_exact_root(self._handle))

        # Populate visits_per_move and apply optional temperature sampling
        n_root_act = int(
            self._lib.tree_get_root_visits(
                self._handle,
                self._root_acts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                self._root_visits.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                self._root_qs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        visits_map = {
            int(self._root_acts[k]): int(self._root_visits[k]) for k in range(n_root_act)
        }

        best_move = int(best_mv_c.value)
        if temperature > 1e-4 and n_root_act > 1 and not was_exact:
            v_arr = self._root_visits[:n_root_act].astype(np.float64)
            pos = v_arr > 0.0
            if np.any(pos):
                log_p = np.full_like(v_arr, -1e18)
                log_p[pos] = np.log(v_arr[pos]) / float(temperature)
                log_p -= log_p.max()
                probs = np.exp(log_p)
                probs /= probs.sum()
                chosen_k = int(self._rng.choice(n_root_act, p=probs))
                chosen_act = int(self._root_acts[chosen_k])
                best_move = -1 if chosen_act == PASS_ACTION else chosen_act

        # Accumulate telemetry counters
        # stats_6 = [sims_done, nn_leaves, nn_waves, exact_calls, exact_cache_hits, terminal_hits]
        self.stats.simulations_total += int(self._res_stats[0])
        self.stats.nn_eval_leaves += int(self._res_stats[1])
        self.stats.nn_eval_batches += int(self._res_stats[2])
        self.stats.exact_endgame_calls += int(self._res_stats[3])
        self.stats.exact_cache_hits += int(self._res_stats[4])
        self.stats.terminal_hits += int(self._res_stats[5])
        self.stats.elapsed_sec += time.perf_counter() - t0

        if hasattr(self._lib, "tree_get_svoi_stats"):
            s_hits = ctypes.c_uint64(0)
            s_probes = ctypes.c_uint64(0)
            s_pruned = ctypes.c_uint64(0)
            s_voi = ctypes.c_float(0.0)
            self._lib.tree_get_svoi_stats(
                self._handle,
                ctypes.byref(s_hits),
                ctypes.byref(s_probes),
                ctypes.byref(s_pruned),
                ctypes.byref(s_voi),
            )
            self._svoi_total_tt_hits += int(s_hits.value)
            self._svoi_total_tt_probes += int(s_probes.value)
            self._svoi_total_pruned_edges += int(s_pruned.value)
            self._svoi_last_top2_voi = float(s_voi.value)

        return MCTSResult(
            best_move=best_move,
            root_disc_est=float(disc_c.value),
            root_q=float(q_c.value),
            visit_policy_65=self._res_pol.copy(),
            visits_per_move=visits_map,
            stats=self.stats,
            laminar_disc_est=float(disc_c.value),
            gate_z2=0.0,
            exact_solved=was_exact,
        )

    def select_move(self, P: int, O: int) -> int:
        """OthelloPlayer protocol method: return legal square [0..63] or -1 on forced pass."""
        return self.search(P, O, temperature=0.0, add_noise=False).best_move


def load_model_checkpoint(
    ckpt_path: str | Path,
    device: str | torch.device = "auto",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load any Phase-1/2 lab checkpoint (`hopf`, `resnet`, `d4_resnet`, `transformer`, `hopf_v5`)."""
    import dataclasses

    from ..models import (
        HopfConfig,
        HopfOthelloNet,
        IsoFlopResNet,
        ResNetConfig,
        TransformerConfig,
        VanillaRoPETransformer,
    )

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if str(device) == "auto"
        else torch.device(device)
    )
    ckpt = torch.load(Path(ckpt_path), map_location=dev, weights_only=False)
    mtype = str(ckpt.get("model_type", "hopf")).lower()
    raw_cfg = dict(ckpt.get("config", {}))

    def _filter(cls: type, d: dict[str, Any]) -> dict[str, Any]:
        valid = {f.name for f in dataclasses.fields(cls)}
        return {k: v for k, v in d.items() if k in valid}

    if mtype in ("hopf", "hopf_v3", "hopf_v4"):
        model: nn.Module = HopfOthelloNet(HopfConfig(**_filter(HopfConfig, raw_cfg)))
    elif mtype in ("resnet", "d4_resnet"):
        model = IsoFlopResNet(ResNetConfig(**_filter(ResNetConfig, raw_cfg)))
    elif mtype in ("transformer", "rope_transformer", "vanilla_transformer"):
        model = VanillaRoPETransformer(TransformerConfig(**_filter(TransformerConfig, raw_cfg)))
    elif mtype in ("hopf_v5", "hopfv5"):
        from ..models import HopfV5Config, HopfV5SpinorNet  # type: ignore[attr-defined]
        model = HopfV5SpinorNet(HopfV5Config(**_filter(HopfV5Config, raw_cfg)))
    else:
        raise ValueError(f"Unsupported checkpoint model_type={mtype!r} in {ckpt_path}")

    model.load_state_dict(ckpt["state_dict"])
    model.to(dev).eval()
    return model, ckpt
