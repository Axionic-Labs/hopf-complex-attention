"""Zero-overhead CUDA Graph evaluator (`CudaGraphEvaluator`) for Othello-Hopf inference & search.

Eliminates Python and Windows WDDM / CUDA kernel-launch latency (>250 small kernels per
forward pass in eager PyTorch) by capturing static `torch.cuda.CUDAGraph` graphs across
bucketed batch sizes (default `(16, 64, 256, 512)`) and optional Keldysh-MPC `max_stage`
early-exit depths. Variable-length search batches are zero-padded into the smallest bucket
`>= B`, replayed in a single driver submission, and sliced cleanly back to `[:B]`.
"""

from __future__ import annotations

import inspect
import time
import warnings
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn

from ..game.features import GLOBAL_FEATURES, SPATIAL_CHANNELS


@dataclass
class _CapturedBucket:
    bucket_size: int
    max_stage: Optional[int]
    graph: torch.cuda.CUDAGraph
    static_sp: torch.Tensor
    static_gl: torch.Tensor
    static_out: Any
    last_active_b: int = 0


def _slice_output(obj: Any, b: int, clone: bool = True) -> Any:
    """Recursively slice batch-leading tensors in `obj` to `[:b]` (leaving 0-D scalars intact)."""
    if isinstance(obj, torch.Tensor):
        if obj.ndim == 0:
            return obj.clone() if clone else obj
        sliced = obj[:b]
        return sliced.clone() if clone else sliced
    if isinstance(obj, list):
        return [_slice_output(x, b, clone=clone) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_slice_output(x, b, clone=clone) for x in obj)
    if isinstance(obj, dict):
        return {k: _slice_output(v, b, clone=clone) for k, v in obj.items()}
    if is_dataclass(obj) and not isinstance(obj, type):
        kwargs = {f.name: _slice_output(getattr(obj, f.name), b, clone=clone) for f in fields(obj)}
        return type(obj)(**kwargs)
    return obj


def _concat_outputs(chunks: list[Any]) -> Any:
    """Concatenate a sequence of chunked model outputs along batch dim 0."""
    if len(chunks) == 1:
        return chunks[0]
    first = chunks[0]
    if isinstance(first, torch.Tensor):
        if first.ndim == 0:
            return torch.stack(chunks).mean()
        return torch.cat(chunks, dim=0)
    if isinstance(first, list):
        return [_concat_outputs([c[i] for c in chunks]) for i in range(len(first))]
    if isinstance(first, tuple):
        return tuple(_concat_outputs([c[i] for c in chunks]) for i in range(len(first)))
    if isinstance(first, dict):
        return {k: _concat_outputs([c[k] for c in chunks]) for k in first}
    if is_dataclass(first) and not isinstance(first, type):
        kwargs = {
            f.name: _concat_outputs([getattr(c, f.name) for c in chunks])
            if not isinstance(getattr(first, f.name), (bool, int, float, str, type(None)))
            else getattr(first, f.name)
            for f in fields(first)
        }
        return type(first)(**kwargs)
    return first


class CudaGraphEvaluator:
    """Bucketed `torch.cuda.CUDAGraph` evaluator with native Keldysh-MPC `max_stage` support.

    Wraps any `HopfOthelloNet`, `IsoFlopResNet`, or compatible `nn.Module` in eval mode:
    - Captures static CUDA Graphs per `(bucket_size, max_stage)` sharing a single graph
      memory pool so VRAM overhead remains minimal on 6 GB laptop GPUs.
    - Zero-pads variable-length search batches `B` into the smallest bucket `>= B` (and
      automatically chunks batches `> max(buckets)` across the largest bucket).
    - Replays the entire multi-stage forward pass in ONE single CUDA/WDDM submission and
      slices all outputs cleanly back to `[:B]`.
    - Falls back gracefully to standard `torch.inference_mode()` on CPU, when dynamic
      `soliton_skip_threshold` branching is requested, or if graph capture fails.
    """

    def __init__(
        self,
        model: nn.Module,
        buckets: Sequence[int] = (16, 64, 256, 512),
        use_amp: bool = True,
        amp_dtype: Optional[torch.dtype] = None,
        spatial_shape: tuple[int, int, int] = (SPATIAL_CHANNELS, 8, 8),
        global_dim: int = GLOBAL_FEATURES,
        warmup_iters: int = 3,
        precapture: bool = False,
        precapture_stages: Sequence[Optional[int]] = (None,),
        clone_outputs: bool = True,
    ) -> None:
        self.model = model.eval()
        self.buckets = tuple(sorted({int(b) for b in buckets if int(b) > 0}))
        if not self.buckets:
            raise ValueError("buckets must contain at least one positive batch size.")

        self.spatial_shape = tuple(int(d) for d in spatial_shape)
        self.global_dim = int(global_dim)
        self.warmup_iters = max(1, int(warmup_iters))
        self.clone_outputs = bool(clone_outputs)

        # Infer model device and parameter dtype
        try:
            first_param = next(self.model.parameters())
            self.device = first_param.device
            self.input_dtype = first_param.dtype
        except StopIteration:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.input_dtype = torch.float32

        self.is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.use_amp = bool(use_amp and self.is_cuda)
        if amp_dtype is not None:
            self.amp_dtype = amp_dtype
        elif self.is_cuda and torch.cuda.is_bf16_supported():
            self.amp_dtype = torch.bfloat16
        else:
            self.amp_dtype = torch.float16

        # Inspect whether wrapped model accepts `max_stage` / `soliton_skip_threshold`
        sig = inspect.signature(self.model.forward)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        self._accepts_max_stage = has_varkw or ("max_stage" in params)
        self._accepts_skip_thresh = has_varkw or ("soliton_skip_threshold" in params)

        self._graph_pool = torch.cuda.graph_pool_handle() if self.is_cuda else None
        self._captured: dict[tuple[int, Optional[int]], _CapturedBucket] = {}
        self._failed_keys: set[tuple[int, Optional[int]]] = set()
        self.replay_count: int = 0
        self.fallback_count: int = 0

        if precapture and self.is_cuda:
            for st in precapture_stages:
                for bs in self.buckets:
                    self.capture_bucket(bs, max_stage=st)

    def _call_model(
        self,
        x_spatial: torch.Tensor,
        x_global: torch.Tensor,
        max_stage: Optional[int] = None,
        soliton_skip_threshold: Optional[float] = None,
    ) -> Any:
        kwargs: dict[str, Any] = {}
        if self._accepts_max_stage and max_stage is not None:
            kwargs["max_stage"] = max_stage
        if self._accepts_skip_thresh and soliton_skip_threshold is not None:
            kwargs["soliton_skip_threshold"] = soliton_skip_threshold
        return self.model(x_spatial, x_global, **kwargs)

    def _select_bucket(self, batch_size: int) -> int:
        for b in self.buckets:
            if b >= batch_size:
                return b
        return self.buckets[-1]

    def capture_bucket(self, bucket_size: int, max_stage: Optional[int] = None) -> bool:
        """Capture a static CUDA Graph for `(bucket_size, max_stage)`. Returns True on success."""
        if not self.is_cuda:
            return False
        key = (int(bucket_size), max_stage)
        if key in self._captured:
            return True
        if key in self._failed_keys:
            return False

        try:
            self.model.eval()
            static_sp = torch.zeros(
                (bucket_size, *self.spatial_shape),
                device=self.device,
                dtype=self.input_dtype,
            )
            static_gl = torch.zeros(
                (bucket_size, self.global_dim),
                device=self.device,
                dtype=self.input_dtype,
            )

            # Warmup on a dedicated side stream so cuBLAS/cuDNN workspaces initialize outside capture
            side_stream = torch.cuda.Stream(device=self.device)
            side_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side_stream):
                with torch.no_grad(), torch.amp.autocast(
                    device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp
                ):
                    for _ in range(self.warmup_iters):
                        _ = self._call_model(static_sp, static_gl, max_stage=max_stage)
            torch.cuda.current_stream(self.device).wait_stream(side_stream)
            torch.cuda.synchronize(self.device)

            # Capture static execution graph into shared pool
            graph = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(graph, pool=self._graph_pool):
                with torch.amp.autocast(
                    device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp
                ):
                    static_out = self._call_model(static_sp, static_gl, max_stage=max_stage)

            torch.cuda.synchronize(self.device)
            self._captured[key] = _CapturedBucket(
                bucket_size=int(bucket_size),
                max_stage=max_stage,
                graph=graph,
                static_sp=static_sp,
                static_gl=static_gl,
                static_out=static_out,
                last_active_b=0,
            )
            return True
        except Exception as exc:
            self._failed_keys.add(key)
            warnings.warn(
                f"CudaGraphEvaluator failed to capture bucket={bucket_size}, "
                f"max_stage={max_stage}; falling back to eager inference_mode. ({exc})",
                RuntimeWarning,
                stacklevel=2,
            )
            return False

    def _run_eager(
        self,
        x_spatial: torch.Tensor,
        x_global: torch.Tensor,
        max_stage: Optional[int] = None,
        soliton_skip_threshold: Optional[float] = None,
    ) -> Any:
        self.fallback_count += 1
        sp = x_spatial.to(device=self.device, dtype=self.input_dtype, non_blocking=True)
        gl = x_global.to(device=self.device, dtype=self.input_dtype, non_blocking=True)
        with torch.inference_mode(), torch.amp.autocast(
            device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp
        ):
            return self._call_model(
                sp, gl, max_stage=max_stage, soliton_skip_threshold=soliton_skip_threshold
            )

    def _eval_single_chunk(
        self,
        x_spatial: torch.Tensor,
        x_global: torch.Tensor,
        max_stage: Optional[int],
        clone_outputs: bool,
    ) -> Any:
        B = int(x_spatial.shape[0])
        bucket = self._select_bucket(B)
        key = (bucket, max_stage)

        if key not in self._captured and not self.capture_bucket(bucket, max_stage=max_stage):
            return self._run_eager(x_spatial, x_global, max_stage=max_stage)

        entry = self._captured[key]
        sp = x_spatial.to(device=self.device, dtype=self.input_dtype, non_blocking=True)
        gl = x_global.to(device=self.device, dtype=self.input_dtype, non_blocking=True)

        # Copy live batch into static buffer and zero-pad any previously dirty tail
        entry.static_sp[:B].copy_(sp)
        entry.static_gl[:B].copy_(gl)
        if B < entry.last_active_b:
            entry.static_sp[B : entry.last_active_b].zero_()
            entry.static_gl[B : entry.last_active_b].zero_()
        entry.last_active_b = B

        entry.graph.replay()
        self.replay_count += 1
        return _slice_output(entry.static_out, B, clone=clone_outputs)

    def evaluate(
        self,
        x_spatial: torch.Tensor,
        x_global: torch.Tensor,
        max_stage: Optional[int] = None,
        soliton_skip_threshold: Optional[float] = None,
        clone_outputs: Optional[bool] = None,
    ) -> Any:
        """Evaluate a variable-length batch using captured CUDA Graphs (or graceful fallback)."""
        B = int(x_spatial.shape[0])
        if B == 0 or not self.is_cuda or soliton_skip_threshold is not None:
            return self._run_eager(
                x_spatial,
                x_global,
                max_stage=max_stage,
                soliton_skip_threshold=soliton_skip_threshold,
            )

        do_clone = self.clone_outputs if clone_outputs is None else bool(clone_outputs)
        max_b = self.buckets[-1]
        if B <= max_b:
            return self._eval_single_chunk(x_spatial, x_global, max_stage=max_stage, clone_outputs=do_clone)

        # Chunk batches exceeding largest bucket across max_bucket replays
        chunks = []
        for start in range(0, B, max_b):
            end = min(B, start + max_b)
            chunks.append(
                self._eval_single_chunk(
                    x_spatial[start:end], x_global[start:end], max_stage=max_stage, clone_outputs=True
                )
            )
        return _concat_outputs(chunks)

    def __call__(
        self,
        x_spatial: torch.Tensor,
        x_global: torch.Tensor,
        max_stage: Optional[int] = None,
        soliton_skip_threshold: Optional[float] = None,
        clone_outputs: Optional[bool] = None,
    ) -> Any:
        return self.evaluate(
            x_spatial,
            x_global,
            max_stage=max_stage,
            soliton_skip_threshold=soliton_skip_threshold,
            clone_outputs=clone_outputs,
        )

    @property
    def captured_keys(self) -> list[tuple[int, Optional[int]]]:
        return sorted(self._captured.keys(), key=lambda k: (k[0], -1 if k[1] is None else k[1]))


def benchmark_eager_vs_cudagraph(
    model: nn.Module,
    batch_sizes: Sequence[int] = (32, 128, 512),
    buckets: Sequence[int] = (16, 64, 256, 512),
    max_stage: Optional[int] = None,
    use_amp: bool = True,
    amp_dtype: Optional[torch.dtype] = None,
    warmup: int = 10,
    iters: int = 50,
) -> dict[int, dict[str, float]]:
    """Measure end-to-end wall-clock throughput: Eager PyTorch vs `CudaGraphEvaluator`."""
    device = next(model.parameters()).device
    use_cuda = device.type == "cuda" and torch.cuda.is_available()
    model.eval()

    if amp_dtype is None and use_cuda:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    evaluator = CudaGraphEvaluator(
        model,
        buckets=buckets,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        precapture=False,
        clone_outputs=True,
    )

    results: dict[int, dict[str, float]] = {}
    for bs in batch_sizes:
        x_sp = torch.randn((bs, SPATIAL_CHANNELS, 8, 8), device=device)
        x_gl = torch.rand((bs, GLOBAL_FEATURES), device=device)

        # 1. Eager benchmark
        with torch.inference_mode(), torch.amp.autocast(
            device_type="cuda", dtype=amp_dtype, enabled=use_amp and use_cuda
        ):
            for _ in range(warmup):
                evaluator._call_model(x_sp, x_gl, max_stage=max_stage)
            if use_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(iters):
                evaluator._call_model(x_sp, x_gl, max_stage=max_stage)
            if use_cuda:
                torch.cuda.synchronize(device)
            dt_eager = time.perf_counter() - t0

        # 2. CudaGraphEvaluator benchmark
        for _ in range(warmup):
            evaluator(x_sp, x_gl, max_stage=max_stage)
        if use_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            evaluator(x_sp, x_gl, max_stage=max_stage)
        if use_cuda:
            torch.cuda.synchronize(device)
        dt_graph = time.perf_counter() - t0

        eager_ms = (dt_eager / iters) * 1000.0
        graph_ms = (dt_graph / iters) * 1000.0
        eager_bps = (bs * iters) / dt_eager
        graph_bps = (bs * iters) / dt_graph
        results[int(bs)] = {
            "eager_ms": round(eager_ms, 3),
            "graph_ms": round(graph_ms, 3),
            "eager_boards_per_sec": round(eager_bps, 1),
            "graph_boards_per_sec": round(graph_bps, 1),
            "speedup": round(graph_bps / max(1e-9, eager_bps), 2),
        }
    return results


if __name__ == "__main__":
    from ..models.hopf_net import HopfConfig, HopfOthelloNet

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'}")
    configs = [
        ("HopfOthelloNet v3 (C=8, K=4)", HopfConfig(spinor_channels=8, num_stages=4, use_spinor_loop=False)),
        ("HopfV4-SpinorLoop (C=8, K=2, T=4)", HopfConfig(spinor_channels=8, num_stages=2, use_spinor_loop=True, spinor_loops=4)),
    ]
    for name, cfg in configs:
        net = HopfOthelloNet(cfg).to(dev).eval()
        print(f"\n=== {name} (BF16 AMP, buckets=(16, 64, 256, 512)) ===")
        res = benchmark_eager_vs_cudagraph(net, batch_sizes=(32, 128, 512), iters=60)
        for bs, m in res.items():
            print(
                f"  bs={bs:3d} | eager={m['eager_ms']:6.3f} ms ({m['eager_boards_per_sec']:8.1f}/s) "
                f"| graph={m['graph_ms']:6.3f} ms ({m['graph_boards_per_sec']:8.1f}/s) "
                f"| speedup={m['speedup']:.2f}x"
            )
