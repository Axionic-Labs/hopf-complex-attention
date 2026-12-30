#!/usr/bin/env python3
"""Wall-Clock Parity & Dominance Benchmark for `HopfV5-Heavy` vs `VanillaRoPE-Heavy` & `IsoFlopResNet-Heavy`.

Benchmarks:
  1. `HopfV5-Heavy` (Eager baseline — exact Stage 2 `RUN-006-EGAROUCID-SCALE` spec: 479K P, 63.4M MACs)
  2. `HopfV5-Heavy` (Optimized Algebraic PyTorch — pre-cached weights/D4 tables + 4x-fewer-FLOP ray gate + batched QK/WV)
  3. `HopfV5-Heavy` (Optimized Triton SRAM — fused zero-VRAM-round-trip HermitianCTC + Horner Ray/Perim + SwiGLU; Linux/Colab CUDA)
  4. `HopfV5-Heavy` (Optimized + CUDAGraph — single driver submission)
  5. `VanillaRoPE-Heavy` (Eager & CUDAGraph — 1.00M P, 63.6M MACs iso-FLOP Transformer)
  6. `IsoFlopResNet-Heavy` (Eager & CUDAGraph — 1.14M P, 66.2M MACs iso-FLOP ResNet)

Across `batch_size in {32, 128, 512}` and `dtype in {FP32, BF16}`, with live parity verification.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from othello_hopf.bench.cuda_graph_runner import CudaGraphEvaluator
from othello_hopf.kernels.triton_hopf_v5 import (
    TRITON_AVAILABLE,
    optimize_hopf_v5_for_inference,
)
from othello_hopf.models import (
    HopfV5Config,
    HopfV5SpinorNet,
    match_resnet_to_hopf_budget,
    match_transformer_to_hopf_budget,
)


def build_hopf_v5_cfg(tier: str = "heavy") -> HopfV5Config:
    if tier == "pruned":
        return HopfV5Config(
            in_channels=15,
            global_dim=6,
            complex_dim=32,
            num_blocks=3,
            num_heads=4,
            ffn_mult=2.0,
            stem_ray_channels=4,
            use_perimeter_stem=True,
            use_plaquette_stem=False,
            attn_mode="hermitian_ctc",
            use_stuart_landau=False,
            use_meta_plasticity=False,
            use_z2_soliton=False,
            use_keldysh_ladder=False,
            use_stability_bc=True,
            use_betti_parity=True,
            num_phase_leaves=15,
            phase_head_hidden=48,
        )
    return HopfV5Config(
        in_channels=15,
        global_dim=6,
        complex_dim=64,
        num_blocks=6,
        num_heads=8,
        ffn_mult=2.0,
        stem_ray_channels=8,
        use_perimeter_stem=True,
        use_plaquette_stem=False,
        attn_mode="hermitian_ctc",
        use_stuart_landau=False,
        use_meta_plasticity=False,
        use_z2_soliton=False,
        use_keldysh_ladder=False,
        use_stability_bc=True,
        use_betti_parity=True,
        num_phase_leaves=15,
        phase_head_hidden=64,
    )


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_throughput(
    fn: Callable[[], Any],
    *,
    batch_size: int,
    device: torch.device,
    warmup: int,
    iters: int,
) -> dict[str, float]:
    with torch.inference_mode():
        for _ in range(warmup):
            _ = fn()
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = fn()
        _sync(device)
        elapsed = time.perf_counter() - t0
    ms_per_batch = (elapsed / max(1, iters)) * 1000.0
    boards_per_sec = (batch_size * iters) / max(1e-9, elapsed)
    return {
        "ms_per_batch": round(ms_per_batch, 3),
        "boards_per_sec": round(boards_per_sec, 1),
    }


def _check_parity(
    eager_model: HopfV5SpinorNet,
    opt_model: Any,
    *,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    batch_size: int = 8,
) -> dict[str, float]:
    torch.manual_seed(1234)
    x_sp = torch.randn((batch_size, 15, 8, 8), device=device, dtype=torch.float32)
    x_gl = torch.randn((batch_size, 6), device=device, dtype=torch.float32)
    x_gl[:, 0] = torch.linspace(0.1, 0.9, batch_size, device=device)

    with torch.inference_mode(), torch.amp.autocast(
        device_type=device.type, dtype=amp_dtype, enabled=use_amp
    ):
        o_ref = eager_model(x_sp, x_gl)
        if isinstance(opt_model, CudaGraphEvaluator):
            o_opt = opt_model(x_sp, x_gl)
        else:
            o_opt = opt_model(x_sp, x_gl)

    return {
        "disc_max_err": float((o_ref.disc_diff.float() - o_opt.disc_diff.float()).abs().max().item()),
        "wdl_max_err": float((o_ref.wdl_logits.float() - o_opt.wdl_logits.float()).abs().max().item()),
        "policy_max_err": float((o_ref.policy_logits.float() - o_opt.policy_logits.float()).abs().max().item()),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark HopfV5-Heavy (Eager / Opt-PyTorch / Opt-Triton / CUDAGraph) vs VanillaRoPE-Heavy & IsoFlopResNet-Heavy."
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--tier", type=str, default="heavy", choices=["heavy", "pruned"])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 128, 512])
    parser.add_argument("--dtypes", type=str, nargs="+", default=None, choices=["fp32", "bf16"])
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--include-compile", action="store_true")
    parser.add_argument("--json-out", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    is_cuda = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(device) if is_cuda else "CPU"
    bf16_ok = bool(is_cuda and torch.cuda.is_bf16_supported())

    if args.dtypes is None:
        dtypes = ["fp32", "bf16"] if bf16_ok else ["fp32"]
    else:
        dtypes = list(args.dtypes)
        if "bf16" in dtypes and not bf16_ok:
            print("[warn] BF16 requested but not supported on this device; skipping bf16.")
            dtypes = [d for d in dtypes if d != "bf16"]

    print(
        f"[bench_hopf_v5_wallclock] device={device} ({gpu_name}) | torch={torch.__version__} | "
        f"triton={TRITON_AVAILABLE} | tier={args.tier} | bs={args.batch_sizes} | dtypes={dtypes}"
    )

    torch.manual_seed(42)
    v5_cfg = build_hopf_v5_cfg(args.tier)
    v5_eager = HopfV5SpinorNet(v5_cfg).to(device).eval()

    n_layers = 6 if args.tier == "heavy" else 4
    n_res_blocks = 8 if args.tier == "heavy" else 4
    _, tf_eager = match_transformer_to_hopf_budget(v5_eager, num_layers=n_layers, prefer_ge=True)
    tf_eager = tf_eager.to(device).eval()
    _, rn_eager = match_resnet_to_hopf_budget(
        v5_eager, num_blocks=n_res_blocks, prefer_ge=True, d4_equivariant=False
    )
    rn_eager = rn_eager.to(device).eval()

    v5_bd = v5_eager.exact_mac_breakdown()
    tf_params = sum(p.numel() for p in tf_eager.parameters())
    rn_params = sum(p.numel() for p in rn_eager.parameters())
    print(
        f"  Models: HopfV5={v5_bd['params']:,} P ({v5_bd['total_macs']/1e6:.2f}M MACs) | "
        f"VanillaRoPE={tf_params:,} P | IsoFlopResNet={rn_params:,} P"
    )

    all_results: dict[str, Any] = {
        "device": str(device),
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "triton_available": TRITON_AVAILABLE,
        "tier": args.tier,
        "hopf_v5_params": v5_bd["params"],
        "hopf_v5_macs": v5_bd["total_macs"],
        "parity": {},
        "benchmarks": {},
    }

    buckets = tuple(sorted(set(args.batch_sizes)))

    for dt_name in dtypes:
        use_amp = dt_name == "bf16" and is_cuda
        amp_dtype = torch.bfloat16 if dt_name == "bf16" else torch.float32
        print(f"\n==================== DTYPE: {dt_name.upper()} ====================")

        # Build optimized HopfV5 variants
        v5_opt_py = optimize_hopf_v5_for_inference(
            v5_eager, use_triton=False, use_cuda_graph=False, amp_dtype=amp_dtype if use_amp else None
        )
        variants: list[tuple[str, Any, bool]] = [
            ("HopfV5 (Eager)", v5_eager, False),
            ("HopfV5 (Opt-PyTorch)", v5_opt_py, False),
        ]

        if TRITON_AVAILABLE and is_cuda:
            v5_opt_triton = optimize_hopf_v5_for_inference(
                v5_eager, use_triton=True, use_cuda_graph=False, amp_dtype=amp_dtype if use_amp else None
            )
            variants.append(("HopfV5 (Opt-Triton)", v5_opt_triton, False))
        else:
            v5_opt_triton = v5_opt_py

        if is_cuda and not args.no_cuda_graph:
            cg_label = "HopfV5 (Triton+CUDAGraph)" if TRITON_AVAILABLE else "HopfV5 (Opt+CUDAGraph)"
            v5_cg = CudaGraphEvaluator(
                v5_opt_triton, buckets=buckets, use_amp=use_amp, amp_dtype=amp_dtype
            )
            variants.append((cg_label, v5_cg, True))

        if args.include_compile and hasattr(torch, "compile"):
            v5_comp = optimize_hopf_v5_for_inference(
                v5_eager,
                use_triton=TRITON_AVAILABLE,
                use_torch_compile=True,
                amp_dtype=amp_dtype if use_amp else None,
            )
            variants.append(("HopfV5 (Opt+Compile)", v5_comp, False))

        variants.append(("VanillaRoPE (Eager)", tf_eager, False))
        if is_cuda and not args.no_cuda_graph:
            variants.append(
                (
                    "VanillaRoPE (CUDAGraph)",
                    CudaGraphEvaluator(tf_eager, buckets=buckets, use_amp=use_amp, amp_dtype=amp_dtype),
                    True,
                )
            )
        variants.append(("IsoFlopResNet (Eager)", rn_eager, False))
        if is_cuda and not args.no_cuda_graph:
            variants.append(
                (
                    "IsoFlopResNet (CUDAGraph)",
                    CudaGraphEvaluator(rn_eager, buckets=buckets, use_amp=use_amp, amp_dtype=amp_dtype),
                    True,
                )
            )

        # Live parity verification on HopfV5 variants
        parity_dt: dict[str, dict[str, float]] = {}
        for name, mod, _ in variants:
            if name.startswith("HopfV5") and name != "HopfV5 (Eager)":
                err = _check_parity(v5_eager, mod, device=device, use_amp=use_amp, amp_dtype=amp_dtype)
                parity_dt[name] = err
                print(
                    f"  [parity {dt_name}] {name:28s}: disc={err['disc_max_err']:.2e} | "
                    f"wdl={err['wdl_max_err']:.2e} | pol={err['policy_max_err']:.2e}"
                )
        all_results["parity"][dt_name] = parity_dt

        # Throughput sweep across batch sizes
        dt_bench: dict[str, dict[str, dict[str, float]]] = {}
        for bs in args.batch_sizes:
            x_sp = torch.randn((bs, 15, 8, 8), device=device, dtype=torch.float32)
            x_gl = torch.randn((bs, 6), device=device, dtype=torch.float32)
            x_gl[:, 0] = 0.5
            bs_res: dict[str, dict[str, float]] = {}

            for name, mod, is_cg in variants:
                if is_cg:
                    fn = lambda m=mod, s=x_sp, g=x_gl: m(s, g)
                else:
                    fn = lambda m=mod, s=x_sp, g=x_gl, ua=use_amp, ad=amp_dtype, dev=device: (
                        _autocast_call(m, s, g, dev, ua, ad)
                    )
                bs_res[name] = _measure_throughput(
                    fn, batch_size=bs, device=device, warmup=args.warmup, iters=args.iters
                )
            dt_bench[str(bs)] = bs_res

            eager_bps = bs_res["HopfV5 (Eager)"]["boards_per_sec"]
            rope_bps = bs_res["VanillaRoPE (Eager)"]["boards_per_sec"]
            print(f"\n  --- Batch Size = {bs} ({dt_name.upper()}) ---")
            print(f"  {'Model Variant':28s} | {'ms/batch':>9s} | {'boards/s':>10s} | {'vs HopfEager':>12s} | {'vs RoPEEager':>12s}")
            print("  " + "-" * 82)
            for name, stats in bs_res.items():
                bps = stats["boards_per_sec"]
                print(
                    f"  {name:28s} | {stats['ms_per_batch']:9.3f} | {bps:10.1f} | "
                    f"{bps / max(1e-6, eager_bps):11.2f}x | {bps / max(1e-6, rope_bps):11.2f}x"
                )
        all_results["benchmarks"][dt_name] = dt_bench

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"\n[saved] {out_p}")


def _autocast_call(
    model: torch.nn.Module,
    x_sp: torch.Tensor,
    x_gl: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Any:
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        return model(x_sp, x_gl)


if __name__ == "__main__":
    main()
