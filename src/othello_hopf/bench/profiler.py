"""Exact MAC, parameter, and GPU/CPU throughput profiler for Hopf-Rotor and ResNet models.

Accurately accounts for BOTH standard PyTorch modules (Conv2d, Linear, IsotropicConv3x3) AND
custom physics/quaternion operations (Hamilton products = 16 MACs, SU(2) exp map, Hopf projection,
8-ray Kogge-Stone parallel scans, 28-ring perimeter scans, Wilson loops, Berg-Luscher Skyrmions)
so iso-FLOP comparisons against standard ConvNets/ResNets never undercount physics compute.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from ..game.features import GLOBAL_FEATURES, SPATIAL_CHANNELS
from ..models.hopf_net import HopfOthelloNet
from ..models.hopf_v5 import HopfV5SpinorNet
from ..models.resnet_baseline import D4SymmetricConv3x3
from ..models.transformer_baseline import VanillaRoPETransformer
from ..physics.operators import (
    AdaptiveZ2Soliton,
    ChiralPerimeterInflow,
    HopfBoundaryLift,
    IsotropicConv3x3,
    PlaquetteTwist,
    RayHolonomy,
)
from ..physics.spinor_loop import ComplexOmegaGammaSpinorLoop


@dataclass
class ModelProfile:
    params: int
    module_macs: int
    physics_op_macs: int
    total_macs: int
    laminar_macs: int
    expected_macs_25pct_z2: int
    stage0_macs: int

    def to_dict(self) -> dict:
        return asdict(self)


def _physics_module_extra_macs(mod: nn.Module) -> int:
    """Analytical MAC count for non-Conv/non-Linear quaternion & geometric ops inside a module."""
    if isinstance(mod, HopfBoundaryLift):
        C = mod.C
        # q_exp (10 MACs) + optional Dirichlet q_unit & blend (12 MACs) on 64*C spinors
        return 64 * C * (22 if mod.use_stability_bc else 10)

    if isinstance(mod, RayHolonomy):
        C = mod.C
        # hopf_project (10) + 2*q_exp (20) + 2*scale (8)
        # + 8 rays * 3 Kogge-Stone steps * 2 q_mul (32) = 768
        # + 8 q_rel_holonomy (128) + 4 bracketing products (16)
        return 64 * C * (10 + 20 + 8 + 768 + 128 + 16)

    if isinstance(mod, ChiralPerimeterInflow):
        C = mod.C
        # hopf_project on 64*C (10) + ring q_exp (10) + 2 dirs * 4 steps * 32 + 2 rel_hol (32) + chiral (8)
        return 64 * C * 10 + 28 * C * (10 + 256 + 32 + 8)

    if isinstance(mod, PlaquetteTwist):
        C = mod.C
        # hopf_project (64*C*10) + 112*C edge q_exp (10) + 49*C plaquettes * (3 q_mul=48 + Berg-Luscher=72)
        return 64 * C * 10 + 112 * C * 10 + 49 * C * (48 + 72)

    if isinstance(mod, AdaptiveZ2Soliton):
        C = mod.C
        # hopf_project (10) + q_exp (10) + q_mul (16) on 64*C (RayHolonomy counted on its own child!)
        return 64 * C * (10 + 10 + 16)

    if isinstance(mod, IsotropicConv3x3):
        # 3x3 depthwise conv on 8x8 board = 64 * 9 * C MACs
        return 64 * 9 * mod.channels

    if isinstance(mod, D4SymmetricConv3x3):
        # Full-channel 3x3 conv on 8x8 board = 64 * 9 * C_in * C_out MACs
        return 64 * 9 * mod.in_channels * mod.out_channels

    if isinstance(mod, ComplexOmegaGammaSpinorLoop):
        # Count ONLY non-Conv2d / non-IsotropicConv3x3 complex attention & Stuart-Landau MACs
        # (Conv2d and IsotropicConv3x3 children are counted automatically by forward hooks!)
        V = 64
        C = mod.C
        D_c = mod.D_c
        H = mod.num_heads
        d_h = mod.head_dim
        T = mod.num_loops
        one_time_phys = 8 * H * V * V + V * C * 30
        per_loop_phys_no_iso = 8 * H * V * V * d_h + 12 * H * V * V + 14 * V * D_c
        return one_time_phys + T * per_loop_phys_no_iso

    return 0


def _count_forward_macs(model: nn.Module, max_stage: int | None = None) -> tuple[int, int]:
    """Run one dummy forward pass (batch=1) and sum exact module + physics MACs."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    x_sp = torch.zeros((1, SPATIAL_CHANNELS, 8, 8), device=device, dtype=dtype)
    x_gl = torch.zeros((1, GLOBAL_FEATURES), device=device, dtype=dtype)

    mod_macs = 0
    phys_macs = 0
    handles = []

    def hook(m: nn.Module, inp, out):
        nonlocal mod_macs, phys_macs
        if isinstance(m, nn.Conv2d):
            if isinstance(out, torch.Tensor):
                _, c_out, h_out, w_out = out.shape
                k_h, k_w = m.kernel_size
                c_in_grp = m.in_channels // m.groups
                mod_macs += int(h_out * w_out * c_out * c_in_grp * k_h * k_w)
        elif isinstance(m, nn.Linear):
            if isinstance(out, torch.Tensor):
                n_pos = out.numel() // m.out_features
                mod_macs += int(n_pos * m.in_features * m.out_features)
        elif isinstance(m, D4SymmetricConv3x3):
            mod_macs += int(64 * 9 * m.in_channels * m.out_channels)
        elif isinstance(m, VanillaRoPETransformer):
            mod_macs += int(m.analytical_attention_macs())
        elif isinstance(m, HopfV5SpinorNet):
            phys_macs += int(m.analytical_extra_macs(max_stage=max_stage))
        else:
            extra = _physics_module_extra_macs(m)
            if extra:
                phys_macs += extra

    for m in model.modules():
        handles.append(m.register_forward_hook(hook))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            if isinstance(model, (HopfOthelloNet, HopfV5SpinorNet)):
                model(x_sp, x_gl, max_stage=max_stage)
            else:
                model(x_sp, x_gl)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    return mod_macs, phys_macs


def profile_model(model: nn.Module) -> ModelProfile:
    """Compute exact parameter count and MAC breakdown (full, laminar, expected 25% Z2, stage-0)."""
    params = sum(p.numel() for p in model.parameters())
    mod_full, phys_full = _count_forward_macs(model, max_stage=None)
    total_macs = mod_full + phys_full

    if isinstance(model, (HopfOthelloNet, HopfV5SpinorNet)):
        m0, p0 = _count_forward_macs(model, max_stage=0)
        stage0_macs = m0 + p0
        if isinstance(model, HopfOthelloNet):
            n_lam = model.cfg.num_stages + (1 if model.spinor_loop is not None else 0)
        else:
            n_lam = model.cfg.num_blocks
        ml, pl = _count_forward_macs(model, max_stage=n_lam)
        laminar_macs = ml + pl
        z2_delta = max(0, total_macs - laminar_macs)
        expected_25 = int(round(laminar_macs + 0.25 * z2_delta))
    else:
        stage0_macs = total_macs
        laminar_macs = total_macs
        expected_25 = total_macs

    return ModelProfile(
        params=params,
        module_macs=mod_full,
        physics_op_macs=phys_full,
        total_macs=total_macs,
        laminar_macs=laminar_macs,
        expected_macs_25pct_z2=expected_25,
        stage0_macs=stage0_macs,
    )


def benchmark_throughput(
    model: nn.Module,
    batch_sizes: tuple[int, ...] = (32, 128, 512),
    warmup: int = 5,
    iters: int = 20,
    amp: bool = True,
) -> dict[int, dict[str, float]]:
    """Measure end-to-end batched evaluation latency (ms) and throughput (boards/sec)."""
    device = next(model.parameters()).device
    use_cuda = device.type == "cuda"
    model.eval()
    results: dict[int, dict[str, float]] = {}

    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    for bs in batch_sizes:
        x_sp = torch.randn((bs, SPATIAL_CHANNELS, 8, 8), device=device)
        x_gl = torch.rand((bs, GLOBAL_FEATURES), device=device)
        with torch.no_grad(), torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp and use_cuda
        ):
            for _ in range(warmup):
                model(x_sp, x_gl)
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                model(x_sp, x_gl)
            if use_cuda:
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0

        ms_per_batch = (dt / iters) * 1000.0
        boards_per_sec = (bs * iters) / dt
        results[bs] = {
            "ms_per_batch": round(ms_per_batch, 3),
            "boards_per_sec": round(boards_per_sec, 1),
        }
    return results
