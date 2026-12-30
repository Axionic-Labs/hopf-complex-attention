"""Fused Flash-Style Triton Forward + Backward Autograd for `HopfV5SpinorNet` Training.

Eliminates the ~2.2 GB/step `[B, H, 64, 64]` activation streaming bottleneck in eager
PyTorch training backward (for 4x H100 Tier-3 SOTA pretraining & self-play) while
preserving:
  1. **Zero `[B, H, 64, 64]` saved HBM activations**: Forward saves ONLY compact row-wise
     `LSE [B, H, N]` (1 MB at B=512, H=8 instead of 2,200 MB!).
  2. **SRAM-resident backward recomputation**: `_hermitian_ctc_train_bwd_kernel` owns one
     full `(b, h)` head (`64 x 64` tile) per CTA, recomputing `(sr, si, ar, ai, rho, m,
     wr, wi)` in registers and computing exact `dQ, dK, dV` (zero atomics!) plus exact
     reduced gradients `d_bias [H, 64, 64]`, `d_phi [H, 64, 64]`, `d_lam [H]`, `d_eta [H]`,
     and optional `d_delta_omega [B, H]` & `d_delta_gamma [B, H]`.
  3. **Triton 3.8.0+ strict compliance**: Zero `k: tl.constexpr = ...` inside `tl.static_range`,
     `2*tl.sigmoid(2x) - 1` instead of `tl.tanh`, TensorCore-aligned `BLOCK_D2 = 16` for
     `d_h = 8` (`HopfV5-Heavy` & `HopfV5-XL`) plus general `d_h` support.
  4. **100% `state_dict()` & Optimizer Compatibility**: `enable_triton_training(model)`
     shares the EXACT `nn.Parameter` objects and module attribute names of
     `HopfV5SpinorNet` (`RMSNorm -> TrainingRMSNorm` using native `F.rms_norm`, fixing the
     silent BF16->FP32 promotion bug during training too!, and `HermitianCTCAttention ->
     TrainingHermitianCTCAttention`).
  5. **Bit-Tight Windows/CPU Fallback & Mirror Verification**: Runs an exact autograd
     PyTorch fallback when `triton` is unavailable, plus exports
     `_triton_train_fwd_bwd_math_mirror()` so unit tests verify the exact SRAM-recomputed
     Triton backward calculus to `< 1e-5` even on non-Triton hosts!
"""

from __future__ import annotations

import copy
import inspect
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.hopf_v5 import (
    HermitianCTCAttention,
    HopfV5SpinorNet,
)
from ..models.transformer_baseline import RMSNorm

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
    try:
        _TRITON_DOT_HAS_INPUT_PRECISION = "input_precision" in inspect.signature(tl.dot).parameters
    except Exception:
        _TRITON_DOT_HAS_INPUT_PRECISION = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False
    _TRITON_DOT_HAS_INPUT_PRECISION = False


_ATTN_MODE_TO_INT = {
    "hermitian_ctc": 0,
    "hybrid_phase": 1,
    "real_softmax": 2,
}


def _next_power_of_2(x: int) -> int:
    v = 1
    while v < x:
        v <<= 1
    return v


# ---------------------------------------------------------------------------
# 1. Fused SRAM-Resident Triton Training Forward & Backward Kernels
# ---------------------------------------------------------------------------

if TRITON_AVAILABLE:

    @triton.jit
    def _hermitian_ctc_train_fwd_kernel(
        QKV_ptr,
        Bias_ptr,
        Cos_ptr,
        Sin_ptr,
        R_ptr,
        Ring_ptr,
        DOmega_ptr,
        DGamma_ptr,
        Lam_ptr,
        Eta_ptr,
        Out_ptr,
        LSE_ptr,
        stride_qkv_b,
        stride_qkv_n,
        stride_qkv_3,
        stride_qkv_h,
        stride_qkv_d,
        stride_geo_h,
        stride_geo_m,
        stride_geo_n,
        stride_r_m,
        stride_r_n,
        stride_dom_b,
        stride_dom_h,
        stride_dg_b,
        stride_dg_h,
        stride_o_b,
        stride_o_n,
        stride_o_h,
        stride_o_d,
        stride_lse_b,
        stride_lse_h,
        stride_lse_n,
        N: tl.constexpr,
        H: tl.constexpr,
        D_H: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_D2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ATTN_MODE: tl.constexpr,
        HAS_DELTA_OMEGA: tl.constexpr,
        HAS_DELTA_GAMMA: tl.constexpr,
        USE_IEEE_FP32: tl.constexpr,
    ):
        """Flash-style SRAM-resident forward kernel saving ONLY row-wise `LSE [B, H, N]`."""
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d2 = tl.arange(0, BLOCK_D2)

        mask_m = offs_m < N
        mask_n = offs_n < N

        is_re = offs_d2 < D_H
        is_im = (offs_d2 >= HALF_D) & (offs_d2 < HALF_D + D_H)
        mask_d2 = is_re | is_im
        col_phys = tl.where(is_re, offs_d2, offs_d2 - HALF_D + D_H)
        col_swap = tl.where(is_re, offs_d2 + D_H, offs_d2 - HALF_D)
        sign_k_swap = tl.where(is_re, 1.0, -1.0)  # [+ki, -kr]
        sign_v_swap = tl.where(is_re, -1.0, 1.0)  # [-vi, +vr]

        # 1. Load pre-scaled Q_ri [BLOCK_M, BLOCK_D2]
        q_base = QKV_ptr + b * stride_qkv_b + h * stride_qkv_h
        q_ri = tl.load(
            q_base + offs_m[:, None] * stride_qkv_n + col_phys[None, :] * stride_qkv_d,
            mask=mask_m[:, None] & mask_d2[None, :],
            other=0.0,
        )
        if HAS_DELTA_OMEGA:
            q_swap_raw = tl.load(
                q_base + offs_m[:, None] * stride_qkv_n + col_swap[None, :] * stride_qkv_d,
                mask=mask_m[:, None] & mask_d2[None, :],
                other=0.0,
            )
            q_swap_f = q_swap_raw.to(tl.float32) * sign_v_swap[None, :]  # [-qi, +qr]
            dom = tl.load(DOmega_ptr + b * stride_dom_b + h * stride_dom_h).to(tl.float32)
            rn = tl.load(Ring_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            ang = dom * rn[:, None]
            q_ri = (q_ri.to(tl.float32) * tl.cos(ang) + q_swap_f * tl.sin(ang)).to(q_ri.dtype)

        # 2. Load K_ri & K_swap [BLOCK_N, BLOCK_D2]
        k_base = QKV_ptr + b * stride_qkv_b + stride_qkv_3 + h * stride_qkv_h
        k_ri = tl.load(
            k_base + offs_n[:, None] * stride_qkv_n + col_phys[None, :] * stride_qkv_d,
            mask=mask_n[:, None] & mask_d2[None, :],
            other=0.0,
        )
        k_swap_raw = tl.load(
            k_base + offs_n[:, None] * stride_qkv_n + col_swap[None, :] * stride_qkv_d,
            mask=mask_n[:, None] & mask_d2[None, :],
            other=0.0,
        )
        k_swap = (k_swap_raw.to(tl.float32) * sign_k_swap[None, :]).to(k_ri.dtype)

        # 3. Complex Hermitian inner product (sr, si) in FP32 accumulators
        if USE_IEEE_FP32:
            sr = tl.dot(q_ri, tl.trans(k_ri), input_precision="ieee")
            si = tl.dot(q_ri, tl.trans(k_swap), input_precision="ieee")
        else:
            sr = tl.dot(q_ri, tl.trans(k_ri))
            si = tl.dot(q_ri, tl.trans(k_swap))

        # 4. Load D4 pairwise geometry tiles [BLOCK_M, BLOCK_N]
        geo_offs = h * stride_geo_h + offs_m[:, None] * stride_geo_m + offs_n[None, :] * stride_geo_n
        geo_mask = mask_m[:, None] & mask_n[None, :]
        bias_b = tl.load(Bias_ptr + geo_offs, mask=geo_mask, other=0.0).to(tl.float32)
        cos_p = tl.load(Cos_ptr + geo_offs, mask=geo_mask, other=1.0).to(tl.float32)
        sin_p = tl.load(Sin_ptr + geo_offs, mask=geo_mask, other=0.0).to(tl.float32)

        if HAS_DELTA_GAMMA:
            dg_raw = tl.load(DGamma_ptr + b * stride_dg_b + h * stride_dg_h).to(tl.float32)
            d_gamma = 0.5 * (2.0 * tl.sigmoid(2.0 * dg_raw) - 1.0)
            r_mat = tl.load(
                R_ptr + offs_m[:, None] * stride_r_m + offs_n[None, :] * stride_r_n,
                mask=geo_mask,
                other=0.0,
            ).to(tl.float32)
            bias_b = bias_b - d_gamma * r_mat

        # 5. Fused CTC / Hybrid-Phase / Softmax in SRAM + store compact LSE [B, H, N]
        ar = sr * cos_p - si * sin_p
        if ATTN_MODE == 0:
            ai = sr * sin_p + si * cos_p
            a_mag = tl.sqrt(ar * ar + ai * ai + 1.0e-4)
            lam = tl.load(Lam_ptr + h).to(tl.float32)
            eta = tl.load(Eta_ptr + h).to(tl.float32)
            env = ar + lam * a_mag + bias_b
            env = tl.where(mask_n[None, :], env, -1.0e9)
            env_max = tl.max(env, axis=1)
            p = tl.exp(env - env_max[:, None])
            p_sum = tl.sum(p, axis=1)
            lse = env_max + tl.log(p_sum)
            m = p / p_sum[:, None]
            inv_mag = eta / a_mag
            wr = m * ((1.0 - eta) + ar * inv_mag)
            wi = m * (ai * inv_mag)
        elif ATTN_MODE == 1:
            env = tl.where(mask_n[None, :], ar + bias_b, -1.0e9)
            env_max = tl.max(env, axis=1)
            p = tl.exp(env - env_max[:, None])
            p_sum = tl.sum(p, axis=1)
            lse = env_max + tl.log(p_sum)
            m = p / p_sum[:, None]
            wr = m * cos_p
            wi = m * sin_p
        else:
            env = tl.where(mask_n[None, :], ar + bias_b, -1.0e9)
            env_max = tl.max(env, axis=1)
            p = tl.exp(env - env_max[:, None])
            p_sum = tl.sum(p, axis=1)
            lse = env_max + tl.log(p_sum)
            wr = p / p_sum[:, None]
            wi = wr

        tl.store(
            LSE_ptr + b * stride_lse_b + h * stride_lse_h + offs_m * stride_lse_n,
            lse,
            mask=mask_m,
        )

        # 6. Complex value transport W @ V in SRAM
        v_base = QKV_ptr + b * stride_qkv_b + 2 * stride_qkv_3 + h * stride_qkv_h
        v_ri = tl.load(
            v_base + offs_n[:, None] * stride_qkv_n + col_phys[None, :] * stride_qkv_d,
            mask=mask_n[:, None] & mask_d2[None, :],
            other=0.0,
        )
        io_dtype = v_ri.dtype
        wr_t = wr.to(io_dtype)
        if USE_IEEE_FP32:
            out_ri = tl.dot(wr_t, v_ri, input_precision="ieee")
        else:
            out_ri = tl.dot(wr_t, v_ri)

        if ATTN_MODE != 2:
            v_swap_raw = tl.load(
                v_base + offs_n[:, None] * stride_qkv_n + col_swap[None, :] * stride_qkv_d,
                mask=mask_n[:, None] & mask_d2[None, :],
                other=0.0,
            )
            v_nivr = (v_swap_raw.to(tl.float32) * sign_v_swap[None, :]).to(io_dtype)
            wi_t = wi.to(io_dtype)
            if USE_IEEE_FP32:
                out_ri = out_ri + tl.dot(wi_t, v_nivr, input_precision="ieee")
            else:
                out_ri = out_ri + tl.dot(wi_t, v_nivr)

        o_base = Out_ptr + b * stride_o_b + h * stride_o_h
        tl.store(
            o_base + offs_m[:, None] * stride_o_n + col_phys[None, :] * stride_o_d,
            out_ri.to(io_dtype),
            mask=mask_m[:, None] & mask_d2[None, :],
        )

    @triton.jit
    def _hermitian_ctc_train_bwd_kernel(
        QKV_ptr,
        dO_ptr,
        LSE_ptr,
        Bias_ptr,
        Cos_ptr,
        Sin_ptr,
        R_ptr,
        Ring_ptr,
        DOmega_ptr,
        DGamma_ptr,
        Lam_ptr,
        Eta_ptr,
        dQKV_ptr,
        dBiasPart_ptr,
        dPhiPart_ptr,
        dLamBH_ptr,
        dEtaBH_ptr,
        dDOmega_ptr,
        dDGamma_ptr,
        stride_qkv_b,
        stride_qkv_n,
        stride_qkv_3,
        stride_qkv_h,
        stride_qkv_d,
        stride_do_b,
        stride_do_n,
        stride_do_h,
        stride_do_d,
        stride_lse_b,
        stride_lse_h,
        stride_lse_n,
        stride_geo_h,
        stride_geo_m,
        stride_geo_n,
        stride_r_m,
        stride_r_n,
        stride_dom_b,
        stride_dom_h,
        stride_dg_b,
        stride_dg_h,
        stride_part_s,
        stride_part_h,
        stride_part_m,
        stride_part_n,
        N: tl.constexpr,
        H: tl.constexpr,
        D_H: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_D2: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        ATTN_MODE: tl.constexpr,
        HAS_DELTA_OMEGA: tl.constexpr,
        HAS_DELTA_GAMMA: tl.constexpr,
        USE_IEEE_FP32: tl.constexpr,
    ):
        """Flash-style single-CTA-per-(b, h) SRAM-resident backward kernel for N <= 64.

        Zero `[B, H, 64, 64]` HBM round-trips and ZERO atomics on `dQ, dK, dV`!
        Uses split-bucket FP32 atomic reduction (`NUM_SPLITS` buckets) for tiny `[H, N, N]`
        `d_bias` & `d_phi` tables, and lock-free `[B, H]` stores for `d_lam` & `d_eta`.
        """
        pid_bh = tl.program_id(0)
        b = pid_bh // H
        h = pid_bh % H
        split_id = b % NUM_SPLITS

        offs = tl.arange(0, BLOCK_N)
        offs_d2 = tl.arange(0, BLOCK_D2)
        mask_n = offs < N
        mask_2d = mask_n[:, None] & mask_n[None, :]

        is_re = offs_d2 < D_H
        is_im = (offs_d2 >= HALF_D) & (offs_d2 < HALF_D + D_H)
        mask_d2 = is_re | is_im
        col_phys = tl.where(is_re, offs_d2, offs_d2 - HALF_D + D_H)
        col_swap = tl.where(is_re, offs_d2 + D_H, offs_d2 - HALF_D)
        sign_k_swap = tl.where(is_re, 1.0, -1.0)  # [+im, -re]
        sign_v_swap = tl.where(is_re, -1.0, 1.0)  # [-im, +re]

        # 1. Load Q, K, V, dO (all [BLOCK_N, BLOCK_D2]) & saved LSE [BLOCK_N] into SRAM
        q_base = QKV_ptr + b * stride_qkv_b + h * stride_qkv_h
        k_base = QKV_ptr + b * stride_qkv_b + stride_qkv_3 + h * stride_qkv_h
        v_base = QKV_ptr + b * stride_qkv_b + 2 * stride_qkv_3 + h * stride_qkv_h
        do_base = dO_ptr + b * stride_do_b + h * stride_do_h

        q_orig = tl.load(
            q_base + offs[:, None] * stride_qkv_n + col_phys[None, :] * stride_qkv_d,
            mask=mask_n[:, None] & mask_d2[None, :],
            other=0.0,
        )
        io_dtype = q_orig.dtype
        q_orig_swap_raw = tl.load(
            q_base + offs[:, None] * stride_qkv_n + col_swap[None, :] * stride_qkv_d,
            mask=mask_n[:, None] & mask_d2[None, :],
            other=0.0,
        )
        q_orig_nivr_f = q_orig_swap_raw.to(tl.float32) * sign_v_swap[None, :]  # [-qi, +qr]

        if HAS_DELTA_OMEGA:
            dom = tl.load(DOmega_ptr + b * stride_dom_b + h * stride_dom_h).to(tl.float32)
            rn = tl.load(Ring_ptr + offs, mask=mask_n, other=0.0).to(tl.float32)
            ang = dom * rn[:, None]
            c_om = tl.cos(ang)
            s_om = tl.sin(ang)
            q_orig_f = q_orig.to(tl.float32)
            q_ri = (q_orig_f * c_om + q_orig_nivr_f * s_om).to(io_dtype)
            q_nivr = (q_orig_nivr_f * c_om - q_orig_f * s_om).to(io_dtype)
        else:
            q_ri = q_orig
            q_nivr = q_orig_nivr_f.to(io_dtype)

        k_ri = tl.load(
            k_base + offs[:, None] * stride_qkv_n + col_phys[None, :] * stride_qkv_d,
            mask=mask_n[:, None] & mask_d2[None, :],
            other=0.0,
        )
        k_swap_raw = tl.load(
            k_base + offs[:, None] * stride_qkv_n + col_swap[None, :] * stride_qkv_d,
            mask=mask_n[:, None] & mask_d2[None, :],
            other=0.0,
        )
        k_swap = (k_swap_raw.to(tl.float32) * sign_k_swap[None, :]).to(io_dtype)

        v_ri = tl.load(
            v_base + offs[:, None] * stride_qkv_n + col_phys[None, :] * stride_qkv_d,
            mask=mask_n[:, None] & mask_d2[None, :],
            other=0.0,
        )
        v_swap_raw = tl.load(
            v_base + offs[:, None] * stride_qkv_n + col_swap[None, :] * stride_qkv_d,
            mask=mask_n[:, None] & mask_d2[None, :],
            other=0.0,
        )
        v_nivr = (v_swap_raw.to(tl.float32) * sign_v_swap[None, :]).to(io_dtype)

        do_ri = tl.load(
            do_base + offs[:, None] * stride_do_n + col_phys[None, :] * stride_do_d,
            mask=mask_n[:, None] & mask_d2[None, :],
            other=0.0,
        )
        do_swap_raw = tl.load(
            do_base + offs[:, None] * stride_do_n + col_swap[None, :] * stride_do_d,
            mask=mask_n[:, None] & mask_d2[None, :],
            other=0.0,
        )
        do_conj_swap = (do_swap_raw.to(tl.float32) * sign_k_swap[None, :]).to(io_dtype)  # [+do_i, -do_r]

        lse = tl.load(
            LSE_ptr + b * stride_lse_b + h * stride_lse_h + offs * stride_lse_n,
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)

        # 2. Recompute forward (sr, si, ar, ai, rho, m, wr, wi) directly in SRAM registers
        if USE_IEEE_FP32:
            sr = tl.dot(q_ri, tl.trans(k_ri), input_precision="ieee")
            si = tl.dot(q_ri, tl.trans(k_swap), input_precision="ieee")
        else:
            sr = tl.dot(q_ri, tl.trans(k_ri))
            si = tl.dot(q_ri, tl.trans(k_swap))

        geo_offs = h * stride_geo_h + offs[:, None] * stride_geo_m + offs[None, :] * stride_geo_n
        bias_b = tl.load(Bias_ptr + geo_offs, mask=mask_2d, other=0.0).to(tl.float32)
        cos_p = tl.load(Cos_ptr + geo_offs, mask=mask_2d, other=1.0).to(tl.float32)
        sin_p = tl.load(Sin_ptr + geo_offs, mask=mask_2d, other=0.0).to(tl.float32)

        if HAS_DELTA_GAMMA:
            dg_raw = tl.load(DGamma_ptr + b * stride_dg_b + h * stride_dg_h).to(tl.float32)
            tanh_dg = 2.0 * tl.sigmoid(2.0 * dg_raw) - 1.0
            d_gamma = 0.5 * tanh_dg
            r_mat = tl.load(
                R_ptr + offs[:, None] * stride_r_m + offs[None, :] * stride_r_n,
                mask=mask_2d,
                other=0.0,
            ).to(tl.float32)
            bias_eff = bias_b - d_gamma * r_mat
        else:
            bias_eff = bias_b

        ar = sr * cos_p - si * sin_p
        ai = sr * sin_p + si * cos_p

        if ATTN_MODE == 0:
            rho = tl.sqrt(ar * ar + ai * ai + 1.0e-4)
            lam = tl.load(Lam_ptr + h).to(tl.float32)
            eta = tl.load(Eta_ptr + h).to(tl.float32)
            env = ar + lam * rho + bias_eff
            m = tl.where(mask_2d, tl.exp(env - lse[:, None]), 0.0)
            # Keep peak live [64, 64] FP32 tiles minimal across Step 3/4 tl.dots (avoid holding c_hat_r/i live)
            inv_rho_w = eta / rho
            wr = m * ((1.0 - eta) + ar * inv_rho_w)
            wi = m * (ai * inv_rho_w)
        elif ATTN_MODE == 1:
            env = ar + bias_eff
            m = tl.where(mask_2d, tl.exp(env - lse[:, None]), 0.0)
            wr = m * cos_p
            wi = m * sin_p
        else:
            env = ar + bias_eff
            m = tl.where(mask_2d, tl.exp(env - lse[:, None]), 0.0)
            wr = m
            wi = m

        # 3. Compute exact dV_ri = W_r^T @ dO_ri + W_i^T @ dO_conj_swap -> direct store (0 atomics!)
        wr_t = wr.to(io_dtype)
        if USE_IEEE_FP32:
            dv_ri = tl.dot(tl.trans(wr_t), do_ri, input_precision="ieee")
        else:
            dv_ri = tl.dot(tl.trans(wr_t), do_ri)
        if ATTN_MODE != 2:
            wi_t = wi.to(io_dtype)
            if USE_IEEE_FP32:
                dv_ri = dv_ri + tl.dot(tl.trans(wi_t), do_conj_swap, input_precision="ieee")
            else:
                dv_ri = dv_ri + tl.dot(tl.trans(wi_t), do_conj_swap)

        dv_base = dQKV_ptr + b * stride_qkv_b + 2 * stride_qkv_3 + h * stride_qkv_h
        tl.store(
            dv_base + offs[:, None] * stride_qkv_n + col_phys[None, :] * stride_qkv_d,
            dv_ri.to(io_dtype),
            mask=mask_n[:, None] & mask_d2[None, :],
        )

        # 4. Compute dW_r = dO_ri @ V_ri^T, dW_i = dO_ri @ V_nivr^T in SRAM registers
        if USE_IEEE_FP32:
            dw_r = tl.dot(do_ri, tl.trans(v_ri), input_precision="ieee")
            dw_i = tl.dot(do_ri, tl.trans(v_nivr), input_precision="ieee")
        else:
            dw_r = tl.dot(do_ri, tl.trans(v_ri))
            dw_i = tl.dot(do_ri, tl.trans(v_nivr))
        dw_r = tl.where(mask_2d, dw_r, 0.0)
        dw_i = tl.where(mask_2d, dw_i, 0.0)

        # 5. Backprop through CTC / Hybrid-Phase / Softmax -> (de, da_r, da_i, d_phi, d_lam, d_eta)
        if ATTN_MODE == 0:
            # Recompute inv_rho & unit phasor c_hat inline (zero spill across Step 3/4 MMA dots!)
            inv_rho = 1.0 / rho
            c_hat_r = ar * inv_rho
            c_hat_i = ai * inv_rho
            dm = dw_r * ((1.0 - eta) + eta * c_hat_r) + dw_i * (eta * c_hat_i)
            row_dot = tl.sum(m * dm, axis=1)
            de = m * (dm - row_dot[:, None])

            # Consume rho immediately for d_lam so rho register tile frees before da_r/da_i/d_phi
            d_lam_val = tl.sum(de * rho)
            d_eta_val = tl.sum(m * (dw_r * (c_hat_r - 1.0) + dw_i * c_hat_i))
            tl.store(dLamBH_ptr + b * H + h, d_lam_val)
            tl.store(dEtaBH_ptr + b * H + h, d_eta_val)

            g_r = m * eta * dw_r
            g_i = m * eta * dw_i
            alpha_rad = g_r * c_hat_r + g_i * c_hat_i
            da_r = de * (1.0 + lam * c_hat_r) + (g_r - alpha_rad * c_hat_r) * inv_rho
            da_i = de * (lam * c_hat_i) + (g_i - alpha_rad * c_hat_i) * inv_rho
            d_phi = da_i * ar - da_r * ai
        elif ATTN_MODE == 1:
            dm = dw_r * cos_p + dw_i * sin_p
            row_dot = tl.sum(m * dm, axis=1)
            de = m * (dm - row_dot[:, None])
            da_r = de
            da_i = tl.zeros([BLOCK_N, BLOCK_N], dtype=tl.float32)
            d_phi = -de * ai + m * (dw_i * cos_p - dw_r * sin_p)
        else:
            dm = dw_r
            row_dot = tl.sum(m * dm, axis=1)
            de = m * (dm - row_dot[:, None])
            da_r = de
            da_i = tl.zeros([BLOCK_N, BLOCK_N], dtype=tl.float32)
            d_phi = -de * ai

        # Accumulate pairwise [H, N, N] gradients into split-bucket FP32 buffers
        part_offs = (
            split_id * stride_part_s
            + h * stride_part_h
            + offs[:, None] * stride_part_m
            + offs[None, :] * stride_part_n
        )
        tl.atomic_add(dBiasPart_ptr + part_offs, de, mask=mask_2d)
        tl.atomic_add(dPhiPart_ptr + part_offs, d_phi, mask=mask_2d)

        if HAS_DELTA_GAMMA:
            d_tgamma = -tl.sum(de * r_mat)
            d_dg_val = 0.5 * (1.0 - tanh_dg * tanh_dg) * d_tgamma
            tl.store(dDGamma_ptr + b * stride_dg_b + h * stride_dg_h, d_dg_val)

        # 6. Inverse D4 phase rotation -> (dS_r, dS_i)
        ds_r = da_r * cos_p + da_i * sin_p
        ds_i = -da_r * sin_p + da_i * cos_p

        # 7. Compute exact dK_ri = dS_r^T @ Q_ri + dS_i^T @ Q_nivr -> direct store (0 atomics!)
        ds_r_t = ds_r.to(io_dtype)
        ds_i_t = ds_i.to(io_dtype)
        if USE_IEEE_FP32:
            dk_ri = tl.dot(tl.trans(ds_r_t), q_ri, input_precision="ieee") + tl.dot(
                tl.trans(ds_i_t), q_nivr, input_precision="ieee"
            )
        else:
            dk_ri = tl.dot(tl.trans(ds_r_t), q_ri) + tl.dot(tl.trans(ds_i_t), q_nivr)

        dk_base = dQKV_ptr + b * stride_qkv_b + stride_qkv_3 + h * stride_qkv_h
        tl.store(
            dk_base + offs[:, None] * stride_qkv_n + col_phys[None, :] * stride_qkv_d,
            dk_ri.to(io_dtype),
            mask=mask_n[:, None] & mask_d2[None, :],
        )

        # 8. Compute exact dQ_orig_ri (and optional d_delta_omega via U(1) Lie derivative!)
        if HAS_DELTA_OMEGA:
            d_ang_i = tl.sum(ds_r * si - ds_i * sr, axis=1)
            d_dom_val = tl.sum(d_ang_i * rn)
            tl.store(dDOmega_ptr + b * stride_dom_b + h * stride_dom_h, d_dom_val)
            ds_r_q = (ds_r * c_om - ds_i * s_om).to(io_dtype)
            ds_i_q = (ds_i * c_om + ds_r * s_om).to(io_dtype)
        else:
            ds_r_q = ds_r_t
            ds_i_q = ds_i_t

        if USE_IEEE_FP32:
            dq_ri = tl.dot(ds_r_q, k_ri, input_precision="ieee") + tl.dot(
                ds_i_q, k_swap, input_precision="ieee"
            )
        else:
            dq_ri = tl.dot(ds_r_q, k_ri) + tl.dot(ds_i_q, k_swap)

        dq_base = dQKV_ptr + b * stride_qkv_b + h * stride_qkv_h
        tl.store(
            dq_base + offs[:, None] * stride_qkv_n + col_phys[None, :] * stride_qkv_d,
            dq_ri.to(io_dtype),
            mask=mask_n[:, None] & mask_d2[None, :],
        )


# ---------------------------------------------------------------------------
# 2. Pure-PyTorch Exact Mirror of the Triton SRAM Forward + Backward Calculus
# ---------------------------------------------------------------------------


def _triton_train_fwd_bwd_math_mirror(
    qkv_packed: torch.Tensor,
    bias_b: torch.Tensor,
    phi: torch.Tensor,
    lam: Optional[torch.Tensor],
    eta: Optional[torch.Tensor],
    do_heads: torch.Tensor,
    *,
    r_mat: Optional[torch.Tensor] = None,
    ring_norm: Optional[torch.Tensor] = None,
    delta_omega: Optional[torch.Tensor] = None,
    delta_gamma: Optional[torch.Tensor] = None,
    attn_mode: str = "hermitian_ctc",
) -> dict[str, Optional[torch.Tensor]]:
    """Exact pure-PyTorch mirror of `_hermitian_ctc_train_fwd_kernel` + `_hermitian_ctc_train_bwd_kernel`.

    Mirrors EVERY index mapping (`col_phys`, `col_swap`, `sign_k_swap`, `sign_v_swap`),
    saved `LSE`, SRAM recomputation `m = exp(env - lse)`, packed `tl.dot` expressions for
    `dV, dW, dK, dQ`, and exact U(1) Lie derivatives for `d_phi`, `d_delta_omega`, `d_delta_gamma`.
    Enables `< 1e-5` mathematical verification of the Triton backward kernel even on Windows!
    """
    B, N, _, H, two_d = qkv_packed.shape
    d_h = two_d // 2
    half_d = max(8, _next_power_of_2(d_h))
    block_d2 = 2 * half_d
    dev = qkv_packed.device

    offs_d2 = torch.arange(block_d2, device=dev)
    is_re = offs_d2 < d_h
    is_im = (offs_d2 >= half_d) & (offs_d2 < half_d + d_h)
    mask_d2 = (is_re | is_im).float()
    col_phys = torch.where(is_re, offs_d2, (offs_d2 - half_d + d_h).clamp(0, two_d - 1))
    col_swap = torch.where(is_re, (offs_d2 + d_h).clamp(0, two_d - 1), (offs_d2 - half_d).clamp(0, two_d - 1))
    sign_k_swap = torch.where(is_re, 1.0, -1.0)
    sign_v_swap = torch.where(is_re, -1.0, 1.0)

    def _pack(t_bhnd: torch.Tensor) -> torch.Tensor:
        return t_bhnd.index_select(-1, col_phys) * mask_d2

    def _unpack(t_pad: torch.Tensor) -> torch.Tensor:
        return torch.cat([t_pad[..., :d_h], t_pad[..., half_d : half_d + d_h]], dim=-1)

    q_src = qkv_packed[:, :, 0].permute(0, 2, 1, 3).float()
    k_src = qkv_packed[:, :, 1].permute(0, 2, 1, 3).float()
    v_src = qkv_packed[:, :, 2].permute(0, 2, 1, 3).float()
    do_src = do_heads.permute(0, 2, 1, 3).float()

    q_orig = _pack(q_src)
    q_orig_nivr = q_src.index_select(-1, col_swap) * mask_d2 * sign_v_swap
    has_dom = delta_omega is not None and ring_norm is not None
    if has_dom:
        assert delta_omega is not None and ring_norm is not None
        rn = ring_norm.float().reshape(1, 1, N, 1)
        ang = delta_omega.float().view(B, H, 1, 1) * rn
        c_om, s_om = torch.cos(ang), torch.sin(ang)
        q_ri = q_orig * c_om + q_orig_nivr * s_om
        q_nivr = q_orig_nivr * c_om - q_orig * s_om
    else:
        rn = c_om = s_om = None
        q_ri = q_orig
        q_nivr = q_orig_nivr

    k_ri = _pack(k_src)
    k_swap = k_src.index_select(-1, col_swap) * mask_d2 * sign_k_swap
    v_ri = _pack(v_src)
    v_nivr = v_src.index_select(-1, col_swap) * mask_d2 * sign_v_swap
    do_ri = _pack(do_src)
    do_conj_swap = do_src.index_select(-1, col_swap) * mask_d2 * sign_k_swap

    cos_p = torch.cos(phi.float()).view(1, H, N, N)
    sin_p = torch.sin(phi.float()).view(1, H, N, N)
    bb = bias_b.float().view(1, H, N, N)

    has_dg = delta_gamma is not None and r_mat is not None
    if has_dg:
        assert delta_gamma is not None and r_mat is not None
        tanh_dg = 2.0 * torch.sigmoid(2.0 * delta_gamma.float()) - 1.0
        rm = r_mat.float().view(1, 1, N, N)
        bias_eff = bb - (0.5 * tanh_dg).view(B, H, 1, 1) * rm
    else:
        tanh_dg = rm = None
        bias_eff = bb

    # --- Forward (saves ONLY LSE!) ---
    sr = torch.matmul(q_ri, k_ri.transpose(-2, -1))
    si = torch.matmul(q_ri, k_swap.transpose(-2, -1))
    ar = sr * cos_p - si * sin_p
    ai = sr * sin_p + si * cos_p

    if attn_mode == "hermitian_ctc":
        assert lam is not None and eta is not None
        lam_v = lam.float().view(1, H, 1, 1)
        eta_v = eta.float().view(1, H, 1, 1)
        rho = torch.sqrt(ar * ar + ai * ai + 1.0e-4)
        env = ar + lam_v * rho + bias_eff
        lse = torch.logsumexp(env, dim=-1)
        m = torch.exp(env - lse.unsqueeze(-1))
        inv_rho = 1.0 / rho
        c_hat_r = ar * inv_rho
        c_hat_i = ai * inv_rho
        wr = m * ((1.0 - eta_v) + eta_v * c_hat_r)
        wi = m * (eta_v * c_hat_i)
        out_pad = torch.matmul(wr, v_ri) + torch.matmul(wi, v_nivr)
    elif attn_mode == "hybrid_phase":
        env = ar + bias_eff
        lse = torch.logsumexp(env, dim=-1)
        m = torch.exp(env - lse.unsqueeze(-1))
        wr = m * cos_p
        wi = m * sin_p
        out_pad = torch.matmul(wr, v_ri) + torch.matmul(wi, v_nivr)
    else:
        env = ar + bias_eff
        lse = torch.logsumexp(env, dim=-1)
        m = torch.exp(env - lse.unsqueeze(-1))
        wr = m
        wi = None
        out_pad = torch.matmul(wr, v_ri)

    out_heads = _unpack(out_pad).transpose(1, 2).contiguous().to(qkv_packed.dtype)

    # --- Backward (exact SRAM recomputation using saved LSE!) ---
    dv_pad = torch.matmul(wr.transpose(-2, -1), do_ri)
    if wi is not None:
        dv_pad = dv_pad + torch.matmul(wi.transpose(-2, -1), do_conj_swap)

    dw_r = torch.matmul(do_ri, v_ri.transpose(-2, -1))
    dw_i = torch.matmul(do_ri, v_nivr.transpose(-2, -1))

    d_lam: Optional[torch.Tensor] = None
    d_eta: Optional[torch.Tensor] = None
    if attn_mode == "hermitian_ctc":
        dm = dw_r * ((1.0 - eta_v) + eta_v * c_hat_r) + dw_i * (eta_v * c_hat_i)
        row_dot = (m * dm).sum(dim=-1, keepdim=True)
        de = m * (dm - row_dot)
        g_r = m * eta_v * dw_r
        g_i = m * eta_v * dw_i
        alpha_rad = g_r * c_hat_r + g_i * c_hat_i
        da_r = de * (1.0 + lam_v * c_hat_r) + (g_r - alpha_rad * c_hat_r) * inv_rho
        da_i = de * (lam_v * c_hat_i) + (g_i - alpha_rad * c_hat_i) * inv_rho
        d_phi_mat = da_i * ar - da_r * ai
        d_lam = (de * rho).sum(dim=(0, 2, 3))
        d_eta = (m * (dw_r * (c_hat_r - 1.0) + dw_i * c_hat_i)).sum(dim=(0, 2, 3))
    elif attn_mode == "hybrid_phase":
        dm = dw_r * cos_p + dw_i * sin_p
        row_dot = (m * dm).sum(dim=-1, keepdim=True)
        de = m * (dm - row_dot)
        da_r = de
        da_i = torch.zeros_like(de)
        d_phi_mat = -de * ai + m * (dw_i * cos_p - dw_r * sin_p)
    else:
        dm = dw_r
        row_dot = (m * dm).sum(dim=-1, keepdim=True)
        de = m * (dm - row_dot)
        da_r = de
        da_i = torch.zeros_like(de)
        d_phi_mat = -de * ai

    d_bias = de.sum(dim=0)
    d_phi = d_phi_mat.sum(dim=0)

    d_dg: Optional[torch.Tensor] = None
    if has_dg:
        assert tanh_dg is not None and rm is not None
        d_tgamma = -(de * rm).sum(dim=(2, 3))
        d_dg = 0.5 * (1.0 - tanh_dg * tanh_dg) * d_tgamma

    ds_r = da_r * cos_p + da_i * sin_p
    ds_i = -da_r * sin_p + da_i * cos_p

    dk_pad = torch.matmul(ds_r.transpose(-2, -1), q_ri) + torch.matmul(ds_i.transpose(-2, -1), q_nivr)

    d_dom: Optional[torch.Tensor] = None
    if has_dom:
        assert rn is not None and c_om is not None and s_om is not None
        d_ang_i = (ds_r * si - ds_i * sr).sum(dim=-1, keepdim=True)  # [B, H, N, 1]
        d_dom = (d_ang_i * rn).sum(dim=(2, 3))
        ds_r_q = ds_r * c_om - ds_i * s_om
        ds_i_q = ds_i * c_om + ds_r * s_om
    else:
        ds_r_q, ds_i_q = ds_r, ds_i

    dq_pad = torch.matmul(ds_r_q, k_ri) + torch.matmul(ds_i_q, k_swap)

    dq = _unpack(dq_pad).transpose(1, 2)
    dk = _unpack(dk_pad).transpose(1, 2)
    dv = _unpack(dv_pad).transpose(1, 2)
    dqkv = torch.stack([dq, dk, dv], dim=2).contiguous().to(qkv_packed.dtype)

    return {
        "out": out_heads,
        "lse": lse,
        "dqkv": dqkv,
        "d_bias": d_bias.to(bias_b.dtype),
        "d_phi": d_phi.to(phi.dtype),
        "d_lam": d_lam.to(lam.dtype) if (d_lam is not None and lam is not None) else None,
        "d_eta": d_eta.to(eta.dtype) if (d_eta is not None and eta is not None) else None,
        "d_delta_omega": d_dom.to(delta_omega.dtype) if (d_dom is not None and delta_omega is not None) else None,
        "d_delta_gamma": d_dg.to(delta_gamma.dtype) if (d_dg is not None and delta_gamma is not None) else None,
    }


# ---------------------------------------------------------------------------
# 3. PyTorch Reference Autograd Fallback (Zero Triton Requirement on Windows/CPU)
# ---------------------------------------------------------------------------


def _pytorch_hermitian_ctc_train_fallback(
    qkv_packed: torch.Tensor,
    bias_b: torch.Tensor,
    phi: torch.Tensor,
    lam: Optional[torch.Tensor],
    eta: Optional[torch.Tensor],
    r_mat: Optional[torch.Tensor],
    ring_norm: Optional[torch.Tensor],
    delta_omega: Optional[torch.Tensor],
    delta_gamma: Optional[torch.Tensor],
    attn_mode: str,
) -> torch.Tensor:
    """Exact differentiable PyTorch autograd implementation matching `HermitianCTCAttention`."""
    B, N, _, H, two_d = qkv_packed.shape
    d_h = two_d // 2
    orig_dtype = qkv_packed.dtype
    work_dtype = torch.float32 if orig_dtype == torch.float16 else orig_dtype

    q_ri, k_ri, v_ri = qkv_packed.permute(2, 0, 3, 1, 4).unbind(0)

    if delta_omega is not None and ring_norm is not None:
        ang = delta_omega.to(work_dtype).view(B, H, 1, 1) * ring_norm.to(work_dtype).view(1, 1, N, 1)
        c_om = torch.cos(ang).to(orig_dtype)
        s_om = torch.sin(ang).to(orig_dtype)
        qr, qi = q_ri.split(d_h, dim=-1)
        q_ri = torch.cat([qr * c_om - qi * s_om, qr * s_om + qi * c_om], dim=-1)

    kr, ki = k_ri.split(d_h, dim=-1)
    k_swap = torch.cat([ki, -kr], dim=-1)
    sr = torch.matmul(q_ri, k_ri.transpose(-2, -1)).to(work_dtype)
    si = torch.matmul(q_ri, k_swap.transpose(-2, -1)).to(work_dtype)

    phi_w = phi.to(work_dtype).view(1, H, N, N)
    cos_p = torch.cos(phi_w)
    sin_p = torch.sin(phi_w)
    bias_eff = bias_b.to(work_dtype).view(1, H, N, N)
    if delta_gamma is not None and r_mat is not None:
        d_gamma = (0.5 * torch.tanh(delta_gamma.to(work_dtype))).view(B, H, 1, 1)
        bias_eff = bias_eff - d_gamma * r_mat.to(work_dtype).view(1, 1, N, N)

    ar = sr * cos_p - si * sin_p
    if attn_mode == "hermitian_ctc":
        assert lam is not None and eta is not None
        ai = sr * sin_p + si * cos_p
        a_mag = torch.sqrt(ar * ar + ai * ai + 1.0e-4)
        lam_v = lam.to(work_dtype).view(1, H, 1, 1)
        eta_v = eta.to(work_dtype).view(1, H, 1, 1)
        env = ar + lam_v * a_mag + bias_eff
        m = F.softmax(env, dim=-1)
        inv_mag = eta_v / a_mag
        wr = (m * ((1.0 - eta_v) + ar * inv_mag)).to(orig_dtype)
        wi = (m * (ai * inv_mag)).to(orig_dtype)
        vr, vi = v_ri.split(d_h, dim=-1)
        v_nivr = torch.cat([-vi, vr], dim=-1)
        out_ri = torch.matmul(wr, v_ri) + torch.matmul(wi, v_nivr)
    elif attn_mode == "hybrid_phase":
        m = F.softmax(ar + bias_eff, dim=-1)
        wr = (m * cos_p).to(orig_dtype)
        wi = (m * sin_p).to(orig_dtype)
        vr, vi = v_ri.split(d_h, dim=-1)
        v_nivr = torch.cat([-vi, vr], dim=-1)
        out_ri = torch.matmul(wr, v_ri) + torch.matmul(wi, v_nivr)
    else:
        m = F.softmax(ar + bias_eff, dim=-1).to(orig_dtype)
        out_ri = torch.matmul(m, v_ri)

    return out_ri.transpose(1, 2).contiguous()


# ---------------------------------------------------------------------------
# 4. Flash-Style Custom Autograd Function (`HermitianCTCAttnFunction`)
# ---------------------------------------------------------------------------


class HermitianCTCAttnFunction(torch.autograd.Function):
    """Flash-style SRAM-resident Triton autograd Function for `HermitianCTCAttention`.

    Forward saves ZERO `[B, H, 64, 64]` tensors in HBM (only compact `LSE [B, H, N]`).
    Backward recomputes `(sr, si, ar, ai, rho, m, wr, wi)` in SRAM registers and emits exact
    `dQKV`, `d_bias`, `d_phi`, `d_lam`, `d_eta`, and optional `d_delta_omega`, `d_delta_gamma`.
    """

    @staticmethod
    def forward(
        ctx: Any,
        qkv_packed: torch.Tensor,
        bias_b: torch.Tensor,
        phi: torch.Tensor,
        lam: Optional[torch.Tensor],
        eta: Optional[torch.Tensor],
        r_mat: Optional[torch.Tensor],
        ring_norm: Optional[torch.Tensor],
        delta_omega: Optional[torch.Tensor],
        delta_gamma: Optional[torch.Tensor],
        attn_mode: str = "hermitian_ctc",
    ) -> torch.Tensor:
        if not (TRITON_AVAILABLE and qkv_packed.is_cuda):
            raise RuntimeError(
                "HermitianCTCAttnFunction requires CUDA + Triton; call `hermitian_ctc_attention_train()` "
                "for automatic PyTorch fallback on Windows/CPU."
            )
        B, N, three, H, two_d = qkv_packed.shape
        if three != 3 or two_d % 2 != 0 or N > 64:
            raise ValueError(
                f"Expected qkv_packed [B, N<=64, 3, H, 2*d_h], got {tuple(qkv_packed.shape)}."
            )
        d_h = two_d // 2
        qkv_c = qkv_packed.contiguous()
        bias_c = bias_b.float().reshape(H, N, N).contiguous()
        phi_c = phi.float().reshape(H, N, N).contiguous()
        cos_c = torch.cos(phi_c).contiguous()
        sin_c = torch.sin(phi_c).contiguous()

        has_dom = delta_omega is not None and ring_norm is not None
        has_dg = delta_gamma is not None and r_mat is not None

        r_c = r_mat.float().reshape(N, N).contiguous() if (has_dg and r_mat is not None) else bias_c[0]
        rn_c = ring_norm.float().reshape(N).contiguous() if (has_dom and ring_norm is not None) else bias_c[0, 0]
        dom_c = delta_omega.float().reshape(B, H).contiguous() if (has_dom and delta_omega is not None) else bias_c[0]
        dg_c = delta_gamma.float().reshape(B, H).contiguous() if (has_dg and delta_gamma is not None) else bias_c[0]

        mode_id = _ATTN_MODE_TO_INT[attn_mode]
        lam_c = lam.float().reshape(H).contiguous() if (mode_id == 0 and lam is not None) else bias_c[:, 0, 0]
        eta_c = eta.float().reshape(H).contiguous() if (mode_id == 0 and eta is not None) else bias_c[:, 0, 0]

        out = torch.empty((B, N, H, two_d), device=qkv_c.device, dtype=qkv_c.dtype)
        lse = torch.empty((B, H, N), device=qkv_c.device, dtype=torch.float32)

        half_d = max(8, _next_power_of_2(d_h))
        block_d2 = 2 * half_d
        block_n = max(16, _next_power_of_2(N))
        block_m = 32 if N >= 32 else block_n
        use_ieee = bool(qkv_c.dtype == torch.float32 and _TRITON_DOT_HAS_INPUT_PRECISION)

        grid = (triton.cdiv(N, block_m), B * H)
        _hermitian_ctc_train_fwd_kernel[grid](
            qkv_c,
            bias_c,
            cos_c,
            sin_c,
            r_c,
            rn_c,
            dom_c,
            dg_c,
            lam_c,
            eta_c,
            out,
            lse,
            qkv_c.stride(0),
            qkv_c.stride(1),
            qkv_c.stride(2),
            qkv_c.stride(3),
            qkv_c.stride(4),
            bias_c.stride(0),
            bias_c.stride(1),
            bias_c.stride(2),
            r_c.stride(0),
            r_c.stride(1),
            dom_c.stride(0) if has_dom else 0,
            dom_c.stride(1) if has_dom else 0,
            dg_c.stride(0) if has_dg else 0,
            dg_c.stride(1) if has_dg else 0,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            N=N,
            H=H,
            D_H=d_h,
            HALF_D=half_d,
            BLOCK_D2=block_d2,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            ATTN_MODE=mode_id,
            HAS_DELTA_OMEGA=has_dom,
            HAS_DELTA_GAMMA=has_dg,
            USE_IEEE_FP32=use_ieee,
            num_warps=4,
            num_stages=2,
        )

        # Save ZERO [B, H, 64, 64] activations — only compact LSE [B, H, N] + tiny tables!
        ctx.save_for_backward(
            qkv_c,
            lse,
            bias_c,
            cos_c,
            sin_c,
            r_c if has_dg else None,
            rn_c if has_dom else None,
            dom_c if has_dom else None,
            dg_c if has_dg else None,
            lam_c if mode_id == 0 else None,
            eta_c if mode_id == 0 else None,
        )
        ctx.attn_mode = attn_mode
        ctx.bias_dtype = bias_b.dtype
        ctx.phi_dtype = phi.dtype
        ctx.lam_dtype = lam.dtype if lam is not None else torch.float32
        ctx.eta_dtype = eta.dtype if eta is not None else torch.float32
        ctx.dom_dtype = delta_omega.dtype if delta_omega is not None else torch.float32
        ctx.dg_dtype = delta_gamma.dtype if delta_gamma is not None else torch.float32
        ctx.has_dom = has_dom
        ctx.has_dg = has_dg
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Optional[torch.Tensor], ...]:
        qkv_c, lse, bias_c, cos_c, sin_c, r_c, rn_c, dom_c, dg_c, lam_c, eta_c = ctx.saved_tensors
        B, N, _, H, two_d = qkv_c.shape
        d_h = two_d // 2
        mode_id = _ATTN_MODE_TO_INT[ctx.attn_mode]
        has_dom = ctx.has_dom
        has_dg = ctx.has_dg

        do_c = grad_out.to(qkv_c.dtype).contiguous()
        dqkv = torch.empty_like(qkv_c)

        num_splits = min(B, 16)
        d_bias_part = torch.zeros((num_splits, H, N, N), device=qkv_c.device, dtype=torch.float32)
        d_phi_part = torch.zeros((num_splits, H, N, N), device=qkv_c.device, dtype=torch.float32)

        if mode_id == 0:
            d_lam_bh = torch.empty((B, H), device=qkv_c.device, dtype=torch.float32)
            d_eta_bh = torch.empty((B, H), device=qkv_c.device, dtype=torch.float32)
            lam_ptr = lam_c
            eta_ptr = eta_c
        else:
            d_lam_bh = bias_c[:, 0, 0]
            d_eta_bh = bias_c[:, 0, 0]
            lam_ptr = bias_c[:, 0, 0]
            eta_ptr = bias_c[:, 0, 0]

        d_dom = torch.empty((B, H), device=qkv_c.device, dtype=torch.float32) if has_dom else bias_c[0]
        d_dg = torch.empty((B, H), device=qkv_c.device, dtype=torch.float32) if has_dg else bias_c[0]
        r_ptr = r_c if has_dg else bias_c[0]
        rn_ptr = rn_c if has_dom else bias_c[0, 0]
        dom_ptr = dom_c if has_dom else bias_c[0]
        dg_ptr = dg_c if has_dg else bias_c[0]

        half_d = max(8, _next_power_of_2(d_h))
        block_d2 = 2 * half_d
        block_n = max(16, _next_power_of_2(N))
        use_ieee = bool(qkv_c.dtype == torch.float32 and _TRITON_DOT_HAS_INPUT_PRECISION)

        _hermitian_ctc_train_bwd_kernel[(B * H,)](
            qkv_c,
            do_c,
            lse,
            bias_c,
            cos_c,
            sin_c,
            r_ptr,
            rn_ptr,
            dom_ptr,
            dg_ptr,
            lam_ptr,
            eta_ptr,
            dqkv,
            d_bias_part,
            d_phi_part,
            d_lam_bh,
            d_eta_bh,
            d_dom,
            d_dg,
            qkv_c.stride(0),
            qkv_c.stride(1),
            qkv_c.stride(2),
            qkv_c.stride(3),
            qkv_c.stride(4),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            do_c.stride(3),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            bias_c.stride(0),
            bias_c.stride(1),
            bias_c.stride(2),
            r_ptr.stride(0),
            r_ptr.stride(1),
            dom_ptr.stride(0) if has_dom else 0,
            dom_ptr.stride(1) if has_dom else 0,
            dg_ptr.stride(0) if has_dg else 0,
            dg_ptr.stride(1) if has_dg else 0,
            d_bias_part.stride(0),
            d_bias_part.stride(1),
            d_bias_part.stride(2),
            d_bias_part.stride(3),
            N=N,
            H=H,
            D_H=d_h,
            HALF_D=half_d,
            BLOCK_D2=block_d2,
            BLOCK_N=block_n,
            NUM_SPLITS=num_splits,
            ATTN_MODE=mode_id,
            HAS_DELTA_OMEGA=has_dom,
            HAS_DELTA_GAMMA=has_dg,
            USE_IEEE_FP32=use_ieee,
            # 8 warps (256 threads/CTA) halves [64, 64] FP32 register pressure to ~192 regs/thread
            # (< Hopper sm_90's 255-reg hardware ceiling), eliminating local-memory spilling!
            num_warps=8 if block_n >= 64 else 4,
            num_stages=2,
        )

        grad_bias = d_bias_part.sum(dim=0).to(ctx.bias_dtype)
        grad_phi = d_phi_part.sum(dim=0).to(ctx.phi_dtype)
        grad_lam = d_lam_bh.sum(dim=0).to(ctx.lam_dtype) if mode_id == 0 else None
        grad_eta = d_eta_bh.sum(dim=0).to(ctx.eta_dtype) if mode_id == 0 else None
        grad_dom = d_dom.to(ctx.dom_dtype) if has_dom else None
        grad_dg = d_dg.to(ctx.dg_dtype) if has_dg else None

        return (
            dqkv,
            grad_bias,
            grad_phi,
            grad_lam,
            grad_eta,
            None,  # r_mat
            None,  # ring_norm
            grad_dom,
            grad_dg,
            None,  # attn_mode
        )


def hermitian_ctc_attention_train(
    qkv_packed: torch.Tensor,
    bias_b: torch.Tensor,
    phi: torch.Tensor,
    lam: Optional[torch.Tensor] = None,
    eta: Optional[torch.Tensor] = None,
    *,
    r_mat: Optional[torch.Tensor] = None,
    ring_norm: Optional[torch.Tensor] = None,
    delta_omega: Optional[torch.Tensor] = None,
    delta_gamma: Optional[torch.Tensor] = None,
    attn_mode: str = "hermitian_ctc",
    use_triton: Optional[bool] = None,
) -> torch.Tensor:
    """Autograd-enabled Hermitian CTC attention: dispatches to Flash Triton or exact PyTorch fallback."""
    N = qkv_packed.shape[1]
    want_triton = TRITON_AVAILABLE if use_triton is None else bool(use_triton and TRITON_AVAILABLE)
    if want_triton and qkv_packed.is_cuda and N <= 64:
        return HermitianCTCAttnFunction.apply(
            qkv_packed,
            bias_b,
            phi,
            lam,
            eta,
            r_mat,
            ring_norm,
            delta_omega,
            delta_gamma,
            attn_mode,
        )
    return _pytorch_hermitian_ctc_train_fallback(
        qkv_packed,
        bias_b,
        phi,
        lam,
        eta,
        r_mat,
        ring_norm,
        delta_omega,
        delta_gamma,
        attn_mode,
    )


# ---------------------------------------------------------------------------
# 5. State-Dict-Preserving Drop-In Training Modules (`enable_triton_training`)
# ---------------------------------------------------------------------------


def _build_qkv_o_perm_buffers(
    D_c: int, H: int, d_h: int, scale: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact static index-permutation buffers preserving 100% live autograd to weights."""
    # Original w_qkv rows: [Q_re(0..D_c), K_re(D_c..2D_c), V_re(2D_c..3D_c),
    #                       Q_im(3D_c..4D_c), K_im(4D_c..5D_c), V_im(5D_c..6D_c)]
    qkv_perm: list[int] = []
    qkv_scale: list[float] = []
    for part in range(3):  # 0=Q, 1=K, 2=V
        s_val = float(scale) if part == 0 else 1.0
        re_base = part * D_c
        im_base = (3 + part) * D_c
        for h in range(H):
            for k in range(d_h):
                qkv_perm.append(re_base + h * d_h + k)
                qkv_scale.append(s_val)
            for k in range(d_h):
                qkv_perm.append(im_base + h * d_h + k)
                qkv_scale.append(s_val)

    o_col_perm: list[int] = []
    for h in range(H):
        o_col_perm.extend(range(h * d_h, (h + 1) * d_h))
        o_col_perm.extend(range(D_c + h * d_h, D_c + (h + 1) * d_h))

    return (
        torch.tensor(qkv_perm, device=device, dtype=torch.long),
        torch.tensor(qkv_scale, device=device, dtype=torch.float32).unsqueeze(1),
        torch.tensor(o_col_perm, device=device, dtype=torch.long),
    )


class TrainingHermitianCTCAttention(nn.Module):
    """State-dict-preserving Flash Triton training drop-in for `HermitianCTCAttention`.

    Shares the EXACT `nn.Parameter` & child-module names of `HermitianCTCAttention`
    (`qkv_re`, `qkv_im`, `o_proj`, `geo_bias_w`, `geo_phase_w`, `gamma_raw`,
    `ctc_lambda_raw`, `ctc_eta_logit`) so `state_dict()`, `load_state_dict()`, and
    optimizer parameter groups remain 100% interchangeable with eager `HopfV5SpinorNet`!
    """

    def __init__(
        self,
        src: HermitianCTCAttention,
        *,
        use_triton: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.D_c = src.D_c
        self.H = src.H
        self.d_h = src.d_h
        self.attn_mode = src.attn_mode
        self.scale = src.scale
        self.use_triton = use_triton

        # Share exact parameter objects & attribute names -> 100% identical state_dict keys!
        self.qkv_re = src.qkv_re
        self.qkv_im = src.qkv_im
        self.o_proj = src.o_proj
        self.geo_bias_w = src.geo_bias_w
        self.geo_phase_w = src.geo_phase_w
        self.gamma_raw = src.gamma_raw
        self.ctc_lambda_raw = src.ctc_lambda_raw
        self.ctc_eta_logit = src.ctc_eta_logit

        qkv_perm, qkv_scale, o_perm = _build_qkv_o_perm_buffers(
            self.D_c, self.H, self.d_h, self.scale, self.qkv_re.device
        )
        self.register_buffer("_qkv_row_perm", qkv_perm, persistent=False)
        self.register_buffer("_qkv_row_scale", qkv_scale, persistent=False)
        self.register_buffer("_o_col_perm", o_perm, persistent=False)

    def forward(
        self,
        z: torch.Tensor,
        geom: torch.Tensor,
        ring_norm: torch.Tensor,
        delta_omega: Optional[torch.Tensor] = None,
        delta_gamma: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, _ = z.shape
        H, d_h, D_c = self.H, self.d_h, self.D_c

        # Live differentiable packed QKV weight ([6*D_c, 2*D_c] = 48 KB)
        w_qkv_raw = torch.cat(
            [
                torch.cat([self.qkv_re, -self.qkv_im], dim=1),
                torch.cat([self.qkv_im, self.qkv_re], dim=1),
            ],
            dim=0,
        )
        w_qkv = w_qkv_raw.index_select(0, self._qkv_row_perm) * self._qkv_row_scale.to(w_qkv_raw.dtype)
        qkv_packed = F.linear(z, w_qkv).view(B, N, 3, H, 2 * d_h)

        # Tiny [H, 64, 64] differentiable pairwise D4 gauge tables
        geom_f = geom.float()
        geo_b = torch.einsum("hk,kij->hij", self.geo_bias_w.float(), geom_f)
        gamma_0 = F.softplus(self.gamma_raw.float()).view(H, 1, 1)
        bias_b = geo_b - gamma_0 * geom_f[0].view(1, N, N)
        phi = torch.einsum("hk,kij->hij", self.geo_phase_w.float(), geom_f[:4])

        if self.attn_mode == "hermitian_ctc":
            assert self.ctc_lambda_raw is not None and self.ctc_eta_logit is not None
            lam = F.softplus(self.ctc_lambda_raw.float()).reshape(H)
            eta = torch.sigmoid(self.ctc_eta_logit.float()).reshape(H)
        else:
            lam = None
            eta = None

        # Dispatch to Flash Triton when available & d_h==8 (or general d_h) on CUDA
        want_triton = self.use_triton
        out_heads = hermitian_ctc_attention_train(
            qkv_packed,
            bias_b,
            phi,
            lam,
            eta,
            r_mat=geom_f[0] if delta_gamma is not None else None,
            ring_norm=ring_norm if delta_omega is not None else None,
            delta_omega=delta_omega,
            delta_gamma=delta_gamma,
            attn_mode=self.attn_mode,
            use_triton=want_triton,
        )

        w_o = self.o_proj.block_weight().index_select(1, self._o_col_perm)
        return F.linear(out_heads.view(B, N, 2 * D_c), w_o)

    def exact_macs(self, num_tokens: int = 64) -> int:
        N = int(num_tokens)
        D_c, H, d_h = self.D_c, self.H, self.d_h
        proj_macs = 16 * N * D_c * D_c
        qk_macs = 4 * H * N * N * d_h
        geo_phase_macs = 18 * H * N * N
        if self.attn_mode == "hermitian_ctc":
            wv_macs = 4 * H * N * N * d_h + 6 * H * N * N
        elif self.attn_mode == "hybrid_phase":
            wv_macs = 4 * H * N * N * d_h + 2 * H * N * N
        else:
            wv_macs = 2 * H * N * N * d_h
        return int(proj_macs + qk_macs + geo_phase_macs + wv_macs)


class TrainingRMSNorm(nn.Module):
    """State-dict-preserving native fused `F.rms_norm` fixing BF16->FP32 promotion in training!

    In eager `RMSNorm`, `(x_f * rms).to(bf16) * fp32_weight` promoted activations back to FP32
    under BF16 autocast, doubling bandwidth in every downstream block. `TrainingRMSNorm`
    preserves the exact `self.weight` parameter while emitting native `x.dtype` via `F.rms_norm`.
    """

    def __init__(self, src: RMSNorm) -> None:
        super().__init__()
        self.dim = int(src.weight.numel())
        self.eps = float(src.eps)
        self.weight = src.weight  # Exact same nn.Parameter -> identical state_dict key!
        self._has_f_rms_norm = hasattr(F, "rms_norm")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._has_f_rms_norm:
            return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return ((x_f * rms) * self.weight.float()).to(x.dtype)


def enable_triton_training(
    model: HopfV5SpinorNet,
    *,
    use_triton: Optional[bool] = None,
    replace_rms_norm: bool = True,
    triton_head_dims: Optional[tuple[int, ...]] = None,
    inplace: bool = True,
) -> HopfV5SpinorNet:
    """Upgrade a `HopfV5SpinorNet` for Flash-style Triton forward+backward training.

    Replaces:
      - `RMSNorm` -> `TrainingRMSNorm` (`F.rms_norm`, eliminating silent BF16->FP32 upcast)
      - `HermitianCTCAttention` -> `TrainingHermitianCTCAttention` (dispatches to
        `HermitianCTCAttnFunction` when `TRITON_AVAILABLE` on CUDA, with zero `[B, H, 64, 64]`
        saved HBM activations, falling back cleanly to exact PyTorch autograd on Windows/CPU).

    Preserves 100% identical `state_dict()` keys and `nn.Parameter` tensors!

    Args:
        model: `HopfV5SpinorNet` instance (`HopfV5-Pruned`, `HopfV5-Heavy`, `HopfV5-XL`, etc.).
        use_triton: `None` (default) auto-enables Triton on CUDA when installed; `False` forces
            the exact PyTorch fallback even if Triton is installed.
        replace_rms_norm: If True (default), upgrades all `RMSNorm` layers to `TrainingRMSNorm`.
        triton_head_dims: Optional tuple of allowed `d_h` values for Triton dispatch (e.g. `(8,)`).
            Defaults to `None` (all `d_h` supported, with `BLOCK_D2 = 16` zero-padding for `d_h = 8`).
        inplace: If True (default), modifies `model` in place (preserving optimizer param refs!).
    """
    if not isinstance(model, HopfV5SpinorNet):
        raise TypeError(f"Expected HopfV5SpinorNet, got {type(model).__name__}.")

    target = model if inplace else copy.deepcopy(model)
    n_attn_upgraded = 0
    n_norm_upgraded = 0

    for blk in target.blocks:
        if isinstance(blk.attn, HermitianCTCAttention):
            allow_t = use_triton
            if triton_head_dims is not None and blk.attn.d_h not in triton_head_dims:
                allow_t = False
            blk.attn = TrainingHermitianCTCAttention(blk.attn, use_triton=allow_t)
            n_attn_upgraded += 1
        if replace_rms_norm:
            if isinstance(blk.norm1, RMSNorm):
                blk.norm1 = TrainingRMSNorm(blk.norm1)
                n_norm_upgraded += 1
            if isinstance(blk.norm2, RMSNorm):
                blk.norm2 = TrainingRMSNorm(blk.norm2)
                n_norm_upgraded += 1

    if replace_rms_norm and isinstance(target.out_norm, RMSNorm):
        target.out_norm = TrainingRMSNorm(target.out_norm)
        n_norm_upgraded += 1

    try:
        dev = next(target.parameters()).device
    except StopIteration:
        dev = torch.device("cpu")

    triton_active = bool(
        (TRITON_AVAILABLE if use_triton is None else (use_triton and TRITON_AVAILABLE))
        and dev.type == "cuda"
    )
    target._hopf_v5_train_info = {  # type: ignore[attr-defined]
        "backend": "triton_flash_train" if triton_active else "pytorch_train_fallback",
        "triton_available": TRITON_AVAILABLE,
        "triton_active": triton_active,
        "attn_blocks_upgraded": n_attn_upgraded,
        "rmsnorm_layers_upgraded": n_norm_upgraded,
    }
    return target
