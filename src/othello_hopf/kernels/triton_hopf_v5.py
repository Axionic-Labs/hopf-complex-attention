"""Fused SRAM-resident Triton kernels & algebraic inference optimizer for `HopfV5SpinorNet`.

Eliminates the ~2x eager PyTorch wall-clock overhead of `HopfV5-Heavy` against
`VanillaRoPE-Heavy` while preserving bit-tight numerical parity (`< 1e-3` FP32 /
`< 2e-2` BF16) and exact D4 equivariance (`< 1e-4`):

1. **Zero-VRAM-Round-Trip `HermitianCTCAttention` Triton Kernel (`_hermitian_ctc_attn_fwd_kernel`)**:
   - Pre-packs `w_qkv` into head-interleaved `[3, H, 2*d_h]` layout with `1/sqrt(2*d_h)`
     pre-folded into `Q` rows and pre-permutes `w_o` columns -> ZERO layout transposes,
     ZERO `cat`/`chunk`/`contiguous` copies around attention!
   - Pre-caches D4 pairwise tables (`bias_b`, `cos_p`, `sin_p`, `r_mat`, `lam`, `eta`) once
     at eval optimization time (eliminating ~66 static parameter rebuild launches/pass).
   - Executes both complex Hermitian inner products (`Re(Q K^H)`, `Im(Q K^H)`), D4 gauge
     phase rotation, London/Meissner decay, destructive-interference CTC envelope & exact
     row-wise Softmax, coherent unit phasor `c_hat = A / sqrt(|A|^2 + 1e-4)`, and complex
     value transport `W @ V` inside ONE single SRAM-resident Triton kernel with ZERO
     `[B, H, 64, 64]` global VRAM allocations or round-trips!
   - Uses TensorCore-aligned `2*d_h >= 16` packed loads (`col_phys`, `col_swap`) with zero
     `tl.cat` calls and `2*tl.sigmoid(2x) - 1` for universal Triton 2.x/3.x compatibility.

2. **Fused `FastRayHolonomyStem` (4x-Fewer-FLOP Factored Gate + Backward Horner Triton Kernel)**:
   - Algebraically factors `card_dir_gate` & `diag_dir_gate` (`[C, 5E]` on `[B, 8, 64, 5E]`)
     into ONE `[10*C, E]` GEMM on `[B, 64, E]` — cutting gate MACs by **4x** and eliminating
     the 40x gathered `[B, 6, 8, 64, E]` memory blowup on BOTH CPU and GPU!
   - On Triton/CUDA, replaces the 3-step Kogge-Stone `[B, 512, C]` global-memory loop with
     a single L1-resident 7-step backward Horner + relative holonomy + bracketing + E x E -> A1
     directional aggregation kernel (ZERO `[B, 8, 64, C]` VRAM allocations!).

3. **Fused `FastPerimeterStem` (16-Step Ring Horner Triton Kernel + Pre-Baked `IsotropicConv3x3`)**:
   - Collapses 110+ unfused PyTorch perimeter ring ops into 2 tiny L1-resident Triton kernels
     (672 bytes/CTA) + 1 pre-baked depthwise `F.conv2d`.

4. **Fused `ComplexSwiGLU` & Native `F.rms_norm`**:
   - Pre-caches `w_gu` (`[gr, gi, ur, ui]` packed) and `w_down` block weights; dispatches
     single-pass Triton modulus-gated SwiGLU on Linux/Colab and fused algebraic PyTorch on
     Windows/CPU; upgrades `RMSNorm` to native C++/CUDA `F.rms_norm`.

5. **Unified `optimize_hopf_v5_for_inference(model)`**:
   - Pre-caches all static complex block weights, D4 geometry tables, factored ray gates,
     and isotropic 3x3 kernels across target dtypes (FP32 + BF16/FP16).
   - Auto-dispatches to Triton on CUDA when `triton` is installed (Colab L4/A100/H100),
     falling back seamlessly to the fused algebraic PyTorch path on Windows/CPU.
   - Optionally wraps in `CudaGraphEvaluator` and/or `torch.compile`.
"""

from __future__ import annotations

import copy
import inspect
import math
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..bench.cuda_graph_runner import CudaGraphEvaluator
from ..models.hopf_v5 import (
    ComplexSwiGLU,
    FastPerimeterStem,
    FastRayHolonomyStem,
    HermitianCTCAttention,
    HopfV5SpinorNet,
    _fused_complex_ray_aggregate,
    _fused_complex_ray_scan,
    _fused_hermitian_ctc_weights,
    _fused_hybrid_phase_weights,
    _fused_real_softmax_weights,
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

# Exact 8 Othello ray directions matching `_build_fast_8x8_ray_tables()` in `hopf_v5.py`
_OTHELLO_RAY_DIRS: tuple[tuple[int, int], ...] = (
    (0, 1),   # 0: E  (card)
    (0, -1),  # 1: W  (card)
    (1, 0),   # 2: S  (card)
    (-1, 0),  # 3: N  (card)
    (1, 1),   # 4: SE (diag)
    (-1, -1), # 5: NW (diag)
    (1, -1),  # 6: SW (diag)
    (-1, 1),  # 7: NE (diag)
)


def _next_power_of_2(x: int) -> int:
    v = 1
    while v < x:
        v <<= 1
    return v


# ---------------------------------------------------------------------------
# 1. SRAM-Resident Triton Kernels (Compiled JIT on Linux/Colab CUDA)
# ---------------------------------------------------------------------------

if TRITON_AVAILABLE:

    @triton.jit
    def _hermitian_ctc_attn_fwd_kernel(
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
        """Single-pass SRAM-resident Hermitian CTC / Hybrid-Phase / Real-Softmax attention kernel.

        Zero `[B, H, N, N]` global VRAM traffic: Q, K, V, pairwise D4 geometry tiles, complex
        inner products `(sr, si)`, phase rotation `(ar, ai)`, destructive CTC envelope + exact
        row-wise Softmax, coherent phasor `(wr, wi)`, and complex value transport `W @ V` all
        remain resident in registers/SRAM.
        """
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d2 = tl.arange(0, BLOCK_D2)

        mask_m = offs_m < N
        mask_n = offs_n < N

        # Packed real+imag column mapping: [0..D_H-1] = Re, [HALF_D..HALF_D+D_H-1] = Im
        # For D_H = 8 -> HALF_D = 8, BLOCK_D2 = 16 (exact TensorCore MMA K=16 with zero padding!)
        is_re = offs_d2 < D_H
        is_im = (offs_d2 >= HALF_D) & (offs_d2 < HALF_D + D_H)
        mask_d2 = is_re | is_im
        col_phys = tl.where(is_re, offs_d2, offs_d2 - HALF_D + D_H)
        col_swap = tl.where(is_re, offs_d2 + D_H, offs_d2 - HALF_D)
        sign_k_swap = tl.where(is_re, 1.0, -1.0)   # [ +ki, -kr ] -> Q_ri @ K_swap^T = qr*ki - qi*kr = si
        sign_v_swap = tl.where(is_re, -1.0, 1.0)   # [ -vi, +vr ] -> wr*V_ri + wi*V_nivr = [mr, mi]

        # 1. Load pre-scaled Q_ri [BLOCK_M, BLOCK_D2] directly from QKV GEMM output
        q_base = QKV_ptr + b * stride_qkv_b + h * stride_qkv_h
        q_ri = tl.load(
            q_base + offs_m[:, None] * stride_qkv_n + col_phys[None, :] * stride_qkv_d,
            mask=mask_m[:, None] & mask_d2[None, :],
            other=0.0,
        )

        # Optional MetaPlasticAdapter board-adaptive frequency shift delta_omega on Q
        if HAS_DELTA_OMEGA:
            q_swap = tl.load(
                q_base + offs_m[:, None] * stride_qkv_n + col_swap[None, :] * stride_qkv_d,
                mask=mask_m[:, None] & mask_d2[None, :],
                other=0.0,
            )
            q_swap_f = q_swap.to(tl.float32) * sign_v_swap[None, :]  # [-qi, +qr]
            dom = tl.load(DOmega_ptr + b * stride_dom_b + h * stride_dom_h).to(tl.float32)
            rn = tl.load(Ring_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            ang = dom * rn[:, None]
            q_rot = q_ri.to(tl.float32) * tl.cos(ang) + q_swap_f * tl.sin(ang)
            q_ri = q_rot.to(q_ri.dtype)

        # 2. Load K_ri and K_swap [BLOCK_N, BLOCK_D2] (L1-cached 2 KB tile)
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

        # 3. Hermitian inner product (sr, si) via 2 TensorCore MMA dots (FP32 accumulation)
        if USE_IEEE_FP32:
            sr = tl.dot(q_ri, tl.trans(k_ri), input_precision="ieee")
            si = tl.dot(q_ri, tl.trans(k_swap), input_precision="ieee")
        else:
            sr = tl.dot(q_ri, tl.trans(k_ri))
            si = tl.dot(q_ri, tl.trans(k_swap))

        # 4. Load L1-resident D4 pairwise geometry tables [BLOCK_M, BLOCK_N]
        geo_offs = h * stride_geo_h + offs_m[:, None] * stride_geo_m + offs_n[None, :] * stride_geo_n
        geo_mask = mask_m[:, None] & mask_n[None, :]
        bias_b = tl.load(Bias_ptr + geo_offs, mask=geo_mask, other=0.0).to(tl.float32)
        cos_p = tl.load(Cos_ptr + geo_offs, mask=geo_mask, other=1.0).to(tl.float32)
        sin_p = tl.load(Sin_ptr + geo_offs, mask=geo_mask, other=0.0).to(tl.float32)

        if HAS_DELTA_GAMMA:
            dg_raw = tl.load(DGamma_ptr + b * stride_dg_b + h * stride_dg_h).to(tl.float32)
            # tanh(x) = 2*sigmoid(2x) - 1 (exact & portable across all Triton 2.x/3.x builds)
            d_gamma = 0.5 * (2.0 * tl.sigmoid(2.0 * dg_raw) - 1.0)
            r_mat = tl.load(
                R_ptr + offs_m[:, None] * stride_r_m + offs_n[None, :] * stride_r_n,
                mask=geo_mask,
                other=0.0,
            ).to(tl.float32)
            bias_b = bias_b - d_gamma * r_mat

        # 5. Fused phase rotation + CTC envelope + Softmax + coherent phasor in SRAM registers
        ar = sr * cos_p - si * sin_p
        if ATTN_MODE == 0:
            ai = sr * sin_p + si * cos_p
            a_mag = tl.sqrt(ar * ar + ai * ai + 1.0e-4)
            lam = tl.load(Lam_ptr + h).to(tl.float32)
            eta = tl.load(Eta_ptr + h).to(tl.float32)
            env = ar + lam * a_mag + bias_b
            env = tl.where(mask_n[None, :], env, -1.0e9)
            env_max = tl.max(env, axis=1)[:, None]
            p = tl.exp(env - env_max)
            m = p / tl.sum(p, axis=1)[:, None]
            inv_mag = eta / a_mag
            wr = m * ((1.0 - eta) + ar * inv_mag)
            wi = m * (ai * inv_mag)
        elif ATTN_MODE == 1:
            env = tl.where(mask_n[None, :], ar + bias_b, -1.0e9)
            env_max = tl.max(env, axis=1)[:, None]
            p = tl.exp(env - env_max)
            m = p / tl.sum(p, axis=1)[:, None]
            wr = m * cos_p
            wi = m * sin_p
        else:
            env = tl.where(mask_n[None, :], ar + bias_b, -1.0e9)
            env_max = tl.max(env, axis=1)[:, None]
            p = tl.exp(env - env_max)
            wr = p / tl.sum(p, axis=1)[:, None]
            wi = wr

        # 6. Complex value transport W @ V in SRAM -> [BLOCK_M, BLOCK_D2] packed [mr, mi]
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

        # 7. Store packed [mr, mi] directly to [B, N, H, 2*D_H] (ready for pre-permuted w_o!)
        o_base = Out_ptr + b * stride_o_b + h * stride_o_h
        tl.store(
            o_base + offs_m[:, None] * stride_o_n + col_phys[None, :] * stride_o_d,
            out_ri.to(io_dtype),
            mask=mask_m[:, None] & mask_d2[None, :],
        )

    @triton.jit
    def _complex_swiglu_act_fwd_kernel(
        GU_ptr,
        Bias_ptr,
        Out_ptr,
        M_C: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Fused single-pass U(1)-invariant modulus-gated Complex SwiGLU activation.

        Input `GU` has packed row layout `[gr (M_C), gi (M_C), ur (M_C), ui (M_C)]`;
        Output `Out` has layout `[act * ur (M_C), act * ui (M_C)]`.
        """
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_M)
        mask = offs < M_C
        base = GU_ptr + row * (4 * M_C)

        gr_raw = tl.load(base + offs, mask=mask, other=0.0)
        io_dtype = gr_raw.dtype
        gr = gr_raw.to(tl.float32)
        gi = tl.load(base + M_C + offs, mask=mask, other=0.0).to(tl.float32)
        ur = tl.load(base + 2 * M_C + offs, mask=mask, other=0.0).to(tl.float32)
        ui = tl.load(base + 3 * M_C + offs, mask=mask, other=0.0).to(tl.float32)
        bg = tl.load(Bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        g_mag = tl.sqrt(gr * gr + gi * gi + 1.0e-5)
        x = g_mag + bg
        act = x * tl.sigmoid(x)

        out_base = Out_ptr + row * (2 * M_C)
        tl.store(out_base + offs, (act * ur).to(io_dtype), mask=mask)
        tl.store(out_base + M_C + offs, (act * ui).to(io_dtype), mask=mask)

    @triton.jit
    def _ray_prep_fwd_kernel(
        Raw_ptr,
        PDir_ptr,
        AB_ptr,
        PDirCM_ptr,
        C: tl.constexpr,
    ):
        """Fused complex U(1) ray generator + channel-major L1 packing (`[B, C, 10, 64]`)."""
        pid = tl.program_id(0)
        b = pid // C
        c = pid % C
        sq = tl.arange(0, 64)

        raw_base = Raw_ptr + b * (64 * 7 * C) + sq * (7 * C) + c
        psi_phi = tl.load(raw_base + 0 * C).to(tl.float32)
        w_c = tl.load(raw_base + 1 * C).to(tl.float32)
        t_c = tl.load(raw_base + 2 * C).to(tl.float32)
        s_c = tl.load(raw_base + 3 * C).to(tl.float32)
        w_d = tl.load(raw_base + 4 * C).to(tl.float32)
        t_d = tl.load(raw_base + 5 * C).to(tl.float32)
        s_d = tl.load(raw_base + 6 * C).to(tl.float32)

        psi_r = tl.cos(psi_phi)
        psi_i = tl.sin(psi_phi)

        src_c = tl.sigmoid(s_c)
        alp_c = (1.0 - src_c) * tl.sigmoid(t_c) * 0.96
        acr = alp_c * tl.cos(w_c)
        aci = alp_c * tl.sin(w_c)
        bcr = src_c * psi_r
        bci = src_c * psi_i

        src_d = tl.sigmoid(s_d)
        alp_d = (1.0 - src_d) * tl.sigmoid(t_d) * 0.96
        adr = alp_d * tl.cos(w_d)
        adi = alp_d * tl.sin(w_d)
        bdr = src_d * psi_r
        bdi = src_d * psi_i

        ab_base = AB_ptr + pid * 640
        tl.store(ab_base + 0 * 64 + sq, psi_r)
        tl.store(ab_base + 1 * 64 + sq, psi_i)
        tl.store(ab_base + 2 * 64 + sq, acr)
        tl.store(ab_base + 3 * 64 + sq, aci)
        tl.store(ab_base + 4 * 64 + sq, bcr)
        tl.store(ab_base + 5 * 64 + sq, bci)
        tl.store(ab_base + 6 * 64 + sq, adr)
        tl.store(ab_base + 7 * 64 + sq, adi)
        tl.store(ab_base + 8 * 64 + sq, bdr)
        tl.store(ab_base + 9 * 64 + sq, bdi)

        # Pack factored directional gate terms [B, 64, 10*C] -> [B, C, 10, 64] for L1 hits
        p_in = PDir_ptr + b * (64 * 10 * C) + sq * (10 * C) + c
        p_out = PDirCM_ptr + pid * 640
        for t_idx in tl.static_range(10):
            val = tl.load(p_in + t_idx * C).to(tl.float32)
            tl.store(p_out + t_idx * 64 + sq, val)

    @triton.jit
    def _ray_horner_single_dir(
        ar_ptr, ai_ptr, br_ptr, bi_ptr,
        psi_r, psi_i,
        r, c_col,
        DR: tl.constexpr,
        DC: tl.constexpr,
    ):
        """Exact 7-step backward Horner complex U(1) ray scan + relative holonomy (100% L1-hit)."""
        acc_r = tl.zeros([64], dtype=tl.float32)
        acc_i = tl.zeros([64], dtype=tl.float32)
        for step in tl.static_range(7):
            k = 7 - step
            pr = r - k * DR
            pc = c_col - k * DC
            v = (pr >= 0) & (pr < 8) & (pc >= 0) & (pc < 8)
            p_sq = pr * 8 + pc
            ark = tl.load(ar_ptr + p_sq, mask=v, other=1.0)
            aik = tl.load(ai_ptr + p_sq, mask=v, other=0.0)
            brk = tl.load(br_ptr + p_sq, mask=v, other=0.0)
            bik = tl.load(bi_ptr + p_sq, mask=v, other=0.0)
            nr = brk + (ark * acc_r - aik * acc_i)
            ni = bik + (ark * acc_i + aik * acc_r)
            acc_r = tl.where(v, nr, acc_r)
            acc_i = tl.where(v, ni, acc_i)
        hr = psi_r * acc_r + psi_i * acc_i
        hi = psi_r * acc_i - psi_i * acc_r
        return hr, hi

    @triton.jit
    def _dir_gate_single(
        p0_val, p1_ptr, p2_ptr, p3_ptr, p4_ptr,
        r, c_col,
        DR: tl.constexpr,
        DC: tl.constexpr,
        IS_CARD: tl.constexpr,
    ):
        """Exact E x E -> A1 directional gate logit from pre-factored neighbor projections."""
        ur = r - DR
        uc = c_col - DC
        uv = (ur >= 0) & (ur < 8) & (uc >= 0) & (uc < 8)
        g = p0_val + tl.load(p1_ptr + ur * 8 + uc, mask=uv, other=0.0)

        dr_ = r + DR
        dc_ = c_col + DC
        dv = (dr_ >= 0) & (dr_ < 8) & (dc_ >= 0) & (dc_ < 8)
        g = g + tl.load(p2_ptr + dr_ * 8 + dc_, mask=dv, other=0.0)

        if IS_CARD:
            f0r = r - DR + DC
            f0c = c_col - DC + DR
            f1r = r - DR - DC
            f1c = c_col - DC - DR
            f2r = r + DR + DC
            f2c = c_col + DC + DR
            f3r = r + DR - DC
            f3c = c_col + DC - DR
        else:
            f0r = r - DR
            f0c = c_col
            f1r = r
            f1c = c_col - DC
            f2r = r + DR
            f2c = c_col
            f3r = r
            f3c = c_col + DC

        v0 = (f0r >= 0) & (f0r < 8) & (f0c >= 0) & (f0c < 8)
        v1 = (f1r >= 0) & (f1r < 8) & (f1c >= 0) & (f1c < 8)
        v2 = (f2r >= 0) & (f2r < 8) & (f2c >= 0) & (f2c < 8)
        v3 = (f3r >= 0) & (f3r < 8) & (f3c >= 0) & (f3c < 8)
        g = g + tl.load(p3_ptr + f0r * 8 + f0c, mask=v0, other=0.0)
        g = g + tl.load(p3_ptr + f1r * 8 + f1c, mask=v1, other=0.0)
        g = g + tl.load(p4_ptr + f2r * 8 + f2c, mask=v2, other=0.0)
        g = g + tl.load(p4_ptr + f3r * 8 + f3c, mask=v3, other=0.0)
        return g

    @triton.jit
    def _ray_horner_aggregate_fwd_kernel(
        AB_ptr,
        PDirCM_ptr,
        Out_ptr,
        C: tl.constexpr,
    ):
        """Fused 8-ray backward Horner + bracketing + orbit mean + E x E -> A1 directional gate."""
        pid = tl.program_id(0)
        b = pid // C
        c = pid % C
        sq = tl.arange(0, 64)
        r = sq // 8
        c_col = sq % 8

        ab = AB_ptr + pid * 640
        psi_r = tl.load(ab + 0 * 64 + sq)
        psi_i = tl.load(ab + 1 * 64 + sq)
        acr_p = ab + 2 * 64
        aci_p = ab + 3 * 64
        bcr_p = ab + 4 * 64
        bci_p = ab + 5 * 64
        adr_p = ab + 6 * 64
        adi_p = ab + 7 * 64
        bdr_p = ab + 8 * 64
        bdi_p = ab + 9 * 64

        pd = PDirCM_ptr + pid * 640
        pc0 = tl.load(pd + 0 * 64 + sq)
        pc1_p, pc2_p, pc3_p, pc4_p = pd + 1 * 64, pd + 2 * 64, pd + 3 * 64, pd + 4 * 64
        pd0 = tl.load(pd + 5 * 64 + sq)
        pd1_p, pd2_p, pd3_p, pd4_p = pd + 6 * 64, pd + 7 * 64, pd + 8 * 64, pd + 9 * 64

        # Cardinal 4 rays: E(0,1), W(0,-1), S(1,0), N(-1,0)
        h0r, h0i = _ray_horner_single_dir(acr_p, aci_p, bcr_p, bci_p, psi_r, psi_i, r, c_col, 0, 1)
        h1r, h1i = _ray_horner_single_dir(acr_p, aci_p, bcr_p, bci_p, psi_r, psi_i, r, c_col, 0, -1)
        h2r, h2i = _ray_horner_single_dir(acr_p, aci_p, bcr_p, bci_p, psi_r, psi_i, r, c_col, 1, 0)
        h3r, h3i = _ray_horner_single_dir(acr_p, aci_p, bcr_p, bci_p, psi_r, psi_i, r, c_col, -1, 0)

        g0 = _dir_gate_single(pc0, pc1_p, pc2_p, pc3_p, pc4_p, r, c_col, 0, 1, True)
        g1 = _dir_gate_single(pc0, pc1_p, pc2_p, pc3_p, pc4_p, r, c_col, 0, -1, True)
        g2 = _dir_gate_single(pc0, pc1_p, pc2_p, pc3_p, pc4_p, r, c_col, 1, 0, True)
        g3 = _dir_gate_single(pc0, pc1_p, pc2_p, pc3_p, pc4_p, r, c_col, -1, 0, True)

        gc_max = tl.maximum(tl.maximum(g0, g1), tl.maximum(g2, g3))
        e0, e1, e2, e3 = tl.exp(g0 - gc_max), tl.exp(g1 - gc_max), tl.exp(g2 - gc_max), tl.exp(g3 - gc_max)
        ec_inv = 1.0 / (e0 + e1 + e2 + e3)
        u0, u1, u2, u3 = e0 * ec_inv, e1 * ec_inv, e2 * ec_inv, e3 * ec_inv

        cb0r = h0r * h1r - h0i * h1i
        cb0i = h0r * h1i + h0i * h1r
        cb1r = h2r * h3r - h2i * h3i
        cb1i = h2r * h3i + h2i * h3r

        # Diagonal 4 rays: SE(1,1), NW(-1,-1), SW(1,-1), NE(-1,1)
        h4r, h4i = _ray_horner_single_dir(adr_p, adi_p, bdr_p, bdi_p, psi_r, psi_i, r, c_col, 1, 1)
        h5r, h5i = _ray_horner_single_dir(adr_p, adi_p, bdr_p, bdi_p, psi_r, psi_i, r, c_col, -1, -1)
        h6r, h6i = _ray_horner_single_dir(adr_p, adi_p, bdr_p, bdi_p, psi_r, psi_i, r, c_col, 1, -1)
        h7r, h7i = _ray_horner_single_dir(adr_p, adi_p, bdr_p, bdi_p, psi_r, psi_i, r, c_col, -1, 1)

        g4 = _dir_gate_single(pd0, pd1_p, pd2_p, pd3_p, pd4_p, r, c_col, 1, 1, False)
        g5 = _dir_gate_single(pd0, pd1_p, pd2_p, pd3_p, pd4_p, r, c_col, -1, -1, False)
        g6 = _dir_gate_single(pd0, pd1_p, pd2_p, pd3_p, pd4_p, r, c_col, 1, -1, False)
        g7 = _dir_gate_single(pd0, pd1_p, pd2_p, pd3_p, pd4_p, r, c_col, -1, 1, False)

        gd_max = tl.maximum(tl.maximum(g4, g5), tl.maximum(g6, g7))
        e4, e5, e6, e7 = tl.exp(g4 - gd_max), tl.exp(g5 - gd_max), tl.exp(g6 - gd_max), tl.exp(g7 - gd_max)
        ed_inv = 1.0 / (e4 + e5 + e6 + e7)
        u4, u5, u6, u7 = e4 * ed_inv, e5 * ed_inv, e6 * ed_inv, e7 * ed_inv

        db0r = h4r * h5r - h4i * h5i
        db0i = h4r * h5i + h4i * h5r
        db1r = h6r * h7r - h6i * h7i
        db1i = h6r * h7i + h6i * h7r

        out_base = Out_ptr + b * (64 * 12 * C) + sq * (12 * C) + c
        out_dt = Out_ptr.dtype.element_ty
        tl.store(out_base + 0 * C, (0.25 * (h0r + h1r + h2r + h3r)).to(out_dt))
        tl.store(out_base + 1 * C, (0.25 * (h0i + h1i + h2i + h3i)).to(out_dt))
        tl.store(out_base + 2 * C, (0.5 * (cb0r + cb1r)).to(out_dt))
        tl.store(out_base + 3 * C, (0.5 * (cb0i + cb1i)).to(out_dt))
        tl.store(out_base + 4 * C, (u0 * h0r + u1 * h1r + u2 * h2r + u3 * h3r).to(out_dt))
        tl.store(out_base + 5 * C, (u0 * h0i + u1 * h1i + u2 * h2i + u3 * h3i).to(out_dt))
        tl.store(out_base + 6 * C, (0.25 * (h4r + h5r + h6r + h7r)).to(out_dt))
        tl.store(out_base + 7 * C, (0.25 * (h4i + h5i + h6i + h7i)).to(out_dt))
        tl.store(out_base + 8 * C, (0.5 * (db0r + db1r)).to(out_dt))
        tl.store(out_base + 9 * C, (0.5 * (db0i + db1i)).to(out_dt))
        tl.store(out_base + 10 * C, (u4 * h4r + u5 * h5r + u6 * h6r + u7 * h7r).to(out_dt))
        tl.store(out_base + 11 * C, (u4 * h4i + u5 * h5i + u6 * h6i + u7 * h7i).to(out_dt))

    @triton.jit
    def _perim_prep_fwd_kernel(
        Raw_ptr,
        ABRing_ptr,
        C: tl.constexpr,
    ):
        """Fused 28-square perimeter ring generator -> L1-resident `[B, C, 6, 28]`."""
        pid = tl.program_id(0)
        b = pid // C
        c = pid % C
        p = tl.arange(0, 32)
        mask = p < 28

        raw_base = Raw_ptr + b * (28 * 4 * C) + p * (4 * C) + c
        phi = tl.load(raw_base + 0 * C, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(raw_base + 1 * C, mask=mask, other=0.0).to(tl.float32)
        t = tl.load(raw_base + 2 * C, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(raw_base + 3 * C, mask=mask, other=0.0).to(tl.float32)

        pr = tl.cos(phi)
        pi = tl.sin(phi)
        src = tl.sigmoid(s)
        alpha = (1.0 - src) * tl.sigmoid(t) * 0.92
        ar = alpha * tl.cos(w)
        ai = alpha * tl.sin(w)
        br = src * pr
        bi = src * pi

        out_base = ABRing_ptr + pid * (6 * 28)
        tl.store(out_base + 0 * 28 + p, pr, mask=mask)
        tl.store(out_base + 1 * 28 + p, pi, mask=mask)
        tl.store(out_base + 2 * 28 + p, ar, mask=mask)
        tl.store(out_base + 3 * 28 + p, ai, mask=mask)
        tl.store(out_base + 4 * 28 + p, br, mask=mask)
        tl.store(out_base + 5 * 28 + p, bi, mask=mask)

    @triton.jit
    def _perim_ring_horner_fwd_kernel(
        ABRing_ptr,
        PerimIdx_ptr,
        Grid_ptr,
        C: tl.constexpr,
    ):
        """Fused CW + CCW 16-step backward Horner ring scan + chiral split + scatter into `[B, 4C, 64]`."""
        pid = tl.program_id(0)
        b = pid // C
        c = pid % C
        p = tl.arange(0, 32)
        mask = p < 28

        base = ABRing_ptr + pid * (6 * 28)
        pr = tl.load(base + 0 * 28 + p, mask=mask, other=1.0)
        pi = tl.load(base + 1 * 28 + p, mask=mask, other=0.0)
        ar_p = base + 2 * 28
        ai_p = base + 3 * 28
        br_p = base + 4 * 28
        bi_p = base + 5 * 28

        # CW (d = +1): exact 16-step backward Horner matching 4-step Kogge-Stone + 1-step shift
        cwr = tl.zeros([32], dtype=tl.float32)
        cwi = tl.zeros([32], dtype=tl.float32)
        for step in tl.static_range(16):
            k = 16 - step
            q = (p - k + 28) % 28  # Always >= 12 > 0 (avoids signed-modulo ambiguity!)
            ark = tl.load(ar_p + q, mask=mask, other=1.0)
            aik = tl.load(ai_p + q, mask=mask, other=0.0)
            brk = tl.load(br_p + q, mask=mask, other=0.0)
            bik = tl.load(bi_p + q, mask=mask, other=0.0)
            nr = brk + (ark * cwr - aik * cwi)
            ni = bik + (ark * cwi + aik * cwr)
            cwr, cwi = nr, ni

        # CCW (d = -1): exact 16-step backward Horner
        ccwr = tl.zeros([32], dtype=tl.float32)
        ccwi = tl.zeros([32], dtype=tl.float32)
        for step in tl.static_range(16):
            k = 16 - step
            q = (p + k) % 28
            ark = tl.load(ar_p + q, mask=mask, other=1.0)
            aik = tl.load(ai_p + q, mask=mask, other=0.0)
            brk = tl.load(br_p + q, mask=mask, other=0.0)
            bik = tl.load(bi_p + q, mask=mask, other=0.0)
            nr = brk + (ark * ccwr - aik * ccwi)
            ni = bik + (ark * ccwi + aik * ccwr)
            ccwr, ccwi = nr, ni

        # Relative holonomy conj(psi) * incoming
        hr0 = pr * cwr + pi * cwi
        hi0 = pr * cwi - pi * cwr
        hr1 = pr * ccwr + pi * ccwi
        hi1 = pr * ccwi - pi * ccwr

        sym_r = 0.5 * (hr0 + hr1)
        sym_i = 0.5 * (hi0 + hi1)
        dr_diff = hr0 - hr1
        di_diff = hi0 - hi1
        chi_r = tl.sqrt(dr_diff * dr_diff + 1.0e-6)
        chi_i = tl.sqrt(di_diff * di_diff + 1.0e-6)

        sq = tl.load(PerimIdx_ptr + p, mask=mask, other=0)
        out_dt = Grid_ptr.dtype.element_ty
        g_base = Grid_ptr + b * (4 * C * 64)
        tl.store(g_base + (0 * C + c) * 64 + sq, sym_r.to(out_dt), mask=mask)
        tl.store(g_base + (1 * C + c) * 64 + sq, sym_i.to(out_dt), mask=mask)
        tl.store(g_base + (2 * C + c) * 64 + sq, chi_r.to(out_dt), mask=mask)
        tl.store(g_base + (3 * C + c) * 64 + sq, chi_i.to(out_dt), mask=mask)


# ---------------------------------------------------------------------------
# 2. Functional Dispatcher: Triton SRAM Kernel <-> Fused Algebraic PyTorch Fallback
# ---------------------------------------------------------------------------


# Pure PyTorch / torch.compile compatible (torch.jit.script removed in PyTorch 2.16+)
def _fused_hermitian_ctc_weights_static(
    sr: torch.Tensor,
    si: torch.Tensor,
    cos_p: torch.Tensor,
    sin_p: torch.Tensor,
    bias_b: torch.Tensor,
    lam: torch.Tensor,
    eta: torch.Tensor,
    one_minus_eta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Static-gamma fused CTC weights on contiguous `[B, H, N, N]` (skips `- d_gamma * r_mat`)."""
    ar = sr * cos_p - si * sin_p
    ai = sr * sin_p + si * cos_p
    a_mag = torch.sqrt(ar * ar + ai * ai + 1e-4)
    env = ar + lam * a_mag + bias_b
    m = F.softmax(env, dim=-1)
    inv_mag = eta / a_mag
    wr = m * (one_minus_eta + ar * inv_mag)
    wi = m * (ai * inv_mag)
    return wr, wi


# Pure PyTorch / torch.compile compatible (torch.jit.script removed in PyTorch 2.16+)
def _fused_hybrid_phase_weights_static(
    sr: torch.Tensor,
    si: torch.Tensor,
    cos_p: torch.Tensor,
    sin_p: torch.Tensor,
    bias_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ar = sr * cos_p - si * sin_p
    m = F.softmax(ar + bias_b, dim=-1)
    return m * cos_p, m * sin_p


# Pure PyTorch / torch.compile compatible (torch.jit.script removed in PyTorch 2.16+)
def _fused_real_softmax_weights_static(
    sr: torch.Tensor,
    si: torch.Tensor,
    cos_p: torch.Tensor,
    sin_p: torch.Tensor,
    bias_b: torch.Tensor,
) -> torch.Tensor:
    ar = sr * cos_p - si * sin_p
    return F.softmax(ar + bias_b, dim=-1)


def _pytorch_fused_hermitian_ctc_attention(
    qkv_packed: torch.Tensor,
    bias_b: torch.Tensor,
    cos_p: torch.Tensor,
    sin_p: torch.Tensor,
    r_mat: Optional[torch.Tensor] = None,
    ring_norm: Optional[torch.Tensor] = None,
    delta_omega: Optional[torch.Tensor] = None,
    delta_gamma: Optional[torch.Tensor] = None,
    lam: Optional[torch.Tensor] = None,
    eta: Optional[torch.Tensor] = None,
    attn_mode: str = "hermitian_ctc",
) -> torch.Tensor:
    """Fast zero-extra-copy PyTorch fallback using contiguous `bmm` + in-place `baddbmm_`.

    Args:
        qkv_packed: `[B, N, 3, H, 2*d_h]` contiguous tensor with `Q` already pre-scaled by
            `1/sqrt(2*d_h)` and last dim `[Re (d_h), Im (d_h)]`.
        bias_b, cos_p, sin_p: `[1, H, N, N]` pre-cached D4 geometry tables.
        r_mat: `[1, 1, N, N]` Euclidean distance matrix (used when `delta_gamma is not None`).
        ring_norm: `[1, 1, N, 1]` D4 concentric ring coords (used when `delta_omega is not None`).
        delta_omega, delta_gamma: optional `[B, H]` board-adaptive modulations.
        lam, eta: `[1, H, 1, 1]` pre-cached CTC parameters (used in `"hermitian_ctc"`).

    Returns:
        `[B, N, H, 2*d_h]` contiguous packed `[mr, mi]` ready for pre-permuted `w_o_packed`.
    """
    B, N, _, H, two_d = qkv_packed.shape
    BH = B * H
    d_h = two_d // 2
    orig_dtype = qkv_packed.dtype
    work_dtype = torch.float32 if orig_dtype == torch.float16 else orig_dtype

    # Single contiguous permute for Q, K, V -> each [B*H, N, 2*d_h]
    qkv_h = qkv_packed.permute(2, 0, 3, 1, 4).contiguous()
    q_ri, k_ri, v_ri = qkv_h[0], qkv_h[1], qkv_h[2]  # each contiguous [B, H, N, 2*d_h]

    if delta_omega is not None and ring_norm is not None:
        ang = delta_omega.to(work_dtype).view(B, H, 1, 1) * ring_norm.to(work_dtype)
        c_om = torch.cos(ang).to(orig_dtype)
        s_om = torch.sin(ang).to(orig_dtype)
        qr, qi = q_ri.split(d_h, dim=-1)
        q_ri = torch.cat([qr * c_om - qi * s_om, qr * s_om + qi * c_om], dim=-1)

    q_flat = q_ri.view(BH, N, two_d)
    k_flat = k_ri.view(BH, N, two_d)
    kr, ki = k_flat.split(d_h, dim=-1)
    k_swap_flat = torch.cat([ki, -kr], dim=-1)

    # Two contiguous bmm calls -> strictly contiguous [B, H, N, N] sr & si (zero strided penalty!)
    sr = torch.bmm(q_flat, k_flat.transpose(1, 2)).view(B, H, N, N).to(work_dtype)
    si = torch.bmm(q_flat, k_swap_flat.transpose(1, 2)).view(B, H, N, N).to(work_dtype)

    bb = bias_b.to(work_dtype)
    cp = cos_p.to(work_dtype)
    sp = sin_p.to(work_dtype)
    has_dg = delta_gamma is not None and r_mat is not None

    if attn_mode == "hermitian_ctc":
        assert lam is not None and eta is not None
        lam_w = lam.to(work_dtype)
        eta_w = eta.to(work_dtype)
        if has_dg:
            assert delta_gamma is not None and r_mat is not None
            d_gamma = (0.5 * torch.tanh(delta_gamma.to(work_dtype))).view(B, H, 1, 1)
            wr, wi = _fused_hermitian_ctc_weights(sr, si, cp, sp, bb, r_mat.to(work_dtype), d_gamma, lam_w, eta_w)
        else:
            wr, wi = _fused_hermitian_ctc_weights_static(sr, si, cp, sp, bb, lam_w, eta_w, 1.0 - eta_w)
        wr_flat = wr.to(orig_dtype).view(BH, N, N)
        wi_flat = wi.to(orig_dtype).view(BH, N, N)
        v_flat = v_ri.view(BH, N, two_d)
        vr, vi = v_flat.split(d_h, dim=-1)
        v_nivr_flat = torch.cat([-vi, vr], dim=-1)
        # Zero-copy bmm + in-place baddbmm_ (fuses `+` directly into GEMM epilogue, zero 67MB cat!)
        out_flat = torch.bmm(wr_flat, v_flat)
        out_flat.baddbmm_(wi_flat, v_nivr_flat)
    elif attn_mode == "hybrid_phase":
        if has_dg:
            assert delta_gamma is not None and r_mat is not None
            d_gamma = (0.5 * torch.tanh(delta_gamma.to(work_dtype))).view(B, H, 1, 1)
            wr, wi = _fused_hybrid_phase_weights(sr, si, cp, sp, bb, r_mat.to(work_dtype), d_gamma)
        else:
            wr, wi = _fused_hybrid_phase_weights_static(sr, si, cp, sp, bb)
        wr_flat = wr.to(orig_dtype).view(BH, N, N)
        wi_flat = wi.to(orig_dtype).view(BH, N, N)
        v_flat = v_ri.view(BH, N, two_d)
        vr, vi = v_flat.split(d_h, dim=-1)
        v_nivr_flat = torch.cat([-vi, vr], dim=-1)
        out_flat = torch.bmm(wr_flat, v_flat)
        out_flat.baddbmm_(wi_flat, v_nivr_flat)
    else:
        if has_dg:
            assert delta_gamma is not None and r_mat is not None
            d_gamma = (0.5 * torch.tanh(delta_gamma.to(work_dtype))).view(B, H, 1, 1)
            m = _fused_real_softmax_weights(sr, si, cp, sp, bb, r_mat.to(work_dtype), d_gamma)
        else:
            m = _fused_real_softmax_weights_static(sr, si, cp, sp, bb)
        out_flat = torch.bmm(m.to(orig_dtype).view(BH, N, N), v_ri.view(BH, N, two_d))

    return out_flat.view(B, H, N, two_d).transpose(1, 2).contiguous()  # [B, N, H, 2*d_h]


def hermitian_ctc_attention_fused(
    qkv_packed: torch.Tensor,
    bias_b: torch.Tensor,
    cos_p: torch.Tensor,
    sin_p: torch.Tensor,
    *,
    r_mat: Optional[torch.Tensor] = None,
    ring_norm: Optional[torch.Tensor] = None,
    delta_omega: Optional[torch.Tensor] = None,
    delta_gamma: Optional[torch.Tensor] = None,
    lam: Optional[torch.Tensor] = None,
    eta: Optional[torch.Tensor] = None,
    attn_mode: str = "hermitian_ctc",
    use_triton: Optional[bool] = None,
) -> torch.Tensor:
    """Dispatch `HermitianCTCAttention` to the SRAM-resident Triton kernel or fused PyTorch path.

    Args:
        qkv_packed: `[B, N, 3, H, 2*d_h]` pre-scaled complex QKV projection output.
        bias_b, cos_p, sin_p: `[1, H, N, N]` or `[H, N, N]` pre-cached D4 geometry tables.
        r_mat: `[1, 1, N, N]` or `[N, N]` Euclidean distance table.
        ring_norm: `[1, 1, N, 1]` or `[N]` D4 concentric ring vector.
        delta_omega, delta_gamma: optional `[B, H]` MetaPlasticAdapter modulations.
        lam, eta: `[1, H, 1, 1]` or `[H]` pre-cached CTC parameters.
        attn_mode: `"hermitian_ctc" | "hybrid_phase" | "real_softmax"`.
        use_triton: `None` => auto-dispatch when Triton + CUDA + `N <= 128`.

    Returns:
        `[B, N, H, 2*d_h]` contiguous packed `[mr, mi]` head outputs.
    """
    B, N, three, H, two_d = qkv_packed.shape
    if three != 3 or two_d % 2 != 0:
        raise ValueError(f"Expected qkv_packed [B, N, 3, H, 2*d_h], got {tuple(qkv_packed.shape)}.")
    d_h = two_d // 2

    want_triton = TRITON_AVAILABLE if use_triton is None else bool(use_triton and TRITON_AVAILABLE)
    can_triton = want_triton and qkv_packed.is_cuda and N <= 128

    if can_triton:
        bias_3d = bias_b.squeeze(0).contiguous() if bias_b.ndim == 4 else bias_b.contiguous()
        cos_3d = cos_p.squeeze(0).contiguous() if cos_p.ndim == 4 else cos_p.contiguous()
        sin_3d = sin_p.squeeze(0).contiguous() if sin_p.ndim == 4 else sin_p.contiguous()

        has_dom = delta_omega is not None and ring_norm is not None
        has_dg = delta_gamma is not None and r_mat is not None

        r_2d = (r_mat.reshape(N, N).contiguous() if has_dg and r_mat is not None else bias_3d[0])
        rn_1d = (ring_norm.reshape(N).contiguous() if has_dom and ring_norm is not None else bias_3d[0, 0])
        dom_2d = delta_omega.contiguous() if has_dom and delta_omega is not None else bias_3d[0]
        dg_2d = delta_gamma.contiguous() if has_dg and delta_gamma is not None else bias_3d[0]

        mode_id = _ATTN_MODE_TO_INT[attn_mode]
        lam_1d = lam.reshape(H).contiguous() if (mode_id == 0 and lam is not None) else bias_3d[:, 0, 0]
        eta_1d = eta.reshape(H).contiguous() if (mode_id == 0 and eta is not None) else bias_3d[:, 0, 0]

        out = torch.empty((B, N, H, two_d), device=qkv_packed.device, dtype=qkv_packed.dtype)
        half_d = max(8, _next_power_of_2(d_h))
        block_d2 = 2 * half_d
        block_n = max(16, _next_power_of_2(N))
        block_m = 32 if N >= 32 else max(16, _next_power_of_2(N))
        use_ieee = bool(qkv_packed.dtype == torch.float32 and _TRITON_DOT_HAS_INPUT_PRECISION)

        grid = (triton.cdiv(N, block_m), B * H)
        _hermitian_ctc_attn_fwd_kernel[grid](
            qkv_packed,
            bias_3d,
            cos_3d,
            sin_3d,
            r_2d,
            rn_1d,
            dom_2d,
            dg_2d,
            lam_1d,
            eta_1d,
            out,
            qkv_packed.stride(0),
            qkv_packed.stride(1),
            qkv_packed.stride(2),
            qkv_packed.stride(3),
            qkv_packed.stride(4),
            bias_3d.stride(0),
            bias_3d.stride(1),
            bias_3d.stride(2),
            r_2d.stride(0),
            r_2d.stride(1),
            dom_2d.stride(0) if has_dom else 0,
            dom_2d.stride(1) if has_dom else 0,
            dg_2d.stride(0) if has_dg else 0,
            dg_2d.stride(1) if has_dg else 0,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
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
        return out

    bias_4d = bias_b.unsqueeze(0) if bias_b.ndim == 3 else bias_b
    cos_4d = cos_p.unsqueeze(0) if cos_p.ndim == 3 else cos_p
    sin_4d = sin_p.unsqueeze(0) if sin_p.ndim == 3 else sin_p
    r_4d = r_mat.view(1, 1, N, N) if (r_mat is not None and r_mat.ndim < 4) else r_mat
    rn_4d = ring_norm.view(1, 1, N, 1) if (ring_norm is not None and ring_norm.ndim < 4) else ring_norm
    lam_4d = lam.view(1, H, 1, 1) if (lam is not None and lam.ndim < 4) else lam
    eta_4d = eta.view(1, H, 1, 1) if (eta is not None and eta.ndim < 4) else eta
    return _pytorch_fused_hermitian_ctc_attention(
        qkv_packed,
        bias_4d,
        cos_4d,
        sin_4d,
        r_mat=r_4d,
        ring_norm=rn_4d,
        delta_omega=delta_omega,
        delta_gamma=delta_gamma,
        lam=lam_4d,
        eta=eta_4d,
        attn_mode=attn_mode,
    )


# ---------------------------------------------------------------------------
# 3. Drop-In Optimized Sub-Modules (Zero Edits to `hopf_v5.py`!)
# ---------------------------------------------------------------------------


def _pack_qkv_and_o_weights(
    attn: HermitianCTCAttention,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-pack `w_qkv` into head-interleaved `[3, H, 2*d_h]` (with `scale` folded into Q)
    and permute `w_o` columns to match `[H, 2*d_h]` directly with ZERO runtime transposes!
    """
    D_c, H, d_h = attn.D_c, attn.H, attn.d_h
    # Original w_qkv rows: [Q_re, K_re, V_re, Q_im, K_im, V_im] (6 chunks of D_c)
    w_qkv_orig = torch.cat(
        [
            torch.cat([attn.qkv_re, -attn.qkv_im], dim=1),
            torch.cat([attn.qkv_im, attn.qkv_re], dim=1),
        ],
        dim=0,
    )  # [6*D_c, 2*D_c]
    w_r, w_i = w_qkv_orig.chunk(2, dim=0)  # each [3*D_c, 2*D_c]
    wq_r, wk_r, wv_r = w_r.chunk(3, dim=0)
    wq_i, wk_i, wv_i = w_i.chunk(3, dim=0)

    # Fold 1/sqrt(2*d_h) directly into Q projection weights!
    wq_r = wq_r * attn.scale
    wq_i = wq_i * attn.scale

    def _pack_heads(wr_part: torch.Tensor, wi_part: torch.Tensor) -> torch.Tensor:
        # [H, d_h, 2*D_c] -> cat along d_h -> [H, 2*d_h, 2*D_c]
        return torch.cat(
            [wr_part.view(H, d_h, 2 * D_c), wi_part.view(H, d_h, 2 * D_c)], dim=1
        )

    # Output row order: [3, H, 2*d_h] flattened to [6*D_c, 2*D_c]
    w_qkv_packed = torch.stack(
        [_pack_heads(wq_r, wq_i), _pack_heads(wk_r, wk_i), _pack_heads(wv_r, wv_i)], dim=0
    ).reshape(6 * D_c, 2 * D_c).contiguous()

    # Permute columns of o_proj.block_weight() from [Re(0..D_c-1), Im(0..D_c-1)]
    # to head-interleaved [h0_Re, h0_Im, h1_Re, h1_Im, ..., h_{H-1}_Re, h_{H-1}_Im]
    w_o_orig = attn.o_proj.block_weight()  # [2*D_c, 2*D_c]
    col_perm: list[int] = []
    for h in range(H):
        col_perm.extend(range(h * d_h, (h + 1) * d_h))
        col_perm.extend(range(D_c + h * d_h, D_c + (h + 1) * d_h))
    perm_t = torch.tensor(col_perm, device=w_o_orig.device, dtype=torch.long)
    w_o_packed = w_o_orig.index_select(1, perm_t).contiguous()
    return w_qkv_packed, w_o_packed


class OptimizedHermitianCTCAttention(nn.Module):
    """Drop-in cached + Triton/algebraic-fused replacement for `HermitianCTCAttention`."""

    def __init__(
        self,
        src: HermitianCTCAttention,
        geom: torch.Tensor,
        *,
        use_triton: Optional[bool] = None,
        cache_dtypes: Sequence[torch.dtype] = (torch.float32,),
    ) -> None:
        super().__init__()
        self.src = src
        self.D_c = src.D_c
        self.H = src.H
        self.d_h = src.d_h
        self.attn_mode = src.attn_mode
        self.scale = src.scale
        self.use_triton = use_triton

        self.register_buffer("_geom_ref", geom.detach().clone(), persistent=False)
        self._dtype_cache: dict[tuple[torch.device, torch.dtype], dict[str, Any]] = {}
        self._build_master_caches()
        for dt in cache_dtypes:
            self._get_cache(self._w_qkv_f32.device, dt)

    @torch.no_grad()
    def _build_master_caches(self) -> None:
        src = self.src
        geom = self._geom_ref.to(device=src.qkv_re.device, dtype=torch.float32)
        N = geom.shape[-1]

        w_qkv_p, w_o_p = _pack_qkv_and_o_weights(src)
        self.register_buffer("_w_qkv_f32", w_qkv_p.float(), persistent=False)
        self.register_buffer("_w_o_f32", w_o_p.float(), persistent=False)

        geo_b = torch.einsum("hk,kij->hij", src.geo_bias_w.float(), geom)
        gamma_0 = F.softplus(src.gamma_raw.float()).view(self.H, 1, 1)
        bias_b = (geo_b - gamma_0 * geom[0].view(1, N, N)).contiguous()
        phi = torch.einsum("hk,kij->hij", src.geo_phase_w.float(), geom[:4])
        cos_p = torch.cos(phi).contiguous()
        sin_p = torch.sin(phi).contiguous()
        r_mat = geom[0].contiguous()

        self.register_buffer("_bias_f32", bias_b, persistent=False)
        self.register_buffer("_cos_f32", cos_p, persistent=False)
        self.register_buffer("_sin_f32", sin_p, persistent=False)
        self.register_buffer("_r_f32", r_mat, persistent=False)

        if src.attn_mode == "hermitian_ctc":
            assert src.ctc_lambda_raw is not None and src.ctc_eta_logit is not None
            lam = F.softplus(src.ctc_lambda_raw.float()).reshape(self.H).contiguous()
            eta = torch.sigmoid(src.ctc_eta_logit.float()).reshape(self.H).contiguous()
        else:
            lam = torch.zeros(self.H, device=src.qkv_re.device, dtype=torch.float32)
            eta = torch.zeros(self.H, device=src.qkv_re.device, dtype=torch.float32)
        self.register_buffer("_lam_f32", lam, persistent=False)
        self.register_buffer("_eta_f32", eta, persistent=False)
        self._dtype_cache.clear()

    def refresh_caches(self) -> None:
        self._build_master_caches()

    def _get_cache(self, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
        key = (device, dtype)
        entry = self._dtype_cache.get(key)
        if entry is not None:
            return entry
        work_dt = torch.float32 if dtype == torch.float16 else dtype
        entry = {
            "w_qkv": self._w_qkv_f32.to(device=device, dtype=dtype),
            "w_o": self._w_o_f32.to(device=device, dtype=dtype),
            "bias_b": self._bias_f32.to(device=device, dtype=work_dt),
            "cos_p": self._cos_f32.to(device=device, dtype=work_dt),
            "sin_p": self._sin_f32.to(device=device, dtype=work_dt),
            "r_mat": self._r_f32.to(device=device, dtype=work_dt),
            "lam": self._lam_f32.to(device=device, dtype=work_dt),
            "eta": self._eta_f32.to(device=device, dtype=work_dt),
        }
        self._dtype_cache[key] = entry
        return entry

    def forward(
        self,
        z: torch.Tensor,
        geom: torch.Tensor,
        ring_norm: torch.Tensor,
        delta_omega: Optional[torch.Tensor] = None,
        delta_gamma: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.training:
            return self.src(z, geom, ring_norm, delta_omega=delta_omega, delta_gamma=delta_gamma)
        B, N, _ = z.shape
        c = self._get_cache(z.device, z.dtype)
        qkv = F.linear(z, c["w_qkv"]).view(B, N, 3, self.H, 2 * self.d_h)
        out_heads = hermitian_ctc_attention_fused(
            qkv,
            c["bias_b"],
            c["cos_p"],
            c["sin_p"],
            r_mat=c["r_mat"] if delta_gamma is not None else None,
            ring_norm=ring_norm if delta_omega is not None else None,
            delta_omega=delta_omega,
            delta_gamma=delta_gamma,
            lam=c["lam"] if self.attn_mode == "hermitian_ctc" else None,
            eta=c["eta"] if self.attn_mode == "hermitian_ctc" else None,
            attn_mode=self.attn_mode,
            use_triton=self.use_triton,
        )
        return F.linear(out_heads.view(B, N, 2 * self.D_c), c["w_o"])

    def exact_macs(self, num_tokens: int = 64) -> int:
        return self.src.exact_macs(num_tokens)


class OptimizedComplexSwiGLU(nn.Module):
    """Drop-in cached + Triton-fused replacement for `ComplexSwiGLU`."""

    def __init__(
        self,
        src: ComplexSwiGLU,
        *,
        use_triton: Optional[bool] = None,
        cache_dtypes: Sequence[torch.dtype] = (torch.float32,),
    ) -> None:
        super().__init__()
        self.src = src
        self.D_c = src.D_c
        self.M_c = src.M_c
        self.use_triton = use_triton
        self._dtype_cache: dict[tuple[torch.device, torch.dtype], dict[str, torch.Tensor]] = {}
        self._build_master_caches()
        for dt in cache_dtypes:
            self._get_cache(self._w_gu_f32.device, dt)

    @torch.no_grad()
    def _build_master_caches(self) -> None:
        src = self.src
        M_c = self.M_c
        # Pack rows directly as [gr (M_c), gi (M_c), ur (M_c), ui (M_c)]!
        w_gu_orig = torch.cat(
            [
                torch.cat([src.gu_re, -src.gu_im], dim=1),
                torch.cat([src.gu_im, src.gu_re], dim=1),
            ],
            dim=0,
        )  # [4*M_c, 2*D_c]
        gr_w, ur_w, gi_w, ui_w = w_gu_orig.split(M_c, dim=0)
        w_gu_packed = torch.cat([gr_w, gi_w, ur_w, ui_w], dim=0).contiguous()
        w_down_packed = src.w_down.block_weight().contiguous()

        self.register_buffer("_w_gu_f32", w_gu_packed.float(), persistent=False)
        self.register_buffer("_w_down_f32", w_down_packed.float(), persistent=False)
        self.register_buffer("_bias_f32", src.gate_bias.detach().float().contiguous(), persistent=False)
        self._dtype_cache.clear()

    def refresh_caches(self) -> None:
        self._build_master_caches()

    def _get_cache(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        key = (device, dtype)
        entry = self._dtype_cache.get(key)
        if entry is not None:
            return entry
        entry = {
            "w_gu": self._w_gu_f32.to(device=device, dtype=dtype),
            "w_down": self._w_down_f32.to(device=device, dtype=dtype),
            "bias": self._bias_f32.to(device=device, dtype=dtype),
            "bias_f32": self._bias_f32.to(device=device, dtype=torch.float32),
        }
        self._dtype_cache[key] = entry
        return entry

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.training:
            return self.src(z)
        B, N, _ = z.shape
        M_c = self.M_c
        c = self._get_cache(z.device, z.dtype)
        gu = F.linear(z, c["w_gu"])  # [B, N, 4*M_c] = [gr, gi, ur, ui]

        want_triton = TRITON_AVAILABLE if self.use_triton is None else bool(self.use_triton and TRITON_AVAILABLE)
        if want_triton and z.is_cuda and gu.is_contiguous():
            gated = torch.empty((B, N, 2 * M_c), device=z.device, dtype=z.dtype)
            block_m = max(16, _next_power_of_2(M_c))
            _complex_swiglu_act_fwd_kernel[(B * N,)](
                gu,
                c["bias_f32"],
                gated,
                M_C=M_c,
                BLOCK_M=block_m,
                num_warps=2 if block_m <= 64 else 4,
            )
            return F.linear(gated, c["w_down"])

        gr, gi, ur, ui = gu.split(M_c, dim=-1)
        if z.dtype == torch.float16:
            g_mag = torch.sqrt(gr.float().pow(2) + gi.float().pow(2) + 1e-5)
            act = F.silu(g_mag + c["bias_f32"]).to(z.dtype)
        else:
            g_mag = torch.sqrt(gr * gr + gi * gi + 1e-5)
            act = F.silu(g_mag + c["bias"])
        gated = torch.cat([act * ur, act * ui], dim=-1)
        return F.linear(gated, c["w_down"])

    def exact_macs(self, num_tokens: int = 64) -> int:
        return self.src.exact_macs(num_tokens)


class OptimizedFastRayHolonomyStem(nn.Module):
    """Drop-in 4x-fewer-FLOP factored directional gate + Triton Horner ray stem."""

    def __init__(
        self,
        src: FastRayHolonomyStem,
        *,
        use_triton: Optional[bool] = None,
        cache_dtypes: Sequence[torch.dtype] = (torch.float32,),
    ) -> None:
        super().__init__()
        self.src = src
        self.C = src.C
        self.in_channels = src.in_channels
        self.dir_dim = src.dir_dim
        self.out_channels = src.out_channels
        self.use_triton = use_triton

        # Precompute split cardinal (0..3) and diagonal (4..7) neighbor indices for fast PyTorch fallback
        # src.nb_all_idx has shape [6*8*64] -> reshape to [6, 8, 64]
        nb_i = src.nb_all_idx.view(6, 8, 64)
        nb_v = src.nb_all_val.view(6, 8, 64)
        self.register_buffer("_card_nb_idx", nb_i[:, 0:4, :].reshape(6, 256).contiguous(), persistent=False)
        self.register_buffer("_card_nb_val", nb_v[:, 0:4, :].contiguous(), persistent=False)  # [6, 4, 64]
        self.register_buffer("_diag_nb_idx", nb_i[:, 4:8, :].reshape(6, 256).contiguous(), persistent=False)
        self.register_buffer("_diag_nb_val", nb_v[:, 4:8, :].contiguous(), persistent=False)  # [6, 4, 64]

        self._dtype_cache: dict[tuple[torch.device, torch.dtype], dict[str, torch.Tensor]] = {}
        self._build_master_caches()
        for dt in cache_dtypes:
            self._get_cache(self._w_dir_f32.device, dt)

    @torch.no_grad()
    def _build_master_caches(self) -> None:
        src = self.src
        C, E = self.C, self.dir_dim
        # Algebraically factor card_dir_gate [C, 5E] & diag_dir_gate [C, 5E] into ONE [10*C, E] GEMM!
        # Since e_desc = [e_loc, e_up, e_dn, 0.5*(e_fup0+e_fup1), 0.5*(e_fdn0+e_fdn1)],
        # pre-scaling W3 and W4 by 0.5 yields 4x fewer MACs & 10x less gather traffic with bit-exact parity!
        wc = src.card_dir_gate.weight.detach().float().view(C, 5, E)
        wd = src.diag_dir_gate.weight.detach().float().view(C, 5, E)
        bc = src.card_dir_gate.bias.detach().float()
        bd = src.diag_dir_gate.bias.detach().float()

        w_dir_fused = torch.cat(
            [
                wc[:, 0], wc[:, 1], wc[:, 2], 0.5 * wc[:, 3], 0.5 * wc[:, 4],
                wd[:, 0], wd[:, 1], wd[:, 2], 0.5 * wd[:, 3], 0.5 * wd[:, 4],
            ],
            dim=0,
        ).contiguous()  # [10*C, E]
        zeros_4c = torch.zeros(4 * C, device=bc.device, dtype=torch.float32)
        b_dir_fused = torch.cat([bc, zeros_4c, bd, zeros_4c], dim=0).contiguous()  # [10*C]

        self.register_buffer("_w_dir_f32", w_dir_fused, persistent=False)
        self.register_buffer("_b_dir_f32", b_dir_fused, persistent=False)
        self.register_buffer("_w_ray_f32", src.ray_proj.weight.detach().float().contiguous(), persistent=False)
        self.register_buffer("_b_ray_f32", src.ray_proj.bias.detach().float().contiguous(), persistent=False)
        self.register_buffer("_w_loc_f32", src.dir_proj.weight.detach().float().contiguous(), persistent=False)
        self.register_buffer("_b_loc_f32", src.dir_proj.bias.detach().float().contiguous(), persistent=False)
        self._dtype_cache.clear()

    def refresh_caches(self) -> None:
        self._build_master_caches()

    def _get_cache(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        key = (device, dtype)
        entry = self._dtype_cache.get(key)
        if entry is not None:
            return entry
        work_dt = torch.float32 if dtype == torch.float16 else dtype
        entry = {
            "w_ray": self._w_ray_f32.to(device=device, dtype=dtype),
            "b_ray": self._b_ray_f32.to(device=device, dtype=dtype),
            "w_loc": self._w_loc_f32.to(device=device, dtype=dtype),
            "b_loc": self._b_loc_f32.to(device=device, dtype=dtype),
            "w_dir": self._w_dir_f32.to(device=device, dtype=dtype),
            "b_dir": self._b_dir_f32.to(device=device, dtype=dtype),
            "flat_idx": self.src.flat_idx.to(device=device),
            "flat_valid": self.src.flat_valid.to(device=device, dtype=work_dt),
            "card_nb_idx": self._card_nb_idx.to(device=device),
            "card_nb_val": self._card_nb_val.to(device=device, dtype=dtype).view(6, 1, 4, 64, 1),
            "diag_nb_idx": self._diag_nb_idx.to(device=device),
            "diag_nb_val": self._diag_nb_val.to(device=device, dtype=dtype).view(6, 1, 4, 64, 1),
        }
        self._dtype_cache[key] = entry
        return entry

    def forward(self, tokens_in: torch.Tensor) -> torch.Tensor:
        if self.training:
            return self.src(tokens_in)
        B, N, _ = tokens_in.shape
        C = self.C
        orig_dtype = tokens_in.dtype
        work_dtype = torch.float32 if orig_dtype == torch.float16 else orig_dtype
        c = self._get_cache(tokens_in.device, orig_dtype)

        raw = F.linear(tokens_in, c["w_ray"], c["b_ray"])              # [B, 64, 7*C]
        e_loc = F.silu(F.linear(tokens_in, c["w_loc"], c["b_loc"]))    # [B, 64, E]
        p_dir = F.linear(e_loc, c["w_dir"], c["b_dir"])                # [B, 64, 10*C]

        want_triton = TRITON_AVAILABLE if self.use_triton is None else bool(self.use_triton and TRITON_AVAILABLE)
        if want_triton and tokens_in.is_cuda and N == 64:
            raw_c = raw.contiguous()
            p_dir_c = p_dir.contiguous()
            ab = torch.empty((B, C, 10, 64), device=tokens_in.device, dtype=torch.float32)
            p_cm = torch.empty((B, C, 10, 64), device=tokens_in.device, dtype=torch.float32)
            out = torch.empty((B, 64, 12 * C), device=tokens_in.device, dtype=orig_dtype)
            _ray_prep_fwd_kernel[(B * C,)](raw_c, p_dir_c, ab, p_cm, C=C, num_warps=2)
            _ray_horner_aggregate_fwd_kernel[(B * C,)](ab, p_cm, out, C=C, num_warps=2)
            return out

        # Fast PyTorch fallback using 4x-fewer-FLOP factored directional gather (FP32 sum matches TensorCore/Triton)
        hr, hi = _fused_complex_ray_scan(raw.to(work_dtype), c["flat_idx"], c["flat_valid"], C)
        p_terms = p_dir.float().split(C, dim=-1)  # 10 x [B, 64, C] in FP32

        def _gather_gate(p0, p1, p2, p3, p4, nb_idx, nb_val):
            nv = nb_val.float()
            g = p0.unsqueeze(1).expand(B, 4, N, C)
            g = g + p1.index_select(1, nb_idx[0]).view(B, 4, N, C) * nv[0]
            g = g + p2.index_select(1, nb_idx[1]).view(B, 4, N, C) * nv[1]
            g = g + p3.index_select(1, nb_idx[2]).view(B, 4, N, C) * nv[2]
            g = g + p3.index_select(1, nb_idx[3]).view(B, 4, N, C) * nv[3]
            g = g + p4.index_select(1, nb_idx[4]).view(B, 4, N, C) * nv[4]
            g = g + p4.index_select(1, nb_idx[5]).view(B, 4, N, C) * nv[5]
            return F.softmax(g, dim=1).to(work_dtype)

        u_c = _gather_gate(
            p_terms[0], p_terms[1], p_terms[2], p_terms[3], p_terms[4],
            c["card_nb_idx"], c["card_nb_val"],
        )
        u_d = _gather_gate(
            p_terms[5], p_terms[6], p_terms[7], p_terms[8], p_terms[9],
            c["diag_nb_idx"], c["diag_nb_val"],
        )
        return _fused_complex_ray_aggregate(hr, hi, u_c, u_d).to(orig_dtype)

    def extra_physics_macs(self) -> int:
        return self.src.extra_physics_macs()


# Pure PyTorch / torch.compile compatible (torch.jit.script removed in PyTorch 2.16+)
def _fused_perim_ring_scan_py(
    raw: torch.Tensor,
    ring_idx: torch.Tensor,
    c_ring: int,
) -> torch.Tensor:
    """NVRTC/JIT-fused 28-square CW/CCW ring Kogge-Stone + chiral decomposition fallback."""
    B = raw.shape[0]
    phi = raw[:, :, :c_ring]
    w = raw[:, :, c_ring : 2 * c_ring]
    t = raw[:, :, 2 * c_ring : 3 * c_ring]
    s = raw[:, :, 3 * c_ring :]
    pr = torch.cos(phi)
    pi = torch.sin(phi)
    src = torch.sigmoid(s)
    alpha = (1.0 - src) * torch.sigmoid(t) * 0.92
    ar = alpha * torch.cos(w)
    ai = alpha * torch.sin(w)
    br = src * pr
    bi = src * pi

    Ar = ar.repeat(1, 2, 1)
    Ai = ai.repeat(1, 2, 1)
    Br = br.repeat(1, 2, 1)
    Bi = bi.repeat(1, 2, 1)
    for s_i in range(4):
        idx = ring_idx[s_i]
        Apr = Ar.index_select(1, idx)
        Api = Ai.index_select(1, idx)
        Bpr = Br.index_select(1, idx)
        Bpi = Bi.index_select(1, idx)
        Br = Br + (Ar * Bpr - Ai * Bpi)
        Bi = Bi + (Ar * Bpi + Ai * Bpr)
        nAr = Ar * Apr - Ai * Api
        nAi = Ar * Api + Ai * Apr
        Ar, Ai = nAr, nAi

    inc_r = Br.index_select(1, ring_idx[4]).view(B, 2, 28, c_ring)
    inc_i = Bi.index_select(1, ring_idx[4]).view(B, 2, 28, c_ring)
    pr_u = pr.unsqueeze(1)
    pi_u = pi.unsqueeze(1)
    hr = pr_u * inc_r + pi_u * inc_i
    hi = pr_u * inc_i - pi_u * inc_r

    sym_r = 0.5 * (hr[:, 0] + hr[:, 1])
    sym_i = 0.5 * (hi[:, 0] + hi[:, 1])
    dr = hr[:, 0] - hr[:, 1]
    di = hi[:, 0] - hi[:, 1]
    chi_r = torch.sqrt(dr * dr + 1e-6)
    chi_i = torch.sqrt(di * di + 1e-6)
    return torch.cat([sym_r, sym_i, chi_r, chi_i], dim=-1)


class OptimizedFastPerimeterStem(nn.Module):
    """Drop-in Triton 16-step ring Horner + pre-baked `IsotropicConv3x3` perimeter stem."""

    def __init__(
        self,
        src: FastPerimeterStem,
        *,
        use_triton: Optional[bool] = None,
        cache_dtypes: Sequence[torch.dtype] = (torch.float32,),
    ) -> None:
        super().__init__()
        self.src = src
        self.C = src.C
        self.out_channels = src.out_channels
        self.use_triton = use_triton
        self._dtype_cache: dict[tuple[torch.device, torch.dtype], dict[str, torch.Tensor]] = {}
        self._build_master_caches()
        for dt in cache_dtypes:
            self._get_cache(self._iso_k_f32.device, dt)

    @torch.no_grad()
    def _build_master_caches(self) -> None:
        src = self.src
        iso = src.inflow
        c, k, d = iso.w_center.detach().float(), iso.w_card.detach().float(), iso.w_diag.detach().float()
        row0 = torch.cat([d, k, d], dim=-1)
        row1 = torch.cat([k, c, k], dim=-1)
        row2 = torch.cat([d, k, d], dim=-1)
        kernel = torch.cat([row0, row1, row2], dim=-2).contiguous()  # [4C, 1, 3, 3]

        self.register_buffer("_iso_k_f32", kernel, persistent=False)
        self.register_buffer("_w_ring_f32", src.ring_proj.weight.detach().float().contiguous(), persistent=False)
        self.register_buffer("_b_ring_f32", src.ring_proj.bias.detach().float().contiguous(), persistent=False)
        self._dtype_cache.clear()

    def refresh_caches(self) -> None:
        self._build_master_caches()

    def _get_cache(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        key = (device, dtype)
        entry = self._dtype_cache.get(key)
        if entry is not None:
            return entry
        entry = {
            "iso_k": self._iso_k_f32.to(device=device, dtype=dtype),
            "w_ring": self._w_ring_f32.to(device=device, dtype=dtype),
            "b_ring": self._b_ring_f32.to(device=device, dtype=dtype),
            "perim_idx": self.src.perim_idx.to(device=device),
            "ring_idx": self.src.ring_idx.to(device=device),
        }
        self._dtype_cache[key] = entry
        return entry

    def forward(self, tokens_in: torch.Tensor) -> torch.Tensor:
        if self.training:
            return self.src(tokens_in)
        B = tokens_in.shape[0]
        C = self.C
        orig_dtype = tokens_in.dtype
        c = self._get_cache(tokens_in.device, orig_dtype)

        p_in = tokens_in.index_select(1, c["perim_idx"])  # [B, 28, F]
        raw = F.linear(p_in, c["w_ring"], c["b_ring"])    # [B, 28, 4*C]

        want_triton = TRITON_AVAILABLE if self.use_triton is None else bool(self.use_triton and TRITON_AVAILABLE)
        if want_triton and tokens_in.is_cuda:
            ab_ring = torch.empty((B, C, 6, 28), device=tokens_in.device, dtype=torch.float32)
            grid_2d = torch.zeros((B, self.out_channels, 64), device=tokens_in.device, dtype=orig_dtype)
            _perim_prep_fwd_kernel[(B * C,)](raw.contiguous(), ab_ring, C=C, num_warps=1)
            _perim_ring_horner_fwd_kernel[(B * C,)](ab_ring, c["perim_idx"], grid_2d, C=C, num_warps=1)
            out_2d = F.conv2d(
                grid_2d.view(B, self.out_channels, 8, 8),
                c["iso_k"],
                padding=1,
                groups=self.out_channels,
            )
            return out_2d.view(B, self.out_channels, 64).transpose(1, 2).contiguous()

        j_ring = _fused_perim_ring_scan_py(raw.float(), c["ring_idx"], C).to(orig_dtype)
        grid = torch.zeros((B, 64, self.out_channels), device=tokens_in.device, dtype=orig_dtype)
        grid.index_copy_(1, c["perim_idx"], j_ring)
        grid_2d = grid.transpose(1, 2).contiguous().view(B, self.out_channels, 8, 8)
        out_2d = F.conv2d(grid_2d, c["iso_k"], padding=1, groups=self.out_channels)
        return out_2d.view(B, self.out_channels, 64).transpose(1, 2).contiguous()

    def extra_physics_macs(self) -> int:
        return self.src.extra_physics_macs()


class OptimizedRMSNorm(nn.Module):
    """Drop-in native fused `F.rms_norm` replacement for `RMSNorm` (1 kernel vs 7 ops)."""

    def __init__(self, src: RMSNorm, cache_dtypes: Sequence[torch.dtype] = (torch.float32,)) -> None:
        super().__init__()
        self.src = src
        self.dim = int(src.weight.numel())
        self.eps = float(src.eps)
        self._has_f_rms_norm = hasattr(F, "rms_norm")
        self._dtype_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
        self._build_master_caches()
        for dt in cache_dtypes:
            self._get_weight(src.weight.device, dt)

    @torch.no_grad()
    def _build_master_caches(self) -> None:
        self.register_buffer("_w_f32", self.src.weight.detach().float().contiguous(), persistent=False)
        self._dtype_cache.clear()

    def refresh_caches(self) -> None:
        self._build_master_caches()

    def _get_weight(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (device, dtype)
        w = self._dtype_cache.get(key)
        if w is None:
            w = self._w_f32.to(device=device, dtype=dtype)
            self._dtype_cache[key] = w
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training or not self._has_f_rms_norm:
            return self.src(x)
        return F.rms_norm(x, (self.dim,), self._get_weight(x.device, x.dtype), self.eps)


# ---------------------------------------------------------------------------
# 4. Exact Pure-PyTorch Mathematical Verifiers of the Triton Kernel Indexing
# ---------------------------------------------------------------------------


def _verify_triton_attn_indexing_math(
    qkv_packed: torch.Tensor,
    bias_b: torch.Tensor,
    cos_p: torch.Tensor,
    sin_p: torch.Tensor,
    lam: Optional[torch.Tensor] = None,
    eta: Optional[torch.Tensor] = None,
    attn_mode: str = "hermitian_ctc",
) -> torch.Tensor:
    """Exact CPU/GPU mirror of `_hermitian_ctc_attn_fwd_kernel`'s packed-column & swap indexing.

    Allows unit tests on Windows (without Triton installed) to rigorously verify `col_phys`,
    `col_swap`, `sign_k_swap`, `sign_v_swap`, and `2*sigmoid(2x)-1` algebra to `< 1e-5`!
    """
    B, N, _, H, two_d = qkv_packed.shape
    d_h = two_d // 2
    half_d = max(8, _next_power_of_2(d_h))
    block_d2 = 2 * half_d

    offs_d2 = torch.arange(block_d2, device=qkv_packed.device)
    is_re = offs_d2 < d_h
    is_im = (offs_d2 >= half_d) & (offs_d2 < half_d + d_h)
    mask_d2 = (is_re | is_im).float()
    col_phys = torch.where(is_re, offs_d2, (offs_d2 - half_d + d_h).clamp(0, two_d - 1))
    col_swap = torch.where(is_re, (offs_d2 + d_h).clamp(0, two_d - 1), (offs_d2 - half_d).clamp(0, two_d - 1))
    sign_k_swap = torch.where(is_re, 1.0, -1.0)
    sign_v_swap = torch.where(is_re, -1.0, 1.0)

    q_src = qkv_packed[:, :, 0].permute(0, 2, 1, 3).float()  # [B, H, N, 2*d_h]
    k_src = qkv_packed[:, :, 1].permute(0, 2, 1, 3).float()
    v_src = qkv_packed[:, :, 2].permute(0, 2, 1, 3).float()

    q_ri = q_src.index_select(-1, col_phys) * mask_d2
    k_ri = k_src.index_select(-1, col_phys) * mask_d2
    k_swap = k_src.index_select(-1, col_swap) * mask_d2 * sign_k_swap

    sr = torch.matmul(q_ri, k_ri.transpose(-2, -1))
    si = torch.matmul(q_ri, k_swap.transpose(-2, -1))

    bb = bias_b.float().view(1, H, N, N)
    cp = cos_p.float().view(1, H, N, N)
    sp = sin_p.float().view(1, H, N, N)
    ar = sr * cp - si * sp

    if attn_mode == "hermitian_ctc":
        assert lam is not None and eta is not None
        ai = sr * sp + si * cp
        a_mag = torch.sqrt(ar * ar + ai * ai + 1e-4)
        env = ar + lam.float().view(1, H, 1, 1) * a_mag + bb
        m = F.softmax(env, dim=-1)
        inv_mag = eta.float().view(1, H, 1, 1) / a_mag
        wr = m * ((1.0 - eta.float().view(1, H, 1, 1)) + ar * inv_mag)
        wi = m * (ai * inv_mag)
    elif attn_mode == "hybrid_phase":
        m = F.softmax(ar + bb, dim=-1)
        wr = m * cp
        wi = m * sp
    else:
        wr = F.softmax(ar + bb, dim=-1)
        wi = None

    v_ri = v_src.index_select(-1, col_phys) * mask_d2
    out_pad = torch.matmul(wr, v_ri)
    if wi is not None:
        v_nivr = v_src.index_select(-1, col_swap) * mask_d2 * sign_v_swap
        out_pad = out_pad + torch.matmul(wi, v_nivr)

    out_re = out_pad[..., :d_h]
    out_im = out_pad[..., half_d : half_d + d_h]
    return torch.cat([out_re, out_im], dim=-1).transpose(1, 2).contiguous().to(qkv_packed.dtype)


def _verify_horner_ray_math(raw: torch.Tensor, c_ray: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU/GPU mirror of `_ray_horner_single_dir` (7-step backward Horner vs 3-step Kogge-Stone)."""
    B = raw.shape[0]
    raw_f = raw.float()
    psi_phi, w_c, t_c, s_c, w_d, t_d, s_d = raw_f.split(c_ray, dim=-1)
    psi_r, psi_i = torch.cos(psi_phi), torch.sin(psi_phi)
    src_c = torch.sigmoid(s_c)
    alp_c = (1.0 - src_c) * torch.sigmoid(t_c) * 0.96
    acr, aci = alp_c * torch.cos(w_c), alp_c * torch.sin(w_c)
    bcr, bci = src_c * psi_r, src_c * psi_i

    src_d = torch.sigmoid(s_d)
    alp_d = (1.0 - src_d) * torch.sigmoid(t_d) * 0.96
    adr, adi = alp_d * torch.cos(w_d), alp_d * torch.sin(w_d)
    bdr, bdi = src_d * psi_r, src_d * psi_i

    sq = torch.arange(64, device=raw.device)
    r, c_col = sq // 8, sq % 8
    hrs, his = [], []
    for d_idx, (dr, dc) in enumerate(_OTHELLO_RAY_DIRS):
        ar_t, ai_t, br_t, bi_t = (acr, aci, bcr, bci) if d_idx < 4 else (adr, adi, bdr, bdi)
        acc_r = torch.zeros((B, 64, c_ray), device=raw.device, dtype=torch.float32)
        acc_i = torch.zeros((B, 64, c_ray), device=raw.device, dtype=torch.float32)
        for k in range(7, 0, -1):
            pr, pc = r - k * dr, c_col - k * dc
            v = (pr >= 0) & (pr < 8) & (pc >= 0) & (pc < 8)
            p_sq = (pr * 8 + pc).clamp(0, 63)
            vm = v.view(1, 64, 1)
            ark = ar_t.index_select(1, p_sq)
            aik = ai_t.index_select(1, p_sq)
            brk = br_t.index_select(1, p_sq)
            bik = bi_t.index_select(1, p_sq)
            nr = brk + (ark * acc_r - aik * acc_i)
            ni = bik + (ark * acc_i + aik * acc_r)
            acc_r = torch.where(vm, nr, acc_r)
            acc_i = torch.where(vm, ni, acc_i)
        hrs.append(psi_r * acc_r + psi_i * acc_i)
        his.append(psi_r * acc_i - psi_i * acc_r)
    return torch.stack(hrs, dim=1), torch.stack(his, dim=1)


def _verify_horner_perim_math(raw: torch.Tensor, c_ring: int) -> torch.Tensor:
    """Exact CPU/GPU mirror of `_perim_ring_horner_fwd_kernel` (16-step backward Horner on ring)."""
    B = raw.shape[0]
    phi, w, t, s = raw.float().split(c_ring, dim=-1)
    pr, pi = torch.cos(phi), torch.sin(phi)
    src = torch.sigmoid(s)
    alpha = (1.0 - src) * torch.sigmoid(t) * 0.92
    ar, ai = alpha * torch.cos(w), alpha * torch.sin(w)
    br, bi = src * pr, src * pi

    p = torch.arange(28, device=raw.device)
    cwr = torch.zeros((B, 28, c_ring), device=raw.device, dtype=torch.float32)
    cwi = torch.zeros((B, 28, c_ring), device=raw.device, dtype=torch.float32)
    ccwr = torch.zeros_like(cwr)
    ccwi = torch.zeros_like(cwi)
    for k in range(16, 0, -1):
        q_cw = (p - k + 28) % 28
        ark, aik = ar.index_select(1, q_cw), ai.index_select(1, q_cw)
        brk, bik = br.index_select(1, q_cw), bi.index_select(1, q_cw)
        cwr, cwi = brk + (ark * cwr - aik * cwi), bik + (ark * cwi + aik * cwr)

        q_ccw = (p + k) % 28
        ark2, aik2 = ar.index_select(1, q_ccw), ai.index_select(1, q_ccw)
        brk2, bik2 = br.index_select(1, q_ccw), bi.index_select(1, q_ccw)
        ccwr, ccwi = brk2 + (ark2 * ccwr - aik2 * ccwi), bik2 + (ark2 * ccwi + aik2 * ccwr)

    hr0, hi0 = pr * cwr + pi * cwi, pr * cwi - pi * cwr
    hr1, hi1 = pr * ccwr + pi * ccwi, pr * ccwi - pi * ccwr
    sym_r = 0.5 * (hr0 + hr1)
    sym_i = 0.5 * (hi0 + hi1)
    chi_r = torch.sqrt((hr0 - hr1).pow(2) + 1e-6)
    chi_i = torch.sqrt((hi0 - hi1).pow(2) + 1e-6)
    return torch.cat([sym_r, sym_i, chi_r, chi_i], dim=-1)


# ---------------------------------------------------------------------------
# 5. Public Inference Optimizer Entry Point (`optimize_hopf_v5_for_inference`)
# ---------------------------------------------------------------------------


def refresh_hopf_v5_inference_caches(model: nn.Module) -> int:
    """Re-build all cached weights & D4 geometry tables after loading new weights.

    Returns the number of optimized sub-modules refreshed.
    """
    n = 0
    for mod in model.modules():
        if hasattr(mod, "refresh_caches") and callable(mod.refresh_caches):
            mod.refresh_caches()
            n += 1
    return n


def optimize_hopf_v5_for_inference(
    model: HopfV5SpinorNet,
    *,
    use_triton: Optional[bool] = None,
    use_cuda_graph: bool = False,
    cuda_graph_buckets: Sequence[int] = (16, 32, 64, 128, 256, 512),
    precapture_cuda_graph: bool = False,
    use_torch_compile: bool = False,
    compile_mode: str = "reduce-overhead",
    amp_dtype: Optional[torch.dtype] = None,
    inplace: bool = False,
) -> Union[HopfV5SpinorNet, CudaGraphEvaluator]:
    """Optimize a `HopfV5SpinorNet` for championship inference throughput.

    Replaces `HermitianCTCAttention`, `ComplexSwiGLU`, `FastRayHolonomyStem`,
    `FastPerimeterStem`, and `RMSNorm` with pre-cached, SRAM-fused equivalents that
    auto-dispatch to Triton on Linux/Colab CUDA and fall back seamlessly to the
    algebraically fused PyTorch path on Windows/CPU.

    Args:
        model: Trained or freshly initialized `HopfV5SpinorNet`.
        use_triton: `None` (default) auto-enables Triton when installed & on CUDA;
            `False` forces the fused algebraic PyTorch path even if Triton is installed.
        use_cuda_graph: If True (and model is on CUDA), wraps the optimized model in a
            `CudaGraphEvaluator` with `cuda_graph_buckets`.
        cuda_graph_buckets: Static batch buckets for `CudaGraphEvaluator`.
        precapture_cuda_graph: If True with `use_cuda_graph=True`, pre-captures all buckets.
        use_torch_compile: If True, applies `torch.compile(opt, mode=compile_mode)` (skipped
            gracefully if compilation is unsupported on the current platform).
        compile_mode: Passed to `torch.compile(..., mode=compile_mode)`.
        amp_dtype: Optional autocast dtype (e.g. `torch.bfloat16`) to pre-populate weight/table
            caches so CUDA Graph capture sees zero lazy dtype allocations.
        inplace: If False (default), deep-copies `model` before replacing sub-modules.

    Returns:
        Optimized `HopfV5SpinorNet` (or `CudaGraphEvaluator` when `use_cuda_graph=True`).
    """
    if not isinstance(model, HopfV5SpinorNet):
        raise TypeError(f"Expected HopfV5SpinorNet, got {type(model).__name__}.")

    opt = model if inplace else copy.deepcopy(model)
    opt.eval()

    try:
        p0 = next(opt.parameters())
        dev = p0.device
        base_dt = p0.dtype
    except StopIteration:
        dev = torch.device("cpu")
        base_dt = torch.float32

    cache_dtypes: list[torch.dtype] = [base_dt]
    if amp_dtype is not None and amp_dtype not in cache_dtypes:
        cache_dtypes.append(amp_dtype)
    elif dev.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        if torch.bfloat16 not in cache_dtypes:
            cache_dtypes.append(torch.bfloat16)

    geom = opt.d4_geom.to(device=dev)

    # 1. Upgrade optional physics stems
    if opt.ray_stem is not None and not isinstance(opt.ray_stem, OptimizedFastRayHolonomyStem):
        opt.ray_stem = OptimizedFastRayHolonomyStem(  # type: ignore[assignment]
            opt.ray_stem, use_triton=use_triton, cache_dtypes=cache_dtypes
        )
    if opt.perim_stem is not None and not isinstance(opt.perim_stem, OptimizedFastPerimeterStem):
        opt.perim_stem = OptimizedFastPerimeterStem(  # type: ignore[assignment]
            opt.perim_stem, use_triton=use_triton, cache_dtypes=cache_dtypes
        )

    # 2. Upgrade every Transformer block (Attention + ComplexSwiGLU + RMSNorm)
    for blk in opt.blocks:
        if isinstance(blk.attn, HermitianCTCAttention):
            blk.attn = OptimizedHermitianCTCAttention(
                blk.attn, geom, use_triton=use_triton, cache_dtypes=cache_dtypes
            )
        if isinstance(blk.ffn, ComplexSwiGLU):
            blk.ffn = OptimizedComplexSwiGLU(
                blk.ffn, use_triton=use_triton, cache_dtypes=cache_dtypes
            )
        if isinstance(blk.norm1, RMSNorm):
            blk.norm1 = OptimizedRMSNorm(blk.norm1, cache_dtypes=cache_dtypes)
        if isinstance(blk.norm2, RMSNorm):
            blk.norm2 = OptimizedRMSNorm(blk.norm2, cache_dtypes=cache_dtypes)

    if isinstance(opt.out_norm, RMSNorm):
        opt.out_norm = OptimizedRMSNorm(opt.out_norm, cache_dtypes=cache_dtypes)

    if opt.z2_soliton is not None and isinstance(opt.z2_soliton.ffn, ComplexSwiGLU):
        opt.z2_soliton.ffn = OptimizedComplexSwiGLU(
            opt.z2_soliton.ffn, use_triton=use_triton, cache_dtypes=cache_dtypes
        )

    # 3. Optional torch.compile
    compiled_ok = False
    if use_torch_compile and hasattr(torch, "compile"):
        try:
            opt = torch.compile(opt, mode=compile_mode)  # type: ignore[assignment]
            compiled_ok = True
        except Exception:
            compiled_ok = False

    # Attach lightweight diagnostic metadata
    triton_active = bool((TRITON_AVAILABLE if use_triton is None else (use_triton and TRITON_AVAILABLE)) and dev.type == "cuda")
    opt._hopf_v5_opt_info = {  # type: ignore[attr-defined]
        "backend": "triton_sram" if triton_active else "pytorch_fused_algebraic",
        "triton_available": TRITON_AVAILABLE,
        "triton_active": triton_active,
        "torch_compile": compiled_ok,
        "cached_dtypes": [str(dt) for dt in cache_dtypes],
    }

    if use_cuda_graph and dev.type == "cuda" and torch.cuda.is_available():
        eval_amp_dt = amp_dtype if amp_dtype is not None else (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        return CudaGraphEvaluator(
            opt,
            buckets=cuda_graph_buckets,
            use_amp=(amp_dtype is not None and amp_dtype != torch.float32),
            amp_dtype=eval_amp_dt,
            precapture=precapture_cuda_graph,
        )

    return opt
