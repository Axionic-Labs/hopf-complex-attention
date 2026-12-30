"""Comprehensive parity, Triton-indexing math, D4 equivariance, and fallback tests for `triton_hopf_v5`."""

from __future__ import annotations

import pytest
import torch

from othello_hopf.game.features import apply_d4_policy, apply_d4_spatial
from othello_hopf.kernels import (
    TRITON_AVAILABLE,
    OptimizedComplexSwiGLU,
    OptimizedFastPerimeterStem,
    OptimizedFastRayHolonomyStem,
    OptimizedHermitianCTCAttention,
    OptimizedRMSNorm,
    optimize_hopf_v5_for_inference,
    refresh_hopf_v5_inference_caches,
)
from othello_hopf.kernels.triton_hopf_v5 import (
    _pack_qkv_and_o_weights,
    _verify_horner_perim_math,
    _verify_horner_ray_math,
    _verify_triton_attn_indexing_math,
)
from othello_hopf.models.hopf_v5 import (
    ComplexSwiGLU,
    FastPerimeterStem,
    FastRayHolonomyStem,
    HermitianCTCAttention,
    HopfV5Config,
    HopfV5SpinorNet,
    _build_ring_norm_vector,
    _fused_complex_ray_scan,
    build_d4_pairwise_geometry,
)


def _make_hopf_v5_heavy_cfg(*, use_meta: bool = False, use_sl: bool = False, use_z2: bool = False) -> HopfV5Config:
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
        use_stuart_landau=use_sl,
        use_meta_plasticity=use_meta,
        use_z2_soliton=use_z2,
        use_keldysh_ladder=use_meta,
        use_stability_bc=True,
        use_betti_parity=True,
        num_phase_leaves=15,
        phase_head_hidden=64,
    )


def _make_d4_valid_inputs(B: int = 4, seed: int = 77) -> tuple[torch.Tensor, torch.Tensor]:
    """Build synthetic spatial+global inputs respecting exact Othello geometric channel symmetries."""
    gen = torch.Generator().manual_seed(seed)
    x_sp = torch.randn((B, 15, 8, 8), generator=gen, dtype=torch.float32) * 0.4
    # Make channels 5 & 6 clean binary-like stability masks in [0, 1]
    x_sp[:, 5:7] = (x_sp[:, 5:7] > 0.5).float()
    x_gl = torch.randn((B, 6), generator=gen, dtype=torch.float32) * 0.3
    x_gl[:, 0] = torch.linspace(0.15, 0.85, B)
    return x_sp, x_gl


# ---------------------------------------------------------------------------
# 1. Exact Triton Kernel Indexing & Backward Horner Math Verification (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("attn_mode", ["hermitian_ctc", "hybrid_phase", "real_softmax"])
@pytest.mark.parametrize("d_h", [4, 8, 12, 16])
def test_triton_attn_packed_column_and_swap_indexing_parity(attn_mode: str, d_h: int) -> None:
    """Verify exact Triton `col_phys / col_swap / sign_k_swap / sign_v_swap` algebra vs eager."""
    torch.manual_seed(100 + d_h)
    H = 4
    D_c = H * d_h
    B, N = 3, 64

    attn = HermitianCTCAttention(complex_dim=D_c, num_heads=H, attn_mode=attn_mode).eval()
    geom = build_d4_pairwise_geometry(8)
    rn = _build_ring_norm_vector()
    z = torch.randn(B, N, 2 * D_c)

    with torch.no_grad():
        ref = attn(z, geom, rn)
        opt = OptimizedHermitianCTCAttention(attn, geom, use_triton=False).eval()
        out_opt = opt(z, geom, rn)

        # Also directly test Triton's packed-column + sign-mask kernel math mirror
        w_qkv, w_o = _pack_qkv_and_o_weights(attn)
        qkv = torch.nn.functional.linear(z, w_qkv).view(B, N, 3, H, 2 * d_h)
        out_heads_triton_math = _verify_triton_attn_indexing_math(
            qkv,
            opt._bias_f32,
            opt._cos_f32,
            opt._sin_f32,
            lam=opt._lam_f32 if attn_mode == "hermitian_ctc" else None,
            eta=opt._eta_f32 if attn_mode == "hermitian_ctc" else None,
            attn_mode=attn_mode,
        )
        out_triton_math = torch.nn.functional.linear(out_heads_triton_math.view(B, N, 2 * D_c), w_o)

    err_opt = (ref - out_opt).abs().max().item()
    err_triton_math = (ref - out_triton_math).abs().max().item()
    assert err_opt < 1e-5, f"Optimized attn parity failed ({attn_mode}, d_h={d_h}): {err_opt:.2e}"
    assert err_triton_math < 1e-5, f"Triton indexing math failed ({attn_mode}, d_h={d_h}): {err_triton_math:.2e}"


def test_triton_attn_with_meta_plastic_delta_omega_and_delta_gamma() -> None:
    """Verify exact parity when board-adaptive `delta_omega` and `delta_gamma` are active."""
    torch.manual_seed(2026)
    B, N, D_c, H = 4, 64, 32, 4
    geom = build_d4_pairwise_geometry(8)
    rn = _build_ring_norm_vector()
    z = torch.randn(B, N, 2 * D_c)
    d_omega = torch.randn(B, H) * 0.7
    d_gamma = torch.randn(B, H) * 0.7

    for mode in ("hermitian_ctc", "hybrid_phase", "real_softmax"):
        attn = HermitianCTCAttention(complex_dim=D_c, num_heads=H, attn_mode=mode).eval()
        opt = OptimizedHermitianCTCAttention(attn, geom, use_triton=False).eval()
        with torch.no_grad():
            ref = attn(z, geom, rn, delta_omega=d_omega, delta_gamma=d_gamma)
            got = opt(z, geom, rn, delta_omega=d_omega, delta_gamma=d_gamma)
        assert (ref - got).abs().max().item() < 1e-5


def test_horner_ray_and_perimeter_math_exact_vs_kogge_stone() -> None:
    """Verify 7-step backward Horner (8 rays) & 16-step ring Horner (28 perim) match Kogge-Stone `< 1e-5`."""
    torch.manual_seed(303)
    B, C = 4, 8
    tokens = torch.randn(B, 64, 21)

    # 1. FastRayHolonomyStem: 7-step Horner vs 3-step Kogge-Stone + 4x-fewer-FLOP factored gate
    ray = FastRayHolonomyStem(in_channels=21, ray_channels=C).eval()
    opt_ray = OptimizedFastRayHolonomyStem(ray, use_triton=False).eval()
    with torch.no_grad():
        raw = ray.ray_proj(tokens)
        hr_ks, hi_ks = _fused_complex_ray_scan(raw, ray.flat_idx, ray.flat_valid, C)
        hr_hn, hi_hn = _verify_horner_ray_math(raw, C)
        assert (hr_ks - hr_hn).abs().max().item() < 1e-5
        assert (hi_ks - hi_hn).abs().max().item() < 1e-5

        ref_ray = ray(tokens)
        got_ray = opt_ray(tokens)
        assert (ref_ray - got_ray).abs().max().item() < 1e-5

    # 2. FastPerimeterStem: 16-step cyclic Horner vs 4-step Kogge-Stone + pre-baked IsotropicConv3x3
    perim = FastPerimeterStem(in_channels=21, ring_channels=C).eval()
    opt_perim = OptimizedFastPerimeterStem(perim, use_triton=False).eval()
    with torch.no_grad():
        p_in = tokens.index_select(1, perim.perim_idx)
        raw_p = perim.ring_proj(p_in)
        j_hn = _verify_horner_perim_math(raw_p, C)
        # Compare against eager FastPerimeterStem output
        grid = torch.zeros((B, 64, perim.out_channels))
        grid.index_copy_(1, perim.perim_idx, j_hn)
        out_hn = perim.inflow(grid.transpose(1, 2).contiguous().view(B, perim.out_channels, 8, 8))
        out_hn = out_hn.view(B, perim.out_channels, 64).transpose(1, 2).contiguous()

        ref_perim = perim(tokens)
        got_perim = opt_perim(tokens)
        assert (ref_perim - out_hn).abs().max().item() < 1e-5
        assert (ref_perim - got_perim).abs().max().item() < 1e-5


def test_optimized_complex_swiglu_parity() -> None:
    torch.manual_seed(404)
    ffn = ComplexSwiGLU(complex_dim=64, hidden_complex=64).eval()
    opt = OptimizedComplexSwiGLU(ffn, use_triton=False).eval()
    z = torch.randn(4, 64, 128)
    with torch.no_grad():
        err = (ffn(z) - opt(z)).abs().max().item()
    assert err < 1e-5, f"ComplexSwiGLU parity error too high: {err:.2e}"


# ---------------------------------------------------------------------------
# 2. Full End-to-End HopfV5-Heavy Parity, Cache Refresh, & Non-Mutation
# ---------------------------------------------------------------------------


def test_hopf_v5_heavy_full_end_to_end_fp32_parity_and_refresh() -> None:
    torch.manual_seed(505)
    cfg = _make_hopf_v5_heavy_cfg()
    model = HopfV5SpinorNet(cfg).eval()
    opt = optimize_hopf_v5_for_inference(model, use_triton=False, use_cuda_graph=False, inplace=False)

    # Confirm original model was NOT mutated when inplace=False
    assert isinstance(model.blocks[0].attn, HermitianCTCAttention)
    assert isinstance(opt.blocks[0].attn, OptimizedHermitianCTCAttention)
    assert isinstance(opt.blocks[0].ffn, OptimizedComplexSwiGLU)
    assert isinstance(opt.ray_stem, OptimizedFastRayHolonomyStem)
    assert isinstance(opt.perim_stem, OptimizedFastPerimeterStem)
    assert isinstance(opt.blocks[0].norm1, OptimizedRMSNorm)

    x_sp, x_gl = _make_d4_valid_inputs(B=6, seed=505)
    with torch.inference_mode():
        o_ref = model(x_sp, x_gl)
        o_opt = opt(x_sp, x_gl)

    disc_err = (o_ref.disc_diff - o_opt.disc_diff).abs().max().item()
    wdl_err = (o_ref.wdl_logits - o_opt.wdl_logits).abs().max().item()
    pol_err = (o_ref.policy_logits - o_opt.policy_logits).abs().max().item()
    assert disc_err < 1e-4, f"disc_diff err={disc_err:.2e}"
    assert wdl_err < 1e-4, f"wdl_logits err={wdl_err:.2e}"
    assert pol_err < 1e-4, f"policy_logits err={pol_err:.2e}"

    # Mutate weights in-place and confirm refresh_hopf_v5_inference_caches restores exact parity
    with torch.no_grad():
        opt.blocks[0].attn.src.geo_bias_w.add_(0.2)
        opt.blocks[0].ffn.src.gate_bias.add_(0.15)
        model.blocks[0].attn.geo_bias_w.add_(0.2)
        model.blocks[0].ffn.gate_bias.add_(0.15)
    n_refreshed = refresh_hopf_v5_inference_caches(opt)
    assert n_refreshed >= 15

    with torch.inference_mode():
        o_ref2 = model(x_sp, x_gl)
        o_opt2 = opt(x_sp, x_gl)
    assert (o_ref2.disc_diff - o_opt2.disc_diff).abs().max().item() < 1e-4
    assert (o_ref2.policy_logits - o_opt2.policy_logits).abs().max().item() < 1e-4


def test_hopf_v5_with_meta_plastic_stuart_landau_keldysh_and_z2_parity() -> None:
    """Verify full feature-rich HopfV5 (MetaPlastic + StuartLandau + Keldysh max_stage + Z2) parity."""
    torch.manual_seed(606)
    cfg = HopfV5Config(
        complex_dim=32,
        num_blocks=3,
        num_heads=4,
        stem_ray_channels=4,
        use_perimeter_stem=True,
        attn_mode="hermitian_ctc",
        use_stuart_landau=True,
        use_meta_plasticity=True,
        use_z2_soliton=True,
        use_keldysh_ladder=True,
    )
    model = HopfV5SpinorNet(cfg).eval()
    # Perturb zero-init meta_adapter & stage_heads so all branches are genuinely active!
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.abs().max().item() == 0.0:
                p.copy_(torch.randn_like(p) * 0.1)

    opt = optimize_hopf_v5_for_inference(model, use_triton=False, inplace=False)
    x_sp, x_gl = _make_d4_valid_inputs(B=4, seed=606)

    for max_stage in (None, 1, 2):
        with torch.inference_mode():
            o_ref = model(x_sp, x_gl, max_stage=max_stage)
            o_opt = opt(x_sp, x_gl, max_stage=max_stage)
        assert (o_ref.disc_diff - o_opt.disc_diff).abs().max().item() < 1e-4
        assert (o_ref.wdl_logits - o_opt.wdl_logits).abs().max().item() < 1e-4
        assert (o_ref.policy_logits - o_opt.policy_logits).abs().max().item() < 1e-4
        assert (o_ref.gate_z2 - o_opt.gate_z2).abs().max().item() < 1e-4


# ---------------------------------------------------------------------------
# 3. Exact D4 Equivariance Across ALL 8 Symmetries (< 1e-4)
# ---------------------------------------------------------------------------


def test_optimized_hopf_v5_heavy_exact_d4_equivariance_all_8_symmetries() -> None:
    """Verify optimized HopfV5-Heavy preserves exact D4 invariance (value) & equivariance (policy) < 1e-4."""
    torch.manual_seed(707)
    cfg = _make_hopf_v5_heavy_cfg()
    model = HopfV5SpinorNet(cfg).eval()
    opt = optimize_hopf_v5_for_inference(model, use_triton=None, inplace=False)

    x_sp, x_gl = _make_d4_valid_inputs(B=3, seed=707)
    with torch.inference_mode():
        base = opt(x_sp, x_gl)
        for sym in range(1, 8):
            x_sp_t = apply_d4_spatial(x_sp, sym)
            out_t = opt(x_sp_t, x_gl)

            val_err = (out_t.disc_diff - base.disc_diff).abs().max().item()
            wdl_err = (out_t.wdl_logits - base.wdl_logits).abs().max().item()
            pol_expected = apply_d4_policy(base.policy_logits, sym)
            pol_err = (out_t.policy_logits - pol_expected).abs().max().item()

            assert val_err < 1e-4, f"D4 sym={sym} disc_diff error {val_err:.2e} >= 1e-4"
            assert wdl_err < 1e-4, f"D4 sym={sym} wdl error {wdl_err:.2e} >= 1e-4"
            assert pol_err < 1e-4, f"D4 sym={sym} policy error {pol_err:.2e} >= 1e-4"


# ---------------------------------------------------------------------------
# 4. Graceful Triton Fallback, CPU Speedup Sanity, & Lightweight CUDA Parity
# ---------------------------------------------------------------------------


def test_triton_fallback_flag_and_structural_optimization() -> None:
    """Confirm `use_triton=True` falls back cleanly on CPU and verifies algebraic reductions."""
    torch.manual_seed(808)
    cfg = _make_hopf_v5_heavy_cfg()
    eager = HopfV5SpinorNet(cfg).eval()
    opt = optimize_hopf_v5_for_inference(eager, use_triton=True, use_cuda_graph=False, inplace=False)
    info = getattr(opt, "_hopf_v5_opt_info", {})
    assert info["backend"] == "pytorch_fused_algebraic"  # CPU never uses Triton

    # Verify structural algebraic optimizations are active:
    # 1. Factored ray gate weight is [10*C, E] applied once per square (4x fewer MACs vs 8-dir [C, 5E])
    assert opt.ray_stem._w_dir_f32.shape == (10 * cfg.stem_ray_channels, opt.ray_stem.dir_dim)
    # 2. Pre-cached D4 geometry tables & pre-packed QKV/O weights on every block
    for blk in opt.blocks:
        assert isinstance(blk.attn, OptimizedHermitianCTCAttention)
        assert blk.attn._bias_f32.shape == (cfg.num_heads, 64, 64)
        assert blk.attn._cos_f32.shape == (cfg.num_heads, 64, 64)
        assert blk.attn._w_qkv_f32.shape == (6 * cfg.complex_dim, 2 * cfg.complex_dim)
        assert isinstance(blk.ffn, OptimizedComplexSwiGLU)
        assert blk.ffn._w_gu_f32.shape == (4 * blk.ffn.M_c, 2 * cfg.complex_dim)

    x_sp, x_gl = _make_d4_valid_inputs(B=8, seed=808)
    with torch.inference_mode():
        # Warmup 3x so TorchScript profiling finishes cleanly
        for _ in range(3):
            o_e = eager(x_sp, x_gl)
            o_o = opt(x_sp, x_gl)

    assert (o_e.disc_diff - o_o.disc_diff).abs().max().item() < 1e-4
    assert (o_e.wdl_logits - o_o.wdl_logits).abs().max().item() < 1e-4
    assert (o_e.policy_logits - o_o.policy_logits).abs().max().item() < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_lightweight_cuda_fp32_and_bf16_parity() -> None:
    """Ultra-light (<0.5s, bs=2, <15 MB VRAM) CUDA parity check for FP32 (<1e-3) & BF16 (<2e-2)."""
    torch.manual_seed(909)
    device = torch.device("cuda")
    cfg = HopfV5Config(
        complex_dim=32,
        num_blocks=2,
        num_heads=4,
        stem_ray_channels=4,
        use_perimeter_stem=True,
        attn_mode="hermitian_ctc",
        use_stuart_landau=False,
        use_meta_plasticity=False,
        use_keldysh_ladder=False,
    )
    eager = HopfV5SpinorNet(cfg).to(device).eval()
    opt = optimize_hopf_v5_for_inference(
        eager,
        use_triton=None,  # auto: Triton if available, else algebraic PyTorch
        use_cuda_graph=False,
        amp_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else None,
        inplace=False,
    )
    x_sp, x_gl = _make_d4_valid_inputs(B=2, seed=909)
    x_sp = x_sp.to(device)
    x_gl = x_gl.to(device)

    with torch.inference_mode():
        o_ref = eager(x_sp, x_gl)
        o_opt = opt(x_sp, x_gl)
    assert (o_ref.disc_diff - o_opt.disc_diff).abs().max().item() < 1e-3
    assert (o_ref.wdl_logits - o_opt.wdl_logits).abs().max().item() < 1e-3
    assert (o_ref.policy_logits - o_opt.policy_logits).abs().max().item() < 1e-3

    if torch.cuda.is_bf16_supported():
        with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            o_ref_bf = eager(x_sp, x_gl)
            o_opt_bf = opt(x_sp, x_gl)
        assert (o_ref_bf.disc_diff.float() - o_opt_bf.disc_diff.float()).abs().max().item() < 2e-2
        assert (o_ref_bf.wdl_logits.float() - o_opt_bf.wdl_logits.float()).abs().max().item() < 2e-2
        # Native BF16 F.rms_norm avoids eager's silent FP32 upcast (~3 BF16 ULPs max diff on policy logits)
        assert (o_ref_bf.policy_logits.float() - o_opt_bf.policy_logits.float()).abs().max().item() < 4e-2

    if TRITON_AVAILABLE:
        assert opt._hopf_v5_opt_info["triton_active"] is True
