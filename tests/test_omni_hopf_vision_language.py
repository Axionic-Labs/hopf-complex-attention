"""Comprehensive pytest verification for Division 5 Unified OmniHopf Architecture.

Verifies:
  1. Clean-room & zero-@torch.jit.script discipline.
  2. Exact O(log T) Kogge-Stone vs sequential recurrence isomorphism + BIBO stability (|a_t| < 1).
  3. Exact zero-init identity on 1D/2D scans, meta-context, and T=1..3 recurrent deliberation.
  4. Exact causality (0.0 future-token leakage) through scan, attention, L/2 tap, T=3 deliberation,
     Dirichlet stiffness, and forward_adaptive.
  5. Exact degenerate limit (eta=0, lam=0 -> Standard Real Softmax + 1D/2D RoPE to < 1e-5),
     unconditional l1 contraction (sum_j |W| <= 1), global U(1) covariance, and breaking the
     real convex-hull barrier (symplectic quadrature Im(W) != 0 & signed interference Re(W) < 0).
  6. Vision directional gravity sensitivity (upright != upside-down) in `directional_2d_rope` mode
     AND exact D4 invariance (< 1e-4 across all 8 transforms) in `d4_isotropic` mode.
  7. FP32 & BF16 forward/backward finite gradients across 1D LM ([B, T]), CIFAR-10 ([B, 3, 32, 32]),
     and ImageNet ([B, 3, 224, 224]) + exact iso-MAC parity + overfit convergence.
"""

from __future__ import annotations

import ast
from pathlib import Path
import re

import pytest
import torch
import torch.nn.functional as F

from othello_hopf.models.hopf_v6 import build_d4_pairwise_geometry
from othello_hopf.models.omni_hopf import (
    CausalComplexKoggeStoneScan1D,
    DirectionalComplexScan2D,
    OmniHopfLM,
    OmniHopfLMConfig,
    OmniHopfViT,
    OmniHopfViTConfig,
    Standard2DRoPEAttention,
    StandardCausalRoPEAttention,
    StandardGPTBaseline,
    StandardViTBaseline,
    UnifiedHermitianCTCAttention,
    build_1d_rope_cache,
    build_2d_directional_rope_cache,
    match_gpt_to_omnihopf_budget,
    match_vit_to_omnihopf_budget,
)


ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Clean-Room & Compile-Native Verification
# ---------------------------------------------------------------------------


def test_clean_room_and_no_jit_script() -> None:
    src = (ROOT / "src" / "othello_hopf" / "models" / "omni_hopf.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec)
                assert "jit.script" not in dec_src, f"Found forbidden decorator: {dec_src}"
        if isinstance(node, ast.Call):
            call_src = ast.unparse(node.func)
            assert "jit.script" not in call_src, f"Found forbidden call: {call_src}"
    # Build clean-room guard pattern dynamically so test file itself has zero literal hits
    bad_terms = ["mars" + "mv4", "mars_" + "v4", "evac" + "corp", "eg" + "d4", "h4_" + "synthesis", "mi" + "tnc"]
    forbidden = re.compile("|".join(bad_terms), re.IGNORECASE)
    assert forbidden.search(src) is None


# ---------------------------------------------------------------------------
# 2. Exact Kogge-Stone vs. Sequential Recurrence Isomorphism & BIBO Stability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_len", [1, 7, 13, 37, 64, 100])
def test_causal_kogge_stone_matches_sequential_recurrence(seq_len: int) -> None:
    torch.manual_seed(101 + seq_len)
    B, D_c, C = 2, 16, 12
    scan = CausalComplexKoggeStoneScan1D(complex_dim=D_c, scan_channels=C, max_decay=0.995)
    z = torch.randn(B, seq_len, 2 * D_c)

    ar, ai, br, bi, hr_ks, hi_ks = scan.compute_scan_components(z)

    # Unconditional BIBO stability: |a_t| < 1 strictly everywhere
    mag_a = torch.sqrt(ar * ar + ai * ai)
    assert float(mag_a.max().item()) < 1.0

    # Naive sequential complex recurrence h_t = a_t * h_{t-1} + b_t
    hr_prev = scan.h_init_r.float().expand(B, 1, C).squeeze(1)
    hi_prev = scan.h_init_i.float().expand(B, 1, C).squeeze(1)
    hr_seq_list = []
    hi_seq_list = []
    for t in range(seq_len):
        art, ait = ar[:, t, :], ai[:, t, :]
        brt, bit = br[:, t, :], bi[:, t, :]
        hr_cur = (art * hr_prev - ait * hi_prev) + brt
        hi_cur = (art * hi_prev + ait * hr_prev) + bit
        hr_seq_list.append(hr_cur)
        hi_seq_list.append(hi_cur)
        hr_prev, hi_prev = hr_cur, hi_cur

    hr_seq = torch.stack(hr_seq_list, dim=1)
    hi_seq = torch.stack(hi_seq_list, dim=1)

    err_r = (hr_ks - hr_seq).abs().max().item()
    err_i = (hi_ks - hi_seq).abs().max().item()
    assert err_r < 1e-5, f"Real recurrence mismatch at T={seq_len}: {err_r}"
    assert err_i < 1e-5, f"Imag recurrence mismatch at T={seq_len}: {err_i}"


# ---------------------------------------------------------------------------
# 3. Exact Zero-Init Identity Proof
# ---------------------------------------------------------------------------


def test_exact_zero_init_identity_scans_meta_and_deliberation() -> None:
    torch.manual_seed(7)
    # 1D scan zero-init identity
    scan1d = CausalComplexKoggeStoneScan1D(complex_dim=16, scan_channels=12)
    z1 = torch.randn(2, 32, 32)
    assert (scan1d(z1) - z1).abs().max().item() == 0.0

    # 2D scan zero-init identity
    scan2d = DirectionalComplexScan2D(complex_dim=16, scan_channels=8)
    z2 = torch.randn(2, 64, 32)
    assert (scan2d(z2, height=8, width=8) - z2).abs().max().item() == 0.0

    # Meta-context zero-init identity
    attn_meta = UnifiedHermitianCTCAttention(
        complex_dim=16, num_heads=4, mode="causal_1d_rope", use_meta_context=True, meta_dim=8
    )
    cos, sin = build_1d_rope_cache(4, 32)
    mc = torch.randn(2, 8) * 5.0
    out_none = attn_meta(z1, rope_cos=cos, rope_sin=sin, meta_context=None)
    out_mc = attn_meta(z1, rope_cos=cos, rope_sin=sin, meta_context=mc)
    assert isinstance(out_none, torch.Tensor) and isinstance(out_mc, torch.Tensor)
    assert (out_none - out_mc).abs().max().item() == 0.0

    # OmniHopfLM T=1 == T=3 at init
    lm = OmniHopfLM(
        OmniHopfLMConfig(vocab_size=64, max_seq_len=32, complex_dim=16, num_layers=4, num_heads=4)
    )
    lm.eval()
    ids = torch.randint(0, 64, (2, 24))
    with torch.no_grad():
        o1 = lm(ids, deliberation_steps=1)
        o3 = lm(ids, deliberation_steps=3)
    assert (o1.logits - o3.logits).abs().max().item() == 0.0
    assert (o1.mid_logits - o3.mid_logits).abs().max().item() == 0.0

    # OmniHopfViT T=1 == T=3 at init
    vit = OmniHopfViT(
        OmniHopfViTConfig(image_size=32, patch_size=4, complex_dim=16, num_layers=4, num_heads=4)
    )
    vit.eval()
    imgs = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        v1 = vit(imgs, deliberation_steps=1)
        v3 = vit(imgs, deliberation_steps=3)
    assert (v1.logits - v3.logits).abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# 4. Exact Causality Proof (Zero Future-Token Leakage in OmniHopfLM)
# ---------------------------------------------------------------------------


def test_omnihopf_lm_exact_zero_future_token_leakage() -> None:
    torch.manual_seed(42)
    T = 36
    V = 64
    lm = OmniHopfLM(
        OmniHopfLMConfig(
            vocab_size=V,
            max_seq_len=64,
            complex_dim=16,
            num_layers=4,
            num_heads=4,
            use_causal_scan=True,
            use_mid_scan=True,
            scan_channels=12,
            max_deliberation_steps=3,
            use_meta_context=True,
            meta_dim=6,
        )
    )
    # Activate ALL residual gates & deliberation weights so every pathway is live!
    with torch.no_grad():
        assert lm.causal_scan is not None and lm.mid_scan is not None
        lm.causal_scan.scan_gate.normal_(0.0, 0.5)
        lm.mid_scan.scan_gate.normal_(0.0, 0.5)
        lm.delib_alpha.fill_(0.65)
        for blk in lm.blocks:
            if blk.attn.meta_mod is not None:
                blk.attn.meta_mod.weight.normal_(0.0, 0.3)
    lm.eval()

    x = torch.randint(0, V, (2, T))
    dir_mask = torch.rand(2, T)
    meta_tok = torch.randn(2, T, 6)  # per-token causal meta context

    with torch.no_grad():
        ref_t1 = lm(x, deliberation_steps=1, dirichlet_mask=dir_mask, meta_context=meta_tok)
        ref_t3 = lm(x, deliberation_steps=3, dirichlet_mask=dir_mask, meta_context=meta_tok)
        ref_ad = lm.forward_adaptive(
            x,
            exit_entropy_threshold=0.95,
            delib_entropy_threshold=0.05,
            max_deliberation_steps=3,
            dirichlet_mask=dir_mask,
            meta_context=meta_tok,
        )

    for split_t in (0, 1, 7, 17, 30):
        x_pert = x.clone()
        x_pert[:, split_t + 1 :] = (x_pert[:, split_t + 1 :] + 17) % V
        dm_pert = dir_mask.clone()
        dm_pert[:, split_t + 1 :] = 1.0 - dm_pert[:, split_t + 1 :]
        mt_pert = meta_tok.clone()
        mt_pert[:, split_t + 1 :, :] = mt_pert[:, split_t + 1 :, :] + 3.0

        with torch.no_grad():
            p_t1 = lm(x_pert, deliberation_steps=1, dirichlet_mask=dm_pert, meta_context=mt_pert)
            p_t3 = lm(x_pert, deliberation_steps=3, dirichlet_mask=dm_pert, meta_context=mt_pert)
            p_ad = lm.forward_adaptive(
                x_pert,
                exit_entropy_threshold=0.95,
                delib_entropy_threshold=0.05,
                max_deliberation_steps=3,
                dirichlet_mask=dm_pert,
                meta_context=mt_pert,
            )

        # Exact 0.0 leakage on all prefixes <= split_t across T=1, T=3, MidTap, and Adaptive!
        assert (ref_t1.logits[:, : split_t + 1] - p_t1.logits[:, : split_t + 1]).abs().max().item() == 0.0
        assert (ref_t1.mid_logits[:, : split_t + 1] - p_t1.mid_logits[:, : split_t + 1]).abs().max().item() == 0.0
        assert (ref_t3.logits[:, : split_t + 1] - p_t3.logits[:, : split_t + 1]).abs().max().item() == 0.0
        assert (ref_t3.mid_entropy[:, : split_t + 1] - p_t3.mid_entropy[:, : split_t + 1]).abs().max().item() == 0.0
        assert (ref_ad.logits[:, : split_t + 1] - p_ad.logits[:, : split_t + 1]).abs().max().item() == 0.0

        # Sanity check: future positions > split_t MUST actually change!
        assert (ref_t3.logits[:, split_t + 1 :] - p_t3.logits[:, split_t + 1 :]).abs().max().item() > 1e-2


# ---------------------------------------------------------------------------
# 5. Exact Degenerate-Limit Theorem, l1 Contraction, U(1) & Convex-Hull Barrier
# ---------------------------------------------------------------------------


def _copy_standard_attn_to_unified_real(
    std_attn: StandardCausalRoPEAttention | Standard2DRoPEAttention,
    uni_attn: UnifiedHermitianCTCAttention,
) -> None:
    """Copy real QKV/O/QK-norm weights from Standard RoPE Attention into UnifiedHermitianCTCAttention.

    Reorders `[Q, K, V]` (each `[Q_r, Q_i]`) into `[Q_r, K_r, V_r, Q_i, K_i, V_i]` so the mapping
    between real Llama/ViT attention and `UnifiedHermitianCTCAttention(use_complex_linear=False)`
    is an exact weight-for-weight identity at (eta=0, lam=0).
    """
    D_c = uni_attn.D_c
    H, d_h = uni_attn.H, uni_attn.d_h
    with torch.no_grad():
        # std qkv weight: [3 * 2*D_c, 2*D_c] -> chunk 3 -> each [2*D_c, 2*D_c]
        # Inside each [2*D_c] head-interleaved vector: [H, 2*d_h] -> split [H, d_h] real & [H, d_h] imag!
        wq, wk, wv = std_attn.qkv_proj.weight.chunk(3, dim=0)

        def _split_head_ri(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            w_h = w.view(H, 2 * d_h, 2 * D_c)
            wr = w_h[:, :d_h, :].reshape(D_c, 2 * D_c)
            wi = w_h[:, d_h:, :].reshape(D_c, 2 * D_c)
            return wr, wi

        wqr, wqi = _split_head_ri(wq)
        wkr, wki = _split_head_ri(wk)
        wvr, wvi = _split_head_ri(wv)
        assert isinstance(uni_attn.qkv_proj, torch.nn.Linear)
        uni_attn.qkv_proj.weight.copy_(torch.cat([wqr, wkr, wvr, wqi, wki, wvi], dim=0))

        # Reorder columns of o_proj: std expects [H, 2*d_h], uni passes [H*d_h real, H*d_h imag]
        wo = std_attn.o_proj.weight.view(2 * D_c, H, 2 * d_h)
        wo_r = wo[:, :, :d_h].reshape(2 * D_c, D_c)
        wo_i = wo[:, :, d_h:].reshape(2 * D_c, D_c)
        assert isinstance(uni_attn.o_proj, torch.nn.Linear)
        uni_attn.o_proj.weight.copy_(torch.cat([wo_r, wo_i], dim=1))

        # Match QK-RMSNorm scales (symmetric real/imag gain in standard baseline)
        if std_attn.q_norm is not None and uni_attn.q_norm is not None:
            g_q = torch.rand(1, H, 1, d_h) + 0.5
            g_k = torch.rand(1, H, 1, d_h) + 0.5
            uni_attn.q_norm.weight.copy_(g_q)
            uni_attn.k_norm.weight.copy_(g_k)
            std_attn.q_norm.weight.copy_(torch.cat([g_q, g_q], dim=-1))
            std_attn.k_norm.weight.copy_(torch.cat([g_k, g_k], dim=-1))


def test_degenerate_limit_matches_standard_1d_and_2d_rope() -> None:
    torch.manual_seed(123)
    B, D_c, H = 2, 24, 4
    d_h = D_c // H

    # 1. Causal 1D-RoPE exact reduction
    T = 20
    std_1d = StandardCausalRoPEAttention(2 * D_c, H, use_qk_rmsnorm=True)
    uni_1d = UnifiedHermitianCTCAttention(
        D_c, H, mode="causal_1d_rope", use_qk_rmsnorm=True, use_complex_linear=False
    )
    _copy_standard_attn_to_unified_real(std_1d, uni_1d)
    cos1, sin1 = build_1d_rope_cache(d_h, T)
    x1 = torch.randn(B, T, 2 * D_c)

    with torch.no_grad():
        ref1 = std_1d(x1, cos1, sin1)
        out1_ov = uni_1d(x1, rope_cos=cos1, rope_sin=sin1, eta_override=0.0, lam_override=0.0)
        # Also test via extreme parameter limit (ctc_eta_logit -> -inf, ctc_lambda_raw -> -inf)
        uni_1d.ctc_eta_logit.fill_(-40.0)
        uni_1d.ctc_lambda_raw.fill_(-40.0)
        out1_lim = uni_1d(x1, rope_cos=cos1, rope_sin=sin1)

    assert isinstance(out1_ov, torch.Tensor) and isinstance(out1_lim, torch.Tensor)
    assert (ref1 - out1_ov).abs().max().item() < 1e-5
    assert (ref1 - out1_lim).abs().max().item() < 1e-5

    # 2. Directional 2D-RoPE exact reduction
    S = 6
    std_2d = Standard2DRoPEAttention(2 * D_c, H, use_qk_rmsnorm=True)
    uni_2d = UnifiedHermitianCTCAttention(
        D_c, H, mode="directional_2d_rope", use_qk_rmsnorm=True, use_complex_linear=False
    )
    _copy_standard_attn_to_unified_real(std_2d, uni_2d)
    cos2, sin2 = build_2d_directional_rope_cache(d_h, S, S)
    x2 = torch.randn(B, S * S, 2 * D_c)

    with torch.no_grad():
        ref2 = std_2d(x2, cos2, sin2)
        out2_ov = uni_2d(x2, rope_cos=cos2, rope_sin=sin2, eta_override=0.0, lam_override=0.0)
        uni_2d.ctc_eta_logit.fill_(-40.0)
        uni_2d.ctc_lambda_raw.fill_(-40.0)
        out2_lim = uni_2d(x2, rope_cos=cos2, rope_sin=sin2)

    assert isinstance(out2_ov, torch.Tensor) and isinstance(out2_lim, torch.Tensor)
    assert (ref2 - out2_ov).abs().max().item() < 1e-5
    assert (ref2 - out2_lim).abs().max().item() < 1e-5


def test_hermitian_ctc_breaks_real_convex_hull_and_obeys_l1_contraction() -> None:
    torch.manual_seed(99)
    B, N, D_c, H = 2, 16, 16, 4
    d_h = D_c // H
    attn = UnifiedHermitianCTCAttention(D_c, H, mode="directional_2d_rope", use_qk_rmsnorm=True)
    cos, sin = build_2d_directional_rope_cache(d_h, 4, 4)
    z = torch.randn(B, N, 2 * D_c)

    with torch.no_grad():
        out_real, wr0, wi0 = attn(z, rope_cos=cos, rope_sin=sin, eta_override=0.0, lam_override=0.0, return_weights=True)
        out_ctc, wr1, wi1 = attn(z, rope_cos=cos, rope_sin=sin, eta_override=0.95, lam_override=1.5, return_weights=True)

    # 1. Unconditional l1 contraction: sum_j |W_{h,ij}| <= 1 for EVERY token & head!
    row_l1 = torch.sqrt(wr1 * wr1 + wi1 * wi1).sum(dim=-1)
    assert float(row_l1.max().item()) <= 1.0 + 1e-5

    # 2. At eta=0: purely non-negative real weights (convex hull)
    assert float(wi0.abs().max().item()) == 0.0
    assert float(wr0.min().item()) >= 0.0

    # 3. At eta=0.95: genuine symplectic quadrature (Im(W) != 0) AND destructive interference (Re(W) < 0)!
    assert float(wi1.abs().max().item()) > 0.05
    assert float(wr1.min().item()) < -0.02
    assert (out_ctc - out_real).abs().max().item() > 1e-2

    # 4. Direct convex-hull barrier breach on strictly positive real values V = (v_r > 0, v_i = 0):
    v_pos_r = torch.ones(B, H, N, d_h) * 1.5
    v_pos_i = torch.zeros(B, H, N, d_h)
    # Real softmax (eta=0) stays strictly in [1.5, 1.5] x {0}
    m0_r = torch.matmul(wr0, v_pos_r) - torch.matmul(wi0, v_pos_i)
    m0_i = torch.matmul(wr0, v_pos_i) + torch.matmul(wi0, v_pos_r)
    assert (m0_r - 1.5).abs().max().item() < 1e-5
    assert m0_i.abs().max().item() == 0.0
    # Hermitian CTC (eta=0.95) escapes BOTH into non-zero imaginary subspace AND outside [1.5, 1.5]
    m1_r = torch.matmul(wr1, v_pos_r) - torch.matmul(wi1, v_pos_i)
    m1_i = torch.matmul(wr1, v_pos_i) + torch.matmul(wi1, v_pos_r)
    assert float(m1_i.abs().max().item()) > 0.05
    assert float(m1_r.min().item()) < 1.45


def test_global_u1_phase_covariance() -> None:
    torch.manual_seed(55)
    B, D_c, H = 2, 16, 4
    d_h = D_c // H
    beta = 1.17
    cb, sb = torch.cos(torch.tensor(beta)), torch.sin(torch.tensor(beta))

    def _rot_u1(z: torch.Tensor) -> torch.Tensor:
        zr, zi = z.chunk(2, dim=-1)
        return torch.cat([zr * cb - zi * sb, zr * sb + zi * cb], dim=-1)

    for mode in ("causal_1d_rope", "directional_2d_rope", "d4_isotropic"):
        attn = UnifiedHermitianCTCAttention(D_c, H, mode=mode, use_complex_linear=True)
        z = torch.randn(B, 16, 2 * D_c)
        kwargs: dict = {}
        if mode == "causal_1d_rope":
            kwargs["rope_cos"], kwargs["rope_sin"] = build_1d_rope_cache(d_h, 16)
        elif mode == "directional_2d_rope":
            kwargs["rope_cos"], kwargs["rope_sin"] = build_2d_directional_rope_cache(d_h, 4, 4)
        else:
            kwargs["rel_geom"] = build_d4_pairwise_geometry(4)

        with torch.no_grad():
            lhs = attn(_rot_u1(z), **kwargs)
            rhs = _rot_u1(attn(z, **kwargs))
        assert isinstance(lhs, torch.Tensor)
        assert (lhs - rhs).abs().max().item() < 1e-5, f"U(1) failed in mode={mode}"


# ---------------------------------------------------------------------------
# 6. Vision Gravity Sensitivity vs. Exact D4 Equivariance
# ---------------------------------------------------------------------------


def test_vision_directional_gravity_sensitivity_and_d4_isotropy() -> None:
    torch.manual_seed(321)

    # A. Directional mode: MUST distinguish upright (sky top, ground bottom) vs upside-down!
    vit_dir = OmniHopfViT(
        OmniHopfViTConfig(
            image_size=32,
            patch_size=4,
            complex_dim=24,
            num_layers=4,
            num_heads=4,
            attn_mode="directional_2d_rope",
            use_directional_scan=True,
            scan_channels=8,
        )
    )
    vit_dir.eval()
    # Create vertically asymmetric image: bright top half ("sky"), dark bottom half ("ground")
    x_up = torch.zeros(2, 3, 32, 32)
    x_up[:, 2, :16, :] = 1.5   # blue sky on top
    x_up[:, 1, 16:, :] = -1.2  # green/dark ground on bottom
    x_down = torch.flip(x_up, dims=(-2,))

    with torch.no_grad():
        # Even at init (scan_gate=0), directional patch + 2D-RoPE distinguishes upright vs upside-down!
        diff_init = (vit_dir(x_up).logits - vit_dir(x_down).logits).abs().max().item()
        assert diff_init > 1e-2, f"Expected strong directional sensitivity, got {diff_init}"

        # With active 4-way DirectionalComplexScan2D, sensitivity stays strong
        assert vit_dir.dir_scan is not None
        vit_dir.dir_scan.scan_gate.fill_(0.5)
        diff_scan = (vit_dir(x_up).logits - vit_dir(x_down).logits).abs().max().item()
        assert diff_scan > 1e-2

    # B. Isotropic D4 mode: MUST be EXACTLY invariant across ALL 8 dihedral symmetries (< 1e-4)!
    vit_d4 = OmniHopfViT(
        OmniHopfViTConfig(
            image_size=32,
            patch_size=4,
            complex_dim=24,
            num_layers=4,
            num_heads=4,
            attn_mode="d4_isotropic",
        )
    )
    vit_d4.eval()
    x_rand = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        ref_out = vit_d4(x_rand)
        for do_flip in (False, True):
            base = torch.flip(x_rand, dims=(-1,)) if do_flip else x_rand
            for k in (0, 1, 2, 3):
                xg = torch.rot90(base, k, dims=(-2, -1))
                og = vit_d4(xg)
                err_fin = (ref_out.logits - og.logits).abs().max().item()
                err_mid = (ref_out.mid_logits - og.mid_logits).abs().max().item()
                assert err_fin < 1e-4, f"D4 final err={err_fin} at flip={do_flip}, k={k}"
                assert err_mid < 1e-4, f"D4 mid err={err_mid} at flip={do_flip}, k={k}"

    # C. Adaptive early-exit routing works cleanly
    with torch.no_grad():
        ad_all_exit = vit_dir.forward_adaptive(x_up, exit_entropy_threshold=1.1)
        ad_no_exit = vit_dir.forward_adaptive(x_up, exit_entropy_threshold=-0.1)
    assert ad_all_exit.early_exit_frac == 1.0
    assert ad_no_exit.early_exit_frac == 0.0


# ---------------------------------------------------------------------------
# 7. FP32/BF16 Forward+Backward, ImageNet 224x224, Iso-MAC Parity & Overfit
# ---------------------------------------------------------------------------


def test_fp32_bf16_shapes_macs_and_overfit_convergence() -> None:
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # A. Exact MAC Parity: StandardGPTBaseline >= OmniHopfLM & StandardViTBaseline >= OmniHopfViT
    lm_cfg = OmniHopfLMConfig(
        vocab_size=64, max_seq_len=64, complex_dim=32, num_layers=4, num_heads=4, scan_channels=16
    )
    gpt_cfg = match_gpt_to_omnihopf_budget(lm_cfg, seq_len=64)
    lm = OmniHopfLM(lm_cfg).to(device)
    gpt = StandardGPTBaseline(gpt_cfg).to(device)
    assert gpt.exact_total_macs(64) >= lm.exact_mac_breakdown(64)["total_macs_no_mid_tap"]

    vit_cfg = OmniHopfViTConfig(
        image_size=32, patch_size=4, complex_dim=32, num_layers=4, num_heads=4, scan_channels=8
    )
    std_vit_cfg = match_vit_to_omnihopf_budget(vit_cfg)
    vit = OmniHopfViT(vit_cfg).to(device)
    std_vit = StandardViTBaseline(std_vit_cfg).to(device)
    assert std_vit.exact_total_macs() >= vit.exact_total_macs()

    # B. ImageNet 224x224 shape test (14x14 = 196 patches) in FP32 and BF16!
    vit_in = OmniHopfViT(
        OmniHopfViTConfig(
            image_size=224,
            patch_size=16,
            num_classes=100,
            complex_dim=24,
            num_layers=2,
            num_heads=4,
            scan_channels=8,
        )
    ).to(device)
    x_224 = torch.randn(2, 3, 224, 224, device=device)
    y_224 = torch.randint(0, 100, (2,), device=device)
    for use_bf16 in (False, True):
        vit_in.zero_grad(set_to_none=True)
        amp_dev = "cuda" if device.type == "cuda" else "cpu"
        with torch.amp.autocast(amp_dev, dtype=torch.bfloat16, enabled=use_bf16):
            out = vit_in(x_224, deliberation_steps=2)
            loss = F.cross_entropy(out.logits.float(), y_224) + 0.3 * F.cross_entropy(
                out.mid_logits.float(), y_224
            )
        loss.backward()
        assert torch.isfinite(loss).item()
        for p in vit_in.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all().item()

    # C. FP32 & BF16 grad finiteness + overfit convergence on 1D Language
    x_lm = torch.randint(0, 64, (8, 33), device=device)
    opt_lm = torch.optim.AdamW(lm.parameters(), lr=5e-3)
    losses_lm = []
    for step in range(30):
        opt_lm.zero_grad(set_to_none=True)
        amp_dev = "cuda" if device.type == "cuda" else "cpu"
        with torch.amp.autocast(amp_dev, dtype=torch.bfloat16, enabled=(step % 2 == 1)):
            out = lm(x_lm[:, :-1], deliberation_steps=2)
            loss = F.cross_entropy(
                out.logits.float().reshape(-1, 64), x_lm[:, 1:].reshape(-1)
            ) + 0.25 * F.cross_entropy(
                out.mid_logits.float().reshape(-1, 64), x_lm[:, 1:].reshape(-1)
            )
        loss.backward()
        for p in lm.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all().item()
        opt_lm.step()
        losses_lm.append(float(loss.item()))
    assert losses_lm[-1] < 0.30 * losses_lm[0], f"LM did not converge: {losses_lm[0]} -> {losses_lm[-1]}"
    # Confirm scan_gate & delib_alpha actually learned away from 0!
    assert lm.causal_scan is not None
    assert lm.causal_scan.scan_gate.abs().max().item() > 0.0
    assert lm.delib_alpha.abs().max().item() > 0.0

    # D. Overfit convergence on 2D Vision CIFAR-10 shape [8, 3, 32, 32]
    x_v = torch.randn(8, 3, 32, 32, device=device)
    y_v = torch.arange(8, device=device) % 10
    opt_v = torch.optim.AdamW(vit.parameters(), lr=3e-3)
    losses_v = []
    for step in range(25):
        opt_v.zero_grad(set_to_none=True)
        out = vit(x_v, deliberation_steps=2)
        loss = F.cross_entropy(out.logits, y_v) + 0.25 * F.cross_entropy(out.mid_logits, y_v)
        loss.backward()
        opt_v.step()
        losses_v.append(float(loss.item()))
    assert losses_v[-1] < 0.25 * losses_v[0], f"ViT did not converge: {losses_v[0]} -> {losses_v[-1]}"
    assert vit.dir_scan is not None
    assert vit.dir_scan.scan_gate.abs().max().item() > 0.0
