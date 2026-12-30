"""Rigorous forward & backward gradient parity tests for `triton_hopf_v5_train`.

Verifies:
  1. Exact SRAM-recomputed Triton forward + backward calculus (`_triton_train_fwd_bwd_math_mirror`)
     matches PyTorch autograd on `dQ, dK, dV, d_bias, d_phi, d_lam, d_eta, d_delta_omega, d_delta_gamma`
     to `< 1e-5` across all 3 `attn_mode`s and `d_h in {4, 8, 12, 16}`.
  2. Full `HopfV5SpinorNet` (`HopfV5-Heavy`, `HopfV5-XL` d_h=8, and full MetaPlastic+Z2)
     parameter-by-parameter gradient parity (`< 1e-4` FP32 on CPU/CUDA, `< 2e-2` BF16).
  3. 100% `state_dict()` key & optimizer parameter-reference preservation under `enable_triton_training`.
  4. Live Triton CUDA forward + backward autograd parity when Triton is installed.
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F

from othello_hopf.kernels.triton_hopf_v5_train import (
    TRITON_AVAILABLE,
    TrainingHermitianCTCAttention,
    TrainingRMSNorm,
    _triton_train_fwd_bwd_math_mirror,
    enable_triton_training,
    hermitian_ctc_attention_train,
)
from othello_hopf.models.hopf_v5 import (
    HermitianCTCAttention,
    HopfV5Config,
    HopfV5SpinorNet,
    _build_ring_norm_vector,
    build_d4_pairwise_geometry,
)


def _make_dummy_inputs(B: int = 3, seed: int = 42, device: torch.device = torch.device("cpu")) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_sp = torch.randn((B, 15, 8, 8), generator=gen, dtype=torch.float32) * 0.4
    x_sp[:, 5:7] = (x_sp[:, 5:7] > 0.5).float()
    x_gl = torch.randn((B, 6), generator=gen, dtype=torch.float32) * 0.3
    x_gl[:, 0] = torch.linspace(0.15, 0.85, B)
    return x_sp.to(device), x_gl.to(device)


# ---------------------------------------------------------------------------
# 1. Exact SRAM-Recomputed Triton Backward Calculus Mirror (< 1e-5 FP32!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("attn_mode", ["hermitian_ctc", "hybrid_phase", "real_softmax"])
@pytest.mark.parametrize("d_h", [4, 8, 12, 16])
def test_triton_bwd_sram_recompute_calculus_exact_vs_autograd(attn_mode: str, d_h: int) -> None:
    """Prove exact `< 1e-5` parity of Triton SRAM forward+backward equations against PyTorch autograd."""
    torch.manual_seed(1000 + d_h)
    B, N, H = 3, 64, 4

    qkv = (torch.randn(B, N, 3, H, 2 * d_h) * 0.3).requires_grad_(True)
    bias_b = (torch.randn(H, N, N) * 0.25).requires_grad_(True)
    phi = (torch.randn(H, N, N) * 0.5).requires_grad_(True)
    lam = (F.softplus(torch.randn(H) * 0.5)).detach().requires_grad_(True) if attn_mode == "hermitian_ctc" else None
    eta = (torch.sigmoid(torch.randn(H) * 0.5)).detach().requires_grad_(True) if attn_mode == "hermitian_ctc" else None
    do_heads = torch.randn(B, N, H, 2 * d_h) * 0.5

    # Autograd reference via exact PyTorch fallback
    out_ref = hermitian_ctc_attention_train(
        qkv, bias_b, phi, lam, eta, attn_mode=attn_mode, use_triton=False
    )
    loss_ref = (out_ref * do_heads).sum()
    loss_ref.backward()

    # Exact Triton SRAM forward+backward formula mirror (zero [B, H, 64, 64] saved!)
    with torch.no_grad():
        res = _triton_train_fwd_bwd_math_mirror(
            qkv.detach(),
            bias_b.detach(),
            phi.detach(),
            lam.detach() if lam is not None else None,
            eta.detach() if eta is not None else None,
            do_heads,
            attn_mode=attn_mode,
        )

    assert (out_ref.detach() - res["out"]).abs().max().item() < 1e-5
    assert (qkv.grad - res["dqkv"]).abs().max().item() < 1e-5
    assert (bias_b.grad - res["d_bias"]).abs().max().item() < 1e-5
    assert (phi.grad - res["d_phi"]).abs().max().item() < 1e-5
    if attn_mode == "hermitian_ctc":
        assert lam is not None and lam.grad is not None and res["d_lam"] is not None
        assert eta is not None and eta.grad is not None and res["d_eta"] is not None
        assert (lam.grad - res["d_lam"]).abs().max().item() < 1e-5
        assert (eta.grad - res["d_eta"]).abs().max().item() < 1e-5


@pytest.mark.parametrize("attn_mode", ["hermitian_ctc", "hybrid_phase", "real_softmax"])
def test_triton_bwd_mirror_with_meta_plastic_delta_omega_and_delta_gamma(attn_mode: str) -> None:
    """Prove exact `< 1e-5` U(1) Lie derivative parity for `delta_omega` & `delta_gamma`."""
    torch.manual_seed(2027)
    B, N, H, d_h = 3, 64, 4, 8
    geom = build_d4_pairwise_geometry(8)
    r_mat = geom[0]
    rn = _build_ring_norm_vector()

    qkv = (torch.randn(B, N, 3, H, 2 * d_h) * 0.3).requires_grad_(True)
    bias_b = (torch.randn(H, N, N) * 0.25).requires_grad_(True)
    phi = (torch.randn(H, N, N) * 0.5).requires_grad_(True)
    lam = F.softplus(torch.randn(H) * 0.5).detach().requires_grad_(True) if attn_mode == "hermitian_ctc" else None
    eta = torch.sigmoid(torch.randn(H) * 0.5).detach().requires_grad_(True) if attn_mode == "hermitian_ctc" else None
    d_omega = (torch.randn(B, H) * 0.6).requires_grad_(True)
    d_gamma = (torch.randn(B, H) * 0.6).requires_grad_(True)
    do_heads = torch.randn(B, N, H, 2 * d_h) * 0.5

    out_ref = hermitian_ctc_attention_train(
        qkv,
        bias_b,
        phi,
        lam,
        eta,
        r_mat=r_mat,
        ring_norm=rn,
        delta_omega=d_omega,
        delta_gamma=d_gamma,
        attn_mode=attn_mode,
        use_triton=False,
    )
    (out_ref * do_heads).sum().backward()

    with torch.no_grad():
        res = _triton_train_fwd_bwd_math_mirror(
            qkv.detach(),
            bias_b.detach(),
            phi.detach(),
            lam.detach() if lam is not None else None,
            eta.detach() if eta is not None else None,
            do_heads,
            r_mat=r_mat,
            ring_norm=rn,
            delta_omega=d_omega.detach(),
            delta_gamma=d_gamma.detach(),
            attn_mode=attn_mode,
        )

    assert (out_ref.detach() - res["out"]).abs().max().item() < 1e-5
    assert (qkv.grad - res["dqkv"]).abs().max().item() < 1e-5
    assert (bias_b.grad - res["d_bias"]).abs().max().item() < 1e-5
    assert (phi.grad - res["d_phi"]).abs().max().item() < 1e-5
    assert d_omega.grad is not None and res["d_delta_omega"] is not None
    assert d_gamma.grad is not None and res["d_delta_gamma"] is not None
    assert (d_omega.grad - res["d_delta_omega"]).abs().max().item() < 1e-5
    assert (d_gamma.grad - res["d_delta_gamma"]).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 2. Module-Level & Full HopfV5SpinorNet End-to-End Gradient Parity
# ---------------------------------------------------------------------------


def test_training_hermitian_ctc_module_vs_eager_all_param_grads() -> None:
    """Verify `TrainingHermitianCTCAttention` matches eager `HermitianCTCAttention` on ALL param grads."""
    torch.manual_seed(303)
    B, N, D_c, H = 3, 64, 64, 8  # Exact HopfV5-Heavy (d_h = 8)
    geom = build_d4_pairwise_geometry(8)
    rn = _build_ring_norm_vector()

    eager = HermitianCTCAttention(complex_dim=D_c, num_heads=H, attn_mode="hermitian_ctc")
    train_mod = TrainingHermitianCTCAttention(copy.deepcopy(eager), use_triton=None)

    assert set(eager.state_dict().keys()) == set(train_mod.state_dict().keys())

    z1 = (torch.randn(B, N, 2 * D_c) * 0.4).requires_grad_(True)
    z2 = z1.detach().clone().requires_grad_(True)
    g_out = torch.randn(B, N, 2 * D_c) * 0.5

    o1 = eager(z1, geom, rn)
    o2 = train_mod(z2, geom, rn)
    assert (o1.detach() - o2.detach()).abs().max().item() < 1e-5

    (o1 * g_out).sum().backward()
    (o2 * g_out).sum().backward()

    assert z1.grad is not None and z2.grad is not None
    assert (z1.grad - z2.grad).abs().max().item() < 1e-5

    p1 = dict(eager.named_parameters())
    p2 = dict(train_mod.named_parameters())
    assert set(p1.keys()) == set(p2.keys())
    for name in p1:
        assert p1[name].grad is not None and p2[name].grad is not None
        err = (p1[name].grad - p2[name].grad).abs().max().item()
        assert err < 1e-5, f"Param grad mismatch for {name}: max_abs_err={err:.2e}"


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        # HopfV5-Heavy (64 complex, 8 heads -> d_h=8, 6 blocks)
        dict(
            complex_dim=64,
            num_blocks=3,  # fast representative of 6-block Heavy on CPU
            num_heads=8,
            stem_ray_channels=8,
            use_perimeter_stem=True,
            use_stuart_landau=False,
            use_meta_plasticity=False,
            use_keldysh_ladder=False,
        ),
        # HopfV5-XL head geometry (96 complex, 12 heads -> d_h=8!) + MetaPlastic + StuartLandau + Keldysh
        dict(
            complex_dim=96,
            num_blocks=2,
            num_heads=12,
            stem_ray_channels=4,
            use_perimeter_stem=True,
            use_stuart_landau=True,
            use_meta_plasticity=True,
            use_z2_soliton=True,
            use_keldysh_ladder=True,
        ),
    ],
)
def test_enable_triton_training_full_hopf_v5_grad_parity_and_state_dict(cfg_kwargs: dict) -> None:
    """Verify full `HopfV5SpinorNet` param grad parity `< 1e-4`, identical `state_dict`, & AdamW step."""
    torch.manual_seed(404)
    cfg = HopfV5Config(**cfg_kwargs)
    eager = HopfV5SpinorNet(cfg)
    # Perturb zero-init params so every branch (meta_adapter, keldysh heads, z2) gets active grads!
    with torch.no_grad():
        for p in eager.parameters():
            if p.abs().max().item() == 0.0:
                p.copy_(torch.randn_like(p) * 0.05)

    orig_keys = set(eager.state_dict().keys())
    triton_model = enable_triton_training(eager, use_triton=None, inplace=False)
    assert set(triton_model.state_dict().keys()) == orig_keys
    assert isinstance(triton_model.blocks[0].attn, TrainingHermitianCTCAttention)
    if not cfg.use_stuart_landau:
        assert isinstance(triton_model.blocks[0].norm1, TrainingRMSNorm)
        assert isinstance(triton_model.out_norm, TrainingRMSNorm)

    x_sp, x_gl = _make_dummy_inputs(B=3, seed=404)
    o_ref = eager(x_sp, x_gl)
    o_opt = triton_model(x_sp, x_gl)

    assert (o_ref.disc_diff.detach() - o_opt.disc_diff.detach()).abs().max().item() < 1e-4
    assert (o_ref.wdl_logits.detach() - o_opt.wdl_logits.detach()).abs().max().item() < 1e-4
    assert (o_ref.policy_logits.detach() - o_opt.policy_logits.detach()).abs().max().item() < 1e-4

    loss_ref = o_ref.disc_diff.pow(2).mean() + o_ref.wdl_logits.pow(2).mean() + o_ref.policy_logits.pow(2).mean()
    loss_opt = o_opt.disc_diff.pow(2).mean() + o_opt.wdl_logits.pow(2).mean() + o_opt.policy_logits.pow(2).mean()
    loss_ref.backward()
    loss_opt.backward()

    p_ref = dict(eager.named_parameters())
    p_opt = dict(triton_model.named_parameters())
    assert set(p_ref.keys()) == set(p_opt.keys())
    max_grad_err = 0.0
    for name in p_ref:
        g1 = p_ref[name].grad
        g2 = p_opt[name].grad
        if g1 is None:
            assert g2 is None
            continue
        assert g2 is not None, f"Missing grad on {name}"
        err = (g1 - g2).abs().max().item()
        max_grad_err = max(max_grad_err, err)
        assert err < 1e-4, f"Full model grad mismatch on {name}: {err:.2e}"

    # Verify inplace=True preserves exact optimizer parameter tensor identity & checkpoint round-trip
    eager_inplace = copy.deepcopy(eager)
    opt_before = torch.optim.AdamW(eager_inplace.parameters(), lr=1e-3)
    param_ids_before = [id(p) for p in eager_inplace.parameters()]
    enable_triton_training(eager_inplace, use_triton=None, inplace=True)
    param_ids_after = [id(p) for p in eager_inplace.parameters()]
    assert param_ids_before == param_ids_after

    o_step = eager_inplace(x_sp, x_gl)
    (o_step.disc_diff.pow(2).mean() + o_step.policy_logits.pow(2).mean()).backward()
    opt_before.step()

    # Load checkpoint saved from Triton-wrapped model cleanly into a brand-new eager model!
    fresh_eager = HopfV5SpinorNet(cfg)
    fresh_eager.load_state_dict(eager_inplace.state_dict(), strict=True)


# ---------------------------------------------------------------------------
# 3. Lightweight CUDA FP32 & BF16 Gradient Parity (Exercises Live Triton on Linux/Colab!)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_fp32_and_bf16_training_grad_parity() -> None:
    """Lightweight CUDA FP32 (`< 1e-4`) & BF16 (`< 2e-2`) forward+backward parity (live Triton if installed)."""
    torch.manual_seed(505)
    device = torch.device("cuda")
    cfg = HopfV5Config(
        complex_dim=32,
        num_blocks=2,
        num_heads=4,  # d_h = 8 (exact TensorCore BLOCK_D2=16!)
        stem_ray_channels=4,
        use_perimeter_stem=True,
        attn_mode="hermitian_ctc",
        use_stuart_landau=False,
        use_meta_plasticity=False,
        use_keldysh_ladder=False,
    )
    eager = HopfV5SpinorNet(cfg).to(device)
    triton_m = enable_triton_training(eager, use_triton=None, inplace=False)
    x_sp, x_gl = _make_dummy_inputs(B=2, seed=505, device=device)

    # 1. FP32 forward + backward parity
    o1 = eager(x_sp, x_gl)
    o2 = triton_m(x_sp, x_gl)
    assert (o1.disc_diff.detach() - o2.disc_diff.detach()).abs().max().item() < 1e-4
    assert (o1.policy_logits.detach() - o2.policy_logits.detach()).abs().max().item() < 1e-4

    l1 = o1.disc_diff.pow(2).mean() + o1.wdl_logits.pow(2).mean() + o1.policy_logits.pow(2).mean()
    l2 = o2.disc_diff.pow(2).mean() + o2.wdl_logits.pow(2).mean() + o2.policy_logits.pow(2).mean()
    l1.backward()
    l2.backward()

    p1 = dict(eager.named_parameters())
    p2 = dict(triton_m.named_parameters())
    for name in p1:
        if p1[name].grad is None:
            continue
        err = (p1[name].grad - p2[name].grad).abs().max().item()
        assert err < 1e-4, f"CUDA FP32 grad mismatch on {name}: {err:.2e}"

    # 2. BF16 forward + backward parity (compare against eager with matching BF16 RMSNorm output)
    if torch.cuda.is_bf16_supported():
        eager.zero_grad(set_to_none=True)
        triton_m.zero_grad(set_to_none=True)
        # Note: TrainingRMSNorm fixes eager RMSNorm's accidental BF16->FP32 upcast, so test
        # attention kernel BF16 parity cleanly with replace_rms_norm=False for exact apples-to-apples!
        triton_m_bf = enable_triton_training(eager, use_triton=None, replace_rms_norm=False, inplace=False)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            ob1 = eager(x_sp, x_gl)
            ob2 = triton_m_bf(x_sp, x_gl)
            lb1 = ob1.disc_diff.pow(2).mean() + ob1.wdl_logits.pow(2).mean() + ob1.policy_logits.pow(2).mean()
            lb2 = ob2.disc_diff.pow(2).mean() + ob2.wdl_logits.pow(2).mean() + ob2.policy_logits.pow(2).mean()
        lb1.backward()
        lb2.backward()

        assert (ob1.disc_diff.float().detach() - ob2.disc_diff.float().detach()).abs().max().item() < 2e-2
        assert (ob1.policy_logits.float().detach() - ob2.policy_logits.float().detach()).abs().max().item() < 2e-2
        pb1 = dict(eager.named_parameters())
        pb2 = dict(triton_m_bf.named_parameters())
        for name in pb1:
            if pb1[name].grad is None:
                continue
            err = (pb1[name].grad.float() - pb2[name].grad.float()).abs().max().item()
            assert err < 2e-2, f"CUDA BF16 grad mismatch on {name}: {err:.2e}"

    if TRITON_AVAILABLE:
        assert triton_m._hopf_v5_train_info["triton_active"] is True
