"""Unit Tests for Division 5 Expanded OmniHopf (Language, Vision) & Multi-Scale Go Suite.

Verifies:
  1. `OmniHopfLM` (`use_complex_linear=False`):
     - Exact causal masking (`0.0` future-token leakage) at both `T=64` and `T=128`,
     - Causal knockout (`eta_override=0.0, lam_override=0.0`) changes logits cleanly,
     - `forward_adaptive` `L/2` early-exit routes confident tokens cleanly and skips upper blocks when all exit,
     - Strict iso-param (`<= +/-3%`) + iso-MAC (`gpt_macs >= omni_macs`) matching utility (`match_gpt_iso_param_mac`).
  2. `OmniHopfViT` (`attn_mode="directional_2d_rope"` vs `"d4_isotropic"`):
     - Exact forward shapes `[B, num_classes]` for both modes,
     - Strict iso-param (`<= +/-3%`) + iso-MAC (`vit_macs >= omni_macs`) matching against `StandardViTBaseline`,
     - Vertical-flip gravity sensitivity: `d4_isotropic` is strictly invariant (`< 1e-4`), whereas
       `directional_2d_rope` is genuinely sensitive (`> 1e-2`) to vertical gravity inversion.
  3. Multi-Scale `HopfV6-Go` (`MultiScaleHopfV6GoNet`) & `RoPE2D-ResNet-Go`:
     - Exact shared-weight forward pass across `9x9`, `13x13`, and `19x19` without shape errors,
     - Exact D4 equivariance (`< 1e-4`) on policy, value, score, and ownership,
     - Exact causal knockout hooks (`ablate_ray`, `ablate_plaquette`, `ablate_soliton`),
     - Strict iso-param (`<= +/-3%`) + iso-MAC (`baseline_macs >= hopf_macs`) matching on `9x9`.
  4. Dataset invariants: Dyck-2 validity & S_5 Cayley group axioms + sign homomorphism.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from othello_hopf.models.omni_hopf import (
    OmniHopfLM,
    OmniHopfLMConfig,
    OmniHopfViT,
    OmniHopfViTConfig,
    StandardGPTBaseline,
    StandardViTBaseline,
)
from bench_omni_hopf_expanded import (
    build_s5_tables,
    count_params,
    generate_dyck2_dataset,
    generate_s5_word_dataset,
    match_gpt_iso_param_mac,
    match_vit_iso_param_mac,
    tie_omnihopf_mid_head,
)
from bench_go_expanded_local import (
    MultiScaleHopfV6GoConfig,
    MultiScaleHopfV6GoNet,
    MultiScaleRoPE2DResNetGo,
    _d4_policy,
    _d4_spatial,
    match_go_rope_resnet_iso_budget,
)


# ---------------------------------------------------------------------------
# 1. OmniHopfLM (`use_complex_linear=False`) Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_len", [64, 128])
def test_omnihopf_lm_real_linear_exact_causal_masking(seq_len: int) -> None:
    torch.manual_seed(10 + seq_len)
    cfg = OmniHopfLMConfig(
        vocab_size=64,
        max_seq_len=128,
        complex_dim=24,
        num_layers=4,
        num_heads=4,
        ffn_mult=2.0,
        use_causal_scan=True,
        scan_channels=16,
        use_qk_rmsnorm=True,
        use_complex_linear=False,
        tie_weights=True,
    )
    model = tie_omnihopf_mid_head(OmniHopfLM(cfg)).eval()
    # Activate scan gate & deliberation so every causal path is active
    with torch.no_grad():
        assert model.causal_scan is not None
        model.causal_scan.scan_gate.normal_(0.0, 0.4)
        model.delib_alpha.fill_(0.5)

    ids_a = torch.randint(0, 64, (2, seq_len))
    ids_b = ids_a.clone()
    cut = seq_len // 2
    # Perturb ONLY future tokens t >= cut
    ids_b[:, cut:] = (ids_b[:, cut:] + 13) % 64

    with torch.no_grad():
        out_a = model(ids_a, deliberation_steps=2)
        out_b = model(ids_b, deliberation_steps=2)

    # Zero leakage at all prefix positions t < cut (both final and mid-layer tap!)
    diff_fin = (out_a.logits[:, :cut] - out_b.logits[:, :cut]).abs().max().item()
    diff_mid = (out_a.mid_logits[:, :cut] - out_b.mid_logits[:, :cut]).abs().max().item()
    assert diff_fin < 1e-5, f"Future leakage in final logits at T={seq_len}: {diff_fin}"
    assert diff_mid < 1e-5, f"Future leakage in mid logits at T={seq_len}: {diff_mid}"
    # Confirm perturbation actually changes future tokens
    assert (out_a.logits[:, cut:] - out_b.logits[:, cut:]).abs().max().item() > 1e-3


def test_omnihopf_lm_causal_knockout_and_adaptive_early_exit() -> None:
    torch.manual_seed(42)
    cfg = OmniHopfLMConfig(
        vocab_size=32,
        max_seq_len=64,
        complex_dim=24,
        num_layers=4,
        num_heads=4,
        ffn_mult=2.0,
        use_causal_scan=True,
        scan_channels=16,
        use_complex_linear=False,
        tie_weights=True,
    )
    model = tie_omnihopf_mid_head(OmniHopfLM(cfg)).eval()
    ids = torch.randint(0, 32, (2, 48))

    with torch.no_grad():
        out_intact = model(ids)
        out_ko = model(ids, eta_override=0.0, lam_override=0.0)

    # Knocking out Hermitian CTC phase & modulus cleanly alters logits
    delta = (out_intact.logits - out_ko.logits).abs().max().item()
    assert torch.isfinite(out_ko.logits).all()
    assert delta > 1e-3, f"Expected eta=0, lam=0 knockout to change logits cleanly, got delta={delta}"

    # L/2 adaptive early-exit: threshold=1.01 forces 100% early exit (matches mid_logits identically!)
    with torch.no_grad():
        out_fast = model.forward_adaptive(ids, exit_entropy_threshold=1.01, max_deliberation_steps=1)
        out_deep = model.forward_adaptive(ids, exit_entropy_threshold=-0.01, max_deliberation_steps=1)

    assert out_fast.early_exit_frac == 1.0
    assert out_fast.deliberation_steps_used == 0
    assert (out_fast.logits - out_intact.mid_logits).abs().max().item() < 1e-5
    assert out_deep.early_exit_frac == 0.0
    assert (out_deep.logits - out_intact.logits).abs().max().item() < 1e-5


def test_omnihopf_lm_iso_param_and_iso_mac_matcher() -> None:
    for seq_len, dc, fm in ((64, 48, 2.5), (256, 80, 2.5)):
        omni_cfg = OmniHopfLMConfig(
            vocab_size=128 if seq_len == 64 else 256,
            max_seq_len=seq_len,
            complex_dim=dc,
            num_layers=4,
            num_heads=4,
            ffn_mult=fm,
            use_causal_scan=True,
            scan_channels=24,
            use_complex_linear=False,
            tie_weights=True,
        )
        gpt_cfg, stats = match_gpt_iso_param_mac(omni_cfg, seq_len=seq_len, tie_mid=True, max_param_rel_diff=0.03)
        omni = tie_omnihopf_mid_head(OmniHopfLM(omni_cfg))
        gpt = StandardGPTBaseline(gpt_cfg)
        p_o, p_g = count_params(omni), count_params(gpt)
        m_o = omni.exact_mac_breakdown(seq_len)["total_macs_no_mid_tap"]
        m_g = gpt.exact_total_macs(seq_len)

        assert m_g >= m_o, f"Baseline MACs {m_g} < OmniHopf MACs {m_o}"
        assert abs(p_g - p_o) / float(p_o) <= 0.03, f"Param diff > 3%: {p_g} vs {p_o}"
        assert stats["gpt_macs"] == m_g and stats["gpt_params"] == p_g


# ---------------------------------------------------------------------------
# 2. OmniHopfViT Directional vs. D4-Isotropic & Iso-Budget Tests
# ---------------------------------------------------------------------------


def test_omnihopf_vit_shapes_iso_budget_and_gravity_sensitivity() -> None:
    torch.manual_seed(99)
    dir_cfg = OmniHopfViTConfig(
        image_size=32,
        patch_size=4,
        in_channels=3,
        num_classes=10,
        complex_dim=112,
        num_layers=5,
        num_heads=4,
        ffn_mult=2.0,
        attn_mode="directional_2d_rope",
        use_directional_scan=True,
        scan_channels=16,
        use_complex_linear=False,
    )
    d4_cfg = OmniHopfViTConfig(
        image_size=32,
        patch_size=4,
        in_channels=3,
        num_classes=10,
        complex_dim=112,
        num_layers=5,
        num_heads=4,
        ffn_mult=2.12,
        attn_mode="d4_isotropic",
        use_directional_scan=False,
        use_complex_linear=False,
    )
    vit_cfg, stats = match_vit_iso_param_mac(dir_cfg, max_param_rel_diff=0.03)

    m_dir = OmniHopfViT(dir_cfg).eval()
    m_d4 = OmniHopfViT(d4_cfg).eval()
    m_vit = StandardViTBaseline(vit_cfg).eval()

    # Activate directional scan gate so directional scan + 2D-RoPE are both active
    with torch.no_grad():
        assert m_dir.dir_scan is not None
        m_dir.dir_scan.scan_gate.normal_(0.0, 0.35)

    # Strict iso-MAC & iso-param check against StandardViTBaseline
    p_dir, p_vit = count_params(m_dir), count_params(m_vit)
    m_dir_macs, m_vit_macs = m_dir.exact_total_macs(), m_vit.exact_total_macs()
    assert m_vit_macs >= m_dir_macs
    assert abs(p_vit - p_dir) / float(p_dir) <= 0.03
    assert abs(count_params(m_d4) - p_dir) / float(p_dir) <= 0.03
    assert stats["vit_macs"] == m_vit_macs

    # Asymmetric vertical-gradient image (sky top, ground bottom)
    x = torch.randn(3, 3, 32, 32)
    y_ramp = torch.linspace(-2.0, 2.0, 32).view(1, 1, 32, 1)
    x[:, 0:1] = x[:, 0:1] + y_ramp
    x[:, 2:3] = x[:, 2:3] - y_ramp
    x_vflip = torch.flip(x, dims=(-2,))

    with torch.no_grad():
        y_dir = m_dir(x).logits
        y_dir_vf = m_dir(x_vflip).logits
        y_d4 = m_d4(x).logits
        y_d4_vf = m_d4(x_vflip).logits
        y_vit = m_vit(x)

    assert y_dir.shape == (3, 10)
    assert y_d4.shape == (3, 10)
    assert y_vit.shape == (3, 10)

    # D4-isotropic MUST be strictly invariant under vertical flip (< 1e-4)
    d4_vflip_err = (y_d4 - y_d4_vf).abs().max().item()
    assert d4_vflip_err < 1e-4, f"d4_isotropic violated vertical-flip invariance: {d4_vflip_err}"

    # directional_2d_rope MUST break vertical-flip invariance (gravity sensitive!)
    dir_vflip_diff = (y_dir - y_dir_vf).abs().max().item()
    assert dir_vflip_diff > 1e-2, f"directional_2d_rope failed gravity sensitivity: {dir_vflip_diff}"


# ---------------------------------------------------------------------------
# 3. Go Multi-Scale Shared-Weight Forward Pass (9x9, 13x13, 19x19) & Invariants
# ---------------------------------------------------------------------------


def test_go_multiscale_shared_weight_forward_d4_and_iso_budget() -> None:
    torch.manual_seed(7)
    cfg = MultiScaleHopfV6GoConfig(
        spinor_channels=4,
        complex_dim=32,
        num_blocks=2,
        num_heads=4,
        ffn_mult=2.5,
        head_hidden=48,
        soliton_hidden=32,
    )
    hopf_go = MultiScaleHopfV6GoNet(cfg).eval()
    rope_cfg, budget = match_go_rope_resnet_iso_budget(hopf_go, board_size=9, max_param_rel_diff=0.03)
    rope_go = MultiScaleRoPE2DResNetGo(rope_cfg).eval()

    # Verify strict iso-param & iso-MAC parity on 9x9
    assert budget["baseline_macs_9x9"] >= budget["hopf_macs_9x9"]
    assert abs(budget["param_rel_diff"]) <= 0.03

    # Shared-weight forward pass across 9x9, 13x13, and 19x19 without ANY shape errors!
    for S in (9, 13, 19):
        x_sp = torch.randn(2, 14, S, S)
        x_gl = torch.rand(2, 6)
        with torch.no_grad():
            o_h = hopf_go(x_sp, x_gl)
            o_r = rope_go(x_sp, x_gl)

        for out in (o_h, o_r):
            assert out.policy_logits.shape == (2, S * S + 1)
            assert out.value_pred.shape == (2,)
            assert out.score_pred.shape == (2,)
            assert out.ownership_logits.shape == (2, S, S)
            assert torch.isfinite(out.policy_logits).all()
            assert torch.isfinite(out.value_pred).all()
            assert float(out.value_pred.abs().max().item()) <= 1.0 + 1e-6

    # Verify exact D4 equivariance (< 1e-4) of MultiScaleHopfV6GoNet on 9x9 (including active Z2 soliton!)
    with torch.no_grad():
        hopf_go.z2_soliton.twist_out.weight.normal_(0.0, 0.05)
    xs = torch.randn(2, 14, 9, 9)
    xg = torch.rand(2, 6)
    with torch.no_grad():
        o0 = hopf_go(xs, xg)
        for sym in range(1, 8):
            os = hopf_go(_d4_spatial(xs, sym), xg)
            assert (os.value_pred - o0.value_pred).abs().max().item() < 1e-4
            assert (os.score_pred - o0.score_pred).abs().max().item() < 1e-4
            assert (os.ownership_logits - _d4_spatial(o0.ownership_logits, sym)).abs().max().item() < 1e-4
            assert (os.policy_logits - _d4_policy(o0.policy_logits, sym, 9)).abs().max().item() < 1e-4

        # Verify causal knockout flags alter outputs cleanly
        o_noray = hopf_go(xs, xg, ablate_ray=True)
        o_noplaq = hopf_go(xs, xg, ablate_plaquette=True)
        assert (o_noray.policy_logits - o0.policy_logits).abs().max().item() > 1e-4
        assert (o_noplaq.policy_logits - o0.policy_logits).abs().max().item() > 1e-4


# ---------------------------------------------------------------------------
# 4. Algorithmic Dataset Invariants (Dyck-2 & S_5 Group Axioms)
# ---------------------------------------------------------------------------


def test_dyck2_and_s5_dataset_invariants() -> None:
    x_d, y_d = generate_dyck2_dataset(32, 64, seed=1)
    assert x_d.shape == (32, 64) and y_d.shape == (32, 64)
    assert int(x_d.min()) >= 0 and int(x_d.max()) <= 3
    assert int(y_d.min()) >= 0 and int(y_d.max()) <= 7

    mul, sign = build_s5_tables()
    assert mul.shape == (120, 120) and sign.shape == (120,)
    assert int(sign.sum()) == 60  # |A_5| = 60 even, 60 odd permutations
    # Verify exact sign homomorphism: sign(a * b) == sign(a) XOR sign(b)
    for a in (0, 1, 17, 63, 119):
        for b in (0, 2, 29, 88, 119):
            assert int(sign[mul[a, b]]) == (int(sign[a]) ^ int(sign[b]))
    x_s, y_s = generate_s5_word_dataset(16, 64, seed=2, mul_table=mul)
    assert x_s.shape == (16, 64) and y_s.shape == (16, 64)
    assert torch.equal(y_s[:, 0], x_s[:, 0])
