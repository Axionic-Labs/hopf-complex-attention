"""CPU verification suite for Tier-3 HopfV5-XL Scaling Ladder, MuP Init, DDP Safety, & Distillation.

Strictly CPU-safe (`CUDA_VISIBLE_DEVICES=''`). Verifies:
1. All 4 tiers (`fast`, `heavy`, `xl`, `xxl`) strictly satisfy Triton 3.8.0 SRAM alignment
   (`d_h == 8`, `2 * d_h == 16`), Tier-3 FFN/phase-leaf/ladder defaults, and monotonic MAC/param scaling.
2. `HopfV5-XL` (10 blocks, D_c=96, H=12, ffn_mult=3.0, 30 phase leaves) MuP / depth-scaled init
   preserves exact D4 equivariance (`< 1e-4`) across all 8 symmetries and exact zero-init Keldysh
   stage identity (`< 1e-6`) when ladder mode is enabled.
3. E2E non-ladder `HopfV5-XL` / `HopfV5-Heavy` omit `stage0_head` (`None`) and produce ZERO
   unused / `None`-grad parameters on backward pass (100% DDP `find_unused_parameters=False` safe).
4. Legacy `state_dict` backward compatibility: checkpoints saved with legacy `stage0_head.*` keys
   (including `hopf_v5_heavy_ema_best.pt` when present) load cleanly under `strict=True` with
   bit-exact output parity.
5. `build_mup_param_groups` partitions 100% of trainable parameters disjointly with `D_base / D_tier`
   LR scaling on hidden matrices and `O(1)` LR + zero weight decay on norms, biases, and gauge scalars.
6. `optimize_hopf_v5_for_inference` achieves `< 1e-3` FP32 numerical parity on `HopfV5-XL`.
7. `DualTierDistillationLoss` (`HopfV5-XL` teacher -> `HopfV5-Fast` student) produces finite
   gradients, leaves frozen teacher untouched, handles legal masks safely, and reduces loss.
8. `calibrate_dual_tier_mpc_sigma` & `DualTierMPCProfile` accurately fit phase-bucketed
   `(slope, intercept, sigma)` and correctly gate both alpha-beta (`needs_xl_escalation`) and
   PUCT-MCTS (`needs_xl_escalation_puct`) escalations.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from othello_hopf.game.features import GLOBAL_FEATURES, SPATIAL_CHANNELS
from othello_hopf.kernels.triton_hopf_v5 import optimize_hopf_v5_for_inference
from othello_hopf.losses.free_energy import KeldyshFreeEnergyLoss
from othello_hopf.models.hopf_v5_xl import (
    TRITON_HEAD_COMPLEX_DIM,
    DualTierDistillationConfig,
    DualTierDistillationLoss,
    DualTierMPCProfile,
    build_hopf_v5_tier,
    build_hopf_v5_xl_config,
    build_mup_param_groups,
    calibrate_dual_tier_mpc_sigma,
    init_hopf_v5_xl_weights,
    summarize_tier3_scaling_ladder,
)
from othello_hopf.search.fast_hybrid_search import load_model_checkpoint


def _d4_spatial(x: torch.Tensor, sym: int) -> torch.Tensor:
    sym &= 7
    if sym >= 4:
        x = torch.flip(x, dims=(-1,))
    rot = sym & 3
    if rot == 1:
        x = torch.rot90(x, k=-1, dims=(-2, -1))
    elif rot == 2:
        x = torch.rot90(x, k=2, dims=(-2, -1))
    elif rot == 3:
        x = torch.rot90(x, k=1, dims=(-2, -1))
    return x


def _d4_policy(p: torch.Tensor, sym: int) -> torch.Tensor:
    board = p[..., :64].reshape(*p.shape[:-1], 8, 8)
    board = _d4_spatial(board, sym).reshape(*p.shape[:-1], 64)
    return torch.cat([board, p[..., 64:65]], dim=-1)


def _dummy_othello_batch(batch_size: int = 4, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    xs = torch.zeros((batch_size, SPATIAL_CHANNELS, 8, 8), dtype=torch.float32)
    occ = torch.randint(0, 3, (batch_size, 8, 8), generator=g)
    xs[:, 0] = (occ == 1).float()
    xs[:, 1] = (occ == 2).float()
    xs[:, 2] = (occ == 0).float()
    xs[:, 3] = ((occ == 0) & (torch.rand((batch_size, 8, 8), generator=g) > 0.65)).float()
    xs[:, 4] = ((occ == 0) & (torch.rand((batch_size, 8, 8), generator=g) > 0.65)).float()
    xs[:, 5] = (xs[:, 0] > 0.5).float() * (torch.rand((batch_size, 8, 8), generator=g) > 0.85).float()
    xs[:, 6] = (xs[:, 1] > 0.5).float() * (torch.rand((batch_size, 8, 8), generator=g) > 0.85).float()
    xs[:, 7:] = torch.rand((batch_size, SPATIAL_CHANNELS - 7, 8, 8), generator=g) * 0.2

    xg = torch.rand((batch_size, GLOBAL_FEATURES), generator=g)
    xg[:, 0] = xs[:, 2].sum(dim=(1, 2)) / 60.0

    legal_mask = torch.zeros((batch_size, 65), dtype=torch.bool)
    legal_mask[:, :64] = xs[:, 3].reshape(batch_size, 64) > 0.5
    no_moves = ~legal_mask[:, :64].any(dim=-1)
    legal_mask[:, 64] = no_moves
    return xs, xg, legal_mask


def test_tier3_scaling_ladder_triton_k16_alignment_and_mac_summary() -> None:
    rows = summarize_tier3_scaling_ladder(("fast", "heavy", "xl", "xxl"))
    assert len(rows) == 4

    prev_params = 0
    prev_macs = 0
    for row in rows:
        tier = str(row["tier"])
        cfg = build_hopf_v5_xl_config(tier)
        assert cfg.complex_dim % cfg.num_heads == 0
        assert cfg.complex_dim // cfg.num_heads == TRITON_HEAD_COMPLEX_DIM
        assert row["head_complex_dim"] == 8
        assert row["head_real_dim"] == 16
        assert row["sram_k16_aligned"] is True
        assert cfg.use_stuart_landau is False
        assert cfg.use_plaquette_stem is False
        assert cfg.use_meta_plasticity is False
        assert cfg.use_perimeter_stem is True
        assert cfg.use_stability_bc is True
        assert cfg.use_betti_parity is True

        if tier == "fast":
            assert cfg.use_keldysh_ladder is True
            assert cfg.ffn_mult == 2.0
            assert cfg.num_phase_leaves == 15
        elif tier == "heavy":
            assert cfg.use_keldysh_ladder is False
            assert cfg.ffn_mult == 2.0
            assert cfg.num_phase_leaves == 15
        else:
            assert cfg.use_keldysh_ladder is False
            assert cfg.ffn_mult == 3.0
            assert cfg.num_phase_leaves == 30

        assert int(row["params"]) > prev_params
        assert int(row["total_macs"]) > prev_macs
        prev_params = int(row["params"])
        prev_macs = int(row["total_macs"])

    # Verify explicit use_keldysh_ladder override works cleanly
    cfg_xl_ladder = build_hopf_v5_xl_config("xl", use_keldysh_ladder=True)
    assert cfg_xl_ladder.use_keldysh_ladder is True

    # Verify alignment guard rejects non-K16 head dimensions
    with pytest.raises(ValueError, match="d_h"):
        build_hopf_v5_xl_config("xl", num_heads=6)
    with pytest.raises(ValueError, match="Unknown HopfV5 Tier-3 tier"):
        build_hopf_v5_xl_config("mega")


def test_hopf_v5_xl_mup_init_zero_stage_identity_and_exact_d4_equivariance() -> None:
    torch.manual_seed(123)
    xl = build_hopf_v5_tier("xl", apply_xl_init=True).eval()
    assert xl.stage0_head is None
    assert xl.hidden_complex == 144  # ffn_mult=3.0 -> 1.5 * 96 complex dims
    assert xl.cfg.num_phase_leaves == 30
    xs, xg, _ = _dummy_othello_batch(batch_size=2, seed=7)

    # 1. Verify depth-scaled output projections (~1 / sqrt(2 * 10 * 2 * D_c))
    expected_o_std = 1.0 / math.sqrt(2.0 * 10.0 * 2.0 * 96.0)
    emp_o_std = float(xl.blocks[0].attn.o_proj.w_re.std().item())
    assert 0.5 * expected_o_std < emp_o_std < 1.8 * expected_o_std

    # 2. Verify exact D4 equivariance (< 1e-4) across ALL 8 symmetries on default E2E XL
    with torch.no_grad():
        o0 = xl(xs, xg)
        assert len(o0.stage_disc_diffs) == 1
        for sym in range(8):
            os = xl(_d4_spatial(xs, sym), xg)
            v_err = float((os.disc_diff - o0.disc_diff).abs().max().item())
            w_err = float((os.wdl_logits - o0.wdl_logits).abs().max().item())
            p_err = float((os.policy_logits - _d4_policy(o0.policy_logits, sym)).abs().max().item())
            assert v_err < 1e-4, f"XL disc D4 error at sym={sym}: {v_err}"
            assert w_err < 1e-4, f"XL wdl D4 error at sym={sym}: {w_err}"
            assert p_err < 1e-4, f"XL policy D4 error at sym={sym}: {p_err}"

    # 3. Verify exact zero-init Keldysh stage identity when ladder override is enabled
    xl_ladder = build_hopf_v5_tier("xl", use_keldysh_ladder=True, apply_xl_init=True).eval()
    assert xl_ladder.stage0_head is not None
    with torch.no_grad():
        o_full = xl_ladder(xs, xg)
        o_s0 = xl_ladder(xs, xg, max_stage=0)
        assert len(o_full.stage_disc_diffs) == 11  # stage0 + 10 blocks
        assert (o_full.disc_diff - o_s0.disc_diff).abs().max().item() < 1e-6
        assert (o_full.wdl_logits - o_s0.wdl_logits).abs().max().item() < 1e-6
        assert (o_full.policy_logits - o_s0.policy_logits).abs().max().item() < 1e-6


def test_hopf_v5_xl_zero_unused_params_ddp_ready() -> None:
    """Every trainable param in E2E HopfV5-Heavy/XL must receive a finite grad (DDP-safe)."""
    torch.manual_seed(17)
    loss_fn = KeldyshFreeEnergyLoss()
    xs, xg, legal_mask = _dummy_othello_batch(batch_size=3, seed=23)
    disc_target = torch.tensor([-8.0, 2.0, 14.0], dtype=torch.float32)
    pol_target = torch.tensor(
        [int(torch.nonzero(legal_mask[i], as_tuple=False)[0].item()) for i in range(3)],
        dtype=torch.long,
    )

    for tier in ("heavy", "xl"):
        model = build_hopf_v5_tier(tier, apply_xl_init=True).train()
        assert model.stage0_head is None
        out = model(xs, xg)
        loss, _ = loss_fn(out, disc_target, policy_target=pol_target, legal_mask=legal_mask)
        assert torch.isfinite(loss)
        loss.backward()

        unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert unused == [], f"Tier '{tier}' has unused zero-grad params (DDP crash risk): {unused}"
        for n, p in model.named_parameters():
            if p.requires_grad:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad on {tier}.{n}"


def test_hopf_v5_legacy_checkpoint_backward_compat() -> None:
    """Non-ladder HopfV5SpinorNet cleanly drops legacy `stage0_head.*` keys under `strict=True`."""
    torch.manual_seed(55)
    m_ref = build_hopf_v5_tier("heavy", apply_xl_init=True).eval()
    assert m_ref.stage0_head is None
    xs, xg, _ = _dummy_othello_batch(batch_size=2, seed=9)
    with torch.no_grad():
        out_ref = m_ref(xs, xg)

    # 1. Synthetic legacy state_dict containing extra `stage0_head.*` keys
    legacy_sd = {k: v.clone() for k, v in m_ref.state_dict().items()}
    legacy_sd["stage0_head.trunk.0.weight"] = torch.zeros(64, 774)
    legacy_sd["stage0_head.trunk.0.bias"] = torch.zeros(64)
    legacy_sd["stage0_head.leaf_head.weight"] = torch.zeros(60, 64)

    m_loaded = build_hopf_v5_tier("heavy", apply_xl_init=False).eval()
    m_loaded.load_state_dict(legacy_sd, strict=True)
    with torch.no_grad():
        out_loaded = m_loaded(xs, xg)
    assert float((out_loaded.disc_diff - out_ref.disc_diff).abs().max().item()) == 0.0
    assert float((out_loaded.policy_logits - out_ref.policy_logits).abs().max().item()) == 0.0

    # 2. Real Stage-2 saved checkpoint verification (when present in workspace)
    ckpt_path = (
        Path(__file__).resolve().parents[1]
        / "runs"
        / "stage2_egaroucid_scale"
        / "checkpoints"
        / "hopf_v5_heavy_ema_best.pt"
    )
    if ckpt_path.exists():
        m_ckpt, _ = load_model_checkpoint(str(ckpt_path), device="cpu")
        m_ckpt.eval()
        assert m_ckpt.stage0_head is None
        assert sum(p.numel() for p in m_ckpt.parameters()) == 424_735

        torch.manual_seed(42)
        xs_fixed = torch.randn(2, SPATIAL_CHANNELS, 8, 8)
        xg_fixed = torch.rand(2, GLOBAL_FEATURES)
        with torch.no_grad():
            o_ckpt = m_ckpt(xs_fixed, xg_fixed)
        ref_disc = torch.tensor([18.002084732055664, 30.86419105529785], dtype=torch.float32)
        assert float((o_ckpt.disc_diff - ref_disc).abs().max().item()) < 1e-5
        assert abs(float(o_ckpt.policy_logits.sum().item()) - (-97.74809265136719)) < 1e-4


def test_mup_param_groups_coverage_and_lr_scaling() -> None:
    torch.manual_seed(88)
    xl = build_hopf_v5_tier("xl", apply_xl_init=True).train()
    base_lr = 2.4e-3
    wd = 1e-4
    groups = build_mup_param_groups(xl, base_lr=base_lr, weight_decay=wd, tier="xl")
    by_name = {g["name"]: g for g in groups}
    assert set(by_name.keys()) == {"mup_hidden_decay", "mup_input_decay", "mup_no_decay"}

    # Exact 100% disjoint coverage of all trainable parameters
    seen_ids: set[int] = set()
    for g in groups:
        for p in g["params"]:
            pid = id(p)
            assert pid not in seen_ids, "Duplicate parameter across MuP groups!"
            seen_ids.add(pid)
    expected_ids = {id(p) for p in xl.parameters() if p.requires_grad}
    assert seen_ids == expected_ids

    # Exact MuP LR & weight-decay values (D_base=32, D_xl=96 -> 1/3 scaling on hidden matrices)
    assert math.isclose(by_name["mup_hidden_decay"]["lr"], base_lr * (32.0 / 96.0), rel_tol=1e-9)
    assert by_name["mup_hidden_decay"]["weight_decay"] == wd
    assert math.isclose(by_name["mup_input_decay"]["lr"], base_lr, rel_tol=1e-9)
    assert by_name["mup_input_decay"]["weight_decay"] == wd
    assert math.isclose(by_name["mup_no_decay"]["lr"], base_lr, rel_tol=1e-9)
    assert by_name["mup_no_decay"]["weight_decay"] == 0.0

    # Verify gauge scalars (including 2D geo_phase_w, geo_bias_w, dir_w) & norms stay in mup_no_decay
    no_decay_ids = {id(p) for p in by_name["mup_no_decay"]["params"]}
    hidden_ids = {id(p) for p in by_name["mup_hidden_decay"]["params"]}
    input_ids = {id(p) for p in by_name["mup_input_decay"]["params"]}

    assert id(xl.blocks[0].attn.geo_phase_w) in no_decay_ids
    assert id(xl.blocks[0].attn.geo_bias_w) in no_decay_ids
    assert id(xl.blocks[0].attn.gamma_raw) in no_decay_ids
    assert id(xl.blocks[0].attn.ctc_eta_logit) in no_decay_ids
    assert id(xl.blocks[0].attn.ctc_lambda_raw) in no_decay_ids
    assert id(xl.blocks[0].norm1.weight) in no_decay_ids
    assert id(xl.bc_blend_logit) in no_decay_ids
    assert id(xl.pin_p) in no_decay_ids
    assert xl.ray_stem is not None and id(xl.ray_stem.ray_proj.weight) in input_ids
    assert xl.ray_stem is not None and id(xl.ray_stem.ray_proj.bias) in no_decay_ids

    assert id(xl.blocks[0].attn.qkv_re) in hidden_ids
    assert id(xl.blocks[0].ffn.w_down.w_re) in hidden_ids
    assert id(xl.token_embed.weight) in input_ids

    # Verify AdamW optimizer steps cleanly on the generated groups
    opt = torch.optim.AdamW(groups)
    xs, xg, lm = _dummy_othello_batch(batch_size=2, seed=5)
    loss, _ = KeldyshFreeEnergyLoss()(xl(xs, xg), torch.tensor([3.0, -5.0]), None, lm)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


def test_hopf_v5_xl_optimize_for_inference_parity() -> None:
    torch.manual_seed(77)
    xl = build_hopf_v5_tier("xl", apply_xl_init=True).eval()
    opt_xl = optimize_hopf_v5_for_inference(xl, use_triton=False, use_cuda_graph=False, inplace=False)
    xs, xg, _ = _dummy_othello_batch(batch_size=3, seed=19)

    with torch.no_grad():
        ref = xl(xs, xg)
        got = opt_xl(xs, xg)
        disc_err = float((got.disc_diff - ref.disc_diff).abs().max().item())
        wdl_err = float((got.wdl_logits - ref.wdl_logits).abs().max().item())
        pol_err = float((got.policy_logits - ref.policy_logits).abs().max().item())
        assert disc_err < 1e-3, f"XL opt disc parity err: {disc_err}"
        assert wdl_err < 1e-3, f"XL opt wdl parity err: {wdl_err}"
        assert pol_err < 1e-3, f"XL opt policy parity err: {pol_err}"


def test_dual_tier_distillation_loss_xl_to_fast_gradients_and_step() -> None:
    torch.manual_seed(21)
    teacher_xl = build_hopf_v5_tier("xl", apply_xl_init=True).eval()
    for p in teacher_xl.parameters():
        p.requires_grad_(False)

    student_fast = build_hopf_v5_tier("fast", apply_xl_init=True).train()
    init_hopf_v5_xl_weights(student_fast)

    xs, xg, legal_mask = _dummy_othello_batch(batch_size=4, seed=31)
    disc_target = torch.tensor([-12.0, 4.0, 0.0, 18.0], dtype=torch.float32)
    policy_target = torch.full((4,), -100, dtype=torch.long)
    for i in range(3):
        legal_idx = torch.nonzero(legal_mask[i], as_tuple=False).reshape(-1)
        policy_target[i] = legal_idx[0]

    loss_fn = DualTierDistillationLoss(DualTierDistillationConfig(policy_temperature=2.0, wdl_temperature=2.0))
    opt = torch.optim.AdamW(student_fast.parameters(), lr=3e-3)

    with torch.no_grad():
        t_out = teacher_xl(xs, xg)

    losses: list[float] = []
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        s_out = student_fast(xs, xg)
        loss, metrics = loss_fn(
            s_out,
            t_out,
            disc_target,
            policy_target=policy_target,
            legal_mask=legal_mask,
        )
        assert torch.isfinite(loss), f"Non-finite distillation loss: {metrics}"
        loss.backward()

        for p in teacher_xl.parameters():
            assert p.grad is None
        nonzero_grads = 0
        for name, p in student_fast.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
                if float(p.grad.abs().max().item()) > 0.0:
                    nonzero_grads += 1
        assert nonzero_grads > 0
        torch.nn.utils.clip_grad_norm_(student_fast.parameters(), 2.0)
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0], f"Expected distillation loss decrease over 3 steps: {losses}"
    for key in (
        "loss_total",
        "loss_gt",
        "loss_kd_disc",
        "loss_kd_wdl",
        "loss_kd_policy",
        "student_teacher_mae",
    ):
        assert key in metrics and math.isfinite(metrics[key])


def test_dual_tier_mpc_calibration_and_escalation_logic() -> None:
    g = torch.Generator().manual_seed(99)
    n = 1500
    empties = torch.randint(0, 61, (n,), generator=g).float()
    v_fast = torch.randn((n,), generator=g) * 14.0
    true_sigma = torch.where(empties <= 12.0, torch.full_like(empties, 1.0), torch.full_like(empties, 3.0))
    v_xl = 1.05 * v_fast - 0.4 + torch.randn((n,), generator=g) * true_sigma

    profile = calibrate_dual_tier_mpc_sigma(v_fast, v_xl, empties, num_buckets=15, max_empties=60)
    assert len(profile.sigma) == 15
    assert profile.sigma[1] < profile.sigma[8]
    assert 0.90 < profile.slope[8] < 1.20

    restored = DualTierMPCProfile.from_dict(profile.to_dict())
    assert restored == profile

    # Alpha-beta PVS escalation gating at zero-window beta = 0.0 (z = 2.0):
    probe_v = torch.tensor([15.0, -15.0, 0.5], dtype=torch.float32)
    probe_e = torch.tensor([32.0, 32.0, 32.0], dtype=torch.float32)
    esc = profile.needs_xl_escalation(probe_v, probe_e, alpha=0.0, beta=0.0, z=2.0)
    assert esc.tolist() == [False, False, True]

    # PUCT-MCTS escalation gating (value-band + normalized legal policy entropy):
    #   Row 0: decisive value (+18) + sharp policy (1 dominant move) -> skip XL (False)
    #   Row 1: ambiguous value (+0.5 near q_ref=0) + sharp policy   -> escalate XL (True)
    #   Row 2: decisive value (+18) + flat uniform policy over 4 moves -> escalate XL (True)
    #   Row 3: decisive value (+18) + only 1 legal move (forced!)   -> skip XL (False)
    puct_v = torch.tensor([18.0, 0.5, 18.0, 18.0], dtype=torch.float32)
    puct_e = torch.tensor([32.0, 32.0, 32.0, 32.0], dtype=torch.float32)
    pol = torch.zeros((4, 65), dtype=torch.float32)
    pol[0, 0] = 10.0  # sharp
    pol[1, 0] = 10.0  # sharp
    # pol[2] all zeros -> uniform high entropy over legal moves
    lm = torch.zeros((4, 65), dtype=torch.bool)
    lm[0, :4] = True
    lm[1, :4] = True
    lm[2, :4] = True
    lm[3, 0] = True  # single forced legal move

    puct_esc = profile.needs_xl_escalation_puct(
        puct_v, puct_e, q_ref=0.0, z=1.5, policy_logits=pol, legal_mask=lm, entropy_thresh=0.80
    )
    assert puct_esc.tolist() == [False, True, True, False]
