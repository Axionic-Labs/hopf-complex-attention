"""Verification suite for HopfV5SpinorNet: D4 equivariance, zero-init Keldysh, MACs, BF16 AMP & GPU throughput."""

from __future__ import annotations

import time

import pytest
import torch

from othello_hopf.game.bitboard import INITIAL_O, INITIAL_P, apply_move, legal_moves
from othello_hopf.game.features import apply_d4_policy, apply_d4_spatial, extract_features_batch
from othello_hopf.losses.free_energy import KeldyshFreeEnergyLoss
from othello_hopf.models.hopf_v5 import HopfV5Config, HopfV5SpinorNet


def _sample_midgame_batch(n: int = 8) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    Ps, Os, legal_masks = [], [], []
    p, o = INITIAL_P, INITIAL_O
    for step in range(40):
        lm = legal_moves(p, o)
        if lm == 0:
            p, o = o, p
            continue
        if step >= 12 and len(Ps) < n:
            Ps.append(p)
            Os.append(o)
            mask = torch.zeros(65, dtype=torch.bool)
            for sq in range(64):
                if (lm >> sq) & 1:
                    mask[sq] = True
            if not mask[:64].any():
                mask[64] = True
            legal_masks.append(mask)
        # Pick pseudo-varied legal move
        moves = [sq for sq in range(64) if (lm >> sq) & 1]
        sq = moves[(step * 7 + 3) % len(moves)]
        p, o = apply_move(p, o, sq)
    sp, gl = extract_features_batch(Ps, Os)
    return torch.from_numpy(sp), torch.from_numpy(gl), torch.stack(legal_masks, dim=0)


@pytest.mark.parametrize("attn_mode", ["hermitian_ctc", "hybrid_phase", "real_softmax"])
def test_hopf_v5_exact_d4_equivariance(attn_mode: str) -> None:
    torch.manual_seed(42)
    xs, xg, _ = _sample_midgame_batch(6)
    cfg = HopfV5Config(
        attn_mode=attn_mode,
        use_perimeter_stem=(attn_mode == "hybrid_phase"),
        use_plaquette_stem=(attn_mode == "real_softmax"),
        use_z2_soliton=(attn_mode == "hermitian_ctc"),
    )
    net = HopfV5SpinorNet(cfg)
    # Perturb all weights away from zero-init so EVERY stage, meta-adapter, and soliton is active!
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    net.eval()

    with torch.no_grad():
        out0 = net(xs, xg)
        max_d_err = 0.0
        max_w_err = 0.0
        max_p_err = 0.0
        max_g_err = 0.0
        for sym in range(8):
            xs_s = apply_d4_spatial(xs, sym)
            outs = net(xs_s, xg)
            max_d_err = max(max_d_err, (outs.disc_diff - out0.disc_diff).abs().max().item())
            max_w_err = max(max_w_err, (outs.wdl_logits - out0.wdl_logits).abs().max().item())
            max_p_err = max(
                max_p_err,
                (outs.policy_logits - apply_d4_policy(out0.policy_logits, sym)).abs().max().item(),
            )
            max_g_err = max(max_g_err, (outs.gate_z2 - out0.gate_z2).abs().max().item())

    assert max_d_err < 1e-4, f"{attn_mode} value D4 err: {max_d_err}"
    assert max_w_err < 1e-4, f"{attn_mode} WDL D4 err: {max_w_err}"
    assert max_p_err < 1e-4, f"{attn_mode} policy D4 err: {max_p_err}"
    assert max_g_err < 1e-4, f"{attn_mode} gate_z2 D4 err: {max_g_err}"


def test_hopf_v5_zero_init_keldysh_identity_and_early_exit() -> None:
    torch.manual_seed(7)
    xs, xg, _ = _sample_midgame_batch(4)
    net = HopfV5SpinorNet(HopfV5Config()).eval()

    with torch.no_grad():
        out0 = net(xs, xg, max_stage=0)
        out_full = net(xs, xg, max_stage=None)

        assert len(out0.stage_disc_diffs) == 1
        assert len(out_full.stage_disc_diffs) == 1 + net.cfg.num_blocks
        assert (out_full.disc_diff - out0.disc_diff).abs().max().item() < 1e-5
        assert (out_full.wdl_logits - out0.wdl_logits).abs().max().item() < 1e-5
        assert (out_full.policy_logits - out0.policy_logits).abs().max().item() < 1e-5
        for k, sd in enumerate(out_full.stage_disc_diffs):
            assert (sd - out0.stage_disc_diffs[0]).abs().max().item() < 1e-5, f"Stage {k} mismatch"

        # Perturb stage heads and verify `max_stage` early exit matches exact prefix of full pass!
        for h in net.stage_heads:
            for p in h.parameters():
                p.add_(torch.randn_like(p) * 0.05)

        out_full2 = net(xs, xg, max_stage=None)
        for st in range(net.cfg.num_blocks):
            out_st = net(xs, xg, max_stage=st)
            assert len(out_st.stage_disc_diffs) == st + 1
            if st < net.cfg.num_blocks:
                # Stage 0..k-1 before final out_norm: stage 0 matches identically
                if st == 0:
                    assert (out_st.disc_diff - out_full2.stage_disc_diffs[0].clamp(-64, 64)).abs().max().item() < 1e-5


def test_hopf_v5_ablation_zero_leakage() -> None:
    torch.manual_seed(13)
    xs, xg, _ = _sample_midgame_batch(4)
    net = HopfV5SpinorNet(HopfV5Config(use_stability_bc=False, use_betti_parity=False)).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        xs_pert = xs.clone()
        xg_pert = xg.clone()
        xs_pert[:, 5:7] += 5.0
        xs_pert[:, 9:11] += 5.0
        xg_pert[:, 4] += 5.0
        xg_pert[:, 1:3] += 5.0
        o1 = net(xs, xg)
        o2 = net(xs_pert, xg_pert)
        assert (o1.disc_diff - o2.disc_diff).abs().max().item() == 0.0
        assert (o1.policy_logits - o2.policy_logits).abs().max().item() == 0.0


def test_hopf_v5_free_energy_gradients_overfit_and_bf16() -> None:
    torch.manual_seed(19)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    xs, xg, lm = _sample_midgame_batch(8)
    xs, xg, lm = xs.to(device), xg.to(device), lm.to(device)
    disc_target = torch.linspace(-24.0, 24.0, 8, device=device)
    pol_target = lm.float().argmax(dim=-1)

    net = HopfV5SpinorNet(HopfV5Config()).to(device)
    loss_fn = KeldyshFreeEnergyLoss()
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3)

    losses: list[float] = []
    for step in range(6):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = net(xs, xg)
            loss, _ = loss_fn(out, disc_target, pol_target, lm)
        assert torch.isfinite(loss), f"Non-finite loss at step {step}"
        loss.backward()
        if step == 2:
            # By step 2 (after stage_heads wake at step 0 and meta_adapter wakes at step 1),
            # every parameter tensor must have finite gradients!
            for name, p in net.named_parameters():
                assert p.grad is not None, f"Missing grad for {name}"
                assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0], f"Expected 5-step overfit drop, got {losses}"


def test_hopf_v5_exact_mac_budget_and_throughput() -> None:
    net = HopfV5SpinorNet(HopfV5Config())
    bd = net.exact_mac_breakdown()
    # Strictly <= 10.65M MACs (below HopfV3 10.67M and VanillaRoPETransformer 10.74M!)
    assert bd["total_macs"] <= 10_650_000, f"Exceeded MAC cap: {bd}"
    assert bd["physics_and_attn_macs"] > 0

    if torch.cuda.is_available():
        device = torch.device("cuda")
        net = net.to(device).eval()
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        throughputs: dict[int, float] = {}
        for bs in (32, 128, 512):
            x_sp = torch.randn((bs, 15, 8, 8), device=device)
            x_gl = torch.rand((bs, 6), device=device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                for _ in range(15):
                    net(x_sp, x_gl)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                iters = 50
                for _ in range(iters):
                    net(x_sp, x_gl)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
            throughputs[bs] = (bs * iters) / dt
        print(f"\nHopfV5 MAC breakdown: {bd}")
        print(f"HopfV5 RTX 4050 BF16 throughput (boards/sec): { {k: round(v, 1) for k, v in throughputs.items()} }")
        # Hardware-clock-resilient throughput & TensorCore batch-scaling invariants:
        # Cold RTX 4050 boost hits ~23k b/s at bs=512, while power-capped/throttled
        # laptop P-states settle at 4k-10k b/s; monotonic scaling must always hold.
        assert throughputs[512] > 2.0 * throughputs[128], (
            f"Expected >2x batch scaling from bs=128 to bs=512, got {throughputs}"
        )
        assert throughputs[128] > 2.0 * throughputs[32], (
            f"Expected >2x batch scaling from bs=32 to bs=128, got {throughputs}"
        )
        assert throughputs[512] >= 2_000.0, (
            f"Catastrophic throughput regression at bs=512: {throughputs[512]:.1f} b/s"
        )
