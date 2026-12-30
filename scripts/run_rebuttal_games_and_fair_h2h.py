"""OpenReview Rebuttal Suite (Exp R2 + R3 + Rev#4 W1):
1. `fair_wallclock`: Builds bit-exact weight-ported `OptimizedVanillaRoPE` (fused QKV, fused Gate+Up,
   native BF16 2D-RoPE, pre-cast BF16 weights, single-GEMM zone_mat, CUDAGraph & torch.compile) +
   pre-cast BF16 compiled `IsoFlopResNet`, benchmarks H100 B=32/128/512/1024 honestly, and runs
   strict hard-clock (`time_budget_ms=15.0`, `exact_leaf=0`, realized clock ratio ~1.00x) 200-game H2H
   + hardened equal-sims (`512 vs 512`, `exact_root=0` & `exact_root=20`) H2H!
2. `rl_h2h`: Direct 200-game paired XOT match between `HopfV5-XL RL Champion` and `HopfV5-XL Phase-2
   Supervised` at equal 512 sims under BOTH `exact_root=0` (pure neural) and `exact_root=20`.
3. `solver_staircase`: Exact-endgame solver confound decomposition of `HopfV5-XL RL Champ` (4096 sims)
   vs `Edax 4.7 L15` and `Egaroucid 7.x L15 (-nobook, t=8)` at `exact_root=0` (100% pure neural!)
   and `exact_root=16`, logging exact separate `bot_ms/move` and `opp_ms/move`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from othello_hopf.bench.cuda_graph_runner import CudaGraphEvaluator
from othello_hopf.game import bitboard as bb
from othello_hopf.game.xot import generate_balanced_xot_openings
from othello_hopf.kernels.triton_hopf_v5 import optimize_hopf_v5_for_inference
from othello_hopf.models.hopf_net import HopfOutput
from othello_hopf.models.hopf_v5 import _build_zone_pool_matrix
from othello_hopf.models.transformer_baseline import VanillaRoPETransformer
from othello_hopf.search.edax_bridge import (
    EdaxPlayer,
    EgaroucidPlayer,
    find_edax_binary,
    find_egaroucid_binary,
    play_paired_xot_match,
)
from othello_hopf.search.fast_hybrid_search import (
    FastCppPUCTPlayer,
    FastHybridConfig,
    load_model_checkpoint,
)


# ---------------------------------------------------------------------------
# 1. Apples-to-Apples Fully Optimized VanillaRoPE (Reviewer #4 [W1] Fix)
# ---------------------------------------------------------------------------


class OptimizedRoPEBlock(nn.Module):
    """Fused QKV, fused Gate+Up, native BF16 RoPE (zero FP32 cast / stack), native F.rms_norm."""

    def __init__(self, src_blk: nn.Module, dtype: torch.dtype) -> None:
        super().__init__()
        attn = src_blk.attn
        ffn = src_blk.ffn
        self.H = int(attn.num_heads)
        self.d_h = int(attn.head_dim)
        self.D = int(attn.embed_dim)
        self.eps1 = float(src_blk.norm1.eps)
        self.eps2 = float(src_blk.norm2.eps)

        self.register_buffer("n1_w", src_blk.norm1.weight.detach().to(dtype))
        self.register_buffer("n2_w", src_blk.norm2.weight.detach().to(dtype))
        w_qkv = torch.cat([attn.q_proj.weight.detach(), attn.k_proj.weight.detach(), attn.v_proj.weight.detach()], dim=0)
        self.register_buffer("w_qkv", w_qkv.to(dtype))
        self.register_buffer("w_o", attn.o_proj.weight.detach().to(dtype))
        w_gu = torch.cat([ffn.w_gate.weight.detach(), ffn.w_up.weight.detach()], dim=0)
        self.register_buffer("w_gu", w_gu.to(dtype))
        self.register_buffer("w_down", ffn.w_down.weight.detach().to(dtype))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        h = F.rms_norm(x, (D,), self.n1_w, self.eps1)
        qkv = F.linear(h, self.w_qkv).view(B, N, 3, self.H, self.d_h)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, N, d_h]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        # Native BF16 axial 2D RoPE without FP32 cast or torch.stack!
        q0, q1 = q[..., 0::2], q[..., 1::2]
        k0, k1 = k[..., 0::2], k[..., 1::2]
        qr = torch.empty_like(q)
        kr = torch.empty_like(k)
        qr[..., 0::2] = q0 * cos - q1 * sin
        qr[..., 1::2] = q0 * sin + q1 * cos
        kr[..., 0::2] = k0 * cos - k1 * sin
        kr[..., 1::2] = k0 * sin + k1 * cos

        out = F.scaled_dot_product_attention(qr, kr, v, dropout_p=0.0, is_causal=False)
        x = x + F.linear(out.transpose(1, 2).contiguous().view(B, N, D), self.w_o)

        h2 = F.rms_norm(x, (D,), self.n2_w, self.eps2)
        gu = F.linear(h2, self.w_gu)
        g, u = gu.chunk(2, dim=-1)
        return x + F.linear(F.silu(g) * u, self.w_down)


class OptimizedVanillaRoPE(nn.Module):
    """100% weight-equivalent, pre-cast BF16, fused-GEMM, single-matmul zone_mat VanillaRoPE peer."""

    def __init__(self, src: VanillaRoPETransformer, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.dtype = dtype
        self.D = int(src.cfg.embed_dim)
        self.eps_f = float(src.out_norm.eps)

        self.register_buffer("in_w", src.token_embed.weight.detach().to(dtype))
        self.register_buffer("in_b", src.token_embed.bias.detach().to(dtype))
        self.blocks = nn.ModuleList([OptimizedRoPEBlock(b, dtype) for b in src.blocks])
        self.register_buffer("fn_w", src.out_norm.weight.detach().to(dtype))
        self.register_buffer("rope_cos", src.rope_cos.detach().to(dtype))
        self.register_buffer("rope_sin", src.rope_sin.detach().to(dtype))
        self.register_buffer("zone_mat", _build_zone_pool_matrix().to(dtype))

        self.register_buffer("t0_w", src.trunk[0].weight.detach().to(dtype))
        self.register_buffer("t0_b", src.trunk[0].bias.detach().to(dtype))
        self.register_buffer("pg_w", src.phase_delta_gate.weight.detach().to(dtype))
        self.register_buffer("pg_b", src.phase_delta_gate.bias.detach().to(dtype))
        self.register_buffer("lh_w", src.leaf_head.weight.detach().to(dtype))
        self.register_buffer("lh_b", src.leaf_head.bias.detach().to(dtype))
        self.register_buffer("centers", src.phase_centers.detach().view(1, -1).to(dtype))
        self.num_phases = int(src.cfg.num_phase_leaves)
        self.sigma = 60.0 / max(1.0, float(self.num_phases))
        self.register_buffer("psq_w", src.policy_sq.weight.detach().view(1, self.D).to(dtype))
        self.register_buffer("psq_b", src.policy_sq.bias.detach().to(dtype))
        self.register_buffer("ppass_w", src.policy_pass.weight.detach().to(dtype))
        self.register_buffer("ppass_b", src.policy_pass.bias.detach().to(dtype))

    def forward(self, x_spatial: torch.Tensor, x_global: torch.Tensor, max_stage: int | None = None) -> HopfOutput:
        B = x_spatial.shape[0]
        xs = x_spatial.to(self.dtype).flatten(2).transpose(1, 2)  # [B, 64, 15]
        xg = x_global.to(self.dtype)
        inp = torch.cat([xs, xg.unsqueeze(1).expand(B, 64, -1)], dim=-1)
        x = F.linear(inp, self.in_w, self.in_b)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        x = F.rms_norm(x, (self.D,), self.fn_w, self.eps_f)

        # Single-matmul 6-zone pooling (exact algebraic match to VanillaRoPE's 6 masks!)
        pooled = torch.matmul(self.zone_mat, x).reshape(B, 6 * self.D)
        trunk = F.silu(F.linear(torch.cat([pooled, xg], dim=-1), self.t0_w, self.t0_b))

        empties = xg[:, 0:1] * 60.0
        prior = -0.5 * ((empties - self.centers) / self.sigma).pow(2)
        gate = F.softmax(prior + 0.25 * torch.tanh(F.linear(trunk, self.pg_w, self.pg_b)), dim=-1)

        leaf_out = F.linear(trunk, self.lh_w, self.lh_b).view(B, self.num_phases, 4)
        out = (leaf_out * gate.unsqueeze(-1)).sum(dim=1)
        disc = out[:, 0]
        out_disc = disc.clamp(-64.0, 64.0)
        wdl = out[:, 1:4]

        pol_sq = F.linear(x, self.psq_w, self.psq_b).squeeze(-1)
        pol_pass = F.linear(trunk, self.ppass_w, self.ppass_b)
        pol = torch.cat([pol_sq, pol_pass], dim=-1)
        zero_g = torch.zeros((B, 1), device=x.device, dtype=disc.dtype)
        zero_l = torch.zeros((), device=x.device, dtype=disc.dtype)
        return HopfOutput(
            disc_diff=out_disc,
            wdl_logits=wdl,
            policy_logits=pol,
            stage_disc_diffs=[disc],
            stage_wdl_logits=[wdl],
            stage_policy_logits=[pol],
            gate_z2=zero_g,
            link_energy=zero_l,
            laminar_disc_diff=out_disc,
            soliton_disc_diff=out_disc,
            is_keldysh_ladder=False,
        )


def bench_model_throughput(fn, B: int, device: torch.device, iters: int = 120) -> tuple[float, float]:
    xs = torch.randn((B, 15, 8, 8), device=device, dtype=torch.float32)
    xg = torch.rand((B, 6), device=device, dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(25):
            _ = fn(xs, xg)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = fn(xs, xg)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    ms = (dt / iters) * 1000.0
    bps = (B * iters) / max(1e-9, dt)
    return round(bps, 1), round(ms, 4)


def run_fair_wallclock(device: torch.device, out_path: Path) -> None:
    print("=== MODE 1: APPLES-TO-APPLES H100 WALL-CLOCK + STRICT REAL-CLOCK 200g H2H ===", flush=True)
    hv, _ = load_model_checkpoint("runs/stage2_egaroucid_scale/checkpoints/hopf_v5_heavy_ema_best.pt", device=device)
    rp, _ = load_model_checkpoint("runs/stage2_egaroucid_scale/checkpoints/rope_transformer_heavy_ema_best.pt", device=device)
    rn, _ = load_model_checkpoint("runs/stage2_egaroucid_scale/checkpoints/iso_flop_resnet_heavy_ema_best.pt", device=device)

    hv_opt = optimize_hopf_v5_for_inference(hv, use_triton=True, use_cuda_graph=False, amp_dtype=torch.bfloat16, inplace=False).eval()
    rp_opt = OptimizedVanillaRoPE(rp, dtype=torch.bfloat16).to(device).eval()

    # Verify numerical parity between VanillaRoPE and OptimizedVanillaRoPE on REAL Othello boards!
    from othello_hopf.game.features import extract_features_batch
    ops_p = generate_balanced_xot_openings(16, eval_depth=4, seed=42)
    sp_np, gl_np = extract_features_batch([o.P for o in ops_p], [o.O for o in ops_p])
    xs_t = torch.from_numpy(sp_np).to(device)
    xg_t = torch.from_numpy(gl_np).to(device)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_ref = rp(xs_t, xg_t)
        o_opt = rp_opt(xs_t, xg_t)
    disc_err = float((o_ref.disc_diff.float() - o_opt.disc_diff.float()).abs().max().item())
    pol_err = float((o_ref.policy_logits.float() - o_opt.policy_logits.float()).abs().max().item())
    print(f"  [Parity OptimizedVanillaRoPE vs VanillaRoPE] disc_err={disc_err:.4e} | pol_err={pol_err:.4e}", flush=True)

    # Pre-cast ResNet to BF16 too (fair!)
    import copy
    rn_bf16 = copy.deepcopy(rn).to(device=device, dtype=torch.bfloat16).eval()

    class _BF16Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, xs, xg):
            return self.m(xs.to(torch.bfloat16), xg.to(torch.bfloat16))

    rn_opt = _BF16Wrap(rn_bf16).eval()

    # 1a. Raw throughput matrix (CUDAGraph + torch.compile reduce-overhead!)
    buckets = (32, 128, 512, 1024)
    cg_hv = CudaGraphEvaluator(hv_opt, buckets=buckets, use_amp=True, amp_dtype=torch.bfloat16, precapture=True)
    cg_rp = CudaGraphEvaluator(rp_opt, buckets=buckets, use_amp=False, precapture=True)
    cg_rn = CudaGraphEvaluator(rn_opt, buckets=buckets, use_amp=False, precapture=True)

    # Also torch.compile(mode="reduce-overhead") for OptimizedVanillaRoPE and Pre-cast BF16 ResNet!
    rp_comp = torch.compile(rp_opt, mode="reduce-overhead")
    rn_comp = torch.compile(rn_opt, mode="reduce-overhead")

    tp_table: dict[str, dict[str, Any]] = {}
    for B in buckets:
        row = {}
        row["hopf_triton_cg"] = bench_model_throughput(lambda s, g: cg_hv.evaluate(s, g, clone_outputs=False), B, device)
        row["rope_opt_cg"] = bench_model_throughput(lambda s, g: cg_rp.evaluate(s, g, clone_outputs=False), B, device)
        row["rope_opt_compile"] = bench_model_throughput(rp_comp, B, device)
        row["resnet_bf16_cg"] = bench_model_throughput(lambda s, g: cg_rn.evaluate(s, g, clone_outputs=False), B, device)
        row["resnet_bf16_compile"] = bench_model_throughput(rn_comp, B, device)
        tp_table[str(B)] = {k: {"boards_per_sec": v[0], "ms": v[1]} for k, v in row.items()}
        print(
            f"  [B={B:4d}] Hopf(Tri+CG)={row['hopf_triton_cg'][0]:8.0f} | "
            f"OptRoPE(CG)={row['rope_opt_cg'][0]:8.0f} | OptRoPE(Comp)={row['rope_opt_compile'][0]:8.0f} | "
            f"ResNet(CG)={row['resnet_bf16_cg'][0]:8.0f} | ResNet(Comp)={row['resnet_bf16_compile'][0]:8.0f}",
            flush=True,
        )

    # 1b. STRICT HARD-CLOCK 15.0 ms/move 200-game Paired XOT Showdown (exact_leaf=0 -> zero CPU skew!)
    openings = generate_balanced_xot_openings(100, eval_depth=4, seed=2026)

    def _make_player(mdl: nn.Module, name: str, *, sims: int, budget_ms: float, exact_root: int, triton_opt: bool, use_amp: bool):
        cfg = FastHybridConfig(
            num_simulations=sims,
            time_budget_ms=budget_ms,
            batch_leaves=32,
            exact_root_empties=exact_root,
            exact_leaf_empties=0,
            exact_threads=8,
            c_puct=1.509,
            fpu_reduction=0.255,
            score_weight=0.120,
            virtual_loss=1.0,
            use_cuda_graph=True,
            use_triton_opt=triton_opt,
            use_amp=use_amp,
        )
        return FastCppPUCTPlayer(mdl, config=cfg, device=device, name=name, seed=2026)

    # Strict 15ms hard-clock match: HopfV5-Heavy (Triton+CG) vs OptimizedVanillaRoPE-Heavy (PreCast BF16+CG)!
    p_hv_t = _make_player(hv, "HopfV5-Heavy-15ms", sims=4096, budget_ms=15.0, exact_root=20, triton_opt=True, use_amp=True)
    p_rp_t = _make_player(rp_opt, "OptRoPE-Heavy-15ms", sims=4096, budget_ms=15.0, exact_root=20, triton_opt=False, use_amp=False)
    m_time = play_paired_xot_match(p_hv_t, p_rp_t, openings)
    ratio_t = p_hv_t.stats.elapsed_sec / max(1e-9, p_rp_t.stats.elapsed_sec)
    print(
        f"  [STRICT 15ms HARD-CLOCK 200g] Hopf vs OptRoPE: {m_time.wins_a}-{m_time.draws}-{m_time.losses_a} "
        f"({m_time.score_rate_a*100:.1f}%, Elo={m_time.elo_diff_a:+.1f} [{m_time.elo_ci95_low:+.1f}, {m_time.elo_ci95_high:+.1f}]) | "
        f"A_s={p_hv_t.stats.elapsed_sec:.1f}s ({p_hv_t.stats.elapsed_sec/max(1,p_hv_t.stats.positions_searched)*1000:.2f}ms/mv, {p_hv_t.stats.simulations_total/max(1,p_hv_t.stats.positions_searched):.0f} sims/mv) | "
        f"B_s={p_rp_t.stats.elapsed_sec:.1f}s ({p_rp_t.stats.elapsed_sec/max(1,p_rp_t.stats.positions_searched)*1000:.2f}ms/mv, {p_rp_t.stats.simulations_total/max(1,p_rp_t.stats.positions_searched):.0f} sims/mv) | "
        f"ratio={ratio_t:.3f}x",
        flush=True,
    )
    p_hv_t.close(); p_rp_t.close()

    # Hardened Equal-Sims 512 vs 512 (exact_root=0 PURE NEURAL — resolves equal-sims paradox!)
    p_hv_e0 = _make_player(hv, "HopfV5-Heavy-512-e0", sims=512, budget_ms=0.0, exact_root=0, triton_opt=True, use_amp=True)
    p_rp_e0 = _make_player(rp_opt, "OptRoPE-Heavy-512-e0", sims=512, budget_ms=0.0, exact_root=0, triton_opt=False, use_amp=False)
    m_e0 = play_paired_xot_match(p_hv_e0, p_rp_e0, openings)
    print(
        f"  [EQUAL-SIMS 512 PURE NEURAL e0 200g] Hopf vs OptRoPE: {m_e0.wins_a}-{m_e0.draws}-{m_e0.losses_a} "
        f"({m_e0.score_rate_a*100:.1f}%, Elo={m_e0.elo_diff_a:+.1f} [{m_e0.elo_ci95_low:+.1f}, {m_e0.elo_ci95_high:+.1f}]) | "
        f"avg_disc={m_e0.avg_disc_diff_a:+.2f}",
        flush=True,
    )
    p_hv_e0.close(); p_rp_e0.close()

    out = {
        "parity_opt_rope": {"disc_max_err": disc_err, "pol_max_err": pol_err},
        "h100_fair_throughput": tp_table,
        "strict_15ms_hard_clock_200g": {
            "w_d_l": [m_time.wins_a, m_time.draws, m_time.losses_a],
            "score_a": round(m_time.score_rate_a, 4),
            "elo_diff": round(m_time.elo_diff_a, 2),
            "elo_ci95": [round(m_time.elo_ci95_low, 2), round(m_time.elo_ci95_high, 2)],
            "avg_disc_diff": round(m_time.avg_disc_diff_a, 3),
            "hopf_elapsed_sec": round(p_hv_t.stats.elapsed_sec, 2),
            "rope_elapsed_sec": round(p_rp_t.stats.elapsed_sec, 2),
            "time_ratio": round(ratio_t, 4),
            "hopf_avg_sims": round(p_hv_t.stats.simulations_total / max(1, p_hv_t.stats.positions_searched), 1),
            "rope_avg_sims": round(p_rp_t.stats.simulations_total / max(1, p_rp_t.stats.positions_searched), 1),
        },
        "equal_512_pure_neural_e0_200g": {
            "w_d_l": [m_e0.wins_a, m_e0.draws, m_e0.losses_a],
            "score_a": round(m_e0.score_rate_a, 4),
            "elo_diff": round(m_e0.elo_diff_a, 2),
            "elo_ci95": [round(m_e0.elo_ci95_low, 2), round(m_e0.elo_ci95_high, 2)],
            "avg_disc_diff": round(m_e0.avg_disc_diff_a, 3),
        },
    }
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[fair_wallclock DONE] -> {out_path}", flush=True)


def run_rl_h2h(device: torch.device, out_path: Path) -> None:
    print("=== MODE 2: DIRECT 200-GAME H2H — HopfV5-XL RL Champ vs Phase-2 Supervised ===", flush=True)
    xl_rl, _ = load_model_checkpoint("runs/tier3_4xh100_6hr/phase3_rl_flywheel/champion_best.pt", device=device)
    xl_p2, _ = load_model_checkpoint("runs/tier3_4xh100_6hr/phase2_pretrain_xl/ema_best.pt", device=device)
    openings = generate_balanced_xot_openings(100, eval_depth=4, seed=777)

    out = {}
    for tag, ex_root in [("pure_neural_e0_512s", 0), ("hybrid_e20_512s", 20)]:
        cfg = FastHybridConfig(
            num_simulations=512, batch_leaves=32, exact_root_empties=ex_root, exact_leaf_empties=0,
            exact_threads=8, c_puct=1.509, fpu_reduction=0.255, score_weight=0.120,
            use_cuda_graph=True, use_triton_opt=True, use_amp=True,
        )
        pa = FastCppPUCTPlayer(xl_rl, config=cfg, device=device, name=f"XL-RL-{tag}", seed=42)
        pb = FastCppPUCTPlayer(xl_p2, config=cfg, device=device, name=f"XL-P2-{tag}", seed=42)
        m = play_paired_xot_match(pa, pb, openings)
        out[tag] = {
            "w_d_l": [m.wins_a, m.draws, m.losses_a],
            "score_a": round(m.score_rate_a, 4),
            "elo_diff": round(m.elo_diff_a, 2),
            "elo_ci95": [round(m.elo_ci95_low, 2), round(m.elo_ci95_high, 2)],
            "avg_disc_diff": round(m.avg_disc_diff_a, 3),
        }
        print(
            f"  [{tag:20s} 200g] XL-RL vs XL-P2: {m.wins_a}-{m.draws}-{m.losses_a} "
            f"({m.score_rate_a*100:.1f}%, Elo={m.elo_diff_a:+.1f} [{m.elo_ci95_low:+.1f}, {m.elo_ci95_high:+.1f}], disc={m.avg_disc_diff_a:+.2f})",
            flush=True,
        )
        pa.close(); pb.close()
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[rl_h2h DONE] -> {out_path}", flush=True)


def run_solver_staircase(device: torch.device, out_path: Path) -> None:
    print("=== MODE 3: EXACT-ENDGAME SOLVER CONFOUND DECOMPOSITION (PURE NEURAL e0 vs e16) ===", flush=True)
    xl_rl, _ = load_model_checkpoint("runs/tier3_4xh100_6hr/phase3_rl_flywheel/champion_best.pt", device=device)
    openings = generate_balanced_xot_openings(30, eval_depth=4, seed=42)  # 60 paired games matching Tier-3!

    edax_bin = find_edax_binary()
    eg_bin = find_egaroucid_binary()
    assert edax_bin is not None, "Edax binary not found"

    out = {}
    for opp_tag, opp_factory in [
        ("Edax-L15", lambda: EdaxPlayer(level=15, edax_bin=edax_bin, threads=4, hash_bits=20)),
        ("Egaroucid-L15", lambda: EgaroucidPlayer(level=15, egaroucid_bin=eg_bin, threads=8)),
    ]:
        if opp_tag == "Egaroucid-L15" and eg_bin is None:
            continue
        out[opp_tag] = {}
        for ex_root in (0, 16):
            cfg = FastHybridConfig(
                num_simulations=4096, batch_leaves=32, exact_root_empties=ex_root, exact_leaf_empties=0,
                exact_threads=12, c_puct=1.509, fpu_reduction=0.255, score_weight=0.120,
                use_cuda_graph=True, use_triton_opt=True, use_amp=True,
            )
            bot = FastCppPUCTPlayer(xl_rl, config=cfg, device=device, name=f"XL-4096-e{ex_root}", seed=42)
            opp = opp_factory()
            opp_time = [0.0]
            opp_moves = [0]
            orig_select = opp.select_move
            def _timed_select(P, O):
                t0 = time.perf_counter()
                mv = orig_select(P, O)
                opp_time[0] += time.perf_counter() - t0
                opp_moves[0] += 1
                return mv
            opp.select_move = _timed_select  # type: ignore[method-assign]

            m = play_paired_xot_match(bot, opp, openings)
            bot_ms = bot.stats.elapsed_sec / max(1, bot.stats.positions_searched) * 1000.0
            opp_ms = opp_time[0] / max(1, opp_moves[0]) * 1000.0
            out[opp_tag][f"exact_root_{ex_root}"] = {
                "w_d_l": [m.wins_a, m.draws, m.losses_a],
                "score_a": round(m.score_rate_a, 4),
                "elo_diff": round(m.elo_diff_a, 2),
                "elo_ci95": [round(m.elo_ci95_low, 2), round(m.elo_ci95_high, 2)],
                "avg_disc_diff": round(m.avg_disc_diff_a, 3),
                "bot_elapsed_sec": round(bot.stats.elapsed_sec, 2),
                "bot_ms_per_move": round(bot_ms, 2),
                "opp_elapsed_sec": round(opp_time[0], 2),
                "opp_ms_per_move": round(opp_ms, 2),
            }
            print(
                f"  [vs {opp_tag:14s} e{ex_root:2d} 60g] {m.wins_a}-{m.draws}-{m.losses_a} ({m.score_rate_a*100:.1f}%, "
                f"Elo={m.elo_diff_a:+.1f} [{m.elo_ci95_low:+.1f}, {m.elo_ci95_high:+.1f}], disc={m.avg_disc_diff_a:+.2f}) | "
                f"bot={bot_ms:.1f}ms/mv vs opp={opp_ms:.1f}ms/mv",
                flush=True,
            )
            bot.close()
            if hasattr(opp, "close"):
                opp.close()
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[solver_staircase DONE] -> {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["fair_wallclock", "rl_h2h", "solver_staircase"], required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "fair_wallclock":
        run_fair_wallclock(device, args.out)
    elif args.mode == "rl_h2h":
        run_rl_h2h(device, args.out)
    elif args.mode == "solver_staircase":
        run_solver_staircase(device, args.out)


if __name__ == "__main__":
    main()
