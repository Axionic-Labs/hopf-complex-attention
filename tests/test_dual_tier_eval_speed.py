"""Tests & Live RTX 4050 Latency Benchmark for Dual-Tier `Fast Frontier` + `Heavy Tactical` SVoI-F_BV."""

from __future__ import annotations

import random
import time

import numpy as np
import pytest
import torch

from othello_hopf.game import bitboard as bb
from othello_hopf.game.features import extract_features_batch
from othello_hopf.models.hopf_v6_meta import (
    build_hopf_v6_meta_othello_champ,
    build_hopf_v6_meta_othello_fast,
    build_hopf_v6_meta_othello_small,
)
from othello_hopf.search.championship_othello import ChampionshipOthelloConfig
from othello_hopf.search.svoi_meta_search import (
    SVoIMetaConfig,
    SVoIMetaOthelloPlayer,
    SVoIMetaSearchStats,
)


def _sample_midgame_boards(n: int, empties_target: int = 34, seed: int = 2026) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    boards: list[tuple[int, int]] = []
    for _ in range(n * 20):
        P, O = bb.INITIAL_P, bb.INITIAL_O
        while 64 - bb.popcount(P | O) > empties_target:
            ml = bb.legal_moves_list(P, O)
            if not ml:
                if bb.legal_moves(O, P) == 0:
                    break
                P, O = O, P
                continue
            P, O = bb.apply_move(P, O, rng.choice(ml))
        emp = 64 - bb.popcount(P | O)
        if emp == empties_target and len(bb.legal_moves_list(P, O)) >= 4:
            boards.append((P, O))
            if len(boards) >= n:
                return boards
    raise RuntimeError(f"Could not generate {n} midgame boards at {empties_target} empties")


def test_hopf_v6_meta_othello_fast_params_shapes_and_d4_equivariance() -> None:
    """Verify `build_hopf_v6_meta_othello_fast` param budget (<450K), shapes & exact D4 equivariance (<1e-4)."""
    model = build_hopf_v6_meta_othello_fast(use_flash_ctc=False).eval()
    c = model.cfg
    assert c.complex_dim == 48
    assert c.num_blocks == 4
    assert c.num_heads == 6
    assert c.complex_dim // c.num_heads == 8  # TensorCore 2*d_h == 16 for Flash-CTC!
    assert c.ffn_mult == pytest.approx(2.5)
    assert c.stem_ray_channels == 6
    assert c.head_hidden == 64
    assert c.num_phase_leaves == 30

    total_params = sum(p.numel() for p in model.parameters())
    backbone_params = sum(p.numel() for p in model.backbone.parameters())
    leaf_params = sum(p.numel() for p in model.backbone.head.leaf_head.parameters())
    active_params = total_params - int(leaf_params * (c.num_phase_leaves - 1) / c.num_phase_leaves)
    assert 250_000 <= active_params <= 450_000, f"Unexpected active params: {active_params}"
    assert total_params < 650_000, f"Fast model stored total params {total_params} too large"

    boards = _sample_midgame_boards(3, empties_target=36, seed=101)
    ps = np.array([b[0] for b in boards], dtype=np.uint64)
    os_ = np.array([b[1] for b in boards], dtype=np.uint64)
    sp0, gl0 = extract_features_batch(ps, os_)

    with torch.no_grad():
        out0 = model(torch.from_numpy(sp0), torch.from_numpy(gl0), deliberation_steps=1)

    B = len(boards)
    assert out0.value_mean.shape == (B,)
    assert out0.value_std.shape == (B,)
    assert torch.all(out0.value_std > 0.0)
    assert out0.wdl_logits.shape == (B, 3)
    assert out0.policy_logits.shape == (B, 65)
    assert out0.opp_policy_logits.shape == (B, 65)
    assert out0.disc_dist_logits is not None and out0.disc_dist_logits.shape == (B, 129)
    assert out0.phase_weights is not None and out0.phase_weights.shape == (B, 30)
    assert out0.mid_value_mean is not None and out0.mid_value_mean.shape == (B,)
    assert out0.mid_policy_logits is not None and out0.mid_policy_logits.shape == (B, 65)

    # Exact D4 equivariance across all 8 symmetries (s = 0..7)
    max_val_err = 0.0
    max_std_err = 0.0
    max_wdl_err = 0.0
    max_pol_err = 0.0
    max_mid_pol_err = 0.0

    for sym in range(8):
        p_t = np.array([bb.transform_bitboard(b[0], sym) for b in boards], dtype=np.uint64)
        o_t = np.array([bb.transform_bitboard(b[1], sym) for b in boards], dtype=np.uint64)
        sp_t, gl_t = extract_features_batch(p_t, o_t)
        with torch.no_grad():
            out_t = model(torch.from_numpy(sp_t), torch.from_numpy(gl_t), deliberation_steps=1)

        max_val_err = max(max_val_err, float((out_t.value_mean - out0.value_mean).abs().max().item()))
        max_std_err = max(max_std_err, float((out_t.value_std - out0.value_std).abs().max().item()))
        max_wdl_err = max(max_wdl_err, float((out_t.wdl_logits - out0.wdl_logits).abs().max().item()))

        # Expected transformed policy: pol_t[d4_map[sym][sq]] == pol0[sq]
        fwd = bb.D4_MAP[sym]
        exp_pol = torch.empty_like(out0.policy_logits)
        exp_mid = torch.empty_like(out0.mid_policy_logits)
        for sq in range(64):
            exp_pol[:, fwd[sq]] = out0.policy_logits[:, sq]
            exp_mid[:, fwd[sq]] = out0.mid_policy_logits[:, sq]
        exp_pol[:, 64] = out0.policy_logits[:, 64]
        exp_mid[:, 64] = out0.mid_policy_logits[:, 64]

        max_pol_err = max(max_pol_err, float((out_t.policy_logits - exp_pol).abs().max().item()))
        max_mid_pol_err = max(max_mid_pol_err, float((out_t.mid_policy_logits - exp_mid).abs().max().item()))

    assert max_val_err < 1e-4, f"D4 value err {max_val_err:.2e} >= 1e-4"
    assert max_std_err < 1e-4, f"D4 std err {max_std_err:.2e} >= 1e-4"
    assert max_wdl_err < 1e-4, f"D4 WDL err {max_wdl_err:.2e} >= 1e-4"
    assert max_pol_err < 1e-4, f"D4 policy err {max_pol_err:.2e} >= 1e-4"
    assert max_mid_pol_err < 1e-4, f"D4 mid-policy err {max_mid_pol_err:.2e} >= 1e-4"
    print(
        f"\n[HopfV6-Meta-Fast] active={active_params:,} | total_stored={total_params:,} "
        f"(backbone={backbone_params:,}) | D4 max errs: val={max_val_err:.2e}, "
        f"pol={max_pol_err:.2e}, mid_pol={max_mid_pol_err:.2e}"
    )


def test_dual_tier_svoi_player_cpu_telemetry_and_defaults() -> None:
    """Verify updated defaults (`batch_leaves=64`, `exact_leaf_empties=10`) & Dual-Tier CPU search."""
    assert SVoIMetaConfig().batch_leaves == 64
    assert SVoIMetaConfig().exact_leaf_empties == 10
    assert ChampionshipOthelloConfig().batch_leaves == 64
    assert ChampionshipOthelloConfig().exact_leaf_empties == 10

    fast_m = build_hopf_v6_meta_othello_small().eval()
    heavy_m = build_hopf_v6_meta_othello_fast().eval()
    boards = _sample_midgame_boards(2, empties_target=38, seed=202)

    for use_cpp in (True, False):
        cfg = SVoIMetaConfig(
            num_simulations=48,
            min_simulations=16,
            batch_leaves=16,
            exact_root_empties=8,
            wdl_root_empties=8,
            exact_leaf_empties=12,  # deliberately >10 to verify internal cap to 10!
            voi_stop_thresh=0.0,
            dual_tier_escalate_std=2.8,
            dual_tier_critical_margin=6.0,
            dual_tier_root_heavy=True,
            dual_tier_max_escalate_frac=0.25,
            use_cpp_tree=use_cpp,
            use_amp=False,
            use_cuda_graph=False,
        )
        with SVoIMetaOthelloPlayer(
            model=heavy_m,
            fast_model=fast_m,
            config=cfg,
            device="cpu",
            seed=42,
        ) as player:
            assert isinstance(player.stats, SVoIMetaSearchStats)
            assert player._eff_exact_leaf_empties == 10
            for P, O in boards:
                res = player.search(P, O)
                lm = bb.legal_moves(P, O)
                assert 0 <= res.best_move < 64 and ((lm >> res.best_move) & 1) == 1

            st_dict = player.stats.to_dict()
            assert player.stats.fast_evals > 0
            assert player.stats.heavy_escalations > 0
            assert 0.0 < player.stats.escalation_rate <= 0.35, (
                f"use_cpp={use_cpp} escalation_rate={player.stats.escalation_rate:.3f} out of (0, 0.35]"
            )
            assert st_dict["fast_evals"] == player.stats.fast_evals
            assert st_dict["heavy_escalations"] == player.stats.heavy_escalations
            assert st_dict["escalation_rate"] == pytest.approx(player.stats.escalation_rate, abs=1e-3)


def test_strict_base_time_ms_clock_adherence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `SVoIMetaOthelloPlayer` respects `base_time_ms` across moves including WDL overhead."""
    fast_m = build_hopf_v6_meta_othello_small().eval()
    heavy_m = build_hopf_v6_meta_othello_small().eval()

    # Mock a 15ms WDL fallback to prove WDL overhead is properly accounted in the time bank!
    def _slow_wdl_loss(P: int, O: int, num_threads: int = 1, time_cap_ms: float = 50.0) -> tuple[int, int, int]:
        time.sleep(0.015)
        ml = bb.legal_moves_list(P, O)
        return ml[0], -1, 100

    monkeypatch.setattr(bb, "solve_wdl_best_move", _slow_wdl_loss, raising=False)

    boards = _sample_midgame_boards(6, empties_target=25, seed=303)
    base_ms = 50.0
    cfg = SVoIMetaConfig(
        num_simulations=4096,  # huge budget so ONLY the clock stops each move!
        min_simulations=8,
        batch_leaves=8,
        exact_root_empties=8,
        wdl_root_empties=27,
        exact_leaf_empties=8,
        wdl_time_cap_ms=150.0,
        base_time_ms=base_ms,
        voi_stop_thresh=0.0,
        use_cpp_tree=True,
        use_amp=False,
        use_cuda_graph=False,
    )
    with SVoIMetaOthelloPlayer(
        model=heavy_m,
        fast_model=fast_m,
        config=cfg,
        device="cpu",
        seed=99,
    ) as player:
        # Warmup 1 move (not timed)
        player.search(boards[0][0], boards[0][1])
        player.new_episode()
        player.stats.total_elapsed_sec = 0.0
        player.stats.positions_searched = 0

        t0 = time.perf_counter()
        for P, O in boards:
            res = player.search(P, O)
            assert ((bb.legal_moves(P, O) >> res.best_move) & 1) == 1
        avg_ms = 1000.0 * (time.perf_counter() - t0) / float(len(boards))

    # Strict adherence: average ms/move stays bounded <= base_time_ms (+small OS sleep jitter) despite num_simulations=4096 & WDL fallback!
    assert avg_ms <= base_ms * 1.15, (
        f"Clock overrun: avg_ms={avg_ms:.1f} ms/move vs base_time_ms={base_ms:.1f} ms"
    )
    print(f"\n[Clock Adherence] base={base_ms:.1f} ms | observed avg={avg_ms:.1f} ms/move")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for RTX 4050 speed benchmark")
def test_dual_tier_rtx4050_cuda_speedup_at_b64() -> None:
    """Measure real CUDA `ms/sim` speedup of Dual-Tier (`Fast + Champ 5.45M`) vs `Champ-only` at `B=64`."""
    device = torch.device("cuda")
    heavy_m = build_hopf_v6_meta_othello_champ(use_flash_ctc=False).to(device).eval()
    fast_m = build_hopf_v6_meta_othello_fast(use_flash_ctc=False).to(device).eval()

    boards = _sample_midgame_boards(4, empties_target=36, seed=404)
    common_kw = dict(
        num_simulations=512,
        min_simulations=32,
        batch_leaves=64,
        exact_root_empties=10,
        wdl_root_empties=10,
        exact_leaf_empties=10,
        voi_stop_thresh=0.0,  # disable VoI early-stop so both execute identical sim counts!
        use_cpp_tree=True,
        use_amp=True,
        use_cuda_graph=True,
        use_triton_opt=True,
    )

    # 1. Champ-Only (5.45M) Baseline at B=64 + CUDAGraph
    p_champ = SVoIMetaOthelloPlayer(
        model=heavy_m,
        config=SVoIMetaConfig(**common_kw),
        device=device,
        seed=1,
    )
    # 2. Dual-Tier (Fast ~370K + Champ 5.45M, max 25% heavy escalation) at B=64 + Dual CUDAGraph
    p_dual = SVoIMetaOthelloPlayer(
        model=heavy_m,
        fast_model=fast_m,
        config=SVoIMetaConfig(
            **common_kw,
            dual_tier_escalate_std=2.8,
            dual_tier_critical_margin=6.0,
            dual_tier_root_heavy=True,
            dual_tier_max_escalate_frac=0.25,
        ),
        device=device,
        seed=1,
    )

    try:
        # Warmup graphs cleanly before timing
        p_champ.search(boards[0][0], boards[0][1])
        p_dual.search(boards[0][0], boards[0][1])
        p_champ.clear_tt()
        p_dual.clear_tt()
        # Reset counters after warmup
        p_champ.stats.simulations_total = 0
        p_dual.stats.simulations_total = 0
        assert p_dual._dual_tier_eval is not None
        p_dual._dual_tier_eval.fast_evals = 0
        p_dual._dual_tier_eval.heavy_escalations = 0
        p_dual._dual_tier_eval.total_evals = 0

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for P, O in boards:
            r = p_champ.search(P, O)
            assert ((bb.legal_moves(P, O) >> r.best_move) & 1) == 1
        torch.cuda.synchronize()
        dt_champ = time.perf_counter() - t0
        sims_champ = max(1, p_champ.stats.simulations_total)

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        for P, O in boards:
            r = p_dual.search(P, O)
            assert ((bb.legal_moves(P, O) >> r.best_move) & 1) == 1
        torch.cuda.synchronize()
        dt_dual = time.perf_counter() - t1
        sims_dual = max(1, p_dual.stats.simulations_total)

        ms_per_sim_champ = 1000.0 * dt_champ / float(sims_champ)
        ms_per_sim_dual = 1000.0 * dt_dual / float(sims_dual)
        speedup = ms_per_sim_champ / max(1e-9, ms_per_sim_dual)

        assert p_dual.stats.fast_evals > 0
        assert p_dual.stats.heavy_escalations > 0
        assert 0.0 < p_dual.stats.escalation_rate <= 0.35
        assert speedup > 1.35, (
            f"Expected meaningful Dual-Tier speedup over Champ-only at B=64, got {speedup:.2f}x "
            f"(champ={ms_per_sim_champ:.3f} ms/sim vs dual={ms_per_sim_dual:.3f} ms/sim)"
        )
        print(
            f"\n[RTX 4050 Dual-Tier vs Champ-Only @ B=64, 512 sims]\n"
            f"  Champ-Only (5.45M):        {ms_per_sim_champ:.3f} ms/sim ({1000.0/ms_per_sim_champ:,.0f} sims/s) | "
            f"{1000.0*dt_champ/len(boards):.1f} ms/mv\n"
            f"  Dual-Tier (Fast + Champ):  {ms_per_sim_dual:.3f} ms/sim ({1000.0/ms_per_sim_dual:,.0f} sims/s) | "
            f"{1000.0*dt_dual/len(boards):.1f} ms/mv | speedup={speedup:.2f}x\n"
            f"  Telemetry: fast_evals={p_dual.stats.fast_evals}, heavy_escalations={p_dual.stats.heavy_escalations}, "
            f"escalation_rate={100.0*p_dual.stats.escalation_rate:.1f}%"
        )
    finally:
        p_champ.close()
        p_dual.close()
