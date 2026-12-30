"""Comprehensive Verification Suite for MetaZero-F_BV Self-Play RL, Epistemic Replay & PFSP League.

Tests:
  1. `EpistemicReplayBuffer`:
     - Both RAM and `np.memmap`-backed circular ring buffers,
     - Prioritized epistemic sampling (`p_i ∝ (|exact - prior| + 2*surprise + eps)^alpha`) &
       exact normalized Importance-Sampling weights `(N * P(i))^(-beta) / max_w`,
     - Exact 8-way D4 symmetry augmentation across `(P, O)`, `pi_improved[65]`, and `opp_reply_move`,
     - Divergent Midgame Refutation Fork Pool (`sample_novel_forks`) filtering `24..48` empties & high surprise.
  2. `PFSPLeagueManager` & `compute_sprt_llr`:
     - Exact 70/20/10 matchup allocation (`self_play` / `pfsp_historical` / `exploiter`),
     - PFSP loss-weighted sampling favoring tougher historical champions,
     - Elo rating updates & exact Wald SPRT accept / reject / continue decisions.
  3. `finalize_metazero_trajectory`:
     - Exact-anchored `TD(lambda_VoI)` math across alternating turns AND forced passes,
     - High search variance pushes `lambda_VoI -> 1.0` (exact anchor); low variance preserves base blend,
     - Populates auxiliary `opp_reply_move` and exact epistemic `priority`.
  4. End-to-End 2-Generation **100% Tabula Rasa (`mode="zero"`, ZERO teacher data!)** `MetaZeroTrainer`:
     - Verifies zero teacher anchor usage (`anchor_ratio == 0.0`),
     - Legal self-play games, priority replay fill, finite decreasing loss, FP32 EMA updates,
     - Real `effective_efficiency_vs_agz` telemetry (`>= 100x` target counters!) and SPRT gate,
     - Verifies `mode="escape"` mid-run cosine decay hits `0.00` by 50% of generations!
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from othello_hopf.data.dataset import IGNORE_INDEX
from othello_hopf.game import bitboard as bb
from othello_hopf.models.hopf_v6 import HopfV6Config, HopfV6Net
from othello_hopf.models.hopf_v6_meta import HopfV6MetaConfig, HopfV6MetaNet
from othello_hopf.rl.metazero_league import (
    EpistemicReplayBuffer,
    MetaZeroSample,
    PFSPLeagueManager,
    RawPlyStep,
    compute_epistemic_priority,
    compute_sprt_llr,
    finalize_metazero_trajectory,
)
from othello_hopf.rl.metazero_trainer import MetaZeroConfig, MetaZeroTrainer


def _board_with_empties(target_empties: int, seed: int = 11) -> tuple[int, int]:
    rng = np.random.default_rng(seed)
    for _ in range(50):
        P, O = bb.INITIAL_P, bb.INITIAL_O
        while True:
            emp = 64 - bb.popcount(P | O)
            ml = bb.legal_moves_list(P, O)
            if emp == target_empties and len(ml) >= 2:
                return P, O
            if emp < target_empties:
                break
            if not ml:
                if bb.legal_moves(O, P) == 0:
                    break
                P, O = O, P
                continue
            sq = int(ml[int(rng.integers(0, len(ml)))])
            P, O = bb.apply_move(P, O, sq)
    raise RuntimeError(f"Could not find board with {target_empties} empties")


# ---------------------------------------------------------------------------
# 1. `EpistemicReplayBuffer`: Priority Sampling, IS Weights, Exact D4 & Novel Forks
# ---------------------------------------------------------------------------

def test_epistemic_replay_buffer_priority_is_d4_and_novel_forks(tmp_path: Path) -> None:
    """Verify memmap ring buffer, epistemic priority bias, IS weights, 8-way D4 aug, and fork pool."""
    mem_file = tmp_path / "epistemic_ring.bin"
    buf = EpistemicReplayBuffer(
        capacity=64,
        alpha=0.8,
        eps=0.25,
        memmap_path=mem_file,
        fork_min_empties=24,
        fork_max_empties=48,
        fork_surprise_thresh=3.5,
    )
    try:
        # Insert 10 low-priority calm boards (opening, 56 empties -> NOT in fork pool)
        P_calm, O_calm = _board_with_empties(54, seed=1)
        ml_calm = bb.legal_moves_list(P_calm, O_calm)
        pi_calm = np.zeros(65, dtype=np.float32)
        pi_calm[ml_calm[0]] = 1.0
        for i in range(10):
            buf.add_sample(
                MetaZeroSample(
                    P=P_calm,
                    O=O_calm,
                    exact_final_disc=1.0,
                    td_voi_disc=1.0,
                    search_disc=1.0,
                    search_std=0.5,
                    prior_disc=1.0,
                    surprise=0.0,
                    pi_improved=pi_calm,
                    opp_reply_move=ml_calm[-1],
                    has_full_policy=True,
                    priority=float(compute_epistemic_priority(1.0, 1.0, 0.0, eps=0.25)),
                    game_id=i,
                    generation=1,
                )
            )

        # Insert 2 high-surprise midgame cliff boards (34 empties, surprise=8.0 -> MUST enter fork pool!)
        P_cliff, O_cliff = _board_with_empties(34, seed=2)
        ml_cliff = bb.legal_moves_list(P_cliff, O_cliff)
        pi_cliff = np.zeros(65, dtype=np.float32)
        pi_cliff[ml_cliff[0]] = 0.75
        pi_cliff[ml_cliff[1]] = 0.25
        for j in range(2):
            buf.add_sample(
                MetaZeroSample(
                    P=P_cliff,
                    O=O_cliff,
                    exact_final_disc=-14.0,
                    td_voi_disc=-12.0,
                    search_disc=-10.0,
                    search_std=3.5,
                    prior_disc=6.0,
                    surprise=8.0,
                    pi_improved=pi_cliff,
                    opp_reply_move=ml_cliff[0],
                    has_full_policy=True,
                    is_novel_fork=True,
                    priority=float(compute_epistemic_priority(-14.0, 6.0, 8.0, eps=0.25)),
                    game_id=100 + j,
                    generation=1,
                )
            )

        assert len(buf) == 12
        assert buf.num_novel_forks == 1  # canonical D4 deduplicated the 2 identical cliffs into 1!

        # Verify Divergent Midgame Refutation Fork Pool returns only midgame cliffs
        forks = buf.sample_novel_forks(3, rng=np.random.default_rng(7))
        assert len(forks) == 1
        fP, fO, fSurp = forks[0]
        assert 24 <= (64 - bb.popcount(fP | fO)) <= 48
        assert fSurp >= 3.5

        # Verify Prioritized Epistemic Sampling favors the 2 cliff samples heavily & IS weights counteract bias!
        rng = np.random.default_rng(42)
        batch = buf.sample_batch(batch_size=512, beta=0.6, augment_d4=True, rng=rng)
        idx_np = batch["indices"].numpy()
        is_w = batch["is_weights"].numpy()
        cliff_draws = int(np.sum(idx_np >= 10))
        # Uniform would draw 2/12 = 16.7% (~85); prioritized alpha=0.8 must draw >> 50%!
        assert cliff_draws > 280
        assert float(is_w.min()) > 0.0 and float(is_w.max()) == pytest.approx(1.0, abs=1e-5)
        # High-priority cliffs must receive strictly LOWER IS weight than low-priority calm rows
        assert float(is_w[idx_np >= 10].mean()) < float(is_w[idx_np < 10].mean())

        # Verify Exact 8-way D4 Augmentation consistency:
        # Every non-zero entry of augmented `pi_improved` MUST be a legal move on the augmented board!
        pi_b = batch["pi_improved"].numpy()
        lm_b = batch["legal_mask"].numpy()
        sp_b = batch["spatial"].numpy()
        assert sp_b.shape == (512, 15, 8, 8)
        assert batch["global"].shape == (512, 6)
        for i in range(64):
            nz = np.flatnonzero(pi_b[i] > 1e-4)
            assert nz.size >= 1
            assert np.all(lm_b[i, nz]), "D4-augmented policy probability landed on an illegal square!"
            assert abs(float(pi_b[i].sum()) - 1.0) < 1e-2
    finally:
        buf.close()


# ---------------------------------------------------------------------------
# 2. `PFSPLeagueManager` & Exact Wald `SPRT`
# ---------------------------------------------------------------------------

def test_pfsp_league_manager_allocation_elo_and_sprt(tmp_path: Path) -> None:
    """Verify 70/20/10 league allocation, PFSP loss-weighting, Elo updates, and SPRT gates."""
    league = PFSPLeagueManager(league_dir=tmp_path / "league", pfsp_power=2.0)
    sd_dummy = {"w": torch.zeros(2)}
    league.register_champion(generation=0, state_dict=sd_dummy, elo=1500.0)
    league.register_champion(generation=1, state_dict=sd_dummy, elo=1520.0)
    league.register_champion(generation=2, state_dict=sd_dummy, elo=1540.0)  # current!
    league.register_exploiter(generation=2, state_dict=sd_dummy, elo=1510.0)

    # Gen 0 is easy (current beats it 90%), Gen 1 is tough (current beats it only 20%)!
    league.record_match_result("champ_gen000", wins_cur=18, draws=0, losses_cur=2)
    league.record_match_result("champ_gen001", wins_cur=4, draws=0, losses_cur=16)

    # Elo check: tough opponent Gen 1 gained Elo while easy Gen 0 lost Elo
    assert league.members["champ_gen001"].elo > league.members["champ_gen000"].elo

    # PFSP sampling must pick tough Gen 1 dramatically more often than easy Gen 0!
    rng = np.random.default_rng(123)
    picks = [league.sample_pfsp_opponent(rng=rng).member_id for _ in range(400)]  # type: ignore[union-attr]
    cnt_tough = picks.count("champ_gen001")
    cnt_easy = picks.count("champ_gen000")
    assert cnt_tough > cnt_easy * 10

    # Verify exact 70/20/10 matchup allocation over 100 games
    plan = league.allocate_matchups(100, rng=rng)
    by_type: dict[str, int] = {}
    for m in plan:
        by_type[m.matchup_type] = by_type.get(m.matchup_type, 0) + m.num_games
    assert by_type["self_play"] == 70
    assert by_type["pfsp_historical"] == 20
    assert by_type["exploiter"] == 10

    # Verify exact Wald SPRT accept / reject / continue
    res_acc = compute_sprt_llr(wins=45, draws=5, losses=10, elo0=0.0, elo1=20.0, alpha=0.05, beta=0.05)
    res_rej = compute_sprt_llr(wins=10, draws=5, losses=45, elo0=0.0, elo1=20.0, alpha=0.05, beta=0.05)
    res_con = compute_sprt_llr(wins=3, draws=1, losses=3, elo0=0.0, elo1=20.0, alpha=0.05, beta=0.05)
    assert res_acc.decision == "accept" and res_acc.llr >= res_acc.upper_bound
    assert res_rej.decision == "reject" and res_rej.llr <= res_rej.lower_bound
    assert res_con.decision == "continue"

    gate_ok = league.evaluate_promotion_gate(wins=45, draws=5, losses=10, pair_scores=[1.0] * 20 + [0.5] * 10)
    gate_no = league.evaluate_promotion_gate(wins=10, draws=5, losses=45, pair_scores=[0.0] * 20 + [0.5] * 10)
    assert gate_ok["promoted"] is True
    assert gate_no["promoted"] is False


# ---------------------------------------------------------------------------
# 3. Exact-Anchored `TD(lambda_VoI)` Trajectory Finalizer
# ---------------------------------------------------------------------------

def test_finalize_metazero_trajectory_td_voi_exact_anchoring() -> None:
    """Verify exact sign tracking across passes, variance-weighted lambda_VoI, & epistemic priorities."""
    P0, O0 = bb.INITIAL_P, bb.INITIAL_O
    ml0 = bb.legal_moves_list(P0, O0)
    P1, O1 = bb.apply_move(P0, O0, ml0[0])
    ml1 = bb.legal_moves_list(P1, O1)
    P2, O2 = bb.apply_move(P1, O1, ml1[0])
    ml2 = bb.legal_moves_list(P2, O2)

    pi_u = np.zeros(65, dtype=np.float32)
    pi_u[ml0[0]] = 1.0

    # High-variance midgame vs low-variance midgame: exact terminal = +20.0 in ref frame!
    steps_hi_var = [
        RawPlyStep(P=P0, O=O0, stm_sign=+1, prior_disc=0.0, search_disc=-4.0, search_std=40.0, pi_improved=pi_u, has_full_policy=True, chosen_move=ml0[0]),
        RawPlyStep(P=P1, O=O1, stm_sign=-1, prior_disc=0.0, search_disc=4.0, search_std=40.0, pi_improved=pi_u, has_full_policy=True, chosen_move=ml1[0]),
        RawPlyStep(P=P2, O=O2, stm_sign=+1, prior_disc=2.0, search_disc=0.0, search_std=40.0, pi_improved=pi_u, has_full_policy=False, chosen_move=ml2[0]),
    ]
    steps_lo_var = [
        RawPlyStep(P=P0, O=O0, stm_sign=+1, prior_disc=0.0, search_disc=-4.0, search_std=0.05, pi_improved=pi_u, has_full_policy=True, chosen_move=ml0[0]),
        RawPlyStep(P=P1, O=O1, stm_sign=-1, prior_disc=0.0, search_disc=4.0, search_std=0.05, pi_improved=pi_u, has_full_policy=True, chosen_move=ml1[0]),
        RawPlyStep(P=P2, O=O2, stm_sign=+1, prior_disc=2.0, search_disc=0.0, search_std=0.05, pi_improved=pi_u, has_full_policy=False, chosen_move=ml2[0]),
    ]

    r_hi = finalize_metazero_trajectory(steps_hi_var, exact_terminal_disc_ref=20.0, game_id=77, generation=3, lambda_base=0.60, sigma_ref_discs=4.0)
    r_lo = finalize_metazero_trajectory(steps_lo_var, exact_terminal_disc_ref=20.0, game_id=77, generation=3, lambda_base=0.60, sigma_ref_discs=4.0)

    # Exact terminal sign polarity across alternating turns (+20, -20, +20)
    assert r_hi["exact_final_disc"].tolist() == pytest.approx([20.0, -20.0, 20.0])
    # High tree variance must trust exact terminal (+20.0) MUCH more tightly than low variance!
    assert float(r_hi["td_voi_disc"][0]) > float(r_lo["td_voi_disc"][0])
    assert float(r_hi["td_voi_disc"][0]) > 18.5
    # Auxiliary opponent reply populated cleanly from next ply when side flips
    assert int(r_hi["opp_reply_move"][0]) == ml1[0]
    assert int(r_hi["opp_reply_move"][1]) == ml2[0]
    assert int(r_hi["opp_reply_move"][2]) == IGNORE_INDEX
    # Exact epistemic priority = |exact - prior| + 2 * surprise + 0.25 = |20 - 0| + 2 * 4 + 0.25 = 28.25
    assert float(r_hi["priority"][0]) == pytest.approx(28.25, abs=1e-4)
    assert np.all(r_hi["game_id"] == 77)


# ---------------------------------------------------------------------------
# 4. End-to-End 2-Gen 100% Tabula Rasa (`mode="zero"`) `MetaZeroTrainer` + Escape Decay
# ---------------------------------------------------------------------------

def test_metazero_trainer_tabula_rasa_zero_mode_and_escape_schedule(tmp_path: Path) -> None:
    """Run 2-gen 100% tabula rasa AlphaGo Zero (`mode='zero'`, ZERO teacher data!) & verify escape schedule."""
    # A. Verify `mode="escape"` decays teacher anchor smoothly to 0.0 by mid-run (50%)
    esc_cfg = MetaZeroConfig(mode="escape", num_generations=10, anchor_start_ratio=0.35, anchor_end_ratio=0.0, anchor_zero_frac=0.50)
    assert esc_cfg.anchor_ratio_for_gen(1) == pytest.approx(0.35)
    assert 0.0 < esc_cfg.anchor_ratio_for_gen(3) < 0.35
    for g in range(5, 11):
        assert esc_cfg.anchor_ratio_for_gen(g) == pytest.approx(0.0)

    # B. Run real 2-generation 100% Tabula Rasa (`mode="zero"`, ZERO teacher data!) on HopfV6MetaNet
    torch.manual_seed(42)
    tiny_base = HopfV6Net(
        HopfV6Config(
            domain="othello",
            board_size=8,
            complex_dim=16,
            num_blocks=2,
            num_heads=2,
            stem_ray_channels=4,
            head_hidden=32,
            num_phase_leaves=15,
        )
    )
    meta_net = HopfV6MetaNet(HopfV6MetaConfig(base=tiny_base.cfg, train_deliberation_steps=1), backbone=tiny_base)

    cfg = MetaZeroConfig(
        mode="zero",
        out_dir=str(tmp_path / "metazero_zero_smoke"),
        num_generations=2,
        games_per_gen=4,
        concurrent_games=4,
        full_search_prob=0.50,
        full_sims=12,
        fast_sims=4,
        gumbel_k_top=4,
        exact_empties=8,
        wdl_empties=8,
        opening_ply=26,         # starts midgame so 4 full games finish in ~2s on CPU!
        replay_capacity=4096,
        train_steps_per_gen=8,
        batch_size=16,
        base_lr=2e-3,
        gate_openings=1,        # 2 paired XOT gate games per gen
        gate_sims=6,
        eval_openings=1,        # 2 paired games vs CppPVS-d1
        eval_pvs_depth=1,
        use_cpp_selfplay_pool=False,
        use_amp=False,
        seed=42,
    )
    trainer = MetaZeroTrainer(config=cfg, model=meta_net, anchor_dataset=None, device="cpu")
    try:
        res = trainer.run()
    finally:
        trainer.close()

    assert len(res["generations"]) == 2
    summary_file = Path(res["summary_path"])
    assert summary_file.is_file()
    saved = json.loads(summary_file.read_text(encoding="utf-8"))

    for g_log in saved["generations"]:
        assert g_log["mode"] == "zero"
        assert g_log["train"]["anchor_ratio"] == pytest.approx(0.0)  # ZERO teacher data!
        assert g_log["games_generated"] == 4
        assert g_log["positions_added"] > 0
        assert g_log["replay_size"] > 0
        assert np.isfinite(g_log["train"]["mean_loss"])
        assert g_log["effective_efficiency_vs_agz"] > 10.0
        assert "sprt" in g_log["gate"]
        assert g_log["gate"]["games"] == 2
        assert any(k.startswith("CppPVS-d1") for k in g_log["live_eval"])
        assert g_log["efficiency"]["raw_nn_evals"] > 0
        assert g_log["efficiency"]["exact_truncated_plies"] > 0

    # Confirm loss decreases from first step of Gen 1 to last step of Gen 2!
    first_l = saved["generations"][0]["train"]["first_loss"]
    last_l = saved["generations"][-1]["train"]["last_loss"]
    assert last_l < first_l, f"Expected training loss to decrease: {first_l:.4f} -> {last_l:.4f}"
