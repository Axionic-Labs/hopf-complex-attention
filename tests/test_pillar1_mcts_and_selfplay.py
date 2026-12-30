"""Unit & integration tests for Pillar 1 Batched Virtual-Loss PUCT-MCTS and Phase-2 Self-Play Flywheel."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from othello_hopf.data import (
    OthelloBatchCollator,
    OthelloPositionDataset,
    load_npz_dataset,
    save_npz_dataset,
    split_dataset_by_game,
)
from othello_hopf.game import bitboard as bb
from othello_hopf.losses import KeldyshFreeEnergyLoss
from othello_hopf.models import HopfConfig, HopfOthelloNet
from othello_hopf.rl import (
    SelfPlayConfig,
    finetune_on_selfplay,
    generate_self_play_dataset,
    run_paired_xot_gate,
)
from othello_hopf.search.edax_bridge import (
    CppPVSPlayer,
    OthelloPlayer,
    play_paired_xot_match,
)
from othello_hopf.search.mcts import (
    PASS_ACTION,
    BatchedPUCTPlayer,
    MCTSConfig,
    exact_disc_to_utility,
)


def _tiny_hopf(seed: int = 0) -> HopfOthelloNet:
    torch.manual_seed(seed)
    cfg = HopfConfig(
        spinor_channels=4,
        num_stages=2,
        stage_hidden=16,
        phase_head_hidden=16,
        use_z2_soliton=True,
    )
    model = HopfOthelloNet(cfg)
    # Give stages mild non-zero weights so Keldysh stage-1 vs full has realistic spread
    with torch.no_grad():
        for p in model.parameters():
            if p.abs().max() == 0:
                p.normal_(0.0, 0.05)
    model.eval()
    return model


def _sample_board_at_empties(target_empties: int, seed: int) -> tuple[int, int]:
    """Deterministically play random legal games until hitting a non-terminal board with exact empties."""
    rng = random.Random(seed)
    for _attempt in range(200):
        P, O = bb.INITIAL_P, bb.INITIAL_O
        while True:
            ml = bb.legal_moves_list(P, O)
            if not ml:
                if bb.legal_moves(O, P) == 0:
                    break
                P, O = O, P
                continue
            empties = 64 - bb.popcount(P | O)
            if empties == target_empties and len(ml) >= 2:
                return P, O
            if empties < target_empties:
                break
            P, O = bb.apply_move(P, O, rng.choice(ml))
    raise RuntimeError(f"Could not sample board with {target_empties} empties")


def _make_forced_pass_board() -> tuple[int, int]:
    """Construct a valid Othello board where side-to-move P has 0 legal moves and O has >=1."""
    # Top-left 3x3 occupied with O on a1..c2 and P only at a1 (no bracketing for P), empty at d1..
    # Simpler & guaranteed valid: search a short deterministic rollout for any real forced pass!
    rng = random.Random(777)
    for _ in range(500):
        P, O = bb.INITIAL_P, bb.INITIAL_O
        while True:
            lm_p = bb.legal_moves(P, O)
            lm_o = bb.legal_moves(O, P)
            if lm_p == 0 and lm_o != 0:
                return P, O
            if lm_p == 0 and lm_o == 0:
                break
            ml = bb.legal_moves_list(P, O)
            P, O = bb.apply_move(P, O, rng.choice(ml))
    raise RuntimeError("Failed to locate a forced-pass board")


def test_exact_utility_antisymmetry_and_ordering() -> None:
    for d in (-64.0, -20.0, -2.0, 0.0, 2.0, 20.0, 64.0):
        assert math.isclose(
            exact_disc_to_utility(d, 0.35), -exact_disc_to_utility(-d, 0.35), abs_tol=1e-12
        )
    assert exact_disc_to_utility(-2.0) < exact_disc_to_utility(0.0) < exact_disc_to_utility(2.0)
    assert exact_disc_to_utility(2.0) < exact_disc_to_utility(12.0) < exact_disc_to_utility(64.0)


def test_puct_move_legality_forced_pass_and_evaluator_hook() -> None:
    model = _tiny_hopf(seed=1)
    cfg = MCTSConfig(
        num_simulations=24,
        batch_leaves=8,
        exact_endgame_empties=0,
        use_amp=False,
    )
    player = BatchedPUCTPlayer(model=model, config=cfg, device="cpu", seed=123)
    assert isinstance(player, OthelloPlayer)

    # 1. Midgame greedy + temperature + Dirichlet noise
    P, O = _sample_board_at_empties(40, seed=10)
    legal_mask = bb.legal_moves(P, O)
    res_greedy = player.search(P, O, temperature=0.0, add_noise=False)
    assert 0 <= res_greedy.best_move < 64
    assert (legal_mask >> res_greedy.best_move) & 1
    assert math.isclose(float(res_greedy.visit_policy_65.sum()), 1.0, abs_tol=1e-5)
    assert -64.0 <= res_greedy.root_disc_est <= 64.0
    assert sum(res_greedy.visits_per_move.values()) == cfg.num_simulations

    res_noisy = player.search(P, O, temperature=1.0, add_noise=True)
    assert 0 <= res_noisy.best_move < 64
    assert (legal_mask >> res_noisy.best_move) & 1

    # 2. Forced-pass board (P has 0 moves, O has moves)
    pass_P, pass_O = _make_forced_pass_board()
    res_pass = player.search(pass_P, pass_O, temperature=0.0, add_noise=False)
    assert res_pass.best_move == -1
    assert math.isclose(float(res_pass.visit_policy_65[PASS_ACTION]), 1.0, abs_tol=1e-6)
    assert player.select_move(pass_P, pass_O) == -1

    # 3. Terminal board (full board -> double pass / game over)
    term_P = 0x00000000FFFFFFFF
    term_O = 0xFFFFFFFF00000000
    res_term = player.search(term_P, term_O)
    assert res_term.best_move == -1
    assert res_term.exact_solved is True
    assert res_term.root_disc_est == float(bb.terminal_score(term_P, term_O))

    # 4. Custom evaluator hook (simulating a CudaGraphEvaluator interface)
    eval_calls = {"count": 0}

    class MockGraphEvaluator:
        device = torch.device("cpu")

        def evaluate(self, x_sp: torch.Tensor, x_gl: torch.Tensor) -> dict[str, torch.Tensor]:
            eval_calls["count"] += 1
            with torch.inference_mode():
                out = model(x_sp, x_gl)
            return {
                "disc_diff": out.disc_diff,
                "wdl_logits": out.wdl_logits,
                "policy_logits": out.policy_logits,
                "laminar_disc_diff": out.laminar_disc_diff,
                "gate_z2": out.gate_z2,
            }

    hook_player = BatchedPUCTPlayer(
        evaluator=MockGraphEvaluator(),
        config=MCTSConfig(num_simulations=16, batch_leaves=8, exact_endgame_empties=0, use_amp=False),
        device="cpu",
        seed=5,
    )
    sq_hook = hook_player.select_move(P, O)
    assert (legal_mask >> sq_hook) & 1
    assert eval_calls["count"] >= 2

    # 5. Keldysh-MPC leaf screening prunes leaves with tight margin on HopfOthelloNet
    mpc_player = BatchedPUCTPlayer(
        model=model,
        config=MCTSConfig(
            num_simulations=24,
            batch_leaves=8,
            exact_endgame_empties=0,
            use_keldysh_mpc=True,
            mpc_stage=1,
            mpc_margin=0.01,
            use_amp=False,
        ),
        device="cpu",
        seed=9,
    )
    res_mpc = mpc_player.search(P, O)
    assert (legal_mask >> res_mpc.best_move) & 1
    assert mpc_player.stats.leaves_pruned_keldysh_mpc > 0
    assert 0.0 < mpc_player.stats.mpc_prune_rate <= 1.0


def test_puct_exact_endgame_handoff_accuracy() -> None:
    model = _tiny_hopf(seed=2)
    player = BatchedPUCTPlayer(
        model=model,
        config=MCTSConfig(
            num_simulations=32,
            batch_leaves=8,
            exact_endgame_empties=8,
            use_amp=False,
        ),
        device="cpu",
        seed=42,
    )

    # Verify 100% optimal moves & exact scores across 5 independent 8-empty endgames
    for s in range(5):
        P, O = _sample_board_at_empties(8, seed=100 + s)
        exact_root_val, _ = bb.exact_solve(P, O)

        # Compute exact score of every legal move independently
        moves = bb.legal_moves_list(P, O)
        child_scores = {}
        for sq in moves:
            np_, no_ = bb.apply_move(P, O, sq)
            cv, _ = bb.exact_solve(np_, no_)
            child_scores[sq] = -cv
        optimal_score = max(child_scores.values())
        assert optimal_score == exact_root_val

        res = player.search(P, O, temperature=0.0, add_noise=False)
        assert res.exact_solved is True
        assert res.root_disc_est == float(exact_root_val)
        assert child_scores[res.best_move] == optimal_score, (
            f"Suboptimal endgame move {bb.sq_to_str(res.best_move)} "
            f"(score={child_scores[res.best_move]} vs optimal={optimal_score})"
        )

    assert player.stats.exact_endgame_calls == 5
    assert player.stats.nn_eval_leaves == 0

    # Verify leaf-level exact endgame handoff (root at 10 empties -> 8-empty leaves exact-solved!)
    player.reset_stats()
    P10, O10 = _sample_board_at_empties(10, seed=555)
    res10 = player.search(P10, O10, temperature=0.0, add_noise=False)
    assert res10.exact_solved is False
    assert (bb.legal_moves(P10, O10) >> res10.best_move) & 1
    assert player.stats.exact_endgame_calls > 0


def test_puct_paired_xot_match_compatibility() -> None:
    model = _tiny_hopf(seed=3)
    puct = BatchedPUCTPlayer(
        model=model,
        config=MCTSConfig(
            num_simulations=12,
            batch_leaves=6,
            exact_endgame_empties=8,
            use_amp=False,
        ),
        name="TinyHopf-PUCT12",
        device="cpu",
        seed=17,
    )
    pvs = CppPVSPlayer(depth=1, exact_empties=0)

    res = play_paired_xot_match(puct, pvs, num_openings=2, seed=42)
    assert res.total_games == 4
    assert res.wins_a + res.draws + res.losses_a == 4
    assert math.isfinite(res.elo_diff_a)
    assert res.elo_ci95_low <= res.elo_diff_a <= res.elo_ci95_high
    assert puct.stats.positions_searched > 0
    assert puct.stats.exact_endgame_calls > 0


def test_phase2_selfplay_flywheel_schema_and_finetune(tmp_path: Path) -> None:
    model = _tiny_hopf(seed=4)
    sp_cfg = SelfPlayConfig(
        num_games=4,
        num_simulations=12,
        batch_leaves=6,
        exact_endgame_empties=8,
        min_empties=2,
        max_empties=56,
        soliton_hard_threshold=4.0,
        deduplicate_d4=True,
        seed=42,
        use_amp=False,
    )

    sp_res = generate_self_play_dataset(model=model, config=sp_cfg, device="cpu", verbose=False)
    ds = sp_res.dataset
    assert isinstance(ds, OthelloPositionDataset)
    assert len(ds) > 50
    assert sp_res.exact_endgame_positions > 0
    assert sp_res.midgame_positions > 0

    # Strict OthelloPositionDataset schema checks
    assert ds.P.dtype == np.uint64
    assert ds.O.dtype == np.uint64
    assert ds.disc_target.dtype == np.float32
    assert ds.best_move.dtype == np.int16
    assert ds.hardness.dtype == np.float32
    assert ds.game_id.dtype == np.int32
    assert np.all(np.abs(ds.disc_target) <= 64.0)
    assert np.all(ds.hardness >= 0.0)
    assert np.array_equal(sp_res.soliton_hard_mask, ds.hardness > 4.0)
    assert sp_res.visit_policies.shape == (len(ds), 65)

    # Exact D4 canonical deduplication check
    keys = [bb.canonical_d4_key(int(p), int(o)) for p, o in zip(ds.P, ds.O)]
    assert len(keys) == len(set(keys))

    # Every recorded endgame position (empties <= 8) must match exact_solve 100%
    checked_exact = 0
    for i in range(len(ds)):
        p_i, o_i = int(ds.P[i]), int(ds.O[i])
        empties = 64 - bb.popcount(p_i | o_i)
        if empties <= 8:
            ex_val, _ = bb.exact_solve(p_i, o_i)
            assert math.isclose(float(ds.disc_target[i]), float(ex_val), abs_tol=1e-4)
            checked_exact += 1
    assert checked_exact > 0

    # Save/load .npz round-trip
    npz_path = tmp_path / "selfplay_mini.npz"
    save_npz_dataset(ds, npz_path)
    ds_loaded = load_npz_dataset(npz_path)
    assert np.array_equal(ds.P, ds_loaded.P)
    assert np.array_equal(ds.O, ds_loaded.O)
    assert np.array_equal(ds.disc_target, ds_loaded.disc_target)
    assert np.array_equal(ds.best_move, ds_loaded.best_move)
    assert np.array_equal(ds.hardness, ds_loaded.hardness)
    assert np.array_equal(ds.game_id, ds_loaded.game_id)
    assert ds_loaded.metadata["source"] == "phase2_retrograde_self_play"

    # Zero-leakage game-level split + D4 collator + KeldyshFreeEnergyLoss compatibility
    tr_ds, val_ds = split_dataset_by_game(ds_loaded, val_frac=0.25, seed=42)
    assert len(tr_ds) > 0 and len(val_ds) > 0
    assert set(tr_ds.game_id.tolist()).isdisjoint(set(val_ds.game_id.tolist()))

    loader = DataLoader(tr_ds, batch_size=32, shuffle=False, collate_fn=OthelloBatchCollator(augment_d4=True, seed=7))
    batch = next(iter(loader))
    for i in range(batch["spatial"].shape[0]):
        pt = int(batch["policy_target"][i].item())
        assert pt == -100 or (0 <= pt <= 64)
        if pt >= 0:
            assert bool(batch["legal_mask"][i, pt].item())

    out = model(batch["spatial"], batch["global"])
    loss, _ = KeldyshFreeEnergyLoss()(out, batch["disc_target"], batch["policy_target"], batch["legal_mask"])
    assert torch.isfinite(loss)

    # Smoke test fine-tuning + paired XOT gate
    cand_ckpt = tmp_path / "cand.pt"
    cand_model, ft_info = finetune_on_selfplay(
        model=model,
        model_type="hopf",
        model_cfg_dict=model.cfg.to_dict(),
        dataset=ds_loaded,
        device=torch.device("cpu"),
        epochs=1,
        batch_size=32,
        lr=1e-3,
        soliton_oversample=2.0,
        use_amp=False,
        seed=42,
        save_ckpt_path=cand_ckpt,
        verbose=False,
    )
    assert cand_ckpt.exists()
    ckpt_data = torch.load(cand_ckpt, map_location="cpu", weights_only=False)
    assert set(ckpt_data.keys()) == {"model_type", "config", "state_dict", "metrics", "profile"}
    assert ft_info["train_positions"] > 0

    gate_res, promoted = run_paired_xot_gate(
        candidate_model=cand_model,
        base_model=model,
        device=torch.device("cpu"),
        num_openings=1,
        num_simulations=8,
        batch_leaves=4,
        exact_endgame_empties=8,
        seed=99,
    )
    assert gate_res.total_games == 2
    assert isinstance(promoted, bool)
