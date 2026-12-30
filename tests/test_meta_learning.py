"""Unit & integration tests for Meta-Learning (Reptile/FOMAML) & Adaptive MetaSearchPolicy Calibration."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from othello_hopf.data import generate_xot_dataset
from othello_hopf.meta import (
    MetaSearchPolicy,
    PhaseResidualCalibrator,
    ReptileConfig,
    ReptileMetaTrainer,
    evaluate_few_shot_adaptation,
    partition_tasks_by_regime,
    split_tasks_meta,
    train_erm_baseline,
)
from othello_hopf.models import HopfConfig, HopfOthelloNet, IsoFlopResNet, ResNetConfig


@pytest.fixture(scope="module")
def mini_xot_dataset():
    """Fast deterministic 24-game XOT dataset shared across meta-learning tests."""
    return generate_xot_dataset(
        num_games=24,
        search_depth=2,
        exact_empties=6,
        seed=123,
        deduplicate_d4=True,
        verbose=False,
    )


def _tiny_hopf(seed: int = 0, perturb_stages: bool = False) -> HopfOthelloNet:
    torch.manual_seed(seed)
    cfg = HopfConfig(
        spinor_channels=4,
        num_stages=3,
        stage_hidden=16,
        phase_head_hidden=16,
        use_z2_soliton=True,
    )
    model = HopfOthelloNet(cfg)
    if perturb_stages:
        with torch.no_grad():
            for p in model.parameters():
                if p.abs().max() == 0:
                    p.normal_(0.0, 0.08)
    return model


def test_partition_tasks_strict_game_id_disjointness(mini_xot_dataset) -> None:
    tasks = partition_tasks_by_regime(mini_xot_dataset, num_tasks=8, seed=42)
    assert len(tasks) == 8

    # 1. Pairwise strict game_id disjointness across ALL tasks
    seen_games: set[int] = set()
    regimes: set[str] = set()
    for t in tasks:
        assert len(t.dataset) > 0
        assert len(t.support_ds) > 0
        assert len(t.query_ds) > 0
        t_games = set(int(g) for g in np.unique(t.dataset.game_id))
        assert t_games == set(t.game_ids)
        assert seen_games.isdisjoint(t_games), f"Game leakage across tasks: {seen_games & t_games}"
        seen_games.update(t_games)
        regimes.add(t.hardness_regime)

        # Within-task support/query game_id disjointness when task has >=2 games
        if len(t.game_ids) >= 2:
            sup_g = set(int(g) for g in np.unique(t.support_ds.game_id))
            qry_g = set(int(g) for g in np.unique(t.query_ds.game_id))
            assert sup_g.isdisjoint(qry_g), f"Within-task support/query leakage in {t.name}"

    assert regimes == {"quiet", "sharp"}

    # 2. Meta-train vs Meta-val strict game_id disjointness
    meta_train, meta_val = split_tasks_meta(tasks, val_frac=0.25, seed=42)
    assert len(meta_train) == 6 and len(meta_val) == 2
    train_gids = {g for t in meta_train for g in t.game_ids}
    val_gids = {g for t in meta_val for g in t.game_ids}
    assert train_gids.isdisjoint(val_gids)


def test_reptile_fomaml_training_and_bit_exact_few_shot_restore(mini_xot_dataset) -> None:
    tasks = partition_tasks_by_regime(mini_xot_dataset, num_tasks=6, seed=7)
    meta_train, meta_val = split_tasks_meta(tasks, val_frac=0.33, seed=7)

    model = _tiny_hopf(seed=11)
    model.eval()
    before_eval_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # 1. evaluate_few_shot_adaptation MUST restore original weights bit-for-bit!
    fs_before = evaluate_few_shot_adaptation(
        model,
        meta_val,
        k_steps=3,
        inner_lr=2e-3,
        batch_size=32,
        use_amp=False,
        seed=42,
        device="cpu",
    )
    assert fs_before.num_tasks == len(meta_val)
    assert len(fs_before.mean_step_maes) == 4  # step 0..3
    assert math.isfinite(fs_before.mean_zero_shot_mae)
    assert math.isfinite(fs_before.mean_adapted_mae)
    assert model.training is False
    for k, v_orig in before_eval_state.items():
        assert torch.equal(model.state_dict()[k], v_orig), f"Weight mismatch after few-shot eval: {k}"

    # 2. ReptileMetaTrainer updates weights cleanly without NaNs & reduces meta-val loss
    rcfg = ReptileConfig(
        algorithm="reptile",
        meta_iters=8,
        meta_batch_size=2,
        inner_steps=4,
        inner_lr=3e-3,
        meta_lr=0.45,
        meta_lr_min=0.10,
        inner_batch_size=32,
        erm_warmstart_steps=2,
        eval_every=4,
        use_amp=False,
        seed=42,
    )
    trainer = ReptileMetaTrainer(model, config=rcfg, device="cpu")
    rep = trainer.train(meta_train, meta_val, verbose=False)

    assert rep.meta_iters == 8
    assert rep.total_inner_steps == 8 * 2 * 4
    assert math.isfinite(rep.final_meta_val_loss)
    assert rep.final_meta_val_loss < rep.initial_meta_val_loss, (
        f"Expected Reptile to reduce meta-val loss: init={rep.initial_meta_val_loss:.3f} "
        f"final={rep.final_meta_val_loss:.3f}"
    )

    max_delta = max(
        float((model.state_dict()[k] - before_eval_state[k]).abs().max().item())
        for k in before_eval_state
    )
    assert max_delta > 1e-4
    for p in model.parameters():
        assert torch.isfinite(p).all()

    # Verify bit-exact restoration again after post-Reptile few-shot eval
    post_train_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    fs_after = evaluate_few_shot_adaptation(
        model,
        meta_val,
        k_steps=3,
        inner_lr=2e-3,
        batch_size=32,
        use_amp=False,
        seed=42,
        device="cpu",
    )
    assert fs_after.mean_adapted_mae < fs_before.mean_zero_shot_mae
    for k, v_orig in post_train_state.items():
        assert torch.equal(model.state_dict()[k], v_orig), f"Post-Reptile weight mismatch: {k}"

    # 3. Smoke-check FOMAML mode & matched ERM baseline
    fomaml_model = _tiny_hopf(seed=12)
    fomaml_trainer = ReptileMetaTrainer(
        fomaml_model,
        config=ReptileConfig(
            algorithm="fomaml",
            meta_iters=3,
            meta_batch_size=2,
            inner_steps=2,
            inner_lr=2e-3,
            meta_lr=2e-3,
            meta_lr_min=5e-4,
            inner_batch_size=32,
            use_amp=False,
            seed=99,
        ),
        device="cpu",
    )
    fomaml_rep = fomaml_trainer.train(meta_train, meta_val, verbose=False)
    assert math.isfinite(fomaml_rep.final_meta_val_loss)
    for p in fomaml_model.parameters():
        assert torch.isfinite(p).all()

    erm_model = train_erm_baseline(
        _tiny_hopf(seed=11),
        meta_train,
        total_steps=6,
        lr=2e-3,
        batch_size=32,
        use_amp=False,
        seed=42,
        device="cpu",
    )
    for p in erm_model.parameters():
        assert torch.isfinite(p).all()


def test_phase_residual_calibrator_and_meta_search_policy(mini_xot_dataset, tmp_path: Path) -> None:
    model = _tiny_hopf(seed=21, perturb_stages=True)
    calibrator = PhaseResidualCalibrator(z_alpha=2.0, use_amp=False)
    policy = calibrator.calibrate(model, mini_xot_dataset, device="cpu", model_name="TinyHopf")

    assert policy.num_stages == 5  # stage0 + 3 Keldysh stages + Z2 soliton stage
    assert len(policy.phase_buckets) == 6

    # 1. Strictly positive sigma(k, empties) and monotonic non-increasing stage margins
    for e in (4, 15, 25, 35, 45, 55):
        margins = [policy.mpc_margin(e, stage=k) for k in range(policy.num_stages)]
        sigmas = [policy.sigma(k, e) for k in range(policy.num_stages)]
        assert all(s > 0.0 and math.isfinite(s) for s in sigmas)
        assert all(m > 0.0 and math.isfinite(m) for m in margins)
        for k in range(policy.num_stages - 1):
            assert sigmas[k] >= sigmas[k + 1] - 1e-9, f"Non-monotonic sigma at e={e}: {sigmas}"
            assert margins[k] >= margins[k + 1] - 1e-9, f"Non-monotonic margin at e={e}: {margins}"

        # Recommended mpc_stage must be strictly before final stage
        k_star = policy.mpc_stage(e)
        assert 0 <= k_star <= policy.num_stages - 2

        # Criticality widens margin monotonically
        m_quiet = policy.mpc_margin(e, stage=k_star, stage_uncertainty=0.0, z2_gate=0.0)
        m_crit = policy.mpc_margin(e, stage=k_star, stage_uncertainty=4.0, z2_gate=0.8)
        assert m_crit > m_quiet

    # 2. Adaptive c_puct: higher on critical midgame tactical forks than quiet late game
    cp_late_quiet = policy.c_puct(empties=12, criticality=0.0)
    cp_mid_quiet = policy.c_puct(empties=32, criticality=0.0)
    cp_mid_crit = policy.c_puct(empties=32, criticality=1.0)
    assert cp_late_quiet < cp_mid_quiet < cp_mid_crit

    # 3. Sensible C++20 exact endgame handoff thresholds for 50ms, 250ms, 1000ms move budgets
    thr_50 = policy.exact_endgame_threshold(50.0)
    thr_250 = policy.exact_endgame_threshold(250.0)
    thr_1000 = policy.exact_endgame_threshold(1000.0)
    assert 14 <= thr_50 <= 16
    assert 16 <= thr_250 <= 18
    assert 18 <= thr_1000 <= 21
    assert thr_50 < thr_250 < thr_1000
    assert policy.exact_endgame_threshold(0.0) == 0

    # 4. Unified decide() + human-readable table + JSON round-trip exact equality
    dec = policy.decide(empties=28, stage_uncertainty=2.5, z2_gate=0.6, ms_per_move=250.0)
    assert dec.exact_endgame_threshold == thr_250
    assert dec.mpc_margin > 0.0 and dec.c_puct > 0.0
    table_str = policy.format_calibration_table()
    assert "MetaSearchPolicy Calibration Table" in table_str

    json_path = policy.save(tmp_path / "meta_search_policy.json")
    loaded = MetaSearchPolicy.load(json_path)
    assert loaded.to_dict() == policy.to_dict()
    for e in (10, 30, 50):
        assert loaded.mpc_stage(e) == policy.mpc_stage(e)
        assert math.isclose(loaded.mpc_margin(e), policy.mpc_margin(e), rel_tol=1e-9)
        assert math.isclose(loaded.c_puct(e, criticality=0.7), policy.c_puct(e, criticality=0.7), rel_tol=1e-9)
        assert loaded.exact_endgame_threshold(250.0) == policy.exact_endgame_threshold(250.0)

    # 5. Also supports 1-stage baselines (IsoFlopResNet) cleanly
    resnet = IsoFlopResNet(ResNetConfig(channels=16, num_blocks=2, phase_head_hidden=16))
    r_policy = calibrator.calibrate(resnet, mini_xot_dataset, device="cpu", model_name="TinyResNet")
    assert r_policy.num_stages == 1
    assert r_policy.sigma(0, 30) > 0.0
    assert r_policy.mpc_stage(30) == 0
