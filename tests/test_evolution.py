"""Comprehensive test suite for the Rule-Based Evolutionary Architecture & Hyper-Efficiency
Search Engine (Rules R1-R4, NSGA-II Pareto sorting, 2D MAP-Elites archive, fingerprint caching,
2-generation end-to-end smoke test, and CMA-like SearchGenome optimizer).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from othello_hopf.bench import profile_model
from othello_hopf.data import generate_xot_dataset, split_dataset_by_game
from othello_hopf.evolution import (
    ArchGenome,
    ArchiveEntry,
    DiagnosticMutator,
    EvolutionaryArchSearch,
    EvolutionConfig,
    MAPElitesArchive,
    RuleBasedValidator,
    SearchGenome,
    compute_efficiency_score,
    crowding_distance,
    estimate_genome_macs,
    evaluate_genome_proxy,
    evolve_search_params,
    fast_non_dominated_sort,
    nsga2_select,
    verify_d4_equivariance,
)
from othello_hopf.game.xot import generate_balanced_xot_openings
from othello_hopf.models import HopfConfig, HopfOthelloNet
from othello_hopf.search import CppPVSPlayer


# ---------------------------------------------------------------------------
# 1. Symbolic Production Rules R1 (MAC Cap), R2 (TensorCore HMMA), R3 (Symmetry)
# ---------------------------------------------------------------------------

def test_rule_r1_strict_isoflop_mac_cap_repair_and_reject() -> None:
    # Oversized HopfV5 genome -> must be deterministically shrunk to <= 10.75M MACs
    v5_validator = RuleBasedValidator(max_macs=10_750_000, family="hopfv5", exact_mac_check=False)
    oversized = ArchGenome(
        complex_dim=64,
        num_blocks=6,
        num_heads=4,
        ffn_mult=3.0,
        stem_ray_channels=8,
        use_perimeter_stem=True,
        use_plaquette_stem=True,
        attn_mode="hermitian_ctc",
        use_stuart_landau=True,
        use_meta_plasticity=True,
        use_z2_soliton=True,
    )
    assert estimate_genome_macs(oversized, family="hopfv5", exact_if_available=False) > 10_750_000

    res = v5_validator.validate_and_repair(oversized)
    assert res.valid is True
    assert res.estimated_macs <= 10_750_000
    assert any(msg.startswith("R1:") for msg in res.repair_log)

    # Oversized HopfV3 genome -> repaired AND verified against exact profile_model() MACs!
    v3_validator = RuleBasedValidator(max_macs=9_000_000, family="hopfv3", exact_mac_check=True)
    oversized_v3 = ArchGenome(
        complex_dim=48,
        num_blocks=5,
        num_heads=4,
        ffn_mult=2.5,
        stem_ray_channels=10,
        use_perimeter_stem=True,
        use_plaquette_stem=True,
        use_z2_soliton=True,
        use_meta_plasticity=True,
        family="hopfv3",
    )
    res_v3 = v3_validator.validate_and_repair(oversized_v3)
    assert res_v3.valid is True
    real_macs = profile_model(HopfOthelloNet(res_v3.genome.to_hopf_v3_config())).total_macs
    assert real_macs == res_v3.estimated_macs
    assert real_macs <= 9_000_000

    # Impossibly tiny cap -> cleanly rejected
    impossible = RuleBasedValidator(max_macs=10_000, family="hopfv5", exact_mac_check=False)
    rej = impossible.validate_and_repair(oversized)
    assert rej.valid is False
    assert rej.rejection_reason is not None and "R1_REJECT" in rej.rejection_reason


def test_rule_r2_tensorcore_hmma_alignment_and_r3_hygiene() -> None:
    validator = RuleBasedValidator(max_macs=50_000_000, family="hopfv5", exact_mac_check=False)
    messy = ArchGenome(
        complex_dim=31,          # not div by 4 -> 2*31=62 not div by 8
        num_heads=5,             # does not divide 32
        ffn_mult=1.73,           # unaligned FFN hidden
        stem_ray_channels=3,     # odd stem channels
        phase_head_hidden=45,    # not div by 8
        attn_mode="invalid_xyz", # invalid symmetry/gauge mode
        stage_aux_weight=9.9,
        lr_mult=0.01,
    )
    res = validator.validate_and_repair(messy)
    assert res.valid is True
    g = res.genome

    # Rule R2 invariants
    assert (2 * g.complex_dim) % 8 == 0
    assert g.complex_dim % g.num_heads == 0
    assert g.ffn_hidden_complex % 8 == 0
    assert g.ffn_hidden % 8 == 0
    assert g.phase_head_hidden % 8 == 0
    assert g.stem_ray_channels % 2 == 0
    assert 0.0 <= g.stage_aux_weight <= 1.5
    assert 0.25 <= g.lr_mult <= 2.5

    # Rule R3 invariants
    assert g.attn_mode == "hermitian_ctc"
    assert any(m.startswith("R2:") for m in res.repair_log)
    assert any(m.startswith("R3:") for m in res.repair_log)

    # Empirical exact-D4 equivariance check (< 1e-4) on a HopfV3 model built from ArchGenome
    g_v3 = ArchGenome(
        complex_dim=24, num_blocks=2, num_heads=4, ffn_mult=1.5,
        stem_ray_channels=4, use_perimeter_stem=True, use_plaquette_stem=True,
        use_z2_soliton=True, family="hopfv3",
    )
    model_v3 = g_v3.build_model("hopfv3")
    d4_check = verify_d4_equivariance(model_v3, tol=1e-4, perturb_zero_init=True, seed=17)
    assert d4_check["passed"] is True
    assert d4_check["max_val_err"] < 1e-4
    assert d4_check["max_pol_err"] < 1e-4


# ---------------------------------------------------------------------------
# 2. Rule R4: Deterministic Diagnostic Rule-Guided Mutations
# ---------------------------------------------------------------------------

def test_rule_r4_diagnostic_mutations_fire_deterministically() -> None:
    validator = RuleBasedValidator(max_macs=10_750_000, family="hopfv5", exact_mac_check=False)
    mutator = DiagnosticMutator(
        validator=validator,
        target_boards_per_sec=10_000.0,
        hard_ratio_threshold=1.35,
        seed=99,
    )
    archive_stats = {"median_val_mae": 3.0, "median_policy_top1": 0.62, "median_bps": 10_000.0}

    # Case A: Policy-lag trigger (strong MAE 2.9, lagging policy 0.50 < 0.62)
    parent_pol = ArchiveEntry(
        genome=ArchGenome(
            complex_dim=28, num_blocks=4, num_heads=4, ffn_mult=2.0,
            stem_ray_channels=0, use_perimeter_stem=False, use_plaquette_stem=False,
        ),
        val_mae=2.90, policy_top1=0.50, wdl_acc=0.80, hard25_mae=3.40, hard25_z2_lift=0.05,
        total_macs=7_000_000, params=120_000, boards_per_sec=14_000.0,
    )
    assert mutator.diagnose_rule(parent_pol, archive_stats) == "R4_policy_lag"
    vres_pol, rule_pol = mutator.mutate(parent_pol, archive_stats)
    assert rule_pol == "R4_policy_lag"
    assert vres_pol.valid and vres_pol.estimated_macs <= 10_750_000
    assert vres_pol.genome.stem_ray_channels > 0 or vres_pol.genome.use_plaquette_stem

    # Case B: Tactical-hardness trigger (hard25_mae / val_mae = 5.0 / 3.0 = 1.67 > 1.35)
    parent_hard = ArchiveEntry(
        genome=ArchGenome(
            complex_dim=28, num_blocks=4, num_heads=4, ffn_mult=1.5,
            stem_ray_channels=4, attn_mode="hybrid_phase",
            use_meta_plasticity=False, use_z2_soliton=False,
        ),
        val_mae=3.00, policy_top1=0.65, wdl_acc=0.81, hard25_mae=5.00, hard25_z2_lift=0.0,
        total_macs=7_500_000, params=130_000, boards_per_sec=12_000.0,
    )
    assert mutator.diagnose_rule(parent_hard, archive_stats) == "R4_tactical_hardness"
    vres_hard, rule_hard = mutator.mutate(parent_hard, archive_stats)
    assert rule_hard == "R4_tactical_hardness"
    assert vres_hard.valid and vres_hard.estimated_macs <= 10_750_000
    assert vres_hard.genome.use_meta_plasticity is True

    # Case C: Throughput-boost trigger (boards_per_sec = 4000 < 10000, normal policy & hardness)
    parent_slow = ArchiveEntry(
        genome=ArchGenome(
            complex_dim=24, num_blocks=4, num_heads=4, ffn_mult=1.5,
            stem_ray_channels=4, use_perimeter_stem=True, use_plaquette_stem=True,
        ),
        val_mae=3.00, policy_top1=0.66, wdl_acc=0.82, hard25_mae=3.60, hard25_z2_lift=0.05,
        total_macs=8_000_000, params=140_000, boards_per_sec=4_000.0,
    )
    assert mutator.diagnose_rule(parent_slow, archive_stats) == "R4_throughput_boost"
    vres_fast, rule_fast = mutator.mutate(parent_slow, archive_stats)
    assert rule_fast == "R4_throughput_boost"
    assert vres_fast.valid and vres_fast.estimated_macs <= 10_750_000
    # Slow plaquette stem was pruned & capacity reallocated to TensorCore width
    assert vres_fast.genome.use_plaquette_stem is False
    assert vres_fast.genome.complex_dim >= parent_slow.genome.complex_dim

    # Case D: Healthy balanced elite -> capacity-shift crossover rule
    parent_ok = ArchiveEntry(
        genome=ArchGenome(complex_dim=32, num_blocks=4, num_heads=4, ffn_mult=2.0),
        val_mae=2.70, policy_top1=0.68, wdl_acc=0.84, hard25_mae=3.20, hard25_z2_lift=0.06,
        total_macs=8_500_000, params=150_000, boards_per_sec=15_000.0,
    )
    assert mutator.diagnose_rule(parent_ok, archive_stats) == "R4_capacity_shift_crossover"
    vres_cx, rule_cx = mutator.mutate(parent_ok, archive_stats, pareto_pool=[parent_ok, parent_pol])
    assert rule_cx == "R4_capacity_shift_crossover"
    assert vres_cx.valid and vres_cx.estimated_macs <= 10_750_000


# ---------------------------------------------------------------------------
# 3. Exact NSGA-II Non-Dominated Sorting, Crowding Distance & MAP-Elites Archive
# ---------------------------------------------------------------------------

def _mk_entry(
    idx: int, val_mae: float, pol: float, macs: int, bps: float, max_macs: int = 10_750_000
) -> ArchiveEntry:
    g = ArchGenome(complex_dim=16 + 4 * (idx % 6), num_blocks=2 + (idx % 4))
    eff = compute_efficiency_score(val_mae, pol, macs, bps, max_macs=max_macs)
    return ArchiveEntry(
        genome=g, val_mae=val_mae, policy_top1=pol, wdl_acc=0.8,
        hard25_mae=val_mae * 1.2, hard25_z2_lift=0.05,
        total_macs=macs, params=100_000, boards_per_sec=bps, efficiency_score=eff,
    )


def test_nsga2_pareto_sorting_crowding_and_map_elites_archive() -> None:
    # Construct known 4-objective fronts:
    # F0: e0 (best MAE & pol), e1 (best speed & MACs), e2 (trade-off on front)
    # F1: e3 (strictly dominated by e0), e4 (strictly dominated by e1)
    # F2: e5 (strictly dominated by e3 AND e0)
    e0 = _mk_entry(0, val_mae=2.2, pol=0.72, macs=9_500_000, bps=8_000.0)
    e1 = _mk_entry(1, val_mae=2.8, pol=0.60, macs=4_000_000, bps=22_000.0)
    e2 = _mk_entry(2, val_mae=2.5, pol=0.66, macs=6_500_000, bps=14_000.0)
    e3 = _mk_entry(3, val_mae=2.6, pol=0.65, macs=9_800_000, bps=7_000.0)  # dom by e0
    e4 = _mk_entry(4, val_mae=3.1, pol=0.55, macs=5_000_000, bps=19_000.0) # dom by e1
    e5 = _mk_entry(5, val_mae=3.2, pol=0.50, macs=10_200_000, bps=5_000.0) # dom by e3 & e0

    entries = [e0, e1, e2, e3, e4, e5]
    fronts = fast_non_dominated_sort(entries)
    assert set(fronts[0]) == {0, 1, 2}
    assert set(fronts[1]) == {3, 4}
    assert set(fronts[2]) == {5}

    cd = crowding_distance(entries, fronts[0])
    assert math.isinf(cd[0]) and math.isinf(cd[1])
    assert cd[2] >= 0.0

    # Selecting k=4 must include ALL of F0 plus 1 from F1
    top4 = nsga2_select(entries, k=4)
    assert len(top4) == 4
    top4_maes = {e.val_mae for e in top4}
    assert {2.2, 2.8, 2.5}.issubset(top4_maes)

    # MAP-Elites insertion & replacement rules
    archive = MAPElitesArchive(
        max_macs=10_750_000,
        throughput_edges=(3_000.0, 8_000.0, 18_000.0),
        mac_ratio_edges=(0.45, 0.70, 0.90),
    )
    assert archive.try_insert(e3) is True
    # e0 falls in same MAC bin (>90% of 10.75M -> M3?) wait: e0 is 8000 (T2, M2) and e3 is 7000 (T1, M3)
    # Test explicit same-cell replacement:
    worse_same_cell = _mk_entry(10, val_mae=3.5, pol=0.50, macs=9_600_000, bps=9_000.0)
    better_same_cell = _mk_entry(11, val_mae=2.1, pol=0.75, macs=9_600_000, bps=9_200.0)
    assert archive.cell_coords(worse_same_cell) == archive.cell_coords(better_same_cell)
    assert archive.try_insert(worse_same_cell) is True
    assert archive.try_insert(better_same_cell) is True
    # Worse candidate attempting to overwrite incumbent must return False
    assert archive.try_insert(worse_same_cell) is False
    assert archive.cells[archive.cell_coords(better_same_cell)].val_mae == 2.1

    grid_str = archive.format_grid()
    assert "Throughput \\ MAC" in grid_str
    assert "MAE=2.100" in grid_str


# ---------------------------------------------------------------------------
# 4. End-to-End 2-Generation Smoke Tests (Synthetic Proxy + Real HopfV3 1-Epoch)
# ---------------------------------------------------------------------------

def test_evolution_2gen_synthetic_smoke_and_fingerprint_cache(tmp_path: Path) -> None:
    # Fingerprint ignores provenance `origin_rule`
    g1 = ArchGenome(complex_dim=32, num_blocks=4, origin_rule="seed_a")
    g2 = ArchGenome(complex_dim=32, num_blocks=4, origin_rule="R4_policy_lag")
    assert g1.fingerprint() == g2.fingerprint()
    assert ArchGenome.from_dict(g1.to_dict()).fingerprint() == g1.fingerprint()

    eval_calls: list[str] = []

    def synthetic_proxy(genome: ArchGenome, generation: int, repair_log: list[str]) -> ArchiveEntry:
        eval_calls.append(genome.fingerprint())
        macs = estimate_genome_macs(genome, family="hopfv5", exact_if_available=False)
        # Physics-inspired synthetic landscape rewarding Ray/Plaquette for policy,
        # Hermitian-CTC/Meta-plasticity for hard25, and leaner stems for throughput!
        stem_cost = (
            genome.stem_ray_channels * 900.0
            + (1800.0 if genome.use_perimeter_stem else 0.0)
            + (2200.0 if genome.use_plaquette_stem else 0.0)
        )
        bps = max(1_500.0, 22_000.0 - stem_cost - genome.num_blocks * 1_100.0)
        pol = min(
            0.85,
            0.52
            + 0.025 * min(6, genome.stem_ray_channels)
            + (0.04 if genome.use_plaquette_stem else 0.0)
            + 0.002 * genome.complex_dim,
        )
        val_mae = max(
            1.8,
            3.6
            - 0.02 * genome.complex_dim
            - 0.12 * genome.num_blocks
            - (0.18 if genome.attn_mode == "hermitian_ctc" else 0.08 if genome.attn_mode == "hybrid_phase" else 0.0)
            - (0.10 if genome.use_stuart_landau else 0.0),
        )
        hard_mult = 1.48 - (0.16 if genome.use_meta_plasticity else 0.0) - (0.10 if genome.use_z2_soliton else 0.0)
        hard25_mae = val_mae * hard_mult
        return ArchiveEntry(
            genome=genome,
            val_mae=val_mae,
            policy_top1=pol,
            wdl_acc=min(0.95, 0.72 + (3.6 - val_mae) * 0.1),
            hard25_mae=hard25_mae,
            hard25_z2_lift=0.08 if genome.use_z2_soliton else 0.0,
            total_macs=macs,
            params=int(macs // 60),
            boards_per_sec=bps,
            boards_per_sec_128=bps,
            boards_per_sec_512=bps * 1.25,
            generation=generation,
            repair_log=repair_log,
        )

    cfg = EvolutionConfig(
        family="hopfv5",
        generations=2,
        pop_size=6,
        max_macs=10_750_000,
        target_boards_per_sec=12_000.0,
        verify_pareto_d4=False,
        seed=42,
    )
    engine = EvolutionaryArchSearch(cfg=cfg, evaluator_fn=synthetic_proxy, exact_mac_check=False)
    report = engine.run(verbose=False)

    assert len(report["generations"]) == 2
    assert report["total_unique_evaluations"] == len(eval_calls)
    # Zero duplicate evaluations for the same fingerprint!
    assert len(eval_calls) == len(set(eval_calls))
    assert report["best"] is not None
    assert len(report["pareto_frontier"]) >= 1
    assert sum(report["rule_fire_counts"].values()) >= 1

    # Every Pareto winner obeys strict MAC cap and TensorCore alignment
    for pf in report["pareto_frontier"]:
        assert pf["total_macs"] <= 10_750_000
        g_pf = ArchGenome.from_dict(pf["genome"])
        assert (2 * g_pf.complex_dim) % 8 == 0
        assert g_pf.complex_dim % g_pf.num_heads == 0
        assert g_pf.ffn_hidden % 8 == 0

    # Verify JSON exportability
    out_json = tmp_path / "evolution_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    reloaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert reloaded["best"]["fingerprint"] == report["best"]["fingerprint"]


def test_real_1epoch_hopfv3_proxy_evaluation_smoke() -> None:
    ds = generate_xot_dataset(num_games=4, search_depth=1, exact_empties=4, seed=19)
    train_ds, val_ds = split_dataset_by_game(ds, val_frac=0.25, seed=19)
    assert len(train_ds) > 0 and len(val_ds) > 0

    validator = RuleBasedValidator(max_macs=4_000_000, family="hopfv3", exact_mac_check=True)
    seed_g = ArchGenome(
        complex_dim=16,
        num_blocks=2,
        num_heads=4,
        ffn_mult=1.5,
        stem_ray_channels=4,
        use_perimeter_stem=False,
        use_plaquette_stem=False,
        use_z2_soliton=True,
        family="hopfv3",
    )
    vres = validator.validate_and_repair(seed_g)
    assert vres.valid is True

    entry = evaluate_genome_proxy(
        genome=vres.genome,
        train_ds=train_ds,
        val_ds=val_ds,
        device=torch.device("cpu"),
        proxy_epochs=1,
        batch_size=32,
        max_macs=4_000_000,
        use_amp=False,
        augment_d4=False,
        seed=19,
        throughput_iters=3,
    )
    assert math.isfinite(entry.val_mae) and entry.val_mae >= 0.0
    assert 0.0 <= entry.policy_top1 <= 1.0
    assert 0.0 <= entry.wdl_acc <= 1.0
    assert entry.total_macs <= 4_000_000
    assert entry.boards_per_sec > 0.0
    assert math.isfinite(entry.efficiency_score)


# ---------------------------------------------------------------------------
# 5. Bonus: Evolutionary Search-Parameter Optimizer (`SearchGenome`, `evolve_search_params`)
# ---------------------------------------------------------------------------

def test_search_genome_and_evolve_search_params() -> None:
    # Hygiene rule check: mpc_stage=0 clamps mpc_margin >= 3.0
    sg = SearchGenome(c_puct=9.0, score_weight=-1.0, fpu_reduction=2.0, mpc_stage=0, mpc_margin=1.2).clamp()
    assert sg.c_puct == 4.0
    assert sg.score_weight == 0.05
    assert sg.fpu_reduction == 0.8
    assert sg.mpc_stage == 0 and sg.mpc_margin == 3.0

    mcfg = sg.to_mcts_config(num_simulations=16, batch_leaves=4)
    assert mcfg.c_puct == sg.c_puct
    assert mcfg.score_weight == sg.score_weight
    assert mcfg.mpc_margin == sg.mpc_margin

    # Fast CMA-like convergence test on synthetic quadratic Elo peak
    target = SearchGenome(c_puct=2.1, score_weight=0.45, fpu_reduction=0.20, soliton_fpu_scale=0.70, mpc_stage=1, mpc_margin=5.5)

    def synth_match(cand: SearchGenome) -> dict[str, float]:
        err = (
            ((cand.c_puct - target.c_puct) / 1.5) ** 2
            + ((cand.score_weight - target.score_weight) / 0.3) ** 2
            + ((cand.fpu_reduction - target.fpu_reduction) / 0.3) ** 2
            + ((cand.soliton_fpu_scale - target.soliton_fpu_scale) / 0.5) ** 2
            + ((cand.mpc_stage - target.mpc_stage) / 2.0) ** 2
            + ((cand.mpc_margin - target.mpc_margin) / 4.0) ** 2
        )
        elo = 120.0 - 80.0 * err
        return {"fitness": 1.0 / (1.0 + err), "elo": elo}

    rep = evolve_search_params(
        generations=4,
        pop_size=6,
        seed=7,
        match_eval_fn=synth_match,
    )
    assert rep.generations == 4
    assert rep.total_evaluations >= 6
    assert rep.best_fitness > synth_match(SearchGenome())["fitness"]
    assert rep.history[-1]["best_overall_fitness"] >= rep.history[0]["best_overall_fitness"]

    # Real paired XOT mini-match smoke test with BatchedPUCTPlayer vs CppPVSPlayer(depth=1)
    tiny_hopf = HopfOthelloNet(
        HopfConfig(spinor_channels=4, num_stages=2, stage_hidden=24, phase_head_hidden=24)
    ).eval()
    openings = generate_balanced_xot_openings(num_openings=1, ply=8, seed=42, eval_depth=0)
    real_rep = evolve_search_params(
        model=tiny_hopf,
        opponent=CppPVSPlayer(depth=1),
        openings=openings,
        num_simulations=6,
        batch_leaves=2,
        exact_endgame_empties=6,
        generations=1,
        pop_size=2,
        max_mpc_stage=1,
        device=torch.device("cpu"),
        seed=42,
    )
    assert real_rep.total_evaluations >= 1
    assert math.isfinite(real_rep.best_elo)


def test_real_hopfv5_live_integration_r1_r2_r3_and_proxy() -> None:
    """Verify live integration with `HopfV5SpinorNet`: exact MAC cap repair, exact D4 (<1e-4), and 1-epoch proxy."""
    validator = RuleBasedValidator(max_macs=10_750_000, family="hopfv5", exact_mac_check=True)
    oversized_v5 = ArchGenome(
        complex_dim=48,
        num_blocks=5,
        num_heads=4,
        ffn_mult=2.5,
        stem_ray_channels=6,
        use_perimeter_stem=True,
        use_plaquette_stem=True,
        attn_mode="hermitian_ctc",
        use_stuart_landau=True,
        use_meta_plasticity=True,
        use_z2_soliton=True,
        family="hopfv5",
    )
    vres = validator.validate_and_repair(oversized_v5)
    assert vres.valid is True
    model = vres.genome.build_model("hopfv5")
    exact_macs = int(model.exact_mac_breakdown()["total_macs"])
    assert exact_macs == vres.estimated_macs
    assert exact_macs <= 10_750_000

    # Exact D4 equivariance verification (< 1e-4) on live HopfV5SpinorNet
    d4_res = verify_d4_equivariance(model, tol=1e-4, perturb_zero_init=True, seed=23)
    assert d4_res["passed"] is True, f"HopfV5 failed exact D4 check: {d4_res}"

    # Fast 1-epoch real proxy evaluation on HopfV5SpinorNet
    ds = generate_xot_dataset(num_games=4, search_depth=1, exact_empties=4, seed=23)
    train_ds, val_ds = split_dataset_by_game(ds, val_frac=0.25, seed=23)
    entry = evaluate_genome_proxy(
        genome=vres.genome,
        train_ds=train_ds,
        val_ds=val_ds,
        device=torch.device("cpu"),
        proxy_epochs=1,
        batch_size=32,
        max_macs=10_750_000,
        use_amp=False,
        augment_d4=False,
        seed=23,
        throughput_iters=3,
    )
    assert entry.total_macs == exact_macs
    assert math.isfinite(entry.val_mae)
    assert entry.boards_per_sec > 0.0

