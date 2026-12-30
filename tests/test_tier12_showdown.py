"""CPU-only unit & smoke tests for Tier-1/2 Showdown & Stage-3 Stabilized Edax-L15 Self-Play."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import run_stage3_push_l15 as stage3  # noqa: E402
import run_tier12_edax_showdown as showdown  # noqa: E402
from othello_hopf.bench.profiler import profile_model  # noqa: E402
from othello_hopf.data import generate_xot_dataset  # noqa: E402
from othello_hopf.models import (  # noqa: E402
    HopfV5Config,
    HopfV5SpinorNet,
    IsoFlopResNet,
    ResNetConfig,
)
from othello_hopf.search.fast_hybrid_search import load_model_checkpoint  # noqa: E402


def _save_tiny_hopf_v5_ckpt(path: Path, seed: int = 0) -> tuple[HopfV5SpinorNet, HopfV5Config]:
    torch.manual_seed(seed)
    cfg = HopfV5Config(
        complex_dim=16,
        num_blocks=1,
        num_heads=2,
        stem_ray_channels=2,
        use_perimeter_stem=False,
        use_plaquette_stem=False,
        use_stuart_landau=False,
        use_meta_plasticity=False,
        use_z2_soliton=False,
        use_keldysh_ladder=False,
        phase_head_hidden=16,
    )
    model = HopfV5SpinorNet(cfg).eval()
    torch.save(
        {
            "model_type": "hopf_v5",
            "config": cfg.to_dict(),
            "state_dict": model.state_dict(),
            "metrics": {"val_mae": 4.0},
            "profile": profile_model(model).to_dict(),
        },
        path,
    )
    return model, cfg


def _save_tiny_resnet_ckpt(path: Path, seed: int = 1) -> tuple[IsoFlopResNet, ResNetConfig]:
    torch.manual_seed(seed)
    cfg = ResNetConfig(channels=16, num_blocks=1, phase_head_hidden=16)
    model = IsoFlopResNet(cfg).eval()
    torch.save(
        {
            "model_type": "resnet",
            "config": cfg.to_dict(),
            "state_dict": model.state_dict(),
            "metrics": {"val_mae": 4.5},
            "profile": profile_model(model).to_dict(),
        },
        path,
    )
    return model, cfg


def test_cli_parsing_tier12_and_stage3() -> None:
    s_args = showdown.parse_args(
        [
            "--hopf-ckpt", "a.pt",
            "--rope-ckpt", "b.pt",
            "--resnet-ckpt", "c.pt",
            "--head-to-head-openings", "100",
            "--sims", "512",
            "--exact-root", "20",
            "--time-budget-ms", "150",
            "--edax-levels", "5", "8", "10", "12", "15",
            "--out", "out/showdown.json",
            "--resume",
            "--device", "cpu",
        ]
    )
    assert s_args.hopf_ckpt == "a.pt"
    assert s_args.rope_ckpt == "b.pt"
    assert s_args.resnet_ckpt == "c.pt"
    assert s_args.head_to_head_openings == 100
    assert s_args.sims == 512
    assert s_args.exact_root == 20
    assert math.isclose(s_args.time_budget_ms, 150.0)
    assert s_args.edax_levels == [5, 8, 10, 12, 15]
    assert s_args.resume is True

    r_args = stage3.parse_args(["--device", "cpu"])
    assert r_args.generations == 3
    assert r_args.games_per_gen == 350
    assert r_args.sims == 512
    assert r_args.exact_root_empties == 22
    assert r_args.exact_leaf_empties == 16
    assert math.isclose(r_args.finetune_lr, 1.2e-4)
    assert math.isclose(r_args.ema_decay, 0.995)
    assert math.isclose(r_args.anchor_mix_ratio, 0.55)
    assert r_args.edax_levels == [10, 12, 15]


def test_equal_wall_clock_simulation_calibration_cpu() -> None:
    # 1. Exact affine latency curve T(S) = 10 + 0.5 * S -> target 150ms => S = 280 -> aligned 288 or 272
    s_150 = showdown.solve_calibrated_sims([(64, 42.0), (256, 138.0)], target_ms=150.0, min_sims=32, max_sims=2048, step=16)
    assert s_150 in (272, 288)
    s_75 = showdown.solve_calibrated_sims([(64, 42.0), (256, 138.0)], target_ms=75.0, min_sims=32, max_sims=2048, step=16)
    s_300 = showdown.solve_calibrated_sims([(64, 42.0), (256, 138.0)], target_ms=300.0, min_sims=32, max_sims=2048, step=16)
    assert 32 <= s_75 < s_150 < s_300 <= 2048

    # Clamping bounds check
    assert showdown.solve_calibrated_sims([(64, 500.0)], target_ms=10.0, min_sims=32, max_sims=512, step=16) == 32
    assert showdown.solve_calibrated_sims([(64, 1.0)], target_ms=1000.0, min_sims=32, max_sims=512, step=16) == 512

    # 2. Live CPU calibration smoke test on a tiny HopfV5SpinorNet
    torch.manual_seed(7)
    cfg = HopfV5Config(
        complex_dim=16,
        num_blocks=1,
        num_heads=2,
        stem_ray_channels=2,
        use_perimeter_stem=False,
        use_stuart_landau=False,
        use_meta_plasticity=False,
        use_z2_soliton=False,
        use_keldysh_ladder=False,
        phase_head_hidden=16,
    )
    tiny_model = HopfV5SpinorNet(cfg).eval()
    cal = showdown.calibrate_sims_for_wall_clock(
        model=tiny_model,
        model_name="TinyHopfV5",
        target_ms_per_move=40.0,
        device=torch.device("cpu"),
        batch_leaves=8,
        use_cpp_tree=True,
        use_cuda_graph=False,
        use_amp=False,
        pilot_sims=(8, 16),
        min_sims=8,
        max_sims=128,
        num_probe_boards=2,
        seed=42,
    )
    assert 8 <= cal.calibrated_sims <= 128
    assert cal.measured_ms_per_move > 0.0
    assert cal.measured_sims_per_sec > 0.0
    assert cal.triton_optimized is False


def test_paired_significance_mcnemar_and_bootstrap() -> None:
    # Balanced 50/50 over 20 paired openings -> p = 1.0, Elo = 0.0
    balanced = [6, -6] * 20
    sig_bal = showdown.compute_paired_significance(balanced, n_boot=1000, seed=42)
    assert math.isclose(sig_bal.elo_diff_a, 0.0, abs_tol=1e-6)
    assert sig_bal.exact_pair_sign_p_value == 1.0
    assert sig_bal.significant_p05 is False
    assert sig_bal.bootstrap_elo_ci95[0] <= 0.0 <= sig_bal.bootstrap_elo_ci95[1]

    # Decisive 75% win rate over 100 paired openings (60 WW, 30 WL, 10 LL -> 150-50)
    decisive = [10, 8] * 60 + [8, -8] * 30 + [-10, -8] * 10
    sig_dec = showdown.compute_paired_significance(decisive, n_boot=2000, seed=42)
    assert sig_dec.elo_diff_a > 150.0
    assert sig_dec.exact_pair_sign_p_value < 1e-6
    assert sig_dec.mcnemar_p_value < 1e-6
    assert sig_dec.significant_p05 is True
    assert sig_dec.bootstrap_elo_ci95[0] > 100.0

    # Uniform sweep stays completely finite
    sweep = [12, 14] * 10
    sig_sw = showdown.compute_paired_significance(sweep, n_boot=500, seed=42)
    assert math.isfinite(sig_sw.elo_diff_a)
    assert all(math.isfinite(x) for x in sig_sw.bootstrap_elo_ci95)


def test_tier12_incremental_json_and_resume_cpu(tmp_path: Path) -> None:
    hopf_p = tmp_path / "hopf_v5.pt"
    res_p = tmp_path / "resnet.pt"
    out_json = tmp_path / "showdown_report.json"
    _save_tiny_hopf_v5_ckpt(hopf_p, seed=10)
    _save_tiny_resnet_ckpt(res_p, seed=11)

    common_argv = [
        "--hopf-ckpt", str(hopf_p),
        "--resnet-ckpt", str(res_p),
        "--modes", "h2h_sims", "h2h_time", "edax_ladder",
        "--head-to-head-openings", "1",
        "--wall-clock-openings", "1",
        "--edax-openings", "1",
        "--edax-levels", "1",
        "--edax-bin", str(tmp_path / "nonexistent_edax_force_pvs"),
        "--sims", "8",
        "--batch-leaves", "4",
        "--exact-root", "6",
        "--exact-leaf", "6",
        "--time-budget-ms", "20",
        "--cal-probe-boards", "2",
        "--bootstrap-samples", "200",
        "--out", str(out_json),
        "--device", "cpu",
        "--no-amp",
        "--no-cuda-graph",
        "--no-triton-opt",
        "--seed", "42",
    ]
    assert showdown.main(common_argv) == 0
    assert out_json.exists()

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert "HopfV5-Heavy_vs_IsoFlopResNet-Heavy" in data["equal_sims_h2h"]
    assert "HopfV5-Heavy_vs_IsoFlopResNet-Heavy" in data["equal_wall_clock_h2h"]
    assert "HopfV5-Heavy" in data["wall_clock_calibrations"]
    assert "IsoFlopResNet-Heavy" in data["wall_clock_calibrations"]
    assert "L1" in data["edax_ladder"]["HopfV5-Heavy"]
    assert "L1" in data["edax_ladder"]["IsoFlopResNet-Heavy"]
    assert data["edax_ladder_engine"]["engine"] == "CppPVS-Fallback"

    # Resume pass must complete immediately and preserve all existing match records
    assert showdown.main(common_argv + ["--resume"]) == 0
    data_resumed = json.loads(out_json.read_text(encoding="utf-8"))
    assert data_resumed["equal_sims_h2h"] == data["equal_sims_h2h"]
    assert data_resumed["equal_wall_clock_h2h"] == data["equal_wall_clock_h2h"]
    assert data_resumed["edax_ladder"] == data["edax_ladder"]


def test_stage3_ema_anchor_stabilization_cpu(tmp_path: Path) -> None:
    ckpt_in = tmp_path / "init_v5.pt"
    ckpt_out = tmp_path / "cand_ema.pt"
    model, cfg = _save_tiny_hopf_v5_ckpt(ckpt_in, seed=21)

    sp_ds = generate_xot_dataset(num_games=6, search_depth=2, exact_empties=6, seed=101, verbose=False)
    anc_ds = generate_xot_dataset(num_games=6, search_depth=2, exact_empties=6, seed=202, verbose=False)

    ema_model, info = stage3.stabilized_ema_finetune(
        model=model,
        model_type="hopf_v5",
        model_cfg_dict=cfg.to_dict(),
        selfplay_dataset=sp_ds,
        device=torch.device("cpu"),
        anchor_dataset=anc_ds,
        epochs=2,
        batch_size=32,
        lr=1.2e-4,
        ema_decay=0.98,
        anchor_mix_ratio=0.55,
        soliton_oversample=2.0,
        kl_ref_weight=0.05,
        use_amp=False,
        seed=42,
        save_ckpt_path=ckpt_out,
        verbose=False,
    )

    for p in ema_model.parameters():
        assert torch.isfinite(p).all()

    # EMA smoothly dampens parameter excursion relative to raw online weights!
    assert info["online_l2_delta"] > 0.0
    assert 0.0 < info["ema_l2_delta"] < info["online_l2_delta"]
    assert info["init_anchor_val_mae"] is not None
    assert math.isfinite(info["best_anchor_drift"])
    assert math.isclose(info["anchor_mix_ratio"], 0.55)
    assert math.isclose(info["ema_decay"], 0.98)

    # Shared checkpoint schema + clean reload via load_model_checkpoint
    assert ckpt_out.exists()
    raw_ck = torch.load(ckpt_out, map_location="cpu", weights_only=False)
    assert set(raw_ck.keys()) == {"model_type", "config", "state_dict", "metrics", "profile"}
    reloaded, _ = load_model_checkpoint(ckpt_out, device="cpu")
    for p1, p2 in zip(ema_model.parameters(), reloaded.parameters()):
        assert torch.allclose(p1, p2)
