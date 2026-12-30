"""Verification Suite for Official 1,000-Game World-#1 Certification Gauntlet & Rung-4 Launcher.

Tests:
  1. Pentanomial Wald SPRT math (`+50 Elo` -> `ACCEPT_H1`, `-50 Elo` -> `ACCEPT_H0`,
     `0 Elo` -> `INCONCLUSIVE`, plus finite-LLR sweep edge case).
  2. 10,000-resample paired bootstrap 95% Elo CI accuracy, determinism, and width scaling,
     plus exact two-sided pentanomial z-test and exact binomial McNemar p-value.
  3. Multi-shard (4-GPU) JSON + JSONL transcript merger verifying exact summed statistics,
     weighted move clocks, and deterministic `(opening_idx, game_in_pair)` transcript sorting.
  4. Strict equal-clock (`bot_ms_per_move <= opp_ms_per_move`) certification enforcement in
     `evaluate_world1_certification`.
  5. Live `--smoke` end-to-end execution of `scripts/run_world1_certification_gauntlet.py`
     (8 paired games across 2 CPU shards vs `pvs:1`, verifying sharding + merge + JSONL + stats).
  6. `scripts/launch_rung4_world1_cert.sh` pure-LF byte check, `bash -n`, and `--dry-run`.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import run_world1_certification_gauntlet as cert  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Pentanomial Wald SPRT Math
# ---------------------------------------------------------------------------


def test_pentanomial_sprt_decisions() -> None:
    """Verify SPRT: +50 Elo -> ACCEPT_H1, -50 Elo -> ACCEPT_H0, 0 Elo -> INCONCLUSIVE."""
    # ~+50 Elo over 500 pairs (1,000 games): score_rate = 571.5 / 1000 = 0.5715
    # WW=150, WD=63, WL_DD=165, LD=42, LL=80 -> sum=500, mean=(150 + 47.25 + 82.5 + 10.5)/500 = 0.5805 (~+56.5 Elo)
    po_plus50 = {"WW": 150, "WD": 63, "WL_DD": 165, "LD": 42, "LL": 80}
    sp_hi = cert.compute_pentanomial_sprt(po_plus50, elo0=0.0, elo1=20.0, alpha=0.05, beta=0.05)
    assert sp_hi["decision"] == "ACCEPT_H1"
    assert sp_hi["llr"] >= sp_hi["upper_bound"]
    assert math.isfinite(sp_hi["llr"])

    # ~-50 Elo over 500 pairs (mirror of above)
    po_minus50 = {"WW": 80, "WD": 42, "WL_DD": 165, "LD": 63, "LL": 150}
    sp_lo = cert.compute_pentanomial_sprt(po_minus50, elo0=0.0, elo1=20.0, alpha=0.05, beta=0.05)
    assert sp_lo["decision"] == "ACCEPT_H0"
    assert sp_lo["llr"] <= sp_lo["lower_bound"]

    # Exact 0 Elo over 200 pairs (400 games): symmetric -> INCONCLUSIVE
    po_zero = {"WW": 40, "WD": 20, "WL_DD": 80, "LD": 20, "LL": 40}
    sp_zero = cert.compute_pentanomial_sprt(po_zero, elo0=0.0, elo1=20.0, alpha=0.05, beta=0.05)
    assert sp_zero["decision"] == "INCONCLUSIVE"
    assert sp_zero["lower_bound"] < sp_zero["llr"] < sp_zero["upper_bound"]

    # Edge case: 100% sweep must never NaN/div-by-zero and must ACCEPT_H1 cleanly
    po_sweep = {"WW": 60, "WD": 0, "WL_DD": 0, "LD": 0, "LL": 0}
    sp_sw = cert.compute_pentanomial_sprt(po_sweep, elo0=0.0, elo1=20.0, alpha=0.05, beta=0.05)
    assert math.isfinite(sp_sw["llr"]) and sp_sw["llr"] > sp_sw["upper_bound"]
    assert sp_sw["decision"] == "ACCEPT_H1"


# ---------------------------------------------------------------------------
# 2. 10,000-Resample Paired Bootstrap CI + Pentanomial z & McNemar Tests
# ---------------------------------------------------------------------------


def test_paired_bootstrap_elo_ci95_accuracy_and_pvalues() -> None:
    """Verify 10K-resample paired bootstrap CI accuracy, determinism, scaling, & exact p-values."""
    po_small = {"WW": 18, "WD": 6, "WL_DD": 14, "LD": 4, "LL": 8}  # 50 pairs (~+60 Elo)
    po_large = {k: v * 10 for k, v in po_small.items()}            # 500 pairs (same mean, ~3.16x tighter CI)

    s_small = cert.pair_outcomes_to_scores(po_small)
    s_large = cert.pair_outcomes_to_scores(po_large)
    true_mean = sum(s_large) / len(s_large)
    true_elo = cert._score_to_elo(true_mean)

    lo_s1, hi_s1 = cert.compute_paired_bootstrap_elo_ci95(s_small, n_boot=10_000, seed=77)
    lo_s2, hi_s2 = cert.compute_paired_bootstrap_elo_ci95(s_small, n_boot=10_000, seed=77)
    lo_l, hi_l = cert.compute_paired_bootstrap_elo_ci95(s_large, n_boot=10_000, seed=77)

    # Strict seed determinism
    assert lo_s1 == pytest.approx(lo_s2, abs=1e-9)
    assert hi_s1 == pytest.approx(hi_s2, abs=1e-9)

    # Brackets true Elo cleanly and narrows by ~sqrt(10) at 10x sample size
    assert lo_s1 < true_elo < hi_s1
    assert lo_l < true_elo < hi_l
    width_s = hi_s1 - lo_s1
    width_l = hi_l - lo_l
    assert 2.5 < (width_s / width_l) < 4.0

    # Compare 10K bootstrap CI with analytical paired CI at N=500 pairs (should agree closely!)
    wins = 2 * po_large["WW"] + po_large["WD"] + po_large["WL_DD"]
    draws = po_large["WD"] + po_large["LD"]
    losses = 2 * po_large["LL"] + po_large["LD"] + po_large["WL_DD"]
    elo_ana, ana_lo, ana_hi = cert.compute_elo_and_ci95(s_large, wins, draws, losses)
    assert abs(elo_ana - true_elo) < 1.0
    assert abs(lo_l - ana_lo) < 5.0 and abs(hi_l - ana_hi) < 5.0

    # Exact Pentanomial z-test & exact McNemar binomial test
    zm_large = cert.compute_pentanomial_z_and_mcnemar(po_large)
    assert zm_large["pentanomial_z"] > 4.0
    assert zm_large["p_value_pentanomial"] < 1e-4
    assert zm_large["p_value_mcnemar"] < 1e-4

    # Exact 50/50 split must yield z = 0, p_pent = 1.0, p_mcnemar = 1.0
    zm_tie = cert.compute_pentanomial_z_and_mcnemar({"WW": 25, "WD": 10, "WL_DD": 30, "LD": 10, "LL": 25})
    assert zm_tie["pentanomial_z"] == pytest.approx(0.0, abs=1e-6)
    assert zm_tie["p_value_pentanomial"] == pytest.approx(1.0, abs=1e-6)
    assert zm_tie["p_value_mcnemar"] == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 3. Multi-Shard JSON + JSONL Transcript Merger
# ---------------------------------------------------------------------------


def test_multi_shard_json_and_jsonl_merge(tmp_path: Path) -> None:
    """Verify 4-shard exact merger of W-D-L, pentanomials, move clocks, SPRT, bootstrap, & sorted JSONL."""
    shard_jsons: list[Path] = []
    shard_jsonls: list[Path] = []

    # 4 shards x 50 openings (100 games) = 400 games total, interleaved opening_idx = r, r+4, r+8, ...
    for r in range(4):
        sj = tmp_path / f"shard_{r}.json"
        st = tmp_path / f"shard_{r}.jsonl"
        sj.write_text(
            json.dumps(
                {
                    "opponent": "Egaroucid-5s(t=4)",
                    "spec": "egaroucid:5s",
                    "control_mode": "wall_clock",
                    "status": "completed",
                    "rank": r,
                    "world": 4,
                    "games": 100,
                    "wins": 60,
                    "draws": 4,
                    "losses": 36,
                    "disc_sum": 420.0,
                    "avg_disc_diff": 4.2,
                    "bot_elapsed_sec": 10_800.0,  # 10800s / 2400 moves = 4500.0 ms/move
                    "bot_moves": 2400,
                    "bot_ms_per_move": 4500.0,
                    "opp_elapsed_sec": 12_000.0,  # 12000s / 2400 moves = 5000.0 ms/move
                    "opp_moves": 2400,
                    "opp_ms_per_move": 5000.0,
                    "pair_outcomes": {"WW": 18, "WD": 4, "WL_DD": 20, "LD": 0, "LL": 8},
                    "fast_frontier_used": True,
                    "book_used": True,
                    "exact_endgame": 24,
                    "wdl_endgame": 30,
                }
            ),
            encoding="utf-8",
        )
        lines = []
        for k in range(3):
            op_idx = r + 4 * k
            for g_in_pair in (0, 1):
                lines.append(
                    json.dumps(
                        {
                            "opening_idx": op_idx,
                            "game_in_pair": g_in_pair,
                            "disc_diff_bot": 4,
                            "moves": ["f5", "d6"],
                            "shard_rank": r,
                        }
                    )
                )
        st.write_text("\n".join(lines) + "\n", encoding="utf-8")
        shard_jsons.append(sj)
        shard_jsonls.append(st)

    out_json = tmp_path / "eval_egaroucid_5s.json"
    out_jsonl = tmp_path / "transcripts" / "egaroucid_5s_games.jsonl"
    merged = cert.merge_certification_shards(
        shard_jsons,
        shard_jsonls,
        out_json=out_json,
        out_transcript_jsonl=out_jsonl,
        opp_spec="egaroucid:5s",
        n_boot=10_000,
        clock_slack=1.00,
        seed=42,
    )

    assert merged["status"] == "completed"
    assert merged["games"] == 400
    assert merged["wins"] == 240 and merged["draws"] == 16 and merged["losses"] == 144
    assert merged["score_rate"] == pytest.approx(0.62, abs=1e-4)
    assert merged["avg_disc_diff"] == pytest.approx(4.2, abs=1e-4)
    assert merged["bot_ms_per_move"] == pytest.approx(4500.0, abs=1e-2)
    assert merged["opp_ms_per_move"] == pytest.approx(5000.0, abs=1e-2)
    assert merged["clock_ratio"] == pytest.approx(0.90, abs=1e-4)
    assert merged["bot_ms_le_opp_ms"] is True
    assert merged["sprt"]["decision"] == "ACCEPT_H1"
    assert merged["elo_ci95_bootstrap"][0] > 40.0
    assert merged["p_value_pentanomial"] < 1e-5
    assert merged["p_value_mcnemar"] < 1e-5
    assert merged["num_shards"] == 4
    assert merged["exact_endgame"] == 24 and merged["wdl_endgame"] == 30

    # Verify merged JSONL is strictly sorted by (opening_idx, game_in_pair)
    tr_records = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(tr_records) == 24
    keys = [(r["opening_idx"], r["game_in_pair"]) for r in tr_records]
    assert keys == sorted(keys)


# ---------------------------------------------------------------------------
# 4. Strict Equal-Clock (`bot_ms_le_opp_ms`) Certification Enforcement
# ---------------------------------------------------------------------------


def test_strict_equal_clock_enforcement() -> None:
    """Verify wall-clock violation (`bot_ms > opp_ms`) rejects WORLD_NUMBER_1_CERTIFIED."""
    base_match = {
        "opponent": "Egaroucid-1s(t=4)",
        "spec": "egaroucid:1s",
        "control_mode": "wall_clock",
        "status": "completed",
        "games": 1000,
        "elo_diff": 48.5,
        "elo_ci95_bootstrap": [28.0, 69.0],
        "p_value_pentanomial": 1e-7,
        "sprt": {"decision": "ACCEPT_H1", "llr": 12.4},
        "bot_ms_per_move": 940.0,
        "opp_ms_per_move": 1000.0,
        "clock_ratio": 0.94,
    }

    # Strictly within equal clock -> CERTIFIED!
    v_pass = cert.evaluate_world1_certification([base_match], clock_slack=1.00, require_official_egaroucid=True)
    assert v_pass["WORLD_NUMBER_1_CERTIFIED"] is True
    assert v_pass["per_match_checks"][0]["bot_ms_le_opp_ms"] is True

    # Even 3% over opponent's clock -> STRICT REJECTION!
    violated = dict(base_match, bot_ms_per_move=1030.0, opp_ms_per_move=1000.0, clock_ratio=1.03)
    v_fail = cert.evaluate_world1_certification([violated], clock_slack=1.00, require_official_egaroucid=True)
    assert v_fail["WORLD_NUMBER_1_CERTIFIED"] is False
    assert v_fail["per_match_checks"][0]["bot_ms_le_opp_ms"] is False
    assert v_fail["per_match_checks"][0]["equal_clock_pass"] is False

    # Missing Egaroucid (only pvs:1) cannot certify World #1 when require_official_egaroucid=True
    pvs_only = dict(base_match, opponent="CppPVS-d1", spec="pvs:1", control_mode="fixed_depth")
    v_no_eg = cert.evaluate_world1_certification([pvs_only], clock_slack=1.00, require_official_egaroucid=True)
    assert v_no_eg["WORLD_NUMBER_1_CERTIFIED"] is False


# ---------------------------------------------------------------------------
# 5. Live `--smoke` End-to-End Run (8 Games, 2 Parallel CPU Shards vs pvs:1)
# ---------------------------------------------------------------------------


def test_world1_cert_gauntlet_smoke_end_to_end(tmp_path: Path) -> None:
    """Run live 2-shard 8-game CPU smoke test and verify report, JSONL transcripts, & stats."""
    out_dir = tmp_path / "cert_smoke"
    report = cert.main(["--smoke", "--device", "cpu", "--out-dir", str(out_dir)])

    report_path = out_dir / "certification_report.json"
    eval_path = out_dir / "eval_pvs_1.json"
    tr_path = out_dir / "transcripts" / "pvs_1_games.jsonl"
    assert report_path.is_file()
    assert eval_path.is_file()
    assert tr_path.is_file()

    assert report["games_per_opponent"] == 8
    assert report["shards_per_opponent"] == 2
    assert isinstance(report["WORLD_NUMBER_1_CERTIFIED"], bool)
    assert len(report["matches"]) == 1

    m = report["matches"][0]
    assert m["status"] == "completed"
    assert m["games"] == 8
    assert m["num_pairs"] == 4
    assert m["num_shards"] == 2
    assert m["wins"] + m["draws"] + m["losses"] == 8
    assert sum(m["pair_outcomes"].values()) == 4
    assert m["bootstrap_resamples"] == 10_000
    assert len(m["elo_ci95_bootstrap"]) == 2
    assert m["sprt"]["decision"] in ("ACCEPT_H1", "ACCEPT_H0", "INCONCLUSIVE")
    assert 0.0 <= m["p_value_pentanomial"] <= 1.0
    assert 0.0 <= m["p_value_mcnemar"] <= 1.0
    assert m["bot_moves"] > 0 and m["opp_moves"] > 0

    # Verify all 8 game transcripts are archived cleanly & deterministically ordered
    lines = [json.loads(ln) for ln in tr_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 8
    assert [(r["opening_idx"], r["game_in_pair"]) for r in lines] == [
        (0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1),
    ]
    for rec in lines:
        assert rec["result_bot"] in ("W", "D", "L")
        assert len(rec["moves"]) >= 1  # Untrained smoke bots can legally wipe out in <10 moves
        assert rec["bot_time_ms"] >= 0.0 and rec["opp_time_ms"] >= 0.0


# ---------------------------------------------------------------------------
# 6. `scripts/launch_rung4_world1_cert.sh` Pure LF, `bash -n`, & `--dry-run`
# ---------------------------------------------------------------------------


def test_launch_rung4_script_lf_and_dry_run(tmp_path: Path) -> None:
    """Verify `launch_rung4_world1_cert.sh` has 0 CR bytes, passes `bash -n`, & runs `--dry-run`."""
    sh_path = _SCRIPTS / "launch_rung4_world1_cert.sh"
    assert sh_path.is_file()
    raw = sh_path.read_bytes()
    assert raw.count(b"\r") == 0, "launch_rung4_world1_cert.sh must have pure LF line endings!"

    bash_bin = None
    if sys.platform == "win32":
        for cand in (
            r"C:\Program Files\Git\usr\bin\bash.exe",
            r"C:\Program Files\Git\bin\bash.exe",
        ):
            if Path(cand).is_file():
                bash_bin = cand
                break
    if bash_bin is None:
        bash_bin = shutil.which("bash")

    if bash_bin:
        import os

        res_n = subprocess.run([bash_bin, "-n", sh_path.as_posix()], capture_output=True, text=True)
        assert res_n.returncode == 0, f"bash -n failed: {res_n.stderr}"

        env = dict(os.environ)
        bash_dir = str(Path(bash_bin).parent)
        env["PATH"] = bash_dir + os.pathsep + env.get("PATH", "")
        env["PYTHON_BIN"] = Path(sys.executable).as_posix()
        cert_dry = tmp_path / "cert_dry"
        res_dry = subprocess.run(
            [
                bash_bin,
                sh_path.as_posix(),
                "--extend-rl-hours", "24.0",
                "--build-book",
                "--certify",
                "--cert-out-dir", cert_dry.as_posix(),
                "--dry-run",
            ],
            cwd=str(_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        assert res_dry.returncode == 0, f"dry-run failed: {res_dry.stderr}\n{res_dry.stdout}"
        assert (cert_dry / "certification_dry_run_plan.json").is_file()
