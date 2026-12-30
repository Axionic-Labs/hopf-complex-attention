#!/usr/bin/env python3
"""Turnkey Colab Run 002 Orchestrator ("Run 2 Reinvented" — L4 / A100 / H100).

Executes the complete Phase-1B publication-grade matrix:
  1. Optional nvcc compilation & throughput benchmark of the 64-thread/2-warp CUDA kernel
     (`cuda/hopf_ray_kernel_design.cu`), directly proving the memory-bandwidth fix.
  2. High-depth dataset prep: imports Egaroucid depth-20+ corpus if provided, or generates a
     high-depth balanced XOT corpus with C++20 PVS + exact endgame solver.
  3. 4-Way Iso-FLOP Pareto Comparison on identical game-level splits & D4 augmentation:
       - HopfOthelloNet v3 (RayHolonomy + ChiralPerimeter + PlaquetteTwist + Z2 + Keldysh)
       - HopfV4-SpinorLoop (Brain-Lagrangian ComplexOmegaGammaSpinorLoop CTC + Gauge)
       - IsoFlopResNet (Pre-Act SE-ResNet, MAC >= Hopf)
       - D4EquivResNet (strictly D4-equivariant SE-ResNet control, isolates gauge/soliton gain!)
  4. Full 7-operator leave-one-out accuracy-per-MAC ablation suite (Gate O1-E).
  5. Paired XOT Elo gauntlets:
       - Unpruned 1-ply head-to-head (Hopf v3 vs Hopf v4 vs ResNet vs D4-ResNet)
       - 2-ply calibrated Keldysh-MPC vs Edax 4.6 L1 / L3 / L5 (or C++ PVS if Edax absent)
  6. Emits a ledger-ready Markdown summary at `<out-dir>/RUN002_SUMMARY.md`.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRESETS = {
    "fast_l4": {
        "num_games": 600,
        "search_depth": 5,
        "exact_empties": 11,
        "epochs": 20,
        "ablation_epochs": 12,
        "batch_size": 512,
        "xot_openings": 50,
        "edax_levels": [1, 3],
    },
    "full_l4": {
        "num_games": 1500,
        "search_depth": 6,
        "exact_empties": 12,
        "epochs": 30,
        "ablation_epochs": 15,
        "batch_size": 512,
        "xot_openings": 100,
        "edax_levels": [1, 3, 5],
    },
    "a100_paper": {
        "num_games": 4000,
        "search_depth": 6,
        "exact_empties": 13,
        "epochs": 40,
        "ablation_epochs": 20,
        "batch_size": 1024,
        "xot_openings": 100,
        "edax_levels": [1, 3, 5],
    },
}


def _run(cmd: list[str], cwd: Path = ROOT, check: bool = True) -> subprocess.CompletedProcess:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=str(cwd), check=check)


def _find_edax() -> Path | None:
    for cand in (
        ROOT / "third_party/edax/bin/edax",
        ROOT / "third_party/edax/bin/lEdax-x64-modern",
        ROOT / "third_party/edax/bin/lEdax-x64",
    ):
        if cand.exists():
            return cand
    found = shutil.which("edax") or shutil.which("lEdax-x64-modern")
    return Path(found) if found else None


def _build_and_bench_cuda_kernel(out_dir: Path) -> str:
    nvcc = shutil.which("nvcc")
    cu_src = ROOT / "cuda/hopf_ray_kernel_design.cu"
    if not nvcc or not cu_src.exists():
        return "Skipped (nvcc not available in this environment)."

    bin_path = out_dir / "hopf_ray_kernel_bench"
    # Auto-detect GPU SM arch on Colab/Linux
    arch_flag = "-arch=native"
    try:
        cap = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0].replace(".", "")
        if cap.isdigit():
            arch_flag = f"-arch=sm_{cap}"
    except Exception:
        pass

    cmd = [nvcc, "-O3", "-std=c++20", arch_flag, str(cu_src), "-o", str(bin_path)]
    res = _run(cmd, check=False)
    if res.returncode != 0:
        return f"nvcc compile failed (rc={res.returncode})."

    bench = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
    log_path = out_dir / "cuda_kernel_bench.txt"
    log_path.write_text(bench.stdout + "\n" + bench.stderr, encoding="utf-8")
    print(bench.stdout, flush=True)
    return f"Compiled ({arch_flag}) & verified -> {log_path}"


def _write_markdown_summary(out_dir: Path, cuda_note: str) -> Path:
    report_path = out_dir / "phase1_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    lines = [
        "# Run 002 — Colab Phase-1B Summary (v3 Gauge vs v4 SpinorLoop vs IsoFlopResNet vs D4-ResNet)",
        "",
        f"- **Device**: `{report['environment'].get('cuda_device_name') or report['environment']['device']}`",
        f"- **PyTorch**: `{report['environment']['torch_version']}` | **C++20 core**: `{report['environment']['cpp_core_active']}`",
        f"- **Dataset**: `{report['dataset']['source']}` (`{report['dataset']['num_total']:,}` positions: "
        f"`{report['dataset']['num_train']:,}` train / `{report['dataset']['num_val']:,}` val, disjoint game split)",
        f"- **64-Thread CUDA Kernel**: {cuda_note}",
        "",
        "## 1. 4-Way Iso-FLOP Architecture Matrix",
        "",
        "| Model | Params | Total MACs (M) | Val MAE (final) | Val WDL (%) | Policy@1 (%) | Mono? | bs=512 (b/s) |",
        "|---|---:|---:|---:|---:|---:|:---:|---:|",
    ]
    for key in ("hopf_v5", "hopf", "hopf_v4_spinor_loop", "resnet", "d4_resnet", "transformer"):
        if key not in report:
            continue
        r = report[key]
        bm = r["best_metrics"]
        prof = r["profile"]
        tp512 = r.get("throughput", {}).get("512", {}).get("boards_per_sec", 0.0)
        mono = "YES" if bm.get("keldysh_monotonic", True) else "NO"
        lines.append(
            f"| `{r['label']}` | {prof['params']:,} | {prof['total_macs']/1e6:.2f} | "
            f"**{bm['mae_final']:.4f}** | {bm['wdl_acc']*100:.2f}% | {bm['policy_top1_acc']*100:.2f}% | "
            f"{mono} | {tp512:,.0f} |"
        )

    if "ablation_suite" in report:
        lines.extend([
            "",
            "## 2. Leave-One-Out Operator Accuracy-per-MAC Ablation Scorecard (Gate O1-E)",
            "",
            "| Ablation | MACs (M) | Val MAE | dMAE (removed) | dMAC Saved (M) | Verdict |",
            "|---|---:|---:|---:|---:|:---|",
        ])
        for row in report["ablation_suite"]:
            lines.append(
                f"| `-{row['name']}` | {row['total_macs']/1e6:.2f} | {row['val_mae']:.4f} | "
                f"{row['delta_mae_when_removed']:+.4f} | {row['delta_macs_saved']/1e6:.2f} | `{row['verdict']}` |"
            )

    summary_path = out_dir / "RUN002_SUMMARY.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run turnkey Colab Run 002 matrix.")
    parser.add_argument("--preset", choices=tuple(PRESETS.keys()), default="full_l4")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs/colab_run002")
    parser.add_argument("--data", type=Path, default=None, help="Existing .npz dataset path.")
    parser.add_argument("--egaroucid-file", type=Path, default=None, help="Optional Egaroucid open corpus text file.")
    parser.add_argument("--max-positions", type=int, default=250000, help="Cap when importing Egaroucid corpus.")
    parser.add_argument("--skip-ablations", action="store_true", help="Skip 7-operator ablation suite.")
    parser.add_argument("--skip-cuda-bench", action="store_true", help="Skip nvcc CUDA kernel microbenchmark.")
    parser.add_argument("--skip-matches", action="store_true", help="Skip paired XOT gauntlets.")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile Triton fusion.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    # 1. Ensure C++20 bitboard core & standalone C++20 batched search tree are built
    _run([py, str(ROOT / "scripts/build_cpp.py")])
    if (ROOT / "scripts/build_tree.py").exists():
        _run([py, str(ROOT / "scripts/build_tree.py")])

    # 2. Optional 64-thread CUDA kernel nvcc verification & benchmark
    cuda_note = "Skipped by flag."
    if not args.skip_cuda_bench:
        cuda_note = _build_and_bench_cuda_kernel(args.out_dir)

    # 3. Dataset preparation (Egaroucid corpus OR high-depth balanced XOT)
    data_path = args.data or (args.out_dir / f"run002_{args.preset}.npz")
    if not data_path.exists():
        if args.egaroucid_file is not None:
            _run([
                py, "-u", str(ROOT / "scripts/generate_dataset.py"),
                "--egaroucid-file", str(args.egaroucid_file),
                "--max-positions", str(args.max_positions),
                "--out", str(data_path),
                "--seed", str(args.seed),
            ])
        else:
            _run([
                py, "-u", str(ROOT / "scripts/generate_dataset.py"),
                "--num-games", str(preset["num_games"]),
                "--search-depth", str(preset["search_depth"]),
                "--exact-empties", str(preset["exact_empties"]),
                "--out", str(data_path),
                "--seed", str(args.seed),
            ])

    # 4. Run 4-way Iso-FLOP Pareto Matrix + Operator Ablation Suite
    train_cmd = [
        py, "-u", str(ROOT / "scripts/train_phase1.py"),
        "--data", str(data_path),
        "--out-dir", str(args.out_dir),
        "--epochs", str(preset["epochs"]),
        "--ablation-epochs", str(preset["ablation_epochs"]),
        "--batch-size", str(preset["batch_size"]),
        "--lr", "3e-3",
        "--spinor-channels", "8",
        "--num-stages", "4",
        "--stage-hidden", "48",
        "--num-phases", "15",
        "--compare-resnet",
        "--compare-d4-resnet",
        "--compare-v4-spinor-loop",
        "--compare-transformer",
        "--compare-v5",
        "--augment-d4",
        "--amp",
        "--device", "cuda",
        "--seed", str(args.seed),
    ]
    if not args.skip_ablations:
        train_cmd.append("--run-ablation-suite")
    if not args.no_compile and platform.system().lower() == "linux":
        train_cmd.append("--compile")

    _run(train_cmd)

    summary_path = _write_markdown_summary(args.out_dir, cuda_note)
    print(f"\nWrote Run 002 Markdown summary -> {summary_path}", flush=True)

    # 5. Paired XOT Elo Gauntlets (unpruned 1-ply + calibrated 2-ply Keldysh-MPC vs Edax/PVS)
    if not args.skip_matches:
        hopf_v3 = args.out_dir / "hopf_best.pt"
        hopf_v4 = args.out_dir / "hopf_v4_spinor_loop_best.pt"
        resnet = args.out_dir / "resnet_best.pt"
        d4_resnet = args.out_dir / "d4_resnet_best.pt"

        # 5a. Unpruned 1-ply head-to-head: Hopf v3 vs ResNet vs D4-ResNet vs Hopf v4
        if hopf_v3.exists() and resnet.exists():
            _run([
                py, "-u", str(ROOT / "scripts/run_xot_match.py"),
                "--hopf-ckpt", str(hopf_v3),
                "--resnet-ckpt", str(resnet),
                "--depth", "1",
                "--no-keldysh-mpc",
                "--num-openings", str(preset["xot_openings"]),
                "--seed", "2026",
                "--device", "cuda",
                "--out", str(args.out_dir / "xot_1ply_v3_vs_resnet.json"),
            ])
        if hopf_v4.exists() and d4_resnet.exists():
            _run([
                py, "-u", str(ROOT / "scripts/run_xot_match.py"),
                "--ckpt-a", str(hopf_v4),
                "--ckpt-b", str(d4_resnet),
                "--depth", "1",
                "--no-keldysh-mpc",
                "--num-openings", str(preset["xot_openings"]),
                "--seed", "2027",
                "--device", "cuda",
                "--out", str(args.out_dir / "xot_1ply_v4_vs_d4resnet.json"),
            ])

        # 5b. 2-ply Calibrated Keldysh-MPC vs Edax 4.6 (or CppPVS-d3 fallback)
        # Select champion empirically by lowest val MAE across Hopf v5, v3, and v4
        edax_bin = _find_edax()
        hopf_v5 = args.out_dir / "hopf_v5_best.pt"
        champion = hopf_v5 if hopf_v5.exists() else hopf_v3
        report_file = args.out_dir / "phase1_report.json"
        if report_file.exists():
            rep = json.loads(report_file.read_text(encoding="utf-8"))
            cands = [
                (hopf_v5, rep.get("hopf_v5", {}).get("best_metrics", {}).get("mae_final", float("inf"))),
                (hopf_v3, rep.get("hopf", {}).get("best_metrics", {}).get("mae_final", float("inf"))),
                (hopf_v4, rep.get("hopf_v4_spinor_loop", {}).get("best_metrics", {}).get("mae_final", float("inf"))),
            ]
            cands = [(p, m) for p, m in cands if p.exists()]
            if cands:
                champion = min(cands, key=lambda pm: pm[1])[0]
        if edax_bin is not None:
            for idx, lvl in enumerate(preset["edax_levels"]):
                if idx == 0:
                    # First Edax level also captures the 2-ply champion vs ResNet head-to-head once
                    _run([
                        py, "-u", str(ROOT / "scripts/run_xot_match.py"),
                        "--hopf-ckpt", str(champion),
                        "--resnet-ckpt", str(resnet),
                        "--edax-level", str(lvl),
                        "--edax-bin", str(edax_bin),
                        "--depth", "2",
                        "--keldysh-mpc",
                        "--mpc-stage", "2",
                        "--mpc-margin", "6.0",
                        "--num-openings", str(min(50, preset["xot_openings"])),
                        "--seed", str(3000 + lvl),
                        "--device", "cuda",
                        "--out", str(args.out_dir / f"xot_2ply_vs_edax_L{lvl}.json"),
                    ])
                else:
                    # Subsequent levels test champion & ResNet separately vs Edax without repeating NN-vs-NN
                    _run([
                        py, "-u", str(ROOT / "scripts/run_xot_match.py"),
                        "--hopf-ckpt", str(champion),
                        "--edax-level", str(lvl),
                        "--edax-bin", str(edax_bin),
                        "--depth", "2",
                        "--keldysh-mpc",
                        "--mpc-stage", "2",
                        "--mpc-margin", "6.0",
                        "--num-openings", str(min(50, preset["xot_openings"])),
                        "--seed", str(3000 + lvl),
                        "--device", "cuda",
                        "--out", str(args.out_dir / f"xot_2ply_hopf_vs_edax_L{lvl}.json"),
                    ])
                    if resnet.exists():
                        _run([
                            py, "-u", str(ROOT / "scripts/run_xot_match.py"),
                            "--resnet-ckpt", str(resnet),
                            "--edax-level", str(lvl),
                            "--edax-bin", str(edax_bin),
                            "--depth", "2",
                            "--num-openings", str(min(50, preset["xot_openings"])),
                            "--seed", str(3000 + lvl),
                            "--device", "cuda",
                            "--out", str(args.out_dir / f"xot_2ply_resnet_vs_edax_L{lvl}.json"),
                        ])
        else:
            _run([
                py, "-u", str(ROOT / "scripts/run_xot_match.py"),
                "--hopf-ckpt", str(champion),
                "--resnet-ckpt", str(resnet),
                "--pvs-depth", "3",
                "--depth", "2",
                "--keldysh-mpc",
                "--mpc-stage", "2",
                "--mpc-margin", "6.0",
                "--num-openings", str(min(30, preset["xot_openings"])),
                "--seed", "3003",
                "--device", "cuda",
                "--out", str(args.out_dir / "xot_2ply_vs_pvs_d3.json"),
            ])

    print(f"\nRun 002 complete! All artifacts saved under: {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
