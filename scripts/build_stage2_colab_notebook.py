#!/usr/bin/env python3
"""Generate self-contained Stage-2 Egaroucid Grandmaster Scaling Colab Notebook (A100 / L4).

Embeds the complete `othello_hopf` repository (including `egaroucid_fast.py` and
`run_stage2_egaroucid_scale.py`) into `notebooks/othello_hopf_stage2_egaroucid_colab.ipynb`
for turnkey Cloud Stage-2 execution:
  - Downloads official Egaroucid 7.5.1 Level-17 (`401 MB`) + Egaroucid 7.8.0 lv.11 vs
    Edax 4.5.5 lv.11 (`1.3 GB`) directly from GitHub Releases
  - Trains exact Iso-FLOP Scaling-Law Matrix (`10.5M` -> `63.4M` MACs):
      `HopfV5-Heavy` (`479K` P, `63.4M` MACs, float32-exact D4) vs
      `VanillaRoPE-Heavy` (`1.00M` P, `63.6M` MACs) vs
      `IsoFlopResNet-Heavy` (`1.14M` P, `66.2M` MACs) + `HopfV5-Pruned(10M)`
  - Evaluates Egaroucid Level-17 Midgame (25-56e) MAE (Gate: < 1.8 discs!) + Level-11 Policy@1
  - Runs official paired XOT gauntlets vs Edax 4.7 (`L1 / L3 / L5 / L8 / L10 / L12 / L15`)
    and equal-sims Heavy baselines at `512` / `1024` sims + `20e` exact endgame!
  - Optionally runs Stabilized Phase-2B Self-Play (`lr=1.5e-4`, `anchor=0.55`, `512 sims`, `20e exact`)
  - Exports downloadable `.zip` bundle with all checkpoints & reports.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from build_colab_notebook import build_tar_gz_b64, collect_repo_files

ROOT = Path(__file__).resolve().parents[1]


def _lines(text: str) -> list[str]:
    text = text.strip("\n")
    return text.splitlines(keepends=True) if text else []


def _md(text: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def _code(text: str, *, collapsed: bool = False) -> dict[str, Any]:
    meta: dict[str, Any] = {"cellView": "form"} if collapsed else {}
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": meta,
        "outputs": [],
        "source": _lines(text),
    }


def build_stage2_notebook(
    b64_payload: str, sha256: str, n_files: int, raw_kb: float, gz_kb: float
) -> dict[str, Any]:
    chunk_width = 100
    b64_chunks = [b64_payload[i : i + chunk_width] for i in range(0, len(b64_payload), chunk_width)]
    payload_literal = "\n".join(f'    "{c}"' for c in b64_chunks)

    cells: list[dict[str, Any]] = [
        _md(
            f"""# Othello-Hopf — Stage-2 Egaroucid Grandmaster Scaling & Edax Championship Gauntlet (`RUN-006`)

**100% Self-Contained (`{n_files}` source files, `{gz_kb:.1f}` KB compressed).** Directly scales our `Gate O1-E` winner from `123K` depth-6 positions (`Edax-L3: +133.6 Elo`) to **millions of real Egaroucid 7.5.1 Level-17 & Egaroucid 7.8 / Edax 4.5.5 Level-11 positions** and **6× compute (`10.5M → 63.4M` MACs)**:

1. **Official Egaroucid Grandmaster Data (Auto-Downloaded from GitHub Releases):**
   - `Egaroucid_Train_Data.zip` (`401.5 MB`): **Egaroucid 7.4/7.5.1 Level-17** exact evaluation pairs across all disc counts (with held-out `50K` Level-17 benchmark measuring **Midgame `25–56e` MAE** — targeting **`< 1.8` discs**!).
   - `Egaroucid_Train_Data_v0002_0.zip` (`1.3 GB`): **Egaroucid 7.8.0 lv.11 vs Edax 4.5.5 lv.11** battle transcripts (`8..24` random opening plies strictly excluded → 100% pure Level-11 grandmaster policy + exact terminal disc score!).
2. **Exact Iso-FLOP Scaling-Law Matrix (BF16 AMP, 8-Way $D_4$, Cosine + EMA Weights):**
   - **`HopfV5-Heavy`**: **`479K` params (`−52.3%` vs RoPE-Heavy)**, **`63.40M` MACs**, float32-exact $D_4$
   - **`VanillaRoPE-Heavy`**: `1,004K` params, `63.60M` MACs *(strict iso-FLOP Transformer control)*
   - **`IsoFlopResNet-Heavy`**: `1,142K` params, `66.16M` MACs *(strict iso-FLOP ResNet control)*
   - **`HopfV5-Pruned(10M)`**: `96K` params, `10.48M` MACs *(Tier-1 data-scaling anchor on identical Egaroucid splits)*
3. **Official Championship Edax 4.7 Ladder (`L1 / L3 / L5 / L8 / L10 / L12 / L15`)** + equal-sims `VanillaRoPE-Heavy` & `IsoFlopResNet-Heavy` paired XOT gauntlets (`512` / `1024` C++20 PUCT-MCTS sims + **`20e` exact endgame**).
4. **Optional Stabilized Phase-2B Self-Play Flywheel** (`lr=1.5e-4`, `anchor=0.55`, `512 sims`, `20e exact`) on top of the Egaroucid-trained champion.

> **Recommended Runtime:** **NVIDIA A100 (40/80 GB)** or **NVIDIA L4 (24 GB)**, then click **Run All**.
"""
        ),
        _md("## 1. GPU & Runtime Diagnostics"),
        _code(
            """import os, platform, subprocess, torch

_smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
if _smi.stdout:
    print(_smi.stdout)
n_cpus = os.cpu_count() or 2
has_cuda = torch.cuda.is_available()
gpu_name = torch.cuda.get_device_name(0) if has_cuda else "CPU-ONLY"
vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if has_cuda else 0.0
print(f"OS: {platform.platform()} | Python: {platform.python_version()} | PyTorch: {torch.__version__}")
print(f"CPU vCores: {n_cpus} | GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | BF16: {torch.cuda.is_bf16_supported() if has_cuda else False}")
if not has_cuda:
    raise RuntimeError("No GPU detected! Select A100 or L4 in Colab Runtime -> Change runtime type.")
"""
        ),
        _md("## 2. Self-Contained Repo Unpack & Live Stream Helper"),
        _code(
            f"""#@title Unpack embedded `othello_hopf` codebase ({n_files} files, {gz_kb:.1f} KB tar.gz)
import base64, hashlib, io, os, sys, tarfile
from pathlib import Path

USE_DRIVE = False  #@param {{type:"boolean"}}
RUN_NAME = "stage2_egaroucid_scale"  #@param {{type:"string"}}

REPO_DIR = Path("/content/othello")
REPO_DIR.mkdir(parents=True, exist_ok=True)
EXPECTED_SHA256 = "{sha256}"
REPO_TAR_GZ_B64 = (
{payload_literal}
)

gz_bytes = base64.b64decode(REPO_TAR_GZ_B64)
assert hashlib.sha256(gz_bytes).hexdigest() == EXPECTED_SHA256, "SHA-256 mismatch!"
with tarfile.open(fileobj=io.BytesIO(gz_bytes), mode="r:gz") as tf:
    tf.extractall(path=REPO_DIR)

os.chdir(REPO_DIR)
if str(REPO_DIR / "src") not in sys.path:
    sys.path.insert(0, str(REPO_DIR / "src"))

OUT_DIR = REPO_DIR / "runs" / RUN_NAME
if USE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        OUT_DIR = Path("/content/drive/MyDrive/othello_hopf_colab") / RUN_NAME
    except Exception as exc:
        print(f"[warn] Drive mount skipped ({{exc}}); using {{OUT_DIR}}")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def run_stream(cmd, env=None, check=True):
    import subprocess as _sp
    merged_env = os.environ.copy()
    merged_env["PYTHON_BIN"] = sys.executable
    merged_env["PYTHONPATH"] = str(REPO_DIR / "src") + os.pathsep + merged_env.get("PYTHONPATH", "")
    merged_env["PYTHONUNBUFFERED"] = "1"
    if env:
        merged_env.update(env)
    print(f"\\n>>> {{' '.join(str(x) for x in cmd)}}", flush=True)
    proc = _sp.Popen([str(x) for x in cmd], stdout=_sp.PIPE, stderr=_sp.STDOUT, text=True, bufsize=1, env=merged_env)
    lines = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = proc.wait()
    if check and rc != 0:
        raise _sp.CalledProcessError(rc, cmd, output="".join(lines[-80:]))
    return rc, "".join(lines)

print(f"Unpacked {n_files} files ({raw_kb:.1f} KB) -> {{REPO_DIR}} [SHA-256 OK] | OUT_DIR={{OUT_DIR}}")
""",
            collapsed=True,
        ),
        _md("## 3. Build C++20 Core (`libothello_core.so`), Arena Tree (`libothello_tree.so`), & Edax 4.7 (`eval.dat`)"),
        _code(
            """run_stream(["bash", "scripts/colab_setup_edax.sh", "--skip-pytest"], check=True)
run_stream([sys.executable, "-m", "pytest", "-q", "tests/test_stage2_egaroucid.py"], check=True)
print("[ok] C++20 engines, Edax 4.7, and Stage-2 Egaroucid tests verified!")
"""
        ),
        _md(
            """## 4. Select Stage-2 Scaling Preset

- **`fast_l4` (~45–60 min on L4):** `1.0M` Egaroucid positions (`500K` L17 + `500K` L11), `6` epochs, `HopfV5-Heavy` vs `VanillaRoPE-Heavy` vs `IsoFlopResNet-Heavy`, `40g` paired Edax `L1 / L3 / L5 / L8 / L10` gauntlets (`512` / `1024` sims, `20e` exact).
- **`full_l4` (~2.0–2.5 hr on L4, default):** `2.4M` Egaroucid positions (`1.2M` L17 + `1.2M` L11), `8` epochs, full 4-model scaling matrix (`HopfV5-Heavy`, `VanillaRoPE-Heavy`, `IsoFlopResNet-Heavy`, `HopfV5-Pruned(10M)`), `60g` paired Edax `L1 / L3 / L5 / L8 / L10 / L12 / L15` gauntlets (`512` / `1024` sims, `20e` exact).
- **`a100_championship` (~2 hr on A100):** `4.0M` Egaroucid positions (`2.0M` L17 + `2.0M` L11), `10` epochs, full 5-model matrix (including `HopfV5-Heavy-Z2`!), `60g` paired Edax `L1 / L3 / L5 / L8 / L10 / L12 / L15` gauntlets (`512` / `1024` sims, `20e` exact).
"""
        ),
        _code(
            """#@title Stage-2 Preset & Optional Stabilized Phase-2B Self-Play Toggle
PRESET = "full_l4"  #@param ["fast_l4", "full_l4", "a100_championship"]
RUN_STABILIZED_SELFPLAY = False  #@param {type:"boolean"}

STAGE2_PRESETS = {
    "fast_l4": {
        "l17_pos": 500_000,
        "l11_games": 18_000,
        "l11_max_pos": 500_000,
        "epochs": 6,
        "batch_size": 1024,
        "include_tier1": False,
        "include_z2": False,
        "openings": 20,
        "sims": 512,
        "high_sims": 1024,
        "exact_root": 20,
        "edax_levels": [1, 3, 5, 8, 10],
    },
    "full_l4": {
        "l17_pos": 1_200_000,
        "l11_games": 40_000,
        "l11_max_pos": 1_200_000,
        "epochs": 8,
        "batch_size": 1024,
        "include_tier1": True,
        "include_z2": False,
        "openings": 30,
        "sims": 512,
        "high_sims": 1024,
        "exact_root": 20,
        "edax_levels": [1, 3, 5, 8, 10, 12, 15],
    },
    "a100_championship": {
        "l17_pos": 2_000_000,
        "l11_games": 65_000,
        "l11_max_pos": 2_000_000,
        "epochs": 10,
        "batch_size": 1024,
        "include_tier1": True,
        "include_z2": True,
        "openings": 30,
        "sims": 512,
        "high_sims": 1024,
        "exact_root": 20,
        "edax_levels": [1, 3, 5, 8, 10, 12, 15],
    },
}

SCFG = STAGE2_PRESETS[PRESET]
print(f"Active Stage-2 preset: {PRESET} -> {SCFG}")
"""
        ),
        _md("## 5. Launch Stage-2 Egaroucid Grandmaster Training + Official Edax 4.7 Championship Ladder"),
        _code(
            """import os, sys

cmd = [
    sys.executable, "-u", "scripts/run_stage2_egaroucid_scale.py",
    "--out-dir", str(OUT_DIR),
    "--cache-dir", "/content/egaroucid_cache",
    "--l17-positions", str(SCFG["l17_pos"]),
    "--l11-games", str(SCFG["l11_games"]),
    "--l11-max-positions", str(SCFG["l11_max_pos"]),
    "--epochs", str(SCFG["epochs"]),
    "--batch-size", str(SCFG["batch_size"]),
    "--workers", str(min(6, max(2, (os.cpu_count() or 4) // 2))),
    "--include-tier1" if SCFG["include_tier1"] else "--no-include-tier1",
    "--include-z2" if SCFG["include_z2"] else "--no-include-z2",
    "--gauntlet-openings", str(SCFG["openings"]),
    "--gauntlet-sims", str(SCFG["sims"]),
    "--gauntlet-high-sims", str(SCFG["high_sims"]),
    "--exact-root-empties", str(SCFG["exact_root"]),
    "--exact-leaf-empties", "16",
    "--edax-levels", *[str(x) for x in SCFG["edax_levels"]],
    "--seed", "42",
]
run_stream(cmd, check=True)
"""
        ),
        _md("## 6. Optional Stabilized Phase-2B Self-Play Flywheel (Fixes Gen-3 Drift: `lr=1.5e-4`, `anchor=0.55`, `512 sims`, `20e exact`)"),
        _code(
            """import json, sys
from pathlib import Path

if RUN_STABILIZED_SELFPLAY:
    rep = json.loads((OUT_DIR / "stage2_egaroucid_report.json").read_text(encoding="utf-8"))
    hopf_ckpt = Path(rep["models"]["hopf_v5_heavy"]["checkpoint"])
    rope_ckpt = Path(rep["models"]["rope_transformer_heavy"]["checkpoint"])
    sp_dir = OUT_DIR / "phase2b_stabilized_flywheel"
    cmd = [
        sys.executable, "-u", "scripts/run_phase2_flywheel.py",
        "--init-ckpt", str(hopf_ckpt),
        "--anchor-data", str(OUT_DIR / "egaroucid_val_l11.npz"),
        "--generations", "3",
        "--games-per-gen", "300",
        "--sims", "512",
        "--batch-leaves", "32",
        "--exact-root-empties", "20",
        "--exact-leaf-empties", "16",
        "--finetune-epochs", "4",
        "--finetune-lr", "1.5e-4",
        "--anchor-mix-ratio", "0.55",
        "--stage-aux-weight", "0.0",
        "--gate-openings", "25",
        "--gate-sims", "512",
        "--bench-openings", "20",
        "--bench-sims", "512",
        "--bench-ckpt", str(rope_ckpt),
        "--out-dir", str(sp_dir),
        "--device", "cuda",
    ]
    run_stream(cmd, check=True)
else:
    print("Skipped RUN_STABILIZED_SELFPLAY (set True in Cell 4 to run post-Egaroucid RL refinement).")
"""
        ),
        _md("## 7. Export Stage-2 Results, Scaling Tables & Champion Checkpoints (`.zip`)"),
        _code(
            """import json, shutil
from pathlib import Path

rep_path = OUT_DIR / "stage2_egaroucid_report.json"
if rep_path.exists():
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    print("=== Stage-2 Egaroucid Grandmaster Summary ===")
    for k, m in rep.get("models", {}).items():
        l17, l11, p = m["best_l17"], m["best_l11"], m["profile"]
        print(
            f"  {m['label']:<22s} | {p['params']:9,d} P | {p['total_macs']/1e6:5.2f}M MACs | "
            f"L17 All={l17['mae_overall']:.4f} Mid25-56={l17['mae_midgame_25_56e']:.4f} "
            f"WDL={l17['wdl_acc']*100:.2f}% | L11 Pol@1={l11['policy_top1_acc']*100:.2f}%"
        )
    print("\\n=== Official Edax 4.7 & Heavy Iso-FLOP Paired XOT Gauntlets ===")
    for g in rep.get("gauntlets", []):
        print(
            f"  {g['champion']:<30s} vs {g['opponent']:<30s} | "
            f"{g['wins']:2d}-{g['draws']:2d}-{g['losses']:2d} ({g['score_rate']*100:5.1f}%) | "
            f"disc={g['avg_disc_diff']:+6.2f} | Elo={g['elo']:+6.1f} {g['elo_ci95']}"
        )

export_stage = OUT_DIR / "_export_stage2"
if export_stage.exists():
    shutil.rmtree(export_stage)
export_stage.mkdir(parents=True)
for pat in ("*.json", "checkpoints/*.pt", "phase2b_stabilized_flywheel/flywheel_summary.json", "phase2b_stabilized_flywheel/champion_best.pt"):
    for f in OUT_DIR.glob(pat):
        if f.is_file():
            dst = export_stage / f.relative_to(OUT_DIR)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)

zip_base = Path("/content") / f"othello_hopf_{RUN_NAME}_results"
zip_file = shutil.make_archive(str(zip_base), "zip", root_dir=str(export_stage))
shutil.rmtree(export_stage)
print(f"\\n[READY] Exported Stage-2 bundle -> {zip_file} ({Path(zip_file).stat().st_size / 1e6:.2f} MB)")
try:
    from google.colab import files
    files.download(zip_file)
except Exception:
    pass
"""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "A100",
                "machine_shape": "hm",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Stage-2 Egaroucid Grandmaster Colab Notebook.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "notebooks" / "othello_hopf_stage2_egaroucid_colab.ipynb",
    )
    args = parser.parse_args()

    files = collect_repo_files(ROOT)
    b64_payload, sha256, raw_bytes, gz_bytes = build_tar_gz_b64(ROOT, files)
    nb = build_stage2_notebook(
        b64_payload=b64_payload,
        sha256=sha256,
        n_files=len(files),
        raw_kb=raw_bytes / 1024.0,
        gz_kb=gz_bytes / 1024.0,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Built Stage-2 Egaroucid Colab Notebook -> {args.out}\n"
        f"  Embedded files : {len(files)}\n"
        f"  Source raw     : {raw_bytes / 1024.0:.1f} KB\n"
        f"  Compressed gz  : {gz_bytes / 1024.0:.1f} KB (SHA-256: {sha256[:16]}...)\n"
        f"  Notebook size  : {args.out.stat().st_size / 1024.0:.1f} KB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
