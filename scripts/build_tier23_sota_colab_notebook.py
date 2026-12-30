#!/usr/bin/env python3
"""Build the Unified Self-Contained Tier-2 (NeurIPS Oral) & Tier-3 (World #1 SOTA) Colab Notebook.

Embeds BOTH:
  1. The complete updated `othello_hopf` codebase (`src/`, `cpp/`, `cuda/`, `scripts/`, `tests/`,
     including Triton fused `HopfV5` kernels, `SignedPathReach2D` non-game benchmark,
     `run_tier12_edax_showdown.py`, `run_stage3_push_l15.py`, `eval_stage2_causal_and_bootstrap.py`,
     multi-threaded YBWC exact root handoff, and `EgaroucidPlayer` console bridge).
  2. All 4 trained Stage-2 Egaroucid Grandmaster EMA checkpoints (`hopf_v5_heavy_ema_best.pt`,
     `rope_transformer_heavy_ema_best.pt`, `iso_flop_resnet_heavy_ema_best.pt`,
     `hopf_v5_pruned_t1_ema_best.pt` + `stage2_egaroucid_report.json`) lossless & SHA-256 verified,
     so Colab launches Triton wall-clock parity, 200-game showdowns, in-distribution L17/L11
     causal knockouts, and Stage-3 stabilized RL past Edax-L15 at Minute 0 with ZERO re-training!

Usage:
    python scripts/build_tier23_sota_colab_notebook.py
    python scripts/build_tier23_sota_colab_notebook.py --no-embed-checkpoints  # lightweight code-only .ipynb
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Any

from build_colab_notebook import build_tar_gz_b64, collect_repo_files

ROOT = Path(__file__).resolve().parents[1]

STAGE2_ARTIFACTS = (
    "runs/stage2_egaroucid_scale/stage2_egaroucid_report.json",
    "runs/stage2_egaroucid_scale/checkpoints/hopf_v5_heavy_ema_best.pt",
    "runs/stage2_egaroucid_scale/checkpoints/rope_transformer_heavy_ema_best.pt",
    "runs/stage2_egaroucid_scale/checkpoints/iso_flop_resnet_heavy_ema_best.pt",
    "runs/stage2_egaroucid_scale/checkpoints/hopf_v5_pruned_t1_ema_best.pt",
)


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


def _pack_stage2_artifacts(root: Path) -> tuple[str, str, list[str], int, int]:
    present = [root / rel for rel in STAGE2_ARTIFACTS if (root / rel).is_file()]
    if not present:
        return "", "", [], 0, 0
    buf = io.BytesIO()
    raw_bytes = 0
    rels: list[str] = []
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        for p in present:
            rel = p.relative_to(root).as_posix()
            data = p.read_bytes()
            raw_bytes += len(data)
            info = tarfile.TarInfo(name=rel)
            info.size = len(data)
            info.mtime = 1700000000
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(data))
            rels.append(rel)
    gz_bytes = buf.getvalue()
    sha256 = hashlib.sha256(gz_bytes).hexdigest()
    b64 = base64.b64encode(gz_bytes).decode("ascii")
    return b64, sha256, rels, raw_bytes, len(gz_bytes)


def _format_b64_literal(b64_payload: str, chunk_width: int = 120) -> str:
    chunks = [b64_payload[i : i + chunk_width] for i in range(0, len(b64_payload), chunk_width)]
    return "\n".join(chunks)


def build_tier23_notebook(
    repo_b64: str,
    repo_sha256: str,
    n_files: int,
    raw_kb: float,
    gz_kb: float,
    ckpt_b64: str,
    ckpt_sha256: str,
    ckpt_rels: list[str],
    ckpt_raw_mb: float,
    ckpt_gz_mb: float,
) -> dict[str, Any]:
    repo_literal = _format_b64_literal(repo_b64, chunk_width=120)
    has_embedded_ckpts = bool(ckpt_b64)
    # Split base64 checkpoint payload into <= 3.5 MB chunks so NO single cell ever exceeds Colab's 10 MB WebSocket limit!
    ckpt_chunk_chars = 3_500_000
    ckpt_b64_parts = (
        [ckpt_b64[i : i + ckpt_chunk_chars] for i in range(0, len(ckpt_b64), ckpt_chunk_chars)]
        if has_embedded_ckpts
        else []
    )

    ckpt_badge = (
        f"**Includes all `{len(ckpt_rels)}` trained Stage-2 Heavy EMA checkpoints (`{ckpt_gz_mb:.2f} MB` embedded)** — launches immediately at Minute 0 with zero Stage-2 retraining!"
        if has_embedded_ckpts
        else "Code-only bundle (provide Stage-2 checkpoints in `runs/stage2_egaroucid_scale/checkpoints/` or enable Drive)."
    )

    cells: list[dict[str, Any]] = [
        _md(
            f"""# Othello-Hopf — Tier-2 (NeurIPS Oral) & Tier-3 (World #1 SOTA Track) Master Suite (`RUN-008`)

**100% Self-Contained (`{n_files}` source files, `{gz_kb:.1f} KB` code).** {ckpt_badge}

### Six Publication-Clinching & Tier-3 SOTA Modules Inside This Notebook:
1. **Live L4 / A100 Triton Fused `HopfV5` Wall-Clock Benchmark (`bench_hopf_v5_wallclock.py`):**
   - Benchmarks fused SRAM-resident Triton `HermitianCTCAttention` + `CUDAGraph` `HopfV5-Heavy` (`479K` P) against `VanillaRoPE-Heavy` (`1.00M` P) and `IsoFlopResNet-Heavy` (`1.14M` P) across `B=32, 128, 512` (closing the eager-PyTorch throughput gap on real silicon!).
2. **In-Distribution Egaroucid L17 (`50K`) & L11 (`35.7K`) Causal Knock-Out & Paired Bootstrap (`eval_stage2_causal_and_bootstrap.py --use-full-data`):**
   - Runs zero-retraining interventions (`Matched-L1 Control`, `Clamp Re(W)>=0`, `Zero Im(W)=0`, `Broken Real-Softmax eta=0`) + 10,000-resample paired bootstrap directly on exact in-distribution Egaroucid Level-17 & Level-11 held-out boards.
3. **200-Game Equal-Sims & Equal-Wall-Clock Showdown + 3-Architecture Edax 4.7 Ladder (`run_tier12_edax_showdown.py`):**
   - **Mode A**: 200-game equal-sims (`512s`, `20e` YBWC multi-threaded exact root) H2H with exact McNemar & bootstrap 95% Elo CIs.
   - **Mode B**: 200-game **equal-wall-clock (`150 ms/move`)** H2H with live Triton-optimized simulation calibration (`HopfV5-Heavy` vs `VanillaRoPE-Heavy` vs `IsoFlopResNet-Heavy`).
   - **Mode C**: Full 3-architecture Edax 4.7 calibration ladder (`L5 / L8 / L10 / L12 / L15`) on identical unseen XOT openings!
4. **Scaled Non-Game Algorithmic Reasoning (`bench_non_game_pathfinder.py`):**
   - Benchmarks `HopfGridV5Net` (`49.7K` P) vs MAC-matched `VanillaRoPEViT2D` (`3.15×`), `IsoFlopGridResNet` (`4.97×`), and `D4EquivGridResNet` (`2.14×`) on zero-shortcut `16×16` `SignedPathReach2D` & `SignedRayParity2D` (outside board games!).
5. **Stage-3 Stabilized Self-Play Flywheel Past Edax-L15 (`> 60%`) (`run_stage3_push_l15.py`):**
   - Fixes Gen-3 drift via per-step **EMA (`0.995`) + cosine LR (`1.2e-4 -> 1.2e-5`) + `55%` Egaroucid L17/L11 anchor + `F_BV` policy KL trust region (`0.05`) + `22e` multi-threaded YBWC exact root handoff**, automatically tracking Edax `L10 / L12 / L15` (and probing `L18 / L21`)!
6. **Tier-3 SOTA Track — Optional Egaroucid 7.x Console Bridge & 10M+ Pretrain Scaling:**
   - Optional `--with-egaroucid` CMake build of `Egaroucid_for_Console` + automated Stage-3 Champion vs Egaroucid 7.x / Edax-L18/L21 gauntlet (plus optional A100/H100 `10M`-position pretrain hook!).

> **Recommended Runtime:** **NVIDIA A100 (40/80 GB)** (select `tier3_sota_a100`) or **NVIDIA L4 (24 GB)** (select `tier2_oral_l4` or `tier23_full_l4`), then click **Run All**. Every stage saves incrementally (`--resume`) and exports a downloadable `.zip`.
"""
        ),
        _md("## 1. GPU, Triton & Multi-Core CPU Diagnostics"),
        _code(
            """import os, platform, subprocess, torch

_smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
if _smi.stdout:
    print(_smi.stdout)
n_cpus = os.cpu_count() or 2
has_cuda = torch.cuda.is_available()
gpu_name = torch.cuda.get_device_name(0) if has_cuda else "CPU-ONLY"
vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if has_cuda else 0.0
try:
    import triton
    triton_ver = triton.__version__
except Exception:
    triton_ver = "NOT INSTALLED"
print(f"OS: {platform.platform()} | Python: {platform.python_version()} | PyTorch: {torch.__version__} | Triton: {triton_ver}")
print(f"CPU vCores: {n_cpus} (YBWC MT exact solver auto-uses up to {min(12, n_cpus)} threads) | GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | BF16: {torch.cuda.is_bf16_supported() if has_cuda else False}")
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
RUN_NAME = "tier23_sota_run"  #@param {{type:"string"}}

REPO_DIR = Path("/content/othello")
REPO_DIR.mkdir(parents=True, exist_ok=True)
EXPECTED_SHA256 = "{repo_sha256}"
REPO_TAR_GZ_B64 = '''
{repo_literal}
'''.replace("\\n", "")

gz_bytes = base64.b64decode(REPO_TAR_GZ_B64)
assert hashlib.sha256(gz_bytes).hexdigest() == EXPECTED_SHA256, "Repo SHA-256 mismatch!"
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
        _md(f"## 3. Unpack Embedded Stage-2 Trained Egaroucid Grandmaster EMA Checkpoints (`{len(ckpt_b64_parts)}` WebSocket-Safe Chunks)"),
        *[
            _code(
                f"""#@title Load checkpoint chunk {idx + 1}/{len(ckpt_b64_parts)} ({len(part) / 1e6:.2f} MB b64)
if {idx} == 0:
    _CKPT_B64_PARTS = []
_CKPT_B64_PARTS.append('''
{_format_b64_literal(part, chunk_width=120)}
'''.replace("\\n", ""))
print(f"Loaded checkpoint chunk {idx + 1}/{len(ckpt_b64_parts)} ({{len(_CKPT_B64_PARTS[-1]) / 1e6:.2f}} MB b64)")
""",
                collapsed=True,
            )
            for idx, part in enumerate(ckpt_b64_parts)
        ],
        _code(
            f"""#@title Verify SHA-256 & extract Stage-2 Heavy EMA checkpoints ({len(ckpt_rels)} files, {ckpt_gz_mb:.2f} MB tar.gz)
import base64, hashlib, io, tarfile
from pathlib import Path

HAS_EMBEDDED_CKPTS = {has_embedded_ckpts}
CKPT_SHA256 = "{ckpt_sha256}"

if HAS_EMBEDDED_CKPTS:
    c_bytes = base64.b64decode("".join(_CKPT_B64_PARTS))
    del _CKPT_B64_PARTS
    assert hashlib.sha256(c_bytes).hexdigest() == CKPT_SHA256, "Checkpoint SHA-256 mismatch!"
    with tarfile.open(fileobj=io.BytesIO(c_bytes), mode="r:gz") as tf:
        tf.extractall(path=REPO_DIR)
    ckpt_dir = REPO_DIR / "runs/stage2_egaroucid_scale/checkpoints"
    for p in sorted(ckpt_dir.glob("*.pt")):
        print(f"  [ready] {{p.name}} ({{p.stat().st_size / 1e6:.2f}} MB)")
else:
    print("[info] No embedded checkpoints; ensure runs/stage2_egaroucid_scale/checkpoints/*.pt exist.")
""",
            collapsed=True,
        ),
        _md("## 4. Select Tier-2 / Tier-3 Execution Preset & Module Toggles"),
        _code(
            """#@title Tier-2 Oral & Tier-3 SOTA Preset Selector
PRESET = "tier2_oral_l4"  #@param ["smoke_check", "tier2_oral_l4", "tier23_full_l4", "tier3_sota_a100"]
BUILD_EGAROUCID_CONSOLE = False  #@param {type:"boolean"}

# Fine-grained module toggles (override any stage cleanly)
RUN_TRITON_BENCH = True          #@param {type:"boolean"}
RUN_EGAROUCID_CAUSAL = True      #@param {type:"boolean"}
RUN_TIER12_SHOWDOWN = True       #@param {type:"boolean"}
RUN_NONGAME_PATHFINDER = True    #@param {type:"boolean"}
RUN_STAGE3_PUSH_L15 = True       #@param {type:"boolean"}
RUN_TIER3_EDAX_L18_L21 = False   #@param {type:"boolean"}

PRESETS = {
    "smoke_check": {
        "h2h_openings": 10,
        "wc_openings": 10,
        "time_budget_ms": 120.0,
        "edax_openings": 10,
        "edax_levels": [5, 10],
        "sims": 256,
        "exact_root": 20,
        "sp_gens": 1,
        "sp_games": 40,
        "sp_sims": 256,
        "sp_exact_root": 20,
        "sp_edax_levels": [10, 12],
        "sp_edax_openings": 10,
        "ng_epochs": 15,
        "ng_task": "signed_path_reach",
    },
    "tier2_oral_l4": {
        "h2h_openings": 100,         # 200 paired games!
        "wc_openings": 100,          # 200 paired equal-wall-clock games!
        "time_budget_ms": 30.0,      # True uncapped equal-wall-clock (no 4096-sim ceiling clipping!)
        "edax_openings": 30,         # 60 paired games/level across all 3 archs
        "edax_levels": [5, 8, 10, 12, 15],
        "sims": 512,
        "exact_root": 20,
        "sp_gens": 3,
        "sp_games": 250,
        "sp_sims": 512,
        "sp_exact_root": 22,         # 22-empty multi-threaded YBWC exact root!
        "sp_edax_levels": [10, 12, 15],
        "sp_edax_openings": 30,
        "ng_epochs": 35,
        "ng_task": "both",
    },
    "tier23_full_l4": {
        "h2h_openings": 100,
        "wc_openings": 100,
        "time_budget_ms": 150.0,
        "edax_openings": 30,
        "edax_levels": [5, 8, 10, 12, 15],
        "sims": 512,
        "exact_root": 22,
        "sp_gens": 4,
        "sp_games": 350,
        "sp_sims": 512,
        "sp_exact_root": 22,
        "sp_edax_levels": [10, 12, 15],
        "sp_edax_openings": 30,
        "ng_epochs": 40,
        "ng_task": "both",
    },
    "tier3_sota_a100": {
        "h2h_openings": 100,
        "wc_openings": 100,
        "time_budget_ms": 150.0,
        "edax_openings": 40,         # 80 paired games/level
        "edax_levels": [5, 8, 10, 12, 15],
        "sims": 1024,
        "exact_root": 22,
        "sp_gens": 5,
        "sp_games": 500,
        "sp_sims": 1024,
        "sp_exact_root": 24,         # 24-empty multi-threaded YBWC exact root on A100/high-core!
        "sp_edax_levels": [10, 12, 15],
        "sp_edax_openings": 30,
        "ng_epochs": 40,
        "ng_task": "both",
    },
}

CFG = PRESETS[PRESET]
if PRESET == "tier3_sota_a100":
    RUN_TIER3_EDAX_L18_L21 = True
print(f"Active Preset: {PRESET} -> {CFG}")
print(f"Toggles: Triton={RUN_TRITON_BENCH} | CausalL17={RUN_EGAROUCID_CAUSAL} | Showdown={RUN_TIER12_SHOWDOWN} | NonGame={RUN_NONGAME_PATHFINDER} | Stage3RL={RUN_STAGE3_PUSH_L15} | L18/L21={RUN_TIER3_EDAX_L18_L21} | EgaroucidBin={BUILD_EGAROUCID_CONSOLE}")
"""
        ),
        _md("## 5. Build C++20 Core + YBWC MT Solver, Arena Tree, Edax 4.7 (& Optional Egaroucid 7.x Console)"),
        _code(
            """setup_cmd = ["bash", "scripts/colab_setup_edax.sh", "--skip-pytest"]
if BUILD_EGAROUCID_CONSOLE:
    setup_cmd.append("--with-egaroucid")
run_stream(setup_cmd, check=True)
run_stream([
    sys.executable, "-m", "pytest", "-q",
    "tests/test_triton_hopf_v5.py",
    "tests/test_tier12_showdown.py",
    "tests/test_tier3_sota_hooks.py",
    "tests/test_non_game_pathfinder.py",
], check=True)
print("[ok] All C++20 engines, Edax 4.7, Triton kernels, and Tier-2/3 unit suites verified!")
"""
        ),
        _md("## 6. [Gap #1 / Tier-3] Live L4/A100 Triton Fused `HopfV5` Wall-Clock Parity Benchmark"),
        _code(
            """if RUN_TRITON_BENCH:
    triton_out = OUT_DIR / "triton_wallclock_bench.json"
    run_stream([
        sys.executable, "-u", "scripts/bench_hopf_v5_wallclock.py",
        "--tier", "heavy",
        "--batch-sizes", "32", "128", "512",
        "--dtypes", "fp32", "bf16",
        "--json-out", str(triton_out),
    ], check=True)
else:
    print("Skipped RUN_TRITON_BENCH.")
"""
        ),
        _md("## 7. [Tier-1/2] In-Distribution Egaroucid L17 (`50K`) & L11 (`35.7K`) Causal Knock-Out & Paired Bootstrap"),
        _code(
            """from othello_hopf.data import save_npz_dataset
from othello_hopf.data.egaroucid_fast import (
    EGAROUCID_L17_URL,
    EGAROUCID_V2_0_URL,
    download_file_if_missing,
    load_egaroucid_l17_from_zip,
    load_egaroucid_transcripts_from_zip,
)

EG_CACHE = Path("/content/egaroucid_cache")
EG_CACHE.mkdir(parents=True, exist_ok=True)
VAL_L17_NPZ = OUT_DIR / "egaroucid_val_l17_50k.npz"
VAL_L11_NPZ = OUT_DIR / "egaroucid_val_l11_35k.npz"

if RUN_EGAROUCID_CAUSAL or RUN_STAGE3_PUSH_L15:
    l17_zip = download_file_if_missing(EGAROUCID_L17_URL, EG_CACHE / "Egaroucid_Train_Data.zip", verbose=True)
    l11_zip = download_file_if_missing(EGAROUCID_V2_0_URL, EG_CACHE / "Egaroucid_Train_Data_v0002_0.zip", verbose=True)

    if not VAL_L17_NPZ.exists():
        # Match Stage-2 exact held-out seed offset cleanly so zero training boards overlap
        val_l17 = load_egaroucid_l17_from_zip(l17_zip, num_positions=50_000, seed=9042, verbose=True)
        save_npz_dataset(val_l17, VAL_L17_NPZ)
        print(f"Saved held-out L17 validation slice -> {VAL_L17_NPZ} ({len(val_l17):,} pos)")

    if not VAL_L11_NPZ.exists():
        val_l11 = load_egaroucid_transcripts_from_zip(
            l11_zip, num_games=1_500, max_positions=40_000, seed=9043, verbose=True
        )
        save_npz_dataset(val_l11, VAL_L11_NPZ)
        print(f"Saved held-out L11 validation slice -> {VAL_L11_NPZ} ({len(val_l11):,} pos)")

if RUN_EGAROUCID_CAUSAL:
    # Run exact in-distribution causal knock-out & 10,000-resample paired bootstrap on L11 (value + policy!)
    run_stream([
        sys.executable, "-u", "scripts/eval_stage2_causal_and_bootstrap.py",
        "--data", str(VAL_L11_NPZ),
        "--use-full-data",
        "--ckpt-dir", "runs/stage2_egaroucid_scale/checkpoints",
        "--out", str(OUT_DIR / "causal_and_bootstrap_l11_indist.json"),
        "--batch-size", "512",
        "--bootstrap-resamples", "10000",
    ], check=True)
    # Also run on exact Level-17 50K board+score set!
    run_stream([
        sys.executable, "-u", "scripts/eval_stage2_causal_and_bootstrap.py",
        "--data", str(VAL_L17_NPZ),
        "--use-full-data",
        "--ckpt-dir", "runs/stage2_egaroucid_scale/checkpoints",
        "--out", str(OUT_DIR / "causal_and_bootstrap_l17_indist.json"),
        "--batch-size", "512",
        "--bootstrap-resamples", "10000",
    ], check=True)
else:
    print("Skipped RUN_EGAROUCID_CAUSAL.")
"""
        ),
        _md("## 8. [Gap #3] 200-Game Equal-Sims + Equal-Wall-Clock Showdown & 3-Arch Edax 4.7 Ladder (`L5–L15`)"),
        _code(
            """if RUN_TIER12_SHOWDOWN:
    showdown_out = OUT_DIR / "tier12_showdown_report.json"
    run_stream([
        sys.executable, "-u", "scripts/run_tier12_edax_showdown.py",
        "--hopf-ckpt", "runs/stage2_egaroucid_scale/checkpoints/hopf_v5_heavy_ema_best.pt",
        "--rope-ckpt", "runs/stage2_egaroucid_scale/checkpoints/rope_transformer_heavy_ema_best.pt",
        "--resnet-ckpt", "runs/stage2_egaroucid_scale/checkpoints/iso_flop_resnet_heavy_ema_best.pt",
        "--modes", "h2h_sims", "h2h_time", "edax_ladder",
        "--head-to-head-openings", str(CFG["h2h_openings"]),
        "--wall-clock-openings", str(CFG["wc_openings"]),
        "--time-budget-ms", str(CFG["time_budget_ms"]),
        "--sims", str(CFG["sims"]),
        "--batch-leaves", "32",
        "--exact-root", str(CFG["exact_root"]),
        "--exact-leaf", "16",
        "--exact-threads", "0",
        "--edax-levels", *[str(x) for x in CFG["edax_levels"]],
        "--edax-openings", str(CFG["edax_openings"]),
        "--edax-threads", "1",
        "--triton-opt",
        "--out", str(showdown_out),
        "--resume",
        "--seed", "2026",
    ], check=True)
else:
    print("Skipped RUN_TIER12_SHOWDOWN.")
"""
        ),
        _md("## 9. [Gap #4] Non-Game Long-Range Visual/Circuit Generality (`SignedPathReach2D` & `SignedRayParity2D`)"),
        _code(
            """if RUN_NONGAME_PATHFINDER:
    run_stream([
        sys.executable, "-u", "scripts/bench_non_game_pathfinder.py",
        "--task", str(CFG["ng_task"]),
        "--grid-size", "16",
        "--num-train", "10000",
        "--num-val", "2500",
        "--epochs", str(CFG["ng_epochs"]),
        "--batch-size", "128",
        "--out-dir", str(OUT_DIR / "pillar5_nongame_pathfinder"),
        "--device", "cuda",
        "--seed", "42",
    ], check=True)
else:
    print("Skipped RUN_NONGAME_PATHFINDER.")
"""
        ),
        _md("## 10. [Gap #5 / Tier-3] Stage-3 Stabilized EMA+Anchor RL Push Past Edax-L15 (`> 60%`) & `22–24e` YBWC Exact Handoff"),
        _code(
            """STAGE3_DIR = OUT_DIR / "stage3_push_l15"
if RUN_STAGE3_PUSH_L15:
    run_stream([
        sys.executable, "-u", "scripts/run_stage3_push_l15.py",
        "--init-ckpt", "runs/stage2_egaroucid_scale/checkpoints/hopf_v5_heavy_ema_best.pt",
        "--anchor-data", str(VAL_L11_NPZ),
        "--egaroucid-l17-zip", str(EG_CACHE / "Egaroucid_Train_Data.zip"),
        "--anchor-l17-count", "40000",
        "--generations", str(CFG["sp_gens"]),
        "--games-per-gen", str(CFG["sp_games"]),
        "--sims", str(CFG["sp_sims"]),
        "--batch-leaves", "32",
        "--exact-root-empties", str(CFG["sp_exact_root"]),
        "--exact-leaf-empties", "16",
        "--exact-threads", "0",
        "--finetune-epochs", "4",
        "--finetune-lr", "1.2e-4",
        "--ema-decay", "0.995",
        "--anchor-mix-ratio", "0.55",
        "--kl-ref-weight", "0.05",
        "--gate-openings", "30",
        "--gate-sims", str(CFG["sp_sims"]),
        "--edax-levels", *[str(x) for x in CFG["sp_edax_levels"]],
        "--edax-openings", str(CFG["sp_edax_openings"]),
        "--edax-threads", "1",
        "--out-dir", str(STAGE3_DIR),
        "--device", "cuda",
        "--seed", "42",
    ], check=True)
else:
    print("Skipped RUN_STAGE3_PUSH_L15.")
"""
        ),
        _md("## 11. [Tier-3 SOTA Probe] Edax-L18 / L21 & Optional Egaroucid 7.x Console Gauntlet"),
        _code(
            """import json
from pathlib import Path
import torch
from othello_hopf.game.xot import generate_balanced_xot_openings
from othello_hopf.search.edax_bridge import (
    EdaxPlayer, EgaroucidPlayer, find_edax_binary, find_egaroucid_binary, play_paired_xot_match
)
from othello_hopf.search.fast_hybrid_search import FastCppPUCTPlayer, FastHybridConfig, load_model_checkpoint

if RUN_TIER3_EDAX_L18_L21 or BUILD_EGAROUCID_CONSOLE:
    champ_ckpt = STAGE3_DIR / "champion_ema_best.pt"
    if not champ_ckpt.exists():
        champ_ckpt = REPO_DIR / "runs/stage2_egaroucid_scale/checkpoints/hopf_v5_heavy_ema_best.pt"
    model, _ = load_model_checkpoint(champ_ckpt, device="cuda")
    try:
        from othello_hopf.kernels.triton_hopf_v5 import optimize_hopf_v5_for_inference
        model = optimize_hopf_v5_for_inference(model)
        print("[tier3] Applied Triton/inference optimization to champion!")
    except Exception as exc:
        print(f"[tier3] Triton opt skipped ({exc}); using CUDA Graph.")

    tier3_ops = generate_balanced_xot_openings(num_openings=20, ply=8, seed=77777, eval_depth=4, max_abs_eval=3.0)
    player = FastCppPUCTPlayer(
        model=model,
        config=FastHybridConfig(
            num_simulations=1024,
            batch_leaves=32,
            exact_root_empties=22,
            exact_leaf_empties=16,
            exact_threads=0,
            use_amp=True,
            use_cuda_graph=True,
        ),
        name="HopfV5-Tier3(1024s,e22-MT)",
        device="cuda",
        seed=77777,
    )
    tier3_results = {"checkpoint": str(champ_ckpt), "matches": []}
    try:
        edax_bin = find_edax_binary()
        if RUN_TIER3_EDAX_L18_L21 and edax_bin is not None:
            for lvl in (18, 21):
                opp = EdaxPlayer(level=lvl, edax_bin=edax_bin, threads=4, use_book=False, name=f"Edax-L{lvl}")
                try:
                    res = play_paired_xot_match(player, opp, openings=tier3_ops, seed=77777)
                finally:
                    opp.close()
                print("[TIER-3]", res.summary_str())
                tier3_results["matches"].append(res.to_dict(include_games=True))

        eg_bin = find_egaroucid_binary()
        if eg_bin is not None:
            for lvl in (10, 15, 18):
                opp = EgaroucidPlayer(level=lvl, egaroucid_bin=eg_bin, threads=4, use_book=False, name=f"Egaroucid-L{lvl}")
                try:
                    res = play_paired_xot_match(player, opp, openings=tier3_ops, seed=77777)
                finally:
                    opp.close()
                print("[TIER-3 EGAROUCID]", res.summary_str())
                tier3_results["matches"].append(res.to_dict(include_games=True))
        elif BUILD_EGAROUCID_CONSOLE:
            print("[warn] Egaroucid binary not found; skipped Egaroucid console match.")
    finally:
        player.close()

    (OUT_DIR / "tier3_sota_probe.json").write_text(json.dumps(tier3_results, indent=2), encoding="utf-8")
else:
    print("Skipped Tier-3 L18/L21 & Egaroucid probe (enable RUN_TIER3_EDAX_L18_L21 or BUILD_EGAROUCID_CONSOLE).")
"""
        ),
        _md("## 12. Master Results Summary & Export Downloadable `.zip` Bundle"),
        _code(
            """import json, shutil
from pathlib import Path

print("================================================================================")
print(f"Othello-Hopf Tier-2/3 SOTA Run Complete | OUT_DIR={OUT_DIR}")
print("================================================================================")
for jf in sorted(OUT_DIR.rglob("*.json")):
    print(f"  [json] {jf.relative_to(OUT_DIR)} ({jf.stat().st_size / 1024:.1f} KB)")

export_stage = OUT_DIR / "_export_tier23"
if export_stage.exists():
    shutil.rmtree(export_stage)
export_stage.mkdir(parents=True)
for pat in ("*.json", "**/*.json", "stage3_push_l15/champion_ema_best.pt", "stage3_push_l15/gen*_promoted.pt"):
    for f in OUT_DIR.glob(pat):
        if f.is_file() and "_export_tier23" not in f.parts:
            dst = export_stage / f.relative_to(OUT_DIR)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)

zip_base = Path("/content") / f"othello_hopf_{RUN_NAME}_results"
zip_file = shutil.make_archive(str(zip_base), "zip", root_dir=str(export_stage))
shutil.rmtree(export_stage)
print(f"\\n[READY] Exported Tier-2/3 SOTA bundle -> {zip_file} ({Path(zip_file).stat().st_size / 1e6:.2f} MB)")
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
    parser = argparse.ArgumentParser(description="Build Unified Tier-2 & Tier-3 SOTA Colab Notebook.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "notebooks" / "othello_hopf_tier23_sota_colab.ipynb",
    )
    parser.add_argument(
        "--no-embed-checkpoints",
        action="store_true",
        help="Build a lightweight code-only notebook without embedding Stage-2 .pt checkpoints.",
    )
    args = parser.parse_args()

    files = collect_repo_files(ROOT)
    repo_b64, repo_sha, raw_bytes, gz_bytes = build_tar_gz_b64(ROOT, files)

    if args.no_embed_checkpoints:
        ckpt_b64, ckpt_sha, ckpt_rels, ckpt_raw, ckpt_gz = "", "", [], 0, 0
    else:
        ckpt_b64, ckpt_sha, ckpt_rels, ckpt_raw, ckpt_gz = _pack_stage2_artifacts(ROOT)

    nb = build_tier23_notebook(
        repo_b64=repo_b64,
        repo_sha256=repo_sha,
        n_files=len(files),
        raw_kb=raw_bytes / 1024.0,
        gz_kb=gz_bytes / 1024.0,
        ckpt_b64=ckpt_b64,
        ckpt_sha256=ckpt_sha,
        ckpt_rels=ckpt_rels,
        ckpt_raw_mb=ckpt_raw / 1e6,
        ckpt_gz_mb=ckpt_gz / 1e6,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Built Tier-2/3 SOTA Colab Notebook -> {args.out}\n"
        f"  Embedded source files : {len(files)} ({raw_bytes / 1024.0:.1f} KB raw / {gz_bytes / 1024.0:.1f} KB gz)\n"
        f"  Embedded checkpoints  : {len(ckpt_rels)} ({ckpt_raw / 1e6:.2f} MB raw / {ckpt_gz / 1e6:.2f} MB gz)\n"
        f"  Notebook total size   : {args.out.stat().st_size / 1e6:.2f} MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
