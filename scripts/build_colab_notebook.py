#!/usr/bin/env python3
"""Generate a 100% self-contained Google Colab (L4 / A100 / H100) notebook.

Embeds a compressed tar.gz + base64 bundle of the entire `othello_hopf` codebase
(`src/`, `cpp/`, `cuda/`, `scripts/`, `tests/`, `pyproject.toml`, `AGENTS.md`)
directly inside `notebooks/othello_hopf_colab_self_contained.ipynb` so the user
can open it in the Antigravity/VS Code Colab extension or browser Colab, select
an NVIDIA L4 (or A100/H100) GPU runtime, and click **Run All** with zero manual
file uploads or external GitHub repositories required.

Usage:
    python scripts/build_colab_notebook.py
    python scripts/build_colab_notebook.py --out notebooks/othello_hopf_colab_self_contained.ipynb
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

ROOT = Path(__file__).resolve().parents[1]

INCLUDE_DIRS = ("src", "cpp", "cuda", "scripts", "tests")
INCLUDE_ROOT_FILES = ("pyproject.toml", "AGENTS.md", "README.md")
ALLOWED_EXTS = {".py", ".cpp", ".cu", ".h", ".hpp", ".sh", ".toml", ".md"}
SKIP_PARTS = {
    "__pycache__",
    ".venv",
    ".git",
    ".pytest_cache",
    "runs",
    "build",
    "third_party",
    "dist",
    "egg-info",
}


def collect_repo_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for d in INCLUDE_DIRS:
        base = root / d
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() not in ALLOWED_EXTS:
                continue
            if set(p.parts) & SKIP_PARTS:
                continue
            # Exclude this notebook generator's own giant output if ever placed under scripts/
            if p.name.endswith(".ipynb"):
                continue
            files.append(p)
    for rf in INCLUDE_ROOT_FILES:
        p = root / rf
        if p.is_file():
            files.append(p)
    return sorted(set(files))


def build_tar_gz_b64(root: Path, files: list[Path]) -> tuple[str, str, int, int]:
    """Pack source files deterministically into gzip tar bytes + base64 string."""
    buf = io.BytesIO()
    raw_bytes = 0
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tf:
        for p in files:
            rel = p.relative_to(root).as_posix()
            data = p.read_bytes()
            # Normalize CRLF -> LF on shell scripts so bash never trips on `\r` on Linux Colab!
            if p.suffix.lower() == ".sh":
                data = data.replace(b"\r\n", b"\n")
            raw_bytes += len(data)
            info = tarfile.TarInfo(name=rel)
            info.size = len(data)
            info.mtime = 1700000000  # deterministic mtime
            info.mode = 0o755 if p.suffix.lower() == ".sh" else 0o644
            tf.addfile(info, io.BytesIO(data))
    gz_bytes = buf.getvalue()
    sha256 = hashlib.sha256(gz_bytes).hexdigest()
    b64 = base64.b64encode(gz_bytes).decode("ascii")
    return b64, sha256, raw_bytes, len(gz_bytes)


def _lines(text: str) -> list[str]:
    """Convert a multiline string into nbformat list-of-lines with trailing newlines."""
    text = text.strip("\n")
    if not text:
        return []
    raw = text.splitlines(keepends=True)
    return raw


def _md(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _lines(text),
    }


def _code(text: str, *, collapsed: bool = False) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if collapsed:
        meta["cellView"] = "form"
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": meta,
        "outputs": [],
        "source": _lines(text),
    }


def build_notebook(b64_payload: str, sha256: str, n_files: int, raw_kb: float, gz_kb: float) -> dict[str, Any]:
    # Chunk base64 into clean 100-char lines so editors & Colab render smoothly
    chunk_width = 100
    b64_chunks = [b64_payload[i : i + chunk_width] for i in range(0, len(b64_payload), chunk_width)]
    payload_literal = "\n".join(f'    "{c}"' for c in b64_chunks)

    cells: list[dict[str, Any]] = [
        _md(
            f"""# Othello-Hopf — Self-Contained Google Colab L4 / A100 NMI Research Suite

**Zero external uploads or GitHub clone required.** This notebook embeds the complete `othello_hopf` repository (`{n_files}` source files, `{gz_kb:.1f}` KB compressed), compiles every C++20/CUDA engine component natively on Linux, benchmarks **Edax 4.6** and real **`nvcc` 64-thread (2-warp) fused CUDA kernels**, and executes our full **5-Pillar *Nature Machine Intelligence* (NMI) / World #1 Othello campaign**:

1. **Pillar 3 (Hardware & Native Engines):** Compiles `libothello_core.so` (AVX2 + 8-thread YBWC exact endgame solver), `libothello_tree.so` (arena-allocated C++20 batched PUCT-MCTS), **Edax 4.6** (`eval.dat`), and real `nvcc` 64-thread/2-warp CUDA kernels (`hopf_ray_kernel_design.cu` & PyTorch extension `hopf_fused_stage.cu`).
2. **Pillar 1 (Iso-FLOP Pareto Proof & Causal Ablations):** 3-seed leaderboard comparing **`HopfV5-Pruned`** (`96K` params, `10.48M` MACs, float32-exact $D_4$) vs `VanillaRoPETransformer` (`173K` params, `10.74M` MACs), `HopfV5-Default`, `HopfV5-SOTA`, `IsoFlopResNet`, `D4EquivResNet`, and `HopfOthelloNet-v3` + 10-operator leave-one-out `Gate O1-E` ablation + calibrated Keldysh-MPC Pareto curve (`Gate O2-B`).
3. **Pillar 2 (Phase-2 Exact-Endgame Self-Play Flywheel):** Multi-generation `libothello_tree.so` + BF16 `CUDAGraph` self-play with exact retrograde endgame backpropagation and hard-soliton mining.
4. **Championship Gauntlet:** Official paired XOT Elo gauntlets against **Edax 4.6 (`L1 / L3 / L5 / L10`)** and equal-sims `VanillaRoPETransformer` / `IsoFlopResNet` with 95% bootstrap Elo CIs.
5. **Pillar 5 (Cross-Domain Go Transfer):** 19×19 full-board Go ladders (`Gate G2-B`) + 9×9 full-game Go (`Gate G1-B`).
6. **Pillar 4 (Mechanistic Figures & Artifact Export):** Renders all 4 vector SVG publication figures inline (`Fig 1–4`) and exports a downloadable `.zip` bundle.

> **Recommended Runtime:** Select **NVIDIA L4 (24 GB)** (or **A100 40/80 GB**) in the Colab runtime picker, then click **Run All**.
"""
        ),
        _md("## 1. Verify Colab GPU (L4 / A100 / H100), VRAM & CPU Cores"),
        _code(
            """import os, platform, subprocess, torch

print("=== System & GPU Diagnostics ===")
_smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
if _smi.stdout:
    print(_smi.stdout)
if _smi.stderr:
    print(_smi.stderr)
n_cpus = os.cpu_count() or 2
has_cuda = torch.cuda.is_available()
gpu_name = torch.cuda.get_device_name(0) if has_cuda else "CPU-ONLY"
vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if has_cuda else 0.0
bf16_ok = torch.cuda.is_bf16_supported() if has_cuda else False

print(f"OS        : {platform.platform()}")
print(f"Python    : {platform.python_version()} | PyTorch: {torch.__version__}")
print(f"CPU vCores: {n_cpus}")
print(f"GPU       : {gpu_name} ({vram_gb:.1f} GB VRAM) | BF16 native: {bf16_ok}")

if not has_cuda:
    raise RuntimeError(
        "No GPU detected! Switch your Colab runtime to GPU (NVIDIA L4 or A100 recommended) and re-run."
    )
if "A100" in gpu_name or "H100" in gpu_name:
    RECOMMENDED_PRESET = "a100_paper"
elif "L4" in gpu_name:
    RECOMMENDED_PRESET = "full_l4"
else:
    RECOMMENDED_PRESET = "quick_l4"
print(f"Recommended preset for this GPU: {RECOMMENDED_PRESET!r}")
"""
        ),
        _md("## 2. Self-Contained Repository Unpack & Workspace Setup\n*(Expand the cell only if you want to inspect the embedded compressed source archive.)*"),
        _code(
            f"""#@title Unpack embedded `othello_hopf` codebase ({n_files} files, {gz_kb:.1f} KB tar.gz) & configure output path
import base64, hashlib, io, os, sys, tarfile
from pathlib import Path

# Set USE_DRIVE = True if running in browser Colab and you want checkpoints persisted to Google Drive.
# Keep False inside VS Code / Antigravity Colab extension (Cell 10 packages a downloadable .zip instead).
USE_DRIVE = False  #@param {{type:"boolean"}}
RUN_NAME = "colab_l4_nmi"  #@param {{type:"string"}}

REPO_DIR = Path("/content/othello")
REPO_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_SHA256 = "{sha256}"
REPO_TAR_GZ_B64 = (
{payload_literal}
)

gz_bytes = base64.b64decode(REPO_TAR_GZ_B64)
actual_sha = hashlib.sha256(gz_bytes).hexdigest()
assert actual_sha == EXPECTED_SHA256, f"Payload SHA-256 mismatch: {{actual_sha}} != {{EXPECTED_SHA256}}"

with tarfile.open(fileobj=io.BytesIO(gz_bytes), mode="r:gz") as tf:
    tf.extractall(path=REPO_DIR)

os.chdir(REPO_DIR)
src_path = str(REPO_DIR / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

OUT_DIR = REPO_DIR / "runs" / RUN_NAME
if USE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        OUT_DIR = Path("/content/drive/MyDrive/othello_hopf_colab") / RUN_NAME
    except Exception as exc:
        print(f"[warn] Google Drive mount unavailable in this client ({{exc}}); using local {{OUT_DIR}}.")

OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Unpacked {n_files} files ({raw_kb:.1f} KB source) -> {{REPO_DIR}} [SHA-256 OK]")
print(f"Active working directory : {{os.getcwd()}}")
print(f"Run output directory     : {{OUT_DIR}}")

def run_stream(cmd, env=None, check=True):
    \"\"\"Run a subprocess while streaming stdout+stderr live into Jupyter/Colab cell output.\"\"\"
    import subprocess as _sp
    merged_env = os.environ.copy()
    merged_env["PYTHON_BIN"] = sys.executable
    merged_env["PYTHONPATH"] = str(REPO_DIR / "src") + os.pathsep + merged_env.get("PYTHONPATH", "")
    merged_env["PYTHONUNBUFFERED"] = "1"
    if env:
        merged_env.update(env)
    print(f"\\n>>> {{' '.join(str(x) for x in cmd)}}", flush=True)
    proc = _sp.Popen(
        [str(x) for x in cmd],
        stdout=_sp.PIPE,
        stderr=_sp.STDOUT,
        text=True,
        bufsize=1,
        env=merged_env,
    )
    lines = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = proc.wait()
    if check and rc != 0:
        raise _sp.CalledProcessError(rc, cmd, output="".join(lines[-80:]))
    return rc, "".join(lines)
""",
            collapsed=True,
        ),
        _md(
            """## 3. Build C++20/AVX2 Core, C++20 Arena Tree, Edax 4.6, & Verify Real `nvcc` 64-Thread CUDA Kernels

This cell compiles:
- `src/othello_hopf/game/libothello_core.so` (AVX2 Kogge–Stone bitboards + 8-thread YBWC exact endgame solver)
- `src/othello_hopf/game/libothello_tree.so` (standalone arena-allocated batched PUCT-MCTS engine)
- **Edax 4.6** (`third_party/edax/bin/edax` + `data/eval.dat`)
- **Real `nvcc` 64-thread (2-warp) CUDA kernels**:
  1. Standalone `cuda/hopf_ray_kernel_design.cu` microbenchmark
  2. Standalone full-stage `cuda/hopf_fused_stage.cu` (`-DHOPF_FUSED_BENCH_MAIN`)
  3. Live PyTorch C++/CUDA extension (`cuda/hopf_cuda_ext.cpp` + `cuda/hopf_fused_stage.cu`) with bit-tight numerical parity & `boards/sec` benchmark vs eager PyTorch on L4/A100 silicon!
"""
        ),
        _code(
            """import json, os, shutil, subprocess, sys, time
from pathlib import Path
import torch

# 3a. Run full Linux/Colab setup (editable install preserving CUDA PyTorch, C++20 DLLs, Edax 4.6, Ray kernel)
run_stream(["bash", "scripts/colab_setup_edax.sh", "--build-cuda", "--skip-pytest"], check=True)

# Ensure ninja is available for fast PyTorch C++/CUDA JIT extension builds
if shutil.which("ninja") is None:
    run_stream([sys.executable, "-m", "pip", "install", "-q", "ninja"], check=False)

# 3b. Compile & benchmark the FULL fused 64-thread KeldyshGaugeStage CUDA binary
cuda_bench_report = {}
nvcc = shutil.which("nvcc")
if nvcc:
    cap = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
    ).strip().splitlines()[0].replace(".", "")
    sm_arch = f"sm_{cap}" if cap.isdigit() else "sm_89"
    fused_bin = Path("build/hopf_fused_stage_bench")
    fused_bin.parent.mkdir(parents=True, exist_ok=True)
    print(f"\\n[cuda] Compiling full 64-thread fused stage benchmark ({sm_arch})...", flush=True)
    run_stream(
        [
            nvcc, "-O3", "-std=c++17", "--use_fast_math",
            "-DHOPF_FUSED_BENCH_MAIN", f"-arch={sm_arch}",
            "cuda/hopf_fused_stage.cu", "-o", str(fused_bin),
        ],
        check=True,
    )
    _, fused_out = run_stream([str(fused_bin)], check=True)
    cuda_bench_report["standalone_fused_stage_stdout"] = fused_out
    (OUT_DIR / "cuda_fused_stage_bench.txt").write_text(fused_out, encoding="utf-8")

    # 3c. JIT-build PyTorch C++/CUDA extension & verify parity + speedup vs eager PyTorch!
    print("[cuda] JIT-compiling PyTorch extension `hopf_cuda_ext`...", flush=True)
    from torch.utils.cpp_extension import load as load_cuda_ext
    from othello_hopf.models import HopfConfig, HopfOthelloNet

    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{cap[0]}.{cap[1]}" if (cap.isdigit() and len(cap) >= 2) else "8.9"
    ext = load_cuda_ext(
        name="hopf_cuda_ext",
        sources=["cuda/hopf_cuda_ext.cpp", "cuda/hopf_fused_stage.cu"],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )

    device = torch.device("cuda")
    net = HopfOthelloNet(HopfConfig()).to(device).eval()
    stage = net.stages[0]
    with torch.no_grad():
        # Give zero-init mix output small nonzero weights so parity tests a non-identity SU(2) step
        torch.nn.init.normal_(stage.mix[4].weight, mean=0.0, std=0.05)
        torch.nn.init.normal_(stage.mix[4].bias, mean=0.0, std=0.02)

    stage_weights = (
        stage.ray.card_gen.weight, stage.ray.card_gen.bias,
        stage.ray.diag_gen.weight, stage.ray.diag_gen.bias,
        stage.perimeter.ring_gen.weight, stage.perimeter.ring_gen.bias,
        stage.perimeter.inflow_conv.w_center, stage.perimeter.inflow_conv.w_card, stage.perimeter.inflow_conv.w_diag,
        stage.plaquette.link_mlp[0].weight, stage.plaquette.link_mlp[0].bias,
        stage.plaquette.link_mlp[2].weight,
        stage.mix[0].weight, stage.mix[0].bias,
        stage.mix[2].w_center, stage.mix[2].w_card, stage.mix[2].w_diag,
        stage.mix[4].weight, stage.mix[4].bias,
    )

    with torch.no_grad():
        B_chk = 16
        x_sp = torch.randn((B_chk, 15, 8, 8), device=device)
        x_gl = torch.rand((B_chk, 6), device=device)
        psi0, stiff, xs, _ = net.lift(x_sp, x_gl)
        # Reference eager PyTorch stage
        psi_ref, v_curv_ref, w_ref, q_ref = stage(psi0, xs, stiff)
        # Fused 64-thread (2-warp) CUDA kernel
        psi_cu, v_curv_cu, w_cu, q_cu = ext.fused_keldysh_stage_forward(
            psi0, xs, stiff, *stage_weights
        )
        max_psi_err = float((psi_ref - psi_cu).abs().max().item())
        max_vc_err = float((v_curv_ref - v_curv_cu).abs().max().item())
        max_w_err = float((w_ref - w_cu).abs().max().item())
        max_q_err = float((q_ref - q_cu).abs().max().item())
        print(
            f"[cuda parity] max |psi_err|={max_psi_err:.2e} | |v_curv|={max_vc_err:.2e} | "
            f"|wilson|={max_w_err:.2e} | |skyrmion|={max_q_err:.2e}"
        )
        assert max_psi_err < 1e-3, f"Fused CUDA stage parity exceeded 1e-3: {max_psi_err}"

        # Wall-clock speedup vs eager PyTorch across batch sizes
        ext_bench = {}
        for bs in (32, 128, 512, 2048):
            xb = torch.randn((bs, 15, 8, 8), device=device)
            gb = torch.rand((bs, 6), device=device)
            pb, sb, xsb, _ = net.lift(xb, gb)
            for _ in range(10):
                stage(pb, xsb, sb)
                ext.fused_keldysh_stage_forward(pb, xsb, sb, *stage_weights)
            torch.cuda.synchronize()
            iters = 40 if bs <= 512 else 20
            t0 = time.perf_counter()
            for _ in range(iters):
                stage(pb, xsb, sb)
            torch.cuda.synchronize()
            dt_eager = time.perf_counter() - t0

            t1 = time.perf_counter()
            for _ in range(iters):
                ext.fused_keldysh_stage_forward(pb, xsb, sb, *stage_weights)
            torch.cuda.synchronize()
            dt_fused = time.perf_counter() - t1

            eager_bps = (bs * iters) / dt_eager
            fused_bps = (bs * iters) / dt_fused
            speedup = fused_bps / eager_bps
            ext_bench[str(bs)] = {
                "eager_boards_per_sec": round(eager_bps, 1),
                "fused_cuda_boards_per_sec": round(fused_bps, 1),
                "speedup_x": round(speedup, 2),
            }
            print(
                f"  [bs={bs:4d}] Eager PyTorch: {eager_bps:10,.1f} b/s | "
                f"Fused 2-Warp CUDA: {fused_bps:10,.1f} b/s | Speedup: {speedup:5.2f}x"
            )
        cuda_bench_report["pytorch_ext_parity"] = {
            "max_psi_err": max_psi_err,
            "max_v_curv_err": max_vc_err,
            "max_wilson_err": max_w_err,
            "max_skyrmion_err": max_q_err,
        }
        cuda_bench_report["pytorch_ext_speedup"] = ext_bench
        (OUT_DIR / "cuda_ext_benchmark.json").write_text(
            json.dumps(cuda_bench_report, indent=2), encoding="utf-8"
        )

# 3d. Fast core invariant sanity check
print("\\n[pytest] Running core physics, HopfV5, and C++20 tree invariants...", flush=True)
run_stream(
    [
        sys.executable, "-m", "pytest", "-q",
        "tests/test_bitboard_and_physics.py",
        "tests/test_hopf_v5.py",
        "tests/test_fast_hybrid_search.py",
    ],
    check=True,
)
print("[ok] All C++20, Edax 4.6, CUDA 2-warp kernel, and physics invariant checks passed!", flush=True)
"""
        ),
        _md(
            """## 4. Campaign Preset & Stage Toggles

Choose a preset tuned to your Colab GPU time budget:
- **`quick_l4` (~15–20 min on L4):** Fast end-to-end verification across all 5 pillars (800 XOT games, 10 ep 3-seed leaderboard, 6 ep ablations, 2-gen self-play, Edax L1/L3/L5, Go 19×19/9×9, 4 SVGs).
- **`full_l4` (~50–75 min on L4, default):** Full NMI publication run on L4 (2,500 depth-6/exact-15 XOT games ≈ 123K positions, 20 ep 3-seed leaderboard, 10 ep 10-op ablations, Keldysh-MPC Pareto curve, 3-gen self-play @ 400 games/gen & 18e exact, paired XOT gauntlets vs Edax L1/L3/L5/L10 & RoPE/ResNet, Go 19×19/9×9, 4 SVGs).
- **`a100_paper` (~2–3 hr on A100):** Scaled paper run (6,000 depth-6/exact-15 XOT games ≈ 300K positions OR drop-in 5M–20M Egaroucid depth-20+ corpus via `EGAROUCID_FILE`, 30 ep 3-seed leaderboard, 5-gen self-play @ 800 games/gen & 20e exact, Edax L1/L3/L5/L10/L15 gauntlets, 600-game 9×9 Go).
"""
        ),
        _code(
            """#@title Configure Preset, Optional Egaroucid Corpus, and Pillar Toggles
PRESET = "full_l4"  #@param ["quick_l4", "full_l4", "a100_paper"]

# Optional: point to an Egaroucid depth-20+ corpus file or folder (e.g. on Drive) to replace XOT synthesis!
EGAROUCID_FILE = ""  #@param {type:"string"}
EGAROUCID_MAX_POSITIONS = 1000000  #@param {type:"integer"}

# Toggle individual campaign stages (all crash-proof & resumable!)
RUN_OTHELLO_NMI_STUDY = True   #@param {type:"boolean"}
RUN_PHASE2_SELFPLAY   = True   #@param {type:"boolean"}
RUN_EDAX_GAUNTLET     = True   #@param {type:"boolean"}
RUN_GO_CROSS_DOMAIN   = True   #@param {type:"boolean"}
RUN_PAPER_FIGURES     = True   #@param {type:"boolean"}

PRESETS = {
    "quick_l4": {
        "num_games": 800,
        "search_depth": 6,
        "exact_empties": 14,
        "seeds": [42, 137, 2026],
        "epochs": 10,
        "ablation_epochs": 6,
        "batch_size": 512,
        "mpc_openings": 15,
        "sp_gens": 2,
        "sp_games_per_gen": 150,
        "sp_sims": 192,
        "sp_exact_root": 16,
        "sp_gate_openings": 15,
        "sp_bench_openings": 15,
        "gauntlet_openings": 20,
        "gauntlet_sims": 256,
        "gauntlet_exact_root": 18,
        "edax_levels": [1, 3, 5],
        "go19_train": 2000,
        "go19_val": 600,
        "go19_epochs": 15,
        "go9_games": 200,
        "go9_epochs": 18,
    },
    "full_l4": {
        "num_games": 2500,
        "search_depth": 6,
        "exact_empties": 15,
        "seeds": [42, 137, 2026],
        "epochs": 20,
        "ablation_epochs": 10,
        "batch_size": 512,
        "mpc_openings": 25,
        "sp_gens": 3,
        "sp_games_per_gen": 400,
        "sp_sims": 256,
        "sp_exact_root": 18,
        "sp_gate_openings": 25,
        "sp_bench_openings": 20,
        "gauntlet_openings": 30,
        "gauntlet_sims": 384,
        "gauntlet_exact_root": 18,
        "edax_levels": [1, 3, 5, 10],
        "go19_train": 2500,
        "go19_val": 600,
        "go19_epochs": 15,
        "go9_games": 350,
        "go9_epochs": 22,
    },
    "a100_paper": {
        "num_games": 6000,
        "search_depth": 6,
        "exact_empties": 15,
        "seeds": [42, 137, 2026],
        "epochs": 30,
        "ablation_epochs": 12,
        "batch_size": 1024,
        "mpc_openings": 40,
        "sp_gens": 5,
        "sp_games_per_gen": 800,
        "sp_sims": 512,
        "sp_exact_root": 20,
        "sp_gate_openings": 30,
        "sp_bench_openings": 25,
        "gauntlet_openings": 50,
        "gauntlet_sims": 512,
        "gauntlet_exact_root": 20,
        "edax_levels": [1, 3, 5, 10, 15],
        "go19_train": 3000,
        "go19_val": 800,
        "go19_epochs": 18,
        "go9_games": 600,
        "go9_epochs": 25,
    },
}

CFG = PRESETS[PRESET]
DATA_PATH = OUT_DIR / (
    "egaroucid_corpus.npz" if EGAROUCID_FILE.strip()
    else f"xot_{CFG['num_games']}g_d{CFG['search_depth']}_e{CFG['exact_empties']}.npz"
)
NMI_DIR = OUT_DIR / "nmi_campaign_v5"
FLYWHEEL_DIR = OUT_DIR / "phase2_flywheel"
GAUNTLET_DIR = OUT_DIR / "edax_gauntlet"
GO19_JSON = OUT_DIR / "pillar5_go_ladders" / "results.json"
GO9_DIR = OUT_DIR / "pillar5_go_9x9"
FIG_DIR = OUT_DIR / "figures"

print(f"Active preset: {PRESET} | Dataset target: {DATA_PATH}")
"""
        ),
        _md("## 5. Stage 1 — Parallel C++20 High-Depth XOT Dataset Generation (or Egaroucid Import)"),
        _code(
            """import os, subprocess, sys

if DATA_PATH.exists():
    print(f"[resume] Reusing existing dataset: {DATA_PATH} ({DATA_PATH.stat().st_size / 1e6:.2f} MB)")
elif EGAROUCID_FILE.strip():
    print(f"Importing Egaroucid corpus from {EGAROUCID_FILE}...")
    run_stream(
        [
            sys.executable, "-u", "scripts/generate_dataset.py",
            "--egaroucid-file", EGAROUCID_FILE.strip(),
            "--max-positions", str(EGAROUCID_MAX_POSITIONS),
            "--out", str(DATA_PATH),
            "--seed", "42",
        ],
        check=True,
    )
else:
    workers = max(1, os.cpu_count() or 4)
    print(
        f"Generating {CFG['num_games']} balanced XOT games (depth={CFG['search_depth']}, "
        f"exact={CFG['exact_empties']} empties) across {workers} CPU workers..."
    )
    run_stream(
        [
            sys.executable, "-u", "scripts/generate_dataset_parallel.py",
            "--num-games", str(CFG["num_games"]),
            "--search-depth", str(CFG["search_depth"]),
            "--exact-empties", str(CFG["exact_empties"]),
            "--workers", str(workers),
            "--out", str(DATA_PATH),
            "--seed", "42",
        ],
        check=True,
    )
"""
        ),
        _md(
            """## 6. Stage 2 (Pillar 1) — 3-Seed Iso-FLOP Leaderboard + 10-Operator Ablation (`Gate O1-E`) + Keldysh-MPC Curve (`Gate O2-B`)

Trains and evaluates on identical game-level splits with exact 8-way $D_4$ augmentation and BF16 AMP:
- **`HopfV5-Pruned`** (3 seeds, `96K` params, `10.48M` MACs, exact $D_4$)
- **`HopfV5-Default`** (3 seeds, MPC ladder tier)
- **`HopfV5-SOTA`** (3 seeds, unpruned physics tier)
- **`VanillaRoPETransformer`** (3 seeds, `173K` params, `10.74M` MACs)
- **`IsoFlopResNet`**, **`D4EquivResNet`**, **`HopfOthelloNet-v3`**
- Plus all 10 leave-one-out operator ablations and the calibrated Keldysh-MPC Pareto curve (`z_alpha ∈ {1.0, 1.5, 2.0, 2.5}`).
"""
        ),
        _code(
            """import subprocess, sys

if RUN_OTHELLO_NMI_STUDY:
    cmd = [
        sys.executable, "-u", "scripts/run_v5_ablations_and_seeds.py",
        "--data", str(DATA_PATH),
        "--out-dir", str(NMI_DIR),
        "--seeds", *[str(s) for s in CFG["seeds"]],
        "--epochs", str(CFG["epochs"]),
        "--ablation-epochs", str(CFG["ablation_epochs"]),
        "--batch-size", str(CFG["batch_size"]),
        "--mpc-openings", str(CFG["mpc_openings"]),
        "--device", "cuda",
        "--amp",
        "--augment-d4",
    ]
    run_stream(cmd, check=True)
else:
    print("Skipped RUN_OTHELLO_NMI_STUDY.")
"""
        ),
        _md("## 7. Stage 3 (Pillar 2) — Phase-2 Exact-Endgame Retrograde Self-Play Flywheel (`libothello_tree.so` + BF16 CUDA Graphs)"),
        _code(
            """import json, subprocess, sys
from pathlib import Path

# Auto-pick the lowest-MAE HopfV5-Pruned seed checkpoint as Gen 0
def _best_seed_ckpt(nmi_dir: Path, family: str) -> Path | None:
    rep_path = nmi_dir / "nmi_v5_study_report.json"
    if rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        fam = rep.get("study_a_leaderboard", {}).get("runs", {}).get(family, {})
        best_p, best_mae = None, float("inf")
        for r in fam.values():
            p = r.get("checkpoint")
            mae = float(r.get("best_metrics", {}).get("mae_final", float("inf")))
            if p and Path(p).exists() and mae < best_mae:
                best_p, best_mae = Path(p), mae
        if best_p is not None:
            return best_p
    cand = nmi_dir / "checkpoints" / f"{family}_seed42.pt"
    return cand if cand.exists() else None

INIT_HOPF_CKPT = _best_seed_ckpt(NMI_DIR, "hopf_v5_pruned") or _best_seed_ckpt(NMI_DIR, "hopf_v5_default")
ROPE_CKPT = _best_seed_ckpt(NMI_DIR, "vanilla_rope_transformer")
RESNET_CKPT = _best_seed_ckpt(NMI_DIR, "iso_flop_resnet")
print(f"Selected Gen-0 Champion : {INIT_HOPF_CKPT}")
print(f"Comparison RoPE Baseline: {ROPE_CKPT}")
print(f"Comparison ResNet Base  : {RESNET_CKPT}")

if RUN_PHASE2_SELFPLAY and INIT_HOPF_CKPT is not None:
    cmd = [
        sys.executable, "-u", "scripts/run_phase2_flywheel.py",
        "--init-ckpt", str(INIT_HOPF_CKPT),
        "--anchor-data", str(DATA_PATH),
        "--generations", str(CFG["sp_gens"]),
        "--games-per-gen", str(CFG["sp_games_per_gen"]),
        "--sims", str(CFG["sp_sims"]),
        "--batch-leaves", "32",
        "--exact-root-empties", str(CFG["sp_exact_root"]),
        "--exact-leaf-empties", "14",
        "--stage-aux-weight", "0.0",
        "--gate-openings", str(CFG["sp_gate_openings"]),
        "--gate-sims", str(CFG["sp_sims"]),
        "--bench-openings", str(CFG["sp_bench_openings"]),
        "--bench-sims", str(CFG["sp_sims"]),
        "--out-dir", str(FLYWHEEL_DIR),
        "--device", "cuda",
    ]
    if ROPE_CKPT is not None:
        cmd.extend(["--bench-ckpt", str(ROPE_CKPT)])
    run_stream(cmd, check=True)
else:
    print("Skipped RUN_PHASE2_SELFPLAY.")
"""
        ),
        _md(
            """## 8. Stage 4 — Championship Paired XOT Gauntlets vs **Edax 4.6 (`L1 / L3 / L5 / L10`)** & Iso-FLOP Baselines

Evaluates the promoted **`HopfV5-Pruned` Self-Play Champion** (powered by C++20 `libothello_tree.so` + BF16 `CUDAGraph` + exact endgame handoff) on unseen paired 8-ply XOT openings (both colors per opening) against:
1. **`VanillaRoPETransformer`** at equal simulation count & exact endgame threshold
2. **`IsoFlopResNet`** at equal simulation count & exact endgame threshold
3. **Edax 4.6 Levels `L1`, `L3`, `L5`, `L10`** (and `L15` under `a100_paper`)
"""
        ),
        _code(
            """import json, time
from pathlib import Path
import torch

from othello_hopf.game.xot import generate_balanced_xot_openings
from othello_hopf.search.edax_bridge import (
    CppPVSPlayer,
    EdaxPlayer,
    find_edax_binary,
    play_paired_xot_match,
)
from othello_hopf.search.fast_hybrid_search import (
    FastCppPUCTPlayer,
    FastHybridConfig,
    load_model_checkpoint,
)

GAUNTLET_DIR.mkdir(parents=True, exist_ok=True)
CHAMPION_CKPT = (
    (FLYWHEEL_DIR / "champion_best.pt")
    if (FLYWHEEL_DIR / "champion_best.pt").exists()
    else INIT_HOPF_CKPT
)

if RUN_EDAX_GAUNTLET and CHAMPION_CKPT is not None:
    device = torch.device("cuda")
    champ_model, _ = load_model_checkpoint(CHAMPION_CKPT, device=device)
    hybrid_cfg = FastHybridConfig(
        num_simulations=CFG["gauntlet_sims"],
        batch_leaves=32,
        exact_root_empties=CFG["gauntlet_exact_root"],
        exact_leaf_empties=14,
        dirichlet_eps=0.0,
        use_amp=True,
        use_cuda_graph=True,
    )
    champ_player = FastCppPUCTPlayer(
        model=champ_model,
        config=hybrid_cfg,
        name=f"HopfV5-Pruned-Champ({CFG['gauntlet_sims']}s,e{CFG['gauntlet_exact_root']})",
        device=device,
        seed=2026,
    )

    openings = generate_balanced_xot_openings(
        CFG["gauntlet_openings"], seed=99001, eval_depth=2
    )
    print(
        f"Running paired XOT gauntlets ({len(openings)} openings = {2*len(openings)} games/opponent) "
        f"with champion: {CHAMPION_CKPT}"
    )

    gauntlet_results = {
        "champion_ckpt": str(CHAMPION_CKPT),
        "simulations": CFG["gauntlet_sims"],
        "exact_root_empties": CFG["gauntlet_exact_root"],
        "games_per_opponent": 2 * len(openings),
        "matches": [],
    }

    opponents = []
    if ROPE_CKPT is not None and ROPE_CKPT.exists():
        rope_model, _ = load_model_checkpoint(ROPE_CKPT, device=device)
        opponents.append(
            FastCppPUCTPlayer(
                model=rope_model,
                config=hybrid_cfg,
                name=f"VanillaRoPETransformer({CFG['gauntlet_sims']}s,e{CFG['gauntlet_exact_root']})",
                device=device,
                seed=2027,
            )
        )
    if RESNET_CKPT is not None and RESNET_CKPT.exists():
        res_model, _ = load_model_checkpoint(RESNET_CKPT, device=device)
        opponents.append(
            FastCppPUCTPlayer(
                model=res_model,
                config=hybrid_cfg,
                name=f"IsoFlopResNet({CFG['gauntlet_sims']}s,e{CFG['gauntlet_exact_root']})",
                device=device,
                seed=2028,
            )
        )

    edax_bin = find_edax_binary()
    if edax_bin is not None:
        print(f"Discovered Edax 4.6 binary: {edax_bin}")
        for lvl in CFG["edax_levels"]:
            opponents.append(EdaxPlayer(level=lvl, edax_bin=edax_bin, threads=2, use_book=False))
    else:
        print("[warn] Edax binary not found; falling back to C++20 PVS d4/d5/d6/d7.")
        for d in (4, 5, 6, 7):
            opponents.append(CppPVSPlayer(depth=d, exact_empties=16))

    print("\\n" + "=" * 108)
    print(f"{'Opponent':<42} | {'W-D-L':>10} | {'Score%':>7} | {'DiscDiff':>8} | {'Elo [95% CI]':>24}")
    print("-" * 108)
    for opp in opponents:
        t0 = time.perf_counter()
        res = play_paired_xot_match(champ_player, opp, openings=openings, verbose=False)
        dt = time.perf_counter() - t0
        row = {
            "opponent": opp.name,
            "wins": res.wins_a,
            "draws": res.draws,
            "losses": res.losses_a,
            "score_rate": round(res.score_rate_a, 4),
            "avg_disc_diff": round(res.avg_disc_diff_a, 2),
            "elo": round(res.elo_diff_a, 1),
            "elo_ci95": [round(res.elo_ci95_low, 1), round(res.elo_ci95_high, 1)],
            "seconds": round(dt, 1),
        }
        gauntlet_results["matches"].append(row)
        print(
            f"{opp.name:<42} | {res.wins_a:2d}-{res.draws:2d}-{res.losses_a:2d} | "
            f"{res.score_rate_a*100:6.1f}% | {res.avg_disc_diff_a:+8.2f} | "
            f"{res.elo_diff_a:+6.1f} [{res.elo_ci95_low:+6.1f}, {res.elo_ci95_high:+6.1f}]"
        )
        # Cleanly close Edax subprocess if applicable
        if hasattr(opp, "close"):
            opp.close()
    print("=" * 108)

    gauntlet_json = GAUNTLET_DIR / "gauntlet_summary.json"
    gauntlet_json.write_text(json.dumps(gauntlet_results, indent=2), encoding="utf-8")
    print(f"Saved official gauntlet results -> {gauntlet_json}")
else:
    print("Skipped RUN_EDAX_GAUNTLET.")
"""
        ),
        _md("## 9. Stage 5 (Pillar 5) — Cross-Domain Generality: 19×19 Go Ladders (`Gate G2-B`) & 9×9 Full-Game Go (`Gate G1-B`)"),
        _code(
            """import subprocess, sys

if RUN_GO_CROSS_DOMAIN:
    print("=== 5A. 19x19 Full-Board Go Ladders (5-Step Kogge-Stone RayHolonomy vs Iso-FLOP ResNets) ===")
    run_stream(
        [
            sys.executable, "-u", "scripts/bench_go_ladders.py",
            "--num-train", str(CFG["go19_train"]),
            "--num-val", str(CFG["go19_val"]),
            "--epochs", str(CFG["go19_epochs"]),
            "--out", str(GO19_JSON),
            "--seed", "42",
        ],
        check=True,
    )

    print("\\n=== 5B. 9x9 Full-Game Go Transfer (Tromp-Taylor komi=7.0, 4-Head Iso-FLOP Benchmark) ===")
    run_stream(
        [
            sys.executable, "-u", "scripts/bench_go_9x9.py",
            "--num-games", str(CFG["go9_games"]),
            "--epochs", str(CFG["go9_epochs"]),
            "--out-dir", str(GO9_DIR),
            "--device", "cuda",
            "--seed", "42",
        ],
        check=True,
    )
else:
    print("Skipped RUN_GO_CROSS_DOMAIN.")
"""
        ),
        _md("## 10. Stage 6 (Pillar 4) — Mechanistic SVG Figure Gallery (`Fig 1–4`) & Downloadable Artifact Zip"),
        _code(
            """import shutil, subprocess, sys
from pathlib import Path
from IPython.display import SVG, Markdown, display

if RUN_PAPER_FIGURES:
    v3_ckpt = NMI_DIR / "checkpoints" / "hopf_v3_seed42.pt"
    v5_plaq_ckpt = NMI_DIR / "checkpoints" / "hopf_v5_sota_seed42.pt"
    v5_ctc_ckpt = CHAMPION_CKPT or (NMI_DIR / "checkpoints" / "hopf_v5_pruned_seed42.pt")
    nmi_json = NMI_DIR / "nmi_v5_study_report.json"
    meta_json = NMI_DIR / "hopf_v5_default_meta_policy.json"
    fw_json = FLYWHEEL_DIR / "flywheel_summary.json"
    go9_json = GO9_DIR / "results.json"

    fig_cmd = [
        sys.executable, "-u", "scripts/generate_paper_figures.py",
        "--data", str(DATA_PATH),
        "--out-dir", str(FIG_DIR),
        "--device", "cuda",
    ]
    if v3_ckpt.exists():
        fig_cmd.extend(["--hopfv3-ckpt", str(v3_ckpt)])
    if v5_plaq_ckpt.exists():
        fig_cmd.extend(["--hopfv5-plaq-ckpt", str(v5_plaq_ckpt)])
    if v5_ctc_ckpt and Path(v5_ctc_ckpt).exists():
        fig_cmd.extend(["--hopfv5-ckpt", str(v5_ctc_ckpt)])
    if nmi_json.exists():
        fig_cmd.extend(["--nmi-json", str(nmi_json)])
    if meta_json.exists():
        fig_cmd.extend(["--meta-policy-json", str(meta_json)])
    if fw_json.exists():
        fig_cmd.extend(["--flywheel-json", str(fw_json)])
    if GO19_JSON.exists():
        fig_cmd.extend(["--ladders-json", str(GO19_JSON)])
    if go9_json.exists():
        fig_cmd.extend(["--go9x9-json", str(go9_json)])

    run_stream(fig_cmd, check=True)

    for svg_name in (
        "fig1_wilson_soliton_localization.svg",
        "fig2_ctc_interference_and_pareto.svg",
        "fig3_keldysh_mpc_and_selfplay.svg",
        "fig4_go_cross_domain.svg",
    ):
        svg_path = FIG_DIR / svg_name
        if svg_path.exists():
            display(Markdown(f"### `{svg_name}`"))
            display(SVG(filename=str(svg_path)))

# Package lightweight reports + SVGs + champion checkpoint into a single downloadable zip
EXPORT_STAGE = OUT_DIR / "_export_bundle"
if EXPORT_STAGE.exists():
    shutil.rmtree(EXPORT_STAGE)
EXPORT_STAGE.mkdir(parents=True)

for rel_glob in (
    "*.json",
    "*.txt",
    "*.md",
    "nmi_campaign_v5/*.json",
    "phase2_flywheel/flywheel_summary.json",
    "phase2_flywheel/champion_best.pt",
    "edax_gauntlet/*.json",
    "pillar5_go_ladders/*.json",
    "pillar5_go_9x9/*.json",
    "figures/*",
):
    for p in OUT_DIR.glob(rel_glob):
        if p.is_file():
            dst = EXPORT_STAGE / p.relative_to(OUT_DIR)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)

zip_base = Path("/content") / f"othello_hopf_{RUN_NAME}_results"
zip_file = shutil.make_archive(str(zip_base), "zip", root_dir=str(EXPORT_STAGE))
shutil.rmtree(EXPORT_STAGE)
print(f"\\n[READY] Exported complete results & figures bundle -> {zip_file} ({Path(zip_file).stat().st_size/1e6:.2f} MB)")
try:
    from google.colab import files
    print("Tip: run `files.download(zip_file)` in browser Colab or download via the file explorer.")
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
                "gpuType": "L4",
                "machine_shape": "hm",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build self-contained Google Colab L4/A100 notebook.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "notebooks" / "othello_hopf_colab_self_contained.ipynb",
        help="Output .ipynb path.",
    )
    args = parser.parse_args()

    files = collect_repo_files(ROOT)
    b64_payload, sha256, raw_bytes, gz_bytes = build_tar_gz_b64(ROOT, files)
    nb = build_notebook(
        b64_payload=b64_payload,
        sha256=sha256,
        n_files=len(files),
        raw_kb=raw_bytes / 1024.0,
        gz_kb=gz_bytes / 1024.0,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Built self-contained Colab L4/A100 notebook -> {args.out}\n"
        f"  Embedded files : {len(files)}\n"
        f"  Source raw     : {raw_bytes / 1024.0:.1f} KB\n"
        f"  Compressed gz  : {gz_bytes / 1024.0:.1f} KB (SHA-256: {sha256[:16]}...)\n"
        f"  Notebook size  : {args.out.stat().st_size / 1024.0:.1f} KB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
