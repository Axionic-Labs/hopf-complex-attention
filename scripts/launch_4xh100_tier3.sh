#!/usr/bin/env bash
# =============================================================================
# Turnkey 4x H100 (24 H100-Hours -> 6 Wall-Clock Hours) Tier-3 World #1 SOTA
# Bootstrapper & Launcher for Ubuntu / Linux GPU Nodes
# =============================================================================
# Performs end-to-end 1-command node provisioning & launch:
#   1. Auto-detects GPUs via `nvidia-smi` (defaults to 4x H100 or detected count)
#   2. Installs `othello-hopf` in editable mode (preserving pre-installed CUDA PyTorch/Triton)
#   3. Compiles native C++20 `libothello_core.so` & `libothello_tree.so` with `-O3 -march=native`
#   4. Compiles Edax 4.7 (`third_party/edax`) + Egaroucid 7.x Console (`--with-egaroucid`)
#   5. Downloads Official Egaroucid L17 (401 MB) + L11 v0002_0 (1.3 GB) archives
#   6. Launches 5-phase 6-hour orchestrator `scripts/run_tier3_4xh100_6hr.py`
#
# Usage:
#   bash scripts/launch_4xh100_tier3.sh
#   bash scripts/launch_4xh100_tier3.sh --total-hours 6.0 --num-gpus 4 --resume
#   bash scripts/launch_4xh100_tier3.sh --dry-run
# =============================================================================

set -euo pipefail

NUM_GPUS=""
TOTAL_HOURS="6.0"
TIER="xl"
OUT_DIR="runs/tier3_4xh100_6hr"
MMAP_DIR="data/tier3_mmap"
EG_DATA_DIR="data/egaroucid"
DRY_RUN=0
RESUME=0
SKIP_DOWNLOADS=0
SKIP_BUILD=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --num-gpus) NUM_GPUS="$2"; shift 2 ;;
        --total-hours) TOTAL_HOURS="$2"; shift 2 ;;
        --tier) TIER="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --mmap-dir) MMAP_DIR="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --resume) RESUME=1; shift ;;
        --skip-downloads) SKIP_DOWNLOADS=1; shift ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        -h|--help)
            echo "Usage: bash scripts/launch_4xh100_tier3.sh [--num-gpus N] [--total-hours 6.0] [--tier xl] [--out-dir DIR] [--resume] [--dry-run] [--skip-downloads] [--skip-build]"
            exit 0
            ;;
        *)
            echo "[WARN] Passing extra argument through: $1"
            shift
            ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

log()  { printf "\n\033[1;34m[tier3-h100]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[warn      ]\033[0m %s\n" "$*" >&2; }
ok()   { printf "\033[1;32m[ok        ]\033[0m %s\n" "$*"; }

# -----------------------------------------------------------------------------
# 1. Verify 4x H100 / Multi-GPU Hardware & Hopper Runtime Environment
# -----------------------------------------------------------------------------
log "1/6 Checking NVIDIA GPU topology and system toolchain..."

# Auto-provision missing build/archive tools on minimal root Ubuntu containers (RunPod/Lambda)
MISSING_PKGS=()
command -v g++   >/dev/null 2>&1 || MISSING_PKGS+=(build-essential)
command -v make  >/dev/null 2>&1 || MISSING_PKGS+=(build-essential)
command -v cmake >/dev/null 2>&1 || MISSING_PKGS+=(cmake)
command -v 7z    >/dev/null 2>&1 || MISSING_PKGS+=(p7zip-full)
command -v curl  >/dev/null 2>&1 || MISSING_PKGS+=(curl)
command -v git   >/dev/null 2>&1 || MISSING_PKGS+=(git)
if [[ "${#MISSING_PKGS[@]}" -gt 0 ]]; then
    # Deduplicate package names
    UNIQUE_PKGS=()
    for pkg in "${MISSING_PKGS[@]}"; do
        skip=0
        for u in "${UNIQUE_PKGS[@]}"; do
            if [[ "${u}" == "${pkg}" ]]; then skip=1; break; fi
        done
        if [[ "${skip}" -eq 0 ]]; then UNIQUE_PKGS+=("${pkg}"); fi
    done
    if [[ "$(id -u)" -eq 0 ]] && command -v apt-get >/dev/null 2>&1; then
        log "Installing missing system packages via apt-get: ${UNIQUE_PKGS[*]}"
        DEBIAN_FRONTEND=noninteractive apt-get update -qq
        DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${UNIQUE_PKGS[@]}"
        ok "Provisioned system packages: ${UNIQUE_PKGS[*]}"
    else
        warn "Missing tools (${UNIQUE_PKGS[*]}) and non-root/no apt-get; builds or downloads may be skipped."
    fi
fi

DETECTED_GPUS=0
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv
    DETECTED_GPUS="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d '[:space:]')"
else
    warn "nvidia-smi not found; assuming CPU-only / dry-run environment."
fi

if [[ -z "${NUM_GPUS}" ]]; then
    if [[ "${DETECTED_GPUS}" -ge 1 ]]; then
        NUM_GPUS="${DETECTED_GPUS}"
    else
        NUM_GPUS="1"
    fi
fi

if [[ "${DETECTED_GPUS}" -gt 0 && "${DETECTED_GPUS}" -lt 4 ]]; then
    warn "Detected ${DETECTED_GPUS} GPU(s) (< 4x H100 target); proceeding with NUM_GPUS=${NUM_GPUS}."
elif [[ "${DETECTED_GPUS}" -ge 4 ]]; then
    ok "Detected ${DETECTED_GPUS} GPUs; configured NUM_GPUS=${NUM_GPUS} for 6.0h Tier-3 SOTA run."
fi

# Hopper / Multi-GPU NCCL & Allocator Tuning
CPU_CORES="$(nproc 2>/dev/null || echo 16)"
OMP_THREADS="$(( CPU_CORES / (NUM_GPUS > 0 ? NUM_GPUS : 1) ))"
if [[ "${OMP_THREADS}" -lt 2 ]]; then OMP_THREADS=2; fi
if [[ "${OMP_THREADS}" -gt 16 ]]; then OMP_THREADS=16; fi

export OMP_NUM_THREADS="${OMP_THREADS}"
export MKL_NUM_THREADS="${OMP_THREADS}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export CUDA_DEVICE_MAX_CONNECTIONS=1

# -----------------------------------------------------------------------------
# 2. Install othello-hopf Editable Package (Preserving Pre-Installed PyTorch/Triton)
# -----------------------------------------------------------------------------
log "2/6 Installing othello-hopf package..."

if ! "${PYTHON_BIN}" -m pip install --no-deps --no-build-isolation -e . 2>/dev/null; then
    "${PYTHON_BIN}" -m pip install --no-deps --no-build-isolation --break-system-packages -e . 2>/dev/null || \
        warn "pip editable install skipped; using PYTHONPATH=${PYTHONPATH}"
fi

"${PYTHON_BIN}" - <<'PYEOF'
import torch
print(f"PyTorch {torch.__version__} | CUDA={torch.cuda.is_available()} | GPUs={torch.cuda.device_count()}")
try:
    import triton
    print(f"Triton  {triton.__version__} available (Flash HermitianCTC training active!)")
except Exception:
    print("Triton  not installed (BF16 eager fallback active)")
PYEOF
ok "Python / PyTorch / Triton runtime checked."

# -----------------------------------------------------------------------------
# 3-4. Compile Native C++20 Libraries + Edax 4.7 + Egaroucid Console (Single Pass)
# -----------------------------------------------------------------------------
if [[ "${SKIP_BUILD}" -eq 0 ]]; then
    log "3-4/6 Building C++20 core/tree (-O3 -march=native), Edax 4.7, and Egaroucid Console..."
    export CFLAGS="-O3 -march=native ${CFLAGS:-}"
    export CXXFLAGS="-O3 -march=native ${CXXFLAGS:-}"
    bash scripts/colab_setup_edax.sh --with-egaroucid --skip-pytest
    ok "Compiled native C++20 libraries and championship opponent engines."
else
    log "3-4/6 Skipping native C++ & Edax/Egaroucid builds (--skip-build)."
fi

# -----------------------------------------------------------------------------
# 5. Download Official Egaroucid L17 (401 MB) & L11 v0002_0 (1.3 GB) Archives
# -----------------------------------------------------------------------------
L17_ZIP="${REPO_ROOT}/${EG_DATA_DIR}/Egaroucid_Train_Data.zip"
L11_ZIP="${REPO_ROOT}/${EG_DATA_DIR}/Egaroucid_Train_Data_v0002_0.zip"
L17_URL="https://github.com/Nyanyan/Egaroucid/releases/download/training_data/Egaroucid_Train_Data.zip"
L11_URL="https://github.com/Nyanyan/Egaroucid/releases/download/training_data_v0002/Egaroucid_Train_Data_v0002_0.zip"

mkdir -p "${REPO_ROOT}/${EG_DATA_DIR}" "${REPO_ROOT}/${MMAP_DIR}" "${REPO_ROOT}/${OUT_DIR}"

if [[ "${SKIP_DOWNLOADS}" -eq 0 && "${DRY_RUN}" -eq 0 ]]; then
    log "5/6 Fetching official Egaroucid L17 (401 MB) & L11 v0002_0 (1.3 GB) archives..."
    if [[ ! -f "${L17_ZIP}" || "$(stat -c%s "${L17_ZIP}" 2>/dev/null || echo 0)" -lt 100000000 ]]; then
        curl -fSL --retry 3 --retry-delay 2 -C - -o "${L17_ZIP}.part" "${L17_URL}"
        mv -f "${L17_ZIP}.part" "${L17_ZIP}"
        ok "Downloaded ${L17_ZIP}."
    else
        ok "Reusing cached ${L17_ZIP}."
    fi

    if [[ ! -f "${L11_ZIP}" || "$(stat -c%s "${L11_ZIP}" 2>/dev/null || echo 0)" -lt 500000000 ]]; then
        curl -fSL --retry 3 --retry-delay 2 -C - -o "${L11_ZIP}.part" "${L11_URL}"
        mv -f "${L11_ZIP}.part" "${L11_ZIP}"
        ok "Downloaded ${L11_ZIP}."
    else
        ok "Reusing cached ${L11_ZIP}."
    fi
else
    log "5/6 Skipping archive downloads (--skip-downloads or --dry-run)."
fi

# -----------------------------------------------------------------------------
# 6. Launch 5-Phase 6-Hour 4x H100 Tier-3 Orchestrator
# -----------------------------------------------------------------------------
log "6/6 Launching Tier-3 6-hour SOTA pipeline (NUM_GPUS=${NUM_GPUS}, TIER=${TIER}, TOTAL_HOURS=${TOTAL_HOURS})..."

ORCH_ARGS=(
    --total-hours "${TOTAL_HOURS}"
    --num-gpus "${NUM_GPUS}"
    --tier "${TIER}"
    --out-dir "${REPO_ROOT}/${OUT_DIR}"
    --mmap-dir "${REPO_ROOT}/${MMAP_DIR}"
    --l17-zip "${L17_ZIP}"
    --l11-zip "${L11_ZIP}"
)

if [[ "${DRY_RUN}" -eq 1 ]]; then
    ORCH_ARGS+=(--dry-run)
fi
if [[ "${RESUME}" -eq 1 ]]; then
    ORCH_ARGS+=(--resume)
fi

exec "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_tier3_4xh100_6hr.py" "${ORCH_ARGS[@]}"
