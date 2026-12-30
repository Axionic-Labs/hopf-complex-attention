#!/usr/bin/env bash
# =============================================================================
# Track-2 World-#1 Othello Turnkey Cloud Launcher (4x / 8x NVIDIA H100)
# 100% Clean-Room Original Engineering
# =============================================================================
# One-command Ubuntu/Linux H100 bootstrapper & launcher:
#   1. Auto-detects GPU topology (4x or 8x H100) & tunes Hopper NCCL/OMP env
#   2. Provisions missing system build tools & installs `othello-hopf` editable
#   3. Compiles native C++20 `libothello_core.so` & `libothello_tree.so` (-O3 -march=native)
#   4. Compiles Edax 4.7 & Egaroucid 7.x Console for official gauntlets
#   5. Downloads official Egaroucid L17 (401 MB) + L11 v0002_0 (1.3 GB) archives
#   6. Launches 5-phase `scripts/run_track2_othello_world1.py` (`HopfV6-Othello-Champ`)
#
# Usage:
#   bash scripts/launch_track2_othello.sh
#   bash scripts/launch_track2_othello.sh --num-gpus 8 --total-hours 12.0 --resume
#   bash scripts/launch_track2_othello.sh --dry-run
# =============================================================================

set -euo pipefail

NUM_GPUS=""
TOTAL_HOURS="24.0"
TIER="champ"
OUT_DIR="runs/track2_othello_world1"
MMAP_DIR="data/tier3_mmap"
EG_DATA_DIR="data/egaroucid"
GAUNTLET_GAMES="200"
DRY_RUN=0
RESUME=0
SKIP_DOWNLOADS=0
SKIP_BUILD=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --num-gpus) NUM_GPUS="$2"; shift 2 ;;
        --total-hours) TOTAL_HOURS="$2"; shift 2 ;;
        --tier) TIER="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --mmap-dir) MMAP_DIR="$2"; shift 2 ;;
        --gauntlet-games) GAUNTLET_GAMES="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --resume) RESUME=1; shift ;;
        --skip-downloads) SKIP_DOWNLOADS=1; shift ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        -h|--help)
            echo "Usage: bash scripts/launch_track2_othello.sh [--num-gpus 4|8] [--total-hours 24.0] [--tier champ] [--gauntlet-games 200|1000] [--out-dir DIR] [--resume] [--dry-run] [--skip-downloads] [--skip-build]"
            exit 0
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

log()  { printf "\n\033[1;34m[track2-othello]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[warn          ]\033[0m %s\n" "$*" >&2; }
ok()   { printf "\033[1;32m[ok            ]\033[0m %s\n" "$*"; }

# -----------------------------------------------------------------------------
# 1. Hardware Detection & Hopper NCCL/OMP Environment
# -----------------------------------------------------------------------------
log "1/6 Inspecting NVIDIA GPU topology and system toolchain..."

MISSING_PKGS=()
command -v g++   >/dev/null 2>&1 || MISSING_PKGS+=(build-essential)
command -v make  >/dev/null 2>&1 || MISSING_PKGS+=(build-essential)
command -v cmake >/dev/null 2>&1 || MISSING_PKGS+=(cmake)
command -v 7z    >/dev/null 2>&1 || MISSING_PKGS+=(p7zip-full)
command -v curl  >/dev/null 2>&1 || MISSING_PKGS+=(curl)
command -v git   >/dev/null 2>&1 || MISSING_PKGS+=(git)
if [[ "${#MISSING_PKGS[@]}" -gt 0 ]]; then
    UNIQUE_PKGS=()
    for pkg in "${MISSING_PKGS[@]}"; do
        skip=0
        for u in "${UNIQUE_PKGS[@]}"; do
            if [[ "${u}" == "${pkg}" ]]; then skip=1; break; fi
        done
        if [[ "${skip}" -eq 0 ]]; then UNIQUE_PKGS+=("${pkg}"); fi
    done
    if [[ "$(id -u)" -eq 0 ]] && command -v apt-get >/dev/null 2>&1; then
        DEBIAN_FRONTEND=noninteractive apt-get update -qq
        DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${UNIQUE_PKGS[@]}"
        ok "Installed system packages: ${UNIQUE_PKGS[*]}"
    else
        warn "Missing packages (${UNIQUE_PKGS[*]}) and non-root/no apt-get."
    fi
fi

DETECTED_GPUS=0
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv
    DETECTED_GPUS="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d '[:space:]')"
else
    warn "nvidia-smi unavailable; assuming CPU/dry-run host."
fi

if [[ -z "${NUM_GPUS}" ]]; then
    if [[ "${DETECTED_GPUS}" -ge 1 ]]; then
        NUM_GPUS="${DETECTED_GPUS}"
    else
        NUM_GPUS="4"
    fi
fi

CPU_CORES="$(nproc 2>/dev/null || echo 32)"
OMP_THREADS="$(( CPU_CORES / (NUM_GPUS > 0 ? NUM_GPUS : 1) ))"
if [[ "${OMP_THREADS}" -lt 2 ]]; then OMP_THREADS=2; fi
if [[ "${OMP_THREADS}" -gt 16 ]]; then OMP_THREADS=16; fi

export OMP_NUM_THREADS="${OMP_THREADS}"
export MKL_NUM_THREADS="${OMP_THREADS}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export CUDA_DEVICE_MAX_CONNECTIONS=1

# -----------------------------------------------------------------------------
# 2. Editable Package Install & PyTorch/Triton Runtime Check
# -----------------------------------------------------------------------------
log "2/6 Installing othello-hopf package and checking PyTorch/Triton..."

if ! "${PYTHON_BIN}" -m pip install --no-deps --no-build-isolation -e . 2>/dev/null; then
    "${PYTHON_BIN}" -m pip install --no-deps --no-build-isolation --break-system-packages -e . 2>/dev/null || \
        warn "pip editable install skipped; using PYTHONPATH=${PYTHONPATH}"
fi

"${PYTHON_BIN}" - <<'PYEOF'
import torch
print(f"PyTorch {torch.__version__} | CUDA={torch.cuda.is_available()} | GPUs={torch.cuda.device_count()}")
try:
    import triton
    print(f"Triton  {triton.__version__} ready")
except Exception:
    print("Triton  not installed (BF16 + torch.compile fallback)")
PYEOF
ok "Runtime verified."

# -----------------------------------------------------------------------------
# 3-4. Compile Native C++20 Core/Tree + Edax 4.7 + Egaroucid 7.x Console
# -----------------------------------------------------------------------------
if [[ "${SKIP_BUILD}" -eq 0 && "${DRY_RUN}" -eq 0 ]]; then
    log "3-4/6 Building native C++20 (-O3 -march=native), Edax 4.7, and Egaroucid 7.x..."
    export CFLAGS="-O3 -march=native ${CFLAGS:-}"
    export CXXFLAGS="-O3 -march=native ${CXXFLAGS:-}"
    bash scripts/colab_setup_edax.sh --with-egaroucid --skip-pytest
    ok "Native C++20 libraries and opponent engines built."
else
    log "3-4/6 Skipping native builds (--skip-build or --dry-run)."
fi

# -----------------------------------------------------------------------------
# 5. Download Official Egaroucid L17 & L11 v0002_0 Training Archives
# -----------------------------------------------------------------------------
L17_ZIP="${REPO_ROOT}/${EG_DATA_DIR}/Egaroucid_Train_Data.zip"
L11_ZIP="${REPO_ROOT}/${EG_DATA_DIR}/Egaroucid_Train_Data_v0002_0.zip"
L17_URL="https://github.com/Nyanyan/Egaroucid/releases/download/training_data/Egaroucid_Train_Data.zip"
L11_URL="https://github.com/Nyanyan/Egaroucid/releases/download/training_data_v0002/Egaroucid_Train_Data_v0002_0.zip"

mkdir -p "${REPO_ROOT}/${EG_DATA_DIR}" "${REPO_ROOT}/${MMAP_DIR}" "${REPO_ROOT}/${OUT_DIR}"

if [[ "${SKIP_DOWNLOADS}" -eq 0 && "${DRY_RUN}" -eq 0 ]]; then
    log "5/6 Fetching official Egaroucid L17 (401 MB) and L11 v0002_0 (1.3 GB)..."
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
# 6. Launch 5-Phase World-#1 Othello Orchestrator
# -----------------------------------------------------------------------------
log "6/6 Launching Track-2 World-#1 Othello campaign (GPUs=${NUM_GPUS}, TIER=${TIER}, HOURS=${TOTAL_HOURS})..."

CMD=(
    "${PYTHON_BIN}" -u scripts/run_track2_othello_world1.py
    --num-gpus "${NUM_GPUS}"
    --total-hours "${TOTAL_HOURS}"
    --tier "${TIER}"
    --out-dir "${OUT_DIR}"
    --mmap-dir "${MMAP_DIR}"
    --l17-zip "${L17_ZIP}"
    --l11-zip "${L11_ZIP}"
    --gauntlet-games "${GAUNTLET_GAMES}"
)
if [[ "${DRY_RUN}" -eq 1 ]]; then
    CMD+=(--dry-run)
fi
if [[ "${RESUME}" -eq 1 ]]; then
    CMD+=(--resume)
fi
if [[ "${#EXTRA_ARGS[@]}" -gt 0 ]]; then
    CMD+=("${EXTRA_ARGS[@]}")
fi

printf "[cmd] %s\n" "${CMD[*]}"
"${CMD[@]}"
ok "Track-2 World-#1 Othello launch finished cleanly."
