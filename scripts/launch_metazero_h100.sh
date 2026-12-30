#!/usr/bin/env bash
# =============================================================================
# Unified World-#1 MetaZero-F_BV Turnkey Cloud Launcher (4x / 8x NVIDIA H100)
# 100% Clean-Room Original Engineering
# =============================================================================
# One-command Ubuntu/Linux H100 bootstrapper & launcher:
#   1. Auto-detects 4x / 8x H100 topology, tunes Hopper NCCL/OMP, installs missing
#      apt build tools (build-essential, cmake, p7zip-full, curl, git) if root
#   2. Compiles native C++20 `libothello_core.so`, `libothello_tree.so`, AND
#      `libothello_selfplay_pool.so` (-O3 -march=native) + Edax 4.7 + Egaroucid 7.x
#   3. Downloads official Egaroucid L17 (401 MB) + L11 v0002_0 (1.3 GB) archives
#      automatically when `--world1-4xh100` (or `--run-pretrain`) is enabled
#   4. Launches unified 5-phase `scripts/run_metazero_othello.py` (10.0h on 4x H100:
#      4-ep WSD pretrain -> anchor-floored 0.35->0.15 MetaZero RL w/ MAE guard &
#      td_blend=0.70 -> Phase 4a ~320K Fast Frontier Distillation -> Phase 4b SPSA+Book ->
#      Phase 5 4-GPU Sharded 120g Gauntlets vs Edax-L21 & Egaroucid L21/1s/5s!)
#
# Usage:
#   bash scripts/launch_metazero_h100.sh --world1-4xh100
#   bash scripts/launch_metazero_h100.sh --world1-4xh100 --total-hours 10.0 --resume
#   bash scripts/launch_metazero_h100.sh --world1-4xh100 --skip-build --skip-downloads
#   bash scripts/launch_metazero_h100.sh --world1-4xh100 --dry-run
#   bash scripts/launch_metazero_h100.sh --overnight --num-gpus 4
# =============================================================================

set -euo pipefail

WORLD1_20H=0
WORLD1_4XH100=0
OVERNIGHT=0
MODE=""
NUM_GPUS=""
TOTAL_HOURS=""
TIER="champ"
OUT_DIR=""
MMAP_DIR="data/tier3_mmap"
EG_DATA_DIR="data/egaroucid"
INIT_CKPT=""
ANCHOR_DATA=""
DRY_RUN=0
RESUME=0
SKIP_BUILD=0
SKIP_DOWNLOADS=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --world1-20h-4xh100)
            WORLD1_20H=1
            MODE="escape"
            OUT_DIR="${OUT_DIR:-runs/metazero_world1_20h_4xh100}"
            shift
            ;;
        --world1-4xh100|--world1-10h-4xh100)
            WORLD1_4XH100=1
            MODE="escape"
            OUT_DIR="${OUT_DIR:-runs/metazero_world1_10h_4xh100}"
            shift
            ;;
        --overnight)
            OVERNIGHT=1
            MODE="escape"
            OUT_DIR="${OUT_DIR:-runs/metazero_fbv_overnight}"
            shift
            ;;
        --mode) MODE="$2"; shift 2 ;;
        --num-gpus) NUM_GPUS="$2"; shift 2 ;;
        --total-hours) TOTAL_HOURS="$2"; shift 2 ;;
        --tier) TIER="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --mmap-dir) MMAP_DIR="$2"; shift 2 ;;
        --init-ckpt) INIT_CKPT="$2"; shift 2 ;;
        --anchor-data) ANCHOR_DATA="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --resume) RESUME=1; shift ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --skip-downloads) SKIP_DOWNLOADS=1; shift ;;
        -h|--help)
            echo "Usage: bash scripts/launch_metazero_h100.sh [--world1-4xh100 | --overnight] [--num-gpus 1|4|8] [--total-hours H] [--out-dir DIR] [--resume] [--dry-run] [--skip-build] [--skip-downloads]"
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

log()  { printf "\n\033[1;34m[metazero-h100]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[warn         ]\033[0m %s\n" "$*" >&2; }
ok()   { printf "\033[1;32m[ok           ]\033[0m %s\n" "$*"; }

# -----------------------------------------------------------------------------
# 1. System Provisioning, GPU Topology & Hopper NCCL/OMP Environment
# -----------------------------------------------------------------------------
log "1/6 Inspecting NVIDIA GPU topology and system toolchain..."

if [[ "${DRY_RUN}" -eq 0 ]]; then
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
fi

DETECTED_GPUS=0
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv
    DETECTED_GPUS="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d '[:space:]')"
else
    warn "nvidia-smi unavailable; assuming CPU/dry-run host."
fi

if [[ -z "${NUM_GPUS}" ]]; then
    if [[ "${DETECTED_GPUS}" -ge 8 ]]; then
        NUM_GPUS="8"
    elif [[ "${DETECTED_GPUS}" -ge 4 ]]; then
        NUM_GPUS="4"
    else
        NUM_GPUS="1"
    fi
fi

if [[ -z "${OUT_DIR}" ]]; then
    OUT_DIR="runs/metazero_world1_${NUM_GPUS}xh100"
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
log "2/6 Installing othello-hopf editable package and checking PyTorch/Triton..."

if ! "${PYTHON_BIN}" -m pip install --no-deps --no-build-isolation -e . 2>/dev/null; then
    "${PYTHON_BIN}" -m pip install --no-deps --no-build-isolation --break-system-packages -e . 2>/dev/null || \
        warn "pip editable install skipped; using PYTHONPATH=${PYTHONPATH}"
fi

"${PYTHON_BIN}" - <<'PYEOF'
import torch
print(f"PyTorch {torch.__version__} | CUDA={torch.cuda.is_available()} | GPUs={torch.cuda.device_count()}")
try:
    import triton
    print(f"Triton  {triton.__version__} ready (Flash-CTC enabled)")
except Exception:
    print("Triton  not installed (BF16 + torch.compile fallback)")
PYEOF
ok "Runtime verified."

# -----------------------------------------------------------------------------
# 3. Compile Native C++20 Core, MC-DAG Tree, Self-Play Pool, Edax & Egaroucid
# -----------------------------------------------------------------------------
if [[ "${SKIP_BUILD}" -eq 0 && "${DRY_RUN}" -eq 0 ]]; then
    log "3/6 Building C++20 libothello_core.so + libothello_tree.so + Edax 4.7 + Egaroucid 7.x..."
    export CFLAGS="-O3 -march=native ${CFLAGS:-}"
    export CXXFLAGS="-O3 -march=native ${CXXFLAGS:-}"
    bash scripts/colab_setup_edax.sh --with-egaroucid --skip-pytest

    log "Compiling C++20 lockstep libothello_selfplay_pool.so (-O3 -march=native -pthread)..."
    g++ -O3 -std=c++20 -march=native -shared -fPIC -pthread \
        "${REPO_ROOT}/cpp/othello_selfplay_pool.cpp" \
        -o "${REPO_ROOT}/src/othello_hopf/rl/libothello_selfplay_pool.so"
    cp -f "${REPO_ROOT}/src/othello_hopf/rl/libothello_selfplay_pool.so" \
          "${REPO_ROOT}/cpp/libothello_selfplay_pool.so"
    ok "Built libothello_selfplay_pool.so."
else
    log "3/6 Skipping native C++ & opponent builds (--skip-build or --dry-run)."
fi

# -----------------------------------------------------------------------------
# 4. Download Official Egaroucid L17 (401 MB) & L11 v0002_0 (1.3 GB) Archives
# -----------------------------------------------------------------------------
L17_ZIP="${REPO_ROOT}/${EG_DATA_DIR}/Egaroucid_Train_Data.zip"
L11_ZIP="${REPO_ROOT}/${EG_DATA_DIR}/Egaroucid_Train_Data_v0002_0.zip"
L17_URL="https://github.com/Nyanyan/Egaroucid/releases/download/training_data/Egaroucid_Train_Data.zip"
L11_URL="https://github.com/Nyanyan/Egaroucid/releases/download/training_data_v0002/Egaroucid_Train_Data_v0002_0.zip"

mkdir -p "${REPO_ROOT}/${EG_DATA_DIR}" "${REPO_ROOT}/${MMAP_DIR}" "${REPO_ROOT}/${OUT_DIR}"

if [[ ( "${WORLD1_20H}" -eq 1 || "${WORLD1_4XH100}" -eq 1 ) && "${SKIP_DOWNLOADS}" -eq 0 && "${DRY_RUN}" -eq 0 ]]; then
    log "4/6 Fetching official Egaroucid L17 (401 MB) and L11 v0002_0 (1.3 GB) in parallel..."
    PIDS=()
    if [[ ! -f "${L17_ZIP}" || "$(stat -c%s "${L17_ZIP}" 2>/dev/null || echo 0)" -lt 100000000 ]]; then
        (curl -fSL --retry 3 --retry-delay 2 -C - -o "${L17_ZIP}.part" "${L17_URL}" && mv -f "${L17_ZIP}.part" "${L17_ZIP}") &
        PIDS+=($!)
    else
        ok "Reusing cached ${L17_ZIP}."
    fi
    if [[ ! -f "${L11_ZIP}" || "$(stat -c%s "${L11_ZIP}" 2>/dev/null || echo 0)" -lt 500000000 ]]; then
        (curl -fSL --retry 3 --retry-delay 2 -C - -o "${L11_ZIP}.part" "${L11_URL}" && mv -f "${L11_ZIP}.part" "${L11_ZIP}") &
        PIDS+=($!)
    else
        ok "Reusing cached ${L11_ZIP}."
    fi
    for pid in "${PIDS[@]}"; do
        wait "${pid}"
    done
    ok "Egaroucid training archives ready."
else
    log "4/6 Skipping archive downloads (not needed or --skip-downloads/--dry-run)."
fi

# -----------------------------------------------------------------------------
# 5-6. Launch Unified 5-Phase World-#1 Orchestrator
# -----------------------------------------------------------------------------
log "5-6/6 Launching scripts/run_metazero_othello.py (GPUs=${NUM_GPUS}, world1=${WORLD1_4XH100}, overnight=${OVERNIGHT})..."

CMD=(
    "${PYTHON_BIN}" -u scripts/run_metazero_othello.py
    --num-gpus "${NUM_GPUS}"
    --tier "${TIER}"
    --mmap-dir "${MMAP_DIR}"
    --l17-zip "${L17_ZIP}"
    --l11-zip "${L11_ZIP}"
    --out-dir "${OUT_DIR}"
)
if [[ "${WORLD1_20H}" -eq 1 ]]; then
    CMD+=(--world1-20h-4xh100)
elif [[ "${WORLD1_4XH100}" -eq 1 ]]; then
    CMD+=(--world1-4xh100)
elif [[ "${OVERNIGHT}" -eq 1 ]]; then
    CMD+=(--overnight)
fi
if [[ -n "${MODE}" ]]; then
    CMD+=(--mode "${MODE}")
fi
if [[ -n "${TOTAL_HOURS}" ]]; then
    CMD+=(--total-hours "${TOTAL_HOURS}")
fi
if [[ -n "${INIT_CKPT}" ]]; then
    CMD+=(--init-ckpt "${INIT_CKPT}")
fi
if [[ -n "${ANCHOR_DATA}" ]]; then
    CMD+=(--anchor-data "${ANCHOR_DATA}")
fi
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
ok "Unified MetaZero-F_BV World-#1 H100 campaign finished cleanly."
