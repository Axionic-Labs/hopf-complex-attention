#!/usr/bin/env bash
# =============================================================================
# Google Colab (L4 / A100 / H100) & Linux Setup Script for Othello-Hopf + Edax 4.6
# =============================================================================
# Tasks performed:
#   1. Verify GPU / CUDA driver (nvidia-smi) & C++20/CUDA toolchain
#   2. Install othello-hopf in editable mode (`pip install -e .[dev]`)
#   3. Build `src/othello_hopf/game/libothello_core.so` via `scripts/build_cpp.py`
#   4. Clone & compile Edax 4.6 (`abulmo/edax-reversi`) into `third_party/edax`
#      with safe x86_64 AVX2/BMI2/POPCNT detection + automatic ISA fallback,
#      plus download `data/eval.dat` if absent
#   5. Run `pytest -v` smoke check
#   6. Print ready-to-run Phase-1 Colab training, Edax L1/L3/L5 XOT match, and
#      Phase-3 CUDA 64-thread kernel benchmark commands
#
# Usage:
#   bash scripts/colab_setup_edax.sh
#   bash scripts/colab_setup_edax.sh --build-cuda   # also compiles CUDA ref kernel
# =============================================================================

set -euo pipefail

BUILD_CUDA=0
SKIP_PYTEST=0
WITH_EGAROUCID=0
for arg in "$@"; do
    case "${arg}" in
        --build-cuda) BUILD_CUDA=1 ;;
        --skip-pytest) SKIP_PYTEST=1 ;;
        --with-egaroucid) WITH_EGAROUCID=1 ;;
        -h|--help)
            echo "Usage: bash scripts/colab_setup_edax.sh [--build-cuda] [--skip-pytest] [--with-egaroucid]"
            exit 0
            ;;
        *)
            echo "[WARN] Ignoring unrecognized argument: ${arg}"
            ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

log()  { printf "\n\033[1;34m[setup]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[warn ]\033[0m %s\n" "$*" >&2; }
ok()   { printf "\033[1;32m[ ok  ]\033[0m %s\n" "$*"; }

# -----------------------------------------------------------------------------
# 1. Verify GPU & System Toolchain
# -----------------------------------------------------------------------------
log "1/5 Checking GPU and system toolchain..."

SM_ARCH="89"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
    RAW_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '[:space:].')"
    if [[ -n "${RAW_CC}" && "${RAW_CC}" =~ ^[0-9]+$ ]]; then
        SM_ARCH="${RAW_CC}"
    fi
    ok "Detected NVIDIA GPU (compute capability sm_${SM_ARCH})."
else
    warn "nvidia-smi not found. Continuing on CPU-only Linux host."
fi

for tool in "${PYTHON_BIN}" git g++ make; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "[ERROR] Required tool '${tool}' not found on PATH." >&2
        exit 1
    fi
done
echo "Python: $("${PYTHON_BIN}" --version) (${PYTHON_BIN}) | GCC: $(g++ --version | head -n 1)"
if command -v nvcc >/dev/null 2>&1; then
    echo "NVCC  : $(nvcc --version | tail -n 1)"
fi

# -----------------------------------------------------------------------------
# 2. Install othello-hopf Package (Editable, Preserving Colab CUDA PyTorch)
# -----------------------------------------------------------------------------
log "2/5 Installing othello-hopf Python package (preserving pre-installed CUDA PyTorch)..."

if ! "${PYTHON_BIN}" -m pip install --no-deps --no-build-isolation -e . 2>/dev/null; then
    if ! "${PYTHON_BIN}" -m pip install --no-deps --no-build-isolation --break-system-packages -e . 2>/dev/null; then
        warn "pip editable install unavailable on this Python; registering src/ via site-packages .pth file."
        "${PYTHON_BIN}" - <<PYEOF
import site
from pathlib import Path
sp = Path(site.getsitepackages()[0])
(sp / "othello_hopf.pth").write_text("${REPO_ROOT}/src\n", encoding="utf-8")
print("Wrote", sp / "othello_hopf.pth")
PYEOF
    fi
fi
"${PYTHON_BIN}" -c "import pytest" >/dev/null 2>&1 || \
    "${PYTHON_BIN}" -m pip install -q pytest || \
    "${PYTHON_BIN}" -m pip install -q --break-system-packages pytest || true

"${PYTHON_BIN}" - <<'PYEOF'
import torch
print(f"PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"Active GPU: {props.name} (SM {props.major}.{props.minor}, {props.total_memory / 1e9:.1f} GB)")
PYEOF
ok "Python environment verified."

# -----------------------------------------------------------------------------
# 3. Compile C++20 Bitboard Core + Standalone C++20 Arena PUCT-MCTS Library
# -----------------------------------------------------------------------------
log "3/5 Building libothello_core.so and libothello_tree.so..."

"${PYTHON_BIN}" scripts/build_cpp.py
if [[ -f "${REPO_ROOT}/scripts/build_tree.py" ]]; then
    "${PYTHON_BIN}" scripts/build_tree.py
fi

SO_PATH="${REPO_ROOT}/src/othello_hopf/game/libothello_core.so"
TREE_SO_PATH="${REPO_ROOT}/src/othello_hopf/game/libothello_tree.so"
if [[ ! -f "${SO_PATH}" ]]; then
    echo "[ERROR] Expected shared library not found: ${SO_PATH}" >&2
    exit 1
fi

"${PYTHON_BIN}" - <<'PYEOF'
from othello_hopf.game.bitboard import has_cpp_core, INITIAL_P, INITIAL_O, legal_moves
from othello_hopf.search.fast_hybrid_search import has_cpp_tree
assert has_cpp_core(), "libothello_core.so failed to load via ctypes!"
assert has_cpp_tree(), "libothello_tree.so failed to load via ctypes!"
assert legal_moves(INITIAL_P, INITIAL_O).bit_count() == 4
print("C++20 core + standalone C++20 tree DLL loaded cleanly via ctypes (initial mobility = 4).")
PYEOF
ok "Built and loaded ${SO_PATH} and ${TREE_SO_PATH}."

# -----------------------------------------------------------------------------
# 4. Clone & Compile Edax 4.6 (third_party/edax) + Eval Weights
# -----------------------------------------------------------------------------
log "4/5 Setting up Edax 4.6 in third_party/edax..."

EDAX_DIR="${REPO_ROOT}/third_party/edax"
mkdir -p "${REPO_ROOT}/third_party"

if [[ ! -d "${EDAX_DIR}/.git" ]]; then
    git clone --depth 1 https://github.com/abulmo/edax-reversi.git "${EDAX_DIR}"
else
    echo "Existing Edax repository found at ${EDAX_DIR}; reusing."
fi

mkdir -p "${EDAX_DIR}/bin" "${EDAX_DIR}/data"

# Detect safe x86_64 ISA feature tiers for Edax 4.6 Makefile (with automatic fallback)
HOST_ARCH="$(uname -m)"
CPU_FLAGS=""
if [[ -r /proc/cpuinfo ]]; then
    CPU_FLAGS="$(grep -m 1 -E '^(flags|Features)' /proc/cpuinfo || true)"
fi

ARCH_CANDIDATES=()
if [[ "${HOST_ARCH}" == "x86_64" ]]; then
    if [[ "${CPU_FLAGS}" == *"avx2"* && "${CPU_FLAGS}" == *"bmi2"* && "${CPU_FLAGS}" == *"popcnt"* ]]; then
        ARCH_CANDIDATES=("x86-64-v3" "x64-modern" "x86-64-v2" "x86-64" "x64")
    elif [[ "${CPU_FLAGS}" == *"sse4_2"* && "${CPU_FLAGS}" == *"popcnt"* ]]; then
        ARCH_CANDIDATES=("x86-64-v2" "x64-modern" "x86-64" "x64")
    else
        ARCH_CANDIDATES=("x86-64" "x64")
    fi
elif [[ "${HOST_ARCH}" == "aarch64" || "${HOST_ARCH}" == "arm64" ]]; then
    ARCH_CANDIDATES=("arm64" "aarch64" "native")
else
    ARCH_CANDIDATES=("native" "x86-64")
fi

EDAX_BUILT_ARCH=""
EDAX_BIN=""
EVAL_DAT="${EDAX_DIR}/data/eval.dat"
if [[ -d "${EDAX_DIR}/src" ]]; then
    pushd "${EDAX_DIR}/src" >/dev/null
    for cand in "${ARCH_CANDIDATES[@]}"; do
        echo "Attempting Edax build: make build ARCH=${cand} COMP=gcc CC=gcc OS=linux ..."
        make clean >/dev/null 2>&1 || true
        if make build ARCH="${cand}" COMP=gcc CC=gcc OS=linux; then
            EDAX_BUILT_ARCH="${cand}"
            break
        fi
        warn "Edax gcc build target ARCH=${cand} failed; trying next fallback..."
    done
    # Newer Edax 4.6 targets default to clang on Linux; auto-install clang on root Colab VM if gcc loop failed
    if [[ -z "${EDAX_BUILT_ARCH}" ]]; then
        if ! command -v clang >/dev/null 2>&1 && [[ "$(id -u)" -eq 0 ]] && command -v apt-get >/dev/null 2>&1; then
            echo "Installing clang for Edax 4.6 Makefile..."
            apt-get update -qq && apt-get install -y -qq clang >/dev/null || true
        fi
        if command -v clang >/dev/null 2>&1; then
            for cand in "${ARCH_CANDIDATES[@]}"; do
                echo "Attempting Edax build: make build ARCH=${cand} COMP=clang OS=linux ..."
                make clean >/dev/null 2>&1 || true
                if make build ARCH="${cand}" COMP=clang OS=linux; then
                    EDAX_BUILT_ARCH="${cand}-clang"
                    break
                fi
            done
        fi
    fi
    popd >/dev/null
fi

if [[ -z "${EDAX_BUILT_ARCH}" ]]; then
    warn "Failed to compile Edax 4.6 across ARCH targets (${ARCH_CANDIDATES[*]}); continuing without Edax (C++20 PVS fallback active)."
else
    # Locate produced binary (`lEdax*` in third_party/edax/bin) and symlink to canonical path
    EDAX_RAW_BIN="$(find "${EDAX_DIR}/bin" -maxdepth 1 -type f -name 'lEdax*' ! -name '*.o' | head -n 1 || true)"
    if [[ -z "${EDAX_RAW_BIN}" ]]; then
        EDAX_RAW_BIN="$(find "${EDAX_DIR}/bin" -maxdepth 1 -type f -executable | head -n 1 || true)"
    fi
    if [[ -n "${EDAX_RAW_BIN}" ]]; then
        chmod +x "${EDAX_RAW_BIN}"
        ln -sf "$(basename "${EDAX_RAW_BIN}")" "${EDAX_DIR}/bin/edax"
        EDAX_BIN="${EDAX_DIR}/bin/edax"
        ok "Compiled Edax 4.6 (ARCH=${EDAX_BUILT_ARCH}) -> ${EDAX_BIN} ($(basename "${EDAX_RAW_BIN}"))."
    else
        warn "Edax build succeeded (ARCH=${EDAX_BUILT_ARCH}) but no binary found in ${EDAX_DIR}/bin"
    fi
fi

# Download Edax standard evaluation weights (`data/eval.dat`) if not already present
if [[ -n "${EDAX_BIN}" && ! -f "${EVAL_DAT}" ]]; then
    echo "Downloading Edax evaluation weights (eval.dat)..."
    if ! command -v 7z >/dev/null 2>&1; then
        if [[ "$(id -u)" -eq 0 ]] && command -v apt-get >/dev/null 2>&1; then
            apt-get update -qq && apt-get install -y -qq p7zip-full >/dev/null || true
        fi
    fi

    EVAL_ARCHIVE="${EDAX_DIR}/data/eval.7z"
    EVAL_URL="https://github.com/abulmo/edax-reversi/releases/download/v4.4/eval.7z"
    if command -v 7z >/dev/null 2>&1; then
        if curl -fsSL "${EVAL_URL}" -o "${EVAL_ARCHIVE}"; then
            7z x -y -o"${EDAX_DIR}/data" "${EVAL_ARCHIVE}" >/dev/null
            rm -f "${EVAL_ARCHIVE}"
            # Handle archives that unpack into a nested data/ directory
            if [[ ! -f "${EVAL_DAT}" && -f "${EDAX_DIR}/data/data/eval.dat" ]]; then
                mv "${EDAX_DIR}/data/data/eval.dat" "${EVAL_DAT}"
                rmdir "${EDAX_DIR}/data/data" 2>/dev/null || true
            fi
            if [[ -f "${EVAL_DAT}" ]]; then
                ok "Installed Edax weights at ${EVAL_DAT} ($(du -h "${EVAL_DAT}" | cut -f1))."
            else
                warn "eval.7z extracted but eval.dat not found at ${EVAL_DAT}."
            fi
        else
            warn "Could not download ${EVAL_URL}; place eval.dat manually at ${EVAL_DAT}."
        fi
    else
        warn "7z not installed (install p7zip-full) — download eval.7z manually into ${EDAX_DIR}/data/eval.dat."
    fi
elif [[ -f "${EVAL_DAT}" ]]; then
    ok "Edax evaluation weights already present at ${EVAL_DAT}."
fi

# Quick Edax version smoke check
if [[ -n "${EDAX_BIN}" ]]; then
    (cd "${EDAX_DIR}" && "${EDAX_BIN}" -version 2>&1 | head -n 3 || true)
fi

# Optional: compile Egaroucid 7.x/8.x Console (Tier-3 SOTA Benchmark Opponent)
if [[ "${WITH_EGAROUCID}" -eq 1 ]]; then
    log "Setting up Egaroucid Console in third_party/egaroucid..."
    EG_DIR="${REPO_ROOT}/third_party/egaroucid"
    if [[ ! -d "${EG_DIR}/.git" ]]; then
        git clone --depth 1 https://github.com/Nyanyan/Egaroucid.git "${EG_DIR}" || warn "Egaroucid clone failed."
    fi
    if [[ -d "${EG_DIR}" ]] && command -v cmake >/dev/null 2>&1; then
        mkdir -p "${EG_DIR}/build" "${EG_DIR}/bin"
        if cmake -S "${EG_DIR}" -B "${EG_DIR}/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_CONSOLE=ON && \
           cmake --build "${EG_DIR}/build" -j"$(nproc 2>/dev/null || echo 4)"; then
            EG_BIN="$(find "${EG_DIR}/build" "${EG_DIR}/bin" -maxdepth 3 -type f -name 'Egaroucid_for_Console*' -executable | head -n 1 || true)"
            if [[ -n "${EG_BIN}" ]]; then
                TARGET_EG_BIN="${EG_DIR}/bin/Egaroucid_for_Console.out"
                # Guard against GNU `cp` same-file exit-1 abort (CMake outputs directly into bin/)
                EG_BIN_REAL="$(realpath "${EG_BIN}" 2>/dev/null || readlink -f "${EG_BIN}" 2>/dev/null || echo "${EG_BIN}")"
                TARGET_EG_REAL="$(realpath -m "${TARGET_EG_BIN}" 2>/dev/null || readlink -f "${TARGET_EG_BIN}" 2>/dev/null || echo "${TARGET_EG_BIN}")"
                if [[ "${EG_BIN_REAL}" != "${TARGET_EG_REAL}" ]]; then
                    cp -f "${EG_BIN}" "${TARGET_EG_BIN}"
                fi
                chmod +x "${TARGET_EG_BIN}"
                ok "Compiled Egaroucid for Console -> ${TARGET_EG_BIN}"

                # Ensure bin/resources/eval.egev2 is present alongside the console binary (> 1 MB)
                EG_RES_DIR="${EG_DIR}/bin/resources"
                EG_EVAL="${EG_RES_DIR}/eval.egev2"
                if [[ ! -f "${EG_EVAL}" ]]; then
                    for cand_res in "${EG_DIR}/resources" "${EG_DIR}/app_resources/engine"; do
                        if [[ -f "${cand_res}/eval.egev2" ]]; then
                            mkdir -p "${EG_RES_DIR}"
                            cp -rn "${cand_res}/." "${EG_RES_DIR}/" 2>/dev/null || cp -f "${cand_res}/eval.egev2" "${EG_EVAL}"
                            break
                        fi
                    done
                fi
                EG_EVAL_SZ="$(stat -c%s "${EG_EVAL}" 2>/dev/null || wc -c < "${EG_EVAL}" 2>/dev/null || echo 0)"
                if [[ -f "${EG_EVAL}" && "${EG_EVAL_SZ}" -gt 1000000 ]]; then
                    ok "Verified Egaroucid evaluation weights: ${EG_EVAL} ($(du -h "${EG_EVAL}" | cut -f1))."
                else
                    warn "Egaroucid eval.egev2 missing or truncated at ${EG_EVAL} (size=${EG_EVAL_SZ} B)."
                fi

                # Quick 1-position console smoke test (catches broken binary / missing eval at Minute 2)
                EG_SMOKE_CMD=("${TARGET_EG_BIN}" -l 1 -t 1 -quiet -nobook)
                if [[ -f "${EG_EVAL}" ]]; then
                    EG_SMOKE_CMD+=(-eval "${EG_EVAL}")
                fi
                EG_INIT_BOARD="---------------------------OX------XO---------------------------"
                if command -v timeout >/dev/null 2>&1; then
                    EG_OUT="$(cd "${EG_DIR}/bin" && printf 'setboard %s X\ngo\nquit\n' "${EG_INIT_BOARD}" | timeout 15 "${EG_SMOKE_CMD[@]}" 2>&1 || true)"
                else
                    EG_OUT="$(cd "${EG_DIR}/bin" && printf 'setboard %s X\ngo\nquit\n' "${EG_INIT_BOARD}" | "${EG_SMOKE_CMD[@]}" 2>&1 || true)"
                fi
                if printf '%s\n' "${EG_OUT}" | grep -Eiq '(^|[[:space:]|>])[a-h][1-8]([[:space:]|]|$)'; then
                    ok "Egaroucid Console 1-position smoke test passed (move=$(printf '%s\n' "${EG_OUT}" | grep -Eio '[a-h][1-8]' | tail -n 1))."
                else
                    warn "Egaroucid Console smoke test did not return a coordinate (output: $(printf '%s' "${EG_OUT}" | tr '\n' ' ' | cut -c1-160))."
                fi
            else
                warn "Egaroucid CMake finished but no Egaroucid_for_Console binary found."
            fi
        else
            warn "Egaroucid CMake console build failed; continuing with Edax 4.7."
        fi
    else
        warn "cmake unavailable or Egaroucid repo missing; skipping Egaroucid console build."
    fi
fi

# Optional: compile Phase-3 CUDA 64-thread reference kernel
if [[ "${BUILD_CUDA}" -eq 1 ]]; then
    if command -v nvcc >/dev/null 2>&1; then
        log "Compiling Phase-3 64-thread CUDA reference kernel (sm_${SM_ARCH})..."
        mkdir -p "${REPO_ROOT}/build"
        nvcc -O3 -std=c++17 --use_fast_math -arch="sm_${SM_ARCH}" \
            "${REPO_ROOT}/cuda/hopf_ray_kernel_design.cu" \
            -o "${REPO_ROOT}/build/hopf_ray_bench"
        ok "Built ${REPO_ROOT}/build/hopf_ray_bench"
        "${REPO_ROOT}/build/hopf_ray_bench"
    else
        warn "--build-cuda requested, but nvcc was not found on PATH."
    fi
fi

# -----------------------------------------------------------------------------
# 5. Run pytest Smoke Check
# -----------------------------------------------------------------------------
if [[ "${SKIP_PYTEST}" -eq 0 ]]; then
    log "5/5 Running pytest -v smoke check..."
    "${PYTHON_BIN}" -m pytest -v
    ok "All smoke tests passed!"
else
    log "5/5 Skipping pytest (--skip-pytest specified)."
fi

# -----------------------------------------------------------------------------
# Print Exact Phase-1 Colab Training, Edax L1/L3/L5 Match & CUDA Bench Commands
# -----------------------------------------------------------------------------
cat <<EOF

================================================================================
Othello-Hopf + Edax 4.6 Setup Complete!
================================================================================
  C++20 Core : ${SO_PATH}
  Edax Binary: ${EDAX_BIN}
  Edax Eval  : ${EVAL_DAT}
  Detected SM: sm_${SM_ARCH}

--- 1. Generate Balanced XOT Midgame Dataset (or import Egaroucid corpus) ---
  python3 scripts/generate_dataset.py \\
      --num-games 2000 --search-depth 6 --endgame-empties 14 \\
      --out data/xot_colab_2k.npz

--- 2. Phase-1 Pareto Training & Operator Ablation Suite ---
  python3 scripts/train_phase1.py \\
      --data data/xot_colab_2k.npz \\
      --epochs 40 --batch-size 256 --amp \\
      --compare-resnet --run-ablation-suite --out-dir runs/phase1_colab

--- 3. Paired XOT Matches vs ResNet & Edax 4.6 (Levels L1 / L3 / L5) ---
  # Head-to-head paired XOT match vs Iso-FLOP ResNet (1-ply & 2-ply Keldysh-MPC):
  python3 scripts/run_xot_match.py \\
      --hopf-ckpt runs/phase1_colab/hopf_best.pt \\
      --resnet-ckpt runs/phase1_colab/resnet_best.pt \\
      --depth 1 --games 100

  # Paired XOT gauntlet against Edax 4.6 Level 1 (fast sanity check):
  python3 scripts/run_xot_match.py \\
      --hopf-ckpt runs/phase1_colab/hopf_best.pt \\
      --edax-bin third_party/edax/bin/edax --edax-level 1 --depth 2 --keldysh-mpc --games 100

  # Paired XOT gauntlet against Edax 4.6 Level 3 (mid-strength gate):
  python3 scripts/run_xot_match.py \\
      --hopf-ckpt runs/phase1_colab/hopf_best.pt \\
      --edax-bin third_party/edax/bin/edax --edax-level 3 --depth 2 --keldysh-mpc --games 100

  # Paired XOT gauntlet against Edax 4.6 Level 5 (Phase-1 stretch benchmark):
  python3 scripts/run_xot_match.py \\
      --hopf-ckpt runs/phase1_colab/hopf_best.pt \\
      --edax-bin third_party/edax/bin/edax --edax-level 5 --depth 2 --keldysh-mpc --games 100

--- 4. Phase-3 64-Thread CUDA RayHolonomy Kernel Compile & Benchmark ---
  mkdir -p build && nvcc -O3 -std=c++20 --use_fast_math -arch=sm_${SM_ARCH} \\
      cuda/hopf_ray_kernel_design.cu -o build/hopf_ray_bench && ./build/hopf_ray_bench
================================================================================
EOF
