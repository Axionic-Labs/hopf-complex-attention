#!/usr/bin/env bash
# =============================================================================
# Rung-4 Undisputed World-#1 Extended-RL, Grandmaster Book & 1,000-Game
# Certification Launcher (4x / 8x NVIDIA H100 — 100% Clean-Room Engineering)
# =============================================================================
# Post-RUN-017 turnkey pipeline supporting any combination of:
#   1. `--extend-rl-hours H` : Resumes `runs/metazero_world1_v2_run017` via
#                              `run_metazero_othello.py --resume` to scale deep
#                              1,024-sim self-play RL to 500K-1M+ games.
#   2. `--build-book`        : Builds deep canonical D4 retrograde XOT opening
#                              book across 4 GPUs (`build_grandmaster_xot_book.py`).
#   3. `--certify`           : Runs official 4-GPU sharded 1,000-game paired XOT
#                              World-#1 Certification Gauntlet vs Edax-L21 &
#                              Egaroucid L21 / 1s / 5s / 15s with full JSONL
#                              transcript archival & pentanomial SPRT/bootstrap!
#
# Usage:
#   bash scripts/launch_rung4_world1_cert.sh --certify
#   bash scripts/launch_rung4_world1_cert.sh --extend-rl-hours 24.0 --build-book --certify
#   bash scripts/launch_rung4_world1_cert.sh --build-book --certify --exact-endgame 24 --wdl-endgame 30
#   bash scripts/launch_rung4_world1_cert.sh --extend-rl-hours 20.0 --build-book --certify --dry-run
# =============================================================================

set -euo pipefail

RUN_DIR="runs/metazero_world1_v2_run017"
NUM_GPUS=""
EXTEND_RL_HOURS=""
EXTEND_MAX_GENS="64"
DO_BUILD_BOOK=0
DO_CERTIFY=0
DRY_RUN=0

CHAMP_CKPT=""
FAST_CKPT=""
SPSA_FILE=""
BOOK_OUT=""
CERT_OUT_DIR=""
CERT_GAMES="1000"
OPPONENTS="edax:21,egaroucid:21,egaroucid:1s,egaroucid:5s,egaroucid:15s"
EXACT_ENDGAME="20"
WDL_ENDGAME="28"
EVAL_SIMS="4096"
BOOK_OPENINGS="500"
BOOK_EXPAND_PLIES="8"
EXTRA_CERT_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-dir)          RUN_DIR="$2"; shift 2 ;;
        --num-gpus)         NUM_GPUS="$2"; shift 2 ;;
        --extend-rl-hours)  EXTEND_RL_HOURS="$2"; shift 2 ;;
        --extend-max-gens)  EXTEND_MAX_GENS="$2"; shift 2 ;;
        --build-book)       DO_BUILD_BOOK=1; shift ;;
        --certify)          DO_CERTIFY=1; shift ;;
        --all)              DO_BUILD_BOOK=1; DO_CERTIFY=1; shift ;;
        --ckpt)             CHAMP_CKPT="$2"; shift 2 ;;
        --fast-ckpt)        FAST_CKPT="$2"; shift 2 ;;
        --spsa-file)        SPSA_FILE="$2"; shift 2 ;;
        --book-out)         BOOK_OUT="$2"; shift 2 ;;
        --book-openings)    BOOK_OPENINGS="$2"; shift 2 ;;
        --book-expand-plies|--book-plies) BOOK_EXPAND_PLIES="$2"; shift 2 ;;
        --cert-out-dir)     CERT_OUT_DIR="$2"; shift 2 ;;
        --games)            CERT_GAMES="$2"; shift 2 ;;
        --opponents)        OPPONENTS="$2"; shift 2 ;;
        --exact-endgame)    EXACT_ENDGAME="$2"; shift 2 ;;
        --wdl-endgame)      WDL_ENDGAME="$2"; shift 2 ;;
        --sims)             EVAL_SIMS="$2"; shift 2 ;;
        --dry-run)          DRY_RUN=1; shift ;;
        -h|--help)
            echo "Usage: bash scripts/launch_rung4_world1_cert.sh [--run-dir DIR] [--num-gpus 4] [--extend-rl-hours H] [--build-book] [--certify] [--games 1000] [--exact-endgame 20|24] [--wdl-endgame 28|30] [--dry-run]"
            exit 0
            ;;
        *)
            EXTRA_CERT_ARGS+=("$1")
            shift
            ;;
    esac
done

# Default to `--certify` if no explicit stage flag was provided
if [[ -z "${EXTEND_RL_HOURS}" && "${DO_BUILD_BOOK}" -eq 0 && "${DO_CERTIFY}" -eq 0 ]]; then
    DO_CERTIFY=1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

log()  { printf "\n\033[1;34m[rung4-world1]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[warn        ]\033[0m %s\n" "$*" >&2; }
ok()   { printf "\033[1;32m[ok          ]\033[0m %s\n" "$*"; }

# -----------------------------------------------------------------------------
# 1. Auto-Detect GPU Topology & Hopper H100 Runtime Environment
# -----------------------------------------------------------------------------
DETECTED_GPUS=0
if command -v nvidia-smi >/dev/null 2>&1; then
    DETECTED_GPUS="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d '[:space:]')"
fi
if [[ -z "${NUM_GPUS}" ]]; then
    if [[ "${DETECTED_GPUS}" -ge 8 ]]; then
        NUM_GPUS="8"
    elif [[ "${DETECTED_GPUS}" -ge 4 ]]; then
        NUM_GPUS="4"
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

# Resolve default artifact paths inside RUN_DIR
CHAMP_CKPT="${CHAMP_CKPT:-${RUN_DIR}/champion_best.pt}"
FAST_CKPT="${FAST_CKPT:-${RUN_DIR}/phase4a_distill_fast/fast_frontier.pt}"
SPSA_FILE="${SPSA_FILE:-${RUN_DIR}/phase4_spsa_book/spsa_best.json}"
BOOK_OUT="${BOOK_OUT:-${RUN_DIR}/grandmaster_xot_book_16ply.xbook}"
CERT_OUT_DIR="${CERT_OUT_DIR:-${RUN_DIR}/world1_certification_${CERT_GAMES}g}"

log "Rung-4 World-#1 Pipeline | GPUs=${NUM_GPUS} | run_dir=${RUN_DIR} | dry_run=${DRY_RUN}"
printf "  extend_rl_hours = %s\n" "${EXTEND_RL_HOURS:-none}"
printf "  build_book      = %s (out=%s)\n" "${DO_BUILD_BOOK}" "${BOOK_OUT}"
printf "  certify         = %s (games=%s, Ex%s+WDL%s, out=%s)\n" "${DO_CERTIFY}" "${CERT_GAMES}" "${EXACT_ENDGAME}" "${WDL_ENDGAME}" "${CERT_OUT_DIR}"

# -----------------------------------------------------------------------------
# Stage A: Seamless Extended Deep-RL Resume (500K - 1M+ Games @ 1,024 Sims)
# -----------------------------------------------------------------------------
if [[ -n "${EXTEND_RL_HOURS}" ]]; then
    log "Stage A: Resuming MetaZero-F_BV RL in ${RUN_DIR} for total-hours=${EXTEND_RL_HOURS} (max-gens=${EXTEND_MAX_GENS})..."
    EXT_CMD=(
        "${PYTHON_BIN}" -u scripts/run_metazero_othello.py
        --world1-4xh100
        --resume
        --num-gpus "${NUM_GPUS}"
        --out-dir "${RUN_DIR}"
        --total-hours "${EXTEND_RL_HOURS}"
        --max-gens "${EXTEND_MAX_GENS}"
        --exact-endgame "${EXACT_ENDGAME}"
        --wdl-endgame "${WDL_ENDGAME}"
    )
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        EXT_CMD+=(--dry-run)
        printf "[dry-run cmd] %s\n" "${EXT_CMD[*]}"
    else
        printf "[cmd] %s\n" "${EXT_CMD[*]}"
        "${EXT_CMD[@]}"
        ok "Stage A extended RL completed."
    fi
fi

# -----------------------------------------------------------------------------
# Stage B: 4-GPU Deep Retrograde Grandmaster XOT Opening Book Construction
# -----------------------------------------------------------------------------
if [[ "${DO_BUILD_BOOK}" -eq 1 ]]; then
    log "Stage B: Building Grandmaster XOT Opening Book (${BOOK_OPENINGS} openings, +${BOOK_EXPAND_PLIES} plies)..."
    BOOK_SCRIPT="${REPO_ROOT}/scripts/build_grandmaster_xot_book.py"
    BOOK_CMD=(
        "${PYTHON_BIN}" -u scripts/build_grandmaster_xot_book.py
        --ckpt "${CHAMP_CKPT}"
        --num-gpus "${NUM_GPUS}"
        --openings "${BOOK_OPENINGS}"
        --expand-plies "${BOOK_EXPAND_PLIES}"
        --exact-root-empties "${EXACT_ENDGAME}"
        --wdl-root-empties "${WDL_ENDGAME}"
        --out "${BOOK_OUT}"
    )
    if [[ -f "${FAST_CKPT}" ]]; then
        BOOK_CMD+=(--fast-ckpt "${FAST_CKPT}")
    fi
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        printf "[dry-run cmd] %s\n" "${BOOK_CMD[*]}"
    else
        if [[ ! -f "${BOOK_SCRIPT}" ]]; then
            warn "Missing ${BOOK_SCRIPT}; cannot run --build-book."
            exit 1
        fi
        printf "[cmd] %s\n" "${BOOK_CMD[*]}"
        "${BOOK_CMD[@]}"
        ok "Stage B Grandmaster XOT Opening Book saved -> ${BOOK_OUT}."
    fi
fi

# -----------------------------------------------------------------------------
# Stage C: Official 4-GPU Sharded 1,000-Game World-#1 Certification Gauntlet
# -----------------------------------------------------------------------------
if [[ "${DO_CERTIFY}" -eq 1 ]]; then
    log "Stage C: Launching Official ${CERT_GAMES}-Game World-#1 Certification Gauntlet..."
    CERT_CMD=(
        "${PYTHON_BIN}" -u scripts/run_world1_certification_gauntlet.py
        --ckpt "${CHAMP_CKPT}"
        --num-gpus "${NUM_GPUS}"
        --games "${CERT_GAMES}"
        --opponents "${OPPONENTS}"
        --sims "${EVAL_SIMS}"
        --exact-endgame "${EXACT_ENDGAME}"
        --wdl-endgame "${WDL_ENDGAME}"
        --out-dir "${CERT_OUT_DIR}"
    )
    if [[ -f "${FAST_CKPT}" ]]; then
        CERT_CMD+=(--fast-ckpt "${FAST_CKPT}")
    fi
    if [[ -f "${SPSA_FILE}" ]]; then
        CERT_CMD+=(--spsa-file "${SPSA_FILE}")
    fi
    if [[ -f "${BOOK_OUT}" ]]; then
        CERT_CMD+=(--book-file "${BOOK_OUT}")
    elif [[ -f "${RUN_DIR}/phase4_spsa_book/xot_book.json" ]]; then
        CERT_CMD+=(--book-file "${RUN_DIR}/phase4_spsa_book/xot_book.json")
    fi
    if [[ "${#EXTRA_CERT_ARGS[@]}" -gt 0 ]]; then
        CERT_CMD+=("${EXTRA_CERT_ARGS[@]}")
    fi
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        CERT_CMD+=(--dry-run)
        printf "[dry-run cmd] %s\n" "${CERT_CMD[*]}"
        "${CERT_CMD[@]}"
    else
        printf "[cmd] %s\n" "${CERT_CMD[*]}"
        "${CERT_CMD[@]}"
        ok "Stage C Official World-#1 Certification Gauntlet complete -> ${CERT_OUT_DIR}/certification_report.json"
    fi
fi

ok "Rung-4 World-#1 launcher finished cleanly."
