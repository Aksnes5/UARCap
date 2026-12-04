#!/usr/bin/env bash
# Unified Chained Overnight Execution Queue for UARCap Direction D Extension (Task E1 + Task E2 REAL-DISP)
# Strict priority order:
#   0. Wait for original Direction D (uarcap-direction-d-runner.service) to finish & gpu.lock to be free
#   1. Task E1: Two 27B models (Qwen3.5-27B-FP8 & Qwen3.8-27B-FP8, 9,600 formal rows) + E1 analysis
#   2. Task E2 Track A: A7_REAL_DISP (2,990 formal rows, visual_topn=1, visual parity smoke-8 gate)
#   3. Task E2 Track B: 5-model REAL_DISP (12,000 formal rows, per-model failure isolation)
#   4. Unified Extension 4-Condition Analysis
#
# CRITICAL LOCK DISCIPLINE:
#   - This script holds ONLY its own singleton lock (full_ext_queue.lock).
#   - It NEVER holds /home/bn/videoufo_research/gpu.lock around Track B v3_clean scripts
#     (which acquire gpu.lock internally). Track A eval_evcap calls acquire gpu.lock via flock.
set -uo pipefail

DEPLOY_REPO="${DEPLOY_REPO:-/home/bn/uarcap_direction_d_ext_deploy}"
EXT_ROOT="${DEPLOY_REPO}/research/uarcap_direction_d_extension"
DIR_D_ROOT="${DEPLOY_REPO}/research/uarcap_direction_d"
PY_MOD="${PY_MOD:-/home/bn/frozen200_venv_20261108/bin/python}"
RUNTIME_ROOT="${RUNTIME_ROOT:-/home/bn/uarcap_direction_d_ext_runtime}"
E1_RUNTIME="${RUNTIME_ROOT}/e1_two_27b"
E2_RUNTIME="${RUNTIME_ROOT}/e2_real_disp"
E1_CFG="${EXT_ROOT}/configs/two_27b_extension_config.json"
FULL_CFG="${EXT_ROOT}/configs/full_extension_config.json"

mkdir -p "${RUNTIME_ROOT}/logs" "${E1_RUNTIME}" "${E2_RUNTIME}"
LOCK_FILE="${RUNTIME_ROOT}/full_ext_queue.lock"
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "[$(date -u +%FT%TZ)] Another full extension queue runner already holds ${LOCK_FILE}; exiting."
  exit 0
fi

export PYTHONPATH="${DIR_D_ROOT}/src:${EXT_ROOT}/src:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

LOG="${RUNTIME_ROOT}/logs/full_ext_queue_master.log"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "${LOG}"; }

log "=== UARCap Direction D Full Extension Queue Starting (E1 -> E2 Track A -> E2 Track B) ==="

# ---------------------------------------------------------------------------
# STEP 0: Wait cleanly for original Direction D completion & free gpu.lock
# ---------------------------------------------------------------------------
log "STEP 0: Waiting for original Direction D & /home/bn/videoufo_research/gpu.lock..."
"${PY_MOD}" -m uarcap_direction_d_extension.cli wait-for-original-d \
  --config "${FULL_CFG}" --poll-sec 60 >> "${LOG}" 2>&1 || {
  log "ERROR: wait-for-original-d failed; aborting cleanly."
  exit 1
}

# ---------------------------------------------------------------------------
# PRIORITY 1: TASK E1 (Two 27B Completion — NEVER blocked by E2!)
# ---------------------------------------------------------------------------
log "PRIORITY 1: Running Task E1 (Qwen3.5-27B-FP8 & Qwen3.8-27B-FP8, 9,600 formal rows)..."
E1_OK=1
"${PY_MOD}" -m uarcap_direction_d_extension.cli e1-preflight \
  --ext-root "${EXT_ROOT}" --direction-d-root "${DIR_D_ROOT}" \
  --config "${E1_CFG}" --runtime-root "${E1_RUNTIME}" >> "${LOG}" 2>&1 || E1_OK=0

if [ "${E1_OK}" -eq 1 ]; then
  "${PY_MOD}" -m uarcap_direction_d_extension.cli e1-replay-smoke \
    --ext-root "${EXT_ROOT}" --direction-d-root "${DIR_D_ROOT}" \
    --config "${E1_CFG}" --runtime-root "${E1_RUNTIME}" >> "${LOG}" 2>&1 || E1_OK=0
fi

if [ "${E1_OK}" -eq 1 ]; then
  "${PY_MOD}" -m uarcap_direction_d_extension.cli e1-swap-smoke \
    --ext-root "${EXT_ROOT}" --direction-d-root "${DIR_D_ROOT}" \
    --config "${E1_CFG}" --runtime-root "${E1_RUNTIME}" >> "${LOG}" 2>&1 || E1_OK=0
fi

if [ "${E1_OK}" -eq 1 ]; then
  "${PY_MOD}" -m uarcap_direction_d_extension.cli e1-formal-queue \
    --ext-root "${EXT_ROOT}" --direction-d-root "${DIR_D_ROOT}" \
    --config "${E1_CFG}" --runtime-root "${E1_RUNTIME}" >> "${LOG}" 2>&1 || E1_OK=0
fi

if [ "${E1_OK}" -eq 1 ]; then
  "${PY_MOD}" -m uarcap_direction_d_extension.cli e1-analyze \
    --ext-root "${EXT_ROOT}" --direction-d-root "${DIR_D_ROOT}" \
    --config "${E1_CFG}" --runtime-root "${E1_RUNTIME}" >> "${LOG}" 2>&1 || true
  log "PRIORITY 1 (Task E1) COMPLETED."
else
  log "WARNING: Task E1 encountered a gate or runtime failure (inspect ${E1_RUNTIME}); proceeding independently to Task E2."
fi

# ---------------------------------------------------------------------------
# PRIORITY 2 & 3: TASK E2 (REAL-DISP, Verdict B)
# ---------------------------------------------------------------------------
log "PRIORITY 2A: Running Task E2 Preflight (SHA-256 + 5-model real tokenizers + Track A slot-1 contract)..."
E2_PRE_OK=1
"${PY_MOD}" -m uarcap_direction_d_extension.cli e2-preflight \
  --ext-root "${EXT_ROOT}" --config "${FULL_CFG}" --runtime-root "${E2_RUNTIME}" >> "${LOG}" 2>&1 || E2_PRE_OK=0

if [ "${E2_PRE_OK}" -eq 1 ]; then
  log "PRIORITY 2B: Running Task E2 Track A (A7_REAL_DISP smoke-8 visual parity + 2,990 formal rows)..."
  "${PY_MOD}" -m uarcap_direction_d_extension.cli e2-run-track-a \
    --ext-root "${EXT_ROOT}" --config "${FULL_CFG}" --runtime-root "${E2_RUNTIME}" >> "${LOG}" 2>&1 || \
    log "WARNING: Task E2 Track A failed (isolated; continuing to Task E2 Track B)."

  log "PRIORITY 3: Running Task E2 Track B (5 models x 2,400 = 12,000 formal rows, per-model failure isolation)..."
  "${PY_MOD}" -m uarcap_direction_d_extension.cli e2-run-track-b \
    --ext-root "${EXT_ROOT}" --config "${FULL_CFG}" --runtime-root "${E2_RUNTIME}" \
    --models "qwen35_9b,mistral,videollama,qwen35_27b,qwen38" >> "${LOG}" 2>&1 || \
    log "WARNING: Task E2 Track B reported partial failures (see ${E2_RUNTIME}/E2_TRACK_B_EXECUTION_SUMMARY.json)."

  log "PRIORITY 4: Running Unified Extension 4-Condition Statistical Analysis..."
  "${PY_MOD}" -m uarcap_direction_d_extension.cli e2-analyze \
    --ext-root "${EXT_ROOT}" --config "${FULL_CFG}" \
    --e1-runtime-root "${E1_RUNTIME}" --e2-runtime-root "${E2_RUNTIME}" >> "${LOG}" 2>&1 || \
    log "WARNING: Unified E2 analysis reported missing inputs or error."
else
  log "ERROR: Task E2 Preflight FAILED (see ${E2_RUNTIME}/gates/E2_PREFLIGHT_RECEIPT.json); skipping E2 GPU inference."
fi

log "=== UARCap Direction D Full Extension Queue Finished ==="
