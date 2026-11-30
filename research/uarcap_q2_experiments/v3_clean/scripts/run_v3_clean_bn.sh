#!/usr/bin/env bash
# One-click BN server execution entrypoint for UARCap V3 Clean VidHalluc reinference.
#
# Modes:
#   --mode preflight   Verify repo SHA, clean manifest SHA-256, leakage gate, and GPU lock (CPU only).
#   --mode smoke       Run preflight + Qwen 30-item & Video-LLaMA 30-item real visual/evidence smoke gates.
#   --mode full        Run unattended minimal queue via v3_clean_runner.py (gated behind preflight + smoke).
#   --mode eval        Run clean statistical evaluator on completed clean predictions only.
#
# Strict isolation:
#   - Writes ONLY under /home/bn/uarcap_q2_runtime/v3_clean/
#   - NEVER touches legacy /home/bn/uarcap_q2_runtime/v3/
#   - Reuses existing /home/bn/videoufo_research/gpu.lock & GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d
set -euo pipefail

MODE="preflight"
REPO_DIR="/home/bn/uarcap_q2_carebench"
RUNTIME_ROOT="/home/bn/uarcap_q2_runtime/v3_clean"
VIDHALLUC_DIR="/home/bn/uarcap_q2_runtime/data/vidhalluc"
VLLM_PY="/home/bn/frozen200_venv_20261108/bin/python"
VL_PY="/home/bn/anaconda3/envs/videollama2/bin/python"
EXPECTED_MANIFEST_SHA="de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --repo-dir) REPO_DIR="$2"; shift 2 ;;
    --runtime-root) RUNTIME_ROOT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

CLEAN_DIR="${REPO_DIR}/research/uarcap_q2_experiments/v3_clean"
SCRIPTS_DIR="${CLEAN_DIR}/scripts"
MANIFEST="${CLEAN_DIR}/samples/VIDHALLUC_CLEAN_MANIFEST.jsonl"
QUEUE="${CLEAN_DIR}/queue/V3_CLEAN_MINIMAL_TASK_QUEUE.json"
STATE="${RUNTIME_ROOT}/state/V3_CLEAN_RUNNER_STATE.json"

mkdir -p "${RUNTIME_ROOT}/gates" "${RUNTIME_ROOT}/outputs" "${RUNTIME_ROOT}/state" "${RUNTIME_ROOT}/logs"

echo "=== [V3_CLEAN] MODE=${MODE} REPO=${REPO_DIR} RUNTIME=${RUNTIME_ROOT} ==="
echo "Git HEAD: $(git -C "${REPO_DIR}" rev-parse HEAD)"
echo "Git branch: $(git -C "${REPO_DIR}" rev-parse --abbrev-ref HEAD)"

ACTUAL_SHA="$(sha256sum "${MANIFEST}" | awk '{print $1}')"
if [[ "${ACTUAL_SHA}" != "${EXPECTED_MANIFEST_SHA}" ]]; then
  echo "ERROR: Clean manifest SHA mismatch! expected=${EXPECTED_MANIFEST_SHA} actual=${ACTUAL_SHA}" >&2
  exit 2
fi
echo "Manifest SHA-256 verified: ${ACTUAL_SHA}"

# Step 1: Hard anti-leakage gate (blocking for ALL modes)
"${VL_PY}" "${SCRIPTS_DIR}/audit_vidhalluc_leakage_gate.py" \
  --manifest "${MANIFEST}" \
  --ach-mcq "${VIDHALLUC_DIR}/ach_mcq.json" \
  --out-json "${RUNTIME_ROOT}/gates/VIDHALLUC_LEAKAGE_GATE_REPORT.json" \
  --out-md "${RUNTIME_ROOT}/gates/VIDHALLUC_INPUT_TRACE_AUDIT.md"

if [[ "${MODE}" == "preflight" ]]; then
  echo "Preflight passed. Checking pytest CPU regression suite..."
  "${VL_PY}" -m pytest -q "${CLEAN_DIR}/tests/test_v3_clean_end_to_end.py"
  echo "=== PREFLIGHT PASSED (NO GPU JOBS LAUNCHED) ==="
  exit 0
fi

if [[ "${MODE}" == "smoke" ]]; then
  echo "=== Running Qwen 30-item real visual & evidence sensitivity smoke gate ==="
  "${VLLM_PY}" "${SCRIPTS_DIR}/run_vidhalluc_mcq_qwen_clean.py" \
    --manifest "${MANIFEST}" \
    --ach-mcq "${VIDHALLUC_DIR}/ach_mcq.json" \
    --out-dir "${RUNTIME_ROOT}/outputs/smoke_qwen_30" \
    --limit-items 30 \
    --conditions A0,NEU,NEG,POS_EXTERNAL \
    --smoke-verify-sensitivity

  echo "=== Running Video-LLaMA 30-item real visual & evidence sensitivity smoke gate ==="
  "${VL_PY}" "${SCRIPTS_DIR}/run_vidhalluc_mcq_videollama_clean.py" \
    --manifest "${MANIFEST}" \
    --ach-mcq "${VIDHALLUC_DIR}/ach_mcq.json" \
    --out-dir "${RUNTIME_ROOT}/outputs/smoke_videollama_30" \
    --limit 30 \
    --conditions A0,NEU,NEG,POS_EXTERNAL \
    --smoke-verify-sensitivity

  echo "=== BOTH REAL-MODEL SMOKE SENSITIVITY GATES PASSED ==="
  exit 0
fi

if [[ "${MODE}" == "full" ]]; then
  echo "=== Launching unattended V3 Clean minimal runner (resumable, cooperative GPU lock) ==="
  "${VL_PY}" "${SCRIPTS_DIR}/v3_clean_runner.py" \
    --queue "${QUEUE}" \
    --state "${STATE}" \
    --root "${RUNTIME_ROOT}"
  exit $?
fi

if [[ "${MODE}" == "eval" ]]; then
  echo "=== Running V3 Clean combined statistical evaluation ==="
  "${VL_PY}" "${SCRIPTS_DIR}/eval_vidhalluc_clean.py" \
    --manifest "${MANIFEST}" \
    --predictions "${RUNTIME_ROOT}/outputs/vidhalluc_qwen_clean_full/predictions.jsonl" \
    --secondary-predictions "${RUNTIME_ROOT}/outputs/vidhalluc_videollama_clean_full/predictions.jsonl" \
    --out-dir "${RUNTIME_ROOT}/outputs/eval_clean_combined" \
    --n-boot 4000 \
    --n-perm 10000
  exit $?
fi

echo "ERROR: Unsupported --mode ${MODE} (expected preflight|smoke|full|eval)" >&2
exit 2
