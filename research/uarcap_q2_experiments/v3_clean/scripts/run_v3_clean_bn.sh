#!/usr/bin/env bash
# Safe worktree-based BN server execution entrypoint for UARCap V3 Clean (Post-Audit v2).
#
# Modes:
#   --mode preflight   Verify exact 40-char Git SHA, manifest SHA-256, queue SHA-256,
#                      leakage gate, legacy service check, and CPU pytest (NO GPU).
#   --mode smoke       Run preflight + Qwen 30-item & Video-LLaMA 30-item technical smoke gates.
#   --mode full        Install & start user-level systemd runner + 30-min maintenance timer
#                      (ONLY after both smoke technical gates PASS and legacy V3 scheduler is inactive).
#   --mode eval        Run combined clean statistical evaluator (formal + no-video diagnostics).
#
# Strict isolation & safety:
#   - NEVER runs `git reset --hard` on /home/bn/uarcap_q2_carebench; uses isolated worktree
#     /home/bn/uarcap_q2_v3_clean_deploy!
#   - Writes ONLY under /home/bn/uarcap_q2_runtime/v3_clean/.
#   - NEVER touches legacy /home/bn/uarcap_q2_runtime/v3/, Legal RAG, SSH, ToDesk, Sunlogin, or Wi-Fi watchdog.
set -euo pipefail

MODE="preflight"
DEPLOY_DIR="/home/bn/uarcap_q2_v3_clean_deploy"
RUNTIME_ROOT="/home/bn/uarcap_q2_runtime/v3_clean"
VIDHALLUC_DIR="/home/bn/uarcap_q2_runtime/data/vidhalluc"
VLLM_PY="/home/bn/frozen200_venv_20261108/bin/python"
VL_PY="/home/bn/anaconda3/envs/videollama2/bin/python"
EXPECTED_MANIFEST_SHA="de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40"
EXPECTED_GIT_SHA=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --deploy-dir) DEPLOY_DIR="$2"; shift 2 ;;
    --runtime-root) RUNTIME_ROOT="$2"; shift 2 ;;
    --expected-sha) EXPECTED_GIT_SHA="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

CLEAN_DIR="${DEPLOY_DIR}/research/uarcap_q2_experiments/v3_clean"
SCRIPTS_DIR="${CLEAN_DIR}/scripts"
MANIFEST="${CLEAN_DIR}/samples/VIDHALLUC_CLEAN_MANIFEST.jsonl"
QUEUE="${CLEAN_DIR}/queue/V3_CLEAN_MINIMAL_TASK_QUEUE.json"

mkdir -p "${RUNTIME_ROOT}/gates" "${RUNTIME_ROOT}/outputs" "${RUNTIME_ROOT}/state" "${RUNTIME_ROOT}/logs"

ACTUAL_GIT_SHA="$(git -C "${DEPLOY_DIR}" rev-parse HEAD)"
echo "=== [V3_CLEAN] MODE=${MODE} DEPLOY=${DEPLOY_DIR} RUNTIME=${RUNTIME_ROOT} ==="
echo "Git HEAD: ${ACTUAL_GIT_SHA}"
if [[ -n "${EXPECTED_GIT_SHA}" && "${ACTUAL_GIT_SHA}" != "${EXPECTED_GIT_SHA}" ]]; then
  echo "ERROR: Exact 40-char Git SHA mismatch! expected=${EXPECTED_GIT_SHA} actual=${ACTUAL_GIT_SHA}" >&2
  exit 2
fi
if [[ -z "${EXPECTED_GIT_SHA}" && "${MODE}" != "eval" ]]; then
  echo "ERROR: --expected-sha <40-char-sha> is REQUIRED to enforce strict version binding!" >&2
  exit 2
fi

ACTUAL_MANIFEST_SHA="$(sha256sum "${MANIFEST}" | awk '{print $1}')"
if [[ "${ACTUAL_MANIFEST_SHA}" != "${EXPECTED_MANIFEST_SHA}" ]]; then
  echo "ERROR: Clean manifest SHA mismatch! expected=${EXPECTED_MANIFEST_SHA} actual=${ACTUAL_MANIFEST_SHA}" >&2
  exit 2
fi
ACTUAL_QUEUE_SHA="$(sha256sum "${QUEUE}" | awk '{print $1}')"
echo "Manifest SHA-256 verified: ${ACTUAL_MANIFEST_SHA}"
echo "Queue SHA-256 recorded:    ${ACTUAL_QUEUE_SHA}"

# Record immutable deployment binding receipt
cat > "${RUNTIME_ROOT}/state/V3_CLEAN_DEPLOYMENT_BINDING.json" <<EOF
{
  "schema": "uarcap_q2_v3_clean.deployment_binding.v1",
  "deploy_dir": "${DEPLOY_DIR}",
  "runtime_root": "${RUNTIME_ROOT}",
  "source_git_sha": "${ACTUAL_GIT_SHA}",
  "manifest_sha256": "${ACTUAL_MANIFEST_SHA}",
  "queue_sha256": "${ACTUAL_QUEUE_SHA}"
}
EOF

# Step 1: Hard anti-leakage gate (blocking for ALL modes)
"${VL_PY}" "${SCRIPTS_DIR}/audit_vidhalluc_leakage_gate.py" \
  --manifest "${MANIFEST}" \
  --ach-mcq "${VIDHALLUC_DIR}/ach_mcq.json" \
  --out-json "${RUNTIME_ROOT}/gates/VIDHALLUC_LEAKAGE_GATE_REPORT.json" \
  --out-md "${RUNTIME_ROOT}/gates/VIDHALLUC_INPUT_TRACE_AUDIT.md"

if [[ "${MODE}" == "preflight" ]]; then
  bash "${SCRIPTS_DIR}/install_v3_clean_services.sh" --check-only --deploy-dir "${DEPLOY_DIR}" --runtime-root "${RUNTIME_ROOT}"
  "${VL_PY}" -B -m pytest -q "${CLEAN_DIR}/tests/test_v3_clean_end_to_end.py"
  echo "=== PREFLIGHT PASSED (NO GPU JOBS LAUNCHED) ==="
  exit 0
fi

if [[ "${MODE}" == "smoke" ]]; then
  echo "=== Running Qwen 30-item technical smoke gate ==="
  "${VLLM_PY}" "${SCRIPTS_DIR}/run_vidhalluc_mcq_qwen_clean.py" \
    --manifest "${MANIFEST}" \
    --ach-mcq "${VIDHALLUC_DIR}/ach_mcq.json" \
    --out-dir "${RUNTIME_ROOT}/outputs/smoke_qwen_30" \
    --limit-items 30 \
    --conditions A0,NEU,NEG,POS_EXTERNAL \
    --source-git-sha "${ACTUAL_GIT_SHA}" \
    --smoke-verify-sensitivity

  echo "=== Running Video-LLaMA 30-item technical smoke gate ==="
  "${VL_PY}" "${SCRIPTS_DIR}/run_vidhalluc_mcq_videollama_clean.py" \
    --manifest "${MANIFEST}" \
    --ach-mcq "${VIDHALLUC_DIR}/ach_mcq.json" \
    --out-dir "${RUNTIME_ROOT}/outputs/smoke_videollama_30" \
    --limit 30 \
    --conditions A0,NEU,NEG,POS_EXTERNAL \
    --source-git-sha "${ACTUAL_GIT_SHA}" \
    --smoke-verify-sensitivity

  echo "=== BOTH REAL-MODEL TECHNICAL SMOKE GATES PASSED ==="
  exit 0
fi

if [[ "${MODE}" == "full" ]]; then
  echo "=== Installing & starting user-level systemd runner + 30-min maintenance timer ==="
  bash "${SCRIPTS_DIR}/install_v3_clean_services.sh" \
    --start-after-smoke \
    --deploy-dir "${DEPLOY_DIR}" \
    --runtime-root "${RUNTIME_ROOT}"
  exit $?
fi

if [[ "${MODE}" == "eval" ]]; then
  echo "=== Running V3 Clean combined statistical evaluation (formal + no-video diagnostics) ==="
  "${VL_PY}" "${SCRIPTS_DIR}/eval_vidhalluc_clean.py" \
    --manifest "${MANIFEST}" \
    --predictions "${RUNTIME_ROOT}/outputs/vidhalluc_qwen_clean_full/predictions.jsonl" \
    --predictions-receipt "${RUNTIME_ROOT}/outputs/vidhalluc_qwen_clean_full/run_receipt.json" \
    --primary-model-id "Qwen/Qwen3.8-27B-FP8" \
    --secondary-predictions "${RUNTIME_ROOT}/outputs/vidhalluc_videollama_clean_full/predictions.jsonl" \
    --secondary-receipt "${RUNTIME_ROOT}/outputs/vidhalluc_videollama_clean_full/run_receipt.json" \
    --secondary-model-id "videollama_evcap_frozen_v08" \
    --text-only-predictions "${RUNTIME_ROOT}/outputs/text_only_clean_full/diagnostic_predictions.jsonl" \
    --text-only-receipt "${RUNTIME_ROOT}/outputs/text_only_clean_full/run_receipt.json" \
    --expected-source-sha "${ACTUAL_GIT_SHA}" \
    --out-dir "${RUNTIME_ROOT}/outputs/eval_clean_combined" \
    --n-boot 4000 \
    --n-perm 10000
  exit $?
fi

echo "ERROR: Unsupported --mode ${MODE} (expected preflight|smoke|full|eval)" >&2
exit 2
