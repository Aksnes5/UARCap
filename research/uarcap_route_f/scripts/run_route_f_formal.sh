#!/usr/bin/env bash
# Run gated formal Route F experiment on BN server.
# HARD GATES enforced in both shell and Python:
#   1. PREFLIGHT_RECEIPT.json == PASS
#   2. PILOT_GATE_RECEIPT.json == PASS
#   3. AUTHOR_FORMAL_APPROVAL.json present with approved == true and matching formal_manifest_sha256
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="$(cd "${MODULE_DIR}/../.." && pwd)"
PYTHON_BIN="${ROUTE_F_PYTHON:-/home/bn/anaconda3/envs/videollama2/bin/python}"
RUNTIME_ROOT="${ROUTE_F_RUNTIME_ROOT:-/home/bn/uarcap_route_f_runtime}"
APPROVAL_FILE="${ROUTE_F_APPROVAL_FILE:-${RUNTIME_ROOT}/gates/AUTHOR_FORMAL_APPROVAL.json}"

for req in \
  "${RUNTIME_ROOT}/gates/PREFLIGHT_RECEIPT.json" \
  "${RUNTIME_ROOT}/pilot/PILOT_GATE_RECEIPT.json" \
  "${APPROVAL_FILE}"; do
  if [[ ! -f "${req}" ]]; then
    echo "ERROR: Missing mandatory formal gate artifact: ${req}" >&2
    exit 4
  fi
done

if ! grep -q '"status": "PASS"' "${RUNTIME_ROOT}/gates/PREFLIGHT_RECEIPT.json"; then
  echo "ERROR: Preflight receipt is not PASS." >&2
  exit 4
fi
if ! grep -q '"gate_status": "PASS"' "${RUNTIME_ROOT}/pilot/PILOT_GATE_RECEIPT.json"; then
  echo "ERROR: Pilot technical gate is not PASS." >&2
  exit 3
fi

export PYTHONPATH="${MODULE_DIR}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "${RUNTIME_ROOT}/formal" "${RUNTIME_ROOT}/logs"
SOURCE_SHA="$(git -C "${REPO_DIR}" rev-parse HEAD 2>/dev/null || echo UNKNOWN_GIT_SHA)"

echo "[Route F] Starting gated formal dual-protocol execution..."
"${PYTHON_BIN}" -m uarcap_route_f.cli \
  --config "${MODULE_DIR}/configs/route_f_config.json" \
  run-formal \
  --manifest "${MODULE_DIR}/manifests/ROUTE_F_FORMAL_MANIFEST.jsonl" \
  --out-dir "${RUNTIME_ROOT}/formal" \
  --runtime-root "${RUNTIME_ROOT}" \
  --author-approval "${APPROVAL_FILE}" \
  --source-git-sha "${SOURCE_SHA}" \
  "$@"
