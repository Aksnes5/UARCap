#!/usr/bin/env bash
# Resume an interrupted Route F pilot or formal run safely (append-only, skips completed rows).
# Usage: bash scripts/resume_route_f.sh [formal|pilot] [extra cli args...]
set -euo pipefail

MODE="${1:-formal}"
if [[ $# -gt 0 ]]; then
  shift
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="$(cd "${MODULE_DIR}/../.." && pwd)"
PYTHON_BIN="${ROUTE_F_PYTHON:-/home/bn/anaconda3/envs/videollama2/bin/python}"
RUNTIME_ROOT="${ROUTE_F_RUNTIME_ROOT:-/home/bn/uarcap_route_f_runtime}"
APPROVAL_FILE="${ROUTE_F_APPROVAL_FILE:-${RUNTIME_ROOT}/gates/AUTHOR_FORMAL_APPROVAL.json}"

if [[ "${MODE}" == "pilot" ]]; then
  MANIFEST="${MODULE_DIR}/manifests/ROUTE_F_PILOT_MANIFEST.jsonl"
  OUT_DIR="${RUNTIME_ROOT}/pilot"
elif [[ "${MODE}" == "formal" ]]; then
  MANIFEST="${MODULE_DIR}/manifests/ROUTE_F_FORMAL_MANIFEST.jsonl"
  OUT_DIR="${RUNTIME_ROOT}/formal"
else
  echo "ERROR: Unknown resume mode '${MODE}' (expected 'pilot' or 'formal')." >&2
  exit 2
fi

export PYTHONPATH="${MODULE_DIR}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

SOURCE_SHA="$(git -C "${REPO_DIR}" rev-parse HEAD 2>/dev/null || echo UNKNOWN_GIT_SHA)"

echo "[Route F] Resuming mode=${MODE} in ${OUT_DIR}..."
"${PYTHON_BIN}" -m uarcap_route_f.cli \
  --config "${MODULE_DIR}/configs/route_f_config.json" \
  resume \
  --mode "${MODE}" \
  --manifest "${MANIFEST}" \
  --out-dir "${OUT_DIR}" \
  --runtime-root "${RUNTIME_ROOT}" \
  --author-approval "${APPROVAL_FILE}" \
  --source-git-sha "${SOURCE_SHA}" \
  "$@"
