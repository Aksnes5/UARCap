#!/usr/bin/env bash
# Run source-disjoint 40-video GPU technical pilot for UARCap Route F and evaluate technical gate.
# Requires preflight PASS first. Never starts formal execution automatically.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="$(cd "${MODULE_DIR}/../.." && pwd)"
PYTHON_BIN="${ROUTE_F_PYTHON:-/home/bn/anaconda3/envs/videollama2/bin/python}"
RUNTIME_ROOT="${ROUTE_F_RUNTIME_ROOT:-/home/bn/uarcap_route_f_runtime}"
PREFLIGHT_RECEIPT="${RUNTIME_ROOT}/gates/PREFLIGHT_RECEIPT.json"

if [[ ! -f "${PREFLIGHT_RECEIPT}" ]] || ! grep -q '"status": "PASS"' "${PREFLIGHT_RECEIPT}"; then
  echo "ERROR: Preflight has not PASSED (${PREFLIGHT_RECEIPT}). Run bash scripts/preflight.sh first." >&2
  exit 4
fi

export PYTHONPATH="${MODULE_DIR}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "${RUNTIME_ROOT}/pilot" "${RUNTIME_ROOT}/logs"
SOURCE_SHA="$(git -C "${REPO_DIR}" rev-parse HEAD 2>/dev/null || echo UNKNOWN_GIT_SHA)"

echo "[Route F] Running GPU technical pilot (40 disjoint videos x 12 outputs = 480 outputs)..."
"${PYTHON_BIN}" -m uarcap_route_f.cli \
  --config "${MODULE_DIR}/configs/route_f_config.json" \
  run-pilot \
  --manifest "${MODULE_DIR}/manifests/ROUTE_F_PILOT_MANIFEST.jsonl" \
  --out-dir "${RUNTIME_ROOT}/pilot" \
  --source-git-sha "${SOURCE_SHA}" \
  "$@"
