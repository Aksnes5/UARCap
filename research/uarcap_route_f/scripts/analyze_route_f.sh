#!/usr/bin/env bash
# Run paired statistical analysis (D = I_caption - I_QA, sensitivities, Manski bounds, QA decomp).
# Usage: bash scripts/analyze_route_f.sh [formal|pilot] [extra cli args...]
set -euo pipefail

MODE="${1:-formal}"
if [[ $# -gt 0 ]]; then
  shift
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${ROUTE_F_PYTHON:-/home/bn/anaconda3/envs/videollama2/bin/python}"
RUNTIME_ROOT="${ROUTE_F_RUNTIME_ROOT:-/home/bn/uarcap_route_f_runtime}"

if [[ "${MODE}" == "pilot" ]]; then
  MANIFEST="${MODULE_DIR}/manifests/ROUTE_F_PILOT_MANIFEST.jsonl"
  RUN_DIR="${RUNTIME_ROOT}/pilot"
  OUT_JSON="${RUNTIME_ROOT}/analysis/ROUTE_F_PILOT_ANALYSIS.json"
elif [[ "${MODE}" == "formal" ]]; then
  MANIFEST="${MODULE_DIR}/manifests/ROUTE_F_FORMAL_MANIFEST.jsonl"
  RUN_DIR="${RUNTIME_ROOT}/formal"
  OUT_JSON="${RUNTIME_ROOT}/analysis/ROUTE_F_FORMAL_ANALYSIS.json"
else
  echo "ERROR: Unknown analyze mode '${MODE}' (expected 'pilot' or 'formal')." >&2
  exit 2
fi

export PYTHONPATH="${MODULE_DIR}/src:${PYTHONPATH:-}"
mkdir -p "${RUNTIME_ROOT}/analysis"

echo "[Route F] Analyzing mode=${MODE} -> ${OUT_JSON}..."
"${PYTHON_BIN}" -m uarcap_route_f.cli \
  --config "${MODULE_DIR}/configs/route_f_config.json" \
  analyze \
  --manifest "${MANIFEST}" \
  --run-dir "${RUN_DIR}" \
  --out-json "${OUT_JSON}" \
  "$@"
