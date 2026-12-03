#!/usr/bin/env bash
# Package Route F receipts, predictions, traces, and statistical outputs into a leak-free tar.gz.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${ROUTE_F_PYTHON:-/home/bn/anaconda3/envs/videollama2/bin/python}"
RUNTIME_ROOT="${ROUTE_F_RUNTIME_ROOT:-/home/bn/uarcap_route_f_runtime}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_TAR="${1:-${RUNTIME_ROOT}/delivery/UARCAP_ROUTE_F_RESULTS_${STAMP}.tar.gz}"

export PYTHONPATH="${MODULE_DIR}/src:${PYTHONPATH:-}"
mkdir -p "$(dirname "${OUT_TAR}")"

echo "[Route F] Packaging results from ${RUNTIME_ROOT} -> ${OUT_TAR}..."
"${PYTHON_BIN}" -m uarcap_route_f.cli \
  --config "${MODULE_DIR}/configs/route_f_config.json" \
  package \
  --source-dir "${RUNTIME_ROOT}" \
  --out-tar-gz "${OUT_TAR}"
