#!/usr/bin/env bash
# Preflight asset, SHA-256, video, GPU, and disk check for UARCap Route F on BN server.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="$(cd "${MODULE_DIR}/../.." && pwd)"
PYTHON_BIN="${ROUTE_F_PYTHON:-/home/bn/anaconda3/envs/videollama2/bin/python}"
RUNTIME_ROOT="${ROUTE_F_RUNTIME_ROOT:-/home/bn/uarcap_route_f_runtime}"

export PYTHONPATH="${MODULE_DIR}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "${RUNTIME_ROOT}/gates" "${RUNTIME_ROOT}/logs"
SOURCE_SHA="$(git -C "${REPO_DIR}" rev-parse HEAD 2>/dev/null || echo UNKNOWN_GIT_SHA)"

echo "[Route F] Running BN server preflight (commit=${SOURCE_SHA})..."
"${PYTHON_BIN}" -m uarcap_route_f.cli \
  --config "${MODULE_DIR}/configs/route_f_config.json" \
  preflight \
  --pilot-manifest "${MODULE_DIR}/manifests/ROUTE_F_PILOT_MANIFEST.jsonl" \
  --formal-manifest "${MODULE_DIR}/manifests/ROUTE_F_FORMAL_MANIFEST.jsonl" \
  --out-receipt "${RUNTIME_ROOT}/gates/PREFLIGHT_RECEIPT.json" \
  --source-git-sha "${SOURCE_SHA}" \
  "$@"
