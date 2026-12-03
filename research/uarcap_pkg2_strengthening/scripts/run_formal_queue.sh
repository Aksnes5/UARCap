#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RT="${UARCAP_PKG2_RUNTIME:-/home/bn/uarcap_pkg2_runtime}"
PY="${UARCAP_PKG2_PYTHON:-/home/bn/frozen200_venv_20261108/bin/python}"
mkdir -p "$RT/gates" "$RT/logs" "$RT/formal" "$RT/analysis" "$RT/delivery"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

# 1. Execute formal inference queue (fault-isolated per task)
set +e
"$PY" -m uarcap_pkg2.cli run-queue \
  --config "$ROOT/configs/pkg2_config.json" \
  --package-root "$ROOT" \
  --runtime-root "$RT" \
  --mode formal
QUEUE_RC=$?
set -e

# 2. Automatic, LLM-independent completion pipeline (runs even on PARTIAL_WITH_FAILURES
#    so completed independent modules are validated, analyzed, indexed, packaged, and
#    honestly stamped in FINAL_DELIVERY_STATUS.json without ever disguising partial failure)
set +e
bash "$ROOT/scripts/analyze_and_package.sh"
FINALIZE_RC=$?
set -e

if [[ $QUEUE_RC -ne 0 || $FINALIZE_RC -ne 0 ]]; then
  exit 1
fi
exit 0
