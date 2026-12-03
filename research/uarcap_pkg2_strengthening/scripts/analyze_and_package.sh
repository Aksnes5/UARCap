#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RT="${UARCAP_PKG2_RUNTIME:-/home/bn/uarcap_pkg2_runtime}"
PY="${UARCAP_PKG2_PYTHON:-/home/bn/frozen200_venv_20261108/bin/python}"
PY_VL="${UARCAP_PKG2_PYTHON_VL:-/home/bn/anaconda3/envs/videollama2/bin/python}"
mkdir -p "$RT/analysis" "$RT/delivery"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

exec "$PY" -m uarcap_pkg2.cli finalize \
  --config "$ROOT/configs/pkg2_config.json" \
  --package-root "$ROOT" \
  --runtime-root "$RT" \
  --mode formal \
  --g1-python "$PY_VL"
