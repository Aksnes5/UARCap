#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RT="${UARCAP_PKG2_RUNTIME:-/home/bn/uarcap_pkg2_runtime}"
PY="${UARCAP_PKG2_PYTHON:-/home/bn/frozen200_venv_20261108/bin/python}"
mkdir -p "$RT/gates" "$RT/logs"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
EXTRA_ARGS=()
if [[ -n "${UARCAP_PKG2_EXPECTED_SHA:-}" ]]; then
  EXTRA_ARGS+=(--expected-git-sha "$UARCAP_PKG2_EXPECTED_SHA")
fi
exec "$PY" -m uarcap_pkg2.cli preflight \
  --config "$ROOT/configs/pkg2_config.json" \
  --package-root "$ROOT" \
  --out "$RT/gates/PREFLIGHT_RECEIPT.json" \
  "${EXTRA_ARGS[@]}"
