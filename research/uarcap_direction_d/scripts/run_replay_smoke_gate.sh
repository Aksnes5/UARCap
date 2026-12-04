#!/usr/bin/env bash
set -euo pipefail
PKG_ROOT="${PKG_ROOT:-/home/bn/uarcap_direction_d_deploy/research/uarcap_direction_d}"
RUNTIME_ROOT="${RUNTIME_ROOT:-/home/bn/uarcap_direction_d_runtime}"
PY_BIN="${PY_BIN:-/home/bn/frozen200_venv_20261108/bin/python}"
GPU_LOCK="${GPU_LOCK:-/home/bn/videoufo_research/gpu.lock}"
export PYTHONPATH="${PKG_ROOT}/src:${PYTHONPATH:-}"
exec flock "${GPU_LOCK}" "${PY_BIN}" -m uarcap_direction_d.cli run-replay-smoke \
  --package-root "${PKG_ROOT}" \
  --config "${PKG_ROOT}/configs/direction_d_config.json" \
  --runtime-root "${RUNTIME_ROOT}"
