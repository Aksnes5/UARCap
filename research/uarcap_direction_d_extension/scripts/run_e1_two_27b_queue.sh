#!/usr/bin/env bash
set -euo pipefail
# Task E1 autonomous queue: Two 27B models (Qwen3.5-27B-FP8 & Qwen3.8-27B-FP8)
# Shares `/home/bn/uarcap_direction_d_ext_runtime/extension_master.lock` with `run_full_extension_queue.sh`
# so E1-only and Full Extension runners can NEVER execute concurrently or clobber outputs.
# Does NOT wrap Track B children in flock on /home/bn/videoufo_research/gpu.lock.
DEPLOY_REPO="${DEPLOY_REPO:-/home/bn/uarcap_direction_d_ext_deploy}"
EXT_ROOT="${EXT_ROOT:-${DEPLOY_REPO}/research/uarcap_direction_d_extension}"
D_ROOT="${D_ROOT:-${DEPLOY_REPO}/research/uarcap_direction_d}"
EXT_RUNTIME_BASE="${EXT_RUNTIME_BASE:-/home/bn/uarcap_direction_d_ext_runtime}"
RUNTIME_ROOT="${RUNTIME_ROOT:-${EXT_RUNTIME_BASE}/e1_two_27b}"
CFG="${CFG:-${EXT_ROOT}/configs/two_27b_extension_config.json}"
PY_BIN="${PY_BIN:-/home/bn/frozen200_venv_20261108/bin/python}"

mkdir -p "${EXT_RUNTIME_BASE}" "${RUNTIME_ROOT}"
MASTER_LOCK="${EXT_RUNTIME_BASE}/extension_master.lock"
export PYTHONPATH="${EXT_ROOT}/src:${D_ROOT}/src:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

exec flock -n "${MASTER_LOCK}" bash -c '
  set -euo pipefail
  PY="$1"; EXT="$2"; DROOT="$3"; CFG="$4"; RT="$5"
  # 1. CPU preflight (non-zero exit immediately stops queue on gate failure)
  "${PY}" -m uarcap_direction_d_extension.cli e1-preflight --ext-root "${EXT}" --direction-d-root "${DROOT}" --config "${CFG}" --runtime-root "${RT}"
  # 2. Wait politely until original Direction D finishes and shared gpu.lock is free
  "${PY}" -m uarcap_direction_d_extension.cli wait-for-original-d --config "${CFG}" --poll-sec 60
  # 3. Replay smoke -> Swap smoke -> Formal queue -> Analyze (strict non-zero propagation on every step)
  "${PY}" -m uarcap_direction_d_extension.cli e1-replay-smoke --ext-root "${EXT}" --direction-d-root "${DROOT}" --config "${CFG}" --runtime-root "${RT}"
  "${PY}" -m uarcap_direction_d_extension.cli e1-swap-smoke --ext-root "${EXT}" --direction-d-root "${DROOT}" --config "${CFG}" --runtime-root "${RT}"
  "${PY}" -m uarcap_direction_d_extension.cli e1-formal-queue --ext-root "${EXT}" --direction-d-root "${DROOT}" --config "${CFG}" --runtime-root "${RT}"
  "${PY}" -m uarcap_direction_d_extension.cli e1-analyze --ext-root "${EXT}" --direction-d-root "${DROOT}" --config "${CFG}" --runtime-root "${RT}"
' _ "${PY_BIN}" "${EXT_ROOT}" "${D_ROOT}" "${CFG}" "${RUNTIME_ROOT}"
