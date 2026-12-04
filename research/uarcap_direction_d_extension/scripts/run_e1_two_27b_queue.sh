#!/usr/bin/env bash
set -euo pipefail
# Task E1 autonomous queue: Two 27B models (Qwen3.5-27B-FP8 & Qwen3.8-27B-FP8)
# Uses its OWN singleton queue lock (e1_queue.lock) and waits politely for original Direction D
# and /home/bn/videoufo_research/gpu.lock release. Does NOT wrap Track B children in flock on gpu.lock
# because run_vidhalluc_mcq_qwen_clean.py acquires and releases /home/bn/videoufo_research/gpu.lock directly!
DEPLOY_REPO="${DEPLOY_REPO:-/home/bn/uarcap_direction_d_ext_deploy}"
EXT_ROOT="${EXT_ROOT:-${DEPLOY_REPO}/research/uarcap_direction_d_extension}"
D_ROOT="${D_ROOT:-${DEPLOY_REPO}/research/uarcap_direction_d}"
RUNTIME_ROOT="${RUNTIME_ROOT:-/home/bn/uarcap_direction_d_ext_runtime/e1_two_27b}"
CFG="${CFG:-${EXT_ROOT}/configs/two_27b_extension_config.json}"
PY_BIN="${PY_BIN:-/home/bn/frozen200_venv_20261108/bin/python}"

mkdir -p "${RUNTIME_ROOT}"
E1_LOCK="${RUNTIME_ROOT}/e1_queue.lock"
export PYTHONPATH="${EXT_ROOT}/src:${D_ROOT}/src:${PYTHONPATH:-}"

exec flock -n "${E1_LOCK}" bash -c '
  set -euo pipefail
  PY="$1"; EXT="$2"; DROOT="$3"; CFG="$4"; RT="$5"
  # 1. CPU preflight can run immediately (does not touch GPU)
  "${PY}" -m uarcap_direction_d_extension.cli e1-preflight --ext-root "${EXT}" --direction-d-root "${DROOT}" --config "${CFG}" --runtime-root "${RT}"
  # 2. Wait politely until original Direction D finishes and shared gpu.lock is free
  "${PY}" -m uarcap_direction_d_extension.cli wait-for-original-d --config "${CFG}" --poll-sec 60
  # 3. Replay smoke -> Swap smoke -> Formal queue -> Analyze (children acquire gpu.lock directly)
  "${PY}" -m uarcap_direction_d_extension.cli e1-replay-smoke --ext-root "${EXT}" --direction-d-root "${DROOT}" --config "${CFG}" --runtime-root "${RT}"
  "${PY}" -m uarcap_direction_d_extension.cli e1-swap-smoke --ext-root "${EXT}" --direction-d-root "${DROOT}" --config "${CFG}" --runtime-root "${RT}"
  "${PY}" -m uarcap_direction_d_extension.cli e1-formal-queue --ext-root "${EXT}" --direction-d-root "${DROOT}" --config "${CFG}" --runtime-root "${RT}"
  "${PY}" -m uarcap_direction_d_extension.cli e1-analyze --ext-root "${EXT}" --direction-d-root "${DROOT}" --config "${CFG}" --runtime-root "${RT}"
' _ "${PY_BIN}" "${EXT_ROOT}" "${D_ROOT}" "${CFG}" "${RUNTIME_ROOT}"
