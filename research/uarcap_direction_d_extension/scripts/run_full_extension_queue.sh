#!/usr/bin/env bash
# Unified Chained Overnight Execution Queue for UARCap Direction D Extension (Task E1 + Task E2 REAL-DISP)
# Delegates directly to the authoritative Python orchestrator (`full-extension-queue`), which:
#   - Acquires the shared kernel lock `/home/bn/uarcap_direction_d_ext_runtime/extension_master.lock`
#     (strictly mutually exclusive with `run_e1_two_27b_queue.sh` and duplicate full-queue starts).
#   - Maintains `FULL_EXTENSION_QUEUE_STATE.json` across all 16 lifecycle phases for `full-watchdog`.
#   - Enforces hard gate propagation, strict non-zero exit propagation, zero pseudo-completion, and authoritative terminal receipts.
#   - NEVER holds `/home/bn/videoufo_research/gpu.lock` around Track B v3_clean children.
set -euo pipefail

DEPLOY_REPO="${DEPLOY_REPO:-/home/bn/uarcap_direction_d_ext_deploy}"
EXT_ROOT="${DEPLOY_REPO}/research/uarcap_direction_d_extension"
DIR_D_ROOT="${DEPLOY_REPO}/research/uarcap_direction_d"
PY_MOD="${PY_MOD:-/home/bn/frozen200_venv_20261108/bin/python}"
RUNTIME_ROOT="${RUNTIME_ROOT:-/home/bn/uarcap_direction_d_ext_runtime}"
E1_CFG="${EXT_ROOT}/configs/two_27b_extension_config.json"
FULL_CFG="${EXT_ROOT}/configs/full_extension_config.json"

mkdir -p "${RUNTIME_ROOT}/logs"
export PYTHONPATH="${DIR_D_ROOT}/src:${EXT_ROOT}/src:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

exec "${PY_MOD}" -m uarcap_direction_d_extension.cli full-extension-queue \
  --ext-root "${EXT_ROOT}" \
  --direction-d-root "${DIR_D_ROOT}" \
  --e1-config "${E1_CFG}" \
  --full-config "${FULL_CFG}" \
  --runtime-root "${RUNTIME_ROOT}" \
  --poll-sec 60
