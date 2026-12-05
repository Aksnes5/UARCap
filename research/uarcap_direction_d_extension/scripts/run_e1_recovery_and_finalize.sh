#!/usr/bin/env bash
# Dedicated BN Recovery Entrypoint: Complete Remaining Task E1 (Two 27B Models, 9,600 formal rows)
# and Re-run Unified 5-Model Analysis WITHOUT Re-executing the 14,990 Completed & Validated E2 Predictions.
#
# Contracts enforced:
#   - Acquires shared `/home/bn/uarcap_direction_d_ext_runtime/extension_master.lock`
#   - Strictly verifies all 14,990 completed E2 predictions & receipts under pinned SHA 8c6f07ca43800b9e529663da1953d3c7b86e12c1
#     and exact SHA-256 ledger from f467acee7442a4554a2f177653d81d4de0978bfe (fail-fast exit 2 on any mismatch; ZERO E2 GPU calls!)
#   - Executes ONLY remaining E1 stages: e1_preflight -> e1_replay_smoke -> e1_swap_smoke ->
#     e1_formal_qwen35_27b -> e1_formal_qwen38 -> e1_analysis
#   - Re-runs unified 5-model E2 analysis with explicit mixed execution provenance, preserving prior 3-model analysis
#   - Updates `FULL_EXTENSION_QUEUE_STATE.json` in real time for the 30-min `full-watchdog`
set -euo pipefail

DEPLOY_REPO="${DEPLOY_REPO:-/home/bn/uarcap_direction_d_ext_deploy}"
EXT_ROOT="${DEPLOY_REPO}/research/uarcap_direction_d_extension"
DIR_D_ROOT="${DEPLOY_REPO}/research/uarcap_direction_d"
PY_MOD="${PY_MOD:-/home/bn/frozen200_venv_20261108/bin/python}"
RUNTIME_ROOT="${RUNTIME_ROOT:-/home/bn/uarcap_direction_d_ext_runtime}"
E1_CFG="${EXT_ROOT}/configs/two_27b_extension_config.json"
FULL_CFG="${EXT_ROOT}/configs/full_extension_config.json"
E2_PINNED_SHA="${E2_PINNED_SHA:-8c6f07ca43800b9e529663da1953d3c7b86e12c1}"

mkdir -p "${RUNTIME_ROOT}/logs"
export PYTHONPATH="${DIR_D_ROOT}/src:${EXT_ROOT}/src:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

exec "${PY_MOD}" -m uarcap_direction_d_extension.cli recover-e1-and-finalize \
  --ext-root "${EXT_ROOT}" \
  --direction-d-root "${DIR_D_ROOT}" \
  --e1-config "${E1_CFG}" \
  --full-config "${FULL_CFG}" \
  --runtime-root "${RUNTIME_ROOT}" \
  --e2-expected-git-sha "${E2_PINNED_SHA}" \
  --verify-e2-sha256-ledger \
  --poll-sec 60
