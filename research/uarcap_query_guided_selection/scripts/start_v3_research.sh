#!/usr/bin/env bash
set -euo pipefail

# UARCap V3.0 Unattended Research Launcher (Ubuntu A6000 Server)
# NOTE: Always run Stage 1 preflight and verify independent review sign-off BEFORE launching.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${PKG_ROOT}/../.." && pwd)"

RUNTIME_ROOT="${UARCAP_V3_RUNTIME_ROOT:-/home/bn/uarcap_v3_runtime}"
PYTHON_BIN="${UARCAP_V3_PYTHON_BIN:-/home/bn/anaconda3/envs/videollama2/bin/python}"
PUSH_GIT="${UARCAP_V3_PUSH_GIT:-1}"

mkdir -p "${RUNTIME_ROOT}/logs" "${RUNTIME_ROOT}/preflight"

if [[ -f "${RUNTIME_ROOT}/MAINTENANCE_WINDOW.json" || -f "${RUNTIME_ROOT}/ROLLBACK_HOLD_ACTIVE.json" || -f "${RUNTIME_ROOT}/RESEARCH_HOLD.json" ]]; then
  echo "[V3.0] Refusing start_v3_research.sh: maintenance/rollback/research hold marker active under ${RUNTIME_ROOT}."
  exit 0
fi

export PYTHONPATH="${PKG_ROOT}/src:${PYTHONPATH:-}"
export HF_HOME="/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/hf_cache"
export TRANSFORMERS_CACHE="${HF_HOME}"
export TORCH_HOME="/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/torch_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "[V3.0] Running Stage 1 Server Scientific Preflight..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/server_preflight.py" \
  --mode server \
  --repo-root "${REPO_ROOT}" \
  --out "${RUNTIME_ROOT}/preflight/PREFLIGHT_RECEIPT.json"

echo "[V3.0] Launching Autonomous Worker in background..."
nohup bash "${SCRIPT_DIR}/run_task_worker.sh" "${RUNTIME_ROOT}" "${REPO_ROOT}" "${PYTHON_BIN}" "${PUSH_GIT}" \
  > "${RUNTIME_ROOT}/logs/worker_stdout.log" 2>&1 &
WORKER_PID=$!
echo "${WORKER_PID}" > "${RUNTIME_ROOT}/worker.pid"
echo "[V3.0] Worker started with PID=${WORKER_PID}. Log: ${RUNTIME_ROOT}/logs/worker_stdout.log"

echo "[V3.0] Installing 30-minute Watchdog systemd user timer..."
bash "${SCRIPT_DIR}/install_watchdog_systemd.sh" "${RUNTIME_ROOT}" "${REPO_ROOT}" "${PYTHON_BIN}"
echo "[V3.0] Startup complete. Monitor via ${RUNTIME_ROOT}/WATCHDOG_LATEST.json"
