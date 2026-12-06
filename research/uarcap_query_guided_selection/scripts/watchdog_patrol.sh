#!/usr/bin/env bash
set -euo pipefail

RUNTIME_ROOT="${1:-/home/bn/uarcap_v3_runtime}"
REPO_ROOT="${2:-/home/bn/UARCap_v3_repo}"
PYTHON_BIN="${3:-/home/bn/anaconda3/envs/videollama2/bin/python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export PYTHONPATH="${PKG_ROOT}/src:${PYTHONPATH:-}"

OUT_LINE=$("${PYTHON_BIN}" - <<PY
import subprocess
from pathlib import Path
from uarcap_qfes.watchdog import inspect_runtime_health

def stop_timer(unit: str) -> bool:
    r = subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True)
    subprocess.run(["systemctl", "--user", "disable", unit], capture_output=True)
    return r.returncode == 0

rep = inspect_runtime_health(
    dag_state_path=Path("${RUNTIME_ROOT}") / "TASK_DAG_LIVE.json",
    runtime_root="${RUNTIME_ROOT}",
    auto_stop_systemd_fn=stop_timer,
)
print(f"{rep['recommended_action']}|{rep['worker_pid']}|{int(bool(rep['own_worker_verified']))}")
PY
)

ACTION="$(echo "${OUT_LINE}" | cut -d'|' -f1)"
WPID="$(echo "${OUT_LINE}" | cut -d'|' -f2)"
VERIFIED="$(echo "${OUT_LINE}" | cut -d'|' -f3)"

echo "[V3.0 Watchdog] recommended_action=${ACTION} worker_pid=${WPID} own_verified=${VERIFIED}"

if [[ "${ACTION}" == "BOUNDED_STALL_RECOVERY_OWN_WORKER" && "${VERIFIED}" == "1" && "${WPID}" -gt 0 ]]; then
  echo "[V3.0 Watchdog] Gracefully terminating verified stalled own worker PID=${WPID}..."
  kill -TERM "${WPID}" 2>/dev/null || true
  sleep 10
  if kill -0 "${WPID}" 2>/dev/null; then
    # Re-verify ownership right before escalation so PID reuse can NEVER touch another project
    if grep -a -q "uarcap_qfes.server_runner" "/proc/${WPID}/cmdline" 2>/dev/null; then
      kill -KILL "${WPID}" 2>/dev/null || true
    fi
  fi
  ACTION="RESTART_RUNNER_WITH_CRASH_RECOVERY"
fi

if [[ "${ACTION}" == "RESTART_RUNNER_WITH_CRASH_RECOVERY" ]]; then
  echo "[V3.0 Watchdog] Restarting V3.0 worker cleanly with crash recovery..."
  nohup bash "${SCRIPT_DIR}/run_task_worker.sh" "${RUNTIME_ROOT}" "${REPO_ROOT}" "${PYTHON_BIN}" 1 \
    >> "${RUNTIME_ROOT}/logs/worker_stdout.log" 2>&1 &
fi
