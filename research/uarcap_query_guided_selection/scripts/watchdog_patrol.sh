#!/usr/bin/env bash
set -euo pipefail

RUNTIME_ROOT="${1:-/home/bn/uarcap_v3_runtime}"
REPO_ROOT="${2:-/home/bn/UARCap_v3_repo}"
PYTHON_BIN="${3:-/home/bn/anaconda3/envs/videollama2/bin/python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export PYTHONPATH="${PKG_ROOT}/src:${PYTHONPATH:-}"

ACTION=$("${PYTHON_BIN}" - <<PY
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
print(rep["recommended_action"])
PY
)

echo "[V3.0 Watchdog] recommended_action=${ACTION}"
if [[ "${ACTION}" == "RESTART_RUNNER_WITH_CRASH_RECOVERY" ]]; then
  echo "[V3.0 Watchdog] Restarting crashed worker cleanly..."
  nohup bash "${SCRIPT_DIR}/run_task_worker.sh" "${RUNTIME_ROOT}" "${REPO_ROOT}" "${PYTHON_BIN}" 1 \
    >> "${RUNTIME_ROOT}/logs/worker_stdout.log" 2>&1 &
  echo $! > "${RUNTIME_ROOT}/worker.pid"
fi
