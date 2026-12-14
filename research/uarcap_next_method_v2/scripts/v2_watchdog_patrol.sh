#!/usr/bin/env bash
# UARCap Next-Method V2 Zero-LLM-Token 120s Watchdog Patrol & Whitelist Self-Healer (Section 11).
# Never calls Claude Code/Codex/LLM; never deletes gpu.lock; never restarts old V3 queue;
# never retries FAILED_SCIENTIFIC tasks; restarts dead/stalled V2 worker via detached systemd unit.
set -uo pipefail

RUNTIME_DIR="${1:-$HOME/videoufo_research/next_method_v2_runs/v2_20261215}"
REPO_ROOT="${2:-$HOME/videoufo_research/next_method_v2_workspace/repo}"
PYTHON_BIN="${3:-/home/bn/anaconda3/envs/videollama2/bin/python}"

mkdir -p "${RUNTIME_DIR}/logs"
LOG="${RUNTIME_DIR}/logs/v2_watchdog.log"
log(){ echo "[$(date -u +%FT%TZ)] [V2_WATCHDOG] $*" | tee -a "$LOG" >/dev/null; }

# Singleton lock for patrol itself
exec 9>"${RUNTIME_DIR}/v2_watchdog_patrol.lock"
if ! flock -n 9; then exit 0; fi

if [[ -f "${RUNTIME_DIR}/v2_service_env.sh" ]]; then
  source "${RUNTIME_DIR}/v2_service_env.sh"
fi
export PYTHONPATH="${REPO_ROOT}/research/uarcap_next_method_v2/src:${REPO_ROOT}/research/uarcap_next_method/src:${REPO_ROOT}/research/uarcap_query_guided_selection/src:${PYTHONPATH:-}"

# 1. Deterministic health inspection (with CPU-progress guard and shared gpu.lock check)
ACTION_LINE=$("${PYTHON_BIN}" - <<PY
import fcntl, os
from pathlib import Path
from uarcap_v2.watchdog.v2_watchdog import inspect_v2_runtime_health

def _cpu_active(pid: int) -> bool:
    p = Path(f"/proc/{pid}/stat")
    if not p.is_file():
        return False
    try:
        parts = p.read_text().split()
        t1 = int(parts[13]) + int(parts[14])
        import time; time.sleep(1.0)
        parts2 = p.read_text().split()
        t2 = int(parts2[13]) + int(parts2[14])
        return (t2 - t1) >= 2
    except Exception:
        return False

def _gpu_lock_free() -> bool:
    lp = Path("/home/bn/videoufo_research/gpu.lock")
    if not lp.exists():
        return True
    fh = open(lp, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return True
    except BlockingIOError:
        return False
    finally:
        fh.close()

rep = inspect_v2_runtime_health(
    "${RUNTIME_DIR}",
    cpu_progress_active_fn=_cpu_active,
    gpu_lock_free_fn=_gpu_lock_free,
)
print(f"{rep['recommended_action']}|{rep['worker_pid']}|{int(bool(rep['own_worker_verified']))}|{rep['reason']}")
PY
)

ACTION="${ACTION_LINE%%|*}"; REST="${ACTION_LINE#*|}"
WPID="${REST%%|*}"; REST="${REST#*|}"
OWN="${REST%%|*}"; REASON="${REST#*|}"
log "action=${ACTION} worker_pid=${WPID} own=${OWN} reason=${REASON}"

# 2. Apply deterministic whitelist self-healing if recoverable technical failure exists
if [[ "${ACTION}" == "APPLY_WHITELIST_RECOVERY_AND_RESTART" ]]; then
  "${PYTHON_BIN}" - <<PY
from uarcap_v2.common.throughput_ledger import build_v2_task_catalog
from uarcap_v2.watchdog.v2_watchdog import apply_whitelist_self_healing
rec = apply_whitelist_self_healing(
    "${RUNTIME_DIR}",
    {"tasks": build_v2_task_catalog()},
    repo_root="${REPO_ROOT}",
    python_bin="${PYTHON_BIN}",
)
print("[V2_SELF_HEAL]", rec["remediated_tasks"], "isolated=", rec["isolated_tasks"])
PY
  ACTION="RESTART_DEAD_WORKER"
fi

# 3. Terminate verified stalled own V2 worker ONLY when CPU is also idle
if [[ "${ACTION}" == "TERMINATE_STALLED_WORKER_AND_RESTART" && "${OWN}" == "1" && "${WPID:-0}" -gt 0 ]]; then
  log "Stopping verified stalled V2 worker PID=${WPID}"
  kill -TERM "${WPID}" 2>/dev/null || true
  sleep 10
  if kill -0 "${WPID}" 2>/dev/null && grep -a -q "run_v2_overnight_worker" "/proc/${WPID}/cmdline" 2>/dev/null; then
    kill -KILL "${WPID}" 2>/dev/null || true
  fi
  ACTION="RESTART_DEAD_WORKER"
fi

# 4. Restart via detached systemd user service (survives oneshot watchdog exit!)
if [[ "${ACTION}" == "RESTART_DEAD_WORKER" ]]; then
  if [[ "${V2_WATCHDOG_DRY_RUN:-0}" == "1" ]]; then
    log "DRY_RUN would start uarcap-next-method-v2-worker.service"
  else
    log "Starting detached uarcap-next-method-v2-worker.service"
    systemctl --user reset-failed uarcap-next-method-v2-worker.service 2>/dev/null || true
    systemctl --user start uarcap-next-method-v2-worker.service || log "ERROR starting worker service"
  fi
fi

# 5. Periodic 15-minute sanitized status delivery (self-throttled & no-op when state unchanged)
"${PYTHON_BIN}" "${REPO_ROOT}/research/uarcap_next_method_v2/scripts/deliver_v2_status_15min.py" \
  --runtime-dir "${RUNTIME_DIR}" --min-interval-sec 900 >> "${LOG}" 2>&1 || true

exit 0
