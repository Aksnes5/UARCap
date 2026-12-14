#!/usr/bin/env bash
# Deterministic 5-minute research health patrol + safe worker recovery.
#
# Fixes the 2026-12-11 incident:
#   * the old script restarted the worker with `nohup ... &` INSIDE a systemd
#     oneshot service (KillMode=control-group), so systemd killed the restarted
#     worker when the patrol service exited;
#   * the health check treated a legitimate long prep task (no sample heartbeat,
#     momentary GPU 0%) as a deadlock and SIGTERMed the worker.
#
# This version (a) restarts via a detached `systemd-run` transient unit,
# (b) relies on watchdog.py's CPU-progress guard before declaring a stall,
# (c) enforces singleton, fixed-code and GPU-lock preflight, backoff and CRITICAL.
set -uo pipefail

RUNTIME_ROOT="${1:-/home/bn/uarcap_v3_runtime}"
REPO_ROOT="${2:-/home/bn/UARCap_v3_repo}"
PYTHON_BIN="${3:-/home/bn/uarcap_v3_runtime/venv_preflight/bin/python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${PKG_ROOT}/src:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${RUNTIME_ROOT}/nvidia_580_178_libs${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
LOG="${RUNTIME_ROOT}/logs/watchdog_patrol.log"
mkdir -p "$(dirname "$LOG")"
log(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG" >/dev/null; }

# --- watchdog singleton: never allow overlapping patrols --------------------
exec 9>"${RUNTIME_ROOT}/watchdog_patrol.lock"
if ! flock -n 9; then log "SKIP_PATROL_LOCK_BUSY"; exit 0; fi

STATE="${RUNTIME_ROOT}/WATCHDOG_RECOVERY_STATE.json"
LATEST="${RUNTIME_ROOT}/WATCHDOG_LATEST.json"
HB_BEFORE=$("${PYTHON_BIN}" -c "import json;print(float(json.load(open('${RUNTIME_ROOT}/HEARTBEAT.json')).get('epoch',0)))" 2>/dev/null || echo 0)

# --- 0. explicit maintenance / research hold fast guard ---------------------
if [[ -f "${RUNTIME_ROOT}/MAINTENANCE_WINDOW.json" || -f "${RUNTIME_ROOT}/ROLLBACK_HOLD_ACTIVE.json" ]]; then
  log "MAINTENANCE_OR_ROLLBACK_HOLD_ACTIVE_SKIP_RESTART"
fi
if [[ -f "${RUNTIME_ROOT}/RESEARCH_HOLD.json" ]]; then
  log "RESEARCH_HOLD_ACTIVE_SKIP_RESTART (${RUNTIME_ROOT}/RESEARCH_HOLD.json)"
fi

# --- 1. deterministic health inspection ------------------------------------
OUT_LINE=$("${PYTHON_BIN}" - <<PY
from pathlib import Path
from uarcap_qfes.watchdog import inspect_runtime_health
rep = inspect_runtime_health(
    dag_state_path=Path("${RUNTIME_ROOT}") / "TASK_DAG_LIVE.json",
    runtime_root="${RUNTIME_ROOT}",
)
print(f"{rep['recommended_action']}|{rep['worker_pid']}|{int(bool(rep['own_worker_verified']))}|{rep['health_status']}")
PY
)
ACTION="${OUT_LINE%%|*}"; REST="${OUT_LINE#*|}"
WPID="${REST%%|*}"; REST="${REST#*|}"
VERIFIED="${REST%%|*}"; HEALTH="${REST#*|}"
echo "[V3.0 Watchdog] recommended_action=${ACTION} health=${HEALTH} worker_pid=${WPID} own_verified=${VERIFIED}" | tee -a "$LOG"

# --- 2. deterministic recovery decision ------------------------------------
DEC_JSON=$("${PYTHON_BIN}" - <<PY
import json
from uarcap_qfes.watchdog_recovery import decide, load_state
report=json.load(open("${LATEST}"))
state=load_state("${STATE}")
d=decide(report,state)
print(json.dumps(d))
PY
)
DEC_ACTION=$("${PYTHON_BIN}" -c "import json,sys;print(json.loads(sys.argv[1])['action'])" "$DEC_JSON")
DEC_REASON=$("${PYTHON_BIN}" -c "import json,sys;print(json.loads(sys.argv[1])['reason'])" "$DEC_JSON")
log "DECISION action=${DEC_ACTION} reason=${DEC_REASON}"
"${PYTHON_BIN}" - <<PY
import json,time
p="${RUNTIME_ROOT}/WATCHDOG_PATROL_LOG.jsonl"
d=json.loads('''${DEC_JSON}''')
d.update({"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"event":"WATCHDOG_RECOVERY_DECISION","recommended_action":"${ACTION}","health_status":"${HEALTH}"})
open(p,"a").write(json.dumps(d)+"\n")
PY

if [[ "${WATCHDOG_DRY_RUN:-0}" == "1" ]]; then
  log "DRY_RUN decision=${DEC_ACTION} reason=${DEC_REASON} action=${ACTION} health=${HEALTH}"
  exit 0
fi

case "${DEC_ACTION}" in
  NO_ACTION)
    # reset the failure streak after a healthy observation
    "${PYTHON_BIN}" - <<PY
import json
from uarcap_qfes.watchdog_recovery import load_state,save_state,record_success
s=load_state("${STATE}")
if s.get("attempts") or s.get("critical"):
    s=record_success(s)
    save_state("${STATE}",s)
PY
    exit 0 ;;
  WAIT_BACKOFF|NO_RESTART|CRITICAL_NO_RETRY)
    if [[ "${DEC_ACTION}" == "CRITICAL_NO_RETRY" ]]; then
      "${PYTHON_BIN}" - <<PY
import json,time
json.dump({"schema":"uarcap_v3.watchdog_critical.v1","utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
 "reason":"retry_budget_exhausted","recommended_action":"${ACTION}","health_status":"${HEALTH}",
 "worker_pid":${WPID:-0},"own_worker_verified":${VERIFIED:-0},
 "note":"Automatic recovery stopped after the configured retry budget. Operator action required."},
 open("${RUNTIME_ROOT}/WATCHDOG_CRITICAL.json","w"),indent=1)
PY
      log "CRITICAL recovery budget exhausted; operator action required"
    fi
    exit 0 ;;
  ATTEMPT_RESTART)
    if [[ -f "${RUNTIME_ROOT}/MAINTENANCE_WINDOW.json" || -f "${RUNTIME_ROOT}/RESEARCH_HOLD.json" || -f "${RUNTIME_ROOT}/ROLLBACK_HOLD_ACTIVE.json" ]]; then
      log "REFUSE_RESTART_HOLD_MARKER_PRESENT"
      exit 0
    fi ;;
  *) log "UNKNOWN_DECISION ${DEC_ACTION}"; exit 0 ;;
esac

# --- 3. preflight: verified fixed code -------------------------------------
CODE_JSON=$("${PYTHON_BIN}" - <<PY
import json
from uarcap_qfes.watchdog_recovery import verify_fixed_code
print(json.dumps(verify_fixed_code("${REPO_ROOT}")))
PY
)
CODE_OK=$("${PYTHON_BIN}" -c "import json,sys;print(1 if json.loads(sys.argv[1])['ok'] else 0)" "$CODE_JSON")
if [[ "${CODE_OK}" != "1" ]]; then
  log "REFUSE_START_UNVERIFIED_CODE ${CODE_JSON}"
  "${PYTHON_BIN}" - <<PY
import json
from uarcap_qfes.watchdog_recovery import load_state,save_state,record_attempt
s=load_state("${STATE}")
s=record_attempt(s,reason="unverified_code")
save_state("${STATE}",s)
print(json.dumps(s))
PY
  exit 0
fi

# --- 4. preflight: no duplicate scheduler ----------------------------------
OTHER=$("${PYTHON_BIN}" - <<PY
import json
from uarcap_qfes.watchdog_recovery import find_scheduler_pids
print(json.dumps(find_scheduler_pids("${RUNTIME_ROOT}", exclude_pids=[])))
PY
)
log "OTHER_SCHEDULERS=${OTHER}"
if [[ "${OTHER}" != "[]" ]]; then
  log "REFUSE_START_OTHER_SCHEDULER ${OTHER}"
  exit 0
fi

# --- 5. preflight: shared GPU lock free ------------------------------------
LOCK_JSON=$("${PYTHON_BIN}" - <<PY
import json
from uarcap_qfes.watchdog_recovery import gpu_lock_is_free
print(json.dumps(gpu_lock_is_free("/home/bn/videoufo_research/gpu.lock")))
PY
)
LOCK_FREE=$("${PYTHON_BIN}" -c "import json,sys;print(1 if json.loads(sys.argv[1])['free'] else 0)" "$LOCK_JSON")
if [[ "${LOCK_FREE}" != "1" ]]; then
  log "WAIT_GPU_LOCK_HELD ${LOCK_JSON}"
  exit 0
fi

# --- 6. optional stall termination (only if a verified live worker is stalled)
if [[ "${ACTION}" == "BOUNDED_STALL_RECOVERY_OWN_WORKER" && "${VERIFIED}" == "1" && "${WPID:-0}" -gt 0 ]]; then
  log "Gracefully terminating verified stalled own worker PID=${WPID}"
  kill -TERM "${WPID}" 2>/dev/null || true
  sleep 15
  if kill -0 "${WPID}" 2>/dev/null && grep -a -q "uarcap_qfes.server_runner" "/proc/${WPID}/cmdline" 2>/dev/null; then
    kill -KILL "${WPID}" 2>/dev/null || true
  fi
fi

# --- 7. start via a detached transient unit (survives this oneshot service) --
systemctl --user reset-failed uarcap-v3-worker.service 2>/dev/null || true
START_CMD=$("${PYTHON_BIN}" - <<PY
import json
from uarcap_qfes.watchdog_recovery import build_start_command
print(json.dumps(build_start_command("${RUNTIME_ROOT}","${REPO_ROOT}","${PYTHON_BIN}")))
PY
)
mapfile -t CMD < <("${PYTHON_BIN}" -c "import json,sys;[print(x) for x in json.loads(sys.argv[1])]" "$START_CMD")
log "STARTING_WORKER ${START_CMD}"
if ! "${CMD[@]}" >> "${LOG}" 2>&1; then
  log "START_COMMAND_FAILED"
  "${PYTHON_BIN}" - <<PY
import json
from uarcap_qfes.watchdog_recovery import load_state,save_state,record_attempt
s=load_state("${STATE}"); s=record_attempt(s,reason="systemd_run_failed"); save_state("${STATE}",s)
print(json.dumps(s))
PY
  exit 0
fi

# --- 8. verify the restarted worker actually runs and advances the heartbeat
VERIFY_JSON=$("${PYTHON_BIN}" - <<PY
import json
from uarcap_qfes.watchdog_recovery import verify_started
print(json.dumps(verify_started("${RUNTIME_ROOT}", ${HB_BEFORE}, timeout_sec=60)))
PY
)
VERIFY_OK=$("${PYTHON_BIN}" -c "import json,sys;print(1 if json.loads(sys.argv[1])['ok'] else 0)" "$VERIFY_JSON")
if [[ "${VERIFY_OK}" == "1" ]]; then
  NEW_PID=$("${PYTHON_BIN}" -c "import json,sys;print(json.loads(sys.argv[1]).get('pid') or 0)" "$VERIFY_JSON")
  log "RECOVERY_SUCCESS new_pid=${NEW_PID} ${VERIFY_JSON}"
  "${PYTHON_BIN}" - <<PY
import json
from uarcap_qfes.watchdog_recovery import load_state,save_state,record_success
s=load_state("${STATE}"); s=record_success(s,new_pid=${NEW_PID:-0}); save_state("${STATE}",s)
json.dump({"schema":"uarcap_v3.watchdog_recovery_receipt.v1","utc":__import__("time").strftime("%Y-%m-%dT%H:%M:%SZ",__import__("time").gmtime()),
 "status":"RECOVERY_SUCCESS","new_pid":${NEW_PID:-0},"verify":json.loads('''${VERIFY_JSON}''')},
 open("${RUNTIME_ROOT}/WATCHDOG_RECOVERY_RECEIPT.json","w"),indent=1)
PY
else
  log "RECOVERY_FAILED ${VERIFY_JSON}"
  "${PYTHON_BIN}" - <<PY
import json
from uarcap_qfes.watchdog_recovery import load_state,save_state,record_attempt
s=load_state("${STATE}"); s=record_attempt(s,reason="start_verification_failed"); save_state("${STATE}",s)
json.dump({"schema":"uarcap_v3.watchdog_recovery_receipt.v1","utc":__import__("time").strftime("%Y-%m-%dT%H:%M:%SZ",__import__("time").gmtime()),
 "status":"RECOVERY_FAILED","verify":json.loads('''${VERIFY_JSON}'''),"state":s},
 open("${RUNTIME_ROOT}/WATCHDOG_RECOVERY_RECEIPT.json","w"),indent=1)
print(json.dumps(s))
PY
fi
exit 0
