#!/usr/bin/env bash
# CPU-only live-status collection + staged Git delivery.
# Safe to run every 30 minutes: flock-serialized, timeout-bounded, never touches the GPU
# worker or its files (reads COMPLETE_VERIFIED assets only).
set -uo pipefail
RT=/home/bn/uarcap_v3_runtime
REPO=/home/bn/UARCap_v3_repo
WT=/home/bn/uarcap_v3_stage1_wt
LS="$RT/live_status"
DEST="$WT/research/uarcap_v3_live_status"
PRE="$WT/research/uarcap_v3_stage1_preflight"
BR=bn/uarcap-v3-stage1-preflight-20261206
RESULTS_BR=bn/uarcap-v3-results-20261206
PY="$RT/venv_preflight/bin/python"
LOG="$RT/logs/stage_deliver.log"
mkdir -p "$(dirname "$LOG")"

exec 9>"$RT/live_status_deliver.lock"
if ! flock -n 9; then echo "$(date -u +%FT%TZ) SKIP_LOCK_BUSY" >> "$LOG"; exit 0; fi

export LD_LIBRARY_PATH="$RT/nvidia_580_178_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "$(date -u +%FT%TZ) START" >> "$LOG"

# 1. Deterministic CPU status collection (no GPU, no external/model APIs).
if ! timeout 600 nice -n 10 "$PY" "$RT/scripts/live_status_collect.py" >> "$LOG" 2>&1; then
  echo "$(date -u +%FT%TZ) ERROR collector_failed" >> "$LOG"
fi
# 2. Incremental public evidence archives (compressed, mtime=0 deterministic).
if ! timeout 900 nice -n 10 "$PY" "$RT/scripts/build_public_artifacts.py" >> "$LOG" 2>&1; then
  echo "$(date -u +%FT%TZ) ERROR artifact_build_failed" >> "$LOG"
fi
# 3. Copy automation sources into the bundle, then render reports/sums.
mkdir -p "$LS/automation"
cp -f "$RT/scripts/live_status_collect.py" "$RT/scripts/live_status_render.py" \
      "$RT/scripts/build_public_artifacts.py" "$RT/scripts/stage_deliver.sh" "$LS/automation/" 2>/dev/null || true
if ! timeout 300 "$PY" "$RT/scripts/live_status_render.py" >> "$LOG" 2>&1; then
  echo "$(date -u +%FT%TZ) ERROR renderer_failed" >> "$LOG"
fi

# 4. Existing preflight bundle (unchanged responsibility).
mkdir -p "$PRE"
for f in PREFLIGHT_RECEIPT.json SERVER_ASSET_AUDIT.json BASELINE_REPLAY_AUDIT.json \
         GPU_CAPACITY_REAL_ESTIMATE.json SERVER_PREFLIGHT_SUMMARY.md \
         STATISTICAL_ANALYSIS_PENDING_CORRECTION.json TIMER_STATUS.json \
         NEW_PREDICTION_REUSE_AUDIT.json MSVD_ASSET_VERIFICATION.json \
         REUSE_POLICY_DECISION.json INCIDENT_AND_RECOVERY.md \
         V3_REUSE_TAKEOVER_VERIFICATION.json; do
  [ -f "$RT/preflight/$f" ] && cp "$RT/preflight/$f" "$PRE/"
done

# 5. Replace the live-status bundle in the worktree with the fresh deterministic copy.
rm -rf "$DEST"
cp -a "$LS" "$DEST"

# Runtime status snapshot (GPU query is read-only and does not create work).
"$PY" - "$RT" "$DEST" <<'PY'
import json,subprocess,datetime,os,sys,time
rt,dest=sys.argv[1:3]
def out(cmd):
    try: return subprocess.check_output(cmd,text=True,env=os.environ).strip()
    except Exception: return ''
def load(p,d=None):
    try: return json.load(open(p))
    except Exception: return d or {}
pid=None
try: pid=int(open(f'{rt}/worker.pid').read().strip())
except Exception: pid=None
alive=bool(pid and os.path.exists(f'/proc/{pid}'))
hb=load(f'{rt}/HEARTBEAT.json')
hb_epoch=float(hb.get('epoch') or 0)
watch=load(f'{rt}/WATCHDOG_LATEST.json')
dag=load(f'{rt}/TASK_DAG_LIVE.json')
run=next((t for t in dag.get('tasks',[]) if t.get('state')=='RUNNING'),None)
st={"schema":"uarcap_v3.server_runtime_status.v1",
    "generated_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "gpu":out(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader']),
    "gpu_util_pct":watch.get('gpu',{}).get('gpu_util_pct'),
    "gpu_mem_used_mb":watch.get('gpu',{}).get('mem_used_mb'),
    "v3_worker_pid":pid,
    "worker_alive":alive,
    "task_status":("RUNNING" if alive else "ORPHAN_RUNNING") if run else None,
    "current_task":run.get('task_id') if run else None,
    "heartbeat_utc":hb.get('utc'),
    "heartbeat_age_sec":round(time.time()-hb_epoch,1) if hb_epoch else None,
    "gpu_idle_since_utc":(hb.get('utc') if not alive else None),
    "watchdog_health_status":watch.get('health_status'),
    "watchdog_recommended_action":watch.get('recommended_action'),
    "pinned_commit":"29ec97deb49b3c355c80f11ad2577b68957b7358",
    "deployed_tokenizer_fix":"ac3bd52818f05a0385189dba1e0f7bc2a8c99591",
    "notes":"CPU-only status collection. Worker/GPU state is from /proc, HEARTBEAT.json and WATCHDOG_LATEST.json; ORPHAN_RUNNING means the DAG task outlived its worker."}
json.dump(st,open(f'{dest}/SERVER_RUNTIME_STATUS.json','w'),indent=2)
timers=out(['systemctl','--user','list-timers','uarcap-v3-*','--all','--no-pager'])
json.dump({"schema":"uarcap_v3.timer_status.v1",
           "generated_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "watchdog_active":out(['systemctl','--user','is-active','uarcap-v3-watchdog.timer']),
           "deliver_active":out(['systemctl','--user','is-active','uarcap-v3-stage-deliver.timer']),
           "watchdog_service_active":out(['systemctl','--user','is-active','uarcap-v3-watchdog.service']),
           "watchdog_last_health_status":watch.get('health_status'),
           "watchdog_last_recommended_action":watch.get('recommended_action'),
           "watchdog_recovery_state":load(f'{rt}/WATCHDOG_RECOVERY_STATE.json'),
           "watchdog_next_elapse":out(['systemctl','--user','show','uarcap-v3-watchdog.timer','-p','NextElapseUSecRealtime','--value']),
           "list_timers":timers},open(f'{dest}/TIMER_STATUS.json','w'),indent=2)
PY

# 6. Commit and push the stage branch (no force; failures are recorded, not hidden).
cd "$WT" || exit 0
git add --sparse research/uarcap_v3_live_status research/uarcap_v3_stage1_preflight 2>>"$LOG" || true
if git diff --cached --quiet; then
  echo "$(date -u +%FT%TZ) NO_CHANGES" >> "$LOG"
else
  TASK=$(python3 -c "import json;d=json.load(open('$RT/live_status/CURRENT_RUNNING_TASK.json'));print(d.get('running_task'))" 2>/dev/null || echo unknown)
  COMP=$(python3 -c "import json;d=json.load(open('$RT/live_status/TASK_STATUS_FULL.json'));from collections import Counter;print(Counter(t['state'] for t in d['tasks'])['COMPLETE_VERIFIED'])" 2>/dev/null || echo '?')
  git commit -q -m "live-status: completed=${COMP}; running=${TASK}; CPU-only audit + public evidence

Co-Authored-By: Claude Code <noreply@anthropic.com>" 2>>"$LOG" || true
  if ! timeout 600 git push origin HEAD:refs/heads/$BR >>"$LOG" 2>&1; then
    echo "$(date -u +%FT%TZ) ERROR stage_push_failed" >> "$LOG"
    printf '{"utc":"%s","stage_push":"FAILED","local_sha":"%s"}\n' "$(date -u +%FT%TZ)" "$(git rev-parse HEAD)" > "$LS/GIT_DELIVERY_PENDING.json"
    cp -f "$LS/GIT_DELIVERY_PENDING.json" "$DEST/GIT_DELIVERY_PENDING.json"
  else
    LOCAL=$(git rev-parse HEAD)
    REMOTE=$(git ls-remote origin "refs/heads/$BR" | awk '{print $1}')
    if [ "$LOCAL" = "$REMOTE" ]; then
      echo "$(date -u +%FT%TZ) STAGE_PUSH_VERIFIED $LOCAL" >> "$LOG"
      rm -f "$LS/GIT_DELIVERY_PENDING.json" "$DEST/GIT_DELIVERY_PENDING.json"
    else
      echo "$(date -u +%FT%TZ) ERROR stage_remote_sha_mismatch local=$LOCAL remote=$REMOTE" >> "$LOG"
    fi
  fi
fi

# 7. Repair the scientific results-branch delivery using an explicit full refspec.
#    The worker's frozen milestone pusher used 'HEAD:bn/...' and failed; we push the
#    unchanged worker commit tree to the intended branch and verify the remote SHA.
if [ -e "$REPO/.git" ]; then
  RHEAD=$(git -C "$REPO" rev-parse HEAD 2>/dev/null)
  RREMOTE=$(git -C "$REPO" ls-remote origin "refs/heads/$RESULTS_BR" 2>/dev/null | awk '{print $1}')
  if [ -n "$RHEAD" ] && [ "$RHEAD" != "$RREMOTE" ]; then
    if timeout 900 git -C "$REPO" push origin "HEAD:refs/heads/$RESULTS_BR" >>"$LOG" 2>&1; then
      RREMOTE=$(git -C "$REPO" ls-remote origin "refs/heads/$RESULTS_BR" 2>/dev/null | awk '{print $1}')
      if [ "$RHEAD" = "$RREMOTE" ]; then
        echo "$(date -u +%FT%TZ) RESULTS_PUSH_VERIFIED $RHEAD" >> "$LOG"
        "$PY" - "$RT" "$REPO" "$RHEAD" <<'PY'
import json,sys,subprocess,datetime
rt,repo,sha=sys.argv[1:4]
q=json.load(open(f"{rt}/GIT_DELIVERY_QUEUE.json"))
for stage,v in q.get("entries",{}).items():
    if v.get("status")=="PENDING_RETRY":
        path=f"research/uarcap_query_guided_selection/deliveries/{stage}"
        r=subprocess.run(["git","-C",repo,"cat-file","-e",f"{sha}:{path}"],capture_output=True)
        if r.returncode==0:
            v["status"]="DELIVERED"
            v["verified_remote_sha"]=sha
            v["delivered_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
q["updated_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
json.dump(q,open(f"{rt}/GIT_DELIVERY_QUEUE.json","w"),indent=2)
PY
      else
        echo "$(date -u +%FT%TZ) ERROR results_remote_sha_mismatch local=$RHEAD remote=$RREMOTE" >> "$LOG"
      fi
    else
      echo "$(date -u +%FT%TZ) ERROR results_push_failed" >> "$LOG"
    fi
  fi
fi
echo "$(date -u +%FT%TZ) DONE" >> "$LOG"
