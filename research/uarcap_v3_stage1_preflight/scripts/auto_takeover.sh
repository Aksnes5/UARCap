#!/usr/bin/env bash
set -euo pipefail
RT=/home/bn/uarcap_v3_runtime
REPO=/home/bn/UARCap_v3_repo
PKG="$REPO/research/uarcap_query_guided_selection"
PY=/home/bn/uarcap_v3_runtime/venv_preflight/bin/python
LOG="$RT/logs/auto_takeover.log"
export LD_LIBRARY_PATH="$RT/nvidia_580_178_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
MARK="$RT/TAKEOVER_STARTED"
LEGACY_LOG=/home/bn/uarcap_original_baseline_runtime/logs/queue_scales_k7.log
log(){ echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
[ -f "$MARK" ] && { log "takeover already started"; exit 0; }
if [ -f "$RT/worker.pid" ]; then
  wpid=$(cat "$RT/worker.pid" 2>/dev/null || echo 0)
  if [ "$wpid" -gt 0 ] && kill -0 "$wpid" 2>/dev/null && tr '\0' ' ' < "/proc/$wpid/cmdline" 2>/dev/null | grep -q 'uarcap_qfes.server_runner'; then
    log "v3 worker already running pid=$wpid"; touch "$MARK"; exit 0
  fi
fi
grep -q 'SCALES_K7_DONE' "$LEGACY_LOG" 2>/dev/null || { log "legacy k7 queue not finished; skip"; exit 0; }
if pgrep -f 'eval_textonly_original.py' >/dev/null 2>&1; then log "legacy GPU eval still running; skip"; exit 0; fi
mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
[ "${mem:-99999}" -le 5000 ] || { log "GPU memory ${mem} MiB busy; skip"; exit 0; }
sleep 30
if pgrep -f 'eval_textonly_original.py' >/dev/null 2>&1; then log "legacy eval reappeared; skip"; exit 0; fi
mem2=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
[ "${mem2:-99999}" -le 5000 ] || { log "GPU memory ${mem2} MiB busy on recheck; skip"; exit 0; }
for f in manifests/msrvtt_test2990.tsv manifests/msrvtt_untouched2690.tsv dev300_queries.txt research/original_paper_faithful_baseline/scripts/eval_textonly_original.py; do
  [ -e "$REPO/$f" ] || { log "missing repo preflight asset: $f"; exit 0; }
done
/home/bn/uarcap_v3_runtime/venv_preflight/bin/python /home/bn/uarcap_v3_runtime/scripts/audit_new_predictions.py >> "$LOG" 2>&1 || log "new prediction audit failed"
cd "$PKG"
systemctl --user reset-failed uarcap-v3-worker.service 2>/dev/null || true
systemd-run --user --collect --unit=uarcap-v3-worker --property=WorkingDirectory="$PKG"   --setenv=LD_LIBRARY_PATH="$RT/nvidia_580_178_libs"   /usr/bin/env bash "$PKG/scripts/run_task_worker.sh" "$RT" "$REPO" "$PY" 1 >> "$LOG" 2>&1
log "v3 worker launched via transient unit uarcap-v3-worker; venv=$PY"
bash scripts/install_watchdog_systemd.sh "$RT" "$REPO" "$PY" >> "$LOG" 2>&1 || log "watchdog install failed"
mkdir -p "$HOME/.config/systemd/user/uarcap-v3-watchdog.service.d"
cat > "$HOME/.config/systemd/user/uarcap-v3-watchdog.service.d/nvidia.conf" <<EOF2
[Service]
Environment=LD_LIBRARY_PATH=$RT/nvidia_580_178_libs
EOF2
systemctl --user daemon-reload >> "$LOG" 2>&1 || true
sleep 60
alive=0
if [ -f "$RT/worker.pid" ]; then
  wpid=$(cat "$RT/worker.pid" 2>/dev/null || echo 0)
  if [ "$wpid" -gt 0 ] && kill -0 "$wpid" 2>/dev/null; then alive=1; fi
fi
if [ "$alive" -eq 1 ]; then
  systemctl --user disable --now uarcap-v3-stage1-gpu-preflight.timer >> "$LOG" 2>&1 || true
  nohup bash "$RT/scripts/post_stage0_replay_audit.sh" > "$RT/logs/post_stage0_audit.log" 2>&1 &
  touch "$MARK"
  log "TAKEOVER_STARTED worker_alive=1"
else
  n=$(cat "$RT/TAKEOVER_RETRIES" 2>/dev/null || echo 0); n=$((n+1)); echo "$n" > "$RT/TAKEOVER_RETRIES"
  log "worker died within 60s (attempt $n)"
  if [ "$n" -ge 3 ]; then touch "$RT/TAKEOVER_FAILED"; systemctl --user disable --now uarcap-v3-stage1-gpu-preflight.timer >> "$LOG" 2>&1 || true; log "takeover failed 3 times; timer disabled"; fi
  exit 1
fi
