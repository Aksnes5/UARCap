#!/usr/bin/env bash
# Install 30-minute systemd user timer (with cron fallback) for UARCap 120h unattended patrol.
# Does NOT modify Ubuntu networking, remote desktop, or any other research project.
set -euo pipefail

REPO_ROOT="${1:-/home/bn/UARCap_120h_repo}"
RUNTIME_ROOT="${2:-/home/bn/uarcap_120h_runtime}"
PY_BIN="${3:-/home/bn/anaconda3/envs/videollama2/bin/python}"

SCRIPT_DIR="$REPO_ROOT/research/uarcap_120h_controlled_research/scripts"
PATROL_SH="$SCRIPT_DIR/watchdog_patrol.sh"
chmod +x "$PATROL_SH" "$SCRIPT_DIR/start_120h_research.sh" "$SCRIPT_DIR/run_task_worker.sh" "$SCRIPT_DIR/stage_git_deliver.sh"

UNIT_DIR="${HOME}/.config/systemd/user"
if command -v systemctl >/dev/null 2>&1 && systemctl --user status >/dev/null 2>&1; then
  mkdir -p "$UNIT_DIR"
  cat > "$UNIT_DIR/uarcap-120h-watchdog.service" <<EOF
[Unit]
Description=UARCap 120h Controlled Research 30-Min Unattended Watchdog Patrol

[Service]
Type=oneshot
Environment=UARCAP_PYTHON=$PY_BIN
ExecStart=/usr/bin/env bash $PATROL_SH $REPO_ROOT $RUNTIME_ROOT
EOF

  cat > "$UNIT_DIR/uarcap-120h-watchdog.timer" <<EOF
[Unit]
Description=Run UARCap 120h Watchdog Patrol every 30 minutes

[Timer]
OnBootSec=5min
OnUnitActiveSec=30min
AccuracySec=1min
Persistent=true

[Install]
WantedBy=timers.target
EOF

  systemctl --user daemon-reload
  systemctl --user enable --now uarcap-120h-watchdog.timer
  echo "[install_watchdog_systemd] Installed and enabled systemd --user timer uarcap-120h-watchdog.timer"
else
  echo "[install_watchdog_systemd] systemd --user unavailable; installing user crontab 30-min entry..."
  CRON_LINE="*/30 * * * * UARCAP_PYTHON=$PY_BIN /usr/bin/env bash $PATROL_SH $REPO_ROOT $RUNTIME_ROOT >> $RUNTIME_ROOT/watchdog/cron_patrol.log 2>&1"
  (crontab -l 2>/dev/null | grep -v "uarcap_120h_controlled_research/scripts/watchdog_patrol.sh" || true; echo "$CRON_LINE") | crontab -
  echo "[install_watchdog_systemd] Installed 30-min crontab patrol entry."
fi
