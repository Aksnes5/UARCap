#!/usr/bin/env bash
set -euo pipefail

RUNTIME_ROOT="${1:-/home/bn/uarcap_v3_runtime}"
REPO_ROOT="${2:-/home/bn/UARCap_v3_repo}"
PYTHON_BIN="${3:-/home/bn/anaconda3/envs/videollama2/bin/python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SYSTEMD_DIR="${HOME}/.config/systemd/user"
mkdir -p "${SYSTEMD_DIR}"

cat > "${SYSTEMD_DIR}/uarcap-v3-watchdog.service" <<EOF
[Unit]
Description=UARCap V3.0 Autonomous Research Watchdog Patrol

[Service]
Type=oneshot
ExecStart=/usr/bin/env bash ${SCRIPT_DIR}/watchdog_patrol.sh ${RUNTIME_ROOT} ${REPO_ROOT} ${PYTHON_BIN}
EOF

cat > "${SYSTEMD_DIR}/uarcap-v3-watchdog.timer" <<EOF
[Unit]
Description=UARCap V3.0 30-Minute Watchdog Timer

[Timer]
OnBootSec=5min
OnUnitActiveSec=30min
Unit=uarcap-v3-watchdog.service

[Install]
WantedBy=timers.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now uarcap-v3-watchdog.timer
echo "[V3.0] Installed and activated uarcap-v3-watchdog.timer (30-min cadence)."
