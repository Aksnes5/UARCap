#!/usr/bin/env bash
set -euo pipefail
EXT_ROOT="${EXT_ROOT:-/home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension}"
UNIT_DIR="${HOME}/.config/systemd/user"
mkdir -p "${UNIT_DIR}"
cp "${EXT_ROOT}/services/uarcap-direction-d-e1-runner.service" "${UNIT_DIR}/"
cp "${EXT_ROOT}/services/uarcap-direction-d-e1-watchdog.service" "${UNIT_DIR}/"
cp "${EXT_ROOT}/services/uarcap-direction-d-e1-watchdog.timer" "${UNIT_DIR}/"
systemctl --user daemon-reload
echo "Installed E1 user units cleanly (original Direction D units untouched)."
