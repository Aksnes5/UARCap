#!/usr/bin/env bash
set -euo pipefail

EXT_ROOT="${EXT_ROOT:-/home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension}"
UNIT_DIR="${HOME}/.config/systemd/user"
mkdir -p "${UNIT_DIR}"

# Mutual exclusion guard: refuse to start E1-only if Full Extension service is active
if systemctl --user is-active --quiet uarcap-direction-d-ext-runner.service 2>/dev/null; then
  echo "ERROR: uarcap-direction-d-ext-runner.service is currently active. Do not run E1-only concurrently." >&2
  exit 5
fi

chmod +x "${EXT_ROOT}/scripts/run_e1_two_27b_queue.sh"
cp "${EXT_ROOT}/services/uarcap-direction-d-e1-runner.service" "${UNIT_DIR}/"
cp "${EXT_ROOT}/services/uarcap-direction-d-e1-watchdog.service" "${UNIT_DIR}/"
cp "${EXT_ROOT}/services/uarcap-direction-d-e1-watchdog.timer" "${UNIT_DIR}/"
systemctl --user daemon-reload
echo "Installed E1 user units cleanly (original Direction D units untouched)."
