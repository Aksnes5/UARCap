#!/usr/bin/env bash
set -euo pipefail

EXT_ROOT="/home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension"
SVC_DIR="${HOME}/.config/systemd/user"
mkdir -p "${SVC_DIR}"

# Mutual exclusion guard: refuse to start Full Extension if E1-only service is active
if systemctl --user is-active --quiet uarcap-direction-d-e1-runner.service 2>/dev/null; then
  echo "ERROR: uarcap-direction-d-e1-runner.service is currently active. Stop/wait for E1-only before launching Full Extension." >&2
  exit 5
fi

chmod +x "${EXT_ROOT}/scripts/run_e1_two_27b_queue.sh" "${EXT_ROOT}/scripts/run_full_extension_queue.sh"
cp "${EXT_ROOT}/services/uarcap-direction-d-ext-runner.service" "${SVC_DIR}/"
cp "${EXT_ROOT}/services/uarcap-direction-d-ext-watchdog.service" "${SVC_DIR}/"
cp "${EXT_ROOT}/services/uarcap-direction-d-ext-watchdog.timer" "${SVC_DIR}/"

systemctl --user daemon-reload
systemctl --user enable --now uarcap-direction-d-ext-watchdog.timer
systemctl --user start uarcap-direction-d-ext-runner.service
systemctl --user status uarcap-direction-d-ext-runner.service --no-pager || true
