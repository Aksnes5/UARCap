#!/usr/bin/env bash
set -euo pipefail

EXT_ROOT="/home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension"
SVC_DIR="${HOME}/.config/systemd/user"
mkdir -p "${SVC_DIR}"

# Mutual exclusion guard: refuse to start recovery if full runner or E1-only runner is active
for svc in uarcap-direction-d-ext-runner.service uarcap-direction-d-e1-runner.service; do
  if systemctl --user is-active --quiet "${svc}" 2>/dev/null; then
    echo "ERROR: ${svc} is currently active. Stop/wait for it before launching E1 recovery." >&2
    exit 5
  fi
done

chmod +x "${EXT_ROOT}/scripts/run_e1_recovery_and_finalize.sh"
cp "${EXT_ROOT}/services/uarcap-direction-d-ext-recovery.service" "${SVC_DIR}/"
# Point the shared 30-min watchdog unit at the recovery service cleanly
cp "${EXT_ROOT}/services/uarcap-direction-d-ext-recovery-watchdog.service" "${SVC_DIR}/uarcap-direction-d-ext-watchdog.service"
cp "${EXT_ROOT}/services/uarcap-direction-d-ext-watchdog.timer" "${SVC_DIR}/"

systemctl --user daemon-reload
systemctl --user enable --now uarcap-direction-d-ext-watchdog.timer
systemctl --user start uarcap-direction-d-ext-recovery.service
systemctl --user status uarcap-direction-d-ext-recovery.service --no-pager || true
