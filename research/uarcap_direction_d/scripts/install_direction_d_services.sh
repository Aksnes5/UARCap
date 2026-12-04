#!/usr/bin/env bash
set -euo pipefail
PKG_ROOT="${PKG_ROOT:-/home/bn/uarcap_direction_d_deploy/research/uarcap_direction_d}"
mkdir -p "${HOME}/.config/systemd/user"
cp "${PKG_ROOT}/services/uarcap-direction-d-runner.service" "${HOME}/.config/systemd/user/"
cp "${PKG_ROOT}/services/uarcap-direction-d-watchdog.service" "${HOME}/.config/systemd/user/"
cp "${PKG_ROOT}/services/uarcap-direction-d-watchdog.timer" "${HOME}/.config/systemd/user/"
systemctl --user daemon-reload
echo "Installed user-level systemd units (not started automatically; start with systemctl --user enable --now uarcap-direction-d-watchdog.timer uarcap-direction-d-runner.service)."
