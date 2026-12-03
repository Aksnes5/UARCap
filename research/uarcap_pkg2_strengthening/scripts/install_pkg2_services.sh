#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT_DIR="${HOME}/.config/systemd/user"
mkdir -p "$UNIT_DIR"
cp "$ROOT/services/uarcap-pkg2-runner.service" "$UNIT_DIR/"
cp "$ROOT/services/uarcap-pkg2-watchdog.service" "$UNIT_DIR/"
cp "$ROOT/services/uarcap-pkg2-watchdog.timer" "$UNIT_DIR/"
systemctl --user daemon-reload
systemctl --user enable --now uarcap-pkg2-watchdog.timer
systemctl --user status uarcap-pkg2-watchdog.timer --no-pager || true
