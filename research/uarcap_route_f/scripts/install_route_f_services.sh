#!/usr/bin/env bash
# User-level systemd service & 30-minute watchdog installer for UARCap Route F on BN server.
#
# Safety boundaries:
#   - User-level systemd (~/.config/systemd/user/) ONLY; ZERO root/sudo changes.
#   - NEVER touches network, Wi-Fi watchdog, SSH, ToDesk, Sunlogin, Legal RAG, or V3/V4 services.
#   - Refuses to start formal runner unless PREFLIGHT + PILOT_GATE + AUTHOR_FORMAL_APPROVAL all PASS.
#
# Usage:
#   bash scripts/install_route_f_services.sh --check-only
#   bash scripts/install_route_f_services.sh --install-only
#   bash scripts/install_route_f_services.sh --start-formal
set -euo pipefail

ACTION="check-only"
DEPLOY_DIR="${ROUTE_F_DEPLOY_DIR:-/home/bn/uarcap_route_f_deploy}"
RUNTIME_ROOT="${ROUTE_F_RUNTIME_ROOT:-/home/bn/uarcap_route_f_runtime}"
PYTHON_BIN="${ROUTE_F_PYTHON:-/home/bn/anaconda3/envs/videollama2/bin/python}"
UNIT_DIR="${HOME}/.config/systemd/user"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-only) ACTION="check-only"; shift ;;
    --install-only) ACTION="install-only"; shift ;;
    --start-formal) ACTION="start-formal"; shift ;;
    --deploy-dir) DEPLOY_DIR="$2"; shift 2 ;;
    --runtime-root) RUNTIME_ROOT="$2"; shift 2 ;;
    --python-bin) PYTHON_BIN="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

SRC_SERVICES="${DEPLOY_DIR}/research/uarcap_route_f/services"

echo "=== [ROUTE F SYSTEMD] ACTION=${ACTION} ==="
loginctl show-user "${USER}" -p Linger 2>/dev/null || echo "loginctl unavailable"

echo "Checking active UARCap user services (read-only):"
for u in uarcap-v3-clean-runner.service uarcap-route-f-runner.service uarcap-route-f-watchdog.timer; do
  echo "  ${u}: $(systemctl --user is-active "${u}" 2>/dev/null || echo inactive)"
done

if [[ "${ACTION}" == "check-only" ]]; then
  exit 0
fi

mkdir -p "${UNIT_DIR}" "${RUNTIME_ROOT}/gates" "${RUNTIME_ROOT}/pilot" "${RUNTIME_ROOT}/formal" "${RUNTIME_ROOT}/watchdog" "${RUNTIME_ROOT}/logs"

for u in uarcap-route-f-runner.service uarcap-route-f-watchdog.service uarcap-route-f-watchdog.timer; do
  sed \
    -e "s|__DEPLOY_DIR__|${DEPLOY_DIR}|g" \
    -e "s|__RUNTIME_ROOT__|${RUNTIME_ROOT}|g" \
    -e "s|__PYTHON_BIN__|${PYTHON_BIN}|g" \
    "${SRC_SERVICES}/${u}" > "${UNIT_DIR}/${u}"
done

systemctl --user daemon-reload
systemctl --user enable uarcap-route-f-watchdog.timer
echo "Installed user units in ${UNIT_DIR}. Watchdog timer enabled (30-min cadence), runner NOT started."

if [[ "${ACTION}" == "start-formal" ]]; then
  for req in \
    "${RUNTIME_ROOT}/gates/PREFLIGHT_RECEIPT.json" \
    "${RUNTIME_ROOT}/pilot/PILOT_GATE_RECEIPT.json" \
    "${RUNTIME_ROOT}/gates/AUTHOR_FORMAL_APPROVAL.json"; do
    if [[ ! -f "${req}" ]]; then
      echo "ERROR: Refusing to start formal runner; missing ${req}" >&2
      exit 4
    fi
  done
  if ! grep -q '"status": "PASS"' "${RUNTIME_ROOT}/gates/PREFLIGHT_RECEIPT.json"; then
    echo "ERROR: Preflight is not PASS." >&2
    exit 4
  fi
  if ! grep -q '"gate_status": "PASS"' "${RUNTIME_ROOT}/pilot/PILOT_GATE_RECEIPT.json"; then
    echo "ERROR: Pilot gate is not PASS." >&2
    exit 3
  fi
  systemctl --user enable --now uarcap-route-f-runner.service
  systemctl --user start uarcap-route-f-watchdog.timer
  echo "Started uarcap-route-f-runner.service and uarcap-route-f-watchdog.timer."
  systemctl --user list-timers uarcap-route-f-watchdog.timer --no-pager || true
fi
