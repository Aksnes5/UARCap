#!/usr/bin/env bash
# User-level systemd installer & health checker for UARCap V3 Clean on BN server.
#
# Safety boundaries:
#   - User-level systemd ONLY (~/.config/systemd/user/); ZERO root/sudo changes.
#   - NEVER modifies network, SSH, ToDesk, Sunlogin, Wi-Fi watchdog, or Legal RAG.
#   - Checks legacy uarcap-v3-* services to avoid duplicate GPU scheduling, WITHOUT
#     deleting or modifying legacy /home/bn/uarcap_q2_runtime/v3/ state or logs.
#   - Does NOT auto-start formal GPU runs unless `--start-after-smoke` is explicitly passed.
#
# Usage:
#   bash install_v3_clean_services.sh --check-only
#   bash install_v3_clean_services.sh --install-only
#   bash install_v3_clean_services.sh --start-after-smoke
set -euo pipefail

ACTION="check-only"
DEPLOY_DIR="/home/bn/uarcap_q2_v3_clean_deploy"
RUNTIME_ROOT="/home/bn/uarcap_q2_runtime/v3_clean"
UNIT_DIR="${HOME}/.config/systemd/user"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-only) ACTION="check-only"; shift ;;
    --install-only) ACTION="install-only"; shift ;;
    --start-after-smoke) ACTION="start-after-smoke"; shift ;;
    --deploy-dir) DEPLOY_DIR="$2"; shift 2 ;;
    --runtime-root) RUNTIME_ROOT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

SRC_SERVICES="${DEPLOY_DIR}/research/uarcap_q2_experiments/v3_clean/services"

echo "=== [V3_CLEAN SERVICES] ACTION=${ACTION} ==="
echo "User Linger status:"
loginctl show-user "${USER}" -p Linger 2>/dev/null || echo "loginctl unavailable"

echo "Checking legacy V3 user services (read-only inspection to avoid duplicate scheduling):"
for legacy_u in uarcap-v3-runner.service uarcap-v3-maintenance.timer uarcap-v3-postfull.service; do
  st="$(systemctl --user is-active "${legacy_u}" 2>/dev/null || true)"
  echo "  ${legacy_u}: ${st:-inactive}"
  if [[ "${st}" == "active" && "${ACTION}" == "start-after-smoke" ]]; then
    echo "ERROR: Legacy ${legacy_u} is still ACTIVE. Stop/disable legacy V3 scheduler first (without deleting legacy files) to avoid duplicate GPU scheduling!" >&2
    exit 4
  fi
done

echo "Checking GPU shared lock & Legal RAG coexistence (non-intrusive):"
ls -la /home/bn/videoufo_research/gpu.lock 2>/dev/null || echo "  gpu.lock not currently held"
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null || true

if [[ "${ACTION}" == "check-only" ]]; then
  echo "Checking existing v3_clean units:"
  for u in uarcap-v3-clean-runner.service uarcap-v3-clean-maintenance.service uarcap-v3-clean-maintenance.timer; do
    echo "  ${u}: $(systemctl --user is-active "${u}" 2>/dev/null || echo inactive)"
  done
  exit 0
fi

mkdir -p "${UNIT_DIR}" "${RUNTIME_ROOT}/state" "${RUNTIME_ROOT}/logs" "${RUNTIME_ROOT}/outputs" "${RUNTIME_ROOT}/gates"

EXPECTED_SOURCE_SHA="$(git -C "${DEPLOY_DIR}" rev-parse HEAD)"
EXPECTED_MANIFEST_SHA="de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40"
for u in uarcap-v3-clean-runner.service uarcap-v3-clean-maintenance.service uarcap-v3-clean-maintenance.timer; do
  sed "s|/home/bn/uarcap_q2_v3_clean_deploy|${DEPLOY_DIR}|g; s|/home/bn/uarcap_q2_runtime/v3_clean|${RUNTIME_ROOT}|g; s|__EXPECTED_SOURCE_SHA__|${EXPECTED_SOURCE_SHA}|g; s|__EXPECTED_MANIFEST_SHA__|${EXPECTED_MANIFEST_SHA}|g" \
    "${SRC_SERVICES}/${u}" > "${UNIT_DIR}/${u}"
done

systemctl --user daemon-reload
systemctl --user enable uarcap-v3-clean-maintenance.timer
echo "Installed user units in ${UNIT_DIR} and enabled uarcap-v3-clean-maintenance.timer (not started yet)."

if [[ "${ACTION}" == "start-after-smoke" ]]; then
  # Verify both real-model smoke technical gates passed BEFORE starting unattended runner!
  for gate in "${RUNTIME_ROOT}/outputs/smoke_qwen_30/SMOKE_SENSITIVITY_GATE.json" "${RUNTIME_ROOT}/outputs/smoke_videollama_30/SMOKE_SENSITIVITY_GATE.json"; do
    if [[ ! -f "${gate}" ]] || ! grep -q '"gate_status": "PASS"' "${gate}"; then
      echo "ERROR: Required technical smoke gate not PASSED: ${gate}. Run --mode smoke first!" >&2
      exit 3
    fi
  done
  systemctl --user enable --now uarcap-v3-clean-runner.service
  systemctl --user start uarcap-v3-clean-maintenance.timer
  echo "Started uarcap-v3-clean-runner.service and uarcap-v3-clean-maintenance.timer."
  systemctl --user list-timers uarcap-v3-clean-maintenance.timer --no-pager || true
fi
