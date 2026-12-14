#!/usr/bin/env bash
# Install and VERIFY UARCap V2 user systemd worker, watchdog service, 120s timer, and linger.
# Never touches legacy V3 systemd units, SSH, ToDesk, Sunlogin, or /home/bn/videoufo_research/gpu.lock.
set -euo pipefail

RUNTIME_DIR="${1:-$HOME/videoufo_research/next_method_v2_runs/v2_20261215}"
REPO_ROOT="${2:-$HOME/videoufo_research/next_method_v2_workspace/repo}"
PYTHON_BIN="${3:-/home/bn/anaconda3/envs/videollama2/bin/python}"
COCOEVAL_DIR="${4:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SYSTEMD_DIR="${HOME}/.config/systemd/user"
mkdir -p "${SYSTEMD_DIR}" "${RUNTIME_DIR}/logs"

# 1. Generate certified service environment script (restoring uarcap_v2, uarcap_next, uarcap_qfes, pycocoevalcap)
"${PYTHON_BIN}" - <<PY
import sys
sys.path.insert(0, "${REPO_ROOT}/research/uarcap_next_method_v2/src")
from uarcap_v2.watchdog.v2_watchdog import render_v2_certified_env_script
p = render_v2_certified_env_script(
    "${RUNTIME_DIR}/v2_service_env.sh",
    repo_root="${REPO_ROOT}",
    python_bin="${PYTHON_BIN}",
    cocoeval_dir="${COCOEVAL_DIR}" or None,
)
print(f"[V2_SYSTEMD] Wrote certified env script: {p}")
PY

# 2. Materialize user systemd unit files with bound paths
cat > "${SYSTEMD_DIR}/uarcap-next-method-v2-worker.service" <<EOF
[Unit]
Description=UARCap Next-Method V2 (24-36h Autonomous Research GPU Worker)
After=network-online.target

[Service]
Type=simple
WorkingDirectory=${REPO_ROOT}
ExecStart=/usr/bin/env bash -lc 'source "${RUNTIME_DIR}/v2_service_env.sh" && exec "\${UARCAP_V2_PYTHON}" "${REPO_ROOT}/research/uarcap_next_method_v2/scripts/run_v2_overnight_worker.py" --runtime-dir "${RUNTIME_DIR}" --runtime-config "${RUNTIME_DIR}/SERVER_RUNTIME_CONFIG.json" --max-gpu-hours 36.0'
Restart=no
StandardOutput=append:${RUNTIME_DIR}/logs/v2_worker.log
StandardError=append:${RUNTIME_DIR}/logs/v2_worker.log

[Install]
WantedBy=default.target
EOF

cat > "${SYSTEMD_DIR}/uarcap-next-method-v2-watchdog.service" <<EOF
[Unit]
Description=UARCap Next-Method V2 Zero-Token Watchdog Patrol & Whitelist Self-Healer

[Service]
Type=oneshot
ExecStart=/usr/bin/env bash ${REPO_ROOT}/research/uarcap_next_method_v2/scripts/v2_watchdog_patrol.sh ${RUNTIME_DIR} ${REPO_ROOT} ${PYTHON_BIN}
StandardOutput=append:${RUNTIME_DIR}/logs/v2_watchdog.log
StandardError=append:${RUNTIME_DIR}/logs/v2_watchdog.log
EOF

cp "${SCRIPT_DIR}/uarcap-next-method-v2-watchdog.timer" "${SYSTEMD_DIR}/uarcap-next-method-v2-watchdog.timer"

# 3. Reload systemd and enable 120s watchdog timer
systemctl --user daemon-reload
systemctl --user enable --now uarcap-next-method-v2-watchdog.timer

# 4. Verify linger & active timer (explicitly record status rather than assuming!)
LINGER_STATE="$(loginctl show-user "${USER}" -p Linger --value 2>/dev/null || echo UNKNOWN)"
TIMER_ACTIVE="$(systemctl --user is-active uarcap-next-method-v2-watchdog.timer 2>/dev/null || echo INACTIVE)"
echo "[V2_SYSTEMD] user=${USER} linger=${LINGER_STATE} timer_active=${TIMER_ACTIVE}"
if [[ "${LINGER_STATE}" != "yes" ]]; then
  echo "[V2_SYSTEMD][WARN] loginctl linger is '${LINGER_STATE}'. Run 'loginctl enable-linger ${USER}' if reboot persistence is required."
fi
if [[ "${TIMER_ACTIVE}" != "active" ]]; then
  echo "[V2_SYSTEMD][ERROR] uarcap-next-method-v2-watchdog.timer is NOT active!" >&2
  exit 2
fi
echo "[V2_SYSTEMD] Verification PASSED: worker unit installed, 120s watchdog timer ACTIVE."
