#!/usr/bin/env bash
# One-Click Server Deployment Entrypoint for UARCap Next-Method V2 (24-36h Autonomous + Watchdog).
# Never touches legacy V3 queues, SSH/ToDesk/Sunlogin, or /home/bn/videoufo_research/gpu.lock.
set -euo pipefail

RUNTIME_DIR="${1:-$HOME/videoufo_research/next_method_v2_runs/v2_20261215}"
REPO_ROOT="${2:-$HOME/videoufo_research/next_method_v2_workspace/repo}"
PYTHON_BIN="${3:-/home/bn/anaconda3/envs/videollama2/bin/python}"
COCOEVAL_DIR="${4:-}"

V2_DIR="${REPO_ROOT}/research/uarcap_next_method_v2"
mkdir -p "${RUNTIME_DIR}/logs"

echo "[V2_DEPLOY] Step 1/5: Verifying LF-normalized SHA256SUMS.txt..."
"${PYTHON_BIN}" - <<PY
import hashlib, pathlib
root = pathlib.Path("${V2_DIR}")
for line in (root / "SHA256SUMS.txt").read_text().splitlines():
    if not line.strip(): continue
    exp, rel = line.split("  ", 1)
    got = hashlib.sha256((root / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert got == exp, f"SHA MISMATCH {rel}: {got} != {exp}"
print("[V2_DEPLOY] SHA256SUMS verified OK.")
PY

echo "[V2_DEPLOY] Step 2/5: Running V2 offline unit test suite..."
"${PYTHON_BIN}" -m pytest -q "${V2_DIR}/tests"

echo "[V2_DEPLOY] Step 3/5: Installing systemd worker, watchdog service & 120s timer..."
bash "${V2_DIR}/systemd/install_v2_systemd_and_verify_linger.sh" \
  "${RUNTIME_DIR}" "${REPO_ROOT}" "${PYTHON_BIN}" "${COCOEVAL_DIR}"

echo "[V2_DEPLOY] Step 4/5: Executing 13-step real-environment end-to-end acceptance in isolated sandbox..."
source "${RUNTIME_DIR}/v2_service_env.sh"
"${PYTHON_BIN}" "${V2_DIR}/scripts/run_v2_env_acceptance.py" \
  --output-dir "${RUNTIME_DIR}/env_acceptance" \
  --runtime-config "${RUNTIME_DIR}/SERVER_RUNTIME_CONFIG.json"

echo "[V2_DEPLOY] Step 5/5: Starting detached uarcap-next-method-v2-worker.service..."
systemctl --user reset-failed uarcap-next-method-v2-worker.service 2>/dev/null || true
systemctl --user start uarcap-next-method-v2-worker.service
systemctl --user status uarcap-next-method-v2-worker.service --no-pager || true
echo "[V2_DEPLOY] DONE. Monitor V2_HEARTBEAT.json and V2_WATCHDOG_LATEST.json under ${RUNTIME_DIR}."
