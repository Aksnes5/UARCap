#!/usr/bin/env bash
set -euo pipefail

RUNTIME_ROOT="${1:-/home/bn/uarcap_v3_runtime}"
REPO_ROOT="${2:-/home/bn/UARCap_v3_repo}"
PYTHON_BIN="${3:-/home/bn/anaconda3/envs/videollama2/bin/python}"
PUSH_GIT="${4:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export PYTHONPATH="${PKG_ROOT}/src:${PYTHONPATH:-}"
export HF_HOME="/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/hf_cache"
export TRANSFORMERS_CACHE="${HF_HOME}"
export TORCH_HOME="/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/torch_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "${RUNTIME_ROOT}/logs"

# P0-3 & P0-8: Refuse launch during active maintenance, rollback hold, or RESEARCH_HOLD
if [[ -f "${RUNTIME_ROOT}/MAINTENANCE_WINDOW.json" || -f "${RUNTIME_ROOT}/ROLLBACK_HOLD_ACTIVE.json" ]]; then
  echo "[V3.0] Maintenance or rollback hold active under ${RUNTIME_ROOT}. Refusing worker start."
  exit 0
fi

# P1-2 & P0-8: Exclusive project singleton lock prevents launching duplicate V3.0 workers.
# NOTE: server_runner.py ALSO acquires this exact lock internally, so direct python launches are protected too.
exec 8>"${RUNTIME_ROOT}/v3_worker_singleton.lock"
if ! flock -n 8; then
  echo "[V3.0] Another V3.0 worker is already active on ${RUNTIME_ROOT}. Exiting cleanly."
  exit 0
fi
# Release shell FD 8 right before exec? NO: keep FD 8 inherited OR close FD 8 so Python acquires flock cleanly!
# Since server_runner.py acquires flock on v3_worker_singleton.lock on startup, close FD 8 via python or keep FD 8:
# Wait: on Linux flock is per-open-file-description! If shell holds FD 8 open across exec AND Python opens a NEW FD
# on the same file, Python's flock(LOCK_EX|LOCK_NB) would see FD 8's lock and exit 0!
# Therefore check-lock here via non-blocking probe, then let server_runner.py acquire & hold the lock exclusively!
flock -u 8
exec 8>&-

# Do NOT write worker.pid from shell before Python acquires singleton lock (prevents PID clobbering!).
touch "${RUNTIME_ROOT}/v3_runner.lock"

PUSH_FLAG=""
if [[ "${PUSH_GIT}" == "1" ]]; then
  PUSH_FLAG="--push-to-git"
fi

# Note: exec replaces bash so worker.pid is the exact python server_runner PID (ownership-verifiable by watchdog!)
exec "${PYTHON_BIN}" -m uarcap_qfes.server_runner \
  --runtime-root "${RUNTIME_ROOT}" \
  --repo-root "${REPO_ROOT}" \
  --mode server \
  ${PUSH_FLAG}
