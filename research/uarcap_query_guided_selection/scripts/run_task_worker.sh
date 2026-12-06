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

# P1-2: Exclusive project singleton lock prevents launching duplicate V3.0 workers.
# Shared GPU lock (/home/bn/videoufo_research/gpu.lock) is acquired UNCONDITIONALLY at TASK LEVEL
# inside uarcap_qfes.server_runner ONLY for GPU tasks (never blocking GPU during CPU stats/Git!).
exec 8>"${RUNTIME_ROOT}/v3_worker_singleton.lock"
if ! flock -n 8; then
  echo "[V3.0] Another V3.0 worker is already active on ${RUNTIME_ROOT}. Exiting cleanly."
  exit 0
fi

echo "$$" > "${RUNTIME_ROOT}/worker.pid"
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
