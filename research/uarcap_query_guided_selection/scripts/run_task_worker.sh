#!/usr/bin/env bash
set -euo pipefail

RUNTIME_ROOT="${1:-/home/bn/uarcap_v3_runtime}"
REPO_ROOT="${2:-/home/bn/UARCap_v3_repo}"
PYTHON_BIN="${3:-/home/bn/anaconda3/envs/videollama2/bin/python}"
PUSH_GIT="${4:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
GPU_LOCK="/home/bn/videoufo_research/gpu.lock"

export PYTHONPATH="${PKG_ROOT}/src:${PYTHONPATH:-}"
export HF_HOME="/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/hf_cache"
export TRANSFORMERS_CACHE="${HF_HOME}"
export TORCH_HOME="/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/torch_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "${RUNTIME_ROOT}/logs"
echo "$$" > "${RUNTIME_ROOT}/worker.pid"
touch "${RUNTIME_ROOT}/v3_runner.lock"

PUSH_FLAG=""
if [[ "${PUSH_GIT}" == "1" ]]; then
  PUSH_FLAG="--push-to-git"
fi

# Respect existing shared GPU lock cleanly without forcingkill of unrelated research jobs
if [[ -e "${GPU_LOCK}" ]]; then
  exec 9>"${GPU_LOCK}"
  "${PYTHON_BIN}" -c "import json,time,os; from pathlib import Path; Path('${RUNTIME_ROOT}/HEARTBEAT.json').write_text(json.dumps({'epoch':time.time(),'pid':os.getpid(),'worker_activity':'WAITING_GPU_LOCK'}))"
  flock -w 7200 9 || { echo "[V3.0] Timed out waiting on ${GPU_LOCK}"; exit 2; }
fi

"${PYTHON_BIN}" -m uarcap_qfes.server_runner \
  --runtime-root "${RUNTIME_ROOT}" \
  --repo-root "${REPO_ROOT}" \
  --mode server \
  ${PUSH_FLAG}

rm -f "${RUNTIME_ROOT}/v3_runner.lock"
