#!/usr/bin/env bash
# Standalone GPU-locked single task worker helper (for targeted manual recovery or diagnostics).
# Usage: bash run_task_worker.sh <module_cmd...>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PY_BIN="${UARCAP_PYTHON:-/home/bn/anaconda3/envs/videollama2/bin/python}"
GPU_LOCK="${UARCAP_GPU_LOCK:-/home/bn/videoufo_research/gpu.lock}"

export PYTHONPATH="$PKG_DIR/src:${PYTHONPATH:-}"
export HF_HOME=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/hf_cache
export TRANSFORMERS_CACHE="$HF_HOME"
export TORCH_HOME=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/torch_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

exec 9>"$GPU_LOCK"
flock -w 7200 9
exec "$PY_BIN" -u "$@"
