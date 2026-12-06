#!/usr/bin/env bash
# One-click Ubuntu server launcher for UARCap 120-168h Unattended Controlled Research.
# Usage: bash research/uarcap_120h_controlled_research/scripts/start_120h_research.sh [RUNTIME_ROOT]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PKG_DIR/../.." && pwd)"
RUNTIME_ROOT="${1:-/home/bn/uarcap_120h_runtime}"
PY_BIN="${UARCAP_PYTHON:-/home/bn/anaconda3/envs/videollama2/bin/python}"
GPU_LOCK="${UARCAP_GPU_LOCK:-/home/bn/videoufo_research/gpu.lock}"

mkdir -p "$RUNTIME_ROOT/logs" "$RUNTIME_ROOT/state" "$RUNTIME_ROOT/watchdog" "$RUNTIME_ROOT/delivery"

export PYTHONPATH="$PKG_DIR/src:${PYTHONPATH:-}"
export HF_HOME=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/hf_cache
export TRANSFORMERS_CACHE="$HF_HOME"
export TORCH_HOME=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/torch_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "[start_120h_research] UTC=$(date -u +%FT%TZ) REPO_ROOT=$REPO_ROOT RUNTIME_ROOT=$RUNTIME_ROOT"

# 1. Install 30-minute unattended systemd user timer (with automatic cron fallback)
bash "$SCRIPT_DIR/install_watchdog_systemd.sh" "$REPO_ROOT" "$RUNTIME_ROOT" "$PY_BIN" || \
  echo "[start_120h_research] WARN: watchdog timer install returned non-zero; check logs."

# 2. Prevent duplicate orchestrator launch via non-blocking orchestrator lock
ORCH_LOCK="$RUNTIME_ROOT/state/orchestrator.lock"
exec 8>"$ORCH_LOCK"
if ! flock -n 8; then
  echo "[start_120h_research] Orchestrator already running (lock held: $ORCH_LOCK). Exiting cleanly."
  exit 0
fi

# 3. Acquire shared GPU lock when executing server_runner (waits politely up to 7200s for any other lab job)
echo "[start_120h_research] Launching autonomous DAG server_runner under shared GPU lock ($GPU_LOCK)..."
exec 9>"$GPU_LOCK"
flock -w 7200 9

"$PY_BIN" -u -m uarcap_120h.server_runner \
  --repo-root "$REPO_ROOT" \
  --runtime-root "$RUNTIME_ROOT" \
  >> "$RUNTIME_ROOT/logs/orchestrator_master.log" 2>&1
