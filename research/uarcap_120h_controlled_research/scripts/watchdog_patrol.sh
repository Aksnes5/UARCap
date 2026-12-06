#!/usr/bin/env bash
# Systemd / cron 30-minute patrol entrypoint.
set -euo pipefail

REPO_ROOT="${1:-/home/bn/UARCap_120h_repo}"
RUNTIME_ROOT="${2:-/home/bn/uarcap_120h_runtime}"
PKG_DIR="$REPO_ROOT/research/uarcap_120h_controlled_research"
PY_BIN="${UARCAP_PYTHON:-/home/bn/anaconda3/envs/videollama2/bin/python}"

export PYTHONPATH="$PKG_DIR/src:${PYTHONPATH:-}"
exec "$PY_BIN" -m uarcap_120h.watchdog \
  --runtime-root "$RUNTIME_ROOT" \
  --restart-script "$PKG_DIR/scripts/start_120h_research.sh" \
  --max-restarts 12
