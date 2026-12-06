#!/usr/bin/env bash
set -euo pipefail
RT=/home/bn/uarcap_v3_runtime
REC="$RT/preflight/PREFLIGHT_RECEIPT.json"
LOG="$RT/logs/gpu_preflight_when_free.log"
MARK="$RT/preflight/FULL_GPU_PREFLIGHT_DONE"
[ -f "$MARK" ] && { echo "$(date -u +%FT%TZ) already done" >> "$LOG"; exit 0; }
# wait for legacy queue to have finished its last known k=7 batch and for GPU to be idle
if ! grep -q 'SCALES_K7_DONE' "$RT/../uarcap_original_baseline_runtime/logs/queue_scales_k7.log" 2>/dev/null; then
  echo "$(date -u +%FT%TZ) legacy k7 queue not finished; skip" >> "$LOG"; exit 0
fi
if pgrep -f 'eval_textonly_original.py' >/dev/null 2>&1; then
  echo "$(date -u +%FT%TZ) GPU eval still running; skip" >> "$LOG"; exit 0
fi
mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [ "${mem:-99999}" -gt 5000 ]; then echo "$(date -u +%FT%TZ) GPU memory ${mem}MiB busy; skip" >> "$LOG"; exit 0; fi
cd /home/bn/UARCap_v3_repo/research/uarcap_query_guided_selection
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}" HF_HOME=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/hf_cache TRANSFORMERS_CACHE=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/hf_cache TORCH_HOME=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/torch_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
flock /home/bn/videoufo_research/gpu.lock /home/bn/uarcap_v3_runtime/venv_preflight/bin/python scripts/server_preflight.py --mode server --repo-root /home/bn/uarcap_v3_preflight_root --out "$REC" >> "$LOG" 2>&1 && touch "$MARK" || echo "$(date -u +%FT%TZ) preflight exit nonzero" >> "$LOG"
