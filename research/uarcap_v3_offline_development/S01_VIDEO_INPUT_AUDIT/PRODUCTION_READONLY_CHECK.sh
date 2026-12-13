#!/usr/bin/env bash
# ==============================================================================
# UARCap V3 S01 Production Read-Only Video Input Integrity Check
# ==============================================================================
# STRICT SAFETY GUARANTEES:
# - Strictly READ-ONLY on all production directories, YAML/TSV files, and repos.
# - NEVER loads GPU models, NEVER imports torch/CUDA, NEVER runs inference.
# - NEVER stops, restarts, or signals running GPU Worker (e.g. PID 2210664).
# - NEVER copies giant TSV/video files.
# - NEVER reads or prints secrets, tokens, or credentials.
# - NEVER auto-applies candidate code patches to production.
# - Writes compact JSON summary ONLY into OUT_DIR (default: /tmp/s01_readonly_audit_*).
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOL_PY="${SCRIPT_DIR}/FRAME_INVENTORY_TOOL.py"

OUT_DIR="${1:-/tmp/uarcap_s01_readonly_audit_$(date -u +%Y%m%dT%H%M%SZ)}"
DECODE_MODE="${S01_DECODE_MODE:-anomalies}"  # 'none' (fastest) or 'anomalies' (default) or 'all'
STABILITY_WAIT="${S01_STABILITY_WAIT:-2}"    # seconds to confirm file size/mtime stability

mkdir -p "${OUT_DIR}"

echo "[S01-READONLY] Output directory: ${OUT_DIR}"
echo "[S01-READONLY] Decode mode: ${DECODE_MODE} | Stability wait: ${STABILITY_WAIT}s"
echo "[S01-READONLY] Read-only check starting (NO GPU, NO production writes)..."

# 1. Deployed source paths (from configs/server_paths.json)
SRC_LEGACY_TSV="/home/bn/uarcap_original_baseline_deploy/dataset/msrvtt/vision_language_tsv.py"
SRC_LEGACY_DL="/home/bn/uarcap_original_baseline_deploy/dataset/msrvtt/vl_dataloader.py"
SRC_FUSION_TSV="/home/bn/videoufo_research/evcap_external/dataset/msrvtt/vision_language_tsv.py"
SRC_FUSION_DL="/home/bn/videoufo_research/evcap_external/dataset/msrvtt/vl_dataloader.py"

# 2. Dataset YAML & ID manifest paths (read-only)
MSRVTT_YAML="/home/bn/uarcap_original_baseline_deploy/datasets/MSRVTT-v2/test_16frames.yaml"
MSRVTT_IDS="/home/bn/videoufo_research/embeddings/msrvtt_test_video_xclip_faithful_v2_ids.txt"
MSVD_TEST_YAML="/home/bn/videoufo_research/evcap_external/datasets/MSVD/test_16frames.yaml"
MSVD_VAL_YAML="/home/bn/videoufo_research/evcap_external/datasets/MSVD/val_16frames.yaml"
MSVD_IDS="/home/bn/videoufo_research/embeddings/msvd_test_video_xclip_faithful_v2_ids.txt"

# 3. P9 VidHalluc paths (read-only alignment check only)
VH_MANIFEST="/home/bn/uarcap_direction_d_runtime/manifests/track_b_shared600_manifest.json"
VH_XCLIP_IDS="/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_ids.txt"
VH_MCQ="/home/bn/uarcap_q2_runtime/vidhalluc/ach_mcq_shared600.json"

RC_TOTAL=0

echo "[S01-READONLY] 1/4 Auditing MSR-VTT test_16frames.yaml (primary 130.8h GPU input)..."
MSRVTT_ARGS=(
  --yaml "${MSRVTT_YAML}"
  --expected-frames 16
  --decode-mode "${DECODE_MODE}"
  --stability-wait "${STABILITY_WAIT}"
  --source-file "${SRC_LEGACY_TSV}"
  --source-file "${SRC_LEGACY_DL}"
  --source-file "${SRC_FUSION_TSV}"
  --source-file "${SRC_FUSION_DL}"
  --out-json "${OUT_DIR}/msrvtt_test_16frames_audit.json"
)
if [[ -f "${MSRVTT_IDS}" ]]; then
  MSRVTT_ARGS+=(--manifest "${MSRVTT_IDS}")
fi
python3 -B "${TOOL_PY}" "${MSRVTT_ARGS[@]}" > /dev/null || RC_TOTAL=$?

echo "[S01-READONLY] 2/4 Auditing MSVD test_16frames.yaml (P7 input)..."
if [[ -f "${MSVD_TEST_YAML}" ]]; then
  MSVD_ARGS=(
    --yaml "${MSVD_TEST_YAML}"
    --expected-frames 16
    --decode-mode "${DECODE_MODE}"
    --stability-wait "${STABILITY_WAIT}"
    --out-json "${OUT_DIR}/msvd_test_16frames_audit.json"
  )
  if [[ -f "${MSVD_IDS}" ]]; then
    MSVD_ARGS+=(--manifest "${MSVD_IDS}")
  fi
  python3 -B "${TOOL_PY}" "${MSVD_ARGS[@]}" > /dev/null || RC_TOTAL=$?
else
  echo '{"status":"YAML_NOT_FOUND","yaml_path":"'"${MSVD_TEST_YAML}"'"}' > "${OUT_DIR}/msvd_test_16frames_audit.json"
fi

echo "[S01-READONLY] 3/4 Auditing MSVD val_16frames.yaml (P7 val input)..."
if [[ -f "${MSVD_VAL_YAML}" ]]; then
  python3 -B "${TOOL_PY}" \
    --yaml "${MSVD_VAL_YAML}" \
    --expected-frames 16 \
    --decode-mode "none" \
    --stability-wait "${STABILITY_WAIT}" \
    --out-json "${OUT_DIR}/msvd_val_16frames_audit.json" > /dev/null || true
else
  echo '{"status":"YAML_NOT_FOUND","yaml_path":"'"${MSVD_VAL_YAML}"'"}' > "${OUT_DIR}/msvd_val_16frames_audit.json"
fi

echo "[S01-READONLY] 4/4 Auditing P9 VidHalluc manifest & X-CLIP IDs..."
python3 -B "${TOOL_PY}" \
  --vidhalluc-manifest "${VH_MANIFEST}" \
  --vidhalluc-xclip-ids "${VH_XCLIP_IDS}" \
  --vidhalluc-ach-mcq "${VH_MCQ}" \
  --out-json "${OUT_DIR}/p9_vidhalluc_alignment_audit.json" > /dev/null || true

echo "[S01-READONLY] Done. Reports written under: ${OUT_DIR}"
ls -lh "${OUT_DIR}"
echo "[S01-READONLY] Exit status: ${RC_TOTAL} (0=clean Scenario A, 1=review required — check msrvtt_test_16frames_audit.json)"
exit "${RC_TOTAL}"
