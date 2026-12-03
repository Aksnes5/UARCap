#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RT="${UARCAP_PKG2_RUNTIME:-/home/bn/uarcap_pkg2_runtime}"
PY="${UARCAP_PKG2_PYTHON:-/home/bn/frozen200_venv_20261108/bin/python}"
PY_VL="${UARCAP_PKG2_PYTHON_VL:-/home/bn/anaconda3/envs/videollama2/bin/python}"
mkdir -p "$RT/analysis" "$RT/delivery"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

A1_JSON="/home/bn/uar_v06_runtime/evcap_work/outputs/eval_v06_full_uarcapv06_attempt1_A1/eval_evcap_top7_bs1_load_video_feature_sim_score_cross_fusion_gate_not_share_linear_prompt5_review_generated_captions.json"
A7_JSON="/home/bn/uar_v06_runtime/evcap_work/outputs/eval_v06_full_uarcapv06_attempt1_A7/eval_evcap_top7_bs1_load_video_feature_sim_score_cross_fusion_gate_not_share_linear_prompt5_review_generated_captions.json"
T7V1_JSON="$(ls "$RT/formal/g1_T7V1/"*generated_captions.json | head -n 1)"
T1V7_JSON="$(ls "$RT/formal/g1_T1V7/"*generated_captions.json | head -n 1)"

"$PY_VL" -m uarcap_pkg2.cli analyze-g1 \
  --t1v1 "$A1_JSON" \
  --t7v1 "$T7V1_JSON" \
  --t1v7 "$T1V7_JSON" \
  --t7v7 "$A7_JSON" \
  --dev300-txt "$ROOT/manifests/dev300_queries.txt" \
  --videodatainfo "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/lj/datasets/MSRVTT-v2/test_videodatainfo.json" \
  --out "$RT/analysis/G1_2X2_FORMAL_ANALYSIS.json"

"$PY" -m uarcap_pkg2.cli analyze-ereal \
  --manifest "$ROOT/manifests/EREAL_600_MANIFEST.jsonl" \
  --formal-dir "$RT/formal" \
  --out "$RT/analysis/EREAL_FORMAL_ANALYSIS.json"

"$PY" -m uarcap_pkg2.cli package \
  --runtime-root "$RT" \
  --out-dir "$RT/delivery"
