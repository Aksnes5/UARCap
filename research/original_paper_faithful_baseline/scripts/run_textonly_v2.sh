#!/usr/bin/env bash
set -euo pipefail
EXT="$1"; K="$2"; OUT="$3"; TAG="$4"
RT=/home/bn/uarcap_original_baseline_runtime; D=/home/bn/uarcap_original_baseline_deploy
mkdir -p "$OUT" "$RT/logs"
cd "$D"
HF_HOME=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/hf_cache \
TRANSFORMERS_CACHE=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/hf_cache \
TORCH_HOME=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/torch_cache \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
/home/bn/anaconda3/envs/videollama2/bin/python -u eval_textonly_original.py \
 --device cuda:0 --test_yaml datasets/MSRVTT-v2/test_16frames.yaml --out_path "$OUT" \
 --ckpt_name /media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/lj/EVCapCode/outputs/old/train_evcap_msrvtt_quality/train_evcap_top7_bs1_prompt.pt \
 --bs 1 --epochs 1 --topn "$K" --random_seed 42 --max_num_frames 16 --num_video_query_token 32 \
 --freeze_video_qformer True --load_video_feature True --retriever True \
 --ext_path "$EXT" --prompt_path prompts/prompt_evcap_msrvtt_detail_smallcap.txt > "$RT/logs/${TAG}.log" 2>&1
GEN="$OUT/eval_evcap_top7_bs1_prompt_generated_captions.json"
[ -f "$GEN" ] || GEN=$(find "$OUT" -name '*generated_captions.json' | head -1)
/home/bn/anaconda3/envs/videollama2/bin/python evaluation/cocoeval.py --result_file_path "$GEN" --eval_file "$OUT/METRICS.json" >> "$RT/logs/${TAG}_metrics.log" 2>&1
