#!/usr/bin/env bash
set -euo pipefail
RT=/home/bn/uarcap_original_baseline_runtime; A="$RT/assets"; H="$RT/harness"
run(){ "$H/run_textonly_v2.sh" "$1" "$2" "$3" "$4" || echo "FAILED $4" >> "$RT/logs/queue_v2.log"; }
run "$A/videoufo_full_top7_textonly_rerank.json" 7 "$RT/textonly_full_top7" full_top7
run "$A/videoufo_full_top3_textonly_rerank.json" 3 "$RT/textonly_full_top3" full_top3
run "$A/videoufo_full_top5_textonly_rerank.json" 5 "$RT/textonly_full_top5" full_top5
run "$A/videoufo_full_top1_textonly_rerank.json" 1 "$RT/textonly_full_top1" full_top1
run "$A/baseline_msrvtt_top1_textonly_rerank.json" 1 "$RT/textonly_baseline_top1" baseline_top1
run "$A/baseline_msrvtt_top3_textonly_rerank.json" 3 "$RT/textonly_baseline_top3" baseline_top3
run "$A/baseline_msrvtt_top5_textonly_rerank.json" 5 "$RT/textonly_baseline_top5" baseline_top5
echo "QUEUE_V2_DONE $(date -u +%FT%TZ)" >> "$RT/logs/queue_v2.log"
