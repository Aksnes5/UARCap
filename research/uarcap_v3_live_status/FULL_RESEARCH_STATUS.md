# UARCap V3.0 Full Research Status

Generated (UTC): `2026-12-14T09:59:16.321380+00:00`

## 1. Phase accounting

| phase | total | states | completed eval groups | pending verification | GPU h |
|---|---:|---|---:|---:|---:|
| DELIVERY | 14 | {'COMPLETE_VERIFIED': 7, 'BLOCKED_BY_DEPENDENCY': 4, 'PENDING': 3} | 0 | 0 | 0.000 |
| FINAL | 1 | {'READY': 1} | 0 | 0 | 0.000 |
| P0 | 28 | {'COMPLETE_VERIFIED': 28} | 28 | 0 | 36.204 |
| P1 | 17 | {'COMPLETE_VERIFIED': 17} | 17 | 0 | 22.724 |
| P10 | 40 | {'COMPLETE_VERIFIED': 1, 'READY': 39} | 1 | 0 | 2.142 |
| P2 | 26 | {'COMPLETE_VERIFIED': 26} | 24 | 0 | 33.482 |
| P3 | 18 | {'COMPLETE_VERIFIED': 18} | 16 | 0 | 22.833 |
| P4A | 14 | {'COMPLETE_VERIFIED': 14} | 12 | 0 | 20.078 |
| P4B | 14 | {'READY': 2, 'PENDING': 12} | 0 | 0 | 0.000 |
| P5 | 16 | {'COMPLETE_VERIFIED': 14, 'RUNNING': 1, 'READY': 1} | 13 | 0 | 18.477 |
| P6 | 13 | {'COMPLETE_VERIFIED': 1, 'BLOCKED_BY_DEPENDENCY': 12} | 0 | 0 | 0.003 |
| P7 | 15 | {'COMPLETE_VERIFIED': 1, 'READY': 6, 'BLOCKED_BY_ASSET': 4, 'FAILED': 4} | 0 | 0 | 0.000 |
| P8A | 13 | {'READY': 1, 'PENDING': 12} | 0 | 0 | 0.000 |
| P8B | 9 | {'READY': 1, 'PENDING': 8} | 0 | 0 | 0.000 |
| P9 | 7 | {'BLOCKED_BY_ASSET': 1, 'BLOCKED_BY_DEPENDENCY': 6} | 0 | 0 | 0.000 |
| PREP | 3 | {'COMPLETE_VERIFIED': 3} | 0 | 0 | 0.285 |
| STAGE0 | 1 | {'COMPLETE_VERIFIED': 1} | 0 | 0 | 0.000 |

## 2. Completed results — P0 corpus-scaling curve (test2990 CIDEr ×100)

| database | k=7 | k=5 | k=3 | k=1 |
|---|---:|---:|---:|---:|
| msrvtt_orig | 70.792 | 70.863 | 70.098 | 69.250 |
| videoufo_10k | 67.374 | 67.876 | 68.110 | 67.210 |
| videoufo_50k | 68.862 | 69.397 | 69.160 | 67.835 |
| videoufo_100k | 68.392 | 69.253 | 69.384 | 68.600 |
| videoufo_250k | 68.529 | 69.343 | 68.932 | 68.422 |
| videoufo_500k | 68.026 | 69.541 | 68.962 | 68.911 |
| videoufo_full | 68.531 | 69.714 | 69.605 | 68.408 |

## 3. Completed results — P1 ranking variants

| database | ranking | k=7 | k=5 | k=3 | k=1 |
|---|---|---:|---:|---:|---:|
| msrvtt_orig | original | 70.792 | 70.863 | 70.098 | 69.250 |
| msrvtt_orig | d | 71.130 | 70.858 | 69.954 | 69.373 |
| msrvtt_orig | cf | 70.437 | 70.811 | 69.392 | 68.965 |
| videoufo_full | original | 68.531 | 69.714 | 69.605 | 68.408 |
| videoufo_full | d | 66.174 | 67.716 | 68.694 | 68.687 |
| videoufo_full | cf | 66.735 | 68.671 | 69.173 | 69.059 |

- `p1__zero_text__none__k0` (no retrieved captions) = 65.976.

## 4. Completed results — P5 adaptive policies (k=7)

| database | policy | CIDEr | vs original k7 |
|---|---|---:|---:|
| msrvtt_orig | a1_query_relevance_adaptive | 70.750 | -0.042 |
| msrvtt_orig | a2_marginal_info_gain_adaptive | 70.447 | -0.345 |
| msrvtt_orig | hist_simgap_fair | 69.981 | -0.811 |
| msrvtt_orig | fixed_mean_token_matched_ctrl | 70.735 | -0.057 |
| videoufo_100k | a1_query_relevance_adaptive | 68.523 | 0.132 |
| videoufo_100k | a2_marginal_info_gain_adaptive | 69.083 | 0.691 |
| videoufo_100k | hist_simgap_fair | 69.318 | 0.927 |
| videoufo_100k | fixed_mean_token_matched_ctrl | 69.197 | 0.805 |
| videoufo_full | a1_query_relevance_adaptive | 68.423 | -0.109 |
| videoufo_full | a2_marginal_info_gain_adaptive | 69.069 | 0.538 |
| videoufo_full | hist_simgap_fair | 69.224 | 0.693 |
| videoufo_full | fixed_mean_token_matched_ctrl | 68.991 | 0.459 |

## 5. Completed results — P4A independent chain_b

| chain | database | k | CIDEr |
|---|---|---:|---:|
| chain_b | videoufo_100k | 5 | 69.421 |
| chain_c | videoufo_100k | 5 | 69.443 |
| chain_b | videoufo_100k | 7 | 68.219 |
| chain_c | videoufo_100k | 7 | 68.415 |
| chain_b | videoufo_10k | 5 | 68.626 |
| chain_c | videoufo_10k | 5 | 68.387 |
| chain_b | videoufo_10k | 7 | 67.776 |
| chain_c | videoufo_10k | 7 | 68.304 |
| chain_b | videoufo_500k | 5 | 69.408 |
| chain_c | videoufo_500k | 5 | 69.293 |
| chain_b | videoufo_500k | 7 | 68.131 |
| chain_c | videoufo_500k | 7 | 68.396 |

## 6. Current work state by phase (generated from this snapshot)

| phase | READY | PENDING | RUNNING | BLOCKED_DEP | BLOCKED_ASSET | COMPLETE |
|---|---:|---:|---:|---:|---:|---:|
| DELIVERY | 0 | 3 | 0 | 4 | 0 | 7 |
| FINAL | 1 | 0 | 0 | 0 | 0 | 0 |
| P0 | 0 | 0 | 0 | 0 | 0 | 28 |
| P1 | 0 | 0 | 0 | 0 | 0 | 17 |
| P10 | 39 | 0 | 0 | 0 | 0 | 1 |
| P2 | 0 | 0 | 0 | 0 | 0 | 26 |
| P3 | 0 | 0 | 0 | 0 | 0 | 18 |
| P4A | 0 | 0 | 0 | 0 | 0 | 14 |
| P4B | 2 | 12 | 0 | 0 | 0 | 0 |
| P5 | 1 | 0 | 1 | 0 | 0 | 14 |
| P6 | 0 | 0 | 0 | 12 | 0 | 1 |
| P7 | 6 | 0 | 0 | 0 | 4 | 1 |
| P8A | 1 | 12 | 0 | 0 | 0 | 0 |
| P8B | 1 | 8 | 0 | 0 | 0 | 0 |
| P9 | 0 | 0 | 0 | 6 | 1 | 0 |
| PREP | 0 | 0 | 0 | 0 | 0 | 3 |
| STAGE0 | 0 | 0 | 0 | 0 | 0 | 1 |

- P9 VidHalluc remains independently asset-blocked: `/home/bn/uarcap_q2_runtime/vidhalluc/ach_mcq_shared600.json`, `/home/bn/uarcap_direction_d_runtime/manifests/track_b_shared600_manifest.json`, `/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_video_fp16.npy`, `/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_imgfeat_fp16.npy`, `/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_ids.txt`. The tokenizer fix does not supply these assets.
- P2 tokenizer engineering failure currently blocks **0** tasks (historical incident only; see section 9).

## 7. Data integrity

- Completed eval groups checked: 111; every prediction has 2,990/2,990
  expected test IDs, zero empty rows, and a SHA-256 that matches the DAG receipt.
- No completed prediction is missing its split metrics or run receipt.
- Full per-task inventory: `TASK_STATUS_FULL.csv`; per-sample evidence:
  `public_artifacts/metrics/` and `public_artifacts/predictions/`.

## 8. Other UARCap server projects (status only; no new GPU work)

- Direction D extension: **COMPLETED** (`FINAL_COMPLETION_RECEIPT.json`, 2026-12-05).
- Package 2: delivery tarball present (`UARCAP_PKG2_RESULTS_20261204T012750Z.tar.gz`);
  see its manifest for SHA-256 and file count.
- Original-paper-faithful reproduction: five-scale k=7 complete; MSR-VTT baseline
  k=1/3/5/7 complete; the six-scale k=1/3/5 matrix has not been started.
