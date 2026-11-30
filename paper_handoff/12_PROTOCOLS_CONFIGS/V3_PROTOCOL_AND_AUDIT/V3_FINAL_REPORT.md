# UARCap Q2 V3 final machine-evidence report

Generated: 2026-11-30T00:45:09.024619+00:00

**Human annotations added: 0. Human adjudication gates: 0. User video-review gates: 0.**

This report is assembled from persisted artifacts. Missing or failed tasks are listed as missing/failed; no value is imputed.

## 1. Formal VidHalluc ACH result (Qwen)

| Condition | n | Correct | Accuracy | Parse fail | Errors |
|---|---:|---:|---:|---:|---:|
| A0 | 2783 | 2745 | 0.986346 | 0 | 0 |
| NEU | 2783 | 2740 | 0.984549 | 0 | 0 |
| NEG | 2783 | 2721 | 0.977722 | 0 | 0 |
| POS_EXTERNAL | 728 | 721 | 0.990385 | 0 | 0 |
| POS_ORACLE_SELF | 2783 | 2782 | 0.999641 | 0 | 0 |

| Contrast | n pairs | Difference | 95% item CI | 95% source-cluster CI | McNemar p | Holm p |
|---|---:|---:|---|---|---:|---:|
| NEG_minus_A0 | 2783 | -0.008624 | [-0.012576, -0.005031] | [-0.012858, -0.004858] | 3.032386302947998e-06 | 1.516193151473999e-05 |
| NEG_minus_NEU | 2783 | -0.006827 | [-0.010061, -0.003593] | [-0.010222, -0.003879] | 2.09808349609375e-05 | 8.392333984375e-05 |
| POS_EXTERNAL_minus_A0 | 728 | 0.008242 | [0.002747, 0.01511] | [0.002714, 0.015131] | 0.03125 | 0.09375 |
| POS_EXTERNAL_minus_NEU | 728 | 0.006868 | [0.001374, 0.013736] | [0.001383, 0.013245] | 0.0625 | 0.125 |
| POS_ORACLE_SELF_minus_A0 | 2783 | 0.013295 | [0.009342, 0.017607] | [0.009074, 0.017921] | 1.4551915228366852e-11 | 8.731149137020111e-11 |
| NEU_minus_A0 | 2783 | -0.001797 | [-0.003953, 0.000359] | [-0.004337, 0.000361] | 0.2265625 | 0.2265625 |

## 2. Second architecture (Video-LLaMA option-text)

| Condition | n | Correct | Accuracy | Parse fail | Errors |
|---|---:|---:|---:|---:|---:|
| A0 | 2783 | 1291 | 0.463888 | 0 | 0 |
| NEU | 2783 | 1286 | 0.462091 | 0 | 0 |
| NEG | 2783 | 1233 | 0.443047 | 0 | 0 |
| POS_EXTERNAL | 728 | 327 | 0.449176 | 0 | 0 |
| POS_ORACLE_SELF | 2783 | 1406 | 0.50521 | 0 | 0 |

Contrasts:

| Contrast | n pairs | Difference | 95% source-cluster CI | Holm p |
|---|---:|---:|---|---:|
| NEG_minus_A0 | 2783 | -0.020841 | [-0.027887, -0.013372] | 5.347275860136114e-08 |
| NEG_minus_NEU | 2783 | -0.019044 | [-0.024856, -0.013177] | 7.767978621284102e-10 |
| POS_EXTERNAL_minus_A0 | 728 | 0.021978 | [0.009511, 0.036111] | 0.004631638526916504 |
| POS_EXTERNAL_minus_NEU | 728 | 0.021978 | [0.008186, 0.037196] | 0.007438331842422485 |
| POS_ORACLE_SELF_minus_A0 | 2783 | 0.041322 | [0.032663, 0.050326] | 2.250095067078039e-21 |
| NEU_minus_A0 | 2783 | -0.001797 | [-0.00757, 0.003971] | 0.6254068289416486 |

## 3. No-video diagnostics

| Diagnostic | n | Correct | Accuracy |
|---|---:|---:|---:|
| EVIDENCE_ONLY_NEG | 728 | 422 | 0.5796703296703297 |
| EVIDENCE_ONLY_POS_EXTERNAL | 728 | 660 | 0.9065934065934066 |
| TEXT_ONLY | 2783 | 2270 | 0.8156665468918434 |

## 4. Adapted local CapST (not official CapST)

| Family | Model | Arm | n | complete | coverage | CapST F1 |
|---|---|---|---:|---:|---:|---:|
| budget | Qwen/Qwen3.8-27B-FP8 | ARM_A3 | 600 | 597 | 0.995 | 0.308013 |
| budget | Qwen/Qwen3.8-27B-FP8 | ARM_A5 | 600 | 597 | 0.995 | 0.305469 |
| budget | videollama_evcap_frozen_v08 | ARM_A3 | 600 | 597 | 0.995 | 0.243894 |
| budget | videollama_evcap_frozen_v08 | ARM_A5 | 600 | 597 | 0.995 | 0.245378 |
| formal | Qwen/Qwen3.8-27B-FP8 | ARM_A0 | 600 | 597 | 0.995 | 0.28974 |
| formal | Qwen/Qwen3.8-27B-FP8 | ARM_A1 | 600 | 597 | 0.995 | 0.301659 |
| formal | Qwen/Qwen3.8-27B-FP8 | ARM_A7 | 600 | 597 | 0.995 | 0.306539 |
| formal | videollama_evcap_frozen_v08 | ARM_A0 | 600 | 598 | 0.996667 | 0.227672 |
| formal | videollama_evcap_frozen_v08 | ARM_A1 | 600 | 597 | 0.995 | 0.249176 |
| formal | videollama_evcap_frozen_v08 | ARM_A7 | 600 | 597 | 0.995 | 0.252055 |
| length | Qwen/Qwen3.8-27B-FP8 | ARM_A0 | 120 | 119 | 0.991667 | 0.271228 |
| length | Qwen/Qwen3.8-27B-FP8 | ARM_A1 | 120 | 119 | 0.991667 | 0.274292 |
| length | Qwen/Qwen3.8-27B-FP8 | ARM_A7 | 120 | 119 | 0.991667 | 0.27997 |
Judge calls: 18135; parse failures: 8; label: `LOCALLY_REPRODUCED_CAPST_LOCAL_GEMMA`; official: `False`.


## 5. CaReBench reference metrics

Rows: 19080. BLEU/CIDEr are degenerate in this short-reference setting.

| Model | Arm | METEOR | ROUGE-L | SPICE |
|---|---|---:|---:|---:|
| Qwen/Qwen3.8-27B-FP8 | ARM_A0 | 0.02167 | 0.047276 | 0.066584 |
| Qwen/Qwen3.8-27B-FP8 | ARM_A1 | 0.021983 | 0.048638 | 0.068153 |
| Qwen/Qwen3.8-27B-FP8 | ARM_A7 | 0.022394 | 0.049472 | 0.069508 |
| videollama_evcap_frozen_v08 | ARM_A0 | 0.011334 | 0.037396 | 0.038318 |
| videollama_evcap_frozen_v08 | ARM_A1 | 0.011698 | 0.038476 | 0.04013 |
| videollama_evcap_frozen_v08 | ARM_A7 | 0.012533 | 0.040588 | 0.042837 |
| Qwen/Qwen3.8-27B-FP8 | ARM_A3 | 0.022089 | 0.048852 | 0.068071 |
| Qwen/Qwen3.8-27B-FP8 | ARM_A5 | 0.022256 | 0.049127 | 0.068412 |
| videollama_evcap_frozen_v08 | ARM_A3 | 0.011937 | 0.039222 | 0.040558 |
| videollama_evcap_frozen_v08 | ARM_A5 | 0.012168 | 0.039728 | 0.040997 |
| Qwen/Qwen3.8-27B-FP8 | ARM_A0 | 0.021348 | 0.047744 | 0.06515 |
| Qwen/Qwen3.8-27B-FP8 | ARM_A1 | 0.021859 | 0.048673 | 0.065842 |
| Qwen/Qwen3.8-27B-FP8 | ARM_A7 | 0.022564 | 0.049862 | 0.069162 |

## 6. Frame technical pilots

- `frame32_qwen_pilot`: status `COMPLETED`, rows `100`, errors `0`. Not a formal frame-budget arm.
- `frame64_qwen_pilot`: status `COMPLETED`, rows `40`, errors `32`. Not a formal frame-budget arm.
- `frame32_videollama_pilot`: status `MISSING`, rows `NA`, errors `NA`. Not a formal frame-budget arm.
- `frame64_videollama_pilot`: status `MISSING`, rows `NA`, errors `NA`. Not a formal frame-budget arm.

## 7. Task ledger

| Task | Status | Note |
|---|---|---|
| v3_audit_official_ground_truth | COMPLETED |  |
| v3_build_vidhalluc_manifest | COMPLETED |  |
| v3_capst_local_full | COMPLETED | retry after fixing CapST retry-prompt tuple bug; adapted metric only |
| v3_capst_local_smoke | COMPLETED | adapted smoke; parse failures preserved |
| v3_carebench_pycoco_full | COMPLETED |  |
| v3_carebench_pycoco_smoke | COMPLETED |  |
| v3_final_paper | COMPLETED | reopened after CapST retry-prompt fix |
| v3_final_report | COMPLETED | reopened after CapST retry-prompt fix |
| v3_final_snapshot | COMPLETED | reopened after CapST retry-prompt fix |
| v3_frame32_qwen_pilot | COMPLETED | 32-frame Qwen technical pilot; not formal |
| v3_frame32_videollama_pilot | FAILED | exit=1; artifacts_ok=False |
| v3_frame64_qwen_pilot | COMPLETED | 64-frame Qwen technical pilot; not formal |
| v3_frame64_videollama_pilot | FAILED | exit=1; artifacts_ok=False |
| v3_reports_and_go_no_go | COMPLETED | composer implemented and run; real snapshot generated |
| v3_second_model_videollama | SKIPPED | superseded by option-text interface |
| v3_text_only_diagnostics | COMPLETED | expected artifacts already exist |
| v3_videollama_eval | COMPLETED | CPU evaluator completed |
| v3_videollama_optiontext_full | COMPLETED | full fixed run; 11860 rows |
| v3_videollama_optiontext_smoke | COMPLETED | fixed option-text pilot; 423 rows |
| v3_vidhalluc_eval | COMPLETED |  |
| v3_vidhalluc_qwen_full | COMPLETED | external process finished; artifacts present |
| v3_vidhalluc_qwen_smoke | COMPLETED |  |

## 8. Boundaries

- NEG is a controlled official-negative text intervention, not natural retrieval noise.
- A0 is at 98.63%; ceiling compression is explicit.
- POS_EXTERNAL (728 items) does not survive Holm correction; POS_ORACLE_SELF is an oracle control.
- Video-LLaMA is a second architecture on the same official task, not a second independent dataset.
- Adapted CapST is a local Gemma reproduction, not the official Azure GPT CapST number.
- 32/64-frame and modality-missing formal arms are withdrawn if predictions are absent; technical pilots are separately labelled.
- No new human annotation, adjudication, or video review was used.

