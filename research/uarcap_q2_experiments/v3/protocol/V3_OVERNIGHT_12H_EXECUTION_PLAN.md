# V3 overnight execution plan

- V3 SHA: `321efcdd331d84e76bac658651344d84e3eee94e`
- Runner: `uarcap-v3-runner.service`
- Maintenance: `uarcap-v3-maintenance.timer` every 30 min
- Human annotations: 0

| Task | Status | GPU | Est. h | Depends |
|---|---|:---:|---:|---|
| v3_audit_official_ground_truth | COMPLETED | False | 0.0 | - |
| v3_build_vidhalluc_manifest | COMPLETED | False | 0.0 | - |
| v3_carebench_pycoco_smoke | COMPLETED | False | 0.0 | - |
| v3_carebench_pycoco_full | COMPLETED | False | 0.0 | v3_carebench_pycoco_smoke |
| v3_capst_local_smoke | FAILED | True | 0.0 | - |
| v3_capst_local_full | READY | True | 0.0 | v3_capst_local_smoke |
| v3_vidhalluc_qwen_smoke | COMPLETED | True | 0.0 | - |
| v3_vidhalluc_qwen_full | COMPLETED | True | 0.0 | v3_vidhalluc_qwen_smoke |
| v3_vidhalluc_eval | COMPLETED | False | 0.0 | v3_vidhalluc_qwen_full |
| v3_reports_and_go_no_go | COMPLETED | False | 0.0 | v3_vidhalluc_eval,v3_carebench_pycoco_full |
| v3_text_only_diagnostics | COMPLETED | True | 0.0 | - |
| v3_second_model_videollama | SKIPPED | True | 0.0 | - |
| v3_videollama_optiontext_smoke | RUNNING | True | 0.2 | - |
| v3_videollama_optiontext_full | READY | True | 6.0 | v3_videollama_optiontext_smoke |
| v3_videollama_eval | PENDING | False | 0.05 | v3_videollama_optiontext_full |
| v3_final_snapshot | COMPLETED | False | 0.05 | v3_videollama_eval,v3_carebench_pycoco_full,v3_vidhalluc_eval,v3_text_only_diagnostics |

Estimated remaining GPU time: **6.0 h**.

Video-LLaMA option-text smoke: 190 rows / 278.6 s = 0.68 rows/s; full 13,915 rows / 0.68 = 20,400 s = 5.7 h, rounded 6 h; plus eval/final. This is below 12 h of GPU work; CPU stats and retries fill part of the window.

12h GPU reserve: **NO**; the persistent service and CPU/retry tasks provide coverage, but the current legal GPU chain is about 6 h, not 12 h. No meaningless repetition is added.
