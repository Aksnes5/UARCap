# UARCap Next-Method V2 Final Results Summary
- Generated (UTC): `2026-12-15T04:25:39Z`
- Hold Status: `HOLD_SCIENCE_EXHAUSTED`
- Effective GPU Compute: `8.284473h` / `36.0h`
- Timing Breakdown: `{"cpu_analysis_hours": 0.0, "effective_gpu_compute_hours": 8.284473, "gpu_wait_hours": 0.0, "model_load_hours": 0.034456, "technical_failure_retry_hours": 0.0}`

| Task | Route | State | Outcome | Effective GPU h | Retry GPU h |
|---|---|---|---|---:|---:|
| `v2_s0_env_acceptance` | ENV | `COMPLETE_VERIFIED` | `PASS` | 0.009477 | 0.0 |
| `v2_exp1_reserve_assets_2048` | EXP | `COMPLETE_VERIFIED` | `PASS` | 0.099709 | 0.0 |
| `v2_a0_dispute_gate` | A | `COMPLETE_VERIFIED` | `PASS` | 0.297307 | 0.0 |
| `v2_a1_lcev_512` | A | `FAILED_SCIENTIFIC` | `FAILED_SCIENTIFIC_LCEV_NO_ADVANTAGE` | 0.383666 | 0.0 |
| `v2_a2_lcev_scale_1536_and_rep` | A | `SKIPPED_BY_GATE` | `None` | 0.0 | 0.0 |
| `v2_c0_expand_role_pairs_and_probe` | C | `COMPLETE_VERIFIED` | `PASS` | 0.002649 | 0.0 |
| `v2_c1_mrrb_256_and_512_controls` | C | `FAILED_SCIENTIFIC` | `FAILED_SCIENTIFIC_CONTROLS_EXPLAIN_GAIN` | 0.862703 | 0.0 |
| `v2_c2_mrrb_scale_1024_and_rep` | C | `SKIPPED_BY_GATE` | `None` | 0.0 | 0.0 |
| `v2_u1_gen_utility_512` | U | `COMPLETE_VERIFIED` | `PASS` | 0.584394 | 0.0 |
| `v2_u2_gen_utility_scale_2048` | U | `COMPLETE_VERIFIED` | `PASS` | 0.524695 | 0.0 |
| `v2_n2_vgkd_gate_256` | N2 | `FAILED_SCIENTIFIC` | `FAILED_SCIENTIFIC_VISUAL_KD_NO_EXTRA_VALUE` | 0.61283 | 0.0 |
| `v2_n2_vgkd_scale_1536_and_rep` | N2 | `SKIPPED_BY_GATE` | `None` | 0.0 | 0.0 |
| `v2_n1d_temporal_probe_1024` | N1D | `COMPLETE_VERIFIED` | `PASS` | 1.50303 | 0.0 |
| `v2_n1d_temporal_learn_scale_rep` | N1D | `COMPLETE_VERIFIED` | `PASS` | 2.209669 | 0.0 |
| `v2_exp2_reserve_assets_3972` | EXP | `COMPLETE_VERIFIED` | `PASS` | 0.122283 | 0.0 |
| `v2_u3_gen_utility_scale_3972` | U | `COMPLETE_VERIFIED` | `PASS` | 0.642275 | 0.0 |
| `v2_n3_ecai_reserve_train_eval` | N3 | `FAILED_SCIENTIFIC` | `FAILED_SCIENTIFIC_NO_ATTRIBUTION_GAIN` | 0.429786 | 0.0 |

> All negative scientific outcomes preserved verbatim; dev/replication splits are not external unseen confirmation.
