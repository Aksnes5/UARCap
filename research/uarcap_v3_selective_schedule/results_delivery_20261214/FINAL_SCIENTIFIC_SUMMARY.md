# UARCap V3.0 Unattended Research — Final Scientific Execution Summary

- **Protocol Version**: `3.0.0-frozen-20261206`
- **Generated (UTC)**: `2026-12-14T14:42:05.005334+00:00`
- **DAG Terminal Verdict**: `IN_PROGRESS`
- **Actual GPU Hours Executed**: `161.040 h`

## 1. Task State Accounting (9-State Honest Reporting)

| State | Count |
|---|---:|
| `BLOCKED_BY_ASSET` | 5 |
| `BLOCKED_BY_DEPENDENCY` | 21 |
| `COMPLETE_VERIFIED` | 139 |
| `FAILED` | 4 |
| `PENDING` | 35 |
| `READY` | 44 |
| `RUNNING` | 1 |
| `SCIENTIFIC_FAIL` | 0 |
| `SKIPPED_VALIDATED` | 0 |

## 2. Scientific Gate & Asset Block Isolation
- **Scientifically Blocked (`SCIENTIFIC_FAIL`)**: `0` tasks
- **Missing Server Assets (`BLOCKED_BY_ASSET`)**: `5` tasks
- **Downstream Dependency Blocked (`BLOCKED_BY_DEPENDENCY`)**: `21` tasks
- **Engineering Failures (`FAILED`)**: `4` tasks

## 3. Unified Statistical Protocol Summary
- Evaluated Split: `test2990`
- Runs Collected: MSR-VTT=`113`, MSVD=`6`, VidHalluc=`0`
- Confirmatory Family Size: `10`
- Exploratory Family Size: `0`
- Multiple Testing Control: `SEPARATED_HOLM_BONFERRONI_CONFIRMATORY_VS_EXPLORATORY`

| Confirmatory Hypothesis | Mean Diff (CIDEr x100) | 95% CI | Raw p | Holm p | Reject |
|---|---:|---|---:|---:|:---:|
| `CONF_1_FULL_VS_ORIG_K7` | `-2.2611` | `[-3.3877, -1.1813]` | `0.0` | `0.0` | `True` |
| `CONF_2_DB_X_K5_TO_K7` | `-1.1119` | `[-2.0664, -0.1513]` | `0.022` | `0.088` | `False` |
| `CONF_3_RANK_ORIG_VS_CF_K1_TO_K7` | `2.4465` | `[1.3976, 3.5412]` | `0.0` | `0.0` | `True` |
| `CONF_3_RANK_ORIG_VS_D_K1_TO_K7` | `2.6365` | `[1.5529, 3.7592]` | `0.0` | `0.0` | `True` |
| `CONF_4_QFES_VS_ORIGINAL_FULL_K7` | `1.4353` | `[0.679, 2.1977]` | `0.0` | `0.0` | `True` |
| `CONF_5_QFES_VS_RANDOM_POOLED_FULL_K7` | `0.4131` | `[0.0369, 0.8293]` | `0.032` | `0.096` | `False` |
| `CONF_6_QFES_VS_F1_WHOLE_FULL_K7` | `0.8916` | `[0.2256, 1.5233]` | `0.01` | `0.05` | `False` |
| `CONF_7_QFES_VS_F3_CONSENSUS_FULL_K7` | `0.2773` | `[-0.1637, 0.7044]` | `0.239` | `0.478` | `False` |
| `CONF_7_QFES_VS_F4_VISUAL_FULL_K7` | `0.0467` | `[-0.2827, 0.3856]` | `0.727` | `0.727` | `False` |
| `CONF_8_ADAPTIVE_A3_VS_BEST_FIXED_FULL` | `-1.0197` | `[-1.7298, -0.3446]` | `0.003` | `0.018` | `True` |

## 4. Capacity Accounting
- Theoretical Total Capacity: `262.9 h`
- QFES-Independent Capacity: `239.85 h`

## 5. Mandatory Scientific Interpretation Disclaimers
- **Not Factuality**: CIDEr, BLEU-1..4, METEOR, ROUGE-L, SPICE, X-CLIP similarity, and lexical adoption do NOT measure factual correctness.
- **Split Integrity**: `dev300` was used exclusively for method/threshold freezing; `test2690` is a holdout relative to V3.0 tuning (not an untouched historical benchmark).
- **Adaptive Oracle**: Any Oracle budget curve is strictly an offline analytical upper bound, never a deployable method.
- **Cross-Task P9**: VidHalluc ACH-MCQ evaluates ground-truth action-conflict labels on representative VLMs as cross-task generalization, not direct EVCap captioning factuality.
