# Statistical Correction and Risk Report (Dynamic State-Driven Regeneration)

- **Generated (UTC)**: `2026-12-13T08:39:21.626950+00:00`
- **Verified Formal Evaluation Runs Aggregated**: **94** (dynamically discovered from `TASK_STATUS_FULL.json` + verified metrics/receipts; zero hardcoded historical counts)
- **Content-Aware Stats Cache Key (`test2690`)**: `d0072227a00bf106896643030f2b2ea37c948c322e28795fc2dfea4dd4e190c8`

## 1. Current P2 / QFES & Confirmatory Status

- P2 formal QFES runs are currently not authorized by `P2_GATE_RESULT.json`. Only 24/25 pre-registered confirmatory comparisons are available; missing: CONF_8_ADAPTIVE_A3_VS_BEST_FIXED_FULL.
- **Available Pre-Registered Confirmatory Comparisons**: **24 / 25** (`CONF_1` through `CONF_7` across both `videoufo_full` and `msrvtt_orig`, `k=5` and `k=7`).
- **Remaining Missing Confirmatory Comparisons (1)**: `CONF_8_ADAPTIVE_A3_VS_BEST_FIXED_FULL`.
- **Actual DAG State of `CONF_8` A3 Tasks**: `{"p5__msrvtt_orig__a3_joint_qfes_adaptive": "READY", "p5__videoufo_100k__a3_joint_qfes_adaptive": "READY", "p5__videoufo_full__a3_joint_qfes_adaptive": "READY", "p9__vidhalluc__mistral__a3_joint_adaptive": "PENDING", "p9__vidhalluc__qwen35_9b__a3_joint_adaptive": "PENDING"}` (ready/pending in DAG queue — NOT blocked by P2 gate).

## 2. Key Paired Confirmatory Results (`test2690`, dev300 excluded; marginal 95% CI, n_boot=2000)

| Comparison | ΔCIDEr×100 | Marginal 95% CI | Raw p | Conservative Full-25 Holm p |
|---|---:|---|---:|---:|
| `CONF_1_FULL_VS_ORIG_K7` | `-2.335` | `[-3.4697, -1.1512]` | `0.0` | `None` |
| `CONF_4_QFES_VS_ORIGINAL_FULL_K7` | `1.4278` | `[0.5746, 2.2663]` | `0.002` | `None` |
| `CONF_4_QFES_VS_ORIGINAL_FULL_K5` | `-0.1799` | `[-0.9305, 0.5295]` | `0.6` | `None` |
| `CONF_4_QFES_VS_ORIGINAL_ORIG_K7` | `-0.6791` | `[-1.312, -0.0805]` | `0.024` | `None` |
| `CONF_4_QFES_VS_ORIGINAL_ORIG_K5` | `-0.161` | `[-0.7402, 0.4075]` | `0.539` | `None` |

## 3. Registered Risks & Metric Estimand Integrity (S05)

1. **`test2990` includes `dev300` overlap**: Frozen primary `test2990` (N=2,990) is preserved for historical continuity; all confirmatory and exploratory contrasts are simultaneously evaluated on `test2690` (N=2,690, `dev300` excluded).
2. **Multiple testing discipline**: Available-subset Holm adjustments are explicitly labeled **interim**; conservative full-25-family Holm adjustments hold missing `CONF_8` at `p=1.0` so partial families never overstate significance.
3. **S05 Metric Estimand Separation**:
   - `CORPUS_CIDER`: corpus mean equals mean of frozen per-sample CIDEr scores -> paired video-clustered bootstrap CI valid.
   - `CORPUS_METEOR` vs `MEAN_SENTENCE_METEOR`: distinct nonlinear estimands that can invert sign (verified on MSR-VTT k=7: `CORPUS_METEOR` decreases `0.324258 -> 0.322747` while `MEAN_SENTENCE_METEOR` increases `0.399503 -> 0.400184`). Per-sample bootstrap CI is strictly forbidden on `CORPUS_METEOR` and `CORPUS_BLEU_4` (point estimates only unless corpus sufficient statistics are resampled).
   - `MEAN_SENTENCE_ROUGE_L`: arithmetic mean of per-sample ROUGE-L.

## 4. Dataset, SHA-256, and Evaluator Integrity Checks

- Verified formal runs aggregated: **94** (prediction SHA matched: **94**, mismatches: **0**).
- Evaluator identities observed: `{'official_pycocoevalcap': 94}`.
- No `RUNNING`, `FAILED`, `READY`, `PENDING`, or `BLOCKED` task is included in any formal metric or statistical test.
