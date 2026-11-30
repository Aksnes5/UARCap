# V3 Input-Leakage and Evaluation-Denominator Audit

**Date:** 2026-11-29  
**Scope:** VidHalluc ACH Qwen V3 formal run and CaReBench traditional evaluation.  
**Human annotations added:** 0.

## 1. Actual input construction

The model input is built by `v3/scripts/run_vidhalluc_mcq_qwen.py::build_prompt` and the vLLM message assembly in the same file.

For every condition the prompt contains only:

1. the official question text;
2. the four options in the frozen presented order;
3. the condition evidence text;
4. the answer instruction.

The correct answer is stored separately as `correct_presented_letter` for scoring and is **not** inserted into the prompt. The video path, clip name, source ID and `item_id` are not sent as text. The query video is sent as 16 sampled image frames, and frame metadata records the actual unique-frame count.

### Evidence roles

- **A0:** no evidence; the only additional line says no additional evidence is provided.
- **NEU:** text of an official action from an unrelated clip, label-disjoint from the query options.
- **NEG:** text of the paired clip's official action. This action is an official negative for the query and is often one of the query options; this is the intended controlled conflict, not a leaked correct answer.
- **POS_EXTERNAL:** text of the official action of a different clip that truly possesses the target action. The clip is not shown; this is a **controlled text-evidence intervention**, not a natural visual-retrieval experiment.
- **POS_ORACLE_SELF:** text derived from the query clip's own official answer. This is an **oracle positive control**, not external retrieval.

All conditions share the same query video, question, four options, and deterministic option permutation. The correct letter is not present in any prompt.

## 2. Denominator

The frozen final manifest contains **2,783 items** (2,679 unique query clips; 1,556 sources).

The raw Qwen run produced 12,046 rows. The pre-frozen duplicate-group collapse rule removed **43 duplicate official groups** (186 raw rows: 43 A0 + 43 NEU + 43 NEG + 43 POS_ORACLE_SELF + 14 POS_EXTERNAL). The rule is recorded in `V3_VIDHALLUC_SAMPLE_FLOW.json` and is based only on the official group/item identity and SHA-256 ordering, not on model correctness. The deterministic filter receipt is:

`outputs/vidhalluc_qwen_full/DEDUP_FILTER_RECEIPT.json`

Final evaluated denominators:

| Condition | Frozen n |
|---|---:|
| A0 | 2,783 |
| NEU | 2,783 |
| NEG | 2,783 |
| POS_EXTERNAL | 728 |
| POS_ORACLE_SELF | 2,783 |

- 43-item difference: duplicate official groups collapsed by the frozen ID-only rule.
- POS_EXTERNAL 742 → 728: 14 POS-external rows belonged to the same collapsed duplicate groups.
- No item was removed because of a model output.
- All conditions use the same 2,783-item base; POS_EXTERNAL is the fixed 728-item subset.
- The evaluator reports missing/parse-failed rows in the denominator; Qwen had 0 parse failures and 0 generation errors.

## 3. Leakage assessment

| Potential leak | Result |
|---|---|
| Correct letter in prompt | Not present |
| `Correct Answer` / label / `answer_id` in prompt | Not present |
| Answer in video filename/path | Path not sent |
| Option letter correlated with correctness | Deterministic permutation per item; no fixed correct-letter position |
| NEU/NEG evidence directly equals correct action | NEG is the official negative action; POS_ORACLE is the oracle control; neither is mixed with A0 |
| External evidence visual content | Evidence is text action evidence; evidence clip ID is recorded but no evidence video is fed |
| Parse handling | Strict letter parser; parse failure is retained and counted as incorrect in the primary bound; Qwen had zero parse failures |

## 4. Ceiling-effect conclusion

The A0 accuracy is **98.63%**. This makes the absolute NEG−A0 change of **−0.86 percentage points** statistically detectable but potentially sensitive to ceiling compression. The new TEXT_ONLY and EVIDENCE_ONLY diagnostics are therefore necessary: they test whether the near-perfect A0 result is supported by the video or can be obtained from language alone. Those diagnostics are post-hoc and are not described as pre-registered confirmatory results.

The V3 paper must not claim a true open-ended hallucination rate, a natural retrieval error rate, or a general cross-model mechanism from this single-model result.
