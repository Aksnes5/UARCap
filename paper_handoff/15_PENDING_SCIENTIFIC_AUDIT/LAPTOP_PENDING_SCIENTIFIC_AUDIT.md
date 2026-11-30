# LAPTOP_PENDING_SCIENTIFIC_AUDIT

**Purpose:** hand off unresolved scientific/engineering review questions to the Windows laptop.
**This file does not fix any issue and does not recompute statistics.**

All paths below are paths inside the extracted research archive unless prefixed
`repo:`; `repo:` paths are available by cloning the handoff branch.

## 1. V3 paper section 4.3 no-video percentage error

- **Issue:** The paper's section 4.3 reports positive/negative evidence changes of
  `+9.09 pp` and `−23.59 pp`. The common-subset values are stated by the user to be
  `+10.85 pp` and `−21.84 pp`.
- **Check:** Recompute from the 728-item common subset, not from separate marginal
  accuracies.
- **Sources:**
  - `paper_handoff/02_MANUSCRIPTS/V3_PAPER_FINAL.md` (section 4.3)
  - `home/bn/uarcap_q2_runtime/v3/outputs/text_only_full/diagnostic_predictions.jsonl`
  - `home/bn/uarcap_q2_runtime/v3/outputs/text_only_full/summary.json`
  - `home/bn/uarcap_q2_runtime/v3/outputs/vidhalluc_qwen_full/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json`
- **Do not** overwrite raw predictions.

## 2. Fixed 728-item common-subset differences

- **Issue:** Marginal accuracies and paired differences are easy to conflate. Verify
  `TEXT_ONLY -> EVIDENCE_ONLY_POS_EXTERNAL` and `TEXT_ONLY -> EVIDENCE_ONLY_NEG`
  on the exact same 728 items.
- **Expected values to check:** `+10.85 pp` and `−21.84 pp` (user-provided).
- **Sources:** same as item 1; use `item_id` joins and the `diagnostic` field.
- **Check:** paired item set, transitions, denominator, missing IDs.

## 3. Why traditional BLEU/CIDEr are near zero

- **Issue:** CaReBench reference captions are short and non-exhaustive; BLEU/CIDEr
  may be degenerate under the local corpus/reference format.
- **Sources:**
  - `home/bn/uarcap_q2_runtime/v3/outputs/carebench_pycoco_full/carebench_pycoco_summary.json`
  - `home/bn/uarcap_q2_runtime/v3/outputs/carebench_pycoco_full/carebench_pycoco_per_item.jsonl`
  - `repo:research/uarcap_q2_experiments/v3/scripts/eval_carebench_pycoco.py`
- **Check:** corpus-level vs per-segment aggregation, reference field, tokenization,
  brevity penalty, and whether the reported zero is a legitimate metric result.

## 4. pycocoevalcap input format, reference field, and corpus-level behavior

- **Issue:** Verify that the local evaluator passes the intended reference field
  (`caption` vs `spatial_caption` vs `temporal_caption`) and that corpus-level
  BLEU/CIDEr is computed correctly.
- **Sources:**
  - `repo:research/uarcap_q2_experiments/v3/scripts/eval_carebench_pycoco.py`
  - `home/bn/uarcap_q2_runtime/outputs/formal_candidate_unvalidated/formal_candidates.jsonl`
  - `home/bn/uarcap_q2_runtime/data/carebench/json/metadata.json`
  - `home/bn/uarcap_q2_runtime/v3/outputs/carebench_pycoco_full/`
- **Check:** reference multiplicity, empty references, tokenizer, `SPICE` availability,
  and whether `REFERENCE_ONLY` is correctly labelled.

## 5. Video-LLaMA option-text likelihood correctness

- **Issue:** The second model uses conditional mean log-probability over full option
  texts, not letter generation. Verify prompt construction, positional alignment,
  log-softmax indices, tokenization, length normalization, and evidence injection.
- **Sources:**
  - `repo:research/uarcap_q2_experiments/v3/scripts/run_vidhalluc_mcq_videollama.py`
  - `home/bn/uarcap_q2_runtime/v3/outputs/videollama_optiontext_full/predictions.jsonl`
  - `home/bn/uarcap_q2_runtime/v3/outputs/videollama_optiontext_full/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json`
  - `home/bn/uarcap_q2_runtime/v3/outputs/videollama_smoke_optiontext_100/`
  - `home/bn/uarcap_q2_runtime/v3/outputs/videollama_smoke_100_forced/` (failed A-bias interface)
- **Check:** exact prompt bytes vs `prompt_sha256`; whether `prompt_len-1` is the
  correct first-option-token position; whether the frozen checkpoint's 16-frame
  positional embedding is compatible; option-order effects.

## 6. Source-cluster dependence and statistical significance

- **Issue:** Items cluster within 1,556 source videos. Verify cluster bootstrap
  implementation and whether item-level and source-cluster intervals are reported
  for every contrast.
- **Sources:**
  - `repo:research/uarcap_q2_experiments/v3/scripts/eval_vidhalluc_intervention.py`
  - `home/bn/uarcap_q2_runtime/v3/outputs/vidhalluc_qwen_full/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json`
  - `home/bn/uarcap_q2_runtime/v3/outputs/videollama_optiontext_full/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json`
  - `home/bn/uarcap_q2_runtime/v3/samples/V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl`
- **Check:** resampling unit, duplicate source IDs, Holm family definition, McNemar
  discordant counts, and whether `source_id` is the official source or a clip ID.

## 7. Two-model evidence-intervention interaction

- **Issue:** Qwen and Video-LLaMA both show a negative NEG effect, but absolute
  magnitudes differ on very different A0 bases. No formal interaction test is in the
  current report.
- **Sources:**
  - `home/bn/uarcap_q2_runtime/v3/outputs/vidhalluc_qwen_full/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json`
  - `home/bn/uarcap_q2_runtime/v3/outputs/videollama_optiontext_full/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json`
  - `home/bn/uarcap_q2_runtime/v3/outputs/videollama_optiontext_full/predictions.jsonl`
- **Check:** whether a model × condition interaction is justified, paired at item
  level, with source-cluster uncertainty; do not compare absolute accuracies naively.

## 8. CapST smoke marked COMPLETED with exit_code=1

- **Issue:** The adapted CapST smoke summary exists while an earlier task run was
  recorded as failed/exit 1. Verify the exact task/attempt history and whether the
  artifact is valid or from a later run.
- **Sources:**
  - `home/bn/uarcap_q2_runtime/v3/state/V3_RUNNER_STATE.json`
  - `home/bn/uarcap_q2_runtime/v3/queue/V3_ZERO_HUMAN_TASK_QUEUE*.json`
  - `home/bn/uarcap_q2_runtime/v3/logs/v3_capst_local_smoke.log`
  - `home/bn/uarcap_q2_runtime/v3/outputs/smoke_capst_local/CAPST_LOCAL_SUMMARY.json`
  - `home/bn/uarcap_q2_runtime/v3/outputs/smoke_capst_local/capst_local_per_item.jsonl`
- **Check:** status transitions, timestamps, exit codes, and whether the summary
  corresponds to the same attempt.

## 9. CapST 8 parse failures and 32 incomplete records

- **Issue:** Full adapted CapST reports `n_parse_fail=8`, `n_complete_capst=6328`,
  `n_rows=6360`; the relationship between parse failures and the 32 incomplete
  records needs verification.
- **Sources:**
  - `home/bn/uarcap_q2_runtime/v3/outputs/capst_local_full/CAPST_LOCAL_SUMMARY.json`
  - `home/bn/uarcap_q2_runtime/v3/outputs/capst_local_full/capst_local_per_item.jsonl`
  - `home/bn/uarcap_q2_runtime/v3/logs/v3_capst_local_full.log`
  - `repo:research/uarcap_q2_experiments/v3/scripts/capst_local_judge.py`
- **Check:** per-row null components, retry calls, deduplication, and whether the
  8 failures are within the 32 incomplete rows.

## 10. CapST budget-curve paired statistics

- **Issue:** The adapted CapST table is descriptive; no paired budget statistics
  (A3 vs A5, by model) are reported.
- **Sources:**
  - `home/bn/uarcap_q2_runtime/v3/outputs/capst_local_full/capst_local_per_item.jsonl`
  - `home/bn/uarcap_q2_runtime/outputs/laptop-20261126-v2/budget/`
  - `home/bn/uarcap_q2_runtime/outputs/laptop-20261126-v2/controlled/`
  - `repo:research/uarcap_q2_experiments/v3/scripts/capst_local_judge.py`
- **Check:** paired item set, query/source clustering, completion coverage, and
  whether A3/A5 differences are stable.

## 11. Every paper number vs raw results

- **Issue:** Final paper, final report, matrix, and raw evaluator outputs must agree.
- **Sources:**
  - `paper_handoff/02_MANUSCRIPTS/V3_PAPER_FINAL.md`
  - `paper_handoff/02_MANUSCRIPTS/V3_FINAL_REPORT.md`
  - `paper_handoff/02_MANUSCRIPTS/V3_FINAL_EXPERIMENT_MATRIX.json`
  - `home/bn/uarcap_q2_runtime/v3/outputs/*/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json`
  - `home/bn/uarcap_q2_runtime/v3/outputs/text_only_full/summary.json`
- **Check:** all percentages, CIs, p-values, n's, parse/error counts, and labels.
  Cross-check against `ASSET_TREE_MANIFEST.json` hashes.

## 12. Original VideoUFO experiments and V3 narrative fusion

- **Issue:** The paper's current narrative focuses on the official-truth V3
  intervention; the earlier VideoUFO scale/retrieval work is not fully integrated.
- **Sources:**
  - `home/bn/videoufo_research/reports/`
  - `home/bn/videoufo_research/retrieval/`
  - `home/bn/videoufo_research/manifests/`
  - `repo:reports/`
  - `repo:manifests/`
  - `repo:research/uarcap_v06_followup_deployment/`
- **Check:** which VideoUFO claims are supported by receipts and which are V2/V3
  exploratory; do not merge incompatible denominators.

## 13. Official-answer leakage and denominator audit

- **Issue:** Confirm that prompts never contain the correct letter, that option
  permutations are fixed, and that the 43 collapsed duplicate groups and 14
  POS_EXTERNAL duplicates are handled by the pre-frozen ID rule.
- **Sources:**
  - `repo:research/uarcap_q2_experiments/v3/protocol/V3_INPUT_LEAKAGE_AND_DENOMINATOR_AUDIT.md`
  - `repo:research/uarcap_q2_experiments/v3/protocol/OFFICIAL_GROUND_TRUTH_AUDIT.md`
  - `home/bn/uarcap_q2_runtime/v3/samples/V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl`
  - `home/bn/uarcap_q2_runtime/v3/samples/V3_VIDHALLUC_SAMPLE_FLOW.json`
  - `home/bn/uarcap_q2_runtime/v3/outputs/vidhalluc_qwen_full/predictions.jsonl`
- **Check:** prompt text vs correct letter, duplicate selection rule, missingness,
  and all pre-frozen exclusions.

## 14. Repository/paper evidence-related potential bugs

- **Issue:** Code review of evaluators, runners, prompt builders, and composers is
  explicitly deferred.
- **Sources:** all `repo:research/uarcap_q2_experiments/v3/scripts/` files; source
  index is in `paper_handoff/14_SOURCE_CODE_INDEX/`.
- **Check:** at minimum `eval_vidhalluc_intervention.py`,
  `run_vidhalluc_mcq_qwen.py`, `run_vidhalluc_mcq_videollama.py`,
  `capst_local_judge.py`, `compose_v3_deliverables.py`, `compose_v3_paper.py`,
  `compose_v3_final_report.py`, and `v3_runner.py`.

## 15. Withdrawn frame-count and modality experiments

- **Issue:** The formal paper must disclose that 32/64-frame and modality-missing
  predictions are absent / withdrawn, while technical pilots preserve specific
  failures.
- **Sources:**
  - `repo:research/uarcap_q2_experiments/v3/protocol/V3_FRAME_PILOTS_RESULTS.md`
  - `repo:research/uarcap_q2_experiments/v3/protocol/V3_INCOMPLETE_ARMS_DECISION.md`
  - `home/bn/uarcap_q2_runtime/v3/outputs/frame32_qwen_pilot/run_receipt.json`
  - `home/bn/uarcap_q2_runtime/v3/outputs/frame64_qwen_pilot/run_receipt.json`
  - `home/bn/uarcap_q2_runtime/v3/logs/v3_frame32_videollama_pilot.log`
  - `home/bn/uarcap_q2_runtime/v3/logs/v3_frame64_videollama_pilot.log`
  - `home/bn/uarcap_q2_runtime/outputs/laptop-20261126-v2/modality/videollama/failures.jsonl`
- **Check:** Qwen 64-frame context-limit errors, Video-LLaMA fixed 16-frame
  positional embedding mismatch, and that no formal claim is made.

## Reviewer packet boundaries

- No new human annotation, adjudication, or video review.
- No GPU inference on the laptop.
- If a genuine bug requires re-inference, produce a server execution request for
  explicit user authorization; do not silently rerun.
