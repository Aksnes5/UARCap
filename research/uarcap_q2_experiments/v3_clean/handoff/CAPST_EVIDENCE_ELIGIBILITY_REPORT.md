# CAPST_EVIDENCE_ELIGIBILITY_REPORT.md — Existing CapST Evidence Eligibility Ruling

## 1. Executive Ruling

- **Disposition of existing `v3/outputs/capst_local_full` (6,360 rows)**: **DOWNGRADED TO EXPLORATORY SUPPLEMENTARY EVIDENCE ONLY (withdrawn from primary paper claims).**
- **Primary caption-evaluation evidence for CaReBench**: **Corrected traditional reference-consistency metrics (`CORRECTED_CAREBENCH_STATISTICS.json`: R-Short CIDEr-D / ROUGE-L / sentence & corpus BLEU, plus R-Full ROUGE-L / METEOR / SPICE / CIDEr-No-Gaussian with explicit implementation & scale separation).**
- **Server rerun decision**: **DO NOT rerun full `capst_local_full` by default** (saves ~2.93 GPU hours observed in legacy `V3_RUNNER_STATE.json` [`10,535.3 s`]).

## 2. Forensic Audit of Why Historical CapST Cannot Be Recovered Post-Hoc

In legacy `v3/scripts/capst_local_judge.py`:
1. **Truncation bug (L173)**: `max_new_tokens=768` truncated Gemma-3-27B JSON outputs on `objects_recall` for 4 videos containing 18–26 GT objects (`carebench_v_00009800_0` [26], `carebench_v_00002203_4` [21], `carebench_v_00002219_6` [18], `carebench_v_00010671_11` [18]), producing all 8 unique parse failures that fanned out via deduplication to 32 incomplete rows (`6,360 − 6,328 = 32`, 100% missing `objects_recall`).
2. **Silent `precision = 1.0` inflation bug (L263–290)**: When `extract_items(...)` failed to parse (`None`), the script silently replaced `None` with `[]`, and when `pe == []` or `po == []`, it assigned literal `events_precision = 1.0` / `objects_precision = 1.0` without calling the NLI judge.
3. **Unlogged raw artifacts (L359–369)**: Neither the raw Gemma judge responses nor the extracted `pred_events` / `pred_objects` lists were persisted in `capst_local_per_item.jsonl`!

### Quantifying the Unidentifiable Bias Window on Existing 6,360 Rows

Direct inspection of `extracted/assets/uarcap_q2_runtime/v3/outputs/capst_local_full/capst_local_per_item.jsonl` shows:

| Group | n | `events_precision == 1.0` | `objects_precision == 1.0` | Incomplete (`capst_mean_f1 is None`) |
|---|---:|---:|---:|---:|
| Qwen formal A0 / A1 / A7 | 600 each | 305 (50.8%) / 305 (50.8%) / 295 (49.2%) | 222 (37.0%) / 233 (38.8%) / 236 (39.3%) | 3 / 3 / 3 |
| Qwen budget A3 / A5 | 600 each | 297 (49.5%) / 302 (50.3%) | 226 (37.7%) / 240 (40.0%) | 3 / 3 |
| Video-LLaMA formal A0 / A1 / A7 | 600 each | 384 (64.0%) / 404 (67.3%) / 401 (66.8%) | 378 (63.0%) / 388 (64.7%) / 386 (64.3%) | 2 / 3 / 3 |
| Video-LLaMA budget A3 / A5 | 600 each | 395 (65.8%) / 391 (65.2%) | 380 (63.3%) / 388 (64.7%) | 3 / 3 |
| Qwen length A0 / A1 / A7 | 120 each | 57 (47.5%) / 56 (46.7%) / 60 (50.0%) | 42 (35.0%) / 42 (35.0%) / 44 (36.7%) | 1 / 1 / 1 |
| **Total** | **6,360** | **3,652 (57.4%)** | **3,205 (50.4%)** | **32 (0.50%)** |

Because short 7.6–8.3 word Video-LLaMA captions frequently contain 0–1 explicit atomic objects or events, a substantial (but post-hoc unquantifiable!) fraction of those `63%–67%` `precision == 1.0` rows in Video-LLaMA (and `37%–51%` in Qwen) could reflect valid empty extractions `[]` or extraction parse failures rather than verified 100% entailment. Recomputing arithmetic averages from `capst_local_per_item.jsonl` matches legacy tables to 6 decimals, **but arithmetic reproducibility does NOT verify the underlying scoring semantics**.

## 3. Production Code Fix Completed (`v3_clean/scripts/capst_local_judge_clean.py`)

Although full CapST is NOT scheduled on BN by default, the production script `capst_local_judge_clean.py` permanently fixes `BUG-005`:
- Explicit 6-state component status taxonomy: `OK_SCORED`, `OK_ZERO_MATCH`, `VALID_EMPTY_EXTRACTION`, `EXTRACTION_PARSE_FAILURE`, `NLI_JSON_PARSE_FAILURE`, `OUTPUT_TRUNCATED`, `NO_REFERENCE_FACTS`.
- **Forbidden behavior eliminated**: Neither `EXTRACTION_PARSE_FAILURE` nor `VALID_EMPTY_EXTRACTION` can ever produce `precision = 1.0`. Default empty-extraction convention is `NA_WITH_COVERAGE_DISCLOSURE` (`precision = None`, reported alongside exact valid-extraction coverage); an alternative `--empty-extraction-policy ZERO` assigns `0.0`.
- `max_new_tokens = 2048` default, explicit truncation detector (`finish_reason == "length"`, token cap, or unclosed JSON braces), bounded retries (`--max-retries 2`), full cache key, and mandatory persistence of `raw_judge_calls.jsonl` + `pred_events`/`pred_objects`.

## 4. Paper Reporting Rule

1. **Primary CaReBench results** must rely on the verified traditional reference-consistency metrics (`R-Short` & `R-Full`, clearly separating `PURE_PYTHON_WHITESPACE_LOWER` vs `OFFICIAL_PYCOCOEVALCAP_PTB`).
2. **Legacy CapST (`v3/outputs/capst_local_full`)** may appear ONLY in an appendix/exploratory note with explicit disclosure that: (a) it is a local Gemma-3-27B reproduction (not official Azure GPT-4 CapST), (b) raw responses and extracted lists were not persisted, and (c) empty/failed extractions were scored as `1.0`, rendering exact precision bias unidentifiable.
3. No CapST GPU rerun is justified unless a journal reviewer explicitly requests a re-judged subset with the fixed script.
