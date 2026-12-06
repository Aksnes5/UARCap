# Scientific Preflight Checklist — UARCap V3.0 (Stage 0 Windows + Stage 1 Server)

## Stage 0: Completed & Verified on Windows Ultrabook (CPU Only)

- [x] **Split Partition Invariant**: `test2990` (2,990) = `dev300` (300) $\sqcup$ `test2690` (2,690); exact LF-SHA256 locked in `ASSET_REUSE_MANIFEST.json`.
- [x] **Historical Baseline Reuse Verification**: All `8/8` frozen Text-only baseline prediction files (`msrvtt_orig` & `videoufo_full` $\times k \in \{1,3,5,7\}$) verified against exact 2,990 IDs and `MANIFEST.json` LF-SHA256 (`70.792` vs paper `70.75`; never mixed with `72.20` fusion).
- [x] **Legacy Retrieval Clip-ID Leakage Confirmed & Fixed**: Audited committed `external_test_10k_top20.json` (`2,107/6,000` entries, `68,983/75,515` clips leaked); replaced with strict per-scale `retrieval_nested_fixed.py` + `classify_retrieval_repair_impact`.
- [x] **Legacy `eval_textonly_original.py` Audited**: Confirmed omission of `model.eval()` and silent `load_state_dict(strict=False)`; fixed via explicit key logging + isolated 30-video `textonly_evalmode_audit` probe while preserving faithful baseline `config_id`.
- [x] **P6 Fusion Silent Zero-Visual Bug Audited & Fixed**: Discovered string-lookup collapse in `EVCap.fusion_train` when text is filtered; fixed via `DecoupledFusionAdapter` (`fusion_and_cross_dataset.py`).
- [x] **QFES Four-Tier Gates & Anti-Leakage Enforcement**: Verified zero `test2690` access, SVO/negation protection, conservative fallback, self-excluded & duplicate-downweighted Signal 2, calibrated Signal 1, and cross-method token budget matching.
- [x] **Adaptive Budget Continuity**: Historical `similarity_gap` ported verbatim as `hist_simgap_fair` baseline; new `A1/A2/A3` calibrated strictly on `dev300`; Oracle strictly labeled `EXPLORATORY_UPPER_BOUND_NON_DEPLOYABLE`.
- [x] **Statistical Discipline**: Per-sample clustered bootstrap + corpus-level cluster-resampled BLEU-1..4 + per-query `F2-A/F2-B` pooling (no `2N` inflation) + direct paired DiD + separated Holm-Bonferroni.
- [x] **9-State DAG & 5-Scenario Capacity Audit**: Verified all 5 single-factor stress tests (`S1..S5`) exceed 120h without artificial padding; `SCIENTIFIC_FAIL` & `BLOCKED_BY_ASSET` isolate downstream dependents cleanly without blocking independent branches.
- [x] **Delivery & Line-Ending Safety**: Pure LF endings verified on all `*.sh`; prohibited patterns (`*.pt`/`*.mp4`/`*.npy`/secrets/`EVCapCode`) & 45 MB limit audited (`safe=True`).

## Stage 1: Mandatory Ubuntu Server Preflight Before Formal GPU Execution

- [ ] Run `scripts/server_preflight.py --mode server` and verify `PREFLIGHT_RECEIPT.json` (`overall_pass == true`, `disk_free_gb >= 50.0`).
- [ ] Complete all 10 `SERVER_PREFLIGHT_REQUIRED` checks (`SP01..SP10`) documented in [`SERVER_PREFLIGHT_REQUIRED.md`](SERVER_PREFLIGHT_REQUIRED.md).
- [ ] Confirm `/home/bn/videoufo_research/gpu.lock` status (respect active unrelated jobs; never `kill -9`).
- [ ] Confirm offline caches (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) and `en_core_web_lg` / `pycocoevalcap` import cleanly.
- [ ] Wait for independent review sign-off before executing `scripts/start_v3_research.sh`.
