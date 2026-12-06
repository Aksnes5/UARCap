# Local Verification & Unit Test Report (Windows Ultrabook)

- **Generated UTC**: `2026-12-06T03:29:22.892291+00:00`
- **Execution Environment**: Windows ultrabook (CPU-only offline development; zero GPU inference executed)
- **Pytest Exit Code**: `0` (`PASS`)

> **Scientific Integrity Notice**: All tests below verify software logic, mathematical exactness, synthetic retrieval/ranking/filtering invariants, DAG crash recovery, non-leakage constraints, and frozen repository manifests on CPU. Items requiring real Ubuntu server GPU checkpoints, spaCy `en_core_web_lg`, Vicuna tokenizer, X-CLIP weights, or VideoUFO dense `.npy` embeddings are explicitly marked **`SERVER_PREFLIGHT_REQUIRED`** and are NOT claimed as completed real experiments.

## 1. Frozen Planning Artifact Generation Summary

- `ASSET_REUSE_MANIFEST.json`: `8/8` baseline predictions verified locally (2,990 exact IDs, non-empty, LF SHA-256 matches `original_paper_faithful_baseline/MANIFEST.json`).
- `FROZEN_EXPERIMENT_MATRIX.json`:
  - Main pool formal configs: `129` (`8` reused `SKIPPED_VALIDATED` + `121` new GPU runs: P0=`20`, P1 D/CF=`56`, P1 k=0=`1`, P2=`20`, P3=`24`).
  - Pre-frozen Reserve pool: Reserve A=`24`, Reserve B=`12`, Reserve C=conditional MSVD authentic Text-only gate.
- `TASK_DAG.json`: `185` total DAG nodes (`145` main + `40` reserve).
- `GPU_BUDGET_ESTIMATE.json`: Main pool nominal estimate `169.36` GPU hours (sensitivity `130.64`h at 1.05h/run to `179.04`h at 1.45h/run).

## 2. Historical Repo Risks Quantified Locally

1. **Legacy `retrieve_nested.py` Out-of-Manifest `clip_id` Leakage (Confirmed on Real Committed Asset)**:
   - Audited `research/original_paper_faithful_baseline/evidence/retrieval_validation/external_test_10k_top20.json` against `manifests/clips_10k.tsv`:
   - `leaked_entries=2107/6000`, `leaked_clips=68983/75515`.
   - Fixed in `src/uarcap_120h/retrieval_nested_fixed.py` with mandatory post-retrieval strict membership audit (`leaked_entries == 0`, `leaked_clips == 0`).
2. **Legacy `eval_textonly_original.py` Inference Mode & Key-Loading Audit**:
   - `RISK_DETECTED: eval_textonly_original.py omits model.eval() and does not log missing/unexpected keys from load_state_dict(strict=False). Formal runs preserve faithful config_id='textonly_orig_v2_faithful' while logging full load keys and running an isolated 30-video eval-mode parity audit (config_id='textonly_evalmode_audit') during server preflight.`
3. **Legacy `queue_textonly_v2.sh` False `QUEUE_V2_DONE` Risk**:
   - Replaced by `DAGOrchestrator` with 7 explicit states and terminal verdicts (`ALL_COMPLETE_VERIFIED`, `COMPLETE_WITH_DEPENDENCY_BLOCKS`, `PARTIAL_COMPLETE_WITH_FAILURES`).

## 3. Items Explicitly Marked `SERVER_PREFLIGHT_REQUIRED`

- Original `train_evcap_top7_bs1_prompt.pt` SHA-256, `missing_keys`/`unexpected_keys` logging, and 30-video `eval()` vs `train()` parity probe.
- 30-video Sharded Checkpoint Invariance Gate (`SHARD_INVARIANCE_PASS` required before enabling mid-run sharded resume).
- `videoufo_brief_text_fp16.npy` exact duplicate-caption embedding equivalence verification across all 1,091,712 VideoUFO rows.
- Authentic raw un-reranked MSR-VTT Top-20 provenance check (`msrvtt_train_allGT_avg_frames_xclip_retrieve_20_captions_no_duplicate_sim_scores_with_video_ids.json`).
- Server `spacy` (`en_core_web_lg`) + original `SimpleTokenizer` exact match check against frozen MSR-VTT `video0/video7010/video7011` phrase-ROUGE scores.
- P2 `dev300` real X-CLIP span scoring stability check and finite-grid parameter freeze prior to any `test2690` evaluation.
- Reserve C authentic MSVD Text-only checkpoint verification (strictly forbidding MSR-VTT checkpoint substitution).
- Real GPU execution of all pending inference tasks and real `pycocoevalcap` CIDEr/BLEU/METEOR/ROUGE-L scoring.

## 4. Exact Pytest Output

```text
============================= test session starts =============================
platform win32 -- Python 3.11.9, pytest-9.1.1, pluggy-1.6.0 -- C:\Users\28386\AppData\Local\Programs\Python\Python311\python.exe
cachedir: .pytest_cache
rootdir: D:\Antigravity\UARCap_120h_Controlled_Research\research\uarcap_120h_controlled_research
configfile: pyproject.toml
plugins: anyio-4.14.2, asyncio-1.4.0
asyncio: mode=Mode.STRICT, debug=False, asyncio_default_fixture_loop_scope=None, asyncio_default_test_loop_scope=function
collecting ... collected 29 items

tests/test_asset_reuse_and_preflight.py::test_frozen_splits_exact_partition_and_zero_overlap PASSED [  3%]
tests/test_asset_reuse_and_preflight.py::test_asset_reuse_verifies_8_baseline_runs_and_rejects_corrupted_predictions PASSED [  6%]
tests/test_asset_reuse_and_preflight.py::test_split_slicing_on_real_reused_baseline_without_gpu PASSED [ 10%]
tests/test_asset_reuse_and_preflight.py::test_preflight_local_dry_run_flags_server_required_and_detects_legacy_risks PASSED [ 13%]
tests/test_asset_reuse_and_preflight.py::test_reserve_c_msvd_forbids_fusion_or_msrvtt_substitution PASSED [ 17%]
tests/test_dag_orchestrator_and_recovery.py::test_frozen_matrix_and_dag_exact_counts PASSED [ 20%]
tests/test_dag_orchestrator_and_recovery.py::test_dag_dependency_isolation_and_no_deceptive_done PASSED [ 24%]
tests/test_dag_orchestrator_and_recovery.py::test_dag_retries_crash_recovery_and_reserve_activation PASSED [ 27%]
tests/test_dag_orchestrator_and_recovery.py::test_sharded_checkpoint_never_promotes_partial_or_corrupt_shards PASSED [ 31%]
tests/test_dag_orchestrator_and_recovery.py::test_dag_disk_guard_and_permanent_failure_verdict PASSED [ 34%]
tests/test_delivery_and_watchdog.py::test_watchdog_distinguishes_legitimate_compute_from_crashes_and_deadlocks PASSED [ 37%]
tests/test_delivery_and_watchdog.py::test_milestone_delivery_packaging_and_prohibited_upload_guard PASSED [ 41%]
tests/test_fine_grained_filter.py::test_decomposition_preserves_order_and_protects_core_and_negation PASSED [ 44%]
tests/test_fine_grained_filter.py::test_all_five_methods_integrity_order_budget_and_signal_selectivity PASSED [ 48%]
tests/test_fine_grained_filter.py::test_p2_dev300_selection_blocks_test2690_leakage PASSED [ 51%]
tests/test_nested_manifests_and_retrieval.py::test_independent_nested_chains_strict_nesting_and_independence PASSED [ 55%]
tests/test_nested_manifests_and_retrieval.py::test_fixed_nested_retrieval_zero_out_of_manifest_clip_leakage PASSED [ 58%]
tests/test_nested_manifests_and_retrieval.py::test_duplicate_caption_embedding_divergence_detected PASSED [ 62%]
tests/test_nested_manifests_and_retrieval.py::test_top20_set_vs_rank_fp16_near_tie_comparison PASSED [ 65%]
tests/test_nested_manifests_and_retrieval.py::test_repo_real_manifests_strictly_nested PASSED [ 68%]
tests/test_reranking_exactness.py::test_pycocoevalcap_rouge_exact_parity PASSED [ 72%]
tests/test_reranking_exactness.py::test_historical_d_sentence_rouge_formula_and_tiebreak PASSED [ 75%]
tests/test_reranking_exactness.py::test_original_vs_d_vs_cf_share_same_top20_and_distinguish_consensus_vs_sim PASSED [ 79%]
tests/test_reranking_exactness.py::test_original_includes_self_match_unlike_historical_d PASSED [ 82%]
tests/test_reranking_exactness.py::test_msrvtt_raw_top20_refuses_fabricating_from_top7 PASSED [ 86%]
tests/test_stats_and_diagnostics.py::test_holm_bonferroni_exact_step_down PASSED [ 89%]
tests/test_stats_and_diagnostics.py::test_source_clustered_paired_diff_and_formal_interaction PASSED [ 93%]
tests/test_stats_and_diagnostics.py::test_unified_statistical_suite_separates_confirmatory_and_exploratory PASSED [ 96%]
tests/test_stats_and_diagnostics.py::test_evidence_diagnostics_metrics PASSED [100%]

============================= 29 passed in 13.66s =============================

```
