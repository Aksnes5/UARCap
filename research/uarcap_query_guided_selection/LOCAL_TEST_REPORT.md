# UARCap V3.0 — Windows Local CPU Verification Report

- **Protocol Version**: `3.0.0-frozen-20261206`
- **Generated (UTC)**: `2026-12-06T03:59:00.476614+00:00`
- **Host Environment**: `Windows-10-10.0.26200-SP0`, Python `3.11.9`
- **Pytest Exit Code**: `0`
- **Shell Script Pure-LF Violations**: `0`
- **Delivery Safety Audit (`<=45MB` & Prohibited Assets)**: `safe=True`, `files_checked=99`, `violations=0`

> [!IMPORTANT]
> Local CPU verification tests algorithmic invariants, statistical correctness, DAG state transitions, crash recovery, and safety guards using synthetic/mock fixtures and committed repo manifests. **Zero real GPU inference, zero X-CLIP CUDA encoding, and zero server checkpoint loading occurred locally.** All 10 server-only verification gates are explicitly cataloged in `SERVER_PREFLIGHT_REQUIRED.md`.

## 1. Frozen Artifact Counts & GPU Capacity Summary

- **Total DAG Tasks**: `249` (`core=114`, `extended=135`)
- **Core Pool New Formal GPU Runs**: `89` (+ `8` locally SHA-256 & 2990-ID verified historical baseline runs)
- **Extended / Reserve Pool Formal GPU Runs**: `119`
- **Total New Formal GPU Runs**: `208` (`216` total configurations including 8 verified reused baseline runs)
- **Nominal Total Theoretical Capacity**: `289.84 h` (Core `127.91 h` + Extended `161.94 h`)
- **QFES-Independent Guaranteed Capacity**: `246.75 h`
- **All 5 Single-Factor Stress Tests >= 120h**: `True`

| Stress-Test Scenario | Estimated GPU Hours |
|---|---:|
| `S1_nominal_historical_throughput` | `289.84 h` |
| `S2_two_x_faster_inference` | `147.69 h` |
| `S3_heavy_extra_reuse_minus_16_runs` | `267.84 h` |
| `S4_qfes_extension_gate_fails_independent_only` | `246.75 h` |
| `S5_cross_dataset_and_model_assets_missing` | `249.55 h` |
| `S6_combined_qfes_fail_and_p6_p7_p9_missing` | `226.65 h` |

## 2. Committed Repository Audits Verified Locally

- **Frozen Splits Verified**: `test2990=2990`, `dev300=300`, `test2690=2690`, disjoint & exact union.
- **Historical Baseline Reuse Verified**: `8/8` files passed exact 2990-ID + LF-SHA256 validation.
- **Nested Chain A Manifests Verified**: `strictly_nested=True`.
- **Legacy 10K `retrieve_nested.py` Leakage Confirmed**: `leaked_entries=2107`, `leaked_clips=68983` (eliminated in `retrieval_nested_fixed.py`).
- **Legacy `eval_textonly_original.py` Audit**: `calls_model_eval=False`, `uses_strict_false=True`.

## 3. Full Pytest Output

```text
============================= test session starts =============================
platform win32 -- Python 3.11.9, pytest-9.1.1, pluggy-1.6.0 -- C:\Users\28386\AppData\Local\Programs\Python\Python311\python.exe
cachedir: .pytest_cache
rootdir: D:\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection
configfile: pyproject.toml
plugins: anyio-4.14.2, asyncio-1.4.0
asyncio: mode=Mode.STRICT, debug=False, asyncio_default_fixture_loop_scope=None, asyncio_default_test_loop_scope=function
collecting ... collected 21 items

..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_adaptive_budget_and_p8.py::test_adaptive_policies_abstain_and_anti_leakage_calibration PASSED [  4%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_adaptive_budget_and_p8.py::test_p8a_redundancy_control_and_p8b_observational_downgrade PASSED [  9%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_dag_priority_recovery_and_capacity.py::test_frozen_v3_matrix_counts_and_five_stress_scenarios_exceed_120h PASSED [ 14%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_dag_priority_recovery_and_capacity.py::test_priority_ordering_scientific_fail_and_asset_block_isolation_with_backfill PASSED [ 19%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_dag_priority_recovery_and_capacity.py::test_crash_recovery_from_running_and_disk_guard_and_mock_dispatcher PASSED [ 23%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_fusion_msvd_vidhalluc_adapters.py::test_p6_decoupled_fusion_adapter_prevents_silent_zero_visual_collapse PASSED [ 28%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_fusion_msvd_vidhalluc_adapters.py::test_p7_msvd_authentic_gate_and_p9_vidhalluc_manifest PASSED [ 33%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_fusion_msvd_vidhalluc_adapters.py::test_identical_input_registry_and_shard_verification PASSED [ 38%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_qfes_filter_and_gates.py::test_svo_negation_protection_and_conservative_fallback PASSED [ 42%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_qfes_filter_and_gates.py::test_signal2_self_exclusion_and_near_duplicate_downweighting PASSED [ 47%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_qfes_filter_and_gates.py::test_qfes_six_methods_budget_matching_seed_repro_and_four_tier_gates PASSED [ 52%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_reranking_exactness.py::test_rouge_formulas_exact_beta_and_self_exclusion PASSED [ 57%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_reranking_exactness.py::test_rankings_original_d_cf_deterministic_and_consistent PASSED [ 61%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_reranking_exactness.py::test_refuses_to_fabricate_msrvtt_top20_from_top7 PASSED [ 66%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_retrieval_and_nested_chains.py::test_nested_chain_strict_nesting_and_independence PASSED [ 71%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_retrieval_and_nested_chains.py::test_retrieval_fixed_eliminates_clip_id_leakage_and_checks_embedding_equiv PASSED [ 76%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_retrieval_and_nested_chains.py::test_legacy_committed_10k_clip_leakage_is_reproduced PASSED [ 80%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_retrieval_and_nested_chains.py::test_repair_impact_classifier_distinguishes_metadata_vs_rank_vs_text_and_fp16_ties PASSED [ 85%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_stats_diagnostics_watchdog_delivery.py::test_statistical_suite_holm_corpus_bleu_seed_pooling_and_did PASSED [ 90%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_stats_diagnostics_watchdog_delivery.py::test_all_18_diagnostics_and_publication_figures PASSED [ 95%]
..\..\Antigravity\UARCap_Query_Guided_Selection\research\uarcap_query_guided_selection\tests\test_stats_diagnostics_watchdog_delivery.py::test_watchdog_auto_stop_and_delivery_safety_and_retry_queue PASSED [100%]

============================= 21 passed in 18.78s =============================
```
