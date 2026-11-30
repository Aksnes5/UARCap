# CLEAN_REINFERENCE_READINESS_REPORT.md — UARCap V3 Clean Deployment-Ready Report

- **Status Token**: **`UARCAP_CLEAN_REINFERENCE_DEPLOYMENT_READY`**
- **Scope Caveat (MANDATORY)**: **`DEPLOYMENT_READY` represents completion and CPU verification of all code fixes, manifest-driven integrity gates, multi-way statistical estimators, hardened runner, offline maintenance patrol, systemd user units, and safe worktree deployment scripts on Windows laptop. Real-model GPU technical smoke acceptance and live systemd installation still require authorized BN server execution.**
- **Branch**: `antigravity/uarcap-v3-clean-reinference`
- **Prior Code-Ready Commit**: `277901b0726ea5f7ce55412ec77a175d146ecb79`
- **Preserved Handoff Baseline**: `61d550a51a08032bec175fff07060b3fb9675332` (`antigravity/uarcap-q2-final-paper-handoff`)
- **Preserved V3 Frozen Baseline**: `b81d170f5a0b1626a075d8f617e8898e152f67c6`
- **Frozen Clean Manifest SHA-256**: `de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40` (unchanged)
- **Preferred Execution Tier**: **Tier A Dual-Model Full Common Sample** (`9,077` Qwen formal + `9,077` Video-LLaMA formal + `4,239` Qwen no-video diagnostics = **`22,393`** formal & diagnostic records)
- **BN Server Connected**: `false` | **Large Models Loaded Locally**: `false` | **New Human Annotations**: `0`

---

## 1. Summary of Pre-Deployment Blocking Fixes Completed in This Round

| # | Blocking Issue Addressed | Production Implementation | Verification |
|---:|---|---|---|
| 1 | **P0: Prediction-derived denominator & missing formal integrity gate** | `v3_clean/scripts/prediction_integrity.py` + upgraded `eval_vidhalluc_clean.py` | Manifest-driven frozen denominators (`2,783` / `728` / `9,077` / `4,239` / `22,393`); 5-category outcome taxonomy (`VALID_PREDICTION`, `VALID_TIE`, `PARSE_FAILURE`, `RUNTIME_ERROR`, `MISSING_RECORD`); separate complete-case sensitivity; strict rejection of missing rows, conflicting duplicates, wrong manifest/source SHA, wrong model ID, CPU mock, and partial receipts (`tests 08–10`). |
| 2 | **P0: Flawed `f"{ea}\|{eb}"` evidence-source clustering** | Upgraded `eval_vidhalluc_clean.py::multi_way_cgm_inference` + `FROZEN_CLEAN_EXPERIMENT_PROTOCOL.md` | Explicitly separates `query_source`, `arm_a_evidence_source`, and `arm_b_evidence_source` via exact 1/2/3-way CGM inclusion-exclusion + PSD floor + dimension-wise 1-way SEs + dimension-wise cluster bootstrap envelope CI + Holm FWER across both primary contrasts and Model × Condition interactions (`test_12` proves 3-way CGM captures >1.4x SE missed by naive `ea\|eb`). |
| 3 | **P0: Unattended runner gaps (no auto-retry, infinite PENDING idle, weak kill, dry-run pollution)** | Hardened `v3_clean/scripts/v3_clean_runner.py` | Single-instance lock, version-bound state/artifact checks, atomic fsynced saves, 60s heartbeat, live JSONL progress monitor, bounded exponential retry/backoff (`RETRY_WAIT`), process-group `killpg` termination, upstream failure -> `BLOCKED_DEPENDENCY`, independent task continuation, `allow_partial_depends_on` partial evaluation, distinct `ALL_DONE`/`PARTIAL_DONE`/`FAILED` exit with zero infinite loop, and strict `.dryrun.json` isolation (`test_13`). |
| 4 | **P0: Restoring 30-minute systemd user maintenance** | `v3_clean/services/uarcap-v3-clean-{runner.service,maintenance.service,maintenance.timer}` + `v3_clean/scripts/v3_clean_maintenance.py` + `v3_clean/scripts/install_v3_clean_services.sh` | Complete offline user-level systemd deployment bundle (`Linger=yes`, `OnUnitActiveSec=30min`, `Persistent=true`, `CUDA_HOME` + `nvidia/cu13/lib`), checks legacy `uarcap-v3-*` to prevent duplicate scheduling without deleting legacy files, reuses `/home/bn/videoufo_research/gpu.lock`, zero root/network/ToDesk/Sunlogin/Wi-Fi/Legal RAG interference (offline patrol verified in `test_13`; not yet installed on BN). |
| 5 | **P1: Conflating technical smoke failure with scientific robustness** | Upgraded `run_vidhalluc_mcq_qwen_clean.py` & `run_vidhalluc_mcq_videollama_clean.py` | Strictly separates blocking `technical_interface_checks` (input trace, non-degenerate frames, visual embedding L2 diff, continuous logit shift > `1e-5`, zero `29871`, finite scores) from `scientific_diagnostics_non_blocking` (argmax flip rates); `test_14` proves 0 scientific effect still passes technical smoke gate. |
| 6 | **P1: No-video diagnostics missing from combined evaluation** | Upgraded `eval_vidhalluc_clean.py` + `V3_CLEAN_MINIMAL_TASK_QUEUE.json` (`v3c_07`) | Formally passes `text_only_clean_full/diagnostic_predictions.jsonl` + receipt into `v3c_07`, computing frozen `Qwen_A0 − TEXT_ONLY (2,783)`, common-728 `EVIDENCE_ONLY_{POS,NEG} − TEXT_ONLY`, Real-Video vs Evidence-Only, transition matrices, and cluster CIs (`test_04_and_11`). |
| 7 | **P1: Unsafe `git reset --hard` & missing strict version binding** | Upgraded `run_v3_clean_bn.sh`, `SERVER_EXECUTION_PROMPT.md`, `SERVER_MINIMAL_EXECUTION_PLAN.md`, all runners | Replaced `git reset --hard` with isolated Git worktree `/home/bn/uarcap_q2_v3_clean_deploy`, mandatory `--expected-sha` exact 40-char check, `V3_CLEAN_DEPLOYMENT_BINDING.json`, and `source_git_sha` / `manifest_file_sha256` / `queue_sha256` / `checkpoint_sha256` binding refusing cross-version reuse. |

---

## 2. End-to-End CPU Regression Test Status

- **Suite**: `research/uarcap_q2_experiments/v3_clean/tests/test_v3_clean_end_to_end.py`
- **Result**: **`13/13 PASSED` (`7.17 s`, 0 failures, 0 GPU calls)** — full receipt in `END_TO_END_CPU_REGRESSION_RECEIPT.json`.

---

## 3. Readiness Boundary

All offline engineering and deployment blockers are resolved and frozen on `antigravity/uarcap-v3-clean-reinference`. No server commands have been executed. Awaiting explicit user authorization to pull the exact 40-char SHA into an isolated BN worktree, pass real-model GPU technical smoke gates, and start the Tier A user-level systemd runner + 30-minute maintenance timer.
