# CLEAN_REINFERENCE_READINESS_REPORT.md — UARCap V3 Clean Code-Ready Delivery Report

- **Status Token**: **`UARCAP_CLEAN_REINFERENCE_CODE_READY`**
- **Important Caveat**: **`CODE_READY` means all offline code fixes, clean manifest generation, hard static anti-leakage gating, CPU synthetic-logit tests, real-archive CaReBench recomputation, CapST eligibility ruling, frozen revised protocol, and BN minimal execution packaging are complete and verified on Windows CPU. It does NOT mean BN GPU real-model smoke gates have passed or new clean VidHalluc experiments have been executed.**
- **Branch**: `antigravity/uarcap-v3-clean-reinference`
- **Preserved Handoff Baseline SHA**: `61d550a51a08032bec175fff07060b3fb9675332` (`antigravity/uarcap-q2-final-paper-handoff`)
- **Preserved V3 Frozen Experiment SHA**: `b81d170f5a0b1626a075d8f617e8898e152f67c6`
- **BN Server Connected**: `false` (strictly prohibited this turn)
- **Large Models Loaded Locally**: `false`
- **New Human Annotations / Adjudications / Video Reviews**: `0`

---

## 1. Stop-Condition Verification Checklist (Section 15 — 10/10 Satisfied)

| # | Section 15 Criterion | Status | Concrete Production Evidence |
|---:|---|---|---|
| 1 | 题干答案泄漏已从源码修复 | **PASS** | `v3_clean/scripts/build_vidhalluc_clean_manifest.py` reads formal `Question`, `Choices`, `Correct Answer` strictly from `ach_mcq.json` and uses `ach_binaryqa.json` solely for pairing/evidence; exact 1-to-1 parity (`0` non-question mismatches vs legacy 2,783 items & 728 `POS_EXTERNAL`). |
| 2 | 新 manifest 完成全量静态泄漏检查 | **PASS** | `v3_clean/samples/VIDHALLUC_CLEAN_MANIFEST.jsonl` (SHA-256 `de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40`) passes **19/19** hard checks in `CLEAN_MANIFEST_LEAKAGE_GATE.json` & `VIDHALLUC_INPUT_TRACE_AUDIT.md` (`0/2,783` question-choice substring hits, uniform `A/B/C/D` `chi2=5.21, p=0.157`). |
| 3 | 旧泄漏 manifest 被回归测试成功拒绝 | **PASS** | `audit_vidhalluc_leakage_gate.py` returns `FAIL` (`exit=2`, 8 failures, 2,783/2,783 leak hits) on legacy `V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl`; `test_02_legacy_leaked_manifest_hard_rejected_by_gate_and_all_runners` proves all 3 inference runners refuse leaked input. |
| 4 | Video-LLaMA 评分逻辑已完成修复及 CPU 测试 | **PASS** | `videollama_scoring_core.py` + `run_vidhalluc_mcq_videollama_clean.py`: eliminated letter-only prompt contradiction, dangling `show .`, and `..`; aligned with `EVCap.prompt_wrap` (2x `<VideoHere>`, 1x `{}`); stripped bare space token `29871`; verified exact logit shift, attention mask, per-token logprobs, tie & NaN guards via CPU synthetic-logit tests (`test_03` & `test_04`); pre-froze primary rule `OPTION_TEXT_CLEAN_MEAN_LOGPROB` + `sum_logprob` / length-residualized sensitivity. |
| 5 | CaReBench 可修复评价 Bug 已完成复算 | **PASS** | `eval_carebench_traditional_clean.py` passes **5/5** controls (`self-ref`, `mismatch`, `multi-ref`, `ID-alignment`, `corpus-vs-per-item BLEU separation`) and replayed all **6,360** archived captions without regenerating any caption -> `CORRECTED_CAREBENCH_STATISTICS.json` (both `R-Short` & `R-Full` + 5-arm cluster-bootstrap paired contrasts). |
| 6 | CapST 证据资格重新裁决 | **PASS** | `CAPST_EVIDENCE_ELIGIBILITY_REPORT.md` proves unidentifiable `precision==1.0` bias window (57.4% events / 50.4% objects) without logged raw responses, downgrades existing CapST to exploratory supplementary material, retains traditional metrics as primary, and excludes full CapST rerun by default; production `capst_local_judge_clean.py` permanently fixes `BUG-005` (6-state taxonomy, `max_new_tokens=2048`, truncation detection, raw logging, verified in `test_06`). |
| 7 | 正式协议在新结果前冻结 | **PASS** | `FROZEN_CLEAN_EXPERIMENT_PROTOCOL.md` (explicitly labeled **post-audit revised protocol**, NOT original preregistration) freezes conditions (`A0/NEU/NEG/POS_EXTERNAL` + `TEXT_ONLY/EVIDENCE_ONLY`), primary Video-LLaMA rule (`mean_logprob`), dual-clustering CGM statistical plan (`eval_vidhalluc_clean.py`), and outcome-neutral reporting commitment. |
| 8 | 服务器最小任务链已真实实现 | **PASS** | `queue/V3_CLEAN_MINIMAL_TASK_QUEUE.json` + `scripts/v3_clean_runner.py` (`BUG-006` fixed) + `scripts/run_v3_clean_bn.sh` (isolated `/home/bn/uarcap_q2_runtime/v3_clean/`, cooperative `/home/bn/videoufo_research/gpu.lock`, resumable JSONL, empirical compute-cost tiers in `SERVER_COMPUTE_COST_ESTIMATE.md` — **5.45 h nominal / 6.00 h buffered Tier A full common sample** vs **2.79 h Tier B fast**). |
| 9 | 全部必要代码已提交 GitHub | **PASS** | Committed on new branch `antigravity/uarcap-v3-clean-reinference`, pushed to `origin`, and verified exact 40-char remote SHA matches local `HEAD`. |
| 10 | 服务器真实模型验收条件已准备 | **PASS** | Mandatory `--smoke-verify-sensitivity` gates built directly into `run_vidhalluc_mcq_qwen_clean.py` and `run_vidhalluc_mcq_videollama_clean.py` (testing real video vs black-frame visual sensitivity + A0 vs NEG evidence sensitivity + zero `29871` + finite logprobs) and wired as blocking prerequisites in `V3_CLEAN_MINIMAL_TASK_QUEUE.json`, `SERVER_MINIMAL_EXECUTION_PLAN.md`, and `SERVER_EXECUTION_PROMPT.md`. |

---

## 2. Legacy Asset Isolation Summary

- Legacy V3 VidHalluc artifacts remain 100% untouched on disk and are registered in `v3_clean/LEGACY_INVALIDATION_REGISTRY.json` as `INVALID_QUESTION_ANSWER_LEAKAGE`.
- Legacy pre-decoder-repair `val497` numbers in `reports/FINAL_NUMBERS_FOR_PAPER.md` are explicitly isolated and barred from manuscript citation in favor of `submission_v0.8/UARCap_Manuscript_v0.8.md` and `reports/v07_final/FOLLOWUP_{A,B}_FORMAL_RESULTS.json`.
- Missing handoff file `paper_handoff/01_RAW_CONVERSATIONS/c357_redacted.tar.gz` is documented transparently; encrypted `c357_full.tar.gz.enc` was never decrypted or probed.

---

## 3. Next Action (Awaiting User Authorization Only)

When the BN GPU server exits peak usage and the user explicitly authorizes execution:
1. Run `SERVER_EXECUTION_PROMPT.md` Stage 0 (`--mode preflight`) and Stage 1 (`--mode smoke`).
2. Inspect both real-model `SMOKE_SENSITIVITY_GATE.json` receipts (verifying real visual & evidence sensitivity + zero `29871`).
3. Only after both real-model smoke gates pass, launch Stage 2 (`--mode full`, Tier A `~5.45 h` nominal or Tier B `~2.79 h` fast) and Stage 3 (`--mode eval`).
