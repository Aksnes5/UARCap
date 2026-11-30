# FROZEN_CLEAN_EXPERIMENT_PROTOCOL.md — Post-Audit Revised Clean VidHalluc Protocol (Deployment-Frozen v2)

> **PROTOCOL CLASSIFICATION (MANDATORY TRANSPARENCY)**:
> This document is a **POST-AUDIT REVISED EXPERIMENTAL PROTOCOL** frozen *after* discovering `BUG-001` (100% question-answer leakage) and `BUG-002` (Video-LLaMA prompt contradiction & bare space token `29871`) during independent scientific audit, and **BEFORE any clean GPU inference is executed**. All denominator rules, multi-way clustering estimators, interaction tests, and scoring rules below are frozen strictly prior to observing any clean GPU outputs. It MUST NEVER be represented as an original pre-study preregistration.

---

## 1. Core Scientific Question

> **When the ground-truth action is NOT leaked in the MCQ question stem, how does controlled external action text (conflicting `NEG`, label-disjoint `NEU`, or clip-disjoint supporting `POS_EXTERNAL`) affect closed-form video action recognition relative to zero external evidence (`A0`), across a modern MLLM (`Qwen3.8-27B-FP8`) and a frozen historical video-captioner (`EVCap / Video-LLaMA 7B`)?**

---

## 2. Frozen Clean Sample, Tier A Expected Counts & Strict Denominator Rule

- **Manifest**: `research/uarcap_q2_experiments/v3_clean/samples/VIDHALLUC_CLEAN_MANIFEST.jsonl`
- **Manifest SHA-256**: `de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40`
- **1-to-1 Legacy Parity**: Exact 1-to-1 alignment with the 2,783 frozen V3 items (`VIDHALLUC_LEGACY_TO_CLEAN_ITEM_MAP.json`, 0 non-question variable mismatches).
- **Tier A Frozen Expected Counts (Preferred Execution Plan — Both Models Full Common Sample)**:
  - Per model formal arms: `A0 = 2,783`, `NEU = 2,783`, `NEG = 2,783`, `POS_EXTERNAL = 728` → **`9,077`** records per model.
  - Both models combined formal arms (`Qwen3.8-27B-FP8` + `EVCap/Video-LLaMA`): **`18,154`** records.
  - Qwen no-video diagnostics: `TEXT_ONLY = 2,783`, `EVIDENCE_ONLY_POS_EXTERNAL = 728`, `EVIDENCE_ONLY_NEG = 728` → **`4,239`** records.
  - **Grand Total Tier A Formal + Diagnostic Records**: **`22,393`** (excluding 30-item technical smoke runs).
- **Manifest-Driven Denominator Rule (Fixes `DEPLOY-BLOCKER-001`)**:
  - Primary evaluation denominators are built **strictly from `VIDHALLUC_CLEAN_MANIFEST.jsonl`** (`2,783` / `728`), NEVER from rows present in prediction files.
  - Every expected `(item_id, condition/diagnostic)` key is classified into 5 mutually exclusive outcomes:
    1. `VALID_PREDICTION` (`ok=True`, valid `A/B/C/D`)
    2. `VALID_TIE` (`ok=True`, exact score tie within `1e-12`, `parsed_letter=None`)
    3. `PARSE_FAILURE` (`ok=True`, unparseable output)
    4. `RUNTIME_ERROR` (`ok=False`, decode/generation failure)
    5. `MISSING_RECORD` (absent from prediction file)
  - All non-`VALID_PREDICTION` outcomes (`VALID_TIE`, `PARSE_FAILURE`, `RUNTIME_ERROR`, `MISSING_RECORD`) are counted as **incorrect (`0`)** in the frozen primary denominator, with exact lower/upper bounds (`[all unresolved wrong, all unresolved right]`) AND a clearly labeled **secondary complete-case sensitivity** (`contrasts_complete_case_secondary`) reported alongside.
  - Strict integrity validation (`prediction_integrity.py`) blocks formal acceptance if any conflicting duplicate predictions, legacy `vh3_*` IDs, `CPU_MOCK_TEST` backend rows, manifest/source SHA mismatches, wrong model IDs, or partial receipts exist.

---

## 3. Technical Smoke Gate vs. Non-Blocking Scientific Diagnostics (Fixes `DEPLOY-BLOCKER-002`)

Before launching full Tier A compute, both models run a 30-item real-GPU technical smoke check (`--smoke-verify-sensitivity`):
- **Blocking `technical_interface_checks` ONLY** determine `gate_status`:
  - **Qwen**: leakage gate pass; decoded frames non-degenerate (`pixel_std > 1.0`) & all 16 images attached; distinct `A0`/`NEG` prompt traces containing exact `negative_action`; zero runtime/decode errors; valid letter parse rate ≥ 95%.
  - **Video-LLaMA**: leakage gate pass; visual encoder + Q-Former embedding delta `visual_embedding_mean_l2_diff_real_vs_black > 1e-4` AND continuous logit shift `visual_mean_l1_logprob_shift > 1e-5`; evidence prompt trace + continuous logit shift `evidence_mean_l1_logprob_shift > 1e-5`; **zero bare SentencePiece space token (`29871`)**; zero non-finite scores or runtime errors.
- **Non-blocking `scientific_diagnostics_non_blocking`** (reported in full, NEVER used to block formal runs):
  - Discrete argmax flip rates between real vs black frames and between `A0` vs `NEG`, `A0` longest-option rate, and letter distribution. A genuinely robust model exhibiting zero argmax flips on 30 smoke items will NOT be misclassified as an engineering failure.

---

## 4. Pre-Frozen Video-LLaMA Scoring Rule & Sensitivity Analyses

- **Primary Rule (frozen pre-GPU)**: **`OPTION_TEXT_CLEAN_MEAN_LOGPROB`** (length-normalized mean conditional log-probability over clean content continuation tokens after removing prompt contradiction and bare space token `29871`). Rationale: equalizes per-token surprisal across variable-length VidHalluc action phrases (1 to 10+ tokens) rather than systematically penalizing multi-word actions via unnormalized sums; tradeoff (possible sensitivity to predictable boilerplate) is explicitly audited via sensitivity analyses.
- **Pre-Registered Zero-Extra-GPU Sensitivity Analyses** (computed from persisted per-token logprobs):
  1. `OPTION_TEXT_CLEAN_SUM_LOGPROB` (unnormalized sum log-probability)
  2. `OPTION_TEXT_LENGTH_RESIDUALIZED` (within-condition OLS residualization on `token_len`)
  3. Longest/shortest option selection rates vs dataset base rates (`28.31%` / `33.92%` by chars) and `bare_space_token_29871_hits == 0`.

---

## 5. Pre-Frozen Multi-Way Statistical Plan (`eval_vidhalluc_clean.py`, Fixes `BUG-007`)

### 5.1 Explicit Separation of Three Cluster Dimensions (Eliminates Flawed `ea|eb` Concatenation)
For every paired contrast $d_i = y_i^{(A)} - y_i^{(B)}$, observations share up to **three distinct non-nested cluster dimensions**:
1. **Query Source ($Q$)**: `source_id` (`1,556` unique YouTube sources across `2,783` items, max `8` items/source).
2. **Arm-A Evidence Source ($E_A$)**: `evidence_source` of condition $A$ (if external).
3. **Arm-B Evidence Source ($E_B$)**: `evidence_source` of condition $B$ (if external).

Specifically:
- `NEG − A0`, `NEU − A0`, `POS_EXTERNAL − A0`: **2-way** active dimensions $\{Q, E_A\}$.
- `NEG − NEU`, `POS_EXTERNAL − NEU`: **3-way** active dimensions $\{Q, E_A, E_B\}$ (never concatenating `ea|eb`, which would break shared `NEG` or `NEU` clusters!).
- `Qwen_RealVideo_A0 − TEXT_ONLY`: **1-way** active dimension $\{Q\}$.

### 5.2 Primary & Companion Estimators (Frozen Before GPU Outputs)
- **Primary Inferential Test**: Exact **multi-way Cameron-Gelbach-Miller (2011) inclusion-exclusion cluster-robust Wald test** over all active dimensions $D$:
  $$\hat{V}_{\text{IE}} = \sum_{\emptyset \ne S \subseteq D} (-1)^{|S|-1} \hat{V}\!\left(\bigcap_{d \in S} d\right)$$
  with conservative **positive-semidefinite variance floor**:
  $$\hat{V}_{\text{CGM-PSD}} = \max\!\Big(\{\hat{V}(d)\}_{d \in D} \cup \{\hat{V}_{\text{2-way}}(d_1, d_2)\} \cup \{\hat{V}_{\text{IE}}\}\Big)$$
- **Multiple Comparison Control**:
  - **Primary 5-contrast family** (`NEG−A0`, `NEG−NEU`, `POS_EXTERNAL−A0`, `POS_EXTERNAL−NEU`, `NEU−A0`): Holm-Bonferroni FWER applied to multi-way CGM Wald p-values (`holm_p_multi_way_cgm_primary`).
  - **Model × Condition 5-contrast interaction family**: Computed using the **exact same multi-way CGM estimator** over $\{Q, E_A, E_B\}$ (jointly accounting for shared items/query sources AND reused evidence sources) with explicit Holm-Bonferroni FWER across the 5 interaction contrasts (`holm_p_interaction_family`), plus conditional-on-both-A0-correct conflict flip comparison.
- **Companion Sensitivity & Honest Statistical Limits**:
  - Separate 1-way SE and 4,000-resample cluster bootstrap 95% CI for **every** active cluster dimension individually, plus the **conservative cluster envelope CI** (`[min_lo, max_hi]` across active dimensions).
  - Query-source 10,000-flip cluster permutation p-value.
  - Item-level exact McNemar p-value strictly labeled **secondary diagnostic only**.
  - Strict different-source `POS_EXTERNAL` (`n = 698`) sensitivity & unique-query-clip (`n = 2,679`) sensitivity.
  - **Finite-sample caveat**: Under heavy evidence reuse (`POS_EXTERNAL` max reuse = 31) and non-nested 3-way clustering, asymptotic multi-way Wald SEs can have finite-sample approximation error; claims are strictly bounded by both multi-way CGM p-values and conservative dimension-wise cluster bootstrap envelopes.

### 5.3 Integrated No-Video Diagnostics (Formal Combined Evaluation)
`eval_vidhalluc_clean.py` ingests `text_only_clean_full/diagnostic_predictions.jsonl` directly and reports on exact frozen denominators:
1. `Qwen_RealVideo_A0 − TEXT_ONLY` (`n = 2,783` frozen)
2. `EVIDENCE_ONLY_POS_EXTERNAL − TEXT_ONLY` & `EVIDENCE_ONLY_NEG − TEXT_ONLY` (`n = 728` exact common frozen subset, plus `698` diff-source sensitivity)
3. `Qwen_RealVideo_POS_EXTERNAL − EVIDENCE_ONLY_POS_EXTERNAL` & `Qwen_RealVideo_NEG − EVIDENCE_ONLY_NEG` (`n = 728` frozen)
with full 2×2 transition matrices, query/evidence cluster CIs, and algebraic identity verification.

---

## 6. Outcome-Neutral Commitment

No target accuracy (`98.63%` is NOT expected), no required direction or significance for `NEG` / `POS_EXTERNAL` / cross-model agreement, and zero post-hoc switching of scoring rules or statistical estimators after observing GPU results.
