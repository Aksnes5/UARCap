# FROZEN_CLEAN_EXPERIMENT_PROTOCOL.md — Post-Audit Revised Clean VidHalluc Experiment Protocol

> **PROTOCOL CLASSIFICATION (MANDATORY TRANSPARENCY)**:
> This document is a **POST-AUDIT REVISED EXPERIMENTAL PROTOCOL** frozen *after* discovering `BUG-001` (100% question-answer leakage) and `BUG-002` (Video-LLaMA prompt contradiction & bare space token `29871`) during independent scientific audit, and **BEFORE any clean GPU inference is executed**. It MUST be described in the manuscript as a post-audit revised protocol, **NEVER** as an original pre-study preregistration.

---

## 1. Core Scientific Question

> **When the ground-truth action is NOT leaked in the MCQ question stem, how does controlled external action text (conflicting `NEG`, label-disjoint `NEU`, or clip-disjoint supporting `POS_EXTERNAL`) affect closed-form video action recognition relative to zero external evidence (`A0`), across a modern MLLM (`Qwen3.8-27B-FP8`) and a frozen historical video-captioner (`EVCap / Video-LLaMA 7B`)?**

---

## 2. Frozen Clean Sample & Isolation

- **Manifest**: `research/uarcap_q2_experiments/v3_clean/samples/VIDHALLUC_CLEAN_MANIFEST.jsonl`
- **Manifest SHA-256**: `de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40`
- **1-to-1 Legacy Parity**: Exact 1-to-1 match to the frozen 2,783 V3 items (`VIDHALLUC_LEGACY_TO_CLEAN_ITEM_MAP.json`, 0 non-question variable mismatches):
  - Total confirmatory items: **`2,783`** (`2,679` unique query clips, `1,556` unique YouTube query sources)
  - `POS_EXTERNAL` fixed common subset: **`728`** items (`698` strict different-source clips + `30` same-source different-clip items; BOTH overall `728` and strict different-source `698` are pre-specified!)
  - `V2`-used VidHalluc clips excluded: `230` clips (`0` overlap with confirmatory sample)
  - Question stems: 100% verbatim from official `ach_mcq.json:Question` (5 open-ended templates; 0 binary Yes/No stems; `0/2,783` question-to-choice substring hits)
  - Leakage gate verdict: **19/19 hard static checks PASS** (`CLEAN_MANIFEST_LEAKAGE_GATE.json`); legacy leaked manifest hard-rejected (`FAIL`, exit=2).
- **Strict Output Isolation**: All clean runs write ONLY to `/home/bn/uarcap_q2_runtime/v3_clean/` with `vh3c_*` item IDs. Legacy `/home/bn/uarcap_q2_runtime/v3/` outputs are read-only and marked `INVALID_QUESTION_ANSWER_LEAKAGE`.
- **Zero Human Annotation**: `0` new human annotations, `0` human adjudications, `0` user video reviews.

---

## 3. Frozen Conditions & Pre-Specified Scope

| Condition | Included in Clean Core Run? | Sample Denominator | Role |
|---|---|---|---|
| `A0` | **YES (Primary)** | `2,783` | Zero external evidence baseline |
| `NEU` | **YES (Primary)** | `2,783` | Surface/plausibility control (official action of unrelated clip, label-disjoint & excluded from query options; reported with lexical-disjointness caveat) |
| `NEG` | **YES (Primary)** | `2,783` | Controlled conflicting external action from official `ach_binaryqa.json` paired clip (NOT a natural retrieval error rate) |
| `POS_EXTERNAL` | **YES (Primary subset)** | `728` (and `698` diff-source sensitivity) | Clip-disjoint official same-action external evidence |
| `TEXT_ONLY` | **YES (Required diagnostic)** | `2,783` (Qwen, no video) | Measures residual text/prior baseline without video |
| `EVIDENCE_ONLY_POS_EXTERNAL` & `EVIDENCE_ONLY_NEG` | **YES (Frozen diagnostic — ~2 min marginal GPU cost)** | `728 × 2 = 1,456` (Qwen, no video) | Measures evidence-only reliance on exact common 728 denominator (fixes BUG-003) |
| `POS_ORACLE_SELF` | **EXCLUDED from default minimal run** | Optional only | Privileged self-label positive control; not external retrieval; excluded to save ~1.6 GPU hours |

---

## 4. Models, Interfaces & Pre-Frozen Scoring Rules

Both models receive the **identical** official `ach_mcq.json` question, 4 options, deterministic option order, 16-frame uniform sampling (`max_side=448`), and exact evidence semantics. Unavoidable architectural/interface differences are explicitly documented:

1. **Primary Model — `Qwen/Qwen3.8-27B-FP8` (vLLM offline, `temperature=0.0`, `enable_thinking=False`)**:
   - Generates a single option letter (`A`, `B`, `C`, or `D`) from 16 RGB frames + clean prompt.
   - Missing / unparseable outputs remain in the denominator as incorrect (primary), with exact lower/upper bounds reported.
2. **Secondary Model — Frozen `EVCap / Video-LLaMA 7B` (`Vicuna-7B-v1.3`, v0.8 checkpoint `a8b5af79...`)**:
   - Because the frozen captioner cannot follow single-letter MCQ chat formatting (legacy pilot collapsed to 41/41 `"A"`), it uses the repaired **option-text continuation interface** (`videollama_scoring_core.py`):
     - Clean prompt compatible with `EVCap.prompt_wrap` (2x `<VideoHere>`, 1x `{}` slot, zero letter-only instruction contradiction, zero dangling `show .`, zero `..`), ending at `###Assistant: The primary action in the video is`.
     - Candidate continuations encoded via anchor-diff with **zero bare SentencePiece space token (`29871`)**, BOS + full prompt attention mask propagation, exact `logits[prompt_len - 1 : prompt_len - 1 + L]` alignment, explicit exact-tie flag (`parsed_letter = None` -> counted as unresolved/incorrect, never defaulting to `"A"`), and NaN/Inf guards.
   - **PRE-FROZEN PRIMARY SCORING RULE (frozen BEFORE any new GPU run)**:
     - **`OPTION_TEXT_CLEAN_MEAN_LOGPROB`** (length-normalized mean conditional log-probability over content continuation tokens).
     - **Theoretical rationale & tradeoff**: VidHalluc ACH action options vary from 1 to 10+ tokens. Unnormalized `sum_logprob` mathematically penalizes every additional token (since $\log P \le 0$), systematically biasing toward short 1–2 word phrases regardless of visual content. Length-normalized `mean_logprob` equalizes average per-token surprisal across variable-length phrases (standard `acc_norm` convention) once `BUG-002`'s letter-instruction penalty and bare `29871` token are removed. The tradeoff is that `mean_logprob` can slightly favor predictable multi-word boilerplate phrases if visual grounding is weak.
   - **Pre-Registered Scoring Sensitivity Analyses (zero extra GPU cost from persisted per-token logprobs)**:
     1. `OPTION_TEXT_CLEAN_SUM_LOGPROB` (unnormalized sum log-probability)
     2. `OPTION_TEXT_LENGTH_RESIDUALIZED` (within-condition OLS residualization of `sum_logprob` on `token_len`)
     3. Longest-option & shortest-option selection rates vs dataset ground-truth baselines (`28.31%` longest / `33.92%` shortest by chars) and assertion `bare_space_token_29871_hits == 0`.

---

## 5. Pre-Frozen Statistical Analysis Plan (`eval_vidhalluc_clean.py`)

1. **Primary Contrast Family (5 contrasts, Holm-Bonferroni FWER across family)**:
   - `NEG − A0` (`n = 2,783`)
   - `NEG − NEU` (`n = 2,783`)
   - `POS_EXTERNAL − A0` (`n = 728` exact common pairs)
   - `POS_EXTERNAL − NEU` (`n = 728` exact common pairs)
   - `NEU − A0` (`n = 2,783`)
2. **Primary Inferential Method (Dual-Clustering Aware)**:
   - Because items cluster within query YouTube `source_id` (`1,556` unique sources, max `8` items/source) AND reuse evidence clips/sources (`NEU`: `1,297` sources, max `12`; `NEG`: `1,556` sources, max `8`; `POS_EXTERNAL`: `398` sources, max `31`), item-level McNemar alone is insufficient.
   - **Primary p-value**: **Two-way Cameron-Gelbach-Miller (CGM) cluster-robust Wald test** clustering simultaneously on `source_id` and `evidence_source` (with positive-semidefinite variance floor $\max(V_q, V_e, V_q + V_e - V_{q \cap e})$), adjusted via Holm-Bonferroni across the 5 primary contrasts.
   - **Companion robustness checks**: Query-source cluster bootstrap 95% CI (4,000 resamples), evidence-source cluster bootstrap 95% CI (4,000 resamples), query-source sign-flip cluster permutation p-value (10,000 flips), and exact McNemar p-value (explicitly labeled **secondary item-level diagnostic only**).
3. **Mandatory Sensitivity & Mechanism Analyses**:
   - Strict different-source `POS_EXTERNAL` subset (`n = 698`, excluding the 30 same-source different-clip pairs).
   - Unique-query-clip deduplicated stratum (`n = 2,679`).
   - **Model × Condition Interaction**: Paired difference-in-differences + **conditional-on-A0-correct conflict flip rate** $P(\text{NEG wrong} \mid \text{A0 correct})$ (computed on each model and on the subset where both models answer A0 correctly, avoiding ceiling/floor distortion).
   - Known-wrong option selection rate under `A0`, `NEU`, and `NEG`.

---

## 6. Outcome-Neutral Reporting Commitment

- **No accuracy floor or target**: Clean `A0` accuracy is NOT expected or required to approach legacy `98.63%`.
- **No significance target**: `NEG` is NOT required to produce a statistically significant drop; `POS_EXTERNAL` is NOT required to produce a significant gain; the two models are NOT required to agree in direction or magnitude.
- **Zero selective reporting**: All clean results, null findings, divergences between `mean_logprob` and `sum_logprob`, and real-model smoke diagnostics will be retained and reported verbatim regardless of direction or p-value.
