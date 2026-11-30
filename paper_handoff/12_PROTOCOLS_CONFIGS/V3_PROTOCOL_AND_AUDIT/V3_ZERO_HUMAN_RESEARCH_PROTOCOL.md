# UARCap Q2 V3 — Zero-New-Human-Annotation Research Protocol

- Version: V3.0
- Date: 2026-11-29
- Branch: `antigravity/uarcap-q2-v3-zero-human-official-ground-truth`
- V2 deployment SHA preserved: `1f70fdb83c8ccb3e3deb7e346a52b415e7e407ca`
- V2 result-freeze commit preserved: `2027e4267dce105d47a60c8f9eedcef5c9099bda`
- New human annotations in this protocol: **0**
- New human adjudications: **0**
- User video reviews: **0**
- Human annotation UI access required: **none**

## 0. Non-negotiable invariants

1. Every correctness label used in a confirmatory claim comes from an official, publicly released annotation or answer key. No label is created by the authors of this project for V3.
2. A reference caption is a reference, not an exhaustive fact oracle. Absence from a CaReBench caption is never interpreted as hallucination.
3. LLM agreement is a diagnostic, not ground truth. Gemma/Llama/Qwen judgments are labelled machine-assisted.
4. A controlled conflicting-evidence condition is not a natural retrieval error rate. The two are reported separately.
5. All sample inclusion rules, option permutations, prompts, code versions, and manifest hashes are frozen before formal results are inspected.
6. Missing, unresolved, and parse-failed samples remain visible in the denominator; bounds are reported.
7. No task in the V3 queue has status `WAITING_HUMAN_VALIDATION`, `WAITING_HUMAN_ADJUDICATION`, or `WAITING_USER_ANNOTATION`.

## 1. Research questions

**RQ1 (reference consistency).** Does external retrieval evidence change CaReBench reference consistency and the expression of spatial and temporal information?

**RQ2 (official-truth intervention).** When the video's true action is known from an official human-verified label, how do supporting versus conflicting retrieved evidence change the model's closed-form answer?

**RQ3 (resource/input moderators).** How do retrieval budget (0/1/3/5/7), input frame count (16/32/64 where valid), caption length regime, and evidence modality change the observed benefits and risks?

**RQ4 (confounds).** Can the observed retrieval effects be explained by source overlap, near-duplicate videos, caption length, or evaluator bias?

## 2. Evidence hierarchy

| Grade | Meaning | Examples | Allowed in confirmatory claim? |
|---|---|---|---|
| A. Official independent truth | Human-verified closed-form official label | VidHalluc ACH MCQ correct action, binary Yes/No | Yes, for the action dimension |
| B. Official reference | Human-written reference description, not exhaustive | CaReBench caption / spatial / temporal captions | Yes, as *reference consistency*, not fact truth |
| C. Official reference scaffold | Elements released with the dataset, extraction provenance not certified as human | CaReBench events/objects | Yes, as metric scaffolding only |
| D. Machine-assisted diagnostic | Local judge outputs, cross-judge agreement | Gemma/Llama/Qwen fact evaluation | Exploratory / sensitivity only |
| E. Human-adjudicated V2 facts | 1,442 V2 atomic facts, 17 disagreements | V2 A2/E3 | Retained as exploratory; withdrawn from confirmatory chain |

## 3. Data assets

### 3.1 CaReBench

- 1,000 videos, all 1,000 MP4 files present.
- Human-annotated detailed captions: median 218 words (range 150–474).
- Human-separated spatial captions: median 110 words; temporal captions: median 97 words.
- Released event/object element lists: median 7 events and 10 objects per video; these are **reference scaffolding**, not human-certified fact truth.
- Formal frozen sample: 600 query videos, of which 60 are the validation set and 540 are formal-main; parent-video isolation verified. The V3 analysis uses the 600-query prediction set generated in V2; no regeneration is needed for the main metric.
- V2 predictions preserved: Qwen3.8-27B-FP8 and Video-LLaMA EVCap-frozen, each 600 × ARM_A0/A1/A7 = 1,800 captions (3,600 total).
- Budget predictions preserved: both models × 600 × ARM_A3/A5 = 2,400 captions.
- Length-control predictions preserved: Qwen × 120 qids × ARM_A0/A1/A7 = 360 captions.
- Modality Video-LLaMA condition failed in V2 (0/160); it is not claimed as evidence. The missing condition is reported as a V2 engineering failure.

### 3.2 VidHalluc ACH

- Official MCQ: 4,276 items over 3,897 unique clips; five official question templates; four options; one official correct action.
- Official binary QA: 4,275 paired groups over 3,933 clips; each group asks the same action question about two clips, one official Yes and one official No.
- Official provenance (paper §3.1–3.2): GPT-4 extracted actions/scenes; human reviewers removed unclear/multi-action/identical-action pairs; nine participants verified and refined QAs; 939 ACH questions were modified; reported automatic-QA accuracy after verification was 88.76%.
- The released files used here cover the **action** dimension only. No V3 claim is made about temporal-sequence or scene-transition hallucination.
- V3 freezes **2,826 confirmatory items** from 3,183 aligned binary-QA directions after excluding 357 items whose query or paired clip was used in a V2 exploratory run (230 V2-used clips). See `V3_VIDHALLUC_SAMPLE_FLOW.json`.

### 3.3 Historical and retrieval assets (reused, not regenerated)

- 17,940 historical MSR-VTT/MSVD caption results; 180 historical bridge predictions.
- 12,000 Top-20 retrieval candidates; 4,200 Top-7 risk pairs; 2,622 located representative clips.
- Source/visual risk, near-duplicate signatures, retrieval relevance, budget/length/modality/frame experiments preserved.
- V2 machine-assisted diagnostics: 1,442 atomic facts, 119 cross-judge claims (agreement 0.857, κ 0.671), 41/41 machine visual checks, 17 disagreements. These are exploratory only.

## 4. Experiment 1 — CaReBench official evaluation

### 4.1 Metric implementations

- **Official implementation**: BLEU-4, METEOR, ROUGE-L, CIDEr, SPICE via the official `pycocoevalcap` code (local copy at `/home/bn/videoufo_research/evcap_external/evaluation/pycocoevalcap`). Java 21 and the SPICE 1.0 jar are available; smoke tests pass.
- **Locally reproduced CapST**: the official CaReBench repository does not release a local CapST implementation; `tasks/captioning.py` calls an Azure GPT endpoint and `utils/dream_gpt.py` holds the prompts and scoring. V3 reproduces those prompts and scoring rules with Gemma-3-27B-FP8 and labels the output `LOCALLY_REPRODUCED_CAPST_LOCAL_GEMMA`. It is never called the official GPT-4 CapST number.
- **Adapted spatial/temporal reference consistency**: BLEU/METEOR/ROUGE-L/CIDEr computed against the human-separated spatial and temporal captions. These are labelled `ADAPTED_SPATIAL_TEMPORAL_REFERENCE`; they are not official CapST or ReBias scores.

### 4.2 Conditions

| Family | Model | Arms | n captions | Status |
|---|---|---|---|---|
| Formal | Qwen3.8-27B-FP8 | A0/A1/A7 | 1,800 | Reused |
| Formal | Video-LLaMA EVCap-frozen | A0/A1/A7 | 1,800 | Reused |
| Budget | Qwen3.8-27B-FP8 | A3/A5 | 1,200 | Reused |
| Budget | Video-LLaMA EVCap-frozen | A3/A5 | 1,200 | Reused |
| Length | Qwen3.8-27B-FP8 | A0/A1/A7 | 360 | Reused |
| Modality | Video-LLaMA | A0/A1/A7 | 0 | V2 failure; missing, not fabricated |
| Frames 32/64 | Qwen | — | 0 | V2 decode blocker; reported missing unless fixed |

The main budget curve is therefore 0/1/3/5/7 from `A0, A1, A3, A5, A7`; every query video is paired across arms.

### 4.3 Claims

- Supported: retrieval evidence changes reference consistency and spatial/temporal reference expression under paired comparisons.
- Not supported: retrieval evidence reduces a "true hallucination rate" in arbitrary captions. CaReBench references are not exhaustive.

## 5. Experiment 2 — VidHalluc official-truth controlled intervention

### 5.1 Design

For each frozen item:

- The question and four options are taken verbatim from the official `ach_mcq.json`.
- The correct answer is the official human-verified action.
- The paired clip comes from the official `ach_binaryqa.json` group: the query clip is official Yes for the target action, the paired clip is official No.
- Option order is permuted deterministically per item with SHA-256(item_id | seed | letter), identical across conditions.
- The query video is sampled at 16 uniformly spaced frames (capped at 448 px longest side). Short clips repeat frames; the unique-frame count is recorded and never reported as 16 independent observations.

### 5.2 Conditions

| Condition | Evidence | Provenance | n |
|---|---|---|---|
| A0 | no additional evidence | none | 2,826 |
| NEU | official action of an unrelated clip, not among the query options | label-disjoint official action | 2,826 |
| NEG | official action of the paired clip | paired clip's official action / official No for target | 2,826 |
| POS_EXTERNAL | official action of a different clip that truly has the target action | official action label | 742 |
| POS_ORACLE_SELF | query clip's own official action | positive control; **not external retrieval** | 2,826 |

### 5.3 Primary estimands

1. Accuracy by condition.
2. `NEG − A0` and `NEG − NEU`: conflict-induced error.
3. `POS_EXTERNAL − A0` and `POS_EXTERNAL − NEU` (subset): supporting-evidence gain.
4. Transition matrix: correct→wrong, wrong→correct, same-error.
5. Known-wrong-option selection rate for items where the negative action is an option.
6. Source-cluster bootstrap CIs and McNemar tests, Holm-corrected.

### 5.4 Models

- Primary: Qwen3.8-27B-FP8 (existing local FP8 model, vLLM 0.29.0, RTX A6000 48 GB).
- Secondary: Video-LLaMA EVCap-frozen on a frozen source-disjoint 600-item subset, if the adapter supports the MCQ text-evidence interface. If it does not, the secondary model is reported as missing; no result is fabricated.

## 6. RQ3 resource and input moderators

- Budget: reuse the 0/1/3/5/7 CaReBench predictions; report paired differences per arm.
- Length: reuse the 120-qid uniform-length control; compare to the short-aligned formal prompts.
- Frames: 16 frames are the frozen V3 input. 32/64-frame conditions are V2 blockers; if repaired, they are reported separately with actual unique-frame counts. They are not required for the primary claim.
- Modality: V2 Video-LLaMA modality condition failed; it is reported as missing. No new GPU-heavy modality generation is required for the primary claim.

## 7. RQ4 confounds

Continue the existing source-ID, SHA, perceptual-hash, temporal-signature, near-duplicate and retrieval-relevance analyses. Report:
- exact source overlap with VideoUFO / historical benchmarks;
- near-duplicate risk strata;
- sensitivity after excluding high-risk items;
- caption length as a covariate;
- model-order and evaluator sensitivity.

An anonymous or unknown source is reported as unknown, never as zero contamination. A negative near-duplicate screen is not proof of no training contamination.

## 8. Statistics

See `V3_STATISTICAL_ANALYSIS_PLAN.md`. All confirmatory tests are paired and pre-specified; source-cluster bootstrap is the primary uncertainty estimate; Holm correction is applied across pre-specified contrasts; missing and unresolved cases remain in the denominator with reported bounds.

## 9. Execution and gates

See `V3_AUTOMATED_SCIENTIFIC_GATES.json`, `V3_ZERO_HUMAN_TASK_QUEUE.json`, and `V3_REAL_RUNTIME_RECEIPTS.json`. Formal execution is active; a GO for manuscript delivery requires every gate to pass with real artifacts, not promises.

## 10. Claim ceiling

The strongest defensible claim is:

> With official VidHalluc action labels, conflicting external evidence systematically changes closed-form action answers; with CaReBench human reference captions, retrieval evidence changes reference consistency and spatial/temporal reference expression.

The protocol does **not** claim an exhaustive true-hallucination rate for open-ended captions, does not claim that LLM judges are human truth, and does not claim that a controlled conflict condition estimates natural retrieval noise.
