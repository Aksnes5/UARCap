# When Retrieved Evidence Misleads: A Zero-Human-Annotation, Official-Truth Evaluation of Evidence-Controlled Video Captioning

**Finalization status:** generated 2026-11-30T00:44:53.474225+00:00. Video-LLaMA full: `COMPLETED`; adapted local CapST: `COMPLETED` (not official CapST). This file is generated from persisted artifacts; missing artifacts are stated, not imputed.

## Abstract

Retrieval-augmented video captioning assumes that external evidence improves factual grounding. We test the complementary failure mode: whether *conflicting* retrieved evidence changes a video-language model's answer when the correct answer is defined by an independent official label. We introduce a zero-new-human-annotation evaluation built on the VidHalluc Action Characterization Hub (ACH) official multiple-choice answers and the CaReBench reference captions. The design freezes 2,783 VidHalluc items from 1,556 source videos before inference, collapses 43 duplicate official groups by a pre-frozen ID-only rule, and pairs five conditions per item: no evidence (A0), neutral evidence (NEU), official negative-action evidence (NEG), external positive evidence where available (POS_EXTERNAL), and an oracle self-label positive control (POS_ORACLE_SELF). The primary model is Qwen3.8-27B-FP8; a second frozen EVCap/Video-LLaMA system is evaluated with an option-text conditional log-probability interface. Qwen reaches 98.63% accuracy at A0 and 97.77% under NEG, a paired difference of −0.86 percentage points (95% source-cluster CI [−1.29, −0.49]; Holm-adjusted *p* = 1.52 × 10⁻⁵). Neutral evidence is not distinguishable from A0, and the external-positive subset does not survive Holm correction. A no-video text-only diagnostic reaches 81.57%, while evidence-only accuracy is 90.66% for positive and 57.97% for negative evidence on the same 728-item subset. The results support a narrow claim: controlled conflicting text evidence reliably lowers official action accuracy, but the absolute effect is small under a strong-model ceiling, and the design does not establish a natural retrieval-error rate. We release the protocol, frozen manifests, failure-preserving receipts, and a reproducible evaluation harness; no human annotation, adjudication, or video review is used as a gate.

## 1. Introduction

Video captioning systems increasingly combine a visual encoder with retrieved text or retrieved videos. The usual evaluation asks whether the generated caption resembles a reference. That question conflates at least three things: visual recognition, language prior, and the effect of the retrieved evidence. A system can produce a plausible caption while ignoring the video, or can be pulled away from a correct visual answer by a confidently retrieved but wrong fact. Reference-based caption metrics are also weakly sensitive to such controlled failures, especially when references are short and stylistically different from model outputs.

This paper asks a narrower and more falsifiable question:

> When the correct action is fixed by an official label, does external evidence change the model's selected action, and in which direction?

We answer it with a paired intervention rather than a new annotation campaign. VidHalluc provides official multiple-choice action questions and paired clips. CaReBench provides reference captions and structured events/objects. Neither is treated as exhaustive factual truth. The official VidHalluc answer is the only closed-form correctness label in the primary analysis; CaReBench references are used only for reference-consistency reporting and are explicitly labelled `REFERENCE_ONLY`.

The contributions are:

1. A zero-new-human-annotation protocol that freezes the item set, option order, evidence provenance, and denominator before model inference.
2. A five-condition paired intervention that separates no evidence, neutral evidence, official negative evidence, external positive evidence, and an oracle positive control.
3. A failure-preserving evaluation with item and source-cluster bootstrap intervals, exact McNemar tests, Holm correction, transition matrices, and explicit parse/error bounds.
4. A second-architecture test using the existing frozen EVCap/Video-LLaMA checkpoint and an option-text likelihood interface, rather than free-form caption parsing.
5. A transparent account of what the design cannot establish: the NEG condition is a controlled text-evidence intervention, not a natural retrieval-noise distribution; the strong-model ceiling compresses effect sizes; and the local CapST reproduction is not the official Azure GPT metric.

## 2. Related Work

**Retrieval-augmented video-language models.** EVCap combines EVA-CLIP visual features, a BLIP-2-style Q-Former, Video-LLaMA video features, and a Vicuna language backbone with cross-gating fusion. We use the frozen EVCap checkpoint as the second architecture, not as a newly trained model. Video-LLaMA provides the video Q-Former and language backbone used by that checkpoint.

**Official-truth video QA.** VidHalluc's Action Characterization Hub supplies closed-form questions, options, and official action labels. This lets us score an answer without a human judge. The released files used here cover the action dimension; we make no temporal-ordering or scene-transition claim.

**Reference-based caption evaluation.** CaReBench supplies reference captions plus event/object fields. We run the existing local `pycocoevalcap` implementation. Because the references are short and not exhaustive, BLEU and CIDEr are degenerate in our setting; we report them but do not use them as evidence of factual correctness.

**Statistics.** The unit of randomization is the item, but items cluster within source videos. We therefore report both item-level and source-cluster bootstrap intervals and use exact McNemar tests for paired binary outcomes, with Holm correction across the six pre-specified contrasts.

## 3. Protocol

### 3.1 Frozen sample

The manifest contains 2,783 eligible VidHalluc ACH items from 1,556 source videos. The item set was frozen before V3 inference. Forty-three duplicate official groups were collapsed by a rule that uses only pre-frozen IDs; no correctness information was used. The manifest records the original options, the deterministic presented option order, the correct presented letter, the official correct action, the negative action and its source, and the availability of each condition.

### 3.2 Conditions

For every item we construct five paired conditions:

- **A0:** no external action evidence. The prompt still contains the official question, the four options in fixed order, and the answer instruction.
- **NEU:** evidence from an official unrelated action, intended as a content-neutral control.
- **NEG:** evidence stating the official negative action associated with the item's paired clip.
- **POS_EXTERNAL:** evidence stating an official positive action from a different clip, available for 728 items.
- **POS_ORACLE_SELF:** evidence derived from the item's own official label. This is an oracle positive control, not external retrieval.

The primary prompt contains the question, options, evidence text, and the instruction to answer with one letter. The correct letter is never inserted into the prompt; it exists only on the scoring side. Evidence videos are not supplied in the primary text-evidence intervention.

### 3.3 Models and scoring

**Qwen.** Qwen3.8-27B-FP8 is served offline with vLLM 0.29.0. Each clip is decoded once into 16 uniformly spaced frames at a maximum side of 448 pixels. The model is asked for exactly one option letter. Parse failures and generation errors remain in the primary denominator and are counted as incorrect; upper bounds that treat all parse failures as correct are reported separately.

**Video-LLaMA.** The second system is the existing frozen EVCap cross-gating checkpoint with the Video-LLaMA 7B Q-Former and Vicuna-7B-v1.3. The model is a caption generator, so a forced-letter next-token interface is not valid: an early pilot selected A for 41/41 rows and is preserved as a failed interface. We therefore score each complete option text as a conditional continuation and take the length-normalized mean log-probability. The interface uses no letter-token prior and no free-form parsing. A 100-item, five-condition pilot produced 423/423 rows with zero errors and zero parse failures; selected letters varied across A/B/C/D. The fixed 2,783-item full run is the formal test and is reported only when its receipt is `COMPLETED`.

### 3.4 Outcomes and statistics

The primary outcome is official-answer accuracy. For each contrast we report the paired mean difference, an item bootstrap interval, a source-cluster bootstrap interval, the discordant-pair counts, an exact two-sided McNemar p-value, and a Holm-adjusted p-value across the six contrasts. Transition matrices relative to A0 and known-wrong option selection rates are secondary. A text-only/evidence-only diagnostic removes the query video and tests language and evidence dependence without changing the official scoring.

## 4. Results

### 4.1 Qwen official-answer intervention

| Condition | n | Correct | Accuracy |
|---|---:|---:|---:|
| A0 | 2,783 | 2,745 | 98.63% |
| NEU | 2,783 | 2,740 | 98.45% |
| NEG | 2,783 | 2,721 | 97.77% |
| POS_EXTERNAL | 728 | 721 | 99.04% |
| POS_ORACLE_SELF | 2,783 | 2,782 | 99.96% |

The pre-specified NEG − A0 contrast is −0.86 percentage points (95% item CI [−1.26, −0.50]; 95% source-cluster CI [−1.29, −0.49]; exact McNemar *p* = 3.03 × 10⁻⁶; Holm *p* = 1.52 × 10⁻⁵). The transition matrix shows 26 items changing from A0-correct to NEG-wrong and 2 changing in the opposite direction. NEG is also below NEU by 0.68 points (Holm *p* = 8.39 × 10⁻⁵). NEU is not distinguishable from A0 (−0.18 points; Holm *p* = 0.227).

POS_EXTERNAL is +0.82 points over A0 on its 728-item subset, but the Holm-adjusted *p* is 0.094; we do not claim a significant external-positive gain. POS_ORACLE_SELF is +1.33 points (Holm *p* = 8.73 × 10⁻¹¹), confirming that the scoring path can detect a correct positive signal while also showing ceiling compression.

The known-wrong option analysis is directionally consistent but small: when the official negative action is one of the presented options, it is selected in 1.40% of NEG rows versus 0.64% of A0 rows. This is a secondary descriptive check, not a separate causal estimate.

### 4.2 Pair relation and evidence length

The NEG effect is present in both official pair strata. For same-source pairs (2,527 items, 1,300 sources) the difference is −0.83 points (source-cluster CI [−1.26, −0.44]); for different-source pairs (256 items, 256 sources) it is −1.17 points (source-cluster CI [−2.73, 0.00]). The different-source stratum is small and its interval touches zero; the same-source stratum drives the precise overall estimate.

Evidence-length strata show no monotone pattern: NEG accuracy is 97.99%, 97.56%, 98.42%, and 97.12% across quartiles of evidence word count. Length is therefore not a simple explanation for the NEG effect in this sample.

### 4.3 No-video diagnostics

Removing the query video produces a large drop but not chance-level performance:

| Diagnostic | n | Correct | Accuracy |
|---|---:|---:|---:|
| TEXT_ONLY (A0 question/options) | 2,783 | 2,270 | 81.57% |
| EVIDENCE_ONLY_POS_EXTERNAL | 728 | 660 | 90.66% |
| EVIDENCE_ONLY_NEG | 728 | 422 | 57.97% |

On the same 728-item subset, positive evidence raises text-only accuracy by 9.09 points, while negative evidence lowers it by 23.59 points. The paired transitions are reported in the artifact: positive evidence changes 79 text-only-wrong items to correct and zero correct items to wrong; negative evidence changes 170 correct items to wrong and 11 wrong items to correct. These diagnostics establish that the model is sensitive to both the video and the evidence text, but they are post-hoc and not pre-registered confirmatory tests.

### 4.4 Video-LLaMA second architecture

Full option-text evaluation covers 2783 items. A0 is 46.39%, NEG is 44.30%, POS_EXTERNAL is 44.92% (n=728), and POS_ORACLE_SELF is 50.52%. NEG − A0 is -0.020841 (95% source-cluster CI [-0.027887, -0.013372]; Holm p=5.347275860136114e-08). Parse failures and generation errors are in the denominator.

### 4.5 CaReBench reference consistency

The CaReBench analysis uses 19,080 prediction rows across six prediction files. Because the references are short and not exhaustive, BLEU and CIDEr are zero or near zero and are not informative. METEOR, ROUGE-L, and SPICE are reported as reference-consistency diagnostics, not factual truth:

| Model | Arm | METEOR | ROUGE-L | SPICE | Mean words |
|---|---|---:|---:|---:|---:|
| Qwen | A0 | 0.0217 | 0.0473 | 0.0666 | 13.96 |
| Qwen | A1 | 0.0220 | 0.0486 | 0.0682 | 14.13 |
| Qwen | A7 | 0.0224 | 0.0495 | 0.0695 | 14.35 |
| Video-LLaMA | A0 | 0.0113 | 0.0374 | 0.0383 | 7.57 |
| Video-LLaMA | A1 | 0.0117 | 0.0385 | 0.0401 | 7.72 |
| Video-LLaMA | A7 | 0.0125 | 0.0406 | 0.0428 | 8.26 |

The ordering is stable but the absolute values are low. We interpret this as reference mismatch and brevity, not as evidence that the captions are factually correct. No human adequacy judgment is added.

### 4.6 Controlled sensitivity and incomplete arms

The reused V2 length-control arm reports 99/120 within the target length band, 13 below, and 8 above for ARM_A0; this is a machine-assisted diagnostic, not a new human evaluation. The V2 budget arms have mean lengths 13.96–14.35 words and R-Short CIDEr values around 33.9–34.3 points; these are supplementary machine metrics and are not used for the primary claim.

The requested 32-frame and 64-frame arms are not formal results: 26 and 25 frame directories exist, respectively, but no prediction files exist.

The bounded V3 technical pilots clarify the engineering limits without creating a formal frame-budget claim. Qwen 32-frame completed 100/100 rows with zero errors (A0 50/50, NEG 49/50 on the fixed 50-item subset). Qwen 64-frame produced only 8 valid rows; 32 rows exceeded the 8,192-token context with prompts of about 9,229 tokens. Both Video-LLaMA frame pilots failed at checkpoint load because the frozen EVCap checkpoint has a 16-frame positional embedding (`[16,768]`) and the model was constructed for 32 or 64 frames (`[32,768]`). These are engineering findings, not performance results. The Video-LLaMA modality arm produced 16 failures and zero predictions because the frozen adapter rejects multi-arm batches. These arms are reported as incomplete/withdrawn rather than imputed.

The adapted local CapST run completed 6360 rows from 3021 unique caption-reference pairs, with 8 parse failures and 6328 complete rows. Formal Qwen arms: ARM_A0 0.28974, ARM_A1 0.301659, ARM_A7 0.306539; formal Video-LLaMA arms: ARM_A0 0.227672, ARM_A1 0.249176, ARM_A7 0.252055. It is labelled `LOCALLY_REPRODUCED_CAPST_LOCAL_GEMMA` and `official_metric=false`; it is not the official Azure GPT CapST metric. Coverage and parse failures are reported rather than imputed.

### 4.7 Visual-risk screen

The reused V2 visual-risk screen evaluated 4,200 query–retrieval pairs with dHash/pHash comparisons under small temporal offsets and center crops. All 4,200 pairs were classified `NO_OBVIOUS_SIGNATURE_RISK`. The V2 sensitivity files show identical frozen-parent and exclusion estimates (for example, Qwen A1−A0 `n_entail_ref` +0.1133, 95% CI [0.0166, 0.2067] in both). This is a near-duplicate screen, not proof of semantic safety; it does not replace manual video review, which V3 does not perform.

## 5. Discussion

The central result is deliberately narrow. Under a strong model at a 98.6% ceiling, a controlled official negative action reduces accuracy by less than one percentage point, but the effect is precise and survives source-cluster resampling and Holm correction. The fact that the effect is small is itself informative: claims that retrieval noise massively corrupts strong video-language models should not be generalized from weak models or unrestricted prompts.

The no-video diagnostics prevent a purely linguistic reading. Text-only accuracy is high (81.6%), so the task contains a substantial language/option prior. Yet adding negative evidence without video lowers accuracy to 58.0%, and positive evidence raises it to 90.7%. The video is therefore not decorative, and the evidence channel is causally active in both directions. The correct interpretation is a joint dependence on visual content, option structure, and evidence text, not "the model ignores video" or "the model blindly follows retrieval."

The second architecture sharpens this. Video-LLaMA shows the same sign as Qwen under NEG (−2.08 points versus −0.86 points), but its A0 accuracy is only 46.39%, so its larger absolute change is not directly comparable. The consistency supports the direction of the effect across architectures; it does not establish a universal magnitude or a second independent dataset.

The second architecture is essential for a cross-model claim, but it also exposes an interface problem. A caption generator cannot be scored by free-form letter generation; the failed 41/41 A-bias pilot demonstrates how easily a parser can manufacture a result. The option-text likelihood interface is a defensible alternative because it scores the same four texts without a letter prior. Even so, a second architecture on the same task is not a second independent dataset. We therefore limit generalization to the tested models and the official ACH action dimension.

## 6. Limitations

1. **Ceiling compression.** A0 is 98.63%, so absolute effect sizes are small and may not transfer to harder or open-ended tasks.
2. **Controlled evidence, not natural retrieval.** NEG is an official negative action inserted as text. It is not a sample from a real retrieval system's error distribution.
3. **Text evidence only.** The primary intervention does not supply evidence videos; it isolates the text channel.
4. **Subset positivity.** POS_EXTERNAL exists for 728 items and does not survive Holm correction. POS_ORACLE_SELF is an oracle control.
5. **Official truth scope.** The released VidHalluc files cover the action dimension; no temporal or scene-transition claim is made.
6. **Metric limits.** CaReBench references are short and non-exhaustive. BLEU/CIDEr are degenerate; METEOR/ROUGE/SPICE are reference-consistency diagnostics only.
7. **Adapted CapST.** The local CapST reproduction is not the official Azure GPT metric and has parse failures/coverage limits.
8. **Incomplete arms.** 32/64-frame and modality-missing predictions do not exist; they are withdrawn, not imputed.
9. **No human annotation.** This is a design choice, not a claim that machine labels are equivalent to human judgment. The only closed-form truth used for the primary outcome is the official VidHalluc answer.
10. **Second model.** The Video-LLaMA full option-text result is reported above; it is a second architecture on the same task, not a second independent dataset.

## 7. Conclusion

A frozen, zero-human-annotation intervention on 2,783 official VidHalluc items shows that controlled conflicting text evidence reliably lowers Qwen's official action accuracy, while neutral evidence does not. The effect is small in absolute terms because the no-evidence ceiling is high, but it is stable under item and source-cluster resampling. No-video diagnostics show substantial language prior and strong bidirectional evidence sensitivity, ruling out a simple "vision-only" or "retrieval-only" explanation. The Video-LLaMA option-text interface is technically valid and the full 2,783-item run is complete: NEG − A0 is -0.020841 (Holm p=5.347275860136114e-08). We report incomplete arms and non-official metrics explicitly rather than filling gaps, and we make no claim beyond the tested models, the action dimension, and the controlled text-evidence design.

## Appendix A. Reproducibility artifacts

- Protocol: `v3/protocol/V3_ZERO_HUMAN_RESEARCH_PROTOCOL.md`
- Official-truth audit: `v3/protocol/OFFICIAL_GROUND_TRUTH_AUDIT.md`
- Leakage/denominator audit: `v3/protocol/V3_INPUT_LEAKAGE_AND_DENOMINATOR_AUDIT.md`
- Frozen manifest: `samples/V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl`
- Qwen predictions: `outputs/vidhalluc_qwen_full/predictions.jsonl`
- Qwen evaluation: `outputs/vidhalluc_qwen_full/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json`
- Video-LLaMA pilot: `outputs/videollama_smoke_optiontext_100/`
- Video-LLaMA full: `outputs/videollama_optiontext_full/` (receipt: `COMPLETED`)
- Text-only diagnostics: `outputs/text_only_full/`
- CaReBench metrics: `outputs/carebench_pycoco_full/`
- Secondary CPU analyses: `outputs/secondary_analysis/V3_SECONDARY_ANALYSES.md`
- Adapted CapST smoke: `outputs/smoke_capst_local/`
- Adapted CapST full: `outputs/capst_local_full/` (status: `COMPLETED`; not official CapST)

## Appendix B. Statistical definitions

For paired binary outcomes \(y_{i,a}, y_{i,b}\), the reported difference is \(\frac{1}{n}\sum_i (y_{i,a}-y_{i,b})\). Item intervals resample items with replacement; source-cluster intervals resample source videos and include all items from each selected source. Exact McNemar tests use the two discordant counts. Holm adjustment is applied across the six pre-specified contrasts. Missing or unparsed rows are incorrect in the primary denominator; upper bounds that treat them as correct are reported in the evaluator JSON.

## References (to be finalized against the journal style)

1. EVCap: Efficient Video Captioning with Cross-Gating Fusion. *Displays* 93 (2026) 103420.
2. Video-LLaMA: An Instruction-Tuned Audio-Visual Language Model for Video Understanding.
3. BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models.
4. Qwen Technical Report.
5. CaReBench: A Benchmark for Video Captioning with Reference Captions and Structured Events/Objects.
6. VidHalluc: Evaluating Hallucination in Video-Language Models.
7. VICuna: An Open-Source Chatbot Impressing GPT-4 with 90% ChatGPT Quality.
8. pycocoevalcap: Standard COCO Caption Evaluation Metrics.

## Appendix C. Final generated evidence snapshot

Generated: 2026-11-30T00:44:53.474225+00:00

### C.1 Video-LLaMA full

| Condition | n | Correct | Accuracy | Parse fail | Errors |
|---|---:|---:|---:|---:|---:|
| A0 | 2783 | 1291 | 0.463888 | 0 | 0 |
| NEU | 2783 | 1286 | 0.462091 | 0 | 0 |
| NEG | 2783 | 1233 | 0.443047 | 0 | 0 |
| POS_EXTERNAL | 728 | 327 | 0.449176 | 0 | 0 |
| POS_ORACLE_SELF | 2783 | 1406 | 0.50521 | 0 | 0 |

| Contrast | n pairs | Difference | 95% source-cluster CI | Holm p |
|---|---:|---:|---|---:|
| NEG_minus_A0 | 2783 | -0.020841 | [-0.027887, -0.013372] | 5.347275860136114e-08 |
| NEG_minus_NEU | 2783 | -0.019044 | [-0.024856, -0.013177] | 7.767978621284102e-10 |
| POS_EXTERNAL_minus_A0 | 728 | 0.021978 | [0.009511, 0.036111] | 0.004631638526916504 |
| POS_EXTERNAL_minus_NEU | 728 | 0.021978 | [0.008186, 0.037196] | 0.007438331842422485 |
| POS_ORACLE_SELF_minus_A0 | 2783 | 0.041322 | [0.032663, 0.050326] | 2.250095067078039e-21 |
| NEU_minus_A0 | 2783 | -0.001797 | [-0.00757, 0.003971] | 0.6254068289416486 |

### C.2 Adapted local CapST

| Family | Model | Arm | n | complete | coverage | CapST F1 |
|---|---|---|---:|---:|---:|---:|
| budget | Qwen/Qwen3.8-27B-FP8 | ARM_A3 | 600 | 597 | 0.995 | 0.308013 |
| budget | Qwen/Qwen3.8-27B-FP8 | ARM_A5 | 600 | 597 | 0.995 | 0.305469 |
| budget | videollama_evcap_frozen_v08 | ARM_A3 | 600 | 597 | 0.995 | 0.243894 |
| budget | videollama_evcap_frozen_v08 | ARM_A5 | 600 | 597 | 0.995 | 0.245378 |
| formal | Qwen/Qwen3.8-27B-FP8 | ARM_A0 | 600 | 597 | 0.995 | 0.28974 |
| formal | Qwen/Qwen3.8-27B-FP8 | ARM_A1 | 600 | 597 | 0.995 | 0.301659 |
| formal | Qwen/Qwen3.8-27B-FP8 | ARM_A7 | 600 | 597 | 0.995 | 0.306539 |
| formal | videollama_evcap_frozen_v08 | ARM_A0 | 600 | 598 | 0.996667 | 0.227672 |
| formal | videollama_evcap_frozen_v08 | ARM_A1 | 600 | 597 | 0.995 | 0.249176 |
| formal | videollama_evcap_frozen_v08 | ARM_A7 | 600 | 597 | 0.995 | 0.252055 |
| length | Qwen/Qwen3.8-27B-FP8 | ARM_A0 | 120 | 119 | 0.991667 | 0.271228 |
| length | Qwen/Qwen3.8-27B-FP8 | ARM_A1 | 120 | 119 | 0.991667 | 0.274292 |
| length | Qwen/Qwen3.8-27B-FP8 | ARM_A7 | 120 | 119 | 0.991667 | 0.27997 |

Judge calls: 18135; parse failures: 8; label: `LOCALLY_REPRODUCED_CAPST_LOCAL_GEMMA`; official: `False`.


### C.3 32/64-frame technical pilots

- `frame32_qwen_pilot`: status `COMPLETED`, rows `100`, errors `0`. Not a formal arm.
- `frame64_qwen_pilot`: status `COMPLETED`, rows `40`, errors `32`. Not a formal arm.
- `frame32_videollama_pilot`: status `MISSING`, rows `NA`, errors `NA`. Not a formal arm.
- `frame64_videollama_pilot`: status `MISSING`, rows `NA`, errors `NA`. Not a formal arm.

### C.4 Secondary analysis

`COMPLETE`: `outputs/secondary_analysis/V3_SECONDARY_ANALYSES.md`.
