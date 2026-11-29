# V3 TEXT_ONLY / EVIDENCE_ONLY diagnostic report

**Post-hoc diagnostic; not pre-registered. All values come from persisted model outputs. No new human annotation.**

## Full Qwen diagnostics

- TEXT_ONLY: 2,270 / 2,783 correct = **81.57%**
- Full-video A0 on the same items: 2,745 / 2,783 = **98.63%**
- Paired transitions (A0 vs TEXT_ONLY):
  - both correct: 2,249
  - video correct, text-only wrong: 496
  - video wrong, text-only correct: 21
  - both wrong: 17
- The video adds about **17.1 percentage points** over text-only on the same items. This is a strong visual-dependence signal, but TEXT_ONLY at 81.6% also shows a substantial language shortcut; it does not show that the video is unnecessary.

## Evidence-only on the fixed 728-item POS_EXTERNAL subset

- A0 (video, no evidence): 715 / 728 = **98.21%**
- TEXT_ONLY: 581 / 728 = **79.81%**
- EVIDENCE_ONLY_POS_EXTERNAL: 660 / 728 = **90.66%**
- EVIDENCE_ONLY_NEG: 422 / 728 = **57.97%**

The evidence-only conditions receive no video. Supporting text evidence moves accuracy toward POS, while conflicting text evidence produces a large drop. These are controlled text-evidence diagnostics, not natural retrieval estimates.

## Required interpretation

- The near-ceiling A0 is supported by the video but not exclusively: text-only is already 81.6%.
- Contrast effects cannot be interpreted as pure visual reasoning; evidence text alone changes answers.
- The diagnostic is post-hoc and must be reported separately from the pre-registered Qwen intervention.
