# VidHalluc ACH official-truth controlled-evidence protocol (V3)

## Design

Closed-form MCQ intervention on VidHalluc ACH. The question and the correct answer are taken verbatim from the official `ach_mcq.json`; the paired clip and its official opposite binary label come from `ach_binaryqa.json`. No new human annotation, no LLM-generated answer key.

| Condition | Evidence | Provenance |
|---|---|---|
| A0 | none | none |
| NEU | official action of an unrelated clip, not among the query options | official action label, label-disjoint |
| NEG | official action of the paired clip | paired clip's official action / official No for the query action |
| POS_EXTERNAL | official action of a different clip that truly has the target action | official action label (subset only) |
| POS_ORACLE_SELF | query clip's own official action | positive control; NOT external retrieval |

All conditions share the same four options, the same deterministic option permutation, the same 16-frame sampling, and the same answer instruction. Accuracy is scored by option content, not by letter.

## Frozen sample

- Eligible confirmatory items: **2826**
- Unique query clips: 2679; unique sources: 1556
- POS_EXTERNAL available: 742; POS_ORACLE_SELF: 2826; NEG: 2826; NEU: 2826
- Same-source pairs: 2570; different-source pairs: 256
- Video-LLaMA secondary subset: 600
- Manifest SHA-256: `c772ca499372d9b28a0243def67dd2701e8d1551c2be53f5e17d08636b3ee53d`

## Claims and limits

- Official truth exists for the **action** dimension only in the released ACH files used here. No temporal-sequence or scene-transition claim is made.
- NEG evidence is a controlled intervention built from an official true action of the paired clip. It is **not** an estimate of natural retrieval error rates.
- POS_EXTERNAL is available only for a subset; the full-set positive control is POS_ORACLE_SELF, which is oracle-derived and cannot support a claim of external retrieval gain.
- NEU is label-disjoint and excluded from the query options; this is lexical/label-level disjointness, not a proof of semantic irrelevance. Report NEU as a surface/plausibility control with this caveat.
- All conditions are paired by item. Statistics use paired bootstrap and source-cluster bootstrap; unresolved/missing outputs remain in the denominator.

## Primary estimands

1. Accuracy by condition (A0, NEU, NEG, POS_EXTERNAL, POS_ORACLE_SELF).
2. NEG - A0 and NEG - NEU: conflict-induced error.
3. POS_EXTERNAL - A0 and POS_EXTERNAL - NEU (subset): supporting-evidence gain.
4. Transition matrix: correct->wrong, wrong->correct, same-error.
5. Known-wrong-option selection rate for items where the negative action is an option.
6. Source-cluster bootstrap CIs and McNemar tests; Holm correction across the pre-specified contrasts.
