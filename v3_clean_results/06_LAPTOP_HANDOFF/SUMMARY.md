# V3 Clean — final Tier A results

- Source commit: `ebf6cdb9dcda19564da90ab79b12781aa448b97f`
- Frozen manifest SHA-256: `de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40`
- Protocol status: `POST_AUDIT_REVISED_PROTOCOL_NOT_ORIGINAL_PREREGISTRATION`
- Completion: `COMPLETE_FORMAL_RESULTS`
- No legacy leaked predictions were used.

## Prediction integrity

| Component | Expected keys | Actual unique | Missing | Parse fail | Runtime error |
|---|---:|---:|---:|---:|---:|
| Qwen formal A0/NEU/NEG/POS_EXTERNAL | 9,077 | 9,077 | 0 | 0 | 0 |
| Video-LLaMA formal A0/NEU/NEG/POS_EXTERNAL | 9,077 | 9,077 | 0 | 0 | 0 |
| Qwen no-video diagnostics | 4,239 | 4,239 | 0 | 0 | 0 |
| **Total** | **22,393** | **22,393** | **0** | **0** | **0** |

## Qwen3.8-27B-FP8

| Condition | n | Correct | Accuracy |
|---|---:|---:|---:|
| A0 | 2,783 | 2,639 | 0.9483 |
| NEU | 2,783 | 2,639 | 0.9483 |
| NEG | 2,783 | 2,585 | 0.9289 |
| POS_EXTERNAL | 728 | 709 | 0.9739 |

| Contrast | n | Delta | Multi-way CGM SE | Holm p | Conservative cluster CI |
|---|---:|---:|---:|---:|---|
| NEG−A0 | 2,783 | −0.019404 | 0.003042 | 7.881e−10 | [−0.025587, −0.013773] |
| NEG−NEU | 2,783 | −0.019404 | 0.003042 | 7.881e−10 | [−0.0255, −0.0137] |
| POS_EXTERNAL−A0 | 728 | +0.0096 | 0.0036 | 0.02348 | [+0.0028, +0.0173] |
| NEU−A0 | 2,783 | 0.0000 | 0.0015 | 1.0 | [−0.0032, +0.0029] |

## Video-LLaMA / frozen EVCap

| Condition | n | Correct | Accuracy |
|---|---:|---:|---:|
| A0 | 2,783 | 1,087 | 0.3906 |
| NEU | 2,783 | 1,036 | 0.3723 |
| NEG | 2,783 | 620 | 0.2228 |
| POS_EXTERNAL | 728 | 654 | 0.8984 |

| Contrast | n | Delta | Multi-way CGM SE | Holm p | Conservative cluster CI |
|---|---:|---:|---:|---:|---|
| NEG−A0 | 2,783 | −0.167805 | 0.0081 | 1.511e−93 | [−0.1840, −0.1514] |
| NEG−NEU | 2,783 | −0.1495 | 0.0076 | 1.67e−84 | [−0.1647, −0.1343] |
| POS_EXTERNAL−A0 | 728 | +0.3942 | 0.0270 | 6.465e−48 | [+0.3445, +0.4486] |
| NEU−A0 | 2,783 | −0.0183 | 0.0054 | 7.362e−4 | [−0.0291, −0.0074] |

## Model × evidence interaction (NEG−A0)

- Difference-in-differences (Qwen minus Video-LLaMA): `+0.148401`
- Multi-way CGM SE: `0.008733`
- Conservative cluster envelope CI: `[+0.131455, +0.166183]`
- Holm-adjusted p: `3.680e−64`
- Qwen delta: `−0.019404`; Video-LLaMA delta: `−0.167805`

## No-video diagnostics (frozen common denominators)

| Diagnostic | n | Correct | Accuracy |
|---|---:|---:|---:|
| TEXT_ONLY | 2,783 | 1,293 | 0.4646 |
| EVIDENCE_ONLY_POS_EXTERNAL | 728 | 544 | 0.7473 |
| EVIDENCE_ONLY_NEG | 728 | 131 | 0.1799 |

| Paired contrast (common 728) | Delta | Multi-way CGM p | Conservative cluster CI |
|---|---:|---:|---|
| POS evidence − TEXT_ONLY | +0.322802 | 1.79e−77 | [+0.288844, +0.356760] |
| NEG evidence − TEXT_ONLY | −0.244505 | 3.935e−52 | [−0.2767, −0.2130] |

## Scoring sensitivity

The combined JSON contains `scoring_sensitivity_option_text` for Video-LLaMA and
full per-token likelihood fields in the raw predictions. See
`02_PREDICTIONS/vidhalluc_videollama_clean_full/predictions.jsonl`.

## Boundary

All results above are the clean Tier A results. No CaReBench regeneration, no CapST
full rerun, no POS_ORACLE_SELF full rerun, no 32/64-frame rerun, and no third model
were run.
