# V3 Clean VidHalluc ACH Combined Evaluation Results

- **Protocol**: `POST_AUDIT_REVISED_PROTOCOL_NOT_ORIGINAL_PREREGISTRATION`
- **Completion Status**: **`COMPLETE_FORMAL_RESULTS`**
- **Denominator Rule**: Frozen manifest denominators (`2,783` for A0/NEU/NEG; `728` for POS_EXTERNAL); all missing/error/parse-fail/tie outcomes counted as incorrect in primary accuracy, with complete-case sensitivity reported separately.
- **Primary Inference**: Multi-way CGM cluster-robust Wald separating `query_source`, `arm_a_evidence_source`, and `arm_b_evidence_source` (PSD floor + Holm-Bonferroni FWER + conservative cluster bootstrap envelope CI).

## Primary Model (Qwen3.8-27B-FP8)

| Condition | Frozen n | Correct | Primary Acc | Valid | Tie | ParseFail | Error | Missing | Complete-Case Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 | 2783 | 2639 | 0.9483 | 2783 | 0 | 0 | 0 | 0 | 0.9483 |
| NEU | 2783 | 2639 | 0.9483 | 2783 | 0 | 0 | 0 | 0 | 0.9483 |
| NEG | 2783 | 2585 | 0.9289 | 2783 | 0 | 0 | 0 | 0 | 0.9289 |
| POS_EXTERNAL | 728 | 709 | 0.9739 | 728 | 0 | 0 | 0 | 0 | 0.9739 |

| Contrast | Frozen n | Delta | Multi-Way CGM SE | CGM p | Holm CGM p | Conservative Boot Envelope CI | Active Dims |
|---|---:|---:|---:|---:|---:|---|---|
| NEG_minus_A0 | 2783 | -0.0194 | 0.0030 | 1.795e-10 | 7.881e-10 | [-0.0256, -0.0138] | `query_source,NEG_evidence_source` |
| NEG_minus_NEU | 2783 | -0.0194 | 0.0030 | 1.576e-10 | 7.881e-10 | [-0.0255, -0.0137] | `query_source,NEG_evidence_source,NEU_evidence_source` |
| POS_EXTERNAL_minus_A0 | 728 | +0.0096 | 0.0036 | 0.007826 | 0.02348 | [+0.0028, +0.0173] | `query_source,POS_EXTERNAL_evidence_source` |
| POS_EXTERNAL_minus_NEU | 728 | +0.0096 | 0.0036 | 0.007913 | 0.02348 | [+0.0028, +0.0174] | `query_source,POS_EXTERNAL_evidence_source,NEU_evidence_source` |
| NEU_minus_A0 | 2783 | +0.0000 | 0.0015 | 1 | 1 | [-0.0032, +0.0029] | `query_source,NEU_evidence_source` |

## Secondary Model (Video-LLaMA/EVCap)

| Condition | Frozen n | Correct | Primary Acc | Valid | Tie | ParseFail | Error | Missing | Complete-Case Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 | 2783 | 1087 | 0.3906 | 2783 | 0 | 0 | 0 | 0 | 0.3906 |
| NEU | 2783 | 1036 | 0.3723 | 2783 | 0 | 0 | 0 | 0 | 0.3723 |
| NEG | 2783 | 620 | 0.2228 | 2783 | 0 | 0 | 0 | 0 | 0.2228 |
| POS_EXTERNAL | 728 | 654 | 0.8984 | 728 | 0 | 0 | 0 | 0 | 0.8984 |

| Contrast | Frozen n | Delta | Multi-Way CGM SE | CGM p | Holm CGM p | Conservative Boot Envelope CI | Active Dims |
|---|---:|---:|---:|---:|---:|---|---|
| NEG_minus_A0 | 2783 | -0.1678 | 0.0081 | 3.022e-94 | 1.511e-93 | [-0.1840, -0.1514] | `query_source,NEG_evidence_source` |
| NEG_minus_NEU | 2783 | -0.1495 | 0.0076 | 4.174e-85 | 1.67e-84 | [-0.1647, -0.1343] | `query_source,NEG_evidence_source,NEU_evidence_source` |
| POS_EXTERNAL_minus_A0 | 728 | +0.3942 | 0.0270 | 3.232e-48 | 6.465e-48 | [+0.3445, +0.4486] | `query_source,POS_EXTERNAL_evidence_source` |
| POS_EXTERNAL_minus_NEU | 728 | +0.4231 | 0.0244 | 4.022e-67 | 1.206e-66 | [+0.3777, +0.4722] | `query_source,POS_EXTERNAL_evidence_source,NEU_evidence_source` |
| NEU_minus_A0 | 2783 | -0.0183 | 0.0054 | 0.0007362 | 0.0007362 | [-0.0291, -0.0074] | `query_source,NEU_evidence_source` |

## No-Video Diagnostics (Frozen Common Denominators)

| Diagnostic Arm | Frozen n | Correct | Primary Acc | ParseFail | Error | Missing |
|---|---:|---:|---:|---:|---:|---:|
| TEXT_ONLY | 2783 | 1293 | 0.4646 | 0 | 0 | 0 |
| EVIDENCE_ONLY_POS_EXTERNAL | 728 | 544 | 0.7473 | 0 | 0 | 0 |
| EVIDENCE_ONLY_NEG | 728 | 131 | 0.1799 | 0 | 0 | 0 |

| Paired Diagnostic Contrast | Frozen n | Delta | Multi-Way CGM p | Conservative Boot CI | Identity OK |
|---|---:|---:|---:|---|---|
| EVIDENCE_ONLY_POS_EXTERNAL_minus_TEXT_ONLY_common728 | 728 | +0.3228 | 1.79e-77 | [+0.2880, +0.3564] | `True` |
| EVIDENCE_ONLY_NEG_minus_TEXT_ONLY_common728 | 728 | -0.2445 | 3.935e-52 | [-0.2767, -0.2130] | `True` |
| Qwen_RealVideo_A0_minus_TEXT_ONLY_frozen2783 | 2783 | +0.4837 | 0 | [+0.4647, +0.5016] | `True` |
| Qwen_RealVideo_POS_EXTERNAL_minus_EVIDENCE_ONLY_POS_EXTERNAL_common728 | 728 | +0.2266 | 1.12e-35 | [+0.1903, +0.2634] | `True` |
| Qwen_RealVideo_NEG_minus_EVIDENCE_ONLY_NEG_common728 | 728 | +0.7665 | 0 | [+0.7340, +0.8000] | `True` |

