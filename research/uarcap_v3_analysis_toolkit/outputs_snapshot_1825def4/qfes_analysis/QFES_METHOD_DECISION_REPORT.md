# UARCap V3 QFES Method Decision Report (Automated, Protocol-Locked)

- Generated (UTC): `2026-12-11T18:03:50.806900+00:00`
- Primary Evaluation Split: `test2690`
- Completed P2 Formal Tasks: `2 / 24`
- Non-Factuality Notice: CIDEr, BLEU-1..4, METEOR, and ROUGE-L measure surface n-gram similarity to reference captions, NOT factual correctness or hallucination rate.

## Per-(Database, k) Decision Matrix

| Database | k | Scenario | Verdict Title | F5 − Orig | F5 − F1 | F5 − RandMean |
|---|---:|---|---|---:|---:|---:|
| `videoufo_full` | 7 | **PENDING_FORMAL_F5** | Formal QFES (F5) Incomplete — Decision Deferred | PENDING | PENDING | PENDING |
| `videoufo_full` | 5 | **PENDING_FORMAL_F5** | Formal QFES (F5) Incomplete — Decision Deferred | PENDING | PENDING | PENDING |
| `msrvtt_orig` | 7 | **PENDING_FORMAL_F5** | Formal QFES (F5) Incomplete — Decision Deferred | PENDING | PENDING | PENDING |
| `msrvtt_orig` | 5 | **PENDING_FORMAL_F5** | Formal QFES (F5) Incomplete — Decision Deferred | PENDING | PENDING | PENDING |

## Scenario Evidence Boundaries & Actionable Next Steps

### `videoufo_full` (k=7) — **PENDING_FORMAL_F5**
- **Boundary**: Formal F5 test2690/test2990 inference has NOT finished yet. Completed controls (e.g. F1 / F2A) inform budget/random baselines ONLY and CANNOT establish QFES efficacy.
- **Completed Control Deltas**: `{"f1_minus_orig": 0.5789, "f2a_minus_orig": 1.0667, "f2a_minus_f1": 0.4878}`
  - Wait for formal P2 F2B, F3, F4, F5 completion on Ubuntu A6000 server.
  - Re-run this exact analyzer with zero protocol modifications once F5 completes.

### `videoufo_full` (k=5) — **PENDING_FORMAL_F5**
- **Boundary**: Formal F5 test2690/test2990 inference has NOT finished yet. Completed controls (e.g. F1 / F2A) inform budget/random baselines ONLY and CANNOT establish QFES efficacy.
- **Completed Control Deltas**: `{"f1_minus_orig": null, "f2a_minus_orig": null, "f2a_minus_f1": null}`
  - Wait for formal P2 F2B, F3, F4, F5 completion on Ubuntu A6000 server.
  - Re-run this exact analyzer with zero protocol modifications once F5 completes.

### `msrvtt_orig` (k=7) — **PENDING_FORMAL_F5**
- **Boundary**: Formal F5 test2690/test2990 inference has NOT finished yet. Completed controls (e.g. F1 / F2A) inform budget/random baselines ONLY and CANNOT establish QFES efficacy.
- **Completed Control Deltas**: `{"f1_minus_orig": null, "f2a_minus_orig": null, "f2a_minus_f1": null}`
  - Wait for formal P2 F2B, F3, F4, F5 completion on Ubuntu A6000 server.
  - Re-run this exact analyzer with zero protocol modifications once F5 completes.

### `msrvtt_orig` (k=5) — **PENDING_FORMAL_F5**
- **Boundary**: Formal F5 test2690/test2990 inference has NOT finished yet. Completed controls (e.g. F1 / F2A) inform budget/random baselines ONLY and CANNOT establish QFES efficacy.
- **Completed Control Deltas**: `{"f1_minus_orig": null, "f2a_minus_orig": null, "f2a_minus_f1": null}`
  - Wait for formal P2 F2B, F3, F4, F5 completion on Ubuntu A6000 server.
  - Re-run this exact analyzer with zero protocol modifications once F5 completes.

## Full 5-Scenario Decision Reference Table (A / B / C / D / E)

- **Case A**: QFES > Original, F1, and Pooled F2 (Holm-confirmed) → Proceed with Diagnostic + Method paper; prioritize P3/P6/P7/P9 generalization.
- **Case B**: QFES > Original, NOT > F1 whole-caption budget → Improvement is primarily prompt-budget compression; emphasize F1/budget mechanism.
- **Case C**: QFES > Original & F1, NOT > F2 random span deletion → Syntax-preserving modifier pruning drives the gain; inspect F-C / G1 entity signals.
- **Case D**: Single ablation (F3 or F4) > F5 joint → Report transparently; DO NOT swap primary confirmatory method post-hoc; audit signal weighting.
- **Case E**: QFES shows no confirmed improvement (or negative delta) vs Original → Route 2 rigorous diagnostic & negative-result publication.
