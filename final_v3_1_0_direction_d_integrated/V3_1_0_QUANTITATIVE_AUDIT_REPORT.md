# UARCap v3.1.0 quantitative audit

The integration uses the completed results available on the morning of 2026-12-05 (Asia/Shanghai). Verification covered 85 pinned file blobs, all 52 entries across two upstream ledgers, 71 Holm values across 15 families, and 50 NEU/NEG accuracy cells. [Machine-readable audit](audit/V3_1_0_QUANTITATIVE_AUDIT_REPORT.json)

## Pinned sources

| Role | Commit |
| --- | --- |
| v3.0.2 source manuscript and validated assets | [f520d4e5f7ed30d5d07d1f6028bf51e442509cf5](https://github.com/Aksnes5/UARCap/commit/f520d4e5f7ed30d5d07d1f6028bf51e442509cf5) |
| Direction D formal delivery | [a47c25180d8bbe3d9d3626752c20a6b8d9761b8f](https://github.com/Aksnes5/UARCap/commit/a47c25180d8bbe3d9d3626752c20a6b8d9761b8f) |
| Completed E1/E2 formal delivery | [61fbfcb38a6966fc4564609ec185d4d019a3d86d](https://github.com/Aksnes5/UARCap/commit/61fbfcb38a6966fc4564609ec185d4d019a3d86d) |
| E1 execution and final extension analysis | [0a94225f7690d5ccd28d8ab8347c283f2585f999](https://github.com/Aksnes5/UARCap/commit/0a94225f7690d5ccd28d8ab8347c283f2585f999) |
| Protected E2 execution and selection code | [8c6f07ca43800b9e529663da1953d3c7b86e12c1](https://github.com/Aksnes5/UARCap/commit/8c6f07ca43800b9e529663da1953d3c7b86e12c1) |

Direction D reports `COMPLETE_VERIFIED` with a passing formal validation receipt. The extension terminal receipt reports `COMPLETED`, permits the five-model claim, and verifies 14,990 protected E2 rows (2,990 caption rows and 5 × 600 × 4 QA rows). It records zero repeat E2 GPU executions. E1 adds 4,800 swap predictions per 27B model. The manuscript analyzes 2,690 held-out captioning items and 600 common QA questions per model. The realized exchange block counts are 128 and 29. [Direction D receipt](evidence_inputs/d/FORMAL_VALIDATION_RECEIPT.json) · [Extension receipt](evidence_inputs/extension/FINAL_COMPLETION_RECEIPT.json)

Both full ledgers were rechecked from their pinned Git trees. The paper package includes 17 listed Direction D files and 13 listed extension files, all hash-verified. Full prediction and manifest archives remain at their pinned upstream paths. The immutable-input index records the upstream paths, Git object IDs and SHA-256 for the packaged evidence, code snapshots, inherited data, BibTeX and retained figures. [Source file index](evidence_inputs/PINNED_INPUTS.json)

## Caption results

| Condition | Mean PTB CIDEr ×100 |
| --- | ---: |
| SINGLE | 71.2085 |
| REAL | 68.0479 |
| SWAP-COH | 69.6608 |
| SWAP-DISP | 70.3302 |
| REAL-DISP | 69.3118 |

| Paired contrast | CIDEr | 95% block-t CI | Holm p | Family |
| --- | ---: | --- | ---: | --- |
| REAL − SWAP-COH | −1.613 | [−2.617, −0.609] | 0.005572 | Original caption Holm-3 |
| SWAP-COH − SWAP-DISP | −0.669 | [−1.455, +0.116] | 0.097616 | Original caption Holm-3 |
| SWAP-DISP − SINGLE | −0.878 | [−1.752, −0.005] | 0.097616 | Original caption Holm-3 |
| REAL-DISP − REAL | +1.264 | [+0.323, +2.204] | 0.017686 | E2 caption Holm-2 |
| Exploratory interaction | +0.595 | [−0.696, +1.886] | 0.363857 | E2 caption Holm-2 |

The three original caption contrasts add to REAL minus SINGLE. C2 meets the ±1.5 CIDEr interval criterion, and C3 is inconclusive after adjustment. REAL-DISP recovers 39.99% of the observed gap versus SINGLE and remains 1.897 CIDEr below it. The E2 interaction is nonsignificant. The E2 Track A JSON uses a generic `pp` field for its effect records. The analysis receives PTB CIDEr ×100 scores and the manuscript reports the effects in CIDEr points. [Original Track A](evidence_inputs/d/TRACK_A_FORMAL_ANALYSIS.json) · [E2 Track A](evidence_inputs/extension/E2_ANALYSIS/E2_TRACK_A_REAL_DISP_ANALYSIS.json)

Excess novel content-word overlap over a size/coverage-matched null vocabulary is 24.72 pp for REAL, 5.17 for SWAP-COH, 4.18 for SWAP-DISP and 31.82 for REAL-DISP. The measure captures surface overlap. The E2 candidate and matching audits supply the 15 within-background pairs, retrieval-similarity profiles, tokenizer checks and source-link graphs used in the manuscript. [Candidate audit](evidence_inputs/e2_audits/REAL_DISP_CANDIDATE_ASSET_AUDIT.json) · [Matching audit](evidence_inputs/e2_audits/REAL_DISP_MATCHING_AND_DEPENDENCY_AUDIT.json)

## Action QA statistical families

The signed conflict gap is `NEG − NEU`. Positive differences of gaps indicate less conflict loss. Each populated background averages TOP1 and TOP7 equally. The supplement gives NEU and NEG means for all 25 model–condition combinations. Its signed gaps use the correct counts implied by the corresponding 600 or 1,200 rows per polarity. E2 uses `S1_NEU` and `S1_NEG` for the single-cue comparator even where an internal result key ends in `vs_P0`. [E2 QA analysis](evidence_inputs/extension/E2_ANALYSIS/E2_TRACK_B_REAL_DISP_ANALYSIS.json) · [Extension statistics code](evidence_inputs/extension_code/stats_extension.py)

| Scope | Separate Holm families | Formal source |
| --- | --- | --- |
| Direction D original three | J1 × 3, J2/J3 × 6, J1 arms × 6 | [Original QA](evidence_inputs/d/TRACK_B_FORMAL_ANALYSIS.json) |
| E1 two 27B models | J1 × 2, J2/J3 × 4, J1 arms × 4 | [E1 two-model analysis](evidence_inputs/extension/E1_ANALYSIS/E1_TWO_27B_FORMAL_ANALYSIS.json) |
| E1 five-model sensitivity | J1 × 5, J2/J3 × 10, J1 arms × 10 | [E1 five-model analysis](evidence_inputs/extension/E1_ANALYSIS/E1_UNIFIED_5MODEL_SENSITIVITY_ANALYSIS.json) |
| E2 original three | Fourth-state change × 3, exploratory interaction × 3 | [E2 QA](evidence_inputs/extension/E2_ANALYSIS/E2_TRACK_B_REAL_DISP_ANALYSIS.json) |
| E2 five-model sensitivity | Fourth-state change × 5, exploratory interaction × 5 | [E2 QA](evidence_inputs/extension/E2_ANALYSIS/E2_TRACK_B_REAL_DISP_ANALYSIS.json) |

Mistral and Qwen3.5-9B clear the original three-model J1 adjustment (0.0390 and 0.0245). Their five-model J1 adjusted p-values are 0.08329973 and 0.04082291, respectively. Only Qwen3.5-9B clears the five-model threshold. All reported significance decisions use the appropriate adjusted p-values.

| Model | REAL-DISP − REAL in D (pp) | 95% CI | Holm p, five models | Decision |
| --- | ---: | --- | ---: | --- |
| Video-LLaMA | 0.000 | [−1.872, +1.872] | 1.000000 | Within ±2 pp |
| Mistral-24B | −2.167 | [−3.603, −0.730] | 0.022472 | Significant negative |
| Qwen3.5-9B | −0.917 | [−1.797, −0.036] | 0.167677 | Within ±2 pp |
| Qwen3.5-27B | −0.167 | [−0.765, +0.432] | 1.000000 | Within ±2 pp |
| Qwen3.8-27B | +0.250 | [−0.415, +0.915] | 1.000000 | Within ±2 pp |

## Historical decomposition

The inherited item-level Pearson and CGM correlations pair **G_NEU with G_NEG**. Across both columns and all five models, the values range from 0.241 to 0.388 and round to 0.24–0.39. The identity `H2 = G_NEG − G_NEU` establishes mathematical coupling separately. The prose and table caption now identify the correlated terms. The historical decomposition data, master and bibliography are byte-preserved. [Decomposition data](audit/EREAL_EXPLORATORY_PAIRED_DECOMPOSITION.json)

## Verification boundary and PDFs

The audit recomputes adjustments and paired arithmetic from the pinned formal outputs and verifies delivery hashes. The published intervals and benchmark scores come from the validated analyses. The integration performed zero model inferences, CIDEr rescoring or factuality annotations. Cohort conditioning, source reuse and ceiling effects remain part of the interpretation.

The 15-page manuscript and 10-page supplement were compiled with pdfLaTeX and BibTeX, rendered with Poppler and visually reviewed page by page. The final logs and auxiliary files were checked for unresolved references and citations, duplicate LaTeX labels and overfull boxes. Both PDFs use the inherited 210 × 280 mm geometry.
