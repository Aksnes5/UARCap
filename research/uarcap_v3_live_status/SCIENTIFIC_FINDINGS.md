# UARCap V3.0 Scientific Findings (interim, data-derived)

Generated (UTC): `2026-12-11T13:02:11.586724+00:00` · split: `test2990` (point estimates) · inference: frozen
paired cluster bootstrap, 2,000 draws, seed 42, Holm within each declared family.

> **Non-factuality warning.** CIDEr, BLEU, METEOR and ROUGE-L are lexical/matching
> metrics. They do not measure factual correctness or hallucination.

## 1. Confirmatory family — available pre-registered subset only

| hypothesis | mean Δ CIDEr ×100 | 95% CI | raw p | Holm p (available 4) | reject |
|---|---:|---|---:|---:|:---:|
| `CONF_1_FULL_VS_ORIG_K7` | -2.261 | [-3.388, -1.181] | 0.0000 | 0.0000 | True |
| `CONF_2_DB_X_K5_TO_K7` | -1.112 | [-2.066, -0.151] | 0.0220 | 0.0220 | True |
| `CONF_3_RANK_ORIG_VS_D_K1_TO_K7` | 2.636 | [1.553, 3.759] | 0.0000 | 0.0000 | True |
| `CONF_3_RANK_ORIG_VS_CF_K1_TO_K7` | 2.446 | [1.398, 3.541] | 0.0000 | 0.0000 | True |

- `CONF_1` (FULL − MSR-VTT at k=7) is **negative** and survives Holm.
- `CONF_2` ((FULL7−FULL5)−(ORIG7−ORIG5)) is **negative**: increasing k from 5 to 7
  hurts the FULL corpus more than MSR-VTT.
- `CONF_3` is the paired difference-in-differences
  `(ORIG7−ORIG1)−(D7−D1)` (and likewise CF). A positive value means the original
  reranker gains more from k=1→7 than the D/CF variant. Both are positive and survive Holm.
- **Family-completeness caveat:** only 4 of the pre-registered 8 confirmatory tests are
  currently testable. Holm here is over the available 4, not the full 8; treat as
  interim, not final family-wise confirmation. CONF_4–CONF_8 require the blocked QFES runs.

## 2. Exploratory — corpus scaling at k=7 (each scale − MSR-VTT)

| scale vs MSR-VTT | mean Δ CIDEr ×100 | 95% CI | Holm p (6) | reject |
|---|---:|---|---:|:---:|
| videoufo_10k | -3.418 | [-4.560, -2.394] | 0.0000 | True |
| videoufo_50k | -1.930 | [-2.983, -0.875] | 0.0010 | True |
| videoufo_100k | -2.401 | [-3.498, -1.243] | 0.0000 | True |
| videoufo_250k | -2.264 | [-3.350, -1.158] | 0.0000 | True |
| videoufo_500k | -2.766 | [-3.933, -1.653] | 0.0000 | True |
| videoufo_full | -2.261 | [-3.388, -1.181] | 0.0000 | True |

All six VideoUFO scales are **lower** than MSR-VTT at k=7. The same negative direction
holds at k=1/3/5 (see `STATISTICAL_RESULTS.csv`). This is an exploratory family, not a
pre-registered confirmatory claim.

## 3. Untouched-split sensitivity (test2690, excludes dev300)

| scale vs MSR-VTT, k=7 | mean Δ | 95% CI | Holm p |
|---|---:|---|---:|
| videoufo_10k | -3.570 | [-4.718, -2.371] | 0.0000 |
| videoufo_50k | -2.087 | [-3.218, -0.975] | 0.0020 |
| videoufo_100k | -2.651 | [-3.804, -1.469] | 0.0000 |
| videoufo_250k | -2.407 | [-3.526, -1.225] | 0.0000 |
| videoufo_500k | -2.915 | [-4.040, -1.790] | 0.0000 |
| videoufo_full | -2.335 | [-3.470, -1.151] | 0.0000 |

The direction and magnitude of the FULL-vs-MSR-VTT gap persist (−2.34 CIDEr points),
so the finding is not an artifact of the dev300 overlap in test2990.

## 4. Ranking variants (P1)

- On MSR-VTT at k=7: D = 71.130,
  CF = 70.437,
  original = 70.792.
  Neither difference survives Holm (D +0.34, Holm p=0.62; CF −0.36, Holm p=0.62).
- On VideoUFO-full at k=7: D = 66.174,
  CF = 66.735,
  original = 68.531.
  Both are significantly **worse** than the original reranker at k=7.

## 5. Adaptive evidence budgets (P5, exploratory)

No policy shows a Holm-significant improvement over the original k=7 result on
VideoUFO-full or 100k. The largest raw gains are `hist_simgap_fair` (+0.69 on FULL,
raw p=0.075; +0.93 on 100k, raw p=0.021) but neither survives the 4-test Holm family.
On MSR-VTT, `a1` is statistically negative but practically negligible (−0.04 CIDEr,
only 7 non-tied samples); `hist_simgap_fair` is −0.81 (raw p=0.026, Holm p=0.078).

## 6. P4A independent chain (descriptive)

At k=7, chain_b gives 10k=67.776,
100k=68.219,
500k=68.131.
The ordering agrees with the P0 chain (small corpus worse than larger ones), but this
chain is a separate retrieval replica and is not pooled with P0.

## 7. What is supported, not supported, and missing

**Supported (scoped to text-only retrieval + original phrase-ROUGE reranking):**
1. MSR-VTT retrieval yields higher CIDEr than every tested VideoUFO scale at k=1/3/5/7.
2. The full 1,091,712-clip corpus does **not** improve CIDEr over MSR-VTT; it is
   significantly worse at k=7 (CONF_1) and degrades more from k=5 to k=7 (CONF_2).
3. Replacing original reranking with D or CF does not improve the full-corpus curve;
   the original reranker's k=1→7 gain is larger (CONF_3).

**Not supported / negative:**
1. "A larger external retrieval database improves caption quality" — contradicted here.
2. "D/CF reranking improves over original on full VideoUFO" — contradicted.
3. "Adaptive evidence budgeting beats the original fixed-k result" — no Holm-significant
   evidence yet.

**Not yet testable / not yet complete (current snapshot):**
- 122 tasks PENDING and 52 READY; see section 6 for the per-phase breakdown.
- The P2 tokenizer gate is **PASSED** (`PASS_P2_FORMAL_AUTHORIZED`) and no longer blocks any task.
- P9 VidHalluc remains independently asset-blocked (missing shared600 assets); this is not a scientific negative result.

## 8. Provenance

Every number above is computed from a completed run listed in
`ALL_EXPERIMENT_RESULTS.csv` with a matching prediction SHA and run receipt.
No value is imputed, extrapolated, or taken from a still-running task.
