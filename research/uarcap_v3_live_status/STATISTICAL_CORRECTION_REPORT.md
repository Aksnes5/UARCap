# Statistical Correction and Risk Report

Generated (UTC): `2026-12-11T22:41:11.434459+00:00`

## 1. Registered risks and disposition

1. **test2990 includes dev300.** The frozen pipeline reports test2990 as primary, but
   test2990 = 2,990 videos while the untouched split is 2,690; dev300 overlaps.
   - Disposition: keep test2990 as the frozen primary for comparability; additionally
     recompute the key contrasts on **test2690** (dev300 excluded).
   - Result: the FULL−MSR-VTT k=7 gap is −2.335 CIDEr on test2690
     (95% CI [−3.470, −1.151]); all six VideoUFO scales remain negative. The
     conclusion is not reversed by removing dev300.
2. **CONF_8 best-fixed-k selection on the evaluation set.** No A3 adaptive run exists
   (blocked), so no best-k selection was performed. No post-hoc best-k is reported as a
   confirmatory result anywhere in this delivery.

## 2. Multiple testing

- Confirmatory available subset: 4 tests (CONF_1, CONF_2, CONF_3-D, CONF_3-CF),
  Holm-corrected within those 4. The pre-registered family has 8 tests; the remaining 4
  are blocked. This is explicitly an **interim, family-incomplete** correction.
- Exploratory families are corrected separately within each declared family:
  - RQ1: six scales vs MSR-VTT, separately per k (6 tests per k).
  - P1: D/CF vs original, separately per database and k.
  - P5: four policies vs original k=7, separately per database.
- No exploratory p-value is promoted to confirmatory status.

## 3. Metric and bootstrap integrity

- Primary metric: corpus CIDEr ×100. Its value equals the mean of the frozen
  per-sample CIDEr values (verified for all runs), so the paired source-clustered
  bootstrap over videos is the correct resampling unit.
- Inference uses the frozen `source_clustered_bootstrap_paired` and
  `paired_did_interaction` functions (unchanged), with 2,000 bootstrap draws, seed 42.
- Cluster unit: source video/query; no query is treated as multiple independent samples.
- BLEU/METEOR/ROUGE-L corpus point estimates are read from the frozen evaluator outputs;
  they are not averaged as if independent per-sample values.

## 4. Raw vs corrected values

No metric was overwritten or “corrected”. This delivery adds:
- aggregation across the 62 verified runs,
- paired inference and confidence intervals,
- the untouched-split sensitivity analysis,
- explicit family-completeness and split-leakage caveats.

The original per-run `METRICS_SPLITS.json` files are preserved byte-for-byte and
delivered compressed with SHA-256 in `public_artifacts/metrics/`.

## 5. Dataset and pairing checks

- All 62 prediction files contain exactly 2,990 unique test IDs, zero empty rows, and a
  SHA-256 matching the DAG receipt.
- Paired tests use the intersection of per-sample CIDEr keys; the intersection is
  2,990/2,690 as expected for the respective splits.
- No incomplete/running task is included in any formal result.
