# UARCap Direction D Extension — E2 Scoped Statistical Report

**Status: SCOPED / PARTIAL.** This report covers only the completed E2 REAL-DISP tasks.
E1 (two 27B three-state baselines) never ran, so the expected 5-model unified claim is
**not permitted**; the two 27B E2 prediction sets exist but have no 3-state baseline to
contrast against until E1 completes.

- Pinned commit: `8c6f07ca43800b9e529663da1953d3c7b86e12c1`
- Analysis artifacts: `E2_ANALYSIS/E2_TRACK_A_REAL_DISP_ANALYSIS.json`,
  `E2_ANALYSIS/E2_TRACK_B_REAL_DISP_ANALYSIS.json`,
  `E2_ANALYSIS/E2_UNIFIED_ANALYSIS_SUMMARY.json`
- `complete_5model_claim_permitted = false`
- All analyses are marked `is_mock=false`; backends are real GPU.

## Statistical framework (frozen, unchanged)

- Unit: paired item-level differences; Track A in CIDEr points on test2690 (2,690 videos,
  128 exchange blocks); Track B in percentage points on 600 items (29 exchange blocks).
- Primary inference: block-clustered Student-t with `df = B-1`, plus 2,000-replicate
  cluster-bootstrap envelope; multi-way CGM sensitivity reported in the JSON.
- Equivalence margins: Track A ±1.50 CIDEr; Track B ±2.00 pp.
- E2 tests form **isolated secondary Holm families** (`E2_TA_REAL_DISP_HOLM2`,
  `orig3_extension_holm`). They never alter the original Direction D primary 3-regime
  inference.
- Verdict B framing: REAL-DISP is a length/similarity-controlled diversity-retrieval
  complement, **not** a strict marginal-preserving orthogonal 2×2 factorial design.

## Track A — A7_REAL_DISP (2,690 scored videos)

Arm means (CIDEr): A1 71.2085 · A7_REAL 68.0479 · A3_SWAP_COH 69.6608 ·
A4_SWAP_DISP 70.3302 · **A7_REAL_DISP 69.3118**.

| Contrast | Estimate | 95% block-t CI | Holm p | Status |
|---|---:|---|---:|---|
| `E2_TA1`: REAL_DISP − REAL | **+1.264** | [0.323, 2.204] | 0.0177 | SIG_POS |
| `E2_TA2`: (REAL_DISP−REAL) − (SWAP_DISP−SWAP_COH) | +0.595 | [−0.696, 1.886] | 0.3639 | INCONCLUSIVE |

Supplementary descriptive: REAL_DISP − T1V1 = **−1.897** CIDEr, CI [−2.954, −0.839],
p = 0.0005 (descriptive, outside the primary Holm family). Lexical-adoption diagnostics
and paired turnover are in the analysis JSON.

## Track B — REAL_DISP vs REAL, scoped to 3 models (600 items each)

D is defined as NEG accuracy − NEU accuracy (more negative = stronger conflict loss).
`E2_TB1 = D_REAL_DISP − D_REAL`; positive means REAL_DISP is less harmed by conflict.

| Model | `E2_TB1` ΔD | 95% block-t CI | Holm p | Status |
|---|---:|---|---:|---|
| Video-LLaMA/EVCap | 0.000 pp | [−1.872, 1.872] | 1.000 | EQUIV |
| Mistral-24B-FP8 | **−2.167 pp** | [−3.603, −0.730] | 0.0135 | SIG_NEG |
| Qwen3.5-9B | −0.917 pp | [−1.797, −0.036] | 0.0838 | EQUIV |

Arm-level decomposition (REAL_DISP − REAL), required to avoid reading a NEU-driven gap
as overall improvement:

| Model | ΔNEU acc | ΔNEG acc | Designated-distractor NEG | NEU regime means (S1 / REAL / DISP) | NEG regime means (S1 / REAL / DISP) |
|---|---:|---:|---:|---|---|
| Video-LLaMA | −0.25 pp | −0.25 pp | −1.000 pp | 38.17 / 48.75 / 48.50 | 20.00 / 30.50 / 30.25 |
| Mistral-24B | +0.50 pp | −1.667 pp | +1.000 pp | 85.00 / 86.42 / 86.92 | 77.00 / 82.92 / 81.25 |
| Qwen3.5-9B | +0.667 pp | −0.25 pp | +0.167 pp | 96.17 / 95.08 / 95.75 | 91.00 / 92.92 / 92.67 |

Exploratory interaction `E2_TB2 = (REAL_DISP−REAL) − (SWAP_DISP−SWAP_COH)`:

| Model | Estimate | 95% block-t CI | Holm p | Status |
|---|---:|---|---:|---|
| Video-LLaMA | −1.000 pp | [−3.963, 1.963] | 0.990 | INCONCLUSIVE |
| Mistral-24B | −1.833 pp | [−4.063, 0.396] | 0.310 | INCONCLUSIVE |
| Qwen3.5-9B | −0.167 pp | [−1.417, 1.083] | 0.990 | EQUIV |

Repair/harm counts and the four-stratum decomposition are in the Track B analysis JSON;
the identity `sum(weighted_contrib) == exact_overall` holds to numerical precision for all
three models (residual ≤ 1.1e-16 pp).

## Interpretation boundaries (mandatory)

- The 5-model unified claim is **not** permitted; the two 27B E2 models are excluded from
  this report because their 3-state baselines require E1.
- REAL-DISP selects new captions from frozen Top-20 ranks 7–20; SWAP regimes are exact
  involutive permutations. The dispersion steps are therefore not identical.
- REAL-DISP incurs a small X-CLIP similarity drop (mean −0.0058, −1.99% relative) and a
  post-hoc lexical hit shift; interpret with the unchanged-mention stratum.
- CIDEr is not factual correctness; lexical adoption is not an internal attention readout.
- Report NEU and NEG separately: a D improvement caused by NEU decline is not an overall
  gain.
- The shared retrieval-source dependency and large connected components remain a
  scientific limitation.

## What remains

E1 (Qwen3.5-27B-FP8, Qwen3.8-27B-FP8; 9,600 formal rows) is blocked by an internal API
mismatch in the pinned commit:

```
verify_track_b_replay_equivalence() got an unexpected keyword argument 'historical_rows'
```

Call site `two_27b_pipeline.py:750` passes `historical_rows/expected_conditions/
min_answer_match/min_parse_rate`; the gate accepts `historical_indexed/
require_real_backend/min_exact_answer_match`. After a Windows-side fix and a new pinned commit,
resume with `full-extension-queue`; validated E2 tasks auto-skip.
