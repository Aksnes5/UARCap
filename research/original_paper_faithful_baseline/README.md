# Original-Paper-Faithful Video Retrieval Baseline (2026-12)

Strict single-variable experiment requested by the advisor: restore the original paper's
retrieval + fine-grained caption-quality re-ranking, disable external visual retrieval,
and vary **only** the external text retrieval database (MSR-VTT vs six nested VideoUFO
scales).

Paper: *Retrieval Augmented Video Captioning with Quality-Aware Re-Ranking and
Cross-Gating Fusion*, Displays 93 (2026) 103420.

## Reused verified results (no GPU re-run)

The 2026-11-08 reproduction already verified the paper:

- Table 1 (MSR-VTT): B@1 86.69 / B@4 50.11 / M 32.47 / R 66.64 / **CIDEr 72.20**
- Tables 2/3/4: 21/22 rows reproduce the paper; per-row artifact paths and the verifier
  are in `evidence/historical_reuse/`.
- Text-only retrieval + re-ranking baseline artifact:
  **CIDEr 70.75** (`eval_evcap_top7_bs1_prompt.json`), and no-re-ranking retrieval
  **70.3**. These are reused, not recomputed.

## Method restoration and validation

- Original quality computation code was found under
  `EvcapProject/EVCapCode/ext_data/pre/phrase/` (noun-chunk extraction, phrase-level
  ROUGE-L, sentence-by-sentence averaging, quality-sorted selection).
- Reimplementation was checked against the frozen original quality asset: on test videos
  `video0/video7010/video7011` the selected captions and quality scores match **exactly**
  (`evidence/method_validation/`).
- Runnable text-only harness (no text Q-Former; re-ranked captions inserted into the
  original prompt) was validated by a full 2,990-video run:
  **CIDEr 70.79 vs historical 70.75** (differences are fp16/beam noise).
- External visual retrieval is disabled (empty clip ids / video_topn=0); only text
  captions vary.

## Results: MSR-VTT vs full VideoUFO (1,091,712)

Same checkpoint (`train_evcap_top7_bs1_prompt.pt`), prompt
(`prompt_evcap_msrvtt_detail_smallcap.txt`), decoding (bs=1, beam=5, 16 frames, seed 42),
and original phrase-level ROUGE re-ranking. `k` = retained captions at inference.

| k | MSR-VTT CIDEr | VideoUFO-full CIDEr | Δ |
|---|---:|---:|---:|
| 1 | 69.25 | 68.41 | −0.85 |
| 3 | 70.10 | 69.60 | −0.50 |
| 5 | 70.86 | 69.73 | −1.13 |
| 7 | 70.75 (historical) / 70.79 (harness) | 68.52 | −2.23 |

Full metrics are in `results/*/METRICS.json`; all generated captions are included.

**Interpretation:** in this strict configuration, replacing the MSR-VTT retrieval corpus
with the full VideoUFO corpus does **not** improve CIDEr at any tested k; the largest drop
is at k=7. This is an experimental result from this work, not a result reported in the
paper (the paper contains no VideoUFO experiment).

## Retrieval optimization and equivalence validation

The six VideoUFO manifests are strictly nested (verified subset chain). X-CLIP
query-candidate similarities are independent of corpus scale, so one candidate pass
maintains per-scale Top-20 without approximating or filtering a larger Top-20.

- Measured throughput: **~0.44–0.48 s/query** over 1,091,712 candidates with batched
  prompt-conditioned text scoring (old single-query implementation: ~20 s/query);
  2,690 queries ≈ 22–25 minutes instead of 13–15 hours.
- Equivalence vs the authoritative full retrieval asset (`external_test_top20.json`,
  the asset used in the formal experiments), 300 pilot queries:
  **Top-20 set equal 300/300**, Top-5 overlap 1500/1500, Top-20 overlap 6000/6000,
  Top-1 294/300 (the remaining six are fp16 near-ties with identical score sets).
- The older `retrieval/top20_*_exact_dedup.json` assets are a different diagnostic
  pipeline: even its own full-scale output agrees with the authoritative full asset on
  only 148/300 Top-1 and 0/300 sets. Therefore it is not used as the equivalence
  reference; evidence is in `evidence/retrieval_validation/`.

## Caveats

- `k` is varied by inference-time retention using the k=7 text-only checkpoint; k-specific
  text-only checkpoints exist only for k=5 and k=7, so a fixed-checkpoint design was used
  and k=7 is the paper-anchored point.
- CIDEr is not factual correctness. Results are scoped to this text-retrieval
  configuration; the paper's fusion models (Table 4) are a different configuration.
- No original author source, model weights, videos, or large corpora are redistributed
  here. Scripts in `scripts/` are this work's harness; original assets are referenced by
  server paths only.

## Contents

- `scripts/` — evaluation harness, phrase-quality reranker, batched nested retrieval,
  equivalence validators, benchmark, watchdog.
- `results/` — per-run metrics and full generated captions; full-tier rerank/sims assets.
- `evidence/` — historical table verification, method validation, benchmark and retrieval
  equivalence evidence.
- `MANIFEST.json`, `SHA256SUMS.txt` — file inventory and checksums.
