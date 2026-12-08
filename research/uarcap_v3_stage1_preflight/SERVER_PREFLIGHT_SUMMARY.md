# UARCap V3.0 — Stage 1 Server Preflight Summary

- Pinned commit: `29ec97deb49b3c355c80f11ad2577b68957b7358` (verified)
- Deploy: `/home/bn/UARCap_v3_repo` (sparse checkout; manifests + baseline linked to verified local assets)
- Runtime: `/home/bn/uarcap_v3_runtime`
- Status: CPU/asset gates PASS; core GPU gates (SP01/SP02/SP06) executed on the real
  A6000 on 2026-12-07 14:09–14:12 UTC after the legacy expansion queue released the GPU.
  Receipt `PREFLIGHT_RECEIPT.json` generated 2026-12-07T14:12:46Z reports
  **`core_launch_gate_pass=true`** with `reusable_baseline_count=0`.
- No gate was bypassed or fabricated. SP02 is BLOCKED at 27/30 (shard resume disabled);
  SP10 is BLOCKED (P9 isolated). SP07/SP08 remain deferred to DAG by the frozen design.

## Gate table

| Gate | Status | Evidence |
|---|---|---|
| SP00 Vicuna tokenizer | **PASS** | Real offline LlamaTokenizer; 22 → 31 tokens with 1 caption |
| SP01 text-only CKPT + eval parity | **PASS** | 30/30 captions; faithful vs `model.eval()` 25/30; same-ID historical 23/30 → reuse disabled |
| SP02 shard invariance | **BLOCKED** | 27/30 (TASK_LEVEL_ATOMIC_ONLY); shard resume disabled, core unaffected |
| SP03 duplicate embeddings + nesting | **PASS** | 5,000 groups, max_abs_diff = 0.0; strict six-level nesting |
| SP04 original phrase-ROUGE parity | **PASS** | Real spaCy en_core_web_lg + SimpleTokenizer, 50/50 exact Top-7 |
| SP05 MSR-VTT raw Top-20 | **PASS** | 2,990/2,990 queries with ≥20 candidates |
| SP06 k=0 AST + smoke | **PASS** | AST compatible AND 5/5 real CUDA smoke captions |
| SP07 dev300 X-CLIP/4-tier gates | **DEFERRED_TO_DAG** | Assets present; frozen design defers |
| SP08 P6 fusion invariance | **DEFERRED_TO_DAG** | Fusion assets present; DAG probe |
| SP09 MSVD authentic assets | **PASS (verified)** | See below |
| SP10 VidHalluc shared600 | **BLOCKED** | shared600 manifest/GT and VidHalluc X-CLIP query bank missing; P9 isolated |

Branch authorization: P6 and P7 true; P9 false; core false pending GPU gates.

## MSVD asset verification (SP09)

- Declared `..._no_duplicate_...` file does not exist; the historical MSVD scripts and the
  exact checkpoint training log use
  `msvd_rerank_sentence_by_sentence_as_inference_rouge_quality_with_video_ids.json`.
- Verified beyond filename: the training log for
  `train_evcap_top3_...prompt5_msvd.pt` records this exact `ext_path`; raw MSVD Top-20 and
  reranked keys overlap 1,870/1,870; recomputing the original phrase-level ROUGE quality
  (spaCy noun chunks + SimpleTokenizer + pycocoevalcap Rouge) reproduces the Top-7 order
  and every quality score exactly (10/10 sampled videos, max_abs_diff = 0.0).
- Evidence: `MSVD_ASSET_VERIFICATION.json`. P7 is authorized; no substitution was made.

## Autonomous takeover (executed 2026-12-07)

- 30-minute `uarcap-v3-stage1-gpu-preflight.timer` (active) runs `auto_takeover.sh`.
  It starts only when: legacy k=7 queue has `SCALES_K7_DONE`, no legacy eval process,
  and GPU memory ≤5 GB on two checks 30 s apart (never relying on `flock` alone).
- It then launches **one** DAG worker directly with `venv_preflight` (videollama2 CUDA +
  spaCy) and installs the 30-minute `uarcap-v3-watchdog.timer`. The startup launcher is
  intentionally not used: **DAG stage0 is the single GPU preflight** (no duplicate probes).
- Worker liveness is checked 60 s after launch; bounded retry (3 tries), then evidence is
  kept and the timer disables. After SP01, a post-stage0 audit compares the 30 probe
  captions against verified historical same-ID predictions and records exact-match rate;
  differences are flagged as not comparable.
- SP02 failure disables shard resume only; SP06 failure blocks only k=0 tasks; P7/P9
  branches are isolated by frozen branch authorization. Other independent tasks continue.
- 30-minute `uarcap-v3-stage-deliver.timer` (active) regenerates `MANIFEST.json` and
  `SHA256SUMS.txt` and pushes stage artifacts to the results branch.

## Real capacity (measured, not the development theoretical figure)

- Frozen theoretical: 289.84 GPU-hours — **not** measured capacity.
- Measured text-only throughput: 1.59 s/video (2,990 videos in 79 min).
- Strictly independent runnable: 181.0 GPU-hours / 129 new runs; QFES-conditional 43.09 h;
  base/ext conditional 100.14 h; P9 blocked 15.1 h (P7 now authorized after MSVD verification).
- V3 actual completed formal GPU hours: 21.894 h (fourteen runs, 2,990 videos each;
  msrvtt k7 1.314, videoufo_10k k7 1.758, 50k k7 1.779, 100k k7 1.797, 250k k7 1.825,
  500k k7 1.846, full k7 1.854, msrvtt k5 1.128, 10k k5 1.396, 50k k5 1.409,
  100k k5 1.427, 250k k5 1.444, 500k k5 1.455, full k5 1.464); prep retrieval adds
  0.285 h. The frozen
  reuse map now reports **0 eligible predictions** for this run; the eight P0 tasks are
  executed by the V3 worker itself. New five-scale k=7 predictions are audited but not
  auto-skipped without exact V3 chain_a asset-SHA equality (no frozen-source modification).
- Reuse-takeover verification: V3's fresh k=7 output is content-identical to the historical
  harness probe (2,990/2,990 caption lists; predictions identical after stripping the
  probe's trailing newline) but has a different file SHA, so it was not copied. test2990
  CIDEr reproduces at 70.792 both times (original eval-script baseline 70.75).
  Evidence: `V3_REUSE_TAKEOVER_VERIFICATION.json`.
- Fresh DAG state: `stage0__scientific_preflight` → `COMPLETE_VERIFIED` (14:12:46Z);
  `prep__retrieval_chain_a_6scales` → `COMPLETE_VERIFIED` (14:29:51Z, 6 scales × 2,990
  queries × Top-20, embedding equivalence `max_abs_diff=0.0`);
  `prep__rerank_chain_a_6scales` → `COMPLETE_VERIFIED` (14:49:37Z).
  `p0__msrvtt_orig__original__k7` → `COMPLETE_VERIFIED` (16:08:51Z, 1.314 GPU-h, 2,990
  valid rows) — one of the eight historical reuse candidates, re-run by V3 itself.
  `p0__videoufo_10k__original__k7` → `COMPLETE_VERIFIED` (17:54:45Z, 1.758 GPU-h,
  CIDEr 67.374, identical to the legacy 10k output).
  `p0__videoufo_50k__original__k7` → `COMPLETE_VERIFIED` (19:41:54Z, 1.779 GPU-h,
  CIDEr 68.862, identical to the legacy 50k output).
  `p0__videoufo_100k__original__k7` → `COMPLETE_VERIFIED` (21:30:10Z, 1.797 GPU-h,
  CIDEr 68.392, identical to the legacy 100k output).
  `p0__videoufo_250k__original__k7` → `COMPLETE_VERIFIED` (23:20:05Z, 1.825 GPU-h,
  CIDEr 68.529, identical to the legacy 250k output).
  `p0__videoufo_500k__original__k7` → `COMPLETE_VERIFIED` (2026-12-08T01:11:14Z, 1.846
  GPU-h, CIDEr 68.026, identical to the legacy 500k output).
  `p0__videoufo_full__original__k7` → `COMPLETE_VERIFIED` (03:02:54Z, 1.854 GPU-h,
  CIDEr 68.5313 vs legacy 68.5174; 2,989/2,990 predictions identical, one sample with an
  identical candidate list selected a different caption). This completes the k=7 tier of
  the eight historical reuse candidates; the other six are re-run in the k=5/3/1 tiers.
  `p0__msrvtt_orig__original__k5` → `COMPLETE_VERIFIED` (04:10:59Z, 1.128 GPU-h,
  CIDEr 70.863, identical to the legacy k5 output).
  `p0__videoufo_10k__original__k5` → `COMPLETE_VERIFIED` (05:35:11Z, 1.396 GPU-h,
  CIDEr 67.876; no legacy comparator exists for the small-scale k5 run).
  `p0__videoufo_50k__original__k5` → `COMPLETE_VERIFIED` (07:00:06Z, 1.409 GPU-h,
  CIDEr 69.397; new run, no legacy comparator).
  `p0__videoufo_100k__original__k5` → `COMPLETE_VERIFIED` (08:26:07Z, 1.427 GPU-h,
  CIDEr 69.253; new run, no legacy comparator).
  `p0__videoufo_250k__original__k5` → `COMPLETE_VERIFIED` (09:53:10Z, 1.444 GPU-h,
  CIDEr 69.343; new run, no legacy comparator).
  `p0__videoufo_500k__original__k5` → `COMPLETE_VERIFIED` (11:20:51Z, 1.455 GPU-h,
  CIDEr 69.541; new run, no legacy comparator).
  `p0__videoufo_full__original__k5` → `COMPLETE_VERIFIED` (12:49:04Z, 1.464 GPU-h,
  CIDEr 69.7137 vs legacy 69.7287; 2,988/2,990 predictions identical, two samples with
  identical candidate lists selected different captions).
  `p0__msrvtt_orig__original__k3` started at 12:49:04Z (historical reuse candidate).
  No `SKIPPED_VALIDATED` event exists for any P0 task.

## Statistical risk register

`STATISTICAL_ANALYSIS_PENDING_CORRECTION`: test2990 default and CONF_8 evaluation-set
best-k selection remain registered. No statistical source was modified; per-sample
test2990/dev300/test2690 outputs are preserved for later CPU-only repair.

## Authorized engineering adaptations

Path-only changes are recorded in `server_paths.path_adaptation.diff` (modern-vLLM
interpreter, model directories, MSVD GT, verified MSVD rerank asset, v3_clean scripts).
No QFES formula, adaptive policy, model inference logic, or scientific gate was changed.

## Historical comparability and reuse policy (updated 2026-12-07)

The fresh stage0 receipt (2026-12-07T14:12:46Z) records `reusable_baseline_count=0` and
no P0 reuse. SP01 generated 30/30 captions, but faithful vs `model.eval()` matched only 25/30 and the
same-ID comparison with the earlier reproduction predictions matched 23/30. The original
loop omits `model.eval()`, so exact string replay across different processes is not
provable. Per the server rule, historical predictions are **not mixed** into this run:
the repo-root reuse source retains scripts/MANIFEST but not predictions, so the frozen
reuse manifest reports zero eligible entries and the eight P0 tasks are re-executed by
the V3 worker. Evidence: `REUSE_POLICY_DECISION.json`, `BASELINE_REPLAY_AUDIT.json`.

