# UARCap V3.0 — Stage 1 Server Preflight Summary

- Pinned commit: `29ec97deb49b3c355c80f11ad2577b68957b7358` (verified)
- Deploy: `/home/bn/UARCap_v3_repo` (sparse checkout; manifests + baseline linked to verified local assets)
- Runtime: `/home/bn/uarcap_v3_runtime`
- Status: CPU/asset gates PASS; GPU gates NOT_RUN because an authorized legacy expansion
  experiment currently occupies the A6000. No gate was bypassed or fabricated.
- `core_launch_gate_pass=false` only because SP01/SP02/SP06 have not executed yet.

## Gate table

| Gate | Status | Evidence |
|---|---|---|
| SP00 Vicuna tokenizer | **PASS** | Real offline LlamaTokenizer; 22 → 31 tokens with 1 caption |
| SP01 text-only CKPT + eval parity | **NOT_RUN** | GPU busy (legacy experiment, 18.3 GB); not forced |
| SP02 shard invariance | **NOT_RUN** | Depends on SP01 |
| SP03 duplicate embeddings + nesting | **PASS** | 5,000 groups, max_abs_diff = 0.0; strict six-level nesting |
| SP04 original phrase-ROUGE parity | **PASS** | Real spaCy en_core_web_lg + SimpleTokenizer, 50/50 exact Top-7 |
| SP05 MSR-VTT raw Top-20 | **PASS** | 2,990/2,990 queries with ≥20 candidates |
| SP06 k=0 AST + smoke | **NOT_RUN** (AST compatible) | GPU smoke deferred |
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

## Autonomous takeover (installed, waiting for GPU)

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
- V3 actual completed GPU hours: 0.0. Frozen reuse map contains 8 verified predictions;
  new five-scale k=7 predictions are audited but not auto-skipped without exact V3
  chain_a asset-SHA equality (no frozen-source modification).

## Statistical risk register

`STATISTICAL_ANALYSIS_PENDING_CORRECTION`: test2990 default and CONF_8 evaluation-set
best-k selection remain registered. No statistical source was modified; per-sample
test2990/dev300/test2690 outputs are preserved for later CPU-only repair.

## Authorized engineering adaptations

Path-only changes are recorded in `server_paths.path_adaptation.diff` (modern-vLLM
interpreter, model directories, MSVD GT, verified MSVD rerank asset, v3_clean scripts).
No QFES formula, adaptive policy, model inference logic, or scientific gate was changed.

## Historical comparability and reuse policy (updated 2026-12-07)

SP01 generated 30/30 captions, but faithful vs `model.eval()` matched only 25/30 and the
same-ID comparison with the earlier reproduction predictions matched 23/30. The original
loop omits `model.eval()`, so exact string replay across different processes is not
provable. Per the server rule, historical predictions are **not mixed** into this run:
the repo-root reuse source retains scripts/MANIFEST but not predictions, so the frozen
reuse manifest reports zero eligible entries and the eight P0 tasks are re-executed by
the V3 worker. Evidence: `REUSE_POLICY_DECISION.json`, `BASELINE_REPLAY_AUDIT.json`.

