# UARCap V3.0 — Frozen Scientific Research Protocol (`3.0.0-frozen-20261206`)

## 1. Core Research Questions (RQ1–RQ5)

1. **RQ1 (Strict Original Retrieval Scaling — P0 & P4-A/B)**: Holding the original paper's faithful Text-only EVCap generator (`train_evcap_top7_bs1_prompt.pt`, `config_id=textonly_orig_v2_faithful`, `CIDEr=70.792` vs paper `70.75`) and exact phrase-ROUGE (`beta=1.2`) re-ranking strictly constant, how does captioning performance scale across MSR-VTT in-domain and nested VideoUFO external scales (`10K, 50K, 100K, 250K, 500K, FULL`) at budgets `k ∈ {1, 3, 5, 7}`, and how stable is the curve across 4 additional independent nested chains (`Chain B, C, D, E`)?
2. **RQ2 (Three-Factor Mechanism Decomposition — P1, P10, P8-A/B)**: How do **Database Scale**, **Ranking Strategy** (`Original` phrase-ROUGE vs historical `D` sentence-ROUGE vs `CF` raw X-CLIP similarity), and **Evidence Budget** (`k ∈ {0, 1, 3, 5, 7}`) interact via direct paired difference-in-differences? And when X-CLIP similarity & token length are controlled (P8-A) or stratified against cross-caption consensus (P8-B), is degradation driven by redundancy, low relevance, or consensus conflict?
3. **RQ3 (Query-Guided Fine-Grained Evidence Selection — P2 & P3)**: Under strictly matched token budgets, does intra-caption **QFES (`F5`)** combining calibrated prompt-conditioned X-CLIP visual span relevance (Signal 1) and self-excluded, duplicate-downweighted cross-caption support (Signal 2) outperform Original whole captions, whole-caption budget reduction (`F1`), dual-seed matched-budget random span deletion (`F2-A`, `F2-B`), consensus-only (`F3`), and visual-only (`F4`) — both on `FULL` & `MSR-VTT` and across scales (`10K..500K`)?
4. **RQ4 (Adaptive Retrieval Evidence Budget — P5)**: Can query-adaptive selection (`A1` query-relevance with `k=0` abstain, `A2` marginal lexical gain, `A3` joint QFES budget) beat the fair same-model historical similarity-gap baseline (`hist_simgap_fair`), equal-token fixed control, and `dev300`-selected best fixed `k`, while benchmarking honestly against a strictly **non-deployable** offline Oracle upper bound?
5. **RQ5 (Cross-Model, Cross-Dataset & Ground-Truth Factuality Generalization — P6, P7, P9)**:
   - **P6**: Does QFES transfer from Text-only EVCap to the Full Visual+Text Fusion EVCap (`prompt5`) when external visual features are strictly decoupled via `DecoupledFusionAdapter` (`max_abs_diff == 0.0`)?
   - **P7**: Do scaling & zero-tuning QFES transfer to **MSVD** using the authentic MSVD `top3` checkpoint (strictly forbidding MSR-VTT checkpoint substitution)?
   - **P9**: On **VidHalluc ACH-MCQ (`shared600`)** with official ground-truth action-conflict labels (Mistral-24B & Qwen3.5-9B), do QFES/Adaptive evidence interventions alter conflict robustness as cross-task generalization?

## 2. Frozen Data Splits & Anti-Leakage Discipline

- `manifests/msrvtt_test2990.tsv` (`N = 2,990`): Full MSR-VTT test evaluation benchmark.
- `dev300_queries.txt` (`N = 300`, exact match to `pilot300_queries.txt`): **Exclusive split** for finite QFES hyperparameter grid (`3 × 3`), 4-tier gate evaluation, and P5 adaptive threshold calibration.
- `manifests/msrvtt_untouched2690.tsv` (`N = 2,690`): Disjoint complement (`dev300 ∩ test2690 = ∅`, `dev300 ∪ test2690 = test2990`).
- **Hard Rule**: `test2690` is NEVER accessed during hyperparameter search, method selection, threshold tuning, or gate decisions (enforced programmatically in `evaluate_qfes_four_tier_gates` and `calibrate_adaptive_policy_on_dev300`, which raise `RuntimeError` on any non-`dev300` query ID).
- **Honest Framing**: Because `test2690` belongs to the public MSR-VTT test set used historically in prior runs, it is strictly described as a **V3.0 tuning-free holdout split**, NEVER as an untouched/unseen external benchmark.

## 3. Critical Historical Engineering Bugs Audited & Fixed Before Launch

1. **Legacy `retrieve_nested.py` Out-of-Manifest `clip_id` Leakage (Confirmed Locally)**:
   - Auditing committed `external_test_10k_top20.json` against `manifests/clips_10k.tsv` revealed `2,107/6,000` entries (`35.12%`) and `68,983/75,515` `clip_ids` (`91.35%`) leaked from `FULL` into `10K`.
   - Fixed in `retrieval_nested_fixed.py::build_strict_scale_groups` + `audit_top20_strict_manifest_membership` (zero leakage permitted).
   - `classify_retrieval_repair_impact` separates metadata-only changes from actual Top-k text changes so historical Text-only predictions are only recomputed if actual caption text changed.
2. **Legacy `eval_textonly_original.py` Missing `model.eval()` & Silent `strict=False`**:
   - Confirmed via static audit: `eval_textonly_original.py` loads weights with `strict=False` without logging missing/unexpected keys and omits `model.eval()`.
   - Resolution: Formal Text-only runs preserve exact baseline parity (`config_id='textonly_orig_v2_faithful'`) while logging all load keys; an isolated 30-video `textonly_evalmode_audit` runs during Stage 1 Server Preflight to quantify any `eval()` vs `train()` difference without corrupting historical reuse parity.
3. **P6 Fusion Silent Zero-Visual Bug (`EVCap.fusion_train`)**:
   - In `evcap_external/models/evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5.py` (L339–383), `fusion_train()` resolves external visual features by checking `caption in self.sims_scores[image_id][0]`. Passing QFES-filtered captions in `ext_path` causes 100% lookup misses and silently collapses `fused_external` to `torch.zeros([32, 768])`.
   - Fixed without modifying original author source via `DecoupledFusionAdapter` (`fusion_and_cross_dataset.py`).

## 4. Statistical Protocol (`FROZEN_STATISTICAL_PROTOCOL.json`)

- **Primary Metric**: `CIDEr (x100)`.
- **Secondary Metrics**: `Bleu_1..4`, `METEOR`, `ROUGE_L`, `SPICE`.
- **Metric Aggregation Discipline**:
  - Per-sample metrics (`CIDEr` per-sample, `ROUGE_L`, `METEOR`): paired source-video clustered bootstrap (`n_boot = 10,000`).
  - Corpus-level metrics (`Bleu_1..4`, corpus-IDF `CIDEr`): **cluster-resampled corpus recomputation** (`corpus_bleu_cluster_bootstrap`) — NEVER averaged per sample!
- **Random Control Seed Pooling**: `F2-A` and `F2-B` are reported individually AND averaged per query BEFORE paired inference (`pool_random_seeds_per_query`) so sample size `N` is NEVER inflated to `2N`.
- **Direct Interaction Testing**: Every `Database × Budget` and `Ranking × Budget` interaction is tested via direct paired difference-in-differences `(A - B) - (C - D)`.
- **Multiple Testing**: Holm-Bonferroni strictly separated between **Confirmatory Family (`CONF_1..CONF_8`)** and **Exploratory Family (`EXP_A..EXP_K`)**.

## 5. Priority Scheduling, 9-State DAG & Non-Wasteful Stopping

- **9 Mandatory Task States**: `PENDING`, `READY`, `RUNNING`, `COMPLETE_VERIFIED`, `SKIPPED_VALIDATED`, `SCIENTIFIC_FAIL`, `FAILED`, `BLOCKED_BY_DEPENDENCY`, `BLOCKED_BY_ASSET`.
- **Strict Isolation**: Scientific gate failures (`SCIENTIFIC_FAIL`) and missing server assets (`BLOCKED_BY_ASSET`) are NEVER retried and ONLY block their downstream dependents (`BLOCKED_BY_DEPENDENCY`). All independent priority branches immediately backfill GPU execution.
- **Capacity Guarantee**: Total nominal theoretical capacity (~288.5h) and QFES-independent guaranteed capacity (~168+h) exceed 120h across all 5 single-factor stress tests (`S1..S5`), while strictly forbidding any artificial slowdown, duplicate computation (`IdenticalInputPredictionRegistry`), or padding.
