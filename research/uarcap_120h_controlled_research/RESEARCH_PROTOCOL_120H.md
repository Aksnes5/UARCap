# UARCap 120–168 Hour Unattended Controlled Research Protocol (Frozen v1.0.0)

- **Protocol Version**: `1.0.0-frozen-20261206`
- **Development Branch**: `antigravity/uarcap-120h-controlled-research`
- **Base Reproduction Branch**: `baseline/original-paper-faithful-retrieval-20261205` (`b0957b75e965d849399635087d3bdf3a27a8cc37`)
- **Unmodified Diagnostic Paper Reference**: `codex/uarcap-v3.1.0-direction-d-integrated` (`baf29d851635081849dc249a8905bb103aca6674`)
- **Non-Interference Contract**: Does NOT overwrite the v3.1.0 diagnostic manuscript or any Direction D historical results. Does NOT upload model weights, video files, dense `.npy` embeddings, credentials, or unauthorized original author source code.

---

## 1. Unified Research Questions (Advisor-Aligned)

1. **RQ1 (Strict Scaling)**: When strictly restoring the original Displays paper's text-only retrieval + phrase-level ROUGE re-ranking pipeline (external visual retrieval disabled; query video visual input preserved), does scaling the external corpus from MSR-VTT to nested VideoUFO tiers (`10K → 50K → 100K → 250K → 500K → FULL [1,091,712]`) improve video captioning?
2. **RQ2 (Database × Ranking × Budget Interaction)**: How do corpus scale (7 databases), candidate ranking algorithm (`Original` phrase-ROUGE vs historical `D` sentence-ROUGE vs `CF` raw X-CLIP similarity), and input budget (`k ∈ {0, 1, 3, 5, 7}`) jointly shape caption generation?
3. **RQ3 (True Intra-Caption Fine-Grained Filtering)**: Beyond selecting whole captions, does query-conditioned and/or candidate-consensus-guided **sub-sentence span filtering** (preserving left-to-right order, core subject-verb-object structure, and negation polarity without generative rewriting) improve retrieval utilization relative to whole-caption budget matching (`F1`) and matched-budget random legal span deletion (`F2`)?
4. **Robustness (Independent Nested Chains)**: Do scale and ranking conclusions persist across independently sampled, strictly nested VideoUFO chains (`Chain B`, `Chain C`, plus Reserve `Chain D`, `Chain E`), inheriting the exact source-balanced per-topic round-robin allocation rule?

---

## 2. Frozen Model, Prompt, and Evaluation Splits

| Item | Frozen Specification |
|---|---|
| **Main Checkpoint** | `train_evcap_top7_bs1_prompt.pt` (Text-only, no text Q-Former, no external visual fusion) |
| **Main Prompt** | `prompt_evcap_msrvtt_detail_smallcap.txt` |
| **k=0 Control Prompt** | `configs/prompts/prompt_evcap_msrvtt_k0_notext.txt` (`<Video><VideoHere></Video> \nThis video shows`, query video preserved, external text removed) |
| **Decoding & Frames** | `bs=1`, `beam_width=5`, `max_num_frames=16`, `random_seed=42` |
| **Faithful Config ID** | `textonly_orig_v2_faithful` (matched to the 8 reused baseline runs; `70.792` same-harness baseline vs `70.75` paper historical reference; **strictly separated** from the `72.20` visual-fusion model) |
| **Eval-Mode Audit Config ID** | `textonly_evalmode_audit` (isolated 30-video server preflight probe explicitly calling `model.eval()` because legacy `eval_textonly_original.py` omits `model.eval()` and silent `load_state_dict(strict=False)` key logging) |
| **Split: `test2990`** | Full 2,990 MSR-VTT test set (`manifests/msrvtt_test2990.tsv`) — direct original-paper & historical parity |
| **Split: `dev300`** | Frozen 300-video development split (`dev300_queries.txt`, exact match to `pilot300_queries.txt`) — **sole split permitted for P2 finite parameter selection** |
| **Split: `test2690`** | Exact complement `test2990 \ dev300` (`manifests/msrvtt_untouched2690.tsv`, 0 overlap) — primary evaluation split for newly developed methods & statistical inference. Derived by exact ID slicing from 2,990 predictions with **zero duplicate GPU inference**. Never claimed to be an unseen benchmark from prior history; never used for tuning. |

---

## 3. Resolved Engineering Risks (Section 4)

1. **Out-of-Manifest `clip_id` Leakage in Legacy `retrieve_nested.py`**:
   - Local audit on the committed `external_test_10k_top20.json` confirmed `2,107/6,000` entries (`35.12%`) and `68,983/75,515` `clip_ids` (`91.35%`) leaked outside `manifests/clips_10k.tsv`.
   - Resolved in `src/uarcap_120h/retrieval_nested_fixed.py`: strictly restricts every output entry's `clip_ids` and `topics` to the current scale's manifest (`leaked_entries == 0`, `leaked_clips == 0`), verifies exact duplicate-caption text-embedding equivalence before sharing a representative embedding, and logs FP16 near-tie diagnostics (`compare_top20_set_vs_rank`).
2. **Silent `load_state_dict(strict=False)` and Omitted `model.eval()`**:
   - `eval_adapter.py` records exact `missing_keys` and `unexpected_keys` counts/samples and `actual_model_training_flag` in every `RUN_RECEIPT.json`. Formal runs preserve `textonly_orig_v2_faithful` for strict comparability with reused baseline runs; any `eval()` discrepancy is isolated under `textonly_evalmode_audit`.
3. **Deceptive `QUEUE_V2_DONE` in Legacy `queue_textonly_v2.sh`**:
   - Replaced by `DAGOrchestrator` enforcing 7 strict states (`PENDING`, `READY`, `RUNNING`, `COMPLETE_VERIFIED`, `SKIPPED_VALIDATED`, `FAILED`, `BLOCKED_BY_DEPENDENCY`) and honest terminal verdicts (`ALL_COMPLETE_VERIFIED`, `COMPLETE_WITH_DEPENDENCY_BLOCKS`, `PARTIAL_COMPLETE_WITH_FAILURES`).
4. **Sharded Checkpoint Invariance Gate**:
   - Mid-run JSONL sharding with RNG state persistence is enabled **only** if the server 30-video gate proves 30/30 exact caption parity (`SHARD_INVARIANCE_PASS`); otherwise the runner locks automatically to atomic task-level recovery. Partial shards are never promoted to completed outputs.

---

## 4. Experiment Matrix & Execution Priority

| Phase | Scope | Runs | Execution Priority |
|---|---|---:|---|
| **P0 (Strict Scaling)** | 7 DBs × `Original` × `k ∈ {1,3,5,7}` | 28 total (8 reused `SKIPPED_VALIDATED`, **20 new GPU**) | All remaining scales `k=7` FIRST (advisor curve) → `k=5` → `k=3` → `k=1` |
| **P1 (3-Factor Ranking + k=0)** | 7 DBs × (`D`, `CF`) × `k ∈ {1,3,5,7}` + `k=0` no-text | **57 new GPU** (56 + 1) | `k=0` → `FULL` (`D, CF`) → `MSR-VTT` (`D, CF`, gated on raw un-reranked Top-20) → 5 remaining external scales |
| **P2 (Fine-Grained Filtering)** | `dev300` finite grid freeze → 2 DBs (`MSR-VTT`, `FULL`) × `k ∈ {5,7}` × 5 methods (`F1..F5`) | **20 new GPU** (+ dev300 pilot) | Freeze `(r*, α*)` on `dev300` BEFORE touching `test2690`; verify zero leakage & input integrity |
| **P3 (Independent Nested Chains)** | `Chain B`, `Chain C` × (`10K, 100K, 500K`) × (`Original, D`) × (`k=3, 7`) | **24 new GPU** (`FULL` reused) | Strictly nested seeded chains (`sha256(f"{seed}:{id}")`) |
| **Main Pool Total** | | **121 new GPU runs** (+ 8 reused) | Est. ~166 GPU h (127–176 h sensitivity across 1.05–1.45 h/run) |
| **P4 Pre-Frozen Reserves** | Only activated if main pool verified GPU time < 120.0 h: **Reserve A** (`Chain D, E`, 24 runs) → **Reserve B** (`100K, 500K` P2 validation, 12 runs) → **Reserve C** (MSVD authentic Text-only gate; forbids MSR-VTT ckpt substitution) | Conditional (0–36+ runs) | Stop cleanly once all scientifically valid tasks complete; never pad compute |

---

## 5. P2 Fine-Grained Filtering Formal Specification (Section 8)

- **Decomposition**: spaCy `en_core_web_lg` + original phrase segmentation preserving exact left-to-right order; protects subject, root predicate, direct arguments, and all negation tokens; ZERO generative LLM rewriting.
- **Signal 1 (Candidate Consensus Support)**: `0.60 * phrase_ROUGE_L_mean + 0.40 * pool_IDF_coverage` over the *other* candidates in the query's retrieved Top-20 pool. *(Disclaimer: NOT factual truthfulness or model confidence.)*
- **Signal 2 (Query-Video Visual Alignment)**: `0.50 * z(sim_XCLIP(q, span)) + 0.50 * z(sim_XCLIP(q, cap) - sim_XCLIP(q, cap \ {span}))` using prompt-conditioned X-CLIP. *(Disclaimer: NOT factual correctness.)*
- **Five Controls**:
  - `F1 (f1_whole_budget)`: Whole-caption prefix from `Original` matching target token count (explicitly records effective caption count `m_eff <= k`).
  - `F2 (f2_random_span)`: Random legal span deletion under identical budget, grammar constraints, and deterministic seed (`2026120602`).
  - `F3 (f3_consensus_span)`: Lowest consensus spans deleted first.
  - `F4 (f4_visual_span)`: Lowest query-visual spans deleted first.
  - `F5 (f5_joint_span)`: Lowest `α * z(visual) + (1 - α) * z(consensus)` deleted first.
- **Finite `dev300` Grid**: `retention_ratio ∈ {0.65, 0.75}` × `alpha ∈ {0.40, 0.50, 0.60}` (fallback `0.75, 0.50`).

---

## 6. Statistical Protocol & Interpretation Discipline (Sections 11–12)

- **Primary Metric**: PTB CIDEr (`×100`), with BLEU-1, BLEU-4, METEOR, and ROUGE-L reported alongside.
- **Inference**: Source-clustered paired inference (YouTube URL source clusters from `test_videodatainfo.json`), 10,000 cluster bootstrap replicates (`seed=20261206`), CR1 cluster-robust t p-values, Holm-Bonferroni correction strictly separated between Confirmatory (`CONF_1..CONF_5`) and Exploratory (`A..G`) families.
- **Interaction Discipline**: Every interaction (Database × Budget, Ranking × Budget) is tested explicitly via paired difference-in-differences `(A - B) - (C - D)`. Never equate "one effect significant, another non-significant" with a significant difference between effects.
- **Non-Factuality Boundary**: CIDEr, BLEU, METEOR, ROUGE-L, and surface lexical adoption are strictly n-gram/lexical behavior metrics, **never** claims of factual correctness. Zero human annotation; zero LLM-judge factuality claims.
