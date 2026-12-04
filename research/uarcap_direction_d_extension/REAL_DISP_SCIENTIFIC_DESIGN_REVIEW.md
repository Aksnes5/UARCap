# REAL-DISP Independent Scientific Design Review

**Decision Timestamp (UTC):** `2026-12-04T13:46:22+00:00` (`2026-12-04T21:46:22+08:00`)  
**Independence Guarantee:** Zero exposure to any newly computed Direction D formal performance or statistical outcomes. Only the frozen Direction D scientific protocol (`42e2b63103fc62fc94ae2effe2f5556eb184768e`), interim execution-only receipt (`42aff46da3b11fe5cfa55d807cb10907a3594906`), Package 2 historical baselines (`4037461fcad554574f040461f40577ec9a5b38b3`), and frozen retrieval input pools were inspected prior to freezing.  
**Independent Verdict for Task E2 (`REAL-DISP`):** **`B`** *(High-value complementary diversity-retrieval verification study on both Track A and Track B + exploratory 4-condition behavioral interaction contrast; explicitly NOT overclaimed as a strict marginal-preserving orthogonal 2x2 factorial design.)*

---

## 1. Core Scientific Question & Incremental Value Over the 3-Regime Core

The frozen Direction D 3-regime design (`REAL`, `SWAP-COH`, `SWAP-DISP`) cleanly separates:
1. **Query relevance under matched whole-packet coherence:** `REAL` vs. `SWAP-COH` (exact 2-cycle involution preserving marginal captions and packet coherence).
2. **Packet dispersion under cross-query irrelevance:** `SWAP-COH` vs. `SWAP-DISP` (exact per-slot involutions preserving marginal captions while collapsing within-packet coherence).

What the 3-regime core **cannot** directly answer is the practically and scientifically decisive question for real video-RAG systems:

> **Even when all retrieved captions remain highly relevant to the query video, does eliminating within-packet redundancy (moving from redundant `REAL` to diverse `REAL-DISP`) help, hurt, or leave unchanged (a) caption generation quality (`CIDEr` in Track A) and (b) conflict-buffering robustness (`H2` in Track B)?**

### Why This Has Substantial Incremental Research Value
- **Bridges mechanism to system design:** In Track A (`T1V1 -> T7V1` dropped `-2.94` CIDEr), `REAL` uses consensus-reranked Top-7 captions with extreme lexical repetition (`pairwise Jaccard = 0.3158`, `repeat rate = 50.14%`, `slot-1 overlap = 0.3926`). Testing `REAL-DISP` directly asks whether the `-2.94` CIDEr text-expansion penalty is driven by *adding redundant paraphrases* rather than *adding high-relevance text per se* — an actionable retrieval-design insight directly answering the paper's unifying question (*"when retrieved text helps, hurts, or buffers conflict"*).
- **Tests relevance-conditioned dispersion in Track B:** Under cross-query swaps (`SWAP-COH` vs. `SWAP-DISP`), dispersion breaks a coherent *wrong-topic* narrative. Under high query relevance (`REAL` vs. `REAL-DISP`), dispersion breaks a coherent *on-topic* consensus. Whether dispersion helps in both regimes or flips sign under high relevance is not answered by the 3-regime core.
- **Relationship to prior literature:** Classic diversity-aware retrieval methods (e.g., Maximal Marginal Relevance, Carbonell & Goldstein 1998; submodular / DPP / diverse-RAG reranking) are well established in text IR and open-domain QA. **We do NOT claim algorithmic novelty for diverse selection.** The scientific contribution here is *empirical and controlled*: testing length-matched, similarity-matched high-relevance diversification across both generative video captioning (`EVCap`) and adversarial video action conflict MCQ (`5 VLMs`), directly paired against exact-permutation cross-query controls (`SWAP-COH`, `SWAP-DISP`).

---

## 2. Empirical Audit of Frozen Candidate Assets & 4-Algorithm Comparison

### 2.1 Candidate Asset Audit (`REAL_DISP_CANDIDATE_ASSET_AUDIT.json`)
- **Track A (`external/external_test_top20.json` + `external_test_d7_cap/sims` + `youtube_source_map_2990.json`):**
  - `2,990 / 2,990` videos (`2,690` held-out `test2690`, `300` `dev300`), `20` unique captions/video, `0` score mismatches with `d7_sims`, `2,990 / 2,990` have `slot-1` in Top-20, `0` self-YouTube-source entries across all `59,800` candidate slots (`min_clean_tail_cands = 19`, combinatorial space $\binom{19}{6} = 27,132$).
- **Track B (`E1_RETRIEVAL_TOP20.json` + `EREAL_DIRECTION_D_600_MANIFEST.jsonl`):**
  - `600 / 600` items, `20` unique captions/item, `600 / 600` exact `r6` and `retrieval_top20_audit` SHA-256 + float score matches, `0` query-source or negative-source collisions across all `12,000` slots (`min_clean_cands = 20`, combinatorial space $\binom{20}{6} = 38,760$).
- **Top-50 / Top-100 Pool Evaluation:** No Top-50/100 JSON exists locally. Empirical pool-size sensitivity (`Top-10 -> Top-15 -> Top-20`) shows strong diminishing returns: Track A Jaccard drops `0.3158 -> 0.1337 -> 0.0913 -> 0.0739`; Track B drops `0.2022 -> 0.1266 -> 0.0904 -> 0.0720`. Pulling ranks `21–100` would degrade query relevance and introduce greater similarity confounding for minimal additional dispersion. Frozen Top-20 is both sufficient and cleaner.

### 2.2 Algorithm Comparison (Zero-Leakage Input-Only Audit)

| Track & Method | Mean X-CLIP Sim ($\Delta$ vs REAL) | Pairwise Jaccard | Pairwise TF-IDF Cos | Real Tokenizer `<=5 tok` (%) | `p95 |Δ tok|` | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **Track A (`test2690`)** `REAL` | `0.26340` (`0.00000`) | `0.31584` | `0.29410` | `100.0%` | `0` | Baseline |
| Track A `MMR (λ=0.3)` | `0.26747` (`+0.00407`) | `0.09207` | `0.07943` | `22.16%` | `40` | **FAIL** (length + sim shift) |
| Track A `MMR (λ=0.5)` | `0.26846` (`+0.00506`) | `0.12040` | `0.10446` | `23.68%` | `39` | **FAIL** (length + sim shift) |
| Track A `MMR (λ=0.7)` | `0.26892` (`+0.00552`) | `0.14828` | `0.12934` | `26.69%` | `37` | **FAIL** (length + sim shift) |
| Track A `Exact Jaccard Constrained` | `0.26291` (`-0.00049`) | `0.07437` | `0.06624` | `100.0%` | `5` | PASS (higher slot-1 overlap `0.177`) |
| **Track A `Exact Joint Constrained`** | **`0.26290` (`-0.00050`)** | **`0.07639`** | **`0.06345`** | **`100.0%`** | **`5`** | **SELECTED** (slot-1 overlap `0.156`) |
| **Track B (`shared600`)** `REAL` | `0.29065` (`0.00000`) | `0.20222` | `0.18334` | `100.0%` | `0` | Baseline |
| Track B `MMR (λ=0.3)` | `0.28874` (`-0.00191`) | `0.10017` | `0.09207` | `40.00%` | `26` | **FAIL** (3D length) |
| Track B `MMR (λ=0.5)` | `0.28998` (`-0.00066`) | `0.13645` | `0.12361` | `56.83%` | `18` | **FAIL** (3D length + weak dispersion) |
| Track B `MMR (λ=0.7)` | `0.29048` (`-0.00017`) | `0.16847` | `0.15187` | `75.33%` | `12` | **FAIL** (overlap `5.41/6` w/ REAL) |
| Track B `Exact Jaccard Constrained` | `0.28496` (`-0.00569`) | `0.07122` | `0.06760` | `99.83%` | `5` | PASS |
| **Track B `Exact Joint Constrained`** | **`0.28485` (`-0.00579`)** | **`0.07192`** | **`0.06255`** | **`99.83%`** (`100%<=6`) | **`5`** | **SELECTED** (lowest TF-IDF + Jaccard) |

*Note on dense embeddings:* Local Windows verification uses non-Jaccard word+bigram TF-IDF cosine (`-78.4%` Track A, `-65.9%` Track B) alongside content-word Jaccard (`-75.8%` Track A, `-64.4%` Track B) because PyTorch is not installed on the local Windows workstation; semantic paraphrase overlap beyond lexical/bigram similarity remains an acknowledged audit limitation.

---

## 3. Why Verdict `B` (and NOT Verdict `A`) Is Scientifically Mandatory

Although `Exact Joint Constrained` succeeds on **`2,690 / 2,690` (`100.0%`)** of Track A held-out videos (`<= 5` Vicuna tokens, `|Δ sim| <= 0.003`) and **`600 / 600` (`100.0% <= 6` tokens, `99.83% <= 5`)** of Track B items, **five structural confounders prevent honestly claiming Verdict `A` (a strict marginal-preserving orthogonal 2×2 factorial design)**:

1. **Marginal Caption Pool Shift (Selection vs. Permutation):** `REAL`, `SWAP-COH`, and `SWAP-DISP` are exact involutive permutations of the identical retrieved-caption multiset. `REAL-DISP` selects new captions from Top-20 ranks `7–20` (`overlap = 0.965/6` in Track A; `2.15/6` in Track B), changing the marginal caption distribution and expanding unique content words (`18.51 -> 31.70` Track A; `23.80 -> 31.77` Track B).
2. **Unequal Dispersion Step Across Relevance Levels:** Same-query relevant captions inherently share core scene/domain vocabulary. Thus `REAL-DISP` retains `~3×` higher within-packet overlap than `SWAP-DISP` (`0.0764` vs. `0.0260` in Track A; `0.0719` vs. `0.0228` in Track B). Consequently, the dispersion step `REAL -> REAL-DISP` (`-0.239` Track A / `-0.130` Track B) is smaller than `SWAP-COH -> SWAP-DISP` (`-0.290` / `-0.179`). Any 2×2 interaction contrast `I = (REAL_DISP - REAL) - (SWAP_DISP - SWAP_COH)` compares unequal dispersion steps and MUST be labeled an **exploratory behavioral interaction diagnostic**, not a strict orthogonal interaction.
3. **Track B X-CLIP Similarity Ceiling:** Because Track B `REAL` is raw Top-6, any diverse subset drawing from ranks `7–20` incurs a small unavoidable similarity drop (`-0.00579` mean, `-1.99%` relative, `p05 = -0.00783`). Track A avoids this almost completely (`-0.00050` mean) because Track A `REAL` was consensus-reranked.
4. **Track B Post-Hoc Lexical Mention Shift:** Strictly post-hoc auditing (zero label leakage into selection) reveals `correct_action` lexical hit rises slightly from `24.83% -> 26.50%` (`+1.67 pp`, `25` gained / `15` lost; `560/600` unchanged) and `negative_action` hit rises from `1.67% -> 2.83%` (`+1.17 pp`, `8` gained / `1` lost). Any Track B `REAL-DISP − REAL` behavioral effect must therefore be audited alongside the pre-specified unchanged-mention stratum (`0->0` & `1->1`, `n = 560`).
5. **Interaction Contrast Statistical Power & Observational Clustering:** While simple contrasts (`REAL_DISP − REAL`) retain full frozen-block power (`B = 128` Track A, `MDE80 ~ 2.17 CIDEr`; `B = 29` Track B, `MDE80 ~ 3.3–4.3 pp`), the 2×2 interaction contrast `I` inflates SE by up to `~sqrt(2)` (`MDE80 ~ 3.08 CIDEr` Track A; `~4.7–6.1 pp` Track B — powered for large qualitative reversals, not subtle `1–2 pp` effects). Furthermore, like `REAL` itself, `REAL-DISP` shares retrieved clips observationally across queries (`max_comp = 307` sources in Track B vs. `281` in `REAL`), which we guard with dual block + CGM auxiliary-clip clustering sensitivity.

---

## 4. Final Scientific Recommendation

Adopt **Verdict `B`** on **both Track A (`A7_REAL_DISP`, `2,990` rows) and Track B (`5 models × 2,400 = 12,000` rows)**:
- Keep the original Direction D 3-regime primary confirmatory families **100% untouched**.
- Evaluate `REAL-DISP` under **strictly isolated secondary pre-registered Holm families** (`E2_TA_REAL_DISP_HOLM2` for Track A; `orig3_extension_holm` + `all5_unified_sensitivity_holm` for Track B).
- Report `REAL-DISP − REAL` as a clean, length- and similarity-controlled **diversity-retrieval complementary study**, and report `I = (REAL_DISP − REAL) − (SWAP_DISP − SWAP_COH)` transparently as an **exploratory 4-condition behavioral interaction contrast** with all five confounders disclosed upfront.
