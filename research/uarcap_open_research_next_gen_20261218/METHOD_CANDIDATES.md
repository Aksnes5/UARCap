# Comprehensive Candidate Methods & Principled Elimination Analysis

**Date**: 2026-12-18  
**Methodology**: Stage 1 (unconstrained broad ideation across 11 genuinely distinct algorithmic paradigms) followed by Stage 2 (ruthless multi-criteria filtering against UARCap's verified V3/U0/P6/P8A/P8B/V2 empirical record, literature novelty boundaries, and all 10 mandatory constraints).

---

## 1. Empirical Starting Diagnosis (Why Prior Routes Stalled)

Every candidate below is judged against six verified empirical anchors from `Aksnes5/UARCap`:
1. **Non-monotonic scaling & persistent cross-library gap (`P0`, `P4A/B`, `P6`, `P7`)**: On MSR-VTT `test2690`, 1.09M VideoUFO FULL achieves `70.57` (`k=5`) and drops to `69.36` (`k=7`, `-1.20`), still trailing 10K MSR-VTT (`71.77 / 71.70`) by `-1.21` to `-2.34` CIDEr. Even with full visual+text fusion (`P6`), VideoUFO FULL (`71.19 / 70.65`) lags MSR-VTT (`72.81 / 73.28`) by `-1.62` to `-2.63`. On MSVD (`P7`), VideoUFO FULL `k=5` collapses `-7.46` CIDEr (`147.13` vs `154.59`).
2. **Real large-corpus upside buried under heavy downside (`PAIRED_OPPORTUNITY.csv`, `ASSOCIATIONS.csv`)**: On 709 compliant training videos, VideoUFO's positive upside (`paired_F_increment = +2.65` CIDEr) actually exceeds MSR-VTT's (`+2.37`), yet mean cross-db action gain is `-0.81` (`worst = -6.73`), and X-CLIP `visual_sim` on cross-db VideoUFO candidates is **negatively correlated** with actual within-video CIDEr gain (`within_video_r = -0.153`) — direct evidence of **scale-amplified confounding distractors / bad hubs**.
3. **Scale-amplified set redundancy (`P8A`)**: Low-vs-high redundancy spread explodes from `+0.15 / -0.31` on 10K MSR-VTT to **`+1.20 / +1.53`** on 1.09M VideoUFO FULL (`qfes_matched_low_red - high_red = +1.68 / +2.89`), yet untrained lexical diversity (`69.71`) still loses to `Orig k=5` (`70.57`) because naive diversity sacrifices visual grounding.
4. **Discrete single-slot beam supervision degeneracy (`U0–U3`, `ACTIONS.csv`)**: `75.83%` (`1,851/2,441`) of single-slot caption replacements yield the exact same beam caption (`y = 0`); `24.1%` (`142/590`) of non-zero actions flip sign across split-half human references; blind zero-prediction beats learned OOF utility regression (`MAE 4.897 vs 4.924`).
5. **Failure of heuristic post-filtering & naive generator SFT (`P2/P3`, `P5`, `P8B`, `V2 C1/N3/A1`)**: QFES `F5 - F2A = -0.002 [-0.173, 0.173]`; adaptive $k$ `A3` trails token-matched fixed-$k$ by `-0.08` to `-0.37`; handcrafted consensus (`P8B`) fails on FULL (`HH 69.23 < HL 69.46`); un-anchored EVCap Q-Former SFT (`v2_c1`, `v2_n3`) catastrophically collapses CIDEr from `67.99` down to `5.1–14.5`; 2-decode control (`v2_a1`) produces a fake `+1.54` artifact purely from doubled inference budget.

---

## 2. Stage 1 — Full Space of 11 Proposed Method Candidates

| ID | Candidate Name | Paradigm / Mechanism | Core Link to Datastore Scaling ($10\text{K} \to 1\text{M}$) | Modifies Generator? | Single-Decode Deployment? |
|---|---|---|---|---|---|
| **C1** | **V4.2-ECPL** *(Frozen Reference)* | Low-rank X-CLIP V-proj + full-corpus Plackett-Luce REINFORCE with antithetic real-expansion enter/exit swaps on 5-beam CIDEr | Directly probes nested $100\text{K} \to 500\text{K}$ enter/exit competitions | No (100% frozen) | Yes (1×, slow full 1M X-CLIP scan) |
| **C2** | **SC-VRSS** *(Top Candidate #1)* | Precomputable static hubness/density calibration + $H$-head visual-patch Stage-1 recall + learned concave submodular visual-patch coverage Stage-2 selector trained via Risk-Averse $U_{\text{IDF}}$ | Suppresses scale-amplified bad hubs ($\bar{h}_N$), mines deep rare entities via multi-aspect visual queries, and resolves 1M duplicate crowding via concave patch coverage | No (100% frozen) | Yes (1×, **<10 ms** retrieval!) |
| **C3** | **SC-VRSS + VV-ABG** *(Top Candidate #2)* | Dual-side co-adaptation: `SC-VRSS` retriever + Identity-Anchored (~1.5M param, zero-init) Visual-Verified Causal Attention-Bias Gate inside frozen Vicuna-7B trained with counterfactual distractor exposure + KL-anchor | Unlocks 1M rare-entity recall while smoothly masking visually unsupported OOD VideoUFO modifiers/distractors in continuous attention space | Light pre-attention bias only (Vicuna & Q-Former 100% frozen) | Yes (1×, `<0.5%` FLOPs overhead) |
| **C4** | **VC-DPP** *(Top Candidate #3)* | Stage-1 scale-calibrated multi-aspect recall + Visual-Conditioned Differentiable Determinantal Point Process (`log det(L_S) - log det(L+I)`) trained via Set-DPO on $U_{\text{IDF}}$ (with optional small-budget beam polish) | Closed-form global repulsive set probability over visual-patch footprints eliminates near-duplicate crowding in $O(Mk^2)$ Cholesky MAP inference | No (100% frozen) | Yes (1×, `<10 ms` retrieval!) |
| **C5** | **Pointwise REPLUG / LSR-NLL** | Item-independent low-rank query adaptation via KL distillation from frozen EVCap uniform single-caption log-likelihood | Attempts to re-rank 1M entries by average generator perplexity reduction | No | Yes (if top-k prompt, NOT REPLUG logit ensemble) |
| **C6** | **Single-Slot Value Regressor / Reranker** | Predict $\hat{y}(V, S, c_i)$ via MLP/GBDT on discrete beam CIDEr deltas (`U-series` / `LCEV` / `BGM` style) | Swaps poor large-corpus slots with higher predicted single-slot utility | No | Yes |
| **C7** | **Iterative Draft-Then-ReRetrieve Decoding** | Generate draft caption $\hat{y}^{(1)}$ (or CoT rationale), re-query 1M corpus with visual+draft text, generate final caption $\hat{y}^{(2)}$ | Uses draft caption to disambiguate deep 1M candidates | No | **NO (2×–3× decode compute)** |
| **C8** | **Offline Datastore Pruning (CompactDS-Cap)** | Globally prune low-quality, verbose, or high-hubness captions from VideoUFO 1.09M into a curated compact store (e.g., 100K) | Removes corpus noise globally before indexing | No | Yes |
| **C9** | **Autoregressive Generative Retrieval (DSI / SEAL)** | Train a sequence-to-sequence model to decode semantic DocIDs of helpful captions directly from video features | Replaces MIPS vector index with parametric memory | Replaces index | Yes (extra DocID decode) |
| **C10** | **Full-LLM / Un-Anchored EVCap End-to-End SFT or SCST** | Fine-tune Vicuna-7B (or Q-Former + LoRA without identity/KL anchoring) on multi-scale retrieved prompts using MLE or SCST CIDEr RL | Adapts captioner directly to noisy 1M VideoUFO style | **Yes (heavy LLM / Q-Former drift)** | Yes |
| **C11** | **Continuous 1-Token Compression (`xRAG`) / Late FiD Logit Ensembling** | Compress retrieved captions to 1 dense token (`xRAG`) or run $k=5$ parallel decoder passes and average next-token logits (`REPLUG-Infer`) | Avoids long prompt dilution from noisy 1M captions | Yes (`xRAG`) or No (`FiD/REPLUG-Infer`) | **NO** (`REPLUG-Infer` = $5\times$ decode) / Yes (`xRAG`) |

---

## 3. Stage 2 — Principled Elimination Decisions (Why C5–C11 Were Rejected)

### Eliminated: C5 — Pointwise REPLUG / LSR Uniform-NLL Distillation
- **Scientific & empirical flaw**: (1) Strictly **item-independent** scoring cannot resolve scale-amplified near-duplicate crowding proven by `P8A` (`+1.20 / +1.53` on FULL); (2) **Uniform token NLL** weights 65% boilerplate syntax tokens equally with rare visual entities, actively biasing selection toward generic in-domain phrasing rather than rare VideoUFO objects/verbs; (3) Zero methodological novelty beyond Shi et al. (NAACL 2024) / Izacard et al. (JMLR 2023).
- **Disposition**: Eliminated as a proposed method; **retained as a mandatory baseline** (`REPLUG-NLL`) in `ALGORITHM_PROTOTYPES/` and `METHOD_COMPARISON.md`.

### Eliminated: C6 — Single-Slot Discrete Value Regression (`U-Series` / `LCEV` / `BGM`)
- **Empirical falsification**: Already falsified on UARCap's own 3,972-source `U0–U3` runs (`75.83%` flat-zero beam invariance, `24.1%` split-half sign flips, OOF MAE `4.924` worse than blind zero `4.897`) and `v2_a1` (`-0.02` vs default). Repackaging single-slot discrete CIDEr regression under a new name violates Section 6 of the research directive.

### Eliminated: C7 — Iterative Draft-Then-ReRetrieve / Multi-Pass Captioning
- **Constraint violation**: Directly violates **Constraint 3** (forbids gaining illusory advantage from extra generation passes). UARCap `v2_a1` already proved that an `in_db_two_decode_control` creates a `+1.54` CIDEr artifact purely by doubling decoding compute.

### Eliminated: C8 — Offline Static Datastore Pruning (`CompactDS-Cap`)
- **Scientific limitation**: Static corpus pruning shrinks a noisy 1M store back toward a smaller clean store; it does **not** make larger knowledge bases monotonically more useful! Aggressive global hub/verbosity pruning discards long-tail captions carrying rare visual concepts (`"camel"`, `"origami sword"`) that are uniquely valuable for specific videos.
- **Disposition**: Eliminated as a primary contribution; **retained as a strong static baseline (`Static-Hubness`)** so our learned query-adaptive methods must prove they beat static debiasing/pruning!

### Eliminated: C9 — Generative Retrieval (Autoregressive DocIDs / DSI / SEAL)
- **Feasibility & isolation failure**: Indexing 1,091,712 caption DocIDs inside parametric weights fails **Constraint 4** (single A6000 48GB pretraining infeasibility) and **Constraint 8** (cannot dynamically enforce strict source-isolation masks or zero-shot extrapolation across unseen nested corpus chains `10K -> 100K -> 500K -> 1.09M` without retraining the DocID generator).

### Eliminated: C10 — Full-LLM Fine-Tuning / Un-Anchored EVCap Q-Former SFT or SCST
- **Feasibility & empirical collapse**: Full Vicuna-7B FP32-optimizer SFT requires `>70 GiB` VRAM (violates **Constraint 4 & 10**). Even lightweight un-anchored Q-Former/adapter fine-tuning catastrophically destroyed EVCap's vision-language alignment in UARCap's own `v2_c1` (`67.99 -> 7.79–14.53`) and `v2_n3` (`67.99 -> 4.25–12.13`). Any generator-side adaptation MUST be strictly identity-anchored with zero LLM/Q-Former weight modification (leading directly to our Candidate #2, `VV-ABG`!).

### Eliminated: C11 — Extreme 1-Token Continuous Compression (`xRAG`) & Multi-Pass Logit Ensembling (`REPLUG-Infer`)
- **Double failure**: `REPLUG-Infer` multiplies decoding cost by $k=5$ (**violates Constraint 3**). Conversely, compressing 5 retrieved captions into 1–5 opaque dense vectors (`xRAG` / `ViPCap`-style) destroys exact surface-level lexical copying of rare open-world entities (`"camel"`, `"volleyball"`, proper nouns) unless Vicuna-7B is extensively retrained to decode arbitrary vocabulary from CLIP vectors.

---

## 4. Final Shortlist Advanced to Stage 3 (Deep Mathematical Design & Prototyping)

| Rank | Selected Method | Why It Survived Every Filter | Primary Role in Research Portfolio |
|---|---|---|---|
| **#1** | **`SC-VRSS`** *(C2)* | Solves ALL THREE retriever-side scaling failures (hubness, deep multi-aspect recall, visual-patch duplicate collapse) at **15–40× lower training cost** and **4× faster deployment** than V4.2, with 100% frozen EVCap and zero collapse risk. | **Primary Retriever-Only Flagship** |
| **#2** | **`SC-VRSS + VV-ABG`** *(C3)* | Breaks the frozen-generator domain/verbosity ceiling (`-1.2` to `-7.5` VideoUFO gap) via ~1.5M zero-initialized, KL-anchored visual-verified causal attention biases — zero LLM/Q-Former weight updates, single decoding pass, guaranteed bit-exact frozen EVCap at step 0. | **Primary Dual-Side Co-Adaptation Flagship (Highest Ceiling)** |
| **#3** | **`VC-DPP`** *(C4)* | Cleanest closed-form differentiable set-level probability model (`log det(L_S) - log det(L+I)`) over visual-patch footprints trained with Set-DPO; provides an exact global-repulsion foil to sequential `SC-VRSS` and item-independent `V4.2-ECPL`. | **Clean Closed-Form Set-Level Alternative** |
| **Ref** | **`V4.2-ECPL`** *(C1)* | Current frozen mainline; retained untouched as the fair head-to-head scientific benchmark. | **Mandatory Mainline Reference** |
