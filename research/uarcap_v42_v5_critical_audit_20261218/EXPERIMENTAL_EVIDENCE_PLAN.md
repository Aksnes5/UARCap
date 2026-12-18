# Experimental Evidence Plan: Minimal, Maximally Convincing Paper Matrix

> **Design Objective (Section VIII)**: Replace bloated 249-task exploratory matrices with a **tight, reviewer-proof experimental design** that cleanly separates absolute performance, nested-corpus scaling gain, method scaling DiD, small-corpus protection, parameter/compute fairness, training stability, and out-of-domain generalization — all on a **single unified protocol** with zero test-set leakage.

---

## 1. Unified Experimental Protocol Lock (Zero Protocol Mixing!)

**Hard Rule**: V4.2, V5, `SC-VRR`, and ALL baselines MUST be compared on the **exact same locked contract** (never compare numbers from different source splits, unisolated vs. isolated datastores, or 3-beam vs. 5-beam decoders!):

| Protocol Dimension | Locked Standard | Enforcement & Anti-Leakage Guarantee |
|---|---|---|
| **Media-Isolated Nested Datastore Chain** | VideoUFO nested tiers $\mathcal{C}_{10\text{K}} \subset \mathcal{C}_{100\text{K}} \subset \mathcal{C}_{500\text{K}} \subset \mathcal{C}_{1.09\text{M}}$ (3 independent nested seeds/chains `A, B, C` for `10K/100K/500K` converging to isolated `1.09M`, plus in-domain `MSR-VTT orig 6.5K`) | Built STRICTLY from V4.2's completed `S3a` PDQ256 + SHA256 + YouTube-ID isolation receipt. **Zero exact or near-duplicate overlap** between any datastore clip and `dev300` or sealed `test2690`/`test2990`! |
| **Source-Clustered Splits** | `train_512` (709 videos, expandable to `train_2048` / 2,885 videos) · `dev_300` (408 videos, **all tuning & gate decisions**) · **Sealed `test2690`** (primary clean test) & **`test2990`** (standard full benchmark reporting) | Zero YouTube channel / video source overlap across splits; sealed test sets touched **ONCE** after all methods/hyperparameters are frozen! |
| **Frozen Generator & Decoder** | Production EVCap (`Vicuna-7B-v1.3` + frozen Q-Former) with exact production `evcap_external/search.py:beam_search` (`B=5`, `entry_length=30`, `end_sym="\n"`, single-string `p_after` tokenization — Defect `V5-S1` fixed!) | Verified bit-exact prompt ID parity with `EVCap.prompt_wrap` (`29ec97de`). Secondary plug-and-play backbone check on **P6 cross-fusion EVCap checkpoint** (zero retriever retraining!). |
| **Evaluation Metrics (Zero Human Annotation)** | **Primary**: Official `pycocoevalcap` PTB CIDEr (`×100`). **Secondary**: SPICE, METEOR, BLEU-4, **Reference-Supported Entity Precision / Unsupported Intrusion Rate** (automatic noun-phrase check against 20 official references!). | Eliminates single-metric CIDEr-style critique (`volleyball` case) without violating zero-human-annotation constraint. |
| **Statistical Inference** | **10,000-resample Source-Clustered Paired Bootstrap** (resampling at YouTube source-cluster level, NOT independent clips) reporting exact point estimate, 95% CI, and Holm-Bonferroni corrected paired $p$-values. | Eliminates inflated significance from multi-clip source correlation and single-seed luck. |
| **Reference Query Bank $Q_{\text{ref}}$** | Fixed `train_512` query embeddings ONLY for per-scale hubness $\mu_{\mathcal{C}}(i)$ computation. | **Zero test-set query access** at any stage of calibration! |

---

## 2. The Four-Pillar Scaling Evaluation Metrics (Mandatory for Every Table!)

For any method $M$ evaluated across nested media-isolated tiers $\mathcal{C}_{10\text{K}} \subset \mathcal{C}_{100\text{K}} \subset \mathcal{C}_{500\text{K}} \subset \mathcal{C}_{1.09\text{M}}$ (at both `k=5` primary and `k=7` stress-test):

1. **Absolute Large-Corpus Performance**:
   $$S_L(M) = \text{CIDEr}(M, \mathcal{C}_{1.09\text{M}}), \qquad \Delta_{\text{abs}}(M) = S_L(M) - S_L(\text{Orig}).$$
2. **Nested-Corpus Expansion Gain ($10\text{K} \to 1.09\text{M}$)** *(plus intermediate `100K → 1.09M` and `500K → 1.09M` slopes)*:
   $$\Delta_{\text{exp}}(M) = \text{CIDEr}(M, \mathcal{C}_{1.09\text{M}}) - \text{CIDEr}(M, \mathcal{C}_{10\text{K}}).$$
3. **Method Scaling Contribution (Difference-in-Differences, DiD)**:
   $$\Delta\Delta(M) = \Delta_{\text{exp}}(M) - \Delta_{\text{exp}}(\text{Orig}) = \Big[S_L(M) - S_S(M)\Big] - \Big[S_L(\text{Orig}) - S_S(\text{Orig})\Big],$$
   paired-bootstrapped by source cluster! **A positive, statistically significant $\Delta\Delta(M) > 0$ directly proves that method $M$ unlocks MORE marginal value from expanding the datastore than the original retriever!**
4. **Small-Corpus Retention Guard (Anti-Fake-DiD Constraint)**:
   $$S_S(M) \ge S_S(\text{Orig}) - 0.15 \quad\text{AND}\quad \text{CIDEr}(M, \text{MSR-VTT}_{6.5\text{K}}) \ge \text{CIDEr}(\text{Orig}, \text{MSR-VTT}_{6.5\text{K}}) - 0.15.$$
   *Prevents gaming DiD by intentionally degrading small-corpus performance!*

---

## 3. Minimal, High-Impact Paper Experiment Matrix (5 Tables — Zero Fluff!)

### Table 1: Main Nested-Corpus Scaling & DiD Comparison (MSR-VTT `test2690` / `test2990`, `k=5` & `k=7`)
*Goal: Prove absolute gain at `1.09M`, positive scaling slope, positive DiD $\Delta\Delta$, and small-corpus retention against ALL strong published baselines.*

| Method | Category | Trainable Params | Inference Overhead | `MSR 6.5K` (Guard) | `10K` (Mean 3 Chains) | `100K` | `500K` | **`1.09M` (Primary)** | **Expansion Gain ($1.09\text{M}-10\text{K}$)** | **Scaling DiD ($\Delta\Delta$, 95% CI)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. `EVCap-Orig` (Frozen X-CLIP) | Baseline | 0 | 0 ms | Ref | Ref | Ref | Ref | Ref | Ref | `0.00` |
| 2. `QFES-F5` / `F2A` (Best V3 Post-Hoc) | V3 Pruning Ref | 0 | ~2 ms | — | — | ✓ | ✓ | ✓ | — | — |
| 3. `QB-Norm` (Bogolin et al., CVPR 2022) | Hubness Baseline | 0 | <1 ms | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 4. `QB-Norm + Lexical MMR` | Heuristic Set Baseline | 0 | ~1 ms | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 5. `REPLUG / GainRAG-Style` (Single-Item `U-SMI` Adapter, `w_res=0`) | **Equal-Param Utility Baseline** | ~66K | <1 ms | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 6. `Text-Only SetR-Style` (`SC-VRR` w/ `w_res=0, λ_red>0`) | **No-Visual-Patch Set Baseline** | ~66K | ~2 ms | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 7. `V4.2-ECPL` or `V4.2-RLOO-Lite` *(unified split)* | Direct CIDEr RL Baseline | ~66K | <1 ms | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 8. `V5 SC-VRSS (Fixed S1/S3)` *(4-stripe comparison)* | Prior V5 Prototype | ~100K | ~3 ms | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| **9. `SC-VRR` (`UR-MaxSim` + `EC-MULD`) [Primary]** | **Proposed Retriever** | **~66K** | **`<5 ms`** | **✓** | **✓** | **✓** | **✓** | **✓** | **✓** | **✓** |
| *(10. `SC-VRR + IA-VBG`, 162 params — ONLY if Gate 3 passes!)* | *Optional Dual-Side* | *+162* | *+prefill* | *✓* | *✓* | *—* | *—* | *✓* | *✓* | *✓* |

> **Look how airtight Table 1 is**: Every single reviewer objection is pre-answered by an exact row!
> - Row 3 (`QB-Norm`) isolates static hubness normalization.
> - Row 4 (`MMR`) isolates untrained diversity.
> - Row 5 (`w_res=0` Equal-Param Adapter) isolates parameter count + utility distillation WITHOUT sequential set modeling or visual patches!
> - Row 6 (`Text-Only Set Selector`) isolates set-level de-redundancy WITHOUT visual-patch residual discovery (`UR-MaxSim`)!
> - Row 7 (`V4.2`) provides an apples-to-apples direct-CIDEr RL comparison on the **exact same** split, datastore, and 5-beam decoder!

---

### Table 2: Discriminating Component & Training-Signal Ablations (on `dev300` & `test2690` at `10K` + `1.09M`, `k=5`)
*Strictly targeted ablations — ZERO padding:*
1. **Training Utility Signal (`Gate 0` + Downstream `1.09M` CIDEr)**:
   - Unweighted Contrastive NLL vs. Raw V5 `U-IDF` (with subword bug) vs. Word-Chain-Rule `U-IDF+EOS` vs. **`U-SMI` (`+ H_risk`)** vs. Direct 2-Sample RLOO (`V4.2-RLOO-Lite`) vs. `EC-MULD + Light RLOO`.
2. **Candidate Training Pool Source (Isolating V4.2's Expansion-Competition Insight)**:
   - Random / Top-$M$ single-scale pool (`1.09M` only) vs. **Real Nested Expansion-Competition Pool** ($\text{Top-}M(\mathcal{C}_S) \cup (\text{Top-}M(\mathcal{C}_L)\setminus\text{Top-}M(\mathcal{C}_S)) \cup \text{Patch-Top}$).
3. **Visual Residual Formulation**:
   - 4-Horizontal-Stripe Static Heads (V5) vs. Single Pooled Residual Vector vs. **`UR-MaxSim` (Proposed)** *(+ optional 16-Frame Temporal Residual `[16, 512]` if needed)*.
4. **Equal-Compute Budget Curve**:
   - Plot `dev300` `1.09M` CIDEr vs. **cumulative A6000 GPU training hours** (`0.5h, 1h, 2h, 4h, 8h`) comparing `V4.2-ECPL/RLOO` vs. `SC-VRR (EC-MULD)` — directly answering Reviewer 5's compute-efficiency challenge!

---

### Table 3: Out-of-Domain Zero-Shot Transfer & Generator-Agnostic Plug-and-Play
*Proves the retriever learned generalizable visual-residual fact discovery, NOT MSR-VTT memorization!*
1. **Zero-Shot MSVD (`test670`, `k=5`)**:
   - Remember V3 P7 (`0b1cf7e5`): Frozen `EVCap` suffered a massive **`-7.46` CIDEr collapse** on MSVD when moving from `msvd_orig` (`154.59`) to `videoufo_full 1.09M` (`147.13`)!
   - Evaluate our **MSR-VTT-trained `SC-VRR`** zero-shot (ZERO MSVD retraining!) on `MSVD test670` across `10K → 1.09M` VideoUFO! Recovering even `+3` to `+5` points of that `-7.46` collapse zero-shot is **devastatingly convincing evidence** of generalization!
2. **Cross-Backbone Plug-and-Play (P6 Cross-Fusion EVCap Checkpoint)**:
   - Evaluate the **exact same trained `SC-VRR`** retriever (zero retraining!) plugged into the P6 cross-fusion EVCap checkpoint (`70.35 / 69.67` on `videoufo_full k=5/k=7`). Proves retriever gains transfer across generator architectures!
3. **Multi-Metric Factuality & Diversity Suite (`test2690`, `1.09M`, `k=5`)**:
   - Report CIDEr, SPICE, METEOR, BLEU-4, **Reference-Supported Entity Recall**, and **Unsupported Entity Intrusion Rate** (proving gains come from genuine rare-fact discovery + reduced hallucination, not n-gram gaming!).

---

### Table 4: Training Stability & Multi-Seed Reproducibility
- Run **3 independent random seeds** (`seed = 11, 22, 33`) on `SC-VRR` (and `V4.2-RLOO-Lite`) on `train_512` (plus scaling check at `train_2048` if `train_512` saturates):
  - Report `mean ± std` of `1.09M` CIDEr and Scaling DiD $\Delta\Delta$ across seeds, verifying **zero seed collapse** (directly contrasting V2's collapse history!).

---

### Table 5: Optional Generator-Side Verification Gate Audit *(Included ONLY if Gate 3 Passes!)*
*Strict anti-blanket-suppression proof required by Reviewer 3:*
- Compare on `SC-VRR` `1.09M` prompts:
  1. `SC-VRR` alone (0 generator params, 0 extra LLM latency).
  2. `SC-VRR + Uniform-Ret-Bias` (**1 param** blanket suppression control).
  3. `SC-VRR + Training-Free Vis-AdaCAD` (**0 params**, 2× decode latency).
  4. `SC-VRR + V5 VV-ABG` (fixed `S2`, **1.10M params**).
  5. `SC-VRR + IA-VBG` (**~162 params**, fixed `S2`).
  6. **Visual-Token Swap Stress Test** on `IA-VBG` / `VV-ABG` (shuffling visual features across videos — MUST degrade performance significantly to prove genuine visual grounding rather than lexical/blanket suppression!).

---

## 4. Total Estimated A6000 GPU Budget (Lean, Gated, Zero Waste!)

| Stage | Scope | Est. A6000 Hours | Hard Gate Before Proceeding |
|---|---|---:|---|
| **Stage 0 (Already Running)** | V4.2 `S3a` CPU Media Isolation (`1.09M` VideoUFO + `10K` MSR-VTT) | `0h GPU` (CPU only) | Must finish cleanly & emit verified media-isolated nested chain receipt. |
| **Stage 1 (Fast Discriminating Gates)** | (a) V4.2 128-source Pilot (variance test `G_T` vs `G_I` vs `G_R`, `~1.5–2.5h`); (b) Revised **Gate 0** (`U-SMI` vs `U-IDF` vs NLL on 64 `dev300` videos, `~0.35h`); (c) **Gate 1b** (frozen `I` patch recall probe, `~0.1h`). | **`~2.5–3.0h`** | Decides empirically: `EC-MULD` (`U-SMI`) vs. Direct RLOO (`V4.2-RLOO-Lite`), and Spatial `I` vs. Temporal `F_temp`! |
| **Stage 2 (Core Training + Dev Matrix)** | Train `SC-VRR` (3 seeds) + equal-param controls (`w_res=0`, `Text-SetR`, `V5 4-Stripe`, `V4.2-RLOO-Lite`) on `train_512`; evaluate all on `dev300` (`10K, 100K, 500K, 1.09M`). | **`~6.0–8.0h`** | Must beat `Orig`, `QB-Norm`, `MMR`, and `w_res=0` on `dev300` with positive DiD $\Delta\Delta$ and `10K` protection! |
| **Stage 3 (Optional Gate 3 Check)** | Test `IA-VBG` (162 params) vs `Uniform-Ret-Bias` (1 param) + `Vis-AdaCAD` + Visual-Swap on `dev300`. | **`~1.6h`** *(optional)* | Skip completely if pure retriever already solves scaling cleanly or if `IA-VBG` fails to beat `Uniform-Ret-Bias`! |
| **Stage 4 (One-Shot Sealed Test & Transfer)** | Final frozen evaluation on sealed `test2690`/`test2990` (all Table 1 & Table 2 rows), **MSVD `test670` zero-shot**, and **P6 cross-fusion plug-and-play**. | **`~8.0–10.0h`** | Executed **ONCE** after all methods/hyperparameters are locked. |
| **TOTAL FULL PAPER BUDGET** | Complete, publication-grade experimental matrix | **`~18–22h` A6000** | Less than **10%** of V3's 233h diagnostic spend! |
