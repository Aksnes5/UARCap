# Rigorous Method Comparison: New Candidates vs. V4.2, Standard Utility Distillation & Strong Baselines

**Date**: 2026-12-18  
**Comparison Principle**: Fair, symmetric evaluation under **identical single-decode deployment budgets**, **strict source isolation**, **zero new human annotations**, and **single RTX A6000 (48 GiB)** constraints. We explicitly highlight where **V4.2-ECPL** retains unique theoretical strengths and where new candidates (`SC-VRSS`, `SC-VRSS + VV-ABG`, `VC-DPP`) outperform or carry distinct risks.

---

## 1. Comprehensive Structural & Algorithmic Matrix

| Dimension | `Orig-TopK` (P0) | `P6 Fusion` (Strong Baseline) | `Static-Hubness` (CompactDS/CSLS) | `REPLUG-NLL` (Pointwise LSR) | `V4.2-ECPL` (Frozen Mainline) | `SC-VRSS` (**Cand #1**) | `SC-VRSS + VV-ABG` (**Cand #2**) | `VC-DPP` (**Cand #3**) |
|---|---|---|---|---|---|---|---|---|
| **Core Mechanism** | Frozen X-CLIP top-$k$ | Frozen X-CLIP + external visual fusion | Precomputed static hubness debiasing | Item-independent uniform-NLL KL | Full-corpus PL REINFORCE + antithetic real enter/exit swap | Static hubness + $H$-head visual patch recall + concave submodular set selector | `SC-VRSS` + ~1.5M zero-init visual-verified causal attention bias in frozen Vicuna | `Stage-1` + differentiable visual-patch L-ensemble DPP via Set-DPO |
| **Supervision Signal** | None | None (pretrained) | None (query bank) | Uniform single-doc NLL | Discrete 5-beam CIDEr (`75.8%` plateau risk) | Smooth 20-ref IDF-weighted contrastive $U_{\text{IDF}}$ + risk-averse KL | $U_{\text{IDF}}$ + multi-scale counterfactual distractor exposure + KL-anchor | Smooth $U_{\text{IDF}}$ Set-DPO pairs (+ optional beam polish) |
| **Solves Hubness / Bad Distractors?** | No (`cross_db r=-0.153`) | Partial (visual fusion) | Yes (static only) | Weak (uniform NLL bias) | Indirectly (slow RL) | **Yes** (static $\bar{h}_N$ + hard-neg contrastive + downside penalty) | **Yes (dual-layer: retriever + token gate)** | Yes (static $\bar{h}_N$ + Set-DPO) |
| **Solves Near-Duplicate Crowding (`P8A`)?** | No (item-independent) | No (item-independent) | Partial | No (item-independent) | **No** (strictly item-independent $s_\theta$) | **Yes** (multi-aspect recall + concave patch coverage + pairwise repulsion) | **Yes** (same as `SC-VRSS`) | **Yes** (closed-form $\det(L_S)$ — *risk of over-diversification!*) |
| **Solves Frozen-Generator OOD Verbosity?** | No (`-1.2` to `-7.5`) | Partial (still `-1.6` FULL vs MSR) | No | No | **No** (generator 100% frozen) | No (generator 100% frozen) | **Yes** (smooth token-level visual masking inside frozen Vicuna) | No (generator 100% frozen) |
| **Zero-Shot Unseen Scale Transfer ($100\text{K}\to 1\text{M}$)?** | Yes (degrades) | Yes (lags MSR) | Yes | Yes | Yes (must rescan 1.09M X-CLIP) | **Yes** (precompute $\bar{h}_N, \bar{\rho}_N$ in 45s) | **Yes** (same + scale-adaptive token gate) | Yes |
| **Single-Decode Deployment?** | Yes (`1×`) | Yes (`1×`) | Yes (`1×`) | Yes (`1×`) | Yes (`1×`) | **Yes (`1×`)** | **Yes (`1×`)** | **Yes (`1×`)** |
| **Deploy Latency @ 1.09M (A6000 est.)** | `5.10 s` | `5.30 s` | `5.10 s` | `5.10 s` | `5.10 s` | **`1.16 s` (`4.4×` faster)** | **`1.16 s` (`4.4×` faster)** | **`1.16 s` (`4.4×` faster)** |
| **Train Cost (1K src × 2 vid × 3 ep est.)** | `0 h` | `0 h` | `0.01 h` | `0.59 h` | **`21.83 h`** | **`0.77 h` (`28.3×` faster)** | **`1.20 h` (`18.3×` faster)** | **`0.53 h` (`40.9×` faster)** |
| **Peak Train VRAM (A6000 48G est.)** | `16.0 GiB` | `17.5 GiB` | `16.0 GiB` | `20.5 GiB` | `27.5 GiB` | **`20.8 GiB`** | **`24.5 GiB`** | **`20.5 GiB`** |
| **Generator Collapse Risk (`v2_c1/n3`)** | None | None | None | None | None | None | **Low** (strict zero-init + KL-anchor, still requires Gate 3 proof!) | None |

---

## 2. Deep Head-to-Head: New Candidates vs. V4.2-ECPL (Honest Trade-Off Audit)

### 2.1 Where New Candidates Clearly Outperform V4.2-ECPL
1. **Set-Level Complementarity (Solving V4.2's Structural Blind Spot)**:
   - V4.2 adapts only X-CLIP's last-layer visual V-projection (`U V^T`, 8,192 params) to produce an **item-independent scalar score** $s_\theta(v, i)$. Even at global optimum, V4.2 mathematically cannot detect that slots 1–5 are five near-duplicate paraphrases of the same visual facet in a 1.09M corpus—despite `P8A` proving a `+1.20 / +1.53` low-vs-high redundancy gap unique to FULL!
   - `SC-VRSS` directly addresses this via Stage-1 multi-aspect visual patch querying + Stage-2 pairwise repulsion / concave patch coverage (cutting synthetic redundancy from `0.288 -> 0.184` and boosting visual aspect coverage `+56%` from `0.250 -> 0.390` vs V4.2's `0.250`).
2. **Order-of-Magnitude Training Efficiency & Gradient Signal-to-Noise Ratio**:
   - V4.2 pays **two severe training bottlenecks**: (i) $O(N \cdot 196)$ full-corpus X-CLIP cross-attention forward+backward scans (`~4.25 s/video/step` at 500K), and (ii) slow discrete 5-beam Vicuna rollouts (`~1.15 s` each) suffering `~75.8%` flat-zero beam invariance.
   - In our local Gradient SNR test (Exp 2), at `75.8%` zero-inflation, V4.2's antithetic PL estimator achieves `SNR = 0.0061` (only slightly above plain PL's `0.0059`, with `per-sample cosine = 0.0109`), whereas smooth $U_{\text{IDF}}$ listwise distillation achieves `SNR = 146.17` (**>23,900× higher SNR!**) at **`18–28×` lower estimated A6000 training hours** (`0.77–1.20 h` vs `21.83 h` for 1,000 sources × 3 epochs).
3. **4.4× Faster Million-Scale Deployment Latency**:
   - By decoupling Stage-1 multi-aspect search over static `E` (`~2.5 ms`) from Stage-2 X-CLIP cross-attention over top-$M=128$ (`~3.5 ms`), `SC-VRSS` drops total 1.09M per-video latency from `~5.10 s` (dominated by `3.95 s` brute-force X-CLIP scan) to `~1.16 s` (strictly dominated by EVCap's single decode!).
4. **Breaking the Frozen-Generator Domain/Verbosity Ceiling (`SC-VRSS + VV-ABG`)**:
   - Both V4.2 and retriever-only `SC-VRSS` face a hard ceiling when 1.09M VideoUFO captions carry cinematic OOD modifiers that frozen EVCap blindly copies (`equal_tokens_F - equal_tokens_M = -2.59` in `PAIRED_OPPORTUNITY.csv`; `-7.46` MSVD collapse). In Exp 1, even retriever-only `SC-VRSS` improved absolute score `+1.43..+1.86` yet retained a slight `-0.24` scaling drag as OOD verbosity rose from `8% -> 72%`, whereas **`SC-VRSS + VV-ABG` achieved strictly monotonic scaling (`68.85 -> 69.07 -> 69.18`, `d = +0.33`)**!

### 2.2 Where V4.2-ECPL Retains Genuine Strengths (Honest Counter-Arguments!)
We must NEVER sweep V4.2's real strengths under the rug:
1. **Zero Surrogate-to-Metric Bias**: V4.2 optimizes **true discrete 5-beam PTB CIDEr directly**. In Exp 2, averaging over 300+ samples, V4.2's antithetic estimator achieves `mean_cosine_to_true_grad = 0.601–0.959` (asymptotically **unbiased**!), whereas smooth $U_{\text{IDF}}$ has objective bias (`0.253`) and relies on the empirical hypothesis that teacher-forced IDF log-likelihood tracks 5-beam CIDEr! **If Gate 0 reveals severe NLL-vs-CIDEr decoupling on real EVCap, V4.2's direct beam-reward formulation regains a major advantage** (though hybrid `SC-VRSS + small-budget Beam Set-DPO` can also close this gap without full-corpus X-CLIP backprop!).
2. **Zero Stage-1 Recall Pruning**: V4.2 scores all 500K/1.09M items through X-CLIP's full 2-layer cross-attention. If real X-CLIP cross-attention rescues critical captions invisible to all $H=4$ static patch queries, `SC-VRSS` Stage 1 would need widened $M=512$ or exact X-CLIP Stage-1 fallback (tested upfront in **Gate 1**!).
3. **Strict Zero Generator Risk**: V4.2 and `SC-VRSS` never touch Vicuna's internal attention masks, whereas `VV-ABG` (Cand #2) modifies decoder causal attention logits onto retrieved tokens and MUST prove zero 10K MSR-VTT regression in **Gate 3**.

---

## 3. Comparison Among Our Own Top-3 New Candidates

| Comparison Axis | **Cand #1: `SC-VRSS`** | **Cand #2: `SC-VRSS + VV-ABG`** | **Cand #3: `VC-DPP`** |
|---|---|---|---|
| **Controlled Scaling Score (`1K / 5K / 20K`)** | `68.59 / 68.43 / 68.34` (`+1.43` vs Orig @ 20K) | **`68.85 / 69.07 / 69.18`** (`+2.26` vs Orig, **monotonic!**) | `66.85 / 66.90 / 66.63` (`-0.29` vs Orig — **underperformed!**) |
| **Visual Aspect Coverage (`20K`)** | **`0.390`** (`+56%` over Orig `0.250`) | `0.384` (preserves `98.4%` coverage) | `0.116` (collapsed due to DPP repulsion dominance!) |
| **Noise Load (`20K`)** | `0.453` (same as Orig `0.455`, mostly OOD modifiers) | **`0.142` (`-68.6%` noise reduction!)** | `0.374` |
| **Implementation Risk** | **Very Low** (plug-and-play retriever, frozen EVCap) | **Moderate** (4D attention mask hook in frozen Vicuna) | **High** (exponential quality-vs-det scale fragility!) |
| **Strategic Verdict** | **Best Pure-Retriever Foundation** | **Highest-Ceiling & Most Publishable Mainline (Pending Gate 3)** | **Demoted to Secondary Ablation / Baseline** |

### Why Local Prototyping Demoted `VC-DPP` (Cand #3) Below `SC-VRSS`
Running actual executable prototypes exposed a **real mathematical weakness** in `VC-DPP`: in an L-ensemble $L = \text{Diag}(e^{q/2}) K \text{Diag}(e^{q/2})$, training with preference contrasts against high-similarity hard negatives (`Orig-TopK`) pushes relevance weights down relative to $\log \det(K_S)$, causing greedy MAP-DPP to pick ultra-orthogonal (`redundancy = 0.00–0.04`) yet visually weak outliers (`aspect_coverage = 0.056–0.116`, trailing `SC-VRSS` by **`-1.72` CIDEr**!). Even after calibrating quality scale and dampening repulsion ($K_{\text{eff}} = 0.35 I + 0.65 K$), `VC-DPP` remained markedly inferior to additive sequential `SC-VRSS`. We honestly report this finding and **prioritize `SC-VRSS` + `VV-ABG` over `VC-DPP`**!

---

## 4. Compatibility with `P6` (External Visual+Text Fusion) & `P7` (MSVD Transfer)

- **Orthogonal & Additive to `P6` Fusion**: `P6` (`DecoupledFusionAdapter`) fuses external *visual* features of retrieved videos into EVCap's visual prefix, lifting BOTH libraries (`+0.6` to `+1.6`) while leaving the `-1.6` VideoUFO-vs-MSR-VTT gap intact. Both `SC-VRSS` (which delivers better retrieved videos AND captions) and `VV-ABG` (which masks unsupported retrieved text tokens without touching `fused_external` visual tokens!) compose seamlessly with `P6`!
- **Direct Remedy for `P7` MSVD Collapse (`-7.46` CIDEr)**: MSVD captions are very short (`~6–8` words), whereas VideoUFO captions are long and verbose (`~15–25` words). `SC-VRSS + VV-ABG` directly targets both halves of this mismatch—selecting concise, visually complementary non-hub captions while masking unsupported VideoUFO modifiers during decoding.
