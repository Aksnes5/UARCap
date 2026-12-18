# Recommended Unified Method Roadmap & Paper Narrative Architecture

> **Core Principle (Section V)**: Re-engineer the paper from the ground up as a **clean, cohesive, method-first paper** — NOT a 233-hour diagnostic report and NOT a patchwork of loosely glued modules. Merge ONLY what is mathematically coherent; keep optional or independent tracks strictly separated.

---

## 1. Answering All 8 Paper-Level Scientific Questions (Section V)

### Q1. What Unsolved Problem Are We Actually Solving?
We solve **Scale-Induced Retrieval Degradation in Retrieval-Augmented Video Captioning**: why expanding an external caption datastore from $10^4$ to $10^6$ clips fails to improve — and frequently degrades — a frozen multimodal captioner, and how to **turn million-scale datastore growth into monotonic, statistically significant captioning gains** without fine-tuning the 7B LLM or adding human annotations.

Specifically, our V3 evidence (`0b1cf7e5`, 233.09 GPU hours across 5 nested chains) reveals the exact mechanism behind scaling failure: **Symmetric Gain-Loss Cancellation** (e.g., `10K → 500K` at `k=5`: `+5.04` positive entity discovery gains almost cancelled by `-3.90` distractor/redundancy losses; `100K → 500K` at `k=7`: `+3.20` vs `-3.36`, net `-0.14` negative scaling across 4/5 chains). Single-query global cosine retrieval ($q_v^\top e_i$) suffers from two coupled failures at million scale:
1. **Expansion-Born Topic Hubs & False-Positive Distractors** (consistent with Cuconasu et al., SIGIR 2024): high-similarity topic-matched captions with wrong fine-grained entities (*"robotic arm in a laboratory"*) hijack Vicuna-7B far more severely than irrelevant text.
2. **Dominant-Aspect Over-Retrieval (IIA Bottleneck)**: independent Top-$K$ retrieves 5 near-duplicate paraphrases of the single most salient foreground object while starving visually evident secondary objects, actions, and scenes that a million-scale corpus uniquely covers.

### Q2. Why Is Scaling the Knowledge Base the Essence of the Problem (Not an Accidental Setting)?
- At 6.5K in-domain scale (`MSR-VTT orig`), the datastore already matches target style/vocabulary and contains relatively few competing high-similarity wrong-entity attractors (`k=5: 70.86`, `k=7: 70.79`).
- **Only when scaling $100\times$ into open-domain million-scale datastores (`10K → 100K → 500K → 1.09M` VideoUFO)** does the fundamental trade-off appear: the *supply* of rare visual facts (e.g., *camel* in `video7361`) grows dramatically, **simultaneously** with an even faster explosion of plausible high-similarity distractors and dominant-object paraphrases!
- Therefore, datastore scale $N \in \{10\text{K}, 100\text{K}, 500\text{K}, 1.09\text{M}\}$ is the **control variable** that defines the research problem: a successful method must not merely beat frozen X-CLIP at one fixed $N$, it must **bend the scaling curve upward** (positive Method Scaling Contribution DiD $\Delta\Delta > 0$)!

### Q3. Does the Proposed Method Still Have Independent Value on a Small Datastore?
- **YES — and we explicitly verify and protect small-corpus performance!**
- Even at `10K` VideoUFO or `6.5K` in-domain `MSR-VTT orig`, single-vector global Top-$K$ still suffers from dominant-object redundancy (all 5 captions describing the foreground person while omitting the secondary object/background) and similarity-vs-utility misalignment.
- `SC-VRR`'s unexplained-patch residual discovery (`UR-MaxSim`) + utility-aligned sequential policy operates natively at **every** scale $N$ (with corpus-calibrated hubness $\mu_{\mathcal{C}}$ computed per scale over frozen $Q_{\text{ref}}$), improving or at minimum strictly preserving small-corpus performance ($\ge \text{Orig}_{10\text{K}} - 0.15$) — ruling out any "fake scaling via small-corpus sabotage."

### Q4. How Do We Prove Both Absolute Caption Quality Gain AND True Scaling Marginal Gain?
Via a **4-metric evaluation contract** (detailed in `EXPERIMENTAL_EVIDENCE_PLAN.md`):
1. **Absolute Large-Corpus Quality (`1.09M`)**: CIDEr, SPICE, METEOR, BLEU-4, and Reference-Supported Entity Intrusion Rate on sealed `test2690` / `test2990` (and zero-shot MSVD `test670`!).
2. **Nested-Corpus Expansion Gain**: $\Delta_{\text{exp}}(M) = \text{Score}(M, \mathcal{C}_{1.09\text{M}}) - \text{Score}(M, \mathcal{C}_{10\text{K}})$ averaged across independent nested chains (`A–E`, strictly media-isolated via PDQ256+SHA256).
3. **Method Scaling Contribution (Difference-in-Differences)**:
   $$\Delta\Delta(M) = \Delta_{\text{exp}}(M) - \Delta_{\text{exp}}(\text{Orig})$$
   with 10,000-resample **source-clustered paired bootstrap 95% CIs**.
4. **Small-Corpus Non-Inferiority Protection**: $\text{Score}(M, \mathcal{C}_{10\text{K}}) \ge \text{Score}(\text{Orig}, \mathcal{C}_{10\text{K}}) - 0.15$ (plus in-domain `MSR-VTT orig` retention check).

### Q5. How Do We Rule Out Confounders (Parameter Count, Extra Compute, More Decodes, Simple De-Redundancy)?
Every single confounder is eliminated by one targeted, minimal control:
- **vs. Extra Trainable Parameters**: Compare `SC-VRR` (`~66K` params) against an **Equal-Parameter Global Utility Adapter (`w_res = 0`, `~66K` params)** trained with identical `EC-MULD` loss, identical data, and identical compute!
- **vs. Static Hubness Normalization**: Compare against standalone **QB-Norm (Bogolin et al., CVPR 2022)** (`0` learned params, same $Q_{\text{ref}}$!).
- **vs. Simple Lexical De-Redundancy**: Compare against **MMR over QB-Norm** and **Text-Only Set Selector (`w_res = 0, lambda_red > 0`, SetR-style)** over the exact same candidate pool!
- **vs. Inference Compute**: `SC-VRR` adds **`<5 ms` per video** over 1.09M (vs `~1,350 ms` EVCap 5-beam decode = **`<0.4%` latency overhead**), ZERO extra LLM forward passes!

### Q6. How Do We Compress 233 Hours of V3 Diagnostics into an Effective Motivation (Not a Diagnostic Paper)?
- **Hard Page Budget: ≤ 0.8–1.0 page in Section 2 ("Motivation: The Datastore Scaling Paradox")**:
  - **One crisp 2-panel Figure (Figure 1)**:
    - *Left*: 5-chain nested VideoUFO scaling curves (`10K → 100K → 500K → 1.09M`) at `k=5` and `k=7` vs. 6.5K in-domain MSR-VTT (`-1.15` at `k=5`, `-2.26` at `k=7`; negative scaling `100K → 500K` at `k=7`), plus MSVD `-7.46` collapse callout.
    - *Right*: Gain-Loss Decomposition bar (`+5.04` gains vs `-3.90` losses) + 1 compact row showing why heuristic post-hoc fixes (`QFES F5`, `P8A lexical low-red`) fail to beat random span pruning (`F2A`) or original retrieval (`Orig`).
  - **Zero pages spent** on historical D/CF tables, P8B failure trees, or 57 engineering issues! Immediately pivot in Section 3 to our **original method**.

### Q7 & Q8. Can V4.2 and V5 Form One Natural Theoretical Framework — Or Which Route Wins?
**Answer: YES — they unify naturally into ONE clean, Retriever-First framework ONLY when you strip away the fragile/overengineered pieces of BOTH and keep their complementary strengths!**

Look at the exact clean decomposition:

| What to **KEEP** | What to **DROP / DEMOTE** | Why the Synthesis Is Mathematically Natural |
|---|---|---|
| **From V4.2**: (1) Verified **PDQ256+SHA256 media-isolated nested chains** (`10K ⊂ 100K ⊂ 500K ⊂ 1.09M`); (2) **Real Expansion-Competition Pool** ($\text{Top-}M(\mathcal{C}_L) \setminus \text{Top-}M(\mathcal{C}_S)$ vs incumbents); (3) Optional Stage-B **2-Sample RLOO (`V4.2-RLOO-Lite`)** on exact CIDEr if Gate-0 reveals a proxy gap. | **Drop from V4.2**: (1) Single-item IIA scoring ceiling; (2) Fragile involution estimator $G_T$ (unless real GPU pilot unexpectedly proves $G_T$ wins); (3) Expensive 1.09M-row backward VJP during training. | V4.2's real breakthrough was *where the hardest scale-induced competitors live* ($\mathcal{C}_L \setminus \mathcal{C}_S$), NOT the high-variance $G_T$ estimator! |
| **From V5 (Fixed)**: (1) **Frozen-generator utility distillation** upgraded to fixed **`U-SMI`** (single-string `EVCapPromptBuilder`, Word-Level Chain-Rule + `end_sym="\n"` + zero-cost `H_risk`); (2) **Per-scale hubness statistics** (`QB-Norm` reference bank) as a *learned* feature (`lambda_hub >= 0`); (3) **Frozen X-CLIP spatial patches `I: [196, 512]`**. | **Drop from V5**: (1) 4-horizontal-stripe `reg_bias` heuristic; (2) Invalid path-dependent `-w_red * max_sim` and false "monotone submodular" claim; (3) Uncalibrated static `w_cov` (which collapsed to `0`); (4) **1.10M-param `VV-ABG`** (overparameterized, 2-hop leak, crowded literature!). | Replaces V5's 3-module patchwork (`U-IDF` + `SC-VRSS` + `VV-ABG`) with **ONE unified Visual-Residual Sequential Policy (`SC-VRR`)**! |
| **New Core Innovation (`SC-VRR`)**: **Unexplained-Patch Residual MaxSim (`UR-MaxSim`)** sequential policy $\pi_\theta(c_t \mid v, S_{<t}; \mathcal{C})$ trained via **Expansion-Competition Marginal-Utility Listwise Distillation (`EC-MULD`)**. | **Optional Secondary Track (Strictly Gated)**: **`IA-VBG` (~162 params)**, ONLY activated if pure-retriever `SC-VRR` leaves residual hallucinations AND `IA-VBG` beats 1-param `Uniform-Ret-Bias` + training-free `Vis-AdaCAD` + passes Visual-Swap! | **One cohesive retriever architecture (`~66K` params, `<5 ms` latency, zero LLM finetuning)** that directly connects *visual-patch residual discovery* to *million-scale datastore expansion*! |

---

## 2. Two Clean Fallback Decision Branches (Driven Strictly by Real A6000 Gate Evidence)

We NEVER assume in advance that any hypothesis passes on real GPU! Here is the exact, pre-committed decision tree once V4.2's running `S3a` finishes:

1. **Primary Unified Track (`SC-VRR` + `EC-MULD` [Fixed `U-SMI`]) — Highest Paper Potential**:
   - **Condition**: Revised `Gate 0` confirms fixed `U-SMI` correlates strongly with real 5-beam CIDEr ($\rho \ge 0.35$, beating unweighted NLL & raw `U-IDF`), AND `Gate 1b` confirms frozen X-CLIP patches `I: [196, 512]` improve secondary-fact discovery over `q_v`.
   - **Optional Polish**: If `U-SMI` has moderate correlation ($0.25 \le \rho < 0.45$), add **Stage-B `V4.2-RLOO-Lite`** (1–2 epochs of 2-sample RLOO on exact CIDEr directly updating the same `SC-VRR` policy $\pi_\theta$!).
   - **Optional Generator Check**: ONLY after `SC-VRR` achieves strong `dev300` scaling DiD, test lean **`IA-VBG` (~162 params)** vs `Uniform-Ret-Bias` (1 param). If `IA-VBG` fails to beat `Uniform-Ret-Bias` by $\ge +0.3$ CIDEr, **cleanly omit generator gating** and publish an even crisper, faster, pure-retriever paper!

2. **Contingency Track A (If Frozen Spatial Patches `I: [196, 512]` Show Weak Signal on Real GPU)**:
   - Remember `I: [196, 512]` averages across 16 frames (blurring motion/actions). Before abandoning visual residuals, test **16-Frame Temporal Residual Features `F_temp: [16, 512]`** (only 16 vectors/video — fast temporal-action discovery across video timeline!) with the **exact same `SC-VRR` (`UR-MaxSim`) equations** (`P = 16` frames instead of `P = 196` spatial patches, or hybrid `[16 + 196, 512]`).

3. **Contingency Track B (If `Gate 0` Kills ALL Likelihood Proxies, i.e. $\rho < 0.20$)**:
   - Pivot cleanly to **Direct Discrete-Metric Sequential Policy Optimization**: keep the **exact same `SC-VRR` sequential policy $\pi_\theta(c_1,\dots,c_K \mid v)$**, skip `U-SMI` distillation, and train directly with **2-Sample RLOO (`V4.2-RLOO-Lite`)** on real 5-beam CIDEr over expansion-competition Top-512 pools (33% fewer decodes than V4.2 $G_T$, zero off-policy baseline shift $\Delta_b$, full set complementarity!).
   - Note: Even if V4.2's already-scheduled 128-source pilot unexpectedly shows $G_T$ decisively beating both $G_I$ and $G_R$, that result can be reported cleanly alongside (or integrated into) Track B!

---

## 3. Cohesive Paper Blueprint (8-Page Conference / SCI Journal Format)

1. **Introduction (1.0 page)**: The million-scale retrieval paradox in open-world video captioning + crisp 3-bullet contribution summary (1: Unified `SC-VRR` Visual-Residual Sequential Retriever; 2: Expansion-Competition Marginal-Utility Learning `EC-MULD` with intrusion-aware `U-SMI`; 3: Strict media-isolated nested-corpus DiD benchmark across `10K → 1.09M` + zero-shot MSVD & cross-backbone transfer).
2. **Motivation: Why Scaling Video Datastores Degrades Frozen Captioners (0.8 page)**: Compressed V3 5-chain scaling curve (`10K → 1.09M`), Symmetric Gain-Loss Cancellation (`+5.04` vs `-3.90`), and failure of static post-hoc pruning/reranking (`QFES`, `P8A`).
3. **Method: Scale-Calibrated Visual-Residual Sequential Retrieval (`SC-VRR`) (2.5 pages)**:
   - §3.1 Problem Formulation: Nested Datastore Scaling & Set-Level Sequential Policy $\pi_\theta(c_1,\dots,c_K \mid v; \mathcal{C})$.
   - §3.2 Unexplained-Patch Visual Residual State & `UR-MaxSim` Discovery (with exact zero-init identity & `<5 ms` million-scale streaming complexity).
   - §3.3 Expansion-Competition Marginal-Utility Distillation (`EC-MULD`) with Intrusion-Aware `U-SMI` (+ optional Stage-B 2-sample RLOO calibration).
   - *(§3.4 Optional, ONLY if Gate 3 passes)*: Lean 162-param `IA-VBG` visual verification gate.
4. **Experiments (3.0 pages)**: Strictly executing `EXPERIMENTAL_EVIDENCE_PLAN.md` (Main Nested Scaling + DiD Table, Equal-Param/Compute Ablations, Zero-Shot MSVD `test670` & P6 Backbone Plug-and-Play Transfer, Latency & Stability Analysis, Qualitative Visual-Residual Patch Trace).
5. **Related Work & Conclusion (0.7 page)**: Honest, comprehensive positioning vs. EVCap, MassiveDS, Cuconasu et al. (SIGIR 2024), QB-Norm (CVPR 2022), REPLUG/GainRAG (ACL 2025), SetR (ACL 2025 Oral), ColPali (ICLR 2025), and PAI/AdaCAD (2024–2025).
