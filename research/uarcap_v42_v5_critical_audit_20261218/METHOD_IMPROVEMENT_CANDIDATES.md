# Candidate Method Improvements, Original Alternatives & Elimination Rationale

> **Design Discipline (Section VII)**: Do NOT inflate version numbers (no forced "V6") and do NOT bolt together loosely connected tricks. Propose genuinely distinct algorithmic candidates, verify their math and structural properties locally, **ruthlessly eliminate weak candidates**, and specify the exact minimal discriminating GPU test for every surviving candidate.

---

## 1. Summary Matrix of All 7 Candidates Evaluated

| ID | Candidate Name | Core Mathematical Mechanism | Params / Inference Overhead | Status | Primary Reason |
|---|---|---|---|---|---|
| **C1** | **`SC-VRR` + `EC-MULD`** *(Scale-Calibrated Visual-Residual Sequential Retrieval via Expansion-Competition Marginal-Utility Listwise Distillation)* | Explicit unexplained visual patch residual $u_p^{(t)}(v, S_{<t})$ + `UR-MaxSim` sequential policy $\pi_\theta(c_t \mid v, c_{<t})$ trained on real nested-corpus expansion pools ($\mathcal{C}_S \subset \mathcal{C}_L$) with fixed `U-SMI` distillation | `~66K` params (`rank=64`); `<5 ms` / video over 1.09M (zero LLM overhead!) | **KEEP (Primary Recommended Method)** | Solves *both* V4.2 (high variance, single-item IIA) and V5 (`w_cov -> 0`, 4-stripe prior, false submodularity). Turns `-0.3485` scaling collapse into **`+1.1683` positive Expansion Gain** (`DiD = +1.5168`, nearly `2×` V5 `SC-VRSS`) in controlled stress test (`exp3`). |
| **C2** | **`U-SMI`** *(Word-Chain-Rule + EOS + Zero-Cost Hallucination-Intrusion Risk Utility)* | Fixes V5 `U-IDF` subword halving (`0.52x`) + missing `"\n"` EOS, adds zero-cost unsupported-token probability shift penalty $H_{\text{risk}}$ from already-computed logits | `0` extra forward passes (`~40 ms` / candidate set) | **KEEP (Mandatory Training Signal Upgrade)** | Directly fixes `Defect V5-S3` and combats teacher-forcing exposure bias (`H_risk = 0.8086` catches hijackers, `exp2c`). |
| **C3** | **`V4.2-RLOO-Lite`** *(2-Sample RLOO + Expansion-Competitor Top-512 Pool)* | Replaces V4.2's $G_T$ + Hard-Top-5 baseline (3 decodes) + 1.09M backward VJP with 2-sample RLOO $G_R$ (2 decodes, shift-invariant to $\Delta_b$) over Top-512 + expansion swap candidates | `~66K` params (`V`-LoRA or `SC-VRR` params); 33% fewer decodes, ~500× faster backward | **KEEP (Stage-B Calibration / Pure-RL Backup)** | Strictly dominates V4.2 $G_T$ on cold-decode budget across realistic regimes `S2–S5` (`1.17x–1.65x` better, `exp1b`); clean backup if Gate-0 shows weak proxy correlation OR optional final CIDEr polish after `EC-MULD`. |
| **C4** | **`IA-VBG`** *(~162-param Intrinsic-Attention Visual Verification Gate)* + **`Uniform-Ret-Bias` (1-param Control)** | Replaces V5's 1.10M-param `VV-ABG` with 6-feature MLP reading frozen Llama's early-layer visual attention mass/peakiness + X-CLIP z-score + consensus + IDF; gates at `q_abs >= ret_end` | **`162` params** (6,700× smaller than `VV-ABG`!); zero 2-hop suffix leak | **KEEP AS STRICTLY OPTIONAL SECONDARY** | Eliminates `V5-S2` 2-hop leak (`0.0` exact) and `2,148`-params/source memorization (`1.000` vs `0.465` unseen-entity accuracy in `exp3`), **BUT** must ONLY be included in paper if it beats 1-param `Uniform-Ret-Bias` + `Vis-AdaCAD` on real GPU! |
| **C5** | **Training-Free `Vis-AdaCAD` (Visual-Context Adaptive Contrastive Decoding)** | Adapted from AdaCAD (NAACL 2025): at each decode step, contrasts $\log P(y_t \mid V, S)$ vs $\log P(y_t \mid V, \emptyset)$ dynamically via JS-divergence | `0` trainable params; **2× LLM decode latency (`+1.35s`)** | **DEMOTE TO BASELINE ONLY** | High inference latency (`2×` slow beam search), crowded literature (AdaCAD/VCD/DAGCD), and cannot recover missing rare entities that the retriever failed to fetch! Keep ONLY as a tough zero-parameter baseline against `IA-VBG`. |
| **C6** | **True Facility-Location Submodular / DPP Set Selector (`LogDet-DPP`)** | Replaces V5's invalid $-\max_{j} z_i^\top z_j$ with genuine $\log\det(L_S)$ DPP or facility-location $\sum_p \max_{j \in S} s_{p,j}$ | `~10–50K` kernel params | **ELIMINATE (Subsumed by C1 `SC-VRR`)** | Facility location is monotone positive-only (cannot explicitly penalize high-similarity *hallucination* distractors without breaking monotonicity!). DPP $\log\det(L_S)$ requires symmetric PSD kernel over text embeddings and still fails to chase **unexplained visual patches** directly like `SC-VRR`'s `UR-MaxSim` sequential policy. |
| **C7** | **Full End-to-End Q-Former / LoRA Vicuna Generator Fine-Tuning** | Unfreeze Q-Former / LoRA layers of Vicuna-7B jointly with retrieval | `3M–30M` params; high VRAM & collapse risk | **ELIMINATE** | Empirically disproven by V2 `C1/N3` collapse (`TRAINING_COLLAPSE_AUDIT.md`: CIDEr crashed from `67–70` to `4–14`!) and violates the core open-world frozen-generator RAG paradigm (where upgrading a 1.09M external datastore should NOT require retraining the 7B LLM!). |

---

## 2. Deep Dive on Surviving Primary Proposal: `SC-VRR` + `EC-MULD` (C1 + C2)

### 2.1 Why Previous Attempts Left a Clean Mathematical Gap
- **V4.2 (`ECPL`)**: Right data insight (real nested-corpus expansion competition $\mathcal{C}_S \subset \mathcal{C}_L$), wrong model/optimizer (single-item IIA scoring + high-variance discrete REINFORCE involution $G_T$).
- **V5 (`SC-VRSS`)**: Right ambition (multi-aspect set retrieval over 1.09M + cheap likelihood proxy), flawed formulation (4 horizontal stripes, uncalibrated static `w_cov -> 0`, path-dependent non-submodular `-max_sim`, SentencePiece/subword/EOS bugs, 1.10M-param `VV-ABG` overfitting).

### 2.2 Exact Mathematical Formulation of `SC-VRR`
Given video $v$ with frozen X-CLIP global query $q_v \in \mathbb{R}^{512}$ and spatial patch matrix $I_v \in \mathbb{R}^{196 \times 512}$, and a media-isolated datastore $\mathcal{C}$ with frozen text embeddings $E_{\mathcal{C}} \in \mathbb{R}^{N \times 512}$ and corpus-calibrated reference-bank hubness vector $\mu_{\mathcal{C}} \in \mathbb{R}^N$ (computed strictly over frozen training queries $Q_{\text{ref}}$, zero test leakage):

We define a **Differentiable Visual-Residual Sequential Policy** $\pi_\theta(c_1, \dots, c_K \mid v; \mathcal{C}) = \prod_{t=1}^{K} \pi_\theta(c_t \mid v, S_{<t}; \mathcal{C})$ where $S_{<t} = (c_1, \dots, c_{t-1})$:

1. **Unexplained Visual Patch Residual State $u^{(t)} \in (0, 1)^P$**:
   - At $t = 1$ ($S_{<1} = \emptyset$): $u_p^{(1)} = 1$ for all $p \in \{1, \dots, P\}$.
   - At $t \ge 2$: measure how strongly each visual patch $p$ is ALREADY explained by captions in $S_{<t}$ via frozen X-CLIP alignment plus a tiny learned low-rank residual projection ($U_p, U_t \in \mathbb{R}^{512 \times 64}$):
     $$m_p^{(t)} = \max_{j \in S_{<t}} \Big(0.8\,\langle \hat{I}_{v,p}, \hat{e}_j \rangle + 0.2\,\langle \widehat{U_p I_{v,p}}, \widehat{U_t e_j} \rangle\Big), \qquad u_p^{(t)} = 1 - \sigma\!\Big(\gamma_\theta (m_p^{(t)} - \beta_\theta)\Big).$$
2. **Global Residual Anchor + Unexplained-Patch Residual MaxSim (`UR-MaxSim`)**:
   - Compute unexplained-weighted patch residual query $q_{\text{res}}^{(t)} = \text{Norm}(q_v + \eta_t W_{\text{up}}\text{GELU}(W_{\text{down}}\sum_p \alpha_p^{(t)} \hat{I}_{v,p}))$ (with $W_{\text{up}} = 0$ at init -> **exact identity to frozen X-CLIP!**).
   - Compute **Unexplained-Patch Residual MaxSim** (preserving X-CLIP's calibrated inner-product space and avoiding destructive averaging when multiple secondary objects/scenes remain unexplained!):
     $$\text{UR-MaxSim}(i; v, u^{(t)}) = \frac{1}{\beta_{\text{res}}}\left[\log\sum_{p=1}^P u_p^{(t)} \exp\!\Big(\beta_{\text{res}} \langle \hat{I}_{v,p}, \hat{e}_i \rangle\Big) - \log\sum_{p=1}^P u_p^{(t)}\right].$$
3. **Scale-Calibrated Step-$t$ Score**:
   $$s_\theta(i \mid v, S_{<t}; \mathcal{C}) = (1 - \alpha_t)\,\langle q_{\text{res}}^{(t)}, \hat{e}_i \rangle + \alpha_t\,\text{UR-MaxSim}(i; v, u^{(t)}) - \lambda_{\text{hub}}(\theta)\,\mu_{\mathcal{C}}(i) - \lambda_{\text{red}}(\theta)\,\text{LSE}_8\!\Big(\max(0, \langle \hat{e}_i, \hat{e}_j \rangle)_{j \in S_{<t}}\Big),$$
   where $\lambda_{\text{hub}}, \lambda_{\text{red}} \ge 0$ use `softplus(raw) - log(2)` initialized at `0.0` (exact zero at inference with live `0.5` gradient at training step 0 — fixing the dead-tail trap we caught empirically during local prototyping!).

### 2.3 Training via Expansion-Competition Marginal-Utility Listwise Distillation (`EC-MULD`)
For each training video $v$ in source-isolated `train_512` (expandable to `train_2048`):
1. **Construct the Real Expansion-Competition Pool $\mathcal{P}(v)$** (directly borrowing V4.2's strongest data insight!):
   $$\mathcal{P}(v) = \underbrace{\text{Top-}M_S(\mathcal{C}_S)}_{\text{small-corpus incumbents}} \;\cup\; \underbrace{\big(\text{Top-}M_L(\mathcal{C}_L) \setminus \text{Top-}M_S(\mathcal{C}_S)\big)}_{\text{real large-corpus expansion newcomers}} \;\cup\; \underbrace{\text{Top-}M_P(\max_p \langle \hat{I}_{v,p}, \hat{e}_i \rangle)}_{\text{deep patch-discovered rare facts}}.$$
2. **Compute Step-Wise Marginal `U-SMI` Teacher Utility**:
   Using fixed Word-Level Chain-Rule + EOS + Zero-Cost Hallucination-Intrusion Risk (`U-SMI`), evaluate $\Delta U_{\text{SMI}}(i \mid v, S_{<t}^*) = U_{\text{SMI}}(v, S_{<t}^* \cup \{i\}) - U_{\text{SMI}}(v, S_{<t}^*)$ over $\mathcal{P}(v)$ (note: with single-caption proxy pre-screening + exact sequential re-scoring of top-$C$ candidates per step, total cost per video is bounded to ~25–35 cheap teacher-forcing forward passes = **~1.2s / training video**, i.e., **<15 minutes** for 512 videos on A6000!).
3. **Minimize Step-Wise Listwise KL Divergence**:
   $$\mathcal{L}_{\text{EC-MULD}}(\theta) = \frac{1}{K}\sum_{t=1}^K \text{KL}\!\Big(\text{softmax}\!\big(\Delta U_{\text{SMI}}(\cdot \mid v, S_{<t}^*) / \tau_T\big) \;\Big\|\; \text{softmax}\!\big(s_\theta(\cdot \mid v, S_{<t}^*; \mathcal{C}_L) / \tau_S\big)\Big).$$
4. **Optional Stage-B (`V4.2-RLOO-Lite`)**: ONLY if `Gate 0` shows a meaningful gap between `U-SMI` and real 5-beam CIDEr, run 1–2 epochs of **2-sample RLOO** ($G_R = \frac{1}{2}(R(\pi_1) - R(\pi_2))(\nabla\log\pi_\theta(\pi_1) - \nabla\log\pi_\theta(\pi_2))$) directly through the sequential policy $\pi_\theta(c_1,\dots,c_K \mid v)$ on real 5-beam CIDEr! Notice how cleanly Stage A (`EC-MULD`) and Stage B (`V4.2-RLOO-Lite`) share the **exact same sequential policy $\pi_\theta$**!

### 2.4 Local Structural Verification (`ALGORITHM_PROTOTYPES/results/critical_audit_results.json`)
> **Strict Disclaimer**: Controlled synthetic CPU stress-test (`500 → 2,000 → 6,000` nested corpus, 3 seeds, shuffled patches with 1 dominant + 2 secondary/rare aspects + growing topic hubs) — **NOT real GPU video captioning CIDEr!**

| Method | Small (`500`) | Mid (`2,000`) | Large (`6,000`) | Expansion Gain ($L - S$) | Method Scaling DiD ($\Delta\Delta$) |
|---|---:|---:|---:|---:|---:|
| `Orig_TopK` | `0.0982` | `-0.0047` | `-0.2503` | `-0.3485` | `0.0000` |
| `Lexical_MMR` | `0.2481` | `0.1391` | `-0.1725` | `-0.4206` | `-0.0720` |
| `QB_Norm_Hubness` | `0.2783` | `0.5151` | `0.0761` | `-0.2022` | `+0.1464` |
| `V5_SC_VRSS_4Stripe` | `0.6523` | `1.4775` | `1.0905` | `+0.4382` | `+0.7867` |
| **`SC_VRR_EC_MULD` (Proposed)** | **`1.3726`** | **`2.7270`** | **`2.5409`** | **`+1.1683`** | **`+1.5168`** |

**Bonus Engineering Catch**: During local prototyping, our initial version of `SC-VRR` used a single pooled residual vector + `raw_lambda = -8.0` and scored only `0.3316` (LOSING to V5 `1.0905`)! Diagnosing why revealed TWO real algorithmic lessons that carry directly to A6000 training:
1. Never initialize `softplus` penalties in the dead negative tail (`-8.0` -> gradient `3e-4`); use `softplus(raw) - log(2)` at `0.0` (live gradient `0.5`).
2. Never average multiple unexplained visual aspects into a single blurred vector or pass pre-trained patch features through a zero-init bottleneck without an identity skip; **`UR-MaxSim`** keeps multiple unexplained aspects sharp in X-CLIP's pre-trained space, jumping utility from `0.3316 -> 2.5409`!

---

## 3. Minimal Discriminating GPU Tests for Every Surviving Candidate

| Candidate | Minimal Discriminating GPU Test (Zero Test-Set Touch, `dev300` Only) | Exact GPU Cost | Go / Kill Criterion |
|---|---|---:|---|
| **C2 (`U-SMI`)** | **Gate 0 Revised**: On 64 `dev300` videos × 8 diverse expansion slates (`512` 5-beam decodes, reusing cached baseline decodes), compare Spearman $\rho$ & pairwise accuracy vs. real 5-beam CIDEr across: (1) Unweighted NLL, (2) Raw `U-IDF`, (3) Fixed Word-Chain-Rule `U-IDF+EOS`, (4) **`U-SMI` (`+ H_risk`)**. | `~0.35h` A6000 | **GO** if `U-SMI` achieves $\rho \ge 0.35$ (and strictly beats Unweighted NLL & Raw `U-IDF`). **KILL proxy** (pivot to `V4.2-RLOO-Lite`) if all proxies have $\rho < 0.20$. |
| **C1 (`SC-VRR` + `EC-MULD`)** | **Gate 1b + Gate 2**: (1) Verify frozen `I: [196, 512]` `UR-MaxSim` lifts secondary-entity recall over `q_v` on `dev300` (`0.1h`); (2) Train `SC-VRR` on media-isolated `train_512` (`~1.0h`) and evaluate `dev300` across `10K` and `1.09M` against `Orig`, `QB-Norm`, `MMR`, `V5 4-Stripe`, and **Equal-Param Global Adapter (`w_res = 0`)** (`~1.5h`). | `~2.6h` A6000 | **GO** if `SC-VRR` improves `1.09M` `dev300` CIDEr by $\ge +0.8$ over `Orig`, achieves **positive Method Scaling DiD** over `Orig` & `QB-Norm`, beats `w_res = 0` equal-param control, and protects `10K` ($\ge \text{Orig}_{10\text{K}} - 0.15$). |
| **C3 (`V4.2-RLOO-Lite`)** | Evaluate directly via V4.2's already-scheduled 128-source pilot (`G_T` vs `G_I` vs `G_R` variance) + optional 1.5h 2-sample RLOO polish on `SC-VRR` checkpoint. | `~1.5h` A6000 (after V4.2 pilot) | **GO** ONLY if `Gate 0` shows moderate proxy gap AND RLOO polish adds $\ge +0.3$ `dev300` CIDEr over pure `EC-MULD`. |
| **C4 (`IA-VBG`, 162 params)** | Train `IA-VBG` (~162 params) AND `Uniform-Ret-Bias` (1 param) on `SC-VRR`-retrieved `train_512` prompts (`~0.8h`); compare both + training-free `Vis-AdaCAD` + **Visual-Swap ablation** on `dev300` (`~0.8h`). | `~1.6h` A6000 | **GO** ONLY if `IA-VBG` beats BOTH `SC-VRR`-alone AND `Uniform-Ret-Bias` by $\ge +0.3$ CIDEr AND drops sharply under Visual-Swap. Otherwise **DROP generator gate** and publish a cleaner, pure-retriever paper! |
