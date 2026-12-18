# Recommended Method Specifications: Complete Mathematical Formulations, Algorithms, Complexity & Failure Conditions

**Date**: 2026-12-18  
**Selected Top-3 Candidates**:
1. **Candidate #1 (`SC-VRSS`)**: Scale-Calibrated Multi-Aspect Retrieval + Learned Concave Submodular Visual-Patch Set Selection (Retriever-Only Flagship).
2. **Candidate #2 (`SC-VRSS + VV-ABG`)**: Dual-Side Co-Adaptation coupling `SC-VRSS` with Identity-Anchored Visual-Verified Attention-Bias Gating (Dual-Side Flagship).
3. **Candidate #3 (`VC-DPP`)**: Scale-Calibrated Multi-Aspect Retrieval + Visual-Conditioned Differentiable Determinantal Point Process with Set-DPO (Closed-Form Set-Level Alternative).

All three methods strictly reuse verified server assets (`X-CLIP k600_16_16.pth`, cached `q [N_q, 512]`, `I [N_q, 196, 512]`, `E [1091712, 512]`, frozen `EVCap` / `Vicuna-7B-v1.3` + Q-Former cache), require **zero new human annotations**, enforce **strict source & near-duplicate isolation**, and execute a **single 5-beam decoding pass at deployment**.

---

## 0. Shared Supervision Breakthrough: Multi-Reference IDF-Weighted Contrastive Log-Likelihood Gain ($U_{\text{IDF}}$)

### 0.1 Problem Formulation
Let a query video $v$ have cached X-CLIP global representation $q_v \in \mathbb{S}^{d-1}$ ($d=512$), temporal-averaged local patch representations $I_v \in \mathbb{R}^{P \times d}$ ($P=196$), EVCap projected visual tokens $H_v^{\text{vis}} \in \mathbb{R}^{32 \times 4096}$, and official training reference captions $Y^*(v) = \{y^*_1, \dots, y^*_R\}$ ($R=20$ on MSR-VTT train; strictly training split only). Let $\mathcal{D}_N = \{c_1, \dots, c_N\}$ be an external datastore with precomputed static CLIP text embeddings $E = [e_1, \dots, e_N]^\top \in \mathbb{R}^{N \times d}$.

### 0.2 Smooth CIDEr-Aligned Generator Utility ($U_{\text{IDF}}$)
Let $w_{\text{IDF}}(w) = \log\frac{N_{\text{train}} + 1}{\text{df}_{\text{train}}(w) + 1}$ be the frozen subword/token inverse document frequency computed **exclusively** on MSR-VTT training references (zero validation/test leakage). Given frozen EVCap and an ordered caption set $S \in \mathcal{D}_N^k$:

$$U_{\text{IDF}}(v, S) \;=\; \frac{1}{R} \sum_{r=1}^{R} \frac{\sum_{t=1}^{|y^*_r|} w_{\text{IDF}}(y^*_{r,t}) \Big[ \log p_{\text{EVCap}}\!\left(y^*_{r,t} \mid y^*_{r,<t}, v, S\right) - \log p_{\text{EVCap}}\!\left(y^*_{r,t} \mid y^*_{r,<t}, v, \emptyset\right) \Big]}{\sum_{t=1}^{|y^*_r|} w_{\text{IDF}}(y^*_{r,t})}$$

**Why $U_{\text{IDF}}$ solves three simultaneous bottlenecks**:
1. **Eliminates the 75.8% discrete beam plateau**: Token log-probabilities vary continuously with any evidence change, providing non-zero supervision on virtually 100% of candidate contrasts instead of only 24.2%.
2. **40–60× faster than 5-beam rollouts**: All $R=20$ references share ONE prefilled prompt KV-cache for $[H_v^{\text{vis}}, S]$; scoring all 20 references in a single batched forward pass takes ~32 ms on RTX A6000 vs ~1,150 ms for one 5-beam decode, while averaging across all 20 human captions eliminates single-reference noise.
3. **Fixes uniform NLL's boilerplate bias (`REPLUG`/`OptiSet`)**: Subtracting $\log p(\cdot \mid v, \emptyset)$ removes vision-predictable content and video difficulty; weighting by $w_{\text{IDF}}$ suppresses generic syntax (`"a"`, `"is"`, `"in"`, `"the"`) and focuses learning sharply on rare visual entities/actions uniquely unlocked by 1M datastores.

### 0.3 Risk-Averse Asymmetric Utility Transform
Because UARCap's real U0 logs exhibit extreme negative distractor tails (`min = -209.9`, `cross_db p10 = -11.45` vs `p90 = +3.84`), we penalize negative utility asymmetrically ($\alpha_{\text{neg}} > 1$, default $\alpha_{\text{neg}} = 2.0$):

$$\tilde{u}(i \mid v, S_{t-1}) \;=\; \begin{cases} \Delta U_{\text{IDF}}(i \mid v, S_{t-1}), & \text{if } \Delta U_{\text{IDF}}(i \mid v, S_{t-1}) \ge 0 \\ \alpha_{\text{neg}} \cdot \Delta U_{\text{IDF}}(i \mid v, S_{t-1}), & \text{if } \Delta U_{\text{IDF}}(i \mid v, S_{t-1}) < 0 \end{cases}$$

where $\Delta U_{\text{IDF}}(i \mid v, S_{t-1}) = U_{\text{IDF}}(v, S_{t-1} \cup \{i\}) - U_{\text{IDF}}(v, S_{t-1})$.

---

## 1. Candidate #1: Scale-Calibrated Multi-Aspect Visual-Residual Set Selection (`SC-VRSS`)

### 1.1 Stage 0 — Precomputable Corpus-Scale Hubness & Density Calibration (Offline Once per Scale $N$)
Given a frozen source-isolated training query bank $\mathcal{Q}_{\text{bank}} = \{q_1, \dots, q_B\}$ ($B \approx 2{,}000$) and normalized static embeddings $\hat{e}_i = e_i / \|e_i\|_2 \in \mathbb{S}^{d-1}$, precompute **once per datastore $\mathcal{D}_N$**:

1. **Cross-Modal Hubness** (detects scale-amplified bad hubs that attract unrelated queries):
   $$h_N^{\text{raw}}(i) = \frac{1}{K_h} \sum_{q \in \text{Top-}K_h(\mathcal{Q}_{\text{bank}};\, \hat{e}_i)} q^\top \hat{e}_i, \qquad \bar{h}_N(i) = \frac{h_N^{\text{raw}}(i) - \mu_{h,N}}{\sigma_{h,N}}$$
2. **Corpus Local Density** (detects near-duplicate caption clusters crowding top-$k$):
   $$\rho_N^{\text{raw}}(i) = \frac{1}{K_d} \sum_{j \in \mathcal{N}_{K_d}(i;\, \mathcal{A}_N)} \hat{e}_i^\top \hat{e}_j, \qquad \bar{\rho}_N(i) = \frac{\rho_N^{\text{raw}}(i) - \mu_{\rho,N}}{\sigma_{\rho,N}}$$
   where $\mathcal{A}_N$ is an IVF/sampled anchor bank (size $4{,}096$–$16{,}384$, or exact IVF neighborhood). Both vectors $\bar{h}_N, \bar{\rho}_N \in \mathbb{R}^N$ cost ~45 seconds once for $N = 1.09\text{M}$ and require **8.7 MB** storage (`float32`), adding **zero** per-query corpus-scan cost!

### 1.2 Stage 1 — Multi-Aspect Visual Patch Recall over Full Static $E$ (`<3 ms` for 1.09M)
Instead of collapsing 196 visual patches into one vector $q_v$, $H=4$ lightweight learned visual-aspect heads pool distinct regions of $I_v \in \mathbb{R}^{196 \times 512}$:

$$\alpha_v^{(h)} = \text{softmax}_p\!\left(\frac{\xi_h^\top I_{v,p}}{\sqrt{d}} + b_{h,p}^{\text{reg}}\right) \in \Delta^{195}, \qquad q_v^{(h)} = \eta\!\left(\gamma_h q_v + W_h \sum_{p=1}^{196} \alpha_{v,p}^{(h)} I_{v,p}\right)$$

where head $h=0$ anchors near $q_v$ ($\gamma_0 = 1$) and heads $h=1\dots H-1$ extract complementary visual aspects (objects, secondary actions, scene). Searching static $E \in \mathbb{R}^{N \times 512}$ in a single batched matrix product (`[4, 512] @ [512, 1.09M]` in FP16 takes ~2.5 ms on A6000) with scale-calibrated hubness suppression yields:

$$s_{\text{S1}}^{(h)}(v, i) = (q_v^{(h)})^\top \hat{e}_i - \lambda_h^{(1)} \bar{h}_N(i), \qquad \mathcal{C}_M(v) = \bigcup_{h=1}^{H} \text{Top-}(M/H)\big(s_{\text{S1}}^{(h)}(v, \cdot)\big)$$

with pool size $M = 128$ (or $256$). This reaches **deep into the 1.09M corpus** for secondary entities without ever running $O(N \cdot 196)$ cross-attention over all 1.09M captions!

**Stage-1 Training Objective (Confounding Hard-Negative InfoNCE)**:
Mine positive captions $i^+ \in \mathcal{C}_{M_{\text{mine}}}$ with highest $U_{\text{IDF}}(v, \{i^+\}) > 0$ and **scale-mined confounding hard negatives** $\mathcal{N}_{\text{hard}}(v) = \{j : s_{\text{XCLIP}}(v, j) \text{ high AND } U_{\text{IDF}}(v, \{j\}) < 0\}$ from $\mathcal{D}_{500\text{K}}$:
$$\mathcal{L}_{\text{S1}}(\theta_1) = -\log \frac{\sum_{i^+ \in \mathcal{P}(v)} \exp\big(\max_h s_{\text{S1}}^{(h)}(v, i^+) / \tau_1\big)}{\sum_{i^+ \in \mathcal{P}(v)} \exp\big(\max_h s_{\text{S1}}^{(h)}(v, i^+) / \tau_1\big) + \sum_{j^- \in \mathcal{N}_{\text{hard}}(v)} \exp\big(\max_h s_{\text{S1}}^{(h)}(v, j^-) / \tau_1\big)} + \lambda_{\text{orth}} \sum_{h \neq h'} \big((q_v^{(h)})^\top q_v^{(h')}\big)^2$$

### 1.3 Stage 2 — Learned Concave Monotone-Submodular Visual-Patch Coverage Set Selector (`<5 ms`)
Run frozen X-CLIP `prompts_generator` ONLY on the $M=128$ candidates in $\mathcal{C}_M(v)$ (a **4,000–8,500× reduction** in cross-attention FLOPs vs V4.2!). This yields conditioned scores $s_0(v, i)$, conditioned text vectors $z_i = \eta(e_i + P(e_i, I_v))$, and **last-layer visual-patch attention maps** $a_i \in \Delta^{195}$ (mean across attention heads).

Maintain a $P$-invariant scaled cumulative visual patch coverage vector $\tilde{u}^{(t-1)} = \sum_{j \in S_{t-1}} (P \cdot a_j) \in \mathbb{R}_+^{196}$ ($\tilde{u}^{(0)} = \mathbf{0}$, scaling by $P=196$ so per-patch attention averages $1.0$ instead of $1/196$ and stays cleanly inside the active concave regime rather than linearizing as $\mathcal{O}(1/P)$!). At selection step $t \in \{1, \dots, k\}$, score every remaining candidate $i \in \mathcal{C}_M(v) \setminus S_{t-1}$ by its **learned marginal utility**:

$$\Delta_\psi(i \mid v, S_{t-1}) \;=\; w_{\text{xc}} s_0(v, i) + w_{\text{s1}} s_{\text{S1}}(v, i) + w_{\text{cov}} \sum_{p=1}^{196} \omega_p(v) \Big[ \phi_\kappa\!\left(\tilde{u}_p^{(t-1)} + P a_{i,p}\right) - \phi_\kappa\!\left(\tilde{u}_p^{(t-1)}\right) \Big] - w_{\text{red}} \max_{j \in S_{t-1}} z_i^\top z_j - w_{\text{hub}} \bar{h}_N(i) - w_{\text{den}} \bar{\rho}_N(i)$$

where:
- $\phi_\kappa(x) = \frac{1}{\kappa} \log(1 + \kappa x)$ with $\kappa = \exp(\eta_\kappa) > 0$ and $w_{\text{cov}} \ge 0$ guarantees **exact monotone submodularity (strict diminishing returns)** on visual patch coverage: for any $A \subseteq B$, $\phi_\kappa(u_p(A) + a_{i,p}) - \phi_\kappa(u_p(A)) \ge \phi_\kappa(u_p(B) + a_{i,p}) - \phi_\kappa(u_p(B)) > 0$;
- $\omega_p(v) \propto \text{clip}(1.15 - I_{v,p}^\top \bar{I}_v)$ is a self-distinctive visual patch salience prior (strictly zero ground-truth leakage, up-weighting foreground objects/actions over repetitive background patches!).

**Stage-2 Training Objective (Sequential Risk-Averse Listwise KL Distillation)**:
For each training video $v$, construct a greedy teacher trajectory $S_0^* = \emptyset, S_1^*, \dots, S_{k-1}^*$ by choosing at each step $t$ the candidate maximizing exact marginal $U_{\text{IDF}}(v, S_{t-1}^* \cup \{i\}) - U_{\text{IDF}}(v, S_{t-1}^*)$ over a top-$L$ candidate shortlist ($L=16\text{–}24$, costing ~40 KV-cached passes total per video!). Minimize:

$$\mathcal{L}_{\text{S2}}(\psi) = \frac{1}{k} \sum_{t=1}^{k} \text{KL}\!\Big( Q_{\text{risk}}(\cdot \mid v, S_{t-1}^*) \;\Big\|\; \text{softmax}_{i \notin S_{t-1}^*}\!\big(\Delta_\psi(i \mid v, S_{t-1}^*) / \tau_2\big) \Big)$$
where $Q_{\text{risk}}(i \mid v, S_{t-1}^*) = \text{softmax}\big(\tilde{u}(i \mid v, S_{t-1}^*) / \beta_u\big)$.

**Exact Analytical Gradients**: Let $d_i = (P_\psi(i) - Q_{\text{risk}}(i)) / \tau_2$. All linear weights take direct dot products with their step features, and the concavity parameter $\eta_\kappa = \log \kappa$ has exact derivative:
$$\frac{\partial \phi_\kappa(x)}{\partial \eta_\kappa} = \frac{1}{\kappa} \left( \frac{\kappa x}{1 + \kappa x} - \log(1 + \kappa x) \right)$$
*(Verified to `<1e-5` relative error against numerical finite differences in `tests/test_algorithms.py`!)*

**Optional Low-Budget Beam-CIDEr Set-DPO Polish**: If Phase-0 reveals residual exposure bias between $U_{\text{IDF}}$ and 5-beam CIDEr, run 4 beam decodes on just 256 hard training videos (`1,024` decodes total $\approx 0.33$ A6000 hours!) and apply Set-DPO over `(S_high_CIDEr, S_low_CIDEr)` using $\log P_\psi(S) = \sum_{t=1}^k \log \text{softmax}(\Delta_\psi(i_t \mid v, S_{<t}) / \tau_2)$.

### 1.4 Inference Procedure (Deterministic Single-Pass Deployment)
1. Compute $H=4$ aspect queries $q_v^{(h)}$ from cached $(q_v, I_v)$ and retrieve union pool $\mathcal{C}_{128}(v)$ from static $E$ with precomputed $\bar{h}_N$ (`~2.5 ms`).
2. Run frozen X-CLIP `prompts_generator` on $\mathcal{C}_{128}(v)$ (`~3.5 ms`).
3. Run $k$-step greedy submodular selection maximizing $\Delta_\psi(i \mid v, S_{t-1})$ (`~1.2 ms`).
4. Format the selected $k$ captions in frozen EVCap prompt template and execute **1 single 5-beam generation pass** (`~1.15 s`).

---

## 2. Candidate #2: Dual-Side Co-Adaptation (`SC-VRSS + VV-ABG`)

### 2.1 Motivation & Lesson from Historical `v2_c1`/`v2_n3` Collapse
Pure retrieval cannot close the out-of-domain verbosity/style gap when frozen EVCap blindly copies unsupported clauses from 1.09M VideoUFO (`"in a laboratory"`, `"word purple"`, MSVD `-7.46` collapse). Conversely, UARCap's historical `v2_c1`/`v2_n3` proved that un-anchored Q-Former/adapter SFT collapses CIDEr `67.99 -> 5.1–14.5`. **VV-ABG** solves both constraints by leaving **100% of EVA-ViT-g, BLIP-2 Q-Former, `video_Qformer`, `llama_proj`, and Vicuna-7B weights completely frozen** and inserting a strictly zero-initialized visual-verification attention bias ONLY on retrieved text keys!

### 2.2 Architecture: Identity-Anchored Visual-Verified Attention-Bias Gating (`VV-ABG`)
Let $H_v^{\text{vis}} \in \mathbb{R}^{32 \times 4096}$ be EVCap's frozen visual prefix tokens and $E^{\text{ret}} = [e_1^{\text{ret}}, \dots, e_{L_{\text{ret}}}^{\text{ret}}] \in \mathbb{R}^{L_{\text{ret}} \times 4096}$ be Vicuna's frozen input token embeddings for the retrieved captions at prompt positions $\mathcal{I}_{\text{ret}}$.

1. **Compact Cross-Modal Verification Bottleneck** ($d_g = 128$, total trainable params $\approx 1.5\text{M}$, i.e., **0.02% of Vicuna-7B**):
   $$V_g = H_v^{\text{vis}} W_v \in \mathbb{R}^{32 \times d_g}, \qquad T_g = E^{\text{ret}} W_t \in \mathbb{R}^{L_{\text{ret}} \times d_g}$$
   $$c_j = \sum_{m=1}^{32} \text{softmax}_m\!\left(\frac{T_{g,j}^\top V_{g,m}}{\sqrt{d_g}}\right) V_{g,m}, \qquad s_j^{\text{vis}} = \frac{T_{g,j}^\top c_j}{\|T_{g,j}\|\|c_j\|}$$
   Compute cross-caption semantic consensus $s_j^{\text{cons}}$ (max cosine to tokens in the *other* $k-1$ retrieved captions in $S$) and concatenate into $f_j = [T_{g,j};\, c_j;\, T_{g,j} \odot c_j;\, s_j^{\text{vis}};\, s_j^{\text{cons}};\, \bar{h}_N(\text{cap}(j))]$.

2. **Strictly Non-Positive Zero-Initialized Causal Attention Bias**:
   $$b_j(\phi) \;=\; -\alpha_{\text{gate}} \cdot \text{softplus}\!\left(\text{MLP}_\phi(f_j)\right) \;\le\; 0, \qquad \text{initialized with } \alpha_{\text{gate}}^{(0)} = 0$$
   Inside frozen Vicuna-7B's causal attention layers (applied cleanly via HuggingFace `attention_mask` 4D additive bias — zero modification to model weights!), for every generated caption position $t > L_{\text{prompt}}$ and every retrieved text position $j \in \mathcal{I}_{\text{ret}}$:
   $$\text{AttnLogit}^{(\ell)}(t, j) \;=\; \frac{q_t^{(\ell)\top} k_j^{(\ell)}}{\sqrt{d_h}} \;+\; \gamma_\ell \cdot b_j(\phi)$$
   *(Note: prompt self-encoding $t \le L_{\text{prompt}}$ keeps $b = 0$ so retrieved sentences remain 100% grammatically intact while encoded; ONLY decoder generation attention onto unsupported retrieved tokens is attenuated!)*

3. **Exact Identity Guarantee at Initialization**:
   $$\alpha_{\text{gate}}^{(0)} = 0 \implies b_j(\phi^{(0)}) \equiv 0 \implies p_{\phi^{(0)}}(y \mid v, S) \equiv p_{\text{frozen EVCap}}(y \mid v, S) \text{ bit-for-bit!}$$

### 2.3 Multi-Scale Counterfactual Distractor Exposure + KL-Anchored Training
For each training video $v$ with training references $Y^*(v)$, construct three evidence contexts per step:
- $S_{\text{clean}}$: in-domain MSR-VTT / high-$U_{\text{IDF}}$ set;
- $S_{\text{scale}}$: actual `SC-VRSS` retrieved set from $\mathcal{D}_{500\text{K}}$ VideoUFO (mix of true rare entities + OOD modifiers);
- $S_{\text{corrupt}}$: counterfactual set injecting 1–2 high-XCLIP-similarity negative-$U_{\text{IDF}}$ bad hubs into $S_{\text{clean}}$.

Minimize over $\phi$ ($\approx 1.5\text{M}$ params; Vicuna-7B FP16 frozen with activation checkpointing, peak VRAM `~24.5 GiB` on A6000):

$$\mathcal{L}_{\text{VV-ABG}}(\phi) \;=\; \mathbb{E}_{S \in \{S_{\text{scale}}, S_{\text{corrupt}}\}} \Big[ \mathcal{L}_{\text{IDF-CE}}\big(y^* \mid v, S;\, \phi\big) \Big] \;+\; \lambda_{\text{KL}}\, \text{KL}\Big( p_{\text{frozen}}(\cdot \mid v, S_{\text{clean}}) \;\Big\|\; p_\phi(\cdot \mid v, S_{\text{clean}}) \Big) \;+\; \lambda_{\text{sp}} \frac{1}{|S_{\text{clean}}|} \sum_{j \in S_{\text{clean}}} |b_j(\phi)|$$

**Alternating Co-Adaptation (1 Round)**: After `VV-ABG` converges, re-score training $U_{\text{IDF}}^{\text{VV-ABG}}(v, S)$ once and fine-tune `SC-VRSS` Stage-2 for 2 epochs (`~5 min`) so the retriever actively pulls higher-recall 1M captions whose unsupported modifiers `VV-ABG` now neutralizes!

---

## 3. Candidate #3: Visual-Conditioned Differentiable DPP (`VC-DPP`)

### 3.1 Closed-Form Differentiable Set Likelihood over Visual-Patch Footprints
Using the exact same Stage-0/Stage-1 pool $\mathcal{C}_M(v)$ ($M=128$), define each candidate's quality $r_i(v)$ and visual-semantic feature vector $\psi_i(v) \in \mathbb{S}^{d+P-1}$:

$$q_i(v) = \theta^\top \big[s_0(v, i),\, s_{\text{S1}}(v, i),\, -\bar{h}_N(i),\, -\bar{\rho}_N(i),\, 1\big], \qquad r_i(v) = \exp\!\left(\tfrac{1}{2} q_i(v)\right)$$
$$\psi_i(v) = \eta\!\left(\big[\sqrt{1 - \mu}\, z_i \;;\; \sqrt{\mu}\, \eta(a_i \odot \sqrt{\omega(v)})\big]\right), \qquad K_{\text{eff}}(v) = (1 - \gamma_{\text{rep}}) I + \gamma_{\text{rep}}\, \psi(v)\psi(v)^\top$$
$$L_v = \text{Diag}(r(v))\, (K_{\text{eff}}(v) + \epsilon I)\, \text{Diag}(r(v)) \;\succ\; 0$$
*(Note: Dampening off-diagonal repulsion via $\gamma_{\text{rep}} \in (0,1)$ and temperature-calibrating $q_i$ is mathematically critical; our local prototyping revealed that uncalibrated raw $\det(K_S)$ over-diversifies into irrelevant orthogonal outliers!)*

The exact L-ensemble probability of any subset $S \subseteq \mathcal{C}_M(v)$ is:
$$\log P_{\text{DPP}}(S \mid v; \theta) = \log \det(L_{v,S}) - \log \det(L_v + I)$$
with exact analytical gradient (verified to `<1e-6` against finite differences!):
$$\frac{\partial \log P_{\text{DPP}}(S \mid v; \theta)}{\partial q_i(v)} = \mathbb{I}[i \in S] - \Big[I - (L_v + I)^{-1}\Big]_{ii}$$

### 3.2 Training & Inference
- **Training (Set-DPO)**: For each training video $v$, form hard preference pairs $(S^+, S^-)$ where $S^+$ is the greedy $U_{\text{IDF}}$-optimal set (or high-CIDEr set) and $S^-$ is frozen X-CLIP top-$k$ (exposing real hub/duplicate failures). Optimize:
  $$\mathcal{L}_{\text{Set-DPO}}(\theta) = -\log \sigma\!\left(\beta \Big[(\log P_\theta(S^+) - \log P_{\theta_0}(S^+)) - (\log P_\theta(S^-) - \log P_{\theta_0}(S^-))\Big]\right)$$
- **Inference**: Exact greedy MAP-DPP via incremental Cholesky factorization (Chen et al., NeurIPS 2018) in $\mathcal{O}(M k^2) \approx 0.2\text{ ms}$ for $M=128, k=5$, followed by **1 single 5-beam decode**.

---

## 4. Analytical Complexity & Single RTX A6000 (48 GiB) Feasibility

Calibrated to verified server assets (`992a6f90`: X-CLIP 194.9M FP32 `0.85 GiB`, static `E [1.09M, 512]` FP16 `1.04 GiB`, Vicuna-7B-v1.3 FP16 `13.5 GiB`, EVCap Q-Former `0.65 GiB`, safe VRAM ceiling `42.0 GiB`):

| Method | Time Complexity (Per Query, $N=1.09\text{M}$) | Trainable Params | Peak Train VRAM (A6000 48G) | Est. Train Cost (1K src × 2 vid × 3 ep) | Est. Deploy Latency ($N=1.09\text{M}$, 1× decode) |
|---|---|---:|---:|---:|---:|
| **V4.2-ECPL** *(Reference)* | $\mathcal{O}(N P d)$ cross-attn + 1× decode | 8.2K | `27.5 GiB` | **`21.83 h`** | `5.10 s` |
| **SC-VRSS** *(Cand #1)* | $\mathcal{O}(H N d) + \mathcal{O}(M P d) + \mathcal{O}(M k)$ + 1× decode | 65K | **`20.8 GiB`** | **`0.76 h`** (`28.8×` faster!) | **`1.16 s`** (`4.4×` faster!) |
| **SC-VRSS + Polish** | Same as `SC-VRSS` (+256 hard beam pairs) | 65K | `20.8 GiB` | `1.08 h` (`20.1×` faster!) | `1.16 s` |
| **SC-VRSS + VV-ABG** *(Cand #2)* | Same as `SC-VRSS` + $\mathcal{O}(L_{\text{ret}} \cdot 32 \cdot d_g)$ | 1.56M | **`24.5 GiB`** | **`1.18 h`** (`18.5×` faster!) | **`1.16 s`** (`4.4×` faster!) |
| **VC-DPP** *(Cand #3)* | $\mathcal{O}(H N d) + \mathcal{O}(M P d) + \mathcal{O}(M k^2)$ + 1× decode | 65K | **`20.5 GiB`** | **`0.55 h`** (`40.0×` faster!) | **`1.16 s`** (`4.4×` faster!) |

*(Exact reproducible calculation in `ALGORITHM_PROTOTYPES/a6000_resource_model.py`.)*

---

## 5. Explicit Falsifiable Failure Conditions (Scientific Kill-Criteria)

> **PROTOCOL RECONCILIATION NOTICE (2026-12-18)**: All numeric gate thresholds, data splits, and compute envelopes are now locked in the **Single Source of Truth** at `research/uarcap_next_gen_pytorch/configs/PROTOCOL_LOCK_GATES.json` and `research/uarcap_next_gen_pytorch/REVISED_COMPUTE_BUDGET.md` (which supersede minor draft threshold variations below: Gate 0 `PASS >= 0.25`, `PIVOT [0.12, 0.25)`, `KILL < 0.12`; Gate 3 `clean 10K retention >= -0.15` / `kill drop > 0.25`, `FULL k=5 gain >= +0.60` / `kill < +0.30`).

Every candidate MUST specify upfront what empirical evidence would **falsify** it on real GPU hardware:

1. **Failure Condition F1 — Surrogate Breakdown (`U_IDF` vs. 5-Beam CIDEr Misalignment)**:
   - *Mechanism*: Exposure bias or beam length normalization could decouple teacher-forced $U_{\text{IDF}}$ from actual 5-beam CIDEr.
   - *Observable Test*: On held-out compliant dev actions (Gate 0, `~0.5h` GPU), if within-video Spearman $\rho(U_{\text{IDF}}, \Delta\text{CIDEr})$ fails to beat both raw X-CLIP and uniform NLL, OR falls below `+0.20` with zero top-1 dev CIDEr lift, pure $U_{\text{IDF}}$ distillation is **falsified** $\to$ pivot to low-budget direct beam Set-DPO!
2. **Failure Condition F2 — Stage-1 Multi-Aspect Recall Loss vs. Exact Full-Corpus X-CLIP**:
   - *Mechanism*: If X-CLIP's 2-layer cross-attention `prompts_generator` rescues vital deep captions that have very low static cosine to *all* $H=4$ visual patch heads, Stage-1 static prefiltering (`M=128`) could drop them before Stage 2.
   - *Observable Test*: Measure Recall@128 of `Stage-1 Multi-Aspect + Hubness` against exact full-corpus X-CLIP top-20 AND measure oracle $U_{\text{IDF}}$ ceiling in $\mathcal{C}_{128}$ vs full X-CLIP top-128 (`~0.3h` GPU). If Stage-1 ceiling lags exact X-CLIP top-128, widen $M \to 512$ or use exact X-CLIP top-128 as Stage 1!
3. **Failure Condition F3 — Visual-Patch Coverage Adds No Gain Over Static Hubness + Lexical Diversity**:
   - *Mechanism*: If X-CLIP's temporal-averaged 196-patch attention maps $a_i$ are too diffuse to localize distinct objects/actions, `SC-VRSS` / `VC-DPP` would collapse to `Static-Hubness` or `Lexical-MMR`.
   - *Observable Test*: Direct ablation `SC-VRSS (full)` vs `SC-VRSS (no patch coverage)` vs `Static-Hubness` on dev300/500K/FULL! Must beat `Static-Hubness` and `Orig-TopK` with paired bootstrap 95% CI excluding zero.
4. **Failure Condition F4 — `VV-ABG` Attention-Bias Instability or Zero Lift Over Frozen EVCap**:
   - *Mechanism*: Attenuating retrieved keys inside frozen Vicuna-7B might trigger degenerate repetition/truncation or fail to distinguish visually supported vs unsupported subwords from frozen embeddings alone.
   - *Observable Test*: Immediate 10K MSR-VTT retention gate (`delta_MSR_10K >= -0.15` CIDEr — zero catastrophic forgetting!) AND VideoUFO FULL lift (`delta_FULL >= +0.8` over frozen EVCap with identical `SC-VRSS` inputs). If `VV-ABG` degrades 10K MSR-VTT by `>0.3` or fails to improve FULL, **kill `VV-ABG` immediately** and retain pure retriever-only `SC-VRSS`!
