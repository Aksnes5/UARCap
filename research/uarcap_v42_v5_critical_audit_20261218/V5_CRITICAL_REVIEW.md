# V5 Critical Scientific & Implementation Review (`U-IDF`, `SC-VRSS`, `VV-ABG`)

> **Reviewed Artifacts**:
> - V5 Open-Research Design (`df6abf9a`): `research/uarcap_next_research_open_20261218/` (`RECOMMENDED_METHOD_SPEC.md`, `LOCAL_EXPERIMENT_RESULTS.md`, `LITERATURE_SURVEY.md`)
> - V5 PyTorch & Execution-Chain Code (`be12c083`): `research/uarcap_next_gen_pytorch/src/uarcap_next_gen/` (`u_idf_scorer.py`, `sc_vrss_torch.py`, `vv_abg_torch.py`, `gate2_runner.py`, `gate3_runner.py`, `gates_runner.py`)
> - Production EVCap reference (`29ec97de`): `evcap_external/models/old/evcap_fix_video_llama_xclip_msrvtt_smallcap_quality.py`, `evcap_external/search.py`
> - Executable Defect Proofs & Fixes: `ALGORITHM_PROTOTYPES/v5_defect_proofs_and_fixes.py` + `ALGORITHM_PROTOTYPES/results/critical_audit_results.json`.

---

## Executive Verdict on V5

V5 asks a much richer systems question than V4.2 — *how to retrieve complementary multi-aspect caption sets over 1.09M candidates at low GPU cost* — and its execution-chain gating discipline (`Gate 0 → Gate 1 → Gate 2 → Gate 3`) is structurally sound.

**HOWEVER, deep line-by-line code inspection and real `LlamaForCausalLM` testing uncovered FOUR genuine scientific/implementation validity defects (`V5-S1`, `V5-S2`, `V5-S3`, `V5-M1`) PLUS three major research/novelty vulnerabilities that MUST be fixed BEFORE V5 runs on the A6000 server:**

| ID | Severity | Affected V5 Component & Stages | Exact Root Cause (Verified in `be12c083`) | Quantified Proof (`critical_audit_results.json`) |
|---|---|---|---|---|
| **`V5-S1`** | **HIGH (Blocking Validity)** | `EVCapPromptBuilder.build` (`u_idf_scorer.py:L229-L253`) — affects **ALL Gates 0, 1, 2, 3** | Tokenizes `p_after_head`, each `"\n" + cap`, and `p_after_tail` in **separate** `tokenizer()` calls instead of one concatenated `p_after` string like real `EVCap.prompt_wrap:L227-L234`. Under Vicuna's SentencePiece (`add_dummy_prefix=True`, ID `29871`), every fragment injects a spurious `▁` token! | `prod_after_len = 55` vs `v5_after_len = 61` (**`+6` spurious `▁` tokens** injected for `k=5`; `v5_matches_production_evcap = False`). Fixed single-string builder + cumulative prefix boundary recovery matches production **bit-for-bit** (`True`). |
| **`V5-S2`** | **HIGH (Blocking Validity)** | `VVABGAttentionContext` (`vv_abg_torch.py:L318-L321`) — affects **Gate 3 (`VV-ABG`)** | Gates attention bias strictly at `q_abs >= prompt_len - 1`, leaving the **6 prompt suffix tokens** (`"."`, `"\n"`, `"This"`, `"video"`, `"shows"`) **100% ungated** to attend to suppressed retrieved captions at layer 0 and relay them into generated tokens at layers `1..31` (**2-hop attention relay bypass**)! | On real 3-layer `LlamaForCausalLM`, even under extreme `b_j = -1000.0` suppression on ALL retrieved tokens, V5 still leaks **`25.32%`** of raw ungated logit difference (`0.01897 / 0.074922`). Fixed `q_abs >= ret_end` reduces leak to **`0.0` exact** while keeping `TF vs KV max_diff = 1.19e-7`! |
| **`V5-S3`** | **MEDIUM–HIGH (Scientific Bias)** | `TrainingCorpusIDF` + `u_idf_scorer.py:L122-L123, L374, L451-L452` + `gate3_runner.py:L343-L348` — affects **Gate 0 & Gate 3** | (a) Omits EVCap's true stop token `end_sym="\n"` in both `U-IDF` reference scoring and `Gate 3` CE training (echoing the exact V2 `C1/N3` stop-token mismatch identified in `TRAINING_COLLAPSE_AUDIT.md`!); (b) Divides numerator $\sum_W w_W \log P(W)$ by **subword-multiplied** denominator $\sum_W m_W w_W$ instead of $\sum_W w_W$, shrinking multi-subword rare entity gains by $\sim 0.5\times$; (c) Missing exact zero-init hook short-circuit (FP16 SDPA kernel drift risk) and `vv-abg-compat-check` tests `llama.generate()` instead of production `evcap_external/search.py:beam_search` (which uses **no KV-cache**!). | 2-subword rare entity (`volleyball`) suffers **`0.5238x` signal shrinkage** (`1.56617 -> 0.82037`) relative to identical 1-subword rare entity (`camel`). Fixed word-level chain rule restores exact invariance (`1.56617 == 1.56617`), and zero-cost `H_risk` catches hallucination hijackers (`H_risk = 0.8086`, `U-SMI = -5.563` vs `+1.566`). |
| **`V5-M1`** | **MEDIUM (Paper Math Error)** | `SC-VRSS` (`RECOMMENDED_METHOD_SPEC.md` & `sc_vrss_torch.py`) — affects **Paper Theorem Claims** | Claims `SC-VRSS` is a monotone submodular maximization with $(1 - 1/e)$ guarantee, **BUT** the greedy redundancy term $-w_{\text{red}} \max_{j \in S_{t-1}} z_i^\top z_j$ is **path-dependent** (violates the discrete curl-free condition — it is NOT the marginal gain of ANY set function $F(S)$!) and negative linear terms violate monotonicity! | Exact 3-element counterexample: `order(a,b,c) = -1.7` vs `order(b,c,a) = -1.1` (**path-dependence gap = `0.60`**; `is_valid_set_function = False`). |

---

## Component A: Independent Critical Review of `U-IDF` (Generative Utility Proxy)

### A.1 Theoretical & Empirical Gap Between IDF-Weighted Likelihood and True Caption Quality (CIDEr / Factuality / Coverage)
- **What `U-IDF` actually measures**:
  $$\widehat{U}_{\text{IDF}}(v, S) = \frac{1}{R}\sum_{r=1}^{R}\left[\frac{\sum_{t} w_{\text{IDF}}(y_{r,t}) \log P(y_{r,t} \mid V, S, y_{r,<t})}{\sum_t w_{\text{IDF}}(y_{r,t})} - \frac{\sum_{t} w_{\text{IDF}}(y_{r,t}) \log P(y_{r,t} \mid V, \emptyset, y_{r,<t})}{\sum_t w_{\text{IDF}}(y_{r,t})}\right].$$
- **Three structural gaps vs. real 5-beam CIDEr and factual visual grounding**:
  1. **Teacher-Forcing Exposure Bias (Hallucination Blindness)**: Teacher forcing evaluates $\log P(y_{r,t} \mid V, S, y_{r,<t})$ ONLY at ground-truth reference tokens $y_{r,t}$. Suppose retrieved caption $S$ contains an intrusive false entity *"robotic arm in a laboratory"*. Under teacher forcing, because the prefix is clamped to the reference *"a small robot climbs a wall"*, the probability mass stolen by `"robotic"` or `"laboratory"` at step $t$ only lowers $\log P(\text{"robot"})$ slightly if `"robot"` still holds $0.30$ probability — whereas in **free 5-beam decoding**, once `"robotic"` beats `"robot"` at $t=2$ (`0.42 > 0.30`), the beam irreversibly locks into *"a robotic arm in a laboratory"*! Thus **pure teacher-forcing likelihood systematically underestimates beam-hijacking distractors!**
  2. **Smoothness vs. Discrete Rank Switching**: A candidate $S$ that mildly boosts probability on 15 references by $+0.05$ nats without changing the argmax beam gets positive `U-IDF` even though $\Delta\text{CIDEr} = 0.0$ (consistent with U0's real 75.83% identical-output rate!). Conversely, a candidate that flips ONE critical high-IDF noun (`alpaca -> camel`) jumps CIDEr by $+40$ points!
  3. **No Explicit Visual Coverage Check**: If all 20 MSR-VTT references mention the salient foreground object (`man`), a caption reinforcing `man` scores well even if it misses a visually obvious background action/entity, unless references themselves vary across aspects (which MSR-VTT's 20 references partially provide — a genuine strength of averaging all 20 refs!).

### A.2 Are Strong Proxy Baselines (`Unweighted NLL`, `Contrastive NLL`, `IDF NLL`) Adequate?
- V5's `Gate 0` (`gates_runner.py`) already plans to test `Unweighted Contrastive NLL` and `Raw Non-Contrastive IDF NLL` against `Contrastive U-IDF` — this is good, **BUT** it misses TWO essential comparisons:
  1. **Word-Level Chain-Rule `U-IDF+` (with EOS `"\n"`)** vs. V5's subword-denominator-distorted `U-IDF`.
  2. **`U-SMI` (Adding Zero-Cost Hallucination-Intrusion Risk $H_{\text{risk}}$)** reading the probability shift onto unsupported retrieved tokens $V_{\text{ret}}(S) \setminus V_{\text{ref}}(v)$ from the **already-computed `[L, V]` logits** (zero extra forward passes!):
     $$H_{\text{risk}}(v, S) = \frac{1}{R}\sum_{r=1}^R \frac{1}{L_r}\sum_{t=1}^{L_r} \sum_{u \in V_{\text{ret}}(S) \setminus V_{\text{ref}}(v)} \max\!\Big(0,\; P(u \mid V, S, y_{r,<t}) - P(u \mid V, \emptyset, y_{r,<t})\Big).$$
     In our executable test (`exp2c`), `H_risk` immediately catches a hijacking distractor (`H_risk = 0.8086`, shifting score from mild positive/near-zero to `U-SMI = -5.563` vs. clean `+1.566`).

### A.3 Length Bias, Subword-Weight Distortion & Missing Stop-Token (`Defect V5-S3`)
- **Subword-Weight Distortion (Verified in `u_idf_scorer.py:L122-L123, L451-L452`)**:
  Each subword $s_{W,1}, \dots, s_{W,m_W}$ of word $W$ is assigned `weights[i] = w_W`. While the numerator correctly sums $\sum_W w_W \sum_k \log P(s_{W,k}) = \sum_W w_W \log P(W)$ by the chain rule, the **denominator** sums $\sum_W m_W w_W$ instead of $\sum_W w_W$!
  - **Consequence**: Rare visual nouns that Llama SentencePiece splits into 2–3 subwords (`volleyball`, `skateboarder`, `trampoline`, `microscope`) inflate their own denominator by $2\text{--}3\times$, shrinking the normalized gain of the entire reference (`0.5238x` in our 2-subword proof `exp2c`) compared to a 1-subword rare word (`camel`) with identical probability improvement!
  - **Minimal Fix**: Group token indices by parent word and divide by $\sum_W w_W$ (word-level chain-rule normalization).
- **Reference Length Bias**: Per-reference normalization (`w_sum`) removes raw length inflation across the 20 references, **provided** stop token `"\n"` is included; without `"\n"`, overly verbose prompts that shift probability away from stopping are never penalized.
- **Missing `end_sym="\n"` (`u_idf_scorer.py:L374` & `gate3_runner.py:L344`)**: Production EVCap trains with `text = [t + "\n"]` (`end_sym = "\n"`). Omitting `"\n"` directly repeats the #1 root cause of V2 `C1/N3` generation collapse documented in `TRAINING_COLLAPSE_AUDIT.md`!

### A.4 Risk-Averse Penalty & Novelty Assessment
- **Risk-averse asymmetric penalty** ($\Phi_\lambda(u) = u$ if $u \ge 0$ else $\lambda_{\text{risk}} u$, $\lambda_{\text{risk}} > 1$): Conceptually well-motivated by our V3 symmetric gain-loss cancellation (`+5.04` vs `-3.90` at 10K→500K), because false-positive distractors cost more than neutral omissions. **However**, applying asymmetric weighting on an *uncalibrated* scalar proxy can over-conservatively push retrieval back toward empty/safe generic captions; **explicit intrusion penalty $H_{\text{risk}}$** is strictly more targeted because it penalizes *unsupported token intrusion* rather than any negative fluctuation.
- **Novelty Reality Check**: As audited in `NOVELTY_LITERATURE_AUDIT.md`, contrastive empty-retrieval likelihood gain is ALREADY published in **GainRAG (ACL 2025)** and frozen-LM likelihood distillation in **REPLUG (NAACL 2024)**. Position fixed `U-SMI` as a **clean, calibrated training signal**, NOT as a primary paper novelty claim!

---

## Component B: Independent Critical Review of `SC-VRSS` (Multi-Aspect Visual Retrieval & Set Selection)

### B.1 Do Frozen X-CLIP Visual Patches (`I: [196, 512]`) Actually Encode Distinct Retrievable Objects/Actions/Scenes?
- **Partially, with a critical calibration caveat!**
- X-CLIP's ViT-B/16 spatial patches (averaged temporally across 16 frames into `I: [196, 512]`, `14 × 14` grid) DO retain coarse spatial localization (foreground objects vs. background scenes — well known from CLIP dense-feature literature such as MaskCLIP / DenseCLIP / ClearCLIP).
- **TWO crucial limitations in V5's use of `I`**:
  1. **Temporal Averaging Blurs Motion/Actions**: `I` (`[196, 512]`) is temporally pooled across the 16 frames (`RETRIEVAL_ASSET_IDENTITY.json`), so fast **actions** (jumping, throwing, climbing) are blurred across spatial grid cells while static objects/backgrounds remain sharper.
  2. **Cross-Modal Norm/Scale Gap**: X-CLIP was trained with global pooled video-text loss (`q_v^\top e_i`), NOT patch-to-text contrastive loss (unlike ColPali, ICLR 2025). Raw patch-text inner products `I_p^\top e_i` have lower signal-to-noise ratio and poorly calibrated scale relative to `q_v^\top e_i`.

### B.2 Are Multi-Head Queries (`H=4`) Learning Visual-Aspect Specialization or Repeating Queries?
- **Look directly at `sc_vrss_torch.py:L296-L302`**:
  ```python
  reg_bias = torch.zeros((self.n_heads, P), dtype=torch.float32, device=I_u.device)
  for h in range(self.n_heads):
      st = (h * P) // self.n_heads
      ed = ((h + 1) * P) // self.n_heads
      reg_bias[h, st:ed] = 1.0
  ```
  - **Critical Flaw 1 (Horizontal-Stripe Prior)**: Splitting `P = 196` (`14×14` row-major patches) into 4 contiguous slices `[0:49], [49:98], [98:147], [147:196]` is literally **4 horizontal image bands** (top quarter, upper-mid, lower-mid, bottom quarter)! Visual objects/actions do NOT neatly live in fixed horizontal strips!
  - **Critical Flaw 2 (Missing Orthogonality Regularizer & Missing Corpus-Wide Hard Negatives in `gate2_runner.py`)**: Even though `RECOMMENDED_METHOD_SPEC.md` discusses head diversity / orthogonality, `gate2_runner.py` trains `MultiAspectQueryAdapterTorch` **without** enforcing head orthogonality AND only over the narrow Stage-1 candidate pool — making head collapse onto redundant copies of `q_v` highly probable!

### B.3 Can Static Hubness Calibration (`QB-Norm`) Hurt High-Value General Captions?
- **YES — real risk on common visual actions!**
- Standardizing $z(q, i) = (s(q, i) - \mu_{\mathcal{C}}(i)) / \sigma_{\mathcal{C}}(i)$ over reference queries $Q_{\text{ref}}$ aggressively downweights captions that have high mean similarity across many videos (e.g., *"a man is talking to the camera"*, *"people playing sports outdoors"*).
- For generic MSR-VTT clips (e.g., `video7012` psychology interview where references literally say *"a man is talking"*), static hubness penalization can **suppress accurate high-frequency ground-truth captions**!
- **Fix**: Never apply static hard Z-score subtraction blindly; make hubness suppression a **learned non-negative weight $\lambda_{\text{hub}}(\theta) \ge 0$** calibrated directly against downstream generation utility `U-SMI` (and benchmarked against standalone `QB-Norm` as a baseline!).

### B.4 Does Stage-1 Screening (`M=128`) Re-Introduce a Recall Bottleneck?
- **YES!** If all 4 stripe heads collapse near `q_v` (or if an important secondary visual object occupies a small cluster of patches diluted inside a 49-patch horizontal stripe), Stage-1 top-128 union over the 4 stripe heads will **never retrieve the deep rare-entity caption** from the 1.09M corpus!
- By contrast, our proposed **`SC-VRR`** can either run **exact chunked streaming over all 1.09M candidates** (zero Stage-1 bottleneck!) OR form Stage-1 candidates from **unexplained visual patch residuals** at steps $t=1\dots K$, actively pulling deep rare captions out of rank 500–5,000!

### B.5 Exact Mathematical Failure of V5's "Monotone Submodular" Claim (`Defect V5-M1`)
- V5's specification claims `SC-VRSS`'s greedy objective enjoys a $(1 - 1/e)$ monotone submodular approximation guarantee.
- **This is mathematically FALSE for THREE independent reasons**:
  1. **Path Dependence (Not Even a Set Function!)**: V5 defines the greedy step score as:
     $$\Delta_{\text{V5}}(i \mid S_{t-1}) = w_{\text{rel}} r_i + w_{\text{cov}} \Delta_{\text{cov}}(i \mid S_{t-1}) - w_{\text{red}} \max_{j \in S_{t-1}} z_i^\top z_j.$$
     For any valid set function $F(S)$, the sum of marginal gains along ANY ordering of $\{a, b, c\}$ MUST equal $F(\{a, b, c\}) - F(\emptyset)$ (path independence / discrete curl-free condition). Look at our exact counterexample (`exp2d`, `sim = [[1, 0.9, 0.8], [0.9, 1, 0.2], [0.8, 0.2, 1]]`, $w_{\text{red}}=1$):
     - Adding in order $(a, b, c)$: $0 - 0.9 - \max(0.8, 0.2) = \mathbf{-1.70}$.
     - Adding in order $(b, c, a)$: $0 - 0.2 - \max(0.9, 0.8) = \mathbf{-1.10}$.
     - **Gap = `0.60 ≠ 0`!** Therefore **NO set function $F(S)$ exists whose marginal gain equals $\Delta_{\text{V5}}(i \mid S)$!** Calling it "monotone submodular with $(1-1/e)$ guarantee" will trigger an **instant mathematical rejection** from any NeurIPS/ICLR/ICML/SIGIR reviewer!
  2. **Non-Monotonicity**: Even if you replaced $-\max_{j \in S_{t-1}} z_i^\top z_j$ with a valid symmetric repulsion $-\sum_{i<j \in S} z_i^\top z_j$, adding a redundant element yields a **negative** marginal gain ($\Delta < 0$), violating monotonicity (so Nemhauser-Wolsey's $1 - 1/e$ theorem does NOT apply!).
  3. **Negative Relevance / Hubness Terms**: Z-scored relevance $z(q, i)$ can be negative, again violating non-negativity/monotonicity.

### B.6 Why Did `w_cov -> 0` Happen in V5's Local Simulation — and What Should Replace It?
- In `df6abf9a:LOCAL_EXPERIMENT_RESULTS.md`, the visual coverage weight `w_cov` shrank to `~0.0` during optimization!
- **Root Cause Analysis**:
  1. V5 computes `cov` via raw **static text-vs-patch** inner products $\max_j I_p^\top e_j$ added linearly on top of an already-high-variance relevance score $r_i$ and strong redundancy penalty $-w_{\text{red}} \max_j z_i^\top z_j$.
  2. Because V5's Stage-1 candidate pool ALREADY filtered candidates via global/stripe similarity, most top-128 candidates had similar raw patch-max magnitudes (`I_p^\top e_j`), making $\Delta_{\text{cov}}$ noisy and colinear with $r_i$ and `-red` — so SGD naturally pushed `w_cov -> 0` to reduce loss variance!
  3. **True Solution (`SC-VRR` with `UR-MaxSim` — Unexplained-Patch Residual Discovery)**:
     - Instead of bolting an additive static `cov` heuristic onto a fixed global query, maintain an explicit **unexplained visual patch residual** $u_p^{(t)} = 1 - \sigma(\gamma \max_{j \in S_{<t}} \langle \hat{I}_p, \hat{e}_j \rangle - \beta)$ at each step $t=1\dots K$, and let step $t \ge 1$ dynamically shift weight $\alpha_t \in [0, 1]$ from global anchor $q_v$ onto **Unexplained-Patch Residual MaxSim**:
       $$\text{UR-MaxSim}(i; v, u^{(t)}) = \frac{1}{\beta}\left[\log\sum_{p=1}^P u_p^{(t)} e^{\beta \langle \hat{I}_{v,p}, \hat{e}_i \rangle} - \log\sum_{p=1}^P u_p^{(t)}\right].$$
     - This is **completely honest mathematically** (a differentiable sequential policy $\pi_\theta(c_t \mid v, c_{<t})$, ZERO false submodularity claims!), requires **zero 4-stripe heuristics**, avoids destructive averaging of multiple unexplained aspects, and directly uses frozen X-CLIP's patch space to hunt down **visually ungrounded secondary/rare facts**!

---

## Component C: Independent Critical Review of `VV-ABG` (Visual-Verified Attention Bias Gate)

### C.1 Does `VV-ABG` Perform Genuine Visual Verification or Blanket Suppression of Retrieved Text?
- **Severe Risk of Blanket Suppression + Overfitting!**
- Count the exact trainable parameters of `VisualVerifiedAttentionBiasGateTorch` (`vv_abg_torch.py:L55-L95`, Vicuna `H=4096, d_proj=128, L=32`):
  - `W_v: Linear(4096, 128)` = `524,288` params
  - `W_t: Linear(4096, 128)` = `524,288` params
  - `gate_mlp: 128->64->1` + spans + `layer_scales` = `~50K` params
  - **Total = `~1.10M` trainable parameters trained on ONLY `512` independent video sources (`2,148` parameters per source!)**.
- In our controlled unseen-entity stress test (`exp3`, `generator_gate_overfitting_stress`), an analogous high-parameter visual/token projection gate (`4,161` params on `64` sources) achieved **`1.000` train accuracy** and collapsed to **`0.465` unseen-entity accuracy** (identical to random chance / 1-param `Uniform-Ret-Bias`!), whereas our **~162-param `IA-VBG`** (using 6 scale-invariant intrinsic visual-attention features) achieved **`1.000` unseen-entity accuracy** and dropped sharply by **`-0.370`** (`1.000 -> 0.630`) when visual attention features were swapped across videos!
- **Mandatory Control Missing in V5**: V5 Gate 3 has **NO 1-parameter `Uniform-Ret-Bias` control** ($b_j \equiv -\alpha$) and **NO Visual-Token Swap ablation**! Without these two controls, a reviewer can legitimately claim *"VV-ABG just learned a constant negative bias to ignore VideoUFO captions uniformly!"*

### C.2 Indirect Error Propagation Through Ungated Prompt Tokens (`Defect V5-S2` — PROVEN!)
- **Line-level proof (`vv_abg_torch.py:L318-L321`)**:
  ```python
  q_abs = torch.arange(past_len, past_len + q_len, device=dev)
  gen_q_mask = q_abs >= (self.prompt_len - 1)
  ```
- In EVCap's prompt template (`<Video><VideoHere></Video> \nSimilar videos show \n{caps}.\nThis video shows\n`), there are **6 suffix tokens** (`"."`, `"\n"`, `"This"`, `"video"`, `"shows"`, `"\n"`) strictly AFTER the retrieved captions (`ret_end`) and BEFORE `prompt_len - 1`!
- Because `VV-ABG` leaves all 6 suffix tokens ungated (`bias = 0`), Layer 0 copies hallucinated entities from retrieved captions into the residual states of `"This"`, `"video"`, `"shows"`, and Layers `1..31` copy them freely into generated caption tokens (`q_abs >= prompt_len - 1`) — completely bypassing `VV-ABG`!
- **Real `LlamaForCausalLM` measurement (`exp2b`)**: Even with extreme suppression `b_j = -1000.0` on ALL retrieved tokens, V5's buggy `q_abs >= prompt_len - 1` boundary still leaks **`25.32%`** of the raw ungated logit difference (`0.01897 / 0.074922`)!
- **Exact Fix (`FixedVVABGAttentionContext`)**: Set `gate_start_pos = ret_end` (first token immediately after the last retrieved caption). Retrieved captions STILL self-encode cleanly (`q_abs < ret_end` ungated), suffix + generated tokens (`q_abs >= ret_end`) are uniformly gated so **2-hop suffix leakage drops to exact `0.0`**, AND Teacher-Forcing vs. KV-Cache parity remains exact (`max_diff = 1.19e-7`)!

### C.3 Zero-Init Production Beam-Search Parity & Interface Checks
- **Two subtle production gaps in `be12c083`**:
  1. `vv_abg_torch.py` attaches its pre-hook even when `alpha == 0` and casts/constructs a 4D float attention mask, which on GPU PyTorch SDPA (`FP16`) can force a switch from FlashAttention/Memory-Efficient SDPA to the Math SDPA kernel, causing non-zero FP16 drift (`~1e-3` logits -> occasional beam flip!). **Fix**: Exact short-circuit `return None` when `not requires_grad` and `token_bias.abs().max() == 0.0` (verified `0.0` exact bit diff in `test_ia_vbg_real_llama_zero_init_tf_kv_parity_and_grad`).
  2. `vv-abg-compat-check` (`gate3_runner.py` / `gates_runner.py`) validates compatibility against HuggingFace `llama.generate()`, **NOT** production `evcap_external/search.py:beam_search`! Remember: `evcap_external/search.py:L192-303` does **NOT** use KV-cache at all — it passes the full concatenated `inputs_embeds` of shape `[B=5, prompt_len + step, 4096]` at every step `0..31`! We MUST verify `VV-ABG`/`IA-VBG` directly with production `search.py:beam_search` (`B_eff = 5`, `past_len = 0`, growing `q_len = prompt_len + step`).

### C.4 Is a Generator-Side Module Even Necessary, or Is a Pure Retriever Sufficient?
- **Strong Scientific Verdict: Retriever-First! Generator-side gating is SECONDARY and OPTIONAL.**
  1. **Causal Root of Scaling Degradation**: Scaling from 10K → 1.09M does **NOT** change the generator — it changes the **5 captions entering the prompt**! When the retriever selects clean, visually complementary captions from 1.09M (like *"camel"* in video7361), frozen EVCap ALREADY produces better captions with **zero generator modification**!
  2. **Compute & Complexity Burden**: `VV-ABG` requires training backprop through 32 layers of 7B Vicuna (high VRAM, gradient checkpointing, risk of catastrophic forgetting/suppression, and crowded literature overlap with PAI/OPERA/AdaCAD).
  3. **Clean Gating Rule**: Only add a generator-side module (**`IA-VBG`, ~162 params**, NOT 1.10M-param `VV-ABG`!) if and only if:
     - Our pure retriever (`SC-VRR`) STILL leaves residual visual-conflict hallucinations on dev, **AND**
     - `IA-VBG` strictly beats **BOTH** the 1-param `Uniform-Ret-Bias` control **AND** training-free `Vis-AdaCAD` logit-contrastive baseline, **AND** degrades cleanly under the Visual-Swap test!
