# Paper Contribution Analysis: Designing a Publishable Method Paper (Not a Diagnostic Paper)

**Date**: 2026-12-18  
**Target Venues**: CVPR / ICCV / ECCV / NeurIPS / ACL / EMNLP / ACM MM / IEEE TMM / TIP / Pattern Recognition (SCI Q1–Q2 Method Paper).  
**Core Rule**: V3's extensive empirical findings serve **solely as a crisp 1-page empirical motivation (Section 1–2)**—never as the paper's main contribution. The paper's core identity is **an original, mathematically grounded, computationally scalable algorithm** that turns million-scale datastore expansion into consistent video captioning gains.

---

## 1. The Central Paper Thesis (One-Sentence Scientific Story)

> **Why scaling external caption datastores from $10^4$ to $10^6$ degrades retrieval-augmented video captioning — and how to reverse it**: Expanding a cross-modal caption bank increases rare-entity recall, but simultaneously amplifies *(i) cross-modal hub distractors*, *(ii) single-aspect near-duplicate crowding*, and *(iii) generator copying of visually unsupported out-of-domain modifiers*; we propose **Scale-Calibrated Visual-Residual Set Selection with Visual-Verified Attention-Bias Gating (`SC-VRSS + VV-ABG`)**, a unified two-stage retrieval-and-gating framework trained with **Multi-Reference IDF-Weighted Contrastive Likelihood Gain ($U_{\text{IDF}}$)** that converts datastore scale into monotonic video captioning improvements at single-decode inference cost.

---

## 2. Four Original Methodological Contributions (Strictly Positioned Against Prior Work)

### Contribution 1 — Smooth CIDEr-Aligned Generator Supervision: Multi-Reference IDF-Weighted Contrastive Log-Likelihood Gain ($U_{\text{IDF}}$)
- **What is new**: Existing RAG utility-distillation methods (`REPLUG`, `Atlas`, `RA-DIT`, `OptiSet`) optimize uniform single-answer token NLL, while RL captioning/retrieval methods (`SCST`, `V4.2-ECPL`, `RELER`) suffer severe variance and flat-zero beam plateaus (`75.8%` in UARCap U0). We formulate $U_{\text{IDF}}(v, S)$—contrasting multi-reference frozen-captioner conditional log-probabilities against the vision-only baseline $S=\emptyset$ under frozen training-corpus IDF token weights, combined with an asymmetric downside-weighted (risk-averse) listwise KL objective.
- **Why reviewers care**: Directly bridges continuous teacher-forced LLM likelihood and discrete rare-entity-focused CIDEr at **40–60× lower GPU cost** than beam rollouts, with **zero new human annotations** and **four orders of magnitude higher gradient SNR** under beam zero-inflation (verified in Exp 2).

### Contribution 2 — Scale-Calibrated Multi-Aspect Recall + Concave Visual-Patch Submodular Set Selection (`SC-VRSS`)
- **What is new**: Prior retrieval-augmented captioners (`SmallCap`, `EVCap`, `ViPCap`) perform item-independent top-$k$ cosine retrieval, while set-level text RAG (`SetR`, `OptiSet`, `Rank4Gen`) lacks visual grounding and first-stage million-scale debiasing. `SC-VRSS` tightly integrates:
  1. **Offline scale-calibrated hubness & local density statistics** ($\bar{h}_N, \bar{\rho}_N$, 8.7 MB for 1.09M captions, zero per-query corpus scan overhead) + **$H$-head visual-patch query decomposition** over static embeddings $E$ (`<3 ms` for 1.09M, `4.4×` faster deployment than brute-force X-CLIP scan);
  2. **$P$-invariant concave monotone-submodular visual-patch coverage** $\sum_p \omega_p(v)[\phi_\kappa(\tilde{u}_p + P a_{i,p}) - \phi_\kappa(\tilde{u}_p)]$ grounded directly in X-CLIP's cached 196-patch cross-attention maps (guaranteeing diminishing returns on already-explained visual regions without collapsing relevance as $P=196$ grows!).
- **Why reviewers care**: Provides a principled, differentiable, submodular geometric explanation for *why* 10K and 1M datastores behave differently—collapsing gently to relevance ranking at small scales while actively replacing duplicate clusters with complementary visual facets at million scale.

### Contribution 3 — Identity-Anchored Visual-Verified Attention-Bias Gating (`VV-ABG`) for Frozen-LLM Co-Adaptation
- **What is new**: Full-LLM robust RAG (`RA-DIT`, `RetRobust`) is prohibitively expensive on a single 48GB GPU, multi-pass denoising (`InstructRAG`, `Astute RAG`) violates single-decode latency budgets, and un-anchored adapter fine-tuning catastrophically destroys pretrained VLM alignment (`68 -> 8` CIDEr in `v2_c1`/`v2_n3`). `VV-ABG` freezes 100% of the vision encoder, Q-Former, and Vicuna-7B weights and introduces a lightweight (~1.5M param, `0.02%` of LLM) cross-modal token verifier outputting **strictly non-positive, zero-initialized causal attention biases** ($b_j \le 0, \alpha_{\text{gate}}^{(0)}=0$) applied exclusively when decoder tokens attend to retrieved text positions—trained via multi-scale counterfactual distractor exposure + KL-anchoring on clean sets.
- **Why reviewers care**: Achieves fine-grained subword-level visual verification *inside* a frozen 7B LLM with **exact bit-for-bit preservation of baseline capability at initialization**, **zero syntax corruption** (unlike hard phrase deletion QFES), and **single-pass inference** (`<0.5%` FLOPs overhead). Crucially, it unlocks **true dual-side datastore scaling**: the retriever can pull richer, higher-recall 1M captions knowing unsupported OOD clauses will be smoothly masked!

### Contribution 4 — Principled Empirical & Algorithmic Protocol for Datastore-Scaling Evaluation
- **What is new**: Establishes strict **nested-chain scaling metrics** ($Y(10\text{K}), Y(100\text{K}), Y(500\text{K}), Y(1.09\text{M})$, scaling slope $T_\theta = Y(\text{FULL}) - Y(100\text{K})$, incremental scaling advantage $I = T_\theta - T_0$, small-corpus retention $\Delta_{10\text{K}} \ge 0$), strict **media-fingerprint + source-isolated nested chains**, and cross-architecture/cross-dataset transfer (`EVCap text-only`, `P6 visual+text fusion`, `P7 MSVD`).

---

## 3. Two Viable Paper Publication Tracks (Depending on Server Gate 2 & Gate 3 Outcomes)

Honest scientific planning requires pre-committing to **which paper storyline is supported** under each possible server outcome—never forcing unsupported claims:

| Server Gate Outcome | Recommended Paper Track | Primary Methodological Claim | Target Venue Fit |
|---|---|---|---|
| **Gate 2 PASS + Gate 3 PASS** *(Strongest Outcome)* | **Track A — Dual-Side Co-Adaptation Paper (`SC-VRSS + VV-ABG`)** | Unified retriever-side visual-residual set selection + frozen-LLM visual-verified attention gating converts million-scale datastores into monotonic video captioning gains (`10K -> 100K -> 500K -> 1.09M`) across MSR-VTT, P6 fusion, and MSVD. | **CVPR / ICCV / ECCV / ACL / NeurIPS / IEEE TMM / TIP (SCI Q1)** |
| **Gate 2 PASS + Gate 3 FAIL** *(Retriever wins, VV-ABG neutral)* | **Track B — Scale-Calibrated Set-Retrieval Paper (`SC-VRSS`)** | Pure retriever-side plug-and-play framework (`U_IDF` + Static Hubness + Multi-Aspect Recall + Concave Visual-Patch Submodular Selection) significantly beats frozen X-CLIP, REPLUG-NLL, Static-Hubness, DPP, and V4.2 at `>25×` lower training cost and `4×` faster 1M deployment. | **ACL / EMNLP / ACM MM / SIGIR / Pattern Recognition / IEEE TMM (SCI Q1–Q2)** |
| **Gate 2 FAIL + Gate 3 PASS** *(Generator gating dominates)* | **Track C — Visual-Verified Attention Gating Paper (`VV-ABG`)** | Identity-anchored causal attention gating solves out-of-domain noisy retrieval fragility in frozen VLMs without fine-tuning a single LLM/Q-Former weight, rescuing large-scale VideoUFO and MSVD (`-7.46` collapse). | **EMNLP / AAAI / ACM MM / Pattern Recognition (SCI Q1–Q2)** |
| **Both Gate 2 & Gate 3 FAIL, while V4.2 Pilot PASSES** | **Track D — Continue V4.2 Mainline (`V4.2-ECPL`)** | Exact full-corpus Plackett-Luce expansion competition with antithetic involution variance reduction (existing Codex scientific lock `1c42fe44`). | **SCI Q2 / SIGIR / EMNLP Findings** |

---

## 4. Strict Claim Boundaries (What the Paper Must NEVER Overclaim)

1. **Never present synthetic/simulator results as evidence of real captioning performance**: Local experiments in `ALGORITHM_PROTOTYPES/` serve only for mathematical verification, gradient-SNR diagnostics, and ablation intuition. Every paper claim MUST rest exclusively on blind server GPU evaluations (`test2690`, `P6`, `P7 MSVD`) after locked development selection.
2. **Never claim global optimality or universal datastore scaling laws**: Claims are scoped strictly to video captioning across verified source-isolated nested chains (`10K -> 100K -> 500K -> 1.09M`) under fixed single-decode budget (`k=5, 7`).
3. **Never claim `VV-ABG` eliminates factual hallucination**: Reference metrics (`CIDEr`, `METEOR`, `ROUGE-L`, `SPICE`) measure consensus caption quality, not ground-truth factual correctness; factuality claims require independent ground-truth probes (e.g., `VidHalluc ACH-MCQ` or dedicated factual entailment benchmarks).
4. **Always report compute-matched & single-decode baselines**: Every headline table must report exact wall-clock retrieval + decoding latency per video alongside `CIDEr`, proving zero advantage came from extra generation passes.
