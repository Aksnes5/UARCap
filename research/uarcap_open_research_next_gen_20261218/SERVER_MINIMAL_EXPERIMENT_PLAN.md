# Server Minimal Discriminating GPU Experiment Plan (Single RTX A6000 48 GiB)

**Date**: 2026-12-18  
**Hardware Constraint**: Single NVIDIA RTX A6000 (48 GiB VRAM; hard safe limit `42.0 GiB`).  
**Compliance Constraints**:
- Strictly **ZERO** interference with currently running V4.2 CPU isolation or V4.2 frozen pilot (`1c42fe44`).
- Strictly **ZERO** training, hyperparameter tuning, or method selection on MSR-VTT `test2690` / `test2990` or unopened external test sets.
- All development decisions occur strictly on **source-isolated compliant MSR-VTT training/dev splits** (`video0..video6512` split strictly by `source_id`, plus `dev300` ONLY for frozen checkpoint confirmation — NEVER for iterative tuning!).
- Zero new human annotations; reuse existing verified assets (`992a6f90`: `X-CLIP k600_16_16.pth`, cached `q`, `I`, `E [1.09M, 512]`, frozen `EVCap` + `Vicuna-7B-v1.3` + `Q-Former` caches).

---

## 1. Core Philosophy: Kill Fast Before Spending Big Compute

> **BUDGET & PROTOCOL RECONCILIATION NOTICE (2026-12-18)**: The `5.50 GPU-hour` figure below was an early single-point analytical draft and is **SUPERSEDED** by the revised Low/Mid/High compute/VRAM/disk envelope in `research/uarcap_next_gen_pytorch/REVISED_COMPUTE_BUDGET.md` (`Gate 0+1 = 0.62–1.99h`, `Gate 0–3 total = 3.44–10.20h` depending on measured A6000 per-op timings). Authoritative gate thresholds and split rules are locked in `research/uarcap_next_gen_pytorch/configs/PROTOCOL_LOCK_GATES.json`.

Instead of committing 20–100+ A6000 hours blindly to full training, we decompose validation into **four sequential, low-cost discriminating gates** (starting with **Gate 0 + Gate 1 ONLY** before any training authorization!). Every gate has an explicit, falsifiable **PASS / PIVOT / KILL** decision rule.

```
[Gate 0: 0.5h] U_IDF vs 5-Beam CIDEr Alignment Audit
      ├── FAIL (rho < 0.20 or <= raw X-CLIP) --> PIVOT to Low-Budget Beam Set-DPO
      ▼ PASS
[Gate 1: 0.5h] Stage-1 Multi-Aspect + Static Hubness Recall & Oracle Ceiling (100K/500K/FULL)
      ├── FAIL (C_128 oracle < X-CLIP top-128) --> Widen M=512 or keep exact X-CLIP top-128
      ▼ PASS
[Gate 2: 2.0h] Retriever-Only Shootout: SC-VRSS vs VC-DPP vs REPLUG-NLL vs Static-Hubness vs Orig (512 train src -> held-out dev, 10K/100K/500K/FULL)
      ├── FAIL (no retriever beats Orig+StaticHub on 500K/FULL) --> STOP pure-retriever expansion; inspect Gate 3
      ▼ PASS
[Gate 3: 2.5h] Dual-Side VV-ABG Stability & Scaling Gate (10K Retention + 500K/FULL Lift, 1× decode)
      ├── FAIL (10K drop > 0.25 or FULL gain < +0.6 over frozen EVCap) --> KILL VV-ABG; ship Retriever-Only SC-VRSS
      ▼ PASS
[Authorization Gate] Present complete dev-split evidence to approve full 3,000-source training + blind test2690/P6/P7 MSVD evaluation!
```

---

## 2. Detailed Gate-by-Gate Protocol & Exact GPU Budget

### Gate 0 — Surrogate Alignment Gate: Does $U_{\text{IDF}}$ Predict Real 5-Beam CIDEr? (`~0.50 GPU hours`)
- **Scientific Question**: Does our smooth 20-reference IDF-weighted contrastive log-likelihood gain $U_{\text{IDF}}(v, S)$ accurately predict real frozen-EVCap 5-beam CIDEr shifts on real MSR-VTT/VideoUFO prompts, and does it strictly beat uniform NLL (`REPLUG/OptiSet`) and raw X-CLIP similarity?
- **Exact Procedure**:
  1. Reuse **exact cached prompts & real 5-beam CIDEr outcomes** from compliant training-split `U0` videos (`n = 512` unique training sources; specifically include BOTH `in_db` and `cross_db` VideoUFO sets, plus `500` pairs across `10K / 100K / 500K` nested sets).
  2. Run frozen EVCap (`torch.no_grad()`, FP16) with shared prompt KV-cache over all 20 official training references to score $U_{\text{IDF}}(v, S)$ and uniform $U_{\text{NLL}}(v, S)$ (`~2,500` prompts × `0.035 s` ≈ `90 s` GPU time + zero-retrieval baselines `~20 s`).
  3. Also evaluate `128` compliant held-out dev videos × `8` diverse candidate sets each (`1,024` real 5-beam decodes ≈ `0.33 h`) so correlation is tested on **full-set shifts** (not just single-slot swaps!).
- **Primary Metrics**:
  - Within-video Spearman $\rho(U_{\text{IDF}}, \text{CIDEr}_{5\text{-beam}})$ vs $\rho(U_{\text{NLL}}, \text{CIDEr})$ vs $\rho(s_{\text{XCLIP}}, \text{CIDEr})$;
  - Top-1 oracle-by-surrogate CIDEr gain on the 128 dev videos (`Select argmax U_IDF` vs `Orig-TopK` vs `Select argmax U_NLL`).
- **Hard Decision Rule**:
  - **PASS**: $\rho(U_{\text{IDF}}, \text{CIDEr}) \ge 0.25$, strictly exceeds both raw X-CLIP and uniform $U_{\text{NLL}}$, AND top-1 selection by $U_{\text{IDF}}$ yields positive CIDEr gain ($\ge +0.8$) on the 128 dev videos.
  - **PIVOT**: If $\rho \in [0.10, 0.25)$, enable the **Optional 256-video Beam Set-DPO Polish** (`+0.33 h`) after `U_IDF` pretraining.
  - **KILL $U_{\text{IDF}}$**: If $\rho < 0.10$ or top-1 $U_{\text{IDF}}$ hurts CIDEr $\implies$ abandon $U_{\text{IDF}}$ immediately and evaluate pure low-budget beam Set-DPO / V4.2!
- **Peak VRAM**: `~19.5 GiB` (well below 42 GiB).

### Gate 1 — Stage-0/Stage-1 Corpus Hubness & Deep Multi-Aspect Recall Gate (`~0.50 GPU hours`)
- **Scientific Question**: Can offline hubness/density calibration + $H=4$ multi-aspect static-$E$ recall (`<5 ms/video`) construct a `M=128` pool on 1.09M VideoUFO whose **achievable $U_{\text{IDF}}$ & rare-word coverage ceiling** matches or exceeds brute-force full-corpus X-CLIP top-128 while slashing retrieval latency by `>4×`?
- **Exact Procedure**:
  1. Precompute static hubness $\bar{h}_N$ (against `2,048` compliant training queries) and local density $\bar{\rho}_N$ (against `8,192` corpus anchors) for `10K MSR-VTT`, `100K`, `500K`, and `1.09M FULL` (`~2 min` total on A6000!).
  2. Compare three candidate pools of size `M=128` on 256 compliant dev videos at `500K` and `FULL`:
     - (a) Exact full-corpus X-CLIP top-128 (`baseline ceiling`);
     - (b) Static-Hubness-debiased single-query top-128;
     - (c) Multi-Aspect ($H=4$ patch-clustered visual queries) + Hubness-debiased union pool (`Stage-1 SC-VRSS`).
  3. Score candidate $U_{\text{IDF}}$ oracle ceiling & rare-reference-noun recall in each pool (`~0.35 h`).
- **Hard Decision Rule**:
  - **PASS**: Multi-Aspect Stage-1 pool achieves $\ge 98\%$ of exact full-corpus X-CLIP top-128's $U_{\text{IDF}}$ ceiling (or strictly exceeds it via deeper secondary-aspect recall!) at `>100×` faster candidate generation.
  - **FALLBACK**: If exact full-corpus X-CLIP top-128 beats Multi-Aspect Stage-1 by `>0.03` $U_{\text{IDF}}$, retain `Stage-1 Multi-Aspect` with widened $M=256$ OR fuse exact X-CLIP top-64 + Multi-Aspect deep-64 (testing both!).

### Gate 2 — Retriever-Only Discriminating Shootout (`~2.00 GPU hours`)
- **Scientific Question**: Under strictly matched 512 training sources (zero test leakage, 1× 5-beam decode at deployment), do `SC-VRSS` (Cand #1) and/or calibrated `VC-DPP` (Cand #3) outperform **ALL FOUR** strong retriever baselines (`Orig-TopK`, `Static-Hubness`, `REPLUG-NLL`, `Lexical-MMR`) across `10K MSR-VTT`, `100K`, `500K`, and `1.09M FULL` — and how do they compare against V4.2's pilot on the **exact same 128/256 dev sources**?
- **Exact Procedure**:
  1. Cache sequential $U_{\text{IDF}}$ teacher labels on `512` compliant training sources (`~1,024` videos × `40` KV-cached passes ≈ `0.38 h`).
  2. Train four learned retrievers on the **exact same 512 training sources** (`~0.25 h` total):
     - `REPLUG-NLL` (pointwise uniform NLL baseline),
     - `SC-VRSS` (Cand #1: $P=196$-normalized concave visual-patch coverage + risk-averse $U_{\text{IDF}}$),
     - `SC-VRSS-NoPatchCov` (ablation removing visual-patch coverage to isolate its true value!),
     - `VC-DPP` (Cand #3: temperature-calibrated & repulsion-damped visual-patch DPP via Set-DPO).
  3. Run real frozen-EVCap **5-beam CIDEr** evaluation on `256` held-out compliant dev videos across **all 4 scales** (`10K`, `100K`, `500K`, `1.09M FULL`) at `k=5` and `k=7` (for top 3 models + baselines ≈ `~1.35 h` GPU).
- **Hard Decision Rule (Source-Clustered Paired Bootstrap, 10,000 resamples)**:
  - **ADVANCE RETRIEVER**: `SC-VRSS` (or `VC-DPP`) achieves:
    1. **10K protection**: $\Delta\text{CIDEr}_{10\text{K}} \ge -0.15$ vs `Orig-TopK`;
    2. **Large-scale lift**: $\Delta\text{CIDEr}_{\text{FULL}, k=5} \ge +0.50$ AND $\Delta\text{CIDEr}_{\text{FULL}, k=7} \ge +0.80$ over `Orig-TopK` (95% CI excluding 0);
    3. **Beats simpler baselines**: Strictly beats `Static-Hubness` and `REPLUG-NLL` on `500K`/`FULL`;
    4. **Non-trivial scaling**: Positive scaling gain $T_\theta = Y(\text{FULL}) - Y(100\text{K}) > T_0$!
  - **KILL**: If `Static-Hubness` matches or beats both `SC-VRSS` and `VC-DPP` on `500K/FULL`, visual-patch set learning adds no real GPU value $\implies$ do NOT build a complex Stage-2 method paper on retriever-only!

### Gate 3 — Dual-Side `VV-ABG` Identity-Anchored Stability & Scaling Gate (`~2.50 GPU hours`)
- **Scientific Question**: Can our ~1.5M-parameter zero-initialized `VV-ABG` visual-verified causal attention-bias gate (100% frozen Vicuna-7B & Q-Former!) break the frozen-generator OOD VideoUFO ceiling **without** any of the `v2_c1`/`v2_n3` catastrophic forgetting?
- **Exact Procedure**:
  1. **Zero-Init Exactness Check (`2 min`)**: Assert `max_abs_diff(logits_VV_ABG_init, logits_frozen_EVCap) == 0.0` across 16 real videos!
  2. **Counterfactual Multi-Scale Training (`~1.1 h`)**: Train `VV-ABG` (`1.5M` params, gradient checkpointing on frozen FP16 Vicuna-7B, peak VRAM `~24.5 GiB`) on the exact same `512` compliant training sources using paired `(S_clean_MSR, S_500K_SCVRSS, S_hard_hub_corrupt)` with KL-anchor $\lambda_{\text{KL}} = 0.25$ and sparsity $\lambda_{\text{sp}} = 0.05$.
  3. **Held-Out Dev 5-Beam Evaluation (`~1.2 h`)**: Evaluate `SC-VRSS + VV-ABG` vs `SC-VRSS (frozen EVCap)` vs `Orig-TopK + VV-ABG` (crucial ablation separating retriever vs gate gains!) across `10K MSR-VTT`, `100K`, `500K`, `1.09M FULL` at `k=5, 7`, PLUS **zero-shot MSVD dev check** (testing whether `VV-ABG` cures MSVD's `-7.46` VideoUFO collapse!).
- **Hard Decision Rule**:
  - **PROMOTE TO DUAL-SIDE FLAGSHIP**:
    1. **Zero catastrophic forgetting**: `10K MSR-VTT` stays within `[-0.15, +inf)` of frozen EVCap;
    2. **Substantial FULL lift**: `SC-VRSS + VV-ABG` beats frozen `SC-VRSS` by $\ge +0.60$ CIDEr on `FULL k=5` AND achieves **monotonic scaling** ($Y(100\text{K}) < Y(500\text{K}) < Y(\text{FULL})$) while closing $\ge 50\%$ of the `VideoUFO FULL vs MSR-VTT 10K` gap!
    3. **Synergy over gate-alone**: `SC-VRSS + VV-ABG` strictly beats `Orig-TopK + VV-ABG` on `FULL` (proving genuine dual-side synergy rather than generator-only adaptation!).
  - **KILL `VV-ABG`**: If `10K MSR-VTT` drops `>0.30` OR `FULL` gain over frozen `SC-VRSS` is `< +0.30` $\implies$ **discard `VV-ABG` cleanly** and advance retriever-only `SC-VRSS` (if Gate 2 passed) or V4.2!

---

## 3. Compute Budget Summary (Minimal Discriminating Phase vs. Full Paper Phase)

| Stage | GPU Hours (1× A6000) | Peak VRAM | Purpose & Stopping Rule |
|---|---:|---:|---|
| **Gate 0** (`U_IDF` alignment) | `0.50 h` | `19.5 GiB` | Verify smooth surrogate vs 5-beam CIDEr before any training |
| **Gate 1** (Stage-1 recall + hubness) | `0.50 h` | `18.0 GiB` | Verify `<5 ms` Stage-1 pool matches/beats exact full X-CLIP ceiling |
| **Gate 2** (Retriever shootout) | `2.00 h` | `20.8 GiB` | Discriminate `SC-VRSS` vs `VC-DPP` vs `REPLUG` vs `StaticHub` vs `V4.2` |
| **Gate 3** (`VV-ABG` dual-side gate) | `2.50 h` | `24.5 GiB` | Test identity-anchored attention gating & monotonic scaling |
| **Total Minimal Discriminating Phase** | **`5.50 h`** | **`<= 24.5 GiB`** | **Complete GO / NO-GO decision with zero test-set contact!** |
| *(Only if Approved)* Full 3,000-src training + blind `test2690` / `P6` fusion / `P7` MSVD + 3-seed replication | `~18–24 h` | `<= 25.0 GiB` | Full SCI Q1/Q2 & top-conference experimental matrix |

**Crucial Coexistence Rule with V4.2**: Gates 0–3 do **NOT** interrupt V4.2's frozen pilot (`4h` GPU cap). In fact, Gate 0 and Gate 1 (`1.0h` total) can run immediately *after* V4.2's pilot finishes (or in any authorized idle GPU window), giving an **apples-to-apples empirical head-to-head** between V4.2's pilot result and `SC-VRSS` / `SC-VRSS + VV-ABG` on the exact same compliant cohort before investing 20+ hours in full-scale training!
