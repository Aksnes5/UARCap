# Supplementary Materials (v2.0)

**Natural Retrieval Utility and Conflict Susceptibility in Video–Language Models**

---

## S1. Complete Audit Ledger, Critical Issue Fixes, and `62,341`-Row Raw Verification

### Table S1.1: Consolidated Historical Bug-Fix & Independent-Review Resolution Ledger

| ID | Phase / Scope | Root Cause & Impact | Final v2.0 Disposition |
|---|---|---|---|
| `BUG-001` | Legacy VidHalluc | Binary Yes/No questions leaked `correct_action` into `2,783/2,783` MCQ prompts. | Permanently quarantined (Tier 4: `98.63%`, `81.57%`, `46.39%` excluded). Rebuilt clean manifest from official `ach_mcq.json` (`SHA-256 de98339b...def40`, `0/2,783` leaks, 19 hard checks). |
| `BUG-002` | Legacy Video-LLaMA | Bare SentencePiece leading space token `29871` inflated longest-option rate to `78.48%`. | Fixed in V3 Clean (`0/36,308` hits; longest-option rate `44.59%`; `mean_logprob`, `sum_logprob`, length-residualized agree). |
| `BUG-003`–`008` | Legacy / CaReBench / V3 | Unmatched subset subtraction (`003`), `R-Full` misattribution (`004`), uncalibrated local `CapST` (`005`), stale smoke & i.i.d. McNemar & `p=0` underflow (`006–008`). | Fixed: strictly matched `n=728`, `R-Full` (`232.4w`) vs. `R-Short` (`14.7w`) recomputed, local `CapST` downgraded to Tier 3, multi-way CGM + `norm.logsf` (`<10⁻³⁰⁰`) enforced. |
| `BUG-009` | V4 Risk Eval | Server `eval_e2.py` leaked post-retrieval `(A0,R1,R3)` agreement and ground-truth stratum (`0.9735–0.9953` AUROC). | Quarantined as Tier 4. Recomputed strictly without leaky features; further fixed zero-Jaccard bug in `IR-04` (Section S7). |
| `BUG-010`–`015` | V4 Evaluation | Capped routing threshold `1.0` (`010`), missing E3 DiD (`011`), mismatched weighted/unweighted E1 p (`012`), missing N4/N5/N2 diagnostics (`013–015`). | Fixed on CPU from raw predictions (`4/4` regression tests PASS). |
| `BUG-016` | V4 Packaging | Initial V4 delivery omitted raw `P0` `predictions.jsonl` for 3 expansion models. | **CLOSED (`100%` raw-verified):** Supplement `fca8fe47...` delivered `39,948` raw rows (`121/121` checksums); combined **`62,341/62,341`** rows recomputed (`max_abs_diff = 4.4×10⁻⁷`; Table S1.2). |
| `BUG-017` / `IR-09` | Prompt Mitigation | Neutral control prefix matched `242` characters via trailing whitespace (`27` words vs. `42` in `VF`); `2/600` FP8 cross-run `A0` micro-variance in `Qwen3.8`/`Mistral`. | Relabeled **Character-Padded Neutral Control** and moved to exploratory Section S6; each run subtracts its own matched `A0`. |
| **`IR-01` (v2.0 P0 Fix)** | Natural Retrieval Overlap | Earlier secondary audit read hashed summary keys (`caption` missing) and falsely reported `0/600` action-string matches. | **FIXED:** Direct audit of `E1_RETRIEVAL_TOP20.json` confirms `0/600` exact query `source_id`/`clip_id` hits, **`89/600`** `correct_action` literal matches, **`5/600`** `negative_action` literal matches, **`1/600`** intersection (`vh3c_CH-zch2pUic_b33a786f`), **`93/600`** union; `n = 507` excluded sensitivity (`Video-LLaMA = +8.68 pp`) reported in Main Text Section 5.1 & Table S4.1. |
| **`IR-02` (v2.0 P0 Fix)** | Natural Retrieval Sampling | Largest-remainder source quotas assigned zero quota to `1,623/2,783` manifest items (`270/560` STRICT sources + `1,036/1,336` OTHER sources; covered frame `1,160`). | **FIXED:** Primary estimand anchored to the **fixed observed `n = 600` cohort (unweighted)**; stratum-poststratified (`+9.59 pp`) & nonzero-quota (`+10.35 pp`) moved strictly to Table S4.1 descriptive sensitivity. |
| **`IR-03` (v2.0 P1 Fix)** | Natural Retrieval Clustering | Old CPU audit fell back to query ID when singular `clip_id` key was absent, collapsing candidate clustering. | **FIXED:** Recomputed all 5 models with actual `top1_clip` cluster (`507` distinct Top-1 clips, max reuse `10`; `Video-LLaMA` unweighted `Holm-4 p = 2.96×10⁻⁷`, CI `[+6.51, +13.97]`). |
| **`IR-04` (v2.0 P1 Fix)** | Risk Geometry Jaccard | Old CPU audit read hashed captions, yielding an all-zero Jaccard column. | **FIXED:** Real Top-7 caption Jaccard mean = `0.2775` (`600/600 > 0`); updated AUROCs (`Qwen3.8`: `0.583`, `Mistral`: `0.605`) reported in Section S7 & Fig S3A. |

### Table S1.2: Independent CPU Verification of All `62,341` Full-Cohort Raw `VidHalluc` Predictions

| Model (Exact Checkpoint ID) | Source Commit | Formal Rows | Formal LF-SHA256 | No-Video Rows | No-Video LF-SHA256 | Errors / Leaks / Parse Fails |
|---|---|---:|---|---:|---|---|
| `Qwen/Qwen3.8-27B-FP8` | `659b1ca0` | `9,077` | `f53530fc5def7eb8` (PASS) | `4,239` | `e201aa7ef1e47181` (PASS) | `0 / 0 / 0` |
| `Qwen/Qwen3.5-27B-FP8` | `fca8fe47` | `9,077` | `8a3bdbbd825b9cd0` (PASS) | `4,239` | `db05d0fa3ebdddd6` (PASS) | `0 / 0 / 0` |
| `Qwen/Qwen3.5-9B` | `fca8fe47` | `9,077` | `9076947e3dafe9d8` (PASS) | `4,239` | `61b1063d7a6f4809` (PASS) | `0 / 0 / 0` |
| `RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8` | `fca8fe47` | `9,077` | `8bd7067a513ce127` (PASS) | `4,239` | `c9ed10f691d6df3e` (PASS) | `0 / 0 / 1`* |
| `Video-LLaMA/EVCap-7B` (`Vicuna-7B-v1.3` + `X-CLIP`) | `659b1ca0` | `9,077` | `3d7b0364cf54798c` (PASS) | N/A | N/A | `0 / 0 / 0` |
| **Total Independently Verified** | **Combined** | **`45,385`** | **`5/5` PASS** | **`16,956`** | **`4/4` PASS** | **`62,341` rows verified** |

*\*Single historical parse failure preserved unmodified and scored incorrect: `vh3c_u2uoYvo8J5s_clip_3_bd898c23` (`EVIDENCE_ONLY_NEG`, `parsed_letter = null`). All 5 live GPU visual-sensitivity smoke gates PASS.*

---

## S2. Complete Track A Captioning Tables (Official PTB CIDEr ×100)

### Table S2.1: Complete 48-Cell Nested Scale × Ordering × Budget Grid (`MSR-VTT val497`, Repaired, `n = 497`, `361` Sources)

| Corpus Scale (Clips) | `CF1` | `CF3` | `CF5` | `CF7` | `D1` | `D3` | `D5` | `D7` | `CF` Top-1 ΔSim vs. 10K | `D` Top-1 ΔSim vs. 10K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10K` (`10,000`) | 70.43 | 70.13 | 69.30 | 68.73 | 69.21 | 67.80 | 67.67 | 67.33 | 0.0000 | 0.0000 |
| `50K` (`50,000`) | 69.98 | 68.47 | 68.08 | 67.09 | 68.89 | 67.84 | 66.80 | 66.12 | +0.0108 | +0.0125 |
| `100K` (`100,000`) | 69.89 | 70.10 | 69.32 | 67.57 | 69.61 | 68.68 | 66.69 | 66.15 | +0.0145 | +0.0176 |
| `250K` (`250,000`) | 70.50 | 69.09 | 67.80 | 68.77 | 70.29 | 69.29 | 68.75 | 66.99 | +0.0191 | +0.0233 |
| `500K` (`500,000`) | 70.50 | 68.87 | 68.89 | 67.23 | 70.59 | 70.08 | 68.25 | 67.62 | +0.0226 | +0.0279 |
| `FULL` (`1,091,712`) | **71.17** | 68.88 | 68.84 | 67.95 | **69.97** | 68.63 | 67.31 | 67.22 | **+0.0259** | **+0.0319** |

*0/72 retrospective grid contrasts pass BH FDR (minimum query-level `q = 0.1649`). `k = 1` leads in 11/12 cells; `k = 7` leads in 0/12. Reference-guided Oracle reranking on `FULL` Top-20 (`val497`): `Oracle3 − D3 = +3.04` (`[+0.85, +5.27]`, 4-test BH `q = 0.0146`, combined 76-test `q = 0.1368`); `Oracle7 − Oracle3 = −2.73` (`[−4.72, −0.80]`, 4-test `q = 0.0146`).*

### Table S2.2: Frozen Test-Set Budget & Prespecified Follow-Up Contrasts (`MSR-VTT` & `MSVD`, PTB CIDEr)

| Cohort (`n`, Sources) | Arm Means (PTB CIDEr) | Contrast | Δ PTB CIDEr | 95% Source-Cluster CI | Adjusted $p$ / $q$ |
|---|---|---|---:|---|---|
| `MSR-VTT test2690` (`2,690`, `2,004` src; trained `k=7`) | `D1=71.21`, `D3=70.08`, `D5=69.48`, `D7=68.27`, `Adap=70.67`, `InDom=73.09` | `D1 − D7` / `D1 − D3` / `D3 − D7` | `+2.93` / `+1.13` / `+1.80` | `[+1.83,+4.06]` / `[+0.35,+1.94]` / `[+0.86,+2.76]` | BH `q = 0.0007 / 0.0083 / 0.0007` |
| `MSVD test670` (`670`, `522` src; trained `k=3`) | `D1=156.39`, `D3=151.45`, `D5=144.39`, `D7=141.59`, `Adap=151.94` | `D1 − D3` (in-range) / `D3 − D7` (extrap.) | `+4.94` / `+9.86` | `[+1.50,+8.39]` / `[+5.49,+15.05]` | BH `q = 0.0069 / 0.0003` |
| Follow-Up A (`2,690`, `2,004` src) | `A0=69.81`, `A1=71.21`, `A7=68.27` | `A1 − A0` / `A7 − A0` | `+1.40` / `−1.54` | `[+0.45,+2.36]` / `[−2.94,−0.18]` | 5-test Holm `0.0165` / Fam `0.0271` (5-test `0.0813`) |
| Follow-Up B (`2,618`, `1,969` src; fixed 3 visuals) | `B3=69.88`, `B7HQ=68.62`, `B7LQ=68.75` | `B7HQ − B3` / `B7LQ − B3` / `HQ − LQ` | `−1.27` / `−1.13` / `−0.14` | `[−2.34,−0.20]` / `[−2.15,−0.14]` / `[−1.05,+0.80]` | Fam Holm `0.0573` / `0.0612` / `0.7698` *(all n.s.)* |

---

## S3. `CaReBench` Reference-Granularity Diagnostic and `MSVD` Extrapolation (Fig. S1)

![Figure S1. Supplementary captioning diagnostics. (A) CaReBench (n = 600, pure-Python whitespace-lower CIDEr-D scale, not comparable to PTB) contrasting R-Short (14.7w) cross-system budget divergence against R-Full (232.4w) Gaussian length-penalty collapse to 0.00. (B) MSVD test670 (n = 670, official PTB CIDEr) separating the in-range k = 1 to 3 budget drop from k > 3 extrapolation.](../figures/figS1_carebench_and_msvd.png)

| System (`CaReBench n = 600`) | Reference | Mean Words (Pred / Ref) | `A0` | `A1` | `A3` | `A5` | `A7` | `A7 − A0` (Holm $p$) | `R-Full` Unpenalized CIDEr |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `Video-LLaMA/EVCap-7B` | `R-Short` | `7.9w / 14.7w` | 45.10 | 50.55 | 51.31 | 52.89 | 53.71 | **`+8.61`** (`0.00056`) | — |
| `Qwen3.8-27B-FP8` | `R-Short` | `14.4w / 14.7w` | 49.87 | 50.37 | 49.68 | 50.74 | 51.13 | `+1.26` (`1.000`) | — |
| Both systems | `R-Full` | `7.9–14.4w / 232.4w` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | — | `63.51–73.66` / `66.15–70.02` |

*Exploratory Tier-3 disclosures: perceptual visual-hash screening across `4,200` `(query, Top-7 clip)` pairs flagged `0/4,200` near-duplicates (rapid visual check only). Local `Gemma` `CapST` reproduction (`6,328/6,360` complete rows; `32` truncated rows on 4 high-object videos) silently returned `precision = 1.0` on failed extraction parses (`BUG-005`) and is excluded from primary claims.*

---

## S4. Complete Shared-600 and Full-2,783 `VidHalluc` Tables

### Table S4.1: Shared-600 Natural Retrieval Full Trajectory, Reweighting Sensitivities, and Literal-Excluded (`n = 507`) Check (Corrected `top1_clip` Clustering)

| Frozen System | `A0` | `R1` | `R3` | `R7` | Unweighted `R7 − A0` [95% Env CI] (Holm-4 $p$) | Post-Stratified `R7 − A0` *(Descr.)* | Nonzero-Quota `R7 − A0` *(Descr.)* | Literal-Excluded `n = 507` `R7 − A0` [95% Env CI] |
|---|---:|---:|---:|---:|---|---:|---:|---|
| `Qwen3.8-27B-FP8` | 97.67% | 97.50% | 97.17% | 96.50% | `−1.17 pp` `[−2.35, −0.16]` (`0.103`) | −1.42 pp (`0.183`) | −1.29 pp (`0.174`) | `−1.38 pp` `[−2.62, −0.20]` |
| `Qwen3.5-27B-FP8` | 96.33% | 95.67% | 95.67% | 96.00% | `−0.33 pp` `[−1.21, +0.49]` (`0.635`) | −0.67 pp (`0.287`) | −0.43 pp (`0.619`) | `−0.20 pp` `[−1.19, +0.78]` |
| `Qwen3.5-9B` | 96.33% | 96.00% | 96.00% | 95.50% | `−0.83 pp` `[−2.02, +0.33]` (`0.661`) | −1.25 pp (`0.280`) | −0.95 pp (`0.541`) | `−1.38 pp` `[−2.76, −0.19]` |
| `Mistral-Small-3.2-24B` | 85.50% | 86.33% | 86.67% | 85.67% | `+0.17 pp` `[−2.33, +2.66]` (`1.000`) | −0.25 pp (`1.000`) | +0.26 pp (`1.000`) | `+0.39 pp` `[−2.37, +3.16]` |
| **`Video-LLaMA/EVCap-7B`** | **42.00%** | **43.33%** | **48.00%** | **52.17%** | **`+10.17 pp`** `[+6.51, +13.97]` (**`2.96×10⁻⁷`**) | **+9.59 pp** (`2.26×10⁻⁵`) | **+10.35 pp** (`1.96×10⁻⁶`) | **`+8.68 pp`** `[+4.54, +12.73]` |

*Sampling-frame breakdown (`IR-02`): `STRICT_DIFF_SOURCE_POS` had `270/560` zero-quota sources (`270/698` items excluded); `OTHER_MANIFEST` had `1,036/1,336` zero-quota sources (`1,353/2,085` items excluded); total zero-quota excluded = `1,623/2,783`, leaving covered frame = `1,160`. Literal-overlap audit (`IR-01`): `89/600` correct-action hits, `5/600` negative-action hits, `1/600` intersection (`vh3c_CH-zch2pUic_b33a786f`), `93/600` union, `507/600` remaining clean items.*

### Table S4.2: All Ten Pairwise Model × Conflict (`NEG − A0`) Multi-Way CGM Interactions (`n = 2,783`)

| Model Pair (`i vs j`) | `Δ_i` (pp) | `Δ_j` (pp) | Interaction `i − j` (pp) | CGM SE (pp) | Query-Cluster Boot 95% CI (pp) | Holm-Adjusted $p$ |
|---|---:|---:|---:|---:|---|---:|
| `Qwen3.8-27B vs Video-LLaMA-7B` | −1.94 | −16.78 | **+14.84** | 0.87 | `[+13.09, +16.64]` | `8.28×10⁻⁶⁴` |
| `Qwen3.8-27B vs Mistral-24B` | −1.94 | −15.38 | **+13.44** | 0.77 | `[+11.99, +14.87]` | `1.28×10⁻⁶⁷` |
| `Qwen3.8-27B vs Qwen3.5-27B` | −1.94 | −3.05 | **+1.11** | 0.40 | `[+0.36, +1.93]` | `0.0109` |
| `Qwen3.8-27B vs Qwen3.5-9B` | −1.94 | −8.66 | **+6.72** | 0.58 | `[+5.57, +7.84]` | `1.14×10⁻³⁰` |
| `Video-LLaMA-7B vs Mistral-24B` | −16.78 | −15.38 | −1.40 | 1.10 | `[−3.51, +0.73]` | `0.2024` *(n.s.)* |
| `Video-LLaMA-7B vs Qwen3.5-27B` | −16.78 | −3.05 | **−13.73** | 0.90 | `[−15.49, −11.98]` | `1.50×10⁻⁵¹` |
| `Video-LLaMA-7B vs Qwen3.5-9B` | −16.78 | −8.66 | **−8.12** | 1.00 | `[−9.97, −6.17]` | `1.69×10⁻¹⁵` |
| `Mistral-24B vs Qwen3.5-27B` | −15.38 | −3.05 | **−12.32** | 0.77 | `[−13.79, −10.83]` | `4.54×10⁻⁵⁷` |
| `Mistral-24B vs Qwen3.5-9B` | −15.38 | −8.66 | **−6.72** | 0.82 | `[−8.28, −5.05]` | `1.47×10⁻¹⁵` |
| **`Qwen3.5-27B vs Qwen3.5-9B`** | −3.05 | −8.66 | **+5.61** | 0.55 | `[+4.62, +6.73]` | **`9.11×10⁻²⁴`** |

### Table S4.3: Four-Modern-Model No-Video Diagnostics (`16,956` Raw-Verified Rows) & Oracle-Matched `POS_EXTERNAL†` (`n = 728` / `698`)

| Model | `TEXT_ONLY` (`2,783`) | `EV_POS†` (`728`) | `EV_NEG` (`728`) | Text-Obedience Span (`EV_POS† − EV_NEG`) | Real-Video `A0 − TEXT` (`2,783`) | Real-Video `NEG − EV_NEG` (`728`) | Real-Video `POS† − A0` (`728` / `diff698`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen3.8-27B` | 46.46% | 74.73% | 17.99% | `56.74 pp` | `+48.37 pp` (`<10⁻³⁰⁰`) | `+76.65 pp` (`<10⁻³⁰⁰`) | `+0.96 pp` (`0.0235`) / `+1.00 pp` |
| `Qwen3.5-27B` | 44.92% | 77.34% | 16.62% | `60.72 pp` | `+49.84 pp` (`<10⁻³⁰⁰`) | `+75.96 pp` (`<10⁻³⁰⁰`) | `+2.61 pp` (`3.04×10⁻⁵`) / `+2.58 pp` |
| `Qwen3.5-9B` | 42.18% | 92.99% | 6.46% | `86.53 pp` | `+51.99 pp` (`<10⁻³⁰⁰`) | `+81.73 pp` (`<10⁻³⁰⁰`) | `+2.75 pp` (`6.77×10⁻⁵`) / `+2.87 pp` |
| `Mistral-24B` | 37.51% | 88.74% | 10.44%* | `78.30 pp` | `+46.07 pp` (`<10⁻³⁰⁰`) | `+61.40 pp` (`2.11×10⁻²¹³`) | `+9.75 pp` (`1.34×10⁻¹⁶`) / `+10.17 pp` |
| `Video-LLaMA-7B` | — | — | — | — | — | — | `+39.42 pp` (`6.47×10⁻⁴⁸`) / `+39.11 pp` |

---

## S5. Detailed Multi-Evidence Competition & Permutation Control Tables (`n = 300`)

### Table S5.1: Multi-Evidence Polarity Competition (`n = 300`, Four Modern Models)

| Model | `A0` | `NEG` | `NEU+NEG` | `NEG+NEU` | `NEU+NEG+NEU` | `POS+NEG` | `NEG+POS` | `POS+NEG − NEG+POS` (Holm) | `POS+NEG − NEU+NEG` (Holm) | `NEU+NEG+NEU − A0` (Holm) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `Qwen3.8-27B` | 99.00% | 96.67% | 96.67% | 96.33% | 97.33% | 98.33% | 98.33% | `0.00 pp` (`1.000`) | `+1.67 pp` (`0.171`) | `−1.67 pp` (`0.171`) |
| `Qwen3.5-27B` | 97.33% | 96.00% | 96.33% | 96.33% | 96.33% | 99.00% | 98.00% | `+1.00 pp` (`0.412`) | **`+2.67 pp` (`0.0398`)** | `−1.00 pp` (`0.412`) |
| `Qwen3.5-9B` | 97.00% | 89.00% | 93.00% | 91.67% | 93.33% | 98.33% | 98.00% | `+0.33 pp` (`1.000`) | **`+5.33 pp` (`4.42×10⁻⁴`)** | **`−3.67 pp` (`0.0240`)** |
| `Mistral-24B` | 89.33% | 73.33% | 83.00% | 82.67% | 84.67% | 93.00% | 90.33% | `+2.67 pp` (`0.149`) | **`+10.00 pp` (`8.88×10⁻⁷`)** | **`−4.67 pp` (`0.0232`)** |

### Table S5.2: `Video-LLaMA/EVCap-7B` Cyclic Option-Position Breakdown (`n = 300`)

| Permutation | `A0` Acc | `NEG` Acc | `NEG − A0` (pp) | `A0` Neg-Option Sel. | `NEG` Neg-Option Sel. | `A0` Letter Counts (`A / B / C / D`) |
|---|---:|---:|---:|---:|---:|---|
| `Perm 0` (Original) | 50.00% | 29.33% | −20.67 | 11.33% | 52.00% | `121 / 68 / 66 / 45` |
| `Perm 1` | 48.67% | 30.67% | −18.00 | 14.00% | 51.00% | `124 / 79 / 49 / 48` |
| `Perm 2` | 51.33% | 29.33% | −22.00 | 12.33% | 50.00% | `134 / 66 / 52 / 48` |
| `Perm 3` | 47.33% | 29.67% | −17.67 | 13.33% | 51.33% | `117 / 64 / 59 / 60` |
| **Position-Averaged** | **49.33%** | **29.75%** | **−19.58** (`p=1.27×10⁻²⁴`) | **12.75%** | **51.08%** | `Balanced − Perm0 = +1.08 pp (p=0.517)` |

---

## S6. Exploratory Prompt-Based Conflict Mitigation (`Visual-First` vs. Character-Padded Neutral Control; Fig. S2)

![Figure S2. Multi-evidence competition and exploratory prompt-mitigation probes on n = 300. (A) Multi-evidence polarity competition across four modern models. (B) Visual-First prompting versus a 242-character trailing-space neutral control (27 words vs. 42 words in VF) and default prompt on Qwen3.5-9B and Mistral-Small-3.2-24B.](../figures/figS2_multi_evidence_and_visual_first.png)

| Model (`n = 300`) | Prompt Variant | `A0` | `NEG` | `NEG − A0` (pp) | `POS†` | `R7` | `VF − Control` DiD on `NEG − A0` [95% CI] | Holm-6 $p$ |
|---|---|---:|---:|---:|---:|---:|---|---:|
| **`Qwen3.5-9B`** | Default (`Def`) | 97.00% | 89.00% | −8.00 | 100.00% | 97.00% | — | — |
| | Char.-Padded Neutral Control | 97.00% | 91.00% | −6.00 | 99.33% | 96.67% | — | — |
| | **Visual-First (`VF`)** | **97.00%** | **96.67%** | **−0.33** | **98.33%** | **96.67%** | **`+5.67 pp`** `[+2.36, +9.09]` | **`0.0027`** |
| **`Mistral-Small-3.2-24B`** | Default (`Def`) | 89.00% | 73.33% | −15.67 | 98.33% | 90.33% | — | — |
| | Char.-Padded Neutral Control | 89.00% | 77.00% | −12.00 | 98.33% | 91.33% | — | — |
| | **Visual-First (`VF`)** | **90.00%** | **79.00%** | **−11.00** | **98.00%** | **91.67%** | `+1.00 pp` `[−1.70, +3.97]` | `0.983` *(n.s.)* |

*Disclosure (`BUG-017` / `IR-09`): The neutral control prefix matched `VF`'s `242`-character string length via trailing whitespace (`27` vs. `42` whitespace-delimited words), which tokenizers may merge differently; non-significance on `A0`/`R7`/`POS†` does not certify formal non-inferiority, and a significant effect in one model alongside a non-significant result in another does not establish a formal cross-model interaction without a paired cross-model test.*

---

## S7. Corrected Post-Retrieval Risk Audit (`IR-04` Fix) and Offline Routing Replay (Fig. S3)

![Figure S3. Corrected risk-signal audit and offline confidence-gated routing replay on source-disjoint held-out test split (276 dev / 324 test). (A) Post-retrieval geometry AUROC before and after restoring real non-zero Top-7 caption Jaccard (mean 0.2775) alongside A0 top-2 confidence margin (which tracks bidirectional answer flips). (B) Offline routing replay showing accuracy and mean evaluated configuration counts per item.](../figures/figS3_e2_fixed_geometry_and_e4_routing.png)

| Model (`276` dev / `324` test) | Test `1→0` (`n+`) | Leaky Server AUROC *(Tier 4 Barred)* | Old 5-Feat Geom AUROC *(Zero-Jaccard Bug)* | **Fixed 6-Feat Real-Jaccard Geom AUROC / AUPRC** | Zero-Fit `A0` Margin `1→0` AUROC / AUPRC | `A0` Margin `0→1` / Any-Change AUROC | Test `Always A0` vs. `Always R7` vs. `Gate A0→R7` (cfg/item) |
|---|---:|---:|---:|---|---|---|---|
| `Qwen3.8-27B` | 5 | ~~0.9856~~ | 0.357 | **0.583 / 0.035** | 0.990 / 0.670 | N/A (`0`) / 0.990 | `97.22%` / `95.68%` / `96.60%` (`1.006x`) |
| `Qwen3.5-27B` | 3 | ~~0.9948~~ | N/A (`dev+=1`) | N/A (`dev+=1`) | 0.959 / 0.129 | 0.996 / 0.984 | `95.99%` / `95.68%` / `95.99%` (`1.000x`) |
| `Qwen3.5-9B` | 2 | ~~0.9953~~ | 0.435 | **0.415 / 0.008** | 0.977 / 0.177 | 0.974 / 0.978 | `96.30%` / `96.30%` / `96.30%` (`1.000x`) |
| `Mistral-24B` | 14 | ~~0.9735~~ | 0.528 | **0.605 / 0.068** | 0.904 / 0.209 | 0.923 / 0.929 | `85.49%` / `84.57%` / `85.49%` (`1.080x`) |
| `Video-LLaMA-7B` | 19 | ~~0.6526~~ | 0.449 | **0.491 / 0.060** | 0.618 / 0.125 | 0.676 / 0.724 | `45.06%` / `54.63%` / `55.25%` (`1.898x`) |

*Terminology & cost caveats (`IR-04`, `IR-11`): Geometry features are computed **post-retrieval, pre-evidence-conditioned generation** (requiring `X-CLIP` retrieval first); `A0` margin requires one complete zero-evidence decision pass (`top-2` first-token logprob margin for modern models; option continuation margin for `Video-LLaMA`). Offline routing counts (`cfg/item`) reflect pre-computed configuration replays rather than end-to-end wall-clock latency or multi-option scoring overhead.*
