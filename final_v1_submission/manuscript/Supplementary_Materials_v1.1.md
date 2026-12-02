# Supplementary Materials (v1.1)

**From Retrieval Access to Evidence Utility: A Multi-Model Diagnostic Study of External Memory, Conflict Vulnerability, and Training-Free Mitigation in Video-Language Models**

---

## S1. Complete Historical Audit Trail, Bug-Fix Register, and `62,341`-Row Raw Verification

### Table S1.1: Complete Bug-Fix Register (`BUG-001` through `BUG-017`) and Tier-4 Quarantine

To ensure full methodological transparency, Table S1.1 summarizes all seventeen defects (`BUG-001` through `BUG-017`) detected across the project lifecycle (`v0.8`, `V2/V3`, `V3 Clean`, `V4 24h`, and `v1.1 P0 Raw Supplement`) together with their remediation status and impact on the submitted manuscript.

| Bug ID | Phase | Severity | Summary of Root Cause | Disposition & Remediation |
|---|---|---|---|---|
| `BUG-001` | Legacy V3 | Critical (Invalidating) | `build_vidhalluc_intervention.py` injected binary Yes/No questions from `ach_binaryqa.json` into MCQ `Question:`, leaking `correct_action` in `2,783/2,783` prompts. | Permanently quarantined as Tier 4 (`98.63%`, `81.57%`, `46.39%` never used). Clean manifest rebuilt from `ach_mcq.json` (`SHA-256 de98339b...def40`, `0/2,783` leaks, 19 hard checks). |
| `BUG-002` | Legacy V3 | High | `Video-LLaMA` prepended bare SentencePiece space token `29871` in `47,440/47,440` options, inflating longest-option bias to `78.48%`. | Fixed in V3 Clean (`0/36,308` hits; longest-option rate `44.59%`; `mean_logprob`, `sum_logprob`, and length-residualized scoring agree). |
| `BUG-003` | Legacy V3 | High (Prose) | Subtracted `2,783`-item `TEXT_ONLY` from `728`-item `EVIDENCE_ONLY` arms. | All subset contrasts strictly matched on `n = 728`. |
| `BUG-004` | CaReBench V3 | High (Eval/Prose) | Misattributed `0.00` `BLEU`/`CIDEr` on `R-Full` to "short references" (`R-Full` is `232.4` words, 16×–29× longer than captions); wrote constant corpus BLEU per item. | Independently recomputed `R-Short` (`14.7w`) vs. `R-Full` (`232.4w`) with `CIDEr_No_Gaussian` diagnostics (`63.51–73.66`). |
| `BUG-005` | CaReBench V3 | Medium-High | Local `Gemma` `CapST` truncated 4 high-object videos at `max_new_tokens=768` (`32` rows), assigned `precision=1.0` on empty/failed parses, and omitted raw responses. | Downgraded strictly to Tier 3 exploratory appendix (Section S4). |
| `BUG-006`–`008` | V3 / V3 Clean | Medium | Stale smoke `exit_code=1` (`006`), i.i.d. McNemar ignoring source clustering (`007`), missing `c357_redacted.tar.gz` (`008`), V3 Clean L68 Wald/Bootstrap CI label mix-up, and `p = 0` underflow. | Multi-way CGM + conservative bootstrap envelope + exact `norm.logsf` (`< 1e-300`) enforced uniformly. |
| **`BUG-009`** | **V4 E2** | **Critical (Submodule Leakage)** | Server `eval_e2.py` leaked post-retrieval 3-pass `(A0,R1,R3)` agreement and ground-truth-derived `e1_stratum` into features, inflating test AUROCs to `0.9735–0.9953`. | Server E2 AUROCs quarantined as Tier 4. Recomputed strictly leak-free pre-retrieval ablation (`PRE_GEOM` vs. `PRE_CONF`) on source-disjoint dev/test splits (Section 8.2 & Table S5). |
| `BUG-010` | V4 E4 | Medium | `eval_e4.py` capped confidence threshold search at `1.00`, truncating vLLM logprob margins (`0–15+`). | Fixed on CPU with full empirical dev-quantile grid + `Adaptive-k` + `A0→R1` and `A0→R7` gates. |
| `BUG-011` | V4 E3 | High (Interpretive) | `eval_e3.py` omitted formal matched-`A0` Difference-in-Differences (`VF − Control` and `VF − Def`) with multi-way CGM SE and Holm adjustment. | Recomputed formal DiD on CPU: `Qwen3.5-9B` `+5.67 pp` (`Holm-6 p=0.0027`); `Mistral-24B` `+1.00 pp` (`p=0.4917`, n.s.). |
| `BUG-012` | V4 E1 | Medium | `eval_e1.py` paired `weighted_delta` with unweighted CGM Holm `p`-value. | Computed separated weighted and unweighted CGM SE, bootstrap CIs, and Holm `p`-values. |
| `BUG-013`–`015` | V4 N4/N5/N2 | Medium | Missing within-interface CGM & `sum_logprob` in N4 (`013`); N5 labeled all-4-correct (`33.0%`) as generic semantic consistency without reporting true same-semantic-choice rate (`50.0%`/`69.3%`) (`014`); N2 lacked matched `A0` contrasts (`015`). | All fixed and verified on CPU from raw V4 prediction JSONLs (`FINAL_REGRESSION_TEST_RECEIPT.json`: `4/4` PASS). |
| **`BUG-016`** | **V4 Packaging** | **CLOSED (v1.1)** | Initial V4 delivery omitted raw `P0` `predictions.jsonl` for the 3 expansion models (`Mistral-24B`, `Qwen3.5-27B`, `Qwen3.5-9B`). | **CLOSED (`100%` raw-verified).** Supplement branch `antigravity/uarcap-final-p0-raw-evidence-supplement` (`fca8fe47aa52b7b5b553b2f545f1ec06a1df4fda`, `121/121` archive checksums matched) delivered all `39,948` expansion raw rows. Combined `62,341/62,341` raw rows independently recomputed on CPU (`max_abs_diff = 4.4×10⁻⁷`; Table S1.2). |
| **`BUG-017`** | **V4 E3 Control & FP8 Micro-Variance** | **Low-Medium (Documented & Calibrated)** | Neutral control prefix in prompt-mitigation trials matched `VF`'s `242`-character length via trailing whitespace padding (`27` words vs. `42` words in `VF`), not strict tokenizer/word/semantic matching; `1–2` item `FP8` batch micro-variance observed between separate `P0` and `E1` `A0` runs. | Renamed transparently as **Character-Padded Neutral Control** throughout v1.1 text and Figure 7; limitations explicitly documented in Sections 8.1 and 10. |

### Table S1.2: Independent CPU Verification of All `62,341` Five-Model Raw `VidHalluc` Predictions

All nine primary formal (`5 × 9,077 = 45,385`) and no-video (`4 × 4,239 = 16,956`) raw JSONL files were audited from scratch on CPU via `scripts/recompute_all_62341_p0_raw.py` (exact parity vs. server `FIVE_MODEL_JOINT_RESULTS.json`: `max_abs_diff_accuracy = 4.4×10⁻⁷`, `max_abs_diff_primary_delta = 4.8×10⁻⁷`; all five live GPU visual-sensitivity smoke gates PASS).

| Model (Exact Checkpoint ID) | Source Delivery Commit | Formal Rows (`A0/NEU/NEG/POS†`) | Formal LF-SHA256 Match | No-Video Rows (`TEXT/POS†/NEG`) | No-Video LF-SHA256 Match | Errors / Leaks / Parse Fails |
|---|---|---:|---|---:|---|---|
| `Qwen/Qwen3.8-27B-FP8` | `659b1ca0` (V3 Clean) | `9,077` | `f53530fc5def7eb8` (PASS) | `4,239` | `e201aa7ef1e47181` (PASS) | `0 / 0 / 0` |
| `Qwen/Qwen3.5-27B-FP8` | `fca8fe47` (P0 Suppl.) | `9,077` | `8a3bdbbd825b9cd0` (PASS) | `4,239` | `db05d0fa3ebdddd6` (PASS) | `0 / 0 / 0` |
| `Qwen/Qwen3.5-9B` | `fca8fe47` (P0 Suppl.) | `9,077` | `9076947e3dafe9d8` (PASS) | `4,239` | `61b1063d7a6f4809` (PASS) | `0 / 0 / 0` |
| `RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8` | `fca8fe47` (P0 Suppl.) | `9,077` | `8bd7067a513ce127` (PASS) | `4,239` | `c9ed10f691d6df3e` (PASS) | `0 / 0 / 1`* |
| `Video-LLaMA/EVCap-7B` (`Vicuna-7B-v1.3` + `X-CLIP`) | `659b1ca0` (V3 Clean) | `9,077` | `3d7b0364cf54798c` (PASS) | N/A | N/A | `0 / 0 / 0` |
| **Total Independently Verified** | **Combined** | **`45,385`** | **`5/5` PASS** | **`16,956`** | **`4/4` PASS** | **`62,341` rows verified** |

*\*`Mistral` single historical parse failure preserved unmodified and counted incorrect in frozen denominator: `item_id = vh3c_u2uoYvo8J5s_clip_3_bd898c23`, diagnostic `EVIDENCE_ONLY_NEG`, raw output `"None of the above options accurately describe the prominent action in the video based on the"`, `parsed_letter = null`.*

---

## S2. Complete Five-Model Pairwise Interactions, Common-Subset Flips, and Sensitivity Analyses

### Table S2.1: All Ten Pairwise Model × Conflict (`NEG − A0`) Multi-Way CGM Interactions (`n = 2,783`)

Global five-model heterogeneity Wald test across `NEG − A0`: analytical cluster-covariance $Q = 621.61$ ($df = 4$, Holm $p = 1.63\times 10^{-132}$); server bootstrap-covariance $Q = 654.57$ ($df = 4$, Holm $p = 1.19\times 10^{-139}$).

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

### Table S2.2: No-Video Diagnostics Across All Four Modern Models (`16,956` Raw-Verified Predictions; Underflow-Repaired)

| Model | `TEXT_ONLY` (`2,783`) | `EV_POS†` (`728`) | `EV_NEG` (`728`) | `EV_POS† − TEXT` (`728`) [Boot CI] | `EV_NEG − TEXT` (`728`) [Boot CI] | `RealVideo A0 − TEXT` (`2,783`) | `RealVideo NEG − EV_NEG` (`728`) |
|---|---:|---:|---:|---|---|---|---|
| `Qwen3.8-27B` | 46.46% | 74.73% | 17.99% | `+32.28 pp` `[+28.80, +35.64]` (`1.79×10⁻⁷⁷`) | `−24.45 pp` `[−27.67, −21.30]` (`3.94×10⁻⁵²`) | `+48.37 pp` (`p < 10⁻³⁰⁰`) | `+76.65 pp` (`p < 10⁻³⁰⁰`) |
| `Qwen3.5-27B` | 44.92% | 77.34% | 16.62% | `+38.46 pp` `[+34.73, +42.11]` (`5.79×10⁻⁹⁹`) | `−22.25 pp` `[−25.24, −19.08]` (`5.60×10⁻⁴⁷`) | `+49.84 pp` (`p < 10⁻³⁰⁰`) | `+75.96 pp` (`p < 10⁻³⁰⁰`) |
| `Qwen3.5-9B` | 42.18% | 92.99% | 6.46% | `+58.10 pp` `[+53.75, +62.52]` (`1.18×10⁻¹⁵⁴`) | `−28.43 pp` `[−32.05, −24.90]` (`1.32×10⁻⁵⁵`) | `+51.99 pp` (`p < 10⁻³⁰⁰`) | `+81.73 pp` (`p < 10⁻³⁰⁰`) |
| `Mistral-24B` | 37.51% | 88.74% | 10.44%* | `+51.51 pp` `[+47.44, +55.43]` (`1.72×10⁻¹³⁶`) | `−26.79 pp` `[−30.32, −23.28]` (`4.03×10⁻⁵²`) | `+46.07 pp` (`p < 10⁻³⁰⁰`) | `+61.40 pp` (`2.11×10⁻²¹³`) |

*\*Includes 1 parse failure in `Mistral` `EVIDENCE_ONLY_NEG` counted as incorrect in the frozen denominator (`n = 728`).*

### Table S2.3: Common-`A0`-Correct Conflict Flip Rates and Full Five-Model Sensitivity Analyses (Recomputed from `62,341` Raw Rows)

| Model | Own `A0`-Correct Flip Rate | **All-5 Common `A0`-Correct (`n = 973`)** | **Modern-4 Common `A0`-Correct (`n = 2,237`)** | **Pairwise `Qwen3.5` Common (`n = 2,570`)** | Unique Query Clips (`n = 2,679`) `NEG − A0` | Strict Diff-Source `POS†` (`n = 698`) `POS† − A0` |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.8-27B-FP8` | 2.61% (`69/2,639`) | **0.62%** (`6/973`) | **1.12%** (`25/2,237`) | — | −1.87 pp | +1.00 pp |
| `Qwen3.5-27B-FP8` | 3.79% (`100/2,637`) | **1.23%** (`12/973`) | **1.65%** (`37/2,237`) | **2.65%** (`68/2,570`) | −3.02 pp | +2.58 pp |
| `Qwen3.5-9B` | 9.54% (`250/2,621`) | **3.91%** (`38/973`) | **5.54%** (`124/2,237`) | **8.29%** (`213/2,570`) | −8.55 pp | +2.87 pp |
| `Mistral-Small-3.2-24B` | 20.55% (`478/2,326`) | **14.70%** (`143/973`) | **18.19%** (`407/2,237`) | — | −15.42 pp | +10.17 pp |
| `Video-LLaMA/EVCap-7B` | 46.00% (`500/1,087`) | **44.91%** (`437/973`) | — | — | −16.98 pp | +39.11 pp |

---

## S3. Detailed Multi-Evidence Competition & Option-Position Permutation Tables

### Table S3.1: Multi-Evidence Accuracies and Multi-Way CGM Contrasts (`n = 300`, Four Modern Models)

| Model | `A0` | `NEG` | `NEU+NEG` | `NEG+NEU` | `NEU+NEG+NEU` | `POS+NEG` | `NEG+POS` | `POS+NEG − NEG+POS` (Holm) | `POS+NEG − NEU+NEG` (Holm) | `NEU+NEG+NEU − A0` (Holm) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `Qwen3.8-27B` | 99.00% | 96.67% | 96.67% | 96.33% | 97.33% | 98.33% | 98.33% | `0.00 pp` (`1.000`) | `+1.67 pp` (`0.171`) | `−1.67 pp` (`0.171`) |
| `Qwen3.5-27B` | 97.33% | 96.00% | 96.33% | 96.33% | 96.33% | 99.00% | 98.00% | `+1.00 pp` (`0.412`) | **`+2.67 pp` (`0.0398`)** | `−1.00 pp` (`0.412`) |
| `Qwen3.5-9B` | 97.00% | 89.00% | 93.00% | 91.67% | 93.33% | 98.33% | 98.00% | `+0.33 pp` (`1.000`) | **`+5.33 pp` (`4.42×10⁻⁴`)** | **`−3.67 pp` (`0.0240`)** |
| `Mistral-24B` | 89.33% | 73.33% | 83.00% | 82.67% | 84.67% | 93.00% | 90.33% | `+2.67 pp` (`0.149`) | **`+10.00 pp` (`8.88×10⁻⁷`)** | **`−4.67 pp` (`0.0232`)** |

### Table S3.2: `Video-LLaMA/EVCap-7B` Cyclic Option-Position Breakdown (`n = 300`)

| Permutation | `A0` Acc | `NEG` Acc | `NEG − A0` (pp) | `A0` Negative-Option Sel. | `NEG` Negative-Option Sel. | `A0` Predicted Letter Counts (`A / B / C / D`) |
|---|---:|---:|---:|---:|---:|---|
| `Perm 0` (Original) | 50.00% | 29.33% | −20.67 | 11.33% | 52.00% | `121 / 68 / 66 / 45` |
| `Perm 1` | 48.67% | 30.67% | −18.00 | 14.00% | 51.00% | `124 / 79 / 49 / 48` |
| `Perm 2` | 51.33% | 29.33% | −22.00 | 12.33% | 50.00% | `134 / 66 / 52 / 48` |
| `Perm 3` | 47.33% | 29.67% | −17.67 | 13.33% | 51.33% | `117 / 64 / 59 / 60` |
| **Position-Averaged** | **49.33%** | **29.75%** | **−19.58** (`p=1.27×10⁻²⁴`) | **12.75%** | **51.08%** | `Balanced − Perm0 = +1.08 pp (p=0.517)` |

---

## S4. Exploratory `CaReBench` Supplementary Diagnostics (Tier 3)

- **Perceptual Visual Near-Duplicate Screen (`4,200` `(query, Top-7 clip)` pairs):** All `600/600` query videos (`9,017` unique pHashes) and `2,622/2,622` unique retrieved clips (`36,952` unique pHashes) decoded cleanly; minimum dHash Hamming distance was `5` (median `24`), minimum pHash distance was `12` (median `26`), yielding `0/4,200` flagged visual near-duplicates. As emphasized in the main text, hash screening is a rapid visual check and does not establish absence of semantic overlap or pretraining exposure.
- **Top-7 Reference-Relevance Gradient & Text-Only Judge Stress Test:** Exploratory machine-reference relevance scoring across `4,200` retrieved captions showed mild rank decay in reference support (`1.91` at Rank 1 → `1.67` at Rank 7) alongside rising unmentioned claims (`1.09 → 1.35`; note that reference-unmentioned claims are **not** equated with visual hallucinations). On a `196`-item controlled text-NLI stress test, both `Gemma 3 27B` and `Llama 3.3 70B` scored `196/196 (100%)`—an upper-bound text-NLI sanity check that does not guarantee calibration on open-ended video caption factuality.
- **Downgraded Local `Gemma` `CapST` Reproduction (`BUG-005` Disclosure):** Evaluated across `n = 597` complete 5-arm queries (`6,328/6,360` complete rows; `32` truncated rows on 4 videos containing 18–26 ground-truth objects), local non-official `CapST F1` increased from `A0` to `A1` (`Qwen3.8`: `0.2897 → 0.3017`; `Video-LLaMA`: `0.2281 → 0.2492`) with flat `A1 → A7` curves (`0.3065` / `0.2521`), while length-controlled `Qwen3.8` (`n = 119`, 13–15 words) showed smaller, non-significant shifts (`+0.0031`, `p = 0.783`; `+0.0087`, `p = 0.489`). Because `capst_local_judge.py` silently returned `precision = 1.0` on failed/empty extraction parses and did not store raw judge responses (`BUG-005`), these scores are retained strictly as Tier 3 exploratory records and excluded from primary scientific claims.

---

## S5. Complete Leak-Free Pre-Retrieval Risk Audit & Routing Cost Breakdown

| Model (Bridge `n=600`) | Avg Prompt Chars (`A0 / R1 / R3 / R7`) | Leaky Server `1→0` AUROC *(Tier 4 Barred)* | Clean `PRE_GEOM` `1→0` AUROC ($p_{\text{perm}}$) | Clean `PRE_CONF` `1→0` AUROC [Boot CI] / AUPRC ($n_+$) | Dev Threshold (`Gate A0→R7`) | Test `Gate A0→R7` vs `Always A0` (CGM $p$) |
|---|---|---:|---:|---|---|---|
| `Qwen3.8-27B` | `462 / 546 / 697 / 993` | ~~0.9856~~ | 0.357 (`0.288`) | `0.990 [0.974, 1.000]` / `0.670` (`n+=5`) | `0.250` | `−0.62 pp` (`p=0.157`, `1.006` calls) |
| `Qwen3.5-27B` | `462 / 546 / 697 / 993` | ~~0.9948~~ | N/A (`dev+=1`) | `0.959 [0.922, 0.988]` / `0.129` (`n+=3`) | `0.000` | `0.00 pp` (`p=1.000`, `1.000` calls) |
| `Qwen3.5-9B` | `462 / 546 / 697 / 993` | ~~0.9953~~ | 0.435 (`0.756`) | `0.977 [0.953, 0.997]` / `0.177` (`n+=2`) | `0.000` | `0.00 pp` (`p=1.000`, `1.000` calls) |
| `Mistral-24B` | `462 / 546 / 697 / 993` | ~~0.9735~~ | 0.528 (`0.734`) | `0.904 [0.854, 0.945]` / `0.209` (`n+=14`) | `1.000` | `0.00 pp` (`p=1.000`, `1.080` calls) |
| `Video-LLaMA-7B` | `475 / 558 / 709 / 1,005` | ~~0.6526~~ | 0.449 (`0.457`) | `0.618 [0.477, 0.758]` / `0.125` (`n+=19`) | `0.555` | **`+10.19 pp`** (`p=2.49×10⁻⁵`, `1.898` calls vs `R7` `+9.57 pp` at `1.000` call) |
