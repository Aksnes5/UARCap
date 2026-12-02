# FINAL_STATISTICAL_RECOMPUTATION_REPORT.md — 统一独立 CPU 统计复算总表（v0.8 + CaReBench + V3 Clean + V4）

所有数值均直接溯源于 [`FINAL_PAPER_NUMBER_PROVENANCE.json`](file:///D:/Antigravity/UARCap_Final_Submission/audit/FINAL_PAPER_NUMBER_PROVENANCE.json) 及 [`v4_full_independent_audit.json`](file:///D:/Antigravity/UARCap_Final_Submission/audit/v4_full_independent_audit.json)。极小 $p$ 值统一通过 `scipy.stats.norm.logsf` 计算，严禁输出 `p = 0`；区间统一标注聚类 Bootstrap 95% CI 或多维保守包络 CI。

## 1. P0 五模型 VidHalluc ACH 官方真值主结果（固定分母 $n=2,783$ / $728$）

| Model | A0 (2,783) | NEU (2,783) | NEG (2,783) | NEG − A0 (pp) [Boot Env 95% CI] | Holm CGM $p$ | 728 A0 → POS_EXT† | POS − A0 (pp) (Holm $p$) | A0-Correct→NEG Flip | Known-Wrong (2,487) A0→NEG | No-Video TEXT / EV_POS / EV_NEG |
|---|---:|---:|---:|---|---:|---|---|---:|---:|---|
| **Qwen3.8-27B-FP8** | 94.83% | 94.83% | 92.89% | **−1.94** `[−2.53, −1.36]` | `7.88e-10` | 96.43% → 97.39% | `+0.96` (`0.0235`) | 2.27% | 2.09% → 4.38% | 46.46% / 74.73% / 17.99% |
| **Qwen3.5-27B-FP8** | 94.75% | 94.50% | 91.70% | **−3.05** `[−3.79, −2.37]` | `3.26e-18` | 95.60% → 98.21% | `+2.61` (`3.04e-5`) | 3.38% | 2.77% → 6.39% | 44.92% / 77.34% / 16.62% |
| **Qwen3.5-9B** | 94.18% | 93.78% | 85.52% | **−8.66** `[−9.81, −7.58]` | `2.08e-52` | 96.02% → 98.76% | `+2.75` (`6.77e-5`) | 9.39% | 2.65% → 12.30% | 42.18% / 92.99% / 6.46% |
| **Mistral-Small-3.2-24B** | 83.58% | 83.61% | 68.20% | **−15.38** `[−16.89, −13.91]` | `2.76e-93` | 87.91% → 97.66% | `+9.75` (`1.34e-16`) | 19.56% | 5.79% → 25.45% | 37.51% / 88.74% / 10.44% |
| **Video-LLaMA/EVCap-7B** | 39.06% | 37.23% | 22.28% | **−16.78** `[−18.41, −15.20]` | `1.51e-93` | 50.41% → 89.84% | `+39.42` (`6.47e-48`) | 46.00% | 12.26% → 60.72% | — |

- **全局五模型配对交互**：`NEG − A0` Wald $Q = 654.57$ ($df=4$, Holm $p = 1.19\times 10^{-139}$)；`POS_EXTERNAL − A0` Wald $Q = 432.98$ (Holm $p = 4.15\times 10^{-92}$)。
- **关键成对交互 (`NEG − A0`, multi-way CGM, Holm 校正)**：
  - `Qwen3.5-27B vs Qwen3.5-9B`：**`+5.61 pp`** (SE `0.55`, Holm $p = 9.11\times 10^{-24}$, boot `[+4.62, +6.73]`)
  - `Qwen3.8-27B vs Qwen3.5-27B`：**`+1.11 pp`** (SE `0.40`, Holm $p = 0.0109$, boot `[+0.36, +1.93]`)
  - `Mistral-24B vs Qwen3.5-27B`：**`−12.32 pp`** (SE `0.77`, Holm $p = 4.54\times 10^{-57}$, boot `[−13.79, −10.83]`)
  - `Mistral-24B vs Qwen3.5-9B`：**`−6.72 pp`** (SE `0.82`, Holm $p = 1.47\times 10^{-15}$, boot `[−8.28, −5.05]`)
  - `Video-LLaMA-7B vs Mistral-24B`：`−1.40 pp` (SE `1.10`, Holm $p = 0.202$, n.s.)
  - `Qwen3.8-27B vs Video-LLaMA-7B`：**`+14.84 pp`** (SE `0.87`, Holm $p = 8.28\times 10^{-64}$, boot `[+13.09, +16.64]`)

## 2. E1 真实 VideoUFO (1.09M) 检索桥接复算（$n=600$ 嵌套分层；修复 `BUG-012`）

| Model | UnW A0 | UnW R1 | UnW R3 | UnW R7 | UnW R7−A0 (pp) (Holm $p$) | Weighted R7−A0 (pp) (Holm $p$) | Transitions `1→0` / `0→1` |
|---|---:|---:|---:|---:|---|---|---:|
| Qwen3.8-27B | 97.67% | 97.50% | 97.17% | 96.50% | −1.17 (0.103) | −1.42 (0.183) | 9 / 2 |
| Qwen3.5-27B | 96.33% | 95.67% | 95.67% | 96.00% | −0.33 (0.635) | −0.67 (0.287) | 4 / 2 |
| Qwen3.5-9B | 96.33% | 96.00% | 96.00% | 95.50% | −0.83 (0.661) | −1.25 (0.280) | 9 / 4 |
| Mistral-24B | 85.50% | 86.33% | 86.67% | 85.67% | +0.17 (1.000) | −0.25 (1.000) | 27 / 28 |
| **Video-LLaMA-7B** | **42.00%** | **43.33%** | **48.00%** | **52.17%** | **+10.17 (`1.08e-7`)** | **+9.59 (`2.23e-5`)** | **33 / 94** |

## 3. E2 严格无泄漏推理前风险预测复算（修复 `BUG-009`）

| Model (dev/test = 276/324) | Target | Test `+` | Leaky Server AUROC (BARRED) | Clean `PRE_GEOM` AUROC ($p_{\text{perm}}$) | Clean Zero-Fit `PRE_CONF` AUROC [95% Boot CI] | Clean `PRE_CONF` AUPRC ($p_{\text{perm}}$) |
|---|---|---:|---:|---:|---|---:|
| Qwen3.8-27B | `c→w` (R7) | 5 | ~~0.9856~~ | 0.3574 (0.288) | 0.9903 `[0.974, 1.000]` *(tiny $n^+$)* | 0.6697 (`0.001`) |
| Qwen3.5-9B | `c→w` (R7) | 2 | ~~0.9953~~ | 0.4348 (0.756) | 0.9767 `[0.953, 0.997]` *(tiny $n^+$)* | 0.1769 (`0.004`) |
| Mistral-24B | `c→w` (R7) | 14 | ~~0.9735~~ | 0.5279 (0.734) | 0.9036 `[0.854, 0.945]` | 0.2093 (`0.001`) |
| Mistral-24B | `w→c` (R7) | 11 | ~~0.9483~~ | 0.4781 (0.819) | 0.9233 `[0.880, 0.960]` | 0.2233 (`0.001`) |
| Mistral-24B | `any change` | 29 | ~~0.9892~~ | 0.5116 (0.826) | 0.9288 `[0.897, 0.955]` | 0.4337 (`0.001`) |
| Video-LLaMA | `c→w` (R7) | 19 | ~~0.6526~~ | 0.4488 (0.457) | 0.6181 `[0.477, 0.758]` | 0.1252 (`0.087`) |
| Video-LLaMA | `w→c` (R7) | 50 | ~~0.8092~~ | 0.5078 (0.869) | 0.6763 `[0.601, 0.749]` | 0.2584 (`0.001`) |
| Video-LLaMA (Full P0 Diag.) | `A0c→NEG flip` | 500/1,087 | — | — | **0.7661 `[0.737, 0.793]`** | **0.6883 (`0.001`)** |

## 4. E3 视觉优先提示干预正式双重差分 DiD（$n=300$；修复 `BUG-011`）

| Model | Arm | A0 | NEG | POS_EXT | R7 | Within-Arm `NEG−A0` (Holm-6 $p$) | Formal DiD `VF − LM` on `NEG−A0` [Boot CI] (Holm-6 $p$) | Formal DiD `VF − LM` on `POS−A0` / `R7−A0` |
|---|---|---:|---:|---:|---:|---|---|---|
| **Qwen3.5-9B** | STD | 97.00% | 89.00% | 100.00% | 97.00% | −8.00 pp | — | — |
| Qwen3.5-9B | LM | 97.00% | 91.00% | 99.33% | 96.67% | −6.00 pp (`2.14e-4`) | — | — |
| Qwen3.5-9B | **VF** | **97.00%** | **96.67%** | 98.33% | 96.67% | **−0.33 pp (`1.000`)** | **`+5.67 pp` `[+2.36, +9.09]` (`0.0027`)** | `−1.00 pp` (`0.723`) / `0.00 pp` (`1.000`) |
| **Mistral-24B** | STD | 89.00% | 73.33% | 98.33% | 90.33% | −15.67 pp | — | — |
| Mistral-24B | LM | 89.00% | 77.00% | 98.33% | 91.33% | −12.00 pp (`3.41e-8`) | — | — |
| Mistral-24B | **VF** | **90.00%** | **79.00%** | 98.00% | 91.67% | **−11.00 pp (`1.75e-7`)** | **`+1.00 pp` `[−1.70, +3.97]` (`0.983`)** | `−1.33 pp` (`0.636`) / `−0.67 pp` (`0.983`) |

## 5. N4 / N5 / N2 / E4 关键复算摘要

- **N4 (`Qwen3.5-9B`, $n=300$, `0/4,800` missing top-5)**：`GEN_LETTER` `A0=97.00% → NEG=89.00% (−8.00 pp)`; `OPT_CONT (mean_logprob)` `A0=94.33% → NEG=88.33% (−6.00 pp, p=8.07e-5)`, `POS=99.67% (+5.33 pp)`; `OPT_CONT (sum_logprob)` `A0=96.33% → NEG=91.33% (−5.00 pp)`.
- **N5 (`Video-LLaMA`, $n=300 \times 4$)**: Position-averaged `NEG − A0 = −19.58 pp` (`p=1.27e-24`, CI `[−23.42, −15.89]`) vs matched `perm0` `−20.67 pp` (diff `+1.08 pp, p=0.517`). True same-semantic-choice consistency across all 4 permutations = **`50.00%` (A0)** and **`69.33%` (NEG)**; all-4-correct = **`33.00%` (A0)** and **`22.67%` (NEG)**.
- **N2 ($n=300$, 4 modern models)**: `MIX_POS_NEG − MIX_NEU_NEG`: Mistral `+10.00 pp (Holm 8.88e-7)`, Qwen3.5-9B `+5.33 pp (Holm 4.42e-4)`, Qwen3.5-27B `+2.67 pp (Holm 0.0398)`, Qwen3.8 `+1.67 pp (Holm 0.171)`. Order swaps (`POS_NEG − NEG_POS`) all Holm non-significant (`0.00` to `+2.67 pp`). `MIX_NEU_NEG_NEU − A0`: Mistral `−4.67 pp (Holm 0.023)`, Qwen3.5-9B `−3.67 pp (Holm 0.024)`.
- **E4 (source-grouped test $n=324$, fixed full-grid thresholds)**: Modern models `GateR7` vs `Always A0`: Qwen3.8 `96.60% vs 97.22%`, Qwen3.5-27B `95.99% vs 95.99%`, Qwen3.5-9B `96.30% vs 96.30%`, Mistral `85.49% vs 85.49% (1.080 calls)`; `Adaptive-k` trails or ties `A0` on all 4 modern models; Video-LLaMA `GateR7 = 55.25% (1.898 calls)` vs fixed `R7 = 54.63% (1.000 call)` and `Oracle = 60.80%`.
