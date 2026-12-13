# S05 指标统计量（Estimand）一致性与 METEOR 方向反转整改报告

## 1. 核心发现：同一批预测上 `CORPUS_METEOR` 与 `MEAN_SENTENCE_METEOR` 方向相反

在 `test2690`（`k=7`）的真实官方评测指标上（已由 Codex `K7_METRIC_REPLAY.csv` 重放 Java METEOR 1.5 并与最新 `bb261ee` `public_artifacts/metrics` 逐项核对）：
- **MSR-VTT `F5 − Original`**：
  - `CORPUS_METEOR`：`0.324258 → 0.322747`（**下降 `-0.001511`**）；
  - `MEAN_SENTENCE_METEOR`：`0.399503 → 0.400184`（**上升 `+0.000681`**）。
- **原因**：Java METEOR 1.5 语料级得分通过全语料对齐/块计数充分统计量聚合，并非各视频逐句 METEOR 的算术平均；将逐句配对 Bootstrap 置信区间直接贴在语料级 METEOR 得分上属于**统计量错配（estimand mismatch）**。

## 2. 双库 14 组 `k=7` 实测对照表（`CORPUS_METEOR` vs `MEAN_SENTENCE_METEOR`）

| 数据库 | 方法 | `CIDEr×100` | `CORPUS_METEOR` | `MEAN_SENTENCE_METEOR` | `CORPUS_BLEU_4` | `MEAN_SENTENCE_ROUGE_L` | 相对 Original 方向（Corpus vs Sent METEOR） |
|---|---|---:|---:|---:|---:|---:|---|
| `videoufo_full` | `Original` | 69.3642 | 0.324361 | 0.390664 | 0.479283 | 0.655769 | Baseline |
| `videoufo_full` | `F1` | 69.9431 | 0.325808 | 0.393348 | 0.486023 | 0.660097 | Corpus `+0.001447` (+) / Sent `+0.002684` (+) |
| `videoufo_full` | `F2A` | 70.4309 | 0.325523 | 0.396114 | 0.490878 | 0.662900 | Corpus `+0.001162` (+) / Sent `+0.005450` (+) |
| `videoufo_full` | `F2B` | 70.2985 | 0.324487 | 0.394698 | 0.492923 | 0.663452 | Corpus `+0.000126` (+) / Sent `+0.004034` (+) |
| `videoufo_full` | `F3` | 70.5700 | 0.325890 | 0.397162 | 0.493530 | 0.664037 | Corpus `+0.001529` (+) / Sent `+0.006498` (+) |
| `videoufo_full` | `F4` | 70.7085 | 0.325194 | 0.396185 | 0.493504 | 0.663292 | Corpus `+0.000833` (+) / Sent `+0.005521` (+) |
| `videoufo_full` | `F5` | 70.7920 | 0.326067 | 0.397331 | 0.495616 | 0.664786 | Corpus `+0.001706` (+) / Sent `+0.006666` (+) |
| `msrvtt_orig` | `Original` | 71.6992 | 0.324258 | 0.399503 | 0.500188 | 0.666278 | Baseline |
| `msrvtt_orig` | `F1` | 71.4151 | 0.324179 | 0.400313 | 0.500570 | 0.667824 | Corpus `-0.000079` (-) / Sent `+0.000810` (+) **方向相反** |
| `msrvtt_orig` | `F2A` | 71.0724 | 0.322779 | 0.400068 | 0.498570 | 0.664628 | Corpus `-0.001479` (-) / Sent `+0.000565` (+) **方向相反** |
| `msrvtt_orig` | `F2B` | 70.8893 | 0.322181 | 0.398688 | 0.496243 | 0.663504 | Corpus `-0.002077` (-) / Sent `-0.000815` (-) |
| `msrvtt_orig` | `F3` | 71.0630 | 0.322835 | 0.399240 | 0.498340 | 0.664494 | Corpus `-0.001423` (-) / Sent `-0.000263` (-) |
| `msrvtt_orig` | `F4` | 71.0482 | 0.322768 | 0.400046 | 0.498019 | 0.664904 | Corpus `-0.001490` (-) / Sent `+0.000543` (+) **方向相反** |
| `msrvtt_orig` | `F5` | 71.0201 | 0.322747 | 0.400184 | 0.497425 | 0.664769 | Corpus `-0.001511` (-) / Sent `+0.000681` (+) **方向相反** |

## 3. 代码级强制约束（`stats_analysis.py` + 分析工具包）

- 已在 `stats_analysis.py` 登记 `METRIC_ESTIMAND_CONTRACT` 与 `summarize_metric_estimand_paired`：
  - **`CORPUS_METEOR`**：默认仅输出点估计（`ci_status = POINT_ESTIMATE_ONLY_CORPUS_ESTIMAND`），试图附加逐句 Bootstrap 区间直接抛出 `S05_ESTIMAND_VIOLATION`。
  - **`MEAN_SENTENCE_METEOR`**：明确独立命名，仅对其自身均值做逐视频配对 Bootstrap。
  - **`CORPUS_BLEU`**：仅通过语料级充分统计量重聚合 Bootstrap（`corpus_bleu_cluster_bootstrap_paired`）或仅报点估计，绝不混用逐句 BLEU。
- 实测 MSR-VTT `F5 − Original` `CORPUS_METEOR`：`0.324258 → 0.322747`（`diff=-0.001511`，`ci_status=POINT_ESTIMATE_ONLY_CORPUS_ESTIMAND`）。
- 历史全部官方正式指标原样保留，未覆盖任何已有回执或分数。
