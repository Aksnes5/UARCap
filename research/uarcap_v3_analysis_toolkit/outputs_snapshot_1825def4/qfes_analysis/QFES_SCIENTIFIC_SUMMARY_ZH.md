# UARCap V3 QFES 正式实验自动分析摘要（中文）

- 生成时间 (UTC)：`2026-12-11T18:03:50.806900+00:00`
- 主分析划分：`test2690`（独立保留测试集；`dev300` 仅用于前置参数选择与门槛验证）
- P2 正式实验完成度：**2 / 24** 组
- 指标边界提示：CIDEr, BLEU-1..4, METEOR, and ROUGE-L measure surface n-gram similarity to reference captions, NOT factual correctness or hallucination rate.

## 1. 当前已完成 P2 核心结果一览（CIDEr ×100）

| 数据库 | k | 方法 | 状态 | dev300 | test2690 | test2990 |
|---|---:|---|---|---:|---:|---:|
| `videoufo_full` | 7 | `original` | `COMPLETE_VERIFIED` | 64.4496 | 69.3642 | 68.5313 |
| `videoufo_full` | 7 | `f1_whole_budget` | `COMPLETE_VERIFIED` | 64.6526 | 69.9431 | 69.0749 |
| `videoufo_full` | 7 | `f2a_random_span_seedA` | `COMPLETE_VERIFIED` | 65.52 | 70.4309 | 69.6137 |
| `videoufo_full` | 7 | `f2b_random_span_seedB` | `PENDING` | — | — | — |
| `videoufo_full` | 7 | `f3_consensus_only` | `PENDING` | — | — | — |
| `videoufo_full` | 7 | `f4_visual_only` | `PENDING` | — | — | — |
| `videoufo_full` | 7 | `f5_qfes_joint` | `PENDING` | — | — | — |
| `videoufo_full` | 5 | `original` | `COMPLETE_VERIFIED` | 65.5194 | 70.5666 | 69.7137 |
| `msrvtt_orig` | 7 | `original` | `COMPLETE_VERIFIED` | 65.9216 | 71.6992 | 70.7923 |
| `msrvtt_orig` | 5 | `original` | `COMPLETE_VERIFIED` | 66.0106 | 71.7738 | 70.8629 |

## 2. 基线一致性与预算公平性核查

- **dev300 Original k=7 跨运行对照**：门禁内运行 `64.1653` vs P0 全量 2990 截取 `64.4496`（205/300 预测完全一致），源于 `eval_mode=False` 忠实复现模式下 Dropout RNG 随样本顺序推进，而非方法改动。
- **dev300 F2A 对照**：门禁内运行 `64.4636` vs 正式 2990 运行截取 `65.52`。正式实验比较统一在同一 2990 顺序下的 `test2690` 划分上进行，不事后挑选有利基线。
- **Token 预算匹配**：dev300 句内删减各方法平均完整 Prompt Token 偏差仅 `0.003103`（约 105.0–105.3 Token），显著低于整句预算对照 F1 的 ~110.2 Token。

## 3. 当前阶段性决策判定

- `videoufo_full` k=7：**PENDING_FORMAL_F5** — Formal QFES (F5) Incomplete — Decision Deferred。
- `videoufo_full` k=5：**PENDING_FORMAL_F5** — Formal QFES (F5) Incomplete — Decision Deferred。
- `msrvtt_orig` k=7：**PENDING_FORMAL_F5** — Formal QFES (F5) Incomplete — Decision Deferred。
- `msrvtt_orig` k=5：**PENDING_FORMAL_F5** — Formal QFES (F5) Incomplete — Decision Deferred。
