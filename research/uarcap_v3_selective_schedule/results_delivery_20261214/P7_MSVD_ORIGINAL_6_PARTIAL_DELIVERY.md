# P7 MSVD 六组 Original 基线阶段性交付报告（非完整 M10）

- 生成时间 (UTC): `2026-12-14T14:59:48.466179+00:00`
- 阶段状态: `P7_MSVD_ORIGINAL_6_PARTIAL_ONLY`（已完成 `6/6`）
- 原 `milestone__M10_P7_MSVD_14` 状态: **`DEFERRED_NOT_COMPLETE`**（DAG 状态 `BLOCKED_BY_DEPENDENCY`；8 项 QFES/F2A 已主动暂缓，绝不伪造 M10 完成）

| Task ID | DAG State | N | CIDEr ×100 | BLEU-4 | METEOR | ROUGE-L |
|---|---|---:|---:|---:|---:|---:|
| `p7__msvd_orig__original__k1` | `COMPLETE_VERIFIED` | `670` | `157.1885` | `0.702874` | `0.472504` | `0.841507` |
| `p7__msvd_orig__original__k3` | `COMPLETE_VERIFIED` | `670` | `156.2894` | `0.697762` | `0.469726` | `0.84008` |
| `p7__msvd_orig__original__k5` | `COMPLETE_VERIFIED` | `670` | `154.591` | `0.694491` | `0.466533` | `0.834108` |
| `p7__videoufo_full__original__k1` | `COMPLETE_VERIFIED` | `670` | `154.15` | `0.698924` | `0.466776` | `0.83493` |
| `p7__videoufo_full__original__k3` | `COMPLETE_VERIFIED` | `670` | `155.5125` | `0.700906` | `0.470862` | `0.837826` |
| `p7__videoufo_full__original__k5` | `COMPLETE_VERIFIED` | `670` | `147.1326` | `0.65556` | `0.452811` | `0.821538` |

## MSVD 外部验证防污染隔离声明
- 本报告仅汇总整体指标，不包含 `test670` 逐样本预测文本，避免后续新方法开发阶段间接调参污染外部验证集。
- 历史暴露状态登记：`UNKNOWN_MUST_VERIFY_PRIOR_LOGS`；如历史研究曾使用 MSVD 测试标签进行方法选择，必须如实记录并为新方法寻找额外未接触外部验证集。
