# UARCap V3.0 当前真实状态(自动生成)

- 生成时间(UTC): `2026-12-11T05:56:57.948588+00:00`
- Worker PID: `2911202`,alive=`True`,心跳年龄 `1025.7` s
- 当前任务: `prep__p4a__chain_c_manifests_retrieval_rerank` None/None (— samples/s, ETA — h)
- 累计有效 GPU 工时: **86.446 h**
- DAG 状态计数: `{'COMPLETE_VERIFIED': 72, 'FAILED': 1, 'BLOCKED_BY_DEPENDENCY': 93, 'RUNNING': 1, 'PENDING': 37, 'READY': 45}`
- 已完成评估组: **63**;已完成任务总数 **72**
- 待验证/待评估: **0**
- 最近 24 小时完成任务: **17**;最近 30 分钟: **1**

## 过去 30 分钟新增完成

- `p4a__chain_b_videoufo_500k__original__k5` (P4A, 1.448 GPU-h)

## 最近完成任务

| task_id | state | GPU h | finished_utc |
|---|---|---:|---|
| `p4a__chain_b_videoufo_500k__original__k5` | `COMPLETE_VERIFIED` | 1.448 | 2026-12-11T05:38:08.309809+00:00 |
| `p4a__chain_b_videoufo_500k__original__k7` | `COMPLETE_VERIFIED` | 1.837 | 2026-12-11T04:10:50.023507+00:00 |
| `p4a__chain_b_videoufo_100k__original__k5` | `COMPLETE_VERIFIED` | 1.413 | 2026-12-11T02:20:09.368001+00:00 |
| `p4a__chain_b_videoufo_100k__original__k7` | `COMPLETE_VERIFIED` | 1.791 | 2026-12-11T00:54:56.293025+00:00 |
| `p4a__chain_b_videoufo_10k__original__k5` | `COMPLETE_VERIFIED` | 1.380 | 2026-12-10T23:07:02.001848+00:00 |
| `p4a__chain_b_videoufo_10k__original__k7` | `COMPLETE_VERIFIED` | 1.730 | 2026-12-10T21:43:47.578605+00:00 |
| `prep__p4a__chain_b_manifests_retrieval_rerank` | `COMPLETE_VERIFIED` | 0.438 | 2026-12-10T19:59:34.181462+00:00 |
| `p5__videoufo_full__fixed_mean_token_matched_ctrl` | `COMPLETE_VERIFIED` | 1.634 | 2026-12-10T19:33:15.811150+00:00 |
| `p5__videoufo_full__a2_marginal_info_gain_adaptive` | `COMPLETE_VERIFIED` | 1.379 | 2026-12-10T17:54:49.336515+00:00 |
| `p5__videoufo_full__a1_query_relevance_adaptive` | `COMPLETE_VERIFIED` | 1.690 | 2026-12-10T16:31:38.604713+00:00 |

## 异常检查

- heartbeat stale: 1025.7 s

## 阻塞与失败

- 失败任务: 1
- 依赖阻塞: 93
- 主要根因见 `FAILURE_AND_BLOCKER_REPORT.md`。

## 预计剩余时间(仅当前可运行任务)

- 乐观(实测吞吐): 97.47 h
- 基准(DAG 估计): 102.65 h
- 保守(+25%): 128.31 h
- 阻塞任务若解除还需约 106.72 GPU-h(未计入以上 ETA)。

> 本报告只依据 DAG 状态、心跳和已完成资产生成;GPU 100% 占用本身不构成“有效推进”的证据。

---

## P2 工程故障修复进展（人工更新，2026-12-11）

- **根因已定位**：X-CLIP 自带 `clip.tokenize(texts, context_length=77, cut=False)` 不支持 OpenAI 风格的 `truncate=`；QFES 适配器在 `eval_adapter.py` 调用 `truncate=True` 触发 `TypeError`。
- **修复分支**：`fix/uarcap-v3-p2-tokenizer-compat-20261211`；提交 `dde3682` + `ac3bd52`；完整 diff 见 `P2_COMPATIBILITY_FIX.diff`。
- **CPU 回归测试**：17/17 PASS（短文本、空/异常输入、77/78 边界、超长、批量、中文、BOS/EOS/padding、dtype/shape/device、OpenAI oracle 等价、真实 dev300 证据片段、缓存一一对应、checkpoint context_length=77）。报告见 `P2_COMPATIBILITY_TEST_REPORT.json`。
- **科学语义**：dev300 真实 QFES 证据（spaCy 分解，5456 条唯一文本）最大 27 tokens，0 条超过 77，因此修复后的 tokenizer 输出与原 `cut=True` 路径**逐位相同**；仅对假想的超长片段恢复 EOT，避免 `argmax` 错误地把 SOT 当作池化位置。
- **P2 门槛复验**：**RUNNING**。P2 已于 2026-12-11T06:07:36Z 在修复版本上重新执行（attempts 已重置为 0，原 3 次失败历史保存在归档与事件日志中）；结果尚待真实 dev300 四层门槛判定，`P2_GATE_RESULT.json` 仍为 `PENDING`，不会伪造 `COMPLETE_VERIFIED`。
- **Worker 交接**：**已执行**（2026-12-11T06:07:36Z）。旧 Worker PID 2911202 在前一任务 `prep__p4a__chain_c_manifests_retrieval_rerank` 完成（输出与回执已落盘）后，于下一个任务仅处于 `WAITING_GPU_LOCK`、无子进程时受控停止；旧任务中断仅为锁等待，已由 `RECOVER_INTERRUPTED_TASK` 重新入队，无真实推理损失。新 Worker PID 1922161 已启动，P2 已排为下一个 GPU 任务并开始执行。见 `WORKER_HANDOVER_REPORT.json`。
- **下游 93 项阻塞**：仅做静态投影，未改 DAG。投影：2 项在 P2 成功后立即可 READY；83 项需等待各自前置 prep；8 项 P9 VidHalluc 因资产缺失独立阻塞（`vidhalluc_ach_mcq_json`、`vidhalluc_base_manifest`、三个 X-CLIP query bank 文件缺失）。见 `BLOCKED_TASK_RECOVERY_REPORT.json`。
- **已保留**：冻结代码 `29ec97d`、原始 FAILED 事件、历史日志、72 项 `COMPLETE_VERIFIED`、全部预测文件及 SHA256。

### 并行交付

- MSR-VTT vs VideoUFO FULL 真实检索案例分析已完成（40 个案例、8 个代表案例、32 张关键帧、全测试集统计），见 `retrieval_case_analysis/`。
