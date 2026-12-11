# UARCap V3.0 当前真实状态(自动生成)

- 生成时间(UTC): `2026-12-11T06:26:11.310004+00:00`
- Worker PID: `1922161`,alive=`True`,心跳年龄 `18.0` s
- 当前任务: `p2__dev300_qfes_gate_and_freeze` 180/300 (0.162 samples/s, ETA 0.21 h)
- 累计有效 GPU 工时: **86.887 h**
- DAG 状态计数: `{'COMPLETE_VERIFIED': 73, 'RUNNING': 1, 'PENDING': 124, 'READY': 51}`
- 已完成评估组: **63**;已完成任务总数 **73**
- 待验证/待评估: **0**
- 最近 24 小时完成任务: **17**;最近 30 分钟: **1**

## 过去 30 分钟新增完成

- `prep__p4a__chain_c_manifests_retrieval_rerank` (P4A, 0.440 GPU-h)

## 最近完成任务

| task_id | state | GPU h | finished_utc |
|---|---|---:|---|
| `prep__p4a__chain_c_manifests_retrieval_rerank` | `COMPLETE_VERIFIED` | 0.440 | 2026-12-11T06:04:33.369665+00:00 |
| `p4a__chain_b_videoufo_500k__original__k5` | `COMPLETE_VERIFIED` | 1.448 | 2026-12-11T05:38:08.309809+00:00 |
| `p4a__chain_b_videoufo_500k__original__k7` | `COMPLETE_VERIFIED` | 1.837 | 2026-12-11T04:10:50.023507+00:00 |
| `p4a__chain_b_videoufo_100k__original__k5` | `COMPLETE_VERIFIED` | 1.413 | 2026-12-11T02:20:09.368001+00:00 |
| `p4a__chain_b_videoufo_100k__original__k7` | `COMPLETE_VERIFIED` | 1.791 | 2026-12-11T00:54:56.293025+00:00 |
| `p4a__chain_b_videoufo_10k__original__k5` | `COMPLETE_VERIFIED` | 1.380 | 2026-12-10T23:07:02.001848+00:00 |
| `p4a__chain_b_videoufo_10k__original__k7` | `COMPLETE_VERIFIED` | 1.730 | 2026-12-10T21:43:47.578605+00:00 |
| `prep__p4a__chain_b_manifests_retrieval_rerank` | `COMPLETE_VERIFIED` | 0.438 | 2026-12-10T19:59:34.181462+00:00 |
| `p5__videoufo_full__fixed_mean_token_matched_ctrl` | `COMPLETE_VERIFIED` | 1.634 | 2026-12-10T19:33:15.811150+00:00 |
| `p5__videoufo_full__a2_marginal_info_gain_adaptive` | `COMPLETE_VERIFIED` | 1.379 | 2026-12-10T17:54:49.336515+00:00 |

## 异常检查

- none detected by deterministic checks

## 阻塞与失败

- 失败任务: 0
- 依赖阻塞: 0
- 主要根因见 `FAILURE_AND_BLOCKER_REPORT.md`。

## 预计剩余时间(仅当前可运行任务)

- 乐观(实测吞吐): 185.67 h
- 基准(DAG 估计): 209.37 h
- 保守(+25%): 261.71 h
- 阻塞任务若解除还需约 0.00 GPU-h(未计入以上 ETA)。

> 本报告只依据 DAG 状态、心跳和已完成资产生成;GPU 100% 占用本身不构成“有效推进”的证据。
