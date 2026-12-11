# UARCap V3.0 当前真实状态(自动生成)

- 生成时间(UTC): `2026-12-11T05:55:15.460351+00:00`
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
