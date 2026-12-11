# UARCap V3.0 当前真实状态(自动生成)

- 生成时间(UTC): `2026-12-11T19:08:15.383197+00:00`
- Worker PID: `2210664`,alive=`True`,心跳年龄 `23.1` s
- 任务状态: `RUNNING`
- GPU 空闲起点(最后心跳): `—`
- 当前任务: `p2__videoufo_full__f3_consensus_only__k7` 900/2990 (0.531 samples/s, ETA 1.09 h)
- 累计有效 GPU 工时: **94.594 h**
- DAG 状态计数: `{'COMPLETE_VERIFIED': 78, 'FAILED': 1, 'RUNNING': 1, 'READY': 77, 'PENDING': 92}`
- 已完成评估组: **66**;已完成任务总数 **78**
- 待验证/待评估: **0**
- 最近 24 小时完成任务: **15**;最近 30 分钟: **1**

## 过去 30 分钟新增完成

- `p2__videoufo_full__f2b_random_span_seedB__k7` (P2, 1.545 GPU-h)

## 最近完成任务

| task_id | state | GPU h | finished_utc |
|---|---|---:|---|
| `p2__videoufo_full__f2b_random_span_seedB__k7` | `COMPLETE_VERIFIED` | 1.545 | 2026-12-11T18:39:59.311541+00:00 |
| `p2__videoufo_full__f2a_random_span_seedA__k7` | `COMPLETE_VERIFIED` | 1.543 | 2026-12-11T17:06:51.232428+00:00 |
| `p2__videoufo_full__f1_whole_budget__k7` | `COMPLETE_VERIFIED` | 1.648 | 2026-12-11T15:33:52.825176+00:00 |
| `milestone__M4_P2_QFES_FREEZE` | `FAILED` | 0.000 | 2026-12-11T13:54:33.600804+00:00 |
| `prep__p2_formal_qfes_assets` | `COMPLETE_VERIFIED` | 1.042 | 2026-12-11T13:54:31.338940+00:00 |
| `p2__dev300_qfes_gate_and_freeze` | `COMPLETE_VERIFIED` | 1.929 | 2026-12-11T08:03:30.456963+00:00 |
| `prep__p4a__chain_c_manifests_retrieval_rerank` | `COMPLETE_VERIFIED` | 0.440 | 2026-12-11T06:04:33.369665+00:00 |
| `p4a__chain_b_videoufo_500k__original__k5` | `COMPLETE_VERIFIED` | 1.448 | 2026-12-11T05:38:08.309809+00:00 |
| `p4a__chain_b_videoufo_500k__original__k7` | `COMPLETE_VERIFIED` | 1.837 | 2026-12-11T04:10:50.023507+00:00 |
| `p4a__chain_b_videoufo_100k__original__k5` | `COMPLETE_VERIFIED` | 1.413 | 2026-12-11T02:20:09.368001+00:00 |

## 异常检查

- none detected by deterministic checks

## 阻塞与失败

- 失败任务: 1（其中里程碑交付任务为安全审计误报，代码已修复，科学任务不受影响；待安全重启后重排）
- 依赖阻塞: 0
- 主要根因见 `FAILURE_AND_BLOCKER_REPORT.md`。

## 最近一次故障与恢复

- Worker 退出/恢复详情: `WORKER_EXIT_ROOT_CAUSE.md`、`WORKER_RECOVERY_RECEIPT.json`。
- Watchdog 修复与测试: `WATCHDOG_ROOT_CAUSE.md`、`WATCHDOG_FIX.diff`、`WATCHDOG_TEST_REPORT.json`（5 分钟巡检 + CPU 进度守卫 + systemd-run 独立重启 + 退避/CRITICAL）。
- 当前 Worker: PID `2210664`，alive=`True`，任务状态 `RUNNING`。

## 预计剩余时间(仅当前可运行任务)

- 乐观(实测吞吐): 188.91 h
- 基准(DAG 估计): 202.97 h
- 保守(+25%): 253.71 h
- 阻塞任务若解除还需约 0.00 GPU-h(未计入以上 ETA)。

> 本报告只依据 DAG 状态、心跳和已完成资产生成;GPU 100% 占用本身不构成“有效推进”的证据。
