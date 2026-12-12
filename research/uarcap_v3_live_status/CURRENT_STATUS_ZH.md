# UARCap V3.0 当前真实状态(自动生成)

- 生成时间(UTC): `2026-12-12T17:29:15.772474+00:00`
- Worker PID: `2210664`,alive=`True`,心跳年龄 `12.7` s
- 任务状态: `RUNNING`
- GPU 空闲起点(最后心跳): `—`
- 当前任务: `p2__msrvtt_orig__f3_consensus_only__k5` 390/2990 (0.745 samples/s, ETA 0.97 h)
- 累计有效 GPU 工时: **117.147 h**
- DAG 状态计数: `{'COMPLETE_VERIFIED': 96, 'FAILED': 1, 'RUNNING': 1, 'READY': 59, 'PENDING': 92}`
- 已完成评估组: **84**;已完成任务总数 **96**
- 待验证/待评估: **0**
- 最近 24 小时完成任务: **19**;最近 30 分钟: **1**

## 过去 30 分钟新增完成

- `p2__msrvtt_orig__f2b_random_span_seedB__k5` (P2, 1.075 GPU-h)

## 最近完成任务

| task_id | state | GPU h | finished_utc |
|---|---|---:|---|
| `p2__msrvtt_orig__f2b_random_span_seedB__k5` | `COMPLETE_VERIFIED` | 1.075 | 2026-12-12T17:20:30.696575+00:00 |
| `p2__msrvtt_orig__f2a_random_span_seedA__k5` | `COMPLETE_VERIFIED` | 1.076 | 2026-12-12T16:15:35.464659+00:00 |
| `p2__msrvtt_orig__f1_whole_budget__k5` | `COMPLETE_VERIFIED` | 1.050 | 2026-12-12T15:10:36.824507+00:00 |
| `p2__msrvtt_orig__f5_qfes_joint__k7` | `COMPLETE_VERIFIED` | 1.192 | 2026-12-12T14:07:12.735837+00:00 |
| `p2__msrvtt_orig__f4_visual_only__k7` | `COMPLETE_VERIFIED` | 1.191 | 2026-12-12T12:55:17.632742+00:00 |
| `p2__msrvtt_orig__f3_consensus_only__k7` | `COMPLETE_VERIFIED` | 1.193 | 2026-12-12T11:43:24.217815+00:00 |
| `p2__msrvtt_orig__f2b_random_span_seedB__k7` | `COMPLETE_VERIFIED` | 1.193 | 2026-12-12T10:31:24.754419+00:00 |
| `p2__msrvtt_orig__f2a_random_span_seedA__k7` | `COMPLETE_VERIFIED` | 1.192 | 2026-12-12T09:19:25.087752+00:00 |
| `p2__msrvtt_orig__f1_whole_budget__k7` | `COMPLETE_VERIFIED` | 1.199 | 2026-12-12T08:07:28.656214+00:00 |
| `p2__videoufo_full__f5_qfes_joint__k5` | `COMPLETE_VERIFIED` | 1.255 | 2026-12-12T06:55:06.108027+00:00 |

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

- 乐观(实测吞吐): 154.25 h
- 基准(DAG 估计): 178.22 h
- 保守(+25%): 222.77 h
- 阻塞任务若解除还需约 0.00 GPU-h(未计入以上 ETA)。

> 本报告只依据 DAG 状态、心跳和已完成资产生成;GPU 100% 占用本身不构成“有效推进”的证据。
