# UARCap V3.0 当前真实状态(自动生成)

- 生成时间(UTC): `2026-12-13T22:51:16.563189+00:00`
- Worker PID: `2210664`,alive=`True`,心跳年龄 `5.1` s
- 任务状态: `RUNNING`
- GPU 空闲起点(最后心跳): `—`
- 当前任务: `p4a__chain_c_videoufo_100k__original__k7` 345/2990 (0.462 samples/s, ETA 1.59 h)
- 累计有效 GPU 工时: **146.300 h**
- DAG 状态计数: `{'COMPLETE_VERIFIED': 119, 'FAILED': 4, 'BLOCKED_BY_ASSET': 3, 'BLOCKED_BY_DEPENDENCY': 14, 'RUNNING': 1, 'READY': 50, 'PENDING': 58}`
- 已完成评估组: **105**;已完成任务总数 **119**
- 待验证/待评估: **0**
- 最近 24 小时完成任务: **37**;最近 30 分钟: **1**

## 过去 30 分钟新增完成

- `p4a__chain_c_videoufo_10k__original__k5` (P4A, 1.381 GPU-h)

## 最近完成任务

| task_id | state | GPU h | finished_utc |
|---|---|---:|---|
| `p4a__chain_c_videoufo_10k__original__k5` | `COMPLETE_VERIFIED` | 1.381 | 2026-12-13T22:38:48.683433+00:00 |
| `p4a__chain_c_videoufo_10k__original__k7` | `COMPLETE_VERIFIED` | 1.718 | 2026-12-13T21:15:32.657476+00:00 |
| `milestone__M8_P6_FUSION_12` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-13T19:32:02.822653+00:00 |
| `p6__videoufo_full__f2a_random_span_seedA__k5` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-13T19:32:02.814806+00:00 |
| `p6__videoufo_full__f5_qfes_joint__k5` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-13T19:32:02.807927+00:00 |
| `p6__videoufo_full__original__k5` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-13T19:32:02.800138+00:00 |
| `p6__videoufo_full__f2a_random_span_seedA__k7` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-13T19:32:02.793200+00:00 |
| `p6__videoufo_full__f5_qfes_joint__k7` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-13T19:32:02.785416+00:00 |
| `p6__videoufo_full__original__k7` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-13T19:32:02.778981+00:00 |
| `p6__msrvtt_orig__f2a_random_span_seedA__k5` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-13T19:32:02.770811+00:00 |

## 异常检查

- none detected by deterministic checks

## 阻塞与失败

- 失败任务: 4（其中里程碑交付任务为安全审计误报，代码已修复，科学任务不受影响；待安全重启后重排）
- 依赖阻塞: 14
- 主要根因见 `FAILURE_AND_BLOCKER_REPORT.md`。

## 最近一次故障与恢复

- Worker 退出/恢复详情: `WORKER_EXIT_ROOT_CAUSE.md`、`WORKER_RECOVERY_RECEIPT.json`。
- Watchdog 修复与测试: `WATCHDOG_ROOT_CAUSE.md`、`WATCHDOG_FIX.diff`、`WATCHDOG_TEST_REPORT.json`（5 分钟巡检 + CPU 进度守卫 + systemd-run 独立重启 + 退避/CRITICAL）。
- 当前 Worker: PID `2210664`，alive=`True`，任务状态 `RUNNING`。

## 预计剩余时间(仅当前可运行任务)

- 乐观(实测吞吐): 107.01 h
- 基准(DAG 估计): 124.12 h
- 保守(+25%): 155.16 h
- 阻塞任务若解除还需约 24.16 GPU-h(未计入以上 ETA)。

> 本报告只依据 DAG 状态、心跳和已完成资产生成;GPU 100% 占用本身不构成“有效推进”的证据。
