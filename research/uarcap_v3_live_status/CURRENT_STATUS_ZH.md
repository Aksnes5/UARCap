# UARCap V3.0 当前真实状态(自动生成)

- 生成时间(UTC): `2026-12-13T17:17:16.141101+00:00`
- Worker PID: `2210664`,alive=`True`,心跳年龄 `3.9` s
- 任务状态: `RUNNING`
- GPU 空闲起点(最后心跳): `—`
- 当前任务: `p3__videoufo_500k__f5_qfes_joint__k5` 660/2990 (0.666 samples/s, ETA 0.97 h)
- 累计有效 GPU 工时: **140.700 h**
- DAG 状态计数: `{'COMPLETE_VERIFIED': 115, 'FAILED': 2, 'RUNNING': 1, 'READY': 58, 'PENDING': 73}`
- 已完成评估组: **101**;已完成任务总数 **115**
- 待验证/待评估: **0**
- 最近 24 小时完成任务: **21**;最近 30 分钟: **1**

## 过去 30 分钟新增完成

- `p3__videoufo_500k__f2a_random_span_seedA__k7` (P3, 1.539 GPU-h)

## 最近完成任务

| task_id | state | GPU h | finished_utc |
|---|---|---:|---|
| `p3__videoufo_500k__f2a_random_span_seedA__k7` | `COMPLETE_VERIFIED` | 1.539 | 2026-12-13T17:00:43.757355+00:00 |
| `p3__videoufo_500k__f5_qfes_joint__k7` | `COMPLETE_VERIFIED` | 1.533 | 2026-12-13T15:27:58.699136+00:00 |
| `p3__videoufo_250k__f2a_random_span_seedA__k5` | `COMPLETE_VERIFIED` | 1.252 | 2026-12-13T13:55:35.542961+00:00 |
| `p3__videoufo_250k__f5_qfes_joint__k5` | `COMPLETE_VERIFIED` | 1.251 | 2026-12-13T12:40:03.080473+00:00 |
| `p3__videoufo_250k__f2a_random_span_seedA__k7` | `COMPLETE_VERIFIED` | 1.524 | 2026-12-13T11:24:34.149080+00:00 |
| `p3__videoufo_250k__f5_qfes_joint__k7` | `COMPLETE_VERIFIED` | 1.527 | 2026-12-13T09:52:44.003269+00:00 |
| `p3__videoufo_100k__f2a_random_span_seedA__k5` | `COMPLETE_VERIFIED` | 1.234 | 2026-12-13T08:20:40.330166+00:00 |
| `p3__videoufo_100k__f5_qfes_joint__k5` | `COMPLETE_VERIFIED` | 1.237 | 2026-12-13T07:06:12.444220+00:00 |
| `p3__videoufo_100k__f2a_random_span_seedA__k7` | `COMPLETE_VERIFIED` | 1.499 | 2026-12-13T05:51:33.596376+00:00 |
| `p3__videoufo_100k__f5_qfes_joint__k7` | `COMPLETE_VERIFIED` | 1.494 | 2026-12-13T04:21:13.073712+00:00 |

## 异常检查

- none detected by deterministic checks

## 阻塞与失败

- 失败任务: 2（其中里程碑交付任务为安全审计误报，代码已修复，科学任务不受影响；待安全重启后重排）
- 依赖阻塞: 0
- 主要根因见 `FAILURE_AND_BLOCKER_REPORT.md`。

## 最近一次故障与恢复

- Worker 退出/恢复详情: `WORKER_EXIT_ROOT_CAUSE.md`、`WORKER_RECOVERY_RECEIPT.json`。
- Watchdog 修复与测试: `WATCHDOG_ROOT_CAUSE.md`、`WATCHDOG_FIX.diff`、`WATCHDOG_TEST_REPORT.json`（5 分钟巡检 + CPU 进度守卫 + systemd-run 独立重启 + 退避/CRITICAL）。
- 当前 Worker: PID `2210664`，alive=`True`，任务状态 `RUNNING`。

## 预计剩余时间(仅当前可运行任务)

- 乐观(实测吞吐): 131.52 h
- 基准(DAG 估计): 153.94 h
- 保守(+25%): 192.43 h
- 阻塞任务若解除还需约 0.00 GPU-h(未计入以上 ETA)。

> 本报告只依据 DAG 状态、心跳和已完成资产生成;GPU 100% 占用本身不构成“有效推进”的证据。
