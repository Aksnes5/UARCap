# UARCap V3.0 当前真实状态(自动生成)

- 生成时间(UTC): `2026-12-14T07:26:12.303479+00:00`
- Worker PID: `2210664`,alive=`True`,心跳年龄 `17.9` s
- 任务状态: `RUNNING`
- GPU 空闲起点(最后心跳): `—`
- 当前任务: `p10__videoufo_500k__d__k7` 2955/2990 (0.387 samples/s, ETA 0.03 h)
- 累计有效 GPU 工时: **152.800 h**
- DAG 状态计数: `{'COMPLETE_VERIFIED': 124, 'FAILED': 15, 'BLOCKED_BY_ASSET': 8, 'BLOCKED_BY_DEPENDENCY': 22, 'RUNNING': 1, 'READY': 44, 'PENDING': 35}`
- 已完成评估组: **109**;已完成任务总数 **124**
- 待验证/待评估: **0**
- 最近 24 小时完成任务: **59**;最近 30 分钟: **0**

## 过去 30 分钟新增完成

- 无

## 最近完成任务

| task_id | state | GPU h | finished_utc |
|---|---|---:|---|
| `milestone__M11_P9_VIDHALLUC_6` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-14T05:19:01.799683+00:00 |
| `p9__vidhalluc__qwen35_9b__a3_joint_adaptive` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-14T05:19:01.794581+00:00 |
| `p9__vidhalluc__qwen35_9b__f2a_random_span` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-14T05:19:01.788564+00:00 |
| `p9__vidhalluc__qwen35_9b__f5_qfes_span` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-14T05:19:01.783348+00:00 |
| `p9__vidhalluc__mistral__a3_joint_adaptive` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-14T05:19:01.777369+00:00 |
| `p9__vidhalluc__mistral__f2a_random_span` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-14T05:19:01.772238+00:00 |
| `p9__vidhalluc__mistral__f5_qfes_span` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-14T05:19:01.766376+00:00 |
| `gate__p9_vidhalluc_assets_and_manifest` | `BLOCKED_BY_ASSET` | 0.000 | 2026-12-14T05:19:01.761398+00:00 |
| `p7__videoufo_full__f2a_random_span_seedA__k5` | `FAILED` | 0.000 | 2026-12-14T05:19:01.697285+00:00 |
| `p7__videoufo_full__f5_qfes_joint__k5` | `BLOCKED_BY_ASSET` | 0.000 | 2026-12-14T05:18:40.779752+00:00 |

## 异常检查

- none detected by deterministic checks

## 阻塞与失败

- 失败任务: 15（其中里程碑交付任务为安全审计误报，代码已修复，科学任务不受影响；待安全重启后重排）
- 依赖阻塞: 22
- 主要根因见 `FAILURE_AND_BLOCKER_REPORT.md`。

## 最近一次故障与恢复

- Worker 退出/恢复详情: `WORKER_EXIT_ROOT_CAUSE.md`、`WORKER_RECOVERY_RECEIPT.json`。
- Watchdog 修复与测试: `WATCHDOG_ROOT_CAUSE.md`、`WATCHDOG_FIX.diff`、`WATCHDOG_TEST_REPORT.json`（5 分钟巡检 + CPU 进度守卫 + systemd-run 独立重启 + 退避/CRITICAL）。
- 当前 Worker: PID `2210664`，alive=`True`，任务状态 `RUNNING`。

## 预计剩余时间(仅当前可运行任务)

- 乐观(实测吞吐): 92.45 h
- 基准(DAG 估计): 98.53 h
- 保守(+25%): 123.16 h
- 阻塞任务若解除还需约 40.66 GPU-h(未计入以上 ETA)。

> 本报告只依据 DAG 状态、心跳和已完成资产生成;GPU 100% 占用本身不构成“有效推进”的证据。
