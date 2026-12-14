# UARCap V3.0 当前真实状态(自动生成)

- 生成时间(UTC): `2026-12-14T09:59:16.321273+00:00`
- Worker PID: `1346586`,alive=`True`,心跳年龄 `25.1` s
- 任务状态: `RUNNING`
- GPU 空闲起点(最后心跳): `—`
- 当前任务: `p5__videoufo_100k__a3_joint_qfes_adaptive` 375/2990 (0.578 samples/s, ETA 1.26 h)
- 累计有效 GPU 工时: **156.227 h**
- DAG 状态计数: `{'COMPLETE_VERIFIED': 131, 'RUNNING': 1, 'READY': 51, 'BLOCKED_BY_DEPENDENCY': 22, 'BLOCKED_BY_ASSET': 5, 'FAILED': 4, 'PENDING': 35}`
- 已完成评估组: **111**;已完成任务总数 **131**
- 待验证/待评估: **0**
- 最近 24 小时完成任务: **52**;最近 30 分钟: **1**

## 过去 30 分钟新增完成

- `p5__msrvtt_orig__a3_joint_qfes_adaptive` (P5, 1.283 GPU-h)

## 最近完成任务

| task_id | state | GPU h | finished_utc |
|---|---|---:|---|
| `p5__msrvtt_orig__a3_joint_qfes_adaptive` | `COMPLETE_VERIFIED` | 1.283 | 2026-12-14T09:48:26.341681+00:00 |
| `milestone__M9_P4A_INDEP_12` | `COMPLETE_VERIFIED` | 0.000 | 2026-12-14T08:21:31.015188+00:00 |
| `gate__p6_fusion_decoupled_invariance` | `COMPLETE_VERIFIED` | 0.003 | 2026-12-14T08:20:50.658525+00:00 |
| `milestone__M7_P5_ADAPTIVE_15` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-14T08:19:43.077748+00:00 |
| `milestone__M6_P3_QFES_SCALES` | `COMPLETE_VERIFIED` | 0.000 | 2026-12-14T08:19:10.208694+00:00 |
| `milestone__M5_P2_QFES_CORE_24` | `COMPLETE_VERIFIED` | 0.000 | 2026-12-14T08:18:51.501866+00:00 |
| `milestone__M4_P2_QFES_FREEZE` | `COMPLETE_VERIFIED` | 0.000 | 2026-12-14T08:17:44.076511+00:00 |
| `p10__videoufo_500k__d__k7` | `COMPLETE_VERIFIED` | 2.142 | 2026-12-14T07:27:58.531657+00:00 |
| `milestone__M11_P9_VIDHALLUC_6` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-14T05:19:01.799683+00:00 |
| `p9__vidhalluc__qwen35_9b__a3_joint_adaptive` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-14T05:19:01.794581+00:00 |

## 异常检查

- none detected by deterministic checks

## 阻塞与失败

- 失败任务: 4
- 依赖阻塞: 22
- 主要根因见 `FAILURE_AND_BLOCKER_REPORT.md`。

## 最近一次故障与恢复

- Worker 退出/恢复详情: `WORKER_EXIT_ROOT_CAUSE.md`、`WORKER_RECOVERY_RECEIPT.json`。
- Watchdog 修复与测试: `WATCHDOG_ROOT_CAUSE.md`、`WATCHDOG_FIX.diff`、`WATCHDOG_TEST_REPORT.json`（5 分钟巡检 + CPU 进度守卫 + systemd-run 独立重启 + 退避/CRITICAL）。
- 当前 Worker: PID `1346586`，alive=`True`，任务状态 `RUNNING`。

## 预计剩余时间(仅当前可运行任务)

- 乐观(实测吞吐): 95.50 h
- 基准(DAG 估计): 102.00 h
- 保守(+25%): 127.50 h
- 阻塞任务若解除还需约 36.54 GPU-h(未计入以上 ETA)。

> 本报告只依据 DAG 状态、心跳和已完成资产生成;GPU 100% 占用本身不构成“有效推进”的证据。
