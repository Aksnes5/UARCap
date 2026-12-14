# UARCap V3.0 当前真实状态(自动生成)

- 生成时间(UTC): `2026-12-14T14:02:16.052823+00:00`
- Worker PID: `1346586`,alive=`True`,心跳年龄 `14.7` s
- 任务状态: `RUNNING`
- GPU 空闲起点(最后心跳): `—`
- 当前任务: `p7__videoufo_full__original__k1` 105/670 (0.658 samples/s, ETA 0.24 h)
- 累计有效 GPU 工时: **160.393 h**
- DAG 状态计数: `{'COMPLETE_VERIFIED': 137, 'BLOCKED_BY_DEPENDENCY': 22, 'BLOCKED_BY_ASSET': 5, 'FAILED': 4, 'RUNNING': 1, 'READY': 45, 'PENDING': 35}`
- 已完成评估组: **117**;已完成任务总数 **137**
- 待验证/待评估: **4**
- 最近 24 小时完成任务: **55**;最近 30 分钟: **2**

## 过去 30 分钟新增完成

- `p7__videoufo_full__original__k3` (P7, 0.315 GPU-h)
- `p7__msvd_orig__original__k5` (P7, 0.299 GPU-h)

## 最近完成任务

| task_id | state | GPU h | finished_utc |
|---|---|---:|---|
| `p7__videoufo_full__original__k3` | `COMPLETE_VERIFIED` | 0.315 | 2026-12-14T13:59:35.412493+00:00 |
| `p7__msvd_orig__original__k5` | `COMPLETE_VERIFIED` | 0.299 | 2026-12-14T13:40:34.146718+00:00 |
| `p7__msvd_orig__original__k1` | `COMPLETE_VERIFIED` | 0.248 | 2026-12-14T13:22:33.133209+00:00 |
| `p7__msvd_orig__original__k3` | `COMPLETE_VERIFIED` | 0.267 | 2026-12-14T13:07:36.189239+00:00 |
| `p5__videoufo_full__a3_joint_qfes_adaptive` | `COMPLETE_VERIFIED` | 1.571 | 2026-12-14T12:51:28.698221+00:00 |
| `p5__videoufo_100k__a3_joint_qfes_adaptive` | `COMPLETE_VERIFIED` | 1.466 | 2026-12-14T11:16:48.323283+00:00 |
| `p5__msrvtt_orig__a3_joint_qfes_adaptive` | `COMPLETE_VERIFIED` | 1.283 | 2026-12-14T09:48:26.341681+00:00 |
| `milestone__M9_P4A_INDEP_12` | `COMPLETE_VERIFIED` | 0.000 | 2026-12-14T08:21:31.015188+00:00 |
| `gate__p6_fusion_decoupled_invariance` | `COMPLETE_VERIFIED` | 0.003 | 2026-12-14T08:20:50.658525+00:00 |
| `milestone__M7_P5_ADAPTIVE_15` | `BLOCKED_BY_DEPENDENCY` | 0.000 | 2026-12-14T08:19:43.077748+00:00 |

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

- 乐观(实测吞吐): 92.89 h
- 基准(DAG 估计): 98.88 h
- 保守(+25%): 123.59 h
- 阻塞任务若解除还需约 36.54 GPU-h(未计入以上 ETA)。

> 本报告只依据 DAG 状态、心跳和已完成资产生成;GPU 100% 占用本身不构成“有效推进”的证据。
