# UARCap V3.0 当前真实状态(自动生成)

- 生成时间(UTC): `2026-12-14T08:27:56.976152+00:00`
- Worker PID: `1334470`,alive=`False`,心跳年龄 `384.8` s
- 任务状态: `—`
- GPU 空闲起点(最后心跳): `2026-12-14T08:21:31.729831+00:00`
- 当前任务: 无
- 累计有效 GPU 工时: **154.944 h**
- DAG 状态计数: `{'COMPLETE_VERIFIED': 130, 'FAILED': 10, 'BLOCKED_BY_DEPENDENCY': 22, 'BLOCKED_BY_ASSET': 8, 'READY': 44, 'PENDING': 35}`
- 已完成评估组: **110**;已完成任务总数 **130**
- 待验证/待评估: **0**
- 最近 24 小时完成任务: **61**;最近 30 分钟: **15**

## 过去 30 分钟新增完成

- `p7__videoufo_full__original__k5` (P7, 0.000 GPU-h)
- `p7__videoufo_full__original__k1` (P7, 0.000 GPU-h)
- `p7__videoufo_full__original__k3` (P7, 0.000 GPU-h)
- `p7__msvd_orig__original__k5` (P7, 0.000 GPU-h)
- `p7__msvd_orig__original__k1` (P7, 0.000 GPU-h)
- `p7__msvd_orig__original__k3` (P7, 0.000 GPU-h)
- `milestone__M9_P4A_INDEP_12` (DELIVERY, 0.000 GPU-h)
- `gate__p6_fusion_decoupled_invariance` (P6, 0.003 GPU-h)
- `p5__videoufo_full__a3_joint_qfes_adaptive` (P5, 0.000 GPU-h)
- `p5__videoufo_100k__a3_joint_qfes_adaptive` (P5, 0.000 GPU-h)
- `milestone__M7_P5_ADAPTIVE_15` (DELIVERY, 0.000 GPU-h)
- `p5__msrvtt_orig__a3_joint_qfes_adaptive` (P5, 0.000 GPU-h)
- `milestone__M6_P3_QFES_SCALES` (DELIVERY, 0.000 GPU-h)
- `milestone__M5_P2_QFES_CORE_24` (DELIVERY, 0.000 GPU-h)
- `milestone__M4_P2_QFES_FREEZE` (DELIVERY, 0.000 GPU-h)

## 最近完成任务

| task_id | state | GPU h | finished_utc |
|---|---|---:|---|
| `p7__videoufo_full__original__k5` | `FAILED` | 0.000 | 2026-12-14T08:21:31.685009+00:00 |
| `p7__videoufo_full__original__k1` | `FAILED` | 0.000 | 2026-12-14T08:21:31.539693+00:00 |
| `p7__videoufo_full__original__k3` | `FAILED` | 0.000 | 2026-12-14T08:21:31.394413+00:00 |
| `p7__msvd_orig__original__k5` | `BLOCKED_BY_ASSET` | 0.000 | 2026-12-14T08:21:31.191746+00:00 |
| `p7__msvd_orig__original__k1` | `BLOCKED_BY_ASSET` | 0.000 | 2026-12-14T08:21:31.133216+00:00 |
| `p7__msvd_orig__original__k3` | `BLOCKED_BY_ASSET` | 0.000 | 2026-12-14T08:21:31.074050+00:00 |
| `milestone__M9_P4A_INDEP_12` | `COMPLETE_VERIFIED` | 0.000 | 2026-12-14T08:21:31.015188+00:00 |
| `gate__p6_fusion_decoupled_invariance` | `COMPLETE_VERIFIED` | 0.003 | 2026-12-14T08:20:50.658525+00:00 |
| `p5__videoufo_full__a3_joint_qfes_adaptive` | `FAILED` | 0.000 | 2026-12-14T08:20:40.790454+00:00 |
| `p5__videoufo_100k__a3_joint_qfes_adaptive` | `FAILED` | 0.000 | 2026-12-14T08:20:11.873224+00:00 |

## 异常检查

- CRITICAL: worker process is not alive
- heartbeat stale: 384.8 s

## 阻塞与失败

- 失败任务: 10
- 依赖阻塞: 22
- 主要根因见 `FAILURE_AND_BLOCKER_REPORT.md`。

## 最近一次故障与恢复

- Worker 退出/恢复详情: `WORKER_EXIT_ROOT_CAUSE.md`、`WORKER_RECOVERY_RECEIPT.json`。
- Watchdog 修复与测试: `WATCHDOG_ROOT_CAUSE.md`、`WATCHDOG_FIX.diff`、`WATCHDOG_TEST_REPORT.json`（5 分钟巡检 + CPU 进度守卫 + systemd-run 独立重启 + 退避/CRITICAL）。
- 当前 Worker: PID `1334470`，alive=`False`，任务状态 `—`。

## 预计剩余时间(仅当前可运行任务)

- 乐观(实测吞吐): 92.60 h
- 基准(DAG 估计): 98.53 h
- 保守(+25%): 123.16 h
- 阻塞任务若解除还需约 37.59 GPU-h(未计入以上 ETA)。

> 本报告只依据 DAG 状态、心跳和已完成资产生成;GPU 100% 占用本身不构成“有效推进”的证据。
