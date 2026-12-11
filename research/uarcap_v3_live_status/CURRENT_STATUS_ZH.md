# UARCap V3.0 当前真实状态(自动生成)

- 生成时间(UTC): `2026-12-11T13:03:47.991158+00:00`
- Worker PID: `2210664`,alive=`True`,心跳年龄 `709.0` s
- 任务状态: `RUNNING`
- GPU 空闲起点(最后心跳): `—`
- 当前任务: `prep__p2_formal_qfes_assets` None/None (— samples/s, ETA — h)
- 累计有效 GPU 工时: **88.816 h**
- DAG 状态计数: `{'COMPLETE_VERIFIED': 74, 'RUNNING': 1, 'PENDING': 122, 'READY': 52}`
- 已完成评估组: **63**;已完成任务总数 **74**
- 待验证/待评估: **0**
- 最近 24 小时完成任务: **14**;最近 30 分钟: **0**

## 过去 30 分钟新增完成

- 无

## 最近完成任务

| task_id | state | GPU h | finished_utc |
|---|---|---:|---|
| `p2__dev300_qfes_gate_and_freeze` | `COMPLETE_VERIFIED` | 1.929 | 2026-12-11T08:03:30.456963+00:00 |
| `prep__p4a__chain_c_manifests_retrieval_rerank` | `COMPLETE_VERIFIED` | 0.440 | 2026-12-11T06:04:33.369665+00:00 |
| `p4a__chain_b_videoufo_500k__original__k5` | `COMPLETE_VERIFIED` | 1.448 | 2026-12-11T05:38:08.309809+00:00 |
| `p4a__chain_b_videoufo_500k__original__k7` | `COMPLETE_VERIFIED` | 1.837 | 2026-12-11T04:10:50.023507+00:00 |
| `p4a__chain_b_videoufo_100k__original__k5` | `COMPLETE_VERIFIED` | 1.413 | 2026-12-11T02:20:09.368001+00:00 |
| `p4a__chain_b_videoufo_100k__original__k7` | `COMPLETE_VERIFIED` | 1.791 | 2026-12-11T00:54:56.293025+00:00 |
| `p4a__chain_b_videoufo_10k__original__k5` | `COMPLETE_VERIFIED` | 1.380 | 2026-12-10T23:07:02.001848+00:00 |
| `p4a__chain_b_videoufo_10k__original__k7` | `COMPLETE_VERIFIED` | 1.730 | 2026-12-10T21:43:47.578605+00:00 |
| `prep__p4a__chain_b_manifests_retrieval_rerank` | `COMPLETE_VERIFIED` | 0.438 | 2026-12-10T19:59:34.181462+00:00 |
| `p5__videoufo_full__fixed_mean_token_matched_ctrl` | `COMPLETE_VERIFIED` | 1.634 | 2026-12-10T19:33:15.811150+00:00 |

## 异常检查

- heartbeat stale: 709.0 s

## 阻塞与失败

- 失败任务: 0
- 依赖阻塞: 0
- 主要根因见 `FAILURE_AND_BLOCKER_REPORT.md`。

## 预计剩余时间(仅当前可运行任务)

- 乐观(实测吞吐): 185.67 h
- 基准(DAG 估计): 208.47 h
- 保守(+25%): 260.58 h
- 阻塞任务若解除还需约 0.00 GPU-h(未计入以上 ETA)。

> 本报告只依据 DAG 状态、心跳和已完成资产生成;GPU 100% 占用本身不构成“有效推进”的证据。

---

## 本次故障与恢复（2026-12-11，人工更新）

- **Worker 退出根因**：`prep__p2_formal_qfes_assets` 是合法长任务且不写样本 heartbeat；旧 Watchdog 在 08:54:09Z 以 heartbeat 3039s + GPU 0% 误判 stall，SIGTERM 终止 PID 1922161。应用未崩溃、无 OOM、无 Xid。
- **4 小时未恢复根因**：旧脚本在 oneshot service 内用 `nohup` 重启，systemd `KillMode=control-group` 在 service 退出时把新 Worker 一并杀死；之后每 30 分钟重复同一失败。
- **恢复**：12:51:37Z 归档审计孤立任务资产（21/26 合法 JSON，5 个 videoufo_full k7 缺失）；12:51:58Z 新 Worker **PID 2210664** 通过 `systemd-run` 独立单元启动；孤立 RUNNING 由 `recover_interrupted_running` 合法重排为 attempt 2。
- **Watchdog 修复**：5 分钟巡检；CPU 进度守卫（防误杀）；`systemd-run` 独立 cgroup 重启；单实例/GPU 锁/修复版本预检；1/5/15/30 分钟退避；5 次后 CRITICAL。修复提交 `1ad93c1` + `a65ed68`。模拟测试 **14/14 PASS**。
- **当前**：Worker alive；任务 `prep__p2_formal_qfes_assets` 正常运行并持续覆盖资产；GPU 按阶段占用；DAG 74 COMPLETE_VERIFIED / 63 组评估，0 FAILED / 0 BLOCKED；P2 门槛 PASS 保留。
