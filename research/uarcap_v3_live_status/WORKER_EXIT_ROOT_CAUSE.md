# Worker 退出根因报告（2026-12-11）

- 结论时间：`2026-12-11T13:06:01.553258+00:00`
- 事件：Worker PID 1922161 于 **2026-12-11T08:54:10Z** 退出，GPU 空闲至 **2026-12-11T12:51:58Z**（约 3h58m）。

## 结论

**Worker 不是应用崩溃、OOM、驱动错误或磁盘问题导致退出，而是被 Watchdog 误判为 stall 后 SIGTERM 终止。**

完整因果链：

1. `prep__p2_formal_qfes_assets` 是合法的长任务，且**不按样本写 heartbeat**；最后一次 heartbeat 是任务开始时的 `2026-12-11T08:03:30Z`。
2. 08:54:09Z Watchdog 看到：heartbeat 年龄 **3039.4s**（> 旧阈值 2400s）、GPU 利用率 **0%**、显存 **1894 MiB**（< 2000 阈值）、Worker 身份验证通过、该任务恢复计数 0 → 判定 `STALLED_OR_DEADLOCK` → `BOUNDED_STALL_RECOVERY_OWN_WORKER`。
3. Watchdog 对 PID 1922161 发送 SIGTERM；进程于 **08:54:10Z** 退出。Python 默认 SIGTERM 处理不会执行 orchestrator 的 `save()`，因此 DAG 仍将任务标记为 `RUNNING`，且 `FINAL_ORCHESTRATOR_SUMMARY.json` 不存在。
4. 08:54:19Z Watchdog 执行 `nohup bash run_task_worker.sh ... &` 重启；但该 oneshot service 的 `KillMode=control-group`，service 退出时 systemd 清理整个 cgroup，把刚启动的 Worker 一并杀死；`worker.pid` 始终未被更新（仍为 1922161）。
5. 之后每 30 分钟的巡检都正确识别 `CRASHED_WORKER` 并重复同一个失效的 `nohup` 重启，因此 4 小时内 GPU 一直空闲。

## 证据

- `journalctl --user -u uarcap-v3-watchdog`：08:54:09 `BOUNDED_STALL_RECOVERY_OWN_WORKER` → `Gracefully terminating verified stalled own worker PID=1922161` → 08:54:19 `Restarting V3.0 worker cleanly...` → service `Finished`。
- `WATCHDOG_PATROL_LOG.jsonl`：08:54:09 `heartbeat_age_sec=3039.4`，`gpu_util_pct=0.0`，`mem_used_mb=1894.0`，`own_worker_verified=true`，`stall_recoveries_for_active_task=0`。
- `systemd` journal：16:54:10 CST `Consumed 2h 56min CPU time...`；之后无新的 `Started uarcap-v3-worker.service`。
- `TASK_DAG_LIVE.json` mtime = **16:03:30 CST**（08:03:30Z），证明 SIGTERM 前没有任务完成/失败落盘；`FINAL_ORCHESTRATOR_SUMMARY.json` 不存在。
- `worker.pid` 全程为 1922161，证明 `nohup` 重启从未成功写入新 PID。
- `systemctl show uarcap-v3-watchdog.service -p KillMode` → `control-group`（旧配置）。

## 排除项（有证据）

- **无应用异常**：journal 中无 traceback / `TypeError` / `RuntimeError`；P2 tokenizer 修复在 08:03 已通过真实门槛。
- **无 OOM**：`journalctl -k` 在 08:45–09:10 无 OOM/killed process 记录。
- **无 GPU 驱动错误**：该窗口无 Xid；17:00 之后的 `NVRM API mismatch` 仅来自外部 `nvidia-smi` 客户端（驱动/库路径不匹配），时间在 Worker 退出之后，且 Worker 使用 `nvidia_580_178_libs`。
- **无磁盘/inode 问题**：可用 1.6 TB，inode 使用 2%。
- **无重复调度器/锁冲突**：崩溃时无其他 `server_runner`；GPU 锁可释放。
- **无权限问题**：同一用户下的 systemd 单元与服务日志正常。

## UNKNOWN（无充分证据，不编造）

- 08:23–08:54 之间 GPU 利用率是否**持续**为 0：Watchdog 只有点采样；无法事后证明每一秒的状态。可确认的是 08:54 采样点为 0%、显存 1894 MiB。
- 该 prep 任务若不被杀，精确还需多久完成：被杀时已生成 21/26 个资产（见归档审计），缺失 5 个 `videoufo_full` k7 文件；只能估计“接近完成”，不能给出精确剩余时间。

## 处置

- 孤立 RUNNING 由合法的 `recover_interrupted_running` 处理为 PENDING，并以 attempt 2 重新执行该任务；未修改 DAG 状态为 COMPLETE。
- 21 个已生成的资产均为合法 JSON（各 2990 条），已归档保留为证据；因任务级原子重跑协议，不将它们作为正式完成结果。
- 新 Worker PID **2210664**，2026-12-11T12:51:58Z 启动；原 74 项 COMPLETE_VERIFIED / 63 组评估全部保留。
