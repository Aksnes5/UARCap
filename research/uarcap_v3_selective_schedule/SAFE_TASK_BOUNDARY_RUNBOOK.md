# 安全任务边界获取与维护窗口操作手册（SAFE_TASK_BOUNDARY_RUNBOOK）

## 1. 核心原则

严禁仅凭 `nvidia-smi` 看到 GPU 短暂 0% 利用率，就认为已经取得安全维护窗口；严禁中断正在执行的 `p4a__chain_c_videoufo_500k__original__k5`。

本方案区分两种场景：
- **场景 A（首次接管旧版常驻 Worker PID `2210664`）**：旧 Worker 内存中尚无 `DRAIN_AFTER_CURRENT_TASK.json` 协作排空逻辑，必须通过 `safe_task_boundary_ctrl.py wait-boundary --legacy-worker-handoff` 在 `p4a__chain_c_videoufo_500k__original__k5` 持久化完成后的精确边界安全接管。
- **场景 B（部署本轮补丁后的所有后续维护）**：新版 Worker 在领取每项新任务前自动检查 `<runtime_root>/DRAIN_AFTER_CURRENT_TASK.json`，在当前任务正常结束并落盘后自动写入 `DRAIN_BOUNDARY_REACHED.json` 并退出（退出码 0），无需任何信号干预。

## 2. 首次接管旧 Worker（PID 2210664）的标准步骤

1. **写入维护窗口标记并检查当前运行态**（防止 Watchdog 将维护误判为故障重启）：
   ```bash
   python /tmp/uarcap_selective_src_20261214/research/uarcap_v3_selective_schedule/scripts/safe_task_boundary_ctrl.py \
     --runtime-root /home/bn/uarcap_v3_runtime enter-maintenance \
     --owner claude_code --reason selective_contraction_20261214
   ```
   > 若 `systemctl --user is-active uarcap-v3-watchdog.timer` 为 `active`（旧版 `watchdog_patrol.sh` 尚不识别 `MAINTENANCE_WINDOW.json`），在首次部署前先临时暂停该 user timer：`systemctl --user stop uarcap-v3-watchdog.timer`，部署新版 `watchdog_patrol.sh` 后再恢复！

2. **等待 `p4a__chain_c_videoufo_500k__original__k5` 自然完成并落盘**：
   ```bash
   python /tmp/uarcap_selective_src_20261214/research/uarcap_v3_selective_schedule/scripts/safe_task_boundary_ctrl.py \
     --runtime-root /home/bn/uarcap_v3_runtime wait-boundary \
     --wait-for-task p4a__chain_c_videoufo_500k__original__k5 \
     --legacy-worker-handoff --allow-legacy-sigterm --timeout-sec 5400
   ```
   该工具严格执行以下门禁：
   - 核验 `MAINTENANCE_WINDOW.json` 已存在；
   - 轮询确认 `p4a__chain_c_videoufo_500k__original__k5` 在 `TASK_DAG_LIVE.json` 中已变为 `COMPLETE_VERIFIED`，且 `runs/p4a__chain_c_videoufo_500k__original__k5/{RUN_RECEIPT.json,METRICS_SPLITS.json}` 均已落盘；
   - 若正在执行快速 CPU 里程碑（如 `milestone__M9_P4A_INDEP_12`），等待其完成；
   - 通过 `verify_own_worker_process(pid, runtime_root)` 验证 `/proc/<pid>/cmdline` 确属本 V3 Worker 后，仅发送一次 `SIGTERM`，并确认 `find_scheduler_pids == []` 及 `TASK_DAG_LIVE.json` JSON 合法，写出 `MAINTENANCE_BOUNDARY_VERIFIED.json`。

3. **边界失败时的阻断规则**：
   - 若工具返回 `"ok": false`（例如 `REFUSED_UNVERIFIED_WORKER_PID` 或超时），**立即停止部署并上报日志**，绝不强行 `kill -9` 或在 Worker 活跃时修改代码/DAG。

## 3. 新版 Worker 的协作排空（后续维护）

```bash
python /home/bn/UARCap_v3_repo/research/uarcap_v3_selective_schedule/scripts/safe_task_boundary_ctrl.py \
  --runtime-root /home/bn/uarcap_v3_runtime request-drain --owner operator --reason routine_maintenance
python /home/bn/UARCap_v3_repo/research/uarcap_v3_selective_schedule/scripts/safe_task_boundary_ctrl.py \
  --runtime-root /home/bn/uarcap_v3_runtime enter-maintenance --owner operator --reason routine_maintenance
python /home/bn/UARCap_v3_repo/research/uarcap_v3_selective_schedule/scripts/safe_task_boundary_ctrl.py \
  --runtime-root /home/bn/uarcap_v3_runtime wait-boundary --timeout-sec 7200
```

## 4. 不可违反的资源锁约定

- 绝不删除或绕过 `/home/bn/videoufo_research/gpu.lock`。
- 部署与回滚仅使用独立的 `<runtime_root>/maintenance_handoff.lock` 租约。
- 绝不允许同时运行两个 `uarcap_qfes.server_runner` 进程。
