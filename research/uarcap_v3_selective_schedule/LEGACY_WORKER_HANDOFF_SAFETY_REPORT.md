# 旧版 Worker 首次接管安全性分析报告（LEGACY_WORKER_HANDOFF_SAFETY_REPORT）

## 1. 对生产内存中 `1df47f06` Worker 的源码实证结论

逐行核查生产服务器 `HEAD`（`1df47f068129cff4a32b354165048e19a388a6eb`）的 `dag_orchestrator.py` 与 `server_runner.py` 证实：
1. `V3DAGOrchestrator.run_until_complete()` 是紧密 `while True:` 循环：前一项任务持久化 `COMPLETE_VERIFIED` 后，在 **< 1 毫秒** 内即调用 `next_ready_task()` 并标记下一项任务为 `RUNNING`。
2. 旧版 Worker 内存中**不存在**任何外部暂停文件检查（不读 `MAINTENANCE_WINDOW.json`、不读 `DRAIN_AFTER_CURRENT_TASK.json`）、**不重读**磁盘 `TASK_DAG_LIVE.json`、且**未注册**优雅排空信号处理器。
3. 因此，任何仅靠缩短轮询间隔、发信号前读一次 `RUNNING` 状态或看 GPU 利用率的做法都**不能消除竞态**。

## 2. 诚实分级与安全机制

- **默认判定**：`safe_task_boundary_ctrl.py wait-boundary` 面对活跃的未打补丁旧 Worker 时，默认返回 **`LEGACY_HANDOFF_UNSUPPORTED`（退出码 1）**，绝不伪造无损热接管。
- **方案 A（默认零中断保守路径）**：等待旧 Worker 自然退出（`v3_worker_singleton.lock` 释放且 `find_scheduler_pids == []`），全程零中断、零风险。
- **方案 B（显式授权受控中断备选，绝非默认）**：仅当操作者明确传入 `--explicit-accept-controlled-legacy-interrupt --confirm-accept-controlled-interrupt` 时启用：
  1. 先暂停旧版 `uarcap-v3-watchdog.timer` 并写入 `MAINTENANCE_WINDOW.json`；
  2. 动态识别当前正在执行的真实任务（不写死 P4A 或 PID `2210664`），强制等待该任务完整落盘（预测文件 + `RUN_RECEIPT.json` + `METRICS_SPLITS.json` + DAG `COMPLETE_VERIFIED`），绝不打断正在进行的任务；
  3. 跟踪 `(pid, /proc/<pid>/stat starttime, cmdline)` 防止 PID 变更或 PID 复用；
  4. 若旧 Worker 在 <1ms 窗口内已领取下一任务：若为短 CPU 里程碑则等待完成；若为 GPU 推理且 `samples_done > max_discardable_samples`（默认 `0`）则**拒绝发送信号**（`REFUSED_NONZERO_PROGRESS_NEXT_TASK`）；仅当下一任务处于 `0` 样本 / `WAITING_GPU_LOCK` 时才发送 `SIGTERM`；
  5. 任意异常或竞态触发时采用 fail-closed：删除 `MAINTENANCE_BOUNDARY_VERIFIED.json` 并写出 `MAINTENANCE_BOUNDARY_FAILED.json`，严格阻断部署。
- **部署新版补丁之后**：所有后续维护均通过原生协作排空文件 `DRAIN_AFTER_CURRENT_TASK.json` 实现 100% 零竞态任务边界停止。
