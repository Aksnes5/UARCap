# 安全任务边界获取与维护窗口操作手册（SAFE_TASK_BOUNDARY_RUNBOOK v2）

## 1. 对旧版 Worker（`1df47f06`）的诚实安全边界说明

旧版生产 Worker 在内存中无任何协作排空钩子，任务落盘后 <1ms 即领取下一任务。因此：
- **`safe_task_boundary_ctrl.py wait-boundary` 默认面对活跃旧 Worker 会返回 `LEGACY_HANDOFF_UNSUPPORTED`（退出码 1）**，绝不伪造零竞态无损热接管。
- 首次部署只允许两种诚实路径：
  1. **保守零中断路径（推荐）**：等旧 Worker 自然退出且 `v3_worker_singleton.lock` 空闲、`find_scheduler_pids == []`，随后直接运行 `wait-boundary`（默认即通过）。
  2. **显式授权受控中断路径（仅当用户明确批准）**：先停止旧版 user watchdog timer、进入维护窗口，再显式传入 `--explicit-accept-controlled-legacy-interrupt --confirm-accept-controlled-interrupt`。工具会动态识别当前实际 `RUNNING` 任务（不写死 P4A 或 PID），强制等待该任务完整落盘（预测 + 回执 + 指标 + DAG `COMPLETE_VERIFIED`），校验 `(pid, proc_starttime, cmdline)` 防 PID 复用，并默认仅在下一任务 `samples_done == 0` / `WAITING_GPU_LOCK` 时才发 `SIGTERM`（若下一任务已推进 >0 样本则拒绝中断）。

## 2. 新版 Worker 部署后的协作排空（100% 零竞态）

部署新版补丁后，所有后续维护只需：
```bash
"$PY" "$SRC/research/uarcap_v3_selective_schedule/scripts/safe_task_boundary_ctrl.py" --runtime-root "$RT" --prod-repo-root "$PROD" request-drain --owner operator --reason maintenance
"$PY" "$SRC/research/uarcap_v3_selective_schedule/scripts/safe_task_boundary_ctrl.py" --runtime-root "$RT" --prod-repo-root "$PROD" enter-maintenance --owner operator --reason maintenance
"$PY" "$SRC/research/uarcap_v3_selective_schedule/scripts/safe_task_boundary_ctrl.py" --runtime-root "$RT" --prod-repo-root "$PROD" wait-boundary --timeout-sec 7200
```
新版 `V3DAGOrchestrator` 在当前任务完整落盘后自动写出 `DRAIN_BOUNDARY_REACHED.json` 并退出 `0`，绝不领取下一任务。
