# Watchdog 维护模式与主动科研暂停策略（WATCHDOG_MAINTENANCE_POLICY）

## 1. 三类主动暂停状态的识别优先级

新版 `uarcap_qfes/watchdog.py`、`watchdog_recovery.py` 与 `scripts/watchdog_patrol.sh` 在执行任何崩溃判定之前，按以下最高优先级检查主动暂停标记：

| 标记文件 / DAG 终态 | `health_status` | `recommended_action` | `decide()` 动作 | `critical` 标志 | Watchdog 行为 |
|---|---|---|---|---|---|
| `<runtime_root>/MAINTENANCE_WINDOW.json` | `MAINTENANCE_HOLD` | `MAINTENANCE_HOLD_NO_INTERVENTION` | `NO_RESTART` | `False` | 零干预、不重启 Worker、不写 `WATCHDOG_CRITICAL.json` |
| `<runtime_root>/DRAIN_AFTER_CURRENT_TASK.json` + `DRAIN_BOUNDARY_REACHED.json`（Worker 已退出） | `DRAINED_FOR_MAINTENANCE` | `MAINTENANCE_HOLD_NO_INTERVENTION` | `NO_RESTART` | `False` | 零干预、保持安全维护边界 |
| `<runtime_root>/RESEARCH_HOLD.json` 或 `dag_verdict in {"AUTHORIZED_WORK_COMPLETE", "RESEARCH_HOLD"}` | `AUTHORIZED_RESEARCH_HOLD` | `RESEARCH_HOLD_NO_RESTART` | `NO_RESTART` | `False` | 写出 `RESEARCH_HOLD_WATCHDOG_RECEIPT.json`，**绝不重启 Worker、绝不释放暂缓任务、不关闭操作系统或远程访问** |

## 2. Shell 层双保险（`watchdog_patrol.sh`）

即使 Python 决策层未来被误调，`scripts/watchdog_patrol.sh` 在进入 `ATTEMPT_RESTART` 分支前仍执行第二道硬拦截：
```bash
if [[ -f "${RUNTIME_ROOT}/MAINTENANCE_WINDOW.json" || -f "${RUNTIME_ROOT}/RESEARCH_HOLD.json" ]]; then
  log "REFUSE_RESTART_HOLD_MARKER_PRESENT"
  exit 0
fi
```

## 3. Worker 重启与操作系统重启后的持久防误启机制

- `ACTIVE_EXECUTION_POLICY.json` 与 `RESEARCH_HOLD.json` 持久化存储在 `/home/bn/uarcap_v3_runtime/` 磁盘中。
- `server_runner.main()` 在启动时无需任何额外命令行参数即自动加载 `ACTIVE_EXECUTION_POLICY.json`；若检测到 `MAINTENANCE_WINDOW.json` 或（`RESEARCH_HOLD.json` 且无授权 `READY` 任务），立即写出相应心跳并退出码 `0`，**操作系统重启或 systemd timer 唤醒绝不会重新启动 P10 等旧任务**。
- 服务器系统运行、SSH/远程访问及必要状态查询均不受影响。
