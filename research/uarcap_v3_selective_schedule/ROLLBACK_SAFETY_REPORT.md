# 安全回滚与防旧 249 调度重放报告（ROLLBACK_SAFETY_REPORT）

## 1. 回滚后为什么绝不能自动启动旧版 Worker？

本轮精选调度通过新增的 `execution_policy.py` 与升级版 `dag_orchestrator.py` / `watchdog.py` 强制执行白名单与 `RESEARCH_HOLD`。
一旦回滚恢复到生产旧版代码（`1df47f06`）：
- 旧版 `dag_orchestrator.py` **不识别** `ACTIVE_EXECUTION_POLICY.json`；
- 旧版 `watchdog.py` **不识别** `MAINTENANCE_WINDOW.json` 与 `RESEARCH_HOLD.json`；
- 如果回滚后旧版 `uarcap-v3-watchdog.timer` 仍处于启用状态，下一次巡检或系统重启将自动拉起旧版 Worker 并继续领取被暂缓的 P10（40 组 D/CF）等旧任务。

## 2. P0-5 强制防重放机制

`scripts/rollback_selective_deploy.py` 已实现五重防线：
1. **备份完整性预验**：逐文件核验 `BACKUP_MANIFEST.json` 中每个备份文件的 SHA256，发现损坏即拒绝恢复。
2. **双锁独占**：回滚前必须同时持有 `maintenance_handoff.lock` 与 `v3_worker_singleton.lock` 且 `MAINTENANCE_WINDOW.json` 有效。
3. **强制保持维护暂停并写回滚暂停锁**：回滚完成后保持 `MAINTENANCE_WINDOW.json`、写出 `ROLLBACK_HOLD_ACTIVE.json`（`auto_worker_restart_forbidden: true`），绝不自动重启 Worker。
4. **禁用旧 systemd timer**：提供 `--disable-systemd-timer` 参数并在回滚命令中默认传入，执行 `systemctl --user disable --now uarcap-v3-watchdog.timer`，确保系统重启也不会唤醒旧版 249 调度。
5. **科研进度零覆盖**：严格不触碰 `TASK_DAG_LIVE.json`、`DAG_EVENTS.jsonl`、`runs/`、`assets/`、`deliveries/`，部署后新完成的科研预测、指标与回执 100% 保留。
