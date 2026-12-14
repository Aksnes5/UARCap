# 安全回滚手册（ROLLBACK_RUNBOOK v2 — P0-5 防旧 249 任务重放）

1. **先停止并禁用旧版 systemd user timer**（防止回滚后旧 Watchdog 重新启动旧 249 任务/P10）：
   ```bash
   systemctl --user disable --now uarcap-v3-watchdog.timer || true
   ```
2. **进入维护窗口并确认无活跃 Worker**（`enter-maintenance` + `status`）。
3. **先 dry-run 预览，再执行带 `--disable-systemd-timer --apply` 的真实回滚**：
   ```bash
   "$PY" "$SRC/research/uarcap_v3_selective_schedule/scripts/rollback_selective_deploy.py" --runtime-root "$RT"
   "$PY" "$SRC/research/uarcap_v3_selective_schedule/scripts/rollback_selective_deploy.py" --runtime-root "$RT" --disable-systemd-timer --apply
   ```
4. **回滚后安全约束**：
   - 保持 `MAINTENANCE_WINDOW.json` 与 `ROLLBACK_HOLD_ACTIVE.json` 生效；
   - **严禁**自动重启旧版 Worker 或重新启用旧版 watchdog timer；
   - `TASK_DAG_LIVE.json`、`DAG_EVENTS.jsonl`、`runs/`、`assets/` 与部署后新产生的预测/指标/回执 100% 保留不受影响。
