# 安全回滚手册（ROLLBACK_RUNBOOK）

## 1. 回滚铁律

1. **绝不覆盖部署后新产生的科研进度**：回滚程序仅恢复代码文件与部署前策略配置，**绝不触碰** `TASK_DAG_LIVE.json`、`runs/`、`assets/`、`deliveries/` 及任何新生成的预测、指标或回执。
2. **绝不执行 `git reset --hard` 或 `git checkout -f`**，严格保护生产本地 `configs/server_paths.json` 与符号链接。
3. **必须在维护窗口且无活跃 Worker 时执行**。

## 2. 执行步骤

```bash
# 1. 进入维护窗口并确保无活跃 Worker
python /tmp/uarcap_selective_src_20261214/research/uarcap_v3_selective_schedule/scripts/safe_task_boundary_ctrl.py \
  --runtime-root /home/bn/uarcap_v3_runtime enter-maintenance --owner operator --reason rollback

# 2. Dry-run 预览回滚清单（默认只读）
PYTHONPATH=/tmp/uarcap_selective_src_20261214/research/uarcap_query_guided_selection/src:/tmp/uarcap_selective_src_20261214/research \
/home/bn/uarcap_v3_runtime/venv_preflight/bin/python \
  /tmp/uarcap_selective_src_20261214/research/uarcap_v3_selective_schedule/scripts/rollback_selective_deploy.py \
  --runtime-root /home/bn/uarcap_v3_runtime

# 3. 确认无误后执行真实回滚
PYTHONPATH=/tmp/uarcap_selective_src_20261214/research/uarcap_query_guided_selection/src:/tmp/uarcap_selective_src_20261214/research \
/home/bn/uarcap_v3_runtime/venv_preflight/bin/python \
  /tmp/uarcap_selective_src_20261214/research/uarcap_v3_selective_schedule/scripts/rollback_selective_deploy.py \
  --runtime-root /home/bn/uarcap_v3_runtime --apply
```

## 3. 回滚结果校验

- 回滚自动在 `<runtime_root>/deploy_backups/<deploy_id>/ROLLBACK_RECEIPT.json` 写出回执，明确记录：
  - `dag_live_untouched: true`
  - `runs_dir_untouched: true`
  - `assets_dir_untouched: true`
- 验证 `configs/server_paths.json` 与 `manifests` 符号链接未受影响，然后决定保持 `MAINTENANCE_WINDOW.json` 或恢复原服务。
