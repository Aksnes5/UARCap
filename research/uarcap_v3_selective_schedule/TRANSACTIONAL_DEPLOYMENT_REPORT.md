# 事务性部署、回滚安全与动态基线说明（TRANSACTIONAL / ROLLBACK / BASELINE）

## 一、事务性预备份部署（`TRANSACTIONAL_DEPLOYMENT_REPORT`）
- **锁内复验（P0-3）**：`deploy_selective_policy.py --apply` 先同时获取 `maintenance_handoff.lock` 与非阻塞 `v3_worker_singleton.lock`，再于锁内重新核验 `MAINTENANCE_WINDOW.json` 新鲜度（<12h）、活跃进程为空及实时 `TASK_DAG_LIVE.json`。
- **预备份先行（P0-4）**：在覆盖第 1 个生产文件之前，校验磁盘余量（>=200 MB）、校验全部目标路径及所有祖先目录无符号链接、校验全部生产文件未含未知本地修改（P0-6），将全部既有目标文件完整备份至 `<runtime_root>/deploy_backups/<deploy_id>/code_backup/`、逐文件核验备份 SHA256、并提前原子落盘 `BACKUP_MANIFEST.json`（状态 `PRE_BACKUP_COMPLETE_DEPLOY_IN_PROGRESS`）与 `FIRST_PRE_SELECTIVE_BACKUP_DIR.json`（首次原始备份指针永不被重复部署覆盖）。
- **步骤日志**：每个文件覆盖、策略写入、DAG 重排均追加 fsync `DEPLOY_JOURNAL.jsonl`。已在第 1、7、14 文件、策略写入与 DAG 写入 5 个节点注入崩溃故障，回滚均 100% 恢复原文件。

## 二、安全回滚与防 249 旧队列重放（`ROLLBACK_SAFETY_REPORT`）
- **备份校验**：回滚前强制校验 `BACKUP_MANIFEST.json` 与每个备份文件的 SHA256，损坏即拒绝回滚。
- **防旧调度重放（P0-5）**：因旧版 `1df47f06` 代码不识别 `ACTIVE_EXECUTION_POLICY.json` 与 `MAINTENANCE_WINDOW.json`，回滚完成后保持 `MAINTENANCE_WINDOW.json`、写入 `ROLLBACK_HOLD_ACTIVE.json`、禁止自动重启 Worker，并通过 `--disable-systemd-timer` 停止并禁用 `uarcap-v3-watchdog.timer`，确保回滚及操作系统重启后均不会重新启动 P10 等旧任务。
- **科研进度零覆盖**：回滚绝不触碰 `TASK_DAG_LIVE.json`、`DAG_EVENTS.jsonl`、`runs/`、`assets/`、`deliveries/`，部署后新完成的科研预测与指标 100% 保留。

## 三、部署时动态基线协议（`DEPLOYMENT_BASELINE_STATE_PROTOCOL`）
- 部署锁内读取实时 `TASK_DAG_LIVE.json` 生成 `<runtime_root>/DEPLOYMENT_BASELINE_STATE.json`，按真实状态将全部 249 任务划分为 `PRE_DEPLOY_COMPLETED`、`PRE_DEPLOY_IN_FLIGHT`、`AUTHORIZED_POST_DEPLOY` 与 `DEFERRED_POST_DEPLOY`。
- 阶段验收程序 `run_selective_stage_and_verify.py` 依据该基线严格豁免部署前已完成任务，绝不将历史进度误报为 `UNAUTHORIZED_POST_DEPLOY` 泄漏，亦绝不借此扩大未来授权范围。
