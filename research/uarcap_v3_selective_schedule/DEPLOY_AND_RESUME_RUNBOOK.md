# 精选调度策略部署与显式恢复手册（DEPLOY_AND_RESUME_RUNBOOK）

## 1. 严禁事项

- 严禁在 `/home/bn/UARCap_v3_repo` 执行 `git reset --hard`、`git checkout -f`、`git clean -fd` 或整目录覆盖。
- 严禁覆盖生产本地配置 `research/uarcap_query_guided_selection/configs/server_paths.json`。
- 严禁触碰本地符号链接 `manifests` 与 `research/original_paper_faithful_baseline`。
- 严禁修改或重跑已完成的 122 项历史预测与回执。

## 2. 标准部署流程（全确定性脚本，服务器无需编写代码）

1. **隔离目录拉取固定版本源码**（不切换生产仓库分支）：
   ```bash
   rm -rf /tmp/uarcap_selective_src_20261214
   git clone --depth 1 --branch antigravity/uarcap-v3-selective-research-schedule-20261214 \
     https://github.com/Aksnes5/UARCap.git /tmp/uarcap_selective_src_20261214
   git -C /tmp/uarcap_selective_src_20261214 rev-parse HEAD
   ```
2. **只读预检**（核验 SHA、本地软链、P5 A3 上游效用资产、Vicuna 本地目录、MSVD 资产）：
   ```bash
   PYTHONPATH=/tmp/uarcap_selective_src_20261214/research/uarcap_query_guided_selection/src:/tmp/uarcap_selective_src_20261214/research \
   /home/bn/uarcap_v3_runtime/venv_preflight/bin/python \
     /tmp/uarcap_selective_src_20261214/research/uarcap_v3_selective_schedule/scripts/preflight_selective_prod.py \
     --runtime-root /home/bn/uarcap_v3_runtime \
     --prod-repo-root /home/bn/UARCap_v3_repo \
     --source-repo-root /tmp/uarcap_selective_src_20261214
   ```
3. **零 GPU 执行补充证据导出与 P5 A3 资产构建**（可与 P4A 末尾并行，零 GPU 负载）：
   - 导出 1112 missing keys 五组分类、F4/F5 逐视频 token、2×2 对齐与全量 2990 URL 核查：
     `export_minimal_per_video_diagnostics.py`
   - 零 GPU 构建三库 P5 A3 证据包（先 dry-run 再 `--write`）：
     `build_p5_a3_assets.py`
4. **获取安全任务边界**（见 `SAFE_TASK_BOUNDARY_RUNBOOK.md`）。
5. **白名单增量部署（先 dry-run 核对，再 `--apply`）**：
   ```bash
   PYTHONPATH=/tmp/uarcap_selective_src_20261214/research/uarcap_query_guided_selection/src:/tmp/uarcap_selective_src_20261214/research \
   /home/bn/uarcap_v3_runtime/venv_preflight/bin/python \
     /tmp/uarcap_selective_src_20261214/research/uarcap_v3_selective_schedule/scripts/deploy_selective_policy.py \
     --source-repo-root /tmp/uarcap_selective_src_20261214 \
     --prod-repo-root /home/bn/UARCap_v3_repo \
     --runtime-root /home/bn/uarcap_v3_runtime --apply
   ```
   - 自动将所有拟修改旧文件完整备份至 `<runtime_root>/deploy_backups/<deploy_id>/`；
   - 安装 `<runtime_root>/ACTIVE_EXECUTION_POLICY.json`；
   - 仅重排 8 项可恢复授权任务（`M4/M5/M6`、`gate__p6_fusion_decoupled_invariance`、3 项 P5 A3、`M7`），绝不触碰 122 项已完成任务与 110 项暂缓任务。
6. **退出维护窗口并启动精选调度 Worker**：
   - 执行 `safe_task_boundary_ctrl.py exit-maintenance`；
   - 启动 `watchdog_patrol.sh`（或恢复 user timer `systemctl --user start uarcap-v3-watchdog.timer`），由单例锁与 `verify_fixed_code()` 启动唯一 Worker；
   - Worker 跑完 17 项授权任务后自动进入 `AUTHORIZED_WORK_COMPLETE` 并写出 `RESEARCH_HOLD.json`，零误触发任何暂缓任务。
7. **精选阶段完成后执行独立 30 视频复现实验与阶段报告验收**：
   - `run_30video_evalmode_replay.py --execute-gpu`（独立目录 `runs_audit_30video_evalmode/`，遵守 `gpu.lock`）；
   - `generate_p7_original6_partial_report.py`、`verify_p5_conf8_eligibility.py`、`run_selective_stage_and_verify.py`。

## 3. 未来显式恢复某个暂缓阶段

默认所有 110 项暂缓任务（含 P4B、P6 正式 12 组、P7 剩余 8 组、P8A、P8B、P9、P10）均处于长期暂停状态，重启 Worker 或重启操作系统均不会恢复。

仅当用户明确重新授权某个阶段（例如恢复 P7 剩余 8 组或 P6 正式 12 组）时执行：

```bash
# 1. 先 dry-run 预览将释放的精确任务 ID
PYTHONPATH=/home/bn/UARCap_v3_repo/research/uarcap_query_guided_selection/src:/home/bn/UARCap_v3_repo/research \
/home/bn/uarcap_v3_runtime/venv_preflight/bin/python \
  /tmp/uarcap_selective_src_20261214/research/uarcap_v3_selective_schedule/scripts/resume_deferred_phase.py \
  --runtime-root /home/bn/uarcap_v3_runtime \
  --authorize-phase P7 \
  --reason "User explicitly authorized remaining P7 QFES/F2A experiments"

# 2. 确认无误后附加 --confirm-operator（如需释放原 BLOCKED_BY_DEPENDENCY 的 P6 正式任务，再附加 --unblock-dependency-reset）
  ... --confirm-operator
```
- 恢复工具会先将旧版 `ACTIVE_EXECUTION_POLICY.json` 归档至 `<runtime_root>/policy_history/`，再更新白名单并清除 `RESEARCH_HOLD.json`，绝不影响任何历史已完成结果。
