# 精选调度部署与显式恢复手册（DEPLOY_AND_RESUME_RUNBOOK v2 — 严格 A–M 顺序）

## 严格执行顺序（任何 Go/No-Go 门禁失败立即停止，严禁使用 `|| true` 掩盖关键失败）

- **Stage A（固定版本拉取与全量 SHA256 核验）**：使用 `mktemp -d /tmp/uarcap_selective_src_XXXXXXXX` 克隆固定提交，执行 `(cd "$SRC" && sha256sum -c research/uarcap_v3_selective_schedule/SHA256SUMS.txt)` 校验全部运行源码与脚本。
- **Stage B（只读预检与零 GPU 诊断导出）**：运行 `preflight_selective_prod.py` 与 `export_minimal_per_video_diagnostics.py`（零写入生产代码与资产）。
- **Stage C（生产未知本地修改兼容核查）**：运行 `check_prod_patch_compat.py`；如发现未知本地修改（例如服务器 `eval_adapter.py` 不在认证 SHA 集合内），自动导出最小差异并**立即中止部署**交回轻薄本合并。
- **Stage D（获取独占维护窗口）**：暂停旧 `uarcap-v3-watchdog.timer`，执行 `enter-maintenance` 与 `wait-boundary`（面对活跃旧 Worker 需自然退出或用户显式确认受控零进度中断）。
- **Stage E（事务预检 dry-run）**：运行 `deploy_selective_policy.py`（默认 dry-run）核对 18 个白名单文件与动态重排清单。
- **Stage F（事务性预备份 + 白名单部署 + 动态基线落盘）**：运行 `deploy_selective_policy.py --apply`（锁内复验 -> 全量预备份 + 校验 -> 预写 `BACKUP_MANIFEST.json` -> 原子替换 18 文件 -> 生成 `DEPLOYMENT_BASELINE_STATE.json` -> 更新 `ACTIVE_EXECUTION_POLICY.json` 与授权重排）。
- **Stage G（维护窗口内构建 P5 A3 资产）**：运行 `build_p5_a3_assets.py --write --require-maintenance-window`（保留已有有效资产，绝不回退 A1/A2）。
- **Stage H（真实 Linux 服务器现场验收门禁）**：在生产代码上运行 `test_linux_server_acceptance.py` + `test_selective_scheduler_19_invariants.py` + `test_predeploy_races_faults_and_compat.py` + `test_watchdog_recovery.py`；**任意失败直接阻断 Stage I**。
- **Stage I（退出维护窗口并启动唯一精选 Worker）**：`exit-maintenance` -> 恢复 `uarcap-v3-watchdog.timer` -> 运行 `watchdog_patrol.sh`。
- **Stage J & K（精选实验运行与主动暂停）**：仅运行未完成的授权任务，终态自动写入 `RESEARCH_HOLD.json`，Watchdog 识别为 `RESEARCH_HOLD_NO_RESTART`。
- **Stage L（独立 30 视频复现 + P7 报告 + 严格终验）**：`run_30video_evalmode_replay.py --execute-gpu`（9–12 GPU 分钟，独立目录）-> `generate_p7_original6_partial_report.py` -> `run_selective_stage_and_verify.py --mode final`。
- **Stage M（脱敏交付）**：仅推送脱敏报告与回执至独立诊断分支。

## 显式恢复暂缓阶段

```bash
"$PY" "$SRC/research/uarcap_v3_selective_schedule/scripts/resume_deferred_phase.py" \
  --runtime-root "$RT" --authorize-phase <PHASE> --reason "<OPERATOR_REASON>" --confirm-operator
```
