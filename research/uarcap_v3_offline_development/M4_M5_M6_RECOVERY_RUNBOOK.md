# M4 / M5 / M6 里程碑零-GPU 安全恢复与回滚手册（第 9 节）

## 1. 三项失败里程碑的同源根因（来自 `4ebec72` `TASK_STATUS_FULL.json`）

| 里程碑任务 | 当前状态 | 上游科研依赖 | 失败原因 | 是否需要重跑 GPU |
|---|---|---|---|---|
| `milestone__M4_P2_QFES_FREEZE` | `FAILED` | `prep__p2_formal_qfes_assets` (1/1 `COMPLETE_VERIFIED`) | `PROHIBITED_PATTERN:*token*` 误报 6 条合法 P5 汇总路径 | **否（0 GPU）** |
| `milestone__M5_P2_QFES_CORE_24` | `FAILED` | 全部 24 组 P2 正式任务 (24/24 `COMPLETE_VERIFIED`) | 完全同源 6 条 `*token*` 误报 | **否（0 GPU）** |
| `milestone__M6_P3_QFES_SCALES` | `FAILED` | 全部 16 组 P3 正式任务 (16/16 `COMPLETE_VERIFIED`) | 完全同源 6 条 `*token*` 误报 | **否（0 GPU）** |

## 2. 服务器实盘工作树现状（来自 `RUNTIME_IDENTITY_AUDIT.json`）

- 生产代码目录 `/home/bn/UARCap_v3_repo` 的磁盘 `milestone_delivery.py`（SHA `ab9160c1...`）**其实已经包含精确 6 路径白名单 `_PATH_TOKEN_ALLOWLIST`**！
- 但驻留 Worker（PID `2210664`）启动于修复前，内存中仍驻留旧版 `milestone_delivery` 模块，因此 M4、M5、M6 依次触发相同误报。
- **关键实盘注意事项**：`git status --short` 显示生产工作树存在本地符号链接/本地修改（`manifests`、`research/original_paper_faithful_baseline`、`server_paths.json`、`eval_adapter.py`）。**严禁执行 `git reset --hard`、`git checkout -f` 或粗暴覆盖整个生产工作树！**

## 3. 安全零-GPU 恢复步骤（严禁自动执行，必须等待用户授权与干净任务边界）

1. **隔离一致性副本预演（现在即可零风险执行，0 GPU，不碰生产目录）**：
   使用 [milestone_recovery_repackager.py](../uarcap_v3_offline_tools/deploy_ops/milestone_recovery_repackager.py) 对 `M4_P2_QFES_FREEZE`、`M5_P2_QFES_CORE_24`、`M6_P3_QFES_SCALES` 在 `/tmp` 一致性副本中完成打包、6 路径精确安全审计与负向凭证对照（确保 `token.json` 等真实凭证仍被拦截）。
2. **等待自然干净任务边界**：严禁中途杀掉正在运行的 P4A/后续实验 Worker。
3. **仅按单文件备份 + 精确补丁更新并保留符号链接**：
   - 先备份 `eval_adapter.py`、`milestone_delivery.py`、`DAG_STATE.json`；
   - 确认 `milestone_delivery.py` 精确 6 路径白名单（不扩大通用 `*token*` 通配符）；
   - 应用 `P6_TOKENIZER_FIX.diff` 至 `eval_adapter.py`；
   - 运行 `SAFE_DEPLOY_DRY_RUN.sh`（先默认 Dry-Run，验收通过后再由操作者显式授权执行）。
4. **仅重排纯交付任务（0 GPU 重跑）**：仅将 `milestone__M4_P2_QFES_FREEZE`、`milestone__M5_P2_QFES_CORE_24`、`milestone__M6_P3_QFES_SCALES` 置为 `READY`，绝不重置任何已 `COMPLETE_VERIFIED` 的 GPU 推理任务。
5. **失败回滚**：任意回归测试失败时，从备份目录按文件逐一还原 `eval_adapter.py` / `milestone_delivery.py` / `DAG_STATE.json`，绝不触碰符号链接目录与已有预测。
