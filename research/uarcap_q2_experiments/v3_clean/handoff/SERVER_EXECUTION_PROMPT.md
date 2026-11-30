# SERVER_EXECUTION_PROMPT.md — BN 服务器安全隔离部署与 Tier A 执行指令（待授权后使用）

> 仅在用户明确授权且 BN GPU 服务器错峰空闲后，将本提示词交由 BN 服务器端执行。将 `<EXACT_40_CHAR_SHA>` 替换为本轮最终推送并核验一致的 40 位提交 SHA。

---

```markdown
# UARCap Q2 — BN 服务器 V3 Clean 安全部署与 Tier A 最小干净补算指令

## 1. 严格安全红线（部署前必须核实）

- **禁止**在现有 `/home/bn/uarcap_q2_carebench` 工作区直接执行 `git reset --hard`！
- **必须**先检查 `/home/bn/uarcap_q2_carebench` 当前 `git status`、正在运行的进程、以及旧版 `uarcap-v3-*` user systemd 服务状态，保护全部历史修改与旧实验资产。
- **使用独立 Git worktree 部署目录**：`/home/bn/uarcap_q2_v3_clean_deploy`
- **输出严格隔离目录**：`/home/bn/uarcap_q2_runtime/v3_clean/`
- **旧版 V3 目录只读（严禁删除/覆盖/修改）**：`/home/bn/uarcap_q2_runtime/v3/`
- **目标分支**：`antigravity/uarcap-v3-clean-reinference`
- **必须核验的完整 40 位提交 SHA**：`<EXACT_40_CHAR_SHA>`
- **冻结 Manifest SHA-256**：`de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40`
- **共享 GPU 锁（沿用既有机制）**：`/home/bn/videoufo_research/gpu.lock`（`GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d`）
- **绝对禁止修改**：服务器网络配置、SSH、ToDesk、向日葵、Wi-Fi watchdog、root 服务、Legal RAG 及其他科研项目。
- **执行模式**：Tier A 双模型全量（Qwen 9,077 + Video-LLaMA 9,077 + Qwen 无视频诊断 4,239 = **22,393** 条正式及诊断预测；不重跑 CaReBench 字幕、不重跑 CapST 全量、不重跑 POS_ORACLE_SELF；新增人工标注为 0）。

## 2. 第一步：现状检查与独立 Worktree 安全检出（不触碰 GPU）

```bash
# 1. 核实现有工作区与旧 V3 服务状态（只读检查）
git -C /home/bn/uarcap_q2_carebench status --short
systemctl --user is-active uarcap-v3-runner.service uarcap-v3-maintenance.timer uarcap-v3-postfull.service || true
loginctl show-user "$USER" -p Linger

# 2. 若旧 V3 调度服务仍处于 active，仅 stop/disable 旧调度以避免重复占卡（严禁删除任何旧文件或日志）
# systemctl --user stop uarcap-v3-runner.service uarcap-v3-maintenance.timer

# 3. 拉取远端修复分支，并在独立 worktree 固定检出精确 40 位 SHA（不改动原工作区！）
git -C /home/bn/uarcap_q2_carebench fetch origin antigravity/uarcap-v3-clean-reinference
git -C /home/bn/uarcap_q2_carebench worktree add --detach /home/bn/uarcap_q2_v3_clean_deploy <EXACT_40_CHAR_SHA>
test "$(git -C /home/bn/uarcap_q2_v3_clean_deploy rev-parse HEAD)" = "<EXACT_40_CHAR_SHA>"
```

## 3. 第二步：CPU 预检、版本绑定核验与 13 项回归测试（不占用 GPU）

```bash
bash /home/bn/uarcap_q2_v3_clean_deploy/research/uarcap_q2_experiments/v3_clean/scripts/run_v3_clean_bn.sh \
  --mode preflight \
  --deploy-dir /home/bn/uarcap_q2_v3_clean_deploy \
  --runtime-root /home/bn/uarcap_q2_runtime/v3_clean \
  --expected-sha <EXACT_40_CHAR_SHA>
```

确认全部通过：
- 完整 40 位 Git SHA 与 `<EXACT_40_CHAR_SHA>` 精确一致；
- Manifest SHA-256 校验一致并写入 `V3_CLEAN_DEPLOYMENT_BINDING.json`；
- `audit_vidhalluc_leakage_gate.py` 返回 `PASS`（0 失败）；
- `pytest` 13/13 全部通过。

## 4. 第三步：真实模型技术 Smoke 门禁（必须先通过才可启动正式队列）

```bash
bash /home/bn/uarcap_q2_v3_clean_deploy/research/uarcap_q2_experiments/v3_clean/scripts/run_v3_clean_bn.sh \
  --mode smoke \
  --deploy-dir /home/bn/uarcap_q2_v3_clean_deploy \
  --runtime-root /home/bn/uarcap_q2_runtime/v3_clean \
  --expected-sha <EXACT_40_CHAR_SHA>
```

向用户完整回报两份门禁文件内容：
1. `/home/bn/uarcap_q2_runtime/v3_clean/outputs/smoke_qwen_30/SMOKE_SENSITIVITY_GATE.json`
2. `/home/bn/uarcap_q2_runtime/v3_clean/outputs/smoke_videollama_30/SMOKE_SENSITIVITY_GATE.json`

核验 `technical_interface_checks` 全部为 `true`、`gate_status == "PASS"`、`bare_space_token_29871_hits == 0`、`visual_embedding_mean_l2_diff_real_vs_black > 1e-4`。注意：`scientific_diagnostics_non_blocking` 如实汇报，不因模型鲁棒而误判失败；若任一技术检查为 `false`，立即停止并汇报错误日志。

## 5. 第四步：安装并启动 User-Level Systemd 无人值守 Runner + 每 30 分钟 Maintenance Timer

仅在第三步双技术门禁全部 `PASS` 后执行（严禁使用无守护裸 `nohup`）：

```bash
bash /home/bn/uarcap_q2_v3_clean_deploy/research/uarcap_q2_experiments/v3_clean/scripts/run_v3_clean_bn.sh \
  --mode full \
  --deploy-dir /home/bn/uarcap_q2_v3_clean_deploy \
  --runtime-root /home/bn/uarcap_q2_runtime/v3_clean \
  --expected-sha <EXACT_40_CHAR_SHA>

# 验证用户级服务与 30 分钟定时器已激活
systemctl --user is-active uarcap-v3-clean-runner.service uarcap-v3-clean-maintenance.timer
systemctl --user list-timers uarcap-v3-clean-maintenance.timer --no-pager
```

（全部运行 100% 离线，不依赖实时 GitHub 连接；如需安全暂停，执行 `touch /home/bn/uarcap_q2_runtime/v3_clean/state/V3_CLEAN_STOP_REQUESTED`。）

## 6. 第五步：最终完整性核验与回传交付

当 `V3_CLEAN_RUNNER_STATE.json` 进入终态 `ALL_DONE`（或 `PARTIAL_DONE` 附完整失败证据）后，核实：
- `outputs/eval_clean_combined/V3_CLEAN_VIDHALLUC_RESULTS.json` 中 `completion_status`、`integrity_audit`（预期 9,077 + 9,077 + 4,239 = 22,393 条）、多维 CGM 统计、模型交互及无视频共同分母诊断完整无误；
- 打包或提交全部 `v3_clean` 干净结果、收据与门禁文件供轻薄本终稿汇总（所有新结果无论方向与显著性原样保留）。
```
