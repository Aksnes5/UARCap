# SERVER_EXECUTION_PROMPT.md — Ready-to-Use BN Server Execution Prompt (Post-Authorization Only)

> Copy and send this prompt to the BN GPU server agent **ONLY AFTER** the user explicitly authorizes off-peak GPU execution. Replace `<EXACT_40_CHAR_SHA>` with the verified pushed commit SHA from the final Windows readiness report.

---

```markdown
# UARCap Q2 — BN 服务器 V3 Clean VidHalluc 最小干净补算执行指令

## 1. 严格执行前提（禁止重新开发）

- 仓库：`/home/bn/uarcap_q2_carebench`（远端 `Aksnes5/UARCap`）
- 目标分支：`antigravity/uarcap-v3-clean-reinference`
- 必须核验的固定 40 位提交 SHA：`<EXACT_40_CHAR_SHA>`
- 干净 Manifest SHA-256：`de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40`
- 输出严格隔离目录：`/home/bn/uarcap_q2_runtime/v3_clean/`
- 旧版 V3 目录（只读，严禁修改/覆盖/删除）：`/home/bn/uarcap_q2_runtime/v3/`
- 共享 GPU 锁：`/home/bn/videoufo_research/gpu.lock`（`GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d`）
- 禁止重新开发实验脚本，禁止重跑 CaReBench 字幕，禁止默认重跑 CapST 全量，禁止重跑 `POS_ORACLE_SELF` 全量，禁止修改网络或其他科研项目，新增人工标注必须始终为 0。

## 2. 第一步：CPU 预检与静态泄漏门禁（不占用 GPU）

```bash
cd /home/bn/uarcap_q2_carebench
git fetch origin antigravity/uarcap-v3-clean-reinference
git checkout antigravity/uarcap-v3-clean-reinference
git reset --hard <EXACT_40_CHAR_SHA>
bash research/uarcap_q2_experiments/v3_clean/scripts/run_v3_clean_bn.sh --mode preflight
```

确认输出：
- `HEAD` 与 `<EXACT_40_CHAR_SHA>` 一致；
- `Manifest SHA-256 verified`；
- `audit_vidhalluc_leakage_gate.py` 返回 `PASS`（0 失败）；
- `pytest` 全部通过。

## 3. 第二步：真实模型视觉与证据敏感性 Smoke 门禁（必须先通过才可进入正式计算）

```bash
bash research/uarcap_q2_experiments/v3_clean/scripts/run_v3_clean_bn.sh --mode smoke
```

逐项检查并向用户汇报以下两份文件全部内容：
1. `/home/bn/uarcap_q2_runtime/v3_clean/outputs/smoke_qwen_30/SMOKE_SENSITIVITY_GATE.json`
   - 必须 `gate_status == "PASS"`、`visual_prediction_changes_real_vs_black > 0`、`evidence_prediction_changes_a0_vs_neg > 0`、`n_parse_fail == 0`。
2. `/home/bn/uarcap_q2_runtime/v3_clean/outputs/smoke_videollama_30/SMOKE_SENSITIVITY_GATE.json`
   - 必须 `gate_status == "PASS"`、`visual_mean_l1_logprob_shift > 1e-4`、`visual_prediction_changes_real_vs_black > 0`、`evidence_mean_l1_logprob_shift > 1e-4`、`bare_space_token_29871_hits == 0`、`non_finite_option_hits == 0`。

若任一 Smoke 门禁为 `FAIL`，立即停止并汇报错误日志，禁止启动全量任务。

## 4. 第三步：最小正式执行（仅在 Smoke 门禁双通过后启动）

- 默认 **Tier A（全量共同样本 2,783 / 728，双模型，预计 ~5.45 h 标称 / ~6.0 h 含缓冲）**：
```bash
nohup setsid bash /home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments/v3_clean/scripts/run_v3_clean_bn.sh --mode full \
  > /home/bn/uarcap_q2_runtime/v3_clean/logs/master_runner.log 2>&1 < /dev/null &
```
- 仅运行 `A0, NEU, NEG, POS_EXTERNAL` + `TEXT_ONLY (2,783)` + `EVIDENCE_ONLY (728×2)`；全部结果无论方向、幅度、显著性如何必须原样保留。

## 5. 第四步：自动统计与交付回传

确认 `/home/bn/uarcap_q2_runtime/v3_clean/state/V3_CLEAN_RUNNER_STATE.json` 中 7 项任务全部 `COMPLETED` 且 `exit_code == 0`，交付以下文件并推送回 GitHub：
- `gates/VIDHALLUC_LEAKAGE_GATE_REPORT.json`
- `outputs/smoke_qwen_30/SMOKE_SENSITIVITY_GATE.json`
- `outputs/smoke_videollama_30/SMOKE_SENSITIVITY_GATE.json`
- `outputs/text_only_clean_full/{summary.json,run_receipt.json,diagnostic_predictions.jsonl}`
- `outputs/vidhalluc_qwen_clean_full/{run_receipt.json,predictions.jsonl}`
- `outputs/vidhalluc_videollama_clean_full/{run_receipt.json,predictions.jsonl}`
- `outputs/eval_clean_combined/{V3_CLEAN_VIDHALLUC_RESULTS.json,V3_CLEAN_VIDHALLUC_RESULTS.md}`
```
