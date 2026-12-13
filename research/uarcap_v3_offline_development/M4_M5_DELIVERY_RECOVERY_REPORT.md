# M4 与 M5 里程碑交付失败根因、隔离一致性副本重打包验证与恢复报告

- **实时快照依据**：`bn/uarcap-v3-stage1-preflight-20261206` @ `bb261ee36cf6189d81782acce366c762c56bd926`
- **失败任务**：`milestone__M4_P2_QFES_FREEZE`（2026-12-11T13:54:33Z）与 `milestone__M5_P2_QFES_CORE_24`（2026-12-12T20:35:04Z）
- **是否需要重跑 GPU 实验**：**否**（0 GPU 小时；全部上游科研依赖均已 `COMPLETE_VERIFIED`）
- **是否修改生产运行态 / 生产 DAG / 生产分支**：**否**（严格只在本地只读快照的隔离一致性副本中完成验证）

## 一、双任务同源失败根因

两个里程碑交付任务均在 `audit_delivery_directory_safety(...)` 抛出完全一致的 6 项 `*token*` 误报：

- `run_summaries/p5__msrvtt_orig__fixed_mean_token_matched_ctrl/METRICS_SPLITS.json`
- `run_summaries/p5__msrvtt_orig__fixed_mean_token_matched_ctrl/RUN_RECEIPT.json`
- `run_summaries/p5__videoufo_100k__fixed_mean_token_matched_ctrl/METRICS_SPLITS.json`
- `run_summaries/p5__videoufo_100k__fixed_mean_token_matched_ctrl/RUN_RECEIPT.json`
- `run_summaries/p5__videoufo_full__fixed_mean_token_matched_ctrl/METRICS_SPLITS.json`
- `run_summaries/p5__videoufo_full__fixed_mean_token_matched_ctrl/RUN_RECEIPT.json`

原因：当前服务器驻留 Worker（PID `2210664`）仍在运行包含旧版 `milestone_delivery.py` 的进程镜像，尚未在安全窗口切换至包含 Codex `4b564d0` / 修复 `1df47f0` 精确 6 路径白名单的代码版本。

## 二、精确路径豁免与负向安全对照验证（未放宽通用 `*token*` 规则）

- 代码位置：`research/uarcap_query_guided_selection/src/uarcap_qfes/milestone_delivery.py` 中的 `_PATH_TOKEN_ALLOWLIST`（仅精确豁免上述 6 个固定 `METRICS_SPLITS.json` / `RUN_RECEIPT.json` 路径，**绝不**豁免通用 `*token*` 通配符或目录内任意文件）。
- **负向安全对照结果**：`negative_control_passed = True`；真实凭证文件名 `token.json` 与放于白名单目录内的 `run_summaries/p5__msrvtt_orig__fixed_mean_token_matched_ctrl/auth_token.json` 均被正确拦截（flagged=['run_summaries/p5__msrvtt_orig__fixed_mean_token_matched_ctrl/auth_token.json', 'token.json']）。

## 三、基于真实 `bb261ee` 快照的隔离一致性副本重打包实测

通过 `research/uarcap_v3_offline_tools/deploy_ops/milestone_recovery_repackager.py` 直接读取 `bb261ee` `public_artifacts` 构造隔离一致性副本并调用真实 `package_milestone_delivery(..., push_to_git=False)`：

| 里程碑 | 上游科研依赖完成率 | 收集文件数 | 安全审计 `safe` | 违规数 | `DELIVERY_MANIFEST.json` SHA-256 | `SHA256SUMS.txt` SHA-256 |
|---|---|---:|---|---:|---|---|
| `M4_P2_QFES_FREEZE` | `1/1` | `189` | `True` | `0` | `a1510810c61adbf7...` | `bba002dc4761875d...` |
| `M5_P2_QFES_CORE_24` | `24/24` | `189` | `True` | `0` | `1667dc36fdc90dce...` | `d87b803e1933d441...` |

## 四、后续服务器端授权恢复步骤（禁止当前自动执行）

1. 等待当前 GPU 任务（如 P3 当前正在运行的 `p3__videoufo_100k__f2a_random_span_seedA__k5`）自然到达干净任务边界。
2. 在明确获得操作者授权后，向生产代码部署包含 `_PATH_TOKEN_ALLOWLIST` 精确 6 路径修复的 `milestone_delivery.py`。
3. 仅将 `milestone__M4_P2_QFES_FREEZE` 与 `milestone__M5_P2_QFES_CORE_24` 两个纯交付任务重排为 `READY`（严禁重跑任何已完成 `COMPLETE_VERIFIED` 的 GPU 推理任务）。
4. 也可先在服务器独立一致性副本上运行 `repackage_milestone_from_live_snapshot` 干跑核验，再执行正式 Git 交付回写。
