# UARCap V3 Codex 57 项独立交叉审计全量整改台账与验收摘要

本台账逐项对应 Codex 独立交叉审计 `ISSUE_REGISTER.csv`（基线 SHA `028b1685ec2c2bd89210b97bdf75b9d46fefa5e6`，共 **57 项**：5 P0 + 39 P1 + 13 P2）。
严格遵守：**不触碰线上运行 Worker、不改动 `bn/*` 服务器分支、不篡改冻结协议与已完成实验语义、不将 CPU 回归测试夸大为真实 GPU/主机认证**。

## 一、三分支修复提交一览

| 离线开发分支 | 修复代码 Commit SHA | 核心整改内容 | 本地 CPU 测试结果 |
|---|---|---|---|
| `antigravity/uarcap-v3-offline-readiness-20261212` | `ac860b1c2968c77881459c1e0a1189ea953c7cf2` | 4 项 P0 (`E01/E02/G04/G05`) + P1/P2 工程/统计/资产/Watchdog/交付修复 + 隔离 Live-Status 补丁 + 只读主机探针 + 闭环部署手册 | **71 passed, 0 failed** (18 skipped: Linux `fcntl`/服务器挂载资产) |
| `antigravity/uarcap-v3-analysis-toolkit-20261212` | `c2cdc2299c9129f899d26e67f7897fa1a74b16d0` | 1 项 P0 (`K01` 坏 SHA 隔离拒绝) + `K02` 缺 p 不判 Case E / 保守 25&29 族 Holm / 压缩 `public_artifacts` 直读 + `K03` 去写死归因 + `VidHallucOfficialGTEvaluator` 独立 GT 校验 | **10 passed, 0 failed** |
| `antigravity/uarcap-v3-qfes-next-research-20261212` | `1ea96bcfb75e1bccc1e5ca0e757b87a6a47a0d65` | `I01/I02` 回调与单例共识/RRF 累加修复 + 新增隔离禁用候选 **`G4` 池不变/dev300 校准标准化**（回应 Codex `SUPPORT_PROBE_40` 173/174 跨 k 漂移发现） | **8 passed, 0 failed** |

## 二、57 项整改状态统计（零遗漏、诚实边界）

| 整改状态分类 | 数量 | 含义说明 |
|---|---:|---|
| `FIXED_CPU_VERIFIED` | 44 | — |
| `FIXED_ISOLATED_CANDIDATE_CPU_VERIFIED` | 3 | — |
| `HARDENED_WITH_DIAGNOSTICS_AND_OPTIN` | 2 | — |
| `PROTOCOL_DOCUMENTED_WITH_DIAGNOSTICS` | 1 | — |
| `PROTOCOL_DOCUMENTED_WITH_SENSITIVITY` | 1 | — |
| `SERVER_ACTION_PENDING_WITH_FIX_READY` | 1 | — |
| `SERVER_GPU_VERIFICATION_REQUIRED` | 5 | — |

### 全部 5 项 P0 缺陷闭环核验（5 / 5 `FIXED_CPU_VERIFIED`）

| ID | 缺陷标题 | 整改分支 | Commit | 回归测试 |
|---|---|---|---|---|
| **E01** | 缺 dev 时 CONF8 选错对照 | `antigravity/uarcap-v3-offline-readiness-20261212` | `ac860b1c29` | `test_codex_57_remediation.py::test_e01_no_dev300_blocks_conf8_without_and_with_legacy` |
| **E02** | 复用未核指标身份 | `antigravity/uarcap-v3-offline-readiness-20261212` | `ac860b1c29` | `test_codex_57_remediation.py::test_e02_reject_wrong_evaluator_and_missing_per_sample_ids` |
| **K01** | 错 SHA 可污染报告 | `antigravity/uarcap-v3-analysis-toolkit-20261212` | `c2cdc2299c` | `test_toolkit_codex_audit_fixes.py::test_k01_bad_sha_and_fake_evaluator_overlay_quarantined_never_overwrites` |
| **G04** | 预测行可自证 GT | `antigravity/uarcap-v3-offline-readiness-20261212` | `ac860b1c29` | `test_codex_57_remediation.py::test_g04_vidhalluc_rejects_contradictory_unmatched_and_duplicate_rows` |
| **G05** | 按存在复用 P9 预测 | `antigravity/uarcap-v3-offline-readiness-20261212` | `ac860b1c29` | `test_codex_57_remediation.py::test_g05_vidhalluc_runner_does_not_blindly_reuse_stale_pred_file` |

## 三、必须留待 Ubuntu A6000 真实主机/GPU 核验的 5 项 + 1 项快照补交

以下项目涉及真实服务器 GPU/文件系统/运行态，绝不在 Windows 轻薄本伪造通过；均已提供只读主机探针脚本 `research/uarcap_v3_offline_tools/deploy_ops/server_runtime_evidence_probe.py` 与闭环手册 `SERVER_DEPLOYMENT_RUNBOOK.md`：

- **B02 (P1) — 加载缺键与实际子模块状态未认证** (`SERVER_GPU_VERIFICATION_REQUIRED`): 无法在离线轻薄本认证服务器权重加载缺键与真实子模块状态；已提供只读主机探针收集 RUN_RECEIPT 缺键汇总，完整白名单与前向证明留待 Ubuntu A6000 执行。
- **D01 (P1) — 同开发集生成不一致** (`SERVER_GPU_VERIFICATION_REQUIRED`): dev300 跨运行 205/300 与 SP02 27/30 漂移需在 Ubuntu A6000 同输入受控重放与每样本 RNG 追踪认证；已去除所有未经验证的肯定式 Dropout 归因。
- **G10 (P1) — 父子可能重复争用共享锁** (`SERVER_GPU_VERIFICATION_REQUIRED`): 静态确认历史 Qwen/Mistral 脚本二次请求共享 gpu.lock 风险；已新增只读锁引用探针，单持有者调度策略需在核对服务器现行 P9 脚本版本后于隔离 Linux 实测。
- **J05 (P2) — 父进程计时与估时豁免覆盖有限** (`SERVER_GPU_VERIFICATION_REQUIRED`): 新增 Linux /proc 进程树总 CPU ticks 采集探针 probe_process_tree_ticks_linux；慢子进程超时与不误杀边界需在隔离 Linux 环境实测。
- **J09 (P1) — 驻留源码与交付 SHA 不能等同** (`SERVER_GPU_VERIFICATION_REQUIRED`): 无法在离线环境认证线上常驻进程内存与本地脏树哈希；已交付只读整树 SHA/diff 探针 probe_deployed_source_tree 待主机采集。
- **J10 (P1) — M4 真实提交尚未恢复** (`SERVER_ACTION_PENDING_WITH_FIX_READY`): 历史快照 M4 失败根因（*token* 误报）已在 J02 严格修复并 CPU 通过；实际补交 M4 需按手册在服务器洁净停机窗口切换后另批执行。

## 四、完整 57 项逐条索引

完整机读明细见同目录 `REMEDIATION_LEDGER_57.csv`。
