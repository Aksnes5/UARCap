# UARCap 下一代方法型科研开发与 12–18h 无人值守实验交付包 (`research/uarcap_next_method`)

本目录是面向方法型 SCI 二区论文的独立科研源码、实验协议、自动化 12–18 小时无人值守调度器与服务器交接包，基于 Codex 冻结可行性设计（`codex/uarcap-next-research-feasibility-20261214` @ `9c7008690409230553161366bc6556c059cfb3fe`）在 Windows 轻薄本完整开发并完成离线单元测试，**与旧版 V3 生产调度、历史预测及 PPT 完全物理隔离**。

## 一、三条严格独立的候选研究路线

严禁将 A、B、C 拼装为难以解释的混合大系统；三条路线在源码模块、训练目标、门禁与输出目录上完全独立：

| 路线 | 内部代号 | 源码目录 | 核心学习机制 | 可训练参数模块 |
|---|---|---|---|---|
| **主方法 B** | `EDES` (Event-Dependent Evidence Substitution) | `src/uarcap_next/method_b_edes/` | 冻结 EVCap 四格教师强制双差监督 $\tau = \delta_{\text{real}} - \delta_{\text{int}}$，学习等词元单槽替换效用 | `TorchEDESUtilityNet`（生产 PyTorch `nn.Module`）+ 匹配容量 `SingleDiffNet` |
| **并行备选 A** | `LCEV` (Local Counterfactual Event Verification) | `src/uarcap_next/method_a_lcev/` | 多词/多论元/全事件争议提取 + 局部时序窗口跨源反事实视觉替换验证 $G = d(v)-\mathbb{E}_u[d(v')]$ | `TorchLCEVVerifier`（时序注意力池化 + 反对称打分头） |
| **条件备选 C** | `MRRB` (Multi-Reference Role Binding) | `src/uarcap_next/method_c_mrrb/` | 官方多参考正支持对立角色对 + 冻结主干仅微调视觉投影 `llama_proj`（配同步普通微调对照） | `evcap_model.llama_proj`（约 3.1M 参数；主干全冻结） |

> **零人工底线**：全程零新增人工标注、零人工仲裁；仅使用官方训练参考、自监督/弱监督及冻结生成器信号。

## 二、目录结构与交付清单（14 项核心文件齐全）

- **核心文档与冻结策略**：
  - `README.md`（本文件）
  - `METHOD_SPECIFICATION.md`（A/B/C 数学定义、架构接口、15+9 组对照清单）
  - `DATA_SPLIT_PROTOCOL.md`（来源隔离聚类、泄漏拦截、外域确认纪律）
  - `GPU_BUDGET_PLAN.md`（12–18h 正常路径、B 失败备用路径与 ~6.5h 条件储备）
  - `SCIENTIFIC_GATE_POLICY.json`（冻结科学门禁参数）
  - `EXPERIMENT_DAG.json`（独立 11 任务 DAG 与条件依赖）
  - `OVERNIGHT_EXECUTION_POLICY.json`（单卡 48GB / 44GiB 显存 / OOM 降批 / V3 锁共存策略）
  - `SERVER_ASSET_REQUIREMENTS.json`（服务器资产探测清单）
  - `SERVER_RUNBOOK.md`（服务器验收与启动手册）
  - `RECOVERY_RUNBOOK.md`（断电、OOM、技术故障与科学失败处理手册）
  - `SERVER_EXECUTION_PROMPT.txt`（可直接发送给服务器 Claude Code 的执行入口指令）
  - `LOCAL_TEST_REPORT.md`（轻薄本 15 项 pytest + 6 项 CLI 实测报告与未完成服务器真实验证清单）
  - `DEVELOPMENT_DELIVERY.json`（机器可读交付清单与父 SHA 血缘）
  - `SHA256SUMS.txt`（全量文件 LF 归一化 SHA256 校验）
- **可执行脚本 (`scripts/`)**：
  - `SERVER_ASSET_PROBE.py`（只读探测服务器路径、特征张量维度、V3 暂停状态与 `gpu.lock`）
  - `run_stage0_cpu_feasibility.py`（CPU 来源隔离清单 + 真实 Vicuna Tokenizer 预算覆盖门禁）
  - `run_overnight_next_method.py`（12–18h 自主无人值守调度器主入口）
  - `run_next_method_gpu_stage.py`（单阶段真实 A6000 GPU 执行入口）
  - `summarize_next_method_results.py`（脱敏结果与负结果自动汇总）

## 三、快速验证（轻薄本 CPU 离线测试）

```bash
pytest -v research/uarcap_next_method/tests
python research/uarcap_next_method/scripts/SERVER_ASSET_PROBE.py --dry-run
python research/uarcap_next_method/scripts/run_overnight_next_method.py --dry-run --runtime-dir /tmp/uarcap_next_dryrun
```
