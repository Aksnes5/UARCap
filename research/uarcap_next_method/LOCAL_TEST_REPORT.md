# Windows 轻薄本离线单元测试与 CLI 实测报告 (`LOCAL_TEST_REPORT.md`)

- **测试时间 (UTC)**：`2026-12-14`
- **测试环境**：Windows 轻薄本，Python `3.11.9`，`pytest 9.1.1`，`numpy 2.3.5`，`scipy 1.17.1`（**未安装 PyTorch / 无 CUDA GPU**）
- **重要边界声明**：以下全部结果均为 **CPU 离线单元测试与模拟/合成数据验证**，绝不代表已完成真实 Ubuntu RTX A6000 GPU、真实 Vicuna-7B Tokenizer 或真实冻结 EVCap 模型验收。

## 1. 离线 Pytest 结果（15/15 全部通过，耗时 1.86s）

| 测试模块 | 用例数 | 状态 | 覆盖核心验证项 |
|---|---:|---|---|
| `tests/test_stage0_isolation_and_budget.py` | 4 | **PASS** | YouTube ID/URL/哈希/时间重叠同源聚类、跨集零泄漏、同库/跨库同源剔除、离线缺失 Vicuna 强制报错、实词元预算审计、多子词对齐 (`volleyball`)、Padding 排除、精确因果移位 (`prefix_len + t - 1`)、来源聚类配对 Bootstrap CI |
| `tests/test_method_b_edes.py` | 2 | **PASS** | 低覆盖事件窗与互不相交安慰剂窗定位、同视频相邻窗替换与范数/接缝/窗外零扰动审计、平衡 Top-20 候选预算、四格监督恒等式 $\tau = \delta_{\text{real}} - \delta_{\text{int}}$、磁盘 TF 缓存 100% 命中、配平容量 `SingleDiffNet` vs `DoubleDiffEDESNet` 真实梯度更新/权重变化/损失下降/Checkpoint 重载一致、折外保守校准 `noop` 回退、全部 15 组对照臂可执行 |
| `tests/test_method_a_lcev.py` | 2 | **PASS** | 多词/多论元/全事件争议提取、相同句回退全分母、$\ge 1.0$ CIDEr 上界门禁正反验证、可训练 LCEV 验证头梯度与权重更新、精确反对称性误差 $< 10^{-12}$、全部 9 组对照臂（含同库双解码对照） |
| `tests/test_method_c_mrrb.py` | 2 | **PASS** | 官方多参考正支持角色对构建、语义等价类剔除 (`puppy/dog`)、共存关系剔除、跨源隔离、$\ge 256$ 独立源门禁正反验证、MRRB 目标函数公式核验、冻结参照投影训练 vs 同参数同步普通微调对照 |
| `tests/test_overnight_scheduler.py` | 5 | **PASS** | 正常成功路径（18h 预算内写入独立 `NEXT_METHOD_RESEARCH_HOLD.json`）、B1 科学失败不重试并跳过 B2/B 储备自动切入 A $\to$ C $\to$ R3、全线科学失败合法提前停机不复活旧 QFES/P10、瞬态技术故障有限重试恢复、紧预算 `DEFERRED_BY_BUDGET`、崩溃 `RUNNING` 恢复 `PENDING`、V3 `RESEARCH_HOLD` 协调与 `gpu.lock` 非破坏性加解锁、CUDA OOM 折半降批 |

## 2. 真实 CLI 脚本实测结果（6/6 返回码 0）

| 命令 | 返回码 | 实测关键输出 |
|---|---:|---|
| `SERVER_ASSET_PROBE.py --dry-run` | 0 | `overall_status=UNVERIFIED`, `counts={'PASS': 0, 'FAILED': 0, 'BLOCKED': 0, 'UNVERIFIED': 8}`（不伪装通过） |
| `run_stage0_cpu_feasibility.py --dry-run` | 0 | `overall_status=UNVERIFIED_DRY_RUN_PASS`, `source_isolation=PASS`, `token_budget_coverage=PASS`, `tokenizer_is_real_vicuna=UNVERIFIED` |
| `run_overnight_next_method.py --dry-run` | 0 | 正常路径：`elapsed_gpu_hours=16.65`, `COMPLETE_VERIFIED=9`, `DEFERRED_BY_BUDGET=2`, 生成独立 `NEXT_METHOD_RESEARCH_HOLD.json` |
| `run_overnight_next_method.py --dry-run --dry-run-fail-b1` | 0 | B1 科学失败路径：`elapsed_gpu_hours=12.15`, `COMPLETE_VERIFIED=7`, `FAILED_SCIENTIFIC=1`, `SKIPPED_BY_GATE=3` |
| `summarize_next_method_results.py` | 0 | `tasks=11`, `elapsed_gpu_hours=16.65`, `hold=HOLD_ACTIVE`，生成脱敏 JSON + MD 汇总 |
| `run_next_method_gpu_stage.py --help` | 0 | 参数解析与模块导入无误 |

## 3. 尚未完成、必须在 Ubuntu A6000 服务器端执行的真实验证

1. **真实服务器资产与路径核验**：运行 `SERVER_ASSET_PROBE.py` 核实本地 Vicuna-7B-v1.3、EVCap checkpoint、MSR-VTT 官方 trainval 元数据、16 帧 visual TSV、同库/VideoUFO Top-20 候选池及既有 X-CLIP 特征张量维度；
2. **真实 Vicuna Tokenizer 覆盖率门禁**：运行 `run_stage0_cpu_feasibility.py`（`allow_local_proxy=False`）确认真实词元覆盖率 $\ge 60\%$ 与零源泄漏；
3. **PyTorch / CUDA 真实验收**：运行 `TorchEDESUtilityNet`、`TorchLCEVVerifier`、`TorchMRRBAdapterTrainer` 及 `RealEVCapGeneratorBridge` 真实教师强制、显存峰值（$\le 44$ GiB）与实测吞吐校准；
4. **Stage B0–B2 / A0–A1 / C0–C1 真实 GPU 科研实验**：所有端到端生成 CIDEr $\times 100$、来源聚类置信区间与门禁裁决均须等待服务器真实执行结果。
