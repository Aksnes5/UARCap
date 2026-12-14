# Windows 轻薄本离线单元测试与定点修复回归报告 (`LOCAL_TEST_REPORT.md` — V2)

- **测试时间 (UTC)**：`2026-12-14`
- **测试环境**：Windows 轻薄本，Python `3.11.9`，`pytest 9.1.1`，`numpy 2.3.5`，`scipy 1.17.1`（**无 PyTorch / 无 CUDA GPU**）
- **重要边界声明**：以下全部结果为 **CPU 离线单元测试与模拟/合成数据验证**，绝不冒充真实 A6000 GPU、真实 Vicuna-7B Tokenizer 或真实冻结 EVCap 模型验收，亦绝不使用 `dry-run` 虚拟耗时宣称 12 小时真实算力容量。

## 1. 离线 Pytest 全量结果（23/23 全部通过，耗时 1.97s）

| 测试模块 | 用例数 | 状态 | 覆盖核心验证项 |
|---|---:|---|---|
| `tests/test_stage0_isolation_and_budget.py` | 4 | **PASS** | 来源隔离聚类、跨集零泄漏、离线缺失 Vicuna 报错、多子词对齐、Padding 排除、精确因果移位、来源聚类 Bootstrap CI |
| `tests/test_method_b_edes.py` | 2 | **PASS** | 事件窗/安慰剂窗干预与伪影审计、四格监督与 TF 缓存命中、配平容量单/双差训练、Checkpoint 重载、15 组对照臂 |
| `tests/test_method_a_lcev.py` | 2 | **PASS** | 多词/多论元/全事件争议提取、$\ge 1.0$ CIDEr 门禁、反对称性 $< 10^{-12}$、9 组对照臂 |
| `tests/test_method_c_mrrb.py` | 2 | **PASS** | 正支持角色对构建、语义等价类/共存/同源排除、$\ge 256$ 源门禁、MRRB 投影训练 vs 普通微调 |
| `tests/test_overnight_scheduler.py` | 5 | **PASS** | 正常路径/B1 失败路径/全失败早停/技术重试/预算延后/崩溃恢复/V3 锁共存/OOM 折半降批 |
| `tests/test_p0_p1_execution_fixes.py` | 8 | **PASS** | **9 项 P0/P1 定点修复专项回归**：(1) Frozen-IDF 单视频非零 CIDEr 与严格官方评分器不静默回退；(2) B1 无偏预选候选同集合比较与按 `source_cluster` 拆两半；(3) 真 5 折同源分组 OOF 校准零泄漏；(4) 冻结校准器 JSON 持久化和复现重载；(5) C1 优化器权重更新、角色 $\Delta$ 提升与诚实裁决；(6) 缺失 Q-Former 触发构建并拒绝 2D 池化 X-CLIP；(7) V3 繁忙安全 WAITING 轮询恢复 + 绑定配置路径覆盖；(8) 无关 CWD 下直接 CLI 导入成立 + A1 来源隔离训练原型供体；(9) `TaskBudgetGuard` 预算边界落盘与续跑 |

## 2. 跨工作目录真实 CLI 实测（7/7 返回码 0）

在无关临时工作目录 (`cwd=tmp_path`) 下全部通过：`SERVER_ASSET_PROBE.py --dry-run`、`run_stage0_cpu_feasibility.py --dry-run`、`build_missing_next_method_assets.py --dry-run`、`run_overnight_next_method.py --dry-run`、`run_overnight_next_method.py --dry-run --dry-run-fail-b1`、`summarize_next_method_results.py`、`run_next_method_gpu_stage.py --help`。

## 3. 明确区分：已真实实现 vs 仍需服务器验证

- **已在源码中真实实现并通过离线回归**：Frozen-IDF CIDEr-D、B1 无偏预选候选与同源拆半、B2 真 5 折同源 OOF 校准与冻结保存/重载、B2 四组可部署基线与独立单臂延迟计量、C0/C1 真实 `TorchMRRBAdapterTrainer` 可微 4 项前向/32 例探针/同步普通微调/诚实裁决、Q-Former `[16,32,768]` TSV 提取器与 Top-20 检索池构建器、`/home/bn/uarcap_v3_runtime` 配置解析与 `WAITING_FOR_V3_AND_GPU_LOCK` 等待恢复、A1 来源隔离训练原型供体与诚实裁决、`TaskBudgetGuard` 实时任务内预算检查点、全 CLI Linux 直接导入。
- **仍必须在 Ubuntu A6000 服务器端完成真实验证**：真实服务器磁盘路径与 16 帧 TSV 存在性、真实本地 Vicuna-7B-v1.3 Tokenizer 覆盖率、官方 `pycocoevalcap` 与内置 CIDEr-D 实测一致性核验、PyTorch CUDA 下 `RealEVCapGeneratorBridge` 与 `TorchMRRBAdapterTrainer` 峰值显存（$\le 44$ GiB）和真实吞吐校准、各阶段端到端生成分数与科学门禁实测裁决。
