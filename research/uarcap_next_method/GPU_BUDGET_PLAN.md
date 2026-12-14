# 今晚 12–18 小时无人值守 GPU 预算与动态调度计划 (`GPU_BUDGET_PLAN.md` — V2 定点修复版)

目标硬件：单卡 **NVIDIA RTX A6000 48GB**（混合精度 `fp16`、冻结主干、逐帧 `[16,32,768]` Q-Former 缓存、批大小从 1 探测、峰值显存上限 **44 GiB**）。

> **诚实预算声明**：下表为基于单卡 A6000 的规划预算估算，**绝不使用 `dry-run` 虚拟耗时冒充真实 12 小时容量**。每个 GPU 任务内部配备 `TaskBudgetGuard` 实时检查点，超预算时保存进度并以 `DEFERRED_BY_BUDGET` 合法退出；技术异常消耗的真实时间同样计入累计预算。

## 1. 全任务预算与依赖矩阵（12 项任务，对应 `EXPERIMENT_DAG.json`）

| 序号 | Task ID | 阶段 | 轨道 | 规划 GPU 工时 | 硬依赖 (`depends_on`) | 等待终态 (`wait_after_terminal`) | 核心说明 |
|---:|---|---|---|---:|---|---|---|
| 1 | `stage0_cpu` | Stage0 | COMMON | 0.0 h | — | — | 资产探针 + 真实核验来源隔离清单与真实 Vicuna Tokenizer 覆盖门禁 |
| 2 | `stage0b_prep_assets` | Stage0B | COMMON | 1.0 h | `stage0_cpu` | — | **幂等资产构建**：从 16 帧 TSV 提取缺失 `[16,32,768]` Q-Former 缓存 + 补齐 Top-20 训练检索池（已齐则 ~0h 跳过） |
| 3 | `b0_consistency` | StageB0 | B_CORE | 0.5 h | `stage0b_prep_assets` | — | 30 视频一致性验证（仅当 checkpoint SHA / eval 模式 / 解码配置 / 种子完全一致时零 GPU 复用 V3） |
| 4 | `b1_probe_96` | StageB1 | B_CORE | 2.5 h | `b0_consistency` | — | 96 源无偏预选候选（同库/跨库/随机）四格 TF + 真实生成；按 `source_cluster` 拆两半 |
| 5 | `b2_train_512_dev300` | StageB2 | B_CORE | 6.5 h | `b1_probe_96` | — | 512 源配平训练 + 真 5 折同源分组 OOF 校准 + 4 组可部署强基线 + 独立单臂延迟 |
| 6 | `a0_dispute_gate` | StageA0 | A_CORE | 0.5 h | `b0_consistency` | `b1_probe_96`, `b2_train_512_dev300` | 多词/多论元争议覆盖与 $\ge 1.0$ CIDEr 上界门禁 |
| 7 | `a1_lcev_train_eval` | StageA1 | A_CORE | 3.5 h | `a0_dispute_gate` | — | 来源隔离训练原型供体 + 9 组对照（含同库双解码）+ 诚实科学裁决 |
| 8 | `r1_b_replication_300` | ReserveB | B_RESERVE | 2.0 h | `b2_train_512_dev300` | — | 仅 B2 达到 `PROMOTE` 时激活；**严格同时加载 B2 权重与冻结 OOF 校准器** |
| 9 | `r2_b_core_ablations` | ReserveB | B_RESERVE | 1.5 h | `b2_train_512_dev300` | — | 无回退 / 单库 / 跨库 / 安慰剂窗核心消融（加载冻结权重与校准器） |
| 10 | `c0_mrrb_pair_and_probe_gate` | StageC0 | C_CONDITIONAL | 0.5 h | `b0_consistency` | `b1`, `b2`, `a0`, `a1` | $\ge 256$ 独立源角色对门禁 + **真实 32 例 EVCap `llama_proj` 显存与梯度探针** |
| 11 | `c1_mrrb_train_vs_plain_ft` | StageC1 | C_CONDITIONAL | 4.0 h | `c0_mrrb_pair_and_probe_gate` | — | **真实 `llama_proj` 角色绑定训练 vs 同参数同步数普通微调** + 独立开发集生成与裁决 |
| 12 | `r3_matched_cost_baselines` | ReserveBaselines | RESERVE | 2.0 h | `b0_consistency` | `b1`, `b2`, `a0`, `a1` | 补全剩余匹配预算强基线（`cross_db_visual_greedy`, `fixed_mix`, `rrf`, `g3_cross_pool`） |

## 2. 四种情景下的诚实有效 GPU 任务容量重新核算

| 运行情景 | 实际执行任务链路 | 规划有效 GPU 容量 | 说明 |
|---|---|---:|---|
| **1. 正常成功路径（B 通过 + A 通过）** | `stage0b(1.0) + b0(0.5) + b1(2.5) + b2(6.5) + a0(0.5) + a1(3.5) + r1(2.0) + r2(1.5)` | **18.0 h**（核心 14.5h + B 储备 3.5h） | 精准覆盖 12–18h 无人值守窗口；如 Q-Former 缓存已齐则为 17.0h |
| **2. B 失败备用路径（B1 `FAILED_SCIENTIFIC`）** | `stage0b(1.0) + b0(0.5) + b1(2.5) + a0(0.5) + a1(3.5) + c0(0.5) + c1(4.0) + r3(2.0)` | **14.5 h** | 自动跳过 `b2`/`r1`/`r2`（省 10.0h），仍稳定位于 12–18h 窗口 |
| **3. A 失败路径（B 通过、A0 失败）** | `stage0b(1.0) + b0(0.5) + b1(2.5) + b2(6.5) + a0(0.5) + r1(2.0) + r2(1.5) + r3(2.0)`（及可选 `c0` 0.5h） | **16.5–17.0 h** | 自动跳过 `a1`，预算用于 B 复现、核心消融与公平强基线 |
| **4. A 与 B 均失败（仅 C 成立）** | `stage0b(1.0) + b0(0.5) + b1(2.5) + a0(0.5) + c0(0.5) + c1(4.0) + r3(2.0)` | **11.0 h** | 如 C0 也失败则 7.0h（不含 R3 为 5.0h）合法早停，绝不凑时长 |
| **5. C 不可用（C0 未达 256 源或探针失败）** | B 成功时同情景 1 = **18.0 h**；B 失败且 A 成功时 `stage0b+b0+b1+a0+a1+c0+r3` = **10.5 h** | **10.5–18.0 h** | 不伪造 C 容量，真实早停并写入 `NEXT_METHOD_RESEARCH_HOLD.json` |
