# 今晚 12–18 小时无人值守 GPU 预算与动态调度计划 (`GPU_BUDGET_PLAN.md`)

目标硬件：单卡 **NVIDIA RTX A6000 48GB**（混合精度 `fp16`、冻结主干、逐帧 Q-Former 缓存、批大小从 1 探测、峰值显存上限 **44 GiB**）。

> **声明**：下表工时为基于单卡 A6000 的规划预算估算，不是实测工时；调度器在运行首个真实 GPU 阶段后，将依据实测吞吐自动按指数平滑系数 (`0.5`，限幅 `[0.5x, 2.5x]`) 动态校准剩余任务预算。

## 1. 全任务预算与依赖矩阵（对应 `EXPERIMENT_DAG.json`）

| 序号 | Task ID | 阶段 | 轨道 | 规划 GPU 工时 | 硬依赖 (`depends_on`) | 等待终态 (`wait_after_terminal`) | 触发/失败规则 |
|---:|---|---|---|---:|---|---|---|
| 1 | `stage0_cpu` | Stage0 | COMMON | 0.0 h | — | — | CPU 资产探针 + 来源隔离 + 真实 Tokenizer 预算门禁 |
| 2 | `b0_consistency` | StageB0 | B_CORE | 0.5 h | `stage0_cpu` | — | 优先复用协议一致的 V3 30-video 复现（0h）；不通过则停机 |
| 3 | `b1_probe_96` | StageB1 | B_CORE | 2.5 h | `b0_consistency` | — | **B0+B1 $\le$ 3.0h**；失败标记 `FAILED_SCIENTIFIC` 不重试 |
| 4 | `b2_train_512_dev300` | StageB2 | B_CORE | 6.5 h | `b1_probe_96` | — | **B0+B1+B2 $\le$ 9.5h**；三固定种子 42/43/44 |
| 5 | `a0_dispute_gate` | StageA0 | A_CORE | 0.5 h | `b0_consistency` | `b1_probe_96`, `b2_train_512_dev300` | 合法多词/事件争议上界 $\ge 1.0$ CIDEr；不通过跳过 A1 |
| 6 | `a1_lcev_train_eval` | StageA1 | A_CORE | 3.5 h | `a0_dispute_gate` | — | A0+A1 = 4.0h；含 8 强基线 + 同库双解码对照 |
| 7 | `r1_b_replication_300` | ReserveB | B_RESERVE | 2.5 h | `b2_train_512_dev300` | — | 仅在 B2 达到 `PROMOTE` 时激活（并动态提权） |
| 8 | `r2_b_core_ablations` | ReserveB | B_RESERVE | 2.0 h | `b2_train_512_dev300` | — | B2 完成后运行无回退/单库/跨库/安慰剂核心消融 |
| 9 | `c0_mrrb_pair_and_probe_gate` | StageC0 | C_CONDITIONAL | 0.5 h | `b0_consistency` | `b1`, `b2`, `a0`, `a1` | $\ge 256$ 独立源 + 32 例显存/梯度探针；不通过跳过 C1 |
| 10 | `c1_mrrb_train_vs_plain_ft` | StageC1 | C_CONDITIONAL | 4.0 h | `c0_mrrb_pair_and_probe_gate` | — | `llama_proj` 角色绑定 vs 同参数同步普通微调 |
| 11 | `r3_matched_cost_baselines` | ReserveBaselines | RESERVE | 2.0 h | `b0_consistency` | `b1`, `b2`, `a0`, `a1` | 6 组匹配计算成本强基线补全 |

## 2. 四种典型运行路径与总容量核算

1. **正常成功路径（B1 通过 + B2 达到 `PROMOTE`）**：
   - 核心闭环：`B0 (0.5h) + B1 (2.5h) + B2 (6.5h) + A0 (0.5h) + A1 (3.5h)` = **13.5 GPU h**
   - 叠加高价值 B 储备（自动提权优先于 C）：`r1_b_replication_300 (2.5h) + r2_b_core_ablations (2.0h)` = **+4.5 GPU h**
   - **正常路径总任务容量 = 18.0 GPU h**（若 B0 复用 V3 结果则为 17.5h，精准覆盖 12–18h 无人值守窗口；轻薄本 `dry-run` 实测 16.65h 自动触发 `DEFERRED_BY_BUDGET` 并安全进入 `NEXT_METHOD_RESEARCH_HOLD.json`）。
2. **主方法 B 失败的自动备用路径（B1 `FAILED_SCIENTIFIC`）**：
   - 自动将 `b2_train_512_dev300`, `r1_b_replication_300`, `r2_b_core_ablations` 标为 `SKIPPED_BY_GATE`（节省 11.0h）；
   - 自动切换至：`B0 (0.5h) + B1 (2.5h) + A0 (0.5h) + A1 (3.5h) + C0 (0.5h) + C1 (4.0h) + R3 (2.0h)` = **13.5 GPU h**（仍完整落在 12–18h 有效科研窗口内）。
3. **条件储备池容量**：
   - 独立储备任务（`r1` 2.5h + `r2` 2.0h + `r3` 2.0h）合计 **6.5 GPU h**（若叠加条件 C 轨 `c0+c1` 4.5h，全备选池总规划容量 11.0h）。
4. **全线科学失败路径（B1 + A0 + C0 均不通过）**：
   - 仅耗时约 **4.0 GPU h**（加可选 R3 共 6.0h）即合法提前结束，保留全部负结果并写入 `NEXT_METHOD_RESEARCH_HOLD.json`；**绝不为了凑够 12 小时而继续无效实验，也绝不重启旧 QFES 或 P10**。
