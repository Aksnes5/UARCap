# UARCap V3 科研计划战略收缩与精选执行方案（2026-12-14）

## 1. 战略收缩背景与实时基线

- **决策依据**：截至最新服务器实时快照（`bn/uarcap-v3-stage1-preflight-20261206` @ `40d0be69cf73a30487b48ef57dacb642b88fb17d`，`2026-12-14T04:22:12Z`），已完成 `122/249` 项 DAG 任务（正式评估 `108` 组，累计有效 GPU 工时 `151.345 h`），其中 P0/P1/P2/P3 已全部完成、P4A 仅剩最后 1 项正在运行。
- **核心实证结论**：在 P2+P3 全部 10 个 `(规模 × k)` 条件上，`F5` 相对随机片段删减基线 `F2A` 为 5 胜 5 负，`p_raw < 0.05` 为 `0/10`，`p_holm < 0.05` 为 `0/10`。因此不再继续消耗约 `144 h` GPU 算力无条件扩展旧方法实验矩阵，而是通过版本化策略文件 [`RESEARCH_EXECUTION_POLICY_20261214.json`](RESEARCH_EXECUTION_POLICY_20261214.json) 将剩余任务收缩至 **7.35–9.19 GPU 小时** 的精选高价值实验与必要复现验证，执行完毕后自动进入 `AUTHORIZED_WORK_COMPLETE / RESEARCH_HOLD` 安全空闲状态，为下一阶段方法型创新研究预留 **137.84 GPU 小时（节省 94.99%）**。

## 2. 249 项冻结 DAG 的无遗漏三分划分

原始冻结 DAG（`TASK_DAG.json`，249 项任务，所有任务 ID 与依赖关系保持原样不删改）严格划分为三部分（`122 + 17 + 110 = 249`）：

| 类别 | 任务数 | 预计新增 GPU 工时 | 说明 |
|---|---:|---:|---|
| 历史已完成保留（`COMPLETE_VERIFIED`） | 122 | 0.000 h | 全部保留预测、指标与回执，绝不重跑 |
| 本轮获准继续的 DAG 任务（`AUTHORIZED`） | 17 | 7.275 h（按 `40d0be6` 剩余计） | P4A 收尾 2 + M4/M5/M6 3 + P5 A3/M7 4 + P6 最小 Gate 1 + P7 6×Original/Gate 7 |
| 独立核验任务（DAG 外隔离输出） | 4 | 0.075 h（保守 0.150 h） | P5 A3 零 GPU 构建、服务器补充诊断导出、30 视频三模式复现实验、P7 六组阶段性报告 |
| 本轮主动暂缓的 DAG 任务（`DEFERRED`） | 110 | **节省 137.840 h** | 保留原始 DAG 状态与依赖，不标完成/失败，不删任务，仅允许显式授权恢复 |

## 3. 本轮获准任务详情与科研边界

### 3.1 P4A 收尾与 M9 交付（2 项，剩余约 0.80 h）
- 允许正在执行的 `p4a__chain_c_videoufo_500k__original__k5` 在自然边界正常完成（若部署时已 `COMPLETE_VERIFIED` 则绝不重跑），并完成 `milestone__M9_P4A_INDEP_12`。

### 3.2 M4 / M5 / M6 零 GPU 里程碑补交（3 项，0.000 h）
- 修复历史 `*token*` 路径误报后，零 GPU 恢复 `milestone__M4_P2_QFES_FREEZE`、`milestone__M5_P2_QFES_CORE_24`、`milestone__M6_P3_QFES_SCALES`，复用全部已完成结果。

### 3.3 P5 A3 三组实验与 M7 交付（4 项，4.125 h）
- 零 GPU 复用已有三库 `{db}__f5_cap_utility__k7.json` 构建 `msrvtt_orig`、`videoufo_100k`、`videoufo_full` 的 A3 证据包，严格保持冻结参数：`a1_abstain_sim=0.22`、`a1_rel_drop_ratio=0.90`、`a2_novel_gain_min=0.45`、`a3_joint_stop=0.30`。
- 禁止在资产缺失时静默回退到 A1/A2，禁止在 `test2690` 重调参数。
- **CONF8 边界**：`CONF8` 的最强固定 `k` 基线必须由同运行条件 `dev300` 结果选择；已配置独立校验器 `verify_p5_conf8_eligibility.py`，若缺少必要同条件 `dev300` 固定 `k` 资产则不得自动宣称 CONF8 完成。

### 3.4 P6 本地 Tokenizer 修复与最小 CUDA 一致性 Gate（1 项，0.150 h）
- 仅运行 `gate__p6_fusion_decoupled_invariance` 验证本地 Vicuna 路径修复与跨门控融合视觉张量不变性（该加载入口同时被 P7 MSVD 共用）。
- **硬边界**：P6 跨门控融合不是 MSR-VTT 与 VideoUFO 双检索库融合；Gate 通过后**绝不自动释放** 12 组 P6 正式融合实验与 `milestone__M8_P6_FUSION_12`。

### 3.5 P7 MSVD 认证与六组 Original 基线（7 项，2.200 h）
- 先执行 `gate__p7_msvd_authentic_assets` 认证 `test670` 唯一 ID、视觉输入、官方 GT、checkpoint、MSVD 域内池与 VideoUFO 检索池。
- 仅允许运行 6 组 Original：`p7__msvd_orig__original__k{1,3,5}` 与 `p7__videoufo_full__original__k{1,3,5}`；其余 8 组 QFES/F2A 与 `milestone__M10_P7_MSVD_14` 全部暂缓，绝不伪造 M10 完成，改由 `generate_p7_original6_partial_report.py` 输出独立阶段性报告。
- **外部验证防污染边界**：MSVD 可能作为未来新方法的外部验证数据集。完成 6 组基线仅用于建立固定锚点，严禁在后续方法开发中反复查看 MSVD 逐样本测试结果或据此调参；独立报告工具会将汇总指标与逐样本预测隔离记录，并明确登记历史暴露状态。

### 3.6 独立补充证据导出与 30 视频最小推理复现实验（约 4.5–9 GPU 分钟）
- 零 GPU 执行 `export_minimal_per_video_diagnostics.py`，导出 1112 missing keys 五组精确分类、F4/F5 逐视频 token 预算、dev/formal 2×2 输入输出对齐及全量 2990 源视频 URL 跨划分核查。
- 在严格遵守 `/home/bn/videoufo_research/gpu.lock` 且输出至独立目录 `runs_audit_30video_evalmode/` 的前提下，对 `DEV_FORMAL_INPUT_OUTPUT_ALIGNMENT.json` 冻结的 30 条视频执行 Mode A（原始 faithful ×2）、Mode B（仅 `video_Qformer.eval()` ×2）、Mode C（完整 `model.eval()` ×2）最小复现实验，绝不混入正式实验目录。

## 4. 本轮暂缓清单（共 110 项 DAG 任务，节省 137.840 GPU-h）

| 阶段 | 暂缓任务数 | 节省 GPU 工时 | 关联暂缓里程碑 |
|---|---:|---:|---|
| P4B | 14 | 17.400 h | `milestone__M13_P4B_INDEP_12` |
| P6 正式融合推理 | 12 | 20.040 h | `milestone__M8_P6_FUSION_12` |
| P7 剩余 QFES/F2A | 8 | 2.800 h | `milestone__M10_P7_MSVD_14` |
| P8A | 13 | 16.500 h | `milestone__M14_P8_MECHANISM_20` |
| P8B | 9 | 11.000 h | （同上） |
| P9 VidHalluc | 7 | 15.100 h（不含未计入特征提取） | `milestone__M11_P9_VIDHALLUC_6` |
| P10 D/CF 扩展 | 40 | 55.000 h | `milestone__M12_P10_CFD_40` |
| FINAL | 1 | 0.000 h | `final__v3_unified_report_and_delivery` |
| **合计** | **110**（含 6 项里程碑 + 1 项 FINAL） | **137.840 h** | 全部保留原状态，显式授权方可恢复 |

## 5. 精选任务完成后的主动暂停与恢复

- 全部 17 项获准 DAG 任务终态化后，调度器写入 `AUTHORIZED_WORK_COMPLETE` 终态与 `<runtime_root>/RESEARCH_HOLD.json` 并正常退出，Watchdog 识别为 `RESEARCH_HOLD_NO_RESTART`，绝不重启 Worker、绝不触发 `WATCHDOG_CRITICAL.json`、绝不自动释放 P10 等旧任务。
- 未来若需恢复任一暂缓阶段，必须通过 `resume_deferred_phase.py --authorize-phase <PHASE> --confirm-operator` 显式授权。
