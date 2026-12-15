# UARCap U0 原始科研资产只读取证报告（中文）

- 生成时间（UTC）：`2026-12-15T10:11:39Z`
- 审查基线：`640bfe8837ae79c78d0e84fb857b5c7380838003`（`research/uarcap_global_scientific_review_20261215`）
- V2 冻结代码：`721cd5ac943dd047f5c77bf642afdedcb7b64fe5`；V2 结果分支：`379bd14feb5ab9473a5c59b9ce8febbcb27626b5`
- 约束执行：全程 CPU、`CUDA_VISIBLE_DEVICES=""`、`nice 19`、单线程、未加载 GPU 模型、未调用生成、未获取 `gpu.lock`、未写原始缓存；渲染/生成缓存全部只读。GPU 工时 = **0**。
- 结构化逐动作数据：`U0_RECOVERED_ACTIONS.jsonl.gz`（7980 行）、`U0_VIDEO_POOL_AUDIT.jsonl.gz`（5539 视频，含原始/去重候选与淘汰原因）。视频保留公开 MSR-VTT `video_id` 并附匿名键；来源仅匿名键 `sha256(cluster)[:16]`。

## 1. 2441 条非 keep 恒定的真实原因

**已核实是资产/候选池缺失，而非去重或预算截断：**

- 训练档视频数：U1 `train_512` 709；U2 `train_2048` 2885；U3 `train_3972` 5539。
- 动作记录：keep 每条视频 1 条；非 keep 在 U1=2441，U2=2441，U3=2441；记录总数 3150 / 5326 / 7980。
- 双库策略池文件只含 **1683 个冻结 split 视频键**（`probe_96` 141 + `train_512` 709 + `dev_300` 408 + `replication_300` 425）：
  - `indb_pool_json`：5182920 bytes，SHA256 `a03315d79ae6b7b58f9e1001071df0fdb08a52f1f8b8d68be92c0c955125f2d6`，键数 1683；
  - `crossdb_pool_json`：7298302 bytes，SHA256 `0d350395cb2b304ba6e4bfb9642cdf836b986cbd3872f66d22bb1fbbce1e4628`，键数 1683；
  - `base_ext_k5.json` 键数 6513（所有训练视频都有 base 字幕）。
- U2 新增 2176 个备用训练视频、U3 累计新增 4830 个：**全部不在任一检索池**（`videos_missing_both_pool_keys` U2=2176、U3=4830）。`build_candidate_moves` 对无池视频仅返回 `noop`；脚本写入 `eliminations` 明确记录 `in_db_swap:missing_or_empty_in_db_pool`、`cross_db_swap:missing_or_empty_cross_db_pool`。因此这些视频只贡献 1 条 keep，记录增量恰等于新增视频数：3150→5326（+2176），5326→7980（+2654）。
- U1 的 709 条视频中 2441 条非 keep 的构成：`in_db_swap` 701、`cross_db_swap` 335、`random_equal_budget` 630、`visual_coverage_swap` 86、`temporal_query_swap` 689；7 个视频无任何合法非 keep。淘汰原因计数：跨库无合法动作 374；视觉覆盖动作因上下文去重被删 616；随机动作因上下文去重删 79；时序尾部候选去重 13；库内无合法动作 8；7 个视频无非 keep 合法动作（三项均出现）。
- 三档 `pairwise_ranking_utility` 训练对都是 **1496**：源码 `gen_utility.py:214-227` 仅在**同视频内** `|y_i-y_j|>1e-4` 时配对。U2/U3 新增视频只有单条 keep（无同视频对），而 709 条 U1 视频的动作/缓存字幕/奖励完全相同；从缓存重建的 y 值计算三档均精确得到 1496，与回执一致。
- `n_unique_generations` 语义：`gen_utility.py:171-173,176-183` 在每次 `bridge.generate_caption` 返回后立即 `+=1`，**不区分缓存命中**；它就是逻辑生成调用/动作记录数（=keep+非keep记录），不是有效动作数也不是实际缓存未命中数。由缓存文件创建时间窗口可推断实际命中/未命中：
  - U1：709 keep 键任务前已存在（命中，来自之前任务同 key 生成），2441 非 keep 键在 U1 任务窗口内创建（未命中）；
  - U2：3150 键已存在（命中），2176 新 keep 键窗口内创建（未命中）；
  - U3：5326 键已存在（命中），2654 新 keep 键窗口内创建（未命中）。
  原始逐次 hit 标志未记录（缓存 JSON 的 `cache_hit` 全为写入时 false）；上述为单 Worker 文件 mtime 推断。

## 2. U2/U3 究竟扩展了什么

- 仅扩展了 **备用训练来源清单与 Q-Former `[16,32,768]` 逐帧视觉缓存**（V2 `v2_exp1_reserve_assets_2048` 增加 2176、`v2_exp2_reserve_assets_3972` 增加 2654；Q-Former 缓存目录现有 6513 个 `.npy`）。
- **未扩展同库/跨库检索候选池**（两个 pool JSON 键仍 1683），UB 新增视频因此只有 keep；base_ext 原本就覆盖全部 6513 训练视频。
- 复用的 1683 视频检索池、已有缓存、V1/V2 历史回执均保留；未修改原始缓存。

## 3. 原 U 预测网络是否实际持久化

**否。** 证据：
- `run_v2_overnight_worker.py:366` 传入 `checkpoint_dir`，但 `gen_utility.py:308-319` 调用 `net.fit(...)` 时未传 `checkpoint_path`，三份 TASK_RECEIPT 中所有 MLP `checkpoint_path: null`；
- 成对 NumPy 网络 `gen_utility.py:203-289` 仅返回内存对象，Worker 只存摘要（`n_pairs/initial_loss/final_loss/weight_l2_change/n_trainable_params`）；
- 每折 OOF 网络在 `decision_calibrator.py:162-260` 局部创建，只返回 calibrator 摘要与 fold audit；实际只持久化了三份 `route_u_calibrator_seed42.json`（仅含 margin、MAE、样本数、源簇数、残差 SHA256、seed/alpha 等，不含权重或逐样本预测）；
- 在 V2 与 V1 运行目录限定搜索（utility/pairwise/oof/route_u 名称及 U task 目录）仅找到三份 calibrator JSON，无 U 模型 `.pt/.npz/.pkl`。

## 4. 恢复的真实动作与留折预测

- 真实动作：**全部恢复 7980 条记录 / 5539 视频**（U1 3150、U2 5326、U3 7980；keep 5539 + 非 keep 2441）。所有 7980 条缓存键均存在（`missing_caption_cache_entries=0`），记录含：公开 video_id + `video_anon_key` + `source_anon_key`、所属 scales、每档 source-grouped 5 折 fold、原始检索候选与过滤统计、去重候选、选中动作及淘汰原因、证据上下文/提示 SHA256、cache key 路径与缓存字幕、24 维特征、重建真实收益 y、重复输出标记数据。详见 `U0_RECOVERED_ACTIONS.jsonl.gz` 与 `U0_VIDEO_POOL_AUDIT.jsonl.gz`。
- 重建验证：三档真实 y 计算得到 pair 数均精确 **1496**（与回执一致）；唯一源簇数 512/2048/3972 与三份回执一致；缺失缓存 0。
- 留折预测（OOF predictions）：**0 条可恢复，NOT_IDENTIFIABLE**。只可确定性恢复每档 5 折源分组折号（`build_source_grouped_folds` seed=42）；逐样本 OOF 预测、残差、折模型权重均未持久化。因此 `original_U_oof_predictor_replay = NOT_IDENTIFIABLE`，未用训练损失代替。原回执 OOF MAE（4.923732 / 2.909723 / 1.939495）也无法独立复算逐样本对比。

## 5. 简单策略与原 U 的回放结果（全视频分母，CIDEr×100）

| Scale | Videos | Rows | Non-keep | Pairs | Mean y(nonkeep) | Zero MAE | Zero MAE nonkeep | Fold-mean MAE | Fold-median MAE | Text-sim gain | Visual-sim gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U1 | 709 | 3150 | 2441 | 1496 | -0.066449 | 4.896662 | 6.318920 | 5.041942 | 4.896662 | -0.175514 | -0.182016 |
| U2 | 2885 | 5326 | 2441 | 1496 | -0.066449 | 2.896073 | 6.318920 | 2.961609 | 2.896073 | -0.043133 | -0.044731 |
| U3 | 5539 | 7980 | 2441 | 1496 | -0.066449 | 1.932893 | 6.318920 | 2.000524 | 1.932893 | -0.022466 | -0.023298 |

- **零预测 MAE**（全/keep/非keep/每视频宏平均/每来源宏平均）：U1 4.896662 / 0.000000 / 6.318920 / 4.757078 / 4.604351；U2 2.896073 / 0 / 6.318920 / 1.169070 / 1.151088；U3 1.932893 / 0 / 6.318920 / 0.608913 / 0.593512。
- **训练折均值/中位数基线（源分组 OOF 折）**：U1 mean MAE all 5.041942 (keep 0.177807, nonkeep 6.454753), median 4.896662；U2 mean 2.961609 (nonkeep 6.374903), median 2.896073；U3 mean 2.000524 (nonkeep 6.375440), median 1.932893。所有折中位数均为 0（因 keep 及重复输出使多数/中位收益为 0），故 median 基线等价于零预测。原回执 OOF MAE（4.9237/2.9097/1.9395）在数值上高于同口径零预测 MAE（4.8967/2.8961/1.9329）与折均值 MAE。
- **简单策略真实回放**（每视频选分数最高的非 keep 动作，无动作则 keep=0）：
  - 文本相似度（选候选与替换槽位的 Jaccard 内容词重叠最大）：U1 all-video -0.175514，macro-source -0.377642；U2 -0.043133 / -0.094410；U3 -0.022466 / -0.048679。另一文本定义（候选与任一 base 字幕最大重叠）U1 0.007751、U2 0.001905、U3 0.000992（仅微弱正值，不具实质收益）。
  - 视觉相似度（选候选 `visual_sim` 最大）：U1 -0.182016 / macro -0.148216；U2 -0.044731 / -0.037054；U3 -0.023298 / -0.019105。视觉覆盖启发式（0.6*visual_sim+0.4*novelty）U1 -0.120305，U2 -0.029565，U3 -0.015399；随机策略 U1 -0.307877。
  - **原 U 留折预测器回放**：**NOT_IDENTIFIABLE**（无 OOF 预测/权重；不能用训练损失代替）。
- **重复输出**：U1/U2/U3 的 2441 条非 keep 中，697 个视频含多条非 keep；同视频非 keep 无序对 3206 对，其中 2300 对字幕完全一致 → **71.740487%**；非 keep 字幕与 keep 字幕完全一致 **1851/2441 = 75.829578%**；非 keep 中 y=0 共 1851，y>0 276，y<0 314。大量非 keep 动作生成与保持原样完全相同的字幕，说明当前动作空间有效增量高度冗余。

## 6. 仍不可识别的科学问题

详见 `U0_MISSING_EVIDENCE_REGISTER.json`：
1. 原 U OOF 逐样本预测/残差与折模型权重缺失 → 无法独立复算 OOF 指标、原 U 策略留折收益/校准阈值实际效果；
2. 原网络（3 MLP + pairwise + 5 折校准网络）权重未持久化 → 无法重载、无法做真正的线上选择回放或模型状态哈希核查；
3. 生成 token IDs/logprobs 未持久化（仅有 caption 文本）→ 无法做 token 前缀分歧、beam 序列、概率校准分析；
4. 原始逐次缓存 hit/miss 标志未记录（只能由文件创建时间推断）；
5. 原始逐行动作/收益表未单独保存（本次由确定资产与缓存精确重建并通过对数/源簇数交叉验证，但无法与不存在的原文件逐字节比较）；
6. V2 未运行任何 dev300/replication/外域上的 U 推理选动作评估（`evaluate_route_u_gate` 未被调用），不存在端到端部署收益证据；`PASS` 仅表示训练流程完成。

## 7. GPU 工时与旧 V3 状态

- 本 U0 取证 GPU 工时 **0**；未导入/加载 GPU 模型，未运行生成，`CUDA_VISIBLE_DEVICES=""`，未获取或删除 `gpu.lock`，未写任何缓存。
- 同期旧 V3：Worker PID `2414430` 持续运行 `prep__p8a_relevance_redundancy_packs`；最后读得心跳 samples `2750/2990`（`PREP_P8A:videoufo_full:qfes_matched_low_red:k5`），`RESEARCH_HOLD.json` 不存在，未触碰其 DAG/Watchdog/锁。

## 8. 关键文件与哈希

- 必读文件哈希见 `U0_ASSET_REGISTRY.json`（含 base_ext、references、双池、split manifest、V2 配置、三份回执与校准器、V2/V1 源码等 SHA256 与键数）。
- 结构化输出：`U0_RECOVERED_ACTIONS.jsonl.gz`（7980 行）、`U0_VIDEO_POOL_AUDIT.jsonl.gz`（5539 行）；全部交付文件哈希见 `SHA256SUMS.txt`。
- 关键源码：`gen_utility.py:68-132,135-200,203-289,292-353,356-383`；`run_v2_overnight_worker.py:359-372`；`utility_learner.py:52-149`；`decision_calibrator.py:142-260`；`candidates.py:45-230`；`source_isolation.py:355-405`；`evcap_bridge.py:244-270,641-707`；`stats_eval.py:52-94`。
