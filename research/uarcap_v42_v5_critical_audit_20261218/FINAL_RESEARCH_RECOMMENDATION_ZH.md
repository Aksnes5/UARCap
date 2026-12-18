# UARCap V4.2 / V5 全局科研自审最终中文决策报告

> **审计日期**：2026-12-18 · **独立交付分支**：`antigravity/uarcap-v42-v5-critical-audit-20261218`
> **执行边界确认**：本轮审计**未中断**服务器正在运行的 V4.2 `S3a` 媒体隔离任务（`4962084e`），**未静默修改**任何已冻结的 V4.2（`9139e8f8` / `1c42fe44`）或 V5（`be12c083`）源码、协议、阈值或历史结果，**未接触**任何封存测试集（`test2690` / `test2990`），零新增人工标注。所有新增数学证明、缺陷修复原型与受控结构验证均独立交付于 `research/uarcap_v42_v5_critical_audit_20261218/`。

---

## 一、【最高优先级独立警示】影响正式实验科学有效性的重大缺陷报告（按第十节要求单独上报）

在深入逐行核查 V4.2（`9139e8f8`）与 V5（`be12c083`）真实源码并对接真实 `transformers.LlamaForCausalLM` 及 Vicuna SentencePiece 语义后，发现 **4 项会直接破坏 V5 正式 GPU 实验科学有效性的重大缺陷**，以及 **1 项 V4.2 理论方差风险和 1 项 V4.2 非阻塞后处理脚本 Bug**。**以下缺陷均未静默修改，请审阅后决定修补时机：**

| 编号 | 严重程度 | 受影响阶段 | 源码精确位置 | 缺陷实质与量化实证（`critical_audit_results.json`） | 最小修复方案 |
|---|---|---|---|---|---|
| **`V5-S1`** | **高（阻塞 V5 全部 GPU 实验有效性）** | **V5 Gate 0、Gate 1、Gate 2、Gate 3 全部阶段** | `research/uarcap_next_gen_pytorch/src/uarcap_next_gen/u_idf_scorer.py:L229-L253`（`EVCapPromptBuilder.build`） | 将 `p_after_head`、每条 `"\n" + cap` 和 `p_after_tail` **分段多次调用** `tokenizer()`；而生产 `EVCap.prompt_wrap`（`29ec97de:L227-L234`）与 V4.2（`server_backends.py:L774`）对整段 `p_after` **单次拼接分词**。在 Vicuna 真实 `LlamaTokenizer`（`add_dummy_prefix=True`，ID `29871='▁'`）下，`k=5` 时 V5 额外凭空注入 **6 个非法 `▁` Token**（`prod=55` vs `v5=61`），导致 V5 全部似然打分与训练 Prompt **与生产 EVCap 不一致**！ | 改为单次整串 `p_after_full` 分词，并通过累积前缀长度反推 `caption_spans`（见原型 `FixedEVCapPromptBuilder`，已验证与生产逐 Token **100% 严格一致**）。 |
| **`V5-S2`** | **高（直接破坏 V5 Gate 3 科学有效性）** | **V5 Gate 3（`VV-ABG` 训练与推理）** | `research/uarcap_next_gen_pytorch/src/uarcap_next_gen/vv_abg_torch.py:L318-L321`（`VVABGAttentionContext`） | 注意力偏置仅作用于 `q_abs >= prompt_len - 1`，导致位于检索文本末尾（`ret_end`）与生成起点之间的 **6 个模板后缀 Token**（`"."` `"\n"` `"This"` `"video"` `"shows"` `"\n"`）**完全不受门控**！第 0 层这些后缀 Token 无障碍吸收被抑制的幻觉实体，第 `1..31` 层再将其转发给生成 Token（**2-hop 旁路泄漏**）。在真实 3 层 `LlamaForCausalLM` 上，即便对全部检索 Token 施加极端 `-1000.0` 抑制，V5 仍泄漏 **`25.32%`** 的原始 Logit 差异（`0.01897 / 0.074922`）！ | 将门控起点由 `prompt_len - 1` 改为 **`ret_end`**（`FixedVVABGAttentionContext`）。实证验证：`-1000.0` 抑制下泄漏降至严格 **`0.0`**，且检索段自编码无失真、`TF == KV-Cache` 误差 **`1.19e-7`**！ |
| **`V5-S3`** | **中高（扭曲奖励排序与终止概率）** | **V5 Gate 0（`U-IDF`）与 Gate 3（`VV-ABG` CE 损失）** | `u_idf_scorer.py:L122-L123, L374, L451-L452`；`gate3_runner.py:L343-L348`；`vv_abg_torch.py:L280-L360` | ① `U-IDF` 与 Gate 3 均**遗漏 EVCap 真实终止符 `end_sym="\n"`**（直接重演 V2 `C1/N3` 训练崩溃的第一诱因！）；② `TrainingCorpusIDF` 将父词 IDF 赋给每个子词后除以子词加权和 $\sum_W m_W w_W$ 而非词加权和 $\sum_W w_W$，导致 2 子词稀有实体（如 `volleyball`）的归一化增益被**人为腰斩至 `0.5238×`**（`1.56617 -> 0.82037`）；③ `VV-ABG` 零初始化未在无梯度时做 Hook 短路（FP16 下可能触发 PyTorch SDPA 内核切换漂移），且 `vv-abg-compat-check` 仅测 `llama.generate()` 而未测真实无 KV-Cache 的 `evcap_external/search.py:beam_search`！ | ① 统一补齐 `end_sym="\n"`；② 改为词级链式法则归一化（`score_word_chain_rule_u_smi`，1/2 子词严格不变性 `1.56617 == 1.56617`）并零成本增加幻觉侵入惩罚 `H_risk`（`U-SMI`）；③ 零偏置无梯度时直接 `return None` 短路，并补齐 `search.py:beam_search` 真实接口测试。 |
| **`V5-M1`** | **中（论文数学致命硬伤）** | **V5 论文理论表述（`SC-VRSS`）** | `RECOMMENDED_METHOD_SPEC.md` 与 `sc_vrss_torch.py` | 论文方案宣称 `SC-VRSS` 贪心目标满足“单调次模与 $(1-1/e)$ 近似保证”，但 `-w_red * max_{j in S_{t-1}} z_i^T z_j` **具有路径依赖性**（3 元素反例：`order(a,b,c) = -1.7` vs `order(b,c,a) = -1.1`，差值 `0.60`），**根本不是任何集合函数 $F(S)$ 的边际增益**，且含负项破坏单调性！投稿必遭优化审稿人直接拒稿。 | 彻底撤回“单调次模”宣称，直接替换为数学诚实、可端到端求导的**视觉残差序贯策略 `SC-VRR`**（$\pi_\theta(c_1,\dots,c_K \mid v) = \prod_t \pi_\theta(c_t \mid v, c_{<t})$）。 |
| **`V4.2-M1`** | **中高（科研风险预警，非代码 Bug）** | **V4.2 128-source GPU Pilot 门禁判定** | `exact_pl_gradient.py:L795-L815` 与 `FROZEN_PILOT_DECISION.json` | 无偏性严格成立（最大偏差 `5.88e-15`），**但**在真实 5 槽位场景下，因 $K-m = 3\text{--}4$ 个共享槽位强正相关、掉队样本造成 $w_T(1-w_T)$ 坍缩至 `0.062 -> 0.0048`、U0 实测 `75.83%` Beam 平台平局、以及离策略硬 Top-5 基线偏移 $\Delta_b$，蒙特卡洛相图（`exp1b`）显示 **$G_T$ 在 `S1–S5` 全部 5 组场景均未打败 $G_I$，在 `S2–S5` 全部输给 2-sample RLOO $G_R$ 的 3-vs-2 冷解码成本方差（`1.17x–1.65x` 更差）**！ | **无需中断正在运行的 V4.2 `S3a` 与 Pilot**（Pilot 门禁本身会公平实测 `G_T` vs `G_I` vs `G_R`）；但**不要将整篇论文押注在 $G_T$ 降方差上**，提前准备好 `SC-VRR + EC-MULD` 与 `V4.2-RLOO-Lite` 作为主路线/备选路线！ |
| **`V4.2-D11`** | **低（非阻塞后处理 Bug）** | **仅影响 Pilot 完成后的下游臂自动选择脚本** | `research/uarcap_v42_frozen_pilot/src/uarcap_v42_pilot/training_contract.py:L47` | 读取 `pilot_decision.get("mechanism", {}).get("mean_norm2", {})`，而 `pilot_runner.py` 实际写入 `pilot_decision["decision"]["statistics"]["mean_norm2"]`。**不影响正在运行的 `S3a` 及冻结 Pilot 执行本身。** | 待 Pilot 跑完后再做 1 行 Schema 键路径修复即可。 |

> **对当前服务器运行任务的明确结论**：正在 Ubuntu A6000 服务器上运行的 **V4.2 `S3a` CPU 百万视频 PDQ256+SHA256 媒体隔离（`4962084e`）100% 科学有效且极具论文价值**（既是 V4.2 也是 V5 与新方法 `SC-VRR` 的共同反泄漏基石），**绝不可中断！** 但 **V5 在修复 `V5-S1`、`V5-S2`、`V5-S3` 之前，禁止上机执行任何正式 GPU Gate！**

---

## 二、核心科研自审结论（基于真实源码、233h V3 终态数据与 2023–2026 文献查新）

### 1. 对 V3（233.09 GPU 小时，48 项授权任务全完成 `0b1cf7e5`）的重新定位
- **真实核心现象（严格复算 5 条嵌套链 A–E）**：
  - `k=5`：`10K (68.32)` → `100K (69.38, +1.07)` → `500K (69.53, +0.14，B/C 链下降)` → `1.09M (69.71, +0.19)`，仍显著低于 6.5K 域内 `MSR-VTT orig (70.86, -1.15)`。
  - `k=7`：`10K (67.79)` → `100K (68.49, +0.69)` → `500K (68.35, -0.14，4/5 条链负增长！)` → `1.09M (68.53)`，较 `MSR-VTT orig (70.79)` 落后 **`-2.26`**（Holm $p=0$）。
  - **跨数据集剧烈坍塌**：MSVD `test670` 在 `k=5` 下由 `msvd_orig (154.59)` 暴跌至 `videoufo_full (147.13)`（**`-7.46` CIDEr**）。
  - **内在机制**：不是单边崩溃，而是**对称盈亏抵消**（`10K→500K k=5`：`+5.04` 收益被 `-3.90` 损伤抵消；`100K→500K k=7`：`+3.20` 收益被 `-3.36` 损伤反超）。且 **P8A 实证打破了“简单词汇去冗余有效”的幻想**：`high_rel_low_red` 在 `1.09M` 上 `k=5 (68.94)` 比 `Orig (69.71)` 低 `-0.77`，`k=7 (67.23)` 比 `Orig (68.53)` 低 `-1.30`！
- **论文用法**：将全部 233h V3 成果压缩为 **≤ 1 页的高密度研究动机（Section 2，1 张双栏图）**，绝不把论文写成诊断报告。

### 2. 对 V4.2 的客观裁决
- **真正有价值的部分**：① 百万级真实媒体去重与同域嵌套链构建（杜绝 YouTube 隐性近重复泄漏，极大抬高论文实验可信度）；② **真实扩库竞争对手构造**（$\text{Top-}M(\mathcal{C}_L) \setminus \text{Top-}M(\mathcal{C}_S)$ 天然捕获百万库新增的稀有真事实与高相似假干扰！）。
- **结构性短板**：① 独立单句打分（IIA 假设）无法学习 5 条字幕之间的视觉互补性；② 对合估计器 $G_T$ 在真实 5 槽位下极易在方差与 3-vs-2 解码成本上输给 `G_I` 与 `G_R`；③ 百万级全库反向 VJP 在锐利 $\tau \approx 0.006$ 下超过 99.9999% 尾部权重 $<10^{-7}$，计算投入产出比偏低。

### 3. 对 V5（`U-IDF` + `SC-VRSS` + `VV-ABG`）的客观裁决
- **文献查新红线（`NOVELTY_LITERATURE_AUDIT.md`）**：
  - `U-IDF` 的空检索对比差分与 **GainRAG (ACL 2025)**、冻结 LM 似然蒸馏与 **REPLUG (NAACL 2024)** 高度重叠——不能作为核心原创算法宣称，只能作为准确、低成本的训练信号组件。
  - 静态枢纽度标准化 `(s - mu_C) / sigma_C` 本质是 **QB-Norm (Bogolin et al., CVPR 2022)**——必须直接引用并列为独立基线，绝不能改名宣称原创。
  - `VV-ABG`（冻结 LVLM 注意力抑制偏置）落入 2024–2026 最拥挤赛道（**PAI ECCV 2024、OPERA CVPR 2024、VCD CVPR 2024、AdaCAD NAACL 2025、DAGCD、CAG**），且 `1.10M` 参数训练在 `512` 个源上（`2,148` 参数/源）面临严重过拟合与“一刀切压制检索文本”质疑（受控未知实体测试 `exp3` 中高参门控测试准确率直接崩至 `0.465` 随机水平！）。
- **`SC-VRSS` 内部结构缺陷**：固定 4 条水平图像带先验（`reg_bias`）、缺乏正交正则、错误宣称单调次模（`V5-M1`）、静态 Patch 覆盖权重在仿真中塌缩至 `w_cov -> 0`。

---

## 三、最终推荐方法路线：检索器优先的简洁统一框架

**结论：不要强行拼凑“三模块 V6”，也不要让 V4.2 和 V5 各说各话。** 两者在剥离脆弱组件后，可以**极其自然地统一为单一、高原创性、极低推理开销的检索器主方法**：

### 主推荐方法：`SC-VRR` + `EC-MULD`（Scale-Calibrated Visual-Residual Sequential Retrieval）
1. **核心原创算法（弥补 V4.2 与 V5 的共同空白，明确区别于 SetR ACL 2025 与 ColPali ICLR 2025）**：
   - 在每一步 $t = 1 \dots K$ 显式维护视频 196 个冻结 X-CLIP 视觉块上的**未解释视觉残差状态** $u_p^{(t)} = 1 - \sigma(\gamma \max_{j \in S_{<t}} \langle \hat{I}_p, \hat{e}_j \rangle - \beta)$；
   - 通过 **Unexplained-Patch Residual MaxSim (`UR-MaxSim`)** 直接在 X-CLIP 已校准的视觉-文本空间中搜寻**尚未被前序字幕解释的视觉事实**（彻底取消 4 水平条带启发式、彻底解决多视觉方面平均模糊问题、彻底抛弃虚假次模宣称！）；
   - 结合**尺度自适应可学习枢纽度惩罚**（`lambda_hub >= 0`，以 `softplus(raw) - log(2)` 零点活梯度初始化）与平滑序贯重叠惩罚，总参数量仅 **`~66K`**，百万库推理额外延迟 **`<5 ms`**（相比 EVCap `1,350 ms` 5-beam 解码几乎为零，且 **0 生成器改动**！）。
2. **统一训练框架 `EC-MULD`（有机吸收 V4.2 与 V5 精华）**：
   - **候选池来自 V4.2**：在通过 `S3a` 媒体隔离的嵌套库上，直接构造真实扩库竞争池 $\mathcal{P}(v) = \text{Top-}M(\mathcal{C}_S) \cup (\text{Top-}M(\mathcal{C}_L)\setminus\text{Top-}M(\mathcal{C}_S)) \cup \text{Patch-Top}$；
   - **主监督来自修复版 `U-SMI`**：修复 `V5-S1`（单串分词）+ `V5-S3`（词级链式法则 + `"\n"` 终止符 + 零成本幻觉侵入风险 `H_risk`），进行低方差、稠密的序贯列表 KL 蒸馏；
   - **可选二阶段真指标微调 `V4.2-RLOO-Lite`**：仅当 Gate 0 显示 `U-SMI` 与真实 5-beam CIDEr 仍存在中等偏差时，用 **2-sample RLOO**（比 V4.2 $G_T$ 省 33% 解码、严格消除离策略基线偏移 $\Delta_b$）在同一 `SC-VRR` 策略 $\pi_\theta$ 上做轻量级 CIDEr 终调。
3. **本地受控结构压力测试结果（注：严格为 CPU 合成结构验证，绝非真实 GPU 字幕 CIDEr！）**：
   - 嵌套库 `500 → 2,000 → 6,000`（3 种子，随机打乱 Patch + 增长的假干扰枢纽）：
     - `Orig_TopK`：大库 `-0.2503`，扩库收益 `-0.3485`（复现负扩库）；
     - `Lexical_MMR`：大库 `-0.1725`，DiD **`-0.0720`**（复现 P8A 失败）；
     - `QB_Norm`：大库 `+0.0761`，DiD `+0.1464`（仍负扩库 `-0.2022`）；
     - `V5_SC_VRSS_4Stripe`：大库 `+1.0905`，扩库 `+0.4382`，DiD `+0.7867`；
     - **`SC_VRR_EC_MULD`（推荐主方法）**：小库 `+1.3726`（严格保小库），大库 **`+2.5409`**（V5 的 `2.33×`），扩库收益 **`+1.1683`**，方法扩库贡献 DiD **`+1.5168`**（V5 的 `1.93×`）！
4. **生成器侧极简可选模块（严格低优先级，仅 Gate 3 达标才启用）**：
   - 若未来在真实 GPU 上，`SC-VRR` 之后仍残留明显视觉冲突幻觉，**不要使用 `1.10M` 参数的 `VV-ABG`**，改用 **`IA-VBG`（约 162 参数内在注意力核验门控，修复 `V5-S2` 于 `q_abs >= ret_end`）**，且必须严格通过三道防线：**打败 1 参数 `Uniform-Ret-Bias`（一刀切压制对照）+ 打败免训练 `Vis-AdaCAD` + Visual-Swap 视觉置换后显著掉点**。若未通过，直接砍掉生成器侧，发表更纯粹、审稿更难挑刺的**纯检索器方法论文**！

---

## 四、按优先级排序的下一步行动建议（P0 → P3）

| 优先级 | 行动项 | 预计成本 | 明确决策与停机条件 |
|---|---|---|---|
| **P0（立即，不动服务器）** | 1. **保持服务器 V4.2 `S3a` CPU 媒体隔离继续运行直至完成**，拿到全库百万级 PDQ256+SHA256 隔离回执与嵌套链。<br>2. **决定是否批准对 V5 执行一次轻量修补提交**（修复 `V5-S1` 单串分词、`V5-S2` `ret_end` 门控边界、`V5-S3` `"\n"` 终止符 + 词级链式法则 `U-SMI` + 零初始化短路 + `search.py:beam_search` 兼容测试），并在同一开发分支把 `SC-VRR`（`UR-MaxSim` + `EC-MULD`）接入真实 X-CLIP/EVCap 服务器后端。 | 轻薄本 CPU 开发（0 GPU） | **硬性红线：V5 未修补 `V5-S1/S2/S3` 前绝不启动服务器 V5 GPU 任务！** |
| **P1（S3a 完成后首个 2.5–3h 判别 GPU 窗口）** | 并行/顺序完成三项低成本真实 A6000 判别实验（全部仅用 `dev300`，绝不碰封存测试集）：<br>① **V4.2 冻结 128 源 Pilot**（`~1.5–2.5h`，实证裁决 $G_T$ vs $G_I$ vs $G_R$ 方差）；<br>② **修订版 Gate 0**（`~0.35h`，实测 `U-SMI` vs 修复 `U-IDF+EOS` vs 原始 `U-IDF` vs 无权重 NLL 与真实 5-beam CIDEr 的 Spearman 相关性）；<br>③ **Gate 1b 视觉块信号探针**（`~0.1h`，验证冻结空间块 `I: [196, 512]` 的 `UR-MaxSim` 是否真实提升 `dev300` 次要实体召回；若空间池化过强则切换至 16 帧时序块 `[16, 512]`）。 | `~2.5–3.0h` A6000 | • 若 Gate 0 `U-SMI` $\rho \ge 0.35$ → 进入 P2 主线（`SC-VRR + EC-MULD`）；<br>• 若 Gate 0 全部代理 $\rho < 0.20$ → 直接切换纯真指标备选线（`SC-VRR + V4.2-RLOO-Lite`）。 |
| **P2（核心训练与 Dev 对比矩阵）** | 在统一协议下（同一隔离嵌套链 + `train_512` + 生产 5-beam），训练 `SC-VRR`（3 种子）及全部核心对照（`QB-Norm`、`MMR`、等参无残差 `w_res=0`、纯文本 SetR、V5 4-Stripe、`V4.2-RLOO-Lite`），在 `dev300` 上同时考核 `1.09M` 绝对分、扩库增益、方法 DiD $\Delta\Delta$ 与 `10K` 保护线。 | `~6–8h` A6000 | 必须同时满足：`1.09M` 显著超越 `Orig` / `QB-Norm` / `w_res=0`、DiD $\Delta\Delta > 0$ 且 `10K` 退化 $\le 0.15$，方可解封 P3 一次性正式测试。 |
| **P3（一次性封存测试 + OOD 迁移 + 可选 Gate 3）** | 1. 仅执行**一次**封存 `test2690`/`test2990` 全表评估（CIDEr + SPICE + METEOR + BLEU-4 + 自动实体侵入率 + 10,000 次源聚类配对 Bootstrap）；<br>2. **零样本 MSVD `test670` 迁移**（检验能否零样本修复 V3 发现的 `-7.46` 百万库崩溃！）；<br>3. **P6 跨融合 EVCap 即插即用迁移**（零重训验证生成器无关性）；<br>4. （仅在检索器之后仍需进一步消幻觉时）运行 `IA-VBG`（162 参数）vs `Uniform-Ret-Bias`（1 参数）+ `Vis-AdaCAD` + Visual-Swap 检查。 | `~8–11h` A6000 | 整篇完整方法型论文全部实验预算控制在 **`~18–22h` A6000**（不足 V3 诊断耗时的 10%），且每一步均有硬性科学门禁兜底。 |

---

## 五、本轮独立交付文件总览（`research/uarcap_v42_v5_critical_audit_20261218/`）

1. `V42_CRITICAL_REVIEW.md`：V4.2 十问逐项数学/工程深度审查与定理 1（$G_T$ vs $G_I$ vs $G_R$ 方差相图）。
2. `V5_CRITICAL_REVIEW.md`：`U-IDF` / `SC-VRSS` / `VV-ABG` 独立批判审计与 `V5-S1/S2/S3/M1` 源码级实证。
3. `NOVELTY_LITERATURE_AUDIT.md`：2023–2026 顶会/期刊文献查新与逐组件精确数学差异表。
4. `PAPER_REVIEWER_CHALLENGES.md`：五大严苛审稿人视角模拟拒稿质询与四级处理矩阵。
5. `METHOD_IMPROVEMENT_CANDIDATES.md`：7 项候选改进/替代方案数学定义、淘汰依据与最小判别 GPU 实验。
6. `RECOMMENDED_UNIFIED_METHOD.md`：整篇方法型论文八问重构与 `SC-VRR + EC-MULD` 统一路线蓝图。
7. `EXPERIMENTAL_EVIDENCE_PLAN.md`：统一协议下的四支柱扩库评估体系（绝对分 + 扩库增益 + 方法贡献 DiD + 小库保护）与最精简 5 表矩阵。
8. `ALGORITHM_PROTOTYPES/`：全部可执行数学审计、真 `LlamaForCausalLM` 缺陷复现与最小修复、`SC-VRR` (`UR-MaxSim`) 与 `IA-VBG` (`~162` 参数) + `Uniform-Ret-Bias` 原型、已生成确定性结果 `results/critical_audit_results.json` 与 **9/9 全通过** PyTorch 回归测试套件 `tests/test_critical_audit_prototypes.py`。
9. `FINAL_RESEARCH_RECOMMENDATION_ZH.md`（本文档）：重大有效性缺陷独立上报与最终优先级决策。
