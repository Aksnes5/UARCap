# UARCap 下一代方法技术规格书 (`METHOD_SPECIFICATION.md`)

本文档冻结主方法 B (`EDES`)、并行备选 A (`LCEV`) 与条件备选 C (`MRRB`) 的数学定义、冻结 EVCap 模型接口、可训练模块以及全部基线/消融矩阵。

---

## 1. 冻结 EVCap 生产接口与缓存优化 (`common/evcap_bridge.py`)

核实自生产源码 `evcap_external/models/old/evcap_fix_video_llama_xclip_msrvtt_smallcap_quality.py`：

1. **逐帧 Q-Former 特征缓存（位置编码之前）**：
   - `image [16, 3, 224, 224]` $\to$ `visual_encoder` $\to$ `ln_vision` $\to$ `Qformer.bert` $\to$ `query_output_img [16, 32, 768]`。
   - **关键设计**：在添加 `video_frame_position_embedding(0..15)` **之前** 缓存每视频 `[16, 32, 768]` 逐帧特征。执行窗口替换 $v^-$ 后再叠加位置编码，随后进入 `video_Qformer.bert` $\to$ `llama_proj` $\to$ `[1, 32, 4096]`，既彻底消除位置编码错位伪影，又避免 4 格教师强制重复运行 ViT-g + BLIP-2 Q-Former。
2. **精确因果解码移位与目标子词对齐**：
   - 拼接序列：`inputs_embeds = [BOS (1), prompt_embeds (P), target_embeds (T)]`，`prefix_len = 1 + P`。
   - 目标词元 `target_ids[t]` 位于序列索引 `prefix_len + t`，必须严格由 `logits[:, prefix_len + t - 1, :]` 预测。
   - `align_content_words_to_subwords()` 完整识别 SentencePiece (`▁`) / BPE (`Ġ`) 多子词切分，确保同一内容词的全部子词同时入掩码 `M_T`；严格排除 `pad_token_id`；四格计算共享同一 `target_ids` 与 `M_T`。
3. **三级磁盘确定性缓存**：逐帧特征缓存 (`frame_qformer_cache`)、教师强制缓存 (`tf_cache`)、字幕生成缓存 (`gen_cache`)，避免任意上下文重复计算。

---

## 2. 主方法 B：`EDES` (Event-Dependent Evidence Substitution)

### 2.1 候选空间与真实词元预算 (`method_b_edes/candidates.py`)
- 输入默认上下文 $E$（强固定 $k$ 基线，如 MSR-VTT 原句 $k=5$）。
- 构造平衡 Top-20 同库（MSR-VTT 剩余）与跨库（VideoUFO）候选池，自动剔除查询自身及同源簇视频、去重，并严格配平两池候选数量。
- 使用生产 Vicuna `LlamaTokenizer` + 完整 EVCap smallcap 模板计算完整 Prompt 词元数，仅保留满足 $\Delta\text{tokens} \le 0$（或等词元）的单槽替换动作，另附随机等预算对照及显式 `noop`（零替换）动作。不可替换样本保留原始输出并留在全体评估分母。

### 2.2 受控事件窗口定位与视觉干预 (`method_b_edes/event_window.py`)
- 仅基于视频逐帧特征与当前检索证据局部覆盖度（**严禁读取参考字幕**），选定固定长度（默认 4/16 帧）的低覆盖连续时间窗 $W=[s,e)$，同时选定互不相交的高覆盖无关安慰剂窗 $W_{\text{placebo}}$。
- 使用同视频不重叠相邻窗 $W_{\text{adj}}$ 替换 $W$ 构造 $v^-$（执行逐帧 L2 范数匹配），自动审计范数比、边界接缝跳变比、重复帧比例及窗外零扰动不变量。

### 2.3 四格教师强制双差监督 (`method_b_edes/four_cell_supervision.py`)
仅在官方训练来源上计算：
$$L_{\text{real\_orig}} = L(v,E),\quad L_{\text{real\_rep}} = L(v,E'),\quad L_{\text{int\_orig}} = L(v^-,E),\quad L_{\text{int\_rep}} = L(v^-,E')$$
$$\delta_{\text{real}} = L_{\text{real\_rep}} - L_{\text{real\_orig}},\quad \delta_{\text{int}} = L_{\text{int\_rep}} - L_{\text{int\_orig}},\quad \tau = \delta_{\text{real}} - \delta_{\text{int}}$$
同时在相同 $(E, E', T, M_T)$ 上计算无关安慰剂窗双差 $\tau_{\text{placebo}}$。

### 2.4 配平容量效用学习网络与保守校准 (`utility_learner.py`, `decision_calibrator.py`)
- 统一 24 维在线特征向量（仅含视频窗口特征、基础证据集合统计、候选相似度与词法新颖度、预算差值）。
- 配平容量、相同训练步数、相同优化器 (`AdamW`) 与 `HuberLoss` 同时训练：
  1. `SingleDiffNet`：预测 $\delta_{\text{real}}$；
  2. `DoubleDiffEDESNet`：预测 $\tau$；
  3. `PlaceboDoubleDiffNet`：预测 $\tau_{\text{placebo}}$。
- 折外残差经验分位校准器（明确标注为经验分位，**非形式分布无关覆盖保证**）：若最高保守下界 $\le 0$ 则执行 `noop` 回退，线上仅执行 **1 次正常字幕生成**。
- **核心科学检验**：`DoubleDiffEDESNet` 必须显著优于配平容量的 `SingleDiffNet`，且 `PlaceboDoubleDiffNet` 不能解释主要收益。

### 2.5 全部 15 组已实现对照与消融 (`method_b_edes/baselines.py`)
`original`, `random_equal_budget`, `in_db_visual_greedy`, `cross_db_visual_greedy`, `mmr`, `fixed_mix`, `rrf`, `g3_cross_pool`, `single_diff_learned`, `edes_double_diff`, `placebo_window_double_diff`, `edes_no_fallback`, `edes_indb_only`, `edes_crossdb_only`, `edes_balanced_dual_pool`。

---

## 3. 并行备选 A：`LCEV` (Local Counterfactual Event Verification)

- **多词/多论元/全事件争议提取 (`method_a_lcev/dispute_extractor.py`)**：明确拒绝仅单词替换限制（单词理想上界仅 +0.301 CIDEr），支持 `multi_word_span`、`multi_argument_role`、`full_event_clause`；未对齐/相同样本保留默认字幕并计入全体分母。前置门禁：合法争议范围理想选择上界必须 $\ge 1.0$ CIDEr $\times 100$。
- **可训练时序事件验证头 (`method_a_lcev/verifier_model.py`)**：
  $$d(v; a, b) = s(v, b) - s(v, a),\quad G(v, a, b) = d(v) - \mathbb{E}_u[d(v[W \leftarrow u_W])]$$
  架构构造满足严格反对称 $d(v; b, a) = -d(v; a, b)$；损失函数包含排序损失 + 反事实反转间隔损失 + 背景窗不变性惩罚 $(d(v_{\text{bg}}) - d(v))^2$。
- **全部 9 组对照 (`method_a_lcev/runner.py`)**：`default_caption`, `random_choice`, `text_confidence`, `xclip_similarity`, `plain_visual_match`, `learned_no_intervention`, `random_window_intervention`, `lcev_local_intervention`, `in_db_two_decode_control`（同库双次解码匹配生成次数对照）。

---

## 4. 条件备选 C：`MRRB` (Multi-Reference Role Binding)

- **多参考正支持角色对构建 (`method_c_mrrb/role_pairs.py`)**：从官方多参考提取正支持 `(subject, action, object, direction)`，剔除语义等价类（如 man/guy、puppy/dog）、共存关系、同源及来源不明样本；硬门禁：独立洁净来源 $\ge 256$。
- **冻结主干视觉投影训练 (`method_c_mrrb/trainer.py`)**：冻结 ViT-g、Q-Former、Video-QFormer、Vicuna-7B，仅训练 `llama_proj`：
  $$\Delta = \ell(v, a) + \ell(u, b) - \ell(v, b) - \ell(u, a),\quad J = L_{\text{cap}} + \lambda\,\operatorname{softplus}(m - \Delta) + \gamma\,\operatorname{KL}_{\text{common\_prefix}}$$
  前置执行 32 例显存（$\le 44$ GiB）与有限梯度探针，并强制对比同参数、同步数普通微调对照（`lambda=0, gamma=0`）。
