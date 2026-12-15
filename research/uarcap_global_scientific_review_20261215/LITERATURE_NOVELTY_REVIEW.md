# 方法查新与撞题风险

检索截至 2026-12-15。在线查找 arXiv、ACL Anthology、CVF、PMLR、出版商的题名、摘要与可见正文。检索词包括 retrieval augmented video captioning、quality reranking、utility learning listwise、adaptive retrieval routing、visual evidence distillation、first divergence preference、prefix rollout reward、candidate contrastive decoding、action reversal、temporal alignment。按机制扩展到推荐、工具调用和语言模型。以下是定向查新，含预印本和部分只能看到摘要的论文。未进行全文系统综述、代码复现或数据库穷尽检索，不作世界首创或期刊分区承诺。

## 核心任务与评价

[EVCap](https://arxiv.org/abs/2311.15879) 是图像字幕的视觉名称记忆。项目的 Video-LLaMA、逐帧编码和外部视频描述不能统称原论文原样复现。[Fang 等，Displays 2026](https://doi.org/10.1016/j.displa.2026.103420) 已处理相似度、流畅性重排和跨门融合。仅靠改融合权重很难主张新机制。需比较同候选质量重排，若无法复现训练式融合，明确只做功能替代，不得宣称击败原论文。

[AVC-DPO](https://arxiv.org/abs/2507.01492) 用同一模型在不同时空提示下的输出做视频字幕偏好学习。仅构造双提示偏好对已经不够。[Reinforced Video Captioning with Entailment Rewards](https://aclanthology.org/D17-1103/) 将蕴含引入字幕奖励。多参考重叠、语义支持和视觉真实并不等价。新法必须保留独立于训练奖励的自动评价，不得把参考中未提及内容都判作幻觉。

## 主法 A，分歧 token 的跨上下文收益

|最近邻|已有贡献|必须隔离的增量|
|---|---|---|
|[Controlled Decoding](https://arxiv.org/abs/2310.17022) 与 [Transfer Q*](https://proceedings.neurips.cc/paper_files/paper/2024/file/b8700a8a005032fe869c741b0a75274b-Paper-Conference.pdf)|用前缀价值或动作价值指导生成|同一个头只学默认上下文的 Q 是必要强对照|
|[Contrastive Branch Policy Optimization](https://arxiv.org/abs/2608.24300)|共用精确前缀，用续写奖励波动评估局部决策敏感度，调整分支优势|最接近的训练信号。必须对同一对 token 交叉改变后续证据，测能否迁移，单纯分叉奖励没有新意|
|[Critical-Branch Preference Optimization](https://arxiv.org/abs/2612.01649) 与 [GEM-MM](https://arxiv.org/abs/2611.20016)|前者研究推荐 ID 的前段决策与后缀干扰，后者在视觉语言偏好对齐中聚焦高熵分叉|不能把首次分歧、选高熵词或减弱后缀描述成首创|
|[DCCD](https://arxiv.org/abs/2607.00570) 与 [FIDES](https://arxiv.org/abs/2606.05644)|文档和 token 置信度、检索和参数记忆冲突|只由两份 logits 或层内信号作选择可能已够。加入无训练对比解码|
|[MACD，ICML 2026](https://proceedings.mlr.press/v306/xiao26w.html) 与 [CaL-VCD](https://arxiv.org/abs/2612.16828)|前者用模型反馈定位视频物体构造反事实，后者在图像生成文本中对候选局部校正|候选级视觉干预已有工作。这里干预的是已选词与续写条件的组合，预测的量是最终字幕分差|

**最窄可辩护主张**是用交叉续写估计检索诱发的 token 改动在换证据后仍可保留的收益，并将它用于冻结生成器的一次决策。常见的四格设计、极小值或小网络均无独立原创性。若等采样预算的单上下文头、分支价值模型、直接整句重排或只看置信度也能达到同样结果，撤销核心创新。投稿前还须全文核对上表近期分支优化的附录和代码。

## 备用 B，事件方向条件下的证据替换

[Sali4Vid](https://arxiv.org/abs/2509.04602) 已有自适应场景分割、时间标注显著性与字幕检索。[弱时序对齐](https://openaccess.thecvf.com/content/CVPR2022/papers/Ko_Video-Text_Representation_Learning_via_Differentiable_Weak_Temporal_Alignment_CVPR_2022_paper.pdf) 和 [StepFormer](https://openaccess.thecvf.com/content/CVPR2023/papers/Dvornik_StepFormer_Self-Supervised_Step_Discovery_and_Localization_in_Instructional_Videos_CVPR_2023_paper.pdf) 已研究弱对齐与步骤发现。分窗、对齐、学习变化头都不足以构成核心。

最近邻是 [Paxion](https://arxiv.org/abs/2305.10683) 的动作方向和帧序监督，以及 [Verbs in Action](https://arxiv.org/abs/2304.06708) 的动词困难负例与短语对齐。[VideoComp](https://openaccess.thecvf.com/content/CVPR2025/papers/Kim_VideoComp_Advancing_Fine-Grained_Compositional_and_Temporal_Alignment_in_Video-Text_Models_CVPR_2025_paper.pdf) 也针对组合时序对齐。剩余问题是同实体的两份真实检索描述，在相反方向视频上是否应反向互换。拟用跨来源成对交换损失，消去静态实体偏好，同时学习无方向视频的拒换。如果去掉跨视频互换约束仍等效，只能算普通动作感知检索。风险中高，取决于天然反向组覆盖。

## 低成本 C，生成等价类与效用

[LURE-RAG](https://arxiv.org/abs/2601.19535) 已用生成效用和列表学习重排。[Utility-MRAG，ACL 2026](https://aclanthology.org/2026.acl-long.1620/) 将视觉证据效用定义为输出分布信息增益，使用轻量代理。[ORDER](https://aclanthology.org/2026.findings-emnlp.2026/) 已有查询条件索引与来源路由。[AdaGATE](https://arxiv.org/abs/2605.05245) 也做预算约束下的缺失事实修复。仅学习预测收益、加一个不换阈值、做跨库路由，创新性弱。拟研究动作重复时将训练和决策单位改为预期产生不同输出的类别。关键是**推理前**能否预测输出等价，以及加入近重复候选时策略是否稳定优于普通列表学习。若仅是去重加两阶段回归，作为控制结束。

## 蒸馏边界

[Switch-KD](https://arxiv.org/abs/2604.14629) 已通过替换视觉分支在语言概率空间对齐师生。[PGPO](https://arxiv.org/abs/2604.01840) 将感知依赖用于优化权重。仅以视觉错配差值和检索稳定性相乘，很难独立支撑方法。保留 N2 的无检索部署目标与单因素对照，缺独立教师条件、召回与误报、等质量时延前不列入候选。
