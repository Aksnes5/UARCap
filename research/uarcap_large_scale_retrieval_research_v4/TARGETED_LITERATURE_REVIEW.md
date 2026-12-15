# 大库怎样产生生成增量？专题查新

2026-12-15 定向检索，搜索 retrieval scaling datastore、corpus expansion distractors、fixed image index query adaptation、generation-aware / utility-aware retrieval、RAG preference document set ranking、retrieval robustness captioning、multimodal adaptive retrieval、evidence compression、retrieval-conditioned decoding。用论文页、摘要、会议记录或出版商可见正文核对。arXiv 日期指首次提交，会议给会议年，期刊区分在线和卷期。预印本未经本报告独立复现。没有进行穷尽性全文或专利检索。

## 1. 库增长本身不能充当方法

|论文与时间|能支持什么|对本项目的限制|
|---|---|---|
|[Scaling Retrieval-Based Language Models with a Trillion-Token Datastore](https://arxiv.org/abs/2407.12854)，2024-07-09|在 MassiveDS 上分析数据存储、模型和计算的关系，多项语言任务随扩库改善|支持测量收益和成本曲线，不蕴含短视频字幕随规模单调上升|
|[The Retrieval Bottleneck: Scaling Laws for Reinforcement Learning in RAG](https://aclanthology.org/2026.acl-long.1478/)，ACL 2026|研究检索质量对 RL 提升上限的制约|其规模变量包含训练计算，不能直接外推成库容量定律。先判断池内有无正例|
|[BM25 Wins at Scale: A Scaling Study of Retrieval-Augmented Generation Paradigms](https://arxiv.org/abs/2607.26497)，2026-07-29，按 v3 标题|同一阅读器下比较不同规模的多种检索范式及成本，观察到排序变化|应保留廉价检索基线，不能据此断定视频也该使用 BM25|
|[Retrieval Augmented Generation Compositionality](https://arxiv.org/abs/2610.29722)，2026-10-21|跨规模研究不同阶段技术组合后的表现|不把单模块的历史提升相加，先做一个可以独立被推翻的机制|

## 2. 视频、字幕与跨域

- [EVCap: Retrieval-Augmented Image Captioning with External Visual-Name Memory for Open-World Comprehension](https://arxiv.org/abs/2311.15879)，2023-11-27。论文使用图像视觉名称记忆。这里的 EVCap 指项目的视频改造及其实际提示路径。
- [SmallCap: Lightweight Image Captioning Prompted With Retrieval Augmentation](https://openaccess.thecvf.com/content/CVPR2023/papers/Ramos_SmallCap_Lightweight_Image_Captioning_Prompted_With_Retrieval_Augmentation_CVPR_2023_paper.pdf)，CVPR 2023，已将近邻字幕用于轻量生成。[Understanding Retrieval Robustness for Retrieval-augmented Image Captioning](https://aclanthology.org/2024.acl-long.503/)，ACL 2024，讨论多数检索词诱导复制及多样化采样训练。应加入随机多样化、重复注入和词频对照。
- [Retrieval-Augmented Egocentric Video Captioning](https://openaccess.thecvf.com/content/CVPR2024/papers/Xu_Retrieval-Augmented_Egocentric_Video_Captioning_CVPR_2024_paper.pdf)，CVPR 2024。EgoInstructor 已从第三人称教学视频给第一人称视频补充信息，跨来源视频字幕不能作为首创点。
- [Retrieval Augmented video captioning with quality-aware re-ranking and cross-gating fusion](https://doi.org/10.1016/j.displa.2026.103420)，Displays 2026-07。相似度、流畅度重排和跨门融合已经有直接同任务工作。需要质量重排及可实现的融合对照，不能仅在现有 EVCap 上叠加视觉权重。
- [Evaluating and Controlling Query-Encoder Updates for a Fixed Image Index](https://arxiv.org/abs/2612.08575)，2026-12-05。该预印本显示查询中心化能解释部分适配增益，固定索引上的跨域回退也可能被小目录掩盖。候选 B 必须在完整索引上比校准及中心化。

## 3. 主法的最近邻和放弃条件

|论文与时间|已解决的部分|本方案需要新增的证据|
|---|---|---|
|[REPLUG: Retrieval-Augmented Black-Box Language Models](https://arxiv.org/abs/2301.12652)，2023-01-30|用冻结语言模型监督检索器|换成视频及 CIDEr 不足。要证明扩库边界样本更有效|
|[RA-DIT: Retrieval-Augmented Dual Instruction Tuning](https://arxiv.org/abs/2310.01352)，2023-10-02|分别适配检索与生成并用模型偏好改善检索|联合学习本身已成熟|
|[LURE-RAG: Lightweight Utility-driven Reranking for Efficient RAG](https://arxiv.org/abs/2601.19535)，2026-01-27|生成效用监督的轻量列表重排|同预算列表学习是直接对照|
|[U-RAG: Utility-aware Retrieval-Augmented Generation via marginal gain modeling](https://doi.org/10.1016/j.ipm.2026.105186)，2026-09-30 在线，2027-02 卷期|给定生成状态、已有证据预测文档边际效用并成对排序|最接近。给同一个 H 分别评分新旧两项并取差，也可以得到替换信号。单纯预测替换差不能主张创新|
|[Rank4Gen: RAG-Preference-Aligned Document Set Selection and Ranking](https://aclanthology.org/2026.findings-emnlp.942/)，Findings EMNLP 2026|直接以生成偏好学习集合组成与顺序|集合网络理论上能表达本方案。必须用相同四个结果和预算比较监督效率及新规模迁移|
|[Utility-Oriented Visual Evidence Selection for Multimodal Retrieval-Augmented Generation](https://aclanthology.org/2026.acl-long.1620/)，ACL 2026|用信息增益与轻量代理选视觉证据|多模态效用已有工作。这里必须证明实际自由生成和局部交互监督有增益|
|[The Distracting Effect: Understanding Irrelevant Passages in RAG](https://arxiv.org/abs/2505.06914)，2025-05-11|量化干扰并用难干扰项训练|新增候选不能一律视为负例，普通难例训练应纳入对照|

当前可辩护的研究差异仅在于，**用嵌套扩库中真实相互挤出的候选对，在固定位置交叉改变另一保留项，直接学习同一交换因剩余证据而改变的部分，并检验它是否能跨规模迁移**。有限差分和两两交互势本身是常用工具。没有充分依据宣称任何一种通用网络无法表示该函数。若普通条件边际头或 Rank4Gen 式集合头在相同监督下等效，放弃该创新主张。

## 4. 动态检索与预算的已有覆盖

- [Active Retrieval Augmented Generation](https://arxiv.org/abs/2305.06983)，2023-05-11，FLARE 用预测内容和低置信触发检索。[Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511)，2023-10-17，以反思标记学习何时检索和批判。[Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity](https://aclanthology.org/2024.naacl-long.389/)，NAACL 2024，按复杂度切换策略。加置信度阈值缺乏新意。
- [Self-adaptive Multimodal Retrieval-Augmented Generation](https://arxiv.org/abs/2410.11321)，2024-10-15，动态过滤和调整多模态证据。[Beyond the Query: Do Retrieval Signals Improve Adaptive Multimodal RAG Routing?](https://arxiv.org/abs/2609.12437)，2026-09-11，报告所测信号没有稳定胜过只用查询的路由。若要让生成器介入，必须比较查询直接预测和实际读入反馈后的净收益。
- [Rethinking Retrieval-Augmented Generation as a Cooperative Decision-Making Problem](https://aclanthology.org/2026.findings-acl.2157/)，Findings ACL 2026，将重排和生成置于共同任务目标下。协同本身不是新贡献。
- [RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation](https://arxiv.org/abs/2310.04408)，2023-10-06，已有任务驱动压缩和允许不增强。[Efficient Video Retrieval Augmented Generation via Token Allocation](https://arxiv.org/abs/2611.32938)，2026-11-24，Lembas 对长视频证据的边际 token 价值与相似性建模。将长描述裁短、分配预算或简单去重均只能先视作基线。
- [Dual-Confidence Contrastive Decoding for Retrieval-Augmented Generation](https://arxiv.org/abs/2607.00570)，2026-07-01，已有文档与 token 置信控制。[Contrastive Branch Policy Optimization](https://arxiv.org/abs/2608.24300)，2026-08 预印本，以同前缀续写结果学习分支价值。上一轮的双环境设计仍有研究空间，但其主要比较对象是解码方法。

## 5. 查新后的取舍

统一分值、去除供体污染、修复预算和正确传入视觉分属于工程修正。把语言 RAG 直接迁移为视频字幕属于任务适配。把多个检索器加门控和排序属于系统组合。只有在同样的信息和成本下证明特定训练构造学到了普通方法难以泛化的关系，才主张方法创新。无法在单卡公平重训的论文，区分正式复现、功能近似、只作相关工作三种状态，禁止把后两者写成已击败原论文。
