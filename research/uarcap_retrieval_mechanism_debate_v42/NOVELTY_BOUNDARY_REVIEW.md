# V4.2 定向查新　哪些部分已被覆盖

2026-12-15。只追查直接影响选择的工作。用 evolving corpora、new documents/support negatives、corpus-aware retrieval、fixed image index、downstream reward retriever、permutation selection、Plackett–Luce、swap estimator、Rao–Blackwell、rank-conditioned sample reuse 交叉检索，核对下列方法段和公式。arXiv 链接按公开稿处理。V4.1 已查过的 [OptiSet、U-RAG、Rank4Gen 等](https://github.com/Aksnes5/UARCap/blob/a28a18477b9adf3260621bb78d7cd1aac2eb459d/research/uarcap_method_debate_v41/TARGETED_LITERATURE_SUPPLEMENT.md) 不重复列作新发现。

**结论。** 单独的任务效用、全库负例、更新查询、集合奖励、排列采样、交换和条件降方差都已有先例。在这批原文中，未核到一篇同时满足下列四个条件的工作。未覆盖是有限检索判断，不是原创性证明。

1. 固定同一查询与评分，改变真实底库成员，保持输出 K 不变。
2. 以实际入围和跌出集合构造一个先于采样确定的可逆列表对调。
3. 对两种完整有序提示分别真实生成，用两者当前全库概率进行条件平均。
4. 学习第一阶段评分器，在新库与未见抽样链下测完整生成，还要胜过等成本非扩库配对。

## 最接近的五种威胁

|原文和定位|原方法已经覆盖的机制|剩余区别及最强反证|
|---|---|---|
|[L²R: Lifelong Learning for First-stage Retrieval with Backward-Compatible Representations](https://arxiv.org/pdf/2308.11512)，§4.2–4.3|新文档到来时选择有信息的支持负例，使用排序对齐维持向后兼容|直接威胁“新增竞争就是新监督”。其目标关注兼容与遗忘，本提案按实际整组字幕反馈决定是否值得换。加入旧排序保持与新难负例对照|
|[Learning to Retrieve via Reinforcement Learning in Embedding Space](https://arxiv.org/pdf/2610.07731)，RELER 工作流程图、条件均值投影及 RAG 附录式 28|在嵌入空间采样，用任务结果、留一优势与投影更新，含冻结文档库和生成器的实验|直接威胁查询学习、生成反馈和降方差。本文在有序证据列表上按实际进出集合做条件化。若同成本嵌入策略或留一基线等效，价值不足|
|[Direct Retrieval-augmented Optimization: Synergizing Knowledge Selection and Language Models](https://arxiv.org/pdf/2505.03075)，排列后验估计、重要性采样及式 12–13|把文档排列作为隐变量，以生成器条件概率对选择器重加权|用途与配对的概率均不同。本提案比较当前第一阶段全库策略下的交换结果，不对金答案似然作后验拟合。必须比较普通列表效用训练|
|[Estimating Gradients for Discrete Random Variables by Sampling without Replacement](https://arxiv.org/pdf/2002.06043)，§3.1、定理 1|对不放回样本的无序集合条件化，利用条件期望构造无偏估计|已覆盖核心统计思想。这里保留顺序，以真实库进出诱导的两个完整列表作为条件集合。若任意置换同效就无领域创新|
|[ARSM: Augment-REINFORCE-Swap-Merge Estimator for Gradient Backpropagation Through Categorical Variables](https://arxiv.org/pdf/1905.01413)，单变量推导和变量交换|对增广随机变量做交换和合并以估计分类梯度|交换本身不是贡献。这里交换可解释的文本身份，以完整列表概率精确加权。必须在同查询随机对照下体现优势|

## 决定基线与限制的其他原文

- [ANCE](https://arxiv.org/pdf/2007.00808)，图 2 与异步索引刷新部分，已经从整库取困难负例。刷新参数导致的近邻变化与冻结参数、实际加库导致的变化应分开。[Contextual Document Embeddings](https://arxiv.org/pdf/2410.02525)，图 1 与上下文训练部分，已用相邻文档和数据集样本调节表示。语料感知本身无新意。
- [Evaluating and Controlling Query-Encoder Updates for a Fixed Image Index](https://arxiv.org/pdf/2612.08575)，源域中心化与全库审计，支持把校准、更新幅度和全库复测列入对照。不能用小子库效果保证大库泛化。这里的条件向量还依赖具体视频。
- [End-to-End Training of Multi-Document Reader and Retriever for Open-Domain Question Answering](https://arxiv.org/pdf/2106.05346)，图 2、潜变量边际化，早已有下游读取结果监督检索。[Optimizing RAG Rerankers with LLM Feedback via Reinforcement Learning](https://arxiv.org/pdf/2604.02091)，式 5–6 后按当前已选集合生成并计奖。整组真实响应也不是新点。应区别截断池上的重排与全库策略梯度。
- [Credit-assigned Policy Gradient for Early Stage Retrieval in Two-stage Ranking](https://arxiv.org/pdf/2605.26385)，前两节及候选入选边际化推导，围绕下游动作给第一阶段分配信用，论文明确讨论偏差。不能假定一份字幕等同于一个被点击文档。要用同样的入围代理作消融。
- [Low-variance Black-box Gradient Estimates for the Plackett-Luce Distribution](https://arxiv.org/pdf/1911.10036)，PL 条件松弛及控制变量；[PL-Rank](https://harrieo.github.io/files/2021-sigir-plrank.pdf)，按相关性和公平排序指标估梯度；[Rank-Conditioned Sample Reuse for the Plackett–Luce Best-of-K Objective](https://arxiv.org/pdf/2607.11146)，定理 1 针对取最优的子集复用。这三类工作排除了把 PL、低方差或“按名次条件化”泛称为首创。这里评估一个联合提示的单个生成，不从 K 个独立答案挑最高。
- [Expanding Language-Image Pretrained Models for General Video Recognition](https://arxiv.org/pdf/2208.02816)，视频专属提示与跨帧通信部分，已给出视频条件文本表示。[上游实现](https://github.com/microsoft/VideoX/blob/1744b2159c3d11694f94dab4fcde8660c685e79a/X-CLIP/models/prompt.py#L65) 明确把文本作为注意力查询。改变其值投影只是一种可替换的参数化。

## 新颖性裁决

最接近的组合反证是“L²R 式动态难例 + 普通全库列表奖励 + 已有条件降方差”。新的 T 可以让梯度期望保持不变，**无法单凭理论声称真实配对比伪配对学得更好**。如果实际增益在随机对调、两次独立生成、同标签训练或相同参数的普通微调下保留，撤回“扩库竞争驱动”作为独立算法贡献。若只在真实配对下更省标签，仍需将节省的预算变成可重复的最终性能或严格的成本优势。未做专利、付费数据库与所有非英语全文穷尽检索。
