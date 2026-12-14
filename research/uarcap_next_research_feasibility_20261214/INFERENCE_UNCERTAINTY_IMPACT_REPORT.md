# 需要优先消除的推理混淆

**视频缺帧风险已排除，推理态尚未认证。** [生产只读包](https://github.com/Aksnes5/UARCap/tree/5b72050e0035c60b7bcbba8359d0e72b738ec594/audit_deliveries/audit_bundle_20261213T095451Z)的 2,990 行均 18 列，47,840 张全部解码。两个额外 YAML 键不足以推翻这项现场证据。P5 三份候选也全部覆盖开发集，仍缺当时评分策略。旧反例不应再计作生产事故。

## 对离线核验的一项保留

1df47f0 的 eval_adapter.py 在当前文本路径导入 evcap_fix_video_llama_xclip_msrvtt_no_txtQFormer_smallcap_quality。配置指向独立部署目录。跨门控 fusion_gate_prompt5 是另一个文件。当前分支树中没有按前者完整文件名找到服务器源码。后者确实可见视觉编码器、归一化与 Qformer 的 eval，以及冻结训练参数的代码。fusion_gate_prompt5 训练保存第 40–53 行删除无梯度参数，说明部分保存是合理解释，不能以此推断文本路径 1,112 个键全都安全。

[现场运行身份](https://github.com/Aksnes5/UARCap/blob/5b72050e0035c60b7bcbba8359d0e72b738ec594/audit_deliveries/audit_bundle_20261213T095451Z/RUNTIME_IDENTITY_AUDIT.json)记录 96 份，本轮验证 108 份均为同一任务权重摘要、1112 缺键且未调用顶层 eval。视觉主干、BLIP-2 Qformer、Vicuna、时序 Qformer 和任务投影的初始化来源、实际 missing/unexpected 全列表、逐模块 training 与 Dropout 概率仍需绑定运行对象。冻结梯度不关闭 Dropout。video_Qformer 是待检假设，不能把融合分支结构当作已运行文本模型的现场观测。

## 波动有多大

[对齐记录](https://github.com/Aksnes5/UARCap/blob/4cc1b70211c0a00193d6d3caf8a9c5b42893b0eb/research/uarcap_v3_offline_development/DEV_FORMAL_INPUT_OUTPUT_ALIGNMENT.json)给出 300 个开发视频中 297 个检索输入相同，历史输出 205 个相同。若两套数字确属相同 ID、口径和版本，同输入但异输出至少 92 个、至多 95 个。缺完整交叉表，不知道具体是哪几个，也未锁定实际渲染或截断后 token、顺序、批次与 RNG。不可把这个差异率当 CIDEr 噪声大小。

若同一潜在效果有两个独立等方差正态测量误差，取最大值会引入 σ/√π 的期望乐观偏差。σ 为 2、5、10 时分别约 1.13、2.82、5.64 分。相关系数 ρ 时再乘 √(1−ρ)。这只是压力情景，不能从上界直接减去。未来用同一输入两次推理得到的两候选上界作安慰剂，再用独立重复测量评价第一次选中的候选。优先复核微小方法差异、开发排序、跨来源上界及相同词元预算的干预。保留旧成绩所代表的那次生成结果。

## 最小排查

先在同 30 个视频复用输入，历史模式、仅时序模块 eval、全局 eval 三臂，各重复两次。记录模块、token、帧和生成摘要。先同序同种子，再打乱批次并固定每视频种子，另抽种子 43、44 检验 RNG 路径。只重复重置到相同序列可能掩盖训练态随机性。即便 30 例零差异，单侧 95% 二项上限仍约 9.5%。扩大到来源独立 300 例时上限约 1%。需要可比候选在同一冻结配置重建，切换 eval 后不得与旧排序混表。未经此排查不把微小差异归因于算法。
