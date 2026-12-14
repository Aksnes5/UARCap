# 证据缺口和最小读取请求

本轮没有向服务器发命令。以下是未来只读需求，优先复用既有导出。不传密钥、路径中的用户信息、完整权重和视频。所有相对路径以对应部署根为准。摘要前缀用于识别，交付时应核对完整 SHA256。

|缺项|最低必要字段与来源|影响|
|---|---|---|
|正式 M 原始检索与重排|EVCapCode/ext_data/msrvtt_train_allGT_avg_frames_xclip_retrieve_20_captions_no_duplicate_sim_scores_with_video_ids.json（f350ca96）与同目录 rerank_sentence_by_sentence_as_inference_rouge_quality_no_duplicate_with_video_ids.json（31dd8bbf）。按匿名查询键给顺序、候选键、原始与重排分、来源哈希、词元长度和允许的词集合|无法全量计算真双池分歧、冗余、冲突及可换率|
|正式 F 池|assets/retrieval/chain_a_full_top20.json（459a0b81）、assets/reranked/chain_a_full_original.json（75788180）同字段。记录跨库规范句键和各分数定义|历史档案集合相同不保证顺序，不能恢复所有线上输入|
|视觉和训练源|embeddings/msrvtt_test_video_xclip_faithful_v2_imgfeat_fp16.npy 对应行键、帧时间、预处理与编码器标识。只需既有逐项相似度或在获批环境本地访问。另需训练库来源 ID、起止时间、重复簇|视频证据、长尾事实和再上传近重复无法确认。全局向量不足以定位时间窗|
|生成输入与推理身份|部署文本模型实际源码摘要，server_paths.json 与 eval_adapter.py 脱敏差异、权重加载追踪、完整缺键和多余键分类、各层 training、Dropout、精度及随机状态。门检和正式 F5 k7 每条实际词元、帧、批次、输出哈希对应表|无法归因 205 与 297 的差异，也不能扣除同输入随机上界|
|P5、P6|开发三候选真实目标、平局顺序和选择日志，P6 真实 tokenizer、模型输入门检回执|不能复核自适应选择因果或把文本结果外推融合结构|
|MSVD、VidHalluc|历史访问与训练清单、两库成员和索引版本。P9 需要 shared600 清单、ACH 题、ID 映射、视频、图像特征及 600 题至 598 视频对应|不能声称未接触外测或降低真实幻觉|
|论文与算力|部分全文、作者实现、索引权利、训练折交叉生成、独立外域规模及显存未核实|不能认定全球首创、承诺录用或保证 30 h 完成|

已有 research/uarcap_v3_zero_token_server_audit/export_minimal_per_video_diagnostics.py 的命令行仅核实支持 --videodatainfo、--dev300-ids、--test2690-ids、--out-json。对应 URL 分组已用内容哈希匹配的公开元数据完成。不要为了补表临时启动 Worker、编写新服务器脚本或调用未暴露的函数。没有现成导出就标记 BLOCKED，等单独授权开发。

新方法的训练来源必须另行准备，上表的测试资产只能用来审计旧结果。若权利不允许离开服务器，保留匿名聚合和摘要；任何无法核对的项目不计入已认证证据。
