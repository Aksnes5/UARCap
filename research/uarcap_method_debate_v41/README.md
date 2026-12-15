# UARCap V4.1 独立科研方法审查

先看[最终立场](FINAL_RESEARCH_POSITION_ZH.md)及[共同先导](DISCRIMINATING_PILOT_PROTOCOL.json)。先导未执行。

|需要核查的内容|入口|
|---|---|
|逐项分歧及决策理由|[十问](RESPONSE_TO_CHATGPT_ZH.md) · [十五维比较](METHOD_CANDIDATES_REVISED.md)|
|历史日志能识别什么|[召回与选择](RETRIEVAL_VS_SELECTION_ANALYSIS.md) · [新增结果](RECHECK.json)|
|实现与交付边界|[真实检索和量纲](RETRIEVAL_ASSET_FEASIBILITY.md)|
|学习目标与反证|[B](QUERY_ADAPTATION_DEEP_REVIEW.md) · [A](EXPANSION_EXCHANGE_NOVELTY_AUDIT.md)|
|论文和冻结资产|[定向查新](TARGETED_LITERATURE_SUPPLEMENT.md) · [来源](SOURCE_PROVENANCE.json) · [校验和](SHA256SUMS.txt)|

## 新增 CPU 结果如何复核

环境 Python 3.11.9、NumPy 2.3.5。使用[脚本](recheck.py)读取三个输入，不联网，不加载模型。根目录由环境变量 UARCAP_AUDIT_DATA 指定。按来源 JSON 中 inputs 的 commit 取文件，保留仓库相对路径，外套同名组目录。

- u015 下放置 e3173ec 的 research/uarcap_u0_evidence_recovery_20261215 全目录，包括校验和与两份压缩 JSONL。
- fix1 下放置 4800aaf 的 research/uarcap_next_method/src。只导入 common.stats_eval 的计分函数，不调用训练入口。该版本和 721cd5a 第一代目录树一致。
- 依来源 JSON 中 metadata.training_archive 的 entry 取公开训练验证标注原文件，按原始字节保存为根目录 trainval15.json。脚本校验 SHA256，只对 U1 视频取参考。无需测试集或服务器。
- 在本目录运行 `python -B recheck.py`，写回 RECHECK.json。先备份要比较的结果。所有参考分半和来源重抽共用固定随机流，需保持输入顺序。不同环境浮点量用 1e−8 容差，整数应一致。脚本逐视频检查每条收益还原误差小于 1e−6。

SHA256SUMS.txt 覆盖目录内除清单自身外全部交付物。来源 JSON 的文件哈希用于定位冻结输入，不把历史文件的每个结论当成独立复现。旧结果来自固定 SHA，当前目录不携带权重、视频、缓存目录或逐条参考。
