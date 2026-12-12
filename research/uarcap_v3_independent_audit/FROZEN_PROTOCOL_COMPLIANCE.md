# 冻结协议与执行偏差

更新至 fe59091，FULL 两档对照齐备，MSR 仅有 k7 的 F1 和 F2 双种子。两种口径分别具备 14/25 与 16/29 项，位置预留，尚未完成整个检验族。见 [续审配对报告](QFES_BUDGET_INTERACTION_REPORT.md)。下文为原时间点协议审计。

基准为 29ec97d，research/uarcap_query_guided_selection 下 FROZEN_STATISTICAL_PROTOCOL.json 的 confirmatory_family、RESEARCH_PROTOCOL_V3.md 第 16–20、37–44 行、configs/protocol_v3_config.json、configs/qfes_frozen_config.json 和 TASK_DAG.json。统计补丁按 028e8bc 同目录 src/uarcap_qfes/analysis_pipeline.py 第 115–194 行复核。未改协议。

|编号|可核实的原意|实际与偏差|
|---|---|---|
|1|FULL−MSR，Original k7|1 个，有数据|
|2|两库 k7−5 的直接差中差|1 个，有数据。实时四项 Holm 不可作最终推断|
|3|Original 相对 D、CF 的 k1→7 交互|至少两个，执行代码限定 FULL，文字未写库。本审计另列 MSR 敏感性|
|4|两库×两 k 的 F5−Original|4 个，正式完整 1 个。旧版仅 FULL k7，补丁扩展符合明文|
|5|F5−每条视频 F2A/B 均值|补丁扩到 4 格，逐视频池化正确。协议没重复写库和 k，不能宣称展开唯一|
|6|F5−F1|同上 4 格，F1 是变句数前缀，预算不严格相等|
|7|F5−F3、F5−F4|若四格均做则 8 个。不能只报有利那一个|
|8|A3−dev300 选定最佳固定预算|补丁仅 FULL 1 个，DAG 含三库，A3 暂缺。四个 FULL Original 正式 dev 分数最大为 k1 的 65.7166。选定前必须核齐四份 dev 输入，不能退回 test|

按补丁展开为 1+1+2+4+4+4+8+1=25 个对比；若 CONF_3 也覆盖 MSR，CONF_8 覆盖三库，则 29 个。八个编号本身不足以定义八次检验。两种展开都作为敏感性，未用结果反选检验族。所有可用对比均进表，缺项按 p=1 占位，避免让缺项缩小族，不能把占位当阴性实测。两个 split 分开给出，同一问题不能在两个口径中取最小 p。探索分析另列。

统计 JSON 未钉死次数和唯一主 split。文字协议写 10,000，冻结 analysis_pipeline 默认 2,000、test2990，实时采集 2,000，工具默认 test2690。保留全量复现与去 dev 敏感性两套，dev 仅诊断。統计输出的确认性地位在澄清前保留。每个问题的效应量、区间、尾计数、未校正及校正值见 PAIRED_SENSITIVITY 两表。

**重要反例**　analysis_pipeline.py:55–74 在缺指定 split 时会加载无 split 的历史 METRICS.json，也可能让第 179 行以为 dev 齐全。第 182–184 行还显式允许回退到评估集。第 176 行可只在部分 k 上选。三条路径都应拒绝。阶段评估不可扫描任意残留 runs 目录。正式禁复用依据 128c4ed 的 uarcap_v3_stage1_preflight/REUSE_POLICY_DECISION.json。
