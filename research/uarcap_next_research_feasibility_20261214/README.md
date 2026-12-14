# UARCap 下一阶段方法研究 · 2026-12-14

**建议先检验同一位置换一句证据的收益是否真的依赖目标画面。** 同库候选要与外库竞争，保留不换。只有超过强基线和关键消融才继续。这是选题建议，尚无新增训练或 GPU 结果。

[决策摘要](EXECUTIVE_RESEARCH_DECISION_ZH.md)　·　[下一步](RECOMMENDED_NEXT_STEP_ZH.md)　·　[三套论文方案](PAPER_NARRATIVE_OPTIONS_ZH.md)　·　[预算](MINIMAL_GPU_FEASIBILITY_PLAN.md)　·　[证据缺口](OPEN_QUESTIONS_AND_BLOCKERS.md)

## 报告索引

|主题|报告与数据|
|---|---|
|哪些结果可信|[现状](CURRENT_RESEARCH_STATE_ZH.md) · [读取覆盖](ASSET_READ_COVERAGE_REPORT.md) · [历史](HISTORICAL_RESEARCH_TIMELINE.md) · [结论地图](EXISTING_RESULTS_CLAIM_MATRIX.csv)|
|资产追溯|[分支与提交](RESEARCH_BRANCH_PROVENANCE.json) · [完整路径表，约 63 MB](ALL_RESEARCH_ASSET_INDEX.csv) · [清单](MANIFEST_READS.json) · [108 组回执](VERIFIED_RUNS.csv) · [324 次重算](CAPTION_REPLAY.csv)|
|已有工作|[近邻深读](CLOSEST_PRIOR_WORK_DEEP_REVIEW_ZH.md) · [双库创新](DUAL_DATABASE_NOVELTY_ASSESSMENT_ZH.md) · [证据等级](LITERATURE_EVIDENCE_AND_UNCERTAINTY.md) · [日志](LITERATURE_SEARCH_LOG.json) · [书目](VERIFIED_BIBLIOGRAPHY.bib) · [CSV](LITERATURE_DATABASE.csv) · [查新工作簿](RELATED_WORK_NOVELTY_MATRIX.xlsx)|
|历史局限|[QFES](EXISTING_QFES_LIMITATIONS_ZH.md) · [十格重算](P3_CHECK.csv) · [预算分组](BUDGET_STRATA.csv) · [推理身份](INFERENCE_UNCERTAINTY_IMPACT_REPORT.md)|
|收益上界|[比较](SINGLE_VS_DUAL_SOURCE_ORACLE_REPORT.md) · [完整组合](DUAL_DB_ORACLE_RESULTS.json) · [逐视频](DUAL_DB_ORACLE_PER_QUERY.csv) · [按源和词汇](CLUSTER_AND_LEXICAL.json) · [哈希与切换条件](CHECKS_AND_FRONTIERS.json)|
|是否可用|[互补性](CROSS_LIBRARY_COMPLEMENTARITY_REPORT.md) · [选择信号](SOURCE_SELECTION_PREDICTABILITY_REPORT.md) · [选择结果](SELECTION.csv) · [旧档案](ARCHIVE_PROXY.json) · [案例](CASE_COVERAGE.csv) · [词表](LEXICON.json)|
|改变决策的复核|[覆盖与单槽](ELIGIBILITY_AND_SLOT_AUDIT_ZH.md) · [跨度](EDIT_CEILINGS.csv) · [等长替换](SLOT_COVERAGE.csv)|
|方法取舍|[十条提案](ALTERNATIVE_METHOD_PROPOSALS_ZH.md) · [评分工作簿](CANDIDATE_RESEARCH_DIRECTION_MATRIX.xlsx) · [评分依据](RANK_INPUTS.json) · [权重敏感性](RANK_SENSITIVITY.csv) · [审稿质疑](SCIENTIFIC_NOVELTY_RED_TEAM_REPORT.md)|
|实验纪律|[剩余 DAG](EXISTING_DAG_OPPORTUNITY_COST_REVIEW.md) · [外部验证](EXTERNAL_VALIDATION_PROTOCOL.md) · [功效](POWER.csv) · [复算指南](REPRODUCE.md) · [校验清单](SHA256SUMS.txt)|

研究输入以 [bb1ab76](https://github.com/Aksnes5/UARCap/tree/bb1ab76996532ab838baeb62465181a50271ab9f/research/uarcap_v3_live_status) 为准。[12:22 更新](https://github.com/Aksnes5/UARCap/tree/40d0be69cf73a30487b48ef57dacb642b88fb17d/research/uarcap_v3_live_status) 未改变正式结果。历史上界使用正确答案，不属于可部署成绩。
