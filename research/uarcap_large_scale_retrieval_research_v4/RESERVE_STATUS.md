# 旧 V3 储备分支的取证截止点

仅查询 Git 交付，未接触服务器服务、锁或任务队列。以下均为北京时间 2026-12-15。

|分支头快照|运行中|已验证完成|当前子条件样本进度|
|---|---:|---:|---:|
|[18:16:32](https://github.com/Aksnes5/UARCap/blob/50c331c4e378e3f9dc742104bca45ea883c18ed6/research/uarcap_v3_reserve_results/live_status/V3_RESERVE_LIVE_STATUS.md)|1|0|1/2990|
|[18:31:42](https://github.com/Aksnes5/UARCap/blob/25f41d4b8b2b74c9047a583de05d6e60822f5e2a/research/uarcap_v3_reserve_results/live_status/V3_RESERVE_LIVE_STATUS.md)|1|0|750/2990|
|[18:46:52](https://github.com/Aksnes5/UARCap/blob/2414c9d9e1f1a8d3a4cf6186dff1c2b543924404/research/uarcap_v3_reserve_results/live_status/V3_RESERVE_LIVE_STATUS.md)|1|0|1500/2990|

授权 48 项，32 pending、15 ready、1 running。P8A 有 1 项 CPU 预处理和 12 项待依赖，P8B 有 1 项就绪、8 项待依赖，P6 12 项就绪，P4B 2 项就绪、12 项待依赖。当前步骤是 prep__p8a_relevance_redundancy_packs 中 FULL、high_rel_low_red、k7。样本数仅表示子条件进展。记录显示 Worker 存活，Watchdog 等待，授权 GPU 累计 0 h。历史累计 161.0397 h。STATISTICAL_RESULTS.json 是旧统计，不能充当本批结果。没有纳入任何未验证指标。分支可能在上述时点后继续更新。
