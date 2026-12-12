# UARCap V3 独立交叉审计

## 续审总表

本报告以两个增量覆盖原始章节的时效性结论。原始检查、缺陷编号和失败证据均保留。实验状态以 [18:53 交付](LATEST_SERVER_SNAPSHOT.json) 为界，服务器实时部署仍未认证。后续未曾更改正式排序、优先级、分片开关、任何官方结果或 Anti-Gravity 汇报文件。

|北京时间|交付|已完成任务|评估|P2|有效 GPU 小时|相对上行变化|
|---|---|---:|---:|---:|---:|---|
|12:45|128c4ed|85|73|10/24|104.272|原审计|
|18:22|a928fb1|89|77|14/24|109.1759|FULL k5 F4/F5 和 MSR k7 F1/F2A|
|18:53|fe59091|90|78|15/24|110.3691|MSR k7 F2B，运行中的 F3 计为缺失|

[18:22 快照](SNAPSHOT_a928fb1.json) 的 77 组在下一快照的预测、指标与回执 SHA 全同。共 [78 份回执核对](LATEST_RUN_CROSSCHECK.csv)，[原 219 组次](RAW_CIDER_CHECK.csv) 加 [增量 15 组次](INCREMENTAL_CIDER_CHECK.csv) 的三个划分逐行重算通过。新增组最大绝对误差低于 2×10⁻¹³。没有外部认证服务器模型状态或原始标签。剩余 1 项失败为 M4，未见影响预测的证据。见 [影响分级](PRIOR_RESULTS_IMPACT_ASSESSMENT.md)。

1. **论文主线**　检索库和证据条数共同影响删减收益。在 FULL，k5 的 F5 得 70.3867，低于除 F1 外所有对照。k7 的 F5 得 70.7920，在该组内数值最高。相对 Original 的探索性交互 +1.6078，相对 F4 的交互 +0.5864。两者 10,000 抽、探索族尾数加一 Holm 后分别为 0.0576 与 0.1892。MSR k7 双随机均值低于基线 0.7184，与 FULL 方向相反。不能据此选择性改动方法或挑主 k。
2. **联合评分**　[源码和实际字幕](QFES_F4_F5_COMPONENT_AUDIT.md) 表明 α 偏视觉。k5 F5 对 F4 的净损失主要由少数视频贡献。k7 两者差很小。前五句共同片段在 40 例回放中原始文本支持不变，标准化值普遍改变。尚不能识别实际删段、token 差、RNG 或模型条件各自贡献。见 [最小证据导出](REQUIRED_SERVER_EVIDENCE_EXPORT.json)。
3. **样本划分**　[统一 IDF 复核](QFES_DEV_FORMAL_CONSISTENCY_REPORT.md) 排除了单靠词频权重解释 k5 反转。k7 的网格与正式子集差 0.3380 尚无唯一原因。三个 split、两种抽数、两种协议解释见 [246 行结果](QFES_INCREMENTAL_PAIRS.csv)。CONF8 未就绪。E07、E08 的采集和叙述代码自 128c4ed 未变，仍只自动发布 CONF1–3。
4. **工程与恢复**　[续审分支增量](RESUME_REFS_DELTA.json) 核到 945c57e，三条 Anti-Gravity 线未移动。原 57 项登记和 42 项独立探针保持原时间戳。未观察到需要在测试集改参数、全面重推或更改在途计划的证据。优先补齐追溯和输入证据，在真实锁、心跳和任务身份验证前不建议部署。
5. **交付**　[恢复台账](AUDIT_RESUME_LEDGER.json) · [汇报解释](QFES_LATEST_RESULTS_INTERPRETATION_ZH.md) · [配对、跨库与自动统计](QFES_BUDGET_INTERACTION_REPORT.md) · [完整表与图](PPT_READY_RESULTS/README.md) · [工具复现](REPRODUCE.md)。

## 以下保留 12:45 的审计记录

**审计基准为 2026 年 12 月 12 日北京时间 12:45:16 的交付快照。** 数据一致性可复核，诊断发现值得保留。联合方法的独立增益、事实性和无人值守部署仍未通过验收。本报告只作第三方评估，不修改既定统计协议、运行顺序或服务器文件。

## 1　现场边界与溯源

起点为 bn/uarcap-v3-stage1-preflight-20261206 的 128c4ed9350bc8c8307323ad2d518cfe71859980，晚于给定 6608941。以其 research/uarcap_v3_live_status 下 CURRENT_STATUS_ZH.md、SERVER_RUNTIME_STATUS.json、TASK_STATUS_FULL.json、GPU_RUNTIME_LEDGER.json 和 public_artifacts/index.json 交叉核实。249 项中完成 85、运行 1、失败 1、就绪 70、待定 92。有效 GPU 工时 104.272，当前可运行任务的基准估计还需 193.34 小时。PID 2210664，利用率字段 100%，FULL k5 F4 到 855/2990。M4 是交付失败。13:16:11 的 bfc1443 复查没有新增预测。采集值不代表此刻实时读数，不能据此安排维护。

本次拉到全部 65 条可见远端分支及 536 个可达提交，逐树建立父边。未逐行审完 536 次改动，对当前科研执行路径深读，历史版本按来源和复用风险抽查。Windows 独立 Git 和隔离数据目录中运行，未连接 A6000。以下证据等级按用途区分。

|层次|能回答|尚不能回答|
|---|---|---|
|Git 树与本地哈希|某个版本具备哪些逻辑|现有 Worker 加载何版|
|快照与回执|采集时任务、模型标识、输出摘要|完整加载、帧与特征是否正确|
|逐样本复算|交付参考、预测和分数是否一致|参考来自哪个外部官方发行版|
|反例与历史接口回放|程序是否接受非法输入或发生冲突|相同错误是否发生在每个线上任务|

[分支谱系](SOURCE_LINEAGE_REPORT.md) 与 [模块矩阵](DEPLOYMENT_VERSION_MATRIX.json) 将冻结、状态、交付、候选、Windows 和服务进程分开。P2 兼容层已有真实运行回执，1df47f0 自身仍缺兼容标记。三条最新 Anti-Gravity 开发线没有整合成一套部署。不能用状态分支 HEAD 当作生产源码。

## 2　历史工作能否复用

|证据锚点|核查与约束|
|---|---|
|b0957b7、29ec97d 原论文基线与 VideoUFO|对照脚本、提示、排序器、历史 Top20、嵌套清单与旧预测。同为 Text-only 仍保留查询视觉。旧 Top20 在 40 例只 6 个完全同序，旧输出不能冒充本次真实输入。详见 [基础审计](DATA_LEAKAGE_AUDIT.md)|
|9e5dc07 Q2 clean、9945f3a E3-Bridge|旧脚本实际要求逐行条件、官方原题校验及共享资源锁。e3_bridge.py 以 DREAM-1K 同队列净单目标对为前提，25 对以下关闭。未将历史资格门槛当作本轮已达标，不补人工标签|
|4037461 Package 2 与 a47c251 Direction D|E-Real 和交换干预同题不同条件。历史 16,800 行可重算。61fbfcb 的扩展夜间报告写 14,990 行复用、无 E2 重推，这仅是历史账目，不作本轮独立复现次数|
|6004b88 Route F、dcfa342 的 120–168 小时协议|前者 ROUTE_F_FROZEN_PROTOCOL.json 自标待阈值确认与试跑，后者是早期 v1。与 29ec97d V3 不同。不得将历史桥接、冻结草案和新实验合成单一确认族|
|910de35 案例、3459aa7 汇报分支|真实案例与当前树核对，本地 V2.1 单独验清单。8 个代表案例、40 个选择案例与全体评分分开报告|

## 3　逐组核查

tools/recheck.py 对齐 73 组评估，各 2990 行。tools/raw_cider.py 从原文和嵌入参考重建 PTB 词序列与各 split 的 IDF。结果见 [验签及均值](RUN_CROSSCHECK.csv)、[独立重评分](RAW_CIDER_CHECK.csv)。219 组次没有一项逐条误差超过 10⁻⁷。73 组的组成如下。

|阶段|评估数|test2690 观察，CIDEr ×100|
|---|---:|---|
|P0|28|Original 两库 k1/3/5/7 分别 69.9688/70.9241/71.7738/71.6992 与 69.0535/70.5235/70.5666/69.3642。FULL 均低。同源 10K→FULL 在 k5 从 68.6920 至 70.5666，50K→100K 回落。k7 在 50K 为 69.6125，高于 FULL。不能得出扩大本身有害|
|P1|17|零外部文本 66.9183。FULL D/CF k7 为 66.9334/67.5042，MSR 为 72.1357/71.3855。FULL 的负表现不能迁移到全部库|
|P2|10|FULL k7 六臂齐。k5 原始 70.5666，F1 70.3426、F2A 70.5640、F2B 70.4731、新完成 F3 70.4376。在此时点没有 k5 F4/F5 可报告|
|P4A|6|Chain B 在 10K/100K/500K k5 为 69.5460/70.2916/70.2234，k7 为 68.6049/68.8706/68.8207。单一新链不识别抽库总体分布|
|P5|12|三库四策略。FULL A1/A2/历史 gap/固定均长为 69.1658/69.7896/69.8329/69.8073。三组 A3 未完成|

P5 的补充探索事先在本次检查工具中明列所有三库×三非固定策略×两对照（同库均长和 dev300 最佳原始 k）。10,000 次成对重采样、加一尾数及 18 项 Holm 后最小值 0.0684。FULL A2 对均长差 −0.0177，区间 [−0.733,0.679]。见 [探索表](P5_EXPLORATORY.csv)。这是见过结果后的诊断，不能替代 CONF8。固定均长按 dev 目标逐样本选前缀，实际句数不固定，偶数档还会在直方图漏计。A3 由截断前的全部可删片段效用均值辅助选 k，adaptive_budget.py:169–193 传完整前缀，不能写成直接使用 F5 短句。校准时若尚无 utility，会选择 A1 的参数组。

[任务对照](DAG_CROSSCHECK.json) 证明 249 项 ID 和依赖均一致，只有八项估时更新。P3 四规模、P4B 其余链、P6 融合、P7、P8、P9 均不能据 READY 认定完成。P10 为其余五规模 D/CF 四预算的 40 个储备任务，复用 Chain A 对应重排，未计入已完成结果。M15 仅依赖 M2，已有 READY，低优先级不保证所有其他分支终结。server_runner.py:1061–1069 生成分析，未单独核验最终远端投递。

## 4　方法贡献与统计边界

FULL k7 F5 为 70.7920，超过 Original 1.4278。这个差值在 test2690 未调整区间排除零，但两次重采样规格的完整族敏感性跨过 0.05。对 F1、F2、F3、F4 均不足以支持完整校正后的优势。尤其正式 F4 已有 70.7085，和 F5 有 92.16% 输出相同。反之 dev300 全量抽取 F4 66.2469 高于 F5 65.8764。开发数据不能用来事后挑选模型。跨运行同一子集不完全复现，当前没法估计 0.0835 中多少归于推理波动。

* [算法审计](QFES_METHOD_AUDIT.md)、[消融公平](QFES_ABLATION_FAIRNESS_REPORT.md) 给出分数定义、信号切换反例、核心实体局限、实际预算与模拟分布。
* [随机性审计](RANDOMNESS_REPRODUCIBILITY_AUDIT.md)、TORCH_CPU_CHECK.json 将默认状态恢复与独立 generator 区分。正式分片维持关闭。
* [冻结对照](FROZEN_PROTOCOL_COMPLIANCE.md)、[统计复核](STATISTICAL_INFERENCE_AUDIT.md) 列明 25 与 29 两种宽度。test2990 含调参样本，test2690 已用于诊断。仅对预先冻结的问题保留原验证定位。
* [增量分析](K_INCREMENT_INFORMATION_DILUTION_REPORT.md) 与 [案例审计](P8_MECHANISM_AUDIT.md) 表明互补与参考外新增可以同时增多。原始视频、外部证据、解码以及参考风格均可能贡献。没有随机干预证据区分这些机制。

## 5　工程与处置

七项工程验收详见 [测试报告](TEST_EFFECTIVENESS_AUDIT.md)，新分析工具与三候选详见 [实际重放](ANALYSIS_TOOLKIT_AUDIT.md)。在 [P7/P9 资产](P7_P9_ASSET_AUDIT.md) 与 [补充接口核查](P9_AND_P8_PREFLIGHT_ADDENDUM.md) 中，真实题目映射、文件格式和预期条件数均存在阻断。P9 的评分器和复用逻辑须先独立验收。严禁给缺失的对照或零样本记完成。

[缺陷表](ISSUE_REGISTER.csv) 按影响路径分级，P0 指可能导致科学结论错误的严重性，与阶段 P0 同名但含义不同。UNVERIFIED_SERVER_DEPENDENT 项只确认本地证据缺口。其余状态指明 CPU、源码、快照或协议证据，不能等同于现网事件。表中“条件”按照 [既有结果处置](PRIOR_RESULTS_IMPACT_ASSESSMENT.md) 触发。工程补丁只改 PID 归属和路径豁免，见 [监护审计](WATCHDOG_DEPLOYMENT_AUDIT.md)。未来维护与科研分开授权，见 [交接候选](SERVER_SAFE_DEPLOYMENT_RUNBOOK.md)、[剩余验证](REMAINING_GPU_VALIDATION.json) 及 [17 项审稿意见](RESEARCH_PRIORITY_RECOMMENDATION.md)。
