# SLIDE_DATA_PROVENANCE — 逐页数据来源、SHA-256 校验与口径核对记录

## 1. 上游冻结科研资产基线

- **GitHub 仓库**：`https://github.com/Aksnes5/UARCap`
- **服务器交付分支**：`bn/uarcap-v3-stage1-preflight-20261206`
- **拉取确认的最新远端 HEAD SHA**：`910de3592251571936f61dbb8fb69d5f6725a207`（与任务指定参考 Commit 完全一致，远端无更新版本）
- **本地核验路径**：`D:\Antigravity\UARCap_Retrieval_Case_Teacher_PPT_20261211\source_repo\research\uarcap_v3_live_status\`
- **完整性校验**：对 `retrieval_case_analysis/SHA256SUMS.txt` 全部 **170 条记录**执行本地 SHA-256 校验，结果 **170 / 170 全部通过（0 失败）**：
  - `161` 项二进制字节级精确匹配（含全部 `160` 张真实视频关键帧 `.jpg`）
  - `9` 项文本/JSON 文件在去除 Windows Git CRLF 行尾转换后（LF 规范化）与远端哈希精确匹配
- **核心源资产清单与官方 SHA-256（LF 原生哈希，摘自 `EVIDENCE_MANIFEST.json` / `SHA256SUMS.txt`）**：
  - `retrieval_case_analysis/ALL_CASES.json`：`de2e0a5faacb8fca056a0ff9749ae518b9eb70df9ebab9b52fb88d8abbed8e31`
  - `retrieval_case_analysis/ALL_CASES.csv`：`0afd5dca301d8437a643659a2a87eaa0fb7725a521948046c2ded63390f5a414`
  - `retrieval_case_analysis/RETRIEVAL_DISTRIBUTION_STATS.json`：`78ce6a59b6b5cfb8109f6dfca4e432cdc4940f9d020029e0f8f3ed56eacd6c3c`
  - `retrieval_case_analysis/SAMPLING_PROTOCOL.json`：`0f8fe086495cf978a1610e684bf745807e2dd030d7dd5b419707f4c1283d0496`
  - `retrieval_case_analysis/TEACHER_REPORT_ZH.md`：`fc7cd87e76cd45f7f2920214bac0745c2b94614a01f12d75f865a1adcf5c5392`
  - `retrieval_case_analysis/REPRESENTATIVE_CASES_ZH.md`：`f00c2c5c64dae48ded9c08d086d034b6c0d094c1eb9f7144fac87c69fe4ad260`
  - `retrieval_case_analysis/SCIENTIFIC_INTERPRETATION.md`：`7b64d88e3de8275f888a274aabde746b83ca66144dca0a401daa4bd40fb4cfe1`
  - `retrieval_case_analysis/analysis_script.py`：`ef76e87dcafb0fcbd01e80933a864f6565f20c5245552005cf5e6dd5f06bda5f`
  - `P2_GATE_RESULT.json`（关联 `QFES_DEV300_GATE_REPORT.json` SHA：`0b699236dc757aca590b51505874bf8dbb2f85f4db3a4c297d7935059d03227f`）
  - 统一模型 Checkpoint（来自 `public_artifacts/receipts/p0__*.RUN_RECEIPT.json`）：`train_evcap_top7_bs1_prompt.pt`，`checkpoint_sha256 = 0bb883f88db8a9292e27e19e000a7cd06b37d9fabc728d65568e2d19d851673e`（MSR-VTT 与 VideoUFO 完全一致）
- **零额外实验声明**（摘自 `EVIDENCE_MANIFEST.json`）：`gpu_work_performed = false`，`new_human_annotation = false`，`frozen_protocol_modified = false`。

---

## 2. 跨文件细微数值核对与口径记录（Discrepancy Log）

在制作本 PPT 前，已对原始 JSON、CSV、Markdown 报告与压缩包内 `METRICS_SPLITS.json.xz` 逐项交叉核对，发现并严谨记录以下 3 处细微口径或四舍五入差异：

1. **`k=5` 无差异样本比例：`52.6%` vs `52.5%`（精确相差 1 条样本 `video7382`）**
   - `RETRIEVAL_DISTRIBUTION_STATS.json::delta_cider_k5.n_zero = 1414`（`1414 / 2690 = 52.5651%` → 四舍五入为 `52.6%`）。
   - `RETRIEVAL_DISTRIBUTION_STATS.json::extra_secondary_stats.final_caption_identical_rate.k5 = 0.525279`（即 `1413 / 2690 = 52.5279%` → `TEACHER_REPORT_ZH.md` 写作 `52.5%`）。
   - 直接解码 `public_artifacts/predictions/p0__msrvtt_orig__original__k5.json.xz` 与 `p0__videoufo_full__original__k5.json.xz` 核查，精准定位到唯一差异样本：`video7382`（MSR-VTT 输出 `"a clip from a movie trailer"`，VideoUFO 输出 `"a clip from a movie"`，两库样本级 CIDEr 均为 `0.0`，故 `ΔCIDEr = 0.0` 但文本并非逐字相同）。
   - **处理方式**：第 6 页主图按 `Δ=0` 统计 `1,414 条 (52.6%)`（与 `629 + 1,414 + 647 = 2,690` 精确闭合），同时在第 6 页右侧卡片与附录 A6、A8 显式注明其中 `1,413 条 (52.5%)` 为逐字一致字幕、另 1 条为 `video7382` 双零分样本。
2. **证据 GT 词精确率四舍五入（k=5）**
   - `RETRIEVAL_DISTRIBUTION_STATS.json` 原始值为 MSR-VTT `0.367350`、VideoUFO `0.277484`。
   - `TEACHER_REPORT_ZH.md` 中写作约 `0.3670` / `0.2775`。
   - **处理方式**：PPT 表格与图表直接读取 `RETRIEVAL_DISTRIBUTION_STATS.json` 原始精确值（3 位小数展示 `0.367` / `0.277`，正文卡片给出 4 位小数 `0.3674` / `0.2775`）。
3. **语料级 `CIDEr × 100` 与样本级原始 `CIDEr (× 1)` 量纲分离**
   - `aggregate_test2690_verified_metrics` 报告语料级 `CIDEr × 100`（如 `71.774` vs `70.567`）；`ALL_CASES.json::sample_cider` 与 `delta_cider_k5` 报告官方 `pycocoevalcap` 原始样本级标度（`× 1`，如 `3.2275`、`mean = -0.012071`）。
   - **处理方式**：第 5、6、9、11、13、15 页及附录 A5–A7 均显式标明标度（`×100` 或 `×1`），绝不混用。
4. **`STATISTICAL_RESULTS.json` 与 `P2_GATE_RESULT.json` 时间差说明**
   - `STATISTICAL_RESULTS.json` 生成于 `2026-12-11T05:55:14Z`，其 `confirmatory_family_note` 字段保留了早于 P2 恢复前的旧提示；而 `P2_GATE_RESULT.json` 生成于 `2026-12-11T08:03:54Z`，确认 `p2__dev300_qfes_gate_and_freeze` 已 `COMPLETE_VERIFIED` 且 `status = PASS_P2_FORMAL_AUTHORIZED`；`CURRENT_STATUS_ZH.md` 生成于 `2026-12-11T11:31:11Z`，显示服务器已推进至 `prep__p2_formal_qfes_assets`（但尚未产出任何独立测试集 QFES 正式预测）。
   - **处理方式**：第 25 页与附录 A9 严格依据最新 `P2_GATE_RESULT.json` 与 `CURRENT_STATUS_ZH.md` 报告，且严守“dev300 过门禁 ≠ 测试集有效”的边界。

---

## 3. 逐页（Slide 1–35）数据与资产溯源表

| 页码 | 页面标题摘要 | 核心数据 / 文本 / 图像资产来源文件 | 备注与口径核验 |
|---|---|---|---|
| **Slide 1** | 封面 | `EVIDENCE_MANIFEST.json`, `SAMPLING_PROTOCOL.json`, `SHA256SUMS.txt` | Commit `910de359`，`N=2,690`，40 例，160 关键帧，170/170 SHA 通过 |
| **Slide 2** | 研究背景与导师问题 | `TEACHER_REPORT_ZH.md`, `RETRIEVAL_DISTRIBUTION_STATS.json::aggregate_test2690_verified_metrics`, `STATISTICAL_RESULTS.json::CONF_2_DB_X_K5_TO_K7` | `71.774` vs `70.567` (k=5)；`71.699` vs `69.364` (k=7)；交互 `p=0.022` |
| **Slide 3** | 原论文方法与控制变量 | `SCIENTIFIC_INTERPRETATION.md`, `public_artifacts/receipts/p0__msrvtt_orig__original__k5.RUN_RECEIPT.json`, `p0__videoufo_full__original__k5.RUN_RECEIPT.json` | 矢量可编辑流程图；明确区分原论文重排序与 QFES |
| **Slide 4** | 为什么要重新分析 test2690 | `ALL_EXPERIMENT_RESULTS.json`, `public_artifacts/metrics/p0__*.METRICS_SPLITS.json.xz`, `P2_GATE_RESULT.json` | `2990 = 300 + 2690`；两口径 `k=5`/`k=7` 精确核对表 |
| **Slide 5** | 整体实验结果（k=1,3,5,7） | `RETRIEVAL_DISTRIBUTION_STATS.json::aggregate_test2690_verified_metrics`, `STATISTICAL_RESULTS.json::sensitivity_test2690.CONF_1_FULL_VS_ORIG_K7` | 图表 `chart_s5_cider_by_k.png` 由真实 JSON 重绘；95% CI `[-3.470, -1.151]` |
| **Slide 6** | 所有视频都变差了吗？ | `RETRIEVAL_DISTRIBUTION_STATS.json::delta_cider_k5`, `public_artifacts/metrics/p0__msrvtt_orig__original__k5.METRICS_SPLITS.json.xz`, `p0__videoufo_full__original__k5.METRICS_SPLITS.json.xz` | 图表 `chart_s6_delta_dist.png` 基于全部 2,690 条真实逐样本 `ΔCIDEr` 绘出；记录 `1,414` vs `1,413` 差异 |
| **Slide 7** | 40 例抽样与 8 例代表规则 | `SAMPLING_PROTOCOL.json`, `ALL_CASES.json`, `EVIDENCE_MANIFEST.json` | 4×10 互斥，`seed=20261211`；160 张真实关键帧 |
| **Slide 8–9** | 案例一：`video9141`（爬墙机器人） | `ALL_CASES.json[video9141]`, `keyframes/video9141_f0024/f0084/f0144/f0204.jpg` | Top-5 英文原句与 RR/Raw# 直读自 `ALL_CASES.json`；CIDEr `3.2275` vs `3e-6` (`Δ=-3.2275`) |
| **Slide 10–11** | 案例二：`video9422`（奥巴马演讲） | `ALL_CASES.json[video9422]`, `keyframes/video9422_f0042/f0148/f0254/f0361.jpg` | Top-5 英文原句直读；CIDEr `2.6331` vs `0.6615` (`Δ=-1.9716`)；核验 `k=1` 仍保留 Obama |
| **Slide 12–13** | 案例三：`video7711`（排球比赛） | `ALL_CASES.json[video7711]`, `keyframes/video7711_f0057/f0199/f0341/f0484.jpg` | Top-5 英文原句直读；CIDEr `3.0763` vs `1.1733` (`Δ=-1.9030`)；区分语义错误与风格偏移 |
| **Slide 14–15** | 案例四：`video7361`（抚摸骆驼） | `ALL_CASES.json[video7361]`, `keyframes/video7361_f0039/f0136/f0233/f0331.jpg`, `RETRIEVAL_DISTRIBUTION_STATS.json::extra_secondary_stats.gt_terms_unique_to_videoufo` | Top-5 英文原句直读；CIDEr `0.3840` vs `2.2734` (`Δ=+1.8894`)；`k=7` 缩窄至 `+0.1341` |
| **Slide 16** | 案例五：`video7846`（击打沙袋） | `ALL_CASES.json[video7846]`, `keyframes/video7846_f0042/f0146/f0251/f0357.jpg` | Top-5 英文原句直读；CIDEr `0.7900` vs `2.6976` (`Δ=+1.9076`，`k=7` `+2.6103`) |
| **Slide 17** | 案例六：`video9145`（手工折纸剑） | `ALL_CASES.json[video9145]`, `keyframes/video9145_f0060/f0210/f0359/f0510.jpg` | Top-5 英文原句直读；核查两库 Top-5 均无 `sword`；`k=1` 两库均为 `2.9389` |
| **Slide 18** | 案例七与八：`video7011` & `video7012` | `ALL_CASES.json[video7011, video7012]`, `keyframes/video7011_f0039/f0233.jpg`, `video7012_f0033/f0201.jpg` | `k=5` 均 `Δ=0.0000`；`video7011` `k=7` R6/R7 引发 `Δ=-0.6164` |
| **Slide 19** | 八例汇总与六类解释性模式 | `ALL_CASES.json`, `REPRESENTATIVE_CASES_ZH.md`, `SCIENTIFIC_INTERPRETATION.md` | 明确声明为解释性归纳，非人工标注类别 |
| **Slide 20** | 全测试集统计（一）：证据长度 | `RETRIEVAL_DISTRIBUTION_STATS.json::{msrvtt,videoufo}.k1..k7.retrieval_features.{total_words,mean_words}`, `P2_GATE_RESULT.json` | `chart_s20_evidence_length.png`；严格区分词数与真实 Vicuna Token 数 |
| **Slide 21** | 全测试集统计（二）：冗余与 GT 匹配 | `RETRIEVAL_DISTRIBUTION_STATS.json::{msrvtt,videoufo}.k5.retrieval_features`, `extra_secondary_stats.gt_terms_unique_to_*` | `chart_s21_redundancy_gt_match.png`；`2,227/933` vs `2,364/889` |
| **Slide 22** | 全测试集统计（三）：最终字幕变化 | `RETRIEVAL_DISTRIBUTION_STATS.json::{msrvtt,videoufo}.k1..k7.generated_caption_features`, `extra_secondary_stats.final_caption_exact_gt_match_rate` | `chart_s22_generated_caption_shift.png`；严守“参考外新词 ≠ 事实错误” |
| **Slide 23** | 哪些特征与 ΔCIDEr 相关？ | `RETRIEVAL_DISTRIBUTION_STATS.json::cross_database.k5`, `extra_secondary_stats.within_database_feature_vs_sample_cider` | `chart_s23_spearman_correlations.png`；明确非独立因果声明 |
| **Slide 24** | 阶段性科学结论与证据边界 | `SCIENTIFIC_INTERPRETATION.md`, `TEACHER_REPORT_ZH.md` | 三栏区分“已确认事实 / 候选解释 / 未证明问题” |
| **Slide 25** | 后续方向：细粒度证据筛选（QFES） | `P2_GATE_RESULT.json`, `TEACHER_REPORT_ZH.md`, `ALL_CASES.json[video9141, video7361]` | 矢量流程对照；`PASS_P2_FORMAL_AUTHORIZED` 仅限 `dev300` 门禁，严禁宣称测试集有效 |
| **Slide 26** | 核心结论与请教导师的三个问题 | 综合全部已核验发现 | 无新增未核验数值 |
| **Slide 27–28** | 附录 A1–A2：40 例抽样完整清单 | `ALL_CASES.json` (全部 40 条), `ALL_CASES.csv` | 4×10 全部呈现，标注 8 例代表案例 ★ |
| **Slide 29** | 附录 A3：Raw Top-20 vs Rerank | `RETRIEVAL_DISTRIBUTION_STATS.json::{msrvtt,videoufo}.k1..k7.retrieval_features.{raw_rerank_overlap,top1_similarity_raw}`, `definitions.similarity_scale_warning`, `ALL_CASES.json[video9422, video7361]` | 相似度量纲警示（`~26.0` vs `~0.26`）；粗排第 1 被挤出实例 |
| **Slide 30** | 附录 A4：`k=7` 补充案例核查 | `ALL_CASES.json`（8 条案例 `k=5/k=7` 预测与检索 R6/R7）, `RETRIEVAL_DISTRIBUTION_STATS.json::delta_cider_k7` | 全集 `k=7` 变差增至 779 条（29.0%） |
| **Slide 31** | 附录 A5：全指标与 P0 七档扩库曲线 | `ALL_EXPERIMENT_RESULTS.json` (28 组 P0), `public_artifacts/metrics/p0__*.METRICS_SPLITS.json.xz` | `chart_app_p0_scaling.png`；完整 CIDEr / B-4 / METEOR / ROUGE-L 对照 |
| **Slide 32** | 附录 A6：分位数、库内相关与互补 | `RETRIEVAL_DISTRIBUTION_STATS.json::{delta_cider_k5,delta_cider_k7,extra_secondary_stats}` | 完整分位数、库内 ρ 与独特 GT 词统计 |
| **Slide 33** | 附录 A7：统计指标精确定义 | `RETRIEVAL_DISTRIBUTION_STATS.json::definitions`, `analysis_script.py` | 完整 8 项口径定义 |
| **Slide 34** | 附录 A8：溯源、回执与 SHA-256 | `EVIDENCE_MANIFEST.json`, `SHA256SUMS.txt`, `public_artifacts/receipts/p0__*.RUN_RECEIPT.json` | 170/170 SHA-256 验证与模型权重哈希一致 |
| **Slide 35** | 附录 A9：局限性与服务器进度快照 | `SCIENTIFIC_INTERPRETATION.md`, `CURRENT_STATUS_ZH.md`, `P2_GATE_RESULT.json` | 透明交代 63 组已完成、P2 尚无独立测试集正式产出 |
