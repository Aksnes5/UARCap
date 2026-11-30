# PAPER_CLAIM_EVIDENCE_MATRIX_UPDATED.md — 修订后科研主张与证据评级矩阵（严格去过度表述版）

## 强制表述边界（Section 10 科研诚实护栏）

本矩阵及未来正式论文全文严格遵守以下七项表述禁令：
1. **文件完整性 ≠ 实验完全可靠**：SHA-256 与归档解压核验仅证明文件未损坏或篡改，不等于证明所有历史实验方法无缺陷。
2. **静态门禁未检出泄漏 ≠ 绝对零泄漏**：19 项静态检查全部通过仅证明已消除 `BUG-001` 等已知直接泄漏路径，仍须通过服务器端 `TEXT_ONLY` 诊断监控残留统计先验线索。
3. **`0/4,200` 感知哈希未命中 ≠ 零污染**：dHash/pHash 筛查仅说明未检出该阈值下的明显近重复视频，不能排除重编码、大幅裁剪或匿名源重叠。
4. **`196/196` 受控文本压力测试 ≠ 开放式字幕评价完全可靠**：仅表明文本级提示词与 JSON 解析在受控合成样本上未出现明显错误，绝不能外推至真实开放式视频字幕真值可靠性。
5. **旧版 CapST 数值复算一致 ≠ 原始评分语义已验证**：因未保存原始 judge 响应与抽取列表，且将空抽取/抽取失败静默赋为 `precision = 1.0`，现有 CapST 语义偏差范围不可识别，已降级为探索性补充材料。
6. **双模型同方向 ≠ 普遍机制**：两个特定检查点上的同向表现受架构与接口差异约束，不能宣称具有普遍跨模型机制。
7. **单项统计显著 ≠ 达到 SCI 二区发表要求**；同理，**不显著 ≠ 统计等效或平台期**，**长度控制子集不显著 ≠ 长度是唯一中介**，**参考未提及内容 ≠ 已证实的视频幻觉**。

## 历史 `val497` 版本隔离红线（Section 11）

- **严格禁止引用**：`reports/FINAL_NUMBERS_FOR_PAPER.md` 第 32–96 行中的**修复前旧版 `val497` 数值**（如 `FULL D7 = 50.05`、`FULL D3 = 53.14`、`Oracle3 = 55.18`）。
- **唯一合法口径**：`submission_v0.8/UARCap_Manuscript_v0.8.md`（修复后 `val497`: `67.22–71.17`、`Oracle3 − D3 = +3.04`、`Oracle7 − Oracle3 = −2.73`）与 `reports/v07_final/FOLLOWUP_{A,B}_FORMAL_RESULTS.json`（`test2690` & `n=2,618`）。
- **缺失资产如实记录**：`paper_handoff/01_RAW_CONVERSATIONS/c357_redacted.tar.gz` 在交接提交 `61d550a5` 中实际缺席；加密文件 `c357_full.tar.gz.enc` 保持原样未触碰，不阻断代码修复与实验推进。

---

## 修订后主张评级表

评级标记：`已独立验证（范围受限）` | `修复后成立` | `仅能探索性报告` | `证据不足` | `等待干净重算（代码已就绪）` | `已撤回（历史失效）`

| # | 科研主张 | 资产来源 | 修订后评级 | 精确证据与允许/禁止表述边界 |
|---:|---|---|---|---|
| 1 | VideoUFO 外部库从 10K 扩至 1.09M 显著改变 Top-1 检索候选，但在该冻结检索器与骨架下固定预算 CIDEr 未观察到稳定单调提升 | v0.8 修复后 `val497` 六尺度网格 | **已独立验证（范围受限）** | `ρ = 0.011` (CF) / `0.007` (D)，0/72 过 BH。仅允许引用修复后 `67.22–71.17` 口径；**禁止**引用旧 `FINAL_NUMBERS_FOR_PAPER.md` 的 `50.05/53.14`，且不宣称“所有模型/检索库扩展均无效”。 |
| 2 | 在 MSR-VTT (`n=2,690`, 2,004 源) 与 MSVD (`n=670`) 冻结外部记忆下，小预算 `A1` 相对无检索 `A0` 呈现温和净正收益（`+1.40` pts, 5 检验 Holm `p=.0165`），而 `A7` 相对 `A0` 呈负向趋势（`−1.54` pts, 族内 Holm `p=.0271`, 5 检验 Holm `p=.0813`） | v0.8 `FOLLOWUP_A_FORMAL_RESULTS.json` | **已独立验证（范围受限）** | 精确匹配原始 JSON；须表述为该冻结骨架下的条件性预算敏感效应，不外推为普遍最优预算 *k*，也不把显著性等同于期刊达标。 |
| 3 | 固定外部 Top-20 池内存在重排空间（`Oracle3 − D3 = +3.04` pts），Oracle 前缀从 3 扩至 7 下降 `−2.73` pts；视觉完全一致的纯文本扩展 Followup B（`B7HQ/B7LQ − B3 = −1.27 / −1.13`）呈负向趋势但未通过族内 Holm 校正（`p=.0573/.0612`） | v0.8 Oracle + `FOLLOWUP_B_FORMAL_RESULTS.json` (`n=2,618`) | **已独立验证（范围受限）** | 禁止将未过 Holm 校正的 Followup B 夸大为“已证实的通用文本过载定律”，也禁止由 `B7HQ − B7LQ = −0.14 (p=.7698)` 断言高质量与低质量文本等效。 |
| 4 | 在 CaReBench (`n=600`, 5 预算臂) 传统参考一致性评价中：R-Full (`232.4` 词长参考) 上 BLEU/CIDEr-D 归零系 16–29 倍长度不匹配所致（无高斯惩罚 CIDEr 为 `63.5–73.7` pts）；在 R-Short (`14.7` 词核心事件参考, `PURE_PYTHON_WHITESPACE_LOWER`) 上，**Video-LLaMA** 呈现显著检索增益（`A1−A0 = +5.45` pts Holm `p=.0164`, `A7−A0 = +8.61` pts Holm `p=.00056`; `A7−A1 = +3.16` pts Holm `p=.204` 不显著），而 **Qwen3.8-27B** 在 R-Short CIDEr-D 上仅呈微弱不显著正向差异（`A1−A0 = +0.51`, `A7−A0 = +1.27`, Holm `p=1.0`） | `v3_clean/handoff/CORRECTED_CAREBENCH_STATISTICS.json` (`BUG-004` 已修复) | **修复后成立（仅限传统参考一致性）** | **核心修正**：须如实区分两模型在 R-Short 上的差异表现；严禁将不显著（如 Qwen `A1−A0` 或 VL `A7−A1`）解释为“统计等效”或“已证实平台期”；严禁混用纯 Python 与 `pycocoevalcap` PTB 标度；参考未提及内容不得直接称为幻觉。 |
| 5 | CaReBench 本地复现 CapST (`v3/outputs/capst_local_full`, 6,360 行) | `CAPST_EVIDENCE_ELIGIBILITY_REPORT.md` | **仅能探索性报告（退出主要结论）** | 因 `BUG-005` 未落盘原始响应与抽取列表且空抽取/失败均赋 `precision=1.0`（`events_precision==1.0` 占 57.4%，`objects_precision==1.0` 占 50.4%），真实语义偏差不可识别；退出主要证据，默认不重跑全量。 |
| 6 | CaReBench 视觉近重复感知哈希筛查（600 查询 + 2,622 片段，4,200 对 0 命中）与自然检索 Top-7 参考相关性（Rank 1→7 支持降、未提及升） | V2 `visual_risk.json` + `retrieval_relevance/REPORT_dual.json` | **仅能探索性报告**（哈希筛查 `已独立验证（范围受限）`） | 0/4,200 命中仅表示该 dHash/pHash 阈值下无明显近重复，**不等于零污染**；机器参考相关性不等于人工视频真值。 |
| 7 | Gemma-3-27B 与 Llama-3.3-70B 在 196 条受控文本 NLI 压力测试上取得 100% 准确率 | V2 `evaluator_stress/REPORT.json` | **已独立验证（仅限受控文本解析/提示自检）** | 仅验证受控文本层无明显实现缺陷，**绝不等于**开放式真实视频字幕评价可靠。 |
| 8 | Qwen 长度控制子集 (`n=120`) 与外部视觉 2×2 因子 (`n=40`) | V2 `length_dual.json` + `factorial_dual.json` | **仅能探索性报告**（2×2 因子 `证据不足`） | 长度控制子集不显著不能证明长度是唯一中介；40 样本因子两评委交互项方向分歧，不可作强结论。 |
| 9 | 旧版 V3 VidHalluc 全部结果（Qwen `98.63%`, `−0.86 pp`; `TEXT_ONLY 81.57%`, `+9.09/−23.59 pp`; Video-LLaMA `46.39%`, `−2.08 pp`; 双模型方向一致性） | `v3/outputs/{vidhalluc_qwen_full,text_only_full,videollama_optiontext_full}` | **已撤回（`INVALID_QUESTION_ANSWER_LEAKAGE`）** | 受阻断级 `BUG-001`（2,783/2,783 题干逐字泄漏正确答案）、`BUG-002`（Video-LLaMA 提示矛盾与 100% token `29871` 偏差）及 `BUG-003`（跨分母减法）影响，全部退出正式证据，仅作历史审计记录。 |
| 10 | 干净修订版 V3 Clean VidHalluc 最小干预实验（`A0 / NEU / NEG / POS_EXTERNAL` + `TEXT_ONLY` / `EVIDENCE_ONLY`） | `v3_clean/`（`VIDHALLUC_CLEAN_MANIFEST.jsonl` + 冻结协议 + 双聚类统计脚本） | **等待干净重算（代码已就绪）** | 19/19 静态反泄漏门禁已通过、7/7 CPU 端到端回归测试已通过；**尚待**用户授权后在 BN 服务器通过双模型真实视觉/证据 Smoke 门禁并执行最小正式补算。所有新结果无论方向与显著性均原样报告。 |
| 11 | 32/64 帧试点、Video-LLaMA 模态消融、V2 E3 自由字幕中性干预与 E3-Bridge | `frame32/64_*`, `modality/videollama`, `e3/`, `bridge/` | **已撤回（仅作工程/方法局限说明）** | 上下文截断、固定 16 帧权重或零有效产出，不构成正式性能主张。 |
