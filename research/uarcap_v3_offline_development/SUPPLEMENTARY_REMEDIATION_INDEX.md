# UARCap V3 补充诊断（S01–S05）接续整改与最新科研结果分析交付总索引

- **生成时间（UTC）**：`2026-12-13T08:41:54.932081+00:00`
- **实时服务器快照依据**：`bn/uarcap-v3-stage1-preflight-20261206` @ `bb261ee36cf6189d81782acce366c762c56bd926`（249 任务、108 `COMPLETE_VERIFIED`、94 组正式评估、130.839 GPU-h、P2 双库 24/24 全量完成、P3 进行中）
- **Codex 补充审计依据**：`codex/uarcap-v3-independent-cross-audit-20261212` @ `94fbe3fb2f075d14d7c27e2009c77abc318a9b4b`
- **累计跟踪问题总数**：**62 项**（原 57 项保留原始 ID + 新增 `S01`–`S05`，零重复计数）

## 一、62 项整改状态分布

| 整改状态 | 数量 |
|---|---:|
| `CANDIDATE_FIXED_CPU_VERIFIED_PROD_AUDIT_READY` | 1 |
| `FIXED_CPU_VERIFIED` | 47 |
| `FIXED_CPU_VERIFIED_HISTORY_PRESERVED` | 1 |
| `FIXED_ISOLATED_CANDIDATE_CPU_VERIFIED` | 3 |
| `HARDENED_WITH_DIAGNOSTICS_AND_OPTIN` | 2 |
| `PROTOCOL_DOCUMENTED_WITH_DIAGNOSTICS` | 1 |
| `PROTOCOL_DOCUMENTED_WITH_SENSITIVITY` | 1 |
| `SERVER_ACTION_PENDING_WITH_FIX_READY` | 1 |
| `SERVER_GPU_VERIFICATION_REQUIRED` | 5 |

## 二、本目录全部交付物清单

| 文件 / 目录 | 说明 |
|---|---|
| `SUPPLEMENTARY_REMEDIATION_INDEX.md` | 本总索引与全部 62 项整改及三分支交付地图 |
| `ISSUE_REMEDIATION_MATRIX_62.csv` | 统一 62 项台账（保留原 57 项编号 + 新增 S01–S05，不重复计数） |
| `S01_VIDEO_INPUT_AUDIT/` | S01 视频读取根因复现、候选读取器、diff、15 项回归测试、249 任务映射与只读服务器核查包（已独立提交推送 ead75c3） |
| `P5_CALIBRATION_PROVENANCE.json` | S02 历史 P5 校准网格差异、时间戳（早于 P2 准备 34 小时）与 A2 继承证据 |
| `ADAPTIVE_CONFIG_CONSISTENCY_REPORT.md` | S02 单一配置真源修复与历史 JSON 保留说明 |
| `DEV300_COVERAGE_REGRESSION.json` | S03 开发集不完整覆盖 6 组失败/通过反例回归实测 |
| `ORACLE_TIE_AWARE_REPORT.json` | S04 四档（77.6253）与五档（80.3101）离线 Oracle 独立复算及平局/独胜分布 |
| `METRIC_ESTIMAND_CONSISTENCY_REPORT.md` | S05 CORPUS_METEOR vs MEAN_SENTENCE_METEOR 方向反转实测与统计口径契约 |
| `P2_COMPLETE_CROSS_LIBRARY_RESULTS.csv` | P2 双库 28 行完整正式成绩（24 组新增筛选 + 4 组 Original 基线，test2690/dev300/test2990） |
| `P2_COMPLETE_PAIRED_STATISTICS.json` | P2 全量配对 Bootstrap（B=2000/10000）、跨库跨 k 交互、跨 k 简单基线与 P3 动态状态 |
| `QFES_RETURN_TO_K5_ANALYSIS.md` | 全方法 F1–F5 k=7“恢复到五条原句输出”互斥四组分解与防重复归因三重重叠统计 |
| `REFERENCE_DUPLICATION_SENSITIVITY.json` | test2990 59,800 条参考字幕内部重复检测与去重 CIDEr-D 敏感性复算 |
| `CROSS_SPLIT_SOURCE_AUDIT.md` | dev300/test2690 4 对跨划分高重合参考审计、探索性排除敏感性与服务器媒体核查接口 |
| `M4_M5_DELIVERY_RECOVERY_REPORT.md` | M4/M5 双交付失败根因、bb261ee 隔离一致性副本重打包验证与负向凭证安全对照 |
| `UPDATED_SERVER_VALIDATION_REQUIREMENTS.json` | 最新服务器端只读核查、授权交付恢复与 GPU 验证清单 |
| `SHA256SUMS.txt` | 本目录全量交付资产 SHA-256 校验清单 |

## 三、三分支隔离组织

1. `antigravity/uarcap-v3-offline-readiness-20261212`：S01 独立诊断包与候选读取器、S02–S05 工程与统计修复、M4/M5 一致性副本重打包器、动态 94 组自动统计再生器（`live_status_patch`）、62 项统一台账。
2. `antigravity/uarcap-v3-analysis-toolkit-20261212`：P2 24 组双库完整独立配对统计、F1–F5 恢复到五条原句拆解、参考字幕去重敏感性、跨划分源视频审计模块与全量实测输出。
3. `antigravity/uarcap-v3-qfes-next-research-20261212`：候选方法优先级重排（#1 G2 含零删减自适应预算 > #2 G1 核心实体风险 > #3 G4 固定候选池标准化 > #4 G3 双库融合），G2 升级支持纯输入侧特征驱动的零删减/分档预算与 EVCap payload 接口（默认禁用、隔离生产 DAG）。
