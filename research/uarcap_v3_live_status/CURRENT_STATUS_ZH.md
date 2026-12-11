# UARCap V3.0 当前真实状态(自动生成)

- 生成时间(UTC): `2026-12-11T08:04:20.187700+00:00`
- Worker PID: `1922161`,alive=`True`,心跳年龄 `49.6` s
- 当前任务: `prep__p2_formal_qfes_assets` None/None (— samples/s, ETA — h)
- 累计有效 GPU 工时: **88.816 h**
- DAG 状态计数: `{'COMPLETE_VERIFIED': 74, 'RUNNING': 1, 'PENDING': 122, 'READY': 52}`
- 已完成评估组: **63**;已完成任务总数 **74**
- 待验证/待评估: **0**
- 最近 24 小时完成任务: **17**;最近 30 分钟: **1**

## 过去 30 分钟新增完成

- `p2__dev300_qfes_gate_and_freeze` (P2, 1.929 GPU-h)

## 最近完成任务

| task_id | state | GPU h | finished_utc |
|---|---|---:|---|
| `p2__dev300_qfes_gate_and_freeze` | `COMPLETE_VERIFIED` | 1.929 | 2026-12-11T08:03:30.456963+00:00 |
| `prep__p4a__chain_c_manifests_retrieval_rerank` | `COMPLETE_VERIFIED` | 0.440 | 2026-12-11T06:04:33.369665+00:00 |
| `p4a__chain_b_videoufo_500k__original__k5` | `COMPLETE_VERIFIED` | 1.448 | 2026-12-11T05:38:08.309809+00:00 |
| `p4a__chain_b_videoufo_500k__original__k7` | `COMPLETE_VERIFIED` | 1.837 | 2026-12-11T04:10:50.023507+00:00 |
| `p4a__chain_b_videoufo_100k__original__k5` | `COMPLETE_VERIFIED` | 1.413 | 2026-12-11T02:20:09.368001+00:00 |
| `p4a__chain_b_videoufo_100k__original__k7` | `COMPLETE_VERIFIED` | 1.791 | 2026-12-11T00:54:56.293025+00:00 |
| `p4a__chain_b_videoufo_10k__original__k5` | `COMPLETE_VERIFIED` | 1.380 | 2026-12-10T23:07:02.001848+00:00 |
| `p4a__chain_b_videoufo_10k__original__k7` | `COMPLETE_VERIFIED` | 1.730 | 2026-12-10T21:43:47.578605+00:00 |
| `prep__p4a__chain_b_manifests_retrieval_rerank` | `COMPLETE_VERIFIED` | 0.438 | 2026-12-10T19:59:34.181462+00:00 |
| `p5__videoufo_full__fixed_mean_token_matched_ctrl` | `COMPLETE_VERIFIED` | 1.634 | 2026-12-10T19:33:15.811150+00:00 |

## 异常检查

- none detected by deterministic checks

## 阻塞与失败

- 失败任务: 0
- 依赖阻塞: 0
- 主要根因见 `FAILURE_AND_BLOCKER_REPORT.md`。

## 预计剩余时间(仅当前可运行任务)

- 乐观(实测吞吐): 185.67 h
- 基准(DAG 估计): 208.47 h
- 保守(+25%): 260.58 h
- 阻塞任务若解除还需约 0.00 GPU-h(未计入以上 ETA)。

> 本报告只依据 DAG 状态、心跳和已完成资产生成;GPU 100% 占用本身不构成“有效推进”的证据。

---

## P2 工程故障修复与真实门槛复验结果（2026-12-11）

- **P2 最终状态**：`COMPLETE_VERIFIED`（2026-12-11T08:03:30Z）。原 3 次 `TypeError` 失败历史完整保留在 `DAG_EVENTS.jsonl` 与重排归档中。
- **根因**：X-CLIP 自带 `clip.tokenize(texts, context_length=77, cut=False)` 不支持 OpenAI 风格的 `truncate=`。
- **修复**：`fix/uarcap-v3-p2-tokenizer-compat-20261211`（`ac3bd52`）；`truncate=True` → `cut=True` + 恢复 `<|endoftext|>`；CPU 回归 **17/17 PASS**；真实 dev300 spaCy 证据 5456 条唯一文本最大 27 tokens，0 条超 77，既有证据向量逐位不变。
- **Worker 受控交接**：旧 PID 2911202 在任务边界（`WAITING_GPU_LOCK`、无子进程、前一任务 `COMPLETE_VERIFIED` 且输出/回执已落盘）受控停止；锁等待任务自动重排；新 PID 1922161 使用修复版本；单 GPU 调度器始终唯一。
- **P2 dev300 四层门槛（真实结果，未调门槛）**：
  - Gate 1 工程有效性：**PASS**（invalid/empty=0，order violations=0，negation losses=0，leakage=0）
  - Gate 2 干预有效性：**PASS**（legal deletion coverage=1.0，mean token reduction=0.2152，fallback rate=0.0714）
  - Gate 3 预算匹配：**PASS**（cross-method token gap=0.0031 ≤ 0.06）
  - Gate 4 性能/扩展：**PASS**（QFES 65.5384 vs 原论文 k7 64.1653，**+1.3731**；vs random-span 均值 64.5594，**+0.9791**）
  - 冻结超参：`deletion_ratio=0.2, alpha=0.65`
- **93 项原阻塞任务的实际重算**：
  - 立即解除并进入调度：**2 项**（`prep__p2_formal_qfes_assets` 正在运行；`gate__qfes_extension_authorized` 已 READY）
  - 因 P2 tokenizer 工程故障而仍阻塞：**0 项**
  - 等待各自前置 prep/上游完成：**83 项（PENDING）**
  - P9 VidHalluc 独立资产阻塞：**8 项**（`vidhalluc_ach_mcq_json`、`vidhalluc_base_manifest` 与 3 个 `vidhalluc_shared600_xclip_*` 文件缺失；tokenizer 修复不提供这些资产）
- **保留**：冻结代码 `29ec97d`、原 FAILED 事件、历史日志、**74 项 `COMPLETE_VERIFIED`**、**63 组已完成评估**、全部预测文件及 SHA256；未重复执行已认证实验。

### 并行交付

- MSR-VTT vs VideoUFO FULL 真实检索案例分析：40 个案例、8 个代表案例、160 张关键帧、全测试集统计与中文报告，见 `retrieval_case_analysis/`。
