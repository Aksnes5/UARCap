# UARCap V4.2 数据来源隔离与近重复检测可扩展性报告

- **实现文件**：`src/uarcap_v42_pilot/data_isolation.py`
- **本地验证**：`tests/test_v42_cli_closure_and_scalability.py::test_scalable_near_dup_matches_exact_and_enforces_clip_and_eval_coverage`（`LOCAL_TEST_PASS`）

## 1. 消除 889 GiB $N \times N$ 矩阵内存瓶颈

此前 `detect_near_duplicate_pairs_from_fingerprints()` 在 345,437 个 VideoUFO 来源上会分配完整 FP64 相似度矩阵（$345{,}437^2 \times 8 \approx 889$ GiB）并执行 $O(N^2)$ `dHash` 双重循环。现已重构为 [`detect_near_duplicate_pairs_scalable`](src/uarcap_v42_pilot/data_isolation.py)：

| 通道 | 旧实现 | 新实现 | 峰值工作内存 | 召回率性质 |
|---|---|---|---|---|
| **内容 SHA256** | $O(N)$ 哈希表 | $O(N)$ 哈希表 | $O(N)$（数 MiB） | 100% 精确 |
| **64-bit 感知 `dHash`** | $O(N^2)$ 两两循环 | **精确多索引鸽巢哈希（MIH）**：将 64-bit 拆为 `max_dhash_hamming + 1 = 7` 个互不相交位段 | $O(N)$ 桶索引 | **数学保证 100% 精确召回**（任意汉明距离 $\le 6$ 的对必至少在 1 段完全相同） |
| **视觉特征余弦相似度** | 完整 `N x N` FP64 矩阵（~889 GiB） | **严格分块矩阵乘**（默认 `1024 x 4096` FP32 块，单块 **16 MiB**，绝不分配 `N x N`） | 块缓冲区 $\le 16$ MiB；特征矩阵 `[345K, 512]` FP32 约 674 MiB | 在 `anchor_keys = query ∪ eval` 模式下对全部 `(query ∪ eval) × all_donors` 及 `(query ∪ eval) × (query ∪ eval)` 为 **100% 精确** |

## 2. 覆盖边界与未扫描范围透明披露

- `scalability_stats` 显式记录 `allocated_full_n_by_n_matrix = false`、`max_similarity_block_mib`、`dhash_exact_recall_guaranteed = true`、`visual_cosine_scope` 与 `visual_cosine_unscanned_scope`。
- 当使用 `anchor_only_visual_scan=True`（面向 345K 供体的默认加速模式）时，报告显式标注 `donor_to_donor_visual_cosine_not_scanned_in_anchor_mode`——**绝不宣称该扫描已证明供体与供体之间不存在视觉近重复**；同时所有跨源查询/评估泄露检测（`query/eval -> donor`）仍为 100% 精确覆盖。
- 小规模测试中与全对精确比较逐边一致，无漏检。

## 3. 片段级覆盖审计与评估来源覆盖审计

- **拒绝“单片段代表全源”**：`run_source_isolation_audit()` 新增 `donor_clip_fingerprints` 参数与 `clip_coverage_audit` 字段，逐片段统计 `n_donor_clips_with_clip_level_fp`、`n_donor_clips_with_source_only_fp`、`n_donor_clips_missing_fp` 和 `n_multiclip_sources_with_partial_clip_fp`。在启用 `require_per_clip_coverage_for_multiclip=True` 或存在片段级指纹但未覆全该源全部片段时，该供体源严格标为 `UNCHECKED` 并触发 `DATA_ISOLATION_BLOCKED`。
- **评估来源覆盖审计**：新增 `eval_fingerprints` 与 `eval_states`（五态分类），启用 `require_eval_media_coverage=True` 时，缺失指纹的评估来源同样阻断为 `DATA_ISOLATION_BLOCKED`。
- **500K 可行性实测字段**：`clip_coverage_audit.can_reach_target_from_verified_donors` 客观报告仅靠已核验供体是否足够构建 500K 片段合规链；**若服务器本地外库媒体不足，系统保持真实 `DATA_ISOLATION_BLOCKED`**，绝不自行放宽冻结隔离协议（如需调整准入规则必须另行提交 Codex 审核）。
