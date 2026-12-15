# UARCap V4.2 数据来源隔离与合规嵌套链实现说明

- **实现模块**：`src/uarcap_v42_pilot/data_isolation.py`、`src/uarcap_v42_pilot/cohort_chain.py`
- **当前状态**：
  - 已完成开发：`IMPLEMENTED_LOCAL`
  - 已通过本地测试：`LOCAL_TEST_PASS`（见 `tests/test_v42_data_and_generator.py`）
  - 需要服务器实际数据：`SERVER_DATA_REQUIRED`（真实 1.2GB `VideoUFO.csv`、本地视频媒体清查与近重复指纹图）
  - 尚未解决的阻塞：`DATA_ISOLATION_BLOCKED`（外库媒体近重复图尚未在服务器建成）

## 1. 五态来源与近重复分类协议

`run_source_isolation_audit()` 对每一条查询视频与外库供体片段严格区分以下五态，**绝不将 `UNCHECKED` 等同于 `CHECKED_NO_MATCH`**：

1. `KNOWN_SAME_SOURCE`：与查询/校准/评估来源规范键相同，或处于同一已知同源连通分量。
2. `KNOWN_NEAR_DUPLICATE`：虽不同 YouTube ID，但通过内容 SHA256、64-bit 感知 `dHash` 或视觉特征余弦相似度与禁用来源连通（支持多跳传递闭合）。
3. `CHECKED_NO_MATCH`：来源键有效且具备已核验媒体/视觉指纹，确认与全部禁用分量无匹配。
4. `UNCHECKED`：缺少已核验媒体/视觉指纹。只要 `require_donor_media_coverage=True` 且存在任意 `UNCHECKED` 查询或供体，审计直接输出 **`DATA_ISOLATION_BLOCKED`**，绝不回退为仅靠 YouTube ID 匹配。
5. `UNKNOWN_SOURCE`：缺失、空值或不符合 `^[A-Za-z0-9_-]{11}\.\d+$` 规范的来源/片段，强制隔离排除。

## 2. 外库媒体缺失时的安全阻塞机制

- **规划先行**：`plan_media_fingerprint_scan()` 在扫描前先统计本地真实存在的媒体文件数、缺失数、总磁盘字节数及预估 CPU 秒数，硬编码 `auto_download_permitted = False`（绝不自动下载 VideoUFO，绝不无条件解码 109 万视频）。
- **分块可续跑**：`run_chunked_media_content_hasher()` 支持按 `chunk_size` 与 `max_items_this_run` 限流、原子写盘断点续跑。
- **门禁硬阻断**：当本地缺少外库媒体或未完成视觉近重复核查时，`receipt_isolation_audit.json` 输出 `DATA_ISOLATION_BLOCKED`，导致：
  - `build_frozen_pilot_cohort()` 拒绝将预检中的 136 候选升级为正式冻结名单；
  - `build_compliant_nested_chain()` 拒绝构建正式 `100K -> 500K` 链；
  - CLI `build-cohort-chain` / `validate-assets` / `gpu-acceptance` / `run-frozen-pilot` 全部退出阻断。

## 3. 正式 128+8 队列与 `100K -> 500K` 嵌套链实现

- **128+8 队列（`build_frozen_pilot_cohort`）**：
  - 对官方 `train_512` 在合并 URL、片段及近重复连通分量后的独立分量按 `SHA256('V4|' + canonical_component_key)` 升序排列；
  - 前 128 个分量作为 `pilot_128`，随后 8 个合规训练分量作为 `calibration_8`，每分量取 `SHA256(video_id)` 最小者；冻结后不补人。
- **合规嵌套供体链（`build_compliant_nested_chain`）**：
  - 仅接纳 `ISOLATION_VERIFIED` 后的 `compliant_donor_sources`，排除全部查询/评估/未知/近重复/关联 `clip_ids`；
  - 严格按 `SHA256('42-A|' + canonical_donor_source)` 升序整源累加（绝不混用旧 V3 `chain_D/E`），分别在首次达到 `>= 100,000` 与 `>= 500,000` 片段时落盘 `100K` 与 `500K`；
  - 按成员归并同文，保留全部 `member_clip_ids` 与 `member_sources`，验证同文 `E` 向量等价性、严格包含嵌套 (`100K ⊂ 500K`) 及旧项相对次序不变。
