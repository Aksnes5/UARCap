# S01 视频输入核查工具严格化加固报告（第 2.1–2.5 节）

本报告记录对 [FRAME_INVENTORY_TOOL.py](../uarcap_v3_offline_development/S01_VIDEO_INPUT_AUDIT/FRAME_INVENTORY_TOOL.py) 全部 5 项剩余验收漏洞的修复及回归测试结果。

## 1. 修复项对照

| 编号 | 原隐患 | 修复后严格契约 | 回归测试 |
|---|---|---|---|
| **2.1** | `Scenario A` 仅检查短行=0 且损坏行=0，忽略缺失/重复/未知 ID、manifest 缺失、caption 对齐、未知 YAML、解码依赖缺失、读取器未认证与扫描期间文件变更 | 新增 `evaluate_strict_gates(...)`，显式拆分 `LAYOUT_PASS` / `DECODE_PASS` / `IDENTITY_VERIFIED` / `PRODUCTION_CONTRACT_VERIFIED` / `REVIEW_REQUIRED` / `UNKNOWN`；缺任一身份或真实解码验证时严格降级为 `B_INCOMPLETE_CERTIFICATION`，绝不伪报 `A` | `test_section_2_1_strict_scenario_a_blocked_when_identity_or_decode_incomplete` |
| **2.2** | `anomalies` 模式仅解码结构异常行，正常列数损坏图可漏检；缺 Pillow 时将合法 Base64 判为有效 | 新增确定性单遍抽样模式 `--decode-mode sample`（`sample_size`, `sample_seed`）以及 `all`；`_decode_frame_field` 独立区分 `base64_ok` 与 `image_verified`，缺 Pillow 输出 `BASE64_ONLY_NOT_IMAGE_VERIFIED`；抽样输出 `DECODE_PASS_SAMPLE_ONLY`，永不冒充全量 | `test_section_2_2_sample_decode_and_pillow_missing_never_equals_image_valid` |
| **2.3** | 仅校验磁盘文件 SHA 与冻结 `29ec97d` | 新增 `inspect_four_tier_code_provenance(...)`，显式分离：（1）GitHub 冻结源码、（2）服务器磁盘源码、（3）驻留 Worker 运行代码（无实证标 `UNKNOWN_WITHOUT_LIVE_PROCESS_PROOF`，禁 attach 调试器）、（4）历史 `RUN_RECEIPT.json` 记录，明示 `can_prove_historical_loader_from_disk_alone=false` | `test_section_2_3_four_tier_code_provenance_separation` |
| **2.4** | P9 合法的 600 唯一题 -> 598 唯一视频（2 个视频被两道题合法共享）会被旧 1:1 校验误报异常 | 升级 `inspect_vidhalluc_alignment(...)` 分别验证：问题级唯一性、问题→视频多对一映射、视频级唯一 X-CLIP 覆盖、特征行序与官方 GT 答案完整性 | `test_section_2_4_p9_vidhalluc_600_questions_598_unique_videos_legitimate` |
| **2.5** | 仅靠时间戳推断历史 P5 评分策略为 A1，缺少实际 `calib_cand_*` 读取器 | 新增 `inspect_p5_historical_calibration(...)` 只读扫描真实 `calib_cand_*` 产物与校准回执，缺失时严格报 `EVIDENCE_MISSING` / `CALIB_CAND_EVIDENCE_MISSING`，绝不凭时间先后宣称已证实 | `test_section_2_5_p5_historical_calibration_audit_missing_and_coverage` |

## 2. 离线回归结果

执行 `pytest research/uarcap_v3_offline_development/S01_VIDEO_INPUT_AUDIT/FRAME_INVENTORY_TESTS.py -v`：
- **20 passed, 0 failed**（包含原 15 项 + 新增 5 项 2.1–2.5 专项测试）。
