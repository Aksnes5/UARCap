# S01 视频输入读取风险根因分析与影响分级（只读核查包）

## 1. 问题摘要与独立复现结论

- **冻结源码定位**：`29ec97deb49b3c355c80f11ad2577b68957b7358`
  - `evcap_external/dataset/msrvtt/vision_language_tsv.py`（LF SHA-256：`846d53c08867db4a78a9ce9f1e9264ae599d5ac6d6c7e8db53274417fa19ead4`）
  - `evcap_external/dataset/msrvtt/vl_dataloader.py`（L10, L20, L31：`VisionLanguageTSVYamlDataset`）
  - `research/uarcap_query_guided_selection/src/uarcap_qfes/eval_adapter.py`（L1446–1450 Text-only 入口、L1547–1630 Fusion/MSVD 入口，均以 `max_num_frames=16` 调用 `make_data_loader`）
- **独立复现状态**：**已在真实冻结 `29ec97d` 读取器上 100% 复现 Codex 反例**（直接复用 Codex `frame_probe.py` 并在 `FRAME_INVENTORY_TESTS.py` 中纳入回归测试）：
  - 输入 `16` 张不同有效帧 → 进入视频分支（`is_video=True`），保留全部 `16` 个不同帧，输出 `(16, 3, H, W)`。
  - 输入 `15` 张不同有效帧 → **静默落入单图分支（`is_video=False`）**，仅解码最后一帧（第 15 帧），再由 `apply_augmentations` 复制 16 次，输出仍为 `(16, 3, H, W)`，仅 `1` 个不同帧，**无任何报错或告警**。
  - 输入 `8` 张或 `1` 张有效帧 → 同样静默退化为单图复制 16 份。

## 2. 精确代码根因（四层叠加缺陷）

1. **列宽阈值静默分流（`get_visual_data`, L309–321）**：
   - 仅当 `row[0] == row[-1]` 进入在线解码分支；仅当 `len(row) >= self.decoder_num_frames + 2`（16 帧即 `>= 18` 列）进入预提取多帧分支 `get_frames_from_tsv(row[2:])`。
   - 凡 `2 <= len(row) < 18`（如缺帧视频行 0/1/8/15 帧）均无条件落入 `else: return self.get_image(row[-1]), False` 单图分支，导致 `get_frames_from_tsv` 内部的帧数检查（L268）完全成为死代码。
2. **单图静默复制掩盖形状异常（`apply_augmentations`, L239–247）**：
   - 当 `num_of_frames == 1` 时，将 `frames[0]` 复制 `decoder_num_frames=16` 份，最终输出张量维度与正常视频完全一致。
3. **帧解码失败静默填全零黑帧（`get_frames_from_tsv`, L284–286）**：
   - 即使在 16 帧正常视频分支内，单帧损坏或空字段也仅 `print` 并以全零数组替代，不中断评测也不计入回执。
4. **下游无路由可观测性（`__getitem__`, L346–353）**：
   - `is_video` 布尔值被直接丢弃，模型推理与 `RUN_RECEIPT` 中无法事后区分哪些视频走了多帧分支、哪些走了单图分支。

## 3. 生产数据现状与 A / B / C / D 影响分级

> **当前线上实际触发率：`UNKNOWN`（尚未访问 Ubuntu A6000 生产 TSV）**。
> 严禁仅凭合成反例要求重跑已完成的全量 130.839 GPU 小时实验，也严禁在未核查真实 TSV 前假设全量输入无问题。

| 分级 | 生产实测判据 | 对已完成 130.839h（94 组正式评估）的处置原则 |
|---|---|---|
| **情形 A** | 生产 `test_16frames.yaml`（及 `msvd_test_yaml`）所有视频行均满足 `>= 18` 非空列、ID 对齐、无损坏行 | **无需重跑**已有 130.839h GPU 结果；保存只读回执作为输入完整性证据。 |
| **情形 B** | 存在少量短行或异常行，但线上实际部署代码或 YAML 路径是否触发单图分支尚待确认 | 先核对部署目录 `vision_language_tsv.py` SHA-256 与 YAML 布局，再对异常行执行 `--decode-mode anomalies` 定性。 |
| **情形 C** | 实测确认**少量**正式视频行触发单图退化（例如 `<= 2%`） | 按 `AFFECTED_TASK_MAPPING.json` 锁定受影响视频 ID 与依赖任务，评估“受影响子集影响度敏感性分析”或有限范围审批重推，不盲目推翻未受影响任务。 |
| **情形 D** | 实测确认**大量**正式视频行存在系统性缺帧/单图退化（`> 2%`） | 立即暂停后续结论汇总，向导师/协议审批方提交完整诊断证据，制定经批准的修复与受控重推计划。 |

## 4. 候选修复与验证隔离原则

- 独立候选读取器位于同目录 `candidate_video_reader.py`，对应最小补丁见 `FRAME_READER_FIX.diff`。
- **绝对禁止自动部署到生产运行目录**；生产环境仅在完成只读核查（`PRODUCTION_READONLY_CHECK.sh`）并获得明确协议批准后方可决定是否切换。
- 候选读取器在 `input_modality="video"` 下默认对短行（0/1/8/15 帧）抛出 `VideoFrameContractError`；显式单图模式（`input_modality="image"`）保持兼容；静态视频（16 张相同有效帧）绝不被误判为损坏。
