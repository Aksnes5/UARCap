# UARCap V4.2 生成接口、实际 Token 预算与配置冻结报告

- **当前冻结状态**：**`CONFIG_FREEZE_REQUIRED`**（已识别并锁定唯一推荐主方案，但在服务器实测 `search.py` SHA256 与解码预留长度前，硬门禁拒绝启动正式先导）
- **实现模块**：`src/uarcap_v42_pilot/generator_interface.py`、`configs/generator_freeze_candidate.json`
- **本地测试状态**：`LOCAL_TEST_PASS`（`tests/test_v42_data_and_generator.py`）

## 1. 修复实际模型输入 Token 计数口径

预检 `GENERATOR_INTERFACE_REGISTRY.json`（`992a6f90`）已确认旧接口 `count_full_prompt_tokens` 存在严重偏差（把 `<VideoHere>` 当普通文本、漏计 32 个视觉投影 token，样例 `video2364`：文本串 68 vs V2 实际 99 vs V3 生产模板 100）。

新接口 `count_exact_model_input_tokens()` 严格匹配真实输入构造：

$$\text{total\_model\_input\_tokens} = 1\text{ (BOS)} + |\mathrm{tok}(p_{\text{before}})| + 32\text{ (visual Q-Former)} + |\mathrm{tok}(p_{\text{after}})|$$

- 严格保留模板尾随换行字节：本地测试分词器 `ExactNewlineAwareLocalTokenizer` 显式编码 `\n`，验证生产模板（含尾随 `\n`）与旧 V2 默认模板（无 `\n`）精确相差 `+1` token。
- 配套 `verify_model_input_length_against_embeds()` 将在服务器 GPU 验收阶段逐条断言计数结果与真实 `inputs_embeds.shape[1]` 完全一致。

## 2. 模板与解码配置差异核查及冻结裁决

| 配置项 | V3 原生产部署 (`original_paper_faithful_baseline`) | V2 Bridge (`RealEVCapGeneratorBridge`) |
|---|---|---|
| Prompt 模板文件 | `/home/bn/uarcap_original_baseline_deploy/prompts/prompt_evcap_msrvtt_detail_smallcap.txt` | `token_budget.DEFAULT_EVCAP_PROMPT_TEMPLATE` |
| 尾随换行 | **有 `\n`**（SHA256 `119769a19d782a6c...`） | 无 `\n`（SHA256 `41c1ca640f9bf7f1...`） |
| 样例 `video2364` 模型输入长度 | **100** | 99 |
| 解码引擎 | `evcap_external/search.py:beam_search` | HuggingFace `llama_model.generate` |
| Beam 宽度 / 帧数 | **`beam_width=5`, `max_num_frames=16`, `seed=42`, `autocast=True`** | `num_beams=3`, `max_new_tokens=30`, `seed=42` |

### 冻结决定

1. **唯一推荐冻结目标**：**`original_production_v3_beam5`**，严格对齐 `FROZEN_PILOT_DECISION.json` 所要求的「原模板、原完整解码、帧和精度」。
2. **明确禁止**：严禁混合两套配置，严禁将 3-beam 与 5-beam 视作等价，严禁混用含/不含尾随换行的模板。
3. **为何当前标记 `CONFIG_FREEZE_REQUIRED`**：静态预检 `992a6f90` 未导出 `/home/bn/videoufo_research/evcap_external/search.py` 的 SHA256 及其内部 `entry_length`（决定精确 `decode_reserve_tokens`）与 `stop_token` 参数，且尚未在服务器 GPU 验证 Q-Former 缓存特征与实时 16 帧 `encode_img` 路径在 `search.py` 下的数值等价性。
4. **门禁保护**：`FrozenGeneratorConfig.assert_frozen_for_pilot()` 与 `op_validate_assets()` 在未收到经服务器核验并签署的 `freeze_status == "FROZEN_VERIFIED"` 配置文件前，**硬阻断** `gpu-acceptance` 与 `run-frozen-pilot`。

## 3. 预算 $B$ 校准、统一回退与双重身份缓存

- **8 源无奖励校准**（`calibrate_budget_B_no_reward`）：对去除 128 先导源后哈希最小的 8 个合规训练来源计算原法 500K 前五真实模型输入 token 长度，取最近秩第 95 百分位（8 源即最大值），再与 `context_window - decode_reserve_tokens` 取较小值作为共同上限 $B$。
- **固定可行基线与回退**（`build_feasible_original_prompt` / `resolve_prompt_with_cap_and_fallback`）：在原排序 Top-256 中贪心纳入完整句（超限跳过、绝不截断、绝不加无义 padding）；不足 5 句时显式回退共同无检索输入（`captions=[]`）。
- **双重身份严格分离**：
  - `raw_list_identity_key`：仅哈希原始有序检索列表，用于全库 PL 概率与统计（**绝不因回退重归一**）；
  - `effective_input_identity_key`：哈希 `cache_schema_version` + `video_id` + `frame_features_sha256` + `full_model_weights_sha256` + `prompt_template_sha256` + `tokenizer_sha256` + `effective_prompt_sha256` + `precision_mode` + `decode_cfg`。
- **拒绝旧缓存**：`validate_v42_cache_record()` 遇到缺失任一身份字段的 V1/V2 旧缓存立即抛出 `INCOMPATIBLE_LEGACY_CACHE`。
