# EVCap 推理模式（`model_eval_called=False`）与不确定性审计报告（第 4.2–4.3 节）

## 1. 原论文推理模式源码逐模块核查

直接审阅 `evcap_external/eval_evcap_fix_video_llama_xclip_msrvtt.py`（L122–167）及 `evcap_external/models/evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5.py`（L100–215）：

| 子模块 | 是否调用 `.eval()` | 是否重写 `train = disabled_train` | 含 Dropout / DropPath / BN 情况 | 当前实际状态 |
|---|---|---|---|---|
| 顶层 `EVCap` | **否**（原论文评测脚本从未调用 `model.eval()`） | 否 | — | `training=True` (`model_eval_called=False`) |
| `visual_encoder` (EVA-CLIP-G) | **是**（L103） | **是**（L104） | `drop_path_rate=0` | `training=False`（确定性） |
| `ln_vision` | **是**（L107） | **是**（L108） | LayerNorm（无训练态差异） | `training=False`（确定性） |
| `Qformer` (BLIP-2) | **是**（L127） | **是**（L128） | BERT Dropout 已关闭 | `training=False`（确定性） |
| `llama_model` (Vicuna-7B) | **否**（L164–167 仅设 `requires_grad=False`） | 否 | LLaMA-1 默认无 Dropout | `training=True`（默认无随机 Dropout） |
| **`video_Qformer` (2 层 BERT)** | **否（关键发现！L206–209 仅设 `requires_grad=False`，漏掉 `.eval()` 与 `disabled_train`！）** | **否** | **`BertConfig("bert-base-uncased")` 默认 `hidden_dropout_prob=0.1`、`attention_probs_dropout_prob=0.1`** | **`training=True`（BERT Dropout 处于激活态！）** |
| `search.beam_search` | 确定性束搜索 (`beam_width=5`, 无随机采样) | — | — | 确定性解码 |

## 2. 对 `297/300` 相同输入 vs `205/300` 相同输出的科学边界解释

- 真实服务器审计（`F4_F5_REAL_INPUT_EVIDENCE.json`）证实：`dev300` gate 与正式 `F5 k=7` 在 300 条开发集视频上有 **297/300 输入完全相同**（仅 3 条输入不同），但历史对比中只有 **205/300 生成字幕完全相同**。
- 由此可严格推出下界：**至少有 92 条输入完全相同的视频在两次运行中生成了不同字幕**。
- 源码审计给出了极强候选机制：`video_Qformer` 在 `model_eval_called=False` 下保留了 `0.1` BERT Dropout，且在两次不同长度运行（300 条 vs 2,990 条，且样本步号/顺序不同）下每个视频消费的 CUDA RNG 状态不同（这也与 SP02 分片一致性 27/30 的现象一致）。
- **科学边界**：在 A6000 上完成受控重放之前，**不得直接断言全部差异 100% 来自 Dropout**（仍需排除底层 CUDA 非确定性算子或其他隐性状态）。

## 3. 严格纪律与 30 视频最小 A6000 受控复现方案（未获授权严禁执行）

- **严禁**：直接在当前冻结正式实验中追加 `model.eval()` 后将新旧结果混入同一张对比表（会破坏与已完成的 121 组忠实原论文结果的同口径可比性）。
- **独立候选验证协议**（冻结 30 视频列表已写入 [DEV_FORMAL_INPUT_OUTPUT_ALIGNMENT.json](DEV_FORMAL_INPUT_OUTPUT_ALIGNMENT.json)，预计总计约 4.5 GPU 分钟）：
  - `Arm A`（忠实原论文 `model_eval_called=False`）：同 30 视频按不同起始偏移跑两遍；
  - `Arm B`（仅追加 `model.video_Qformer.eval()`）：同 30 视频按不同起始偏移跑两遍；
  - `Arm C`（独立候选 `model.eval()`）：同 30 视频跑两遍，严格隔离产出，绝不混入正式主表。
