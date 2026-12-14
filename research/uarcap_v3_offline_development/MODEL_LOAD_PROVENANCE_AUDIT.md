# EVCap 模型真实加载与 `n_missing_keys=1112` 溯源审计报告（第 4.1 节）

## 1. 服务器实测事实（96 份运行回执 100% 一致）

来自 `bn/uarcap-v3-production-readonly-audit-20261213` @ `5b72050`（`RUNTIME_IDENTITY_AUDIT.json`）：
- `checkpoint_sha256`：`0bb883f88db8a9292e27e19e000a7cd06b37d9fabc728d65568e2d19d851673e`（96/96 完全一致）
- `prompt_sha256`：`119769a19d782a6c61394c013e5d38a815fe3e9a8ca3baae87698f2c819ae4dc`（95 组正 k），`cd1779aa6ea82237c52d0f96299bf773fec3b3d58032c31758cd6419cd140ea6`（1 组 k=0）
- `n_missing_keys`：`1112`（96/96 完全一致）
- `n_unexpected_keys`：`0`（96/96 完全一致）
- `missing_keys_sample` 前 20 项全部为 `visual_encoder.*`（`cls_token`, `pos_embed`, `patch_embed`, `blocks.0.*`, `blocks.1.*`）

## 2. 源码级根因证伪“模型损坏”假设

直接核查原论文训练保存代码 `evcap_external/train_evcap_fix_video_llama_xclip_msrvtt_fusion_gate_prompt5.py` 第 40–53 行：
```python
param_grad_dic = {k: v.requires_grad for (k, v) in model_no_ddp.named_parameters()}
state_dict = model_no_ddp.state_dict()
for k in list(state_dict.keys()):
    if k in param_grad_dic.keys() and not param_grad_dic[k]:
        del state_dict[k]
```
原论文训练脚本**有意在 `torch.save()` 前删掉了所有 `requires_grad=False` 的冻结参数**！因此微调权重 `.pt` 本身就是**部分参数增量 Checkpoint**（仅存可训练投影层与查询向量），而在推理实例化 `EVCap.__init__` 时，五大子模块已先由各自上游预训练权重完成初始化，随后再用 `load_state_dict(..., strict=False)` 覆盖任务微调参数。

## 3. 1,112 项 Missing Keys 五类分组模型（已内置确定性 CPU 认证工具）

| 分组 | 参数前缀 | 真实初始化来源 | 是否属于有意省略 |
|---|---|---|---|
| 1. 冻结视觉编码器 | `visual_encoder.*`, `ln_vision.*` | EVA-CLIP-G 预训练权重 | **是（有意省略）** |
| 2. 冻结 BLIP-2 Q-Former | `Qformer.*` | `blip2_pretrained_flant5xxl.pth` | **是（有意省略）** |
| 3. 冻结大语言模型 | `llama_model.*` | 本地 `vicuna-7b-v1.3` | **是（有意省略）** |
| 4. 冻结 Video Q-Former | `video_Qformer.*` | `download/videollama/baseline_2_7B_Pretrained.pth` | **是（有意省略）** |
| 5. 任务微调可训练键 / 未知键 | `llama_proj.*`, `query_tokens`, `video_query_tokens`, `video_frame_position_embedding.weight` 等 | 必须由任务 `.pt` 加载 | **否（若缺失即严重缺陷）** |

**离线与服务器闭环**：
- 不能仅凭 `1112` 这个数字断言模型损坏，也不能仅凭前 20 项抽样就假设剩余 1,092 项里绝对没有可训练键缺失。
- 已在 [export_minimal_per_video_diagnostics.py](../uarcap_v3_zero_token_server_audit/export_minimal_per_video_diagnostics.py) 实现 `summarize_missing_keys(...)` 五类分组器（CPU 单元测试已通过）；服务器只需在纯 CPU 上读取一次完整 `missing_keys` 列表即可给出 `critical_trainable_missing_count == 0` 的 100% 确定性证明。
