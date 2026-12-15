# X-CLIP 真实服务器架构核查（静态只读）

- 源码目录：`/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/EvcapProject/X-CLIP`
- 权重：`/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/EvcapProject/X-CLIP/modelpth/k600_16_16.pth`，779893259 bytes，SHA256 `0025fe390df1f9b3262717c32d9134e828db53418abc097d1b73b378bfd6154c`
- `k600_16_16.pth` 为 `torch.load(..., map_location='cpu')['model']`，共 443 个 state_dict 键；顶层键 `['model']`。
- 在 CPU-only 下实际调用 `xclip.build_model(sd, T=16, droppath=0.0, use_checkpoint=False, prompts_alpha=0.1, prompts_layers=2, use_cache=True, mit_layers=1, text_batch_size=0)` 的日志：`load pretrained CLIP: <All keys matched successfully>`（194933249 参数；未加载到 GPU、未反传）。
- `mit.positional_embedding` 形状 `[1, 16, 512]` ⇒ **T=16**；`text_projection` `[512, 512]`；`visual.positional_embedding` `[197, 768]`。

## 提示模块 `prompts_generator`（真实源码 `models/prompt.py`）

- 类：`VideoSpecificPrompt(layers=prompts_layers, embed_dim=512, alpha=prompts_alpha)`；生产调用 `prompts_layers=2`、`prompts_alpha=0.1`。
- `decoder` 长度：**2** 层 `PromptGeneratorLayer`。
- 最后一层模块路径：`prompts_generator.decoder[-1].cross_attn`；类名 **MulitHeadAttention**（源码拼写为 `MulitHeadAttention`，不是 `MultiHeadAttention`；理论设计中的 `prompts_generator.decoder[-1].cross_attn.v_proj` 与真实源码**一致**）。
- 子模块：`v_proj = nn.Linear(512, 512, bias=False)`，weight 形状 **[512, 512]**，bias=False；`q_proj` `[512, 512]`、`k_proj` `[512, 512]`、`proj` `[512, 512]`（bias=True）。
- 头数 **8**，每头宽 **64**，attention scale **0.125**（`head_dim**-0.5 = 0.125`）。
- 前向（`MulitHeadAttention.forward`，`prompt.py:26-40`）：
  1. `q = q_proj(q).reshape(B,N,8,64).permute(0,2,1,3)`，`k/v` 对 `visual` 同样投影；`q@k^T * 0.125`，`softmax(dim=-1)`，`Dropout(0)`，`attn@v`，transpose/reshape 回 `[B,N,512]`，再 `proj` Linear（bias 有）+ `proj_drop(Dropout(0))`。
  2. `PromptGeneratorLayer.forward`（`prompt.py:65-69`）：`q = self.norm1(x)`，`x = x + cross_attn(q, visual, visual)`，`x = x + dropout(mlp(norm3(x)))`（MLP: Linear 512→2048, QuickGELU, Dropout0, Linear 2048→512）。
  3. `VideoSpecificPrompt.forward`（`prompt.py:91-96`）：`visual = self.norm(visual)`（LayerNorm 512，仅一次）；2 层 decoder 后返回 **`self.alpha * text`**；`alpha` 为参数 shape `[512]`，checkpoint 加载值范围 `[0.10247242, 0.22958724]`。
  4. `XCLIP.forward`（`xclip_all.py:142-182`）：`text_features = encode_text(text)`，`text_features + prompts_generator(text_features, img_features)` 后 L2 归一化；`logits = einops("bd,bkd->bk", video_features_normalized, logit_scale * text_conditioned_normalized)`；Q 特征 `video_features / norm` 来自 MIT。
  5. `video_features, img_features = encode_video(image)`（`xclip_all.py:107-120`）：16 帧（或 T 帧）拼接进入 `CrossFrameCommunicationTransformer`；视觉特征经 `prompts_visual_ln` LayerNorm + `prompts_visual_proj` 投影；`img_features` reshape 为 `[B,T,196,512]`；`XCLIP.forward` 评分前对帧轴做 `.mean(dim=1)` 得 `[B,196,512]`；查询侧提取脚本采用同一 `im.mean(dim=1)` 保存 I。`prompts_generator` 内部再做一次 `VideoSpecificPrompt.norm`。

## 梯度/缓存阻断点（静态核查）

- `prompt.py`/`xclip_all.py` 的 `encode_text`、`encode_video`、`prompts_generator` **自身没有 no_grad 或 detach**，可按需保留计算图。
- 但 `xclip_all.py:122-140` 的 `cache_text`/`cache_text_list` 显式 `with torch.no_grad()`，并且 `XCLIP.forward` 在 `use_cache=True, text_batch_size=0` 时调用 `cache_text`（还会 `self.eval()`/`self.train()` 切换）；直接走 `forward` 或复用该缓存会切断/污染梯度。
- 生产检索调用全部在 `torch.no_grad(), torch.cuda.amp.autocast()` 中：`retrieval_nested_fixed.py:369-379`、`eval_adapter.py:856-878`（`ServerXClipSpanScorer._encode_texts_cached` 还 `.detach().half()` 缓存在 CPU/GPU）、`make_external_retrieval_test.py:96-105` 及同类脚本。V4.2 需另写可微入口，不能直接复用上述 no_grad 块。

## 行间交互与分块等价性

- `prompts_generator` 内注意力 shape：`q` 来自文本行 `[B,N,512]`，`k,v` 来自视觉 `[B,M=196,512]`，逻辑 `[B,N,M]`；不存在文本行与文本行之间的 attention 或 LayerNorm 统计（LayerNorm 按最后维逐行）。文本行独立，纯函数下按行任意分块在数学上等价。
- 但 FP16/autocast、`bmm`/矩阵乘结合顺序、softmax 实现、近 tie、dropout（eval=0）、不同 batch 形状仍可造成数值差异；`fp16_near_tie_adjacent_pairs` 在历史检索回执中非零（每 scale 数千对）。**分块等价性/阈值误差必须由真实 GPU FP32 参考验收，标记 GPU_ACCEPTANCE_REQUIRED。**

## 低秩最后层视觉值投影可行性（设计映射）

- 实际可训练位置真实存在：`model.prompts_generator.decoder[-1].cross_attn.v_proj.weight`，形状 `[out_features=512, in_features=512]`，无 bias。
- PyTorch 线性语义：`v_out = M_norm @ W^T`（`M_norm = prompts_generator.norm(visual)` 的 `[196,512]`）。设计 `W = W_0 + U V^T`（`U,V ∈ R^{512×8}`）对应 ΔW = U V^T，按输出通道分 8 头 `U_h ∈ R^{64×8}`，`W_h = W0_h + U_h V^T`；`A_h (M_norm W_h^T) = A_h M_norm W0_h^T + (A_h M_norm V) U_h^T`。每个文本行 `C_h = A_h M_norm V` 为 8 个标量，8 头合计 8×8=64 个数/文本（与设计一致）。
- 实际最后一层顺序比设计抽象多出 MLP/alpha/外层文本残差：`x_res = x + cross_attn(norm1(x))` → `x_out = x_res + mlp(norm3(x_res))` → `prompt_out = alpha * x_out` → `text_cond = x_original + prompt_out` → L2 normalize。因此缓存 `h0` 必须定义为进入 MLP 前的 `x_res` 基线（含 `proj` bias），低秩 Δ 只经 `proj` 线性进入 `x_res` 后仍须执行 MLP、alpha、外层残差和归一化；若缓存完整层输出会漏掉 MLP 的非线性路径，**必须按实际源码重建前向验证（GPU_ACCEPTANCE_REQUIRED）**。
- `U=0` 时 ΔW=0，前向严格零增量；`∂/∂V` 在 `U=0` 为零、`∂/∂U` 非零（经 `C_h` 或 `A_h M_norm`），与设计约束一致。实际 no_grad/缓存会阻断；需新可微 wrapper（见 `ANTIGRAVITY_INTERFACE_HANDOFF.md`）。

## 文件哈希（源码/权重）

- `models/xclip_all.py`: `a0615aa0d6d36d9126d1125c495b07f116ebe637f57ccc99421c90ffcb5f948c` (10881 bytes)
- `models/prompt.py`: `d22cd1773d5a914c285976bf8474059d9ed5fe762baaa95689304a9e7e928b29` (3086 bytes)
- `models/mit.py`: `037b8b7576bbb2d0875470b9b7c7336e91b5494b5e81a3931c0bf6221cf89948` (2194 bytes)
- `models/cct.py`: `ad9b646099c3e3ead02aaad9f7165e58432d1accc467c245b27dbbb1964dcc8d` (5024 bytes)
- `clip/model.py`: `e5481dfd1900f5372e52eb2858237a8203f50163d674df4b65ea1924cabcec7d` (9190 bytes)
- `clip/clip.py`: `61c25bdf7fcb6e54296687a00314f79dd0d8954c33547627a5f14ddb851d0975` (7786 bytes)
- `clip/simple_tokenizer.py`: `d1b09f10ed3d1e2c343619cb98cbfacb92363dd8607526a43aa7fe2d60d15bad` (4632 bytes)
- `k600_16_16.pth`: `0025fe390df1f9b3262717c32d9134e828db53418abc097d1b73b378bfd6154c` (779893259 bytes)
- Prompt submodule strict load: `{'ok': True, 'error': None}`；checkpoint 中 prompts_generator 键 29 个，全部键名/形状与运行时模块一致。
