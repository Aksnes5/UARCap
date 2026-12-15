# UARCap V4.2 服务器静态资产与开发接口交接（ANTIGRAVITY）

状态：**STATIC_PREFLIGHT_BLOCKED**（核心模型/特征资产存在且静态核验；强制源隔离资产与 GPU 验收尚未完成，见 `MISSING_ASSETS_AND_BLOCKERS.json` / `GPU_ACCEPTANCE_PENDING.json`）。本轮 GPU 工时 **0**，未修改生产代码/旧 V3/缓存/锁。

## 1. 运行环境（服务器真实）
- Python：`/home/bn/uarcap_v3_runtime/venv_preflight/bin/python`（CPython 3.10.8，torch 2.2.0+cu121，transformers 4.46.0，timm 1.0.3）；实际运行 GPU：单卡 NVIDIA RTX A6000（本任务未使用）。
- X-CLIP 源码：`/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/EvcapProject/X-CLIP`；权重 `modelpth/k600_16_16.pth` SHA256 `0025fe390df1f9b3262717c32d9134e828db53418abc097d1b73b378bfd6154c`。
- EVCap：`/home/bn/videoufo_research/evcap_external`，model `models/old/evcap_fix_video_llama_xclip_msrvtt_smallcap_quality.py`，checkpoint `/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/lj/EVCapCode/outputs/old/train_evcap_msrvtt_quality/train_evcap_top7_bs1_prompt.pt` SHA256 `0bb883f88db8a9292e27e19e000a7cd06b37d9fabc728d65568e2d19d851673e`；Vicuna `/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/models/vicuna-7b-v1.3`；prompt file `/home/bn/uarcap_original_baseline_deploy/prompts/prompt_evcap_msrvtt_detail_smallcap.txt`；scorer `/home/bn/uarcap_original_baseline_deploy/evaluation`。
- 运行代码基线：`721cd5ac943dd047f5c77bf642afdedcb7b64fe5`（V2 workspace）与旧 V3 repo `/home/bn/UARCap_v3_repo`；只读证据不修改。

## 2. X-CLIP 真实接口（必须按源码，而非理论简化）

加载生产命令（CPU 元数据审计已通过：`All keys matched successfully`，194933249 参数）：
```python
import sys, os, torch
XCLIP = "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/EvcapProject/X-CLIP"
sys.path.insert(0, XCLIP); os.chdir(XCLIP)
import clip
from models import xclip_all as xclip
sd = torch.load(os.path.join(XCLIP, "modelpth/k600_16_16.pth"), map_location="cpu")["model"]
model = xclip.build_model(
    sd, T=16, droppath=0.0, use_checkpoint=False, logger=logger,
    prompts_alpha=0.1, prompts_layers=2, use_cache=True,
    mit_layers=1, text_batch_size=0,
)  # 生产下游 .to(device).eval()
```
关键真实结构：
- `model.prompts_generator` = `VideoSpecificPrompt(layers=2, embed_dim=512, alpha=0.1)`；`decoder` 2 层 `PromptGeneratorLayer`。
- 最后层交叉注意力：`model.prompts_generator.decoder[-1].cross_attn` 类 **`MulitHeadAttention`**（源码拼写）；`v_proj = nn.Linear(512,512,bias=False)`，权重 `[512,512]`；`q_proj/k_proj` 同形无 bias；`proj` `[512,512]` 有 bias；8 头，每头 64，scale=0.125。
- `prompts_generator.forward(text, visual)`：先 `visual = self.norm(visual)`（LayerNorm 512），两层 `layer(text, visual)`，返回 `alpha * text`（alpha 从 checkpoint 加载，范围 `[0.102472,0.229587]`）。
- `PromptGeneratorLayer.forward`：`q=norm1(x)`；`x=x+cross_attn(q,visual,visual)`；`x=x+dropout(mlp(norm3(x)))`（MLP Linear512→2048, QuickGELU, Dropout0, Linear2048→512）。
- `XCLIP.forward`：`img_features = encode_video(image).img_features.mean(dim=1)`（`[B,196,512]`，帧轴 temporal mean）；`text_features = encode_text(text)`；`text_features = text_features + prompts_generator(text_features, img_features)`；再 L2 normalize；`logits = (video_features/norm) · (logit_scale * text_cond/norm)`。`encode_text` 返回 `eos @ text_projection`（未归一化）。`encode_video` 返回 `video_features`（MIT 后）与 `img_features` `[B,T,196,512]`（经 `prompts_visual_ln` + `prompts_visual_proj`）。
- 文本行独立性：`cross_attn` 的 `q` 来自文本行 `[B,N,512]`，`k/v` 来自视觉 `[B,196,512]`，无文本行间 attention/LayerNorm 统计；按文本行分块数学等价，但 FP16/autocast 数值差异需 GPU 验收。
- **禁止复用** `xclip_all.py:122-140` 的 `cache_text`/`cache_text_list`（内部 `torch.no_grad()`，`forward` 的 `use_cache=True` 会走它）；生产 `retrieval_nested_fixed.py:369-379`、`eval_adapter.py:856-878`、`make_external_retrieval_test.py:96-105` 都在 `torch.no_grad()` + autocast 内调用。

## 3. 特征与数据接口（已静态核验）

- **q**: `/home/bn/videoufo_research/next_method_runs/run_20261214/assets/msrvtt_train_split1683_xclip_faithful_v2_video_fp16.npy`，`[1683,512]` fp16，sha256 `cf3f8da993bf004f4049687d61ac07f64a0f6bc31bcb1a7bb149027a12d1a957`；ids 顺序文件 `/home/bn/videoufo_research/next_method_runs/run_20261214/assets/msrvtt_train_split1683_xclip_faithful_v2_ids.txt`；来源映射用 `SOURCE_SPLIT_MANIFEST.json` 的 `video_to_cluster`；train_512 覆盖 709/709；0 非有限行、0 全零行；行范数 11.96–34.51（均值 19.07）。
- **I**: `/home/bn/videoufo_research/next_method_runs/run_20261214/assets/msrvtt_train_split1683_xclip_faithful_v2_imgfeat_fp16.npy`，`[1683,196,512]` fp16，sha256 `56f088e19b62a876277698d9ca94475ab3c82e9a062f2d8eddd0357b383f00d6`；与 q 同视频 ID 同序；是 `encode_video` 输出 `img_features [N,T,196,512]` 的 **帧轴均值** `mean(dim=1)`（之后 `VideoSpecificPrompt.norm` 之前）；不是生成侧 `[16,32,768]` Q-Former 特征。0 非有限/全零行；均值范数 127.15–312.74（均值 178.32）。
- **E**: `/home/bn/videoufo_research/embeddings/videoufo_brief_text_fp16.npy`，`[1091712,512]` fp16，sha256 `8ab1dc49204b4d378d1a1a49de65ff03f017babb15f087ac5d1c424cc25496a8`（与 manifest 记录一致）；行序 = `VideoUFO.csv` 数据行 = `videoufo_brief_ids.txt`（1,091,712，首 `---MaV1RQGE.0`，尾 `zzzAtLSCpPE.7`）；静态 `model.encode_text(tokenize(Brief Caption, context_length=77, cut=True))`（**未归一化**；抽样行范数 6.06–11.86，无零行/非有限）；视频条件提示 `prompts_generator` 之前的 E；所有 1,091,712 ID 均匹配 `^[A-Za-z0-9_-]{11}\.\d+$`，前缀来源 345,437；去重文本组 812,932，多 clip 文本组 78,869（chain_a/b/c receipts 验证完全相同文本 embedding 最大差 0）。**不可把静态 FAISS/静态 E 当最终条件化向量**。
- **生成侧缓存（V4.2 独立）**：V2 cache `/home/bn/videoufo_research/next_method_v2_runs/v2_20261215/caches/gen_cache` 23,472 JSON；V1 cache `/home/bn/videoufo_research/next_method_runs/run_20261214/caches/gen_cache` 1,949 JSON；当前键字段缺帧哈希、模板/tokenizer 哈希、完整模型权重哈希、原始列表身份/回退提示身份，V4.2 新实验必须新键。旧 U0 取证见分支 `e3173ec...`（历史资产说明）。

## 4. 全库条件检索与精确梯度接入点

生产全库条件扫描：
```python
# V3 retrieval_nested_fixed.py:277-410 run_server_xclip_nested_retrieval(...)
# 关键片段（当前在 no_grad/autocast 内）：
for st in range(0, N, chunk_size):
    xc = X[st:st+chunk_size].unsqueeze(0).expand(b, -1, -1)  # [B, chunk, 512] 静态 E
    with torch.no_grad(), torch.cuda.amp.autocast():
        tf = xc + model.prompts_generator(xc, img)             # [B, chunk, 512]
        sc = torch.bmm(qv.unsqueeze(1), F.normalize(tf.float(), dim=2).transpose(1,2)).squeeze(1)
```
（`qv` 为 `F.normalize(Q, dim=1).half()`；`img = QI[qi:qi+1]` `[1,196,512]`.）
V4.2 开发应实现（不修改生产文件）：
1. **可微前向入口**：复制/封装上述表达式，去掉 `torch.no_grad()`（PyTorch 训练模式 eval 权重冻结，但需要计算图）；构造 `xc` 为可保留梯度的静态 E 特征（可从 fp32/fp64 副本或按验收要求提升精度）。不要调用 `XCLIP.forward`（其 `cache_text` 会 no_grad/缓存）。
2. **条件表示/最后层聚合**：最小侵入做法是直接调用 `model.prompts_generator(xc, img)` 获取可微输出，或针对 `decoder[-1]` 实现显式单层前向：
   ```
   M = prompts_generator.norm(img)                  # [1,196,512]
   x = layer0(xc, M)                               # frozen decoder[0]
   q = layer1.norm1(x); qh = q_proj(q).reshape(...,8,64).permute(...)
   kh = k_proj(M)...; vh = v_proj(M)...            # 低秩 ΔW 在 v_proj 处注入
   attn = softmax(qh @ kh.transpose(-2,-1) * 0.125)
   cross = layer1.cross_attn.proj((attn @ vh).transpose(1,2).reshape(...,512))
   x_res = x + cross
   out = alpha * (x_res + layer1.mlp(layer1.norm3(x_res)))  # 注意顺序
   cond = xc + out; tf = F.normalize(cond.float(), dim=2)
   ```
   以真实前向对照为准；**特别**：`mlp` 在 cross-attn 之后、`alpha` 在层外、外层再加 `xc` 并归一化，缓存/低秩注入必须保留该顺序。
3. **低秩参数布局**：`v_proj.weight W0 [512,512]`，`ΔW = U @ V.T`，`U [512,8]` 初始 0，`V [512,8]` 列正交（seed 421220）；按输出通道切 `U_h = U[h*64:(h+1)*64]`；`M @ W^T = M @ W0^T + (M @ V) @ U.T`；每头 `C_h = A_h @ (M @ V)` `[N,8]`，8 头共 64 数/文本。`U=0` 时前向差为 0；`∂/∂V=0`、`∂/∂U` 经 `C_h` 非零。
4. **全库尾部/稀疏行 VJP**：按 `EXACT_FULL_CORPUS_GRADIENT_PLAN.md`，一次全库分块前向保存稳定 logZ/尾部矩或重放；对尾部做一次 VJP，对并集 J（≤20/4列表）重放单行/基向量 VJP；实现组合系数 `c_(π,i)` 用 FP64 logsumexp，β/c 停止梯度；不得 `detach` 梯度路径（除设计明确 stop-gradient 的系数/奖励），不得截断分母或 Top256 替代。生产 no_grad 块不可直接反传。
5. **h0/C 缓存**：h0 语义应为实际最后一层进入 MLP 前的 `x_res` 基线；C_h=A_h M V（8×8/文本合计）可缓存以省去 v_proj/attention；V 非零后 C 失效；缓存必须与直接重放做 GPU 数值等价验收。q 对照的 z 矩可在同一条件分块扫描中累计（不增加解码）；具体公式见冻结计划。
6. **单行重放**：对 `J` 行按同精度计算 `norm1/q_proj/k_proj/v_proj/proj/MLP`；`M/k/v` 可共享预计算，但需保持与分块前向相同运算序/精度。

**接口状态：GPU_ACCEPTANCE_REQUIRED**（静态确认模块、形状、权重、行独立性；实际自动微分/缓存等价/显存/时间未验证）。

## 5. EVCap 生成端接口（轻薄本必须新增/注意）

- 五条证据渲染：`uarcap_next.common.token_budget.render_evcap_prompt(captions, template)`；生产 `prompt_file` 与 `DEFAULT_EVCAP_PROMPT_TEMPLATE` 差一个尾随换行（template bytes 不一致，见 `GENERATOR_INTERFACE_REGISTRY.json`）；必须先冻结唯一模板。
- 实际模型输入序列：`RealEVCapGeneratorBridge._build_prompt_embeds`：`[BOS] + tok(p_before) + 32 个 llama_proj(video_Qformer) 视觉 token + tok(p_after)`；TF 目标追加在 `prefix_len` 之后。`token_budget.count_full_prompt_tokens` 只数渲染文本串，不含 32 视觉 token、把 `<VideoHere>` 当文本（样例 default：text-only 68 vs 实际桥接 99；production 文件模板为 100）。固定上限 B 必须用**实际模型输入 token 计数** + 冻结解码预留实现；当前无此 cap/fallback helper。
- 原始列表身份与实际回退提示身份：当前 `make_gen_cache_key` 仅含 `evidence_captions`（渲染用字幕列表）、`decode_cfg`、checkpoint sha、precision/backend。若列表被回退/不同顺序映射同一有效提示，须分别保存原始有序列表概率键与有效提示键；新键应包含 video_id、frame_features 哈希、完整加载权重哈希（含 pretrained/QFormer）、模板/tokenizer 哈希、原始列表/回退 ID、解码与精度。
- 解码配置存在两套：V2 bridge 默认 `num_beams=3,max_new_tokens=30,min_length=1,do_sample=False,repetition_penalty=1.0,length_penalty=1.0,seed=42`；V3 production `run_evcap_original_inference_loop(beam_width=5,max_num_frames=16,seed=42, search.beam_search)`；冻结协议要求原完整解码，必须在先导前冻结一个并在 GPU 验收确认。
- 评分器/IDF：官方 callable `uarcap_qfes.eval_adapter.build_official_pycocoevalcap_scorer("/home/bn/uarcap_original_baseline_deploy/evaluation")`；V2 wrapper `official_eval.invoke_official_scorer_safe`；冻结 train_512 IDF `build_frozen_cider_corpus_idf(refs, train_512_ids)`（corpus sha `ddeb92f1...`）。

## 6. 先导 128+8 来源清单

- 已按冻结规则用现有 `SOURCE_SPLIT_MANIFEST` 生成候选 128 pilot + 8 calibration（每源视频 = `SHA256(video_id)` 最小者；来源按 `SHA256('V4|'+canonical_key)` 排序；canonical_key 取 `CLUSTER::` 后的 `YT::/SRC::` 键）。全部 136 个视频均具备：train_512 membership、q/I split1683 行、Q-Former cache、原始 mp4、参考字幕、base_ext k=5；缺失 0。
- 限制：未计算 MSR-VTT/VideoUFO 媒体近重复图；VideoUFO 全库共享这 136 个查询来源前缀的 clip 为 0（精确前缀匹配），但跨源近重复、未知来源和评估来源排除清单尚未固化；8 个校准确认哈希规则在本地候选清单中按同序下一批 8 源推断，正式前须复核冻结口径。候选清单见 `PILOT_136_COHORT_CANDIDATE.json`。

## 7. 当前真实阻塞与下一步（不改生产）

必须补齐/验收（详见 `MISSING_ASSETS_AND_BLOCKERS.json`、`GPU_ACCEPTANCE_PENDING.json`）：
1. 媒体近重复图 + 对 128 查询隔离的评估/未知/跨源近重复/关联 clip_ids 排除清单；
2. 基于过滤后元数据构建并封存 V4.2 专用 100K→500K 嵌套链（不要覆盖 V3 chain_b/c）；
3. 轻薄本实现 exact token cap、原始列表/fallback 双身份、扩展缓存 key、可微全库尾部/稀疏 VJP wrapper、低秩 v_proj 注入；
4. 另获授权后做真实 GPU 验收（FP32/分块/梯度/数值容差/显存/计时/4h 预算），不得以 mock/静态推导代替。

## 8. 旧 V3 只读快照（本轮未修改）

- Worker PID：`2414430`（alive=True）；当前运行：`['p8a__msrvtt_orig__high_rel_high_red__k5']`；心跳 `2535/2990`（2026-12-15T14:41:24.690115+00:00，GPU_INFERENCE_ACTIVE）；48项授权状态：`{'PENDING': 20, 'READY': 26, 'COMPLETE_VERIFIED': 1, 'RUNNING': 1}`；DAG：`IN_PROGRESS`；RESEARCH_HOLD 存在：`False`；Watchdog：`{'utc': '2026-12-15T14:36:09.938278+00:00', 'health_status': 'ACTIVE_GPU_INFERENCE', 'recommended_action': 'HEALTHY_NO_INTERVENTION', 'worker_pid': 2414430, 'worker_alive': True, 'own_worker_verified': True, 'active_task_id': 'p8a__msrvtt_orig__high_rel_high_red__k5', 'heartbeat_samples_done': 2325}`。本轮未触碰旧 V3 DAG/缓存/Worker/Watchdog/定时器/策略/锁。
