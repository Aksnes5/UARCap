# VBF-Scale 预部署验收与 Gate VBF-0 最小证伪实验/GPU 预算申请（未授权、未执行）

- 生成时间（UTC）：`2026-12-18T18:41:00Z`
- 分支 / SHA：`antigravity/uarcap-open-research-vbf-scale-20261219` / `11aea8a872ff9be73883199a1123ddbd079c908c`
- 独立工作区：`/home/bn/videoufo_research/vbf_scale_workspace/repo`
- 状态：`PREDEPLOYED_AND_ZERO_GPU_VERIFIED_AWAITING_EXPLICIT_GPU_AUTHORIZATION`（未取得独立 GPU 授权，未运行 GPU 实验）

## 1. Linux 零 GPU 验收
- 9/9 CPU 测试通过（3.81s），覆盖精确 Schur 补/次模性定理数值证明、DPP vs 成对 MMR 反例、零初始化/分块一致性/梯度、VBF-Decode 反例/EOS 保护、AUROC 精确性、真实 Llama+Vicuna tokenizer eager/sdpa 束搜索、封存视频拒绝/源泄漏拦截/分离账本/中epoch续跑、受控 CPU 扩库压力（明确非真实 GPU CIDEr）。
- `verify-protocol`：`PROTOCOL_VERIFIED`，SR-Net 可训练参数 32,775，U-VBF cache `u_vbf_cache_v1` / salt `vbf_scale_u_vbf_eos_calibrated_v1_20261219`，冻结 7B LLM backward 严格为 0。
- 真实资产与生产 beam 接口（零 GPU CPU 加载，11.0s）：真实 EVCap + Vicuna-7B-v1.3 加载成功，tokenizer `LlamaTokenizer` vocab=32000；checkpoint SHA 与 model file SHA 均匹配；返回真实生产 `search.beam_search`（module=`search`），签名默认 `max_len=32`, `beam_width=5`, `end_of_sentences=['\n','.',' .']`；Q-Former/EVCap/PTB/local vicuna/prompt 路径均存在。
- **明确声明**：`9 passed` 中真实 Llama 测试为小型本地 Llama 架构 + 真实 Vicuna tokenizer；真实服务器 EVCap/Vicuna 仅完成零 GPU 加载/接口核验，未做真实 GPU CIDEr 实验；受控 CPU 扩库结果不是 GPU 字幕性能结论。

## 2. 方法核验要点
- 视觉贝叶斯因子：`VBF_t(w)=ell_(v,empty)-ell_(mean_v,empty)`，`g_vis=sigmoid((VBF-tau)/kappa)`；视觉先验均值严格来自 train_512，避免 OOD 零/噪声图像；反例测试证明不误杀稀有实体且抑制套话，EOS 锁死。
- 终止符约束：`w in {newline,</s>}` 时 `tilde_Delta <= -delta_eos`（`eos_max_drop` 默认 0）；真实 eager/sdpa 测试通过，直通模式与标准5-beam逐位一致。
- 次模性成立条件：`F_theta(S)=sum r^+ + alpha_cov*Phi_cov(加权设施选址) + alpha_dpp/2*logdet(I+eps^-1 E_S E_S^T)`，要求模项非负、覆盖权重/效用非负、核正定、系数为正；定理1数值验证与 Schur 补精确性通过。该保证针对固定候选集上最大化；不宣称对任意查询/候选集合动态变化或生成器联合过程成立。
- 来源隔离：train_512 训练与视觉均值；dev 源级不交；封存 video IDs >=7010 由 `assert_not_sealed_video_ids` 硬拒绝；测试覆盖封存拒绝与源泄漏拦截。
- 真实 GPU 成本：文档预计 Gate VBF-0 **约 15 分钟**；本次申请硬墙钟上限 **30 分钟（1,800s）** 作为 2× 安全余量；beam5≤128、U-IDF=0、LLM backward=0、Retriever backward=0、显存≤42 GiB。预计值与申请上限的区别已明确写入请求。

## 3. Gate VBF-0 最小证伪实验（未授权、未执行）
- 范围：真实冻结 EVCap+Vicuna-7B，dev_64（dev_256 源隔离子集，绝不碰封存测试），VideoUFO FULL k=7 检索字幕，严格 train_512 视觉均值；64 视频 token 级 VBF AUROC、zero-training VBF-Decode 与标准 5-beam 配对 CIDEr、零参考词侵入率、平均词长。
- 硬放弃门禁：若 `VBF token AUROC < 0.65` 且 `VBF-Decode CIDEr Δ <= 0.0` 且未降低零参考词侵入，立即否决 VBF-Decode，仅保留纯检索端 SR-Net 研究；阶段1前置为 AUROC≥0.70 或 dev_64 配对 CIDEr +0.30 以上。
- 待授权后输入：probe manifest（train_vids_for_mean_visual + 64 dev probe_items 的检索字幕/引用）、references、Q-Former 缓存；未授权前不生成/不运行 GPU。
- 不抢占 V4.2 或已授权统一方案；必须等 GPU 空闲、gpu.lock 可用且获得独立 GPU 授权；保持 168h 总窗口截止 `2026-12-25T13:39:52Z`。

## 4. 证据
- `VBF_VERIFY_PROTOCOL.json`、`VBF_REAL_ASSET_AND_BEAM_INTERFACE_CHECK.json`、`pytest_vbf_full.log`、`GATE_VBF0_FALSIFICATION_AND_GPU_BUDGET_REQUEST.json`（均在本目录及 `vbf_scale_workspace/logs`）。
