# UARCap `Scale-QDPP` 生产执行链收口、理论与统计重审及 Ubuntu A6000 部署手册

> **队列安全与合规声明**：
> 1. 本交付分支严格独立，**零修改**任何已冻结的 V4.2、Fixed-V5、SC-VRR、VBF-Scale 或 PDQ-X v2.1 代码与配置。
> 2. **排队顺序严格位于已有授权服务器任务之后**：仅在 S4 `v2_1_pdqx` 完成并产出通过完整密码学封签核验的 `receipt_pdq_isolation_v2_1_pdqx.json`（及 `pdq_isolation_closure_full.json`），且现有授权 V4.2 / SC-VRR 队列空闲并另行签发独立 GPU 授权令牌后，方可启动 Stage Q1 / Q2。
> 3. 全程维持**零新增人工标注、零人工仲裁、训练/OOF/开发期严禁接触封存测试集 `ID >= 7010`**、`physical_llm_backward_steps == 0`、`peak_cuda_vram_gib <= 42.0 GiB`。

---

## 一、相对 `4f3d6b31` 完成的 8 项核心收口与科学修订

| 编号 | 审查发现的缺陷 / 科学问题 | 本轮收口修复与代码落点 |
|---|---|---|
| **1** | 原版 `server_runner.py` 依赖外部回调 lambda，CLI 无 `run-stage-q1` / `run-stage-q2` | 新增 [`ProductionEVCapDecodeEngine`](src/uarcap_scale_qdpp/server_runner.py) 直接接通 `load_real_evcap_and_vicuna`、`EVCapPromptBuilder`、官方 Java PTB CIDEr（`require_official_ptb=True`，`train_512` 冻结 DF）、Q-Former `[16,32,768]` 投影、真实 Vicuna 分词长度与 7 轴 `PersistentBeam5GenerationCache`（与 `SC-VRR` 缓存完全互通）；CLI 新增 `run-stage-q1` / `run-stage-q2` / `create-auth-template` / `audit-proxy-statistics` / 完整 `server-preflight`。 |
| **2** | 实际默认评估 7 臂（且含视觉方面时训练为 8 组）与预算按 6 臂 / 7 组核算不一致，且遗漏检索/建池/OOF/适配器余量 | 建立单一事实源 [`DEFAULT_STAGE_Q1_EVAL_ARMS`](src/uarcap_scale_qdpp/server_runner.py)（9 臂）与 [`DEFAULT_STAGE_Q2_PER_SCALE_ARMS`](src/uarcap_scale_qdpp/server_runner.py)（4 尺度 × 8 臂），与 [`FROZEN_SCALE_QDPP_PROTOCOL.json`](configs/FROZEN_SCALE_QDPP_PROTOCOL.json) 及 [`estimate_a6000_budget_plan`](src/uarcap_scale_qdpp/server_runner.py) 1:1 强绑定并在 `verify-math` 与 `pytest` 中逐项校验。明确区分 `oof_eval_mode="cached_slate_rerank"`（0 额外解码）与 `"live_decode"`（显式计入预算）。 |
| **3** | 小库候选缺失时静默退化为 `large_raw`（`len(sm_idx)==0 -> None`），破坏跨规模对照 | 新增 [`IndependentNestedPoolBuilder`](src/uarcap_scale_qdpp/nested_pool_builder.py) 与 [`select_independent_small_top_k`](src/uarcap_scale_qdpp/set_dpo_trainer.py)：在严格嵌套子集 `C_small ⊂ C_large` 上**独立执行小库分块 Top-24 检索**；任意环节若小库有效非自源候选 `< 5` 立即抛出 `INSUFFICIENT_INDEPENDENT_SMALL_CANDIDATES` 硬失败，绝不回退至大库！同时将真实服务器 X-CLIP `I [196, 512]`（14×14 空间块）诚实池化为 `4×4 = 16` 区域视觉方面向量（不再误称为时序帧）。 |
| **4** | S4 校验未核验 `_seal_receipt` 密码学签名与 `full_closure_sha256`，旧代码读空 `excluded_clip_ids`；未接入实时 CUDA 显存与账本 | 新增 [`verify_s4_receipt_cryptographic_seal`](src/uarcap_scale_qdpp/nested_pool_builder.py) 与 [`verify_s4_full_seal_and_build_nested_chain`](src/uarcap_scale_qdpp/nested_pool_builder.py)：逐字复算 `receipt_sha256` 封签、核验 `full_closure_sha256`、`closure_exhausted == True`、`mih_100pct_recall_verified == True`、`production_eligible == True`、抽取 `eligible_for_42a_chain` 强连通分量 + `file_sha256` 字节去重，按 `SHA256("42-A|" + canonical_source_key)` 构造严格分量原子嵌套链 `10K ⊂ 100K ⊂ 500K ⊂ full_isolated`，并接入真实 `PersistentGPUBudgetLedger`（实时 `torch.cuda.max_memory_allocated()`、物理解码 vs 缓存命中、分离 LLM=0 vs 检索器反向计数）与 `NonBlockingGPULock`。 |
| **5** | 理论表述需严格区分次模性、单调性与全局近似界，不可对含凸惩罚目标套用 `(1 - 1/e)` | 在 [`qdpp_model.py`](src/uarcap_scale_qdpp/qdpp_model.py) 与审计报告中完成显式分解与机器验证（300 次随机检验 0 违例，同时实测 `294/300` 负边际收益确证非单调性）：<br>• **单调次模收益 $G_\theta(S)$**：仅固定 $k$ 纯收益模式（`inference_mode="fixed_k_pure_gain"`）享受精确 **Nemhauser-Wolsey $(1 - 1/e)$** 全局近似界；<br>• **凸超模代价 $C_\theta(S)$**：令总目标 $J_\theta(S) = G_\theta - C_\theta$ 保持**严格次模但非单调**，不能套用 $(1 - 1/e)$，其贪心停机具有精确的**零后悔递减边际局部均衡证书**；<br>• 额外实现 **Harshaw et al. (ICML 2019) Distorted Greedy**（`inference_mode="distorted_greedy"`），在模代价下提供 $(1 - 1/e)G_\theta(S^*) - C_{\text{mod}}(S^*)$ 双准则界。 |
| **6** | 检验直接真实生成反馈下，普通效用回归与排序学习是否比 `Scale-SetDPO` 更简洁有效 | 在 [`set_dpo_trainer.py`](src/uarcap_scale_qdpp/set_dpo_trainer.py) 统一实现 5 种公平直接目标（`real_utility_reg`、`listwise_ltr`、`uniform_dpo`、`expansion_setdpo`、`huber_plus_exp_anchor`）并开展 3 制度 × 3 种子受控竞争实验（下表）及零额外解码 5 折 OOF 自动对比，同时在真实 Stage Q1 / Q2 中将 `scale_qdpp_reg_adak`、`scale_qdpp_ltr_adak`、`scale_qdpp_setdpo_adak` 作为平等评估臂同台验证！ |
| **7** | 不能仅凭 `bf373e5d` 有限 24 视频 `train_512` 探索彻底否定 `U-IDF` / `U-SMI` | 新增 [`proxy_re_audit.py`](src/uarcap_scale_qdpp/proxy_re_audit.py) 与 CLI `audit-proxy-statistics`，计算精确 Bootstrap 95% CI、Wilcoxon / Sign 检验及候选分布分层敏感性（详见第三节）。 |
| **8** | 自主探索是否可进一步精简或增强方法以稳定实现扩库增益 | 多制度实验发现：**去除空间块覆盖项的纯 8 标量锥中心化 Q-DPP（`use_visual_aspect_coverage=False`）在 3/3 制度下均持平或微超 9 标量**！已将 `expansion_setdpo_pure_8scalar_no_cov` 纳入零额外解码 5 折 OOF 对比，由真实服务器数据直接仲裁是否精简至 8 标量核心。 |

---

## 二、直接真实生成反馈目标与算法变体受控对比（CPU 受控仿真，非真实 GPU 成绩）

在 3 个 CLIP-cone 跨规模制度（每制度 3 种子、独立嵌套小库与大库池、`M_sm=24, M_lg=64`、完全相同 8 组 rollout 与 9 标量模型）上的公平对比如下：

| 方法 / 训练目标 | Standard Web-Hub (`Large=-4.89`) | Extreme Cone + High Noise (`Large=-4.89`) | Small-Strong Hard Expansion (`Large=-8.08`) | 三制度均值 | 相对 `SmallOrig` |
|---|---:|---:|---:|---:|---:|
| `small_orig_k5`（独立嵌套小库基线） | `72.610` | `72.624` | `76.125` | `73.786` | `+0.000` |
| `large_raw_k5`（原始大库检索） | `67.453` | `67.353` | `67.448` | `67.418` | `-6.368` |
| `qb_norm_mmr_k5`（零参数强基线） | `76.143` | `76.309` | `76.754` | `76.402` | `+2.616` |
| `scale_qdpp_fixed_k5_pure_gain`（精确 `1-1/e`） | `76.512` | `76.466` | `77.134` | `76.704` | `+2.918` |
| `real_utility_reg`（$O(G)$ 中心化 Huber 回归） | `77.289` | `77.272` | `77.842` | `77.468` | `+3.681` |
| `listwise_ltr`（Plackett-Luce / Softmax 列表排序） | `77.408` | `77.388` | `77.996` | `77.597` | `+3.811` |
| `uniform_dpo`（均匀成对偏好 $\omega_{\text{exp}}=1$） | `77.490` | `77.375` | `77.958` | `77.608` | `+3.821` |
| `expansion_setdpo`（跨规模加权偏好 $\omega_{\text{exp}}=2$） | `77.486` | `77.378` | `77.938` | `77.601` | `+3.814` |
| `exp_dpo_distorted_greedy`（Harshaw ICML'19） | `77.368` | `77.268` | `77.401` | `77.346` | `+3.559` |
| **`pure_8scalar_no_cov`（极简 8 标量无覆盖纯 Q-DPP）** | **`77.523`** | **`77.459`** | **`78.032`** | **`77.671`** | **`+3.885`** |

**关键科学结论（绝不夸大单一组件）**：
1. 绝大部分收益（相对 `QB-Norm+MMR` 再涨 `+1.06 ~ +1.27`，相对 `SmallOrig` 涨 `+3.68 ~ +3.89`）来自**锥中心化质量加权 Q-DPP 几何 + 凸上下文均衡停机 (`AdaK`) + 任意直接真实生成反馈**；
2. `real_utility_reg`、`listwise_ltr`、`uniform_dpo` 与 `expansion_setdpo` 在相同 rollout 下彼此差距极小（`0.01 ~ 0.14`）；因此 Stage Q1 / Q2 正式协议**同时保留 `real_utility_reg`、`listwise_ltr`、`expansion_setdpo` 作为直接对比评估臂**，由真实 A6000 字幕质量最终决定最优最简目标；
3. **纯 8 标量无覆盖 Q-DPP**在 3/3 制度下均略胜 9 标量，说明真实服务器 14×14 空间池化块 `I [196, 512]` 是否带来净增益必须经过零解码 OOF 与真实 dev 消融验证，不可默认保留冗余组件。

---

## 三、`U-IDF` / `U-SMI` / `U-VBF` 严格统计重审（`bf373e5d` 精确 CI 与分布边界）

对 `bf373e5d` 真实 A6000 逐视频 Spearman 数组执行 10,000 次 Bootstrap 与 Wilcoxon / Sign 检验（可由 `python scripts/uarcap_scale_qdpp_cli.py audit-proxy-statistics` 一键复现）：

| 实测批次（`bf373e5d`） | 代理 | 有效非并列视频数 | 逐视频均值 $\bar{\rho}$ | SD | 95% Bootstrap CI | Wilcoxon $p$ | 正/负视频数 | 强正(`>0.3`) / 强负(`<-0.3`) | Top-1 CIDEr 后悔 |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `P2_in_domain` (`train_512` top-12) | `U-IDF` | `21/24` | `-0.0450` | `0.4166` | `[-0.2222, +0.1315]` | `0.6272` | `9 / 11` | `23.8% / 23.8%` | `12.11` |
| `P2_in_domain` (`train_512` top-12) | `U-SMI` | `21/24` | `-0.0678` | `0.4390` | `[-0.2498, +0.1096]` | `0.5253` | `9 / 11` | `23.8% / 28.6%` | `12.11` |
| `P2_XMODAL` (`train_512` top-12) | `U-IDF` | `20/24` | `+0.0483` | `0.5799` | `[-0.2033, +0.2866]` | `0.6675` | `10 / 10` | `45.0% / 35.0%` | `29.48` |
| `P2_XMODAL` (`train_512` top-12) | `U-SMI` | `20/24` | `+0.0466` | `0.5960` | `[-0.2102, +0.3020]` | `0.6675` | `10 / 10` | `45.0% / 40.0%` | `28.40` |

**审慎科研边界**：
- **已确证**：在同质化 `train_512` top-12 候选分布内（$N=24$），所有代理 95% CI 均跨零且上界严格低于 `0.35` 门禁，跨源方差极大（$-0.83 \sim +0.97$），且单次代理前向耗时（`0.16–0.31s`）接近真实 5-beam 生成（`0.34s`）。
- **尚未被该探索实验证伪**：由于 `bf373e5d` 候选全部来自短小同域 `train_512`（缺少离题 20 词网络枢纽），我们的候选分布敏感性实验表明：在异质百万级网络池中 `U-IDF` 可因粗粒度去离题而恢复正总体相关性（如 $\rho \approx +0.46$），但在头部清洁候选排序上仍易受前向 KL 对冲影响产生高 Top-1 后悔（`13.99` vs `U-LSE 3.12`）。因此，**正式 1M 池上的代理相关性裁决仍留给已排队的 Gate 0R**，而 `Scale-QDPP` 直接采用真实 5-beam 反馈从而彻底绕开一切代理不确定性。

---

## 四、诚实全链路 A6000 预算总表（与 `FROZEN_SCALE_QDPP_PROTOCOL.json` 1:1 绑定）

基于 `bf373e5d` 实测上界 `0.36s / 5-beam decode`，含检索、建池、模型与 PTB 启动、OOF、DAgger、多尺度评估及 `>= 1.8×` 墙钟安全余量：

| 阶段 | 训练/验证源 | 评估尺度 × 评估臂 | 训练 + OOF + DAgger + 评估 + 适配器余量（最坏解码数） | 授权解码上限 | 预计总墙钟（含检索建池） | 建议授权墙钟上限 | 检索器反向预算 | LLM 反向 | 显存上限 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stage Q1（最小判别）** | `128 / 128` | `1 × 9` 臂 | `1,024 + 0 + 384 + 1,152 + 256 = 2,816` | **`3,200`** | `26.78 min` | **`60.0 min` (`3,600s`)** | `2,048`（预计 `1,000`） | **`0`** | `42.0 GiB` |
| **Stage Q2（全量多尺度）** | `512 / 256` | `4 × 8` 臂 (`10k,100k,500k,full`) | `4,096 + 0 + 1,536 + 8,192 + 1,536 = 15,360` | **`17,300`** | `116.78 min` | **`225.0 min` (`13,500s`)** | `2,048`（预计 `1,000`） | **`0`** | `42.0 GiB` |

*(注：若复用与 `SC-VRR` / Stage Q1 共享的 7 轴 `PersistentBeam5GenerationCache`，命中条目消耗 0 GPU 秒，实际耗时将显著低于最坏估计。)*

---

## 五、Ubuntu A6000 服务器部署与执行指令（排在现有授权任务之后）

```bash
# 0. 拉取独立分支并核验冻结代码（零 GPU、零干扰现有工作树）
git fetch origin antigravity/uarcap-scale-qdpp-formal-closure-20261220
git worktree add ../wt_scale_qdpp_closure origin/antigravity/uarcap-scale-qdpp-formal-closure-20261220
cd ../wt_scale_qdpp_closure/research/uarcap_scale_qdpp_20261220

# 1. 零 GPU 数学、协议 1:1 对齐与统计审计预检
python scripts/uarcap_scale_qdpp_cli.py verify-math --trials 300
python scripts/uarcap_scale_qdpp_cli.py budget-plan
python scripts/uarcap_scale_qdpp_cli.py audit-proxy-statistics
python -m pytest tests/test_scale_qdpp.py -v

# 2. 零 GPU 真实生产资产 + S4 v2_1_pdqx 完整密码学封签 + E 行映射只读预检
python scripts/uarcap_scale_qdpp_cli.py server-preflight \
  --s4-receipt /home/bn/videoufo_research/v42_cpu_prep/receipts/receipt_pdq_isolation_v2_1_pdqx.json \
  --server-config /home/bn/videoufo_research/SERVER_ASSET_AUDIT.json \
  --verify-e-row-mapping

# 3. 仅在现有 V4.2 / SC-VRR 队列结束并获得明确批准后，生成并签批 Stage Q1 独立授权令牌
python scripts/uarcap_scale_qdpp_cli.py create-auth-template \
  --stage stage_q1 \
  --authorized-by operator_explicit_approval \
  --approve \
  --output-json /home/bn/videoufo_research/scale_qdpp_q1/auth_stage_q1.json

# 4. 执行 Stage Q1（60 分钟硬上限、断点续跑、共享 7 轴 5-beam 缓存、0 LLM 反向）
python scripts/uarcap_scale_qdpp_cli.py run-stage-q1 \
  --server-config /home/bn/videoufo_research/SERVER_ASSET_AUDIT.json \
  --s4-receipt /home/bn/videoufo_research/v42_cpu_prep/receipts/receipt_pdq_isolation_v2_1_pdqx.json \
  --auth-token-file /home/bn/videoufo_research/scale_qdpp_q1/auth_stage_q1.json \
  --budget-ledger /home/bn/videoufo_research/scale_qdpp_q1/gpu_budget_ledger_q1.json \
  --output-dir /home/bn/videoufo_research/scale_qdpp_q1 \
  --shared-beam5-cache-dir /home/bn/videoufo_research/shared_beam5_gen_cache \
  --device cuda:0 --authorize-gpu

# 5. 仅当 STAGE_Q1_REPORT.json verdict == "STAGE_Q1_PASS" 且另行获批后，签批并运行 Stage Q2（4 尺度严格嵌套曲线）
python scripts/uarcap_scale_qdpp_cli.py create-auth-template \
  --stage stage_q2 \
  --authorized-by operator_explicit_approval \
  --approve \
  --output-json /home/bn/videoufo_research/scale_qdpp_q2/auth_stage_q2.json

python scripts/uarcap_scale_qdpp_cli.py run-stage-q2 \
  --server-config /home/bn/videoufo_research/SERVER_ASSET_AUDIT.json \
  --s4-receipt /home/bn/videoufo_research/v42_cpu_prep/receipts/receipt_pdq_isolation_v2_1_pdqx.json \
  --auth-token-file /home/bn/videoufo_research/scale_qdpp_q2/auth_stage_q2.json \
  --budget-ledger /home/bn/videoufo_research/scale_qdpp_q2/gpu_budget_ledger_q2.json \
  --output-dir /home/bn/videoufo_research/scale_qdpp_q2 \
  --shared-beam5-cache-dir /home/bn/videoufo_research/shared_beam5_gen_cache \
  --device cuda:0 --authorize-gpu
```
