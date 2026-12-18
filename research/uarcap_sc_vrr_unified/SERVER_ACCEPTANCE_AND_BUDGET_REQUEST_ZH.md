# 服务器验收指令与分阶段 GPU 预算核算（定向工程收尾版 · 完整 8 臂闭环）

> **前置硬约束**：
> 1. **禁止中断**正在运行的 V4.2 `S3a/S4` CPU 媒体隔离进程及已授权的 V4.2 冻结 128 源 Pilot（4h 优先）。
> 2. **禁止静默修改**服务器现有生产工作区；通过独立隔离工作树拉取本修复分支执行预检与后续正式运行。
> 3. **严禁复用** `be12c083` / `280a9510` 产生的任何旧版 V5 缓存目录；新缓存全部写入 `sc_vrr_runs_v1` 并由 7 维严格身份键保护。
> 4. **禁止为了满足 7 小时预算而静默缩减任何预定实验臂、知识库规模、`k` 值或开发集视频数**。

---

## 一、零 GPU 最小服务器部署与 8/8 臂回归验收指令（立即可低负载运行，不干扰 V4.2）

> 说明：基于 `6ca0eb36` 预检结果，分支 1（`118c483f`）的 `vv-abg-compat-check` 已在真实 A6000 上完成唯一一次独立安全复验（`passed=true`，`20s` 已记账，无需重复跑）。本收尾分支基于 `bb34febf` 补齐 `v5_sc_vrss_fixed` 真实模型接入、Gate 0R 7 维持久化 5-beam 缓存、`server_asset_paths_from_handoff.json` 键名（`E_videoufo_ids_path`）及 S4 `ISOLATION_VERIFIED` 回执兼容。

```bash
# 1. 拉取本账本修复分支到独立只读/隔离工作树（绝不触碰旧 V5 / V4.2 工作区！）
REPO=/home/bn/videoufo_research/sc_vrr_unified_workspace/repo   # 或服务器本地 bare/clone 路径
git -C "$REPO" fetch origin
git -C "$REPO" worktree add /home/bn/videoufo_research/sc_vrr_bwd_fix_workspace \
  origin/antigravity/uarcap-sc-vrr-backward-ledger-fix-20261219

PY=/home/bn/uarcap_v3_runtime/venv_preflight/bin/python
export V5_VICUNA_TOKENIZER_DIR=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/models/vicuna-7b-v1.3
W=/home/bn/videoufo_research/sc_vrr_bwd_fix_workspace

# 2. 低负载零 GPU 完整回归测试（含全部 8 臂端到端训练/断点续跑/评估 + 7 维 5-beam 缓存拒混 + 真实 Vicuna tokenizer）
CUDA_VISIBLE_DEVICES="" nice -n 19 ionice -c 3 $PY -m pytest -v \
  "$W/research/uarcap_sc_vrr_unified/tests/test_sc_vrr_unified.py" \
  "$W/research/uarcap_next_gen_pytorch/tests/test_pytorch_models_and_gates.py"

# 3. 零 GPU 协议与 8/8 臂支持核验（必须返回 all_required_arms_supported=true 且 cli_default_arms 含全部 8 臂）
$PY "$W/research/uarcap_sc_vrr_unified/scripts/uarcap_sc_vrr_cli.py" verify-protocol
```

---

## 二、正式 GPU 执行指令（须待 S4 最终 `ISOLATION_VERIFIED` 媒体隔离回执通过、V4.2 优先 Pilot 完成且 `gpu.lock` 空闲后执行）

```bash
PY=/home/bn/uarcap_v3_runtime/venv_preflight/bin/python
W=/home/bn/videoufo_research/sc_vrr_closure_workspace
CFG="$W/research/uarcap_v42_frozen_pilot/configs/server_asset_paths_from_handoff.json"
ISO=/home/bn/videoufo_research/v42_isolation/MEDIA_ISOLATION_RECEIPT.json   # 替换为 S4 最终通过的媒体隔离回执路径
V5_CLI="$W/research/uarcap_next_gen_pytorch/scripts/uarcap_next_gen_cli.py"
VRR_CLI="$W/research/uarcap_sc_vrr_unified/scripts/uarcap_sc_vrr_cli.py"
RUN_VRR=/home/bn/videoufo_research/sc_vrr_runs_v1
SHARED_B5="$RUN_VRR/shared_beam5_gen_cache"
mkdir -p "$RUN_VRR" "$SHARED_B5"

# ------------------------------------------------------------------------------
# 阶段 1（总墙钟上限 2700s = 0.75h，扣除已记账 vv_abg_compat_v2 20s 剩余 2680s）
# ------------------------------------------------------------------------------

# Step B (~6 分钟, 零 LLM 生成): Gate 1b 冻结视觉块 I:[196,512] 残差召回探针
$PY "$VRR_CLI" gate1b-patch-residual-probe --server-config "$CFG" --isolation-receipt "$ISO" \
  --output-dir "$RUN_VRR/gate1b_patch_probe" --n-dev-videos 128 --pool-size 128 --device cuda:0 --authorize-gpu

# Step C-1 (~2 分钟): 构造 64 独立来源 Gate 0R 候选队列
# 说明：必须传入 --allow-small-cohort 以适配 V5 默认 128 源门槛；
# validate_gate0_cohort_strict 与 run_gate0r_proxy_discrimination 仍强制校验：
#   (1) 恰好 64 个独立来源 (1-video-per-source)；(2) 每视频 8 组互异候选集；
#   (3) 真实有限 X-CLIP 分数；(4) 零 dev/donor 来源泄漏。
$PY "$V5_CLI" issue-gpu-auth --gate build_gate0_cohort \
  --max-wall-seconds 900 --max-beam5-decodes 0 --max-u-idf-passes 0 \
  --max-backward-steps 0 --max-retriever-backward-steps 0 \
  --output-json "$RUN_VRR/auth_cohort.json"
$PY "$V5_CLI" build-gate0-cohort --server-config "$CFG" --isolation-receipt "$ISO" \
  --n-sources 64 --allow-small-cohort --output-json "$RUN_VRR/gate0r_cohort_64.json" \
  --auth-token-file "$RUN_VRR/auth_cohort.json" --budget-ledger "$RUN_VRR/ledger_cohort.json" --authorize-gpu

# Step C-2 (~15–20 分钟): Gate 0R 真实 5-beam 判别（512 次 5-beam + 576 次含空基线预热 U-SMI）
# 所有 5-beam 预测与 CIDEr 持久化写入 $SHARED_B5（7 维身份键），严格防止不兼容复用！
$PY "$V5_CLI" issue-gpu-auth --gate gate0r_proxy_discriminate \
  --max-wall-seconds 1780 --max-beam5-decodes 512 --max-u-idf-passes 640 \
  --max-backward-steps 0 --max-retriever-backward-steps 0 \
  --output-json "$RUN_VRR/auth_gate0r.json"
$PY "$VRR_CLI" gate0r-proxy-discriminate --server-config "$CFG" \
  --cohort-json "$RUN_VRR/gate0r_cohort_64.json" --output-dir "$RUN_VRR/gate0r" \
  --shared-beam5-cache-dir "$SHARED_B5" --max-videos 64 --lambda-intrusion 1.5 \
  --auth-token-file "$RUN_VRR/auth_gate0r.json" --budget-ledger "$RUN_VRR/ledger_gate0r.json" --authorize-gpu
```

### Step D（仅在 Step B `GATE1B_SPATIAL_PATCH_PASS` 且 Step C `GATE0R_PASS_DISTILL` 全部通过后授权执行）：完整 8 臂统一纯检索器对决（`dev`）

```bash
# 默认 --arms 已完整包含全部 8 臂：
#   orig_xclip_topk, qb_norm_hubness, qb_norm_mmr,
#   equal_param_global_adapter_wres0, text_only_setr_wres0,
#   v5_sc_vrss_fixed, sc_vrr_u_idf, sc_vrr_u_smi
# 满矩阵上限：
#   - 5-beam = 16,500（覆盖 8×4×2×256 = 16,384 零去重最坏情形）
#   - U-SMI = 46,500（覆盖 512×89 零重叠最坏情形）
#   - 冻结 7B LLM 反向传播严格为 0（--max-backward-steps 0 -> max_llm_backward_steps=0）
#   - 轻量检索器/查询适配器独立可审核反向预算（--max-retriever-backward-steps 20480）：
#       * 4 组 SC-VRR/等参对照臂 × 512 训练源 × 8 epochs = 16,384 步
#       * 1 组 v5_sc_vrss_fixed 臂 × 512 训练源 × 8 epochs =  4,096 步
#       * 冻结训练规模精确合计 = 20,480 步（两类计数器完全隔离，禁止混用！）
$PY "$V5_CLI" issue-gpu-auth --gate sc_vrr_unified_shootout \
  --max-wall-seconds 25200 --max-beam5-decodes 16500 --max-u-idf-passes 46500 \
  --max-backward-steps 0 --max-retriever-backward-steps 20480 \
  --output-json "$RUN_VRR/auth_unified_dev.json"

$PY "$VRR_CLI" train-and-eval-unified --server-config "$CFG" --isolation-receipt "$ISO" \
  --output-dir "$RUN_VRR/unified_dev_shootout" --shared-beam5-cache-dir "$SHARED_B5" \
  --max-train-sources 512 --n-dev-videos 256 --k-values 5,7 --eval-pool-size 128 \
  --auth-token-file "$RUN_VRR/auth_unified_dev.json" --budget-ledger "$RUN_VRR/ledger_unified_dev.json" --authorize-gpu
```

---

## 三、真实生成次数、实验成本与 7 小时预算核算（零隐性缩水）

> **实测锚点**：
> - `6ca0eb36` A6000 真机实测（`VV_ABG_COMPAT_RECEIPT.json`）：3 次真实生产 `search.py:beam_search` 耗时 `1.51373 s` → **`0.505 s / decode`**（峰值显存 `15.64 GiB`）。
> - 本收尾版已落地三项**数学 0.0 误差**工程优化（不改任何科研定义）：
>   1. `USMIGenerationUtilityScorer.prewarm_empty_baseline`：每视频仅做 1 次空提示前向，将 `U-SMI` LLM 前向次数直接减半（`~91,000 -> ~35,840–45,568`）。
>   2. `_score_ptb_fast_exact`：复用 `FrozenPTBCIDErScorer._tok_refs_by_vid` 预分词参考字幕，省去 `16,384` 次冗余 Java PTB 子进程启动。
>   3. `k_max=7` 前缀检索共享：全部 8 组贪心/Top-K 臂均满足严格前缀等价，dev 检索扫描减半。

### 1. 阶段 2 完整 8 臂矩阵精确操作量（`512` 训练源、`256` dev 视频、`4` 嵌套库 `10k/100k/500k/full_isolated`、`k ∈ {5,7}`）

| 子阶段 | 精确逻辑操作量 | 去重/缓存后物理操作量（乐观 / 现实 / 最坏） | 单次耗时假设（乐观 / 现实 / 保守） | GPU 墙钟估算（乐观 / 现实 / 保守） |
|---|---|---|---|---|
| **1. 4 规模 Hubness + V5 Density 统计** | `~1.70M × 2` 行流式扫描 | 固定 1 次（落盘可续跑） | — | `0.01 h / 0.01 h / 0.02 h` |
| **2. `EC-MULD` 教师标注（`512` 源、`k_train=7`、`10` 候选/步）** | `u_idf` 49 组/视频 + `u_smi` 0–39 增量组 + 1 空基线预热 | `31,000 / 35,840 / 45,568` 次 `U-SMI` 前向 | `0.06 s / 0.11 s / 0.22 s` | `0.52 h / 1.10 h / 2.78 h` |
| **3. 5 组可学习臂训练（含真实 `v5_sc_vrss_fixed` + X-CLIP Stage-2 池特征）** | `5` 臂 × `8` epoch × `512` 视频（~66K–131K 参数，零 LLM 反向） | `512` 次 X-CLIP Stage-2 + `20,480` 轻量步 | — | `0.06 h / 0.12 h / 0.22 h` |
| **4. Dev 检索扫描（8 臂 × 4 规模 × 256 视频，`k_max=7` 共享前缀）** | `8 × 4 × 256 = 8,192` 次检索（含 V5 X-CLIP Stage-2 `M=128`） | `8,192` 次（`orig/qb/mmr` 合并 1 遍扫描） | — | `0.13 h / 0.27 h / 0.46 h` |
| **5. Dev 真实 5-beam 字幕生成 + PTB CIDEr** | **`8 × 4 × 2 × 256 = 16,384` 逻辑评测** | `10,650` (35% 去重) / `13,107` (20% 去重) / `15,565–16,384` (0–5% 去重) | `0.55 s / 0.85 s / 1.35 s` | `1.63 h / 3.09 h / 5.84–6.14 h` |
| **6. 10,000 次源聚类配对 Bootstrap（全 8 臂 × `k=5,7`）** | CPU 向量化采样 | — | — | `0.01 h / 0.01 h / 0.02 h` |
| **阶段 2 完整 8 臂总计** | **8 臂 × 4 规模 × 2 `k` × 256 dev + 512 train** | **10,650–16,384 次 5-beam + 31K–45.6K 次 U-SMI** | — | **`2.36 h`（乐观）/ `4.60 h`（现实）/ `9.34–9.64 h`（保守上界）** |

### 2. 对 7.0 小时（`25,200 s`）条件预算上限的诚实核验与处置规则

1. **现实预期可完整落入 `7.0 h` 上限**：在 A6000 实测 5-beam（`0.505 s`）+ 现实 PTB/长 prompt 开销（`0.85 s`）及 `0.11 s` U-SMI 下，完整 8 臂满矩阵预计 **`~4.60 GPU-h`**（峰值显存 `~16.5 GiB` ≤ `24 GiB`），位于已批 `7.0 h` 上限之内。
2. **保守上界风险明确披露（绝不隐瞒、绝不静默减臂）**：若阶段 1 `Gate 0R` 实测均值接近保守上界（`mean_beam5_sec ≈ 1.35 s` 且 `mean_u_smi_sec ≈ 0.22 s`，去重率 <5%），则完整 8 臂满矩阵保守耗时可达 **`~9.3–9.6 GPU-h`**，将超出 `7.0 h` 单次墙钟上限。
3. **无损断点续跑与二次审批机制**：`train-and-eval-unified` 所有教师标注、5 臂检查点、7 维 5-beam 生成缓存及逐条件评测回执均原子落盘。若在 `25,200 s` 触发 `BUDGET_STOP`，进度 100% 保留，由操作员依据 `Gate 0R` 与已有账本实测速度申请 **`+2.5–3.0 h`** 增量续跑授权，**严禁为了塞进 7 小时而擅自删掉 `v5_sc_vrss_fixed` 或缩减 `k=7`/规模/视频数**！

### 3. 全流程分阶段预算总览

| 申请阶段 | 内容 | 批准/申请上限（A6000 GPU-h） | 显存上限 | 硬停机 / 放行条件 |
|---|---|---:|---:|---|
| **阶段 1（已批 `0.75 h`，已用 `20s`）** | `vv_abg_compat_v2`（已完成 `20s`）+ `Gate 1b` + `cohort64` + `Gate 0R`（512 次 5-beam 持久化缓存） | **`0.75 h`**（剩余 `2,680 s`，预计 `~0.42 h`） | `<= 24 GiB` | 须 `Gate 1b` 过 `lift>=0.02` 且 `Gate 0R` 过 `rho>=0.25`；并产出真实 `mean_beam5_sec`/`mean_u_smi_sec` 校准阶段 2 |
| **阶段 2（条件批准 `7.0 h`）** | 完整 **8 臂**统一对决（含真实 `v5_sc_vrss_fixed`，`4` 嵌套库 × `k=5,7` × `256` dev + `512` train） | **`7.0 h`**（现实 `~4.60 h`；保守 `~9.6 h` 需按需续跑 `+2.5–3.0 h`） | `<= 24 GiB` | 须 `full_isolated` 显著超 `Orig`/`QB-Norm`/`w_res=0`/`v5_sc_vrss_fixed`、DiD $\Delta\Delta>0$ 且 `10k` 掉点 $\le 0.15$ |
| **阶段 3（未授权，冻结后另批）** | 一次性封存正式测试（`test2690`/`test2990` + 零样本 MSVD `test670` + P6 迁移） | **`8.5–10.0 h`** | `<= 24 GiB` | 仅执行一次，绝不在测试集调参 |
