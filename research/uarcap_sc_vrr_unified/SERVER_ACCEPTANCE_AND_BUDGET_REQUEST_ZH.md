# 服务器验收指令与分阶段 GPU 预算申请（不干扰运行中的 V4.2 `S3a`）

> **前置硬约束**：
> 1. **禁止中断**正在运行的 V4.2 `S3a` CPU 媒体隔离进程及已授权的 V4.2 冻结 128 源 Pilot。
> 2. **禁止静默修改**服务器现有生产工作区；通过独立只读临时目录或新建独立工作树拉取两个已验证分支执行验收。
> 3. **严禁复用** `be12c083` / `280a9510` 产生的任何旧版 V5 缓存目录；统一写入全新的 `next_gen_runs_v2_validity_fixed` / `sc_vrr_runs_v1` 目录。

---

## 一、零 GPU 服务器静态与 CPU 测试验收指令（立即可低负载运行，不影响 V4.2）

```bash
# 1. 拉取两个独立分支到隔离工作树（不触碰现有服务器工作目录！）
REPO=/home/bn/UARCap_repo  # 替换为服务器本地 bare/clone 路径
git -C "$REPO" fetch origin

# 分支 1：V5 科学有效性修复（P0）
git -C "$REPO" worktree add /tmp/wt_v5_validity_p0 origin/antigravity/uarcap-v5-validity-fixes-20261218
# 分支 2：新统一纯检索器 SC-VRR + EC-MULD（P1+P2）
git -C "$REPO" worktree add /tmp/wt_sc_vrr_p1 origin/antigravity/uarcap-sc-vrr-unified-20261218

PY=/home/bn/uarcap_v3_runtime/venv_preflight/bin/python
export V5_VICUNA_TOKENIZER_DIR=/home/bn/vicuna-7b-v1.3  # 替换为服务器实际本地 vicuna-7b-v1.3 目录

# 2. 验收分支 1（25/25 含真实 Vicuna tokenizer 逐 token 一致性 + search.py beam_search 兼容测试）
$PY -m pytest -v /tmp/wt_v5_validity_p0/research/uarcap_next_gen_pytorch/tests/test_pytorch_models_and_gates.py

# 3. 验收分支 2（全部 SC-VRR + EC-MULD + 强基线 + 可选扩展测试）
$PY -m pytest -v /tmp/wt_sc_vrr_p1/research/uarcap_sc_vrr_unified/tests/test_sc_vrr_unified.py

# 4. 零 GPU 协议核验
$PY /tmp/wt_sc_vrr_p1/research/uarcap_sc_vrr_unified/scripts/uarcap_sc_vrr_cli.py verify-protocol
```

---

## 二、最小真实 GPU 判别实验指令（须待 V4.2 `S3a` 产出 `MEDIA_ISOLATION_RECEIPT.json` 且 `gpu.lock` 空闲后执行）

```bash
PY=/home/bn/uarcap_v3_runtime/venv_preflight/bin/python
CFG=/tmp/wt_sc_vrr_p1/research/uarcap_v42_frozen_pilot/configs/server_asset_paths_from_handoff.json
ISO=/home/bn/videoufo_research/v42_isolation/MEDIA_ISOLATION_RECEIPT.json
V5_CLI=/tmp/wt_v5_validity_p0/research/uarcap_next_gen_pytorch/scripts/uarcap_next_gen_cli.py
VRR_CLI=/tmp/wt_sc_vrr_p1/research/uarcap_sc_vrr_unified/scripts/uarcap_sc_vrr_cli.py
RUN_V5=/home/bn/videoufo_research/next_gen_runs_v2_validity_fixed
RUN_VRR=/home/bn/videoufo_research/sc_vrr_runs_v1
mkdir -p "$RUN_V5" "$RUN_VRR"

# Step A (~2 分钟 GPU): 复验修复版 VV-ABG 真实 Vicuna-7B + search.py:beam_search + ret_end 零泄漏兼容
$PY "$V5_CLI" issue-gpu-auth --gate vv_abg_compat_check \
  --max-wall-seconds 600 --max-beam5-decodes 8 --max-u-idf-passes 0 --max-backward-steps 4 \
  --output-json "$RUN_V5/auth_vv_compat_v2.json"
$PY "$V5_CLI" vv-abg-compat-check --server-config "$CFG" --output-dir "$RUN_V5/vv_abg_compat_v2" \
  --auth-token-file "$RUN_V5/auth_vv_compat_v2.json" --budget-ledger "$RUN_V5/ledger_vv_compat_v2.json" --authorize-gpu

# Step B (~6 分钟 GPU/CPU, 零 LLM 生成): Gate 1b 冻结视觉块 I:[196,512] 残差召回探针（加 --device cpu 可纯 CPU 执行）
$PY "$VRR_CLI" gate1b-patch-residual-probe --server-config "$CFG" --isolation-receipt "$ISO" \
  --output-dir "$RUN_VRR/gate1b_patch_probe" --n-dev-videos 128 --pool-size 128 --device cuda:0 --authorize-gpu

# Step C (~20 分钟 GPU): 构造合规 Gate 0 队列 + 运行最小判别实验 Gate 0R (U-NLL vs Fixed U-IDF vs U-SMI)
$PY "$V5_CLI" issue-gpu-auth --gate build_gate0_cohort \
  --max-wall-seconds 1800 --max-beam5-decodes 0 --max-u-idf-passes 0 \
  --output-json "$RUN_VRR/auth_cohort.json"
$PY "$V5_CLI" build-gate0-cohort --server-config "$CFG" --isolation-receipt "$ISO" \
  --n-sources 64 --output-json "$RUN_VRR/gate0r_cohort_64.json" \
  --auth-token-file "$RUN_VRR/auth_cohort.json" --budget-ledger "$RUN_VRR/ledger_cohort.json" --authorize-gpu

$PY "$V5_CLI" issue-gpu-auth --gate gate0r_proxy_discriminate \
  --max-wall-seconds 2400 --max-beam5-decodes 512 --max-u-idf-passes 1200 --max-backward-steps 0 \
  --output-json "$RUN_VRR/auth_gate0r.json"
$PY "$VRR_CLI" gate0r-proxy-discriminate --server-config "$CFG" \
  --cohort-json "$RUN_VRR/gate0r_cohort_64.json" --output-dir "$RUN_VRR/gate0r" \
  --max-videos 64 --lambda-intrusion 1.5 \
  --auth-token-file "$RUN_VRR/auth_gate0r.json" --budget-ledger "$RUN_VRR/ledger_gate0r.json" --authorize-gpu
```

### Step D（仅在 Step B & Step C 通过门禁后授权执行）：统一纯检索器主对决（`dev`）

```bash
$PY "$V5_CLI" issue-gpu-auth --gate sc_vrr_unified_shootout \
  --max-wall-seconds 25200 --max-beam5-decodes 12000 --max-u-idf-passes 18000 --max-backward-steps 0 \
  --output-json "$RUN_VRR/auth_unified_dev.json"
$PY "$VRR_CLI" train-and-eval-unified --server-config "$CFG" --isolation-receipt "$ISO" \
  --output-dir "$RUN_VRR/unified_dev_shootout" \
  --max-train-sources 512 --n-dev-videos 256 --k-values 5,7 \
  --auth-token-file "$RUN_VRR/auth_unified_dev.json" --budget-ledger "$RUN_VRR/ledger_unified_dev.json" --authorize-gpu
```

---

## 三、分阶段 A6000 GPU 预算申请表（严格门禁放行，拒绝一次性批大额算力）

| 申请阶段 | 内容 | 申请上限（A6000 GPU-h） | 显存上限 | 硬停机/放行条件 |
|---|---|---:|---:|---|
| **阶段 1（建议立即批准，待 S3a 完成后执行）** | Step A (`vv-abg-compat-v2` 复验) + Step B (`Gate 1b` 视觉块探针) + Step C (`Gate 0R` 64×8 代理判别) | **`0.75 h`**（实际预计 `~0.50 h`） | `<= 24 GiB` | 仅在 `Gate 0R` 最佳代理 $\rho \ge 0.25$ 时申请阶段 2 蒸馏；若 $\rho < 0.15$ 则改申请 `RLOO-Lite` 备选线。 |
| **阶段 2（条件申请，待阶段 1 回执审阅后）** | Step D 统一纯检索器主对决（`SC-VRR` + 修复版 V5 + 5 组同池等参强基线，覆盖 `10k/100k/500k/full_isolated`、`k=5,7`，`dev` 256 视频） | **`7.0 h`**（实际预计 `~5.0–6.5 h`） | `<= 24 GiB` | 必须满足 `full_isolated` 显著超越 `Orig`/`QB-Norm`/`w_res=0`、DiD $\Delta\Delta > 0$ 且 `10k` 掉点 $\le 0.15$。 |
| **阶段 3（条件申请，仅全方法冻结后）** | 一次性封存测试（`test2690`/`test2990` + 零样本 MSVD `test670` + P6 即插即用迁移；可选 `1.6h` `IA-VBG` 检验仅在必要时追加） | **`8.5–10.0 h`** | `<= 24 GiB` | 仅执行一次，绝不在测试集调参。 |
| **合计上限（如全通过）** | 完整方法型论文全部实验闭环 | **`~16–18 h` A6000** | `<= 24 GiB` | 远低于原 V3 233h 诊断开销；阶段 1 不达标则在 `0.75 h` 内止损。 |
