# UARCap V4.2 数据隔离最后一轮优化与全链路恢复方案（PDQ-X v2.1）

> **目标边界声明**：本项目核心科研目标是**方法型视频字幕生成论文**（V4.2 / SC-VRR / VBF-Scale），而非感知哈希论文。本轮修改**零改动** V4.2、SC-VRR、VBF-Scale 任何科研算法与冻结实验协议，仅针对 `PDQ-X v2` 在真实服务器 S3a 验收中唯一未通过的 `wide_center_crop_90_resize` 门禁（`185/200 = 92.5%`，距 `>= 95.0%` 冻结门槛差 5 个样本）实施最小化、可验证、严格控误报的抗裁剪补充机制（`v2_1_pdqx`）。一旦新独立队列 S3a 验收通过，**立即停止数据隔离算法研究**并恢复 CPU/GPU 无人值守科研流水线。

---

## 一、服务器真实失败根因拆解（基于 `9cedfaf14d9c9c157e7cd93e4c24790970e1100b`）

在真实 Ubuntu A6000 服务器运行 `PDQ-X v2`（`d710a85d42d97960d7f50aedca0b8435a6f08f18`）后，全部 16 项冻结门禁中 **15 项通过**（含 `narrow_center_crop_90_resize = 181/200 = 90.5%`、`synthetic_true_negatives = 0/10,000`、`real_cross_source_alarm_proxy = 0/10,000`、`shuffled_order_stress = PASS`），仅 **`wide_center_crop_90_resize = 185/200 (92.5%)`** 未达到 `>= 190/200 (95.0%)`。

对 `PDQ_VALIDATION_REPORT.json` 逐指标与合成/真实介质复现分析，15 个裁剪失败样本与原样复制 `196/200` 之间的精确归因如下：

| 根因分类 | 数量（占 15 例失败） | 实测数据证据 | 机制解释 |
|---|---:|---|---|
| **1. 原始视频低质量/近静态未检出（与 `byte_copy = 196/200` 同源）** | **4 / 15（26.7%）** | `byte_copy` 与 `hflip` 均为 `matched=196, failed_or_unchecked=4`；338 个唯一原始样本中仅 `main_200` 有 4 例 `UNCHECKED`（`1.18%`），`subclip_200` 额外 138 例为 `0`。 | `PDQ-X v2` 采用高平滑低阶 DCT，对极慢变化/近静态视频（如 `subtle_zoom_1pct`）易将低阶哈希坍缩至 `< 3` 个不同有效帧或 `quality < 50`，在原样复制即被标记为 `UNCHECKED`（而非检索失败）。 |
| **2. 有损重编码导致的第 5 例边界样本掉落** | **1 / 15（6.7%）** | 全部 5 项经 ffmpeg 重编码的变换（`h264`、`scale_240p`、`center_crop_90_resize`、`speed_0_9x`、`speed_1_1x`）`failed_or_unchecked` 均为精确的 **5**，比无损 `byte_copy`/`hflip`（4）多 1 例。 | 存在 1 条原始视频恰在 `quality >= 50` 或 `>= 3` 独立帧边界上，任何有损重编码后稳定落入 `UNCHECKED`。上述两项合计占去全部 10 例允许失败配额的一半（`5/10`），大幅压缩了裁剪空间变换的容错余量。 |
| **3. 空间中心裁剪导致 Wide MIH 漏检（`H > 29`）** | **5 / 15（33.3%）** | `center_crop_90_resize` 在 `195` 个可检出样本中 Wide MIH 仅召回 `190` 个（漏检 `5` 例）。 | 单视角全图 `PDQ-X v2` 在 10% 线性缩放 + 16:9 上下黑边/边角字幕条切出场景下，频域相位与边缘梯度块（`Tex_w18` 翻转率 `10.96%`、`Gmag_w28` `10.46%`、`Y_w28_6x6` `10.43%`，三者占全部翻转比特 `38.3%`）出现系统性漂移，致使任意单帧汉明距离均 `> 29`。 |
| **4. 空间中心裁剪导致时序对齐帧数不足（`< 3` 帧 `<= 29`）** | **5 / 15（33.3%）** | Wide MIH 召回 `190` 例，但通过单调时序对齐的仅 `185` 例（再损 `5` 例）。 | 部分帧勉强进入 `H <= 29` 触发 MIH 召回，但受 10% 裁剪尺度失配与边界遮挡影响，全片能够满足 `H <= 29` 的匹配帧不足 3 帧或时间覆盖不达标。 |
| **隐性高危风险：Narrow 裁剪余量过薄** | **仅 +1 样本余量** | `narrow_center_crop_90_resize = 181/200 (90.5%)`（门槛 `180/200 = 90.0%`）。 | 若仅对 Wide 放宽而不改善 Narrow 抗裁剪能力，更换新独立验证队列时 Narrow 存在约 40% 概率跌破 90% 门槛。 |
| **工程效率瓶颈：1080p 标量 3× Jarosz** | **单条最慢 `58.2s`** | S3a 16 进程耗时 `1,094.9s`（最慢单视频 `4v8X05PcG8A.0` 占 `58.2s`），主因 1080p 下三通道标量循环 Jarosz 耗时 `624 ms/frame`。 | 阻碍快速迭代及百万级 S3b 全量提取吞吐。 |

---

## 二、PDQ-X v2.1 方案设计（`v2_1_pdqx` / `pdqx256_gw_mcdct_dualscale_v2_1`）

### 2.1 核心改动（最小增量、严控误报、保留 v2 全部优势）

1. **主视角 `1.00×` 与 `PDQ-X v2` 0-bit 严格等价，并用缓存可分离 BLAS-GEMM 提速 `26.2×`**：
   - 将 Meta 2-pass Jarosz 滤波与中心下采样预先构造为按 `(H, W)` LRU 缓存的精确线性算子矩阵 `M_y (64×H)`、`M_x (64×W)`，在 1080p 上与原 `compute_pdqx256_orig_and_mirror` 达到 **0-bit 完全一致**，且同时计算 `full + crop90` 两视角总耗时由 `624 ms/frame` 降至 **`23.85 ms/frame`（提速 `26.2×`）**。
2. **仅增加 1 个中心 90%×90% 镜像对称辅视角（`crop90`）**：
   - 对每一帧满足 `quality >= 50` 的有效帧，额外提取镜像对称中心 90%×90% 子区域（`crop_len = floor(N * 0.90)` 且强制 `(N - crop_len)` 为偶数保证 `left_margin == right_margin`），使用完全相同的 `pdqx256_gw_mcdct_v2` 算法生成 `crop90_orig` 与 `crop90_mirror`（每帧额外仅 +64 字节，分片紧凑存储总计 `137 B/frame`）。
   - **几何对齐原理**：当原视频 `A` 被做 `center_crop_90_resize` 得到 `B` 时，`A` 的中心 `crop90` 视角与 `B` 的全图 `full` 视角在空间视野上 **1:1 几何重合**，从根本上消除 10% 裁剪尺度失配与外围黑边/角标污染（同时双向覆盖 `A` 裁剪得 `B` 与 `B` 裁剪得 `A`）。
3. **严格高熵辅索引几何 + 仅在主视角未命中时触发的回退核验（Fallback-Only）**：
   - 辅索引 MIH 几何锁定为 **`10 段（6×26 + 4×25 bits），单段半径 r = 1，最大精确帧汉明距离 d <= 19`**。
   - 抽屉原理保证 `10 × (1 + 1) = 20 > 19` -> **100.0% 精确召回**；相较 Wide `r=2`（`10×326 = 3,260` 探针），辅索引仅需 `10×26.6 = 266` 探针（少 `12.3×`），且 25–26 bit 桶粒度比 12 段 Narrow 小 `16×`，哈希碰撞率极低。
   - 核验阶段始终优先执行主视角 `(full, full)`（`Wide <= 29` / `Narrow <= 15`）；**仅当主视角返回 `NO_MATCH`**（或该候选对仅由 `aux_crop90` 召回）时，才依次执行跨尺度时序验证 `(A_crop90, B_full)` 与 `(A_full, B_crop90)`，且帧阈值严格收紧至 **`max_frame_hamming = 19`**（远严于主路 Wide `29`），同时满足原冻结时序单调性与覆盖率规则。
4. **S4 百万级 Narrow 对称图零额外索引优化**：
   - 在 S4 全库 Narrow（仅允许同库/跨库 donor 互相或与 anchor 比较）阶段，所有节点均有 `full` 与 `crop90`。若按 chunk 仅构建 **`DB_full` 的 10 段 `r=1, d<=19` 辅索引**，并用全量待查视频的 `crop90` 检索 `DB_full`，则对任意一对 `(u, v)`：
     - 若 `v` 是 `u` 的中心裁剪，则 `u.crop90` 命中 `v.full`；
     - 若 `u` 是 `v` 的中心裁剪，则 `v.crop90` 命中 `u.full`；
   - 因此无需构建第二份百万级 `DB_crop90` 索引，即可严格保证双向抗裁剪连通分量完整闭环！

---

## 三、独立校准与一次性盲测证据（零接触已暴露 200 条 VideoUFO 样本）

为严格杜绝在已暴露的 200 条 VideoUFO 验收样本上调参，全部方案对比与参数锁定均在本地独立公开数据集 **UCF101（250 个独立视频组，按来源严格切分为 131 组校准集 + 119 组完全未触碰盲测集）** 完成，并预先冻结配置 `configs/source_isolation_protocol_addendum_v2_1_pdqx.json`（SHA256: `e875eb38346d4757506e7d02f1c15612eaff8ab5bd67004bdd438c5d07e8ea24`）。

### 3.1 校准集（131 组）候选方案对照与淘汰依据

| 候选方案 | 标准 `crop90` (W / N) | 困难 `16:9 黑边+字幕条 crop90` (W / N) | 8,515 对跨来源真实负样本 | 10,011 合成真负样本索引命中 | 裁决 |
|---|---|---|---|---|---|
| `v2_pdqx`（单视角基线） | 129/131 (98.5%) / 128/131 (97.7%) | **126/131 (96.2%) / 122/131 (93.1%)** | 0 强 / 0 疑 | 0 / 10,011 | 复现 16:9 裁剪退化 |
| `tight_sgl`（收缩单视角高斯窗 σ=0.14–0.16） | 130/131 / 129/131 | 128/131 / 126/131 | **出现 2 帧跨来源负样本误命中** | **2 / 10,011（误报率抬升）** | **淘汰**（收缩中心窗破坏有效熵） |
| **`v2_1_pdqx`（双尺度 `crop90` 辅视角 + `10-seg r=1 d<=19` 回退）** | **131/131 (100.0%) / 131/131 (100.0%)** | **131/131 (100.0%) / 131/131 (100.0%)** | **0 新增强重复 / 0 新增疑似** | **0 / 10,011（全并集 W+N+Aux）** | **预冻结入选** |

### 3.2 一次性盲测验证结果（119 组独立未见视频 + 13 子片段）

冻结 `v2_1_pdqx` 后在完全未参与选择的 119 组盲测视频上一次性运行（证据文件：`blind_validation_pdqx_v21_report.json`）：

| 验证项目 | `v2_1_pdqx` Wide | `v2_1_pdqx` Narrow | 辅视角回退触发次数 | 结论 |
|---|---:|---:|---:|---|
| `byte_copy` / `h264` / `scale_240p` / `hflip` / `speed_0_9x` / `speed_1_1x` | **119/119 (100.0%)** | **119/119 (100.0%)** | **0**（非裁剪零开销） | PASS |
| `subclip_5s_at_25pct` | **13/13 (100.0%)** | **13/13 (100.0%)** | **0** | PASS |
| `center_crop_90_resize`（正向） | **119/119 (100.0%)** | **119/119 (100.0%)** | 按需触发并全部救回 | **PASS（100.0%）** |
| `reverse_crop_90_resize`（DB 裁剪、Q 原图） | **119/119 (100.0%)** | **119/119 (100.0%)** | 双向对称全覆盖 | **PASS（100.0%）** |
| 困难 `16:9 黑边+红条+角标 crop90` | **119/119 (100.0%)** | **119/119 (100.0%)** | 5 例主路漏检全部救回（`5/5`） | **PASS（100.0%）** |
| 协议外严苛 `stress_crop_85`（15% 裁剪） | **117/119 (98.3%)**（原 v2 仅 74.8%） | **117/119 (98.3%)**（原 v2 仅 63.9%） | 显著提升泛化边界 | 强鲁棒性验证 |
| 10,011 合成真负样本（**Wide + Narrow + Aux 全并集**） | **0 / 10,011** | **0 / 10,011** | Aux 单独命中 **0 / 10,011** | **PASS（0.0）** |
| 7,021 跨来源真实视频对（盲测） | **aux 新增 0 强 / 0 疑** | **aux 新增 0 强 / 0 疑** | 0 新增误报 | **PASS（零新增误报）** |
| MIH vs 暴力精确召回核验 | **Wide 100.0%** | **Narrow 100.0%** | **AuxC90 100.0%** | **三套几何全精确** |

---

## 四、百万级计算成本、缓存兼容性与防泄漏兜底策略

### 4.1 百万级计算、内存与磁盘预算（Ubuntu 32核 / 93 GiB RAM / 1,574 GiB 空闲磁盘）

| 阶段 | `v2_pdqx` 实测/估算 | `v2_1_pdqx` 估算 | 相对预算余量 |
|---|---|---|---|
| **S3a 科学验收（新队列 `iso42-validation-v2-1\|`）** | `1,094.9s`（18.25 分钟） | **约 `180–300s`（3–5 分钟，16 进程）** | 剩余 S3a 预算 `10,109.886s`（2h 48m 30s），余量 > 30× |
| **S3b 110 万视频提取（16–24 进程，经 `benchmark-workers` 自动择优）** | 受 1080p 标量 Jarosz 拖累估算 ~18–26h | **约 `6–10h`**（GEMM 提速消除 1080p 瓶颈；双视角总计仅比优化后单视角多 ~18% CPU） | 批复 S3b 上限 48h，余量 > 4.8× |
| **S3b 分片磁盘占用（约 1,700 万有效帧）** | `73 B/frame` ≈ `1.24 GiB` | **`137 B/frame` ≈ `2.33 GiB`** | 服务器剩余 `1,574 GiB`，占比 `< 0.15%` |
| **S4 百万级近重复索引与闭包（分块流式 + 对称图优化）** | 峰值内存 `~2.5–4 GiB`，预计 `4–8h` | 峰值内存 **`~3.5–5.5 GiB`**（远低于 93 GiB），预计 **`5–10h`**（主路未命中才查辅路且 `10-seg r=1` 探针少 `12.3×`） | 批复 S4 上限 48h，余量 > 4.8× |

### 4.2 缓存兼容性与历史证据保全

- **零有效 S3b 计算损失**：由于 `v1` 与 `v2` 均在 S3a 门禁停止，服务器尚未产出任何大规模 S3b 有效分片；S3a 本身耗时仅 ~3–5 分钟，且为防过拟合必须使用全新独立抽样队列（新种子前缀 `iso42-validation-v2-1|`）。
- **严格协议隔离（Fail-Closed）**：`v1_pdq256`、`v2_pdqx`、`v2_1_pdqx` 分别落盘于 `pdq_validation/`、`pdq_validation_v2_pdqx/`、`pdq_validation_v2_1_pdqx/` 及对应的 `pdq_campaign_v2_1_pdqx/shards/`、`pdq_isolation_store_v2_1_pdqx.sqlite`；跨协议混读分片或回执将立即抛错拒绝。
- **预算与失败证据不可篡改**：
  - `pdq_validation/`（v1 失败）、`pdq_validation_v2_pdqx/`（v2 失败）、`receipt_validate_fingerprints_v1_failed_archive.json`、`receipt_validate_fingerprints_v2_pdqx.json` **原样只读保留**；
  - `op_validate_fingerprints(..., isolation_protocol="v2_1_pdqx")` 自动继承 `pdq_validation_v2_pdqx/cpu_budget_s3a_ledger.json` 已消耗的 **`18,690.114s`**（在总上限 `28,800s` 内仅剩 `10,109.886s`），**严禁借版本升级清零预算**；
  - 全局 168 小时无人值守截止时间严格维持 **`2026-12-25T13:39:52Z`**（`deadline_epoch = 1798205992.0`）。

### 4.3 若极端意外仍未达标时的备选防泄漏隔离策略（仅作科学备案，**不降低门槛、不自动启用**）

若全新独立 VideoUFO 队列上因极端未见媒体形态（如超大比例 4:3/9:16 竖屏重裁或 >5% 全黑无纹理原片）导致感知哈希在冻结 95% 门禁下出现物理极限，**绝不降低 S3a 冻结门槛，也不继续投入大量工时演进哈希算法**，而是提交以下独立防泄漏隔离协议供科研审批：
- **三层保守防泄漏协议（Metadata + Exact SHA256 + Frozen X-CLIP Frame-Set Cosine Quarantine）**：
  1. 强制规范来源键（YouTube 11-char ID / 规范 URL）与文件 SHA256 精确隔离；
  2. 利用项目已有冻结 X-CLIP 视觉编码器（已有特征库），对全部 10,000 条 MSR-VTT 锚点（含水平镜像）与百万级 VideoUFO 候选计算帧级语义嵌入余弦相似度（对 10% 裁剪、色域/编码/变速天然高度鲁棒），按保守高召回阈值（通过标定集测得 99%+ 重编码/裁剪召回、宁可多隔离 1–3% 语义相近候选也不放过泄漏样本）执行单向保守剔除；
  3. 对无纹理/解码异常的 `UNCHECKED` 视频（约 1–2%）默认全部隔离移出 42-A 供体池，保证零泄漏上界可证明。

---

## 五、本地回归与发布核验结果

在独立工作树 `antigravity/uarcap-v42-pdqx-v21-isolation-20261219` 完成全部源码实现与离线验证：
- **本地全量回归测试**：`pytest tests/ -q` **99/99 全部通过**（含新增 `tests/test_pdqx_v21_protocol.py` 5 项全栈测试：原始协议字节锁与三版本黄金样本 0-bit 核验、1080p GEMM 提速与三套 MIH 100% 暴力精确一致、跨协议 fail-closed 与 1/2 进程分片比特一致、含 `aux_crop90` 全并集合成真负样本、困难 16:9 黑边字幕条真实 MP4 全链路 S3a->S3b->S4 双向隔离与 `18,690.114s` 预算继承及 S4 1/2 进程等价）。
- **冻结发布核验**：`python scripts/uarcap_v42_pilot_cli.py verify-release` 返回 `RELEASE_VERIFIED`（`v1_pdq256`、`v2_pdqx`、`v2_1_pdqx` 三套黄金样本、三套冻结 JSON 协议 SHA256 与全目录 `SHA256SUMS.txt` 全部一致）。
- **零侵入核验**：`research/uarcap_sc_vrr_unified/`、V4.2 核心采样与梯度算法模块及 `configs/frozen_pilot_decision.json` **零修改**。

---

## 六、Ubuntu 服务器直接执行与全链路恢复指令

> **说明**：以下命令全部在 Ubuntu 服务器端执行，复用现有虚拟环境 `/home/bn/uarcap_v3_runtime/venv_preflight/bin/python`、工作目录 `/home/bn/videoufo_research/v42_frozen_pilot_runs/pdq_iso_01` 与原始 168 小时截止时间 `2026-12-25T13:39:52Z`。

### 步骤 1：拉取冻结交付分支并执行发布/单元测试预检

```bash
set -euo pipefail
REPO_DIR="/home/bn/videoufo_research/v42_s3a_accel_workspace/repo"
PY="/home/bn/uarcap_v3_runtime/venv_preflight/bin/python"
WORK_DIR="/home/bn/videoufo_research/v42_frozen_pilot_runs/pdq_iso_01"
MANIFEST="/home/bn/videoufo_research/v42_hardening_runs/inputs/media_manifest_local_all_v42_records.json"
BRANCH="antigravity/uarcap-v42-pdqx-v21-isolation-20261219"

cd "$REPO_DIR"
git fetch origin "$BRANCH"
git checkout -B "$BRANCH" "origin/$BRANCH"
echo "CHECKOUT_SHA=$(git rev-parse HEAD)"

cd "$REPO_DIR/research/uarcap_v42_frozen_pilot"
"$PY" scripts/uarcap_v42_pilot_cli.py verify-release
"$PY" -m pytest tests/test_pdqx_v21_protocol.py tests/test_pdqx_v2_protocol.py -v
```

### 步骤 2：在继承剩余预算内执行 `PDQ-X v2.1` 正式 S3a 科学验收（新独立队列，预计 3–5 分钟）

```bash
set -euo pipefail
REPO_DIR="/home/bn/videoufo_research/v42_s3a_accel_workspace/repo"
PY="/home/bn/uarcap_v3_runtime/venv_preflight/bin/python"
WORK_DIR="/home/bn/videoufo_research/v42_frozen_pilot_runs/pdq_iso_01"
MANIFEST="/home/bn/videoufo_research/v42_hardening_runs/inputs/media_manifest_local_all_v42_records.json"
LOG_S3A="/home/bn/videoufo_research/v42_hardening_runs/logs/v42_s3a_validate_fingerprints_v2_1_pdqx.log"

# 自动继承 pdq_validation_v2_pdqx/cpu_budget_s3a_ledger.json 的 18,690.114s，
# 保留 v1/v2 全部失败目录与回执不动，使用全新独立抽样种子 iso42-validation-v2-1|
nice -n 19 ionice -c 3 "$PY" \
  "$REPO_DIR/research/uarcap_v42_frozen_pilot/scripts/uarcap_v42_pilot_cli.py" \
  validate-fingerprints \
  --work-dir "$WORK_DIR" \
  --media-manifest-json "$MANIFEST" \
  --isolation-protocol v2_1_pdqx \
  --per-quartile 50 \
  --subclip-count 200 \
  --n-synth-neg-pairs 10000 \
  --n-real-alarm-pairs 10000 \
  --workers 16 \
  --max-wall-seconds 28800 \
  --long-tail-warn-sec 30 \
  2>&1 | tee "$LOG_S3A"

# 核验必须为 VALIDATION_PASS 且 production_eligible == true
"$PY" - <<'PY'
import json, pathlib, sys
r = json.loads(pathlib.Path("/home/bn/videoufo_research/v42_frozen_pilot_runs/pdq_iso_01/receipts/receipt_validate_fingerprints_v2_1_pdqx.json").read_text())
print("S3A_V21_STATUS:", r["status"], "PROTOCOL:", r["isolation_protocol"], "PROD_ELIGIBLE:", r["production_eligible"], "FAILED_GATES:", r.get("failed_gates"))
sys.exit(0 if (r["status"] == "VALIDATION_PASS" and r["production_eligible"] is True and r["isolation_protocol"] == "v2_1_pdqx") else 2)
PY
```

### 步骤 3：仅在 S3a `VALIDATION_PASS` 后自动恢复 CPU 编排器 + GPU 编排器 + Watchdog

> **强制前置检查**：只有上述步骤 2 退出码为 `0`（`receipt_validate_fingerprints_v2_1_pdqx.json` 为 `VALIDATION_PASS` 且 `production_eligible == true`）才允许执行以下步骤；若失败则继续保持 CPU/GPU 停机并推送失败证据。

1. **恢复 CPU 无人值守编排器（S3b 测速 -> S3b 百万提取 -> S4 闭包，全链路锁定 `--isolation-protocol v2_1_pdqx`）**：
   - 将 CPU 编排器脚本中的协议参数从 `v2_pdqx` 更新为 `v2_1_pdqx`，保持 S3b `48h (172800s)` / S4 `48h (172800s)` 上限及原 168h 截止时间 `2026-12-25T13:39:52Z`（`deadline_epoch = 1798205992.0`），并将 `S3a` 状态标记为 `COMPLETE_VERIFIED_PDQX_V21`，随后从 `S3b benchmark-workers` -> `extract-fingerprints` -> `run-pdq-isolation` 自动续跑：
   ```bash
   # 核心 CLI 序列（由 CPU 编排器接管执行，勿跳过 benchmark-workers）：
   # 1) benchmark-workers --isolation-protocol v2_1_pdqx --work-dir "$WORK_DIR" --media-manifest-json "$MANIFEST" --worker-counts 1,2,4,8,16,24
   # 2) extract-fingerprints --isolation-protocol v2_1_pdqx --work-dir "$WORK_DIR" --media-manifest-json "$MANIFEST" --authorized --workers <BEST_W> --max-wall-seconds 172800
   # 3) run-pdq-isolation --isolation-protocol v2_1_pdqx --work-dir "$WORK_DIR" --media-manifest-json "$MANIFEST" --workers <BEST_W> --parallel-mih-query --db-chunk-frames 200000
   ```
2. **恢复 GPU 无人值守编排器（等待 S4 `v2_1_pdqx` 最终隔离回执）**：
   - 清除 `STOPPED_CPU_ISOLATION_NOT_VERIFIED` 终态标记，将 `WAIT_CPU_ISOLATION` 门禁要求同步更新为 `receipt_pdq_isolation.json` 中 `status == ISOLATION_VERIFIED` 且 `isolation_protocol == v2_1_pdqx` + sealed full closure；
   - **严格保留不变**：
     - `window_start_utc = 2026-12-18T13:39:52Z`，`deadline_utc = 2026-12-25T13:39:52Z`（`deadline_epoch = 1798205992.0`）；
     - `old_v5_archived_blocked = true`（`BLOCKED_OLD_V5_ARCHIVED_NEVER_USE`）；
     - `v42_formal_authorization_preserved = true`（优先执行 V4.2 冻结先导，再按门禁进入 SC-VRR / Fixed-V5 统一对比）；
     - `sc_vrr_closure_sha = 12755337e5a80f30d83fec3a5ee6b4c5c1962869`、`fixed_v5_base_sha = 118c483f2f9ceeb2f93e56a798e12ace97f64bd1`、`max_llm_backward_steps = 0`、`max_retriever_backward_steps = 20480`、`phase1_cap_seconds = 2700.0`、`phase2_conditional_cap_seconds = 25200.0`。
3. **核验 Watchdog 守护进程存活并同步巡检双编排器**：
   ```bash
   # 核验 Watchdog、CPU 编排器与 GPU 编排器三进程同时存活，并推送恢复快照至 GitHub
   if [ -f /home/bn/videoufo_research/unattended_watchdog/daemon.pid ]; then
     echo "WATCHDOG_PID=$(cat /home/bn/videoufo_research/unattended_watchdog/daemon.pid)"
     ps -p "$(cat /home/bn/videoufo_research/unattended_watchdog/daemon.pid)" -o pid,etime,cmd || true
   fi
   crontab -l | grep -i watchdog || true
   ```
   确保 Watchdog 守护进程（及 cron 兜底拉起）处于运行状态，持续巡检 CPU 编排器、GPU 编排器与定时 GitHub 快照推送。
