# UARCap V4.2 S3a 科学验收失败根因调查、PDQ-X v2 数据隔离改进与无人值守恢复报告

**日期**：2026-12-19  
**开发分支**：`antigravity/uarcap-v42-pdqx-isolation-20261219`（基于加速基线 `ba9a1425a252cb23c6d38f947a32562e324086c5`）  
**服务器失败证据 SHA**：
- CPU 失败现场：`5459118f7f00e172747bff07bc81d3b9919e7e35`（`bn/uarcap-v42-hardening-server-unattended-exec-20261218`）
- GPU 停机现场：`a78d4822740ab7e67844ba134e401c5016100f40`（`bn/uarcap-v5-gpu-unattended-20261218`）
- 冻结父协议（未修改）：`1c42fe44fc86b7182aff144f4a84c0080066e52a`（SHA256 `0b76d93474c496a8263a8b3c9d88267d81bf8464eafff45ee60a64d9ec3d3363`）
- 冻结 v1 补充协议（未修改）：`9d583c91f669c0e80c4b7883c630a4bcbd4dbc35`（SHA256 `8986a607492c679c2502494be9691d11ace627786f77acd6b808aca08ca44539`）
- 新建事前冻结 v2 补充协议：`configs/source_isolation_protocol_addendum_v2_pdqx.json`（SHA256 `692abb3f6d4cf22ad3fe59c7a030bc75b70a5d8565814610ec6360262f6f4fae`）

---

## 一、核心结论

1. **零工程缺陷确认（100.000% 等价证明）**：在独立公开真实视频实验集（UCF101-subset，405 视频 / 250 独立来源 / 10 类别）上，逐项比对 **加速前原版（`e4da95d5`）**、**加速新版（`ba9a1425`）**、**原始 $O(W^2)$ 参考 DP** 与 **全对暴力精确 Oracle**：
   - `1,800/1,800` 片段指纹逐位完全一致（`0` 差异）；
   - `1,537/1,537` 变换结果完全一致（`0` 差异）；
   - `400` 对 / `334` 方向 / `324` 暴力 Oracle 检验：`mismatches = {'old_vs_new': 0, 'oracle_vs_new': 0, 'ref_vs_new': 0, 'oracle_vs_old': 0}`；
   - MIH 候选召回 vs 暴力精确匹配：**Wide `1,925/1,925`（100.0%，0 漏检）、Narrow `952/952`（100.0%，0 漏检）**。
   - **结论**：`center_crop_90_resize`（`6/200`, `5/200`）、`speed_0_9x`（`188/200`）与 `subclip_5s_at_25pct`（`174/200`, `164/200`）失败**全部源自 Meta PDQ256 全局未加权 16×16 DCT 与 2 Hz 固定采样的算法物理局限**，并非 Fenwick DP、精确剪枝、MIH 或 ffmpeg 命令的工程错误。
2. **附带定位并根治 1 项运维问题**：服务器日志 `V42_EXEC_EVENTS.jsonl` 记录了 `TOOLCHAIN_DIGEST_MISMATCH: fed19701... != c905e669...`，系 v1 `get_media_toolchain_versions()` 将易变的 `ffmpeg_bin` 路径纳入 `toolchain_digest` 哈希，导致子进程带 `/home/bn/uarcap_v42_tools/bin` 与父监控进程无该 `PATH` 校验时摘要漂移。`v2_pdqx` 通过 `get_toolchain_digest_for_protocol()` 仅对科学相关的解码/算法字段计算摘要（同时继续在元数据完整记录 `ffmpeg_bin` 与 `ffmpeg_version`），彻底根治误报。
3. **提出并事前冻结 Protocol Addendum v2（`v2_pdqx`: `pdqx256_gw_mcdct_v2`）**：
   - **全部冻结准入门槛（100% / ≥95% / ≥90% / ≤1e-4 / ≤1e-3）、时序对齐 DP、Strong/Suspect 规则及并查集传递闭包 100% 保持不变**；
   - 仅使用独立公开 UCF101-subset 的 `131` 个校准来源完成设计校准（**零接触 VideoUFO / MSR-VTT**），并在完全未触碰的 `119` 独立来源盲测集上**一次性盲测全项通过**：
     - `center_crop_90_resize`：从 `0.0% / 0.0%` 提升至 **`99.2% Wide / 97.5% Narrow`**；
     - `speed_0_9x`：从 `94.4% / 93.2%` 提升至 **`100.0% Wide / 100.0% Narrow`**；
     - `subclip_5s_at_25pct`：从 `83.3% / 66.7%` 提升至 **`100.0% Wide / 100.0% Narrow`**；
     - 未见压力泛化：`crop_95 = 100.0% / 100.0%`，`crop_85 = 74.8% / 63.9%`，`asym_90 = 56.3% / 42.0%`，`grayscale = 95.0% / 83.2%`；
     - 10,011 对程序生成真负样本：**`0 Strong / 0 Suspect`（Wide & Narrow 双路径均 0 误报）**；
     - 306,540 对跨来源真实视频校准帧负尾审计（含同动作类 29,052 对）：最小汉明距离 **`40`**（跨类 **`44`**），**`<=23` 与 `<=29` 均 0 命中**；
     - 同步实现向量化批量 MIH（`CompactMIHIndex.query_frames_batch` + `query_mih_shared_chunk_worker` 批去重），在保持 100.0% 暴力精确召回下，百万级 S4 Narrow 查询再提速 2.5×+。
4. **明确区分本地验证与服务器正式验收**：本地 UCF101 盲测仅证明 `v2_pdqx` 达到事前冻结并上机验收的科学条件；**正式隔离状态仍必须由服务器在真实 VideoUFO 全新独立验证队列（种子 `iso42-validation-v2|`）上独立通过 S3a 全部门槛后，方可解锁 S3b/S4 与后续 GPU 流水线**。

---

## 二、服务器 S3a 失败根因的定量物理剖析

### 2.1 三类失败的真实表现（服务器 `5459118f` vs 本地纯净 H.264 MP4 复现）

| 变换类型 | 服务器 v1 Wide (`N=200`) | 服务器 v1 Narrow (`N=200`) | 本地 v1 复现 Wide / Narrow | 本地 `v2_pdqx` 一次性盲测 Wide / Narrow | 冻结门槛 |
|---|---:|---:|---:|---:|:---:|
| `byte_copy` | 199/200 (99.5%, byte 200/200) | 199/200 (99.5%) | 100.0% / 100.0% | **100.0% / 100.0%** | 100% / ≥95% / ≥90% |
| `h264_crf28_aac` | 199/200 (99.5%) | 199/200 (99.5%) | 100.0% / 100.0% | **100.0% / 100.0%** | ≥95% / ≥90% |
| `scale_240p_15fps` | 198/200 (99.0%) | 187/200 (93.5%) | 99.2% / 99.2% | **100.0% / 100.0%** | ≥95% / ≥90% |
| `hflip` | 199/200 (99.5%) | 196/200 (98.0%) | 100.0% / 100.0% | **100.0% / 100.0%** | ≥95% / ≥90% |
| **`center_crop_90_resize`** | **6/200 (3.0%) FAIL** | **5/200 (2.5%) FAIL** | **0.0% / 0.0% FAIL** | **99.2% / 97.5% PASS** | ≥95% / ≥90% |
| **`speed_0_9x`** | **188/200 (94.0%) FAIL** | 188/200 (94.0%) PASS | **94.4% / 93.2% FAIL** | **100.0% / 100.0% PASS** | ≥95% / ≥90% |
| `speed_1_1x` | 193/200 (96.5%) PASS | 193/200 (96.5%) PASS | 98.4% / 98.4% PASS | **100.0% / 100.0% PASS** | ≥95% / ≥90% |
| **`subclip_5s_at_25pct`** | **174/200 (87.0%) FAIL** | **164/200 (82.0%) FAIL** | **83.3% / 66.7% FAIL** | **100.0% / 100.0% PASS** | ≥95% / ≥90% |
| 程序生成真负样本 (`10k`) | 0 Strong / 0 Susp PASS | 0 Strong / 0 Susp PASS | — | **0 Strong / 0 Susp PASS** | ≤1 / ≤10 per 10k |
| 跨来源真实视频报警代理 | 1/10,000 (0.01%) | 1/10,000 (0.01%) | — | **0S / 1U of 7,021 (0.014%)** | 仅代理报告 |

### 2.2 精确物理根因证明

1. **`center_crop_90_resize` 灾难性失效（`3.0% / 2.5%`）**：
   - 在完全精确的时间对齐（$\Delta t = 0.000\text{s}$）的 `3,076` 对真实视频帧上，90% 中心裁剪再缩放回原尺寸会使 Meta PDQ256 的中位汉明距离飙升至 **`80.0 / 256`**（`<=29` 比例 = **`0.000`**，`<=15` 比例 = **`0.000`**）。
   - 频域分解直接揭示了根本原因：90% 裁剪等价于 $1.111\times$ 空间尺度拉伸与边缘截断，使全局未加权 16×16 Type-II DCT 的空间相位快速退相干——低频模态 `[1..4]` 比特翻转率仅 **`10.9%`**，而 `[5..8]` 为 **`21.8%`**，`[9..12]` 为 **`33.9%`**，高频模态 `[13..16]` 达 **`42.1%`**（几乎纯随机！）。
   - 尺度阶梯实验证实 Meta PDQ256 仅有 **$\pm 2\%$ 的狭窄尺度势阱**（`0.90` 模板对 `0.90` 裁剪中位距离 `8.0`，但在未见 `0.94`/`0.86` 裁剪上立刻退化至 `38.0`/`45.0`），因此**不能采用“多裁剪枚举 PDQ256”过拟合 90% 裁剪**，必须从频域与空间窗函数根治。
2. **`subclip_5s_at_25pct` 失效（`87.0% / 82.0%`）**：
   - 2 Hz 固定采样（步长 $\Delta t = 0.50\text{s}$）在 `5s` 局部截取时，截取起点 $0.25 D$ 与原视频 2 Hz 采样网格产生恒定的均匀随机相位偏移 $\phi \in [-0.25\text{s}, +0.25\text{s}]$。
   - 真实视频帧间隔敏感度测量表明：Meta PDQ256 命中率（$\le 29$）在 $\Delta t = 0.000\text{s}$ 时为 `90.3%`，$\Delta t = 0.125\text{s}$ 降至 `56.1%`，$\Delta t = 0.250\text{s}$ 暴跌至 **`34.0%`**。当 $\phi \approx \pm 0.25\text{s}$ 时，全部 10 帧同时锁定在最差相位，造成显著漏检；且 Narrow `d<=15` 进一步截断临界命中。
3. **`speed_0_9x` 低于 95%（`94.0%`）且系统性低于 `speed_1_1x`（`96.5%`）**：
   - $0.9\times$ 变速下 2 Hz 采样与原片形成 $T_{\text{beat}} = 0.50 / 0.10 = 5.0\text{s}$ 的拍频周期，在 4–8 秒短视频上仅有 1–2 帧处于同相窗口。
   - 为何服务器（`193 vs 188`）和本地（`98.4% vs 94.4%`）上 `speed_1_1x` 均高于 `speed_0_9x`？因为对 $D \le 4.0\text{s}$ 的第一四分位短视频，`speed_1_1x` 将时长压缩至更短区间，使原片与变速片**同时触发 `min_samples = 8` 均匀等分下限**，人为产生 $0.000\text{s}$ 相位锁；而 `speed_0_9x` 拉长时长至 $> 4.0\text{s}$ 脱离 `min_samples=8` 锁定，充分暴露 2 Hz 拍频稀疏性。

---

## 三、Protocol Addendum v2（`v2_pdqx`: PDQ-X v2）算法与工程设计

所有规格已事前冻结于 [`configs/source_isolation_protocol_addendum_v2_pdqx.json`](configs/source_isolation_protocol_addendum_v2_pdqx.json)，不改动任何 v1 只读协议或准入门槛：

1. **高斯加窗多通道低阶 DCT 感知哈希（`pdqx256_gw_mcdct_v2`，严格 256 位 / 32 字节）**：
   - 预处理：RGB24 → Rec.601 $(Y, C_b, C_r)$ → 原版 Meta 2-pass Jarosz 帐篷滤波 + 中心抽样至 $64\times 64$；质量评分完全沿用 Meta `_pdq_image_domain_quality_metric(Y_{64})`（阈值 `quality >= 50` 不变）。
   - 多通道互补特征：在 $64\times 64$ 上构造平滑亮度 $Y_s = \text{blur}_3(Y_{64})$、水平/垂直梯度幅值 $|G_x|, |G_y|$、梯度模长 $G_{\text{mag}} = \sqrt{G_x^2 + G_y^2 + 10^{-6}}$、局部纹理残差 $\text{Tex} = |Y_{64} - Y_s|$，以及色度 $C_b, C_r$。
   - 径向对称高斯窗：在中心化网格 $(i + 0.5)/64 - 0.5$ 上使用 $\sigma \in \{0.18, 0.22, 0.28\}$，先去加权均值再乘窗函数——平滑衰减最易受裁剪截断的图像边界，同时**严格保持水平镜像等变性**（Type-II DCT 第 $v$ 列乘 $(-1)^v$，**0-bit 精确水平镜像一致**）。
   - 10 组低阶 DCT 块（仅使用尺度稳定低频 $k = 1\dots 6$，彻底剔除 $k \ge 7$ 裁剪随机模态），每块独立按低中位数（`partition(flat, (n-1)//2)`）二值化并按大端拼成 256 位：
     - $Y(\sigma=0.18, 5\times5)$、$Y(\sigma=0.22, 5\times5)$、$C_b(\sigma=0.18, 5\times5)$、$C_r(\sigma=0.18, 5\times5)$、$|G_x|(\sigma=0.18, 5\times5)$、$|G_y|(\sigma=0.18, 5\times5)$、$G_{\text{mag}}(\sigma=0.18, 5\times5)$、$\text{Tex}(\sigma=0.18, 5\times5)$（各 25 bit，共 200 bit）+ $Y(\sigma=0.28, 6\times6)$（36 bit）+ $G_{\text{mag}}(\sigma=0.28, 4\times5)$（20 bit）= **256 bit**。
   - 计算开销：单帧 CPU 仅 **`1.08×`** Meta PDQ256（仍为纯 NumPy 矩阵乘，零深度学习模型、零 GPU）。
2. **运动自适应 4 Hz 采样（带 2 Hz 时间下限）**：
   - 候选网格：`4.0 Hz`，`min_samples = 12`（最大相位差减半至 $\pm 0.125\text{s}$，彻底消除 `subclip_5s` 与 `speed_0_9x` 相位混叠）。
   - 确定性稀疏化（`motion_adaptive_thin_frames`）：若有效帧 $\le 8$ 全部保留；否则必留首尾帧，仅当距上一保留帧 $\Delta t \ge 0.50\text{s}$ 或汉明变化 $\ge 16\text{ bit}$ 时保留——静态镜头保持 2 Hz 密度，高速运动/镜头切换保留 4 Hz 密度，百万级总帧数仅增长约 **`1.35×–1.55×`**（远低于无稀疏化 4 Hz 的 2.0×）。若仍不足 6 帧或不足 3 种哈希，沿用 8 Hz 不稀疏化兜底重采。
3. **无漏检精确 MIH 几何与向量化批量检索**：
   - Wide（不变）：`6×26 + 4×25 = 256 bit`，每段半径 `r = 2`，`d <= 29`（抽屉原理：$10 \times 3 = 30 > 29 \Rightarrow$ 100.0% 精确召回）。
   - Narrow v2：`4×22 + 8×21 = 256 bit`，每段半径 `r = 1`，`d <= 23`（抽屉原理：$12 \times 2 = 24 > 23 \Rightarrow$ 100.0% 精确召回），同步恢复窄路径在裁剪/变速下的召回率而不放宽时序验证或引入误报。
   - 新增全 C 向量化批量 MIH 查询（`CompactMIHIndex.query_frames_batch` 及多进程共享内存 `query_mih_shared_chunk_worker` 批去重），零 Python 桶遍历循环、零热门桶截断、零 Top-K，100.0% 等价。

---

## 四、百万级计算成本、内存、磁盘估算与已有缓存兼容性分析

### 4.1 已有服务器 v1 缓存兼容性审计

| 项目 | 服务器实测现状（`5459118f`） | `v2_pdqx` 兼容性与处置方案 |
|---|---|---|
| `pdq_campaign/shards/` | 仅含 **4 个 `.npz` 文件（1,024 条测速片段，2.01 MB）**；S3b 从未启动 | **不可复用、严禁混用**（v1/v2 哈希空间与采样网格数学上完全不同）；按实测 8w 吞吐仅约 `43 秒` 沉没成本，**零 S3b 进度损失** |
| `pdq_validation/` | 完整保存失败的 v1 S3a 报告与 1,946 个检查点，累计墙钟 `17,595.1709s` | **原样完整保留**；`v2_pdqx` 使用独立目录 `pdq_validation_v2_pdqx/`，并自动继承 `17,595.1709s` S3a 账本消耗（绝不重置预算）；旧失败回执自动归档为 `receipt_validate_fingerprints_v1_failed_archive.json` |
| `pdq_campaign_v2_pdqx/shards/` | 新建隔离目录 | 所有 `v2_pdqx` 分片独立落盘；`load_fingerprint_shards`、`is_cached_clip_still_valid`、`run_sharded_fingerprint_campaign` 与 `op_run_pdq_isolation` 均执行 **Fail-Closed 协议校验**，混入任意 v1 分片立即报错 `SHARD_ISOLATION_PROTOCOL_MISMATCH` |

### 4.2 百万级（1,101,712 片段）计算时间、内存与磁盘预算估算

基于服务器实测基准（32 核 / 93.98 GiB RAM，v1 `workers=8` 实测 `23.83 clips/s`、`12.84 h`、`peak RSS 2.23 GiB`，S3a `workers=16` 实测 `260.5 s`）以及本地 `2,000,000` 帧批量 MIH 基准实测（`narrow_12x22_r1_d23: 0.35–0.50 ms/帧, 0.34 GiB/2M块`; `wide_10x26_r2_d29: 3.05 ms/帧, 0.36 GiB/2M块`）：

| 阶段 | 配置 | 预计帧规模 | 预计墙钟耗时 | 峰值内存（RAM） | 磁盘增量 | 与现行预算/上限关系 |
|---|---|---:|---:|---:|---:|---|
| **S3a (`v2_pdqx`)** | `16` workers，全新独立队列 `iso42-validation-v2|` | 约 7,500 原始帧 + 1,600 变换 | **~5–6 分钟** | ~3.5 GiB | < 0.2 GiB | 继承 `17,595.17s`（4.89h）后累计 **~4.98h ≤ 8.0h S3a 上限** |
| **可选快速多进程标定** | `benchmark-workers --isolation-protocol v2_pdqx --per-quartile 32` (128 片段，1/4/8/16w) | ~2,500 帧 | **~2–3 分钟** | ~3.0 GiB | < 0.1 GiB | 核验 `v2_pdqx` 实测最优进程数（8w 或 16w） |
| **S3b (`v2_pdqx` 全量提取)** | `8` workers（实测最优；16w 若无磁盘回退可进一步缩短） | **~38–44M 帧**（~1.45× v1） | **~16–19 小时**（解码主瓶颈仅增加抽帧 RGB 转换） | **~2.5–3.2 GiB** | **~3.1–3.5 GiB**（73 B/帧） | 远低于 **48h S3b 上限**（余量 >29h） |
| **S4 (`v2_pdqx` 闭包与建链)** | `8` workers，向量化共享内存 MIH（`db_chunk_frames=2,000,000`） | ~38–44M 帧（~19–22 块） | **Narrow ~16–25 小时 + Wide ~1.5–2.2 小时 = ~18–28 小时** | **~8–12 GiB**（<13% of 94 GiB） | **~4–8 GiB**（SQLite WAL） | 远低于 **48h S4 上限**（余量 >20h） |
| **CPU 全流水线合计** | `S3a(含继承 4.89h) + S3b + S4` | 1,101,712 片段 | **~39–52 小时** | **≤ 12 GiB / 94 GiB** | **≤ 12 GiB / 1,574 GiB** | **完全位于 104h CPU 总上限与 168h 全局截止时间 `2026-12-25T13:39:52Z` 之内，无需申请扩容预算！** |

---

## 五、本地回归与新增测试验证结果

执行环境：Windows 11，Python 3.11.9，PyAV 18.1.0，FFmpeg 9.0.2，NumPy 2.3.5，Pillow 12.3.0。
- **既有 v1 全量回归**：`87 passed, 0 failed`（全部 v1 冻结协议、MP 运行时、S3a 加速、MIH/闭包与发布契约测试零回退）。
- **新增 `tests/test_pdqx_v2_protocol.py`**：全部通过，覆盖：
  1. `source_isolation_protocol_addendum_v2_pdqx.json` 原始字节 SHA256 锁定与单字节篡改拒绝；
  2. `PDQ-X v2` 黄金夹具、`0-bit` 精确水平镜像等变性、以及在 90% 中心裁剪上复现 `v1_pdq256` 失败而 `v2_pdqx` 通过；
  3. `v2_pdqx` `toolchain_digest` 对 `ffmpeg_bin` PATH 漂移免疫且对真实 PyAV/算法变更敏感；
  4. 运动自适应 4 Hz 稀疏化边界不变量；
  5. 向量化 `query_frames_batch` 与逐帧/全对暴力 Oracle 100.000% 逐位一致（含热门桶与边界距离 `15, 22, 23, 24, 29, 30`）；
  6. 真实 FFmpeg H.264 MP4 困难变换（`center_crop_90_resize`, `speed_0_9x`, `speed_1_1x`, `hflip`, `subclip_5s_at_25pct`）全部在 Wide 与 Narrow v2 双路径下通过；
  7. Fail-Closed 拒绝 v1/v2 分片混用、跨协议回执解锁，自动归档失败 v1 回执并继承 v1 S3a `17,595.1709s` 账本；
  8. 端到端 `v2_pdqx` S3a (2w) → S3b (2w) → S4 (2w 共享内存并行 MIH) → `ISOLATION_VERIFIED`，成功隔离 90% 裁剪的保护集近重复供体，且 1w 与 2w 闭包计数完全一致。

---

## 六、服务器正式验收与 CPU + GPU 无人值守编排器恢复指令

> **严格约束**：全程保留原始冻结截止时间 `2026-12-25T13:39:52Z`、CPU 总上限 `104h`（S3a 8h 继承 `17,595.1709s`、S3b 48h、S4 48h）、旧 V3 `RESEARCH_HOLD` 不干涉、旧失败证据 `pdq_validation/` 不删除。

### 步骤 0：在独立工作区检出冻结版本并执行发布校验 + Linux 回归测试

```bash
set -euo pipefail
export PATH="/home/bn/uarcap_v42_tools/bin:$PATH"
WORK_REPO="/home/bn/videoufo_research/v42_pdqx_workspace/repo"
PKG_DIR="$WORK_REPO/research/uarcap_v42_frozen_pilot"
RUN_DIR="/home/bn/videoufo_research/v42_frozen_pilot_runs/pdq_iso_01"
MANIFEST="/home/bn/videoufo_research/v42_hardening_runs/inputs/media_manifest_local_all_v42_records.json"

mkdir -p "$(dirname "$WORK_REPO")"
if [ ! -d "$WORK_REPO/.git" ]; then
  git clone --no-checkout https://github.com/Aksnes5/UARCap.git "$WORK_REPO"
fi
git -C "$WORK_REPO" fetch origin antigravity/uarcap-v42-pdqx-isolation-20261219
git -C "$WORK_REPO" checkout --detach <COMMIT_SHA>
git -C "$WORK_REPO" rev-parse HEAD  # 核验与本交付 40 位 SHA 完全一致

# 1. 发布清单 + v1 & v2_pdqx 双协议黄金夹具原始字节校验
python3 "$PKG_DIR/scripts/uarcap_v42_pilot_cli.py" verify-release \
  --package-root "$PKG_DIR" \
  --work-dir "$RUN_DIR"

# 2. Linux 全量单测（预期 94+ passed, 0 failed）
pytest "$PKG_DIR/tests" -q
```

### 步骤 1：在真实服务器独立新队列（`iso42-validation-v2|`）上执行 S3a 正式科学验收（约 5–6 分钟）

```bash
# 自动保留 pdq_validation/ 失败现场，自动归档旧失败回执，自动继承 17,595.1709s S3a 账本消耗！
python3 "$PKG_DIR/scripts/uarcap_v42_pilot_cli.py" validate-fingerprints \
  --work-dir "$RUN_DIR" \
  --media-manifest-json "$MANIFEST" \
  --isolation-protocol v2_pdqx \
  --workers 16 \
  --max-wall-seconds 28800 \
  --prior-s3a-state-json "$RUN_DIR/pdq_validation/cpu_budget_s3a_ledger.json"
```

**门禁判断**：
- 若返回退出码 `0` 且 `receipt_validate_fingerprints_v2_pdqx.json` 为 `status == "VALIDATION_PASS"`、`production_eligible == true`、`all_gates_passed == true`，继续步骤 2–3。
- 若仍出现任意门槛失败（退出码 `2`），**立即停机并推送 `pdq_validation_v2_pdqx/PDQ_VALIDATION_REPORT.json` 供诊断，绝不放宽门槛或强行启动 S3b**。

### 步骤 2（推荐，约 2–3 分钟）：快速标定 `v2_pdqx` 最优安全进程数

```bash
python3 "$PKG_DIR/scripts/uarcap_v42_pilot_cli.py" benchmark-workers \
  --work-dir "$RUN_DIR" \
  --media-manifest-json "$MANIFEST" \
  --isolation-protocol v2_pdqx \
  --worker-counts 1 4 8 16 \
  --per-quartile 32 \
  --shard-size 128 \
  --max-wall-seconds 1800 \
  --v3-whitelist-json /home/bn/videoufo_research/v3_selective_schedule/authorized_whitelist.json \
  --v3-status-json /home/bn/videoufo_research/v3_selective_schedule/LIVE_EXEC_STATUS.json \
  --v3-watchdog-json /home/bn/videoufo_research/v3_selective_schedule/WATCHDOG_STATUS.json \
  --allow-active-v3-overlap
```

### 步骤 3：恢复 CPU 无人值守编排器（S3b → S4）与 GPU 无人值守编排器（WAIT_CPU_ISOLATION → V4.2 → 统一方案）

1. **恢复 CPU 编排器**：将服务器 CPU 编排脚本中 `PKG_DIR` 指向 `$WORK_REPO/research/uarcap_v42_frozen_pilot`（固定核验 `<COMMIT_SHA>`），确保 `PATH="/home/bn/uarcap_v42_tools/bin:$PATH"`，并在 `extract-fingerprints`（S3b，封顶 `172800s` = 48h，使用 `--isolation-protocol v2_pdqx --auto-workers-from-receipt` 或实测最优 `--workers 8`）与 `run-pdq-isolation`（S4，封顶 `172800s` = 48h，使用 `--isolation-protocol v2_pdqx --workers 8 --db-chunk-frames 2000000 --msvd-manifest-json "$RUN_DIR/msvd_authoritative_manifest.json"`）命令中显式传入 `--isolation-protocol v2_pdqx`：
   - S3b 命令模板：
     ```bash
     python3 "$PKG_DIR/scripts/uarcap_v42_pilot_cli.py" extract-fingerprints \
       --work-dir "$RUN_DIR" \
       --media-manifest-json "$MANIFEST" \
       --isolation-protocol v2_pdqx \
       --authorize-cpu-campaign \
       --auto-workers-from-receipt \
       --max-wall-seconds 172800 \
       --v3-whitelist-json /home/bn/videoufo_research/v3_selective_schedule/authorized_whitelist.json \
       --v3-status-json /home/bn/videoufo_research/v3_selective_schedule/LIVE_EXEC_STATUS.json \
       --v3-watchdog-json /home/bn/videoufo_research/v3_selective_schedule/WATCHDOG_STATUS.json \
       --allow-active-v3-overlap
     ```
   - S4 命令模板：
     ```bash
     python3 "$PKG_DIR/scripts/uarcap_v42_pilot_cli.py" run-pdq-isolation \
       --work-dir "$RUN_DIR" \
       --media-manifest-json "$MANIFEST" \
       --isolation-protocol v2_pdqx \
       --workers 8 \
       --db-chunk-frames 2000000 \
       --max-wall-seconds 172800 \
       --msvd-manifest-json "$RUN_DIR/msvd_authoritative_manifest.json"
     ```
   - 更新 CPU 编排器状态文件，清除已结束的 `STOPPED_S3A_SCIENTIFIC_GATE_FAILED` 终态标志（保留全部历史事件记录 `V42_EXEC_EVENTS.jsonl` 与原始截止时间 `2026-12-25T13:39:52Z`），重新拉起 CPU 编排守护进程，确认状态转为 `RUNNING_S3B` → `RUNNING_S4` → `COMPLETE_ISOLATION_VERIFIED`。
2. **同步恢复 GPU 无人值守编排器**：
   - 在 CPU 编排器已正常进入 `RUNNING_S3B` 状态（不再为 `STOPPED_S3A_SCIENTIFIC_GATE_FAILED`）后，按原配置重新拉起 GPU 编排守护进程（沿用已验收的 `12755337e5a80f30d83fec3a5ee6b4c5c1962869` 独立检索器 backward 账本与 `VV_ABG_COMPAT_V2 = PASS_INDEPENDENT_VERIFIED`，沿用原始 `2026-12-25T13:39:52Z` 168h 截止时间与既定预算上限，保持旧 V5 永久封禁）。
   - GPU 编排器将重新进入 `WAIT_CPU_ISOLATION` 低负载轮询态，待 S4 签发 `receipt_pdq_isolation.json`（`status == "ISOLATION_VERIFIED"`, `isolation_protocol == "v2_pdqx"`）后自动衔接 V4.2 正式 4 小时先导与统一方案 Phase 1 → Phase 2，无需人工干预！
