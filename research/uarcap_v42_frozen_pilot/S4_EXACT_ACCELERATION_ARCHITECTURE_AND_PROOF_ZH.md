# UARCap V4.2 S4 百万级 PDQ-X v2.1 精确加速后端架构、数学等价性证明与服务器验收规范

- **对应服务器瓶颈审计基线**：`bn/uarcap-v5-gpu-unattended-20261218` @ `33f510188ff827b5b59c834a2d7a4dce83af2426`（`S4_PROGRESS_AUDIT_20261220.json` / `.md`）
- **绑定冻结科学协议**：
  - V4.2 最终科学锁：`1c42fe44fc86b7182aff144f4a84c0080066e52a`（SHA256 `0b76d93474c496a8263a8b3c9d88267d81bf8464eafff45ee60a64d9ec3d3363`）
  - PDQ-X v2.1 隔离协议补充：`3aa4f07c7026d88163222749f4f0e818a496f552`（SHA256 `e875eb38346d4757506e7d02f1c15612eaff8ab5bd67004bdd438c5d07e8ea24`）
- **独立执行后端补充协议（不覆盖旧冻结协议）**：`configs/s4_exact_backend_acceleration_addendum_v2_1_gpu.json`（SHA256 `b406e2544d3c2239979ebd3d28cf28861dcc405c350778bc9918c5a2ee781dbd`）
- **核心原则**：纯计算后端等价加速，**100.000% 保留 PDQ-X v2.1 科学隔离标准**。零热门桶截断、零 Top-K 上限、零近似召回、零阈值修改、零时序 DP / 破平局规则改动、零视角或 Wide 闭包跳过。

---

## 1. 生产瓶颈根因量化复盘

基于服务器实测审计 `S4_PROGRESS_AUDIT_20261220.json`（实测数据规模：`1,082,151` donor OK clips / `39,740,313` frames；含受保护锚点全库约 `1,094,000` OK clips / `40.3M` frames）：

| 瓶颈根因 | 旧 CPU S4 实现机制 | 真实服务器测量后果 |
|---|---|---|
| **199 次全量查询重扫** | `db_chunk_frames=200,000` 将 39.74M 帧切为 199 个 DB 分块，每块重扫全部 79.48M 查询帧（`orig+mirror`） | 仅 `narrow_donor_mih` 主路径就需 $199 \times 79.48\text{M} \times 268 \approx 4.24 \times 10^{12}$ 次 CSR 二分查找；实测 **18.8 min/chunk** → 主路径约 **62.4h**，叠加 `aux_crop90`（约 49h）与 Wide 闭包总计 **>115–150h**，远超 48h 预算上限 |
| **每块重复 Pickle IPC** | 24 进程每次分块重新 pickle 全部查询哈希切片 | 前 41 块累计 IPC 已达 **108.5 GB**（199 块约 **527 GB**） |
| **2× 对称冗余枚举** | `donor × donor` 同时枚举 `(u, v)` 与 `(v, u)` | 主路径 `orig <-> orig` 计算量凭空翻倍 |
| **验证积压** | 全部分块扫完才排空 `pending_candidates` | 41 块已积压 **318 万**候选对（预计总计 ~1540 万对），`verified_pairs = 0` |
| **零分块断点** | `narrow_queried` 仅在全部 199 块及 aux 全部完成后才写入 | 到达 48h 预算上限停机时 `narrow_queried = 0`，重启必须从第 0 块重跑 |

同时，服务器拥有闲置的 **NVIDIA RTX A6000（48 GB GDDR6, SM 8.6, 768 GB/s）**、**32 核 CPU** 与 **93 GB 内存**（运行环境：`CPython 3.10.8` + `PyTorch 2.2.0+cu121`）。

---

## 2. 候选后端架构对比与选型

| 方案 | 索引结构 | 显存占用（40.3M 帧） | 查找复杂度 | 结论 |
|---|---|---|---|---|
| **方案 A：旧分块 CSR 搬上 GPU** | 仍拆 199 块，在 GPU 上做 `searchsorted` | ~1.5 GB | $199 \times O(\log U)$，仍做 4.24 万亿次二分 | **否决**：未消除 199× 复杂度倍增 |
| **方案 B：全 12 段同时常驻显存** | 12 段排序表与桶偏移同时驻留 VRAM | `12 × 1.6 GB ≈ 19.2 GB` + 原数据 `5.2 GB` = `~25 GB` | $O(1)$ | **次优**：显存占用偏大且构建后跨段局部性差 |
| **方案 C：全局按段直接寻址 Direct-Address GPU MIH + 流水线两阶段验证（最终采用）** | **每次仅在显存中构建 1 个段 $s$ 的全局排序表**（全 39.74M/40.3M 帧），使用完立即释放再建下一段 | **峰值 ~7.5–8.5 GB / 48 GB**（<18% 显存） | **$O(1)$ 直接数组索引**，彻底取消 199× 重扫与二分查找 | **最优**：兼具最小显存、最高带宽、逐单元原子断点与 100% 精确性 |

### 2.1 为何 PDQ-X v2.1 全部三套几何均可 O(1) 直接寻址

PDQ-X v2.1 的全部 MIH 段宽均 $\le 26$ bit：
- `narrow_primary`（12 段 `[22×4, 21×8]`, `r=1`, `d<=23`）：`bucket_offsets` 为 $(2^{22}+1)\times 4\text{B} = \mathbf{16\text{ MB}}$（22-bit）或 $\mathbf{8\text{ MB}}$（21-bit）。
- `aux_crop90`（10 段 `[26×6, 25×4]`, `r=1`, `d<=19`）：`bucket_offsets` 为 $(2^{26}+1)\times 4\text{B} = \mathbf{268\text{ MB}}$（26-bit）或 $\mathbf{134\text{ MB}}$（25-bit）。
- `wide_primary`（10 段 `[26×6, 25×4]`, `r=2`, `d<=29`）：同上 $\mathbf{268\text{ MB}}$ / $\mathbf{134\text{ MB}}$。
- 对于历史遗留 `v1_pdq256` 32-bit Narrow（段宽 $>26$）：自动切换精确 CSR + `torch.searchsorted` 路径，零溢出。

### 2.2 精确资源账本（40.3M 帧 / 1.094M 片段全量规模）

- **GPU 显存（RTX A6000 48 GB）**：
  - 全库 4 视角紧凑 `int64` 张量 `(40.3M, 4)`：`4 × 1.29 GB = 5.16 GB` + `clip_offsets` `8.8 MB`
  - 单段活跃索引：`sorted_hashes (1.29 GB)` + `sorted_f2c (0.16 GB)` + `sorted_keys (0.16 GB)` + `bucket_offsets (<= 0.27 GB)` = `<= 1.88 GB`
  - 工作单元缓冲（`out_pairs` + `hot_*` + 去重缓冲）：`~0.5–1.0 GB`
  - **总峰值显存：~7.5–8.5 GB（占 A6000 48 GB 显存 < 18%）**。（若在 `< 14 GiB` 小显存 GPU 上运行，自动切换流式查询块模式，峰值 `< 4.5 GB`。）
- **主机内存（93 GB）**：
  - 原始 shard 数组（4 视角 `uint8` + `pts`）：`5.19 GB`
  - 紧凑已验证键集合 `CompactVerifiedKeySet`（排序 `int64`，8 字节/对，1500 万对仅 `120 MB`，3000 万对仅 `240 MB`，较 Python `set` 节省 >10× 内存）
  - 8 进程 Stage-B CPU Worker（仅传输 `ub >= 3` 的稀疏片段，通常 `< 5 MB`/单元）
  - **总峰值主机内存：~7.5–9.0 GB（占 93 GB 内存 < 10%）**。
- **磁盘空间**：
  - 551 个 S3b 分片只读复用（0 新增）；
  - 新库 `pdq_isolation_store_v2_1_pdqx_accel.sqlite` 对 `STRONG`/`SUSPECT` 保留完整富 JSON，对 `NO_MATCH` 采用紧凑最小 JSON，体积较旧库缩减约 6×。

### 2.3 三级精确等价执行引擎（`src/uarcap_v42_pilot/s4_gpu_kernels.py`）

1. **Tier 1：融合 CUDA C++ JIT 扩展（`cuda_fused_ext`，通过 `load_inline` 编译并按源码 SHA 缓存）**：
   - 使用硬件 `__popcll` 在寄存器内直接完成 4×64-bit 256-bit 汉明计算，**零中间 `(q, fid)` 张量膨胀**。
   - **Warp 桶局部性合并访存**：`orig <-> orig` 查询直接遍历已排序的 `sorted_hashes`；非对称查询块按 `q_seg_keys` 在 GPU 排序（`<1 ms`）。线程映射采用 `qi = tid % Q, m_idx = tid / Q`，使同一 Warp 的 32 条线程共享相同掩码 `m_idx` 与相同/相邻桶键，触发 L1 广播命中并消除分支发散。
   - **双 Kernel 热门桶精确负载均衡**：普通 Kernel 处理 `1 <= blen <= 256`；任意 `blen > 256` 的探测绝不截断，而是记入 `hot_q / hot_start / hot_end` 队列，由专用 256 线程/块 `mih_probe_direct_hot_kernel` 协同步进扫描（单探测超过 100 万条目自动切分为多个子区间），彻底消除长尾 Warp 阻塞。
   - **溢出自愈零丢对**：一旦原子计数器 `out_count > max_out` 或 `hot_count > max_hot`，宿主自动扩容至精确需求容量（超过上限则对查询片或热门探测二分递归）并重放，数学上保证 **0 条命中丢失**。
2. **Tier 2：纯 PyTorch 精确回退（`torch_cuda` / `torch_cpu`，零 `nvcc` 依赖）**：
   - 严格兼容服务器 **`PyTorch 2.2.0+cu121`**（仅使用 `torch.int64 / int32 / uint8 / bool`，不使用 2.2 不存在的 `uint64/uint32/uint16`）。
   - 采用按 `max_expanded_pairs` 动态切分的有界微批展开，超大热门桶自动按子区间分片展开，零 OOM、零截断。
3. **Tier 3：纯 NumPy 精确回退（`numpy_cpu`，零 PyTorch 依赖）**：用于无 PyTorch 环境复核与回归。

所有后端在运行前均由 `verify_s4_kernel_backend_equivalence` 执行强制失败关闭自检。

---

## 3. 严格数学等价性证明

### 定理 1（全局按段直接寻址与多段全库精确 MIH 等价）
设 256-bit 哈希被无重叠划分为 $S$ 段，第 $s$ 段宽 $w_s$ 位（$\sum_s w_s = 256$），搜索半径为 $r$，总汉明距离阈值为 $D_{\max}$。PDQ-X v2.1 全部三套几何均满足鸽巢不等式 $S(r+1) > D_{\max}$：
- Wide：`10 × (2 + 1) = 30 > 29`
- Narrow：`12 × (1 + 1) = 24 > 23`
- Aux Crop90：`10 × (1 + 1) = 20 > 19`

对任意两帧 $u, v$ 若 $H_{256}(u, v) \le D_{\max}$，必存在至少一段 $s \in \{0,\dots,S-1\}$ 使得 $H_{w_s}(\text{seg}_s(u), \text{seg}_s(v)) \le r$。按段顺序构建包含**全部** DB 帧的精确桶表，枚举所有汉明重 $\le r$ 的异或掩码并对桶内**全部**条目检验完整 256-bit 汉明距离 $\le D_{\max}$，再跨段取片段对并集，其输出无序片段对集合与全库暴力枚举 **100.000% 严格相等**。 $\square$

### 定理 2（对称去重零漏检与非对称路径完备性）
1. **`narrow_donor_mih` 主路径 `orig <-> orig`（仅此路径启用规范对称去重）**：
   因 $H_{256}(O_u, O_v) \equiv H_{256}(O_v, O_u)$ 严格对称且查询集与 DB 集同为全体 `donor_ok` 原图帧，设两不同片段的帧 $u, v$ 在段 $s$ 排序表中的位置为 $p_u \ne p_v$、桶键为 $k_u, k_v$ 且满足 $H_{w_s}(k_u, k_v) \le 1$：
   - **情形 A（$k_u = k_v$，即 `mask == 0`）**：不妨设 $p_u < p_v$。当查询位于 $p_u$ 且 `mask == 0` 时，扫描范围 $[p_u + 1, \text{offset}[k_u + 1])$ 必包含 $p_v$，而 $p_v$ 不会反向访问 $p_u$ → 精确访问 **1 次**。
   - **情形 B（$H_{w_s}(k_u, k_v) = 1$）**：$k_u$ 与 $k_v$ 恰在唯一位 $b$ 不同，不妨设 $(k_u \mathbin{\&} (1 \ll b)) = 0$，则 $k_v = k_u \mid (1 \ll b)$ 且 $(k_v \mathbin{\&} (1 \ll b)) \ne 0$。当查询位于 $p_u$ 且 `mask = 1 << b` 时满足 $(k_u \mathbin{\&} \text{mask}) = 0$，扫描桶 $k_v$ 必包含 $p_v$；而查询位于 $p_v$ 时跳过 → 精确访问 **1 次**。
   因此无序对访问次数严格减少 **2.0×**，漏检率为 **0**。
2. **`narrow_donor_mih` 镜像子路径 `mirror -> orig`（非对称，不重建索引）**：
   直接复用同一段 $s$ 已建好的 `orig` 索引表，以全体 `donor_ok` 的 `mirror` 帧作为查询，执行**完整非对称探测**（全部 $1 + w_s$ 个掩码，仅过滤 `dc == qc`）。对任意两片段 $(u, v)$，同时检查 $(M_u, O_v)$ 与 $(M_v, O_u)$，**不依赖** $H(M_u, O_v) = H(O_u, M_v)$ 的对称假设（即使存在 DCT 中位数平局或偶宽度 0.5px 偏移也 100% 不漏检）。
3. **`narrow_donor_aux_crop90`（`crop90_{orig,mirror} -> full_orig`，严格非对称）**：
   跨尺度关系 $H(\text{crop90}(u), \text{full}(v)) \ne H(\text{full}(u), \text{crop90}(v))$ 本质非对称，因此**严禁**使用 `hit > query` 或规范自连接过滤，必须仅过滤 `dc == qc`，从而当 $u$ 匹配 $v$ 的裁剪或 $v$ 匹配 $u$ 的裁剪时，两种方向均 100% 被各自查询方向覆盖并归约为无序对 $(\min(u,v), \max(u,v))$。
4. **`wide_closure`（`frontier -> all_ok`，严格非对称）**：
   因 $\text{frontier}_R \subseteq \text{all\_ok}$ 为严格非对称集合，全部 3 条子路径（`full->full r=2 d<=29`、`full->c90 r=1 d<=19`、`c90->full r=1 d<=19`）均以非对称模式运行，并在每轮开始前持久化冻结 `frontier_R` 至 `wide_round_state`。 $\square$

### 定理 3（无符号溢出 SWAR 64-bit `int64` Popcount 正确性）
对任意 64-bit 有符号整数 $x \in [-2^{63}, 2^{63}-1]$，提取符号位 $t = (x \gg_{\text{arith}} 63) \mathbin{\&} 1 \in \{0, 1\}$ 并清零最高位得到 $v_0 = x \mathbin{\&} \text{0x7FFFFFFFFFFFFFFF} \ge 0$：
1. $v_1 = (v_0 \mathbin{\&} \text{0x5555...}) + ((v_0 \gg 1) \mathbin{\&} \text{0x5555...}) \le \text{0x6AAA...} < 2^{63}$；
2. $v_2 = (v_1 \mathbin{\&} \text{0x3333...}) + ((v_1 \gg 2) \mathbin{\&} \text{0x3333...}) \le \text{0x3444...} < 2^{63}$；
3. $c = (v_2 + (v_2 \gg 4)) \mathbin{\&} \text{0x0F0F...}$：最高字节 $\le 7$，其余 7 字节 $\le 8$，总和 $\le 63$；
4. 对 4 字 256-bit 异或结果两两字节相加 $c_0 + c_1$ 与 $c_2 + c_3$，每组 8 字节总和 $\le 2 \times 63 = 126 < 128$，乘以 $\text{0x0101010101010101}$ 后最高字节 $\le 126$（bit 63 恒为 0，**零有符号溢出**），右移 56 位即得 63-bit 精确汉明和，加回 4 个符号位和即得 256-bit 精确汉明距离。 $\square$

### 定理 4（Stage-A 精确上界 `ub < 3` 零假阴性剪枝）
在冻结 `_evaluate_alignment_rules` 中：
- `strong_full_short_clip` 要求匹配帧数 $m \ge 6$；
- `strong_contiguous_local_segment` 要求 $m \ge 10$；
- `suspect_monotonic_overlap` 要求 $m \ge 3$。

对任意按冻结规则 `(duration_sec, clip_id)` 规范化的 `(short, long)` 片段对，在任一视角与方向的帧对集合 $M = \{(i, j) : H(A_i, B_j) \le H_{\max}\}$ 上，任何严格单调 1-to-1 匹配序列 $\text{seq} \subseteq M$ 均满足：
$$m = |\text{seq}| \le \min\big(|\{i : \exists j,\ (i,j)\in M\}|,\ |\{j : \exists i,\ (i,j)\in M\}|\big) = \text{ub}(M).$$
当全部 6 个组合（主视角正常/镜像 $\le 29$；若 `v2_1_pdqx` 则追加 `short_c90` 对 `long_full` 与 `short_full` 对 `long_c90` 各正常/镜像 $\le 19$）均满足 $\text{ub}(M) < 3$ 时，必有 $m \le 2 < 3$，从而冻结 `verify_candidate_pair_dualscale_v21` **数学上必然返回 `NO_MATCH`**（假阴性率严格等于 **0.000%**）。对罕见的超长视频（`n_x > 1024` 或 `n_y > 1024`），CUDA Kernel 保守返回 `min(n_x, n_y)` 直接放行至精确 CPU DP。所有 `ub >= 3` 的候选对均进入原冻结精确 CPU 时序 DP 验证。 $\square$

---

## 4. 原子断点续跑、旧计算资产复用与只读交叉审计

1. **551 个 S3b 分片 100% 只读复用**：直接从 `pdq_campaign_v2_1_pdqx/shards/` 只读加载，不重跑一帧视频解码。
2. **旧 S4 SQLite 与预算账本零破坏**：
   - 新后端写入独立数据库 `pdq_isolation_store_v2_1_pdqx_accel.sqlite` 与独立账本 `cpu_budget_closure_accel_ledger.json`。
   - 旧 `pdq_isolation_store_v2_1_pdqx.sqlite` 与 `cpu_budget_closure_ledger.json` **100% 保持原样不修改**，并通过 `prior_ledgers` 只读继承已消耗工时。
   - **绝不因旧库中 318 万+ `pending_candidates` 跳过任何 MIH 扫描**（旧 `narrow_queried = 0`，缺少逐分块完成签收边界，跳扫会引入不可审计漏检风险）；而是在新后端完成后以 SQLite 只读 URI（`mode=ro`）执行 `pending_subset_cross_audit`，强制核验旧库中 **100.000%（0 漏检）** 候选对均被新加速后端独立重新发现。
3. **逐工作单元单事务 ACID 断点与实时 ETA**：
   - 每完成一个工作单元 `phase|subpass|s{seg}|b{blk}|q{q0}_{q1}`，在**单个 SQLite 事务**内同时写入全部 `verified_pairs` 与 `completed_work_units`，并原子更新 `S4_ACCEL_LIVE_PROGRESS.json`（含已完成/剩余单元与帧次、持续吞吐与近 10 单元滑动吞吐、真实测量 ETA、各阶段分项耗时、热门桶统计、峰值显存/内存/磁盘）。
   - 崩溃或超预算重启时绑定 `corpus_signature_sha256`、`isolation_protocol` 与 `query_block_frames`（不匹配即 fail-closed 拒绝混用），跳过已完成单元与整段，并在 `wide_round_state` 中恢复未完成的精确冻结 `frontier_R`。

---

## 5. 服务器零干扰实测验收与受控切换流程

> **重要纪律**：本方案在轻薄本完成代码实现与全部 CPU/PyTorch 逻辑等价、热门桶、非对称、断点续跑及回归测试；**绝不在未执行真实服务器 A6000 基准测试前宣称任何具体加速倍数或 ETA**。以下验收步骤严格只读、写入独立目录，**不干扰当前仍在运行的旧 CPU S4 进程**。

### 第一步：在空闲 A6000 上运行只读等价与多尺度基准验收（零干扰）
验收命令 `benchmark-s4-accel` 自动执行 `G_ACCEL_1`（GPU Kernel 自检）、`G_ACCEL_2`（真实 2,000 片段 CPU vs GPU 逐对/逐边/逐状态 0 差异比对）、`G_ACCEL_3`（5K / 20K / 100K 真实 S3b 片段多尺度吞吐、显存/内存/磁盘、热门桶分布与实测缩放 ETA）、`G_ACCEL_4`（中途中断断点续跑 0 差异核验），输出加密签封的 `S4_ACCEL_BENCHMARK_ACCEPTANCE_REPORT.json`。

### 第二步：人工审核实测验收报告并授权切换
仅当满足以下全部条件后，才由人工明确授权停止旧 CPU S4 并启动加速版 `run-pdq-isolation-accel`：
1. `status == "S4_ACCEL_ACCEPTANCE_PASS"` 且 `all_gates_passed == true`；
2. `G_ACCEL_2` 真实数据 CPU vs GPU 差异为 0；
3. 实测峰值显存 $\le 24\text{ GiB}$、主机内存 $\le 48\text{ GiB}$，且实测全量 ETA 稳妥处于预算内；
4. 明确传入 `--authorize-gpu-isolation-accel` 与 `--benchmark-acceptance-receipt`，通过共享 GPU 锁 `/tmp/uarcap_a6000_gpu.lock` 启动，并在完成后通过 `G_ACCEL_5`（旧库 318 万+ `pending_candidates` 100.000% 只读重发现交叉审计）后签发带 `gpu_used=true` 声明的最终隔离回执。

### 回滚保障
旧版纯 CPU 入口 `run-pdq-isolation`、旧 SQLite 存储与旧预算账本全程保留不变，任何时候均可零损回退。
