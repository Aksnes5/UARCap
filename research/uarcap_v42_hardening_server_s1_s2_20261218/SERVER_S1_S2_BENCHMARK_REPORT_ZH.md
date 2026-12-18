# UARCap V4.2 Hardening 服务器 S1/S2 部署与 1024 片段指纹测速报告

- **生成时间（UTC）**：`2026-12-18T10:33:27Z`
- **代码分支**：`antigravity/uarcap-v42-hardening-20261218`
- **代码 SHA**：`e4a9d8cb71f86d6caecaac05f928c68412a0e289`
- **独立部署目录**：`/home/bn/videoufo_research/v42_hardening_workspace/repo/research/uarcap_v42_frozen_pilot`
- **运行目录**：`/home/bn/videoufo_research/v42_frozen_pilot_runs/pdq_iso_01`
- **总体状态**：S1 **`RELEASE_VERIFIED`**；S2 **`COMPLETE`**（`production_eligible=true`，1024 选择 / 1014 OK / 10 UNCHECKED）；停在 S2，未启动 S3a/S3b/S4/正式 GPU 先导。
- **GPU 工时**：**0.0**；未初始化 CUDA、未获取 `gpu.lock`，未修改生产代码/旧 V3/DAG/缓存/网络。

## 1. 部署、75 文件 SHA256 与 Linux 环境验收

- 独立 blobless/sparse 工作区拉取分支并核验 `HEAD == e4a9d8cb71f86d6caecaac05f928c68412a0e289`。
- `research/uarcap_v42_frozen_pilot/SHA256SUMS.txt` 75/75 行通过（0 失败），SHA256SUMS 文件 SHA `5d22b825…`。
- 执行 S1（低优先级 CPU，`CUDA_VISIBLE_DEVICES=""`）：
  `verify-release --package-root ... --work-dir .../pdq_iso_01 --pdq-backend-mode numpy_locked`
  - 结果：**`RELEASE_VERIFIED`**，`production_eligible=true`；回执对象 `receipt_sha256=a2cd4dbbbb0a79b0a68b99b6e7df3fc23c232dc01656e67746ac85f753ecfea4`，文件 SHA `ec41be08…`。
  - 环境：`Linux-6.8.0-149-generic-x86_64-with-glibc2.39`，Python 3.10.8，NumPy 1.26.4，SciPy 1.15.2，Pillow 10.4.0，PyAV 11.0.0，torch 2.2.0+cu121（仅 CPU 使用），transformers 4.46.0；`pdqhash=null`（`numpy_locked`），PDQ goldens 5/5 `all_passed=true`（goldens SHA `a641dd73…`）；Java 21 存在。
  - **Linux 环境缺口（不阻塞 S2，但阻塞 S3a）**：当前 PATH 无 `ffmpeg`/`ffprobe`；venv 无 `pycocoevalcap`（S4 前另需确认）。补丁后本地测试 **68 passed / 2 failed**，2 项失败均为 `FileNotFoundError: ffprobe`（8 变换/离线验证测试）。已有 `imageio_ffmpeg` 静态 ffmpeg 二进制但无 ffprobe；S3a 前必须补齐 ffmpeg+ffprobe 或经批准配置。
  - 成本：S1 wall 0.80s，user 1.34s，sys 1.97s，maxrss 413MB。

## 2. 兼容修复与数据适配（透明记录）

1. **PyAV 11.0.0 兼容修复（独立 V4.2 工作区，未改生产代码/协议）**：
   - 首次 S2 真实运行 8.88s 返回 `COMPLETE`，但 **n_ok=0 / n_unchecked=1024**；全部为 `DECODE_ERROR:'av.video.frame.VideoFrame' object has no attribute 'duration'`。同时暴露程序缺陷：**0 个 OK 仍报告 `status=COMPLETE, production_eligible=true, exit 0`**（未改此行为，仅记录待修复）。
   - 在 `src/uarcap_v42_pilot/media_pdq_fingerprint.py` 两处将 `frame.duration` 改为 `getattr(frame, "duration", None)` 回退到流平均帧率默认时长；原文件 SHA `00144132…` → 修复后 `76d90aa5…`，diff SHA `45e9e7c2…`（`PYAV11_COMPAT_FIX.diff`，已附）。不改变算法与协议字节。
   - 单片段真实烟测：`decode_status=OK, n_valid_frames=8, wall=0.079s`。失败首轮证据已保留在 `pdq_iso_01/failed_attempt_pyav11_20261218T1027Z/` 并附其回执。
2. **输入清单 schema 适配（纯数据准备，未改代码/未覆盖旧清单）**：
   - 旧 `run_01/media_manifest_local_all.json` 是 1,101,712 条路径的 `list[str]`，而最新代码 `_normalize_media_manifest_records` 期望 `list[dict]`/`{"clips":[...]}`，直接报 `AttributeError`。
   - 新建记录型清单 `/home/bn/videoufo_research/v42_hardening_runs/inputs/media_manifest_local_all_v42_records.json`（302,340,861 字节，SHA `69b7bc50…`，即本次 S2 回执中的 `media_manifest_sha256`）：由全部真实本地路径 + VideoUFO parquet 93 个文件的 `ID/Start_Time/End_Time`（1,091,712 条，0 缺失）+ MSR-VTT 真实元数据构造；1,101,712 条记录，0 路径缺失；1 条 VideoUFO 元数据时长为非正（-6.034s），被正时长筛选排除；MSR-VTT 10,000 条标记为受保护锚点。按 `SHA256('iso42|'+clip_id)` 4 个时长四分位各 256 条选出 1024 唯一片段（时长 2.0–230.23s，路径全部存在）。旧清单保持原样。

## 3. S2 1024 片段时长四分位真实测速结果

- 回执：`receipts/receipt_benchmark_fingerprints.json`（文件 SHA `2cd68edac…`，回执字段 `receipt_sha256=1b239518…`）；`status=COMPLETE`，`production_eligible=true`，`outside_4h_pilot_clock=true`，`gpu_used=false`，`v3_touched=false`。
- 显式参数：`--per-quartile 256 --shard-size 256 --max-wall-seconds 7200 --per-clip-timeout-sec 120 --pdq-backend-mode numpy_locked --min-free-disk-gib 20.0`，S0 真实 V3 路径 + `--allow-active-v3-overlap`；`nice -n 19 ionice -c 3`，`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`，PyAV `decode_threads=1`、`hwaccel=disabled_cpu_only`，观测进程 1 线程。
- 吞吐与延迟：
  - 处理 1024 条（新处理 1024，复用缓存 0），**1014 OK / 10 UNCHECKED（0.98%）**，有效帧总数 **27,416**（OK 片段平均约 26.7 帧）。
  - 运行 `wall=166.1873s`（总命令 wall 173.05s，含启动/302MB 清单解析），CPU `166.1048s`（单核持续约 100%），**6.1617 clips/s**。
  - 单片段耗时 p50 `0.0722s`，p95 `0.5817s`，max `3.0646s`；峰值 RSS `2,459,912 KB`（约 2.35 GiB）；读取逻辑字节 `834,430,552`（约 795.8 MiB），磁盘吞吐 `4.788 MB/s`。
- 四分位明细（shard 0..3 对应 Q0..Q3）：
  - Q0：256 中 252 OK / 4 UNCHECKED，2,082 有效帧，shard 字节 377,838；
  - Q1：256 中 252 OK / 4 UNCHECKED，2,595 有效帧，shard 字节 415,035；
  - Q2：256 中 254 OK / 2 UNCHECKED，3,977 有效帧，shard 字节 516,592；
  - Q3：256 中 256 OK / 0 UNCHECKED，18,762 有效帧，shard 字节 1,596,342。
- 10 个 UNCHECKED 均 `decode_status=OK`，但视觉静态/低多样性：`n_distinct_orig_hashes < 3`（8 条）或重采样后 `n_valid_frames < 6`（2 条，3 帧/3 不同哈希），按协议诚实标为 UNCHECKED，不计入 OK。
- 存储与全量外推：
  - 1024 条实测 shard 总字节 **2,905,807**（2.84 KB/clip），其中 `.npz` 2,011,576 字节、`.meta.json` 894,231 字节；仅上传 shard 的 SHA256SUMS（`SHARD_SHA256SUMS.txt`），4 个 shard 留在服务器供 S3b 复用。
  - 全量 1,101,712 片段外推：**49.666 小时单进程 wall**（约 2.07 天），约 **29,496,617 帧**；原始数组投影 2.005 GiB（73 B/帧）；含 npz+meta 实测比例外推约 **2.912 GiB（3.126 GB）**（npz ~2.016 GiB + meta ~0.896 GiB）。S4 的 SQLite closure DB 磁盘未包含在此估算中，必须受 20 GiB 余量守卫监控。
- 旧 V3 无干扰证据：运行期间心跳 samples 从 2775/2990 推进到 2880/2990，任务仍为 `p4b__chain_e_videoufo_10k__original__k7`，Watchdog 保持 `ACTIVE_GPU_INFERENCE / HEALTHY_NO_INTERVENTION / actions_taken=[]`，GPU 100%，`gpu.lock` 始终由 PID 2414430 持有；本进程仅用 1 个 CPU 线程。

## 4. 近重复检测复杂度与 120–168 小时无人值守执行方案

完整方案见 `UNATTENDED_120_168H_EXECUTION_PLAN_ZH.md` 与 `UNATTENDED_EXECUTION_PLAN.json`；额度申请见 `CPU_QUOTA_REQUEST.json`（**尚未批准，未启动**）。核心内容：

- **S2 实测全量指纹提取预计 49.67h**；申请 S3b `extract-fingerprints --authorize-cpu-campaign --max-wall-seconds 259200`（**72 小时**，含约 22.3h 缓冲），断点续跑使用每 256 片段原子 shard + 持久累计 `cpu_budget_extract_ledger.json`（保留 benchmark ledger 不动）；仅复用 1024 benchmark shard。S3a 前先补齐 ffmpeg+ffprobe（预计 1–4h 验证）。S3b 单进程单线程低优先级；完整提取若需在旧 V3 仍活跃时重叠，须另行明确批准 `--allow-active-v3-overlap`。
- **近重复检测（S4）**：约 2950 万帧进入精确 Narrow donor MIH（8×32-bit, r=1, Hamming≤15）与 Wide frontier MIH（6×26+4×25, r=2, ≤29），再做精确时间序列 DP 对齐/传递闭包；SQLite WAL 外部存储（候选对去重、`wide_queried`/`narrow_queried`/`verified_pairs` 可恢复），`--db-chunk-frames 2000000` 保证 RAM 有界。主要代价是跨约 15 个 DB chunk 的桶查询与候选对时间验证，热桶不截断；S2 未测量闭包耗时，建议 S4 申请 **72h cap (259200s)**，每轮/每 6h 检查点，20 GiB 磁盘/旧 V3 心跳守卫自动暂停续跑。
- **120–168h 时间线**：0–4h 环境/审批 + S3a `validate-fingerprints`（`VALIDATION_PASS` 硬门禁，失败即停）；4–56h（上限72h）S3b 全量提取；56–120h（上限72h）S4 闭包；120–124h 仅在隔离通过、旧 V3 已 sealed/idle 且获独立 GPU 授权后执行 4h 连续正式 GPU 窗口（`build-formal-from-pdq`→`validate-assets`→`gpu-acceptance`→`run-frozen-pilot`；期间暂停 CPU 重任务）；124–168h 缓冲/重试/最终封签与推送。
- **资源利用**：旧 V3 现占 GPU 100%，剩余 46 任务、估 57.75 GPU 小时，继续独占运行绝不抢占；CPU 指纹/闭包按冻结规则单进程单线程（约 1/32 核，2.35 GiB RSS），31 核与 GPU 剩余时段留给旧 V3/系统；不自行并行化或改协议。旧 V3 完成后 GPU 空闲，仅在有独立授权时用于 4h 正式窗口，否则不启动任何 CUDA。
- **真实科研价值/断点续跑/自动推送**：全量真实媒体 PDQ256+SHA256 与精确闭包将实际回答 100K→500K 合规供体可行性、8 变换召回与近重复图结构；所有阶段有持久 ledger/shard/SQLite 检查点、失速暂停恢复、不丢弃样本/不调阈值；附 `auto_push_stage_results.py`，阶段完成/每 6h/失败事件自动收集小回执生成 SHA256SUMS、提交独立分支、重试并校验远端 SHA，不推送原始媒体/权重/大 shard。

## 5. 本轮停止边界

本轮仅完成部署、S1、1024 真实片段 S2 测速与方案申请：**未调用** `validate-fingerprints`、`extract-fingerprints`、`run-pdq-isolation`、`build-formal-from-pdq`、`gpu-acceptance --authorize-gpu-acceptance`、`run-frozen-pilot --authorize-frozen-pilot`；`cpu_campaign_authorized=false`、`execution_authorized=false`；未获取 GPU 锁或启动 CUDA。
