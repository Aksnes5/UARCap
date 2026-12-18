# UARCap V4.2 Hardening 多进程验收与 CPU 预算申请报告

- **生成时间（UTC）**：`2026-12-18T12:43:06Z`
- **部署分支 / SHA**：`antigravity/uarcap-v42-hardening-20261218` / `9139e8f8e6a36f75147e787a46a23335ad278ad8`
- **独立工作区**：`/home/bn/videoufo_research/v42_hardening_workspace/repo/research/uarcap_v42_frozen_pilot`
- **总体状态**：部署与多进程实测通过；**推荐 8 进程**；S3b 预计 12.84h，S4 独立闭包探测名义 9.24–20.66h（尾部 24–36h）；本轮未启动全量 CPU 任务或 GPU 先导。
- **GPU 工时**：**0.0**；未初始化 CUDA、未获取 `gpu.lock`；旧 V3 全程只读监控、未触碰。

## 1. 最新提交部署、78 文件 SHA256 与 Linux 验收
- 在现有独立工作区 fetch 并 checkout `9139e8f8e6a36f75147e787a46a23335ad278ad8`；`research/uarcap_v42_frozen_pilot/SHA256SUMS.txt` **78/78 行全通过**（0 失败）。
- S1 `verify-release --pdq-backend-mode numpy_locked`：**`RELEASE_VERIFIED`**，`production_eligible=true`，`files_verified=78`，PDQ goldens 5/5 通过；回执字段 `receipt_sha256=2339f824…`（文件 SHA `1cff…`）。回执副本：`receipts/receipt_verify_release.json`。
- Linux 环境：`Linux-6.8.0-149-generic-x86_64-with-glibc2.39`，Python 3.10.8；NumPy 1.26.4、SciPy 1.15.2、Pillow 10.4.0、PyAV 11.0.0、torch 2.2.0+cu121（仅 CPU 使用）、transformers 4.46.0；`pdqhash=null`（`numpy_locked`）。
- 回归测试：在修复版上构建的完整测试集 **80 passed in 32.60s**（包含新增多进程加速测试、8 个真实 ffmpeg 变换与全部既有测试）。

## 2. ffmpeg / ffprobe 补齐与旧 V3 环境隔离
- 隔离工具目录：`/home/bn/uarcap_v42_tools/bin`
  - `ffmpeg` → imageio static `4.2.2-static`，SHA256 `700073da…`；实测含 `crop`、`hflip`、`scale`、`fps`、`setpts` 及 `libx264`、`aac` 编码器；
  - `ffprobe` → static `6.1.1`，SHA256 `20515d45…`。
- 仅在 V4.2 子进程环境前置 PATH 使用；**旧 V3 进程 2414430 的环境 PATH 不含该目录**，未修改系统 PATH、旧 V3 venv 或 V3 运行目录。
- 旧 V3 全程只读观测健康：任务 `p4b__chain_e_videoufo_500k__original__k7`，S2-MP 前后心跳样本 465 → 600 / 2990（`12:22:26Z` → `12:27:23Z`），Watchdog `ACTIVE_GPU_INFERENCE / HEALTHY_NO_INTERVENTION / actions_taken=[]`，GPU 100%，`gpu.lock` 始终由 PID 2414430 持有。

## 3. 结构化媒体清单（未误用旧纯字符串清单）
- 使用 `/home/bn/videoufo_research/v42_hardening_runs/inputs/media_manifest_local_all_v42_records.json`：
  - 类型为结构化 `{"schema_version":"uarcap_v42_media_manifest_records_v1","n_clips":1101712,"clips":[...]}`；
  - SHA256 `69b7bc50a6a11da4edaca00421f36f7edbd0e7eb87a6d91aedd1119526339f1a`；
  - 1,101,712 条（1,091,712 供体 + 10,000 受保护 MSR-VTT 锚点），0 路径缺失。
- 旧纯字符串清单 `/home/bn/videoufo_research/v42_frozen_pilot_runs/run_01/media_manifest_local_all.json` **未用于任何本轮命令**。

## 4. 1/2/4/8/16/24 进程真实视频吞吐测试结果
执行：`benchmark-workers`，`--worker-counts 1 2 4 8 16 24 --per-quartile 128 --shard-size 256 --max-wall-seconds 3600 --per-clip-timeout-sec 120 --max-ram-fraction 0.50 --min-free-ram-gib 16.0 --min-marginal-gain-pct 3.0 --max-iowait-pct 35.0 --pdq-backend-mode numpy_locked --min-free-disk-gib 20.0`，带真实 V3 心跳/Watchdog/status 与 `--allow-active-v3-overlap`，`nice -n 19 ionice -c 3`、单线程工作进程。
每个进程数均处理同一 512 条真实分层片段（506 OK / 6 UNCHECKED，无解码错误/超时/worker 故障），总 wall 约 4m20s。

| 进程数 | wall(s) | clips/s | 加速比 | 扩展效率 | 逻辑读 MB/s | avg iowait% | 协调器 RSS(GiB) | 工作进程 RSS(GiB) | 合计 RSS(GiB) | bit-exact | 可入选 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 88.96 | 5.7553 | 1.000 | 1.000 | 4.622 | 0.008 | 1.4056 | 0.0000 | 1.4056 | True | True |
| 2 | 55.34 | 9.2522 | 1.608 | 0.804 | 7.431 | 0.008 | 1.4059 | 0.4001 | 1.8058 | True | True |
| 4 | 33.34 | 15.3586 | 2.669 | 0.667 | 12.335 | 0.011 | 1.4059 | 0.5959 | 2.0018 | True | True |
| **8** | **21.49** | **23.8297** | **4.141** | **0.518** | **19.139** | **0.010** | **1.4061** | **0.8268** | **2.2324** | **True** | **True** |
| 16 | 23.45 | 21.8382 | 3.795 | 0.237 | 17.539 | 0.012 | 1.4059 | 1.3538 | 2.7597 | True | False |
| 24 | 30.97 | 16.5308 | 2.872 | 0.120 | 13.277 | 0.008 | 1.4062 | 1.9495 | 3.3557 | True | False |

- **单/多进程一致性**：每个配置的 `clip_sigs_sha256` 与逐数组（`orig_hashes`/`mirror_hashes`/`pts`/`frame_idx`/`quality`/`clip_offsets`）摘要均与 workers=1 完全一致；`all_eligible_bit_exact=true`；506 OK / 6 UNCHECKED 计数亦一致。
- **最高安全吞吐自动选择**：选择 **8 进程**（不是最大 24）：16/24 进程因 CPU/超线程与内存带宽竞争吞吐回落到 21.84/16.53 clips/s（低于 8 进程的 23.83），被自动选择器以 `THROUGHPUT_REGRESSED_BELOW_W8` 淘汰；8 进程为安全峰值附近最小配置，4.14× 加速、峰值总 RSS 2.232 GiB（约总内存 2.4%）、iowait 0.010%。
- **外部 3 秒粒度监控**（94 样本，`12:22:54Z`–`12:27:33Z`）：iowait 平均 0.01%、最大 0.07%；CPU busy 平均 21.68%、最大 82.74%；可用内存平均 79.69 GiB、最小约 78.98 GiB；NVMe 物理读扇区增量为 0（原因：512 片段 431 MB 工作集已命中页缓存；逻辑文件读带宽 4.6–19.1 MB/s，由基准直接计量，物理盘/HDD 冷读未成为本轮瓶颈）。`/proc/diskstats` 的 sda/nvme 物理读 MB/s 在页缓存命中期间为 0。
- 旧 V3 运行状态：测试期间同一任务持续推进，Watchdog 健康，无任何干预动作；详见 `OLD_V3_STATUS.json` 与 `S2MP_EXTERNAL_MONITOR.jsonl`。

## 5. 既有 1024 条指纹分片的缓存复用核查
使用新版 `load_fingerprint_shards` + `is_cached_clip_still_valid`（校验路径、大小、mtime、文件内容 SHA256、canonical source、roles、backend mode、toolchain digest）逐条核查：
- 当前新工具链摘要：`d91e8fc6155a0391d805c24a9855f4308da30c828c8223871f7b0528c430e950`（与分片内 `toolchain_digest` 完全一致）；
- 1024 条：**有效 1024 / 无效 0 / 缺失 0 / 多余 0**；其中 1014 OK、10 UNCHECKED（静态/低多样性，诚实标记）；27,416 有效帧；
- **`cache_reusable=true`，`recompute_required=false`**，未绕过任何校验，未修改分片元数据；旧分片与原活动备份仍保留在本地。
- 回执：`receipts/receipt_benchmark_shard_cache_audit_9139.json`（audit SHA 在交付 SHA256SUMS 中）。

## 6. S3a 依赖检查（未运行 S3a）
已写入 `DEPENDENCY_AND_ENVIRONMENT_STATUS.json` 与 `receipts/receipt_pre_s3a_dependency_check_9139.json`：
- release 78 文件 `RELEASE_VERIFIED`；PDQ goldens 通过；结构化 manifest 1,101,712 条有效；
- ffmpeg 4.2.2 + ffprobe 6.1.1 位于隔离 PATH，所需滤镜/编码器全部存在；Java 21 存在；
- `pycocoevalcap` 在 venv 中不可导入（**不影响 S3a**；S3a 只用 PyAV+ffmpeg/ffprobe；PTB CIDEr 评分器/GPU 阶段才需要）；
- 本地未发现已验证的 MSVD manifest JSON（**不影响 S3a/S3b**；S4 命令模板中的 `--msvd-manifest-json` 需在 S4 前明确是否启用 MSVD scope 并提供权威清单）；
- S3a 冻结队列可选出 200 main + 200 subclip（343 唯一片段；main 总时长 46.77 min，subclip 126.18 min），8 个变换与冻结阈值未改（wide≥0.95、narrow≥0.90、byte_copy=1.0）；
- 旧 V3 guard 在 `allow_active_v3_overlap=True` 下为 `V3_ACTIVE_HEALTHY / should_pause=false`；磁盘余量 1574 GiB，可用内存约 79 GiB，/dev/shm 约 47 GiB 空闲。

## 7. S3b 与 S4 独立耗时估算（未混用）
### S3b 全量指纹提取（基于 S2-MP 实测）
- 推荐 8 进程实测 23.8297 clips/s；1,101,712 条外推 **12.842h**（单进程实测 5.7553 clips/s 外推 53.173h；8 进程加速 4.14×）。
- 已核验可复用 1024 条缓存，仅需处理 1,100,688 条新增；峰值 RSS 2.23 GiB；分片磁盘按此前实测约 2.912 GiB（不含 S4 SQLite）。
- 考虑冷缓存/IO/旧 V3 竞争/重试，名义范围约 **12.8–19.3h**；建议额度上限 **48h**（约 3.74×）。

### S4 并行闭包（独立闭包探测，**不用提取吞吐推断**）
在真实 1024 条指纹分片（27,416 帧，1014 OK donor）上直接运行新版多进程闭包：
- 1 个 DB chunk：workers=1 total wall 6.53s（narrow MIH phase 5.48s）；workers=8 total 2.92s（narrow phase 1.86s，`parallel_shared_memory_8w`），结果完全一致（1 条 STRONG 近重复边、5 条 exact-source 边、0 SUSPECT）；
- 强制 14 个 DB chunk（`db_chunk_frames=2000`）workers=8：total wall **23.445s**，shared-memory 并行 MIH 正常生效；索引构建约 0.31 µs/帧；真实跨片段对时间验证 252 对均值 0.1464 ms/对（p95 0.2493 ms）。
- 外推模型（仅基于闭包自身操作）：全量约 29.5–31.2M 帧（由两个真实样本外推），`db_chunk_frames=2,000,000` 约 15–16 个 chunk；按帧-chunk 查询量 × 索引规模对数因子（1.0–1.9）估算 narrow MIH 阶段 8 进程约 **8.24–15.66h**；wide frontier 约 **1–2h**（MSR-VTT 锚点约 0.9% 片段、wide 掩码代价约 12.9× narrow，约 +12% narrow；若每增加 1% donor frontier 将再增加约 13% narrow 工作量）；候选对时间验证敏感度：10M 对约 0.051h（8 进程）、100M 对约 0.508h（8 进程）（按 252 对实测均值粗估）；SQLite 候选/边表与闭包轮次另计，实际由运行时 telemetry 记录。
- **S4 名义 9.24–20.66h，保守尾部 24–36h；建议额度上限 48h**（2.3–5.2× 名义，含 SQLite/闭包/wide 扩张及可恢复重试余量）。**明确声明：S4 估算来自闭包自身真实 1024 分片探测与操作缩放，不来自 S3b 指纹提取吞吐。**

## 8. 新 CPU 预算申请与无人值守计划
详见 `CPU_BUDGET_REQUEST.json`、`UNATTENDED_EXECUTION_PLAN.json`、`UNATTENDED_EXECUTION_PLAN_ZH.md`（**仅申请，未授权，未启动**）：
- **S3a**：申请 **8h**（前一次批准 4h；此前被中断的 S3a 运行 21min 仍未完成基础队列；8h 留足余量）；
- **S3b**：申请 **48h / 172,800s**，`--auto-workers-from-receipt` 自动采用 **8 进程**，复用已验证 1024 分片；实测预计 12.84h，3.74× 缓冲；
- **S4**：申请 **48h / 172,800s**，`--auto-workers-from-receipt`（8 进程）、`--db-chunk-frames 2000000`；独立闭包估计名义 9.24–20.66h、尾部 24–36h，2.3–5.2× 缓冲；
- 总上限 104h，放在 **168h 总窗口**内，剩余 64h 用于暂停续跑、重试、资源波动；阶段完成即提前进入已授权后续阶段；
- 保留全冻结阈值/协议；断点续跑（分片+持久 ledger、SQLite WAL、同阶段 cap 取更紧值、V3/磁盘 watcher 自动暂停恢复）；每 6h 及阶段事件自动推送小回执/进度到独立结果分支；GPU 正式先导仍需隔离通过后独立批准；旧 V3 只继续原 48 项授权任务并封存，绝不触碰。

## 9. 停止边界与 GitHub 交付
- 本轮只执行部署、Linux 验收、缓存核查、多进程测速、依赖检查与闭包探测估算；**未启动 S3a 真实科学验收、未启动 S3b 全量提取、未启动 S4 全量闭包、未启动 GPU 验收/先导**。
- 先前一轮启动的 V4.2 无人值守编排器/S3a 在本轮部署前已由本机停止（旧 V3 毫发无损），本轮未重新启动全量流水线。
- GitHub 交付分支：`bn/uarcap-v42-hardening-server-mp-acceptance-20261218`，目录 `research/uarcap_v42_hardening_server_mp_acceptance_20261218/`；包含本报告、全部回执、多进程缩放报告、缓存审计、依赖检查、S4 探测、外部监控摘要、预算申请、计划与 `SHA256SUMS.txt`；最终远端 commit SHA 推送后 `git ls-remote` 核验。
