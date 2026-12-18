# UARCap V4.2 Hardening 多进程无人值守执行计划（新预算申请，未批准未启动）

- **生成时间（UTC）**：`2026-12-18T12:43:06Z`
- **代码基线**：`9139e8f8e6a36f75147e787a46a23335ad278ad8`（78 文件 SHA256 全过，S1 `RELEASE_VERIFIED`，Linux 测试 80/80 通过）
- **状态**：**仅申请**；`authorization_granted=false`；未授权全量 CPU 任务或正式 GPU 先导实验，当前未运行 S3a/S3b/S4/GPU 任务。

## 1. 推荐执行配置

- **推荐进程数：8**（`benchmark-workers` 真实测速自动选择；`--auto-workers-from-receipt` 读取经封签的 `receipt_benchmark_workers.json`）。
  - 8 进程：23.8297 clips/s，4.14× 加速，峰值总 RSS 2.23 GiB，iowait 0.010%，bit-exact；
  - 16/24 进程吞吐反而回落到 21.84/16.53 clips/s，被自动选择器判定 `THROUGHPUT_REGRESSED_BELOW_W8` 而淘汰；
  - 所有配置均以单线程解码、单线程 BLAS、`nice -n 19 ionice -c 3`、`CUDA_VISIBLE_DEVICES=""` 运行。
- **结构化媒体清单**：`/home/bn/videoufo_research/v42_hardening_runs/inputs/media_manifest_local_all_v42_records.json`（1,101,712 条，SHA `69b7bc50…`）；绝不使用旧的纯字符串清单。
- **1024 分片缓存**：已按提交 9139 的严格缓存条件核验 1024/1024 有效（1014 OK / 10 UNCHECKED，toolchain digest `d91e8fc6…` 一致），S3b 直接复用。

## 2. 分阶段申请额度（建议上限）

| 阶段 | 申请上限 | 实测/独立估算 | 依据与余量 |
|---|---:|---|---|
| S3a `validate-fingerprints` | **8h**（28,800s） | 前一次 4h 额度下实际运行 21min 仍未完成基础队列（本轮部署前已停止） | 200 main + 200 subclip 真实片段与 8 变换；80/80 测试含真实 8 变换通过；ffmpeg 4.2.2 + ffprobe 6.1.1 隔离 PATH 已就绪；`VALIDATION_PASS/full_protocol_scale` 硬门禁，失败即停 |
| S3b `extract-fingerprints` | **48h**（172,800s） | **12.842h**（8 进程实测吞吐外推；1 进程 53.173h） | 3.74× 缓冲，覆盖冷缓存/IO/旧 V3 竞争/暂停续跑；使用 `--authorize-cpu-campaign --auto-workers-from-receipt --shard-size 2000 --max-wall-seconds 172800`；持久 `cpu_budget_extract_ledger.json`，每 2000 片段原子 shard，内容 SHA/mtime/路径/角色/工具链校验 |
| S4 `run-pdq-isolation` | **48h**（172,800s） | **独立闭包探测**：名义 9.24–20.66h，保守尾部 24–36h | **未用提取吞吐推断**：在真实 1024 分片（27,416 帧）上直接测 narrow MIH（1 chunk：1w 5.48s、8w 1.86s；14 chunk 8w 23.445s）、索引构建 0.31µs/帧、真实 pair 时间验证 0.1464ms/对；按帧-chunk 查询量×15–16 chunk×索引对数因子 1.0–1.9 外推 narrow 8.24–15.66h，wide/frontier 另加；SQLite WAL 持久 `wide_queried/narrow_queried/verified_pairs`，并行 shm-MIH 与并行候选验证，20 GiB 磁盘守卫；`--auto-workers-from-receipt --db-chunk-frames 2000000 --max-wall-seconds 172800` |
| **合计 CPU 上限** | **104h** | 名义阶段总期望约 36–40h | 放进 **168h** 总无人值守窗口，剩余 **64h** 缓冲用于续跑、重试、资源波动和阶段提前/延迟衔接 |

## 3. 断点续跑、自动推进与自动推送

- **自动推进**：S3a `VALIDATION_PASS` 后立即进入 S3b，无需人工等待；S3b COMPLETE 后立即进入 S4；阶段提前完成即提前推进，不刻意等待原计划时钟。
- **断点续跑**：S3b/S4 使用持久账本、原子 shard、SQLite WAL 与游标；重启时同阶段 wall cap 取 `min(prev_cap,new_cap)`，累计时间不重置；已完成分片与已查询集合跳过/恢复；任何阶段门禁失败、额度超限、不可恢复工程错误立即停止并输出状态与回执。
- **旧 V3 保护**：旧 V3 只继续完成原 48 项授权任务并封存，不恢复延期任务；V4.2 仅通过只读心跳/Watchdog/status watcher 检查；旧 V3 健康且显式允许时低优先级并行（`--allow-active-v3-overlap`）；若旧 V3 封存导致 watcher 暂停，等待交付状态确认后用 `--v3-terminal-receipt-json` 以同一额度/账本自动续跑；绝不停止/重启/抢占/修改旧 V3 或 `gpu.lock`。
- **每 6 小时自动推送**：阶段事件立即推送 + 每 6 小时周期推送真实 `LIVE_STATUS.json`、小回执、`CAMPAIGN_SUMMARY_*`、`cpu_budget_*` 账本、验证报告摘要与事件日志到独立 GitHub 结果分支；只上传小文件，不上传 raw media、权重、大 shard、SQLite DB 或大特征矩阵；失败本地重试并校验远端 SHA。
- **依赖提醒**：`pycocoevalcap` 缺失仅影响后续 PTB CIDEr 评分器/GPU 正式阶段，不阻塞 S3a/S3b/S4；本地未找到权威 MSVD manifest JSON，S4 模板中的 `--msvd-manifest-json` 是否启用需在 S4 前明确/提供，不擅自放宽或跳过。
- **GPU**：正式先导/GPU 验收仍须数据隔离通过 + 旧 V3 空闲 + 独立明确授权；本轮及本计划均不授权 GPU 任务。
