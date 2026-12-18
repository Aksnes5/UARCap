# UARCap V4.2 Hardening 未来 120–168 小时无人值守执行方案（基于 S2 实测）

- **生成时间（UTC）**：`2026-12-18T10:33:27Z`
- **状态**：**方案与额度申请（尚未批准、未启动任何 S3a/S3b/S4/GPU 任务）**
- **依据**：S2 1024 真实片段测速回执（`COMPLETE`，1014 OK / 10 UNCHECKED，6.1617 clips/s，单进程全量外推 49.666h，峰值 RSS 2.35 GiB，shard 实测外推 2.912 GiB，旧 V3 当前占用 GPU 100%）。

## 1. 资源基线（实测）

| 项目 | 数值 | 来源/说明 |
|---|---:|---|
| CPU 核心/内存 | 32 核 / 93 GiB | 主机实测；S2 单进程单线程 RSS 峰值 2.35 GiB |
| 根盘余量 | 约 1,574 GiB | `df` at S2 end；最低守卫 `min_free_disk_gib=20.0` |
| S2 吞吐 | 6.1617 clips/s | 1024 片段 wall 166.19s（命令总 wall 173.05s） |
| 全量提取预测 | **49.666 h**（1,101,712 clips 单进程） | 1024 分层抽样实测外推；约 29,496,617 帧 |
| Shard 磁盘预测 | **≈2.912 GiB**（npz 2.016 + meta 0.896；3.126 GB） | 1024 实测 2,905,807 B 外推；不含 S4 SQLite DB |
| 未检出率 | 10/1024 ≈ 0.98% UNCHECKED | 均为静态/低多样性 clip（8 低哈希多样性 + 2 低有效帧数），按协议诚实标记 |
| 旧 V3 | PID 2414430，GPU 100%，46 runnable tasks，估计剩余 57.75 GPU h | 目前任务 `p4b__chain_e_videoufo_10k__original__k7`，Watchdog 健康，无干扰 |

## 2. 120–168 小时分阶段时间表（顺序执行，逐门禁停止）

| 阶段 | 时间偏移（目标） | 动作与门禁 | 资源/额度 |
|---|---|---|---:|
| P0 环境与审批 | 0–4h | 获得独立批准；解决 Linux `ffmpeg`/`ffprobe` PATH 缺口（S3a 8 变换需要；S2 用 PyAV 不受影响）；复核 75 文件/协议哈希/V3 守卫 | CPU 零星 |
| S3a 自动科学验证 | 0–4h | `validate-fingerprints`：200 分层 + 200 子片段 + 8 种变换（约 1,600 变换指纹）+ 10k 合成负对 + 10k 真实 alarm 代理 + shuffle；硬门禁 **`VALIDATION_PASS` 且 full_protocol_scale=true**，否则 `VALIDATION_FAILED_HOLD` 立即停止 | CPU 申请上限 **4h** |
| S3b 全量指纹提取 | 4–56h（cap 至多 72h） | 申请 `extract-fingerprints --authorize-cpu-campaign --max-wall-seconds 259200`（72h）；复用 4 个 benchmark shards（1024 条）；预计新增 1,100,688 条；单进程单线程 nice 19 ionice c3；每 256 条原子 shard；持久累计 ledger（benchmark ledger 保留不动）；V3 60s 只读 watcher/20GiB 磁盘自动暂停；每 6h 自动推送小回执 | CPU 申请上限 **72h**（预期 49.7h + 22.3h 缓冲） |
| S4 流式近重复闭包 | 56–120h（cap 至多 72h） | `run-pdq-isolation --target-small 100000 --target-large 500000 --db-chunk-frames 2000000 --max-wall-seconds 259200`；Narrow donor MIH + Wide frontier MIH + 精确时间 DP + SQLite 可恢复闭包；输出 `ISOLATION_VERIFIED` 或 `DATA_ISOLATION_BLOCKED`，绝不自行放宽；每轮/每 6h 推送 | CPU 申请上限 **72h**（实际按进度；含检查点续跑） |
| S5/S6 正式 GPU 窗口 | 120–124h（仅满足条件时） | 仅当隔离通过、旧 V3 已 sealed/GPU 空闲、且获**独立明确 GPU 授权**后，执行 4h 连续正式窗口：`build-formal-from-pdq` → `validate-assets` → `gpu-acceptance --authorize-gpu-acceptance` → `run-frozen-pilot --authorize-frozen-pilot`；期间暂停 CPU 重任务；否则跳过并不启动 CUDA | GPU **4h**（含验收+先导，单独预算） |
| 缓冲与最终交付 | 124–168h | 断点续跑/失败恢复/推送重试；汇总 sealed receipts、逐来源账本与 SHA256SUMS；校验远端 commit SHA | 窗口缓冲 44h |

**总申请画像**：整体无人值守窗口目标 **120h**、硬上限 **168h**；其中 S3b 全量指纹提取显式申请 `--authorize-cpu-campaign` + `--max-wall-seconds 259200`（72h），S4 申请闭包 cap 259200s（72h），S3a ≤4h，GPU 仅 4h 且在旧 V3 空闲且另行授权后。所有数值见 `CPU_QUOTA_REQUEST.json`（`requested`；`authorization_granted=false`）。

## 3. CPU / GPU 资源调度与旧 V3 保护

- **旧 V3 优先且只读监控**：当前 GPU 利用率 100%，剩余 46 任务/约 57.75 估计 GPU 小时。绝不停止、重启、抢占或修改旧 V3、DAG、caches、网络或 `gpu.lock`。CPU 任务使用 `nice -n 19 ionice -c 3`、单线程解码、`CUDA_VISIBLE_DEVICES=""`；60s 只读 watcher 读取真实 heartbeat/watchdog/status/whitelist 并在告警或磁盘 <20 GiB 时优雅暂停，写入 cursor 后退出。
- **CPU 利用策略**：按冻结要求保持单进程单线程（实测约 1 个逻辑核、2.35 GiB RSS、接近线性 6.16 clips/s）；其余 31 核留给系统/旧 V3，不擅自并行化（并行会破坏冻结单进程确定性/分片顺序并增加旧 V3 I/O 干扰，如需并行需协议方单独批准）。
- **GPU 利用策略**：旧 V3 运行期间 GPU 继续 100% 服务旧 V3；旧 V3 完成后，只有在隔离通过且获得独立 GPU 授权时使用 4h 连续正式窗口，CPU 重任务在该 4h 内暂停；若无授权则保持 GPU 空闲，不启动任何 CUDA。旧 V3 剩余 57.75 GPU h 预计可在 120–168h 窗口前段完成（可并行于 CPU 低优先级提取）。

## 4. 断点续跑与自动结果推送

- **S3b 断点续跑**：存在 `pdq_campaign/shards/*.npz + *.meta.json` 时校验 `.npz` SHA、文件 SHA256/mtime、来源/角色/toolchain；有效缓存跳过，无效重建；`cpu_budget_extract_ledger.json` 持久保存累计 wall/CPU、cursor、暂停原因；重启时同阶段 cap 取 `min(prev_cap, new_cap)`，绝不重置；每 256 条写 shard。benchmark 的 `cpu_budget_benchmark_ledger.json` 原样保留。
- **S3a 断点**：冻结 cohorts 在原始 manifest 上固定、不替换失败样本、不调阈值；任何 gate 失败即 `VALIDATION_FAILED_HOLD`。
- **S4 断点续跑**：`ExternalClosureStore` SQLite WAL 持久化候选去重、验证结果/strong/suspect 边、`wide_queried`/`narrow_queried` 进度；`verify_candidate_pair_temporal` 与阶段 telemetry 可崩溃恢复；`--db-chunk-frames 2000000` 保证宽/窄索引不同时驻留内存；按块/轮检查点。
- **自动结果推送**：随交付附 `auto_push_stage_results.py`（已做 py_compile/help/dry-run 验证）。未来每个阶段完成、暂停/失败事件及每 6h 检查点：只收集小体积封签回执/摘要/账本/diff（跳过 raw media、权重、大特征矩阵、大 shard；单文件与总大小上限），生成 `SHA256SUMS.txt`，在独立结果分支提交，SSH push 失败进入本地重试队列并重试，成功后用 `git ls-remote` 校验远端 SHA 并写推送回执。本轮交付本身即按此流程推送验证。

## 5. 近重复检测复杂度说明（S4 风险）

- 预计输入约 **29.5M 帧**（来自 S2 外推）。Narrow donor MIH：8×32-bit、radius=1、Hamming≤15；Wide frontier MIH：6×26+4×25-bit、radius=2、Hamming≤29；均为 100% 精确召回、不截断热桶、无 Top-K。
- 主要 CPU 成本：约 15 个 2M 帧 DB chunk 上的桶查询（所有 donor clip × orig/mirror 帧），以及候选对的时间序列严格单调 DP（O(K²)、斜率 0.75–1.35 与反向、残差 ≤0.55s）和迭代闭包；SQLite 候选对/边表和 `verified_pairs` 可能占用数十 GB 级磁盘（需实测 telemetry）。
- 保护措施：20 GiB 最低磁盘、单线程低优先级、72h cap、逐 chunk/轮持久化、可中断续跑、自动推送 checkpoint；若达到 cap 可在 168h 缓冲内按同 cap 续；若闭包显示 500K 不可达或验证失败，按冻结协议停止并报告，不自行放宽。

## 6. 真实科研价值

1. 为全部 1,101,712 段本地真实媒体建立 Meta PDQ256（orig+mirror）+ 文件 SHA256 片段级指纹，并诚实量化约 1% 静态/低多样性 UNCHECKED 片段；
2. 运行冻结的 200+200 真实视频/8 变换自动验证与 Wilson 置信区间门禁，绝不调阈值或丢弃样本；
3. 做 100% 精确 Wide/Narrow MIH + 时间对齐 + 传递闭包，形成真实近重复图与保守 suspect 隔离，最终回答 `42-A` 源级 `100K→500K` 合规供体链是否真实可行；
4. 只有全部通过后才在授权窗口评估 128+8 正式先导，保持科研可复核、可恢复、自动推送。

## 7. 本轮停止点

本方案是**申请**，未执行 S3a/S3b/S4/S5/S6；当前 `cpu_campaign_authorized=false`、`execution_authorized=false`，不得自动开始全量指纹或 GPU 先导。等待对 `CPU_QUOTA_REQUEST.json` 中额度的明确批准。
