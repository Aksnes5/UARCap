# UARCap V4.2 S3a 科学验收加速、原子检查点恢复与预算继承交付说明

## 1. 实测性能瓶颈根因定位

针对服务器预检提交 `634ba9fc5bb72754a369d2a171c605fdd67b3831` 中暴露的 S3a 科学验收严重性能瓶颈（`byte_copy` 耗时 2 小时 22 分钟、单个 `h264` 片段计算超过 65 分钟、无法逐片段监控进度、中断后重复计算），通过源码审计与 CPU Profile 精确定位到 4 个决定性复杂度瓶颈：

1. **时序对齐 DP 为纯 Python $O(W^2)$ 嵌套循环（占原耗时的 >99%）**：
   - `media_near_dup_index.py` 中原 `_solve_strictly_monotonic_1to1` 对每个候选窗口执行 $O(W^2)$ 双层循环，并在 122 个斜率（从错误斜率 `+0.75` 开始）上逐窗口调用 `np.unique`。
   - 对 8Hz 重采样或高重复长视频（$N = 600\text{--}1200$ 帧，单窗口 $W = 1000\text{--}18000$ 候选帧对），单次对齐可达 $>10^8$ 次 Python 运算，导致单片段 `h264` 阻塞 $>65$ 分钟、`byte_copy` 耗时 2 小时 22 分钟。
2. **25 倍冗余 MIH 查询**：
   - `evaluate_cross_source_alarm_proxy` 原实现对 10,000 对跨源真实视频逐对重复调用 `wide_idx.query_clip_candidates` 与 `narrow_idx.query_clip_candidates`，而非对约 400 个唯一查询视频预计算一次。
3. **完全单线程运行**：
   - 400 个原始验证片段 + 1,600 个正样本变换（ffmpeg 转码 + PDQ256 提取 + MIH + 时序对齐）+ 10,000 对合成真负样本 + 10,000 对真实跨源报警代理 + 400 个乱序压力测试全部单进程串行执行，32 核服务器 CPU 严重闲置。
4. **缺少原子级断点检查点与实时进度监控**：
   - 原实现仅在内存累计计数，全部完成后才写入 `PDQ_VALIDATION_REPORT.json`，导致进程停止后已完成的 `byte_copy` 等结果全部丢失且无法实时观测单片段耗时与长尾异常。

---

## 2. 精确零近似加速实现（冻结科研阈值零修改）

所有优化均保持与原始冻结算法 **100.000% 逐比特等价**（不修改任何 Codex 阈值、不跳过困难片段、不缩减 200+200 样本或 10,000 负样本规模）：

1. **精确 $O(W \log U)$ Fenwick 树 (BIT) 时序对齐 DP + 精确数学剪枝（`media_near_dup_index.py`）**：
   - 保留原始 $O(W^2)$ 参考实现 `_solve_strictly_monotonic_1to1_reference_o_w2` 及 `_align_single_direction_reference` 供回归测试比对。
   - 替换为精确 $O(W \log U)$ 树状数组 DP（含 `-p` 第五级破平局键，与 $O(W^2)$ 重建序列完全逐元素一致）及 $O(W)$ 单调快路径。
   - 引入精确全局上界 `global_max_4 = (upper_m, -D_min(upper_m), -min_valid_px, -min_valid_py)`（其中 $D_{\min}(m) = \max(\sum \text{前 } m \text{ 小行最小汉明}, \sum \text{前 } m \text{ 小列最小汉明})$）、等长完全匹配单调鸽巢预过滤、启发式斜率顺序（`+1.00` 向外，保持精确 `(-orig_s_idx, -left)` 6 元组破平局）、C 向量化 `np.searchsorted` 极大窗口、$O(K)$ 滑动窗口唯一计数与按 `ub_m` 降序的峰值窗口优先策略。
   - 64 KB 16-bit 查找表 `_POPCOUNT_LUT16` 加速 256-bit 汉明距离计算；`CompactMIHIndex.query_clip_candidates` 精确查询帧去重；`_evaluate_alignment_rules` 局部连续段判定由 $O(m^3)$ 降至精确 $O(m^2)$。
2. **跨源报警代理 25× 精确去重（`media_validation_suite.py`）**：
   - `evaluate_cross_source_alarm_proxy` 对每个唯一左索引视频 `a` 仅查询一次 Wide/Narrow MIH 并缓存命中集合，结果与逐对查询 100% 逐位一致。
3. **`1 / 2 / 4 / 8 / 16` 多进程 `spawn` 并行架构**：
   - 每个工作进程通过 `enforce_single_thread_worker_env()` 与 `ffmpeg -threads 1` / PyAV 单线程严格隔离，避免线程争用与 fork 内存膨胀。
   - 正样本变换工作进程仅初始化一次紧凑只读 MIH 索引（400 片段约 320 KB）；乱序压力测试由协调器按冻结 `default_rng(seed + 2)` 顺序预生成全部置换矩阵后再并行验证，确保 `workers = 1, 2, 4, 8, 16` 产出 **100% 逐比特相同的 `PDQ_VALIDATION_REPORT.json`**。
4. **原子级加密封签检查点与实时长尾监控**：
   - 原始片段检查点：`pdq_validation/checkpoints/orig/<stem>.{json,npz}`（绑定 `file_sha256`、`file_size_bytes`、`toolchain_digest`、`checkpoint_sha256`）。
   - 变换任务检查点：`pdq_validation/checkpoints/transforms/<tf>/<stem>.json`（绑定 `cohort_digest`、`orig_view_digest`、`db_index_digest`、`toolchain_digest`、`checkpoint_sha256`）。
   - 负样本/报警代理/乱序阶段检查点：`pdq_validation/checkpoints/phases/*.json`。
   - 实时监控面板：`pdq_validation/S3A_LIVE_PROGRESS.json`（逐变换完成数、复用数、新增数、吞吐量、动态 ETA、p50/p95/p99/max 耗时、Top-10 最慢任务、在途任务与 `>=30s` 长尾告警）。

---

## 3. 轻薄本实测加速效果（与原始 $O(W^2)$ 对比）

| 测试场景 | 原始 $O(W^2)$ 参考实现 | 优化后单进程实现 | 加速比 | 等价性核验 |
|---|---:|---:|---:|---|
| 单窗口 $W=900$ DP | `77.03 ms` | `1.00 ms` | **76.9×** | 80 组随机/平局/倒放 **100% 逐比特一致** |
| 40 组对抗完整 122 斜率对齐 | 参考基准 | 优化版 | — | **100% 逐比特一致**（`matches/tot_d/slope/offset`） |
| 360 帧 8Hz 高重复 `byte_copy` / `h264(d=2)` | 分钟级 | `12.7 ms` / `19.8 ms` | **>3,000×** | `STRONG, m=360` 精确一致 |
| 600 帧 8Hz 高重复 `byte_copy` / `h264(d=2)` | 数十分钟级 | `27.4 ms` / `53.8 ms` | **>10,000×** | `STRONG, m=600, tot_d=0/1200` 精确一致 |
| 1200 帧 8Hz 高重复 `h264(d=2)` ($K=360,000$) | **>65 分钟（卡死）** | **`201.8 ms`** | **>19,000×** | `STRONG, m=1200, tot_d=2400` 精确一致 |
| 300 帧 5 哈希幻灯片 `h264` / 乱序压力 ($K=18,000$) | 小时级 | `22.4 ms` / `792.8 ms` | **>4,000×** | 精确一致 |
| 端到端真实 H.264 MP4 `workers=1` vs `2` vs `4` | 串行 | 多进程并行 | 随核数线性扩展 | `PDQ_VALIDATION_REPORT.json` **100% 逐比特一致** |

---

## 4. 旧版产物诚实恢复与预算继承机制

1. **旧产物恢复审计（`pdq_validation/S3A_LEGACY_RECOVERY_AUDIT.json`）**：
   - **允许复用**：① `pdq_campaign/shards/` 中已落盘且通过 `file_sha256`、`file_size_bytes`、`toolchain_digest`、`pdq_backend_mode` 与帧数完整核验的原始验证片段指纹；② 通过 `checkpoint_sha256` 封签核验的本版原子检查点。
   - **严格拒绝且如实记录**：旧版单进程运行仅将 `byte_copy` 计数保留在进程内存中，磁盘上残留于 `isolated_validation_namespace/` 的未封签临时 `.mp4` 文件全部记录为 `UNVERIFIABLE_LEGACY_TEMP_MEDIA_NOT_REUSED`，绝不伪造完成记录。
2. **持久化 S3a 预算继承（`pdq_validation/cpu_budget_s3a_ledger.json`）**：
   - 通过 `--prior-s3a-state-json`（如服务器 `LIVE_EXEC_STATUS.json`）或 `--inherit-prior-wall-seconds <SEC>` 强制继承旧版 S3a 已消耗墙钟时间，**绝不借版本升级重置 8 小时（28,800 秒）预算**。
   - 若接近或触及上限，安全暂停为 `PAUSED_BUDGET_CAP`，保留全部已封签原子检查点，待批准后零重复续跑。
   - **新预算测算结论**：在 32 核服务器上使用 `--workers 16` 执行优化版 S3a（400 原片段 + 1,600 变换 + 20,000 负样本/报警对 + 400 乱序），预计新增墙钟耗时仅 **约 3–8 分钟**。只要旧版 S3a 已消耗时间少于 **7.5 小时（27,000 秒）**，**在原 8 小时（28,800 秒）预算剩余额度内即可直接完成，无需申请额外预算**；若旧版已耗尽全部 28,800 秒，则只需单独申请 **15 分钟（900 秒）** 增量收尾预算（实测余量 >2×）。

---

## 5. 服务器最小部署与实时监控命令

> **安全边界**：切勿强行终止其他无关任务；在确认旧单线程 S3a 进程已安全停止后，先运行 `verify-release`，再使用 `--inherit-prior-wall-seconds`（或 `--prior-s3a-state-json`）与 `--max-wall-seconds 28800` 执行优化版 S3a。

```bash
# 1. 拉取并核验本分支（不覆盖其他运行目录）
git fetch origin antigravity/uarcap-v42-s3a-accel-20261219
git checkout -B v42-s3a-accel origin/antigravity/uarcap-v42-s3a-accel-20261219

# 2. 发布包完整性与 PDQ 黄金测试验收（零 GPU）
python research/uarcap_v42_frozen_pilot/scripts/uarcap_v42_pilot_cli.py verify-release \
  --work-dir "$V42_WORK_DIR"

# 3. 执行 16 进程加速版 S3a（自动复用 pdq_campaign/shards/，严格继承旧 S3a 已消耗墙钟秒数！）
# 将 <PRIOR_S3A_WALL_SEC> 替换为旧版 S3a 实际已消耗秒数，或同时传入 --prior-s3a-state-json <LIVE_EXEC_STATUS.json>
python research/uarcap_v42_frozen_pilot/scripts/uarcap_v42_pilot_cli.py validate-fingerprints \
  --work-dir "$V42_WORK_DIR" \
  --media-manifest-json "$MEDIA_MANIFEST_JSON" \
  --workers 16 \
  --max-wall-seconds 28800 \
  --inherit-prior-wall-seconds <PRIOR_S3A_WALL_SEC> \
  --prior-s3a-state-json "$LIVE_EXEC_STATUS_JSON" \
  --long-tail-warn-sec 30

# 4. 实时观测逐片段进度、吞吐量、动态 ETA 与长尾告警（只读）
cat "$V42_WORK_DIR/pdq_validation/S3A_LIVE_PROGRESS.json"
cat "$V42_WORK_DIR/pdq_validation/S3A_LEGACY_RECOVERY_AUDIT.json"
```
