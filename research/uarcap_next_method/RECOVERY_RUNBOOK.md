# 故障恢复与异常处理手册 (`RECOVERY_RUNBOOK.md`)

本手册覆盖断电、进程异常退出、CUDA OOM、资产缺失与科学失败五类场景的标准处置流程。

## 1. 断电或进程意外中断（无损断点续跑）

- 调度器在每次任务状态迁移时原子写入 `NEXT_METHOD_DAG_STATE.json`，各阶段逐样本进度通过 `fsync` 实时追加至 `sample_progress.jsonl` / `b1_progress.jsonl`，教师强制与生成输出持久化至 `caches/tf_cache` 与 `caches/gen_cache`。
- **恢复命令**（直接重跑同一命令，无需手动改状态文件）：
  ```bash
  python3 research/uarcap_next_method/scripts/run_overnight_next_method.py \
    --runtime-dir "$RUN_DIR" --max-gpu-hours 18.0
  ```
- 重启后 `OvernightDAGEngine` 自动将残留的 `RUNNING` 任务恢复为 `PENDING`，已验证完成的 `COMPLETE_VERIFIED` 任务与已落盘样本缓存均自动跳过，**绝不重复计算**。

## 2. 技术故障 (`FAILED_TECHNICAL`) 与防死循环机制

- 偶发 I/O 或瞬态异常触发 `FAILED_TECHNICAL`，调度器最多自动重试 **2 次**；
- 若连续两次触发**相同错误签名 (`error_signature`)**，调度器立即耗尽重试额度并终止该任务重试，防止死循环；
- 若服务器执行暴露出新的程序 Bug：**保留日志交回 Windows 轻薄本修复，不得在服务器现场大规模重写算法代码**。

## 3. 科学失败 (`FAILED_SCIENTIFIC`) — 严禁自动重试

以下门禁未通过时任务标记为 `FAILED_SCIENTIFIC`，**调度器绝不自动重试**：
- `b1_probe_96` 失败 $\to$ 自动将 `b2_train_512_dev300`、`r1_b_replication_300`、`r2_b_core_ablations` 标为 `SKIPPED_BY_GATE`，自动切入 `a0_dispute_gate` $\to$ `a1_lcev_train_eval` $\to$ `c0`/`c1` $\to$ `r3`；
- `a0_dispute_gate` 失败（上界 $< 1.0$ CIDEr）$\to$ 自动跳过 `a1_lcev_train_eval`，转向检查 `c0`；
- `c0_mrrb_pair_and_probe_gate` 失败（来源 $< 256$ 或显存 $> 44$ GiB 或梯度异常）$\to$ 自动跳过 `c1_mrrb_train_vs_plain_ft`；
- 若 B、A、C 全部科学失败 $\to$ 完整保留负结果并自动写入 `NEXT_METHOD_RESEARCH_HOLD.json`，**严禁回退扩张旧 QFES 或 P10**。

## 4. CUDA OOM 处理

- 所有支持批处理的 GPU 调用使用 `run_with_oom_batch_backoff()`：默认从 `batch_size=1` 起步；若更大批次触发 OOM，清空 `torch.cuda.empty_cache()` 并确定性折半批大小，**绝不改变梯度/推理语义**。
- 峰值显存目标 $\le 44$ GiB（A6000 48GB 留 4 GiB 安全余量）。若 `batch_size=1` 仍 OOM，任务安全报错并标记 `FAILED_TECHNICAL`，不破坏已有缓存。

## 5. 资产阻塞 (`BLOCKED_BY_ASSET`) 与 V3 锁冲突

- 若 `V3 RESEARCH_HOLD.json` 尚未激活或 `gpu.lock` 被旧版 V3 Worker 占用，新调度器拒绝抢占并记录 `BLOCKED_BY_ASSET` / 等待状态；**严禁手动 `rm /home/bn/videoufo_research/gpu.lock`**。
- 若检测到 `xclip_visual_features` 仅为 `[N, D]` 全视频池化特征，直接复用 `RealEVCapGeneratorBridge.extract_or_load_frame_qformer_queries()` 缓存 `[16, 32, 768]` 逐帧特征即可支持局部视觉窗口干预。
