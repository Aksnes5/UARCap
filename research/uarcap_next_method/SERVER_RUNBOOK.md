# Ubuntu A6000 服务器验收与启动手册 (`SERVER_RUNBOOK.md` — V2 定点修复版)

本手册面向 Ubuntu + RTX A6000 48GB 服务器端执行者（Claude Code / 人工终端），全程 **无需重写核心算法代码**。

## 1. 严禁操作红线（与旧版 V3 共存）

- 旧版 V3 真实运行目录默认为 `/home/bn/uarcap_v3_runtime`（可在 `SERVER_RUNTIME_CONFIG.json` 中显式覆盖 `v3_runtime_root` / `v3_research_hold_path` / `v3_worker_lock_path`）；
- 严禁修改、删除或覆盖 `/home/bn/videoufo_research/gpu.lock`；
- 严禁中止或抢占正在运行的旧版 V3 Worker（当 V3 繁忙时，新调度器自动进入 `WAITING_FOR_V3_AND_GPU_LOCK` 轮询等待，绝不直接判永久阻塞）；
- 严禁修改旧版 V3 `TASK_DAG_LIVE.json`、`RESEARCH_HOLD.json`、历史预测与 PPT；
- 所有新方法运行产物与缓存置于独立目录（推荐 `/home/bn/videoufo_research/next_method_runs/run_20261214/`）。

## 2. 独立工作区拉取、SHA 校验与离线测试

```bash
WORK=/home/bn/videoufo_research/next_method_workspace
mkdir -p "$WORK" && cd "$WORK"
git clone --branch antigravity/uarcap-next-method-development-20261214 \
  https://github.com/Aksnes5/UARCap.git repo
cd repo
git rev-parse HEAD
python3 -c "
import hashlib, pathlib
root = pathlib.Path('research/uarcap_next_method')
for line in (root/'SHA256SUMS.txt').read_text().splitlines():
    if not line.strip(): continue
    exp, rel = line.split('  ', 1)
    got = hashlib.sha256((root/rel).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    assert got == exp, f'MISMATCH {rel}: {got} != {exp}'
print('SHA256SUMS_VERIFIED_OK')
"
pytest -v research/uarcap_next_method/tests
```

## 3. 编写 `SERVER_RUNTIME_CONFIG.json` 并运行 CPU 预检（可在 V3 跑 GPU 时同步执行）

在 `$RUN_DIR/SERVER_RUNTIME_CONFIG.json` 填入服务器真实路径（**绑定路径永远优先于默认路径**）：
```json
{
  "evcap_repo_root": "/path/to/UARCap/evcap_external",
  "vicuna_7b_v13_local_dir": "/path/to/local/vicuna-7b-v1.3",
  "evcap_msrvtt_checkpoint": "/path/to/evcap_msrvtt_best.pt",
  "metadata_json": "/path/to/msrvtt/train_val_videodatainfo.json",
  "references_json": "/path/to/msrvtt/train_references.json",
  "visual_tsv_path": "/path/to/msrvtt/train_16frames.tsv",
  "frame_qformer_cache_dir": "/home/bn/videoufo_research/next_method_runs/run_20261214/caches/frame_qformer_16x32x768",
  "base_ext_json": "/path/to/msrvtt_train_base_k5.json",
  "indb_pool_json": "/path/to/msrvtt_train_indb_top20.json",
  "crossdb_pool_json": "/path/to/msrvtt_train_videoufo_full_top20.json",
  "source_split_manifest_path": "/home/bn/videoufo_research/next_method_runs/run_20261214/stage0/SOURCE_SPLIT_MANIFEST.json",
  "stage0_feasibility_gate_path": "/home/bn/videoufo_research/next_method_runs/run_20261214/stage0/FEASIBILITY_GATE.json",
  "cocoeval_dir": "/path/to/pycocoevalcap",
  "require_official_scorer": true,
  "v3_runtime_root": "/home/bn/uarcap_v3_runtime",
  "shared_gpu_lock_path": "/home/bn/videoufo_research/gpu.lock",
  "precision_mode": "fp16",
  "seed": 42
}
```

运行 CPU 只读探测与 Stage 0（来源隔离 + 真实 Vicuna Tokenizer 预算门禁）：
```bash
RUN_DIR=/home/bn/videoufo_research/next_method_runs/run_20261214
mkdir -p "$RUN_DIR"

python3 research/uarcap_next_method/scripts/SERVER_ASSET_PROBE.py \
  --runtime-config "$RUN_DIR/SERVER_RUNTIME_CONFIG.json" \
  --output "$RUN_DIR/SERVER_ASSET_PROBE_RESULT.json"

python3 research/uarcap_next_method/scripts/run_stage0_cpu_feasibility.py \
  --output-dir "$RUN_DIR/stage0" \
  --metadata-json <实际metadata_json> \
  --base-ext-json <实际base_ext_json> \
  --indb-pool-json <实际indb_pool_json> \
  --crossdb-pool-json <实际crossdb_pool_json> \
  --vicuna-dir <已认证本地vicuna-7b-v1.3目录>
```

确认 `$RUN_DIR/stage0/FEASIBILITY_GATE.json` 中 `overall_status == "PASS"` 且 `tokenizer_is_real_vicuna == "PASS"`。

## 4. 启动 12–18h 无人值守调度（支持安全等待 V3 暂停 + 自动补齐 Q-Former 缓存）

可直接从任意工作目录执行（若 V3 仍在运行，自动在 `WAITING_FOR_V3_AND_GPU_LOCK` 轮询等待直到 V3 写入 `RESEARCH_HOLD.json` 并释放 `gpu.lock`）：
```bash
nohup python3 research/uarcap_next_method/scripts/run_overnight_next_method.py \
  --runtime-dir "$RUN_DIR" \
  --runtime-config "$RUN_DIR/SERVER_RUNTIME_CONFIG.json" \
  --max-gpu-hours 18.0 \
  --v3-wait-poll-sec 30 \
  --v3-wait-timeout-sec 14400 \
  > "$RUN_DIR/overnight_stdout.log" 2>&1 &
```
> 调度器会自动执行 `stage0b_prep_assets` 从 16 帧 TSV 断点续跑提取缺失的 `[16,32,768]` EVCap 逐帧 Q-Former 缓存（绝不以 `[N,D]` 全局 X-CLIP 特征冒充），随后按门禁顺序推进 B0 $\to$ B1 $\to$ B2 $\to$ A0/A1 $\to$ R1/R2/C0/C1/R3。

## 5. 完成后脱敏结果汇总与 Git 交付

```bash
python3 research/uarcap_next_method/scripts/summarize_next_method_results.py \
  --runtime-dir "$RUN_DIR"
```
仅提交脱敏后的 `NEXT_METHOD_RESULTS_SUMMARY.json/.md`、`NEXT_METHOD_RESEARCH_HOLD.json` 与各阶段 `TASK_RECEIPT.json`。
