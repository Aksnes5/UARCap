# Ubuntu A6000 服务器验收与启动手册 (`SERVER_RUNBOOK.md`)

本手册面向 Ubuntu + RTX A6000 48GB 服务器端执行者（Claude Code / 人工终端），全程 **无需重新阅读历史仓库、无需编写新算法代码**。

## 1. 严禁操作红线（V3 生产共存）

- 严禁修改、删除或覆盖 `/home/bn/videoufo_research/gpu.lock`；
- 严禁中止或抢占正在运行的旧版 V3 Worker；
- 严禁修改旧版 V3 `TASK_DAG_LIVE.json`、`RESEARCH_HOLD.json`、历史预测文件与 PPT；
- 所有新方法运行产物、缓存与状态严格置于独立目录（推荐 `/home/bn/videoufo_research/next_method_runs/run_20261214/`）。

## 2. 独立工作区拉取与完整性核验

```bash
WORK=/home/bn/videoufo_research/next_method_workspace
mkdir -p "$WORK" && cd "$WORK"
git clone --branch antigravity/uarcap-next-method-development-20261214 \
  https://github.com/Aksnes5/UARCap.git repo
cd repo
git rev-parse HEAD
# 核对全量文件 LF 归一化 SHA256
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
```

## 3. CPU 预检（可在 V3 仍在跑 GPU 时安全执行）

```bash
RUN_DIR=/home/bn/videoufo_research/next_method_runs/run_20261214
mkdir -p "$RUN_DIR"

# Step 3.1: 运行自带离线测试，确认服务器 Python 环境依赖正常
pytest -v research/uarcap_next_method/tests

# Step 3.2: 只读资产与特征张量形态探测（核实 Vicuna 本地目录、EVCap 权重、时序特征、V3 锁状态）
python3 research/uarcap_next_method/scripts/SERVER_ASSET_PROBE.py \
  --output "$RUN_DIR/SERVER_ASSET_PROBE_RESULT.json"

# Step 3.3: CPU Stage 0（来源隔离划分 + 真实 Vicuna Tokenizer 预算覆盖门禁）
python3 research/uarcap_next_method/scripts/run_stage0_cpu_feasibility.py \
  --output-dir "$RUN_DIR/stage0" \
  --metadata-json <实际MSR-VTT官方trainval元数据JSON> \
  --base-ext-json <实际默认k5检索证据JSON> \
  --indb-pool-json <实际同库Top20候选JSON> \
  --crossdb-pool-json <实际VideoUFO跨库Top20候选JSON> \
  --vicuna-dir <已认证本地vicuna-7b-v1.3目录>
```

检查 `$RUN_DIR/stage0/FEASIBILITY_GATE.json`：`overall_status == "PASS"` 且 `tokenizer_is_real_vicuna == "PASS"` 后再进入 GPU 阶段。

## 4. 生成 `SERVER_RUNTIME_CONFIG.json` 并启动 12–18h 无人值守调度

在确认旧版 V3 已进入 `RESEARCH_HOLD.json` 且共享 `gpu.lock` 空闲后，写入 `$RUN_DIR/SERVER_RUNTIME_CONFIG.json`（填入 Step 3.2 核实通过的真实路径），后台启动无人值守调度器：

```bash
nohup python3 research/uarcap_next_method/scripts/run_overnight_next_method.py \
  --runtime-dir "$RUN_DIR" \
  --max-gpu-hours 18.0 \
  > "$RUN_DIR/overnight_stdout.log" 2>&1 &
```

监控进度（只读）：
```bash
cat "$RUN_DIR/NEXT_METHOD_HEARTBEAT.json"
cat "$RUN_DIR/NEXT_METHOD_DAG_STATE.json" | head -n 40
```

## 5. 任务结束后的脱敏结果汇总与 Git 交付

全部授权任务结束后，调度器自动生成 `$RUN_DIR/NEXT_METHOD_RESEARCH_HOLD.json`。执行脱敏汇总：
```bash
python3 research/uarcap_next_method/scripts/summarize_next_method_results.py \
  --runtime-dir "$RUN_DIR"
```
仅提交脱敏后的 `NEXT_METHOD_RESULTS_SUMMARY.json`、`NEXT_METHOD_RESULTS_SUMMARY.md`、`NEXT_METHOD_RESEARCH_HOLD.json` 及各阶段 `TASK_RECEIPT.json` 至新的结果分支（绝不提交权重、原始视频、缓存或凭证）。
