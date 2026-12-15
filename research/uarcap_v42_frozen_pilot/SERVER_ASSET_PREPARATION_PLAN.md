# 服务器端 CPU 资产准备与来源隔离执行计划（零 GPU）

- **前提约束**：全程仅用低优先级 CPU（`CUDA_VISIBLE_DEVICES=""`，`nice -n 19 ionice -c3`），**严禁触碰旧 V3 Worker/DAG/Watchdog/缓存/GPU 锁**，严禁自动下载 VideoUFO 视频。
- **预算归属**：本阶段属于前置资产核查与来源隔离准备，独立记录 CPU/磁盘成本；不与 4 小时正式先导 GPU 时钟混淆（但任何进入正式先导专用的校准与验收工作，按冻结协议计入 4 小时总时钟）。

## 步骤 1：拉取冻结开发分支到独立目录（不动生产仓库）

```bash
mkdir -p /home/bn/videoufo_research/v42_frozen_pilot_workspace
cd /home/bn/videoufo_research/v42_frozen_pilot_workspace
git clone --branch antigravity/uarcap-v42-frozen-pilot-development-20261215 --single-branch https://github.com/Aksnes5/UARCap.git repo_v42
cd repo_v42
git rev-parse HEAD   # 必须核验等于轻薄本交付的冻结 40 位 SHA
```

## 步骤 2：只读资产与 `search.py` 核验（`inspect-assets`）

```bash
export CUDA_VISIBLE_DEVICES=""
PY=/home/bn/uarcap_v3_runtime/venv_preflight/bin/python
WD=/home/bn/videoufo_research/v42_frozen_pilot_runs/run_01

nice -n 19 ionice -c3 $PY research/uarcap_v42_frozen_pilot/scripts/uarcap_v42_pilot_cli.py \
  inspect-assets --work-dir "$WD"
```

同步人工/脚本只读读取 `/home/bn/videoufo_research/evcap_external/search.py`，确认：
- `search.py` 精确 SHA256；
- `beam_search` 默认 `entry_length`（确定精确 `decode_reserve_tokens`）与 `stop_token`；
- 确认 `prompt_evcap_msrvtt_detail_smallcap.txt` SHA256 为 `119769a19d782a6c61394c013e5d38a815fe3e9a8ca3baae87698f2c819ae4dc`（含尾随 `\n`）；
- 生成签署的 `$WD/generator_config_freeze.json`（`freeze_status = "FROZEN_VERIFIED"`，严禁混用 3-beam 与 5-beam）。

## 步骤 3：本地媒体清查与来源隔离规划（`prepare-isolation`）

```bash
nice -n 19 ionice -c3 $PY research/uarcap_v42_frozen_pilot/scripts/uarcap_v42_pilot_cli.py \
  prepare-isolation --work-dir "$WD" --plan-only
```

- 核实服务器本地实际存在多少 MSR-VTT 与 VideoUFO 媒体文件或既有视觉指纹；
- **关键安全规则**：若服务器不具备覆盖候选 VideoUFO 供体的本地媒体或已核验视觉指纹，系统将保持 **`DATA_ISOLATION_BLOCKED`**，此时**必须停止并上报阻塞**，严禁降级为仅靠 YouTube ID 匹配，严禁下载 109 万外部视频。

## 步骤 4：仅当 `ISOLATION_VERIFIED` 后构建 128+8 队列与 `100K->500K` 合规链

```bash
nice -n 19 ionice -c3 $PY research/uarcap_v42_frozen_pilot/scripts/uarcap_v42_pilot_cli.py \
  build-cohort-chain --work-dir "$WD"
```

- 严格按 `SHA256('V4|'+canonical_component_key)` 冻结 128 先导源 + 8 校准源；
- 严格按 `SHA256('42-A|'+canonical_donor_source)` 整源累加构建 `100K -> 500K` 链并校验嵌套、去重和 `E` 向量等价。

## 步骤 5：CPU 总门禁核验（`validate-assets`）

```bash
nice -n 19 ionice -c3 $PY research/uarcap_v42_frozen_pilot/scripts/uarcap_v42_pilot_cli.py \
  validate-assets --work-dir "$WD" --generator-freeze-json "$WD/generator_config_freeze.json"
```

只有当 `receipt_validate_assets.json` 返回 `"status": "PASS"` 后，才允许进入独立的 GPU 验收审批。
