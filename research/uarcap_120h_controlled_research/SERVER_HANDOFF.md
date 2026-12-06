# Ubuntu Server Handoff & Unattended Execution Guide

## 1. Strict Server Operating Contract

- **Frozen Code First**: The Ubuntu server pulls the pinned commit from branch `antigravity/uarcap-120h-controlled-research`. Do **NOT** invent new research hypotheses, alter frozen algorithms, tune P2 on `test2690`, or modify historical Direction D / v3.1.0 outputs.
- **Read-Only Original Mount**: Never write inside `/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/...`. All runtime artifacts live under `/home/bn/uarcap_120h_runtime`.
- **Non-Interference**: Never alter Ubuntu networking, remote desktop services, or other running GPU projects. Always honor shared `/home/bn/videoufo_research/gpu.lock` via `flock`.
- **Safe Git Delivery Only**: Milestone pushes go ONLY to dedicated results branch `bn/uarcap-120h-results-20261206` via `scripts/stage_git_deliver.sh` (hard-blocks `.pt`, `.pth`, `.bin`, `.mp4`, `.npy`, `.npz`, secrets, and `EVCapCode/`).

---

## 2. Quick-Start Deployment Commands (Ubuntu Server)

```bash
# 1. Clone or fetch frozen development branch
REPO_DIR=/home/bn/UARCap_120h_repo
RUNTIME_DIR=/home/bn/uarcap_120h_runtime
BRANCH=antigravity/uarcap-120h-controlled-research

if [ ! -d "$REPO_DIR/.git" ]; then
  git clone https://github.com/Aksnes5/UARCap.git "$REPO_DIR"
fi
cd "$REPO_DIR"
git fetch origin "$BRANCH"
git checkout -B "$BRANCH" "origin/$BRANCH"

# Verify pinned commit SHA matches handoff prompt before running!
git rev-parse HEAD

# 2. Run standalone Stage 1 Scientific Preflight check (fast read-only inspection first)
PYTHONPATH="$REPO_DIR/research/uarcap_120h_controlled_research/src" \
  /home/bn/anaconda3/envs/videollama2/bin/python \
  research/uarcap_120h_controlled_research/scripts/server_preflight.py \
  --mode server \
  --repo-root "$REPO_DIR" \
  --out-receipt "$RUNTIME_DIR/state/PREFLIGHT_INITIAL.json"

# 3. Launch autonomous 120-168h orchestrator + install 30-min systemd watchdog timer
nohup bash research/uarcap_120h_controlled_research/scripts/start_120h_research.sh "$RUNTIME_DIR" \
  > "$RUNTIME_DIR/logs/launcher_nohup.log" 2>&1 &
```

---

## 3. Monitoring & Recovery Commands

```bash
# Check live DAG verdict, completed count, GPU hours, and active/blocked/failed tasks
jq '.summary' /home/bn/uarcap_120h_runtime/state/TASK_DAG.json

# Check 30-min systemd watchdog timer status
systemctl --user status uarcap-120h-watchdog.timer
tail -n 20 /home/bn/uarcap_120h_runtime/watchdog/patrol_log.jsonl

# Check latest staged Git delivery receipt
cat /home/bn/uarcap_120h_runtime/delivery/DELIVERY_STATUS.json

# Check GPU & orchestrator logs
nvidia-smi
tail -n 40 /home/bn/uarcap_120h_runtime/logs/orchestrator_master.log
```

---

## 4. Direct Copy-Paste Server Agent Handoff Prompt

Use the exact prompt block below when handing execution to the Ubuntu server agent (replace `<PINNED_COMMIT_SHA>` with the final pushed SHA reported at delivery):

```text
# UARCap 120–168小时无人值守科研计划——Ubuntu服务器端执行交接指令

## 1. 冻结源码基线
- Repository: https://github.com/Aksnes5/UARCap
- Branch: antigravity/uarcap-120h-controlled-research
- Pinned Commit SHA: <PINNED_COMMIT_SHA>
- Package Dir: research/uarcap_120h_controlled_research/
- Writable Runtime Root: /home/bn/uarcap_120h_runtime
- Dedicated Results Push Branch: bn/uarcap-120h-results-20261206

## 2. 严格操作红线
1. 禁止修改冻结科研算法、P2 dev300 选择规则、模型权重、解码配置、测试集合划分及评价标准。
2. 禁止写入任何 `/media/bn/...` 只读盘；禁止覆盖历史 Direction D 或 v3.1.0 论文产物。
3. 禁止修改 Ubuntu 网络、远程桌面或其他在跑科研任务；始终遵守 `/home/bn/videoufo_research/gpu.lock` 共享 GPU 锁。
4. 禁止上传模型权重（*.pt/*.pth）、视频语料（*.mp4）、大特征文件（*.npy/*.npz）、原始作者未授权源码（EVCapCode/）或任何凭据到 GitHub。
5. 若实际服务器资产核验发现原始 MSR-VTT 未重排 Top-20 缺失，或 MSVD 无真实 Text-only checkpoint，严禁伪造或替换，必须按 DAG 协议标记 `BLOCKED_BY_DEPENDENCY` 并继续其余独立分支。

## 3. 执行步骤
1. 拉取并校验精确提交 `<PINNED_COMMIT_SHA>` 到 `/home/bn/UARCap_120h_repo`。
2. 核对 `configs/server_paths.json` 中路径与本机实际盘符/conda 环境（仅允许路径适配，不允许修改科研配置）。
3. 执行 `scripts/server_preflight.py --mode server` 完成全部 10 类真实资产核验、重复字幕嵌入等价检验、原始 `eval_textonly_original.py` 键加载与 `eval()` 核查及 30 视频分片不变性门禁。
4. 运行 `scripts/start_120h_research.sh /home/bn/uarcap_120h_runtime`，自动安装 30 分钟 systemd/cron 巡检并按冻结 DAG 顺序推进：
   - Stage 0 预检与修复版 6 档嵌套检索（消除 clip_id 越界泄漏）
   - P0（优先补齐全部规模 k=7 形成导师曲线，随后补齐 k=5,3,1；自动验证并跳过 8 组历史基线）
   - P1（k=0 零文本对照 + FULL / MSR-VTT / 其余 5 档 D 与 CF 对照）
   - P2（严格仅在 dev300 上完成有限网格预实验与参数冻结，严禁接触 test2690；通过完整性与无泄漏门禁后执行 20 组正式推理）
   - P3（两条独立种子嵌套链 Chain B / Chain C 共 24 组稳健性验证）
   - P4（仅当主池实际有效 GPU 时长 < 120 小时时，按 Reserve A → B → C 优先级自动激活；所有有科学价值且通过验证的任务完成后正常停止，禁止凑时长）
5. 每完成一个里程碑（M1..M8），核查 `delivery/DELIVERY_STATUS.json` 与 `origin/bn/uarcap-120h-results-20261206` 推送成功状态。
6. 启动并确认 `uarcap-120h-watchdog.timer` 正常工作后，汇报：Preflight 收据摘要、30 视频分片门禁与 eval() 审计结论、首轮活跃任务 ID、GPU 利用率与巡检状态。
```
