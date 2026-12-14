# Ubuntu A6000 服务器一键部署与 13 步真环境验收手册 (`SERVER_RUNBOOK_V2.md`)

## 1. 安全红线（零干扰生产与远程容灾）

- 严禁触碰旧版 V3 队列/状态/预测/PPT，严禁删除 `/home/bn/videoufo_research/gpu.lock`；
- 严禁修改 SSH、ToDesk、向日葵、远程桌面及网络容灾服务；
- 严禁在服务器重写核心科研算法或使用 Claude Code/Codex 进行日常巡检；
- 保留旧版 `run_20261214` 全部回执（包括旧 `b1_probe_96` 与旧 `c0_mrrb_pair_and_probe_gate` 原始失败记录），**复用已认证的 1,683 视频 Q-Former 缓存、双库检索池与冻结来源清单**。

## 2. 独立工作区拉取与一键部署

```bash
WORK=$HOME/videoufo_research/next_method_v2_workspace
RUN_DIR=$HOME/videoufo_research/next_method_v2_runs/v2_20261215
mkdir -p "$WORK" "$RUN_DIR" && cd "$WORK"
git clone --branch antigravity/uarcap-next-method-v2-24h https://github.com/Aksnes5/UARCap.git repo
cd repo && git rev-parse HEAD
```

将上一轮已认证的 `SERVER_RUNTIME_CONFIG.json` 复制到 `$RUN_DIR/SERVER_RUNTIME_CONFIG.json`（确认指向真实本地 `vicuna-7b-v1.3`、`evcap_msrvtt_best.pt`、16 帧 `train_16frames.tsv`、可复用的 `frame_qformer_cache_dir`、`cocoeval_dir` 及 `require_official_scorer: true`），然后执行一键部署：

```bash
bash research/uarcap_next_method_v2/scripts/deploy_v2_on_server.sh \
  "$RUN_DIR" \
  "$WORK/repo" \
  /home/bn/anaconda3/envs/videollama2/bin/python \
  <实际pycocoevalcap目录>
```

该一键脚本自动顺序完成：
1. 校验 `SHA256SUMS.txt` 全量 LF 归一化哈希；
2. 运行 V2 离线单元测试（13 passed）；
3. 安装并校验 `uarcap-next-method-v2-worker.service`、`uarcap-next-method-v2-watchdog.service`、`uarcap-next-method-v2-watchdog.timer`（120 秒巡检）与 `loginctl` linger 状态；
4. 在隔离沙箱 `$RUN_DIR/env_acceptance/` 中执行 **13 步真实环境端到端验收**（正式导入、官方 `pycocoevalcap` 真实评分、单视频视觉编码/生成/教师强制/真实训练 step/Checkpoint 重载、`gpu.lock`、systemd 服务与 120s timer、隔离技术故障注入 + Watchdog 白名单自愈 + 科学失败绝不重试验证）；如任意一步失败则自动输出精简 `V2_ACCEPTANCE_ERROR_BUNDLE.json` 并中止启动；
5. 通过全部 13 步后启动脱离终端的 `uarcap-next-method-v2-worker.service`（36h 硬上限），由 120s Watchdog 持续巡检并每 15 分钟无重复地自动推送脱敏状态。
