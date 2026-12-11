# Watchdog 失效根因与修复报告（2026-12-11）

## 1. 为什么 4 小时没有恢复 Worker？

不是"定时器没跑"——timer 一直 active，service 每 30 分钟都成功执行并正确判断出 `CRASHED_WORKER`。真正原因是两个独立缺陷叠加：

### 缺陷 A：把合法长任务误判为 stall（导致 Worker 被杀）

- `prep__p2_formal_qfes_assets` 是合法的长任务，**不写样本级 heartbeat**；最后一次 heartbeat 停在任务开始 `08:03:30Z`。
- 旧策略：heartbeat 年龄 > 2400s 且 GPU 利用率 < 5% → `STALLED_OR_DEADLOCK`。
- 08:54:09Z 采样点：heartbeat 年龄 3039.4s、GPU 0%、显存 1894 MiB、Worker 身份验证通过、恢复计数 0 → 判定 stall 并 SIGTERM。
- 旧策略没有"进程 CPU 是否仍在推进""任务类型是否为长 prep""首次观测先建立基线"等判据。

### 缺陷 B：重启方式在 systemd oneshot service 内被清理（导致无法恢复）

- `watchdog_patrol.sh` 用 `nohup bash run_task_worker.sh ... &` 在 **oneshot service 内部**重启。
- service 的 `KillMode=control-group`（默认）。脚本一退出，systemd 清理整个 cgroup，把刚启动的 Worker 一起杀掉。
- 证据：08:54:19Z 日志 `Restarting...` 后 service 立即 `Finished`；`worker.pid` 始终为 1922161（从未写入新 PID）；之后每 30 分钟重复同一失败。
- 旧脚本没有单实例 patrol 锁、没有启动后验证、没有退避/CRITICAL 上报，导致"每次都在重试、每次都没成功、也没有升级告警"。

## 2. 修复内容（确定性、无 LLM）

| 项目 | 修复 |
|---|---|
| 误杀 | `watchdog.py` 增加 `/proc/<pid>/stat` CPU 进度判据；两次巡检 CPU 时间推进 ≥1s → `ACTIVE_PROCESS_COMPUTE`，绝不 kill。首次观测无基线 → `CPU_BASELINE_PENDING`，只等待。stall 阈值 2400s → **5400s**。 |
| 重启 | `watchdog_patrol.sh` 改用 **`systemd-run --user --collect --unit=uarcap-v3-worker`**，Worker 在独立 cgroup，巡检 service 退出不会波及。 |
| 单实例 | 新增 `watchdog_patrol.lock` flock；启动前扫描 `/proc`，若已有本 runtime 的 `server_runner` 则拒绝启动。 |
| 版本校验 | 启动前校验 `eval_adapter.py` 含 `make_clip_tokenize_compat` 且 SHA256 在允许列表（修复分支 `ac3bd52` 内容 / 部署文件）；未验证代码拒绝启动。 |
| GPU 锁 | 启动前尝试 `flock` 共享 GPU 锁；被其他进程持有则只记录 `WAIT_GPU_LOCK_HELD`，不重复启动。 |
| 退避 | 1 → 5 → 15 → 30 分钟；最多 5 次；超过后写 `WATCHDOG_CRITICAL.json` 并停止自动重试，等待人工。 |
| 启动验证 | 启动后 60s 内验证 `worker.pid` 新 PID 存活、进程身份正确、heartbeat epoch 前进；失败才计入一次失败。 |
| 巡检频率 | timer `OnUnitActiveSec=30min` → **5min**；GitHub 交付仍 30 分钟。 |
| service | 增加 drop-in `KillMode=process`、`TimeoutStartSec=240`（纵深防御）。 |
| 报告 | `FAILURE_AND_BLOCKER_REPORT.md` 改为当前快照生成；历史故障独立到"Historical incidents"；Worker 死亡时标记 `ORPHAN_RUNNING` 与 GPU 空闲起点。 |

## 3. 验证

- **14/14 模拟测试通过**（`WATCHDOG_TEST_REPORT.json`）：正常 Worker 不干预、崩溃恢复、孤立 RUNNING、已完成不重跑、GPU 锁占用、锁残留、PID 复用、退避/CRITICAL、科学负结果、全部完成、修复版本校验、CPU 进度守卫、报告真实性、启动失败识别。
- **真实只读 dry-run**：12:58:19Z，健康判定 `HEALTHY_NO_INTERVENTION`，未发送任何信号。
- **第一次 5 分钟真实巡检**：13:04:09Z，`ACTIVE_GPU_INFERENCE`，CPU 进度 **350.81s**，`HEALTHY_NO_INTERVENTION`，未干预。
- 修复提交：`1ad93c1` + `a65ed68`（`fix(watchdog): deterministic recovery + CPU-progress guard + detached restart`）。

## 4. 边界

- 若整机断电、systemd user manager 停止或内核崩溃，本机制无法自愈（超出应用层范围）。
- 若 Worker 真实死锁且 CPU 完全为 0，5400s 后仍会按有界恢复处理；每任务最多 2 次，之后升级告警。
- 本机制不修改科研算法、不绕过科学门槛、不重启整机、不调用任何收费大模型 API。
