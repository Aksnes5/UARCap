# S4 GPU Exact-Accel Stall Status (2026-12-21T13:05:15Z)

- **状态：严重停滞，预算风险高。** 进程 56809 存活，但 live progress 自 **2026-12-20T13:56:27Z** 起已 **23.15 小时**未更新。
- 仅完成 **18/1760 units（1.023%）**；最后一个完成单元 seg0 block17。累计 unique_new_pairs=3,084,372，dp=1,130,879，STRONG=354,121，SUSPECT=521,077。
- 根因：单个 worker PID 57353 已连续运行 **23h55m CPU**，RSS **1.15 GiB**；其余 24 个 worker 均空闲，主进程 futex 等待，GPU 0% 利用率但仍占用 9.7 GiB。符合长视频/高匹配密度 pair 在冻结精确 temporal DP/alignment 中的极端长尾，单个 pair 阻塞整单元提交。
- 原 48h S4 预算：旧 CPU S4 已用 55,098.8s + 加速生产已用 102147s = **157246s / 172,800s**，剩余约 **4.32h**，若不继续推进，将在 **2026-12-21T17:24:30Z** 触及原上限。
- 已加保险：supervisor 现在会记录 stall_warning 并在原 48h 上限时优雅终止进程组、结算账本和保留 checkpoints，不会重置预算；科学门禁未绕过。
- 下游 V4.2 / SC-VRR / Scale-QDPP Q1/Q2 仍因缺少 ISOLATION_VERIFIED 回执而等待。
