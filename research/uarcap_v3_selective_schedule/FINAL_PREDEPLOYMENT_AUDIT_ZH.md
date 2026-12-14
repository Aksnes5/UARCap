# UARCap V3 精选科研调度部署前最终全面审查报告（FINAL_PREDEPLOYMENT_AUDIT_ZH）

## 1. 总体结论

**部署结论：`READY_WITH_EXPLICIT_LIMITATIONS`（有明确边界条件的可控服务器验收就绪）**

原因：
1. 本轮审查发现的全部 10 项真实 P0/P1 代码与工程阻塞（含本轮主动审计新发现的 2 项隐蔽生产致命缺陷：`1df47f06` 缺失 `adaptive_budget.py`/`relevance_consensus_control.py` 跨模块符号导致 `ImportError`，以及 `run_30video_evalmode_replay.py` 调用不存在的 `model.generate` 而非真实 EVCap `beam_search` 循环）均已在 Windows 轻薄本完成源码修复并通过离线回归与真实 `1df47f06` 归档补丁导入验证。
2. 仍保留 **两项无法在轻薄本消除的客观边界**：
   - **P0-1 旧版常驻 Worker 热交接客观架构限制**：当前生产内存中运行的 `1df47f06` Worker 无任何协作排空钩子，任务完成后 <1ms 即领取下一任务；已彻底删除虚假的“无损热接管”宣称，默认返回 `LEGACY_HANDOFF_UNSUPPORTED`，仅保留自然空闲等待或用户显式确认的受控零进度中断备选。
   - **Linux 内核与 A6000 真实资产验收**：本机无 WSL/Linux 内核且无服务器 `/media/bn/...` 资产，真实 `fcntl.flock`、`/proc`、POSIX 软链、本地 `eval_adapter.py` 未知修改核验及 CUDA Gate 必须通过提前写好的 `test_linux_server_acceptance.py` 与 `check_prod_patch_compat.py` 在服务器端门禁通过后方可放行。

## 2. 本轮发现并修复的全部问题（含主动审计新增发现）

| 编号 | 问题概要 | 实际修复机制 | 验收分级 |
|---|---|---|---|
| **P0-1** | 旧 Worker 首次接管存在真实 <1ms 竞态且写死 P4A/PID 2210664 | 删除硬编码；默认返回 `LEGACY_HANDOFF_UNSUPPORTED`；新增动态 `(pid, proc_starttime, cmdline)` 身份核验与 `max_discardable_samples=0` 显式受控中断备选；12 项多线程/并发竞态测试通过 | `FIXED_BUT_REQUIRES_LINUX_VALIDATION` |
| **P0-2** | `export_minimal_per_video_diagnostics.py` CLI 参数与部署命令完全不匹配，且 5 项功能仅为孤立函数 | 重写真实完整 CLI 支持 `--runtime-root --server-paths --out-dir`（原生兼容嵌套 `server_paths.json`），真正驱动全部 7 项零 GPU 诊断并诚实输出 `MISSING_ASSET` / `NOT_EXECUTED_REQUIRES_MODEL_INIT` | `FIXED_AND_LOCALLY_VERIFIED` |
| **P0-3** | `deploy_selective_policy.py` 先检后锁存在 TOCTOU 窗口；维护锁未约束 Worker 启动 | 部署前同时获取 `maintenance_handoff.lock` + `v3_worker_singleton.lock`，在锁内重新核验维护窗口新鲜度（<12h）、活跃进程与实时 DAG；Worker 全入口一致遵守两把锁 | `FIXED_BUT_REQUIRES_LINUX_VALIDATION` |
| **P0-4** | 部署逐个覆盖后再写 `BACKUP_MANIFEST.json`，中途崩溃无法安全回滚；未检查父目录软链与磁盘空间 | 覆盖第 1 个文件前完成全量备份 + 逐文件 SHA 校验 + 预落盘 `BACKUP_MANIFEST.json` + 保留首次原始备份指针 + 每步 `DEPLOY_JOURNAL.jsonl` + 祖先目录软链检测 + 磁盘检查；5 点故障注入全恢复 | `FIXED_AND_LOCALLY_VERIFIED` |
| **P0-5** | 回滚恢复旧版 `1df47f06` 代码后旧 Watchdog/重启可能重新释放原 249 项计划（P10） | 回滚前校验备份 SHA；回滚后保留 `MAINTENANCE_WINDOW.json`、写入 `ROLLBACK_HOLD_ACTIVE.json`、禁止自动重启 Worker、支持 `--disable-systemd-timer` 禁用旧 timer，绝不触碰部署后新进度 | `FIXED_BUT_REQUIRES_LINUX_VALIDATION` |
| **P0-6** | 仅靠补丁标记无法防范覆盖生产未知本地修改（尤其服务器 `M eval_adapter.py`） | 建立三方 Git SHA 兼容矩阵 `PRODUCTION_PATCH_COMPATIBILITY_MATRIX.json` + 确定性检查器 `check_prod_patch_compat.py`；发现任何未知修改即拒绝覆盖并导出最小差异交回轻薄本 | `REQUIRES_REAL_ASSET_VALIDATION` |
| **P0-7** | 策略写死 122+17+110 快照，若部署前已有新任务完成会误报泄漏 | 部署锁内读取实时 DAG 生成 `DEPLOYMENT_BASELINE_STATE.json`，严格区分 `PRE_DEPLOY_COMPLETED` 与 `UNAUTHORIZED_POST_DEPLOY`，绝不误报且绝不扩大未来授权 | `FIXED_AND_LOCALLY_VERIFIED` |
| **P0-8** | 仅靠 shell 扫描无法防止直接运行 `server_runner.py` 出现双 Worker；且发现 shell `exec` 继承 FD 8 可能导致 Linux OFD `flock` 自冲突 | 将 `v3_worker_singleton.lock` 移入 `server_runner.main()` 最前端（早于 `worker.pid` 与 DAG 恢复），修复 `run_task_worker.sh` 探锁后关闭 FD 8，同步加固 `start_v3_research.sh` | `FIXED_BUT_REQUIRES_LINUX_VALIDATION` |
| **P1-1** | 授权任务阻塞/失败与成功完成未严格区分 | 严格区分 `AUTHORIZED_WORK_COMPLETE` / `AUTHORIZED_WORK_BLOCKED` / `AUTHORIZED_WORK_FAILED` / `SCIENTIFIC_FAIL` / `RESEARCH_HOLD`，Watchdog 不对科学失败无限重启 | `FIXED_AND_LOCALLY_VERIFIED` |
| **P1-2** | 阶段验收退出码过宽，未完成也可能返回 0 | 重构为 `--mode structure | progress | final` 三模式；`final` 强制核验全部 9 项标准并集成 P5 CONF8 资格校验，不达标即返回非零 | `FIXED_AND_LOCALLY_VERIFIED` |
| **NEW-P0-A** | **主动审计新发现**：`HEAD` 版 `server_runner.py` 从 `adaptive_budget.py`/`relevance_consensus_control.py` 导入了 `1df47f06` 缺失的符号，原 14 文件白名单在生产环境会直接 `ImportError` | 将 `adaptive_budget.py`、`relevance_consensus_control.py`、`run_task_worker.sh`、`start_v3_research.sh` 纳入 18 文件白名单，并用真实 `git archive 1df47f06` + 独立子进程全量 import 验证 100% 通过 | `FIXED_AND_LOCALLY_VERIFIED` |
| **NEW-P0-B** | **主动审计新发现**：`run_30video_evalmode_replay.py` 调用了不存在的 `model.generate` 且遗漏 `make_data_loader` 参数与解包，且 4.5 分钟预算低估了 6 次模型加载 | 改为调用真实 `make_evcap_loader_args` + `make_data_loader(..., None, ...)` + `beam_search` + `run_evcap_original_inference_loop`，每次 arm/repeat 独立加载模型防污染，预算修正为 9–12 分钟（0.15–0.20 GPU-h） | `FIXED_BUT_REQUIRES_LINUX_VALIDATION` |
| **NEW-P1-C** | **主动审计新发现**：旧流程将 `build_p5_a3_assets.py --write` 安排在维护窗口前且允许覆盖已有有效资产，且使用 `rm -rf "$SRC"` 与 `|| true` | 调整为严格 A–M 顺序：A3 写入移至维护窗口内并增加 `--require-maintenance-window` 与已有有效资产保护；改用 `mktemp -d` 并删除关键步骤 `|| true` | `FIXED_AND_LOCALLY_VERIFIED` |
