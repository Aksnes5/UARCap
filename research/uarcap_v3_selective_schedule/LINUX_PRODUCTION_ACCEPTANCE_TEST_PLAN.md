# Linux 生产服务器现场验收测试计划（LINUX_PRODUCTION_ACCEPTANCE_TEST_PLAN）

因 Windows 轻薄本无 WSL/Linux 内核且不挂载 `/media/bn/...` 生产资产，以下测试已全部提前编写完毕，部署流程 **Stage H** 必须在启动精选 Worker 前在 Ubuntu 服务器直接执行，**任意一项失败即自动阻止启动 Worker**：

1. **真实内核跨进程互斥锁**：`test_linux_real_cross_process_singleton_flock` — 启动真实子进程竞争 `v3_worker_singleton.lock`，验证 `fcntl.flock(LOCK_EX|LOCK_NB)` 真实排他生效。
2. **真实 `/proc` 进程身份与防 PID 复用**：`test_linux_real_proc_starttime_and_cmdline` — 验证 `/proc/<pid>/stat` 第 22 字段 starttime 读取正常。
3. **真实 POSIX 祖先目录符号链接越界拦截**：`test_linux_real_parent_symlink_escape_rejected` — 创建真实软链目录并验证 `assert_no_symlink_in_target_or_ancestors` 严格拒绝。
4. **Shell 脚本语法检查**：`test_linux_shell_scripts_syntax_valid` — 对全部 3 个更新的 `.sh` 脚本执行真实 `bash -n`。
5. **生产未知本地修改拦截（Stage C）**：`check_prod_patch_compat.py` — 核验服务器 `/home/bn/UARCap_v3_repo` 中 18 个拟部署文件的真实 SHA（特别检查本地 `M eval_adapter.py`）；如与已知认证 SHA 不符，自动导出差异并阻断覆盖。
6. **真实资产与 CUDA 门禁（Stage J & L）**：
   - P5 A3 三库效用文件与 2,990 ID 实盘构建；
   - P6 `gate__p6_fusion_decoupled_invariance` 真实 A6000 CUDA 不变性门禁；
   - P7 MSVD 670 唯一 ID 与官方 GT 真实认证 + 6 组 Original 基线；
   - 独立 30 视频三模式×2 复现实验（9–12 GPU 分钟，独立目录 `runs_audit_30video_evalmode/`）。

执行命令：
```bash
PYTHONPATH="$PROD/research/uarcap_query_guided_selection/src:$PROD/research" \
  "$PY" -m pytest \
  "$SRC/research/uarcap_v3_selective_schedule/tests/test_linux_server_acceptance.py" \
  "$SRC/research/uarcap_v3_selective_schedule/tests/test_selective_scheduler_19_invariants.py" \
  "$SRC/research/uarcap_v3_selective_schedule/tests/test_predeploy_races_faults_and_compat.py" \
  "$PROD/research/uarcap_query_guided_selection/tests/test_watchdog_recovery.py" -q
```
