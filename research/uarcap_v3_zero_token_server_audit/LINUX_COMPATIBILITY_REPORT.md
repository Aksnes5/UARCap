# UARCap V3 离线 Linux 兼容性核验报告（第 8 节）

## 1. 轻薄本本地环境实测探针

- **宿主机操作系统**：Windows (`win32`)
- **WSL**：未安装（`wsl --status` 返回 `Windows Subsystem for Linux is not installed`）
- **Docker**：未安装
- **可用 POSIX / Bash 工具链**：Git Bash `GNU bash, version 5.3.15(1)-release (x86_64-pc-cygwin)`、`git`、`sha256sum`、`tar`、`nice`

## 2. 已在离线 POSIX/Bash 环境下真实通过的验证项

| 检查项 | 执行环境 | 结果 | 说明 |
|---|---|---|---|
| Shell 语法检查 (`bash -n`) | Git Bash 5.3.15 | **PASS** | `server_readonly_audit.sh`、`SAFE_DEPLOY_DRY_RUN.sh`、`PRODUCTION_READONLY_CHECK.sh` 全部通过 |
| 纯 LF 换行检查（防 Windows CRLF 破坏 Linux 执行） | Git Bash 5.3.15 | **PASS** | 上述 3 个 `.sh` 脚本均含 0 个 `\r` |
| `SAFE_DEPLOY_DRY_RUN.sh` 默认 Dry-Run | Git Bash 5.3.15 | **PASS** | 默认 `DRY_RUN=1`，0 文件修改，退出码 `0` |
| `SAFE_DEPLOY_DRY_RUN.sh` 越权阻断测试 | Git Bash 5.3.15 | **PASS** | 传 `--execute-authorized-deploy` 但未确认干净 Worker 边界时严格拒绝（退出码 `3`） |
| 真实 GitHub 稀疏拉取 + 固定 SHA + `BUNDLE_SHA256SUMS.txt` | Git Bash 5.3.15 + GitHub 远端 | **PASS** | 实测 `git clone --filter=blob:none --no-checkout --sparse` + `checkout --detach 72c3184733029814b1c550f53e2ad30fe5131650` + `sha256sum -c` 7/7 全部 `OK` |
| 零 Token 审计闭环（Server -> `.tar.gz` -> `import` -> `analyze`） | Python 3.11 | **PASS** | 2/2 端到端测试通过，含密钥/权重防泄露守卫 |
| `watchdog_recovery.py` 与进程重启校验逻辑（模拟） | Python 3.11 pytest | **PASS** | 含 PID 身份绑定、维护租约、J01–J11 回归测试 |

## 3. 明确无法在 Windows/Git Bash 完成、必须留待 Ubuntu 宿主机验证的项目

以下项目依赖真实 Linux 内核机制，本报告**严禁**将 Windows/Git Bash 模拟测试冒充真实 Linux 内核认证：

1. **真实内核级 `fcntl.flock` 跨进程排他锁竞争与异常退出释放**（`PENDING_UBUNTU_LINUX_HOST`）
2. **`ionice -c 3` 空闲 I/O 调度优先级与真实磁盘争用表现**（`PENDING_UBUNTU_LINUX_HOST`）
3. **`/proc/<pid>/cmdline` 与 `/proc/<pid>/task/*/stat` 进程树 CPU ticks 实时采集**（`PENDING_UBUNTU_LINUX_HOST`，对应 `J05`）
4. **真实 `systemd-run --unit=...` 与 `systemctl is-active` 计时器/服务停启与回滚验证**（`PENDING_UBUNTU_LINUX_HOST`）
5. **Linux 大小写敏感文件系统（ext4/xfs）下的完整模型路径与权限位（`0755`/`0644`）复核**（`PENDING_UBUNTU_LINUX_HOST`）
