# UARCap V2 轻薄本离线测试报告 (`LOCAL_TEST_REPORT_V2.md`)

- **测试环境**：Windows 轻薄本，Python `3.11.9`，`pytest 9.1.1`，`numpy 2.3.5`（无 PyTorch / 无 CUDA GPU）
- **严格声明**：以下为离线 CPU 单元测试与模拟/合成验证，**绝不宣称已完成真实 A6000 GPU、真实官方 `pycocoevalcap` 或 24h 真实运行时长验收**。

## 1. 离线 Pytest 结果（13/13 全部通过）

1. `test_v2_core_eval_expansion_and_ledger.py`（3 项）：`ea436a7` 官方 callable 评分器接口修复回归 + 严格模式不静默回退；3,460 备用源分层扩容零污染；5 份真实吞吐与多情景容量规划产物校验。
2. `test_v2_all_six_routes.py`（6 项）：Route A 语义对立供体（无合格供体时回退绝不选邻视频）+ 普通验证器反事实剥离检验；Route C 严守 $\ge 256$ 源不降槛 + 难负例匹配对照 + 5 臂裁决；Route U 真实生成收益 $U(v,a)$ 采集 + 5 模型训练（`text_only` 严格零掩蔽视觉维 + 5 折同源 OOF 校准）；Route N2 5 条件权重分解 + 6 臂学生梯度更新 + 稀有词召回；Route N1/D 严拒全局池化特征 + 9 臂检索 + `NumpyStateChangeQueryHead` 真实权重更新 + 相机运动漂移审计；Route N3 官方多参考等价组 + 归因不变训练防视觉忽略捷径检测。
3. `test_v2_scheduler_watchdog_and_acceptance.py`（4 项）：36h 硬上限与有效 GPU / 技术重试时间严格隔离 + 6 状态 Hold 分类；Watchdog CPU 活跃防误杀 + 低磁盘保护 + 白名单自愈恢复技术失败及下游 + 重复失败自动隔离 + 绝不触碰 `FAILED_SCIENTIFIC`；15 分钟状态交付无变化跳过；13 步 `run_v2_env_acceptance.py` 离线全通（13/13）。

## 2. 跨工作目录真实 CLI 实测（4/4 返回码 0）

在无关临时工作目录 (`cwd=tmp_path`) 下运行：`run_v2_env_acceptance.py --dry-run-offline` (13/13 PASS)、`run_v2_overnight_worker.py --dry-run` (32.26h -> `HOLD_BUDGET_EXHAUSTED`)、`run_v2_overnight_worker.py --dry-run --dry-run-fail-routes A,C` (35.61h -> `HOLD_SCIENCE_EXHAUSTED`)、`deliver_v2_status_15min.py` (`DELIVERED`)。

## 3. 仍必须在 Ubuntu A6000 服务器端执行的真实验证

1. 使用真实后台服务 Python / `PYTHONPATH` / `pycocoevalcap` / 本地 `vicuna-7b-v1.3` / 真实 EVCap checkpoint 执行 `run_v2_env_acceptance.py`（非 `--dry-run-offline`）全部 13 步；
2. 核实 `systemctl --user is-active uarcap-next-method-v2-watchdog.timer == active` 与 `loginctl show-user $USER -p Linger`；
3. 核实 3,460 备用训练源在真实 `train_16frames.tsv` 中的完整覆盖与实际 Q-Former 提取吞吐；
4. 核实 `TorchMRRBAdapterTrainer`、`TorchVGKDStudentTrainer`、`TorchStateChangeQueryHead` 与 Route N3 在 RTX A6000 48GB 上峰值显存 $\le 44$ GiB、真实梯度与端到端生成 CIDEr ×100。
