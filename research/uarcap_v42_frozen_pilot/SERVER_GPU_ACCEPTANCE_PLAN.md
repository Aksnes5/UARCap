# 服务器端真实 GPU 验收计划（对应 `GPU_ACCEPTANCE_PENDING.json` G1–G7）

- **当前状态**：**`NOT_EXECUTED_GPU_ACCEPTANCE_REQUIRED`**（Windows 轻薄本无 PyTorch/CUDA/A6000，本计划中任一项均不得由本地 CPU 模拟代替）。
- **前置硬门禁**：
  1. `receipt_isolation_audit.json["status"] == "ISOLATION_VERIFIED"`；
  2. `receipt_cohort_chain.json["status"] == "COHORT_CHAIN_FROZEN"`；
  3. `receipt_validate_assets.json["status"] == "PASS"`（含 `generator_config_freeze.json` 为 `FROZEN_VERIFIED`）；
  4. 旧 V3 已自然完成或空闲，未强行停止旧 V3；
  5. 获得独立人类授权后，显式传入 `--authorize-gpu-acceptance`。
- **时钟规则**：按 `FROZEN_PILOT_DECISION.json` `hard_limits.clock`，先导专用验收、校准及冷启动计入 4 小时（14,400 秒）连续总时钟；显存硬上限 42 GiB。

## 必须现场逐项验收的 7 项清单（G1–G7）

| 编号 | 验收内容 | 冻结通过标准 |
|---|---|---|
| **G1** | 在 A6000 加载 `k600_16_16.pth`（SHA256 `0025fe39...`），核对 `All keys matched successfully`（194,933,249 参数）、`eval()` 模式，建立 FP32 参考打分 $\eta(q)^T \eta(e + P_\theta(e, I))$ | 无意外/缺失键；记录与原生产混合精度/温度常数的实测差异 |
| **G2** | 至少 257 条独立文本验证切片（含边界、同文多源、极端分数、块尾、嵌套掩码与人为并列）：单批 vs 分块、重放 vs 直接打分 | 绝对误差 $\le 10^{-5}$；并列按 UTF-8 SHA256 严格一致 |
| **G3** | `TorchXCLIPConditionedWrapper` 避开 `cache_text`/`no_grad`，全库共享尾部 + 并集 $J$ VJP 对比完整切片直接 PyTorch 自动微分 | 库外系数为 0；系数和 $|\sum c| \le 10^{-8}$（FP64）；$\log p$ 与 $w$ 绝对误差 $\le 10^{-8}$；无抵消/负概率/NaN |
| **G4** | 低秩因子 $U=0, V\ne 0$ 零增量前向、$\nabla_V=0$、$\nabla_U\ne 0$；非零虚拟因子双路径校验；`h0/C` 缓存对比直接重放（含 cross-attn 后 MLP、alpha、外层残差与 L2 归一） | $\|\hat g - g\|_2 \le 10^{-6} + 10^{-4}\|g\|_2$ 且余弦 $\ge 0.9999$；3 个预设方向步长 $10^{-5}$ 中心差分误差 $\le 10^{-6} + 10^{-4}|ref|$；不通过则禁用 `h0/C` 改用精确重放 |
| **G5** | $q$ 与 $P$ 共用 seed `421220` 初始化、相同条件分数/列表/奖励；$q$ 解析尾部矩梯度对比 PyTorch 自动微分 | 同 G4 数值容差；仅记录位置内相对效率 |
| **G6** | 冻结唯一 EVCap 模板与 `search.py` 5-beam 解码；比较 `count_exact_model_input_tokens` 与真实 `inputs_embeds.shape[1]`；校验 V4.2 新缓存键拒绝旧 V1/V2 缓存 | `counted == inputs_embeds.shape[1]` 零误差；相同有效输入复现逐字节一致 |
| **G7** | 前 8 个冻结来源无奖励剖析与全流程计时/显存预测（记录冷热态、墙钟、GPU 同步秒、allocated/reserved 峰值、H2D/D2H 字节、128 源预测总耗时） | 峰值 $\le 42$ GiB，预测总耗时 $\le 14,400$ 秒；超限立即 `ENGINEERING_STOP` |

## 执行命令（仅在获得独立授权且前置 PASS 后执行）

```bash
PY=/home/bn/uarcap_v3_runtime/venv_preflight/bin/python
WD=/home/bn/videoufo_research/v42_frozen_pilot_runs/run_01

$PY research/uarcap_v42_frozen_pilot/scripts/uarcap_v42_pilot_cli.py \
  gpu-acceptance --work-dir "$WD" --authorize-gpu-acceptance
```
