# UARCap V4.2 最小科学先导正式开发报告（中文）

- **开发分支**：`antigravity/uarcap-v42-frozen-pilot-development-20261215`
- **交付目录**：`research/uarcap_v42_frozen_pilot/`
- **权威冻结协议**：`1c42fe44fc86b7182aff144f4a84c0080066e52a`（`FROZEN_PILOT_DECISION.json` SHA256 `0b76d93474c496a8263a8b3c9d88267d81bf8464eafff45ee60a64d9ec3d3363`，只读绑定、零修改）
- **服务器静态资产基线**：`992a6f9095faa5c92e622be70067b5580590f43b`（`STATIC_PREFLIGHT_BLOCKED`）
- **历史可复用基线**：`721cd5ac943dd047f5c77bf642afdedcb7b64fe5`（V2+4800aaf+pycocoevalcap 修复）、`4a3b38878ce9bd789ecc6e548d101844fec15f96`（V3 QFES）
- **核心范围声明**：本轮仅完成最小先导开发与 Windows CPU 本地测试（**`LOCAL_TEST_PASS`**）；**未启动服务器 GPU，未通过 GPU 验收，未授权正式先导执行，未开发后续 32 来源训练阶段，零新增人工标注与人工仲裁。**

## 1. 状态分层总览（严格区分五类状态）

| 类别 | 具体模块/事项 | 状态 | 说明 |
|---|---|---|---|
| **已完成开发 (`IMPLEMENTED_LOCAL`)** | 协议绑定、五态来源隔离、合规 128+8 与 `100K->500K` 链、可微 X-CLIP 封装（NumPy+PyTorch）、全库精确 PL 与共享尾部 VJP、`h0/C` 缓存与失效、$q$ 解析对照、精确模型输入 token 计数与双身份缓存、128 源 14 槽完整先导执行器、5 态裁决器、资源硬限制、7 入口门禁 CLI | `IMPLEMENTED_LOCAL` | 全部代码位于 `src/uarcap_v42_pilot/` 与 `scripts/uarcap_v42_pilot_cli.py` |
| **已通过本地测试 (`LOCAL_TEST_PASS`)** | 9.1 数学正确性（11 项）、9.2 模型接口与 `h0/C`（5 项/覆盖全部 8 要求）、9.3 数据隔离与生成预算（4 项/覆盖全部 10 要求）、9.4 故障恢复与 CLI 门禁（7 项/覆盖全部 11 要求） | `LOCAL_TEST_PASS` | 27/27 pytest 实测通过（3.00s），详见 `EXACT_GRADIENT_TEST_REPORT.json` 与 `LOCAL_INTEGRATION_TEST_REPORT.json` |
| **需要服务器实际数据 (`SERVER_DATA_REQUIRED`)** | 核验 `search.py` SHA256 与解码预留长度、读取 1.2GB `VideoUFO.csv` 与 `E` 对齐、清查本地外库视频媒体与视觉指纹并构建正式 128+8 队列与 `100K->500K` 合规链 | `SERVER_DATA_REQUIRED` | 详见 `SERVER_ASSET_PREPARATION_PLAN.md` |
| **需要 GPU 验收 (`GPU_ACCEPTANCE_REQUIRED`)** | G1–G7：A6000 加载 `k600_16_16.pth`、FP32 基准与分块容差 $\le 10^{-5}$、全库共享尾部 PyTorch 自动微分对比、`h0/C` 与直接重放数值等价、$q$ 解析梯度验收、EVCap `inputs_embeds` 长度实测、42 GiB / 14400s 资源实测 | `GPU_ACCEPTANCE_REQUIRED` | 详见 `SERVER_GPU_ACCEPTANCE_PLAN.md` |
| **尚未解决的阻塞 (`OPEN_BLOCKER`)** | `DATA_ISOLATION_BLOCKED`（外库媒体近重复图缺失）、`CONFIG_FREEZE_REQUIRED`（`search.py` 参数未现场锁死）、`GPU_ACCEPTANCE_REQUIRED`、`EXECUTION_UNAUTHORIZED` | `OPEN_BLOCKER` | 详见 `REMAINING_BLOCKERS.json`，代码已全部设为硬门禁 |

## 2. 实际实现的源码模块清单

1. `src/uarcap_v42_pilot/atomic_io.py`：原子写盘、SHA256 校验、严格按 `FROZEN_PILOT_DECISION.json` 派生的 128-bit `PCG64` 子流随机数生成器及 UTF-8 SHA256 并列打破键。
2. `src/uarcap_v42_pilot/protocol.py`：只读加载并校验 `FROZEN_PILOT_DECISION.json` 字节 SHA256（`0b76d934...`），封装全部冻结种子、硬上限（128 源 / 1792 逻辑与物理解码 / 14400s / 42 GiB）和 5 类裁决常量。
3. `src/uarcap_v42_pilot/data_isolation.py`：五态来源隔离与近重复审计器（`KNOWN_SAME_SOURCE` / `KNOWN_NEAR_DUPLICATE` / `CHECKED_NO_MATCH` / `UNCHECKED` / `UNKNOWN_SOURCE`）、确定性连通分量合并、64-bit 视觉 `dHash` 与内容/特征近重复检测、分块可续跑媒体哈希器、CSV-`E` 行对齐核验及 `DATA_ISOLATION_BLOCKED` 硬门禁。
4. `src/uarcap_v42_pilot/cohort_chain.py`：128+8 队列构建器（`SHA256('V4|'+key)` 升序，每源 `min SHA256(video_id)`）与合规 `100K -> 500K` 整源嵌套链构建器（严格按 `SHA256('42-A|'+donor_source)` 升序，按成员去重、校验同文 `E` 等价、校验严格嵌套与相对次序）。
5. `src/uarcap_v42_pilot/xclip_differentiable.py`：冻结 `421220` 薄 QR 正交初始化、严格 11 步真实 X-CLIP 前向顺序、FP64 架构一致参考模型 `TinyNumpyXCLIPConditioner`（支持直接重放与带 `V`-变更/`need_grad_v` 双失效保护的 `h0/C` 快速路径）以及生产 PyTorch 封装 `TorchXCLIPConditionedWrapper`（零修改生产 X-CLIP、显式避开 `cache_text`）。
6. `src/uarcap_v42_pilot/exact_pl_gradient.py`：全库无截断 FP64 稳定 Plackett-Luce 概率/无放回抽样、无奖励 8 源 $\tau$ 校准、共享尾部 + 并集 $J$ 精确 VJP、$T$/$U$ 预冻结对合表构造、四臂无偏估计器（`G_T, G_U, G_I, G_R`）及 0 额外解码的 $q$ 解析对照。
7. `src/uarcap_v42_pilot/generator_interface.py`：精确模型输入 token 计数器（`1 + before + 32 + after`）、尾随换行敏感性处理、配置冻结强校验器（未冻结时拒绝执行）、8 源预算 $B$ 校准、Top-256 贪心可行基线与无检索回退、双重身份分离（`raw_list_identity_key` vs `effective_input_identity_key`）与拒绝旧 V1/V2 缓存的 `V42GenerationCache`。
8. `src/uarcap_v42_pilot/pilot_runner.py`：检索-释放-生成分时执行的 128 源 14 槽完整先导编排器、固定分母 $N=128$ 的 10,000 次 `PCG64(421217)` 成对聚类 Bootstrap 与 5 态裁决器（`INTEGRITY_HOLD` / `ENGINEERING_STOP` / `UNIDENTIFIED` / `SCIENTIFIC_STOP` / `PILOT_PASS`）、独立冷缓存与预存 `b` 成本账本以及前 8 源资源预测硬停保护。
9. `src/uarcap_v42_pilot/server_ops.py` & `scripts/uarcap_v42_pilot_cli.py`：7 个严格门禁的服务器执行入口（`inspect-assets`、`prepare-isolation`、`build-cohort-chain`、`validate-assets`、`gpu-acceptance`、`run-frozen-pilot`、`collect-results`），零触碰旧 V3，未经授权绝不申请共享 GPU 锁。

## 3. 本地测试期间发现并立即修复的真实缺陷

1. **5 态裁决逻辑缺陷**：初版 `evaluate_pilot_decision()` 将 `prior_matched_all_pos` 混入支持可识别性判定，导致覆盖充分但 `T` 明确劣于对照的样本被误判为 `UNIDENTIFIED` 而非 `SCIENTIFIC_STOP`；已拆分为 `support_identifiable` 与 `support_pass` 并回归验证 5 类裁决全部准确。
2. **Phase 1 异常回退未初始化变量**：初版 `run_frozen_pilot_execution()` 在检索/梯度阶段（如梯度断开）抛出异常时 `source_summaries` 尚未定义；已提前初始化并经断开梯度与解码失败故障测试验证稳定返回 `ENGINEERING_STOP`。
