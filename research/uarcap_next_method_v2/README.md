# UARCap 第二代方法型科研开发与 24–36h 无人值守自愈系统 (`research/uarcap_next_method_v2`)

本目录继承真实服务器验证通过的 EVCap 运行适配补丁（`4800aafd6a80264f80ea31d0bedbd6676a37bfe2`），永久修复 `ea436a7` 暴露出的官方 `pycocoevalcap` callable 评分器接口故障，**永久停用已被 B1 科学否决的原始 EDES 双差路线**，并构建基于 4,668 个来源簇（6,513 视频，含 3,460 个备用训练源 / 4,830 视频）的 **6 条独立方法路线 + 36h 硬上限调度器 + 零 LLM Token 独立 Watchdog / 120s systemd timer / 白名单自愈系统**。

## 一、六条严格独立的方法路线（零新增人工标注 / 零人工仲裁）

| 路线 | 源码包 | 可训练参数模块（生产 PyTorch） | 核心科学检验 |
|---|---|---|---|
| **A (LCEV)** | `src/uarcap_v2/route_a_lcev/` | `TorchLCEVVerifier`（时序池化 + 反对称打分头） | 语义对立训练供体 + 局部反事实必须优于无干预普通验证器与同库双解码 |
| **C (MRRB)** | `src/uarcap_v2/route_c_mrrb/` | `evcap.llama_proj`（约 3.1M，主干全冻结） | 保持 $\ge 256$ 独立源不降槛，从 3,460 备用源扩容；胜过冻结/普通微调/难负例/去角色损失 |
| **U (GENU)** | `src/uarcap_v2/route_u_gen_utility/` | `plain_utility` / `visual_conditioned` / `text_only` / `pairwise_ranking` + 5 折同源 OOF 校准 | 真实生成收益 $U(v,a)$ 下视觉条件模型必须优于严格掩蔽视觉的 `text_only` 与启发式 |
| **N2 (VGKD)** | `src/uarcap_v2/route_n2_vgkd/` | `TorchVGKDStudentTrainer`（无检索学生 `evcap.llama_proj`） | 5 条件教师 + 视觉支持加权蒸馏必须优于仅稳定性筛选与无筛选蒸馏且不损稀有词 |
| **N1/D (TSCR)** | `src/uarcap_v2/route_n1d_temporal/` | `TorchStateChangeQueryHead`（状态变化查询头） | 严拒全局池化特征；D 多粒度金字塔与 N1 状态变化必须优于静态/时间反转/随机配对 |
| **N3 (ECAI)** | `src/uarcap_v2/route_n3_ecai/` | `evcap.llama_proj`（归因不变性 + 视觉间隔） | 仅用官方 20 参考等价组；对比 4 组微调并检测防视觉忽略捷径 |

## 二、真实吞吐容量规划与关键资产

- [`REAL_THROUGHPUT_PROFILE.json`](REAL_THROUGHPUT_PROFILE.json)（基于 `ea436a7` 实测的快/中/慢三档 A6000 吞吐）
- [`UNIQUE_COMPUTATION_LEDGER.json`](UNIQUE_COMPUTATION_LEDGER.json)（17 项任务逐项唯一计算台账，零缓存/CPU 重复计时）
- [`CAPACITY_BY_SCIENTIFIC_OUTCOME.json`](CAPACITY_BY_SCIENTIFIC_OUTCOME.json)（6 种科学成败情景下的快/中/慢有效 GPU 容量）
- [`RESERVE_SOURCE_EXPANSION_PLAN.json`](RESERVE_SOURCE_EXPANSION_PLAN.json)（3,460 备用源分批扩容清单与预训练暴露披露）
- [`CODEX_CAPACITY_EXTENSION_REQUEST.json`](CODEX_CAPACITY_EXTENSION_REQUEST.json)（诚实记录保守快吞吐多路线同败时的容量缺口并导出 Codex 扩展请求）
- `systemd/`：`uarcap-next-method-v2-worker.service`、`uarcap-next-method-v2-watchdog.service`、`uarcap-next-method-v2-watchdog.timer`（120s 巡检）与 `install_v2_systemd_and_verify_linger.sh`
- `scripts/`：`deploy_v2_on_server.sh`（一键部署）、`run_v2_env_acceptance.py`（13 步真环境验收）、`run_v2_overnight_worker.py`、`v2_watchdog_patrol.sh`、`deliver_v2_status_15min.py`
