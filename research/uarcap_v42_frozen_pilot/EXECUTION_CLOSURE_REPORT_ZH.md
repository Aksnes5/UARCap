# UARCap V4.2 真实执行链路闭环修复报告（中文）

- **前序基线提交**：`06aed81fdefe9ba10e1eecd06ae79cdd74fb4484`
- **权威科学冻结**：`1c42fe44fc86b7182aff144f4a84c0080066e52a`（`FROZEN_PILOT_DECISION.json` SHA256 `0b76d93474c496a8263a8b3c9d88267d81bf8464eafff45ee60a64d9ec3d3363`，零修改）
- **服务器静态预验收**：`992a6f9095faa5c92e622be70067b5580590f43b`
- **本轮性质**：仅做交付执行闭环修复，未改动任何科学假设、抽样规则、统计门槛、128 来源 / 1792 生成 / 4 小时 / 42 GiB 硬上限，未启动服务器 GPU，未触碰旧 V3。

## 1. 七个 CLI 入口全部消除占位，形成真实执行闭环

| CLI 子命令 | 实际调用函数 | 所在源码文件 | 真实行为 |
|---|---|---|---|
| `inspect-assets` | `op_inspect_assets` + `inspect_search_py_contract` | `src/uarcap_v42_pilot/server_ops.py`、`server_backends.py` | 只读核验资产路径/SHA256，并用 AST 解析真实 `evcap_external/search.py` 提取 `beam_width`/`entry_length`/`stop_token` 与 SHA256，写加密封签 `receipt_inspect_assets.json` |
| `prepare-isolation` | `op_prepare_isolation` -> `plan_media_fingerprint_scan` 或 `run_source_isolation_audit` | `src/uarcap_v42_pilot/server_ops.py`、`data_isolation.py` | `--plan-only` 仅生成媒体/资源计划 `receipt_isolation_plan.json`；正式模式读取真实输入运行五态来源审计与可扩展近重复检测，按实测输出 `ISOLATION_VERIFIED` 或 `DATA_ISOLATION_BLOCKED` |
| `build-cohort-chain` | `op_build_cohort_chain` -> `build_frozen_pilot_cohort` + `build_compliant_nested_chain` | `src/uarcap_v42_pilot/server_ops.py`、`cohort_chain.py` | 校验封签 `ISOLATION_VERIFIED` 后实际生成并持久化 `frozen_cohort_128_plus_8.json`、`nested_chain_100k_500k.json`（含 `small_membership_mask`、去重文本行映射、`rep_e_row`、来源表、嵌套证明）及封签 `receipt_cohort_chain.json` |
| `validate-assets` | `op_validate_assets` + `verify_sealed_receipt` + `load_verified_generator_config` | `src/uarcap_v42_pilot/server_ops.py` | 逐级加密校验协议 SHA、工作目录、`code_version`、每个回执 `receipt_sha256`、磁盘清单 SHA、生成配置 `FROZEN_VERIFIED` 与生产固定 `N=128` 分母（手工改 `status: PASS` 或跨目录复用回执立即报错） |
| `gpu-acceptance` | `op_gpu_acceptance` -> `assemble_production_pilot_runtime` + `run_gpu_acceptance_suite` | `src/uarcap_v42_pilot/server_ops.py`、`server_backends.py` | 持非阻塞 `SharedGPULockGuard` 与跨进程 `ContinuousBudgetLedger`，逐项实测 **G1–G7**；仅 `production_gpu` 全部通过才写 `GPU_ACCEPTANCE_PASS`（本地测试严格标 `LOCAL_TEST_ACCEPTANCE_ONLY_NOT_SERVER_GPU`，绝不能打开生产门禁） |
| `run-frozen-pilot` | `op_run_frozen_pilot` -> `calibrate_tau_no_reward` + `calibrate_budget_B_no_reward` + `run_frozen_pilot_execution` | `src/uarcap_v42_pilot/server_ops.py`、`pilot_runner.py` | 校验全链路封签与 `GPU_ACCEPTANCE_PASS`、沿用同一 `ContinuousBudgetLedger`、强制生产 `N=128`、先完成 8 源无奖励校准再执行 Stage-A 前 8 源端到端门禁与 Stage-B 分批时分先导 |
| `collect-results` | `op_collect_results` | `src/uarcap_v42_pilot/server_ops.py` | 归档全部前置与执行回执、`pilot_budget_ledger.json`、队列与链摘要、`PILOT_DECISION_SUMMARY.json`、`PILOT_PER_SOURCE_LEDGER.json`、`PILOT_RESOURCE_LEDGER.json` 及完整 `SHA256SUMS.txt` |

## 2. 本轮关闭的六大核心缺陷

1. **真实服务器后端组装层**（`src/uarcap_v42_pilot/server_backends.py`）：完整接入 `RealServerXCLIPRetrievalBackend`（含稀疏单行 `vjp_s` 快速路径：对并集 $J$ 至多 20 行仅切片非零行求导，绝不重扫 500K 全库；共享尾部保留全库无截断 VJP）、`RealServerEVCapGenerationBackend`（生产 `search.py:beam_search` 5-beam + 尾随换行模板 + `inputs_embeds.shape[1]` 实测断言）与 `RealServerPTBCIDErScorer`（官方 `pycocoevalcap` + 冻结剩余训练源 IDF，全参考与分半参考统一口径）。
2. **Stage-A 前 8 来源完整端到端资源预测**：`run_frozen_pilot_execution()` 改为先只跑前 8 来源的完整闭环（检索 + 全库梯度 + 释放检索模型 + 完整生成 + 评分 + 释放生成模型），立即执行 `check_first8_projection()`；预测超限时在接触第 9–128 来源之前立刻 `ENGINEERING_STOP`；通过后再按 `batch_size=32` 分批时分执行剩余 120 来源。
3. **跨进程连续预算与解码前预占**：`ContinuousBudgetLedger` 持久化于 `receipts/pilot_budget_ledger.json`，从 `gpu-acceptance` 起连续计时且跨 CLI 进程不重置；物理解码在调用 `generate()` 前通过 `reserve_physical_attempt()` 预占登记，失败时单次标记 `mark_last_physical_attempt_failed()`，杜绝超限与重复计数。
4. **可扩展无 $N\times N$ 矩阵近重复检测与片段级覆盖审计**：见 `DATA_ISOLATION_SCALABILITY_REPORT.md`，彻底消除 345K 源 889 GiB 矩阵分配，采用精确鸽巢多索引 `dHash`（MIH）+ 有界分块余弦（默认 16 MiB/块），并补充多片段供体片段级覆盖与评估来源指纹覆盖审计。
5. **加密回执与防篡改门禁**：所有回执均含 `receipt_sha256`、`work_dir`、`code_version`、`frozen_protocol_sha256` 及上游资产 SHA256 链；生产模式强锁 `N=128` 与 `production_gpu` 验收身份。
6. **本地完整测试验证**：保留原有 27 项测试并新增 6 项闭环/防篡改/Stage-A/跨进程预算/可扩展近重复测试，总计 **33/33 `LOCAL_TEST_PASS`**。
