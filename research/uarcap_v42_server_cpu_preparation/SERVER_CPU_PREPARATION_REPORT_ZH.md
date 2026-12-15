# UARCap V4.2 冻结先导服务器 CPU 准备报告（中文）

- **报告时间（UTC）**：`2026-12-15T16:17:38Z`
- **冻结代码 SHA**：`578c915db3350bdbfb9e429a8be6f7b308575201`（分支 `antigravity/uarcap-v42-frozen-pilot-development-20261215`，目录 `research/uarcap_v42_frozen_pilot`，39 行 `SHA256SUMS.txt` 全通过）
- **冻结协议 SHA256**：`0b76d93474c496a8263a8b3c9d88267d81bf8464eafff45ee60a64d9ec3d3363`（未修改）
- **独立工作区**：`/home/bn/videoufo_research/v42_frozen_pilot_workspace`；运行目录：`/home/bn/videoufo_research/v42_frozen_pilot_runs/run_01`
- **总体状态**：**`DATA_ISOLATION_BLOCKED`**（情况 B：本地媒体实际存在，但供体 clip 级指纹覆盖严重不足，正式链未构建，未进入 `validate-assets`，未触碰 GPU）
- **本轮 GPU 工时**：**0.0**；`CUDA_VISIBLE_DEVICES=""`、`nice -n 19`、`ionice -c3`，未初始化 CUDA、未加载 GPU 模型、未获取 `gpu.lock`；未停止/重启/抢占旧 V3，未修改生产代码/DAG/缓存/网络/远控。
- **旧 V3**：保持健康运行并继续推进（见第 9 点）；本轮仅只读检查。

## 十个问题的直接回答

### 1. 冻结代码是否已拉取部署并校验？兼容修复记录如何？

是。已在独立目录拉取分支并核验 `HEAD == 578c915db3350bdbfb9e429a8be6f7b308575201`，`research/uarcap_v42_frozen_pilot/SHA256SUMS.txt` 39 行全通过；本地测试最终 **33/33 通过**（round1 wall 18.24s；round2 wall 18.36s）。兼容修复共 **2 轮（已达上限）**，均只改独立 V4.2 工作区、不改核心算法/协议，完整 diff 见 `SERVER_COMPATIBILITY_FIXES.diff`（168 行，SHA256 `d115bc3693c692d0173d5a02fe870cf25949663636a4e841d08d611d5f06972d`）：

1. `configs/server_asset_paths_from_handoff.json`：修正 `models/mit.py` 期望 SHA 的 63 字符笔误为实际 64 字符 `037b8b7576bbb2d0875470b9b7c7336e91b5494b5e81a3931c0bf6221cf89948`（与预验收 `992a6f90` 一致）。
2. `server_backends.py:inspect_search_py_contract`：真实 `search.py` 使用 `max_len` / `end_of_sentences`，修复为映射 `max_len -> entry_length=32`、`end_of_sentences -> stop_token`，保留旧字段并记录来源字段。
3. `server_ops.py:op_prepare_isolation`：真实 `SOURCE_SPLIT_MANIFEST` 使用 `splits_videos` 而非旧 `splits.<name>.videos`；加 `_split_videos` 兼容后 query=709、eval=696 正常出现。
4. `server_ops.py:op_build_cohort_chain`：同类 `splits_videos` 兼容补丁（未执行到该阶段，仅 py_compile/静态）。
5. `server_backends.py:RealServerEVCapGenerationBackend._ensure_loaded`：按真实 `EVCap.__init__` 参数适配（`ext_path=""`、`prompt_path=None`、`retriever=False`、`bs=1`、`frames=16`、`num_video_query_token=32`、`freeze_video_qformer=True`、`freeze_qformer_txt=True`、`topn=5`）；构造期切换到 `evcap_external` 以满足相对路径 `download/videollama/baseline_2_7B_Pretrained.pth`；剥离 checkpoint 39/39 个 `module.` 前缀；对 `LlamaForCausalLM.from_pretrained` 剥离 transformers 4.46 不接受的 `repo_type="lmsys"`（同已验证 V2 修复）。仅做 py_compile/AST/CPU tokenizer 检查，未做 GPU 加载验证。

另发现但**未修复**的潜在缺陷（因已达 2 轮上限，列入 `REMAINING_BLOCKERS.json` / `SERVER_COMPATIBILITY_FIX_RECORD.json`）：

- `server_ops.assemble_production_pilot_runtime` 约 873–879 行期望 Q-Former 缓存位于 `<assets>/qformer_cache/<video_id>.npy`，但实际该目录不存在/为空；真实缓存位于 `/home/bn/videoufo_research/next_method_runs/run_20261214/caches/frame_qformer_cache/<video_id>_<ckpt8>.npy`（1683 个，shape `[16,32,768]` fp16）及 `.../frame_qformer_16x32x768/<video_id>.npy`（6514 个）。该路径错配会在 GPU 阶段导致 `missing_qformer` 哈希及 `build_prompt_embeds` 报 `FileNotFoundError`，须在轻薄本/下一轮修复后再做 GPU 验收。
- 冻结 CLI 没有内置的“全量媒体解码→指纹”扫描子命令；本轮仅用已有视觉特征构造指纹输入。

### 2. 唯一生成器配置是否已冻结？`original_production_v3_beam5` 是否真实核验？

是。已基于真实 `search.py` AST、prompt 文件逐字节哈希、全部生成权重逐字节哈希和真实 Vicuna tokenizer 冻结并签署 `generator_config_freeze.json`（SHA256 `9faaf6c8e089e193a592ab1f4627e72b6746537bb9a7146f25b5771922144524`，`freeze_status=FROZEN_VERIFIED`），无手工填值绕过；`load_verified_generator_config` 通过（`FREEZE_VERIFIED_LOAD_OK`）。状态见 `GENERATOR_CONFIG_FREEZE_STATUS.json`，并附 `generator_config_freeze.json` / `generator_weight_identity.json`：

- profile：`original_production_v3_beam5`；`beam_width=5`；`max_num_frames=16`；`seed=42`；`do_sample=false`；`precision_mode=fp16_autocast_original_evcap`；上下文 2048；`decode_reserve_tokens=32`（来自真实 `beam_search max_len=32`）；`visual_tokens_count=32`；`bos_tokens_count=1`；未与 3-beam 混用。
- `search.py` SHA256 `d54de4098d2ad5942f894a7607ee866fa2e8ad3932e36c7ebd8750380a4d4825`；`beam_search` 实测默认 `beam_width=5, max_len=32, end_of_sentences=["\n","."," ."], temperature=1.0, length_penalty=1.0`；stop token id（Vicuna）：`[13,869,869]`。
- prompt 文件确切字节含尾随换行 `<Video><VideoHere></Video> \nSimilar videos show \n{}.\nThis video shows\n`，SHA256 `119769a19d782a6c61394c013e5d38a815fe3e9a8ca3baae87698f2c819ae4dc`。
- checkpoint SHA256 `0bb883f88db8a9292e27e19e000a7cd06b37d9fabc728d65568e2d19d851673e`；全部 9 个权重/tokenizer/config 文件逐字节哈希后 canonical composite SHA256 `afdf411f5e9e18243c7670ca08d2a61ff60e5b4ac085fac35ef0291502db06cb`（总约 16.06GB 逻辑字节）；tokenizer.model SHA256 `9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347`。
- 样例 `video2364` 五证据模型输入 token 数实测 100（bos1 + before3 + visual32 + after64）。
- **仍为 `gpu_verified=false`**：CPU 静态/配置/哈希冻结不等于 GPU 数值等价验收。

### 3. 服务器真实 VideoUFO 媒体与既有指纹实际有多少？

**媒体实际存在**（不是“缺媒体”）：

- VideoUFO：`/home/bn/datasets/VideoUFO/videos/VideoUFO` 实测 **1,091,712** 个 `.mp4`，与 `clips_full.tsv` 精确对齐（0 缺失、0 多余），约 **807G**；345,437 个去重来源。metadata CSV 1,234,455,730 字节。
- MSR-VTT：`MSRVTT-v2/videos` 实测 **10,000** 个 `.mp4`（约 6.3G）；train 6,513 + val 497 + test 2,990（2,151 来源）。
- `prepare-isolation --plan-only` 使用真实非空媒体清单（1,101,712 条路径）输出：`requested=existing=1,101,712`、`missing=0`、总字节 `869,994,037,703`（**810.2451 GiB**），估计 CPU `88,136.96s`（**24.48h**），`exceeds_unattended_cap=true`、`auto_download_permitted=false`。未下载任何视频，未全量解码。

**既有可用视觉指纹（实际用于隔离审计的输入）**见 `REAL_MEDIA_COVERAGE_REPORT.json`：

- `features/xclip_video`：**12,065** 个 clip `.npy`（X-CLIP T=16 512-d fp16，与生产 q/eval 同一特征空间），覆盖 10,710 来源“至少一 clip”；完整覆盖来源仅 **1,983** 个，对应 **2,055** 个合规 clip。
- `features/external_top7`：7,431 个 `.pt`（`[32,768]`，EVCap 768-d 空间，不同特征空间）；完整覆盖来源 1,985 / clip 2,011。
- `features/videollama_faithful_v2`：47,787 个 `.pt`（`[32,768]`，同属 768-d 空间）；完整覆盖来源 9,376 / clip 9,732。
- EVCap 768-d 两目录并集：50,527 clips / 42,471 来源任意覆盖 / 10,194 完整来源 / 10,598 完整 clip；三目录总计：53,004 clips / 44,001 来源任意 / 10,590 完整来源 / 11,069 完整 clip。768-d 与生产 512-d X-CLIP 特征空间不兼容，未混用于隔离指纹；且仍远低于 100K/500K。
- **内容/感知哈希**：搜索范围内**未发现**任何 content SHA256 / dHash64 / phash 文件（VideoUFO state/shards JSON 仅下载统计，metadata parquet 无哈希列）。
- 审计用 `server_fingerprints.json`（本地 72,479,179 字节，SHA256 `ac7e3171d1c8c720fcd896f6767822589a5e6fdb800fe8e7e7c0256508d2dd6e`）：query 512 个 canonical 来源（覆盖 709 query 记录）、eval 696 个来源（覆盖 974 视频）、donor clip 12,065 条；`content_sha256=0`、`dhash64=0`、无 donor 来源级指纹、无显式 near-dup pairs。query/eval 全部可检查（query UNCHECKED=0，eval UNCHECKED=0）；未把未检查媒体标为已检查。E 矩阵 `[1091712,512]` 与 CSV 行对齐为真，去重文本 812,932、多 clip 文本 78,869、多来源文本 68,597；E 是文本嵌入，**未当媒体视觉指纹使用**。

### 4. 合规供体能否达到 500K？是否构建正式 128+8 队列和 100K→500K 链？

**不能。** `prepare-isolation --fingerprints-json ... --require-eval-media-coverage --require-per-clip-coverage` 真实退出码 **2**，状态 **`DATA_ISOLATION_BLOCKED`**，回执 SHA256 `7ca34dc81bb00b169390907404111d5aadb9b9e351445bd30492f0a82773bf1c`，唯一阻塞原因：

> `DATA_ISOLATION_BLOCKED: 343454 donor sources lack complete clip/media fingerprint coverage (UNCHECKED != CHECKED_NO_MATCH; refusing YouTube-ID-only bypass)`

关键数字（逐 clip 五态与来源汇总）：

- 供体 clip 总数 1,091,712；有 clip 级指纹 12,065；仅有来源级指纹 0；**缺失指纹 1,079,647**；多 clip 来源部分覆盖 8,727 个。
- donor 五态（逐 clip）：CHECKED_NO_MATCH 2,055 / UNCHECKED 1,089,657 / 其他 0；**合规完整覆盖来源 1,983**；未检查来源 **343,454**（总来源 345,437）；排除来源 0、排除 clip 0。
- **已验证合规供体 clip 仅 2,055，目标 500,000，`can_reach_target_from_verified_donors=false`**；100K 同样不可达（缺 497,945 clip）。
- 近重复扫描统计：`n_edges_detected=0`，分块余弦（1024×4096，最大 16MiB 块，无 N×N 全矩阵）仅 anchor 模式；统计明确 `donor_to_donor_visual_cosine_not_scanned_in_anchor_mode`。**因此 0 边不能证明无供体间近重复。**

因情况 B 立即停止：**未调用 `build-cohort-chain`**（未生成正式 128+8 队列/嵌套链/成员 mask），**未调用 `validate-assets`**（`receipt_validate_assets.json` 不存在），未进入 GPU 验收或正式先导。

### 5. CPU 门禁哪些通过、哪些未通过/未执行？

见 `CPU_GATE_RESULTS.json`：

| 门禁 | 状态 | 说明 |
|---|---|---|
| 拉取冻结代码/SHA256SUMS | PASS | HEAD `578c915d…`，39 行全通过 |
| 兼容修复后本地测试 | PASS | 33/33 passed（两轮均通过） |
| `inspect-assets --hash-large-files` | PASS | 状态 `ASSETS_PRESENT_STATIC`；20 检查/0 缺/0 哈希不符；receipt SHA `bb9c618a…` |
| 生成器配置冻结 | FROZEN_VERIFIED | `original_production_v3_beam5`；`gpu_verified=false` |
| `prepare-isolation --plan-only` | PLAN_ONLY_COMPLETED | 真实清单 1,101,712 文件；估计 88,136.96s 超 cap |
| `prepare-isolation` 正式审计 | **DATA_ISOLATION_BLOCKED (exit 2)** | 阻塞条件见上；receipt SHA `7ca34dc8…` |
| `build-cohort-chain` | NOT_RUN（被隔离阻塞） | 未生成任何链 |
| `validate-assets` | NOT_RUN（被隔离阻塞） | 未生成 `receipt_validate_assets.json` |
| `gpu-acceptance` | NOT_RUN/未授权 | 未持锁、未调 `--authorize-gpu-acceptance` |
| `run-frozen-pilot` | NOT_RUN/未授权 | 未调 `--authorize-frozen-pilot` |

### 6. 若被阻塞，最小可行解决路径、成本与科学局限？

见 `SOURCE_ISOLATION_FEASIBILITY.json`（所有方案均仅提交审议，**未自行放宽协议**）：

1. **已批准的延长 CPU 指纹活动（推荐提交审议）**：扫描本地 1,101,712 媒体（无需下载），建立每 clip 的 content SHA256 + dHash64（及/或协议认可的视觉特征）；当前 plan 估计 **88,136.96 CPU 秒（约 24.48 CPU 小时，810.2451 GiB 读取，单 worker 估算）**，超出 60 分钟 unattended cap，故本轮未做。仅存 content+dHash 约 <1GiB；若存全量 512-d fp16 特征约 1.12GB。局限：SHA 只查精确副本，dHash/phash 为感知启发式，不能保证语义/长跨度近重复；即便全扫也需实测排除后是否真能达到 500K 合规；anchor 模式尚未做供体间视觉余弦，需协议明确。
2. **只用已有已验证子集（需协议变更）**：现有 1,983 来源 / 2,055 clips 可直接审计，追加 CPU 成本近零；但不足 500K 的 1%（也不足 100K 的 3%），无法回答 100K→500K 缩放问题，且无 content/dHash。
3. **使用其它本地 768-d 特征（需协议变更）**：EVCap768 并集 50,527 clips / 10,194 完整覆盖来源 / 10,598 完整 clip；仍远低 100K/500K，且与生产 512-d X-CLIP 查询/评估特征空间不同，不能混用或替代视觉指纹。
4. **协议变更提案**：P1 授权有界延长 CPU 全量指纹活动（含供体间审计与指纹 schema）；P2 提供有来源证明的 ≥500K 合规外部指纹包，或正式修改链规模；P3 明确 anchor-only vs 供体间视觉扫描要求。任何变更须由协议方审批；本机不擅自降级，也绝不使用“仅 YouTube ID 不同即无近重复”的绕过。

### 7. 本轮实际程序缺陷与兼容修复是什么？

除第 1 点列出的 5 项兼容修复和 2 项未修复潜在缺陷外，所有 CPU 证据回执均为程序真实运行产物，未手改 `status`/回执。修复仅限路径/schema/构造参数/解码契约映射，不改变核心算法、科学门槛、协议 SHA 或流程边界。回执：`receipts/receipt_inspect_assets.json`、`receipts/receipt_isolation_plan.json`、`receipts/receipt_isolation_audit.json`，以及 `ISOLATION_AUDIT_SUMMARY.json`（全量 34MB artifact 未上传，仅记录 SHA256）。

### 8. 旧 V3 最新只读状态如何？

见 `OLD_V3_STATUS.json`（只读快照 `2026-12-15T16:16:26Z`）：

- Worker PID `2414430` alive（`Rsl`，PPID 1839，启动于 2026-12-15 13:55:45 +0800）；另观察到其子进程 PID `2835753`（同一命令行，启动于 22:53:58 +0800），仅观察未发送信号。
- 最新心跳 `2026-12-15T16:16:16Z`：任务 `p8a__msrvtt_orig__high_rel_high_red__k7`，samples **2625/2990**（较 16:03Z 的 2220、16:12:33Z 的 2505、16:14:56Z 的 2580 持续推进），`GPU_INFERENCE_ACTIVE`。
- Watchdog `2026-12-15T16:16:10Z`：`worker_alive=true`、`own_worker_verified=true`、`health_status=ACTIVE_GPU_INFERENCE`、`heartbeat_age_sec=18.4`、`recommended_action=HEALTHY_NO_INTERVENTION`、`actions_taken=[]`、`research_hold_active=false`、`maintenance_hold_active=false`；GPU util 100%，显存 20320/49140 MB；实际已完成 GPU 工时 162.346；剩余可运行任务 89（估 117.19 GPU 小时）。
- DAG（`TASK_DAG_LIVE.json`）：249 任务，状态 `COMPLETE_VERIFIED=142, READY=65, BLOCKED_BY_DEPENDENCY=9, BLOCKED_BY_ASSET=5, FAILED=4, PENDING=23, RUNNING=1`；reserve 白名单 48 项状态 `READY=25, PENDING=20, COMPLETE_VERIFIED=2, RUNNING=1`。
- 共享锁 `/home/bn/videoufo_research/gpu.lock`（inode 152602608）由 PID 2414430 持有 `FLOCK ADVISORY WRITE`；本轮未获取、未修改、未删除。
- Reserve 交付：`RESERVE_DELIVERY_TRACKER` `live_pushed=true`，最近尝试 `2026-12-15T16:05:12Z`；只读观测远端 `bn/uarcap-v3-reserve-results-20261215` SHA `1a836ec6e1164c6e3cff6cb97c25899056133e0d`。

### 9. 本轮 CPU 成本与 GPU 工时？

见 `CPU_RESOURCE_ACCOUNTING.json`：GPU 工时 **0.0**，未初始化 CUDA，未获取 GPU 锁，未触碰旧 V3，未下载外部媒体。所有命令均在 `CUDA_VISIBLE_DEVICES=""`、`nice -n 19`、`ionice -c3` 下运行。实测计时命令合计 wall **72.00s**（inspect 2.09s、plan 7.24s、full audit 12.63s、weight hashing 7.43s、tests round1 18.24s + round2 18.36s、manifest build 2.08s、fingerprints build 3.93s），远低于 60 分钟 CPU 上限；未执行任何全量媒体解码（`media_decode_duration_sec=0`）。权重 SHA256 逻辑读取约 16.06GB（页缓存热，7.43s）。完整 1.2GB CSV 未重复读取；未将 71MB 清单/72MB 指纹/34MB 审计 artifact 上传，仅保留本地路径与 SHA256。

### 10. GitHub 交付分支、目录与验证？

- 独立分支：`bn/uarcap-v42-server-cpu-preparation-20261215`（独立根提交，不影响生产/旧 V3 分支）
- 目录：`research/uarcap_v42_server_cpu_preparation/`
- 必需文件：`SERVER_CPU_PREPARATION_REPORT_ZH.md`、`GENERATOR_CONFIG_FREEZE_STATUS.json`、`REAL_MEDIA_COVERAGE_REPORT.json`、`SOURCE_ISOLATION_FEASIBILITY.json`、`CPU_GATE_RESULTS.json`、`REMAINING_BLOCKERS.json`、`SERVER_COMPATIBILITY_FIX_RECORD.json`、`OLD_V3_STATUS.json`、`CPU_RESOURCE_ACCOUNTING.json`、`SHA256SUMS.txt` 全部存在。
- 附带小文件：3 个小回执、`generator_config_freeze.json`、`generator_weight_identity.json`、`SERVER_COMPATIBILITY_FIXES.diff`、`ISOLATION_AUDIT_SUMMARY.json`。
- 未上传原始媒体、模型权重、大型特征矩阵或敏感配置；`SHA256SUMS.txt` 覆盖全部交付文件。最终远端 commit SHA 在推送后经 `git ls-remote` 核验并在最终回复中报告。

## 停止边界声明

本轮严格停在 CPU 准备阶段，因 `DATA_ISOLATION_BLOCKED` 停止：未执行 `build-cohort-chain`、`validate-assets`、`gpu-acceptance --authorize-gpu-acceptance`、`run-frozen-pilot --authorize-frozen-pilot`，未获取 GPU 锁，未启动 CUDA，未启动 4 小时预算时钟，未修改任何冻结协议或旧 V3 状态。
