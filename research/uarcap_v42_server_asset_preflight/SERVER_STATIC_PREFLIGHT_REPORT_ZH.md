# UARCap V4.2 服务器真实资产只读预验收报告（中文）

- 时间（UTC）：`2026-12-15T14:41:43Z`
- 冻结资料：`1c42fe44fc86b7182aff144f4a84c0080066e52a`（六份文件已完整阅读）；设计父提交 `df85ec97e14c0c727078c8443f176a2a7c6a871b`；历史 U0 证据 `e3173ec2752f9f7c73b83aa7a92f2bab9029dadc`。
- 整体状态：**`STATIC_PREFLIGHT_BLOCKED`**（核心 X-CLIP、q/I/E、EVCap/评分器资产存在且静态核验；强制源隔离/媒体近重复资产与正式 GPU 验收尚缺；**未标记任何 GPU 验收通过，未标记 PILOT_PASS**）。
- 本轮 GPU 工时：**0**；`CUDA_VISIBLE_DEVICES=""`，nice 19 + ionice idle，单线程；未加载任何模型到 GPU、未训练/反传/生成、未获取共享 `gpu.lock`、未修改生产代码/缓存/旧 V3/网络/远控。
- 成本记录：主探针实测 wall `6.856s`，CPU `3.901s`（user 2.827s + sys 1.074s），顺序读取约 `2.806 GB`（含 X-CLIP checkpoint、E、I 扫描/哈希）；附加 CPU 元数据审计 `0.824s` CPU；未读取完整 1.2GB CSV。

## 回答清单

1. **真实可用 X-CLIP 模型源码和权重**：有。源码 `/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/EvcapProject/X-CLIP/models/xclip_all.py`（及 prompt.py/mit.py/cct.py/clip/model.py），权重 `/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/EvcapProject/X-CLIP/modelpth/k600_16_16.pth` SHA256 `0025fe390df1f9b3262717c32d9134e828db53418abc097d1b73b378bfd6154c`（779893259 bytes）；CPU 安全加载构建审计 `All keys matched successfully`（194,933,249 参数，T=16，prompts_layers=2，mit_layers=1）；详细见 `XCLIP_REAL_ARCHITECTURE.md`。GPU 数值/性能验收尚未做。
2. **q、I、E 资产**：
   - q `[1683,512] fp16`、I `[1683,196,512] fp16`（train_split1683，ID 同序，0 非有限/零行，train_512 覆盖 709/709；提取失败 0；I 为帧轴均值，不是生成 Q-Former）；test/val/msvd faithful_v2 文件也在；
   - E `[1091712,512] fp16`，实际 SHA256 与 manifest 一致，静态 `encode_text` 未归一化特征，CSV 行序对齐、去重文本组 812,932/多 clip 组 78,869；抽样 4096 行无零/非有限（完整 1.09M 行扫描未执行，记 PARTIAL）。
3. **128 独立先导来源 + 8 校准来源**：候选可行，136/136 视频均有 q、I、Q-Former 缓存、原始 mp4、训练参考、base_ext k=5；共 512 个 train_512 源足够。限制：按现有 URL/来源簇清单生成；**媒体近重复图未建、V4.2 合规供体链排除清单未固化**；候选见 `COHORT_FEASIBILITY.json` / `PILOT_136_COHORT_CANDIDATE.json`，正式前须复核哈希规则。
4. **最后一层视觉值投影真实模块名**：`model.prompts_generator.decoder[-1].cross_attn.v_proj`（类 `MulitHeadAttention`；`nn.Linear(512,512,bias=False)`，weight `[512,512]`）；与理论路径一致；8 头/64 维/scale 0.125；`alpha` 形状 `[512]` 实测范围 `0.102472..0.229587`；真实前向顺序及低秩映射见 `XCLIP_REAL_ARCHITECTURE.md` 和交接文档（注意 MLP 在 cross-attn 之后、alpha 层外、外层加文本后归一化）。
5. **给轻薄本的准确开发接口**：已整理 `ANTIGRAVITY_INTERFACE_HANDOFF.md`、`XCLIP_REAL_ARCHITECTURE.md`、`GENERATOR_INTERFACE_REGISTRY.json`、`RETRIEVAL_ASSET_IDENTITY.json`。已有生产函数/签名、形状、路径、哈希、梯度接入点、生成缓存缺口全部列出。
6. **必须补齐的资产/接口**：
   - **MISSING**：MSR-VTT/VideoUFO 媒体近重复图；针对 128 查询的 100K→500K 合规供体链（排除查询/评估/未知/跨源近重复/关联 clip_ids）；
   - **MISSING_INTERFACE**：精确实际输入 token cap B/回退函数；原始列表身份 vs 实际回退提示身份分离；扩展生成缓存 key（帧/完整权重/模板/tokenizer/列表身份）；可微全库尾部/J 行 VJP 与低秩 v_proj 注入 wrapper；
   - **INCOMPATIBLE/须冻结**：生产 prompt 文件带尾随换行 vs V2 token_budget 默认模板无换行（样例 base-5 actual prompt tokens 100 vs 99；text-only 计数 68）；V2 bridge 默认 3 beam/30 tokens vs V3 生产 beam_width=5 解码须冻结一项；
   - **PARTIAL**：E 全行扫描/完整 CSV 未重读；VideoUFO 主清单 chain_d/e 未预构建（可由 `nested_manifests.generate_nested_chain` + 过滤后构造）；reserve 4830 视频无 X-CLIP q/I（先导不需要）。
7. **需要真实 GPU 验收事项**：`GPU_ACCEPTANCE_PENDING.json` 7 项（模型 GPU 加载/FP32 参考、分块/并列容差、全库尾部+并集 VJP 对自动微分、低秩 U/V 与 h0/C 缓存等价、q/P 共用初始化与解析梯度、EVCap 解码/token cap/缓存身份、4h/42GiB/1792 生成资源账本）。本轮全部未做，**不可声称通过**。
8. **旧 V3 运行状态**：保持正常。只读快照：Worker PID `2414430` alive=True；当前任务 `['p8a__msrvtt_orig__high_rel_high_red__k5']`；心跳 samples `2535/2990`（`2026-12-15T14:41:24.690115+00:00`，`GPU_INFERENCE_ACTIVE`）；授权48项状态 `{'PENDING': 20, 'READY': 26, 'COMPLETE_VERIFIED': 1, 'RUNNING': 1}`；DAG verdict `IN_PROGRESS`；`RESEARCH_HOLD` 存在=`False`；Watchdog `{'utc': '2026-12-15T14:36:09.938278+00:00', 'health_status': 'ACTIVE_GPU_INFERENCE', 'recommended_action': 'HEALTHY_NO_INTERVENTION', 'worker_pid': 2414430, 'worker_alive': True, 'own_worker_verified': True, 'active_task_id': 'p8a__msrvtt_orig__high_rel_high_red__k5', 'heartbeat_samples_done': 2325}`；共享 `gpu.lock` 由旧 V3 Worker 持有，本轮仅探测未获取/修改。
9. **本轮 GPU 工时**：**0**（见成本记录；未加载 GPU 模型/未生成/未反传）。
10. **GitHub 交付**：独立分支 `bn/uarcap-v42-server-asset-preflight-20261215`，目录 `research/uarcap_v42_server_asset_preflight/`；最终 SHA 见推送后回执（`SHA256SUMS.txt` 校验全部交付文件）。

## 详细资产/接口索引

- `SERVER_ASSET_REGISTRY.json`：路径/大小/SHA256/形状/覆盖与只读 V3 快照
- `XCLIP_REAL_ARCHITECTURE.md`：模型源码、严格加载、模块结构、行独立性、no_grad/detach、低秩映射
- `RETRIEVAL_ASSET_IDENTITY.json`：q/I/E/数据库清单与链资产身份
- `GENERATOR_INTERFACE_REGISTRY.json`：EVCap/模板/token/解码/评分器/IDF/缓存接口
- `COHORT_FEASIBILITY.json` + `PILOT_136_COHORT_CANDIDATE.json`：136 候选来源与逐视频资产检查
- `ANTIGRAVITY_INTERFACE_HANDOFF.md`：轻薄本开发交接（函数/参数/张量/梯度接入）
- `MISSING_ASSETS_AND_BLOCKERS.json`：缺失资产、补齐方式与资源估计
- `GPU_ACCEPTANCE_PENDING.json`：尚未执行的 GPU 验收项
- `SOURCE_PROVENANCE.json`：冻结文档/源文件哈希、成本、只读安全记录
