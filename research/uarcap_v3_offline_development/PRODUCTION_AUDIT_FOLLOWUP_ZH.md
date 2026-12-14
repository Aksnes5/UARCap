# UARCap V3 真实生产核验结果接续整改与全量 P3 科研分析总报告

- **真实服务器只读核验依据**：`bn/uarcap-v3-production-readonly-audit-20261213` @ `5b72050e0035c60b7bcbba8359d0e72b738ec594`（全部 14 份文件，压缩包 SHA-256 `ab657bf8251f2ec1599b1aee297832ec186f941eb400f487dcc74152485a0c2d`）
- **最新实时实验快照**：`bn/uarcap-v3-stage1-preflight-20261206` @ `4ebec724c86334b7d11c2728c22b69c863401edb`（121 项完成，P2 24/24、P3 16/16 全部完成，当前运行 P4A）

## 1. S01 生产视频输入风险正式定性：已排除（无需因 S01 重跑 GPU）

- 生产 `test_16frames_img_size224.img.tsv` 实测：**2,990/2,990 视频完整、全部 2,990 行均为 18 列、47,840/47,840 张图像全部真实解码通过、0 缺失 ID、0 字幕行错位、0 受影响视频**。
- 首次审计报 `B_REVIEW_REQUIRED` 的唯一阻断项 `unknown_yaml_keys=['alternate_img', 'caption_coco_format']` 已直接对照原论文 `vision_language_tsv.py` 核实：`caption_coco_format` 仅作 COCO 参考路径查找、`alternate_img` 为未使用的遗留字段，二者均不影响视觉 TSV 加载。详见 [S01_REAL_PRODUCTION_DISPOSITION.json](S01_REAL_PRODUCTION_DISPOSITION.json)。

## 2. 两大真实阻塞已全部在轻薄本完成源码级修复与回归验证（独立先行提交 `9c1b92d`）

1. **P6 Tokenizer 阻塞（阻塞 12 组正式任务）**：定位根因——`eval_adapter.py:load_fusion_or_msvd_evcap_faithful` 在 `os.chdir(fusion_deploy_dir)` 后仍硬编码相对字符串 `"vicuna-7b-v1.3"`，离线模式下无法加载。已新增 `resolve_local_vicuna_model_dir(...)` 统一读取认证绝对路径 `/media/bn/.../models/vicuna-7b-v1.3`（保留 `'7b'` 子串兼容 `baseline_2_7B_Pretrained.pth`，禁止在线下载，绝不关闭 `SP08` 科学 Gate）。详见 [P6_TOKENIZER_ROOT_CAUSE.md](P6_TOKENIZER_ROOT_CAUSE.md) 与 [P6_TOKENIZER_FIX.diff](P6_TOKENIZER_FIX.diff)。
2. **P5 A3 三项资产阻塞**：核实 `prep__p2_formal_qfes_assets` 与 `prep__p3_cross_scale_qfes_assets` 均已生成 `{db}__f5_cap_utility__k7.json`，构建 3 份 A3 资产**不需要新增 GPU 计算**；仅因历史 P5 校准早于 P2/P3 准备且驻留 Worker 未加载延迟构建逻辑而阻塞。已交付零-GPU 独立构建与校验工具 `build_p5_a3_assets.py`（严格使用冻结参数 `0.22/0.90/0.45/0.30`，绝不回退 A1，绝不在 test2690 调参）。详见 [P5_A3_ASSET_RECOVERY_PLAN.json](P5_A3_ASSET_RECOVERY_PLAN.json)。

## 3. 模型加载（`1112` Missing Keys）与推理模式（`model_eval_called=False`）审计

- `n_missing_keys=1112` / `n_unexpected_keys=0` 源于原论文 `save_checkpoint` 有意省略 `requires_grad=False` 的冻结子模块权重（EVA-CLIP-G、BLIP-2 Q-Former、Vicuna-7B、Video Q-Former），并非模型损坏；已交付 5 类分组 CPU 认证器确认无关键可训练键缺失（[MODEL_LOAD_PROVENANCE_AUDIT.md](MODEL_LOAD_PROVENANCE_AUDIT.md)）。
- 源码核查发现原论文评测未调用 `model.eval()`，且 `video_Qformer`（2 层 BERT，默认 0.1 Dropout）仅设 `requires_grad=False` 而遗漏 `.eval()`；结合 `dev300` gate 与正式 `F5 k=7` 存在 **297/300 相同输入** vs **205/300 相同输出**（至少 92 条同输入异输出），已制定 30 视频最小 A6000 受控复现协议（严禁未授权执行，严禁将 `model.eval()` 混入冻结实验）。详见 [MODEL_INFERENCE_MODE_AUDIT.md](MODEL_INFERENCE_MODE_AUDIT.md) 与 [DEV_FORMAL_INPUT_OUTPUT_ALIGNMENT.json](DEV_FORMAL_INPUT_OUTPUT_ALIGNMENT.json)。

## 4. 服务器诊断工具 7 项实盘缺陷全部修复（5.1–5.7）

全部 7 项缺陷（YAML 语义支持、DAG 按查询视频数据集而非检索库名归类、区分生产运行根与临时证据副本的 `gpu.lock` 路径、适配 P5 回执 `params`/`dev300_cider` 并区分输入覆盖与评分过程、同时核查 systemd 系统级与 `--user` 用户级、F4/F5 全量集合+回执 SHA 绑定+逐视频导出器、嵌套 `server_paths.json` 原生扁平化+真实每模块超时控制）均已在源码修复并通过 27/27 回归测试。

## 5. P3 全量 16 组 + FULL 跨规模统计、F4/F5 真实输入与跨划分源视频审计

- **P3 完整统计（B=10,000）**：全 5 档规模 × 2 档 k 共 10 单元格上，`F5 vs F2A` 点估计 **5 胜 5 负**，**原始 `p<0.05` 为 0/10，Holm 显著为 0/10**；`k=5` 上 `FULL − 10K` 的 `F5 − Original` 交互 DiD 为 **`-1.0955 [-1.9923, -0.2337] (p=0.0154)`**——进一步凸显优先研究含零删减（`r=0.0`）的自适应预算 G2 的科学价值（[P3_COMPLETE_RESEARCH_ANALYSIS_ZH.md](P3_COMPLETE_RESEARCH_ANALYSIS_ZH.md)）。
- **跨划分源视频重合**：实证确认 2 对共享官方 YouTube 源视频且时间段不重叠（`video7351/video9859` 余弦 `0.7411`、`video9586/video8459` 余弦 `0.9529`），排除这 2 条测试视频的固定 IDF 敏感性分析方向完全不变；已交付全 2,990 视频 URL 分组零-GPU 服务器导出脚本（[CROSS_SPLIT_FULL_SOURCE_AUDIT.json](CROSS_SPLIT_FULL_SOURCE_AUDIT.json)）。
- **M4/M5/M6 与 P7/P9**：M4/M5/M6 零-GPU 恢复手册与一致性副本重打包器均已覆盖 3 个里程碑（[M4_M5_M6_RECOVERY_RUNBOOK.md](M4_M5_M6_RECOVERY_RUNBOOK.md)）；P7 四项基础资产齐备，P9 仍缺 5 项资产（已有 `recover_shared600.py` 与 `extract_vidhalluc_xclip_features.py` 严格维持 600 题 -> 598 唯一视频结构，待服务器执行）。
