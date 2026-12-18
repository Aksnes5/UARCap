# UARCap 统一科研实验收敛方案（P2）：修复版 V5 与 `SC-VRR + EC-MULD`

> **设计目标**：将 **修复版 V5（`118c483f`）** 与 **新统一纯检索器算法 `SC-VRR + EC-MULD`** 收敛到**同一套合规数据划分、同一套 V4.2 `S3a` 媒体隔离嵌套库、同一套生产 EVCap 5-beam 解码器与 `train_512` PTB CIDEr 口径**下；最大化复用已有合法资产，彻底杜绝旧版 V5 缺陷缓存混入，以**最小真实字幕质量判别实验**驱动下一步 GPU 投入。

---

## 一、实验资产复用与强制重算清单（摘要，机读表见 `EXPERIMENT_REUSE_AND_INVALIDATION_MATRIX.json`）

| 类别 | 资产 / 实验 | 处理规则 | 原因说明 |
|---|---|---|---|
| **直接复用（禁止重复计算）** | V4.2 `S3a` / `S4` 百万级 PDQ256+SHA256 媒体隔离回执与嵌套行号链（`4962084e` 运行中） | **强制复用，绝不中断** | 100% 科学有效，是 V4.2、修复版 V5 与 `SC-VRR` 的共同反泄漏基石。 |
| **直接复用（0 额外提取）** | `E_videoufo [1091712,512]`、`q/I train_split1683`、`Q-Former [16,32,768]`、`references.json`、`SOURCE_SPLIT_MANIFEST.json` | **直接复用** | 已于 `4120a77e` 运行时核验全部有效、零 NaN/零向量。注意 `>1683` 的剩余 4,830 训练视频无 `faithful_v2 q/I`，本轮仅用已核验的 `train_512 (709)` 与 `heldout_dev`。 |
| **仅作动机引用（不重复跑）** | V3 48 项终态结果（`0b1cf7e5`，233.09h：5 嵌套链、QFES、P6、P7 MSVD、P8A/P8B） | **绝不重跑，仅用于论文第 2 节动机** | 历史诊断结论已完全充分，严禁再追加任何诊断型任务。 |
| **按原计划独立执行** | V4.2 冻结 128 源 Pilot（已授权 4h） | **保持不变，不干预** | 独立验证 $G_T$ vs $G_I$ vs $G_R$ 方差门禁。 |
| **强制废弃（禁止复用）** | `be12c083` / `280a9510` 产生的任何旧版 V5 `U-IDF` 缓存、Gate 0–3 回执或 `VV-ABG` 检查点 | **强制失效，代码级拒载** | 受 `V5-S1`（+6 多余 `▁`）、`V5-S2`（25.3% 2-hop 泄漏）、`V5-S3`（缺 `\n` 与子词分母失真）污染；新协议盐 `v5_validity_fixed_v2_*` 自动拒绝旧缓存。 |
| **跨方法复用 5-beam 字幕** | 修复版 V5 Gate 0 与 `SC-VRR` Gate 0R 的真实 5-beam 解码字幕与 CIDEr | **共享同一批 5-beam 解码结果** | 同一 `(video_id, captions)` 在单串生产 Prompt 下的 5-beam CIDEr 完全一致，可一次解码同时判别 `U-NLL`、`U-IDF(v2)` 与 `U-SMI(v1)`！ |

---

## 二、最小真实字幕质量判别实验漏斗（零冗余，先判别后训练）

**首选核心架构**：**纯检索器 `SC-VRR + EC-MULD`**（零生成器门控、约 `66K–131K` 参数、`<5 ms` 推理延迟）。`IA-VBG`（~162 参数）与 `RLOO-Lite`（2-sample RLOO）严格作为**独立可选补充**，绝不强行并入主线。

### 第一步：零/极低 GPU 成本前置判别（总计 **~0.50h A6000**，仅用 `dev`，绝不碰封存测试集）
1. **验收 0（~0.03h / 2 分钟）**：在修复分支 `118c483f` 上复跑 `vv-abg-compat-check`（含真实 `evcap_external/search.py:beam_search` + `q_abs >= ret_end` 零泄漏 + FP16 相对基线校验），确认 `passed=true`。
2. **判别实验 Gate 1b（~0.10h，无 LLM 解码）**：运行 `uarcap_sc_vrr_cli.py gate1b-patch-residual-probe`，检查冻结空间视觉块 `I: [196, 512]` 的 `UR-MaxSim` 相对全局 `q_v` 是否真实提升 `dev` 集参考内容词召回（阈值 `lift >= +0.02`）；若空间池化过强，则立即切换至 16 帧时序残差 `[16, 512]` 而不浪费训练算力。
3. **判别实验 Gate 0R（~0.35h，64 视频 × 8 扩库竞争候选集 = 512 次 5-beam）**：运行 `uarcap_sc_vrr_cli.py gate0r-proxy-discriminate`，在同一批真实 5-beam PTB CIDEr 上一次横向判别：
   - `Unweighted Contrastive NLL`
   - 修复版 V5 **`U-IDF`（词级链式法则 + `\n`，无 `H_risk`）**
   - 新 **`U-SMI`（`U-IDF - λ H_risk`）**
   - `Raw X-CLIP`
   - **硬门禁裁决**：
     - 最佳代理 $\rho \ge 0.25$ → 进入第二步 `EC-MULD` 蒸馏训练（自动选用 `U-SMI` 与 `U-IDF` 胜出者，并保留两者消融对照）；
     - 全部代理 $\rho < 0.15$ → **果断终止代理蒸馏**，直接启用独立可选的 **`RLOO-Lite`** 对同一 `SC-VRR` 策略进行真指标微调！

### 第二步：统一同候选池、同预算纯检索器主对决（**~5.0–6.5h A6000**，仅在 `dev` 上执行）
运行 `uarcap_sc_vrr_cli.py train-and-eval-unified`，在**完全相同的媒体隔离嵌套链（`10k ⊂ 100k ⊂ 500k ⊂ full_isolated`）、相同的 `train_512` 监督与相同的生产 5-beam 口径**下，一次性横向评测 8 组臂（含修复版 V5 对照）：
1. `orig_xclip_topk`（冻结基线）
2. `qb_norm_hubness`（独立 QB-Norm, CVPR 2022，0 参数）
3. `qb_norm_mmr`（QB-Norm + MMR，0 参数）
4. `equal_param_global_adapter_wres0`（**等参对照**，无视觉残差与序贯重叠）
5. `text_only_setr_wres0`（**无视觉块对照**，仅保留序贯重叠）
6. `v5_sc_vrss_fixed`（修复版 V5 4-条带对照，复用同一 `dev` 5-beam 缓存）
7. `sc_vrr_u_idf`（新 `SC-VRR` + 修复版 `U-IDF`，隔离 `H_risk` 贡献）
8. **`sc_vrr_u_smi`（新主方法 `SC-VRR + EC-MULD`）**

**四支柱统一考核指标（10,000 次源聚类配对 Bootstrap）**：
- 大库 `full_isolated` 绝对分提升（`k=5` $\ge +0.50$、`k=7` $\ge +0.80$ 且 95% CI 严格 $> 0$）；
- 嵌套扩库增益 $\Delta_{\text{exp}} = \text{Score}(\text{full}) - \text{Score}(10\text{k})$；
- **方法扩库贡献差分 $\Delta\Delta(\text{DiD}) = \Delta_{\text{exp}}(M) - \Delta_{\text{exp}}(\text{Orig}) > 0$**；
- **小库保护红线**：$\text{Score}(M, 10\text{k}) \ge \text{Score}(\text{Orig}, 10\text{k}) - 0.15$（严防压低小库伪造扩库收益）。

### 第三步：仅在第二步达标后的可选扩展与一次性封存测试（需二次单独预算审批）
- **可选 `IA-VBG`（~162 参数）**：仅当纯检索器仍残留明显视觉冲突时才开启，强制对比 1 参数 `Uniform-Ret-Bias`（必须领先 $\ge +0.30$）且 Visual-Swap 掉点 $\ge 0.20$；否则彻底放弃生成器侧，保持纯检索器论文简洁性。
- **一次性封存正式测试（`test2690`/`test2990` + 零样本 MSVD `test670` + P6 跨融合即插即用）**：仅在全部方法与超参彻底冻结后执行一次。
