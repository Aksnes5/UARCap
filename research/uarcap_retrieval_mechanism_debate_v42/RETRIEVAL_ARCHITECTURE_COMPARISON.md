# 一个学习位置与五种实现边界

**首选只学习 P 最后一层交叉注意力的视觉值投影增量，保留 q 的低秩适配作必要基线。** 选择依据是候选依赖、可冻结计算边界和消融清晰。没有证据证明这个位置一定更强。服务器实际模块、权重和文件状态均标为 **SERVER_ASSET_UNVERIFIED**。

## 三层可核实证据

1. **项目代码。** [文本导出](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/scripts/extract_text_embeddings.py#L80) 为 N×512 FP16 Brief Caption，取 encode_text 的提示前输出。[查询导出](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/scripts/extract_query_features_v2.py#L54) 读取 modelpth/k600_16_16.pth 的 model 字段，调用服务器 models.xclip_all.build_model，T=16、prompts_layers=2、prompts_alpha=0.1、mit_layers=1、text_batch_size=0。视频为 B×16×3×224×224。缓存 B×512 的 q 与 B×196×512 的 I。I 为时间均值。提取异常会打印 FAIL，预分配零行必须筛出，ID 数量相同不够。
2. **项目评分调用。** [server_runner](https://github.com/Aksnes5/UARCap/blob/4a3b38878ce9bd789ecc6e548d101844fec15f96/research/uarcap_query_guided_selection/src/uarcap_qfes/server_runner.py#L399) 调用[分规模打分](https://github.com/Aksnes5/UARCap/blob/4a3b38878ce9bd789ecc6e548d101844fec15f96/research/uarcap_query_guided_selection/src/uarcap_qfes/retrieval_nested_fixed.py#L277)。视频向量归一化，按不同文本、各规模 clip 成员取行。分块 X 为 B×C×512，计算 X+P(X,I)，归一化后与 q 做批内积。该路径在 no_grad 与 autocast 下执行，没有乘上游 forward 的 logit_scale。[静态 FAISS 脚本](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/scripts/build_faiss_index.py#L25) 直接索引归一化静态文本，FlatIP 或 IVF4096 的返回结果不能代替条件检索。
3. **上游参考实现。** 在 Microsoft VideoX 固定提交 1744b21 核对 [xclip.py 106–148](https://github.com/microsoft/VideoX/blob/1744b2159c3d11694f94dab4fcde8660c685e79a/X-CLIP/models/xclip.py#L106)、[prompt.py 10–97](https://github.com/microsoft/VideoX/blob/1744b2159c3d11694f94dab4fcde8660c685e79a/X-CLIP/models/prompt.py#L10)、[cct.py 40–55](https://github.com/microsoft/VideoX/blob/1744b2159c3d11694f94dab4fcde8660c685e79a/X-CLIP/models/cct.py#L40)、[mit.py 54–62](https://github.com/microsoft/VideoX/blob/1744b2159c3d11694f94dab4fcde8660c685e79a/X-CLIP/models/mit.py#L54)。CCT 传递跨帧消息；全局 CLS 经 MIT，局部特征先层归一和投影，再沿时间平均。P 对视觉 patch 作层归一，以归一化文本为注意力查询，视觉为 K 和 V，逐层作残差注意力、MLP，最后乘可学逐维 α。上游 [build_model](https://github.com/microsoft/VideoX/blob/1744b2159c3d11694f94dab4fcde8660c685e79a/X-CLIP/models/xclip.py#L150) 由 state_dict 推断宽度并 strict=False 加载。项目使用 xclip_all.py，有上游签名没有的 text_batch_size。上游 cache_text 还有 eval/no_grad/train 切换，项目自定义评分只调用 prompts_generator。两份实现不能声明字节相同。

**未核实项。** Git 冻结树中未发现实际 xclip_all.py、检查点和服务器训练矩阵。V1 旧探针的文件名与大小只说明历史存在。需实查加载前缀、缺失键、α、实际 heads、参数梯度、I 与 q ID 顺序、静态 E 与 CSV 对齐、文本归并一致性和断点版本。生成侧 Q-Former 的 16×32×768 不能直接代入。缺 I 要重新编码训练视频，缺或错 E 要重新导出文本。无有效映射时不能用零向量补齐。

## 五个训练位置的等预算比较

|位置及例子|能改变什么，不能改变什么|静态 E、扫描与成本|
|---|---|---|
|全局 q，η(q+UVᵀq)|每条视频用一个方向改变所有分数。可转移共性偏差，无法分开相同 z 的文本，多个相反排序约束可能无解|可复用 E。固定 I 和 P 时条件 z 可按查询缓存，改变 q 后仍须全库重打内积。rank 8 为 8192 参数，训练最便宜|
|局部 I，按 patch 做共享 512→8→512 残差|同时改变所有层 K、V，能调整区域引导。已平均的 I 不能恢复原始先后；若改时间池化需要逐帧局部特征|可复用 E，须全库重算 P。两层需保留或重算反向状态。每视频原始局部特征约为均值缓存的 16 倍|
|P 最后层视觉 V 投影，首选|保持注意力的读取位置，按每条候选自己的权重改变读取内容。局部动作线索已存在才有用，不能修复注意力根本没看的区域|可复用 E、前层和最后注意力权重。更新后重算后半段及全库排序；推理可合并低秩增量|
|额外跨模态交互，例如逐候选对多帧 patch 做匹配|更有机会识别同物不同动作、先后与多事件。需要细粒度输入和足量标签|可复用 E，若放在初检要逐候选计算，16 帧未压缩时注意力项约增至 16 倍。只跑短名单会重新受深度限制|
|任务空间，例如 η(Aq)ᵀη(Beᵢ)|能按任务改距离，静态双塔会舍弃当前视频提示交互。若 B 可变，要重新投影库|可读原始 E，未必可复用物理索引。线性无库侧归一时可折回 AᵀB 类双线性打分，常退化成查询适配；非线性或逐行归一需重扫或重建索引|

对于 q，固定 z 后 m 个相对分差属于行向量 (zᵢ−zⱼ) 组成的矩阵的列空间。若两个目标差向量互为相反数，无法同时变正。P 的候选依赖能改变 z，本身也有界。若所有候选的注意力分布相同、I 退化或 α 近零，它未必比 q 有效。若需要真正的先后关系，保留帧序改 I 的信息潜力更大，当前缓存和监督不足以优先选它。

## 所选路径和梯度

依照参考实现，拟核实的模块名为 `prompts_generator.decoder[-1].cross_attn.v_proj`。固定文本、视觉、注意力查询和键、输出映射、MLP、归一化、α 与全局 q。只使 Wᵥ′=Wᵥ+UVᵀ 可学，U,V 各 512×8。一侧随机非零一侧零以保留初值，不能两侧同为零。这里的 V 是低秩因子符号，与注意力值向量分开。

令 Aᵢₕ=softmax(Qᵢₕ Kₕᵀ/√64)，输出为拼接 Aᵢₕ·(I_norm Wᵥ′ᵀ)ₕ 经输出投影和残差 MLP。上游 512 维对应 8 头。对 tᵢ=eᵢ+Pθ、zᵢ=η(tᵢ)、sᵢ=qᵀzᵢ，有 ∂sᵢ/∂tᵢ=(q−sᵢzᵢ)/‖tᵢ‖。梯度经过 α、残差与冻结 MLP 的输入雅可比、输出投影、Aᵢₕ、值增量到 U,V。冻结参数不等于切断激活。不能沿用现有整个评分段 no_grad。可停止到最后层 A 的梯度，后续段须有计算图。推理 eval 与禁梯度是两件事。

全库概率的反向也不能只算入选文本。对每个前缀，∇log pₜ=(∇s选−Σ剩余 pᵢ∇sᵢ)/τ。可先无图分块保存全库标量分数，计算每条目的梯度系数，再按相同权重和精度重放小块，对停止梯度的系数乘 sᵢ 累加反传。不同列表及嵌套链可按行合并系数。只缓存 256 条且丢掉分母梯度会破坏证明。若将来改用抽样分母，必须单列偏差与精确子库校验。

## 48GB 单卡的真实限制

- 每百万条 FP16 E 约 0.95 GiB，FP32 分数约 3.8 MiB。每视频均值 I 约 196 KiB。完整 100 万×8×196 个 FP16 注意力值仅一层每查询约 2.92 GiB，不宜全量逐视频缓存。8192 参数即使含梯度及 Adam 状态也远小于 1 MiB。
- 参考 B=1、C=4096，单层单份注意力约 12.25 MiB，MLP 的 C×2048 FP16 约 16 MiB。不能据此推整网峰值。历史默认 B=8、C=100000 时单份注意力就约 2.34 GiB，训练不得照搬。显存预算先按小块、冻结前层、分段累积和生成分时，目标峰值不超 42 GiB。
- q 的缓存后训练只做矩阵内积和归一；P 路径每次刷新约一趟条件前向加一趟块重放与后段反向，若同时算小库与大库可共用对应行。I 需穿过更多层。全库成本按视频数×去重行数×刷新轮数增长。以两层 512 维、8 头、196 patch 估，单层每文本 Q、输出、MLP 两矩阵及注意力乘加约 2.82M MAC，K/V 可按视频块共享。两层百万行约 5.64T MAC/视频，未计非线性、搬运与反向。未实测 A6000 吞吐，不能给出可信训练小时数。
- 未来先用预算内前 8 源测扫描、分母反传、解码和 I/O，分别报告峰值、p50/p95。若超先导上限，停止并报告，不能无声明切换短名单。上线只允许原有一次全库条件打分与一次完整生成。梯度核对须验证加载键、零增量重放、分块与全量一致、非零可学因子梯度、有限差分和冻结参数不变。未核实前不进入正式实现。
