# 检索资产、分数量纲和开发门槛

核查范围是 Git 固定代码、结果包、U0 资产登记和本地复算快照。没有登录服务器。下文把实现契约、曾经存在的文件与现在可调用的资产分列。**可以设计只改查询的实验，尚不具备宣称原 ANN 无损复用的证据。**

## 实际链路

|部件|可核验的依据|仍需核实|
|---|---|---|
|外库|[extract_text_embeddings.py 37–123](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/scripts/extract_text_embeddings.py#L37) 用 X-CLIP k600_16_16.pth 的 encode_text 编码 VideoUFO Brief Caption。合并矩阵为 N×512 FP16，保存于提示残差之前，manifest 设计含 checkpoint SHA|没有拿到矩阵、实存清单或 CSV 行哈希。百万级检索主体是文本行，不能拿 [外部视频特征](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/scripts/extract_xclip_video_features.py) 替换|
|查询|[extract_query_features_v2.py 26–80](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/scripts/extract_query_features_v2.py#L26) 可独立调用 encode_video。16 个分段中心帧、最近邻 resize、224 裁剪和固定归一化。全局 q 为 512，局部输出沿时间均值 I 为 196×512，分别存 FP16 并保存 ID|[V1 探针](https://github.com/Aksnes5/UARCap/blob/d93b5e4a2a9de95c34404f462f07d2534ec92a25/research/uarcap_next_method_results/results_delivery_20261214/SERVER_ASSET_PROBE_RESULT.json) 记录训练 split1683 的 video 文件 1,723,520 B，与 1683×512×2+128 一致。未直接读取头、逐行 ID 或同批 imgfeat。不能把 test/val 缓存当训练缓存|
|正式分规模计算|[server_runner.py 399](https://github.com/Aksnes5/UARCap/blob/4a3b38878ce9bd789ecc6e548d101844fec15f96/research/uarcap_query_guided_selection/src/uarcap_qfes/server_runner.py#L399) 和 [retrieval_nested_fixed.py 277 起](https://github.com/Aksnes5/UARCap/blob/4a3b38878ce9bd789ecc6e548d101844fec15f96/research/uarcap_query_guided_selection/src/uarcap_qfes/retrieval_nested_fixed.py#L277) 读取分规模成员、去重文本，核对重复行向量，分块评分再按成员掩码分别 topk，默认 20。另见[原链](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/research/original_paper_faithful_baseline/scripts/retrieve_nested.py#L47)|历史成绩支持曾执行规模比较。10K、100K、500K、FULL 的当前可读清单、当时每个向量和独立索引均没随成绩交付。逻辑子集不要求四份物理索引|
|静态检索|[build_faiss_index.py 14–67](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/scripts/build_faiss_index.py#L14) 对原始文本行转 FP32 并 L2 归一，写 FlatIP 与 IVFFlat 4096，search(xq,20)。200 条抽自库内的文本查询对照 Flat|脚本没有证明索引今天存在、已加载、训练视频召回率或条件打分等价。Flat 是精确内积，IVF 才是近似路径。重复文本占位和跨规模过滤也不同|
|生成缓存|[evcap_bridge.py](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/research/uarcap_next_method/src/uarcap_next/common/evcap_bridge.py) 的 Q-Former 每视频 16×32×768，后接位置、视频 Q-Former 和 llama_proj|没有到 512 维 X-CLIP 空间的已验证映射。可复用生成缓存须匹配帧、权重、模式、提示和解码哈希，不能用 reshape 代替检索查询|
|训练监督|[U0 资产登记](https://github.com/Aksnes5/UARCap/blob/e3173ec2752f9f7c73b83aa7a92f2bab9029dadc/research/uarcap_u0_evidence_recovery_20261215/U0_ASSET_REGISTRY.json) 两份训练 Top20 JSON 各 1683 键，base 6513 键，U1 可对齐 709 视频。扩档没有新增动作|恢复包提供候选文本、ID、分数和结果，未提供所有候选向量或深名次。可按 CSV 行号取 E 并重算条件向量，缺列或错版本则须重抽特征|

令 η 为 L2 归一，eᵢ 为静态文本，Iᵥ 是视频局部表示。正式评分为 **sᵥᵢ=η(qᵥ)ᵀη(eᵢ+P(eᵢ,Iᵥ))**。Q 先 float 归一再转 half，文本加提示后 float 归一，autocast 下 bmm。打分依赖视频，固定 I 改 q 时不必更新 E，也不必训练 P。换视频时文本的最终方向仍会变化。静态搜索计算 η(q)ᵀη(eᵢ)，除非证明排序一致，否则取它的短名单后再补打分可能永远见不到目标。全库分块的主要开销已付，保留 256 名比保留 64 名可能只多一点归并和后处理，必须实测。

若 E 和 I 可用，先缓存少量训练候选的条件向量，训练只回传查询头，再在完整掩码上刷新竞争项。每百万条 E 约 0.95 GiB，FP32 Flat 原始向量约 1.91 GiB，1683 个 I 约 322 MiB。8×100000×512 的单个 FP16 中间量约 0.76 GiB，未计注意力、模型和工作区。单 A6000 48GB 应把检索与生成分时，小块实测峰值，不能用矩阵大小保证整机可行。缺 I 时重跑训练视频编码，缺 E 或模型版本变动则重建库向量及所需静态索引，主方案无需新建 ANN。未核到权重与库映射前禁止给出上线时延承诺。

## 量纲溯源能走到哪一步

1. [训练资产入口](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/research/uarcap_next_method/scripts/build_missing_next_method_assets.py#L76) 只传文件路径、ID 和来源表。[asset_builders.py 239 起](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/research/uarcap_next_method/src/uarcap_next/common/asset_builders.py#L239) 命中直接复用，缺向量时返回 BLOCKED。只有提供两侧向量才运行另一条静态归一内积并四舍五入至六位。这个分支无法解释 M 大于 9，也不符合 F 全部分数的精度。未在所审冻结树中定位这两份训练 JSON 首次写入的等价命令。
2. [外库脚本](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/scripts/make_external_retrieval_v2.py#L76) 与 [同域验证脚本](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/scripts/make_indomain_retrieval_val.py#L84) 都有提示残差后归一化内积，后者为验证路径。 [精确检查](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/scripts/retrieval_exact.py#L2) 解释为何库内排序可省略正 logit_scale。这提供温度假说的来源，未证明历史训练 M 确实乘了 100。
3. [新复算](RECHECK.json) 发现 M 共 13778 项，9.1226–37.7144，只有 1 项可被 FP16 精确表示。F 共 14180 项，0.09949–0.38574，全部可被 FP16 精确表示。两侧各自排序逆序数均为零。回查 2441 项动作，visual_sim 与池分数误差均低于 1e−5。可排除 M 为未经缩放的单位余弦，不能区分原始点积、归一后温度、不同模型或其他存储转换。也不能证明 M 与 F 在本轮运行时一侧重算另一侧复用。
4. [候选代码](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/research/uarcap_next_method/src/uarcap_next/method_b_edes/candidates.py#L116) 排除来源和重复，平衡截取，再按候选与槽位算预算。[特征](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/research/uarcap_next_method/src/uarcap_next/method_b_edes/utility_learner.py#L108) 在缺 base 分时以 0.3 填充，U1 可见原分及对槽和均值差。[V2](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/research/uarcap_next_method_v2/src/uarcap_v2/route_u_gen_utility/gen_utility.py#L103) 的 0.6×sim+0.4×novelty 不可能抵消最小库间差，尾项同窗添加的常量也不改变次序。不能据此推断已训练模型实际把分数当来源特征的权重。

在双边已有生成的 334 视频内，强制从日志择一，平局按名次、槽、库字母顺序。原始分、M÷100、两池统一名次分位分别选 F 为 0、167、121 条，平均相对 keep 为 −0.004、−0.326、−0.833。第三种有 46 个跨库并列。名次法按原始 20 位次，未对删除后重编号。**改变曝光未自动增加效用。** 这是条件日志回放，不能用来选最优缩放或评价一次重新检索。

## 先验收再训练

按两库、分数分位、重复和边界抽相同视频行。核对训练池原写入端、编码器与 tokenizer 哈希、q/I 对齐、范数和精度。在同一行重算原点积、归一余弦、条件余弦和读取真实温度后的 logits。用互斥来源检查误差、斜率、截距和排名，按实际舍入容差验收。若仅常量可逆，统一去温度再验收。范数误差须重归一和重排。错空间须统一重编码。无法溯源则统一重建并把旧池只作历史对照。截断 Top20 的 Min-Max、Z-score 和分位都不能恢复全库概率。另列库内经验分位、RRF、固定混合及统一重打分作为修复基线。

原始每句平均 M 9.23、F 14.10 个空格词。两边平衡后各 10337 项，[完整提示预算](https://github.com/Aksnes5/UARCap/blob/721cd5ac943dd047f5c77bf642afdedcb7b64fe5/research/uarcap_next_method/src/uarcap_next/common/token_budget.py#L200) 非增后合法槽组合分别为 11851 和 2049。词数不等于 tokenizer 长度，差额还受槽和去重影响。先固定完整句、五槽、顺序与模板，按最终序列精确 token 分层匹配，给两侧同数抽取机会，无匹配保留并报告缺口。禁用语义截断、事后换槽和用 padding 冒充等信息。分开报告部署自然长度与等长子试验。若修复即获益，按工程基线计，所有学习方法重新与它比较。
