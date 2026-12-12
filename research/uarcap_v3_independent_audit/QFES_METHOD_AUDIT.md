# 由实现推导的 QFES

以 028e8bc 下 research/uarcap_query_guided_selection/src/uarcap_qfes 为行号基准。qfes_filter.py 与 29ec97d 一致。冻结配置给出 3×3 网格，20% 和 0.65 是 dev 选择后的值。P2_GATE_RESULT.json 中峰值 65.5384，不能将同一开发集上的优势当成外样本收益。

## 删除单位与约束

qfes_filter.py:172–264 对 spaCy 依存树保护根、主宾语、助动、否定、关键论元及相联系的限定、复合和数量等成分。prep/agent/advcl/relcl/acl 等只取连续、不交叠、不触及保护项且不从首词起的子树，其余拼成保护段。短句（不足五词）、无根、无安全片段等保留整句。规则分解 :267 起是离线替身。结构检查没有主体纠错、事实核验或重写功能。即使成功删除 in a laboratory，错误主体 robotic arm 也可以原样保留。整句错误且无合法可删段时尤其明显。

渲染 :160–169,662–665 先拼接再去尾连词和介词，未逐项验证语义。CPU 实调用 F3、规则分解、单句 `the light is on` 得到 `the light is`。短句可在无删除时缩水。应在独立版本验证无操作时字节恒等、保护字串保留率、否定和介词谓语，先查旧输入再决定是否重跑。当前论文仅能称依存规则限制的局部修饰过滤。

## 两路信号

1. :338–417,591–610 的近重复权重为 1/max(1,词集 Jaccard≥0.85 的邻居数,同源数)。同源用 clip 标识去分段后缀，缺 ID 时降级。词 IDF 为 1+log((Σw+1)/(df加权+1))。在 Top20 排除宿主后，0.55 乘权重平均的片段 ROUGE-L（β=1.2），加 0.45 乘内容词的 IDF 覆盖。常用片语可能饱和，多数错误也可高分。宿主由文本到末次位置字典查找，重复串可能排错宿主，未命中为 −1。应保存原索引。
2. :424–500 以同一查询对片段、原句、去片段句打分。直接相似度和整句减去段后句的边际值各在本查询内标准化、裁至 ±3，再各占一半。标准差低于 1e−12 归零，单一候选没有排序自由度。:616–657 重新标准化视觉合成值 V 和共识 S，F5 按 αz(V)+(1−α)z(S) **从低到高删除**，同分按句、段下标。α=0.65 偏视觉。没有按每 token 收益排序。
3. eval_adapter.py:591–681 取同索引视频向量与帧特征，视频与提示条件文本在末维归一化，单查询 [1,1,D] 对 [1,T,D] 转置作 bmm，得到 [1,1,T]。T 是本批文本数，区别于 16 帧。静态路径未发现跨 query 广播。文件同行性、模型 prompt 输出维和驻留特征 SHA 无法本地证明。裸 stem 映射的反例见 P7_P9_ASSET_AUDIT.md。

第一组试探 α 两极仍得相同证据，保留这个未满足预期的测试。再构造 snow 有跨句支持、church 有高视觉分的冲突，切换 α 改变删除结果（COUNTEREXAMPLES.json）。证明存在独立作用空间，不提供作用频率。需按每条视频核算 F4/F5 的删段集合、实际 token、信号方差和秩相关。server_runner.py:616–667 保存改写句、原分数/ID 和部分 utility，公开预测不能逆推出逐段 trace。

## 两个 tokenizer 与模型入口

ac3bd52 修复的适配层在 028e8bc eval_adapter.py:489–548。支持 truncate 的接口原样返回。cut 接口从空串推断 EOT，批量 cut 后逐条以不裁剪方式探测溢出，末位补 EOT。独立 NumPy 接口复现原 TypeError，context 2、7、77 空串、恰好装满、多一位、长中文混批与逐条相同，BOS、末 EOT、零填充及禁止截断路径通过。context=1 可丢 BOS，非长度 RuntimeError 也可被误作溢出。未证明真实 BPE、词表、设备等价。

X-CLIP 取 checkpoint context 并走模型文本编码，无独立 Vicuna mask 输入。生成端 :761–821 等另走 LlamaTokenizer、右 padding、手工拼 BOS 和 prompt embedding，beam 5。wrap 返回的 mask 未完整沿用，单样本减少 padding 风险。需在相同 checkpoint 下逐项对照 token ID、BOS/EOT 位置、有效 mask、截断前后长度、嵌入余弦、Top 排名与最终输出。未发现直接混用词表。未从本次 CPU 替身推断 GPU 等价。
