# 数据隔离、原论文基线与检索公平性

## 已核实的控制条件

29ec97d 的 configs/protocol_v3_config.json:8–23、research/original_paper_faithful_baseline/scripts/run_textonly_v2.sh 和 eval_textonly_original.py 与 eval_adapter.py:688–910、1122–1318 对照。脚本实参覆盖 argparse 的 32 帧默认值。查询视频仍从 16 帧、224、加载视觉特征路径进入 encode_img。外部只传证据文本的 no_txtQFormer_smallcap_quality，bs=1，beam=5，Vicuna-7b-v1.3，seed 42；没有 P6 的外部 video_proj。训练 k7 权重和 prompt 在运行回执中可追踪，73 份 checkpoint SHA 一致，未用 72.20 的 Fusion 当 Text-only。70.75 是文献参照，70.792 是早期 harness，不能替代当前重跑。实际 no_txtQFormer 模型本体及权重不在交付树，SP01 的载入记录和 AST SHA 2ce5757f…不足以证明所有内部张量相同。strict=False 的 1112 个缺键每组都相同，仅展示前 20 个视觉编码器键，需完整白名单，不能推断全部遗漏都是冻结权重。

## 检索

* retrieval_nested_fixed.py:295–415 按 VideoUFO 唯一 brief 聚合，多 clip 同文先验证特征等价，再将 clip_ids 限定于当前规模。Q 归一、FP16，文本加按视频条件生成的 prompt，归一后批量内积，分块取 Top‑20。SP03 抽查 5000 组，1418 多 clip 组。未读取真实 X-CLIP 权重、视频及特征库，帧抽样、向量行序、训练版本及同分排序稳定性均需服务器回放。
* reranking.py:135–169,172–196,222–251 使用 spaCy 名词短语和 tokenizer 分段。Original 以拼回的候选对每个字幕的片段算 ROUGE-L，β=1.2，含自身，按平均质量降序，平分按原序，送入整句。D 用整句间去自身 F1，CF 用原相似度。server_runner.py:481–499 对 VideoUFO 从同一原始表建三排序，MSR Original 用现成文件，D/CF 从原始 sims 建，未见对 Original 再排的链路。SP04 仅 50/50，SP05 只报原库 9503 键无缺失。一个库预制、另一个库重新构建，须核对相同分段器版本和全部查询的 caption ↔ clip 映射。
* 每个库×排序的 k=1/3/5/7 共用相同 ext SHA，40 例×两库的 raw 和 rerank 字幕多重集、四个前缀与 320 个预测/指标/参考逐条一致。旧 external_test_top20.json 在这 40 例里只有 6 个与当前 VideoUFO 完全同序，不能当全量正式证据。当前实际 prompt token ID 没有交付，不能排除截断或内部查错索引。
* 两库检索分数在所选案例中的中位数为 27.1654、0.2753。库内排序和归一后视觉分数不要求原分值同量纲。但 server_runner.py:193–201,710–735 原样传值，adaptive_budget.py:43–63,95–125 共用 FULL 校准的绝对阈值，.19 与 19 的七项输入令 A1 分别选 0 与 7。P8A 的固定系数也改变惩罚相对强度。属于跨库阈值迁移问题，不是直接把两个原库分数拼表比较。要依实际资产核算触发率，不能把所有下降归为规模。

## 嵌套与污染

tools/chains.py 验证 10k→50k→100k→250k→500k→1,091,712 集合全嵌套，按 1289 个 topic 重建四个种子，使用源轮转与最大余数分配。10k 两两重叠 136–198，100k 为 17,612–18,053，500k 为 335,731–336,400。独立种子并不提供独立的测试视频或互斥训练库。CHAIN_OVERLAP.json 是按完整 TSV 重建，未验远端 B–E 实物哈希。冻结 Top‑20 还会因扩库而替换，规模间并非证据前缀嵌套。

reports/audit_contamination.md 称按 YouTube ID 比对三划分均零。实核 40 例没有 MSR test 候选、没有相同 VideoUFO 来源。历史 10k 的跨规模 clip 附带问题可由原测试复现，阶段预检该项为 NOT_RUN，不能据此确认服务器每个规模完全修复。MSVD 的 522 个来源与 FULL 清单交集为零。原始完整 MSR URL、训练字幕、感知指纹及近重复检验不可得，仍须检查重传视频、同源时间窗与 GT 逐字重复。未见正式选择函数使用 test GT。字幕预测文件含参考是评估设计，推理循环只把它们写回结果。

dev300、test2690 的并集恰为 test2990、交集为空。冻结前的公开诊断、历史 E/F 与 Direction D 以及 test2690 案例观察削弱新假设的独立性。对事先冻结的 QFES 可报告未用于本轮调参的验证，对 G1–G3 与词面机制仅作探索。历史 MSVD 也已观察，跨域迁移不能自动获得全新盲测身份。
