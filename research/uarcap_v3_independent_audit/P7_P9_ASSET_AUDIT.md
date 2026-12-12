# 跨数据集与跨模型资产验收

依据 ASSET_EVIDENCE.json、tools/assets.py 和 COUNTEREXAMPLES.json。代码行号取 028e8bc，历史问答入口取 9e5dc07 的 research/uarcap_q2_experiments/v3_clean/scripts。当前两个阶段均未达到端到端准入条件。

## P7

29ec97d reports/msvd_checkpoint_split_audit.md 的历史分割为 1200/100/670。独立从 evcap_external/outputs/eval_msvd_D3 的真实历史预测（SHA256 7e5ffd63…6400ee）重建 670 个唯一 stem，522 个来源，27,763 条参考，零空参考。与 Windows 副本的清单、参考及 028e8bc 已提交 stem 相符。对 FULL 源 ID 交集为 0。历史预测内嵌参考只能证明该次运行使用的版本。原始发布版本、视频解码、train/val 源级交叉、原库/外库 Top20 实物、X-CLIP 行序和 checkpoint 均未获独立认证。

* eval_adapter.py:552–588、server_runner.py:162–190 的完整路径和裸 stem 对应可用，两个路径同 stem 时别名被抑制。重复主键取末行，other/v.mp4 可错误命中 v。参考别名也可能合并。应先限定数据集，再强制规范化后一对一、行号和有序 SHA。
* fusion_and_cross_dataset.py:234–256 接受 wrong_msvd.pt 和 k=3，文件名不认证权重。server_runner.py:759–822 使用冻结参数，但缺 pool_clip_ids，会使同源降权失效。域内分数需确认是质量值还是原相似度。特征键缺失时有路径跳过写入却以 scorer 非空表示 ready。:1009–1026 从资产推导预期样本，未独立锁死 670。eval_adapter.py:1342–1414 复用 MSR 加载逻辑配 MSVD YAML，需验证 16 帧、ID、引用、评分脚本和原库权重的真实兼容性。
* SP09 可证明历史资产线索。D3 可作来源核对，未取得当前配置等价证明，不复用为本轮正式对照。P6 另有风险，eval_adapter.py:1074–1115 用零占位测不变性，不能证明真实视觉分支等价。:1368–1386 的运行指纹需覆盖视觉分数和特征目录内容。

## P9 历史问题和答案

a47c251 的 EREAL_DIRECTION_D_600_MANIFEST.jsonl 实测 SHA256 为 `f9bb0a7b0a97e512fbdbe7f6c328a4477a939aff25f93b060222ac943c3ea720`。600 个题 ID、598 段、554 来源。逐题从原选项和排列重构 presented_choices 与正确字母，451 题字母改变，六条原始背景均齐。Windows 的 ach_mcq_shared600.json、clip 清单、源文件相同，两个生成包装文件字节有差异，未把包装文件当不可变源。外部官方原题库与帧尚未独立获取。

|原始预测来源|模型|行数|TOP7 中性 / 负向答对数，每格 600|
|---|---|---:|---|
|4037461 E-Real|Mistral|3600|517 / 496|
|同上|Qwen|3600|570 / 559|
|a47c251 Direction D|Mistral|4800|COH 514 / 472，DISP 518 / 468|
|同上|Qwen|4800|COH 576 / 552，DISP 576 / 547|

共 16,800 行。按冻结题号、选项、重排答案与条件核查，零重复、零映射不符、零无效。与新评分器在这些干净行上的计数相同。两份 manifest SHA 不同，E-Real 条件为 S1 和 R6，四份均无名为 A0 的条件。不能直接宣称已有 A0，须对照真正输入，含 cue、有无证据、排列和提示模板。Direction D 交换干预不能代替 REAL。模型字段为 RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8 与 Qwen/Qwen3.5-9B，16 帧，历史 clean 代码 temperature=0、top_p=1。版本号未绑定权重、解码器或帧文件哈希。

## 从恢复到执行的断点

1. P9_VIDHALLUC_ASSET_RECOVERY_REPORT.md:9–18 所说七处为路径建议。configs/server_paths.json 仍用旧 vllm_modern 解释器、两个 eval_* 脚本和两处旧模型目录。其余两处是要生成的 GT 与 base manifest，不能靠换路径修复格式。原历史环境 frozen200、两种 run_vidhalluc_mcq_*_clean.py、Mistral FP8 与本地 Qwen 9B 都须核版本、可读性，另核实际视频根。deploy_ops/server_preflight.py:66–89 只测存在。
2. recover_shared600.py:183–210 题键为 item_id，特征键为 query_clip。fusion_and_cross_dataset.py:268–276 → server_runner.py:849 把题号送给视频查找器。实测命中 **0/600**，按 query_clip 为 **600/600**。须显式维护多题到 clip 的表。
3. server_runner.py:1030–1041 → eval_adapter.py:1492–1511 已给两模型分设参数、NEU/NEG、out-dir，Qwen 特别给空 quantization。历史 Mistral:213–232、Qwen:194–213 读取逐行条件 JSONL。当前传多行包装 JSON，实测 JSONDecodeError。recover_shared600.py:344–396 导出函数未接入。用原六句作恒等回放，经导出再与恢复 GT 做旧 audit_vidhalluc_leakage_gate.py:88–95,214–220 的 C5 校验，600 条全失败（嵌套官方结构与 items 结构不同）。无 GT 的 PASS 明确跳过核对。禁止以跳过通过。恢复脚本 :285–330 只核问题和原字母，改选项仍通过，命令入口未以核对失败强制非零退出。
4. extract_vidhalluc_xclip_features.py:42–95 以集合验 ID，倒序和全零帧向量可过；:143–220 16 帧、224 方形、读失败补帧，encode_image、view、mit 的 [N,16,512] 假设未实测。独立脚本未取得全局锁。先核同序、单位范数、非零率、实际帧、共享 clip、SHA 和读失败处置。所谓 3 秒、3 分钟没有生产实测依据。
5. 父调度器持锁时，历史子进程还会取同锁，详见 WATCHDOG_DEPLOYMENT_AUDIT.md。eval_adapter.py:416–455 信任行内 correct_presented_letter，高于独立 GT。构造真 A、预测 B 且自填 B、未知题、重复行均可得 100%。无效预测在有效 GT 下记错，这一点正确。:1571–1596 允许文件存在即复用，不验证每条件完整 600 题、模型、证据 SHA。输出 METRICS_VIDHALLUC.json 已能读写打包，尚无可信的跨臂配对推断。

P9 仅能衡量冻结选项条件下的问答准确率。按题直接视为 600 个独立视频会低估同源风险，未来统计须预先处理重复来源。问答正确率不能替代自由字幕事实正确率。
