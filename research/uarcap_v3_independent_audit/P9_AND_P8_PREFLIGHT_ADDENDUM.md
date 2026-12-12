# 跨模块契约补查

**P9 拒绝签收。** tools/conditions.py 按 028e8bc TASK_DAG.json 的六个配置分别传入 9e5dc07 两份真实 runner，仅构造命令。P9_CONDITIONS.json 给出每条命令的模型、脚本 SHA 和条件。dag_builder.py:272–280 每项 n_conditions=4，n_eval_samples=2400。eval_adapter.py:1492–1511 各只发 NEU、NEG 两条件，按 600 题计每项 1200 行。六项共 14400 对 7200，是计划和命令间的差，非已有实测缺行。历史 A0、REAL 并未在此入口拼入。必须查清四条件的含义和历史对照身份，不能自行补臂或改分母。新的判断独立于 JSON 格式问题。

server_runner.py:832–867 接受缺失 P5 校准时直接用 .20/.25，门槛只依赖 stage0 与 P2。P9 的池仅含六句 real_bg6，提示与计数器并非 VLM 的最终多模态序列，未传同源 ID。A3 用 QFES 平均效用选完整句前缀。即使修通 I/O，也不能称与 P2 的 Top20 字幕处理等同。

**P8 补充。** server_runner.py:906–952 对未授权 F5 跳过写包但预处理可完成，dag_builder.py:317–326 在下游才等待 P2。当前快照已有 P2 门槛，风险集中于乱序重排或重启。relevance_consensus_control.py:73–99,133–195 默认 default_token_count，runner 两处未传 Vicuna 计数器，内部长度约束是逐句正则统计。后续 F5 才用真实模板。即使代理配平通过也不能据此认定模型输入配平。
