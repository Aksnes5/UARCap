# 独立测试结果与七项补丁验收

Windows，Python 3.11.9、NumPy 2.3.5、pytest 9.1.1。记录见 INDEPENDENT_TEST_RESULTS.json（本地日志摘要及哈希）、COUNTEREXAMPLES.json、TORCH_CPU_CHECK.json、DELIVERY_CHECK.json、DAG_CROSSCHECK.json。相同测试跨分支不相加。

|代码|独立结果|实际边界|
|---|---|---|
|29ec97d|30 过|基线回归|
|028e8bc|60 过、3 跳|无 Torch 时模块整体跳过，另两项 fcntl|
|f546e0b / 03d2986|各 5 过|工具及候选，含真实案例函数测试|
|1df47f0|43 过、6 失败|三项低于 50GB 磁盘条件，一项 fcntl，一项 /proc，一项旧 adapter 缺标记，最后一项是分支组合问题|
|ac3bd52|30 过、1 收集错误|原测试直接 import torch。补装后 30 过、17 跳|
|4b564d0|64 过、3 跳|相对 readiness 只增 4 个回归|

独立复现了 60+5+5=70 和 3 跳。早期子树不全、导入根和长路径问题补齐真实 fixture 后重跑，未删除失败断言。另建隔离 PyTorch 2.8.0+cpu 目录，等待完整安装后设置 UARCAP_V3_REPO（否则收集期硬读 Ubuntu 路径）。028e8bc 为 60 过 19 跳，4b564d0 为 64 过 19 跳。模块级 skip 展开为 17 项缺真实 X-CLIP 代码、运行资产或权重，另两项 fcntl。没有把下载中的临时错误计为源码缺陷。各次最终日志摘要和早期失败类别均保留。

## 哪些断言有区分力

|修复|实证与反证|判断|
|---|---|---|
|A01|test_work_package_a_regressions.py:51–79 验 FULL 从无到有。独立比较 live 与冻结全部依赖，零边变化。MSR 和 FULL 可等 P2，100K 缺 dag_builder.py:192 的 P3 生产者。早到时返回 BLOCKED_BY_ASSET，dag_orchestrator.py:224 不按普通工程错误重试。存在旧包时又跳过物化|部分|
|A02|:85 仅查集合成员。调度器加四类 CUDA 准备。冻结八项估时为 0 的反例在 live 均已重估。P9 父子锁、长单条心跳需 Linux 测试|部分|
|A03|:93–109 验不同路径重名隔离，独立发现重复主键和外库误命中|部分|
|A05a|:115–130 实测打包，但 push 关闭。METRICS_VIDHALLUC 可写读，未验真实跨模块跑通、条件完整与 GT 来源|仅传输|
|A05b|:167–168 正常 dev 能选 k3，缺 dev 和旧历史两种反例均失败。CONF4 展开有原文，5–7 有范围歧义，阶段 Holm 不满足最终要求|不通过确认性验收|
|A06|:173–186 模拟可达 30/30。独立 PyTorch 默认 CPU、NumPy、Python 三流恢复，另建 generator 未恢复，坏摘要未拒绝。未通过真实续跑|仅候选|
|A07|:193 起用只含两行参数声明的假脚本识别 CLI。实测历史真脚本解析、C5、题键、错误 GT、重复行反例失败。新 SHA 是精确值，仍未锁整树|不通过端到端验收|

test_p2_tokenizer_compat.py:342–352 查源码字串，不能证明模型真实调用。test_watchdog_recovery.py 的分支逻辑有用，进程和真实文件锁另测。独立 tools/counterexamples.py 的 42 项检查有 18 满足、24 未满足，退出码 1 有意保留。未满足项包含探针设计局限（第一组 α 两极相同）、冻结而非 live 的估时条件、同一根因的不同表现，禁止等同为 24 个真实事故。补充工具以 CPU 张量对 618 条合成输入逐 ID 核对，测试本地无远端仓库的失败队列，并用 600 道真实题和四份历史预测验证接口。实证区别于存在性、字符串和单纯 mock。

## 复核步骤

见 REPRODUCE.md。统计与正式资产的审计只在本地快照运行，旧成果保留。没有将模拟通过写成 GPU 验收。
