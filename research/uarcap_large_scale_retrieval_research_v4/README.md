# UARCap V4 · 大规模外库研究主线

建议依次阅读[通俗主线](RESEARCH_MAINLINE_ZH.md)、[唯一推荐与退出条件](FINAL_METHOD_SELECTION_ZH.md)和[U0 新证据](U0_INDEPENDENT_REANALYSIS.md)。本目录是科研审查和设计，未训练、未部署、未下发开发任务。

|问题|入口|
|---|---|
|怎样区分规模与域？|[数学定义](SCIENTIFIC_PROBLEM_FORMULATION.md) · [八环节审查](LARGE_DATABASE_BOTTLENECK_ANALYSIS.md) · [三链配对复算](SCALE_REPLAY.csv)|
|哪个环节可以创新？|[文献查新](TARGETED_LITERATURE_REVIEW.md) · [三条方法与旧解码复议](METHOD_CANDIDATES_V4.md)|
|什么证据可以支撑论文？|[统计协议](LARGE_SCALE_VALIDATION_PROTOCOL.json) · [论文叙事](PAPER_STORYLINE_AND_CONTRIBUTIONS.md)|
|如何核验？|[来源和逐项代码行](SOURCE_PROVENANCE.json) · [储备分支](RESERVE_STATUS.md) · [校验和](SHA256SUMS.txt)|

## CPU 复算

环境为 Python 3.11、NumPy 2.3.5。使用独立复核副本，脚本会重写本目录的衍生表。Git 仓库同级的 auditdata 为只读输入位置。取 SOURCE_PROVENANCE.json 中输入组 u015、fix1、res1、live15 的 Git 原始文件，分别放入 auditdata/组名/仓库原路径。fix1 需保留包结构。可在仓库根用已有 [get.py](../uarcap_v3_independent_audit/tools/get.py) 提取，例如 `python -B research/uarcap_v3_independent_audit/tools/get.py u015 e3173ec "^research/uarcap_u0_evidence_recovery_20261215/"`。使用完整哈希可避免短号歧义。另按来源表 metadata 下载公开标注到 auditdata，训练只取指定 entry 字节为 trainval15.json，测试保留 public14.zip。

在本目录依次运行 `python -B u0_recheck.py`、`python -B matched_checks.py`、`python -B slot_checks.py`、`python -B scale_recheck.py`。第一个脚本在导入统计函数前禁用 torch。其余仅访问文件、NumPy 和标准库。全部抽样统计按来源，数值未四舍五入的结果在 CSV/JSON。表头中的 F 是 VideoUFO FULL，M 是 MSR 原库，Fpos 是含 keep 的非负上限。精确输出按去首尾空白后的文本定义，未保存 token 轨迹。所有历史统计均为探索性质。

本目录不打包原始字幕、缓存或模型。SHA256SUMS.txt 为除自身外本目录全部文件的 Git 字节校验和。
