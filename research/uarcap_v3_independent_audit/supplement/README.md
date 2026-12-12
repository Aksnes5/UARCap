# 补充审计复核指南

[报告正文](../SUPPLEMENTARY_AUDIT_ZH.md) 使用 170dfcc 的完整双库 k=7 结果和 3e07336 新增的 MSR F1 k=5。两次回执与上次 78 组基线逐项对比。每个任务只计一次。

## 核对已交付文件

在完整审计分支根目录运行 `python -B research/uarcap_v3_independent_audit/tools/verify_delivery.py --head`。需要原有来源提交的 Git 树以及原报告的工作簿校验依赖。命令检查 SHA256 清单、提交中的文件字节、任务与划分覆盖、输出分组的贡献和、指标误差、图片与报告链接。此步骤不访问服务器，也不运行推理。

## 从原始交付重算

另用短路径独立副本。依照[原重放说明](../REPRODUCE.md)准备 base、ready、extra 和既有审计文件。保留原统计 JSON，脚本将复用其中已核对的 16 项。Python 启用断言，Java 17 放在 PATH，pycocoevalcap 的解包目录含 BLEU、ROUGE、PTB、METEOR 和同义改写数据，版本由[工具摘要](K7_METRIC_PROVENANCE.json)标识。绘图需 Matplotlib 和微软雅黑、Noto Sans CJK SC、SimHei、PingFang SC 中的一种。以下为 PowerShell，在独立副本根目录执行。原始 Git 历史需包含两个快照及冻结源码。

```powershell
$env:PYTHONUTF8 = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$t = 'research/uarcap_v3_independent_audit/tools'
$s = 'research/uarcap_v3_independent_audit/supplement'
$d = '../auditdata'
$pkg = "$d/ptb/pycocoevalcap"
$jar = "$pkg/tokenizer/stanford-corenlp-3.4.1.jar"
$a = '170dfccb4e14be423ea1fe00d3ef41bbd4df4e1b'
$b = '3e07336d67f0b516a265503cd9700bbde65ffecb'
$pat = '^research/uarcap_v3_live_status/.*(?<!\.jpg)(?<!\.png)$'
python -B "$t/get.py" later $a $pat
python -B "$t/get.py" last23 $b $pat
python -B "$t/get.py" inspectrefs 29ec97deb49b3c355c80f11ad2577b68957b7358 '^evcap_external/dataset/msrvtt/(vision_language_tsv|vl_dataloader)\.py$'
python -B "$s/verify_new.py" "$d/later" $a $jar
python -B "$s/verify_new.py" "$d/last23" $b $jar
python -B "$s/paired_followup.py" "$d/later"
python -B "$s/chains_followup.py" "$d/later"
python -B "$s/last_increment.py" $d
python -B "$s/metric_dependence.py" $d $t $pkg
python -B "$s/caption_reuse.py" $d
python -B "$s/overlap_audit.py" $d
python -B "$s/reference_sensitivity.py" "$d/later" "$d/ready" $jar
python -B "$s/p5_external.py" "$d/later"
python -B "$s/frame_probe.py" "$d/inspectrefs"
python -B "$s/effect_plot.py"
```

reference_sensitivity.py 与 p5_external.py 打印 JSON，分别对照 [REFERENCE_SENSITIVITY.json](REFERENCE_SENSITIVITY.json) 和 [P5_EXTRA.json](P5_EXTRA.json)。其他步骤会更新副本内的表或图。字体及绘图版本可影响图片字节，图上数值由 [protocol_update.json](protocol_update.json) 和 [exploratory26.csv](exploratory26.csv) 决定。只在未重写的原始审计副本用 `--head` 验收。

## 如何定位证据

- [首批](snapshot_170dfcc.json)和[末批](snapshot_3e07336.json)的 checks 均以 fe59091 为基准，重叠的 9 项不可相加。[末批新增](late_f1.json)相对首批只多一个任务。
- [协议复算](protocol_update.json)含 3 个划分、2 种重抽次数、每次 21 行。检验族随对照定义改变，报告对扩展口径使用 p_plus_holm29。另见 [26 项探索](exploratory26.csv)、[34 项规模分析](chain_replication.json)和[3 项新增整句分析](late_f1.json)。三个探索集合独立作 Holm 校正，未作全项目统一校正。
- F2 只在数值比较时逐视频取 A、B 两个种子的平均。字幕字符串比较单列 F2A、F2B。所有贡献均为组内差值求和除以 2,690，未变化样本贡献为零。文中的四舍五入只用于显示。
- [输入路径](INPUT_AND_PROTOCOL_NOTES_ZH.md)仅复现合成输入。frame_inventory.py 是供授权环境检查离线副本的独立工具，运行此报告无需生产 TSV。
