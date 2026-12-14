# CPU 复算说明

工作目录为本分支仓库根。建议使用独立副本，因为脚本覆盖本目录同名统计表。禁止用 python -O，断言承担哈希和顺序检查。实测 Python 3.11.9、NumPy 2.3.5、Pillow 12.3、JDK 17。无需模型、GPU、SSH 或生产配置。Git 需要访问已有授权仓库，允许按对象抓取时才运行 get.py 和 collect.py。下载结果全部放在仓库同级的 auditdata，不提交。

## 1　固定输入

按 [provenance](RESEARCH_BRANCH_PROVENANCE.json) 中完整 SHA 确保本地有对象，以下简写须在本地唯一。依赖的 tools 由本分支父提交 94fbe3fb2f075d14d7c27e2009c77abc318a9b4b 提供。普通完整 clone 已有对应可达对象。部分克隆需先抓取这些提交及相应 blob。

```powershell
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$t='research/uarcap_v3_independent_audit/tools'
$r='research/uarcap_next_research_feasibility_20261214'
python -B "$t/get.py" live14 bb1ab76 '^research/uarcap_v3_live_status/'
python -B "$t/get.py" ready 028e8bc '^(dev300_queries.txt|manifests/(clips_full|msrvtt_test2990|msrvtt_untouched2690).tsv)$'
python -B "$t/get.py" prod14 5b72050 '^audit_deliveries/audit_bundle_20261213T095451Z/'
python -B "$t/get.py" off14 4cc1b70 '^research/uarcap_v3_(offline_development|zero_token_server_audit)/'
python -B "$t/get.py" tool14 d7c24c2 '^research/uarcap_v3_analysis_toolkit/'
python -B "$t/get.py" next14 7254445 '^research/uarcap_v3_next_research/'
git cat-file -e bb1ab76:external/external_test_top20.json
```

Stanford CoreNLP 3.4.1 分词 jar 来自 pycocoevalcap，置于 ../auditdata/ptb/pycocoevalcap/tokenizer/stanford-corenlp-3.4.1.jar。replay.py 校验预期 SHA256。Java 在 PATH。将[公开测试元数据压缩包](https://huggingface.co/datasets/AlexZigma/msr-vtt/resolve/main/data/test_videodatainfo.json.zip)按许可放到 ../auditdata/public14.zip。包 SHA 见 CLUSTER_AND_LEXICAL.json，解压 JSON 的 SHA 为 1d09999f3d32311063889e8a5f351988a116d58b9dc3c1ed5a5ce90a4ff8d95d。若无法确认，不执行来源归组与代理分析。

## 2　重放及统计

```powershell
foreach ($s in 'replay','bounds','sources','proxy','crosscheck','eligibility','slot_audit','power_groups') {
    python -B "$r/$s.py"
    if ($LASTEXITCODE -ne 0) { throw $s }
}
```

- replay 检查 public_artifacts 的 SHA、键、顺序与参考，逐条重算 CIDEr。应有 108 个任务、324 个划分结果，误差小于 1e−7。各划分独立 IDF。三划分重叠，不可将 324 当作独立实验。
- bounds 计算 56 组组合、36 行无参考策略、10 格 F5 减 F2A，以及多种配对对照。公开分数按 100 倍，主表中的开发最佳在两主库四档原句内选择。按视频 10,000 次、种子 42，保留固定逐视频 IDF。JSON 的 partial_cluster_gain 字段为早期名称，目前用全量 URL 的 2,000 次附加检查。sources、crosscheck 做 10,000 次按源聚类重抽，主要区间以报告指明的表为准。重复抽同一源时保留它的全部视频。单格 p 为双侧尾比例加一修正，十格 Holm。没有以这些检验替代原冻结协议。
- sources 读取历史档案、完整真实参考和来源、40 例重排与图像。proxy 仅在旧 FULL 档案上做开发集最小二乘诊断，无预测模型交付。crosscheck 校验三个交付目录及样例子清单，计算金额加权切换要求与同候选差。
- eligibility 按公共首尾移除后的词跨度给局部上界。slot_audit 穷举单槽机会，未实现新排序算法。power_groups 给出功效近似和事后预算层。由于浮点库、同分边界、文本换行及 Excel 封装的差异，应比对数值和表维度，不能把字节差异直接解释为科学差异。

## 3　复核输入覆盖及文献

独立运行 inventory.py 之前将 RESEARCH_BRANCH_PROVENANCE.json 的 heads 映射逐项写成 “提交哈希、Tab、refs/heads/分支名” 到 ../auditdata/heads14.txt。首次使用 git ls-remote --heads origin，后续重查不覆盖冻结清单。先 inventory，再按需 collect，再 inventory。collect 使用 Git 从 origin 获取选中的缺失研究对象，不用于正式结果生成。全量 clone、部分 clone 的现有缓存不同，可使 inspection 和 MANIFEST_READS 的顺序不同。固定输入时应核对 71 个树、4,617 个对象及 139,355 行。028e8bc 仅用于历史清单，未单列为第 23 个用户指定提交。

文献由原文、出版页与摘要分层人工整理，检索入口、访问目标和日期见 LITERATURE_SEARCH_LOG.json。CSV 与 BibTeX 按同一顺序。工作簿内容源为 RANK_INPUTS.json 和 LITERATURE_DATABASE.csv。具有 @oai/artifact-tool 的 Node 环境从仓库根运行 matrices.mjs，导出位于 ../auditdata/outputs/feasibility14。Python lxml 运行 workbook_links.py 加入出版链接并验证公式缓存。最终另用工作簿工具设置字体、垂直对齐与打印布局，检查通过。Windows 下跳过仅 Unix 支持的临时文件权限复制。核验使用导出预览、XML 和公式检查，未用桌面 Excel 实机试印。没有这些工具时直接使用 CSV 和分项 JSON 复算加权均值，保留两位小数再按降序并列排名。

## 4　校验交付

在重新生成文件之前先运行 `python -B research/uarcap_next_research_feasibility_20261214/verify_delivery.py`，其 SHA256 验证面向本次交付，清单不含自身。重新生成的结果需另作数值比较。仅核对交付包不需要外部数据。
