# CPU 复核说明

使用 Git、Python 3.11.9、NumPy 2.3.5。由仓库根运行，禁用字节码写入。脚本只写本目录衍生表，建议在独立复核副本执行。不要把输入快照、原始字幕、媒体和模型提交至本目录。

1. 固定[来源表](SOURCE_PROVENANCE.json)中的提交。要求可访问该 GitHub 仓库和对应历史对象。快照目录为仓库的同级 auditdata，结构为 auditdata/快照键/仓库内路径。使用本分支已有的 [get.py](../uarcap_v3_independent_audit/tools/get.py) 按下面示例通过 Git blob 构建。若部分克隆不支持按需取件，使用可访问这些历史对象的完整克隆。原远端头按当时记录还原，不能用今天的新头替代。
2. 取[公开镜像](https://huggingface.co/datasets/AlexZigma/msr-vtt/tree/main/data)中来源表 metadata 指定的两份标注。训练 ZIP 只需该 entry 原字节，保存为 auditdata/trainval15.json，另一 ZIP 存为 auditdata/public14.zip。先核对 SHA256，禁止对文件重新排版。无需视频下载、模型加载或服务器。
3. 在仓库根执行以下 Python。前半段用于准备输入，联网仅为获取 Git 对象，已备好可跳过。最后一项 provenance.py 还需本地保留相应远端跟踪分支。若之后分支包含关系发生变化，先比较 commit、文件路径和 blob，不能用新的分支列表改写当时结论。

```python
from pathlib import Path
import sys, json, subprocess, hashlib
sys.path.insert(0, "research/uarcap_v3_independent_audit/tools")
from get import get
r = Path("research/uarcap_global_scientific_review_20261215")
d = Path("../auditdata")
d.mkdir(exist_ok=True)
src = json.loads((r/"SOURCE_PROVENANCE.json").read_bytes())
for key, (_, pattern) in json.loads((r/"SNAPSHOTS.json").read_bytes()).items():
    get(key, src["sources"][key]["commit"], pattern)
(d/"heads15.txt").write_text("".join(
    f"{sha}\trefs/heads/{name}\n" for name,sha in src["heads_at_fetch"].items()
), encoding="utf-8")
for file,key in [("trainval15.json","train_sha256"),("public14.zip","test_zip_sha256")]:
    assert hashlib.sha256((d/file).read_bytes()).hexdigest()==src["metadata"][key]
for name in ["audit_cpu","metadata_replay","legacy_pairs","prefix_audit","direction_support","provenance"]:
    subprocess.run([sys.executable,"-B",str(r/(name+".py"))], check=True)
```

|脚本|输出与解释|
|---|---|
|audit_cpu|[账本](AUDIT_NUMBERS.json)、[17状态](V2_TASK_CHECK.csv)、[分母](UTILITY_DENOMINATORS.csv)、[41臂](ARM_DELTAS.csv)、[119组](V3_TERMINAL_METRICS.csv)。未提供区间处留空|
|metadata_replay|[训练构成](TRAINING_METADATA_CHECK.json)，仅导入冻结分组和切分函数，阻止 torch 导入。以公开标注顺序和缓存齐备为条件|
|legacy_pairs|[旧实验配对重抽](V3_PAIRED_RECHECK.csv)，固定逐视频指标，不运行评分器|
|prefix_audit|[首个表面分歧](PREFIX_OPPORTUNITY.csv)，正负分别除全分母。不是模型分支轨迹|
|direction_support|[方向词源数](DIRECTION_SUPPORT.csv)，十族英文正则词形，未验证视觉或真实配对|
|provenance|[来源](SOURCE_PROVENANCE.json)，对 Git 树条目逐个比对原 blob，分支字段为当时头或可达该提交的分支|

[证据登记](HISTORICAL_EVIDENCE_REGISTRY.csv)和研究决策由独立审阅形成，不由上述程序推断。校验和按 Git 中的 UTF-8、LF 原字节计算，CSV 保留脚本生成的 BOM。
