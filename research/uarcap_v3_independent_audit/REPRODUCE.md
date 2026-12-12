# 在独立副本重放

**原始重放与续审分开。** 请在 Git 副本中先运行下文原始重放，续审步骤见末尾。验证原样交付时直接在完整独立 checkout 用 ¤python -B research/uarcap_v3_independent_audit/tools/verify_delivery.py --head¤，不需要重写文件。

只在仓库的短路径独立副本运行，兄弟目录 auditdata 必须为本次专用。需能读取 origin 和全部历史 refs。用 Python 3.11、NumPy、pytest、Pillow、Matplotlib、项目所需科学计算包和 Java。保持原始 Git blob 换行，不用 Python -O。重放会重新生成副本中的同名审计表。正式签收目录保留原样。PTB 来自 pycocoevalcap 的 stanford-corenlp-3.4.1.jar，SHA256 2fcb91bb7a111f93d71e264f4ee0e3afd19ba0dde6d21b38605088df9e940399。无需模型权重。

在新副本根执行，get.py、more.py、fixtures.py 只读 Git 树、按需 fetch blob、验证对象并提取到独立输入目录。lineage.py 用于新时点的分支索引，当前远端新增提交后会自然变化，原时点以已交付 ALL_REFS_GRAPH 与版本矩阵为准。

```powershell
$tool = "research/uarcap_v3_independent_audit/tools"
$env:PYTHONUTF8 = "1"
$env:CUDA_VISIBLE_DEVICES = ""
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
python -B "$tool/get.py"
python -B "$tool/more.py"
python -B "$tool/fixtures.py"
$d = "../auditdata"
$l = "$d/live/research/uarcap_v3_live_status"
python -B "$tool/dag_diff.py" "$d/ready" $l
python -B "$tool/recheck.py" $l "$d/ready"
python -B "$tool/raw_cider.py" $l "$d/ready" $env:PTB_JAR
python -B "$tool/chains.py" "$d/ready"
python -B "$tool/cases.py" $d
python -B "$tool/assets.py" $d
python -B "$tool/conditions.py" $d
python -B "$tool/p5_effects.py" $d
python -B "$tool/p5_diagnostic.py" "$d/ready"
python -B "$tool/toolkit_check.py" $d
python -B "$tool/delivery_check.py" "$d/ready" "$d/server" "$d/fix" "$d/cand"
python -B "$tool/counterexamples.py" "$d/ready"
```

PTB_JAR 指向前述已核验文件。assets.py 可附加本地 real_asset_verification 目录生成 Windows 比较项，未传则省略。最后一条对原始 readiness 有已知反例并返回 1。delivery_check 仅在临时仓库使用本地文件协议和不可用远端，不能连接生产仓库。paired_budgets.py 的 compare 已用单例测试，真实六臂 prompt 核验依赖受控运行目录。torch_cpu_check.py 在只含 CPU 版 Torch 的解释器上以 "$d/ready" 为参数运行。

分别进入各提取根（ready、tool、next、server、fix、base、cand），每次重设环境。在无 Torch 和有 CPU Torch 的环境分开核对。指定全新空的短临时路径，避免 pytest 清理其他内容。

```powershell
$env:UARCAP_V3_REPO = "$pwd"
$env:PYTHONPATH = "$pwd/research;$pwd/research/uarcap_query_guided_selection/src"
python -B -m pytest research -q -rs -p no:cacheprovider --tb=short
```

test_evidence.py 读取此次本地日志命名生成 JSON，非重放必需。路径替换和运行时间会影响日志 SHA。公开交付只包含审计表、有限案例证据和源码，不再打包模型、数据集、服务器配置副本或完整预测。

## 续审重放

在上文准备好的副本根目录，Java 已在 PATH 中，PTB_JAR 指向已核文件。先生成第一批 12 个新增 split 的独立复算，再依据哈希复用这批结果，第二批仅算 3 个新增 split。新快照完整提取后不写运行目录。运行输入提取使用 Git，只访问仓库。

```powershell
$first = "a928fb114b112fce5c2b8ed8119f6df79dfae17d"
$last = "fe5909109c7b2123a1c62df3b415a53f7b1faa46"
$pat = '^research/uarcap_v3_live_status/.*(?<!\.jpg)(?<!\.png)$'
python -B "$tool/get.py" latest $first $pat
python -B "$tool/get.py" extra $last $pat
python -B "$tool/incremental.py" "$d/latest" $first $env:PTB_JAR
Copy-Item "$tool/../LATEST_SERVER_SNAPSHOT.json" "$tool/../SNAPSHOT_a928fb1.json" -Force
python -B "$tool/interactions.py" "$d/latest"
python -B "$tool/split_drift.py" "$d/latest"
python -B "$tool/support_probe.py" "$d/latest"
python -B "$tool/incremental.py" "$d/extra" $last $env:PTB_JAR "$d/latest"
python -B "$tool/cross_library.py" "$d/extra"
python -B "$tool/ppt_tables.py" "$d/extra"
python -B "$tool/export_bindings.py" "$d/extra"
python -B "$tool/test_export.py"
```

[导出脚本的真实环境参数](REQUIRED_SERVER_EVIDENCE_EXPORT.json) 仅供以后获得授权的只读副本。测试脚本不需要服务器。resume_refs.py 需要 origin 有完整 refs 和两个已公布的审计分支。它补充原始图，保留审计工作自身提交 945c57e 为截止点，不递归计入后续报告提交。

### 重建汇报图表

在已配置 @oai/artifact-tool 的独立 Node 目录执行 plot.mjs，参数为 PPT_READY_RESULTS 的绝对路径，可选第二个参数为已有的临时预览目录。复制脚本到能找到该依赖的目录运行。再执行 `python -B tools/check_charts.py PPT_READY_RESULTS/QFES.xlsx --fill-empty-cache`，使仅读取缓存的演示软件也可显示图表。生成时已检查每个数值、未完成臂的空白、恢复后的 G14/G19 公式。交付文件另经工作簿工具 set_default_font.py --middle --print-output QFES，Windows 缺少的 os.fchmod 仅跳过 POSIX 权限复制。样式、公式、打印设置和图表检查通过。未使用本机 Excel 或 PowerPoint 实机打开。工作簿压缩与样式环境会影响字节，核对重建结果应检查数据和公式。
