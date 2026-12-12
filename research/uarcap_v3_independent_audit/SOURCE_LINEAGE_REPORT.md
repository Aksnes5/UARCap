# 从分支到进程的证据链

续审见 [新增父边](RESUME_REFS_DELTA.json)。以主审计 945c57e、修复 4b564d0、状态 fe59091 为止，共 67 个 heads、570 个可达提交，较初始增加两个本次发布分支和 34 个提交。对照 128c4ed，状态树内的研究源码和状态采集源码均无改动。此后审计报告自身提交不递归计入。

2026-12-12 北京时间约 12:52，独立仓库无深度限制 fetch 全部分支，blob 按需取回并核对 Git 对象。ls-remote 与本地均 65 个 heads，536 个可达提交。ALL_REFS_GRAPH.json 给出每条分支、根、最近祖先分支尖端、research 目录及每个提交的全部父边。DEPLOYMENT_VERSION_MATRIX.json 给出完整 SHA 和逐模块 blob。历史分支做全量树索引与专项抽样，未声称逐行审完全部历史文件。

```text
b0957b7 → b79170d → 29ec97d (冻结)
  ├─ 498a88d → 53cf65f → 024efb0 (M1..M3)
  │    ├─ dde3682 → ac3bd52 (tokenizer)
  │    └─ 1ad93c1 → a65ed68 → 1df47f0 (监护、交付)
  ├─ ace8253 → 4fee5a7 → d0eaa14 → c2ea5d6 → 23dcaa6
  │    └─ be3caf9 → 10d403c → 028e8bc (离线集成)
  └─ 状态交付 … 1825def ┬─ f546e0b (分析)
                        ├─ 03d2986 (候选)
                        └─ … 6608941 → 128c4ed (审计起点)
```

独立审计从 29ec97d 分出。以上为主路径简图，全部边以图数据为准。按 src 比较，23dcaa6 把 ac3bd52 的 eval_adapter 与 1df47f0 的三个改动合在一起，提交身份不同。be3caf9 再改六个模块。10d403c 增加工具，028e8bc 增加手册。三个 Windows wt_* 的 HEAD 与远端吻合，git status -uno 无跟踪改动。分析和候选共享旧状态父提交且核心源码仍等于冻结版，均未包含 readiness。128c4ed 的源码同样停在冻结版。直接用状态分支替换运行树会丢 tokenizer 和监护修复。

## 版本归属

* 128c4ed 下 research/uarcap_v3_live_status/WORKER_RECOVERY_RECEIPT.json 第 14–20、67–74 行记录重启前 HEAD 024efb0、tokenizer 修复和实际适配器 SHA256 7dbc…dde7。实算 ac3bd52 为 ff20…8d5e，028e8bc 为 fc1a…1210。watchdog_recovery.py 第 28–30 行把第一种称为本地 random_seed 适配。没有对应整文件就不能认定三个版本等价。P2 成功通过先前报错点是生效的间接证据。
* SERVER_RUNTIME_STATUS.json 第 5–18 行与当前 PID 2210664 一致。WORKER_HANDOVER_REPORT.json 中的旧 PID 不能用于当前操作。监护恢复与进程驻留源码是不同证据。1df47f0 已提交，回执明确 M4 老模块仍在内存，失败 3 次均为 fixed_mean_token_matched_ctrl 路径。没有新 WP 或候选加载证明。
* 服务器只依据回执，磁盘、服务配置、实际模块与内存均为 UNVERIFIED_SERVER_DEPENDENT。未 SSH、未修改 DAG、未发起 GPU 任务。

## 历史数据边界

原始复现用 29ec97d 的 original_paper_faithful_baseline、manifests 和旧检索文件。9e5dc07 的 v3_clean 是问答 CLI 参照，4037461 的 Package 2 E-Real 与 a47c251 的 Direction D 为不同干预，不能当 P9 的同条件对照。910de35 与 128c4ed 案例目录无差异。3459aa7 不作为本地 V2.1 版本证明。历史线索和逐样本验证另见各专项报告。
