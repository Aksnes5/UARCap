# UARCap V4.2 + 修复版 V5 + 统一纯检索器 SC-VRR/EC-MULD 无人值守科研总结（中文）

- 生成时间（UTC）：`2026-12-18T15:55:07Z`
- 总编排状态：`WAIT_S4_FINAL_ISOLATION_FOR_V42_PRIORITY`；阶段=`WAIT_CPU_ISOLATION`；terminal=`False`；revision=`14`
- 168小时窗口截止（未延长）：`2026-12-25T13:39:52Z`
- V4.2 正式先导 verdict：`NOT_AVAILABLE`（优先执行）
- 修复版 V5：`118c483f...`；统一 SC-VRR：`bb34febf...`；旧 V5：`BLOCKED_OLD_V5_ARCHIVED_NEVER_USE`（归档、禁止自动启动）
- Phase1 GPU墙钟：已记账 `20.0` / 上限 `2700.0` 秒；Gate1b=`None`，Gate0R=`None`；Phase2=`PENDING_PHASE1_CONDITIONAL_APPROVAL_BLOCKED_BY_PREFLIGHT_BASELINE_GAP`

## 部署、协议与资产验收

修复版 V5 分支 antigravity/uarcap-v5-validity-fixes-20261218 SHA 118c483f2f9ceeb2f93e56a798e12ace97f64bd1 独立工作区已部署，Linux低负载回归 25/25通过（含真实Vicuna tokenizer逐token一致性、search.py beam兼容与生产pipeline），协议锁 uarcap_next_gen_protocol_lock_v2_validity_fixed / v5_validity_fixed_v2_20261218 / salt v5_validity_fixed_v2_single_p_after_word_chain_eos_ret_end；资产审计 gate0_ready=true, gate1_ready=true, gate2_3_paper_lock_ready=false（旧V5 Gate2/3需的E_msrvtt_10k缺失及媒体隔离待S4；不影响新的统一纯检索器路线；未放宽门禁）。新统一检索器 SC-VRR+EC-MULD 分支 antigravity/uarcap-sc-vrr-unified-20261218 SHA bb34febf96d3b8b871ae2ea84951b3afa3518401 独立工作区已部署，Linux低负载回归 6/6通过（含真实Vicuna tokenizer U-SMI冒烟），verify-protocol=OK，协议 sc_vrr_unified_v1_20261218 / U-SMI salt sc_vrr_u_smi_v1_word_chain_eos_hrisk_20261218；真实资产验收：q/I train1683、E_videoufo [1091712,512]、brief_ids、source split manifest、references、QFormer、EVCap/Vicuna、官方PTB CIDEr目录全部存在且SHA核验通过。

## 修复版 VV-ABG 独立安全接口复验

修复版 VV-ABG 在GPU空闲时已完成唯一一次独立安全接口复验（新目录 /home/bn/videoufo_research/next_gen_runs_v2_validity_fixed/vv_abg_compat_v2，非旧V5回执），status=PASS_INDEPENDENT_VERIFIED，official_passed=True。验证要点：真实生产 evcap_external/search.py:beam_search 已使用=True；零初始化偏差 bias=0.0, forward=0.0, KV=0.0，short-circuit=True，两套beam零初始化完全一致 prod_beam=True, hf_beam=True；激活门控下相对于原始模型的FP16 logits最大偏差 active_changed_logits_max_abs=1.3125（有限且已实测）；激活门控 TF-vs-KV 最大偏差=0.0234375，原始未挂钩模型FP16基线偏差=0.0234375，两者相等（比值1.0），说明激活并行度不差于原始FP16数值底噪；代码门限=0.0903125仅作为官方门限，独立校验要求 active<=baseline+0.001 亦通过，并非仅凭放宽容差签发。实际耗时：外部20秒、ledger 18.6471秒，峰值显存 15.637816905975342 GiB；即使该门控失败也不阻断纯检索器路线（nonblocking=True）。

## 旧版 V5 阻塞与归档

旧版 V5（be12c083/280a9510）正式阶段已硬阻塞并归档，状态 BLOCKED_OLD_V5_ARCHIVED_NEVER_USE，绝不自动启动；旧工作区/旧缓存/旧检查点/旧失败兼容回执全部保留且未修改（旧回执SHA256 d9117f59c321a51454f0c5f785f19be63db41e13aad9e8ada1082f6d7f401600 与原始一致=True，passed=false），仅作归档证据，不作为修复版或新统一方案的放行依据；修复版/新统一全部写入全新目录 next_gen_runs_v2_validity_fixed 与 sc_vrr_runs_v1 并使用新盐。

## 第一阶段机制判别（Gate1b + Gate0R）

第一阶段机制判别状态：Gate1b verdict=None（lift=None，阈值 None）；Gate0R verdict=None（mean_within_video_spearman=None，阈值 None，recommended=None）。当前阶段状态=PENDING_S4_FINAL_ISOLATION_AND_V42_PRIORITY；GPU墙钟记账：累计上限 2700.0秒（0.75h，保守含早期VV复验20秒），已记账总计 20.0 秒，机制子任务实际 0.0 秒，breakdown={}；子任务外部/授权上限均按剩余预算收紧，确保累计实际不超限。真实成本记录：Gate1b 无LLM生成，外部耗时 None 秒（候选检索/前向在GPU外测墙钟内）；cohort64 ledger elapsed=None秒 counts=None；Gate0R 真实生产5-beam生成/字幕前向/候选检索 ledger elapsed=None秒 counts=None timings=None，峰值显存=None GiB。若Gate1b或Gate0R门禁未达到，已配置立即停止相应训练/不运行下游、不自动切换RLOO-Lite或其他备用方案；Gate0R代理指标只用于机制判别，绝不当作真实字幕性能提升。

## 第二阶段统一纯检索器 dev 对决

第二阶段尚未产出真实dev字幕对决回执。交付代码预检发现关键缺口：统一协议锁与用户要求均包含修复版V5基线 v5_sc_vrss_fixed，但SC-VRR代码 SCVRR_ARM_SPECS 只支持 ['equal_param_global_adapter_wres0', 'sc_vrr_u_idf', 'sc_vrr_u_smi', 'text_only_setr_wres0']，缺少 ['v5_sc_vrss_fixed']；CLI默认--arms也遗漏 ['v5_sc_vrss_fixed']，显式传入会在训练时被跳过并在评估时触发KeyError。因此现有授权SHA bb34febf无法在“相同数据/候选池/生成器/评估口径”下完成包含修复版V5、SC-VRR及全部预定强基线的正式比较；按用户要求不自行在服务器修改科研算法、不擅自用7臂结果替代、不自动切换其他备用方案，编排器已在第二阶段前设置预检阻塞并报告，等待轻薄本修复分支与科研决策。

## 真实字幕提升、大库优势、扩库收益差分、小库保持率与配对置信区间

尚无第二阶段真实字幕提升/大库优势/扩库收益差分/小库保持率及配对置信区间结果；Gate0R的Spearman/代理分数和VV兼容数值均不是字幕质量结论，不能用来声称真实字幕提升或扩库持续收益。等待修复版V5基线缺口解决与统一dev对决实际完成后再汇总。

## 预检关键发现与边界

- Phase2修复版V5基线缺口：`{"severity": "CRITICAL_FOR_PHASE2_CONDITIONAL_APPROVAL", "required_by_user": "Phase 2 must include fixed V5, SC-VRR and all predefined strong baselines on same data/pool/generator/eval.", "protocol_lock_baselines": ["orig_xclip_topk", "qb_norm_hubness", "qb_norm_mmr", "equal_param_global_adapter_wres0", "text_only_setr_wres0", "v5_sc_vrss_fixed", "sc_vrr_u_idf", "sc_vrr_u_smi"], "zero_param_supported": ["orig_xclip_topk", "qb_norm_hubness", "qb_norm_mmr"], "learned_supported_in_code": ["equal_param_global_adapter_wres0", "sc_vrr_u_idf", "sc_vrr_u_smi", "text_only_setr_wres0"], "required_learned_missing_from_SC_VRR_ARM_SPECS": ["v5_sc_vrss_fixed"], "cli_default_missing_arms": ["v5_sc_vrss_fixed"], "effect": "train-and-eval-unified skips arms not in SC_VRR_ARM_SPECS at training then indexes trained_models[arm] at evaluation -> KeyError; CLI default 7 arms silently omits v5_sc_vrss_fixed. Cannot satisfy user phase-2 comparison on authorized SHA bb34febf without lightweight-branch patch/research decision.", "server_mitigation": "No server algorithm code modified. Orchestrator preflight detects and blocks phase-2 start with report; no automatic substitution of 7-arm run or other fallback."}`
- 64视频cohort文档遗漏flag：`{"severity": "OPERATIONAL_DOC_OMISSION", "finding": "Fixed V5 build-gate0-cohort validates full protocol size 128 unless --allow-small-cohort; SC-VRR Gate0R protocol requires 64 videos. Step C doc command omits --allow-small-cohort.", "planned_invocation": "Pass CLI documented flag --allow-small-cohort with --n-sources 64; validation still enforces 64 unique sources, 8 distinct candidate sets, zero source leakage; no protocol threshold modified; Gate0R frozen gate rho>=0.25 unchanged."}`
- Gate0R 5-beam跨阶段缓存观察：`{"severity": "OBSERVATION", "finding": "run_gate0r_proxy_discrimination evaluates 512 real 5-beam CIDEr values once across proxies but does not persist per-slate predictions/CIDEr to a cross-run cache; fixed V5 Gate0 is not executed in unified plan; phase-2 slate_gen_cache persists within its own output dir. Cross-stage reuse of Gate0R 5-beam decodes is not implemented in delivered code."}`
- 最终封存测试/生成器侧扩展：最终封存测试（test2690/test2990、零样本MSVD test670、P6）及任何生成器侧扩展（IA-VBG/RLOO-Lite/其他）均未授权、未自动执行；等待科研决策。
- 所有结论仅来自真实模型/真实字幕配对评测与冻结门禁回执；代理分数、仿真结果、梯度方差降低、旧V5失败/污染证据均未当作性能提升或放行依据。
- 未在服务器修改科研算法/冻结阈值/种子/配置；未重置或扩大预算；未中断V4.2 CPU或4h冻结先导；旧V3只读未触碰。
- 证据文件：`NEW_DELIVERABLES_PREFLIGHT_ACCEPTANCE.json`、`GPU_ORCH_STATE.json`、`v5_fixed_v2/`、`sc_vrr_unified/`、`v42_gpu/`、`legacy_v5_archive/`；均由推送脚本纳入可核验SHA256SUMS。
