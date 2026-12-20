# Scale-QDPP 小规模合法 KB 真实 GPU 探索结果（2026-12-20T06:53:58Z）

- 状态: **COMPLETE**（探索性，非正式 Q1/Q2，不是百万库正式验证）
- 数据: train 48 源(train_512) / dev 48 源(heldout_dev)，源级不交、未触碰封存测试；KB=14180 条 train_512 参考字幕（真实 X-CLIP 文本编码），嵌套小库 3000 条；每 query 候选池 48（小库独立 Top-24 + 大库补充 24）。
- 真实生成器: EVCap+Vicuna-7B 生产 5-beam + 官方 Java PTB CIDEr；共享 7 轴缓存 `/home/bn/videoufo_research/sc_vrr_runs_v1/shared_beam5_gen_cache`。
- 解码请求: 916；beam5 cache stats: {"cache_schema_version": "uarcap_prod_beam5_gen_cache_v1", "cache_dir": "/home/bn/videoufo_research/sc_vrr_runs_v1/shared_beam5_gen_cache", "identity_sha256": "1089f2311612cf6ad8bc9688116a529766e174f18d86a20161f45ef911b48b1f", "cache_compat_salt": "v5_validity_fixed_v2_single_p_after_word_chain_eos_
- 各臂 mean CIDEr×100:
  - large_raw_k5: 52.212294
  - large_raw_k7: 51.781613
  - qb_norm_k5: 55.472642
  - qb_norm_mmr_k5: 54.98975
  - scale_qdpp_distorted_greedy: 54.104508
  - scale_qdpp_ltr_adak: 56.008457
  - scale_qdpp_reg_adak: 56.063548
  - scale_qdpp_setdpo_adak: 54.470713
  - scale_qdpp_setdpo_k5_pure_gain: 54.979104
  - scale_qdpp_setdpo_nocov_adak: 53.883349
  - small_orig_k5: 53.154651

