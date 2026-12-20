# SC-VRR 小规模合法 KB 真实 GPU 探索结果（2026-12-20T06:57:50Z）

- 状态: COMPLETE（探索性，非正式 Phase1/Phase2/Q1）
- 数据: train 48 源(train_512) / dev 48 源(heldout_dev)，源级不交、未触碰封存测试；KB=14180 条 train_512 参考字幕，嵌套小库 3000，pool 48。
- 教师: 来自真实 5-beam slate CIDEr（共享 7 轴缓存）的最大候选效用，EC-MULD listwise 蒸馏。
- 结果:
  - sc_vrr_u_smi: mean CIDEr×100 = 50.974527, params=65552, loss=[1.495406, 1.431301, 1.372476, 1.351277, 1.337024, 1.322044, 1.301842, 1.273405]
  - equal_param_global_adapter_wres0: mean CIDEr×100 = 51.876747, params=65552, loss=[1.418126, 1.33134, 1.228112, 1.174092, 1.125612, 1.065506, 0.996503, 0.927171]

Scale-QDPP 参考臂 mean CIDEr×100: {"small_orig_k5": 53.154651, "large_raw_k5": 52.212294, "large_raw_k7": 51.781613, "qb_norm_k5": 55.472642, "qb_norm_mmr_k5": 54.98975, "scale_qdpp_reg_adak": 56.063548, "scale_qdpp_ltr_adak": 56.008457, "scale_qdpp_setdpo_k5_pure_gain": 54.979104, "scale_qdpp_setdpo_adak": 54.470713, "scale_qdpp_distorted_greedy": 54.104508, "scale_qdpp_setdpo_nocov_adak": 53.883349}
