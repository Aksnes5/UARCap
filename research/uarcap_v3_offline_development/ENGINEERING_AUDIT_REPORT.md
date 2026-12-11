# Engineering Audit Report (Work Package A — P2 through P10 & FINAL)

## 1. Git Patch Lineage Reconciled (Avoided Duplicate Fixes)
- Verified `ac3bd528` (`make_clip_tokenize_compat`), `a65ed683`/`1ad93c12` (Watchdog CPU-progress guard + detached restart + child-argv filter), and `1df47f06` (M4 `*token*` delivery safety fix) existed on separate divergent remote branches while `bn/uarcap-v3-stage1-preflight-20261206` retained unpatched `29ec97de` source.
- Cherry-picked all 5 verified server patch commits cleanly onto `antigravity/uarcap-v3-offline-readiness-20261212` before adding new fixes — zero duplicated server fixes.

## 2. Seven Confirmed New Engineering Defects Found & Fixed
1. **BUG-A01 (CRITICAL — P5-A3 Guaranteed Asset Block)**: `p5__dev300_adaptive_calibrate_and_prep` completed BEFORE `prep__p2_formal_qfes_assets`/`prep__p3_cross_scale_qfes_assets` built `{db}__f5_cap_utility__k7.json`, leaving all 3 `a3_joint_qfes_adaptive` packs absent; additionally `p5__videoufo_100k__a3_joint_qfes_adaptive` depended on P2 prep instead of P3 prep. **Fix**: Added lazy `_materialize_p5_a3_asset_if_ready(db)` inside `server_runner.py` (never fabricating A3 if utility JSON is absent).
2. **BUG-A02 (HIGH — CUDA Prep GPU Lock & Heartbeat Gap)**: `prep__p8a_relevance_redundancy_packs` (`est_gpu_hours=0.0`) loaded CUDA X-CLIP without acquiring `gpu.lock`; long prep loops emitted no sample heartbeats. **Fix**: Added `CUDA_PREP_TASK_TYPES` to lock guard + periodic `_write_heartbeat()` calls.
3. **BUG-A03 (HIGH — P7 MSVD Key/Stem Mismatch)**: `msvd_test_video_xclip_faithful_v2_ids.txt` stores bare stems (`eyhzdC936uk_15_27`), whereas `msvd_indomain_rerank`/`external_msvd_top20` use `datasets/MSVD/videos/eyhzdC936uk_15_27.avi`, causing `msvd_gate` to break out silently on query 0 and `_load_msvd_gt_refs` to miss GT keys. **Fix**: Added collision-free stem alias lookup in `ServerXClipSpanScorer` and canonical path alias in `_load_msvd_gt_refs`.
4. **BUG-A05a (MEDIUM — Missing P9 Delivery Metrics)**: `milestone_delivery.py` omitted `METRICS_VIDHALLUC.json`. **Fix**: Added to copied summary tuple.
5. **BUG-A05b (HIGH — Protocol Deviation in `analysis_pipeline.py`)**: `CONF_8` selected best fixed-k on `test2990` instead of `dev300` as mandated by `FROZEN_STATISTICAL_PROTOCOL.json`, and `CONF_4..CONF_7` omitted `k=5` and `msrvtt_orig`. **Fix**: Restored strict `dev300` selection and full 4-cell confirmatory coverage.
6. **BUG-A06 (MEDIUM — SP02 Shard-Invariance Root Cause)**: Under faithful `eval_mode=False`, active Dropout consumes Python/NumPy/Torch/CUDA RNG per sample; naive resume resets RNG to step 0 while skipping samples 0..14 (producing observed 27/30 match). **Candidate Utility**: `sp02_shard_determinism.py` checkpoints/restores RNG state (30/30 in CPU sim) while strictly keeping `SHARD_RESUME_AUTHORIZED_BY_OFFLINE_TEST = False` until real GPU SP02 passes 30/30.
7. **BUG-A07 (CRITICAL — P9 VidHalluc Runner CLI, Shuffled-GT Scoring & 7 Server Path Mismatches)**: `eval_adapter.py` passed `--evidence-arm`/`--output` whereas real `v3_clean` runners require `--conditions`/`--out-dir` (plus `--quantization ""` for `Qwen3.5-9B`) and emit `item_id`/`parsed_letter`/`correct_presented_letter`. Furthermore, 7 P9 paths in `server_paths.json` diverged from verified Direction D server paths. **Fix**: Added `detect_vidhalluc_runner_cli` + `v3_clean` command/scoring compatibility and registered updated `eval_adapter.py` SHA256 (`fc1a8a9f...`) in `watchdog_recovery.py` so Watchdog restarts remain authorized.

## 3. Readiness Matrix Summary (All 249 DAG Tasks)
- `ENGINEERING_BUG_FIXED_NEEDS_GPU_VERIFY`: **19** tasks
- `IMPLEMENTED_AND_CPU_TESTED`: **12** tasks
- `IMPLEMENTED_AND_VERIFIED_ON_SERVER`: **77** tasks
- `IMPLEMENTED_NEEDS_REAL_GPU_INTEGRATION`: **125** tasks
- `IMPLEMENTED_WITH_PROTOCOL_CAVEAT`: **9** tasks
- `MISSING_REAL_DATA_ASSETS_AND_FIXED_CLI`: **7** tasks
