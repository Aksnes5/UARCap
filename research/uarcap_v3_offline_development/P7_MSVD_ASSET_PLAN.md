# P7 MSVD Cross-Dataset Generalization Asset & Execution Plan (Work Package D)

- **Code**: `research/uarcap_v3_offline_tools/p7_msvd/msvd_readiness.py`
- **Verified Frozen Test Split Manifest**: `research/uarcap_v3_offline_tools/p7_msvd/manifests/msvd_test670_stems.txt` (670 unique MSVD clip stems, SHA256 `8d2c6c42af984fd02de95caffc7c6e4fafadeed81b5d99c8aa1584b12367a85c`, 0 MSR-VTT ID leakage, extracted from real historical `eval_msvd_D3` with 27,763 official references / mean 41.44 refs/video).
- **Historical MSVD Authentic Benchmark (Fusion top3)**: D1=`156.39`, D3=`151.45`, D5=`144.39`, D7=`141.59`, Hist-Adaptive=`151.94`.
- **Critical Defect Fixed (BUG-A03)**: MSVD X-CLIP `ids.txt` uses bare stems (`eyhzdC936uk_15_27`) while rerank/eval keys use `datasets/MSVD/videos/eyhzdC936uk_15_27.avi`. Fixed via collision-free stem alias lookup in `ServerXClipSpanScorer` and `_load_msvd_gt_refs`.
- **Zero-Tuning Discipline**: Frozen QFES hyperparameters (`alpha=0.65`, `deletion_ratio=0.20`) transfer unchanged from MSR-VTT `dev300` — NEVER tuned on MSVD `test670`.
- **Formal 14-Config Matrix (~5.0 GPU-h total)**: 2 DBs (`msvd_orig`, `videoufo_full`) × (`original` k=1,3,5 + `f5_qfes_joint` k=3,5 + `f2a_random_span_seedA` k=3,5), using strictly authentic `...prompt5_msvd.pt` checkpoint.
