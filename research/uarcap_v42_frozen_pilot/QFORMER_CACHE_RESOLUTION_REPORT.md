# UARCap V4.2 Verified Q-Former Cache Resolution Report

## Problem Addressed (Server Blocker B3)
In commit `db8c33ceca63a92b70da3f96d2db1eeb07320d01`, the server preparation report identified that per-video Q-Former `[16, 32, 768]` caches exist under two verified directories rather than a single flat `<video_id>.npy` directory:
1. **Primary (Checkpoint-Bound, 1,683 files)**:
   `/home/bn/videoufo_research/next_method_runs/run_20261214/caches/frame_qformer_cache/<video_id>_<ckpt8>.npy`
2. **Secondary (Registered 16x32x768 Cache, 6,514 files)**:
   `/home/bn/videoufo_research/next_method_runs/run_20261214/caches/frame_qformer_16x32x768/<video_id>.npy`

## Implemented Resolver (`resolve_verified_qformer_cache_path`)
Implemented in `src/uarcap_v42_pilot/server_backends.py` and wired into `assemble_production_pilot_runtime(...)` in `src/uarcap_v42_pilot/server_ops.py`:

1. **Strict Tiered Resolution Order**:
   - First checks `<primary_ckpt_dir>/<video_id>_<checkpoint_sha256[:8]>.npy` (`source_kind="ckpt_bound_frame_qformer_cache"`).
   - Falls back to `<fallback_16x32x768_dir>/<video_id>.npy` (`source_kind="registered_frame_qformer_16x32x768"`) ONLY if the primary file is absent.
   - NEVER searches arbitrary directories, NEVER picks unverified same-named files, and NEVER falls back to global X-CLIP features.
2. **Fail-Closed Array Integrity Verification**:
   - Enforces exact shape `(16, 32, 768)`, all-finite values (`np.isfinite(arr).all()`), and non-zero frame values (`np.any(arr != 0)`), raising `ValueError` on any mismatch.
   - Records resolved path, `source_kind`, shape, dtype, and file SHA256.

## Remaining Server-Side Verification
- Offline tests (`test_search_py_contract_and_qformer_cache_resolver`) verify primary precedence, secondary fallback, and rejection of wrong shape, NaN, and all-zero arrays.
- On the Ubuntu A6000 server, G5 (`gpu-acceptance`) still verifies live numerical equivalence against EVCap Q-Former forward extraction before authorizing the pilot.
