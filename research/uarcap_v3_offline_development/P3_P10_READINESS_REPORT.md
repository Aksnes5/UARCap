# P3–P10 & Delivery Engineering Readiness Report

| Phase | Tasks (Done / Total) | Est. Remaining GPU-h | Readiness Status | Key Action Needed on Server |
|---|---:|---:|---|---|
| **P2** | 4 / 26 | 30.25 h | Running autonomously (`F1`, `F2A` verified; `F2B` active) | Do NOT interrupt; wait for F5 completion |
| **P3** | 0 / 18 | 22.9 h | Ready (frozen dev300 hyperparams verified; content-hash cache tool built) | Runs after P2 gate; optional verified X-CLIP cache check |
| **P4A/P4B** | 8 / 28 | 25.65 h | Ready (chain_b/c nested membership audited) | Standard autonomous execution |
| **P5** | 13 / 16 | 4.125 h | **BUG-A01 FIXED** (lazy A3 materializer) | Apply WP-A patch before running 3 P5-A3 tasks (`videoufo_100k` after P3 prep) |
| **P6** | 0 / 13 | 20.19 h | CPU 12-config dry-run + visual-text index alignment verified | Run SP08 real GPU tensor invariance probe (`max_abs_diff == 0.0`) |
| **P7** | 0 / 15 | 5.0 h | **BUG-A03 FIXED** (MSVD stem alias); 14 authentic configs verified | Run 2-line MSVD smoke check + 5 GPU-h formal transfer |
| **P8A/P8B** | 0 / 22 | 27.5 h | **BUG-A02 FIXED** (CUDA prep GPU lock); P8B observational downgrade enforced | Execute P8A/P8B; keep P8B strictly observational |
| **P9** | 0 / 7 | 15.1 h | **BUG-A07 FIXED** + frozen `shared600` recovered (`f9bb0a7b...`) | Run `recover_shared600.py` + 3-min GPU X-CLIP extraction + update 7 P9 paths |
| **P10** | 0 / 40 | 55.0 h | Ready (extended D/CF ranking curves) | Low-priority backfill only |
| **DELIVERY/FINAL** | 3 / 15 | 0.0 h | **BUG-A05a/b + M4 fix** verified | Reschedule M4 delivery after safe restart |
