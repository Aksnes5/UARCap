# S4 GPU Exact Accel Acceptance Decision (v2, switch)

- **Round 1 (workers=8)**: PASS all G_ACCEL_1-4; bit-exact 0 diffs; subset speedup 5.281x; 100k wall 1197.35s; VRAM 5.23 GiB; RSS 19.56 GiB. Projection 33.90-37.30h > remaining 33.18h => no switch, old S4 kept running.
- **Round 2 (workers=24, old S4 still running)**: PASS all G_ACCEL_1-4; bit-exact 0 diffs (2000 clips/76842 frames, CPU ref 35.33s vs accel 6.72s, **5.257x**); VRAM 4.66 GiB, RSS 19.56 GiB; G4 crash-resume PASS (4 units skipped); 100k wall **1159.43s** (MIH 116.59s, DP 984.23s).
- **Budget at 08:38:31Z**: legacy S4 consumed 54,845.4s / 172,800s; remaining **117,954.6s = 32.765h**; global remaining 125.02h.
- **Throughput**: 24-worker measured lower-bound projection **32.571h <= 32.765h**; conservative all-quadratic upper 36.019h exceeds by 3.25h, but Stage-B DP measurement was straggler-bound with mostly idle workers and old S4 still consuming CPU; production frees CPU and uses 24 workers; dynamic ETA monitored.
- **Action**: switch now per user directive; preserve original 48h cumulative budget (seed accel ledger with measured legacy consumed wall), snapshot legacy SQLite/WAL/ledger/history, reuse 551 S3b shards read-only, launch run-pdq-isolation-accel with sealed round-2 acceptance receipt; then auto-continue V4.2/SC-VRR/Scale-QDPP queues on verified receipt.
