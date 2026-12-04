# BN Ubuntu Server — Minimal Autonomous Execution Prompt (UARCap Direction D, Post-P0/P1 Audit)

*(Do NOT run on Windows. Hand off to BN Ubuntu RTX A6000 Server Agent on branch `antigravity/uarcap-direction-d-controlled-exchange`.)*

```text
Task: Execute frozen UARCap Direction D (REAL vs SWAP-COH vs SWAP-DISP) on BN RTX A6000 (48 GB).

Repository: https://github.com/Aksnes5/UARCap.git
Branch: antigravity/uarcap-direction-d-controlled-exchange
Deploy dir: /home/bn/uarcap_direction_d_deploy
Runtime dir: /home/bn/uarcap_direction_d_runtime

Strict rules:
1. Do NOT modify frozen scientific protocol, seed (20261204), Track B manifest, historical predictions, other projects, system watchdog, ToDesk, or Sunlogin.
2. Pull branch into /home/bn/uarcap_direction_d_deploy.
3. Run preflight with deterministic pre-inference Track A YouTube-source isolation check (rebuilds Track A ONLY if test_videodatainfo.json reveals direct or cross-block YT source edges; never touches Track B):
   bash research/uarcap_direction_d/scripts/preflight.sh --rebuild-track-a-on-yt-collision
   - If Track A manifest was deterministically rebuilt pre-inference, commit the updated manifests + TRACK_A_YT_REBUILD_DIFF_AUDIT.json before GPU launch so source_git_sha and manifest_bundle_sha256 remain consistent.
   - If preflight fails on historical asset SHA-256, real-tokenizer truncation, cue lookup, or p95 |delta_tok| > 10, STOP and report PREFLIGHT_RECEIPT.json.
4. Once PREFLIGHT_PASS is recorded, run the fully autonomous gated queue under /home/bn/videoufo_research/gpu.lock:
   bash research/uarcap_direction_d/scripts/run_formal_queue.sh
   (Runs: preflight -> replay_smoke [with Track A visual trace] -> swap_smoke [with Track A visual tensor parity check] -> 5-task formal queue [isolated videollama2 subprocess for Track A] -> analyze_and_package.)
5. Optional user-level 30-min progress-aware watchdog:
   bash research/uarcap_direction_d/scripts/install_direction_d_services.sh
6. When delivery completes (COMPLETE_VERIFIED or PARTIAL_WITH_FAILURES), push delivery/ raw evidence + receipts + analyses + SHA-256SUMS to a new results branch (e.g., bn/uarcap-direction-d-formal-results) and report commit SHA + FINAL_DELIVERY_STATUS.json + DIRECTION_D_SUMMARY_REPORT.md.
```
