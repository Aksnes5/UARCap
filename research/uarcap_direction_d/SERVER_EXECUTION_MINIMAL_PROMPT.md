# BN Ubuntu Server — Minimal Autonomous Execution Prompt (UARCap Direction D)

*(Do NOT run on Windows. Hand off to BN Ubuntu RTX A6000 Server Agent after inspecting Git branch `antigravity/uarcap-direction-d-controlled-exchange`.)*

```text
Task: Execute frozen UARCap Direction D (Three-Regime Matched Evidence Exchange: REAL vs SWAP-COH vs SWAP-DISP) on BN RTX A6000 (48 GB).

Repository: https://github.com/Aksnes5/UARCap.git
Branch: antigravity/uarcap-direction-d-controlled-exchange
Deploy dir: /home/bn/uarcap_direction_d_deploy
Runtime dir: /home/bn/uarcap_direction_d_runtime

Strict rules:
1. Do NOT modify frozen protocol, manifests, historical predictions, other projects, system watchdog, ToDesk, or Sunlogin.
2. Clone/pull branch into /home/bn/uarcap_direction_d_deploy and verify manifest SHA-256SUMS.
3. Run preflight first:
   bash research/uarcap_direction_d/scripts/preflight.sh
   - If preflight reports track_a_youtube_source_collisions > 0 (because test_videodatainfo.json exists only on BN),
     rebuild Track A manifests ONCE strictly pre-inference with --msrvtt-videodatainfo, commit the updated manifest SHA-256, and re-run preflight until PREFLIGHT_PASS.
   - If preflight fails on asset SHA-256, truncation, or real tokenizer p95 > 10, STOP and report the blocker receipt.
4. Once preflight passes, execute the fully autonomous gated queue under /home/bn/videoufo_research/gpu.lock:
   bash research/uarcap_direction_d/scripts/run_formal_queue.sh
   (Automatically executes: preflight -> replay_smoke_gate -> swap_smoke_gate -> formal 5-task queue -> analyze_and_package.)
5. Install user-level 30-min watchdog if desired:
   bash research/uarcap_direction_d/scripts/install_direction_d_services.sh
6. When FORMAL_DELIVERED completes, commit and push results & delivery artifacts to a new results branch (e.g., bn/uarcap-direction-d-formal-results) and return the commit SHA + DIRECTION_D_SUMMARY_REPORT.md.
```
