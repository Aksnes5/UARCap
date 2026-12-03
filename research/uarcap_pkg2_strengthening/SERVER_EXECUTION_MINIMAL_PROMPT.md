# BN Ubuntu Server Minimal Execution Prompt — UARCap Package 2 (Optimized)

> **Operational Discipline:** All scientific design, manifests, protocols, code, tests, watchdog logic, and automatic post-queue validation/analysis/packaging have been frozen and verified on Windows. Do **NOT** redesign experiments, edit manifests, expand sample sizes, alter scoring rules, or touch Route F (`/home/bn/uarcap_route_f_*`) or frozen B+ (`final_v2_3_1_bplus_submission/`).

## Copy-Paste Prompt for BN Server Agent

Replace `<PINNED_COMMIT_SHA>` with the exact 40-character commit SHA delivered in the final handoff message (verified against `codex/uarcap-final-strengthening-package2`).

```text
Execute the frozen UARCap Package 2 (Optimized) GPU run on this BN Ubuntu RTX A6000 server strictly following the 5 steps below. Do NOT redesign experiments, modify manifests, modify statistical code, or touch Route F or v2.3.1 B+.

PINNED_SHA="<PINNED_COMMIT_SHA>"

1. Deploy pinned exact commit (isolated directory) and verify PKG2_SHA256SUMS.txt:
   rm -rf /home/bn/uarcap_pkg2_deploy
   git clone --filter=blob:none --sparse --no-checkout https://github.com/Aksnes5/UARCap.git /home/bn/uarcap_pkg2_deploy
   git -C /home/bn/uarcap_pkg2_deploy sparse-checkout set research/uarcap_pkg2_strengthening
   git -C /home/bn/uarcap_pkg2_deploy fetch --depth 1 origin "$PINNED_SHA"
   git -C /home/bn/uarcap_pkg2_deploy checkout --detach "$PINNED_SHA"
   cd /home/bn/uarcap_pkg2_deploy/research/uarcap_pkg2_strengthening
   test "$(git rev-parse HEAD)" = "$PINNED_SHA"
   sha256sum -c PKG2_SHA256SUMS.txt

2. Run read-only preflight gate (verifies pinned SHA, PKG2_SHA256SUMS, GPU, disk, paths, EVCap SHAs):
   UARCAP_PKG2_EXPECTED_SHA="$PINNED_SHA" bash scripts/preflight.sh
   cat /home/bn/uarcap_pkg2_runtime/gates/PREFLIGHT_RECEIPT.json
   # If status != PASS, STOP immediately and report blocking_reasons without modifying files.

3. Run technical GPU smoke gate (checks ONLY technical parse/VRAM/format invariants; NEVER select on effect direction):
   bash scripts/run_smoke_gate.sh
   cat /home/bn/uarcap_pkg2_runtime/gates/SMOKE_GATE_RECEIPT.json
   # If gate_status != PASS, STOP immediately and report failing checks.

4. Wait for explicit author approval, then install isolated services and start formal runner (~7.2 GPU h; auto-validates, analyzes, indexes, packages, and writes FINAL_DELIVERY_STATUS.json upon exit):
   # Only AFTER author confirms PREFLIGHT PASS + SMOKE_GATE PASS, write:
   # /home/bn/uarcap_pkg2_runtime/gates/AUTHOR_FORMAL_APPROVAL.json
   # {"approved": true, "approved_by": "AUTHOR", "approved_utc": "<ISO-UTC>"}
   bash scripts/install_pkg2_services.sh
   systemctl --user start uarcap-pkg2-runner.service

5. After /home/bn/uarcap_pkg2_runtime/delivery/FINAL_DELIVERY_STATUS.json appears:
   cat /home/bn/uarcap_pkg2_runtime/delivery/FINAL_DELIVERY_STATUS.json
   cat /home/bn/uarcap_pkg2_runtime/delivery/RESULTS_INDEX.md
   # Commit ONLY leak-free delivery artifacts (analysis JSONs, predictions, gates, receipts, watchdog logs, RESULTS_INDEX.md, FINAL_DELIVERY_STATUS.json, SHA256SUMS; NEVER weights/videos/tarballs) to a new results branch:
   # codex/uarcap-pkg2-formal-results-<YYYYMMDD>
   # Push that branch and report the commit SHA, FINAL_DELIVERY_STATUS.json, G1_2X2_FORMAL_ANALYSIS.json, and EREAL_FORMAL_ANALYSIS.json summaries.
```
