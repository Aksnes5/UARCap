# BN Ubuntu Server Minimal Execution Prompt — UARCap Package 2 (Optimized)

> **Operational Discipline:** All scientific design, manifests, protocols, code, tests, watchdog logic, and statistical analyzers have been frozen and verified on Windows. Do **NOT** redesign experiments, edit manifests, expand sample sizes, alter scoring rules, or touch Route F (`/home/bn/uarcap_route_f_*`) or frozen B+ (`final_v2_3_1_bplus_submission/`).

## Copy-Paste Prompt for BN Server Agent

```text
Execute the frozen UARCap Package 2 (Optimized) GPU run on this BN Ubuntu RTX A6000 server strictly following the 5 steps below. Do NOT redesign experiments, modify manifests, modify statistical code, or touch Route F or v2.3.1 B+.

1. Deploy clean branch (isolated directory):
   git clone --filter=blob:none --sparse --depth 1 --branch codex/uarcap-final-strengthening-package2 --single-branch https://github.com/Aksnes5/UARCap.git /home/bn/uarcap_pkg2_deploy
   git -C /home/bn/uarcap_pkg2_deploy sparse-checkout set research/uarcap_pkg2_strengthening
   cd /home/bn/uarcap_pkg2_deploy/research/uarcap_pkg2_strengthening

2. Run read-only preflight gate (MUST be status == PASS before any GPU work):
   bash scripts/preflight.sh
   cat /home/bn/uarcap_pkg2_runtime/gates/PREFLIGHT_RECEIPT.json
   # If status != PASS, STOP immediately and report blocking_reasons without modifying files.

3. Run technical GPU smoke gate (checks ONLY technical parse/VRAM/format invariants; NEVER select on effect direction):
   bash scripts/run_smoke_gate.sh
   cat /home/bn/uarcap_pkg2_runtime/gates/SMOKE_GATE_RECEIPT.json
   # If gate_status != PASS, STOP immediately and report failing checks.

4. Wait for / verify explicit author formal approval file before formal queue:
   # Only AFTER author confirms PREFLIGHT PASS + SMOKE_GATE PASS, write:
   # /home/bn/uarcap_pkg2_runtime/gates/AUTHOR_FORMAL_APPROVAL.json
   # {"approved": true, "approved_by": "AUTHOR", "approved_utc": "<ISO-UTC>"}
   # Then install the isolated 30-min systemd watchdog and start the formal queue (~7.2 GPU hours total: G1 T7V1/T1V7 + 5-model E-Real):
   bash scripts/install_pkg2_services.sh
   systemctl --user start uarcap-pkg2-runner.service

5. After runtime_state_formal.json reaches status == COMPLETED (or PARTIAL_WITH_FAILURES):
   bash scripts/analyze_and_package.sh
   # Commit ONLY the leak-free delivery artifacts (analysis JSONs, predictions, gates, receipts, watchdog logs, SHA256SUMS, RESULTS_INDEX.md; NEVER weights/videos/tarballs) to a new results branch:
   # codex/uarcap-pkg2-formal-results-<YYYYMMDD>
   # Push that branch and report the commit SHA, G1_2X2_FORMAL_ANALYSIS.json summary, and EREAL_FORMAL_ANALYSIS.json summary.
```
