# BN Ubuntu Server Minimal Execution Prompt — UARCap Package 2 (Optimized)

> **Operational Discipline:** All scientific design, manifests, protocols, code, tests, watchdog progress patrol, and automatic post-queue validation/analysis/packaging have been frozen and verified on Windows. Do **NOT** redesign experiments, edit manifests, expand sample sizes, alter scoring rules, delete existing runtime artifacts (`rm -rf` is forbidden), or touch Route F (`/home/bn/uarcap_route_f_*`) or frozen B+ (`final_v2_3_1_bplus_submission/`).

## Copy-Paste Prompt for BN Server Agent

Replace `<PINNED_COMMIT_SHA>` with the exact 40-character commit SHA delivered in the final handoff message (verified against `codex/uarcap-final-strengthening-package2`).

```text
Execute the frozen UARCap Package 2 (Optimized) GPU run on this BN Ubuntu RTX A6000 server strictly following the 5 steps below. Do NOT redesign experiments, modify manifests, modify statistical code, run destructive rm -rf, reuse stale-commit/mock receipts, or touch Route F or v2.3.1 B+.

PINNED_SHA="<PINNED_COMMIT_SHA>"
DEPLOY_DIR="/home/bn/uarcap_pkg2_deploy"
RT_DIR="/home/bn/uarcap_pkg2_runtime"

1. Inspect & safely deploy pinned exact commit (NO unconditional rm -rf; protect any existing deploy/runtime):
   if [ -d "$DEPLOY_DIR/.git" ]; then
     git -C "$DEPLOY_DIR" status --short
     # If working tree has uncommitted edits, STOP and report before proceeding.
     test -z "$(git -C "$DEPLOY_DIR" status --porcelain)"
     git -C "$DEPLOY_DIR" sparse-checkout set research/uarcap_pkg2_strengthening
     git -C "$DEPLOY_DIR" fetch --depth 1 origin "$PINNED_SHA"
     git -C "$DEPLOY_DIR" checkout --detach "$PINNED_SHA"
   elif [ -e "$DEPLOY_DIR" ]; then
     echo "ERROR: $DEPLOY_DIR exists and is not a git repo; inspect/archive manually without rm -rf." && exit 2
   else
     git clone --filter=blob:none --sparse --no-checkout https://github.com/Aksnes5/UARCap.git "$DEPLOY_DIR"
     git -C "$DEPLOY_DIR" sparse-checkout set research/uarcap_pkg2_strengthening
     git -C "$DEPLOY_DIR" fetch --depth 1 origin "$PINNED_SHA"
     git -C "$DEPLOY_DIR" checkout --detach "$PINNED_SHA"
   fi
   cd "$DEPLOY_DIR/research/uarcap_pkg2_strengthening"
   test "$(git rev-parse HEAD)" = "$PINNED_SHA"
   sha256sum -c PKG2_SHA256SUMS.txt

   # Inspect & protect existing runtime directory (never silently reuse old-commit/mock gates):
   if [ -d "$RT_DIR" ]; then
     ls -la "$RT_DIR" "$RT_DIR/gates" 2>/dev/null || true
     # If previous gates/state belong to a different commit SHA or mock run, archive them non-destructively:
     # TS=$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$RT_DIR/archive_$TS" && mv "$RT_DIR/gates" "$RT_DIR/runtime_state_"* "$RT_DIR/archive_$TS/" 2>/dev/null || true
   fi

2. Run read-only preflight gate (verifies pinned SHA, PKG2_SHA256SUMS, all 6 frozen EVCap/A1/A7/frame-TSV SHAs, Java+PTBTokenizer+CIDEr, GPU, disk, paths):
   UARCAP_PKG2_EXPECTED_SHA="$PINNED_SHA" bash scripts/preflight.sh
   cat "$RT_DIR/gates/PREFLIGHT_RECEIPT.json"
   # If status != PASS, STOP immediately and report blocking_reasons without modifying files.

3. Run technical GPU smoke gate (checks ONLY technical parse/VRAM/format invariants; stamps git_commit_sha & REAL_GPU_SMOKE_GATE):
   bash scripts/run_smoke_gate.sh
   cat "$RT_DIR/gates/SMOKE_GATE_RECEIPT.json"
   # If gate_status != PASS, STOP immediately and report failing checks.

4. Wait for explicit author approval pinned to "$PINNED_SHA", then install isolated services and start formal runner (~7.2 GPU h; auto-validates, analyzes, indexes, packages, and writes FINAL_DELIVERY_STATUS.json upon exit):
   # Only AFTER author confirms PREFLIGHT PASS + SMOKE_GATE PASS for "$PINNED_SHA", write:
   # /home/bn/uarcap_pkg2_runtime/gates/AUTHOR_FORMAL_APPROVAL.json
   # {"approved": true, "approved_by": "AUTHOR", "approved_git_sha": "<PINNED_COMMIT_SHA>", "approved_utc": "<ISO-UTC>"}
   bash scripts/install_pkg2_services.sh
   systemctl --user start uarcap-pkg2-runner.service

5. After /home/bn/uarcap_pkg2_runtime/delivery/FINAL_DELIVERY_STATUS.json appears:
   cat /home/bn/uarcap_pkg2_runtime/delivery/FINAL_DELIVERY_STATUS.json
   cat /home/bn/uarcap_pkg2_runtime/delivery/RESULTS_INDEX.md
   # Commit ONLY leak-free delivery artifacts (analysis JSONs, predictions, gates, receipts, watchdog logs, RESULTS_INDEX.md, FINAL_DELIVERY_STATUS.json, SHA256SUMS; NEVER weights/videos/tarballs) to a new results branch:
   # codex/uarcap-pkg2-formal-results-<YYYYMMDD>
   # Push that branch and report the commit SHA, FINAL_DELIVERY_STATUS.json, G1_2X2_FORMAL_ANALYSIS.json, and EREAL_FORMAL_ANALYSIS.json summaries.
```
