# BN Server Agent — Minimal Execution Prompt for UARCap Route F

> **Purpose:** Copy-paste this minimal prompt to the BN server agent after the local development commit is pushed. All code, frozen manifests, parsers, statistics, watchdog units, and tests are already complete — **do NOT write new features or modify the scientific protocol on the server.**

---

```text
Execute UARCap Route F (cross-protocol external evidence uptake on VidHalluc with frozen Video-LLaMA/EVCap-7B) using ONLY the pre-built, locally tested code on GitHub. Do NOT modify frozen historical data, checkpoints, network/Wi-Fi watchdogs, ToDesk, Sunlogin, Legal RAG, or V3/V4 directories. Zero new human annotation or manual caption adjudication.

1. PINNED SOURCE & DEPLOYMENT
   - Repository: https://github.com/Aksnes5/UARCap.git
   - Branch: codex/uarcap-route-f-cross-protocol
   - Pinned Commit SHA: <PASTE_EXACT_FINAL_COMMIT_SHA_FROM_HANDOFF_REPORT>
   - Deploy Dir: /home/bn/uarcap_route_f_deploy
   - Runtime Output Root: /home/bn/uarcap_route_f_runtime
   - Python: /home/bn/anaconda3/envs/videollama2/bin/python

   Commands:
     git clone --branch codex/uarcap-route-f-cross-protocol --single-branch https://github.com/Aksnes5/UARCap.git /home/bn/uarcap_route_f_deploy
     cd /home/bn/uarcap_route_f_deploy
     git checkout <PASTE_EXACT_FINAL_COMMIT_SHA_FROM_HANDOFF_REPORT>
     test "$(git rev-parse HEAD)" = "<PASTE_EXACT_FINAL_COMMIT_SHA_FROM_HANDOFF_REPORT>"
     cd /home/bn/uarcap_route_f_deploy/research/uarcap_route_f

2. PREFLIGHT (REQUIRED FIRST)
     bash scripts/preflight.sh
     cat /home/bn/uarcap_route_f_runtime/gates/PREFLIGHT_RECEIPT.json
   STOP IMMEDIATELY if status != "PASS". Report blocking_reasons; do NOT download weights or alter manifests.

3. GPU TECHNICAL PILOT (40 disjoint videos x 12 outputs = 480 outputs, ~15 min on RTX A6000)
     bash scripts/run_route_f_pilot.sh
     cat /home/bn/uarcap_route_f_runtime/pilot/PILOT_GATE_RECEIPT.json
     bash scripts/analyze_route_f.sh pilot
   STOP IMMEDIATELY after pilot and report PILOT_GATE_RECEIPT.json to the author.
   - If gate_status != "PASS", STOP (only non-protocol engineering bugs may be fixed with author approval; never change model, items, parser vocab, or primary estimand D).
   - Do NOT start formal execution without explicit author authorization!

4. GATED FORMAL EXECUTION (ONLY AFTER AUTHOR CONFIRMS THRESHOLDS & AUTHORIZES APPROVAL FILE)
   Write /home/bn/uarcap_route_f_runtime/gates/AUTHOR_FORMAL_APPROVAL.json with:
     {"approved": true, "approved_by": "AUTHOR", "approved_utc": "<UTC>", "formal_manifest_sha256": "d947502273662653047518a7ab94ab99f31319251bbd1d7cdb08a7cac048b3d7", "confirmed_formal_n": 800, "confirmed_precision_target_pp": 5.0, "confirmed_equivalence_bound_pp": 5.0, "confirmed_include_pos": true}
   (If author selects core 8n without POS, pass `--core-only` to run_route_f_formal.sh.)

   Install user-level systemd runner + 30-min offline watchdog (no sudo, no LLM dependency) and start:
     bash scripts/install_route_f_services.sh --check-only
     bash scripts/install_route_f_services.sh --install-only
     bash scripts/install_route_f_services.sh --start-formal

   Manual/auto resume if ever interrupted (append-only, never overwrites completed rows):
     bash scripts/resume_route_f.sh formal

5. AUTOMATED ANALYSIS & LEAK-FREE PACKAGING (AFTER FORMAL STATUS == COMPLETED)
     bash scripts/analyze_route_f.sh formal
     bash scripts/package_route_f_results.sh
   Verify delivery archive + *_SHA256SUMS.txt in /home/bn/uarcap_route_f_runtime/delivery/.
   Return ONLY lightweight receipts, predictions, traces, analysis JSON, and delivery tar.gz (NEVER upload checkpoints, videos, tokens, keys, or private logs).

6. HARD STOPPING CONDITIONS
   - Preflight BLOCKED_EXTERNAL (missing weights/videos/SHA mismatch/disk < 20 GB).
   - Pilot gate FAIL (tensor mismatch, truncation, token 29871 hit, VRAM > 40,960 MiB, or caption validity/coverage/ambiguity failure).
   - Missing AUTHOR_FORMAL_APPROVAL.json.
   - Watchdog marks BLOCKED_EXTERNAL or FAILED_EXHAUSTED_RETRIES (max 3 bounded retries).
   - Never kill foreign GPU jobs on /home/bn/videoufo_research/gpu.lock.
   - Never alter primary estimand D = I_caption - I_QA, never expand sample size using RESERVE items after seeing formal results, and report null or inconclusive intervals honestly.
```
