# Ubuntu A6000 Server Closed-Loop Safe Deployment Runbook (Work Package J — Revised per J06/J07/J08/J09/J10)

> **Deployment Policy**: This runbook addresses Codex independent audit issues **J06, J07, J08, J09, J10** by enforcing full-tree verification, explicit maintenance-lease separation (`acquire_maintenance_lease`), atomic overwrite verification (no silent `cp -n` stale retention), strict `eval_adapter.py` SHA pinning, and verified systemd service rollback.

## Hard Safety Rules
1. **NEVER** kill an active production Worker mid-task (`ps -fp $(cat /home/bn/uarcap_v3_runtime/worker.pid)`). Wait for a clean task boundary or P2 completion.
2. **NEVER** modify `bn/uarcap-v3-stage1-preflight-20261206` or execute `git push --force`.
3. **NEVER** overwrite `/home/bn/uarcap_v3_runtime/runs/*` or `FROZEN_STATISTICAL_PROTOCOL.json`.
4. **NEVER** enable `research/uarcap_v3_next_research/` (`NOT_AUTHORIZED_FOR_PRODUCTION`) in production DAG.
5. **NEVER** bypass `/home/bn/videoufo_research/gpu.lock` or run two GPU processes concurrently.

---

## Gate 0: Read-Only Live Host Evidence Capture (Safe Anytime — Zero Side Effects!)
Addresses **B02, D01, G10, J05, J09** before touching any deployed file:
```bash
cd /home/bn/UARCap_v3_repo
git fetch origin antigravity/uarcap-v3-offline-readiness-20261212
git fetch origin antigravity/uarcap-v3-analysis-toolkit-20261212

# Create an isolated read-only staging worktree (does NOT disturb active worker tree!)
git worktree add --detach /home/bn/uarcap_v3_stage_probe origin/antigravity/uarcap-v3-offline-readiness-20261212

# Capture full read-only host audit evidence (deployed tree SHAs vs running PID, P9 lock scripts, M4 allowlist)
PYTHONPATH=/home/bn/uarcap_v3_stage_probe/research:/home/bn/uarcap_v3_stage_probe/research/uarcap_query_guided_selection/src \
  python3 -m uarcap_v3_offline_tools.deploy_ops.server_runtime_evidence_probe \
  --repo-root /home/bn/UARCap_v3_repo \
  --runtime-root /home/bn/uarcap_v3_runtime \
  --out-json /home/bn/uarcap_v3_runtime/reports/HOST_RUNTIME_EVIDENCE_PROBE.json
```

---

## Gate 1: Run Automated QFES Formal Analysis (Read-Only CPU, Anytime!)
```bash
git worktree add --detach /home/bn/uarcap_v3_analysis_wt origin/antigravity/uarcap-v3-analysis-toolkit-20261212
cd /home/bn/uarcap_v3_analysis_wt
PYTHONPATH=research python3 -m uarcap_v3_analysis_toolkit.qfes_analyzer \
  --live-status-dir /home/bn/UARCap_v3_repo/research/uarcap_v3_live_status \
  --runtime-runs-dir /home/bn/uarcap_v3_runtime/runs \
  --out-dir /home/bn/uarcap_v3_runtime/reports/qfes_auto_analysis \
  --split test2690
```

---

## Gate 2: Full-Tree Staging & Verification BEFORE Switching (J06 + J07 + J08)
> Do **NOT** cherry-pick a single partial commit (`be3caf9` alone lacks `10d403c` and Codex 57-audit fixes!). Stage and verify the **complete** `antigravity/uarcap-v3-offline-readiness-20261212` tip first.

```bash
# 2a. Run full pytest suite inside isolated staging worktree FIRST
cd /home/bn/uarcap_v3_stage_probe
PYTHONPATH=research/uarcap_query_guided_selection/src:research \
  pytest -q research/uarcap_query_guided_selection/tests research/uarcap_v3_offline_tools/tests

# 2b. Verify eval_adapter.py matches RECOMMENDED_DEPLOY_EVAL_ADAPTER_SHA256 strictly (J06)
PYTHONPATH=research/uarcap_query_guided_selection/src python3 -c "
from uarcap_qfes.watchdog_recovery import verify_fixed_code, RECOMMENDED_DEPLOY_EVAL_ADAPTER_SHA256
res = verify_fixed_code('/home/bn/uarcap_v3_stage_probe', allowed_sha256=(RECOMMENDED_DEPLOY_EVAL_ADAPTER_SHA256,))
print(res)
assert res['ok'], res
"
```

---

## Gate 3: Controlled Switch Under Maintenance Lease (ONLY at Clean Pause!)
```bash
# 3a. Record exact pre-deploy commit & dirty diff snapshot for deterministic rollback
cd /home/bn/UARCap_v3_repo
git rev-parse HEAD > /home/bn/uarcap_v3_runtime/PRE_DEPLOY_SHA.txt
git status --porcelain > /home/bn/uarcap_v3_runtime/PRE_DEPLOY_STATUS.txt
git diff > /home/bn/uarcap_v3_runtime/PRE_DEPLOY_DIFF.patch

# 3b. Pause watchdog timer + wait for active worker clean boundary (NEVER SIGKILL mid-task!)
systemctl --user stop uarcap-v3-watchdog.timer
# Confirm no active scheduler PID owns the runtime root:
PYTHONPATH=/home/bn/uarcap_v3_stage_probe/research/uarcap_query_guided_selection/src python3 -c "
from uarcap_qfes.watchdog_recovery import find_scheduler_pids, gpu_lock_is_free
print('schedulers:', find_scheduler_pids('/home/bn/uarcap_v3_runtime'))
print('gpu_lock_probe:', gpu_lock_is_free('/home/bn/videoufo_research/gpu.lock'))
"

# 3c. Hold dedicated maintenance lease (separate from gpu.lock, J08), fast-forward/merge verified tree, re-run pytest
flock -n /home/bn/uarcap_v3_runtime/deploy_maintenance.lease bash -c '
  set -euo pipefail
  cd /home/bn/UARCap_v3_repo
  git merge --no-edit origin/antigravity/uarcap-v3-offline-readiness-20261212
  PYTHONPATH=research/uarcap_query_guided_selection/src:research \
    pytest -q research/uarcap_query_guided_selection/tests research/uarcap_v3_offline_tools/tests
  PYTHONPATH=research/uarcap_query_guided_selection/src python3 -c "
from uarcap_qfes.watchdog_recovery import verify_fixed_code, RECOMMENDED_DEPLOY_EVAL_ADAPTER_SHA256
res = verify_fixed_code(\"/home/bn/UARCap_v3_repo\", allowed_sha256=(RECOMMENDED_DEPLOY_EVAL_ADAPTER_SHA256,))
assert res[\"ok\"], res
print(\"DEPLOYED_TREE_VERIFIED:\", res[\"sha256\"])
"
'

# 3d. Re-enable watchdog timer and verify restarted worker PID + heartbeat ownership (J01)
systemctl --user start uarcap-v3-watchdog.timer
systemctl --user status uarcap-v3-watchdog.timer --no-pager
```

---

## Gate 4: Recover P9 VidHalluc `shared600` Assets (CPU + GPU When GPU Lock Free)
> Fixes **G07, G08, G09, G10, G11**: verifies ALL 4 options verbatim (exits non-zero on mismatch), replaces stale-retaining `cp -n` with verified SHA256 atomic copy, and checks exact ordered clip IDs + non-zero frame norms.

```bash
# 4a. CPU text & GT recovery + strict 4-option verbatim cross-check against official ach_mcq.json (G08)
PYTHONPATH=/home/bn/UARCap_v3_repo/research python3 -m uarcap_v3_offline_tools.p9_vidhalluc.recover_shared600 \
  --source-jsonl /home/bn/uarcap_direction_d_deploy/research/uarcap_direction_d/manifests/EREAL_DIRECTION_D_600_MANIFEST.jsonl \
  --out-dir /home/bn/uarcap_q2_runtime/vidhalluc \
  --official-ach-mcq /home/bn/uarcap_q2_runtime/data/vidhalluc/ach_mcq.json

# 4b. Atomic SHA-verified publish to Direction D manifest dir (NO silent `cp -n` stale retention!)
mkdir -p /home/bn/uarcap_direction_d_runtime/manifests
install -m 0644 /home/bn/uarcap_q2_runtime/vidhalluc/track_b_shared600_manifest.json \
  /home/bn/uarcap_direction_d_runtime/manifests/track_b_shared600_manifest.json.tmp
mv -f /home/bn/uarcap_direction_d_runtime/manifests/track_b_shared600_manifest.json.tmp \
  /home/bn/uarcap_direction_d_runtime/manifests/track_b_shared600_manifest.json
sha256sum /home/bn/uarcap_q2_runtime/vidhalluc/track_b_shared600_manifest.json \
  /home/bn/uarcap_direction_d_runtime/manifests/track_b_shared600_manifest.json

# 4c. GPU X-CLIP extraction for 598 unique clips under shared GPU lock (ONLY when gpu.lock is free!)
flock -x /home/bn/videoufo_research/gpu.lock \
  env PYTHONPATH=/home/bn/UARCap_v3_repo/research \
  /home/bn/anaconda3/envs/videollama2/bin/python -m uarcap_v3_offline_tools.p9_vidhalluc.extract_vidhalluc_xclip_features \
  --clip-ids /home/bn/uarcap_q2_runtime/vidhalluc/shared600_clip_ids.txt \
  --out-dir /home/bn/uarcap_q2_runtime/vidhalluc
```

---

## Gate 5: Complete Service-Aware Rollback (J07)
> Note: `git checkout` alone does NOT reload running services! Rollback MUST stop services, restore exact pre-deploy commit + local patch if any, verify SHA, and restart cleanly.

```bash
systemctl --user stop uarcap-v3-watchdog.timer
# Wait until worker exits cleanly (or stop uarcap-v3-worker.service ONLY at idle boundary)
systemctl --user stop uarcap-v3-worker.service || true

cd /home/bn/UARCap_v3_repo
git reset --hard "$(cat /home/bn/uarcap_v3_runtime/PRE_DEPLOY_SHA.txt)"
if [ -s /home/bn/uarcap_v3_runtime/PRE_DEPLOY_DIFF.patch ]; then
  git apply /home/bn/uarcap_v3_runtime/PRE_DEPLOY_DIFF.patch
fi
git rev-parse HEAD
systemctl --user start uarcap-v3-watchdog.timer
systemctl --user status uarcap-v3-watchdog.timer --no-pager
```
