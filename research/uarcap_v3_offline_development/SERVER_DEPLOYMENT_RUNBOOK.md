# Ubuntu A6000 Server Minimal Safe Deployment Runbook (Work Package J)

## Hard Safety Rules
1. **NEVER** kill an active production Worker mid-task (`ps -fp $(cat /home/bn/uarcap_v3_runtime/worker.pid)`). Wait for a clean task boundary or P2 completion.
2. **NEVER** modify `bn/uarcap-v3-stage1-preflight-20261206` or execute `git push --force`.
3. **NEVER** overwrite `/home/bn/uarcap_v3_runtime/runs/*` or `FROZEN_STATISTICAL_PROTOCOL.json`.
4. **NEVER** enable `research/uarcap_v3_next_research/` (`NOT_AUTHORIZED_FOR_PRODUCTION`) in production DAG.

## Step 1: Read-Only Fetch & Dry-Run Preflight (Safe While Worker Is Running!)
```bash
cd /home/bn/UARCap_v3_repo
git rev-parse HEAD > /home/bn/uarcap_v3_runtime/PRE_DEPLOY_SHA.txt
git fetch origin antigravity/uarcap-v3-offline-readiness-20261212
git fetch origin antigravity/uarcap-v3-analysis-toolkit-20261212
git diff HEAD..origin/antigravity/uarcap-v3-offline-readiness-20261212 --stat -- research/uarcap_query_guided_selection/src/
```

## Step 2: Run Automated QFES Formal Analysis (Read-Only CPU, Anytime!)
```bash
git worktree add /home/bn/uarcap_v3_analysis_wt origin/antigravity/uarcap-v3-analysis-toolkit-20261212
cd /home/bn/uarcap_v3_analysis_wt
PYTHONPATH=research python3 -m uarcap_v3_analysis_toolkit.qfes_analyzer \
  --live-status-dir /home/bn/UARCap_v3_repo/research/uarcap_v3_live_status \
  --runtime-runs-dir /home/bn/uarcap_v3_runtime/runs \
  --out-dir /home/bn/uarcap_v3_runtime/reports/qfes_auto_analysis \
  --split test2690
```

## Step 3: Apply Verified Engineering Fixes (ONLY at Clean Pause / Between Phases!)
```bash
cd /home/bn/UARCap_v3_repo
# Cherry-pick WP-A engineering fixes commit (be3caf93d3e8bf2bd0a2ad77ed64658ae47e00e4) and verify pytest + watchdog code check
git cherry-pick be3caf93d3e8bf2bd0a2ad77ed64658ae47e00e4
PYTHONPATH=research/uarcap_query_guided_selection/src pytest -q research/uarcap_query_guided_selection/tests
PYTHONPATH=research/uarcap_query_guided_selection/src python3 -c "from uarcap_qfes.watchdog_recovery import verify_fixed_code; print(verify_fixed_code('/home/bn/UARCap_v3_repo'))"
```

## Step 4: Recover P9 VidHalluc `shared600` Assets (CPU 3s + GPU ~3m When GPU Lock Free)
```bash
# 4a. CPU text & GT recovery + official ach_mcq.json verbatim cross-check
PYTHONPATH=research python3 -m uarcap_v3_offline_tools.p9_vidhalluc.recover_shared600 \
  --source-jsonl /home/bn/uarcap_direction_d_deploy/research/uarcap_direction_d/manifests/EREAL_DIRECTION_D_600_MANIFEST.jsonl \
  --out-dir /home/bn/uarcap_q2_runtime/vidhalluc \
  --official-ach-mcq /home/bn/uarcap_q2_runtime/data/vidhalluc/ach_mcq.json

# 4b. Copy recovered track_b_shared600_manifest.json to expected Direction D manifest dir (non-destructive)
mkdir -p /home/bn/uarcap_direction_d_runtime/manifests
cp -n /home/bn/uarcap_q2_runtime/vidhalluc/track_b_shared600_manifest.json /home/bn/uarcap_direction_d_runtime/manifests/track_b_shared600_manifest.json

# 4c. GPU X-CLIP extraction for 598 unique clips (ONLY when /home/bn/videoufo_research/gpu.lock is free!)
/home/bn/anaconda3/envs/videollama2/bin/python -m uarcap_v3_offline_tools.p9_vidhalluc.extract_vidhalluc_xclip_features \
  --clip-ids /home/bn/uarcap_q2_runtime/vidhalluc/shared600_clip_ids.txt \
  --out-dir /home/bn/uarcap_q2_runtime/vidhalluc
```

## Step 5: Rollback (If Ever Needed)
```bash
cd /home/bn/UARCap_v3_repo && git checkout $(cat /home/bn/uarcap_v3_runtime/PRE_DEPLOY_SHA.txt)
```
