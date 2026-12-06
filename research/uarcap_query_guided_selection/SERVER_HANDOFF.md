# Ubuntu A6000 Server Handoff Guide — UARCap V3.0

> [!CAUTION]
> **DO NOT LAUNCH FULL UNATTENDED GPU RUNS IMMEDIATELY UPON PULLING THIS BRANCH.**
> First complete Stage 1 Server Preflight (`SP01..SP10`), verify all server paths & receipts, and **wait for explicit independent review / user approval** before starting `scripts/start_v3_research.sh`.
> **FORBIDDEN ON SERVER**: Do NOT invent new algorithms, alter frozen QFES formulas/grids, loosen scientific gates, substitute MSR-VTT checkpoints for MSVD, or touch `codex/uarcap-v3.1.0-direction-d-integrated` / Direction D historical results.

## 1. Exact Frozen Checkout Commands (Ubuntu Server)

```bash
cd /home/bn
git clone https://github.com/Aksnes5/UARCap.git UARCap_v3_repo || true
cd /home/bn/UARCap_v3_repo
git fetch origin antigravity/uarcap-120h-query-guided-selection
git checkout -B antigravity/uarcap-120h-query-guided-selection origin/antigravity/uarcap-120h-query-guided-selection
git rev-parse HEAD   # Confirm exact pinned commit SHA reported in the handoff message
```

## 2. Stage 1 Server Preflight Only (Safe Read-Only Audit)

```bash
export PYTHONPATH="/home/bn/UARCap_v3_repo/research/uarcap_query_guided_selection/src:${PYTHONPATH:-}"
/home/bn/anaconda3/envs/videollama2/bin/python \
  /home/bn/UARCap_v3_repo/research/uarcap_query_guided_selection/scripts/server_preflight.py \
  --mode server \
  --repo-root /home/bn/UARCap_v3_repo \
  --out /home/bn/uarcap_v3_runtime/preflight/PREFLIGHT_RECEIPT.json

cat /home/bn/uarcap_v3_runtime/preflight/PREFLIGHT_RECEIPT.json
```

Inspect every field in `PREFLIGHT_RECEIPT.json` against `SERVER_PREFLIGHT_REQUIRED.md` (`SP01..SP10`). Report any missing optional branch assets (`msrvtt_raw_top20_ok`, `fusion_p6_assets_ok`, `msvd_p7_assets_ok`, `vidhalluc_p9_assets_ok`) honestly — missing optional assets will be marked `BLOCKED_BY_ASSET` automatically without halting core P0–P5/P8/P10 runs.

## 3. Launch Unattended 120–168h Execution (ONLY After Review Sign-Off)

```bash
bash /home/bn/UARCap_v3_repo/research/uarcap_query_guided_selection/scripts/start_v3_research.sh
```

What `start_v3_research.sh` does:
1. Re-verifies Stage 1 server preflight and offline caches (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
2. Starts `run_task_worker.sh` in background respecting `/home/bn/videoufo_research/gpu.lock` (never force-killing unrelated jobs).
3. Installs and enables `uarcap-v3-watchdog.timer` (30-minute patrol cadence).
4. Delivers staged compact milestones (`M0..M15`) safely to results branch `bn/uarcap-v3-results-20261206` (Git network failures queue to `GIT_DELIVERY_QUEUE.json` as `PENDING_RETRY` and never interrupt GPU runs).
5. Upon DAG terminal completion (`ALL_COMPLETE_VERIFIED`, `COMPLETE_WITH_SCIENTIFIC_OR_ASSET_BLOCKS`, or `PARTIAL_COMPLETE_WITH_FAILURES`), writes `FINAL_RUN_RECEIPT.json`, releases own runner lock, and **automatically stops & disables `uarcap-v3-watchdog.timer`**.

## 4. Monitoring Commands (Read-Only)

```bash
cat /home/bn/uarcap_v3_runtime/WATCHDOG_LATEST.json
tail -n 50 /home/bn/uarcap_v3_runtime/logs/worker_stdout.log
systemctl --user status uarcap-v3-watchdog.timer
```
