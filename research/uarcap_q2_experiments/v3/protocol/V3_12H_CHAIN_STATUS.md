# V3 12-hour unattended chain — live status

**Generated:** 2026-11-30 01:30 CST (2026-11-29 17:30 UTC)
**Mode:** zero new human annotation; no new dataset; no network/service changes outside the V3 chain.

## Current state

| Item | State |
|---|---|
| Runner | `uarcap-v3-runner.service` active, enabled, `Restart=on-failure` |
| Maintenance | `uarcap-v3-maintenance.timer` active, 30-minute period, `Persistent=true` |
| Post-full coordinator | `uarcap-v3-postfull.service` active (oneshot), enabled, `Restart=on-failure` |
| Linger | `yes`; user session state `active` |
| Stop request | absent |
| 01:53 timer | **PASS**: `01:53:10` start, `01:53:11` finish, exit 0; one runner, one GPU job, no recovery |
| Next timer | `02:23:10` CST |
| GPU owner | one fixed Video-LLaMA full process; 16,552 MiB resident |
| Full progress | **COMPLETED**: 11,860 / 11,860 rows; 0 errors; 0 parse failures |
| Full evaluator | COMPLETED: NEG−A0 −2.08 pp; source-cluster 95% CI [−2.79, −1.34]; Holm p = 5.35e−8 |
| Adapted CapST | first engine attempt failed: missing `libnvrtc-builtins.so.13.0`; runner unit fixed with CUDA/NVRTC env; **retry running: 3/95 chunks, 0 parse failures** |
| Frame pilots | 32-frame Qwen COMPLETED 100 rows/0 errors (A0 50/50, NEG 49/50); 64-frame Qwen COMPLETED 40 rows/32 context-limit errors; both Video-LLaMA pilots FAILED at fixed 16-frame positional embedding |
| Planned next | CapST completion; final snapshot; final report; final paper |

## What is running

1. Fixed Video-LLaMA option-text full run: 2,783 items × five conditions, `--limit 2783`, fixed `item_id` order, no result-based selection.
2. The runner is the only GPU scheduler; no second GPU process is started while it is active.
3. A post-full oneshot waits for the full receipt, waits for the CPU evaluator artifact, then stops the runner briefly, patches stale terminal bookkeeping, and restarts it. This avoids a permanently idle runner after the full result.

## 12-hour reserve status

`V3_12H_UNATTENDED_EXECUTION_READY=CONDITIONAL` (full chain not yet finished; CapST is running)

The GPU chain is projected to cover the full run, the adapted CapST supplement, and four bounded 32/64-frame technical pilots. The adapted CapST has 3,021 unique caption-reference pairs (6,360 prediction rows); its throughput has not yet been measured, so a 12-hour GPU reserve cannot be certified from wall-clock evidence yet. The 6-hour CapST cap and 30-minute per-pilot caps bound the chain; if a cap is reached, the final report will show `FAILED/TIMEOUT` and will not invent rows.

This status will be updated only from real receipts. The exact string `V3_12H_UNATTENDED_EXECUTION_READY=YES` will be used only after:
- the full Video-LLaMA receipt is `COMPLETED` with 11,860 rows;
- the evaluator artifact exists;
- the adapted CapST run either completes or is formally bounded as incomplete;
- the 32/64-frame technical pilots either complete or fail with preserved receipts;
- the final snapshot is generated from those artifacts;
- the maintenance timer and runner are still active after the chain.

## Failure handling

- Full-run partial/failure: maintenance detects a non-active, below-expected full run and resets only that task to `READY`, then restarts the runner. Predictions are append-only and resume from the last successful row.
- CapST timeout: the runner's 6-hour timeout terminates it; the final snapshot still runs because it does not depend on CapST.
- Runner death: `Restart=on-failure` and the maintenance timer can restart it; no second runner is started while one is live.
- No task kills another project's GPU job; the shared GPU lock is used by every V3 GPU script.
