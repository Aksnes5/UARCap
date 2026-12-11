# Failure and Blocker Report

Generated (UTC): `2026-12-11T13:33:11.441608+00:00` — **current snapshot only**. Historical incidents are in section 4.

## 1. Current engineering failures

| task | failure | attempts | GPU h | last event |
|---|---|---:|---:|---|
| — | — | — | — | — |

- DAG state counts: `{'COMPLETE_VERIFIED': 74, 'RUNNING': 1, 'PENDING': 122, 'READY': 52}`.
- FAILED tasks: **0**; BLOCKED_BY_DEPENDENCY: **0**; BLOCKED_BY_ASSET: **0**.
- P2 tokenizer engineering failure currently blocks **0** tasks.

## 2. Current blocked groups by reason

- none

- P9 VidHalluc remains independently asset-blocked: `/home/bn/uarcap_q2_runtime/vidhalluc/ach_mcq_shared600.json`, `/home/bn/uarcap_direction_d_runtime/manifests/track_b_shared600_manifest.json`, `/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_video_fp16.npy`, `/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_imgfeat_fp16.npy`, `/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_ids.txt`. The tokenizer fix does not supply these assets.

## 3. Worker health (from this snapshot)

- Worker PID `2210664`; alive=`True`; heartbeat age `2472.2` s; current task `prep__p2_formal_qfes_assets`; task status `RUNNING`.
- GPU util `4.0`%; memory `1860.0` / `49140.0` MiB.
- Worker is alive; no false-alive anomaly detected by the deterministic checks.
- A task that is legitimately long (e.g. `prep__p2_formal_qfes_assets`) is NOT declared stalled while its process keeps consuming CPU; see `watchdog.py` CPU-progress guard.

## 4. Historical incidents (resolved; audit only, NOT current status)

1. **P2 tokenizer `TypeError` (2026-12-10T02:16:38Z).** RESOLVED: compatibility fix on branch `fix/uarcap-v3-p2-tokenizer-compat-20261211` (`ac3bd52`); the real dev300 four-tier gate PASSED on 2026-12-11T08:03:30Z (QFES 65.5384 vs original k7 64.1653, +1.3731). See `P2_TOKENIZER_ROOT_CAUSE.md`, `P2_GATE_RESULT.json`.
2. **Worker exit (2026-12-11T08:54:10Z).** RESOLVED: watchdog classified a legitimate long prep task as a stall (no sample heartbeat, momentary GPU 0%) and sent SIGTERM; the `nohup` restart was then killed by systemd `KillMode=control-group`. Recovery completed 2026-12-11T12:51:58Z. See `WORKER_EXIT_ROOT_CAUSE.md`, `WORKER_RECOVERY_RECEIPT.json`.
3. **Watchdog recovery mechanism failure (2026-12-11).** RESOLVED: restart now uses a detached `systemd-run` transient unit, 5-minute patrol, CPU-progress guard, verified fixed-code preflight, GPU-lock preflight, backoff and CRITICAL. See `WATCHDOG_ROOT_CAUSE.md`, `WATCHDOG_FIX.diff`, `WATCHDOG_TEST_REPORT.json`.
4. **Milestone-delivery refspec bug.** RESOLVED earlier: `stage_deliver.sh` pushes with the full refname and verifies the remote SHA.

## 5. Asset blockers

- P9 VidHalluc remains independently asset-blocked: `/home/bn/uarcap_q2_runtime/vidhalluc/ach_mcq_shared600.json`, `/home/bn/uarcap_direction_d_runtime/manifests/track_b_shared600_manifest.json`, `/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_video_fp16.npy`, `/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_imgfeat_fp16.npy`, `/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_ids.txt`. The tokenizer fix does not supply these assets.
- SP02 shard-invariance gate was 27/30, so shard resume remains disabled by the frozen protocol; this does not block the current core prep task.

## 6. Delivery

- Live-status branch `bn/uarcap-v3-stage1-preflight-20261206` is pushed every 30 minutes by `uarcap-v3-stage-deliver.timer`.
- Automatic research recovery is independent of any LLM: `uarcap-v3-watchdog.timer` (5 min) + deterministic Python policy.
