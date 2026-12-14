# Failure and Blocker Report

Generated (UTC): `2026-12-14T07:57:16.357722+00:00` — **current snapshot only**. Historical incidents are in section 4.

## 1. Current engineering failures

| task | failure | attempts | GPU h | last event |
|---|---|---:|---:|---|
| `p7__msvd_orig__f2a_random_span_seedA__k3` | UNHANDLED_EXCEPTION:OSError:Can't load tokenizer for 'vicuna-7b-v1.3'. If you were trying to load it from 'https://huggingface.co/models', make sure you don't have a local directory with the same name. Otherwise, make sure 'vicuna-7b-v1.3' is the correct path to a directory containing all relevant files for a LlamaTokenizer tokenizer. | 3 | 0.000 | 2026-12-14T05:16:54.880106+00:00 |
| `p7__msvd_orig__f2a_random_span_seedA__k5` | UNHANDLED_EXCEPTION:OSError:Can't load tokenizer for 'vicuna-7b-v1.3'. If you were trying to load it from 'https://huggingface.co/models', make sure you don't have a local directory with the same name. Otherwise, make sure 'vicuna-7b-v1.3' is the correct path to a directory containing all relevant files for a LlamaTokenizer tokenizer. | 3 | 0.000 | 2026-12-14T05:17:16.307239+00:00 |
| `p7__videoufo_full__f2a_random_span_seedA__k3` | UNHANDLED_EXCEPTION:OSError:Can't load tokenizer for 'vicuna-7b-v1.3'. If you were trying to load it from 'https://huggingface.co/models', make sure you don't have a local directory with the same name. Otherwise, make sure 'vicuna-7b-v1.3' is the correct path to a directory containing all relevant files for a LlamaTokenizer tokenizer. | 3 | 0.000 | 2026-12-14T05:18:40.714047+00:00 |
| `p7__videoufo_full__f2a_random_span_seedA__k5` | UNHANDLED_EXCEPTION:OSError:Can't load tokenizer for 'vicuna-7b-v1.3'. If you were trying to load it from 'https://huggingface.co/models', make sure you don't have a local directory with the same name. Otherwise, make sure 'vicuna-7b-v1.3' is the correct path to a directory containing all relevant files for a LlamaTokenizer tokenizer. | 3 | 0.000 | 2026-12-14T05:19:01.697295+00:00 |

- DAG state counts: `{'COMPLETE_VERIFIED': 125, 'PENDING': 50, 'BLOCKED_BY_DEPENDENCY': 21, 'BLOCKED_BY_ASSET': 5, 'FAILED': 4, 'RUNNING': 1, 'READY': 43}`.
- FAILED tasks: **4**; BLOCKED_BY_DEPENDENCY: **21**; BLOCKED_BY_ASSET: **5**.
- P2 tokenizer engineering failure currently blocks **0** tasks.

## 2. Current blocked groups by reason

- 12 tasks: `UPSTREAM_NON_RUNNABLE:gate__p6_fusion_decoupled_invariance`
- 6 tasks: `UPSTREAM_NON_RUNNABLE:gate__p9_vidhalluc_assets_and_manifest`
- 1 tasks: `UPSTREAM_NON_RUNNABLE:p6__msrvtt_orig__original__k7,p6__msrvtt_orig__f5_qfes_joint__k7,p6__msrvtt_orig__f2a_random_span_seedA__k7,p6__msrvtt_orig__original__k5,p6__msrvtt_orig__f5_qfes_joint__k5,p6__msrvtt_orig__f2a_random_span_seedA__k5,p6__videoufo_full__original__k7,p6__videoufo_full__f5_qfes_joint__k7,p6__videoufo_full__f2a_random_span_seedA__k7,p6__videoufo_full__original__k5,p6__videoufo_full__f5_qfes_joint__k5,p6__videoufo_full__f2a_random_span_seedA__k5`
- 1 tasks: `SP09_MSVD_XCLIP_QUERY_SCORER_MISSING_FOR_REAL_QFES:msvd_orig__f5_qfes_joint__k3.json`
- 1 tasks: `SP09_MSVD_XCLIP_QUERY_SCORER_MISSING_FOR_REAL_QFES:msvd_orig__f5_qfes_joint__k5.json`
- 1 tasks: `SP09_MSVD_XCLIP_QUERY_SCORER_MISSING_FOR_REAL_QFES:videoufo_full__f5_qfes_joint__k3.json`
- 1 tasks: `SP09_MSVD_XCLIP_QUERY_SCORER_MISSING_FOR_REAL_QFES:videoufo_full__f5_qfes_joint__k5.json`
- 1 tasks: `UPSTREAM_NON_RUNNABLE:p7__msvd_orig__original__k3`

- P9 VidHalluc remains independently asset-blocked: `/home/bn/uarcap_q2_runtime/vidhalluc/ach_mcq_shared600.json`, `/home/bn/uarcap_direction_d_runtime/manifests/track_b_shared600_manifest.json`, `/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_video_fp16.npy`, `/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_imgfeat_fp16.npy`, `/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_ids.txt`. The tokenizer fix does not supply these assets.

## 3. Worker health (from this snapshot)

- Worker PID `2210664`; alive=`False`; heartbeat age `1756.3` s; current task `p10__videoufo_500k__d__k5`; task status `ORPHAN_RUNNING`.
- GPU util `97.0`%; memory `21982.0` / `49140.0` MiB.
- **CRITICAL: worker is not alive; the DAG task is an orphan RUNNING and the GPU is idle since `2026-12-14T07:27:58.569582+00:00`. Automatic recovery must be verified.**
- A task that is legitimately long (e.g. `prep__p2_formal_qfes_assets`) is NOT declared stalled while its process keeps consuming CPU; see `watchdog.py` CPU-progress guard.

## 4. Historical incidents (resolved; audit only, NOT current status)

1. **P2 tokenizer `TypeError` (2026-12-10T02:16:38Z).** RESOLVED: compatibility fix on branch `fix/uarcap-v3-p2-tokenizer-compat-20261211` (`ac3bd52`); the real dev300 four-tier gate PASSED on 2026-12-11T08:03:30Z (QFES 65.5384 vs original k7 64.1653, +1.3731). See `P2_TOKENIZER_ROOT_CAUSE.md`, `P2_GATE_RESULT.json`.
2. **Worker exit (2026-12-11T08:54:10Z).** RESOLVED: watchdog classified a legitimate long prep task as a stall (no sample heartbeat, momentary GPU 0%) and sent SIGTERM; the `nohup` restart was then killed by systemd `KillMode=control-group`. Recovery completed 2026-12-11T12:51:58Z. See `WORKER_EXIT_ROOT_CAUSE.md`, `WORKER_RECOVERY_RECEIPT.json`.
3. **Watchdog recovery mechanism failure (2026-12-11).** RESOLVED: restart now uses a detached `systemd-run` transient unit, 5-minute patrol, CPU-progress guard, verified fixed-code preflight, GPU-lock preflight, backoff and CRITICAL. See `WATCHDOG_ROOT_CAUSE.md`, `WATCHDOG_FIX.diff`, `WATCHDOG_TEST_REPORT.json`.
4. **Milestone-delivery refspec bug.** RESOLVED earlier: `stage_deliver.sh` pushes with the full refname and verifies the remote SHA.
5. **M4 delivery safety-audit false positive (2026-12-11T13:54:33Z).** The secret audit matched `*token*` against the legitimate P5 method directory `fixed_mean_token_matched_ctrl`. RESOLVED IN CODE: `1df47f0` + 5 regression tests; M4 has no scientific dependents. Requeue is deferred to the next safe worker restart because the running worker has the pre-fix module loaded.

## 5. Asset blockers

- P9 VidHalluc remains independently asset-blocked: `/home/bn/uarcap_q2_runtime/vidhalluc/ach_mcq_shared600.json`, `/home/bn/uarcap_direction_d_runtime/manifests/track_b_shared600_manifest.json`, `/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_video_fp16.npy`, `/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_imgfeat_fp16.npy`, `/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_ids.txt`. The tokenizer fix does not supply these assets.
- SP02 shard-invariance gate was 27/30, so shard resume remains disabled by the frozen protocol; this does not block the current core prep task.

## 6. Delivery

- Live-status branch `bn/uarcap-v3-stage1-preflight-20261206` is pushed every 30 minutes by `uarcap-v3-stage-deliver.timer`.
- Automatic research recovery is independent of any LLM: `uarcap-v3-watchdog.timer` (5 min) + deterministic Python policy.
