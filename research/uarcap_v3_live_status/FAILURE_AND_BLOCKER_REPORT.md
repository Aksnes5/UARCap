# Failure and Blocker Report

Generated (UTC): `2026-12-11T05:55:15.460565+00:00`

## 1. Engineering failure (real, unresolved)

| task | failure | attempts | GPU h | last event |
|---|---|---:|---:|---|
| `p2__dev300_qfes_gate_and_freeze` | UNHANDLED_EXCEPTION:TypeError:tokenize() got an unexpected keyword argument 'truncate' | 3 | 0.000 | 2026-12-10T02:16:38.000613+00:00 |

Root cause (code path, not a scientific result): the frozen execution adapter calls
`self._clip_tokenize(chunk, truncate=True)` in
`src/uarcap_qfes/eval_adapter.py:503`, but the tokenizer installed in the frozen server
environment does not accept the `truncate` keyword. The P2 gate exhausted its retries
(3 attempts) on 2026-12-10T02:16:38Z and is now `FAILED`.

Consequence: **93 tasks are `BLOCKED_BY_DEPENDENCY`**, including the entire P2 QFES grid,
P3 cross-scale QFES, P5 A3, P6 fusion, P7 MSVD, P8, and P9. No GPU work was lost; the
gate failed before any 2,990-video run started (0.0 GPU-h).

A safe repair would be a compatibility wrapper around the tokenizer call (accepting
`truncate` and forwarding the supported arguments) in the runtime adapter, followed by a
fresh P2 gate attempt. It is **not applied here** because the running worker must not be
modified or restarted, and the frozen scientific code/protocol must not be changed
without authorization.

## 2. Blocked groups by upstream

- 34 tasks: `UPSTREAM_NON_RUNNABLE:prep__p2_formal_qfes_assets`
- 16 tasks: `UPSTREAM_NON_RUNNABLE:prep__p3_cross_scale_qfes_assets`
- 14 tasks: `UPSTREAM_NON_RUNNABLE:gate__p7_msvd_authentic_assets`
- 12 tasks: `UPSTREAM_NON_RUNNABLE:gate__p6_fusion_decoupled_invariance`
- 6 tasks: `UPSTREAM_NON_RUNNABLE:gate__p9_vidhalluc_assets_and_manifest`
- 2 tasks: `UPSTREAM_NON_RUNNABLE:p2__dev300_qfes_gate_and_freeze`
- 1 tasks: `UPSTREAM_NON_RUNNABLE:p2__videoufo_full__f1_whole_budget__k7,p2__videoufo_full__f2a_random_span_seedA__k7,p2__videoufo_full__f2b_random_span_seedB__k7,p2__videoufo_full__f3_consensus_only__k7,p2__videoufo_full__f4_visual_only__k7,p2__videoufo_full__f5_qfes_joint__k7,p2__videoufo_full__f1_whole_budget__k5,p2__videoufo_full__f2a_random_span_seedA__k5,p2__videoufo_full__f2b_random_span_seedB__k5,p2__videoufo_full__f3_consensus_only__k5,p2__videoufo_full__f4_visual_only__k5,p2__videoufo_full__f5_qfes_joint__k5,p2__msrvtt_orig__f1_whole_budget__k7,p2__msrvtt_orig__f2a_random_span_seedA__k7,p2__msrvtt_orig__f2b_random_span_seedB__k7,p2__msrvtt_orig__f3_consensus_only__k7,p2__msrvtt_orig__f4_visual_only__k7,p2__msrvtt_orig__f5_qfes_joint__k7,p2__msrvtt_orig__f1_whole_budget__k5,p2__msrvtt_orig__f2a_random_span_seedA__k5,p2__msrvtt_orig__f2b_random_span_seedB__k5,p2__msrvtt_orig__f3_consensus_only__k5,p2__msrvtt_orig__f4_visual_only__k5,p2__msrvtt_orig__f5_qfes_joint__k5`
- 1 tasks: `UPSTREAM_NON_RUNNABLE:gate__qfes_extension_authorized`

## 3. Delivery failure (fixed in this audit)

The worker's milestone-delivery push used a malformed refspec
(`HEAD:bn/uarcap-v3-results-20261206`), so M1/M2/M3 stayed in
`GIT_DELIVERY_QUEUE.json` as `PENDING_RETRY` and never reached GitHub. This report's
delivery pipeline now pushes with the full refname
`HEAD:refs/heads/bn/uarcap-v3-results-20261206`, verifies the remote SHA, and only then
marks queued milestones delivered.

## 4. Asset blockers

- P9 VidHalluc shared600 manifest/GT/X-CLIP query bank are absent (SP10 blocked).
- SP02 shard-invariance gate was 27/30, so shard resume is disabled; this does not block
  core tasks.

## 5. Worker health

- Worker PID `2911202` alive; heartbeat age
  `1025.7` s; current task
  `prep__p4a__chain_c_manifests_retrieval_rerank`.
- No worker restart, kill, or duplicate launch was performed during this audit.
- No anomaly indicating a false-alive worker was found by the deterministic checks.
- Two PIDs can show the same `server_runner` argv: `2911202` (orchestrator) and a
  forked child (e.g. dataloader helper). The child's PPID is the orchestrator, it holds
  no DAG/event/heartbeat descriptors, and only one task is RUNNING in the DAG; it is not
  a second scheduler and no duplicate task execution was observed.
