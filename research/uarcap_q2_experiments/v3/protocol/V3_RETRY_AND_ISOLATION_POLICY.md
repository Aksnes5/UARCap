# V3 retry, backoff, and isolation policy

**Scope:** only the V3 runner and its maintenance service. No other project, GPU job,
network service, or remote-desktop service is touched.

## Bounded full-run retry

The fixed Video-LLaMA full run is the only task with an automatic retry policy.

- Maximum automatic retries: **3**
- Base backoff: **1,800 s**
- Backoff for retry number `n` (0-indexed): `1800 * 2^n` seconds
  - retry 1: 30 min
  - retry 2: 60 min
  - retry 3: 120 min
- A retry is allowed only when:
  - no `run_vidhalluc_mcq_videollama.py` process for the full output is alive;
  - the append-only prediction file has fewer than 11,860 rows;
  - the state is `FAILED` or `COMPLETED` (never `RUNNING` with a live process);
  - the backoff since `last_retry_utc` has elapsed.
- Each retry increments `auto_retry_count` and records `last_retry_utc` in
  `state/V3_RUNNER_STATE.json`.
- On the fourth failure, the full task is set to `BLOCKED_EXTERNAL`, the dependent
  Video-LLaMA evaluation is blocked, the dependency is removed from
  `v3_final_snapshot`, and the runner is restarted so remaining legal work can run.

Implementation: `/home/bn/uarcap_q2_runtime/v3/services/v3_maintenance.py`
(`MAX_FULL_RETRIES`, `BASE_BACKOFF_SEC`).

## Deterministic failures

- CapST full: the first engine attempt failed because the runner service lacked
  `libnvrtc-builtins.so.13.0` in `LD_LIBRARY_PATH`. The runner unit now sets
  `CUDA_HOME=/usr/local/cuda-12.4` and the frozen `nvidia/cu13/lib` path. A one-shot
  `uarcap-v3-capst-retry.service` waits for the four frame pilots, reopens only the
  adapted CapST task and final deliverables, and restarts the runner. It is a single
  bounded recovery, not an infinite retry. The CapST task retains a 6-hour timeout.
- The first retry after the environment fix exposed a local helper bug: the parse
  retry concatenated a string to a `(system, prompt)` tuple. That was fixed in
  `capst_local_judge.py`; the task was reopened and restarted. This is a code fix,
  not a metric or row change.
- If the adapted CapST fails after this one recovery, it remains `FAILED`; final
  snapshot/report/paper do not depend on it.
- 32/64-frame pilots: no automatic retry. Each has a 30-minute timeout. A failure is
  preserved as evidence; final snapshot/report/paper do not depend on them.
- CPU evaluator/composer: no automatic GPU retry; deterministic errors are reported.

## Isolation

`v3_final_report` and `v3_final_paper` have no task dependencies. They run after the
main queue and explicitly state any missing result. `v3_final_snapshot` does not
depend on CapST or the frame pilots; if the full Video-LLaMA run is blocked, the
maintenance service removes the Video-LLaMA eval dependency so the snapshot still
runs with a missing-result note.

No failure path deletes successful predictions or rewrites a metric.
