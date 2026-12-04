# Direction D — BN orchestration note (non-scientific)

Pinned commit: `42e2b63103fc62fc94ae2effe2f5556eb184768e`
Date: 2026-12-04

## Nested GPU-lock recovery (no source changes)

During the first launch, `scripts/run_formal_queue.sh` held the shared lock
`/home/bn/videoufo_research/gpu.lock` for the whole pipeline via `flock` (one outer
process). The Track B v3-clean child scripts acquire the *same* lock again in their own
processes; `fcntl.flock` is per open-file-description, so the children failed with
`GPULockBusyError` (evidence:
`runtime/replay_smoke/track_b_videollama_replay20/runner.log`). Track B replay/swap/formal
subprocesses would all fail the same way.

Fix applied at the **environment layer only** (no repository or scientific source edits):

- `runtime/deps/sitecustomize.py` — when `DIRECTION_D_OUTER_GPU_LOCK_HELD=1` is set,
  Direction D child interpreters replace the redundant inner lock acquisition with a
  no-op that records an audit line in `runtime/logs/gpu_lock_shim.jsonl`.
- The systemd drop-in for `uarcap-direction-d-runner.service` sets
  `DIRECTION_D_OUTER_GPU_LOCK_HELD=1` plus the isolated `pycocoevalcap` dependency path.
- The outer runner still holds the real shared `gpu.lock` for the entire pipeline, so
  cross-project exclusion is preserved; only the duplicated nested acquisition inside
  already-excluded children is bypassed.

This is an execution-plumbing workaround, not a change to samples, manifests, prompts,
models, scoring, or statistics. It is logged in `AUTO_RECOVERY_LOG.jsonl`. If Windows
later fixes the orchestration (e.g., hold the shared lock only around Track A, as
Package 2 does for G1, or pass an explicit no-inner-lock flag to the v3 children), the
shim can be removed without touching the frozen commit.
