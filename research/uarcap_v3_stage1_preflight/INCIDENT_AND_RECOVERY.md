# UARCap V3.0 — Autonomous Run Incident & Recovery Log

## 1. First takeover attempt (2026-12-06 14:29Z)

- Worker launched from a systemd `oneshot` service via `nohup`; SP01 failed with
  `Namespace object has no attribute 'random_seed'` in the execution adapter.
- The worker was also silently terminated when the oneshot service finished, because
  systemd cleaned the service cgroup (KillMode default). Diagnosis: worker died within
  60 s after the controller service completed.

## 2. Fixes

- Added the historical `random_seed=42` to `make_evcap_loader_args` in
  `src/uarcap_qfes/eval_adapter.py` (exact value used by the original eval script; no
  scientific change). Diff archived as `eval_adapter.random_seed_fix.diff`.
- Worker is now launched as an independent transient systemd unit
  (`systemd-run --user --unit=uarcap-v3-worker`), so controller exit cannot kill it.

## 3. NVIDIA driver mismatch (2026-12-07)

- Kernel module 580.178.04 was loaded while userspace libraries had been upgraded to
  580.196.07, so `nvidia-smi` and CUDA failed with "Driver/library version mismatch".
- Matching 580.178.04 userspace libraries are still installed. GPU access was restored
  without system changes or reboot by an isolated library directory
  `runtime/nvidia_580_178_libs` (soname symlinks) via `LD_LIBRARY_PATH`.
- Verified: `nvidia-smi` sees RTX A6000 and `torch.cuda.is_available() == True`.
- The path is injected into the worker transient unit, V3 watchdog drop-in, and stage
  delivery script. No driver package was modified.

## 4. Current state

- A fresh DAG state was started; the single GPU preflight is DAG stage0, running in the
  independent worker unit. No formal task starts unless the core gate passes.
- Stale failed DAG state archived under `archive_failed_preflight_20261207/` and
  `archive_worker_killed_by_cgroup_20261207/`.
- No scientific gate was bypassed; no algorithm or frozen protocol changed.

## 5. SP01 comparability finding and reuse decision (2026-12-07)

- Fresh SP01: 30/30 captions generated; faithful vs `model.eval()` only **25/30** exact.
- Same-ID comparison against the previous reproduction predictions: **23/30** exact.
- The original inference loop intentionally omits `model.eval()`, so outputs depend on
  RNG/dropout state; code-equivalent loops in different processes are not bitwise
  comparable.
- Per the instruction "if comparability cannot be proven, do not mix", historical
  prediction reuse was disabled for this run: the repo-root baseline source now keeps
  scripts/MANIFEST but no prediction files, so the reuse manifest reports zero eligible
  entries and the eight P0 tasks are re-executed by the V3 worker.
- Evidence: `REUSE_POLICY_DECISION.json`, `BASELINE_REPLAY_AUDIT.json`.
- No frozen algorithm/protocol was changed.

## 6. Reuse-disable and takeover hardening follow-ups

- The first attempt to disable reuse by replacing the repo symlink did not take effect
  (the symlink remained on the old results directory). The reuse source was rebuilt as
  `/home/bn/uarcap_v3_runtime/baseline_reuse_source_no_predictions` (scripts + MANIFEST,
  no prediction files) and the repo path was re-pointed to it.
- The source now lives outside the repository so worker git operations cannot remove it.
- Controller process detection originally used an unanchored `pgrep -f` pattern that
  matched the controller's own shell command text, producing a false "legacy eval still
  running" skip. It now uses an anchored interpreter pattern.

## 7. Fresh run reaches real P0 execution (2026-12-07 14:49Z)

- Worker `uarcap-v3-worker.service` relaunched at 14:09:12Z as an independent transient
  unit; the fresh stage0 completed at 14:12:46Z with `core_launch_gate_pass=true`,
  `reusable_baseline_count=0` and `SKIPPED_VALIDATED=0`.
- `prep__retrieval_chain_a_6scales` completed at 14:29:51Z (6 nested scales, 2,990
  queries each, Top-20, embedding equivalence `max_abs_diff=0.0`);
  `prep__rerank_chain_a_6scales` completed at 14:49:37Z.
- The first formal task, `p0__msrvtt_orig__original__k7` (one of the eight historical
  reuse candidates), started at 14:49:37Z and is running on the GPU. The worker is
  executing it under the V3 inference loop; no historical prediction was copied.
- No algorithm, frozen threshold, or statistical rule was changed.
