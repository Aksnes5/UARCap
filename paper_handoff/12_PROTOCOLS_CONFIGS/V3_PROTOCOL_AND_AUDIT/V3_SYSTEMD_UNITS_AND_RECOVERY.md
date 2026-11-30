# V3 systemd units and unattended recovery

**Verified:** 2026-11-30 01:32 CST
**Scope:** user-level systemd only; no root/sudo changes; no server reboot.

## Units

### `uarcap-v3-runner.service`

- Path: `~/.config/systemd/user/uarcap-v3-runner.service`
- Type: `simple`
- `ExecStart`: frozen vLLM-environment Python running `v3_runner.py`
- `Restart=on-failure`, `RestartSec=30`
- Enabled; active with one runner PID.
- It owns GPU task scheduling. It does not start a second GPU task while another
  V3 GPU task or an external GPU process is active.

### `uarcap-v3-maintenance.timer` / `.service`

- Path: `~/.config/systemd/user/uarcap-v3-maintenance.{timer,service}`
- `OnUnitActiveSec=30min`, `Persistent=true`
- Runs `v3_maintenance.py` (runtime path).
- Checks runner liveness, heartbeat age, GPU/lock state, task counts, and report
  composition. It never kills a GPU job.
- It includes a bounded, full-run-only retry path: if the fixed Video-LLaMA full
  task is not active, has fewer than 11,860 rows, and is marked `FAILED`/`COMPLETED`,
  it resets only that task to `READY` and restarts the runner. The prediction file is
  append-only, so a retry resumes. Maximum 3 retries with 30/60/120-minute backoff;
  after the cap it blocks only the dependent eval and lets final deliverables run.
- While final tasks are pending it skips the final report composer so a premature
  snapshot cannot be mistaken for the final one.

### `uarcap-v3-capst-retry.service`

- Path: `~/.config/systemd/user/uarcap-v3-capst-retry.service`
- Type: `oneshot`; enabled; 5 h timeout; `Restart=on-failure`.
- Waits for the four bounded frame pilots to reach terminal states, then stops the
  runner, reopens only the adapted CapST task and final deliverables, and restarts
  the runner. This is the recovery for the first CapST engine failure caused by a
  missing `libnvrtc-builtins.so.13.0` under the old runner environment.
- The runner unit now sets `CUDA_HOME=/usr/local/cuda-12.4` and
  `LD_LIBRARY_PATH` including the frozen environment's `nvidia/cu13/lib`; the
  builtins library was verified to load with the new environment.

### `uarcap-v3-postfull.service`

- Path: `~/.config/systemd/user/uarcap-v3-postfull.service`
- Type: `oneshot`; `TimeoutStartUSec=10h`; `Restart=on-failure`.
- Enabled and active.
- Waits for the fixed Video-LLaMA full receipt, waits up to 10 minutes for the CPU
  evaluator artifact (fallback runs it if absent), stops the runner briefly, repairs
  queue/state terminal bookkeeping, and restarts the runner.
- It does not run a GPU model and does not start a second runner.

## Session persistence

- `loginctl show-user bn -p Linger` → `Linger=yes`
- User manager state → `active`
- The runner and post-full coordinator are user services, so they survive SSH
  disconnect. No reboot is performed.

## Live checks

```text
systemctl --user is-active uarcap-v3-runner.service
systemctl --user is-active uarcap-v3-maintenance.timer
systemctl --user is-active uarcap-v3-postfull.service
systemctl --user list-timers uarcap-v3-maintenance.timer
systemctl --user show uarcap-v3-runner.service -p Restart -p NRestarts -p ExecMainPID
```

At verification time the runner was active, the maintenance timer was waiting for
its next 30-minute trigger, the post-full coordinator was active, and the single
GPU child was the fixed Video-LLaMA full run.

## Failure boundaries

- A dead runner is restarted by `Restart=on-failure` or by the maintenance timer.
- A partial Video-LLaMA full run is resumed once per maintenance cycle, not restarted
  from scratch.
- A CapST timeout terminates only that child; the final snapshot does not depend on
  CapST and still runs.
- No watchdog, Wi-Fi, SSH, remote-desktop, network, or root service is modified.
