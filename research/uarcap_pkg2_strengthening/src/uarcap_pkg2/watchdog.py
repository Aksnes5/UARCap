"""Independent 30-minute systemd watchdog for UARCap Package 2 (strictly isolated from Route F).

Does NOT require an active LLM session. Performs bounded auto-recovery (up to `max_restarts`)
for recoverable process drops via a real configured `restart_unit` (`systemctl --user start ...`)
or `restart_cmd`, while preventing double-starts, infinite restarts, or interference with any
other research jobs, and halting cleanly with `BLOCKED_EXTERNAL` on unrecoverable violations.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .io_utils import (
    append_jsonl_fsync,
    atomic_write_json,
    pid_is_alive,
    read_json,
    resolve_git_sha,
    sha256_file,
    utcnow,
)


def _systemd_unit_is_active(unit_name: str) -> bool:
    """Return True iff `systemctl --user is-active --quiet <unit_name>` succeeds."""
    if os.name == "nt":
        return False
    try:
        proc = subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", unit_name],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _queue_lock_is_held(lock_path: Path) -> bool:
    """Non-destructively probe whether the Package 2 queue lock is currently held."""
    if os.name == "nt" or not lock_path.exists():
        return False
    import fcntl

    fd = os.open(str(lock_path), os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


def run_watchdog_patrol(
    *,
    config_path: Path,
    package_root: Path,
    runtime_root: Path,
    run_mode: str = "formal",
    restart_unit: str | None = None,
    restart_cmd: list[str] | None = None,
    dry_run: bool = False,
    min_free_disk_gb_override: float | None = None,
) -> dict[str, Any]:
    cfg = read_json(config_path)
    min_disk_gb = (
        float(min_free_disk_gb_override)
        if min_free_disk_gb_override is not None
        else float(cfg["guards"]["min_free_disk_gb"])
    )
    max_restarts = int(cfg["guards"]["watchdog_max_restarts"])
    git_sha = resolve_git_sha(package_root)

    effective_restart_cmd = list(restart_cmd) if restart_cmd else (
        ["systemctl", "--user", "start", restart_unit] if restart_unit else None
    )

    wd_dir = runtime_root / "watchdog"
    wd_dir.mkdir(parents=True, exist_ok=True)
    last_p = wd_dir / "WATCHDOG_LAST_PATROL.json"
    log_p = wd_dir / "watchdog_patrol_log.jsonl"
    state_p = runtime_root / f"runtime_state_{run_mode}.json"
    queue_lock_p = runtime_root / "pkg2_queue.lock"

    prev_restarts = read_json(last_p).get("restart_count", 0) if last_p.exists() else 0
    action = "NOOP"
    status = "HEALTHY"
    reason: str | None = None
    restart_exec: dict[str, Any] | None = None

    # 1. Disk check
    probe = runtime_root if runtime_root.exists() else runtime_root.parent
    free_gb = round(shutil.disk_usage(probe).free / (1024.0 ** 3), 2) if probe.exists() else 0.0
    if free_gb < min_disk_gb:
        status = "BLOCKED_EXTERNAL"
        action = "HALT_LOW_DISK"
        reason = f"Free disk {free_gb} GB < required {min_disk_gb} GB"

    # 2. Manifest SHA-256 integrity guard
    if status == "HEALTHY":
        meta_p = package_root / "manifests" / "EREAL_MANIFEST_META.json"
        man_p = package_root / "manifests" / "EREAL_600_MANIFEST.jsonl"
        if meta_p.exists() and man_p.exists():
            exp_sha = read_json(meta_p)["formal_manifest_sha256"]
            act_sha = sha256_file(man_p, normalize_lf=True)
            if act_sha != exp_sha:
                status = "BLOCKED_EXTERNAL"
                action = "HALT_MANIFEST_SHA_MISMATCH"
                reason = f"Expected {exp_sha}, got {act_sha}"

    # 3. Runner state & liveness check (never overlaps active runner, never restarts terminal states)
    runner_status = "MISSING"
    alive = False
    unit_active = bool(restart_unit and _systemd_unit_is_active(restart_unit))
    lock_held = _queue_lock_is_held(queue_lock_p)

    if status == "HEALTHY":
        if not state_p.exists():
            if unit_active or lock_held:
                status = "HEALTHY"
                action = "RUNNER_STARTING_ACTIVE"
            else:
                status = "IDLE"
                action = "WAIT_FOR_RUNNER_START"
        else:
            st = read_json(state_p)
            runner_status = str(st.get("status", "UNKNOWN"))
            alive = pid_is_alive(st.get("pid"))
            if runner_status == "COMPLETED":
                status = "COMPLETED"
                action = "QUEUE_COMPLETE_STOP_WATCHING"
            elif runner_status == "PARTIAL_WITH_FAILURES":
                status = "PARTIAL_WITH_FAILURES"
                action = "TERMINAL_PARTIAL_WITH_FAILURES_NO_RESTART"
                reason = "Queue reached terminal PARTIAL_WITH_FAILURES after bounded task retries."
            elif unit_active or lock_held or (runner_status == "RUNNING" and alive):
                status = "HEALTHY"
                action = "RUNNER_ALIVE_CONTINUE"
            elif runner_status in ("RUNNING", "STOPPED") and not alive:
                if prev_restarts >= max_restarts:
                    status = "BLOCKED_EXTERNAL"
                    action = "HALT_RESTART_EXHAUSTED"
                    reason = f"Exceeded max_restarts={max_restarts}"
                elif dry_run:
                    prev_restarts += 1
                    status = "RECOVERING"
                    action = "DRY_RUN_WOULD_RESTART"
                elif not effective_restart_cmd:
                    status = "ATTENTION_REQUIRED"
                    action = "NO_RESTART_CMD_CONFIGURED"
                    reason = "Runner dead but neither --restart-unit nor --restart-cmd was configured."
                else:
                    prev_restarts += 1
                    proc = subprocess.run(
                        effective_restart_cmd,
                        cwd=str(runtime_root),
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    restart_exec = {
                        "cmd": effective_restart_cmd,
                        "returncode": proc.returncode,
                        "stdout": proc.stdout.strip()[:500],
                        "stderr": proc.stderr.strip()[:500],
                    }
                    if proc.returncode == 0:
                        status = "RECOVERING"
                        action = "RESTART_RUNNER_DISPATCHED"
                    else:
                        status = "ATTENTION_REQUIRED"
                        action = "RESTART_COMMAND_FAILED"
                        reason = f"Restart command exited {proc.returncode}: {proc.stderr.strip()[:300]}"
            else:
                status = "ATTENTION_REQUIRED"
                action = f"TERMINAL_STATE_{runner_status}"

    patrol = {
        "schema": "uarcap_pkg2.watchdog_patrol.v1",
        "utc": utcnow(),
        "git_commit_sha": git_sha,
        "run_mode": run_mode,
        "status": status,
        "action": action,
        "reason": reason,
        "runner_status": runner_status,
        "runner_pid_alive": alive,
        "systemd_unit_active": unit_active,
        "queue_lock_held": lock_held,
        "configured_restart_cmd": effective_restart_cmd,
        "restart_exec": restart_exec,
        "free_disk_gb": free_gb,
        "restart_count": prev_restarts,
        "max_restarts": max_restarts,
    }
    atomic_write_json(last_p, patrol)
    append_jsonl_fsync(log_p, patrol)
    return patrol
