"""Independent 30-minute systemd watchdog for UARCap Package 2 (strictly isolated from Route F).

Does NOT require an active LLM session. Performs bounded auto-recovery (up to 3 restarts)
for recoverable process drops, while halting cleanly with BLOCKED_EXTERNAL on unrecoverable
gate, SHA-256, or disk-space violations.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from .io_utils import (
    append_jsonl_fsync,
    atomic_write_json,
    pid_is_alive,
    read_json,
    sha256_file,
    utcnow,
)


def run_watchdog_patrol(
    *,
    config_path: Path,
    package_root: Path,
    runtime_root: Path,
    run_mode: str = "formal",
    restart_cmd: list[str] | None = None,
    dry_run: bool = False,
    min_free_disk_gb_override: float | None = None,
) -> dict[str, Any]:
    cfg = read_json(config_path)
    min_disk_gb = float(min_free_disk_gb_override) if min_free_disk_gb_override is not None else float(cfg["guards"]["min_free_disk_gb"])
    max_restarts = int(cfg["guards"]["watchdog_max_restarts"])

    wd_dir = runtime_root / "watchdog"
    wd_dir.mkdir(parents=True, exist_ok=True)
    last_p = wd_dir / "WATCHDOG_LAST_PATROL.json"
    log_p = wd_dir / "watchdog_patrol_log.jsonl"
    state_p = runtime_root / f"runtime_state_{run_mode}.json"

    prev_restarts = read_json(last_p).get("restart_count", 0) if last_p.exists() else 0
    action = "NOOP"
    status = "HEALTHY"
    reason = None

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

    # 3. Runner state & liveness check
    runner_status = "MISSING"
    alive = False
    if status == "HEALTHY":
        if not state_p.exists():
            status = "IDLE"
            action = "WAIT_FOR_RUNNER_START"
        else:
            st = read_json(state_p)
            runner_status = str(st.get("status", "UNKNOWN"))
            alive = pid_is_alive(st.get("pid"))
            if runner_status == "COMPLETED":
                status = "COMPLETED"
                action = "QUEUE_COMPLETE_STOP_WATCHING"
            elif runner_status == "RUNNING" and alive:
                status = "HEALTHY"
                action = "RUNNER_ALIVE_CONTINUE"
            elif runner_status in ("RUNNING", "STOPPED") and not alive:
                if prev_restarts >= max_restarts:
                    status = "BLOCKED_EXTERNAL"
                    action = "HALT_RESTART_EXHAUSTED"
                    reason = f"Exceeded max_restarts={max_restarts}"
                else:
                    prev_restarts += 1
                    status = "RECOVERING"
                    action = "DRY_RUN_WOULD_RESTART" if dry_run else "RESTART_RUNNER"
                    if (not dry_run) and restart_cmd:
                        subprocess.Popen(restart_cmd, cwd=str(runtime_root))
            else:
                status = "ATTENTION_REQUIRED"
                action = f"TERMINAL_STATE_{runner_status}"

    patrol = {
        "schema": "uarcap_pkg2.watchdog_patrol.v1",
        "utc": utcnow(),
        "run_mode": run_mode,
        "status": status,
        "action": action,
        "reason": reason,
        "runner_status": runner_status,
        "runner_pid_alive": alive,
        "free_disk_gb": free_gb,
        "restart_count": prev_restarts,
        "max_restarts": max_restarts,
    }
    atomic_write_json(last_p, patrol)
    append_jsonl_fsync(log_p, patrol)
    return patrol
