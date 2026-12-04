"""Independent 30-minute watchdog patrol, stall detection, and bounded auto-restart for BN server."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from .io_utils import atomic_write_json, read_json, utcnow


def patrol_once(
    *,
    runtime_root: Path,
    state_path: Path,
    service_name: str = "uarcap-direction-d-runner.service",
    min_free_gb: float = 20.0,
    max_stall_patrols: int = 2,
    max_restarts: int = 3,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Perform one non-destructive watchdog patrol and emit patrol JSON + JSONL log."""
    wd_dir = runtime_root / "watchdog"
    wd_dir.mkdir(parents=True, exist_ok=True)
    last_path = wd_dir / "WATCHDOG_LAST_PATROL.json"
    prev = read_json(last_path) if last_path.exists() else {}

    state = read_json(state_path) if state_path.exists() else {"phase": "MISSING", "tasks": {}}
    usage = shutil.disk_usage(str(runtime_root if runtime_root.exists() else Path.cwd()))
    free_gb = round(usage.free / (1024 ** 3), 2)

    completed_n = sum(1 for t in state.get("tasks", {}).values() if t.get("status") == "COMPLETED")
    total_n = len(state.get("tasks", {}))
    phase = str(state.get("phase", "UNKNOWN"))
    signature = f"{phase}|{completed_n}/{total_n}|{state.get('updated_utc')}"

    stall_count = int(prev.get("consecutive_stalls", 0))
    restarts = int(prev.get("restarts_issued", 0))
    action = "NOOP_HEALTHY"

    if phase in ("FORMAL_DELIVERED", "MOCK_E2E_COMPLETED", "BLOCKED_BY_GATE"):
        stall_count = 0
        action = f"TERMINAL_{phase}"
    elif free_gb < min_free_gb:
        action = f"DISK_LOW_WARNING_{free_gb}GB"
    elif prev.get("progress_signature") == signature:
        stall_count += 1
        if stall_count >= max_stall_patrols and restarts < max_restarts:
            action = "RESTART_ISSUED_DRY_RUN" if dry_run else "RESTART_ISSUED"
            restarts += 1
            stall_count = 0
            if not dry_run:
                subprocess.run(["systemctl", "--user", "restart", service_name], check=False)
        elif stall_count >= max_stall_patrols:
            action = "MAX_RESTARTS_REACHED_HALT"
        else:
            action = f"STALL_OBSERVED_{stall_count}_OF_{max_stall_patrols}"
    else:
        stall_count = 0

    record = {
        "schema": "uarcap_direction_d.watchdog_patrol.v1",
        "utc": utcnow(),
        "phase": phase,
        "completed_tasks": completed_n,
        "total_tasks": total_n,
        "free_disk_gb": free_gb,
        "progress_signature": signature,
        "consecutive_stalls": stall_count,
        "restarts_issued": restarts,
        "action": action,
        "dry_run": dry_run,
    }
    atomic_write_json(last_path, record)
    with (wd_dir / "watchdog_patrol_log.jsonl").open("a", encoding="utf-8") as fh:
        import json

        fh.write(json.dumps(record) + "\n")
    return record
