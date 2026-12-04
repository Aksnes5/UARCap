"""Progress-aware 30-min watchdog for Direction D Extension queues (E1 & E2).

Strict invariants:
  - Never treats runner heartbeat as inference progress; inspects predictions.jsonl line count,
    output directory file sizes, log byte size, and GPU utilization/VRAM.
  - Never touches original Direction D systemd units, network, SSH, or other projects.
  - Bounded restarts (<= max_restarts); never bypasses failed scientific/smoke gates.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from uarcap_direction_d.io_utils import atomic_write_json, read_json, utcnow


def _count_lines(p: Path) -> int:
    if not p.exists():
        return 0
    with p.open("rb") as f:
        return sum(1 for _ in f)


def _query_gpu_stats() -> dict[str, Any]:
    if not shutil.which("nvidia-smi"):
        return {"available": False, "gpu_util_pct": None, "gpu_mem_mib": None}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip().splitlines()
        if out:
            u, m = [float(x.strip()) for x in out[0].split(",")[:2]]
            return {"available": True, "gpu_util_pct": u, "gpu_mem_mib": m}
    except Exception:
        pass
    return {"available": False, "gpu_util_pct": None, "gpu_mem_mib": None}


def run_ext_watchdog_patrol(
    *,
    runtime_root: Path,
    state_filename: str = "QUEUE_STATE_E1_FORMAL.json",
    runner_service: str = "uarcap-direction-d-e1-runner.service",
    max_restarts: int = 3,
    stall_patrols_required: int = 2,
    dry_run: bool = False,
) -> dict[str, Any]:
    wd_dir = runtime_root / "watchdog"
    wd_dir.mkdir(parents=True, exist_ok=True)
    wd_state_p = wd_dir / "WATCHDOG_STATE.json"
    wd_log_p = wd_dir / "watchdog_patrol_log.jsonl"
    q_state_p = runtime_root / state_filename

    prev = read_json(wd_state_p) if wd_state_p.exists() else {
        "restarts": 0,
        "stall_count": 0,
        "last_task_id": None,
        "last_pred_rows": 0,
        "last_log_bytes": 0,
    }

    gpu = _query_gpu_stats()
    if not q_state_p.exists():
        rec = {
            "utc": utcnow(),
            "action": "NOOP_WAITING_FOR_FORMAL_STATE",
            "state_file": str(q_state_p),
            "gpu": gpu,
        }
        with wd_log_p.open("a", encoding="utf-8", newline="\n") as f:
            import json
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    qstate = read_json(q_state_p)
    phase = str(qstate.get("phase", "UNKNOWN"))
    cur_tid = qstate.get("current_task_id")

    if phase in ("COMPLETED", "BLOCKED_BY_GATE", "PARTIAL_FAILURE"):
        rec = {"utc": utcnow(), "phase": phase, "action": f"TERMINAL_{phase}", "gpu": gpu}
        with wd_log_p.open("a", encoding="utf-8", newline="\n") as f:
            import json
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    pred_rows = 0
    log_bytes = 0
    if cur_tid:
        tinfo = qstate.get("tasks", {}).get(cur_tid, {})
        out_dir = Path(tinfo["output_dir"]) if tinfo.get("output_dir") else None
        log_p = Path(tinfo["log_path"]) if tinfo.get("log_path") else None
        if out_dir and (out_dir / "predictions.jsonl").exists():
            pred_rows = _count_lines(out_dir / "predictions.jsonl")
        elif out_dir and out_dir.exists():
            # Track A generated captions or partial outputs
            pred_rows = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
        if log_p and log_p.exists():
            log_bytes = log_p.stat().st_size

    progressed = (
        cur_tid != prev.get("last_task_id")
        or pred_rows > int(prev.get("last_pred_rows", 0))
        or log_bytes > int(prev.get("last_log_bytes", 0))
    )

    action = "NOOP_PROGRESS_VERIFIED"
    if progressed:
        prev["stall_count"] = 0
    else:
        prev["stall_count"] = int(prev.get("stall_count", 0)) + 1
        if prev["stall_count"] >= stall_patrols_required:
            if int(prev.get("restarts", 0)) < max_restarts:
                action = "BOUNDED_RESTART_DRY_RUN" if dry_run else "BOUNDED_RESTART_TRIGGERED"
                prev["restarts"] = int(prev.get("restarts", 0)) + 1
                prev["stall_count"] = 0
                if (not dry_run) and sys.platform.startswith("linux") and shutil.which("systemctl"):
                    subprocess.run(["systemctl", "--user", "restart", runner_service], check=False, timeout=20)
            else:
                action = "MAX_RESTARTS_EXHAUSTED_MANUAL_CHECK_REQUIRED"

    prev["last_task_id"] = cur_tid
    prev["last_pred_rows"] = pred_rows
    prev["last_log_bytes"] = log_bytes
    prev["updated_utc"] = utcnow()
    atomic_write_json(wd_state_p, prev)

    rec = {
        "utc": utcnow(),
        "phase": phase,
        "current_task_id": cur_tid,
        "pred_rows_or_bytes": pred_rows,
        "log_bytes": log_bytes,
        "progressed": progressed,
        "stall_count": prev["stall_count"],
        "restarts": prev["restarts"],
        "action": action,
        "gpu": gpu,
    }
    with wd_log_p.open("a", encoding="utf-8", newline="\n") as f:
        import json
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec
