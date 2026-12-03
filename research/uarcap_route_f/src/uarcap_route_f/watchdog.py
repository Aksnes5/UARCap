"""30-minute independent offline watchdog for UARCap Route F on BN server.

Designed to run via user-level systemd timer (`uarcap-route-f-watchdog.timer`) with ZERO
dependency on any active LLM session and ZERO interference with network watchdogs, remote
desktop services, Legal RAG, or frozen V3/V4 jobs.

Policy:
  - Inspects runner PID liveness, recent valid output progress, GPU utilization/VRAM,
    disk free space, input asset integrity, and prediction JSONL consistency.
  - Recoverable failures (process exited unexpectedly or stalled > stall_timeout_minutes
    with intact assets and retry_count < max_recoverable_retries): triggers bounded resume.
  - Non-recoverable / scientific failures (missing assets, checkpoint SHA mismatch,
    pilot/scientific gate failure, corrupt JSONL, low disk, exhausted retries): marks
    `BLOCKED_EXTERNAL` or preserves `FAILED_*`, writes concrete blocking evidence, and
    NEVER bypasses scientific gates or mutates models/items/metrics.
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Callable

from .config import RouteFConfig
from .io_utils import (
    append_jsonl_fsync,
    atomic_write_json,
    query_nvidia_smi_compute_pids,
    read_json,
    read_jsonl,
    sha256_file,
    utcnow,
)
from .queue_state import TERMINAL_STATUSES, load_completed_keys


def pid_alive(pid: int | None) -> bool:
    if not pid or int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _latest_progress_age_minutes(run_dir: Path, now_ts: float) -> float | None:
    candidates = [
        run_dir / "predictions_caption.jsonl",
        run_dir / "predictions_mcq.jsonl",
        run_dir / "runtime_state.json",
    ]
    mtimes = [p.stat().st_mtime for p in candidates if p.is_file()]
    if not mtimes:
        return None
    return max(0.0, (now_ts - max(mtimes)) / 60.0)


def _check_gpu_telemetry(gpu_uuid: str | None = None) -> dict[str, Any]:
    cmd = ["nvidia-smi"]
    if gpu_uuid:
        cmd.extend(["-i", gpu_uuid])
    cmd.extend(["--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"])
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=8).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "available": True,
            "gpu_util_pct": int(parts[0]),
            "vram_used_mib": int(parts[1]),
            "vram_total_mib": int(parts[2]),
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def run_watchdog_patrol(
    cfg: RouteFConfig,
    run_dir: Path,
    watchdog_dir: Path,
    *,
    resume_cmd: list[str] | None = None,
    dry_run_no_spawn: bool = False,
    now_ts: float | None = None,
    pid_check_fn: Callable[[int | None], bool] = pid_alive,
    disk_free_gb_override: float | None = None,
    gpu_probe_fn: Callable[[str | None], dict[str, Any]] | None = None,
    active_apps_fn: Callable[[str | None], tuple[bool, list[str], str]] | None = None,
) -> dict[str, Any]:
    """Execute one 30-minute patrol cycle and return structured action & telemetry receipt."""
    run_dir = Path(run_dir).resolve()
    watchdog_dir = Path(watchdog_dir).resolve()
    watchdog_dir.mkdir(parents=True, exist_ok=True)

    state_path = run_dir / "runtime_state.json"
    now = now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp()

    min_disk_gb = float(cfg.runtime_limits["min_free_disk_gb"])
    stall_min = float(cfg.runtime_limits["stall_timeout_minutes"])
    max_retries = int(cfg.runtime_limits["max_recoverable_retries"])

    if disk_free_gb_override is not None:
        free_gb = float(disk_free_gb_override)
    else:
        probe_dir = run_dir if run_dir.exists() else watchdog_dir
        free_gb = shutil.disk_usage(probe_dir).free / (1024.0**3)

    gpu_uuid = cfg.platform_paths("server").get("gpu_uuid")
    gpu_info = (gpu_probe_fn or _check_gpu_telemetry)(gpu_uuid)
    apps_ok, active_apps, _ = (active_apps_fn or query_nvidia_smi_compute_pids)(gpu_uuid)

    patrol: dict[str, Any] = {
        "schema": "uarcap_route_f.watchdog_patrol.v1",
        "patrol_utc": utcnow(),
        "run_dir": str(run_dir),
        "disk_free_gb": round(free_gb, 2),
        "gpu_telemetry": gpu_info,
        "active_gpu_compute_apps": active_apps if apps_ok else [],
        "action": "NOOP",
        "reason": "",
        "spawned_pid": None,
        "blocking_evidence": None,
    }

    if not state_path.is_file():
        patrol["action"] = "NOOP_NOT_STARTED"
        patrol["reason"] = f"No runtime_state.json found in {run_dir}; nothing to monitor."
        atomic_write_json(watchdog_dir / "WATCHDOG_LAST_PATROL.json", patrol)
        append_jsonl_fsync(watchdog_dir / "watchdog_patrol_log.jsonl", patrol)
        return patrol

    state = read_json(state_path)
    cur_status = str(state.get("status", "UNKNOWN"))
    patrol["observed_state_status"] = cur_status

    # 1. Terminal states: NEVER retry scientific/technical gate failures or completed runs!
    if cur_status == "COMPLETED":
        patrol["action"] = "NOOP_COMPLETED"
        patrol["reason"] = "Run already COMPLETED."
        atomic_write_json(watchdog_dir / "WATCHDOG_LAST_PATROL.json", patrol)
        append_jsonl_fsync(watchdog_dir / "watchdog_patrol_log.jsonl", patrol)
        return patrol

    if cur_status in ("FAILED_TECHNICAL_GATE", "FAILED_SCIENTIFIC_GATE", "BLOCKED_EXTERNAL", "FAILED_EXHAUSTED_RETRIES"):
        patrol["action"] = "NOOP_TERMINAL_BLOCKED"
        patrol["reason"] = f"Preserving terminal state {cur_status}; watchdog NEVER bypasses gates or retries terminal blocks."
        patrol["blocking_evidence"] = state.get("blocking_evidence") or {"status": cur_status, "last_error": state.get("last_error")}
        atomic_write_json(watchdog_dir / "WATCHDOG_LAST_PATROL.json", patrol)
        append_jsonl_fsync(watchdog_dir / "watchdog_patrol_log.jsonl", patrol)
        return patrol

    # 2. Hard external integrity checks (disk, manifest SHA, JSONL readability)
    if free_gb < min_disk_gb:
        ev = {"type": "LOW_DISK_SPACE", "free_gb": round(free_gb, 2), "min_required_gb": min_disk_gb}
        state["status"] = "BLOCKED_EXTERNAL"
        state["last_error"] = f"Disk space below threshold: {free_gb:.2f} GB < {min_disk_gb:.2f} GB"
        state["blocking_evidence"] = ev
        state["updated_utc"] = utcnow()
        atomic_write_json(state_path, state)
        patrol["action"] = "MARKED_BLOCKED_EXTERNAL"
        patrol["reason"] = state["last_error"]
        patrol["blocking_evidence"] = ev
        atomic_write_json(watchdog_dir / "WATCHDOG_LAST_PATROL.json", patrol)
        append_jsonl_fsync(watchdog_dir / "watchdog_patrol_log.jsonl", patrol)
        return patrol

    mpath_str = state.get("manifest_path")
    expected_msha = state.get("manifest_sha256")
    if mpath_str:
        mpath = Path(mpath_str)
        if not mpath.is_file():
            ev = {"type": "MISSING_MANIFEST", "manifest_path": str(mpath)}
            state["status"] = "BLOCKED_EXTERNAL"
            state["last_error"] = f"Manifest disappeared: {mpath}"
            state["blocking_evidence"] = ev
            state["updated_utc"] = utcnow()
            atomic_write_json(state_path, state)
            patrol["action"] = "MARKED_BLOCKED_EXTERNAL"
            patrol["reason"] = state["last_error"]
            patrol["blocking_evidence"] = ev
            atomic_write_json(watchdog_dir / "WATCHDOG_LAST_PATROL.json", patrol)
            append_jsonl_fsync(watchdog_dir / "watchdog_patrol_log.jsonl", patrol)
            return patrol
        if expected_msha and sha256_file(mpath) != expected_msha:
            ev = {"type": "MANIFEST_SHA_DRIFT", "expected": expected_msha, "actual": sha256_file(mpath)}
            state["status"] = "BLOCKED_EXTERNAL"
            state["last_error"] = "Frozen manifest SHA-256 changed on disk!"
            state["blocking_evidence"] = ev
            state["updated_utc"] = utcnow()
            atomic_write_json(state_path, state)
            patrol["action"] = "MARKED_BLOCKED_EXTERNAL"
            patrol["reason"] = state["last_error"]
            patrol["blocking_evidence"] = ev
            atomic_write_json(watchdog_dir / "WATCHDOG_LAST_PATROL.json", patrol)
            append_jsonl_fsync(watchdog_dir / "watchdog_patrol_log.jsonl", patrol)
            return patrol

    # Prediction file integrity check
    try:
        done = load_completed_keys(run_dir)
    except Exception as exc:
        ev = {"type": "CORRUPT_PREDICTION_JSONL", "error": str(exc)}
        state["status"] = "BLOCKED_EXTERNAL"
        state["last_error"] = f"Prediction JSONL parse corruption: {exc}"
        state["blocking_evidence"] = ev
        state["updated_utc"] = utcnow()
        atomic_write_json(state_path, state)
        patrol["action"] = "MARKED_BLOCKED_EXTERNAL"
        patrol["reason"] = state["last_error"]
        patrol["blocking_evidence"] = ev
        atomic_write_json(watchdog_dir / "WATCHDOG_LAST_PATROL.json", patrol)
        append_jsonl_fsync(watchdog_dir / "watchdog_patrol_log.jsonl", patrol)
        return patrol

    patrol["queue_consistency"] = {
        "total_pairs": int(state.get("total_pairs", 0)),
        "completed_pairs": len(done["completed_pairs"]),
        "caption_ok": len(done["caption_ok"]),
        "mcq_ok": len(done["mcq_ok"]),
        "trace_ok": len(done["trace_ok"]),
    }

    # 3. Process liveness & stall detection
    runner_pid = state.get("pid")
    alive = pid_check_fn(runner_pid)
    age_min = _latest_progress_age_minutes(run_dir, now)
    patrol["runner_pid"] = runner_pid
    patrol["runner_alive"] = alive
    patrol["last_progress_age_min"] = round(age_min, 2) if age_min is not None else None

    if alive and (age_min is None or age_min < stall_min):
        patrol["action"] = "HEALTHY_RUNNING"
        patrol["reason"] = f"Runner PID {runner_pid} alive with recent progress ({patrol['last_progress_age_min']} min ago)."
        atomic_write_json(watchdog_dir / "WATCHDOG_LAST_PATROL.json", patrol)
        append_jsonl_fsync(watchdog_dir / "watchdog_patrol_log.jsonl", patrol)
        return patrol

    # 4. Dead or stalled: check bounded retry budget!
    retries = int(state.get("retry_count", 0))
    if retries >= max_retries:
        ev = {
            "type": "RETRY_BUDGET_EXHAUSTED",
            "retry_count": retries,
            "max_recoverable_retries": max_retries,
            "runner_alive": alive,
            "last_progress_age_min": patrol["last_progress_age_min"],
        }
        state["status"] = "FAILED_EXHAUSTED_RETRIES"
        state["last_error"] = f"Exhausted max_recoverable_retries ({retries}/{max_retries}); halting automatic restarts."
        state["blocking_evidence"] = ev
        state["updated_utc"] = utcnow()
        atomic_write_json(state_path, state)
        patrol["action"] = "MARKED_FAILED_EXHAUSTED_RETRIES"
        patrol["reason"] = state["last_error"]
        patrol["blocking_evidence"] = ev
        atomic_write_json(watchdog_dir / "WATCHDOG_LAST_PATROL.json", patrol)
        append_jsonl_fsync(watchdog_dir / "watchdog_patrol_log.jsonl", patrol)
        return patrol

    # If a foreign GPU process is running while our runner is dead, wait politely without killing it!
    if (not alive) and apps_ok and active_apps:
        patrol["action"] = "DEFERRED_FOREIGN_GPU_BUSY"
        patrol["reason"] = f"Foreign GPU compute process detected ({active_apps}); deferring resume without interference."
        atomic_write_json(watchdog_dir / "WATCHDOG_LAST_PATROL.json", patrol)
        append_jsonl_fsync(watchdog_dir / "watchdog_patrol_log.jsonl", patrol)
        return patrol

    # Trigger bounded resume!
    state["retry_count"] = retries + 1
    state["status"] = "RECOVERING"
    state["last_recovery_utc"] = utcnow()
    state["updated_utc"] = utcnow()
    atomic_write_json(state_path, state)

    if resume_cmd and not dry_run_no_spawn:
        log_file = watchdog_dir / f"resume_attempt_{state['retry_count']}.log"
        with log_file.open("ab") as lf:
            proc = subprocess.Popen(resume_cmd, stdout=lf, stderr=subprocess.STDOUT)
        patrol["spawned_pid"] = proc.pid
        patrol["action"] = "TRIGGERED_BOUNDED_RESUME"
        patrol["reason"] = f"Restarted stalled/dead run (attempt {state['retry_count']}/{max_retries}, pid={proc.pid})."
    else:
        patrol["action"] = "WOULD_TRIGGER_BOUNDED_RESUME_DRY_RUN"
        patrol["reason"] = f"Dry-run simulated bounded resume (attempt {state['retry_count']}/{max_retries})."

    atomic_write_json(watchdog_dir / "WATCHDOG_LAST_PATROL.json", patrol)
    append_jsonl_fsync(watchdog_dir / "watchdog_patrol_log.jsonl", patrol)
    return patrol
