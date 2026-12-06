"""Autonomous 30-Minute Watchdog & Clean Terminal Auto-Stop Controller (Section 22).

Distinguishes legitimate long-running work from real stalls/crashes:
  - `TERMINAL_COMPLETE`: DAG reached terminal verdict -> emits `FINAL_RUN_RECEIPT.json`, releases stale
    own lock if finished, recommends/executes `systemctl --user stop uarcap-v3-watchdog.timer`, and exits cleanly!
  - `ACTIVE_GPU_INFERENCE`: worker alive & GPU utilization active or recent heartbeat.
  - `MODEL_LOADING_OR_IO`: worker alive, GPU temporarily idle (< stall timeout) while loading weights/shards.
  - `WAITING_GPU_LOCK`: worker alive and explicitly waiting on `/home/bn/videoufo_research/gpu.lock`.
  - `CPU_PREPROCESS`: worker alive executing CPU-only phase (`prep_rerank`, `prep_p8a`, `milestone_delivery`).
  - `STALLED_OR_DEADLOCK`: worker alive but heartbeat & GPU idle exceeded `stall_timeout_sec`.
  - `CRASHED_WORKER`: DAG still `IN_PROGRESS` but worker PID dead -> recommends clean restart.
  - `LOW_DISK`: free space < `min_disk_free_gb`.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from .atomic_io import append_jsonl_fsync, atomic_write_json, disk_free_gb, load_json, utc_now_iso
from .capacity_estimator import estimate_gpu_capacity
from .constants import PROTOCOL_VERSION, STATE_RUNNING

TERMINAL_VERDICTS = frozenset(
    {
        "ALL_COMPLETE_VERIFIED",
        "COMPLETE_WITH_SCIENTIFIC_OR_ASSET_BLOCKS",
        "PARTIAL_COMPLETE_WITH_FAILURES",
    }
)


def _default_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _default_query_gpu_util() -> dict[str, Any]:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            return {
                "available": True,
                "gpu_util_pct": float(parts[0]),
                "mem_used_mb": float(parts[1]),
                "mem_total_mb": float(parts[2]),
            }
    except Exception:
        pass
    return {"available": False, "gpu_util_pct": 0.0, "mem_used_mb": 0.0, "mem_total_mb": 0.0}


def inspect_runtime_health(
    dag_state_path: str | Path,
    runtime_root: str | Path,
    min_disk_free_gb: float = 50.0,
    stall_timeout_sec: float = 2400.0,
    proc_alive_fn: Callable[[int], bool] = _default_pid_alive,
    gpu_util_fn: Callable[[], Mapping[str, Any]] = _default_query_gpu_util,
    now_epoch: float | None = None,
    auto_stop_systemd_fn: Callable[[str], bool] | None = None,
    systemd_timer_unit: str = "uarcap-v3-watchdog.timer",
) -> dict[str, Any]:
    """Inspect full V3.0 runtime health, auto-stop on terminal completion, and append audit patrol log."""
    rt = Path(runtime_root)
    now_ts = float(now_epoch) if now_epoch is not None else time.time()
    dag = load_json(dag_state_path)
    summary = dag.get("summary", {})
    verdict = str(summary.get("verdict", dag.get("dag_status", "INITIALIZED")))
    cap = estimate_gpu_capacity(dag.get("tasks", []))

    running_tasks = [t for t in dag.get("tasks", []) if t.get("state") == STATE_RUNNING]
    active_task = running_tasks[0] if running_tasks else None

    pid_file = rt / "worker.pid"
    worker_pid = int(pid_file.read_text(encoding="utf-8").strip()) if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip().isdigit() else -1
    worker_alive = proc_alive_fn(worker_pid) if worker_pid > 0 else False

    hb_path = rt / "HEARTBEAT.json"
    hb = load_json(hb_path) if hb_path.exists() else {}
    hb_age_sec = max(0.0, now_ts - float(hb.get("epoch", 0.0))) if hb.get("epoch") else 1e9
    hb_phase = str(hb.get("worker_activity", "UNKNOWN"))

    gpu = dict(gpu_util_fn())
    free_gb = round(disk_free_gb(rt), 2)

    git_q_path = rt / "GIT_DELIVERY_QUEUE.json"
    git_q = load_json(git_q_path) if git_q_path.exists() else {"entries": {}}
    pending_git = [k for k, v in git_q.get("entries", {}).items() if v.get("status") == "PENDING_RETRY"]

    # Determine health classification
    actions_taken: list[str] = []
    if verdict in TERMINAL_VERDICTS:
        health_status = "TERMINAL_COMPLETE"
        recommended_action = "STOP_WATCHDOG_AND_ARCHIVE_FINAL_RECEIPT"
        final_receipt = {
            "schema": "uarcap_v3.final_run_receipt.v1",
            "protocol_version": PROTOCOL_VERSION,
            "generated_utc": utc_now_iso(),
            "terminal_verdict": verdict,
            "summary": summary,
            "capacity_summary": cap["capacity_summary"],
            "pending_git_deliveries": pending_git,
            "watchdog_auto_stop_triggered": True,
        }
        atomic_write_json(rt / "FINAL_RUN_RECEIPT.json", final_receipt)
        actions_taken.append("WROTE_FINAL_RUN_RECEIPT")

        # Cleanly release own runtime lock marker if worker is no longer running
        own_lock = rt / "v3_runner.lock"
        if own_lock.exists() and not worker_alive:
            try:
                own_lock.unlink()
                actions_taken.append("RELEASED_OWN_RUNNER_LOCK")
            except OSError:
                pass

        if auto_stop_systemd_fn is not None:
            if auto_stop_systemd_fn(systemd_timer_unit):
                actions_taken.append(f"STOPPED_SYSTEMD_TIMER:{systemd_timer_unit}")
    elif free_gb < min_disk_free_gb:
        health_status = "LOW_DISK"
        recommended_action = "PAUSE_NEW_TASKS_AND_ALERT"
    elif not worker_alive:
        health_status = "CRASHED_WORKER"
        recommended_action = "RESTART_RUNNER_WITH_CRASH_RECOVERY"
    elif hb_phase == "WAITING_GPU_LOCK":
        health_status = "WAITING_GPU_LOCK"
        recommended_action = "WAIT_NO_INTERVENTION"
    elif active_task and float(active_task.get("est_gpu_hours", 0.0)) == 0.0:
        health_status = "CPU_PREPROCESS"
        recommended_action = "WAIT_NO_INTERVENTION"
    elif gpu.get("gpu_util_pct", 0.0) >= 5.0 or gpu.get("mem_used_mb", 0.0) >= 2000.0:
        health_status = "ACTIVE_GPU_INFERENCE"
        recommended_action = "HEALTHY_NO_INTERVENTION"
    elif hb_age_sec < stall_timeout_sec:
        health_status = "MODEL_LOADING_OR_IO"
        recommended_action = "WAIT_NO_INTERVENTION"
    else:
        health_status = "STALLED_OR_DEADLOCK"
        recommended_action = "INSPECT_AND_SAFE_RESTART"

    report = {
        "schema": "uarcap_v3.watchdog_report.v1",
        "utc": utc_now_iso(),
        "dag_verdict": verdict,
        "health_status": health_status,
        "recommended_action": recommended_action,
        "actions_taken": actions_taken,
        "worker_pid": worker_pid,
        "worker_alive": worker_alive,
        "active_task_id": active_task["task_id"] if active_task else None,
        "heartbeat_age_sec": round(hb_age_sec, 1) if hb_age_sec < 1e8 else None,
        "heartbeat_activity": hb_phase,
        "gpu": gpu,
        "disk_free_gb": free_gb,
        "pending_git_retry_stages": pending_git,
        "remaining_runnable_tasks": cap["capacity_summary"]["remaining_runnable_tasks"],
        "remaining_runnable_est_gpu_hours": cap["capacity_summary"]["remaining_runnable_est_gpu_hours"],
        "actual_completed_gpu_hours": cap["capacity_summary"]["actual_completed_gpu_hours"],
    }
    append_jsonl_fsync(rt / "WATCHDOG_PATROL_LOG.jsonl", report)
    atomic_write_json(rt / "WATCHDOG_LATEST.json", report)
    return report
