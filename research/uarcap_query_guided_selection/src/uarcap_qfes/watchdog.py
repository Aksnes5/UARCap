"""Autonomous 30-Minute Watchdog with Ownership-Verified Bounded Stall Recovery & Clean Auto-Stop (Section 22 & P1-2).

Safety guarantees:
- NEVER kills any process solely for low GPU utilization or while `WAITING_GPU_LOCK` or `CPU_PREPROCESS`
  or while sample-level heartbeat (`samples_done`) is advancing.
- NEVER kills any PID without strictly verifying `/proc/{pid}/cmdline` belongs to THIS V3.0 worker
  (`uarcap_qfes.server_runner` AND matching `--runtime-root`), preventing any accidental impact on
  unrelated research projects even under PID reuse.
- Bounds stall recovery to `max_stall_recoveries=2` per active task so true hardware deadlocks cannot loop forever.
- NEVER deletes the shared `/home/bn/videoufo_research/gpu.lock` file.
- Upon terminal DAG verdict, writes `FINAL_RUN_RECEIPT.json` and automatically stops & disables
  `uarcap-v3-watchdog.timer`.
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
from .execution_policy import (
    AUTHORIZED_TERMINAL_VERDICTS,
    ROLLBACK_HOLD_FILENAME,
    VERDICT_AUTHORIZED_WORK_BLOCKED,
    VERDICT_AUTHORIZED_WORK_COMPLETE,
    VERDICT_AUTHORIZED_WORK_FAILED,
    VERDICT_DRAINED_FOR_MAINTENANCE,
    VERDICT_RESEARCH_HOLD,
    read_drain_reached,
    read_drain_request,
    read_maintenance_window,
    read_research_hold,
)

TERMINAL_VERDICTS = frozenset(
    {
        "ALL_COMPLETE_VERIFIED",
        "COMPLETE_WITH_SCIENTIFIC_OR_ASSET_BLOCKS",
        "PARTIAL_COMPLETE_WITH_FAILURES",
    }
)
HOLD_VERDICTS = AUTHORIZED_TERMINAL_VERDICTS


def _default_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _default_read_proc_cmdline(pid: int) -> str:
    p = Path(f"/proc/{pid}/cmdline")
    if not p.exists():
        return ""
    try:
        return p.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def verify_own_worker_process(
    pid: int,
    runtime_root: str | Path,
    read_cmdline_fn: Callable[[int], str] = _default_read_proc_cmdline,
) -> bool:
    """Strictly confirm `pid` belongs to THIS V3.0 worker instance before any signal/recovery (P1-2)."""
    if pid <= 0:
        return False
    cmd = read_cmdline_fn(pid)
    if not cmd:
        return False
    rt_str = str(Path(runtime_root))
    return ("uarcap_qfes.server_runner" in cmd) and (rt_str in cmd or Path(runtime_root).name in cmd)


def _default_read_proc_cpu_ticks(pid: int) -> int | None:
    """Return utime+stime clock ticks for a live PID, or None if unreadable.

    Used as a deadlock discriminator: a legitimately long prep task keeps consuming
    CPU between patrols even when it does not emit sample heartbeats and GPU
    utilization momentarily drops to 0.  A hung process consumes ~0 CPU.
    """
    if pid <= 0:
        return None
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rest = raw.rsplit(")", 1)[1].split()
        return int(rest[11]) + int(rest[12])  # utime (field 14), stime (field 15)
    except Exception:
        return None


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
    stall_timeout_sec: float = 5400.0,
    max_stall_recoveries_per_task: int = 2,
    proc_alive_fn: Callable[[int], bool] = _default_pid_alive,
    read_cmdline_fn: Callable[[int], str] = _default_read_proc_cmdline,
    gpu_util_fn: Callable[[], Mapping[str, Any]] = _default_query_gpu_util,
    proc_cpu_ticks_fn: Callable[[int], int | None] = _default_read_proc_cpu_ticks,
    cpu_progress_min_ticks_sec: float = 1.0,
    now_epoch: float | None = None,
    auto_stop_systemd_fn: Callable[[str], bool] | None = None,
    systemd_timer_unit: str = "uarcap-v3-watchdog.timer",
) -> dict[str, Any]:
    """Inspect full V3.0 runtime health, authorize safe bounded recovery, or auto-stop on terminal verdict."""
    rt = Path(runtime_root)
    now_ts = float(now_epoch) if now_epoch is not None else time.time()
    dag = load_json(dag_state_path)
    summary = dag.get("summary", {})
    verdict = str(summary.get("verdict", dag.get("dag_status", "INITIALIZED")))
    cap = estimate_gpu_capacity(dag.get("tasks", []))

    running_tasks = [t for t in dag.get("tasks", []) if t.get("state") == STATE_RUNNING]
    active_task = running_tasks[0] if running_tasks else None
    active_tid = active_task["task_id"] if active_task else None

    pid_file = rt / "worker.pid"
    worker_pid = int(pid_file.read_text(encoding="utf-8").strip()) if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip().isdigit() else -1
    worker_alive = proc_alive_fn(worker_pid) if worker_pid > 0 else False
    own_worker_verified = verify_own_worker_process(worker_pid, rt, read_cmdline_fn=read_cmdline_fn) if worker_alive else False

    hb_path = rt / "HEARTBEAT.json"
    hb = load_json(hb_path) if hb_path.exists() else {}
    hb_age_sec = max(0.0, now_ts - float(hb.get("epoch", 0.0))) if hb.get("epoch") else 1e9
    hb_phase = str(hb.get("worker_activity", "UNKNOWN"))
    samples_done = hb.get("samples_done")

    # Track per-task stall recovery counter so deadlocks are bounded
    stall_state_path = rt / "WATCHDOG_STALL_TRACKER.json"
    stall_tracker = load_json(stall_state_path) if stall_state_path.exists() else {"recoveries_by_task": {}}
    rec_count = int(stall_tracker.get("recoveries_by_task", {}).get(str(active_tid), 0)) if active_tid else 0

    gpu = dict(gpu_util_fn())
    free_gb = round(disk_free_gb(rt), 2)

    # Deterministic CPU-progress evidence: distinguishes a legitimate long prep task
    # (heartbeat stale because prep tasks do not emit sample heartbeats; CPU keeps
    # advancing) from a true deadlock (CPU flat). Never kills based on GPU util alone.
    tracker_path = rt / "WATCHDOG_PROC_TRACKER.json"
    tracker = load_json(tracker_path) if tracker_path.exists() else {}
    cpu_ticks = proc_cpu_ticks_fn(worker_pid) if (worker_alive and worker_pid > 0) else None
    try:
        clk_tck = float(os.sysconf("SC_CLK_TCK"))
    except Exception:
        clk_tck = 100.0
    cpu_delta_sec: float | None = None
    cpu_progress = False
    if cpu_ticks is not None and int(tracker.get("pid", -1)) == worker_pid and tracker.get("cpu_ticks") is not None:
        cpu_delta_sec = max(0.0, (float(cpu_ticks) - float(tracker["cpu_ticks"])) / clk_tck)
        cpu_progress = cpu_delta_sec >= float(cpu_progress_min_ticks_sec)
    if cpu_ticks is not None:
        atomic_write_json(tracker_path, {
            "pid": worker_pid, "cpu_ticks": int(cpu_ticks),
            "cpu_delta_sec_since_last_patrol": round(cpu_delta_sec, 3) if cpu_delta_sec is not None else None,
            "cpu_progress": cpu_progress, "utc": utc_now_iso(), "epoch": now_ts,
        })

    git_q_path = rt / "GIT_DELIVERY_QUEUE.json"
    git_q = load_json(git_q_path) if git_q_path.exists() else {"entries": {}}
    pending_git = [k for k, v in git_q.get("entries", {}).items() if v.get("status") == "PENDING_RETRY"]

    maint = read_maintenance_window(rt)
    rollback_hold = (rt / ROLLBACK_HOLD_FILENAME).is_file()
    drain_req = read_drain_request(rt)
    drain_reached = read_drain_reached(rt)
    research_hold = read_research_hold(rt)

    actions_taken: list[str] = []
    if maint is not None or rollback_hold:
        health_status = "MAINTENANCE_HOLD"
        recommended_action = "MAINTENANCE_HOLD_NO_INTERVENTION"
    elif (drain_req is not None or verdict == VERDICT_DRAINED_FOR_MAINTENANCE) and (not worker_alive) and (drain_reached is not None or verdict == VERDICT_DRAINED_FOR_MAINTENANCE):
        health_status = "DRAINED_FOR_MAINTENANCE"
        recommended_action = "MAINTENANCE_HOLD_NO_INTERVENTION"
    elif research_hold is not None or verdict in HOLD_VERDICTS:
        health_status = "AUTHORIZED_RESEARCH_HOLD"
        recommended_action = "RESEARCH_HOLD_NO_RESTART"
        hold_receipt = {
            "schema": "uarcap_v3.research_hold_watchdog_receipt.v1",
            "protocol_version": PROTOCOL_VERSION,
            "generated_utc": utc_now_iso(),
            "dag_verdict": verdict,
            "hold_file_present": research_hold is not None,
            "policy_id": (research_hold or {}).get("policy_id") or (summary.get("execution_policy") or {}).get("policy_id"),
            "pending_git_deliveries": pending_git,
            "worker_alive": worker_alive,
            "watchdog_restart_suppressed": True,
        }
        atomic_write_json(rt / "RESEARCH_HOLD_WATCHDOG_RECEIPT.json", hold_receipt)
        actions_taken.append("OBSERVED_AUTHORIZED_RESEARCH_HOLD_NO_RESTART")
    elif verdict in TERMINAL_VERDICTS:
        if pending_git:
            # Fixes J04 (P1): NEVER stop the watchdog or declare final delivery complete while
            # GIT_DELIVERY_QUEUE still has PENDING_RETRY entries!
            health_status = "TERMINAL_PENDING_DELIVERY"
            recommended_action = "FLUSH_PENDING_GIT_DELIVERIES_BEFORE_STOP"
            final_receipt = {
                "schema": "uarcap_v3.final_run_receipt.v1",
                "protocol_version": PROTOCOL_VERSION,
                "generated_utc": utc_now_iso(),
                "terminal_verdict": verdict,
                "delivery_complete": False,
                "summary": summary,
                "capacity_summary": cap["capacity_summary"],
                "pending_git_deliveries": pending_git,
                "watchdog_auto_stop_triggered": False,
            }
            atomic_write_json(rt / "FINAL_RUN_RECEIPT.json", final_receipt)
            actions_taken.append("WROTE_PENDING_DELIVERY_RECEIPT")
        else:
            health_status = "TERMINAL_COMPLETE"
            recommended_action = "STOP_WATCHDOG_AND_ARCHIVE_FINAL_RECEIPT"
            final_receipt = {
                "schema": "uarcap_v3.final_run_receipt.v1",
                "protocol_version": PROTOCOL_VERSION,
                "generated_utc": utc_now_iso(),
                "terminal_verdict": verdict,
                "delivery_complete": True,
                "summary": summary,
                "capacity_summary": cap["capacity_summary"],
                "pending_git_deliveries": pending_git,
                "watchdog_auto_stop_triggered": True,
            }
            atomic_write_json(rt / "FINAL_RUN_RECEIPT.json", final_receipt)
            actions_taken.append("WROTE_FINAL_RUN_RECEIPT")

            # Only remove OUR project-local marker file if worker exited (NEVER touch shared gpu.lock!)
            own_lock = rt / "v3_runner.lock"
            if own_lock.exists() and not worker_alive:
                try:
                    own_lock.unlink()
                    actions_taken.append("RELEASED_OWN_RUNNER_LOCK")
                except OSError:
                    pass

            if auto_stop_systemd_fn is not None and auto_stop_systemd_fn(systemd_timer_unit):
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
    elif hb_age_sec < stall_timeout_sec and (
        gpu.get("gpu_util_pct", 0.0) >= 5.0
        or gpu.get("mem_used_mb", 0.0) >= 2000.0
        or hb_phase == "GPU_INFERENCE_ACTIVE"
    ):
        health_status = "ACTIVE_GPU_INFERENCE"
        recommended_action = "HEALTHY_NO_INTERVENTION"
    elif hb_age_sec < stall_timeout_sec:
        health_status = "MODEL_LOADING_OR_IO"
        recommended_action = "WAIT_NO_INTERVENTION"
    elif worker_alive and cpu_progress:
        # Legitimate long computation (e.g. prep__p2_formal_qfes_assets): the process
        # is still consuming CPU between patrols even though no sample heartbeat is
        # emitted.  This is the exact false-positive that killed the worker at
        # 2026-12-11T08:54Z; never terminate this case.
        health_status = "ACTIVE_PROCESS_COMPUTE"
        recommended_action = "WAIT_NO_INTERVENTION"
    elif worker_alive and cpu_ticks is not None and (
        int(tracker.get("pid", -1)) != worker_pid or tracker.get("cpu_ticks") is None
    ):
        # First observation of a live worker: record the CPU baseline and wait for the
        # next patrol instead of terminating on a single stale-heartbeat sample.
        health_status = "CPU_BASELINE_PENDING"
        recommended_action = "WAIT_NO_INTERVENTION"
    else:
        # True stall candidate: heartbeat expired AND not waiting on GPU lock AND not CPU task
        health_status = "STALLED_OR_DEADLOCK"
        if not own_worker_verified:
            recommended_action = "REFUSED_KILL_UNVERIFIED_PID"
        elif gpu.get("gpu_util_pct", 0.0) >= 5.0:
            # Never terminate a process actively burning GPU compute even if heartbeat lagged
            recommended_action = "WAIT_ACTIVE_GPU_COMPUTE"
        elif rec_count < max_stall_recoveries_per_task:
            recommended_action = "BOUNDED_STALL_RECOVERY_OWN_WORKER"
            if active_tid:
                stall_tracker.setdefault("recoveries_by_task", {})[active_tid] = rec_count + 1
                atomic_write_json(stall_state_path, stall_tracker)
        else:
            recommended_action = "STALL_RECOVERY_LIMIT_REACHED_ALERT"

    report = {
        "schema": "uarcap_v3.watchdog_report.v2",
        "utc": utc_now_iso(),
        "dag_verdict": verdict,
        "health_status": health_status,
        "recommended_action": recommended_action,
        "maintenance_hold_active": maint is not None,
        "research_hold_active": research_hold is not None or verdict in HOLD_VERDICTS,
        "actions_taken": actions_taken,
        "worker_pid": worker_pid,
        "worker_alive": worker_alive,
        "own_worker_verified": own_worker_verified,
        "active_task_id": active_tid,
        "stall_recoveries_for_active_task": rec_count,
        "heartbeat_age_sec": round(hb_age_sec, 1) if hb_age_sec < 1e8 else None,
        "heartbeat_activity": hb_phase,
        "heartbeat_samples_done": samples_done,
        "stall_timeout_sec": float(stall_timeout_sec),
        "cpu_progress_guard": True,
        "cpu_ticks": cpu_ticks,
        "cpu_delta_sec_since_last_patrol": round(cpu_delta_sec, 3) if cpu_delta_sec is not None else None,
        "cpu_progress": cpu_progress,
        "orphan_running_task": active_tid if (active_tid is not None and not worker_alive) else None,
        "gpu_idle_since_utc": hb.get("utc") if (not worker_alive and float(gpu.get("gpu_util_pct", 0.0)) < 5.0) else None,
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
