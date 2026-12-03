"""Independent 30-minute systemd watchdog for UARCap Package 2 (strictly isolated from Route F).

Does NOT require an active LLM session. Beyond PID liveness, every 30-minute patrol performs
real progress verification using active task stage, log byte growth, prediction row growth,
task receipt progress, and live GPU activity:
  - Never kills a process during legitimate model-loading grace window (default 15 min).
  - Never kills on a single quiet patrol when GPU compute is active; requires sustained
    multi-patrol stall confirmation (`stall_patrols_required`, default 2 patrols = 60 min).
  - Performs bounded automatic recovery for confirmed stalls or unexpected exits.
  - When a specific task repeatedly stalls beyond its per-task recovery budget, marks ONLY that
    task FAILED with explicit reason and allows the queue to continue remaining independent tasks.
"""
from __future__ import annotations

import datetime
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from .io_utils import (
    append_jsonl_fsync,
    atomic_write_json,
    pid_is_alive,
    query_nvidia_smi_summary,
    read_json,
    resolve_git_sha,
    sha256_file,
    utcnow,
)


def _systemd_unit_is_active(unit_name: str) -> bool:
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


def _parse_iso_age_sec(iso_str: str | None, now_utc: datetime.datetime | None = None) -> float | None:
    if not iso_str:
        return None
    try:
        dt = datetime.datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        ref = now_utc or datetime.datetime.now(datetime.timezone.utc)
        return max(0.0, (ref - dt).total_seconds())
    except Exception:
        return None


def _parse_gpu_util_pct(gpu_info: dict[str, Any]) -> float | None:
    """Parse GPU utilization % from `nvidia-smi` summary line (last CSV column)."""
    raw = str(gpu_info.get("gpu_raw", "")).strip()
    if not raw:
        return None
    first_line = raw.splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) >= 6:
        val = parts[-1].replace("%", "").strip()
        try:
            return float(val)
        except ValueError:
            return None
    return None


def _count_jsonl_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    cnt = 0
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                cnt += 1
    return cnt


def collect_progress_snapshot(
    *,
    runtime_root: Path,
    run_mode: str,
    runner_state: dict[str, Any],
    gpu_info: dict[str, Any],
    now_utc: datetime.datetime | None = None,
) -> dict[str, Any]:
    """Collect concrete progress indicators for the active task."""
    cur_tid = runner_state.get("current_task_id")
    if not cur_tid:
        for tid, tinfo in runner_state.get("tasks", {}).items():
            if tinfo.get("status") == "RUNNING":
                cur_tid = tid
                break

    started_iso = runner_state.get("current_task_started_utc")
    if (not started_iso) and cur_tid:
        started_iso = runner_state.get("tasks", {}).get(cur_tid, {}).get("started_utc")
    task_elapsed_sec = _parse_iso_age_sec(started_iso, now_utc=now_utc)

    log_path = Path(runner_state.get("current_task_log_path") or (runtime_root / "logs" / f"{run_mode}_{cur_tid}.log")) if cur_tid else None
    log_bytes = log_path.stat().st_size if (log_path and log_path.is_file()) else 0
    log_mtime = round(log_path.stat().st_mtime, 2) if (log_path and log_path.is_file()) else 0.0

    out_dir = Path(runner_state.get("current_task_output_dir") or (runtime_root / run_mode / cur_tid)) if cur_tid else None
    pred_rows = 0
    pred_bytes = 0
    receipt_rows = 0
    if out_dir and out_dir.is_dir():
        pred_jsonl = out_dir / "predictions.jsonl"
        if pred_jsonl.is_file():
            pred_rows = _count_jsonl_lines(pred_jsonl)
            pred_bytes = pred_jsonl.stat().st_size
        else:
            for cand in list(out_dir.glob("*generated_captions.json")) + list((out_dir / "eval_out").glob("*generated_captions.json")):
                pred_bytes = max(pred_bytes, cand.stat().st_size)
        rec_p = out_dir / "run_receipt.json"
        if rec_p.is_file():
            try:
                receipt_rows = int(read_json(rec_p).get("n_rows_written", 0))
            except Exception:
                receipt_rows = 0

    completed_tasks = sum(1 for v in runner_state.get("tasks", {}).values() if v.get("status") == "COMPLETED")
    return {
        "current_task_id": cur_tid,
        "completed_tasks_n": completed_tasks,
        "task_elapsed_sec": round(task_elapsed_sec, 1) if task_elapsed_sec is not None else None,
        "heartbeat_utc": runner_state.get("heartbeat_utc"),
        "log_bytes": log_bytes,
        "log_mtime": log_mtime,
        "pred_rows": pred_rows,
        "pred_bytes": pred_bytes,
        "receipt_rows": receipt_rows,
        "gpu_available": bool(gpu_info.get("available")),
        "gpu_util_pct": _parse_gpu_util_pct(gpu_info),
        "gpu_active_apps_n": len(gpu_info.get("active_compute_apps", [])),
    }


def _did_progress_occur(prev_snap: dict[str, Any] | None, cur_snap: dict[str, Any]) -> bool:
    if not prev_snap:
        return True
    if prev_snap.get("current_task_id") != cur_snap.get("current_task_id"):
        return True
    if int(cur_snap.get("completed_tasks_n", 0)) > int(prev_snap.get("completed_tasks_n", 0)):
        return True
    if int(cur_snap.get("log_bytes", 0)) > int(prev_snap.get("log_bytes", 0)):
        return True
    if int(cur_snap.get("pred_rows", 0)) > int(prev_snap.get("pred_rows", 0)):
        return True
    if int(cur_snap.get("pred_bytes", 0)) > int(prev_snap.get("pred_bytes", 0)):
        return True
    if int(cur_snap.get("receipt_rows", 0)) > int(prev_snap.get("receipt_rows", 0)):
        return True
    if cur_snap.get("heartbeat_utc") and cur_snap.get("heartbeat_utc") != prev_snap.get("heartbeat_utc"):
        return True
    return False


def _terminate_owned_runner(pid: int | None, restart_unit: str | None) -> dict[str, Any]:
    """Terminate ONLY the owned Package 2 runner unit/PID (never foreign processes)."""
    if restart_unit and os.name != "nt":
        proc = subprocess.run(
            ["systemctl", "--user", "stop", restart_unit],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return {"method": "systemctl_stop", "unit": restart_unit, "returncode": proc.returncode}
    if pid and pid > 0 and pid_is_alive(pid):
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], capture_output=True, timeout=15)
            else:
                os.kill(int(pid), signal.SIGTERM)
                time.sleep(2.0)
                if pid_is_alive(pid):
                    os.kill(int(pid), signal.SIGKILL)
            return {"method": "owned_pid_terminate", "pid": int(pid), "ok": True}
        except Exception as exc:
            return {"method": "owned_pid_terminate", "pid": int(pid), "ok": False, "error": str(exc)}
    return {"method": "none_needed", "ok": True}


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
    gpu_probe_fn: Callable[[], dict[str, Any]] | None = None,
    now_utc: datetime.datetime | None = None,
) -> dict[str, Any]:
    cfg = read_json(config_path)
    guards = cfg["guards"]
    min_disk_gb = (
        float(min_free_disk_gb_override)
        if min_free_disk_gb_override is not None
        else float(guards["min_free_disk_gb"])
    )
    max_restarts = int(guards["watchdog_max_restarts"])
    max_stall_per_task = int(guards.get("watchdog_max_stall_restarts_per_task", 1))
    model_load_grace_sec = float(guards.get("watchdog_model_load_grace_sec", 900))
    stall_patrols_required = int(guards.get("watchdog_stall_patrols_required", 2))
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

    prev_patrol = read_json(last_p) if last_p.exists() else {}
    prev_restarts = int(prev_patrol.get("restart_count", 0))
    stalled_patrol_count = int(prev_patrol.get("stalled_patrol_count", 0))
    stall_restarts_by_task: dict[str, int] = dict(prev_patrol.get("stall_restarts_by_task") or {})
    prev_snap = prev_patrol.get("progress_snapshot")

    action = "NOOP"
    status = "HEALTHY"
    reason: str | None = None
    restart_exec: dict[str, Any] | None = None
    terminate_exec: dict[str, Any] | None = None
    progress_snap: dict[str, Any] | None = None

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

    # 3. Runner state, liveness, AND real progress / stall patrol
    runner_status = "MISSING"
    alive = False
    unit_active = bool(restart_unit and _systemd_unit_is_active(restart_unit))
    lock_held = _queue_lock_is_held(queue_lock_p)

    if status == "HEALTHY":
        if not state_p.exists():
            stalled_patrol_count = 0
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
                stalled_patrol_count = 0
                status = "COMPLETED"
                action = "QUEUE_COMPLETE_STOP_WATCHING"
            elif runner_status == "PARTIAL_WITH_FAILURES":
                stalled_patrol_count = 0
                status = "PARTIAL_WITH_FAILURES"
                action = "TERMINAL_PARTIAL_WITH_FAILURES_NO_RESTART"
                reason = "Queue reached terminal PARTIAL_WITH_FAILURES after bounded task retries."
            elif unit_active or lock_held or (runner_status == "RUNNING" and alive):
                # Runner process is alive -> inspect REAL progress (logs, predictions, stage, GPU)!
                gpu_info = gpu_probe_fn() if gpu_probe_fn else query_nvidia_smi_summary()
                progress_snap = collect_progress_snapshot(
                    runtime_root=runtime_root,
                    run_mode=run_mode,
                    runner_state=st,
                    gpu_info=gpu_info,
                    now_utc=now_utc,
                )
                cur_tid = progress_snap.get("current_task_id")
                elapsed = progress_snap.get("task_elapsed_sec")
                gpu_util = progress_snap.get("gpu_util_pct")

                if elapsed is not None and elapsed < model_load_grace_sec:
                    # Never prematurely kill during slow 27B/EVCap model loading
                    stalled_patrol_count = 0
                    status = "HEALTHY"
                    action = "MODEL_LOADING_GRACE_PERIOD"
                elif _did_progress_occur(prev_snap, progress_snap):
                    stalled_patrol_count = 0
                    status = "HEALTHY"
                    action = "RUNNER_PROGRESSING"
                else:
                    stalled_patrol_count += 1
                    gpu_actively_computing = (gpu_util is not None) and (gpu_util > 5.0)
                    stall_confirmed = (
                        (stalled_patrol_count >= stall_patrols_required and not gpu_actively_computing)
                        or (stalled_patrol_count >= stall_patrols_required + 1)
                    )
                    if not stall_confirmed:
                        status = "WARNING_NO_PROGRESS"
                        action = "STALL_SUSPECTED_WAIT_NEXT_PATROL"
                        reason = (
                            f"Task {cur_tid} showed zero log/pred growth on patrol #{stalled_patrol_count} "
                            f"(gpu_util={gpu_util}); waiting before taking recovery action."
                        )
                    else:
                        # Confirmed stall! Perform bounded recovery OR skip unrecoverable task & continue others
                        stall_reason = (
                            f"Confirmed stall on task {cur_tid} after {stalled_patrol_count} consecutive patrols "
                            f"(elapsed={elapsed}s, log_bytes={progress_snap['log_bytes']}, "
                            f"pred_rows={progress_snap['pred_rows']}, gpu_util={gpu_util})."
                        )
                        task_stall_cnt = stall_restarts_by_task.get(str(cur_tid), 0)
                        if dry_run:
                            status = "RECOVERING"
                            action = "DRY_RUN_WOULD_RECOVER_STALL"
                            reason = stall_reason
                        else:
                            terminate_exec = _terminate_owned_runner(st.get("pid"), restart_unit)
                            stalled_patrol_count = 0
                            if task_stall_cnt < max_stall_per_task and prev_restarts < max_restarts and effective_restart_cmd:
                                stall_restarts_by_task[str(cur_tid)] = task_stall_cnt + 1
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
                                status = "RECOVERING" if proc.returncode == 0 else "ATTENTION_REQUIRED"
                                action = "STALL_CONFIRMED_RESTART_RUNNER" if proc.returncode == 0 else "RESTART_COMMAND_FAILED"
                                reason = stall_reason
                            else:
                                # Task cannot recover -> mark ONLY this task FAILED and continue remaining independent tasks!
                                if cur_tid and cur_tid in st.get("tasks", {}):
                                    st["tasks"][cur_tid]["status"] = "FAILED"
                                    st["tasks"][cur_tid]["last_error"] = f"WATCHDOG_CONFIRMED_STALL_UNRECOVERABLE: {stall_reason}"
                                    st["tasks"][cur_tid]["finished_utc"] = utcnow()
                                pending_others = [
                                    t for t, v in st.get("tasks", {}).items() if v.get("status") == "PENDING"
                                ]
                                st["current_task_id"] = None
                                st["current_task_started_utc"] = None
                                st["heartbeat_utc"] = utcnow()
                                if pending_others and prev_restarts < max_restarts and effective_restart_cmd:
                                    st["status"] = "STOPPED"
                                    atomic_write_json(state_p, st)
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
                                    status = "RECOVERING" if proc.returncode == 0 else "ATTENTION_REQUIRED"
                                    action = "STALL_SKIP_FAILED_TASK_CONTINUE_OTHERS" if proc.returncode == 0 else "RESTART_COMMAND_FAILED"
                                    reason = f"{stall_reason} Marked {cur_tid} FAILED; resuming {len(pending_others)} independent tasks."
                                else:
                                    st["status"] = "PARTIAL_WITH_FAILURES"
                                    st["finished_utc"] = utcnow()
                                    atomic_write_json(state_p, st)
                                    status = "PARTIAL_WITH_FAILURES"
                                    action = "STALL_UNRECOVERABLE_TERMINAL_PARTIAL"
                                    reason = f"{stall_reason} Marked {cur_tid} FAILED; no recoverable tasks/restarts remaining."
            elif runner_status in ("RUNNING", "STOPPED") and not alive:
                stalled_patrol_count = 0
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
        "schema": "uarcap_pkg2.watchdog_patrol.v2",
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
        "progress_snapshot": progress_snap,
        "stalled_patrol_count": stalled_patrol_count,
        "stall_restarts_by_task": stall_restarts_by_task,
        "configured_restart_cmd": effective_restart_cmd,
        "terminate_exec": terminate_exec,
        "restart_exec": restart_exec,
        "free_disk_gb": free_gb,
        "restart_count": prev_restarts,
        "max_restarts": max_restarts,
    }
    atomic_write_json(last_p, patrol)
    append_jsonl_fsync(log_p, patrol)
    return patrol
