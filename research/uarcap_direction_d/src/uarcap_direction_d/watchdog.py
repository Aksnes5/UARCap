"""Production progress-aware 30-minute watchdog (strictly separates runner liveness vs inference progress).

Key protections:
  - Strictly separates:
      * `runner_liveness`: `runner_pid` alive, `child_pid` alive, and `runner_heartbeat_utc`
        (proves the outer runner process is alive; NEVER resets the inference stall counter!).
      * `inference_progress`: actual sample count (`pred_rows`), output file growth (`pred_bytes`),
        receipt row growth (`receipt_rows`), task/stage transitions (`current_task_id`, `completed_tasks_n`),
        and meaningful child log growth (`log_bytes`, `log_mtime`).
  - Never kills a normal long-running task (e.g., 150-min Track A EVCap run) as long as
    real inference progress advances.
  - Respects `model_load_grace_sec` (default 900 s = 15 min) during initial model loading.
  - Does NOT treat GPU utilization or runner heartbeat alone as proof of inference progress.
  - Requires `stall_patrols_required` (default 2 consecutive quiet 30-min patrols = 60 min)
    before restarting a live stalled process; restarts immediately (within bounds) if runner PID died.
  - Enforces bounded recovery: `max_restarts` (global=3) and `max_stall_restarts_per_task` (1).
    When marking a stalled task FAILED, stops the owned runner service and child PID FIRST and waits
    for process exit BEFORE writing `FAILED` to `QUEUE_STATE_FORMAL.json`, eliminating overwrite races.
  - Never restarts completed tasks or terminal phases (`FORMAL_DELIVERED`, `COMPLETE_VERIFIED`,
    `PARTIAL_WITH_FAILURES`, `BLOCKED_BY_GATE`, `MOCK_E2E_COMPLETED`).
"""
from __future__ import annotations

import datetime
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from .io_utils import atomic_write_json, read_json, utcnow

TERMINAL_PHASES = {
    "FORMAL_DELIVERED",
    "COMPLETE_VERIFIED",
    "PARTIAL_WITH_FAILURES",
    "BLOCKED_BY_GATE",
    "MOCK_E2E_COMPLETED",
}


def pid_is_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            return bool(ok and exit_code.value == 259)  # STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def query_nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
            stderr=subprocess.DEVNULL,
        ).strip()
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        return {
            "available": True,
            "gpu_util_pct": float(parts[0]),
            "mem_used_mib": float(parts[1]),
            "mem_total_mib": float(parts[2]),
        }
    except Exception:
        return {"available": False, "gpu_util_pct": None, "mem_used_mib": None, "mem_total_mib": None}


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


def _count_jsonl_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    cnt = 0
    with path.open("rb") as fh:
        for line in fh:
            if line.strip():
                cnt += 1
    return cnt


def collect_progress_snapshot(
    *,
    runtime_root: Path,
    state: dict[str, Any],
    gpu_info: dict[str, Any],
    now_utc: datetime.datetime | None = None,
) -> dict[str, Any]:
    cur_tid = state.get("current_task_id")
    if not cur_tid:
        for tid, tinfo in state.get("tasks", {}).items():
            if tinfo.get("status") == "RUNNING":
                cur_tid = tid
                break

    tinfo = (state.get("tasks", {}).get(cur_tid) or {}) if cur_tid else {}
    started_iso = state.get("current_task_started_utc") or tinfo.get("started_utc")
    elapsed_sec = _parse_iso_age_sec(started_iso, now_utc=now_utc)

    log_path_s = state.get("current_task_log_path") or tinfo.get("log_path")
    log_path = Path(log_path_s) if log_path_s else (runtime_root / "formal" / cur_tid / "runner.log" if cur_tid else None)
    log_bytes = log_path.stat().st_size if (log_path and log_path.is_file()) else 0
    log_mtime = round(log_path.stat().st_mtime, 2) if (log_path and log_path.is_file()) else 0.0

    out_dir_s = state.get("current_task_output_dir") or tinfo.get("output_dir")
    out_dir = Path(out_dir_s) if out_dir_s else (runtime_root / "formal" / cur_tid if cur_tid else None)
    pred_rows = 0
    pred_bytes = 0
    receipt_rows = 0
    if out_dir and out_dir.is_dir():
        pj = out_dir / "predictions.jsonl"
        if pj.is_file():
            pred_rows = _count_jsonl_lines(pj)
            pred_bytes = pj.stat().st_size
        else:
            for cand in list(out_dir.glob("*generated_captions.json")) + list((out_dir / "eval_out").glob("*generated_captions.json")):
                pred_bytes = max(pred_bytes, cand.stat().st_size)
        rp = out_dir / "run_receipt.json"
        if rp.is_file():
            try:
                receipt_rows = int(read_json(rp).get("n_rows_written", 0))
            except Exception:
                receipt_rows = 0

    completed_n = sum(1 for v in state.get("tasks", {}).values() if v.get("status") == "COMPLETED")
    runner_hb = state.get("runner_heartbeat_utc") or state.get("heartbeat_utc") or tinfo.get("runner_heartbeat_utc")
    runner_hb_age = _parse_iso_age_sec(runner_hb, now_utc=now_utc)
    return {
        "phase": str(state.get("phase", "UNKNOWN")),
        "current_task_id": cur_tid,
        "completed_tasks_n": completed_n,
        "total_tasks_n": len(state.get("tasks", {})),
        "runner_pid": state.get("runner_pid"),
        "child_pid": state.get("child_pid") or tinfo.get("child_pid"),
        "runner_liveness": {
            "runner_heartbeat_utc": runner_hb,
            "runner_heartbeat_age_sec": round(runner_hb_age, 1) if runner_hb_age is not None else None,
        },
        "inference_progress": {
            "current_task_id": cur_tid,
            "completed_tasks_n": completed_n,
            "log_bytes": log_bytes,
            "log_mtime": log_mtime,
            "pred_rows": pred_rows,
            "pred_bytes": pred_bytes,
            "receipt_rows": receipt_rows,
        },
        "runner_heartbeat_utc": runner_hb,
        "task_elapsed_sec": round(elapsed_sec, 1) if elapsed_sec is not None else None,
        "log_bytes": log_bytes,
        "log_mtime": log_mtime,
        "pred_rows": pred_rows,
        "pred_bytes": pred_bytes,
        "receipt_rows": receipt_rows,
        "gpu_util_pct": gpu_info.get("gpu_util_pct"),
        "gpu_mem_used_mib": gpu_info.get("mem_used_mib"),
    }


def has_made_real_progress(prev_snap: dict[str, Any] | None, cur_snap: dict[str, Any]) -> bool:
    """Return True ONLY if concrete inference progress advanced (runner heartbeat NEVER counts as progress)."""
    if not prev_snap:
        return True
    if prev_snap.get("current_task_id") != cur_snap.get("current_task_id"):
        return True
    if int(cur_snap.get("completed_tasks_n", 0)) > int(prev_snap.get("completed_tasks_n", 0)):
        return True
    if int(cur_snap.get("log_bytes", 0)) > int(prev_snap.get("log_bytes", 0)):
        return True
    if float(cur_snap.get("log_mtime", 0.0)) > float(prev_snap.get("log_mtime", 0.0)):
        return True
    if int(cur_snap.get("pred_rows", 0)) > int(prev_snap.get("pred_rows", 0)):
        return True
    if int(cur_snap.get("pred_bytes", 0)) > int(prev_snap.get("pred_bytes", 0)):
        return True
    if int(cur_snap.get("receipt_rows", 0)) > int(prev_snap.get("receipt_rows", 0)):
        return True
    return False


def _terminate_pid_and_wait(
    pid: int | None,
    *,
    dry_run: bool,
    pid_alive_fn: Callable[[int | None], bool] = pid_is_alive,
    wait_timeout_sec: float = 10.0,
) -> dict[str, Any]:
    if not pid or pid <= 0:
        return {"method": "none", "pid": pid, "exited": True, "ok": True}
    if dry_run:
        return {"method": "dry_run_terminate_wait", "pid": int(pid), "exited": True, "ok": True}
    try:
        if pid_alive_fn(pid):
            os.kill(int(pid), signal.SIGTERM)
            deadline = time.monotonic() + max(0.5, float(wait_timeout_sec))
            while time.monotonic() < deadline and pid_alive_fn(pid):
                time.sleep(0.25)
        if pid_alive_fn(pid) and hasattr(signal, "SIGKILL"):
            os.kill(int(pid), signal.SIGKILL)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and pid_alive_fn(pid):
                time.sleep(0.2)
        exited = not pid_alive_fn(pid)
        return {"method": "sigterm_wait_sigkill", "pid": int(pid), "exited": exited, "ok": exited}
    except ProcessLookupError:
        return {"method": "already_exited", "pid": int(pid), "exited": True, "ok": True}
    except Exception as exc:
        return {"method": "sigterm_wait_sigkill", "pid": int(pid), "exited": not pid_alive_fn(pid), "ok": False, "error": str(exc)}


def _stop_owned_runner_and_child_before_state_mutation(
    *,
    service_name: str,
    runner_pid: int | None,
    child_pid: int | None,
    dry_run: bool,
    pid_alive_fn: Callable[[int | None], bool] = pid_is_alive,
    stop_service_fn: Callable[[str, int | None, int | None], None] | None = None,
    wait_timeout_sec: float = 10.0,
) -> dict[str, Any]:
    """Stop systemd runner unit and owned runner/child PIDs and wait for exit BEFORE mutating queue state."""
    if stop_service_fn is not None:
        stop_service_fn(service_name, runner_pid, child_pid)
        return {"method": "custom_stop_hook", "service_stopped": True, "runner_exited": True, "child_exited": True}
    if not dry_run:
        subprocess.run(["systemctl", "--user", "stop", service_name], check=False)
    child_res = _terminate_pid_and_wait(child_pid, dry_run=dry_run, pid_alive_fn=pid_alive_fn, wait_timeout_sec=wait_timeout_sec)
    runner_res = _terminate_pid_and_wait(runner_pid, dry_run=dry_run, pid_alive_fn=pid_alive_fn, wait_timeout_sec=wait_timeout_sec)
    return {
        "method": "dry_run_stop_wait" if dry_run else "systemctl_stop_and_pid_wait",
        "service_stopped": True,
        "child": child_res,
        "runner": runner_res,
        "child_exited": bool(child_res.get("exited")),
        "runner_exited": bool(runner_res.get("exited")),
    }


def patrol_once(
    *,
    runtime_root: Path,
    state_path: Path,
    service_name: str = "uarcap-direction-d-runner.service",
    min_free_gb: float = 20.0,
    model_load_grace_sec: float = 900.0,
    max_stall_patrols: int = 2,
    max_restarts: int = 3,
    max_stall_restarts_per_task: int = 1,
    dry_run: bool = False,
    pid_alive_fn: Callable[[int | None], bool] = pid_is_alive,
    gpu_probe_fn: Callable[[], dict[str, Any]] | None = None,
    stop_service_fn: Callable[[str, int | None, int | None], None] | None = None,
    start_service_fn: Callable[[str], None] | None = None,
    now_utc: datetime.datetime | None = None,
) -> dict[str, Any]:
    """Execute one independent progress-aware watchdog patrol."""
    wd_dir = runtime_root / "watchdog"
    wd_dir.mkdir(parents=True, exist_ok=True)
    last_path = wd_dir / "WATCHDOG_LAST_PATROL.json"
    prev = read_json(last_path) if last_path.exists() else {}

    state = read_json(state_path) if state_path.exists() else {"phase": "MISSING", "tasks": {}}
    usage = shutil.disk_usage(str(runtime_root if runtime_root.exists() else Path.cwd()))
    free_gb = round(usage.free / (1024 ** 3), 2)
    gpu_info = (gpu_probe_fn or query_nvidia_smi)()
    cur_snap = collect_progress_snapshot(runtime_root=runtime_root, state=state, gpu_info=gpu_info, now_utc=now_utc)

    phase = cur_snap["phase"]
    cur_tid = cur_snap["current_task_id"]
    runner_pid = cur_snap["runner_pid"]
    child_pid = cur_snap["child_pid"]
    runner_alive = pid_alive_fn(runner_pid)
    child_alive = pid_alive_fn(child_pid)

    prev_snap = prev.get("progress_snapshot")
    stall_count = int(prev.get("consecutive_stalls", 0))
    restarts = int(prev.get("restarts_issued", 0))
    task_restarts: dict[str, int] = dict(prev.get("stall_restarts_by_task") or {})
    action = "NOOP_HEALTHY"
    reason: str | None = None

    def _start_runner_unit() -> None:
        if start_service_fn is not None:
            start_service_fn(service_name)
        elif not dry_run:
            subprocess.run(["systemctl", "--user", "start", service_name], check=False)

    if phase in TERMINAL_PHASES:
        stall_count = 0
        action = f"TERMINAL_{phase}"
    elif free_gb < min_free_gb:
        action = f"DISK_LOW_WARNING_{free_gb}GB"
        reason = f"Free disk {free_gb} GB < {min_free_gb} GB"
    elif cur_tid and (state.get("tasks", {}).get(cur_tid, {}).get("status") == "COMPLETED"):
        stall_count = 0
        action = "NOOP_TASK_ALREADY_COMPLETED"
    elif runner_pid is not None and (not runner_alive) and (not child_alive):
        # Runner unexpectedly exited while phase is still non-terminal!
        if restarts < max_restarts:
            restarts += 1
            stall_count = 0
            action = "RESTART_DEAD_RUNNER_DRY_RUN" if dry_run else "RESTART_DEAD_RUNNER"
            reason = f"Runner PID {runner_pid} dead during non-terminal phase {phase}"
            _start_runner_unit()
        else:
            action = "MAX_RESTARTS_REACHED_HALT"
            reason = f"Runner dead and restarts {restarts} >= {max_restarts}"
    elif has_made_real_progress(prev_snap, cur_snap):
        # Concrete inference progress detected (protects 150-min+ long Track A runs!)
        stall_count = 0
        action = "NOOP_PROGRESS_VERIFIED"
    elif cur_snap["task_elapsed_sec"] is not None and cur_snap["task_elapsed_sec"] < model_load_grace_sec:
        # Legitimate model-loading grace window
        stall_count = 0
        action = "NOOP_MODEL_LOAD_GRACE"
    else:
        # Zero concrete inference progress (runner heartbeat & GPU util alone do NOT count!)
        stall_count += 1
        if stall_count < max_stall_patrols:
            action = f"STALL_OBSERVED_{stall_count}_OF_{max_stall_patrols}"
            reason = "No concrete inference progress (log/output/row/task); runner heartbeat alone does not reset stall counter"
        else:
            t_used = int(task_restarts.get(str(cur_tid), 0))
            if cur_tid and t_used >= max_stall_restarts_per_task:
                # Per-task stall budget exhausted:
                # 1. Stop owned runner service + child/runner PIDs FIRST and wait for exit!
                _stop_owned_runner_and_child_before_state_mutation(
                    service_name=service_name,
                    runner_pid=runner_pid,
                    child_pid=child_pid,
                    dry_run=dry_run,
                    pid_alive_fn=pid_alive_fn,
                    stop_service_fn=stop_service_fn,
                )
                # 2. Re-read queue state after process exit, then mark ONLY this task FAILED!
                fresh_state = read_json(state_path) if state_path.exists() else state
                if cur_tid in fresh_state.get("tasks", {}):
                    fresh_state["tasks"][cur_tid]["status"] = "FAILED"
                    fresh_state["tasks"][cur_tid]["child_pid"] = None
                    fresh_state["tasks"][cur_tid]["last_error"] = "WATCHDOG_CONFIRMED_STALL_BUDGET_EXHAUSTED"
                    fresh_state["tasks"][cur_tid]["updated_utc"] = utcnow()
                    fresh_state["current_task_id"] = None
                    fresh_state["child_pid"] = None
                    fresh_state["runner_pid"] = None
                    fresh_state["updated_utc"] = utcnow()
                    atomic_write_json(state_path, fresh_state)
                stall_count = 0
                if restarts < max_restarts:
                    restarts += 1
                    action = "MARK_TASK_FAILED_AND_CONTINUE_DRY_RUN" if dry_run else "MARK_TASK_FAILED_AND_CONTINUE"
                    reason = f"Task {cur_tid} stalled beyond per-task budget ({max_stall_restarts_per_task}); stopped runner before marking FAILED"
                    _start_runner_unit()
                else:
                    action = "MARK_TASK_FAILED_MAX_RESTARTS_HALT_DRY_RUN" if dry_run else "MARK_TASK_FAILED_MAX_RESTARTS_HALT"
                    reason = f"Task {cur_tid} marked FAILED after stop, and global restarts {restarts} >= {max_restarts}"
            elif restarts < max_restarts:
                _stop_owned_runner_and_child_before_state_mutation(
                    service_name=service_name,
                    runner_pid=runner_pid,
                    child_pid=child_pid,
                    dry_run=dry_run,
                    pid_alive_fn=pid_alive_fn,
                    stop_service_fn=stop_service_fn,
                )
                restarts += 1
                if cur_tid:
                    task_restarts[str(cur_tid)] = t_used + 1
                stall_count = 0
                action = "RESTART_STALLED_TASK_DRY_RUN" if dry_run else "RESTART_STALLED_TASK"
                reason = f"Confirmed stall ({max_stall_patrols} patrols without inference progress) on {cur_tid}"
                _start_runner_unit()
            else:
                action = "MAX_RESTARTS_REACHED_HALT"
                reason = f"Confirmed stall and global restarts {restarts} >= {max_restarts}"

    record = {
        "schema": "uarcap_direction_d.watchdog_patrol.v2",
        "utc": (now_utc or datetime.datetime.now(datetime.timezone.utc)).isoformat(),
        "phase": phase,
        "completed_tasks": cur_snap["completed_tasks_n"],
        "total_tasks": cur_snap["total_tasks_n"],
        "free_disk_gb": free_gb,
        "runner_alive": runner_alive,
        "child_alive": child_alive,
        "progress_snapshot": cur_snap,
        "consecutive_stalls": stall_count,
        "restarts_issued": restarts,
        "stall_restarts_by_task": task_restarts,
        "action": action,
        "reason": reason,
        "dry_run": dry_run,
    }
    atomic_write_json(last_path, record)
    with (wd_dir / "watchdog_patrol_log.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return record
