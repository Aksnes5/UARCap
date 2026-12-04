"""Progress-aware 30-min watchdog for UARCap Direction D Extension (Full Extension Queue + E1-only).

Strict Production Invariants (P0 #1):
  1. Full Extension Watchdog (`run_full_extension_watchdog_patrol`) monitors `FULL_EXTENSION_QUEUE_STATE.json`
     across ALL 16 phases (`WAITING_ORIGINAL_D`, E1 stages, E2 Track A, E2 Track B, Analyses, and terminals)
     rather than stale E1-only state.
  2. NEVER treats ordinary log growth, runner heartbeat updates, or GPU usage belonging to OTHER PIDs as
     valid scientific progress.
  3. Measures genuine scientific progress exclusively via:
     - Strictly parsed valid non-mock prediction records (`predictions.jsonl` / Track A captions / traces),
     - Verified stage/phase advancement (`phase` / `current_stage` / `current_task_id` transition),
     - Process liveness and per-PID GPU compute-app ownership (`nvidia-smi --query-compute-apps=pid,used_memory`).
  4. Explicitly distinguishes legitimate non-inference states from true stalls:
     - `WAITING_ORIGINAL_D`: legitimate wait while original Direction D is active / holds gpu.lock.
     - GPU stages within `model_load_grace_sec` (default 900s) with alive `child_pid`: normal model loading.
     - CPU stages (`E1_PREFLIGHT`, `E2_PREFLIGHT`, `E1_ANALYSIS`, `E2_ANALYSIS`) within `cpu_stage_grace_sec`
       with alive PID: normal CPU verification/bootstrap.
     - Terminal phases (`COMPLETED`, `PARTIAL_FAILURE`, `BLOCKED_EXTERNAL`, `BLOCKED_BY_GATE`): immediate NOOP.
  5. Bounded recovery (`<= max_restarts`, default 3) after `stall_patrols_required` (default 2) consecutive
     stalled patrols (or confirmed dead task process while `RUNNING`).
  6. NEVER bypasses failed gates, NEVER infinite-restarts, NEVER touches original Direction D systemd units!
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from uarcap_direction_d.io_utils import atomic_write_json, read_json, utcnow

from .full_queue_orchestrator import (
    CPU_PHASES,
    GPU_PHASES,
    TERMINAL_PHASES,
    count_valid_track_a_records,
    count_valid_track_b_records,
)
from .track_a_ext_adapter import PROGRESS_FILENAME

TRACK_A_PROGRESS_PHASES: tuple[str, ...] = (
    "MODEL_LOADING",
    "INFERENCING",
    "WRITING_FINAL_JSON",
    "COMPLETED",
)


def _parse_iso_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except Exception:
        return None


def _elapsed_sec(since_iso: str | None, now_dt: datetime) -> float:
    dt = _parse_iso_utc(since_iso)
    if dt is None:
        return 0.0
    return max(0.0, (now_dt - dt).total_seconds())


def _is_pid_alive(pid: int | None) -> bool:
    if pid is None or int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _query_gpu_compute_apps() -> dict[str, Any]:
    """Query per-PID GPU compute app ownership + aggregate VRAM/util via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return {"available": False, "gpu_util_pct": None, "gpu_mem_mib": None, "compute_apps": []}
    util_pct, mem_mib = None, None
    apps: list[dict[str, Any]] = []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip().splitlines()
        if out:
            u, m = [float(x.strip()) for x in out[0].split(",")[:2]]
            util_pct, mem_mib = u, m
    except Exception:
        pass
    try:
        aout = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip().splitlines()
        for line in aout:
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                apps.append({"pid": int(parts[0]), "used_memory_mib": float(parts[1])})
    except Exception:
        pass
    return {"available": True, "gpu_util_pct": util_pct, "gpu_mem_mib": mem_mib, "compute_apps": apps}


def _pid_tree(root_pid: int | None) -> set[int]:
    """Return {root_pid} plus direct/indirect child PIDs on Linux via /proc (safe cross-platform fallback)."""
    if root_pid is None or int(root_pid) <= 0:
        return set()
    pids = {int(root_pid)}
    proc_dir = Path("/proc")
    if not proc_dir.exists():
        return pids
    children_map: dict[int, list[int]] = {}
    for entry in proc_dir.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat_txt = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
            rp = stat_txt.rfind(")")
            if rp < 0:
                continue
            fields = stat_txt[rp + 2:].split()
            if len(fields) >= 2 and fields[1].isdigit():
                ppid = int(fields[1])
                children_map.setdefault(ppid, []).append(int(entry.name))
        except Exception:
            continue
    stack = [int(root_pid)]
    while stack:
        cur = stack.pop()
        for ch in children_map.get(cur, []):
            if ch not in pids:
                pids.add(ch)
                stack.append(ch)
    return pids


def _resolve_active_output_path(stage_entry: dict[str, Any], qstate: dict[str, Any]) -> str | None:
    """Resolve the active output/attempt path currently being written, prioritizing live attempt_dir."""
    return (
        stage_entry.get("attempt_dir")
        or qstate.get("current_attempt_dir")
        or qstate.get("current_output_path")
        or stage_entry.get("output_path")
    )


def _read_track_a_progress_receipt(out_path: Path) -> dict[str, Any] | None:
    """Read atomic per-sample Track A progress receipt emitted by track_a_ext_adapter (P0-2)."""
    base_dir = out_path if out_path.is_dir() else out_path.parent
    prog_p = base_dir / PROGRESS_FILENAME
    if not prog_p.exists() or not prog_p.is_file():
        return None
    try:
        data = read_json(prog_p)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if data.get("is_synthetic_mock") is True:
        return None
    if "MOCK" in str(data.get("arm_name", "")).upper():
        return None
    ta_phase = str(data.get("phase", ""))
    if ta_phase not in TRACK_A_PROGRESS_PHASES:
        return None
    try:
        completed = int(data.get("completed_samples", -1))
        expected = int(data.get("expected_samples", 0))
    except Exception:
        return None
    if completed < 0:
        return None
    return {
        "path": str(prog_p),
        "phase": ta_phase,
        "completed_samples": completed,
        "expected_samples": expected,
        "last_image_id": data.get("last_image_id"),
        "last_sample_utc": data.get("last_sample_utc"),
        "updated_utc": data.get("updated_utc"),
        "pid": data.get("pid"),
    }


def _count_stage_valid_records(
    phase: str,
    stage_entry: dict[str, Any],
    qstate: dict[str, Any],
) -> tuple[int, str | None, dict[str, Any] | None]:
    """Measure strictly valid scientific prediction records/artifacts directly from the active attempt/output path."""
    out_p_raw = _resolve_active_output_path(stage_entry, qstate)
    if not out_p_raw:
        return int(stage_entry.get("valid_records", 0)), None, None
    p = Path(out_p_raw)
    if phase in ("E1_FORMAL", "E1_REPLAY_SMOKE", "E1_SWAP_SMOKE", "E2_TRACK_B_SMOKE", "E2_TRACK_B_FORMAL"):
        target = p / "predictions.jsonl" if (p.is_dir() or p.suffix != ".jsonl") else p
        return count_valid_track_b_records(target, reject_mock=True), str(target), None
    if phase in ("E2_TRACK_A_SMOKE", "E2_TRACK_A_FORMAL"):
        final_cnt = count_valid_track_a_records(p, reject_mock=True)
        ta_prog = _read_track_a_progress_receipt(p)
        prog_cnt = int(ta_prog["completed_samples"]) if ta_prog is not None else 0
        return max(final_cnt, prog_cnt), str(p), ta_prog
    # Preflight / Analysis CPU phases: check whether receipt artifact exists
    if p.exists() and p.is_file():
        return 1, str(p), None
    return 0, str(p), None


def _append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _assert_safe_runner_service(runner_service: str) -> None:
    """Hard guardrail: watchdog may NEVER stop or restart original Direction D services."""
    if runner_service.strip() in (
        "uarcap-direction-d-runner.service",
        "uarcap-direction-d-watchdog.service",
        "uarcap-direction-d-watchdog.timer",
    ):
        raise ValueError(f"FORBIDDEN_WATCHDOG_TARGET_ORIGINAL_D_SERVICE:{runner_service}")


def _execute_bounded_restart(
    runner_service: str,
    *,
    restart_callback: Callable[[str], Any] | None = None,
    subprocess_runner: Callable[..., Any] | None = None,
    service_status_probe: Callable[[str], str] | None = None,
    timeout_sec: int = 20,
) -> dict[str, Any]:
    """Execute bounded service restart with explicit returncode, timeout, exception & post-restart active verification (P1-2)."""
    _assert_safe_runner_service(runner_service)
    base_diag: dict[str, Any] = {
        "target_service": runner_service,
        "returncode": None,
        "service_state": None,
        "stderr": None,
        "error": None,
    }

    if restart_callback is not None:
        try:
            cb_res = restart_callback(runner_service)
        except Exception as exc:
            return {**base_diag, "outcome": "RESTART_FAILED", "service_state": "CALLBACK_EXCEPTION", "error": str(exc)}
        if isinstance(cb_res, dict) and cb_res.get("outcome") in ("RESTART_CONFIRMED", "RESTART_REQUESTED", "RESTART_FAILED"):
            return {**base_diag, **cb_res}
        if cb_res is False:
            return {**base_diag, "outcome": "RESTART_FAILED", "service_state": "CALLBACK_RETURNED_FALSE", "error": "CALLBACK_RETURNED_FALSE"}
        if service_status_probe is not None:
            try:
                state = str(service_status_probe(runner_service) or "").strip()
            except Exception as exc:
                return {**base_diag, "outcome": "RESTART_FAILED", "service_state": "STATUS_PROBE_ERROR", "error": str(exc)}
            if state == "active":
                return {**base_diag, "outcome": "RESTART_CONFIRMED", "returncode": 0, "service_state": state}
            if state in ("activating", "reloading"):
                return {**base_diag, "outcome": "RESTART_REQUESTED", "returncode": 0, "service_state": state}
            return {
                **base_diag,
                "outcome": "RESTART_FAILED",
                "returncode": 0,
                "service_state": state,
                "error": f"POST_RESTART_SERVICE_NOT_ACTIVE:{state}",
            }
        return {**base_diag, "outcome": "RESTART_CONFIRMED", "returncode": 0, "service_state": "active"}

    if subprocess_runner is None and not (sys.platform.startswith("linux") and shutil.which("systemctl")):
        return {
            **base_diag,
            "outcome": "RESTART_FAILED",
            "service_state": "UNAVAILABLE",
            "error": "SYSTEMCTL_UNAVAILABLE_ON_HOST",
        }

    runner = subprocess_runner or subprocess.run
    try:
        proc = runner(
            ["systemctl", "--user", "restart", runner_service],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            **base_diag,
            "outcome": "RESTART_FAILED",
            "service_state": "TIMEOUT",
            "error": f"RESTART_TIMEOUT_EXPIRED:{timeout_sec}s:{exc}",
        }
    except Exception as exc:
        return {
            **base_diag,
            "outcome": "RESTART_FAILED",
            "service_state": "EXCEPTION",
            "error": str(exc),
        }

    rc = int(getattr(proc, "returncode", -1))
    stderr_txt = str(getattr(proc, "stderr", "") or "").strip()
    if rc != 0:
        return {
            **base_diag,
            "outcome": "RESTART_FAILED",
            "returncode": rc,
            "service_state": "RESTART_CMD_NONZERO",
            "stderr": stderr_txt,
            "error": f"SYSTEMCTL_RESTART_EXIT_{rc}:{stderr_txt}",
        }

    # Post-restart verification via systemctl --user is-active (or injectable probe)
    try:
        if service_status_probe is not None:
            state = str(service_status_probe(runner_service) or "").strip()
        else:
            st_proc = runner(
                ["systemctl", "--user", "is-active", runner_service],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            state = str(getattr(st_proc, "stdout", "") or "").strip()
    except subprocess.TimeoutExpired as exc:
        return {
            **base_diag,
            "outcome": "RESTART_REQUESTED",
            "returncode": 0,
            "service_state": "STATUS_CHECK_TIMEOUT",
            "error": f"IS_ACTIVE_TIMEOUT:{exc}",
        }
    except Exception as exc:
        return {
            **base_diag,
            "outcome": "RESTART_REQUESTED",
            "returncode": 0,
            "service_state": "STATUS_CHECK_EXCEPTION",
            "error": str(exc),
        }

    if state == "active":
        return {**base_diag, "outcome": "RESTART_CONFIRMED", "returncode": 0, "service_state": state}
    if state in ("activating", "reloading"):
        return {**base_diag, "outcome": "RESTART_REQUESTED", "returncode": 0, "service_state": state}
    return {
        **base_diag,
        "outcome": "RESTART_FAILED",
        "returncode": 0,
        "service_state": state or "unknown",
        "error": f"POST_RESTART_SERVICE_NOT_ACTIVE:{state or 'unknown'}",
    }


def _restart_outcome_to_action(outcome: str) -> str:
    if outcome == "RESTART_CONFIRMED":
        return "BOUNDED_RESTART_CONFIRMED"
    if outcome == "RESTART_REQUESTED":
        return "BOUNDED_RESTART_REQUESTED"
    return "BOUNDED_RESTART_FAILED"


def run_full_extension_watchdog_patrol(
    *,
    runtime_root: Path,
    state_filename: str = "FULL_EXTENSION_QUEUE_STATE.json",
    runner_service: str = "uarcap-direction-d-ext-runner.service",
    max_restarts: int = 3,
    stall_patrols_required: int = 2,
    model_load_grace_sec: int = 900,
    cpu_stage_grace_sec: int = 1800,
    final_write_grace_sec: int = 300,
    dry_run: bool = False,
    now_utc: datetime | None = None,
    pid_alive_probe: Callable[[int | None], bool] | None = None,
    gpu_probe: Callable[[], dict[str, Any]] | None = None,
    restart_callback: Callable[[str], Any] | None = None,
    subprocess_runner: Callable[..., Any] | None = None,
    service_status_probe: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Progress-aware 30-min watchdog monitoring FULL_EXTENSION_QUEUE_STATE.json across all 16 phases."""
    _assert_safe_runner_service(runner_service)
    runtime_root = Path(runtime_root)
    wd_dir = runtime_root / "watchdog"
    wd_dir.mkdir(parents=True, exist_ok=True)
    wd_state_p = wd_dir / "FULL_WATCHDOG_STATE.json"
    wd_log_p = wd_dir / "full_watchdog_patrol_log.jsonl"
    q_state_p = runtime_root / state_filename

    now_dt = now_utc or datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    is_alive = pid_alive_probe or _is_pid_alive
    gpu = (gpu_probe or _query_gpu_compute_apps)()

    prev = read_json(wd_state_p) if wd_state_p.exists() else {
        "restarts": 0,
        "stall_count": 0,
        "last_stage_key": None,
        "last_valid_records": 0,
        "last_progress_utc": None,
    }

    if not q_state_p.exists():
        rec = {
            "utc": now_iso,
            "action": "NOOP_WAITING_FOR_FULL_QUEUE_STATE",
            "state_file": str(q_state_p),
            "gpu": gpu,
        }
        _append_jsonl(wd_log_p, rec)
        return rec

    qstate = read_json(q_state_p)
    phase = str(qstate.get("phase", "UNKNOWN"))
    cur_stage = qstate.get("current_stage") or qstate.get("current_task_id")
    cur_model = qstate.get("current_model")
    stages = qstate.get("stages", {})
    stage_entry = stages.get(cur_stage, {}) if cur_stage else {}

    # 1. Terminal phases: NEVER restart
    if phase in TERMINAL_PHASES:
        rec = {
            "utc": now_iso,
            "phase": phase,
            "action": f"TERMINAL_{phase}_NOOP",
            "restarts": int(prev.get("restarts", 0)),
            "gpu": gpu,
        }
        _append_jsonl(wd_log_p, rec)
        return rec

    runner_pid = qstate.get("runner_pid")
    child_pid = qstate.get("child_pid") or stage_entry.get("pid")
    runner_alive = is_alive(runner_pid) if runner_pid else False
    child_alive = is_alive(child_pid) if child_pid else False

    # Check if GPU compute apps belong specifically to OUR runner/child PID tree (ignore unrelated processes!)
    our_pids = _pid_tree(runner_pid) | _pid_tree(child_pid)
    owned_gpu_apps = [a for a in gpu.get("compute_apps", []) if int(a.get("pid", -1)) in our_pids]
    other_gpu_apps = [a for a in gpu.get("compute_apps", []) if int(a.get("pid", -1)) not in our_pids]
    owned_gpu_active = len(owned_gpu_apps) > 0

    # 2. Legitimate wait for original Direction D
    if phase == "WAITING_ORIGINAL_D":
        if runner_alive:
            prev["stall_count"] = 0
            prev["last_stage_key"] = f"{phase}:{cur_stage}"
            prev["updated_utc"] = now_iso
            atomic_write_json(wd_state_p, prev)
            rec = {
                "utc": now_iso,
                "phase": phase,
                "current_stage": cur_stage,
                "runner_alive": runner_alive,
                "action": "NOOP_LEGITIMATE_WAIT_ORIGINAL_D",
                "other_gpu_apps_ignored": len(other_gpu_apps),
            }
            _append_jsonl(wd_log_p, rec)
            return rec
        # Runner died while waiting! Fall through to dead-process recovery.

    # 3. Compute strict valid scientific records from the LIVE attempt/output path (NEVER log_bytes or heartbeat!)
    valid_records, monitored_path, ta_progress = _count_stage_valid_records(phase, stage_entry, qstate)
    expected_records = int(stage_entry.get("expected_records") or qstate.get("current_expected_records") or 0)
    # Include monitored_path AND stage_started_utc so switching models, starting a new retry attempt,
    # or re-entering a stage ALWAYS resets the progress baseline cleanly!
    stage_started_iso = stage_entry.get("started_utc") or qstate.get("stage_started_utc")
    stage_key = f"{phase}:{cur_stage}:{cur_model}:{monitored_path}:{stage_started_iso}"
    stage_elapsed = _elapsed_sec(stage_started_iso, now_dt)

    stage_advanced = (stage_key != prev.get("last_stage_key"))
    # Only compare against prev["last_valid_records"] within the EXACT same stage+model+attempt!
    records_increased = (not stage_advanced) and (valid_records > int(prev.get("last_valid_records", 0)))
    progressed = stage_advanced or records_increased

    action = "NOOP_PROGRESS_VERIFIED"
    diagnostic_reason = "VALID_PROGRESS"
    proc_alive = child_alive or runner_alive

    # Track A explicit sub-phase awareness (P0-2: non-streaming EVCap progress receipt)
    ta_phase = ta_progress.get("phase") if ta_progress else None
    ta_write_elapsed = (
        _elapsed_sec(ta_progress.get("updated_utc") or ta_progress.get("last_sample_utc"), now_dt)
        if ta_progress
        else None
    )

    if not proc_alive:
        # Dead runner/child while in non-terminal phase -> immediate stall trigger (even on first patrol of stage)!
        prev["stall_count"] = max(int(prev.get("stall_count", 0)) + 1, stall_patrols_required)
        diagnostic_reason = "TASK_PROCESS_DEAD_IN_ACTIVE_PHASE"
        action = "STALL_WARNING_OBSERVED"
    elif progressed:
        prev["stall_count"] = 0
        prev["last_progress_utc"] = now_iso
        diagnostic_reason = "STAGE_ADVANCED" if stage_advanced else "VALID_RECORDS_INCREASED"
    elif (
        phase in ("E2_TRACK_A_SMOKE", "E2_TRACK_A_FORMAL")
        and ta_phase == "WRITING_FINAL_JSON"
        and ta_write_elapsed is not None
        and ta_write_elapsed < final_write_grace_sec
    ):
        # Legitimate final-JSON write window after all Track A samples have finished beam search
        action = "NOOP_WRITING_FINAL_JSON_GRACE"
        diagnostic_reason = f"TRACK_A_WRITING_FINAL_JSON_{int(ta_write_elapsed)}s_LT_{final_write_grace_sec}s"
    elif phase in GPU_PHASES and valid_records == 0 and stage_elapsed < model_load_grace_sec:
        # Legitimate model load grace window (e.g. 27B vLLM / Mistral / EVCap startup)
        action = "NOOP_MODEL_LOAD_GRACE"
        diagnostic_reason = f"MODEL_LOADING_WITHIN_GRACE_{int(stage_elapsed)}s_LT_{model_load_grace_sec}s"
    elif phase in CPU_PHASES and stage_elapsed < cpu_stage_grace_sec:
        # Legitimate CPU preflight or bootstrap statistical analysis
        action = "NOOP_CPU_STAGE_GRACE"
        diagnostic_reason = f"CPU_STAGE_RUNNING_{int(stage_elapsed)}s_LT_{cpu_stage_grace_sec}s"
    else:
        # Genuine lack of valid scientific progress (ordinary log growth & other-PID GPU usage IGNORED!)
        prev["stall_count"] = int(prev.get("stall_count", 0)) + 1
        diagnostic_reason = (
            "NO_VALID_RECORD_GROWTH_OWNED_GPU_IDLE"
            if (phase in GPU_PHASES and not owned_gpu_active)
            else "NO_VALID_RECORD_GROWTH_PAST_GRACE"
        )
        action = "STALL_WARNING_OBSERVED"

    # Bounded recovery trigger with explicit outcome verification (P1-2)
    restart_outcome: str | None = None
    restart_diagnostic: dict[str, Any] | None = None
    if int(prev.get("stall_count", 0)) >= stall_patrols_required:
        if int(prev.get("restarts", 0)) < max_restarts:
            prev["restarts"] = int(prev.get("restarts", 0)) + 1
            prev["stall_count"] = 0
            if dry_run:
                action = "BOUNDED_RESTART_DRY_RUN"
                restart_outcome = "DRY_RUN"
            else:
                restart_diagnostic = _execute_bounded_restart(
                    runner_service,
                    restart_callback=restart_callback,
                    subprocess_runner=subprocess_runner,
                    service_status_probe=service_status_probe,
                )
                restart_outcome = str(restart_diagnostic["outcome"])
                action = _restart_outcome_to_action(restart_outcome)
        else:
            action = "MAX_RESTARTS_EXHAUSTED_MANUAL_CHECK_REQUIRED"

    prev["last_stage_key"] = stage_key
    prev["last_valid_records"] = valid_records
    prev["updated_utc"] = now_iso
    atomic_write_json(wd_state_p, prev)

    rec = {
        "utc": now_iso,
        "phase": phase,
        "current_stage": cur_stage,
        "current_model": cur_model,
        "monitored_output_path": monitored_path,
        "stage_started_utc": stage_started_iso,
        "runner_pid": runner_pid,
        "child_pid": child_pid,
        "runner_alive": runner_alive,
        "child_alive": child_alive,
        "owned_gpu_active": owned_gpu_active,
        "owned_gpu_apps": owned_gpu_apps,
        "other_gpu_apps_ignored": len(other_gpu_apps),
        "valid_records": valid_records,
        "expected_records": expected_records,
        "track_a_progress_receipt": ta_progress,
        "stage_elapsed_sec": round(stage_elapsed, 1),
        "progressed": progressed,
        "diagnostic_reason": diagnostic_reason,
        "stall_count": prev["stall_count"],
        "restarts": prev["restarts"],
        "max_restarts": max_restarts,
        "restart_outcome": restart_outcome,
        "restart_diagnostic": restart_diagnostic,
        "action": action,
        "ignored_signals": ["ordinary_log_growth", "runner_heartbeat", "other_pid_gpu_utilization"],
    }
    _append_jsonl(wd_log_p, rec)
    return rec


def run_ext_watchdog_patrol(
    *,
    runtime_root: Path,
    state_filename: str = "QUEUE_STATE_E1_FORMAL.json",
    runner_service: str = "uarcap-direction-d-e1-runner.service",
    max_restarts: int = 3,
    stall_patrols_required: int = 2,
    dry_run: bool = False,
    restart_callback: Callable[[str], Any] | None = None,
    subprocess_runner: Callable[..., Any] | None = None,
    service_status_probe: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """E1-only watchdog patrol (hardened: NEVER counts log byte growth or heartbeat as progress)."""
    _assert_safe_runner_service(runner_service)
    runtime_root = Path(runtime_root)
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
    }

    gpu = _query_gpu_compute_apps()
    if not q_state_p.exists():
        rec = {
            "utc": utcnow(),
            "action": "NOOP_WAITING_FOR_FORMAL_STATE",
            "state_file": str(q_state_p),
            "gpu": gpu,
        }
        _append_jsonl(wd_log_p, rec)
        return rec

    qstate = read_json(q_state_p)
    phase = str(qstate.get("phase", "UNKNOWN"))
    cur_tid = qstate.get("current_task_id")

    if phase in TERMINAL_PHASES:
        rec = {"utc": utcnow(), "phase": phase, "action": f"TERMINAL_{phase}", "gpu": gpu}
        _append_jsonl(wd_log_p, rec)
        return rec

    valid_rows = 0
    monitored_pred = None
    if cur_tid:
        tinfo = qstate.get("tasks", {}).get(cur_tid, {})
        active_dir_raw = tinfo.get("attempt_dir") or qstate.get("current_task_output_dir") or tinfo.get("output_dir")
        active_dir = Path(active_dir_raw) if active_dir_raw else None
        if active_dir:
            monitored_pred = str(active_dir / "predictions.jsonl")
            if (active_dir / "predictions.jsonl").exists():
                valid_rows = count_valid_track_b_records(active_dir / "predictions.jsonl", reject_mock=True)

    # STRICT: ordinary log byte growth and heartbeat are IGNORED!
    # Track both task_id and monitored_pred so retry into a new attempt_dir resets baseline cleanly.
    task_attempt_key = f"{cur_tid}:{monitored_pred}"
    prev_key = prev.get("last_task_key") or (f"{prev.get('last_task_id')}:{monitored_pred}" if prev.get("last_task_id") == cur_tid else prev.get("last_task_id"))
    progressed = (task_attempt_key != prev_key) or (valid_rows > int(prev.get("last_pred_rows", 0)))

    action = "NOOP_PROGRESS_VERIFIED"
    restart_outcome: str | None = None
    restart_diagnostic: dict[str, Any] | None = None
    if progressed:
        prev["stall_count"] = 0
    else:
        prev["stall_count"] = int(prev.get("stall_count", 0)) + 1
        if prev["stall_count"] >= stall_patrols_required:
            if int(prev.get("restarts", 0)) < max_restarts:
                prev["restarts"] = int(prev.get("restarts", 0)) + 1
                prev["stall_count"] = 0
                if dry_run:
                    action = "BOUNDED_RESTART_DRY_RUN"
                    restart_outcome = "DRY_RUN"
                else:
                    restart_diagnostic = _execute_bounded_restart(
                        runner_service,
                        restart_callback=restart_callback,
                        subprocess_runner=subprocess_runner,
                        service_status_probe=service_status_probe,
                    )
                    restart_outcome = str(restart_diagnostic["outcome"])
                    action = _restart_outcome_to_action(restart_outcome)
            else:
                action = "MAX_RESTARTS_EXHAUSTED_MANUAL_CHECK_REQUIRED"

    prev["last_task_id"] = cur_tid
    prev["last_task_key"] = task_attempt_key
    prev["last_pred_rows"] = valid_rows
    prev["updated_utc"] = utcnow()
    atomic_write_json(wd_state_p, prev)

    rec = {
        "utc": utcnow(),
        "phase": phase,
        "current_task_id": cur_tid,
        "monitored_output_path": monitored_pred,
        "valid_pred_rows": valid_rows,
        "progressed": progressed,
        "stall_count": prev["stall_count"],
        "restarts": prev["restarts"],
        "restart_outcome": restart_outcome,
        "restart_diagnostic": restart_diagnostic,
        "action": action,
        "gpu": gpu,
        "ignored_signals": ["ordinary_log_growth", "runner_heartbeat"],
    }
    _append_jsonl(wd_log_p, rec)
    return rec
