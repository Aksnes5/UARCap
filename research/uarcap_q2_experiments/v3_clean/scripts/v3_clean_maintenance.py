#!/usr/bin/env python3
"""30-minute unattended maintenance patrol for UARCap V3 Clean (offline, user-level).

Responsibilities:
  1. Inspect runner liveness & heartbeat age (`state/V3_CLEAN_HEARTBEAT.json`).
  2. Inspect shared GPU lock (`/home/bn/videoufo_research/gpu.lock`) & VRAM (NEVER kills GPU jobs).
  3. Inspect append-only prediction completeness against manifest-driven expected keys.
  4. Perform bounded exponential-backoff retry recovery for eligible resumable full tasks
     (`auto_retry_count < max_retries` and backoff elapsed) and propagate terminal failures.
  5. Restart `uarcap-v3-clean-runner.service` ONLY when legal runnable tasks remain and the
     runner is not active (skipped cleanly in `--simulate-offline` CPU test mode).
  6. Operate 100% offline with zero GitHub/network dependency; never touch Legal RAG, SSH,
     network services, ToDesk, Sunlogin, Wi-Fi watchdog, or legacy `/home/bn/uarcap_q2_runtime/v3/`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v3_clean_runner import (
    DEFAULT_ROOT,
    TERMINAL,
    TERMINAL_FAILURE,
    TERMINAL_SUCCESS,
    _count_jsonl_rows,
    load_json,
    pid_alive,
    utcnow,
    utcnow_dt,
    verify_task_artifacts,
    write_json_atomic,
)

DEFAULT_GPU_LOCK = Path("/home/bn/videoufo_research/gpu.lock")
RUNNER_SERVICE = "uarcap-v3-clean-runner.service"


def _systemctl_is_active(unit: str) -> str:
    try:
        r = subprocess.run(["systemctl", "--user", "is-active", unit], capture_output=True, text=True, check=False)
        return r.stdout.strip() or f"rc={r.returncode}"
    except Exception:
        return "unavailable"


def _systemctl_restart(unit: str) -> tuple[bool, str]:
    try:
        r = subprocess.run(["systemctl", "--user", "restart", unit], capture_output=True, text=True, check=False)
        return r.returncode == 0, (r.stdout + r.stderr).strip()
    except Exception as exc:
        return False, str(exc)


def _gpu_snapshot() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unavailable"


def run_maintenance_patrol(
    queue_path: Path,
    state_path: Path,
    root: Path = DEFAULT_ROOT,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK,
    simulate_offline: bool = False,
    allow_mock: bool = False,
    stale_heartbeat_sec: float = 600.0,
) -> dict[str, Any]:
    queue = load_json(queue_path, {"tasks": []})
    tasks_by_id = {t["id"]: t for t in queue.get("tasks", [])}
    state = load_json(state_path, None)
    hb_path = root / "state" / "V3_CLEAN_HEARTBEAT.json"
    hb = load_json(hb_path, {})
    stop_requested = (root / "state" / "V3_CLEAN_STOP_REQUESTED").exists()

    actions: list[str] = []
    warnings: list[str] = []
    now = utcnow_dt()

    hb_age_sec: float | None = None
    if hb.get("updated_utc"):
        try:
            hb_dt = datetime.fromisoformat(str(hb["updated_utc"]).replace("Z", "+00:00"))
            hb_age_sec = round((now - hb_dt).total_seconds(), 1)
        except Exception:
            hb_age_sec = None

    runner_active = "simulated_inactive" if simulate_offline else _systemctl_is_active(RUNNER_SERVICE)
    gpu_state = "simulated_cpu" if simulate_offline else _gpu_snapshot()
    gpu_lock_present = gpu_lock_path.exists()

    progress_summary: dict[str, Any] = {}
    state_modified = False

    if state is None:
        warnings.append("runner_state_not_initialized_yet")
    else:
        vb = state.get("version_binding") or {}
        st_tasks = state.get("tasks") or {}

        # 1. Inspect progress files & verify any claimed-complete tasks
        for tid, t in tasks_by_id.items():
            st = st_tasks.get(tid)
            if not st:
                continue
            pf_rel = t.get("progress_file")
            rows_obs = None
            if pf_rel:
                pf = Path(pf_rel) if Path(pf_rel).is_absolute() else (root / pf_rel)
                rows_obs = _count_jsonl_rows(pf)
            progress_summary[tid] = {
                "status": st.get("status"),
                "attempts": st.get("attempts", 0),
                "auto_retry_count": st.get("auto_retry_count", 0),
                "rows_observed": rows_obs,
            }

            # Recover dead RUNNING task (never kill live PID!)
            if st.get("status") == "RUNNING" and not pid_alive(st.get("pid")):
                st["status"] = "READY"
                st["pid"] = None
                st["note"] = "maintenance: recovered dead RUNNING task"
                actions.append(f"recovered_dead_running:{tid}")
                state_modified = True

            # Promote RETRY_WAIT whose backoff elapsed
            if st.get("status") == "RETRY_WAIT":
                nra = st.get("next_retry_after_utc")
                if not nra or now >= datetime.fromisoformat(str(nra).replace("Z", "+00:00")):
                    st["status"] = "READY"
                    st["note"] = f"maintenance: backoff elapsed for retry #{st.get('auto_retry_count', 0)}"
                    actions.append(f"promoted_retry_wait:{tid}")
                    state_modified = True

            # Bounded full-run resume check: if a task was marked COMPLETED but deep integrity fails (partial file), reopen within retry cap
            if st.get("status") == "COMPLETED" and t.get("integrity_spec") and not st.get("partial_mode_invoked"):
                ok, reason = verify_task_artifacts(t, root, version_binding=vb, allow_mock=allow_mock)
                if not ok:
                    max_r = int(t.get("max_retries", 0))
                    used_r = int(st.get("auto_retry_count", 0))
                    if used_r < max_r:
                        st["auto_retry_count"] = used_r + 1
                        st["status"] = "READY"
                        st["exit_code"] = None
                        st["note"] = f"maintenance: reopened incomplete artifact ({reason}); retry {used_r + 1}/{max_r}"
                        actions.append(f"reopened_incomplete_task:{tid}:{reason}")
                        state_modified = True
                    else:
                        warnings.append(f"incomplete_task_exhausted_retries:{tid}:{reason}")

        # 2. Propagate upstream terminal failures to BLOCKED_DEPENDENCY
        changed_prop = True
        while changed_prop:
            changed_prop = False
            for tid, t in tasks_by_id.items():
                st = st_tasks.get(tid)
                if not st or st.get("status") in TERMINAL or st.get("status") == "RUNNING":
                    continue
                failed_hard = [d for d in t.get("depends_on", []) if st_tasks.get(d, {}).get("status") in TERMINAL_FAILURE]
                if failed_hard:
                    st["status"] = "BLOCKED_DEPENDENCY"
                    st["blocked_by"] = failed_hard
                    st["finished_utc"] = utcnow()
                    st["note"] = f"maintenance: blocked by upstream {failed_hard}"
                    actions.append(f"propagated_block:{tid}")
                    state_modified = True
                    changed_prop = True

        # Determine if legal runnable work remains
        has_runnable = any(
            st.get("status") in ("READY", "PENDING", "RETRY_WAIT")
            for st in st_tasks.values()
        )
        if state_modified:
            state["updated_utc"] = utcnow()
            write_json_atomic(state_path, state)

        # Restart runner ONLY if not stopped, legal work remains, and runner is dead/inactive
        if not stop_requested and has_runnable and runner_active != "active":
            if simulate_offline:
                actions.append("would_restart_runner_service:simulated_offline")
            else:
                ok_rs, msg_rs = _systemctl_restart(RUNNER_SERVICE)
                actions.append(f"restart_runner_service:{'ok' if ok_rs else 'fail'}:{msg_rs[:120]}")
        elif hb_age_sec is not None and hb_age_sec > stale_heartbeat_sec and runner_active == "active":
            warnings.append(f"runner_heartbeat_stale:{hb_age_sec}s")

    report = {
        "schema": "uarcap_q2_v3_clean.maintenance_report.v1",
        "checked_utc": utcnow(),
        "simulate_offline": simulate_offline,
        "runner_service_status": runner_active,
        "heartbeat_age_sec": hb_age_sec,
        "gpu_snapshot": gpu_state,
        "gpu_lock_present": gpu_lock_present,
        "stop_requested": stop_requested,
        "runner_overall_status": state.get("status") if state else None,
        "actions_taken": actions,
        "warnings": warnings,
        "task_progress": progress_summary,
    }

    status_out = root / "state" / "V3_CLEAN_MAINTENANCE_STATUS.json"
    log_out = root / "logs" / "v3_clean_maintenance.jsonl"
    write_json_atomic(status_out, report)
    log_out.parent.mkdir(parents=True, exist_ok=True)
    with log_out.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, ensure_ascii=False) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--gpu-lock", type=Path, default=DEFAULT_GPU_LOCK)
    ap.add_argument("--simulate-offline", action="store_true")
    ap.add_argument("--allow-mock", action="store_true")
    args = ap.parse_args(argv)
    rep = run_maintenance_patrol(
        queue_path=args.queue,
        state_path=args.state,
        root=args.root,
        gpu_lock_path=args.gpu_lock,
        simulate_offline=args.simulate_offline,
        allow_mock=args.allow_mock,
    )
    print(json.dumps({"ok": True, "actions": rep["actions_taken"], "warnings": rep["warnings"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
