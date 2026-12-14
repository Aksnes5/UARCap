#!/usr/bin/env python3
"""Safe Task-Boundary Maintenance Controller for UARCap V3 (Section 8).

Supports BOTH:
1. Cooperative drain (`request-drain` -> patched worker finishes current task, writes
   `DRAIN_BOUNDARY_REACHED.json`, exits cleanly without claiming next task).
2. One-time verified legacy worker handoff (`wait-boundary --legacy-worker-handoff`):
   waits until `--wait-for-task` (e.g., `p4a__chain_c_videoufo_500k__original__k5`) is
   `COMPLETE_VERIFIED` with persisted `RUN_RECEIPT.json` + `METRICS_SPLITS.json`, confirms
   `MAINTENANCE_WINDOW.json` is active so Watchdog cannot interfere, and ONLY at an verified
   post-completion boundary (with `--allow-legacy-sigterm`) sends `SIGTERM` to the verified
   own worker PID (`verify_own_worker_process == True`), confirms 0 scheduler PIDs remain,
   and writes `MAINTENANCE_BOUNDARY_VERIFIED.json`.

Safety invariants:
- NEVER interrupts an in-flight target task.
- NEVER kills an unverified PID.
- NEVER deletes `/home/bn/videoufo_research/gpu.lock`.
- NEVER modifies `TASK_DAG_LIVE.json` while worker is actively writing.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from uarcap_qfes.atomic_io import atomic_write_json, load_json, utc_now_iso
from uarcap_qfes.constants import STATE_COMPLETE_VERIFIED, STATE_RUNNING, STATE_SKIPPED_VALIDATED
from uarcap_qfes.execution_policy import (
    clear_drain_request,
    clear_maintenance_window,
    discover_active_policy,
    read_drain_reached,
    read_drain_request,
    read_maintenance_window,
    read_research_hold,
    write_drain_request,
    write_maintenance_window,
    write_research_hold,
)
from uarcap_qfes.watchdog import verify_own_worker_process
from uarcap_qfes.watchdog_recovery import find_scheduler_pids, pid_alive, read_pid


def _task_persisted_complete(runtime_root: Path, dag_doc: dict[str, Any], task_id: str) -> dict[str, Any]:
    by_id = {str(t["task_id"]): t for t in dag_doc.get("tasks", [])}
    t = by_id.get(task_id)
    if t is None:
        return {"found": False, "complete_persisted": False, "state": "NOT_FOUND"}
    st = str(t.get("state", "UNKNOWN"))
    ttype = str(t.get("task_type", ""))
    if st not in {STATE_COMPLETE_VERIFIED, STATE_SKIPPED_VALIDATED}:
        return {"found": True, "complete_persisted": False, "state": st}
    if ttype.startswith("eval_"):
        run_dir = runtime_root / "runs" / task_id
        has_receipt = (run_dir / "RUN_RECEIPT.json").is_file()
        has_metrics = (run_dir / "METRICS_SPLITS.json").is_file() or (run_dir / "METRICS_VIDHALLUC.json").is_file()
        return {
            "found": True,
            "state": st,
            "has_receipt": has_receipt,
            "has_metrics": has_metrics,
            "complete_persisted": bool(has_receipt and has_metrics),
        }
    return {"found": True, "state": st, "complete_persisted": True}


def inspect_boundary_status(runtime_root: Path) -> dict[str, Any]:
    rt = Path(runtime_root)
    dag_p = rt / "TASK_DAG_LIVE.json"
    dag = load_json(dag_p) if dag_p.is_file() else {}
    running = [t["task_id"] for t in dag.get("tasks", []) if t.get("state") == STATE_RUNNING]
    wpid = read_pid(rt)
    alive = pid_alive(wpid) if wpid else False
    sched_pids = find_scheduler_pids(rt)
    hb_p = rt / "HEARTBEAT.json"
    hb = load_json(hb_p) if hb_p.is_file() else {}
    maint = read_maintenance_window(rt)
    drain_req = read_drain_request(rt)
    drain_reached = read_drain_reached(rt)
    hold = read_research_hold(rt)

    exclusive_window_acquired = (maint is not None) and (not alive) and (len(sched_pids) == 0)
    return {
        "schema": "uarcap_v3.task_boundary_status.v1",
        "utc": utc_now_iso(),
        "runtime_root": str(rt),
        "worker_pid": wpid,
        "worker_alive": alive,
        "scheduler_pids": sched_pids,
        "running_dag_tasks": running,
        "heartbeat": hb,
        "maintenance_window_active": maint is not None,
        "drain_requested": drain_req is not None,
        "drain_boundary_reached": drain_reached is not None,
        "research_hold_active": hold is not None,
        "exclusive_maintenance_window_acquired": exclusive_window_acquired,
    }


def wait_for_safe_boundary(
    *,
    runtime_root: Path,
    wait_for_task: str | None = None,
    legacy_worker_handoff: bool = False,
    allow_legacy_sigterm: bool = False,
    timeout_sec: float = 5400.0,
    poll_interval_sec: float = 5.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], float] = time.monotonic,
    pid_alive_fn: Callable[[int | None], bool] = pid_alive,
    find_sched_fn: Callable[[Path], list[int]] = lambda p: find_scheduler_pids(p),
    verify_own_fn: Callable[[int, Path], bool] = lambda pid, rt: verify_own_worker_process(pid, rt),
    kill_fn: Callable[[int, int], None] = os.kill,
) -> dict[str, Any]:
    """Wait until an exclusive, verified task boundary is reached and record `MAINTENANCE_BOUNDARY_VERIFIED.json`."""
    rt = Path(runtime_root)
    if read_maintenance_window(rt) is None:
        return {
            "ok": False,
            "reason": "REFUSED_MAINTENANCE_WINDOW_NOT_ACTIVE",
            "hint": "Run `enter-maintenance` BEFORE waiting for boundary so Watchdog cannot restart the worker.",
        }

    deadline = now_fn() + float(timeout_sec)
    sigterm_sent_pid: int | None = None

    while True:
        dag_p = rt / "TASK_DAG_LIVE.json"
        dag = load_json(dag_p) if dag_p.is_file() else {}

        # Step 1: Never interrupt `wait_for_task` while it is not persisted complete
        if wait_for_task:
            chk = _task_persisted_complete(rt, dag, wait_for_task)
            if not chk["complete_persisted"]:
                if now_fn() >= deadline:
                    return {
                        "ok": False,
                        "reason": "TIMEOUT_WAITING_FOR_TARGET_TASK_COMPLETION",
                        "wait_for_task": wait_for_task,
                        "last_check": chk,
                    }
                sleep_fn(poll_interval_sec)
                continue

        wpid = read_pid(rt)
        alive = pid_alive_fn(wpid) if wpid else False
        sched_pids = find_sched_fn(rt)

        # Step 2: Check if worker has already exited cleanly (cooperative drain or completed)
        if not alive and len(sched_pids) == 0:
            receipt = {
                "schema": "uarcap_v3.maintenance_boundary_verified.v1",
                "verified_utc": utc_now_iso(),
                "ok": True,
                "mode": "LEGACY_HANDOFF_VERIFIED" if sigterm_sent_pid else "COOPERATIVE_OR_IDLE_VERIFIED",
                "wait_for_task": wait_for_task,
                "sigterm_sent_pid": sigterm_sent_pid,
                "scheduler_pids_remaining": [],
                "dag_json_valid": True,
                "exclusive_maintenance_window_acquired": True,
            }
            atomic_write_json(rt / "MAINTENANCE_BOUNDARY_VERIFIED.json", receipt)
            return receipt

        # Step 3: Optional one-time legacy worker boundary handoff ONLY after target task persisted complete
        if legacy_worker_handoff and allow_legacy_sigterm and sigterm_sent_pid is None:
            target_pid = wpid if (wpid and alive) else (sched_pids[0] if sched_pids else None)
            if target_pid is not None:
                if not verify_own_fn(target_pid, rt):
                    return {
                        "ok": False,
                        "reason": "REFUSED_UNVERIFIED_WORKER_PID",
                        "pid": target_pid,
                    }
                # Wait briefly if a fast CPU milestone (e.g. M9) is currently finishing (<30s)
                running_now = [t for t in dag.get("tasks", []) if t.get("state") == STATE_RUNNING]
                if running_now and running_now[0].get("task_type") == "milestone_delivery":
                    if now_fn() < deadline:
                        sleep_fn(poll_interval_sec)
                        continue
                kill_fn(target_pid, signal.SIGTERM)
                sigterm_sent_pid = target_pid

        if now_fn() >= deadline:
            return {
                "ok": False,
                "reason": "TIMEOUT_WAITING_FOR_WORKER_EXIT",
                "worker_pid": wpid,
                "worker_alive": alive,
                "scheduler_pids": sched_pids,
                "sigterm_sent_pid": sigterm_sent_pid,
            }
        sleep_fn(poll_interval_sec)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Safe task-boundary & maintenance hold controller for UARCap V3.")
    ap.add_argument("--runtime-root", type=Path, default=Path("/home/bn/uarcap_v3_runtime"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status")

    p_drain = sub.add_parser("request-drain")
    p_drain.add_argument("--owner", default="operator")
    p_drain.add_argument("--reason", default="selective_schedule_maintenance")

    p_maint = sub.add_parser("enter-maintenance")
    p_maint.add_argument("--owner", default="operator")
    p_maint.add_argument("--reason", default="selective_schedule_deploy")

    sub.add_parser("exit-maintenance")

    p_hold = sub.add_parser("enter-hold")
    p_hold.add_argument("--reason", default="OPERATOR_MANUAL_RESEARCH_HOLD")

    p_wait = sub.add_parser("wait-boundary")
    p_wait.add_argument("--wait-for-task", default=None)
    p_wait.add_argument("--legacy-worker-handoff", action="store_true")
    p_wait.add_argument("--allow-legacy-sigterm", action="store_true")
    p_wait.add_argument("--timeout-sec", type=float, default=5400.0)
    p_wait.add_argument("--poll-sec", type=float, default=5.0)

    args = ap.parse_args(argv)
    rt = args.runtime_root

    if args.cmd == "status":
        print(json.dumps(inspect_boundary_status(rt), indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "request-drain":
        p = write_drain_request(rt, owner=args.owner, reason=args.reason)
        print(json.dumps({"ok": True, "drain_file": str(p)}, indent=2))
        return 0
    if args.cmd == "enter-maintenance":
        p = write_maintenance_window(rt, owner=args.owner, reason=args.reason, expected_worker_pid=read_pid(rt))
        print(json.dumps({"ok": True, "maintenance_file": str(p)}, indent=2))
        return 0
    if args.cmd == "exit-maintenance":
        clear_maintenance_window(rt)
        clear_drain_request(rt)
        bv = rt / "MAINTENANCE_BOUNDARY_VERIFIED.json"
        if bv.exists():
            bv.unlink()
        print(json.dumps({"ok": True, "maintenance_window_cleared": True}, indent=2))
        return 0
    if args.cmd == "enter-hold":
        dag = load_json(rt / "TASK_DAG_LIVE.json") if (rt / "TASK_DAG_LIVE.json").is_file() else {}
        p = write_research_hold(rt, policy=discover_active_policy(rt), summary=dag.get("summary", {}), reason=args.reason)
        print(json.dumps({"ok": True, "research_hold_file": str(p)}, indent=2))
        return 0
    if args.cmd == "wait-boundary":
        res = wait_for_safe_boundary(
            runtime_root=rt,
            wait_for_task=args.wait_for_task,
            legacy_worker_handoff=args.legacy_worker_handoff,
            allow_legacy_sigterm=args.allow_legacy_sigterm,
            timeout_sec=args.timeout_sec,
            poll_interval_sec=args.poll_sec,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("ok") else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
