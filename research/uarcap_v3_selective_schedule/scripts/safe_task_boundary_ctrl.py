#!/usr/bin/env python3
"""Safe Task-Boundary & Maintenance Controller for UARCap V3 (P0-1 Honest Race-Safe Design).

CRITICAL ARCHITECTURAL HONESTY (P0-1):
- The unpatched legacy Worker (`1df47f06` in memory) runs a tight `while True:` loop with
  ZERO cooperative drain/pause hooks, holds `self.dag` in memory, and claims the next READY
  task within <1 ms of persisting a completed task.
- Therefore, by DEFAULT, `wait-boundary` against a live unpatched legacy Worker explicitly
  returns `LEGACY_HANDOFF_UNSUPPORTED` (`ok=False`) and REFUSES to claim a race-free lossless
  hot handoff or send SIGTERM.
- Supported honest operating modes:
  1. COOPERATIVE_DRAIN (default for patched Worker): Worker reads `DRAIN_AFTER_CURRENT_TASK.json`,
     finishes its current task cleanly, writes `DRAIN_BOUNDARY_REACHED.json`, and exits 0.
  2. CONSERVATIVE_NATURAL_IDLE (always safe): Wait until no worker holds `v3_worker_singleton.lock`
     and `find_scheduler_pids == []`.
  3. EXPLICIT OPT-IN CONTROLLED LEGACY INTERRUPT (`--explicit-accept-controlled-legacy-interrupt`
     + `--confirm-accept-controlled-interrupt`): NEVER default. Dynamically identifies whatever
     task is currently RUNNING (never hardcodes P4A or PID 2210664), waits for that task to persist
     predictions + RUN_RECEIPT.json + METRICS_SPLITS.json + COMPLETE_VERIFIED, verifies live
     `(pid, proc_starttime, cmdline)` against PID reuse, refuses to interrupt any next task with
     `samples_done > max_discardable_samples` (default 0), and fails closed on any race/exception.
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


def read_proc_starttime(pid: int) -> int | None:
    """Read Linux `/proc/<pid>/stat` field 22 (starttime in clock ticks) to defeat PID reuse."""
    if pid <= 0:
        return None
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rest = raw.rsplit(")", 1)[1].split()
        return int(rest[19])  # field 22 minus 3 (comm, state, ppid -> idx 19 after ')')
    except Exception:
        return None


def probe_worker_singleton_lock_free(runtime_root: Path) -> dict[str, Any]:
    """Non-blocking probe of `<runtime_root>/v3_worker_singleton.lock` (NEVER unlinks)."""
    lp = Path(runtime_root) / "v3_worker_singleton.lock"
    if not lp.exists():
        return {"free": True, "reason": "lock_file_absent"}
    fh = open(lp, "a+", encoding="utf-8")
    try:
        try:
            import fcntl  # type: ignore

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                return {"free": True, "reason": "flock_acquired_and_released"}
            except BlockingIOError:
                return {"free": False, "reason": "held_by_active_worker"}
        except ImportError:
            try:
                import msvcrt  # type: ignore

                fh.seek(0)
                if lp.stat().st_size == 0:
                    return {"free": True, "reason": "empty_lock_file_win32"}
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    return {"free": True, "reason": "msvcrt_unlocked"}
                except OSError:
                    return {"free": False, "reason": "held_by_active_worker_win32"}
            except Exception as exc:
                return {"free": False, "reason": f"probe_error:{exc}"}
    finally:
        fh.close()


def detect_repo_supports_cooperative_drain(prod_repo_root: Path | None) -> bool:
    if prod_repo_root is None:
        return False
    orch_p = Path(prod_repo_root) / "research" / "uarcap_query_guided_selection" / "src" / "uarcap_qfes" / "dag_orchestrator.py"
    pol_p = Path(prod_repo_root) / "research" / "uarcap_query_guided_selection" / "src" / "uarcap_qfes" / "execution_policy.py"
    if not (orch_p.is_file() and pol_p.is_file()):
        return False
    txt = orch_p.read_text(encoding="utf-8", errors="replace")
    return "read_drain_request" in txt and "VERDICT_DRAINED_FOR_MAINTENANCE" in txt


def task_fully_persisted_complete(runtime_root: Path, dag_doc: dict[str, Any], task_id: str) -> dict[str, Any]:
    """Verify prediction file + RUN_RECEIPT.json + METRICS_SPLITS.json + DAG COMPLETE_VERIFIED."""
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
        has_pred = (run_dir / "generated_captions.json").is_file() or (run_dir / "METRICS_VIDHALLUC.json").is_file()
        has_receipt = (run_dir / "RUN_RECEIPT.json").is_file()
        has_metrics = (run_dir / "METRICS_SPLITS.json").is_file() or (run_dir / "METRICS_VIDHALLUC.json").is_file()
        return {
            "found": True,
            "state": st,
            "has_predictions": has_pred,
            "has_receipt": has_receipt,
            "has_metrics": has_metrics,
            "complete_persisted": bool(has_pred and has_receipt and has_metrics),
        }
    return {"found": True, "state": st, "complete_persisted": True}


def inspect_boundary_status(runtime_root: Path, prod_repo_root: Path | None = None) -> dict[str, Any]:
    rt = Path(runtime_root)
    dag_p = rt / "TASK_DAG_LIVE.json"
    dag = load_json(dag_p) if dag_p.is_file() else {}
    running = [t["task_id"] for t in dag.get("tasks", []) if t.get("state") == STATE_RUNNING]
    wpid = read_pid(rt)
    alive = pid_alive(wpid) if wpid else False
    sched_pids = find_scheduler_pids(rt)
    lock_probe = probe_worker_singleton_lock_free(rt)
    hb_p = rt / "HEARTBEAT.json"
    hb = load_json(hb_p) if hb_p.is_file() else {}
    maint = read_maintenance_window(rt)
    drain_req = read_drain_request(rt)
    drain_reached = read_drain_reached(rt)
    hold = read_research_hold(rt)
    coop = detect_repo_supports_cooperative_drain(prod_repo_root)

    exclusive_window_acquired = (
        (maint is not None)
        and (not alive)
        and (len(sched_pids) == 0)
        and bool(lock_probe["free"])
    )
    return {
        "schema": "uarcap_v3.task_boundary_status.v2",
        "utc": utc_now_iso(),
        "runtime_root": str(rt),
        "worker_pid": wpid,
        "worker_alive": alive,
        "worker_proc_starttime": read_proc_starttime(wpid) if (wpid and alive) else None,
        "scheduler_pids": sched_pids,
        "singleton_lock_probe": lock_probe,
        "repo_supports_cooperative_drain": coop,
        "running_dag_tasks": running,
        "heartbeat": hb,
        "maintenance_window_active": maint is not None,
        "drain_requested": drain_req is not None,
        "drain_boundary_reached": drain_reached is not None,
        "research_hold_active": hold is not None,
        "exclusive_maintenance_window_acquired": exclusive_window_acquired,
    }


def _fail_closed(rt: Path, payload: dict[str, Any]) -> dict[str, Any]:
    bv = rt / "MAINTENANCE_BOUNDARY_VERIFIED.json"
    if bv.exists():
        try:
            bv.unlink()
        except OSError:
            pass
    out = {"ok": False, "utc": utc_now_iso(), **payload}
    atomic_write_json(rt / "MAINTENANCE_BOUNDARY_FAILED.json", out)
    return out


def wait_for_safe_boundary(
    *,
    runtime_root: Path,
    prod_repo_root: Path | None = None,
    worker_supports_cooperative_drain: bool | None = None,
    explicit_accept_controlled_legacy_interrupt: bool = False,
    confirm_accept_controlled_interrupt: bool = False,
    max_discardable_samples: int = 0,
    timeout_sec: float = 5400.0,
    poll_interval_sec: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], float] = time.monotonic,
    pid_alive_fn: Callable[[int | None], bool] = pid_alive,
    find_sched_fn: Callable[[Path], list[int]] = lambda p: find_scheduler_pids(p),
    verify_own_fn: Callable[[int, Path], bool] = lambda pid, rt: verify_own_worker_process(pid, rt),
    proc_starttime_fn: Callable[[int], int | None] = read_proc_starttime,
    singleton_lock_free_fn: Callable[[Path], dict[str, Any]] = probe_worker_singleton_lock_free,
    watchdog_patrol_busy_fn: Callable[[Path], bool] | None = None,
    kill_fn: Callable[[int, int], None] = os.kill,
) -> dict[str, Any]:
    """Wait for a verified exclusive maintenance boundary with strict fail-closed race protection (P0-1)."""
    rt = Path(runtime_root)
    try:
        maint = read_maintenance_window(rt)
        if maint is None:
            return _fail_closed(
                rt,
                {
                    "status": "REFUSED_MAINTENANCE_WINDOW_NOT_ACTIVE",
                    "reason": "MAINTENANCE_WINDOW.json missing; run enter-maintenance first.",
                },
            )

        coop = (
            bool(worker_supports_cooperative_drain)
            if worker_supports_cooperative_drain is not None
            else detect_repo_supports_cooperative_drain(prod_repo_root)
        )

        # Dynamically discover live state (NEVER hardcode historical P4A or PID 2210664!)
        dag_p = rt / "TASK_DAG_LIVE.json"
        dag0 = load_json(dag_p) if dag_p.is_file() else {"tasks": []}
        initial_running = [str(t["task_id"]) for t in dag0.get("tasks", []) if t.get("state") == STATE_RUNNING]
        target_active_task = initial_running[0] if initial_running else None

        wpid0 = read_pid(rt)
        alive0 = pid_alive_fn(wpid0) if wpid0 else False
        sched0 = find_sched_fn(rt)
        lock0 = singleton_lock_free_fn(rt)

        # Case 1: Worker already exited / idle -> verify exclusive boundary immediately
        if (not alive0) and (len(sched0) == 0) and bool(lock0.get("free")):
            if watchdog_patrol_busy_fn is not None and watchdog_patrol_busy_fn(rt):
                return _fail_closed(
                    rt,
                    {
                        "status": "WATCHDOG_PATROL_IN_PROGRESS",
                        "reason": "Concurrent watchdog patrol holds watchdog_patrol.lock; retry after patrol exits.",
                    },
                )
            receipt = {
                "schema": "uarcap_v3.maintenance_boundary_verified.v2",
                "verified_utc": utc_now_iso(),
                "ok": True,
                "status": "BOUNDARY_VERIFIED_IDLE",
                "mode": "NATURAL_IDLE_OR_COOPERATIVE_DRAIN",
                "initial_running_task": target_active_task,
                "interrupted_task_id": None,
                "scheduler_pids_remaining": [],
                "singleton_lock_free": True,
                "dag_json_valid": True,
                "exclusive_maintenance_window_acquired": True,
            }
            atomic_write_json(rt / "MAINTENANCE_BOUNDARY_VERIFIED.json", receipt)
            return receipt

        # Case 2: Live UNPATCHED legacy worker -> refuse lossless hot handoff by default!
        if not coop:
            if not (explicit_accept_controlled_legacy_interrupt and confirm_accept_controlled_interrupt):
                return _fail_closed(
                    rt,
                    {
                        "status": "LEGACY_HANDOFF_UNSUPPORTED",
                        "reason": (
                            "Running legacy worker lacks cooperative drain/pause hooks and claims the next READY "
                            "task in <1ms after persisting a completed task. Zero-race lossless hot handoff is "
                            "architecturally impossible on the unpatched legacy worker."
                        ),
                        "observed_worker_pid": wpid0,
                        "observed_running_task": target_active_task,
                        "honest_alternatives": [
                            "1. Wait until the legacy worker exits naturally / completes its queue so v3_worker_singleton.lock is free.",
                            "2. Explicitly authorize controlled post-completion interruption via "
                            "`--explicit-accept-controlled-legacy-interrupt --confirm-accept-controlled-interrupt` "
                            "(waits for current active task to fully persist, refuses interrupting any next task with "
                            "samples_done > 0, and requires stopping legacy uarcap-v3-watchdog.timer first).",
                        ],
                    },
                )

        # Track initial (pid, starttime) identity so PID change or PID reuse is immediately caught!
        tracked_pid = wpid0 if (wpid0 and alive0) else (sched0[0] if sched0 else None)
        tracked_starttime = proc_starttime_fn(tracked_pid) if tracked_pid else None
        deadline = now_fn() + float(timeout_sec)
        sigterm_sent_pid: int | None = None
        interrupted_next_task: str | None = None

        while True:
            if watchdog_patrol_busy_fn is not None and watchdog_patrol_busy_fn(rt):
                if now_fn() >= deadline:
                    return _fail_closed(rt, {"status": "TIMEOUT_WATCHDOG_CONCURRENT", "reason": "Watchdog patrol busy until timeout."})
                sleep_fn(poll_interval_sec)
                continue

            dag = load_json(dag_p) if dag_p.is_file() else {"tasks": []}
            hb = load_json(rt / "HEARTBEAT.json") if (rt / "HEARTBEAT.json").is_file() else {}
            wpid = read_pid(rt)
            alive = pid_alive_fn(wpid) if wpid else False
            sched = find_sched_fn(rt)
            lock_st = singleton_lock_free_fn(rt)

            # Check clean exit
            if (not alive) and (len(sched) == 0) and bool(lock_st.get("free")):
                # Re-verify target task is fully persisted (predictions + receipt + metrics + DAG)
                if target_active_task is not None:
                    chk_done = task_fully_persisted_complete(rt, dag, target_active_task)
                    if not chk_done["complete_persisted"]:
                        return _fail_closed(
                            rt,
                            {
                                "status": "TARGET_TASK_NOT_PERSISTED_ON_EXIT",
                                "target_active_task": target_active_task,
                                "check": chk_done,
                            },
                        )
                receipt = {
                    "schema": "uarcap_v3.maintenance_boundary_verified.v2",
                    "verified_utc": utc_now_iso(),
                    "ok": True,
                    "status": "BOUNDARY_VERIFIED_CONTROLLED_LEGACY_INTERRUPT" if sigterm_sent_pid else "BOUNDARY_VERIFIED_COOPERATIVE_DRAIN",
                    "mode": "CONTROLLED_LEGACY_INTERRUPT" if sigterm_sent_pid else "COOPERATIVE_DRAIN",
                    "initial_running_task": target_active_task,
                    "sigterm_sent_pid": sigterm_sent_pid,
                    "interrupted_zero_progress_next_task": interrupted_next_task,
                    "scheduler_pids_remaining": [],
                    "singleton_lock_free": True,
                    "dag_json_valid": True,
                    "exclusive_maintenance_window_acquired": True,
                }
                atomic_write_json(rt / "MAINTENANCE_BOUNDARY_VERIFIED.json", receipt)
                return receipt

            # For cooperative patched worker, never send SIGTERM — only wait for cooperative exit!
            if coop:
                if now_fn() >= deadline:
                    return _fail_closed(
                        rt,
                        {
                            "status": "TIMEOUT_WAITING_COOPERATIVE_DRAIN",
                            "worker_pid": wpid,
                            "worker_alive": alive,
                            "drain_reached": read_drain_reached(rt) is not None,
                        },
                    )
                sleep_fn(poll_interval_sec)
                continue

            # --- Explicit Opt-In Controlled Legacy Interrupt Path ---
            # Step A: NEVER interrupt `target_active_task` until fully persisted (pred + receipt + metrics + DAG)
            if target_active_task is not None:
                chk = task_fully_persisted_complete(rt, dag, target_active_task)
                if not chk["complete_persisted"]:
                    if now_fn() >= deadline:
                        return _fail_closed(
                            rt,
                            {
                                "status": "TIMEOUT_WAITING_FOR_CURRENT_TASK_PERSISTENCE",
                                "target_active_task": target_active_task,
                                "last_check": chk,
                            },
                        )
                    sleep_fn(poll_interval_sec)
                    continue

            # Step B: Target task is persisted complete! Now verify exact worker identity and next-task progress
            if sigterm_sent_pid is None:
                cur_pid = wpid if (wpid and alive) else (sched[0] if sched else None)
                if cur_pid is None:
                    sleep_fn(poll_interval_sec)
                    continue
                if tracked_pid is not None and cur_pid != tracked_pid:
                    return _fail_closed(
                        rt,
                        {
                            "status": "REFUSED_WORKER_PID_CHANGED",
                            "initial_pid": tracked_pid,
                            "current_pid": cur_pid,
                            "reason": "Worker PID changed during wait (unexpected restart/watchdog intervention). Refusing signal.",
                        },
                    )
                cur_start = proc_starttime_fn(cur_pid)
                if tracked_starttime is not None and cur_start != tracked_starttime:
                    return _fail_closed(
                        rt,
                        {
                            "status": "REFUSED_PID_REUSE_DETECTED",
                            "pid": cur_pid,
                            "initial_starttime": tracked_starttime,
                            "current_starttime": cur_start,
                        },
                    )
                if not verify_own_fn(cur_pid, rt):
                    return _fail_closed(
                        rt,
                        {
                            "status": "REFUSED_UNVERIFIED_WORKER_PID",
                            "pid": cur_pid,
                        },
                    )

                # Inspect whether a next task already started in the <1ms window!
                running_now = [t for t in dag.get("tasks", []) if t.get("state") == STATE_RUNNING]
                if running_now:
                    nxt = running_now[0]
                    nxt_id = str(nxt["task_id"])
                    nxt_type = str(nxt.get("task_type", ""))
                    if nxt_type == "milestone_delivery":
                        # Short CPU milestone delivery: let it finish rather than interrupting git/packaging!
                        if now_fn() < deadline:
                            sleep_fn(poll_interval_sec)
                            continue
                    hb_tid = hb.get("task_id")
                    hb_samples = int(hb.get("samples_done") or 0) if hb_tid == nxt_id else 0
                    hb_act = str(hb.get("worker_activity", "")) if hb_tid == nxt_id else ""
                    if hb_samples > int(max_discardable_samples) and hb_act != "WAITING_GPU_LOCK":
                        return _fail_closed(
                            rt,
                            {
                                "status": "REFUSED_NONZERO_PROGRESS_NEXT_TASK",
                                "next_task_id": nxt_id,
                                "samples_done": hb_samples,
                                "max_discardable_samples": int(max_discardable_samples),
                                "worker_activity": hb_act,
                                "reason": (
                                    "Legacy worker already progressed into a new GPU task beyond max_discardable_samples. "
                                    "Refusing to interrupt active compute; re-run wait-boundary so this task finishes first."
                                ),
                            },
                        )
                    interrupted_next_task = nxt_id

                # Re-verify identity immediately before sending SIGTERM
                if (tracked_starttime is not None and proc_starttime_fn(cur_pid) != tracked_starttime) or (not verify_own_fn(cur_pid, rt)):
                    return _fail_closed(rt, {"status": "REFUSED_TOCTOU_IDENTITY_CHANGE", "pid": cur_pid})
                kill_fn(cur_pid, signal.SIGTERM)
                sigterm_sent_pid = cur_pid

            if now_fn() >= deadline:
                return _fail_closed(
                    rt,
                    {
                        "status": "TIMEOUT_WAITING_FOR_WORKER_EXIT",
                        "worker_pid": wpid,
                        "worker_alive": alive,
                        "scheduler_pids": sched,
                        "singleton_lock": lock_st,
                        "sigterm_sent_pid": sigterm_sent_pid,
                    },
                )
            sleep_fn(poll_interval_sec)
    except Exception as exc:
        return _fail_closed(
            rt,
            {
                "status": "MAINTENANCE_CONTROLLER_EXCEPTION",
                "error": f"{type(exc).__name__}:{exc}",
            },
        )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Race-safe task-boundary & maintenance hold controller for UARCap V3 (P0-1).")
    ap.add_argument("--runtime-root", type=Path, default=Path("/home/bn/uarcap_v3_runtime"))
    ap.add_argument("--prod-repo-root", type=Path, default=Path("/home/bn/UARCap_v3_repo"))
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
    p_wait.add_argument(
        "--explicit-accept-controlled-legacy-interrupt",
        action="store_true",
        help="Opt-in ONLY: allow post-completion controlled SIGTERM against an unpatched legacy worker (never default).",
    )
    p_wait.add_argument(
        "--confirm-accept-controlled-interrupt",
        action="store_true",
        help="Explicit double confirmation required alongside --explicit-accept-controlled-legacy-interrupt.",
    )
    p_wait.add_argument(
        "--max-discardable-samples",
        type=int,
        default=0,
        help="Refuse interrupting any newly started next task whose samples_done exceeds this limit (default: 0).",
    )
    p_wait.add_argument("--timeout-sec", type=float, default=5400.0)
    p_wait.add_argument("--poll-sec", type=float, default=2.0)

    args = ap.parse_args(argv)
    rt = args.runtime_root

    if args.cmd == "status":
        print(json.dumps(inspect_boundary_status(rt, args.prod_repo_root), indent=2, ensure_ascii=False))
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
        for fn in ("MAINTENANCE_BOUNDARY_VERIFIED.json", "MAINTENANCE_BOUNDARY_FAILED.json"):
            fp = rt / fn
            if fp.exists():
                fp.unlink()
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
            prod_repo_root=args.prod_repo_root,
            explicit_accept_controlled_legacy_interrupt=args.explicit_accept_controlled_legacy_interrupt,
            confirm_accept_controlled_interrupt=args.confirm_accept_controlled_interrupt,
            max_discardable_samples=args.max_discardable_samples,
            timeout_sec=args.timeout_sec,
            poll_interval_sec=args.poll_sec,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("ok") else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
