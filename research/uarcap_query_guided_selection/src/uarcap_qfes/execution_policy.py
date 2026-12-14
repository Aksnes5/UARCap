"""Versioned Selective Research Execution Policy, Safe Drain Control & RESEARCH_HOLD Guard (2026-12-14).

Preserves all 249 frozen DAG task IDs, dependencies, and historical completed runs while
enforcing an explicit allowlist of authorized tasks and clean intentional hold states
(`MAINTENANCE_HOLD`, `DRAINED_FOR_MAINTENANCE`, `AUTHORIZED_WORK_COMPLETE` / `RESEARCH_HOLD`).

Safety guarantees:
- Deferred tasks are NEVER marked complete, failed, or deleted from `TASK_DAG_LIVE.json`.
- Active policy persists at `<runtime_root>/ACTIVE_EXECUTION_POLICY.json` so worker restarts
  and OS reboots continue obeying the exact same contraction policy.
- Watchdog recognizes `MAINTENANCE_WINDOW.json`, `DRAIN_BOUNDARY_REACHED.json`, and
  `RESEARCH_HOLD.json` as intentional operator holds (never crashes or auto-restarts).
- Resuming any deferred phase requires explicit operator authorization (`authorize_phase_resume`).
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .atomic_io import atomic_write_json, load_json, sha256_file, utc_now_iso
from .constants import (
    STATE_BLOCKED_BY_ASSET,
    STATE_BLOCKED_BY_DEPENDENCY,
    STATE_FAILED,
    STATE_PENDING,
    STATE_READY,
    STATE_RUNNING,
    STATE_SCIENTIFIC_FAIL,
    TERMINAL_SUCCESS_STATES,
)

POLICY_SCHEMA = "uarcap_v3.research_execution_policy.v1"

ACTIVE_POLICY_FILENAME = "ACTIVE_EXECUTION_POLICY.json"
DRAIN_REQUEST_FILENAME = "DRAIN_AFTER_CURRENT_TASK.json"
DRAIN_REACHED_FILENAME = "DRAIN_BOUNDARY_REACHED.json"
MAINTENANCE_WINDOW_FILENAME = "MAINTENANCE_WINDOW.json"
RESEARCH_HOLD_FILENAME = "RESEARCH_HOLD.json"
DEPLOYMENT_BASELINE_FILENAME = "DEPLOYMENT_BASELINE_STATE.json"
ROLLBACK_HOLD_FILENAME = "ROLLBACK_HOLD_ACTIVE.json"

VERDICT_AUTHORIZED_WORK_COMPLETE = "AUTHORIZED_WORK_COMPLETE"
VERDICT_AUTHORIZED_WORK_BLOCKED = "AUTHORIZED_WORK_BLOCKED"
VERDICT_AUTHORIZED_WORK_FAILED = "AUTHORIZED_WORK_FAILED"
VERDICT_RESEARCH_HOLD = "RESEARCH_HOLD"
VERDICT_DRAINED_FOR_MAINTENANCE = "DRAINED_FOR_MAINTENANCE"

AUTHORIZED_TERMINAL_VERDICTS = frozenset(
    {
        VERDICT_AUTHORIZED_WORK_COMPLETE,
        VERDICT_AUTHORIZED_WORK_BLOCKED,
        VERDICT_AUTHORIZED_WORK_FAILED,
        VERDICT_RESEARCH_HOLD,
    }
)


@dataclass(frozen=True)
class ExecutionPolicy:
    policy_id: str
    mode: str
    policy_path: Path
    policy_sha256: str
    authorized_task_ids: frozenset[str]
    deferred_task_ids: frozenset[str]
    preserved_completed_task_ids: frozenset[str]
    raw: Mapping[str, Any]

    def is_task_authorized(self, task_id: str) -> bool:
        if self.mode != "SELECTIVE_ALLOWLIST":
            return True
        return task_id in self.authorized_task_ids

    def is_task_deferred(self, task_id: str) -> bool:
        if self.mode != "SELECTIVE_ALLOWLIST":
            return False
        if task_id in self.deferred_task_ids:
            return True
        return (task_id not in self.authorized_task_ids) and (task_id not in self.preserved_completed_task_ids)


def load_execution_policy(policy_path: str | Path) -> ExecutionPolicy:
    p = Path(policy_path)
    doc = load_json(p)
    schema = str(doc.get("schema", ""))
    if schema != POLICY_SCHEMA:
        raise ValueError(f"Unsupported execution policy schema '{schema}' in {p} (expected '{POLICY_SCHEMA}')")

    mode = str(doc.get("mode", "SELECTIVE_ALLOWLIST"))
    if mode not in {"SELECTIVE_ALLOWLIST", "FULL_DAG"}:
        raise ValueError(f"Unsupported execution policy mode '{mode}' in {p}")

    auth = frozenset(str(x) for x in doc.get("authorized_task_ids", []))
    defer = frozenset(str(x) for x in doc.get("deferred_task_ids", []))
    preserved = frozenset(str(x) for x in doc.get("preserved_completed_task_ids", []))

    overlap = auth & defer
    if overlap:
        raise ValueError(f"Invalid policy {p}: tasks in BOTH authorized and deferred sets: {sorted(overlap)[:10]}")

    return ExecutionPolicy(
        policy_id=str(doc.get("policy_id", "unknown_policy")),
        mode=mode,
        policy_path=p,
        policy_sha256=sha256_file(p),
        authorized_task_ids=auth,
        deferred_task_ids=defer,
        preserved_completed_task_ids=preserved,
        raw=doc,
    )


def discover_active_policy_path(
    runtime_root: str | Path | None,
    explicit_policy_path: str | Path | None = None,
) -> Path | None:
    if explicit_policy_path is not None:
        p = Path(explicit_policy_path)
        if not p.is_file():
            raise FileNotFoundError(f"Explicit execution policy file not found: {p}")
        return p
    if runtime_root is not None:
        p = Path(runtime_root) / ACTIVE_POLICY_FILENAME
        if p.is_file():
            return p
    return None


def discover_active_policy(
    runtime_root: str | Path | None,
    explicit_policy_path: str | Path | None = None,
) -> ExecutionPolicy | None:
    p = discover_active_policy_path(runtime_root, explicit_policy_path)
    return load_execution_policy(p) if p is not None else None


# ---------------------------------------------------------------------------
# Safe Task-Boundary Drain, Maintenance Window & RESEARCH_HOLD Control Files
# ---------------------------------------------------------------------------

def write_drain_request(
    runtime_root: str | Path,
    *,
    owner: str,
    reason: str,
) -> Path:
    rt = Path(runtime_root)
    rt.mkdir(parents=True, exist_ok=True)
    # Clear stale drain-reached marker whenever issuing a fresh drain request
    reached = rt / DRAIN_REACHED_FILENAME
    if reached.exists():
        reached.unlink()
    payload = {
        "schema": "uarcap_v3.drain_request.v1",
        "requested_utc": utc_now_iso(),
        "owner": owner,
        "reason": reason,
        "allow_current_running_to_finish": True,
    }
    return atomic_write_json(rt / DRAIN_REQUEST_FILENAME, payload)


def read_drain_request(runtime_root: str | Path | None) -> dict[str, Any] | None:
    if runtime_root is None:
        return None
    p = Path(runtime_root) / DRAIN_REQUEST_FILENAME
    return load_json(p) if p.is_file() else None


def clear_drain_request(runtime_root: str | Path) -> None:
    rt = Path(runtime_root)
    for fn in (DRAIN_REQUEST_FILENAME, DRAIN_REACHED_FILENAME):
        p = rt / fn
        if p.exists():
            p.unlink()


def write_drain_reached(
    runtime_root: str | Path,
    *,
    worker_pid: int,
    last_completed_task_id: str | None,
    summary: Mapping[str, Any],
) -> Path:
    rt = Path(runtime_root)
    payload = {
        "schema": "uarcap_v3.drain_boundary_reached.v1",
        "reached_utc": utc_now_iso(),
        "worker_pid": int(worker_pid),
        "last_completed_task_id": last_completed_task_id,
        "dag_verdict_at_drain": summary.get("verdict"),
        "state_counts": summary.get("state_counts", {}),
    }
    return atomic_write_json(rt / DRAIN_REACHED_FILENAME, payload)


def read_drain_reached(runtime_root: str | Path | None) -> dict[str, Any] | None:
    if runtime_root is None:
        return None
    p = Path(runtime_root) / DRAIN_REACHED_FILENAME
    return load_json(p) if p.is_file() else None


def write_maintenance_window(
    runtime_root: str | Path,
    *,
    owner: str,
    reason: str,
    expected_worker_pid: int | None = None,
) -> Path:
    rt = Path(runtime_root)
    rt.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "uarcap_v3.maintenance_window.v1",
        "entered_utc": utc_now_iso(),
        "owner": owner,
        "reason": reason,
        "expected_worker_pid": expected_worker_pid,
        "watchdog_must_not_restart": True,
    }
    return atomic_write_json(rt / MAINTENANCE_WINDOW_FILENAME, payload)


def read_maintenance_window(runtime_root: str | Path | None) -> dict[str, Any] | None:
    if runtime_root is None:
        return None
    p = Path(runtime_root) / MAINTENANCE_WINDOW_FILENAME
    return load_json(p) if p.is_file() else None


def clear_maintenance_window(runtime_root: str | Path) -> None:
    p = Path(runtime_root) / MAINTENANCE_WINDOW_FILENAME
    if p.exists():
        p.unlink()


def write_research_hold(
    runtime_root: str | Path,
    *,
    policy: ExecutionPolicy | None,
    summary: Mapping[str, Any],
    reason: str = VERDICT_AUTHORIZED_WORK_COMPLETE,
) -> Path:
    rt = Path(runtime_root)
    rt.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "uarcap_v3.research_hold.v1",
        "entered_utc": utc_now_iso(),
        "hold_state": VERDICT_RESEARCH_HOLD,
        "reason": reason,
        "policy_id": policy.policy_id if policy else None,
        "policy_sha256": policy.policy_sha256 if policy else None,
        "n_deferred_tasks": len(policy.deferred_task_ids) if policy else 0,
        "dag_verdict": summary.get("verdict"),
        "state_counts": summary.get("state_counts", {}),
        "actual_gpu_hours_total": summary.get("actual_gpu_hours_total", 0.0),
        "watchdog_must_not_restart": True,
        "auto_resume_on_reboot": False,
        "resume_requires_explicit_operator_authorization": True,
    }
    return atomic_write_json(rt / RESEARCH_HOLD_FILENAME, payload)


def read_research_hold(runtime_root: str | Path | None) -> dict[str, Any] | None:
    if runtime_root is None:
        return None
    p = Path(runtime_root) / RESEARCH_HOLD_FILENAME
    return load_json(p) if p.is_file() else None


def clear_research_hold(runtime_root: str | Path) -> None:
    p = Path(runtime_root) / RESEARCH_HOLD_FILENAME
    if p.exists():
        p.unlink()


# ---------------------------------------------------------------------------
# Explicit Operator-Authorized Phase / Task Resume
# ---------------------------------------------------------------------------

def authorize_phase_resume(
    *,
    runtime_root: str | Path,
    dag_state_path: str | Path,
    phases: Sequence[str] = (),
    task_ids: Sequence[str] = (),
    operator: str,
    reason: str,
    unblock_dependency_reset: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Explicitly authorize previously deferred phase(s) or task IDs for future execution.

    NEVER touches completed historical runs (`COMPLETE_VERIFIED` / `SKIPPED_VALIDATED`).
    Archives prior `ACTIVE_EXECUTION_POLICY.json` before mutating and clears `RESEARCH_HOLD.json`.
    """
    rt = Path(runtime_root)
    policy_path = rt / ACTIVE_POLICY_FILENAME
    if not policy_path.is_file():
        raise FileNotFoundError(f"Active policy not found at {policy_path}")

    policy_doc = load_json(policy_path)
    dag_doc = load_json(dag_state_path)
    tasks = dag_doc.get("tasks", [])
    by_id = {str(t["task_id"]): t for t in tasks}

    phase_set = {str(ph).upper() for ph in phases if str(ph).strip()}
    explicit_ids = {str(tid).strip() for tid in task_ids if str(tid).strip()}
    unknown_ids = sorted(tid for tid in explicit_ids if tid not in by_id)
    if unknown_ids:
        raise ValueError(f"Unknown task_id(s) requested for resume: {unknown_ids}")

    deferred_set = set(str(x) for x in policy_doc.get("deferred_task_ids", []))
    authorized_set = set(str(x) for x in policy_doc.get("authorized_task_ids", []))

    to_authorize: list[str] = []
    for tid in sorted(deferred_set):
        t = by_id.get(tid)
        if t is None:
            continue
        if t.get("state") in TERMINAL_SUCCESS_STATES:
            continue
        if tid in explicit_ids or str(t.get("phase", "")).upper() in phase_set:
            to_authorize.append(tid)

    if not to_authorize:
        return {
            "schema": "uarcap_v3.resume_authorization_receipt.v1",
            "utc": utc_now_iso(),
            "dry_run": dry_run,
            "changed": False,
            "newly_authorized_task_ids": [],
            "reason": "NO_MATCHING_DEFERRED_TASKS",
        }

    reset_blocked_ids: list[str] = []
    if not dry_run:
        hist_dir = rt / "policy_history"
        hist_dir.mkdir(parents=True, exist_ok=True)
        stamp = utc_now_iso().replace(":", "").replace("-", "")
        archive_path = hist_dir / f"ACTIVE_EXECUTION_POLICY_before_resume_{stamp}.json"
        shutil.copy2(policy_path, archive_path)

        for tid in to_authorize:
            deferred_set.discard(tid)
            authorized_set.add(tid)

        policy_doc["authorized_task_ids"] = sorted(authorized_set)
        policy_doc["deferred_task_ids"] = sorted(deferred_set)
        policy_doc.setdefault("resume_audit_log", []).append(
            {
                "utc": utc_now_iso(),
                "operator": operator,
                "reason": reason,
                "phases": sorted(phase_set),
                "newly_authorized_task_ids": to_authorize,
                "previous_policy_archive": str(archive_path),
            }
        )
        policy_doc["task_partition_counts"] = {
            "total_frozen_dag_tasks": len(by_id),
            "preserved_completed_tasks_at_resume": sum(
                1 for t in tasks if t.get("state") in TERMINAL_SUCCESS_STATES
            ),
            "authorized_remaining_dag_tasks": len(authorized_set),
            "deferred_dag_tasks": len(deferred_set),
        }
        atomic_write_json(policy_path, policy_doc)

        if unblock_dependency_reset:
            dag_changed = False
            for tid in to_authorize:
                t = by_id[tid]
                if t.get("state") == STATE_BLOCKED_BY_DEPENDENCY:
                    t["state"] = STATE_PENDING
                    t["blocked_reason"] = None
                    t["finished_utc"] = None
                    reset_blocked_ids.append(tid)
                    dag_changed = True
            if dag_changed:
                dag_doc["updated_utc"] = utc_now_iso()
                atomic_write_json(dag_state_path, dag_doc)

        clear_research_hold(rt)
        clear_drain_request(rt)

    return {
        "schema": "uarcap_v3.resume_authorization_receipt.v1",
        "utc": utc_now_iso(),
        "dry_run": dry_run,
        "changed": True,
        "operator": operator,
        "reason": reason,
        "phases_requested": sorted(phase_set),
        "newly_authorized_task_ids": to_authorize,
        "reset_from_blocked_by_dependency": reset_blocked_ids,
        "remaining_deferred_count": len(deferred_set) - (len(to_authorize) if dry_run else 0),
    }


def compute_policy_partition_in_dag(
    tasks: Sequence[Mapping[str, Any]],
    policy: ExecutionPolicy | None,
) -> dict[str, Any]:
    if policy is None or policy.mode != "SELECTIVE_ALLOWLIST":
        return {
            "policy_active": False,
            "policy_id": None,
            "authorized_total": 0,
            "authorized_succeeded": 0,
            "authorized_in_flight": 0,
            "authorized_ready": 0,
            "authorized_failed": 0,
            "authorized_blocked": 0,
            "authorized_scientific_fail": 0,
            "authorized_failed_ids": [],
            "authorized_blocked_ids": [],
            "authorized_scientific_fail_ids": [],
            "deferred_remaining": 0,
        }
    auth_total = 0
    auth_succeeded = 0
    auth_in_flight = 0
    auth_ready = 0
    auth_failed_ids: list[str] = []
    auth_blocked_ids: list[str] = []
    auth_sci_fail_ids: list[str] = []
    deferred_rem = 0
    for t in tasks:
        tid = str(t["task_id"])
        st = str(t.get("state", ""))
        if policy.is_task_authorized(tid):
            auth_total += 1
            if st in TERMINAL_SUCCESS_STATES:
                auth_succeeded += 1
            elif st in {STATE_PENDING, STATE_READY, STATE_RUNNING}:
                auth_in_flight += 1
                if st == STATE_READY:
                    auth_ready += 1
            elif st == STATE_FAILED:
                auth_failed_ids.append(tid)
            elif st == STATE_SCIENTIFIC_FAIL:
                auth_sci_fail_ids.append(tid)
            elif st in {STATE_BLOCKED_BY_ASSET, STATE_BLOCKED_BY_DEPENDENCY}:
                auth_blocked_ids.append(tid)
        elif policy.is_task_deferred(tid):
            if st in {STATE_PENDING, STATE_READY, STATE_BLOCKED_BY_DEPENDENCY}:
                deferred_rem += 1
    return {
        "policy_active": True,
        "policy_id": policy.policy_id,
        "policy_sha256": policy.policy_sha256,
        "authorized_total": auth_total,
        "authorized_succeeded": auth_succeeded,
        "authorized_in_flight": auth_in_flight,
        "authorized_ready": auth_ready,
        "authorized_failed": len(auth_failed_ids),
        "authorized_blocked": len(auth_blocked_ids),
        "authorized_scientific_fail": len(auth_sci_fail_ids),
        "authorized_failed_ids": auth_failed_ids,
        "authorized_blocked_ids": auth_blocked_ids,
        "authorized_scientific_fail_ids": auth_sci_fail_ids,
        "deferred_remaining": deferred_rem,
    }
