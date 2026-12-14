"""Priority-Scheduled 9-State Autonomous DAG Orchestrator (Sections 20 & 21).

Enforces all 9 mandatory task states:
  PENDING, READY, RUNNING, COMPLETE_VERIFIED, SKIPPED_VALIDATED,
  SCIENTIFIC_FAIL, FAILED, BLOCKED_BY_DEPENDENCY, BLOCKED_BY_ASSET.

Key guarantees:
- Strict Priority 0 -> 1 -> 2 -> 3 -> 4 scheduling (with ready-task backfill: if high-priority
  branch is blocked or waiting on gate, independent ready lower-priority tasks run cleanly).
- Distinguishes engineering execution success vs valid scientific negative result vs scientific
  gate failure (`SCIENTIFIC_FAIL`) vs missing server asset (`BLOCKED_BY_ASSET`) vs engineering
  failure (`FAILED`). NEVER retries valid scientific negative results or asset blocks!
- Propagates upstream `FAILED` / `SCIENTIFIC_FAIL` / `BLOCKED_BY_ASSET` / `BLOCKED_BY_DEPENDENCY`
  strictly to downstream dependents while keeping all independent branches alive!
- Terminates cleanly with an honest verdict (`ALL_COMPLETE_VERIFIED`,
  `COMPLETE_WITH_SCIENTIFIC_OR_ASSET_BLOCKS`, `PARTIAL_COMPLETE_WITH_FAILURES`) once zero
  runnable tasks remain — NEVER emits a deceptive single QUEUE_DONE marker.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .atomic_io import append_jsonl_fsync, atomic_write_json, disk_free_gb, load_json, utc_now_iso
from .capacity_estimator import estimate_gpu_capacity
from .constants import (
    STATE_BLOCKED_BY_ASSET,
    STATE_BLOCKED_BY_DEPENDENCY,
    STATE_COMPLETE_VERIFIED,
    STATE_FAILED,
    STATE_PENDING,
    STATE_READY,
    STATE_RUNNING,
    STATE_SCIENTIFIC_FAIL,
    STATE_SKIPPED_VALIDATED,
    TERMINAL_NON_RUNNABLE_STATES,
    TERMINAL_SUCCESS_STATES,
)
from .execution_policy import (
    AUTHORIZED_TERMINAL_VERDICTS,
    VERDICT_AUTHORIZED_WORK_BLOCKED,
    VERDICT_AUTHORIZED_WORK_COMPLETE,
    VERDICT_AUTHORIZED_WORK_FAILED,
    VERDICT_DRAINED_FOR_MAINTENANCE,
    ExecutionPolicy,
    compute_policy_partition_in_dag,
    discover_active_policy,
    read_drain_request,
    read_maintenance_window,
    write_drain_reached,
    write_research_hold,
)


@dataclass
class TaskOutcome:
    status: str  # COMPLETE_VERIFIED | SKIPPED_VALIDATED | SCIENTIFIC_FAIL | BLOCKED_BY_ASSET | BLOCKED_BY_DEPENDENCY | FAILED
    retryable: bool = False
    actual_gpu_hours: float = 0.0
    actual_cpu_hours: float = 0.0
    input_sha256: str | None = None
    model_sha256: str | None = None
    input_text_fingerprint: str | None = None
    output_validation_result: dict[str, Any] | None = None
    scientific_validity_note: str | None = None
    reason: str | None = None


class V3DAGOrchestrator:
    def __init__(
        self,
        dag_state_path: str | Path,
        event_log_path: str | Path,
        min_disk_free_gb: float = 50.0,
        disk_check_path: str | Path | None = None,
        runtime_root: str | Path | None = None,
        execution_policy_path: str | Path | None = None,
    ) -> None:
        self.dag_state_path = Path(dag_state_path)
        self.event_log_path = Path(event_log_path)
        self.min_disk_free_gb = float(min_disk_free_gb)
        self.disk_check_path = Path(disk_check_path) if disk_check_path else self.dag_state_path.parent
        self.runtime_root = Path(runtime_root) if runtime_root is not None else None
        self.execution_policy_path = Path(execution_policy_path) if execution_policy_path is not None else None
        self.dag: dict[str, Any] = load_json(self.dag_state_path)
        self._by_id: dict[str, dict[str, Any]] = {t["task_id"]: t for t in self.dag["tasks"]}

    def active_policy(self) -> ExecutionPolicy | None:
        return discover_active_policy(self.runtime_root, explicit_policy_path=self.execution_policy_path)

    def _log(self, event: str, payload: Mapping[str, Any]) -> None:
        append_jsonl_fsync(self.event_log_path, {"utc": utc_now_iso(), "event": event, **dict(payload)})

    def save(self) -> None:
        self.dag["updated_utc"] = utc_now_iso()
        self.dag["summary"] = self.compute_summary()
        self.dag["live_capacity"] = estimate_gpu_capacity(self.dag["tasks"])["capacity_summary"]
        atomic_write_json(self.dag_state_path, self.dag)

    def recover_interrupted_running(self) -> list[str]:
        rec: list[str] = []
        for t in self.dag["tasks"]:
            if t["state"] == STATE_RUNNING:
                t["state"] = STATE_PENDING
                t["failure_reason"] = "RECOVERED_FROM_INTERRUPTED_RUNNING"
                rec.append(t["task_id"])
                self._log("RECOVER_INTERRUPTED_TASK", {"task_id": t["task_id"]})
        if rec:
            self.save()
        return rec

    def refresh_states(self) -> None:
        changed = True
        while changed:
            changed = False
            for t in self.dag["tasks"]:
                if t["state"] not in (STATE_PENDING, STATE_READY):
                    continue
                dep_states = [self._by_id[d]["state"] for d in t["depends_on"]]
                bad = [d for d, st in zip(t["depends_on"], dep_states) if st in TERMINAL_NON_RUNNABLE_STATES]
                if bad:
                    if t["state"] != STATE_BLOCKED_BY_DEPENDENCY:
                        t["state"] = STATE_BLOCKED_BY_DEPENDENCY
                        t["blocked_reason"] = f"UPSTREAM_NON_RUNNABLE:{','.join(bad)}"
                        t["finished_utc"] = utc_now_iso()
                        self._log("TASK_BLOCKED_BY_DEPENDENCY", {"task_id": t["task_id"], "bad_deps": bad})
                        changed = True
                elif all(st in TERMINAL_SUCCESS_STATES for st in dep_states):
                    if t["state"] != STATE_READY:
                        t["state"] = STATE_READY
                        changed = True

    def next_ready_task(self) -> dict[str, Any] | None:
        self.refresh_states()
        policy = self.active_policy()
        ready = [t for t in self.dag["tasks"] if t["state"] == STATE_READY]
        if policy is not None and policy.mode == "SELECTIVE_ALLOWLIST":
            ready = [t for t in ready if policy.is_task_authorized(str(t["task_id"]))]
        if not ready:
            return None
        ready.sort(key=lambda t: (int(t["priority_tier"]), int(t["priority_rank"]), t["task_id"]))
        return ready[0]

    def compute_summary(self) -> dict[str, Any]:
        tasks = self.dag["tasks"]
        policy = self.active_policy()
        counts = {
            st: sum(1 for t in tasks if t["state"] == st)
            for st in (
                STATE_PENDING,
                STATE_READY,
                STATE_RUNNING,
                STATE_COMPLETE_VERIFIED,
                STATE_SKIPPED_VALIDATED,
                STATE_SCIENTIFIC_FAIL,
                STATE_FAILED,
                STATE_BLOCKED_BY_DEPENDENCY,
                STATE_BLOCKED_BY_ASSET,
            )
        }
        part = compute_policy_partition_in_dag(tasks, policy)
        in_flight = counts[STATE_PENDING] + counts[STATE_READY] + counts[STATE_RUNNING]
        if part["policy_active"]:
            # Strictly distinguish COMPLETE vs FAILED vs BLOCKED/SCIENTIFIC_FAIL (P1-1)!
            if part["authorized_in_flight"] > 0:
                # Check if any authorized task is actually runnable or waiting only on authorized deps;
                # if authorized_ready == 0 and none running, inspect whether all in-flight are stuck on deferred deps.
                verdict = "IN_PROGRESS"
            elif part["authorized_failed"] > 0:
                verdict = VERDICT_AUTHORIZED_WORK_FAILED
            elif (part["authorized_blocked"] + part["authorized_scientific_fail"]) > 0:
                verdict = VERDICT_AUTHORIZED_WORK_BLOCKED
            elif part["deferred_remaining"] > 0:
                verdict = VERDICT_AUTHORIZED_WORK_COMPLETE
            elif counts[STATE_FAILED] > 0:
                verdict = "PARTIAL_COMPLETE_WITH_FAILURES"
            elif (counts[STATE_SCIENTIFIC_FAIL] + counts[STATE_BLOCKED_BY_ASSET] + counts[STATE_BLOCKED_BY_DEPENDENCY]) > 0:
                verdict = "COMPLETE_WITH_SCIENTIFIC_OR_ASSET_BLOCKS"
            else:
                verdict = "ALL_COMPLETE_VERIFIED"
        else:
            if in_flight > 0:
                verdict = "IN_PROGRESS"
            elif counts[STATE_FAILED] > 0:
                verdict = "PARTIAL_COMPLETE_WITH_FAILURES"
            elif (counts[STATE_SCIENTIFIC_FAIL] + counts[STATE_BLOCKED_BY_ASSET] + counts[STATE_BLOCKED_BY_DEPENDENCY]) > 0:
                verdict = "COMPLETE_WITH_SCIENTIFIC_OR_ASSET_BLOCKS"
            else:
                verdict = "ALL_COMPLETE_VERIFIED"

        out = {
            "verdict": verdict,
            "n_tasks_total": len(tasks),
            "state_counts": counts,
            "actual_gpu_hours_total": round(sum(float(t.get("actual_gpu_hours", 0.0)) for t in tasks), 4),
            "actual_cpu_hours_total": round(sum(float(t.get("actual_cpu_hours", 0.0)) for t in tasks), 4),
            "failed_task_ids": [t["task_id"] for t in tasks if t["state"] == STATE_FAILED],
            "scientific_fail_ids": [t["task_id"] for t in tasks if t["state"] == STATE_SCIENTIFIC_FAIL],
            "blocked_asset_ids": [t["task_id"] for t in tasks if t["state"] == STATE_BLOCKED_BY_ASSET],
            "blocked_dep_ids": [t["task_id"] for t in tasks if t["state"] == STATE_BLOCKED_BY_DEPENDENCY],
        }
        if part["policy_active"]:
            out["execution_policy"] = part
        return out

    def run_until_complete(
        self,
        executor: Callable[[dict[str, Any]], TaskOutcome],
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        self.recover_interrupted_running()
        self.refresh_states()
        self.save()

        steps = 0
        last_completed_tid: str | None = None
        drained_cleanly = False
        while True:
            if max_steps is not None and steps >= max_steps:
                break
            if read_maintenance_window(self.runtime_root) is not None:
                self._log("ORCHESTRATOR_PAUSED_MAINTENANCE", {"steps_completed": steps, "last_task_id": last_completed_tid})
                drained_cleanly = True
                break
            if read_drain_request(self.runtime_root) is not None:
                drained_cleanly = True
                self._log("ORCHESTRATOR_DRAINED_AT_TASK_BOUNDARY", {"steps_completed": steps, "last_task_id": last_completed_tid})
                break
            task = self.next_ready_task()
            if task is None:
                break

            free_gb = disk_free_gb(self.disk_check_path)
            if free_gb < self.min_disk_free_gb:
                task["state"] = STATE_FAILED
                task["failure_reason"] = f"INSUFFICIENT_DISK_SPACE:{free_gb:.2f}GB<{self.min_disk_free_gb}GB"
                task["finished_utc"] = utc_now_iso()
                self._log("DISK_GUARD_TRIPPED", {"task_id": task["task_id"], "free_gb": round(free_gb, 2)})
                self.refresh_states()
                self.save()
                break

            task["state"] = STATE_RUNNING
            task["attempts"] = int(task.get("attempts", 0)) + 1
            task["started_utc"] = utc_now_iso()
            self.save()
            self._log("TASK_STARTED", {"task_id": task["task_id"], "tier": task["priority_tier"], "attempt": task["attempts"]})

            t0 = time.monotonic()
            try:
                out = executor(task)
            except Exception as exc:
                out = TaskOutcome(
                    status=STATE_FAILED,
                    retryable=True,
                    actual_cpu_hours=(time.monotonic() - t0) / 3600.0,
                    reason=f"UNHANDLED_EXCEPTION:{type(exc).__name__}:{exc}",
                )

            task["actual_gpu_hours"] = round(float(task.get("actual_gpu_hours", 0.0)) + out.actual_gpu_hours, 6)
            task["actual_cpu_hours"] = round(float(task.get("actual_cpu_hours", 0.0)) + out.actual_cpu_hours, 6)
            if out.input_sha256:
                task["input_sha256"] = out.input_sha256
            if out.model_sha256:
                task["model_sha256"] = out.model_sha256
            if out.input_text_fingerprint:
                task["input_text_fingerprint"] = out.input_text_fingerprint
            if out.output_validation_result is not None:
                task["output_validation_result"] = out.output_validation_result
            if out.scientific_validity_note:
                task["scientific_validity_note"] = out.scientific_validity_note

            if out.status in TERMINAL_SUCCESS_STATES:
                task["state"] = out.status
                task["failure_reason"] = None
                task["finished_utc"] = utc_now_iso()
                self._log("TASK_COMPLETED", {"task_id": task["task_id"], "status": out.status})
            elif out.status in {STATE_SCIENTIFIC_FAIL, STATE_BLOCKED_BY_ASSET, STATE_BLOCKED_BY_DEPENDENCY}:
                # Never retry scientific gate failure or missing server asset!
                task["state"] = out.status
                task["blocked_reason"] = out.reason or out.status
                task["finished_utc"] = utc_now_iso()
                self._log("TASK_NON_RETRYABLE_STOP", {"task_id": task["task_id"], "status": out.status, "reason": out.reason})
            else:
                max_att = int(task.get("max_retries", 2)) + 1
                if out.retryable and task["attempts"] < max_att:
                    task["state"] = STATE_READY
                    task["failure_reason"] = f"RETRY_{task['attempts']}:{out.reason}"
                    self._log("TASK_RETRY_SCHEDULED", {"task_id": task["task_id"], "attempt": task["attempts"]})
                else:
                    task["state"] = STATE_FAILED
                    task["failure_reason"] = out.reason or "FAILED_MAX_RETRIES"
                    task["finished_utc"] = utc_now_iso()
                    self._log("TASK_FAILED_TERMINAL", {"task_id": task["task_id"], "reason": task["failure_reason"]})

            self.refresh_states()
            self.save()
            last_completed_tid = str(task["task_id"])
            steps += 1

        summary = self.compute_summary()
        if drained_cleanly:
            summary["verdict"] = VERDICT_DRAINED_FOR_MAINTENANCE
            self.dag["dag_status"] = VERDICT_DRAINED_FOR_MAINTENANCE
            self.dag["updated_utc"] = utc_now_iso()
            self.dag["summary"] = summary
            self.dag["live_capacity"] = estimate_gpu_capacity(self.dag["tasks"])["capacity_summary"]
            atomic_write_json(self.dag_state_path, self.dag)
            if self.runtime_root is not None:
                write_drain_reached(
                    self.runtime_root,
                    worker_pid=os.getpid(),
                    last_completed_task_id=last_completed_tid,
                    summary=summary,
                )
        else:
            self.dag["dag_status"] = summary["verdict"]
            self.save()
            policy = self.active_policy()
            if (
                summary["verdict"] in AUTHORIZED_TERMINAL_VERDICTS
                and self.runtime_root is not None
                and policy is not None
            ):
                write_research_hold(
                    self.runtime_root,
                    policy=policy,
                    summary=summary,
                    reason=str(summary["verdict"]),
                )
                self._log(
                    "RESEARCH_HOLD_ENTERED",
                    {
                        "policy_id": policy.policy_id,
                        "verdict": summary["verdict"],
                        "deferred_remaining": summary.get("execution_policy", {}).get("deferred_remaining"),
                        "authorized_failed": summary.get("execution_policy", {}).get("authorized_failed"),
                        "authorized_blocked": summary.get("execution_policy", {}).get("authorized_blocked"),
                        "authorized_scientific_fail": summary.get("execution_policy", {}).get("authorized_scientific_fail"),
                    },
                )
        self._log("ORCHESTRATOR_TERMINATED", summary)
        return summary
