"""Autonomous DAG Orchestrator with Strict State Transitions, Dependency Isolation, & Reserve Policy (Sections 13 & 14).

Guarantees:
- Enforces the 7 canonical task states:
  PENDING, READY, RUNNING, COMPLETE_VERIFIED, SKIPPED_VALIDATED, FAILED, BLOCKED_BY_DEPENDENCY.
- Never emits a deceptive single QUEUE_DONE marker when any task failed or was blocked:
  computes exact terminal status:
    * ALL_COMPLETE_VERIFIED
    * COMPLETE_WITH_DEPENDENCY_BLOCKS
    * PARTIAL_COMPLETE_WITH_FAILURES
    * IN_PROGRESS
- Propagates upstream FAILED or BLOCKED_BY_DEPENDENCY strictly to downstream dependents without
  blocking independent branches.
- Enforces bounded retries on transient failures, zero retries on non-retryable scientific blocks.
- Checks disk space before launching each task.
- Activates P4 reserve tiers ONLY if all main tasks have reached terminal states and actual verified
  GPU hours < target_min_hours (120.0h); stops cleanly when all valid scientific tasks complete.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .atomic_io import append_jsonl_fsync, atomic_write_json, disk_free_gb, load_json, utc_now_iso
from .constants import (
    STATE_BLOCKED_BY_DEPENDENCY,
    STATE_COMPLETE_VERIFIED,
    STATE_FAILED,
    STATE_PENDING,
    STATE_READY,
    STATE_RUNNING,
    STATE_SKIPPED_VALIDATED,
    TERMINAL_FAILURE_STATES,
    TERMINAL_SUCCESS_STATES,
)


@dataclass
class TaskExecOutcome:
    """Structured return object from a task executor callback."""

    status: str  # COMPLETE_VERIFIED | SKIPPED_VALIDATED | FAILED | BLOCKED_BY_DEPENDENCY
    retryable: bool = False
    actual_gpu_hours: float = 0.0
    actual_cpu_hours: float = 0.0
    input_sha256: str | None = None
    model_sha256: str | None = None
    output_validation_result: dict[str, Any] | None = None
    reason: str | None = None


class DAGOrchestrator:
    """Persistent, crash-recoverable DAG execution engine."""

    def __init__(
        self,
        dag_state_path: str | Path,
        event_log_path: str | Path,
        min_disk_free_gb: float = 50.0,
        target_min_gpu_hours: float = 120.0,
        disk_check_path: str | Path | None = None,
    ) -> None:
        self.dag_state_path = Path(dag_state_path)
        self.event_log_path = Path(event_log_path)
        self.min_disk_free_gb = float(min_disk_free_gb)
        self.target_min_gpu_hours = float(target_min_gpu_hours)
        self.disk_check_path = Path(disk_check_path) if disk_check_path else self.dag_state_path.parent
        self.dag: dict[str, Any] = load_json(self.dag_state_path)
        self._by_id: dict[str, dict[str, Any]] = {t["task_id"]: t for t in self.dag["tasks"]}

    def save(self) -> None:
        self.dag["updated_utc"] = utc_now_iso()
        self.dag["summary"] = self.compute_summary()
        atomic_write_json(self.dag_state_path, self.dag)

    def _log(self, event: str, payload: Mapping[str, Any]) -> None:
        append_jsonl_fsync(
            self.event_log_path,
            {"utc": utc_now_iso(), "event": event, **dict(payload)},
        )

    def recover_interrupted_running_tasks(self) -> list[str]:
        """On restart after crash/reboot, revert stale RUNNING tasks back to PENDING (consuming no extra pass)."""
        recovered: list[str] = []
        for t in self.dag["tasks"]:
            if t["state"] == STATE_RUNNING:
                t["state"] = STATE_PENDING
                t["failure_reason"] = "RECOVERED_FROM_INTERRUPTED_RUNNING"
                recovered.append(t["task_id"])
                self._log("RECOVER_INTERRUPTED_TASK", {"task_id": t["task_id"]})
        if recovered:
            self.save()
        return recovered

    def refresh_states(self) -> None:
        """Deterministically propagate BLOCKED_BY_DEPENDENCY and promote PENDING -> READY."""
        changed = True
        reserve_active = bool(self.dag.get("reserve_pool_activated", False))
        while changed:
            changed = False
            for t in self.dag["tasks"]:
                if t["is_reserve"] and not reserve_active:
                    continue
                if t["state"] in (STATE_PENDING, STATE_READY):
                    dep_states = [self._by_id[d]["state"] for d in t["depends_on"]]
                    bad_deps = [
                        d for d, st in zip(t["depends_on"], dep_states) if st in TERMINAL_FAILURE_STATES
                    ]
                    if bad_deps:
                        if t["state"] != STATE_BLOCKED_BY_DEPENDENCY:
                            t["state"] = STATE_BLOCKED_BY_DEPENDENCY
                            t["blocked_reason"] = f"UPSTREAM_UNAVAILABLE:{','.join(bad_deps)}"
                            t["finished_utc"] = utc_now_iso()
                            self._log("TASK_BLOCKED", {"task_id": t["task_id"], "bad_deps": bad_deps})
                            changed = True
                    elif all(st in TERMINAL_SUCCESS_STATES for st in dep_states):
                        if t["state"] != STATE_READY:
                            t["state"] = STATE_READY
                            changed = True

    def maybe_activate_reserve_pool(self) -> bool:
        """Activate P4 reserves ONLY when all main tasks are terminal and actual GPU hours < target_min_gpu_hours."""
        if self.dag.get("reserve_pool_activated", False):
            return False
        main_tasks = [t for t in self.dag["tasks"] if not t["is_reserve"]]
        all_main_terminal = all(
            t["state"] in (TERMINAL_SUCCESS_STATES | TERMINAL_FAILURE_STATES) for t in main_tasks
        )
        if not all_main_terminal:
            return False

        actual_main_gpu_h = sum(float(t.get("actual_gpu_hours", 0.0)) for t in main_tasks)
        if actual_main_gpu_h < self.target_min_gpu_hours:
            self.dag["reserve_pool_activated"] = True
            self.dag["reserve_activation_reason"] = (
                f"Main pool completed in {actual_main_gpu_h:.2f} GPU h < target {self.target_min_gpu_hours:.1f} h; "
                "activating pre-frozen P4 reserve queue (Reserve A -> B -> C)."
            )
            self._log(
                "RESERVE_POOL_ACTIVATED",
                {"actual_main_gpu_hours": round(actual_main_gpu_h, 3), "threshold": self.target_min_gpu_hours},
            )
            self.refresh_states()
            self.save()
            return True
        return False

    def next_ready_task(self) -> dict[str, Any] | None:
        self.refresh_states()
        reserve_active = bool(self.dag.get("reserve_pool_activated", False))
        ready = [
            t
            for t in self.dag["tasks"]
            if t["state"] == STATE_READY and (not t["is_reserve"] or reserve_active)
        ]
        if not ready:
            return None
        ready.sort(key=lambda t: (int(t["priority"]), t["task_id"]))
        return ready[0]

    def compute_summary(self) -> dict[str, Any]:
        reserve_active = bool(self.dag.get("reserve_pool_activated", False))
        active_tasks = [t for t in self.dag["tasks"] if (not t["is_reserve"] or reserve_active)]
        counts: dict[str, int] = {}
        for st in (
            STATE_PENDING,
            STATE_READY,
            STATE_RUNNING,
            STATE_COMPLETE_VERIFIED,
            STATE_SKIPPED_VALIDATED,
            STATE_FAILED,
            STATE_BLOCKED_BY_DEPENDENCY,
        ):
            counts[st] = sum(1 for t in active_tasks if t["state"] == st)

        n_pending_or_running = counts[STATE_PENDING] + counts[STATE_READY] + counts[STATE_RUNNING]
        if n_pending_or_running > 0:
            verdict = "IN_PROGRESS"
        elif counts[STATE_FAILED] > 0:
            verdict = "PARTIAL_COMPLETE_WITH_FAILURES"
        elif counts[STATE_BLOCKED_BY_DEPENDENCY] > 0:
            verdict = "COMPLETE_WITH_DEPENDENCY_BLOCKS"
        else:
            verdict = "ALL_COMPLETE_VERIFIED"

        return {
            "verdict": verdict,
            "active_task_count": len(active_tasks),
            "reserve_pool_activated": reserve_active,
            "state_counts": counts,
            "actual_gpu_hours_total": round(sum(float(t.get("actual_gpu_hours", 0.0)) for t in active_tasks), 4),
            "actual_cpu_hours_total": round(sum(float(t.get("actual_cpu_hours", 0.0)) for t in active_tasks), 4),
            "failed_task_ids": [t["task_id"] for t in active_tasks if t["state"] == STATE_FAILED],
            "blocked_task_ids": [t["task_id"] for t in active_tasks if t["state"] == STATE_BLOCKED_BY_DEPENDENCY],
        }

    def run_until_complete(
        self,
        executor: Callable[[dict[str, Any]], TaskExecOutcome],
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        """Main autonomous loop executing READY tasks in priority order with bounded retries."""
        self.recover_interrupted_running_tasks()
        self.refresh_states()
        self.save()

        steps = 0
        while True:
            if max_steps is not None and steps >= max_steps:
                break
            task = self.next_ready_task()
            if task is None:
                if self.maybe_activate_reserve_pool():
                    task = self.next_ready_task()
                if task is None:
                    break

            # Pre-launch disk space safety guard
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
            self._log("TASK_STARTED", {"task_id": task["task_id"], "attempt": task["attempts"]})

            t0 = time.monotonic()
            try:
                outcome = executor(task)
            except Exception as exc:
                outcome = TaskExecOutcome(
                    status=STATE_FAILED,
                    retryable=True,
                    actual_cpu_hours=(time.monotonic() - t0) / 3600.0,
                    reason=f"UNHANDLED_EXECUTOR_EXCEPTION:{type(exc).__name__}:{exc}",
                )

            task["actual_gpu_hours"] = round(float(task.get("actual_gpu_hours", 0.0)) + outcome.actual_gpu_hours, 6)
            task["actual_cpu_hours"] = round(float(task.get("actual_cpu_hours", 0.0)) + outcome.actual_cpu_hours, 6)
            if outcome.input_sha256 is not None:
                task["input_sha256"] = outcome.input_sha256
            if outcome.model_sha256 is not None:
                task["model_sha256"] = outcome.model_sha256
            if outcome.output_validation_result is not None:
                task["output_validation_result"] = outcome.output_validation_result

            if outcome.status in (STATE_COMPLETE_VERIFIED, STATE_SKIPPED_VALIDATED):
                task["state"] = outcome.status
                task["failure_reason"] = None
                task["finished_utc"] = utc_now_iso()
                self._log("TASK_SUCCEEDED", {"task_id": task["task_id"], "status": outcome.status})
            elif outcome.status == STATE_BLOCKED_BY_DEPENDENCY:
                task["state"] = STATE_BLOCKED_BY_DEPENDENCY
                task["blocked_reason"] = outcome.reason or "SCIENTIFIC_PREREQUISITE_UNMET"
                task["finished_utc"] = utc_now_iso()
                self._log("TASK_SCIENTIFIC_BLOCKED", {"task_id": task["task_id"], "reason": task["blocked_reason"]})
            else:
                max_att = int(task.get("max_retries", 2)) + 1
                if outcome.retryable and task["attempts"] < max_att:
                    task["state"] = STATE_READY
                    task["failure_reason"] = f"RETRYABLE_FAILURE_ATTEMPT_{task['attempts']}:{outcome.reason}"
                    self._log(
                        "TASK_RETRY_SCHEDULED",
                        {"task_id": task["task_id"], "attempt": task["attempts"], "reason": outcome.reason},
                    )
                else:
                    task["state"] = STATE_FAILED
                    task["failure_reason"] = outcome.reason or "FAILED_MAX_RETRIES_EXCEEDED"
                    task["finished_utc"] = utc_now_iso()
                    self._log(
                        "TASK_FAILED_TERMINAL",
                        {"task_id": task["task_id"], "attempts": task["attempts"], "reason": task["failure_reason"]},
                    )

            self.refresh_states()
            self.save()
            steps += 1

        summary = self.compute_summary()
        self.dag["dag_status"] = summary["verdict"]
        self.save()
        self._log("ORCHESTRATOR_STOP", summary)
        return summary
