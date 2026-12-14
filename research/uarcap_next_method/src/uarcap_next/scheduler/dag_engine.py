"""Independent 8-State Autonomous Overnight DAG Engine (Section 8 & 10).

Strictly isolated from legacy V3 `TASK_DAG_LIVE.json` and `RESEARCH_HOLD.json`.

Exact task states:
  PENDING | RUNNING | COMPLETE_VERIFIED | BLOCKED_BY_ASSET |
  FAILED_TECHNICAL | FAILED_SCIENTIFIC | SKIPPED_BY_GATE | DEFERRED_BY_BUDGET

Key invariants:
- `FAILED_SCIENTIFIC` is NEVER automatically retried.
- `FAILED_TECHNICAL` retries at most `max_technical_retries` (default 2) and halts retry
  if the identical error signature repeats consecutively.
- Gate routing:
  * Normal path: Stage0 -> B0 -> B1 -> B2 -> A0 -> A1 -> Reserve (B replication/ablations)
  * If B1 fails scientifically: skip B2 & B-reserves (`SKIPPED_BY_GATE`), route to A0 -> A1
    -> C0 -> C1 -> Reserve baselines.
  * If B2 succeeds strongly: prioritize B's frozen new-source replication & core ablations
    before optional C.
  * If B, A, C all fail scientifically: preserve negative results and emit
    `NEXT_METHOD_RESEARCH_HOLD.json` cleanly without reviving legacy QFES/P10.
- Dynamic budget calibration adjusts remaining estimates from observed throughput and
  defers tasks exceeding the remaining window (`DEFERRED_BY_BUDGET`).
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from ..common.atomic_io import atomic_write_json, load_json, sha256_json, utc_now_iso

STATE_PENDING = "PENDING"
STATE_RUNNING = "RUNNING"
STATE_COMPLETE_VERIFIED = "COMPLETE_VERIFIED"
STATE_BLOCKED_BY_ASSET = "BLOCKED_BY_ASSET"
STATE_FAILED_TECHNICAL = "FAILED_TECHNICAL"
STATE_FAILED_SCIENTIFIC = "FAILED_SCIENTIFIC"
STATE_SKIPPED_BY_GATE = "SKIPPED_BY_GATE"
STATE_DEFERRED_BY_BUDGET = "DEFERRED_BY_BUDGET"

TERMINAL_STATES = frozenset(
    {
        STATE_COMPLETE_VERIFIED,
        STATE_BLOCKED_BY_ASSET,
        STATE_FAILED_SCIENTIFIC,
        STATE_SKIPPED_BY_GATE,
        STATE_DEFERRED_BY_BUDGET,
    }
)


class OvernightDAGEngine:
    """Autonomous checkpointing DAG scheduler with scientific gate routing & budget control."""

    def __init__(
        self,
        dag_spec: Mapping[str, Any],
        execution_policy: Mapping[str, Any],
        gate_policy: Mapping[str, Any],
        runtime_dir: str | Path,
    ) -> None:
        self.runtime_dir = Path(runtime_dir)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.runtime_dir / "NEXT_METHOD_DAG_STATE.json"
        self.hold_path = self.runtime_dir / "NEXT_METHOD_RESEARCH_HOLD.json"
        self.policy = copy.deepcopy(dict(execution_policy))
        self.gate_policy = copy.deepcopy(dict(gate_policy))

        if self.state_path.exists():
            self.state = load_json(self.state_path)
            # Recover any crashed RUNNING task cleanly back to PENDING for checkpoint resume
            for t in self.state["tasks"].values():
                if t["state"] == STATE_RUNNING:
                    t["state"] = STATE_PENDING
                    t.setdefault("notes", []).append(f"recovered_from_interrupted_run_at_{utc_now_iso()}")
        else:
            tasks_map: dict[str, dict[str, Any]] = {}
            for t in dag_spec["tasks"]:
                tc = copy.deepcopy(dict(t))
                tc["state"] = STATE_PENDING
                tc["technical_retries"] = 0
                tc["last_error_sig"] = None
                tc["actual_gpu_hours"] = 0.0
                tc["receipt_path"] = None
                tc["scientific_outcome"] = None
                tc["notes"] = []
                tasks_map[tc["task_id"]] = tc
            self.state = {
                "schema_version": "uarcap_next_dag_state_v1",
                "created_at_utc": utc_now_iso(),
                "updated_at_utc": utc_now_iso(),
                "dag_spec_sha256": sha256_json(dag_spec),
                "policy_sha256": sha256_json(execution_policy),
                "gate_policy_sha256": sha256_json(gate_policy),
                "elapsed_gpu_hours": 0.0,
                "throughput_scale_factor": 1.0,
                "max_overnight_gpu_hours": float(execution_policy.get("max_overnight_gpu_hours", 18.0)),
                "max_technical_retries": int(execution_policy.get("max_technical_retries", 2)),
                "tasks": tasks_map,
                "events": [],
            }
            self.persist()

    def persist(self) -> None:
        self.state["updated_at_utc"] = utc_now_iso()
        atomic_write_json(self.state_path, self.state)

    def _log_event(self, event_type: str, details: Mapping[str, Any]) -> None:
        self.state["events"].append({"ts_utc": utc_now_iso(), "type": event_type, **dict(details)})

    def remaining_gpu_hours(self) -> float:
        return max(0.0, float(self.state["max_overnight_gpu_hours"]) - float(self.state["elapsed_gpu_hours"]))

    def _effective_est_hours(self, task: Mapping[str, Any]) -> float:
        base = float(task.get("est_gpu_hours", 0.0))
        if base <= 0.0:
            return 0.0
        scale = float(self.state.get("throughput_scale_factor", 1.0))
        return round(base * max(0.5, min(2.5, scale)), 4)

    def _apply_gate_propagation(self) -> None:
        """Propagate scientific gate outcomes, dependency skips, and conditional triggers."""
        tasks = self.state["tasks"]
        changed = True
        while changed:
            changed = False
            for tid, task in tasks.items():
                if task["state"] != STATE_PENDING:
                    continue

                # 1. Hard dependencies (all must be COMPLETE_VERIFIED)
                hard_deps = task.get("depends_on", [])
                for dep_id in hard_deps:
                    dep = tasks.get(dep_id)
                    if dep is None:
                        continue
                    if dep["state"] in {
                        STATE_FAILED_SCIENTIFIC,
                        STATE_SKIPPED_BY_GATE,
                        STATE_BLOCKED_BY_ASSET,
                        STATE_DEFERRED_BY_BUDGET,
                    } or (
                        dep["state"] == STATE_FAILED_TECHNICAL
                        and dep["technical_retries"] >= self.state["max_technical_retries"]
                    ):
                        task["state"] = STATE_SKIPPED_BY_GATE
                        task["notes"].append(f"skipped_because_dep_{dep_id}_is_{dep['state']}")
                        self._log_event("gate_skip", {"task_id": tid, "reason_dep": dep_id, "dep_state": dep["state"]})
                        changed = True
                        break
                if task["state"] != STATE_PENDING:
                    continue

                # 2. Conditional gate requirement: `run_only_if_task_state`
                cond = task.get("run_only_if")
                if cond:
                    ref_id = cond["task_id"]
                    ref_task = tasks.get(ref_id)
                    if ref_task is not None and ref_task["state"] in TERMINAL_STATES:
                        allowed_states = set(cond.get("allowed_states", []))
                        allowed_outcomes = set(cond.get("allowed_outcomes", []))
                        st_ok = (not allowed_states) or (ref_task["state"] in allowed_states)
                        oc_ok = (not allowed_outcomes) or (ref_task.get("scientific_outcome") in allowed_outcomes)
                        if not (st_ok and oc_ok):
                            task["state"] = STATE_SKIPPED_BY_GATE
                            task["notes"].append(
                                f"skipped_condition_unmet_{ref_id}:{ref_task['state']}/{ref_task.get('scientific_outcome')}"
                            )
                            self._log_event("conditional_skip", {"task_id": tid, "ref_task": ref_id})
                            changed = True

    def _task_ready(self, task: Mapping[str, Any]) -> bool:
        if task["state"] != STATE_PENDING:
            return False
        tasks = self.state["tasks"]

        # Hard dependencies must be COMPLETE_VERIFIED
        for dep_id in task.get("depends_on", []):
            if tasks[dep_id]["state"] != STATE_COMPLETE_VERIFIED:
                return False

        # Soft wait-for ordering (waits until referenced tasks reach ANY terminal state)
        for wait_id in task.get("wait_after_terminal", []):
            w_st = tasks[wait_id]["state"]
            if w_st not in TERMINAL_STATES and not (
                w_st == STATE_FAILED_TECHNICAL
                and tasks[wait_id]["technical_retries"] >= self.state["max_technical_retries"]
            ):
                return False

        # Conditional gate must have its reference task resolved
        cond = task.get("run_only_if")
        if cond:
            ref = tasks[cond["task_id"]]
            if ref["state"] not in TERMINAL_STATES:
                return False
        return True

    def select_next_task(self) -> dict[str, Any] | None:
        """Select highest-priority ready task within remaining dynamic GPU budget."""
        self._apply_gate_propagation()
        tasks = self.state["tasks"]

        # First handle retryable FAILED_TECHNICAL tasks whose retry count < max
        for t in tasks.values():
            if t["state"] == STATE_FAILED_TECHNICAL and t["technical_retries"] < self.state["max_technical_retries"]:
                t["state"] = STATE_PENDING

        ready = [t for t in tasks.values() if self._task_ready(t)]
        if not ready:
            return None

        # Sort by dynamic priority: if B2 passed strongly, boost B reserve tasks ahead of optional C
        b2 = tasks.get("b2_train_512_dev300")
        b2_strong = bool(b2 and b2["state"] == STATE_COMPLETE_VERIFIED and b2.get("scientific_outcome") == "PROMOTE")

        def _sort_key(t: Mapping[str, Any]) -> tuple[int, int, str]:
            prio = int(t.get("priority", 100))
            if b2_strong and t.get("method_track") == "B_RESERVE":
                prio -= 25
            return (prio, int(t.get("order_index", 0)), str(t["task_id"]))

        ready.sort(key=_sort_key)

        rem = self.remaining_gpu_hours()
        for cand in ready:
            est = self._effective_est_hours(cand)
            if est <= 0.0 or est <= rem + 1e-6:
                return cand
            # Defer tasks that exceed remaining overnight GPU window
            cand["state"] = STATE_DEFERRED_BY_BUDGET
            cand["notes"].append(f"deferred_est_{est:.2f}h_exceeds_remaining_{rem:.2f}h")
            self._log_event("budget_defer", {"task_id": cand["task_id"], "est_gpu_h": est, "remaining_h": rem})
        self.persist()
        return None

    def record_task_result(
        self,
        task_id: str,
        outcome: Mapping[str, Any],
    ) -> None:
        """Record verified task outcome, update dynamic throughput & budget, and enforce retry policy."""
        task = self.state["tasks"][task_id]
        new_state = str(outcome["state"])
        actual_gpu_h = float(outcome.get("actual_gpu_hours", 0.0))
        task["actual_gpu_hours"] = round(float(task.get("actual_gpu_hours", 0.0)) + actual_gpu_h, 6)
        self.state["elapsed_gpu_hours"] = round(float(self.state["elapsed_gpu_hours"]) + actual_gpu_h, 6)
        task["receipt_path"] = outcome.get("receipt_path")
        task["scientific_outcome"] = outcome.get("scientific_outcome")

        # Update dynamic throughput scale factor when a real GPU task finishes
        est_base = float(task.get("est_gpu_hours", 0.0))
        if new_state == STATE_COMPLETE_VERIFIED and est_base >= 0.25 and actual_gpu_h > 0.0:
            obs_ratio = actual_gpu_h / est_base
            prev = float(self.state.get("throughput_scale_factor", 1.0))
            # Smooth exponential calibration clamped safely in [0.5, 2.5]
            self.state["throughput_scale_factor"] = round(max(0.5, min(2.5, 0.5 * prev + 0.5 * obs_ratio)), 4)

        if new_state == STATE_FAILED_TECHNICAL:
            err_sig = str(outcome.get("error_signature") or "unknown_tech_error")
            task["technical_retries"] = int(task.get("technical_retries", 0)) + 1
            if task.get("last_error_sig") == err_sig:
                # Same error repeating consecutively -> exhaust retries immediately (prevent infinite loop)
                task["technical_retries"] = self.state["max_technical_retries"]
                task["notes"].append(f"identical_error_halted_retry:{err_sig}")
            task["last_error_sig"] = err_sig
            task["state"] = STATE_FAILED_TECHNICAL
        elif new_state == STATE_FAILED_SCIENTIFIC:
            # NEVER retry scientific failures
            task["state"] = STATE_FAILED_SCIENTIFIC
            task["notes"].append(f"scientific_failure_no_retry:{outcome.get('reason', '')}")
        else:
            task["state"] = new_state

        self._log_event(
            "task_finished",
            {
                "task_id": task_id,
                "state": task["state"],
                "scientific_outcome": task["scientific_outcome"],
                "actual_gpu_hours": actual_gpu_h,
                "elapsed_gpu_hours": self.state["elapsed_gpu_hours"],
            },
        )
        self._apply_gate_propagation()
        self.persist()

    def run_all(
        self,
        executor_fn: Callable[[dict[str, Any], Path], dict[str, Any]],
        *,
        max_steps: int = 100,
    ) -> dict[str, Any]:
        """Run autonomous scheduling loop until no ready tasks remain, then write research hold."""
        steps = 0
        while steps < max_steps:
            task = self.select_next_task()
            if task is None:
                break
            steps += 1
            tid = task["task_id"]
            task["state"] = STATE_RUNNING
            self._log_event("task_started", {"task_id": tid})
            self.persist()

            task_payload = copy.deepcopy(task)
            est_h = self._effective_est_hours(task)
            rem_h = self.remaining_gpu_hours()
            # Pass real intra-task GPU time cap (min of remaining overnight budget and task cap)
            task_payload["_allocated_budget_gpu_hours"] = (
                round(min(rem_h, max(est_h * 1.25, est_h + 0.25)), 6) if est_h > 0.0 else 0.0
            )

            t_wall0 = time.monotonic()
            try:
                outcome = executor_fn(task_payload, self.runtime_dir)
            except Exception as exc:
                wall_h = round((time.monotonic() - t_wall0) / 3600.0, 6) if task.get("requires_gpu", False) else 0.0
                outcome = {
                    "state": STATE_FAILED_TECHNICAL,
                    "error_signature": f"{type(exc).__name__}:{str(exc)[:120]}",
                    "actual_gpu_hours": wall_h,
                }
            else:
                # Ensure non-zero wall time on technical failure is still accounted for if executor omitted it
                if (
                    outcome.get("state") == STATE_FAILED_TECHNICAL
                    and task.get("requires_gpu", False)
                    and float(outcome.get("actual_gpu_hours", 0.0)) <= 0.0
                ):
                    outcome = dict(outcome)
                    outcome["actual_gpu_hours"] = round((time.monotonic() - t_wall0) / 3600.0, 6)
            self.record_task_result(tid, outcome)

        return self.emit_research_hold()

    def emit_research_hold(self) -> dict[str, Any]:
        """Emit independent `NEXT_METHOD_RESEARCH_HOLD.json` (never touches V3 hold)."""
        counts: dict[str, int] = {}
        for t in self.state["tasks"].values():
            counts[t["state"]] = counts.get(t["state"], 0) + 1

        hold = {
            "schema_version": "uarcap_next_method_research_hold_v1",
            "status": "HOLD_ACTIVE",
            "created_at_utc": utc_now_iso(),
            "isolated_from_v3_research_hold": True,
            "legacy_v3_dag_untouched": True,
            "legacy_qfes_or_p10_revived": False,
            "elapsed_gpu_hours": self.state["elapsed_gpu_hours"],
            "max_overnight_gpu_hours": self.state["max_overnight_gpu_hours"],
            "throughput_scale_factor": self.state["throughput_scale_factor"],
            "task_state_counts": dict(sorted(counts.items())),
            "task_summary": {
                tid: {
                    "state": t["state"],
                    "scientific_outcome": t.get("scientific_outcome"),
                    "actual_gpu_hours": t.get("actual_gpu_hours", 0.0),
                    "receipt_path": t.get("receipt_path"),
                }
                for tid, t in sorted(self.state["tasks"].items())
            },
        }
        atomic_write_json(self.hold_path, hold)
        return hold
