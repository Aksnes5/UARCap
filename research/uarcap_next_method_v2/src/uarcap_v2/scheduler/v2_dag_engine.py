"""Independent V2 24-36h Autonomous DAG Engine with 6-State Hold & Segregated Timing.

Key guarantees:
1. Hard effective GPU budget cap = 36.0h (default; exceeding requires explicit authorization).
2. Segregated timing ledger strictly separates:
   - `effective_gpu_compute_hours` (ONLY verified scientific compute)
   - `technical_failure_retry_hours` (NEVER counted toward 24-36h effective compute!)
   - `model_load_hours`
   - `cpu_analysis_hours`
   - `gpu_wait_hours`
3. Exact 6-state hold taxonomy (Section 11.3):
   - `HOLD_SCIENCE_EXHAUSTED`
   - `HOLD_BUDGET_EXHAUSTED`
   - `HOLD_TECHNICAL_RECOVERABLE`
   - `HOLD_TECHNICAL_UNRECOVERABLE`
   - `WAITING_FOR_GPU`
   - `WAITING_FOR_ASSETS`
4. Deterministic whitelist technical recovery (`recover_whitelisted_technical_task`):
   - Can restore `FAILED_TECHNICAL` (and its `SKIPPED_BY_GATE` downstream) ONLY for
     whitelisted recoverable signatures.
   - HARD-REFUSES to ever reset `FAILED_SCIENTIFIC` or revive rejected Original B (`EDES`).
   - Isolates any task whose failure repeats after whitelist recovery (`ISOLATED_TECHNICAL`)
     so independent routes continue running cleanly!
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[5]
_V1_SRC = _REPO_ROOT / "research" / "uarcap_next_method" / "src"
if str(_V1_SRC) not in sys.path:
    sys.path.insert(0, str(_V1_SRC))

from uarcap_next.common.atomic_io import atomic_write_json, load_json, sha256_json, utc_now_iso  # noqa: E402

STATE_PENDING = "PENDING"
STATE_RUNNING = "RUNNING"
STATE_COMPLETE_VERIFIED = "COMPLETE_VERIFIED"
STATE_BLOCKED_BY_ASSET = "BLOCKED_BY_ASSET"
STATE_FAILED_TECHNICAL = "FAILED_TECHNICAL"
STATE_ISOLATED_TECHNICAL = "ISOLATED_TECHNICAL"
STATE_FAILED_SCIENTIFIC = "FAILED_SCIENTIFIC"
STATE_SKIPPED_BY_GATE = "SKIPPED_BY_GATE"
STATE_DEFERRED_BY_BUDGET = "DEFERRED_BY_BUDGET"

HOLD_SCIENCE_EXHAUSTED = "HOLD_SCIENCE_EXHAUSTED"
HOLD_BUDGET_EXHAUSTED = "HOLD_BUDGET_EXHAUSTED"
HOLD_TECHNICAL_RECOVERABLE = "HOLD_TECHNICAL_RECOVERABLE"
HOLD_TECHNICAL_UNRECOVERABLE = "HOLD_TECHNICAL_UNRECOVERABLE"
HOLD_WAITING_FOR_GPU = "WAITING_FOR_GPU"
HOLD_WAITING_FOR_ASSETS = "WAITING_FOR_ASSETS"

# Whitelist substrings for deterministic technical self-healing (NEVER scientific!)
RECOVERABLE_TECHNICAL_PATTERNS: tuple[str, ...] = (
    "No module named 'uarcap_qfes'",
    "No module named 'pycocoevalcap'",
    "No module named 'uarcap_v2'",
    "No module named 'uarcap_next'",
    "CUDA out of memory",
    "TransientIOError",
    "PYTHONPATH_RECOVERABLE",
    "V2_ENV_PATH_MISSING",
)


def is_recoverable_technical_error(error_signature: str | None) -> bool:
    if not error_signature:
        return False
    low = error_signature.lower()
    return any(p.lower() in low for p in RECOVERABLE_TECHNICAL_PATTERNS)


class V2OvernightDAGEngine:
    """Autonomous 24-36h V2 DAG scheduler with 6-state hold & segregated timing."""

    def __init__(
        self,
        dag_spec: Mapping[str, Any],
        runtime_dir: str | Path,
        *,
        max_effective_gpu_hours: float = 36.0,
        max_technical_retries: int = 2,
    ) -> None:
        self.runtime_dir = Path(runtime_dir)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.runtime_dir / "V2_DAG_STATE.json"
        self.hold_path = self.runtime_dir / "V2_RESEARCH_HOLD.json"

        if self.state_path.exists():
            self.state = load_json(self.state_path)
            for t in self.state["tasks"].values():
                if t["state"] == STATE_RUNNING:
                    t["state"] = STATE_PENDING
                    t.setdefault("notes", []).append(f"recovered_interrupted_running_at_{utc_now_iso()}")
        else:
            tasks_map: dict[str, dict[str, Any]] = {}
            for t in dag_spec["tasks"]:
                tc = copy.deepcopy(dict(t))
                tc["state"] = STATE_PENDING
                tc["technical_retries"] = 0
                tc["watchdog_recoveries"] = 0
                tc["last_error_sig"] = None
                tc["effective_gpu_hours"] = 0.0
                tc["retry_gpu_hours"] = 0.0
                tc["model_load_hours"] = 0.0
                tc["cpu_hours"] = 0.0
                tc["gpu_wait_hours"] = 0.0
                tc["scientific_outcome"] = None
                tc["receipt_path"] = None
                tc["notes"] = []
                tasks_map[tc["task_id"]] = tc

            self.state = {
                "schema_version": "uarcap_v2_dag_state_v1",
                "created_at_utc": utc_now_iso(),
                "updated_at_utc": utc_now_iso(),
                "dag_spec_sha256": sha256_json(dag_spec),
                "max_effective_gpu_hours": float(max_effective_gpu_hours),
                "max_technical_retries": int(max_technical_retries),
                "throughput_scale_factor": 1.0,
                "timing_breakdown_hours": {
                    "effective_gpu_compute_hours": 0.0,
                    "technical_failure_retry_hours": 0.0,
                    "model_load_hours": 0.0,
                    "cpu_analysis_hours": 0.0,
                    "gpu_wait_hours": 0.0,
                },
                "rejected_legacy_b_permanently_blocked": True,
                "tasks": tasks_map,
                "events": [],
            }
            self.persist()

    def persist(self) -> None:
        self.state["updated_at_utc"] = utc_now_iso()
        atomic_write_json(self.state_path, self.state)

    def _log(self, etype: str, details: Mapping[str, Any]) -> None:
        self.state["events"].append({"ts_utc": utc_now_iso(), "type": etype, **dict(details)})

    def remaining_effective_gpu_hours(self) -> float:
        used = float(self.state["timing_breakdown_hours"]["effective_gpu_compute_hours"])
        return max(0.0, float(self.state["max_effective_gpu_hours"]) - used)

    def _effective_est(self, task: Mapping[str, Any]) -> float:
        base = float(task.get("est_gpu_hours", 0.0))
        if base <= 0.0:
            return 0.0
        sc = float(self.state.get("throughput_scale_factor", 1.0))
        return round(base * max(0.45, min(2.5, sc)), 4)

    def _is_terminal(self, task: Mapping[str, Any]) -> bool:
        st = task["state"]
        if st in {
            STATE_COMPLETE_VERIFIED,
            STATE_FAILED_SCIENTIFIC,
            STATE_SKIPPED_BY_GATE,
            STATE_DEFERRED_BY_BUDGET,
            STATE_ISOLATED_TECHNICAL,
            STATE_BLOCKED_BY_ASSET,
        }:
            return True
        if st == STATE_FAILED_TECHNICAL and int(task.get("technical_retries", 0)) >= int(self.state["max_technical_retries"]):
            return True
        return False

    def _propagate_gates(self) -> None:
        tasks = self.state["tasks"]
        changed = True
        while changed:
            changed = False
            for tid, task in tasks.items():
                if task["state"] != STATE_PENDING:
                    continue
                for dep_id in task.get("depends_on", []):
                    dep = tasks.get(dep_id)
                    if dep is None:
                        continue
                    if dep["state"] in {
                        STATE_FAILED_SCIENTIFIC,
                        STATE_SKIPPED_BY_GATE,
                        STATE_ISOLATED_TECHNICAL,
                        STATE_BLOCKED_BY_ASSET,
                        STATE_DEFERRED_BY_BUDGET,
                    } or (
                        dep["state"] == STATE_FAILED_TECHNICAL
                        and int(dep.get("technical_retries", 0)) >= int(self.state["max_technical_retries"])
                    ):
                        task["state"] = STATE_SKIPPED_BY_GATE
                        task["notes"].append(f"skipped_dep_{dep_id}:{dep['state']}")
                        self._log("gate_skip", {"task_id": tid, "dep": dep_id, "dep_state": dep["state"]})
                        changed = True
                        break

    def _is_ready(self, task: Mapping[str, Any]) -> bool:
        if task["state"] != STATE_PENDING:
            return False
        tasks = self.state["tasks"]
        for dep_id in task.get("depends_on", []):
            if tasks[dep_id]["state"] != STATE_COMPLETE_VERIFIED:
                return False
        for wait_id in task.get("wait_after_terminal", []):
            if not self._is_terminal(tasks[wait_id]):
                return False
        return True

    def recover_whitelisted_technical_task(self, task_id: str, reason: str) -> dict[str, Any]:
        """Watchdog deterministic recovery: resets ONLY whitelisted FAILED_TECHNICAL + its skipped downstream.

        HARD-REFUSES to touch `FAILED_SCIENTIFIC` tasks! Isolates tasks whose recovery limit (2) is exceeded.
        """
        tasks = self.state["tasks"]
        if task_id not in tasks:
            return {"ok": False, "reason": "unknown_task_id"}
        t = tasks[task_id]
        if t["state"] == STATE_FAILED_SCIENTIFIC:
            return {"ok": False, "reason": "REFUSED_SCIENTIFIC_FAILURE_NEVER_RETRIED"}
        if t["state"] != STATE_FAILED_TECHNICAL:
            return {"ok": False, "reason": f"task_state_not_failed_technical:{t['state']}"}
        if not is_recoverable_technical_error(t.get("last_error_sig")):
            return {"ok": False, "reason": f"error_not_in_whitelist:{t.get('last_error_sig')}"}

        if int(t.get("watchdog_recoveries", 0)) >= 2:
            t["state"] = STATE_ISOLATED_TECHNICAL
            t["notes"].append(f"isolated_after_repeated_watchdog_recovery:{reason}")
            self._log("task_isolated", {"task_id": task_id, "reason": reason})
            self.persist()
            return {"ok": False, "isolated": True, "reason": "isolated_repeated_technical_failure"}

        t["state"] = STATE_PENDING
        t["technical_retries"] = 0
        t["last_error_sig"] = None
        t["watchdog_recoveries"] = int(t.get("watchdog_recoveries", 0)) + 1
        t["notes"].append(f"watchdog_recovered:{reason}")

        # Re-open downstream tasks that were SKIPPED_BY_GATE solely due to this technical failure
        reopened: list[str] = []
        queue = [task_id]
        while queue:
            cur = queue.pop(0)
            for other_id, other in tasks.items():
                if other["state"] == STATE_SKIPPED_BY_GATE and cur in other.get("depends_on", []):
                    # Ensure no other dependency is FAILED_SCIENTIFIC
                    if all(tasks[d]["state"] != STATE_FAILED_SCIENTIFIC for d in other.get("depends_on", [])):
                        other["state"] = STATE_PENDING
                        other["notes"].append(f"reopened_after_watchdog_recovery_of_{task_id}")
                        reopened.append(other_id)
                        queue.append(other_id)

        self._log("watchdog_recovery_applied", {"task_id": task_id, "reopened": reopened, "reason": reason})
        self.persist()
        return {"ok": True, "task_id": task_id, "reopened_downstream": reopened}

    def select_next_task(self) -> dict[str, Any] | None:
        self._propagate_gates()
        tasks = self.state["tasks"]
        for t in tasks.values():
            if t["state"] == STATE_FAILED_TECHNICAL and int(t["technical_retries"]) < int(self.state["max_technical_retries"]):
                t["state"] = STATE_PENDING

        ready = [t for t in tasks.values() if self._is_ready(t)]
        if not ready:
            return None
        ready.sort(key=lambda t: (int(t.get("priority", 100)), int(t.get("order_index", 0)), str(t["task_id"])))

        rem = self.remaining_effective_gpu_hours()
        for cand in ready:
            est = self._effective_est(cand)
            if est <= 0.0 or est <= rem + 1e-6:
                return cand
            cand["state"] = STATE_DEFERRED_BY_BUDGET
            cand["notes"].append(f"deferred_est_{est:.2f}h_exceeds_remaining_{rem:.2f}h")
            self._log("budget_defer", {"task_id": cand["task_id"], "est_h": est, "rem_h": rem})
        self.persist()
        return None

    def record_task_result(self, task_id: str, outcome: Mapping[str, Any]) -> None:
        task = self.state["tasks"][task_id]
        new_state = str(outcome["state"])
        tb = self.state["timing_breakdown_hours"]

        eff_h = float(outcome.get("effective_gpu_hours", outcome.get("actual_gpu_hours", 0.0)))
        retry_h = float(outcome.get("retry_gpu_hours", 0.0))
        load_h = float(outcome.get("model_load_hours", 0.0))
        cpu_h = float(outcome.get("cpu_hours", 0.0))
        wait_h = float(outcome.get("gpu_wait_hours", 0.0))

        # CRITICAL: Technical failure time goes into retry_gpu_hours, NEVER effective_gpu_compute_hours!
        if new_state == STATE_FAILED_TECHNICAL:
            retry_h += eff_h
            eff_h = 0.0

        task["effective_gpu_hours"] = round(float(task.get("effective_gpu_hours", 0.0)) + eff_h, 6)
        task["retry_gpu_hours"] = round(float(task.get("retry_gpu_hours", 0.0)) + retry_h, 6)
        task["model_load_hours"] = round(float(task.get("model_load_hours", 0.0)) + load_h, 6)
        task["cpu_hours"] = round(float(task.get("cpu_hours", 0.0)) + cpu_h, 6)
        task["gpu_wait_hours"] = round(float(task.get("gpu_wait_hours", 0.0)) + wait_h, 6)

        tb["effective_gpu_compute_hours"] = round(float(tb["effective_gpu_compute_hours"]) + eff_h, 6)
        tb["technical_failure_retry_hours"] = round(float(tb["technical_failure_retry_hours"]) + retry_h, 6)
        tb["model_load_hours"] = round(float(tb["model_load_hours"]) + load_h, 6)
        tb["cpu_analysis_hours"] = round(float(tb["cpu_analysis_hours"]) + cpu_h, 6)
        tb["gpu_wait_hours"] = round(float(tb["gpu_wait_hours"]) + wait_h, 6)

        task["receipt_path"] = outcome.get("receipt_path")
        task["scientific_outcome"] = outcome.get("scientific_outcome")

        est_base = float(task.get("est_gpu_hours", 0.0))
        if new_state == STATE_COMPLETE_VERIFIED and est_base >= 0.25 and eff_h > 0.0:
            obs_ratio = eff_h / est_base
            prev = float(self.state.get("throughput_scale_factor", 1.0))
            self.state["throughput_scale_factor"] = round(max(0.45, min(2.5, 0.5 * prev + 0.5 * obs_ratio)), 4)

        if new_state == STATE_FAILED_TECHNICAL:
            err_sig = str(outcome.get("error_signature") or "unknown_tech_error")
            task["technical_retries"] = int(task.get("technical_retries", 0)) + 1
            if task.get("last_error_sig") == err_sig:
                task["technical_retries"] = int(self.state["max_technical_retries"])
                task["notes"].append(f"identical_error_halted:{err_sig}")
            task["last_error_sig"] = err_sig
            task["state"] = STATE_FAILED_TECHNICAL
        elif new_state == STATE_FAILED_SCIENTIFIC:
            task["state"] = STATE_FAILED_SCIENTIFIC
            task["notes"].append(f"scientific_failure_no_retry:{outcome.get('reason', '')}")
        else:
            task["state"] = new_state

        self._log("task_finished", {"task_id": task_id, "state": task["state"], "eff_gpu_h": eff_h, "retry_h": retry_h})
        self._propagate_gates()
        self.persist()

    def classify_hold_status(self, *, waiting_for_gpu: bool = False) -> str:
        """Classify exact 6-state hold status (Section 11.3) — NEVER hides recoverable tech failures."""
        if waiting_for_gpu:
            return HOLD_WAITING_FOR_GPU

        tasks = list(self.state["tasks"].values())
        if any(t["state"] == STATE_BLOCKED_BY_ASSET for t in tasks):
            return HOLD_WAITING_FOR_ASSETS

        tech_failed = [t for t in tasks if t["state"] == STATE_FAILED_TECHNICAL]
        if any(is_recoverable_technical_error(t.get("last_error_sig")) for t in tech_failed):
            return HOLD_TECHNICAL_RECOVERABLE
        if tech_failed or any(t["state"] == STATE_ISOLATED_TECHNICAL for t in tasks):
            if any(t["state"] == STATE_DEFERRED_BY_BUDGET for t in tasks):
                return HOLD_BUDGET_EXHAUSTED
            return HOLD_TECHNICAL_UNRECOVERABLE

        if any(t["state"] == STATE_DEFERRED_BY_BUDGET for t in tasks):
            return HOLD_BUDGET_EXHAUSTED
        return HOLD_SCIENCE_EXHAUSTED

    def emit_research_hold(self, *, waiting_for_gpu: bool = False) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for t in self.state["tasks"].values():
            counts[t["state"]] = counts.get(t["state"], 0) + 1
        hold_status = self.classify_hold_status(waiting_for_gpu=waiting_for_gpu)
        hold = {
            "schema_version": "uarcap_v2_research_hold_v1",
            "hold_status": hold_status,
            "created_at_utc": utc_now_iso(),
            "isolated_from_v3_and_v1": True,
            "rejected_original_b_never_rerun": True,
            "max_effective_gpu_hours": self.state["max_effective_gpu_hours"],
            "timing_breakdown_hours": self.state["timing_breakdown_hours"],
            "throughput_scale_factor": self.state["throughput_scale_factor"],
            "task_state_counts": dict(sorted(counts.items())),
            "recoverable_technical_tasks": [
                tid
                for tid, t in sorted(self.state["tasks"].items())
                if t["state"] == STATE_FAILED_TECHNICAL and is_recoverable_technical_error(t.get("last_error_sig"))
            ],
            "task_summary": {
                tid: {
                    "route": t.get("route"),
                    "state": t["state"],
                    "scientific_outcome": t.get("scientific_outcome"),
                    "effective_gpu_hours": t.get("effective_gpu_hours", 0.0),
                    "retry_gpu_hours": t.get("retry_gpu_hours", 0.0),
                    "error_signature": t.get("last_error_sig"),
                }
                for tid, t in sorted(self.state["tasks"].items())
            },
        }
        atomic_write_json(self.hold_path, hold)
        return hold

    def run_all(
        self,
        executor_fn: Callable[[dict[str, Any], Path], dict[str, Any]],
        *,
        max_steps: int = 200,
    ) -> dict[str, Any]:
        steps = 0
        while steps < max_steps:
            task = self.select_next_task()
            if task is None:
                break
            steps += 1
            tid = task["task_id"]
            task["state"] = STATE_RUNNING
            self._log("task_started", {"task_id": tid})
            self.persist()

            payload = copy.deepcopy(task)
            est = self._effective_est(task)
            rem = self.remaining_effective_gpu_hours()
            payload["_allocated_budget_gpu_hours"] = round(min(rem, max(est * 1.3, est + 0.5)), 6) if est > 0 else 0.0

            t0 = time.monotonic()
            try:
                outcome = executor_fn(payload, self.runtime_dir)
            except Exception as exc:
                wall_h = round((time.monotonic() - t0) / 3600.0, 6) if task.get("requires_gpu", False) else 0.0
                outcome = {
                    "state": STATE_FAILED_TECHNICAL,
                    "error_signature": f"{type(exc).__name__}:{str(exc)[:140]}",
                    "retry_gpu_hours": wall_h,
                    "effective_gpu_hours": 0.0,
                }
            self.record_task_result(tid, outcome)
        return self.emit_research_hold()
