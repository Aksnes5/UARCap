"""V2 Scheduler, 6-State Hold, Zero-Token Watchdog Self-Healing, 15-Min Delivery & 13-Step Acceptance Tests."""

from __future__ import annotations

import sys
from pathlib import Path

_V2_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _V2_ROOT.parents[1]
for _p in (str(_V2_ROOT), str(_V2_ROOT / "src"), str(_REPO_ROOT / "research" / "uarcap_next_method" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.deliver_v2_status_15min import deliver_status_if_changed
from scripts.run_v2_env_acceptance import run_13_step_acceptance
from uarcap_v2.common.throughput_ledger import build_v2_task_catalog
from uarcap_v2.scheduler.v2_dag_engine import (
    HOLD_BUDGET_EXHAUSTED,
    HOLD_SCIENCE_EXHAUSTED,
    HOLD_TECHNICAL_RECOVERABLE,
    STATE_COMPLETE_VERIFIED,
    STATE_FAILED_SCIENTIFIC,
    STATE_FAILED_TECHNICAL,
    STATE_ISOLATED_TECHNICAL,
    STATE_PENDING,
    STATE_RUNNING,
    STATE_SKIPPED_BY_GATE,
    V2OvernightDAGEngine,
)
from uarcap_v2.watchdog.v2_watchdog import (
    apply_whitelist_self_healing,
    inspect_v2_runtime_health,
    write_v2_progress_heartbeat,
)


def test_v2_dag_36h_cap_segregated_timing_and_6state_hold(tmp_path: Path) -> None:
    dag = {"tasks": build_v2_task_catalog()}
    eng = V2OvernightDAGEngine(dag, tmp_path / "run_36h", max_effective_gpu_hours=36.0)

    def _exec(task: dict, _rdir: Path) -> dict:
        if task["task_id"] == "v2_a0_dispute_gate" and task.get("technical_retries", 0) == 0:
            # Technical retry time MUST NOT inflate effective_gpu_compute_hours!
            return {"state": STATE_FAILED_TECHNICAL, "error_signature": "TransientIOError:once", "effective_gpu_hours": 0.5}
        return {"state": STATE_COMPLETE_VERIFIED, "scientific_outcome": "PASS", "effective_gpu_hours": float(task["est_gpu_hours_medium"])}

    hold = eng.run_all(_exec)
    tb = hold["timing_breakdown_hours"]
    assert tb["effective_gpu_compute_hours"] <= 36.0
    assert tb["technical_failure_retry_hours"] >= 0.5
    assert hold["hold_status"] == HOLD_BUDGET_EXHAUSTED
    assert hold["rejected_original_b_never_rerun"] is True


def test_watchdog_cpu_guard_whitelist_heal_isolation_and_scientific_protection(tmp_path: Path) -> None:
    mini_dag = {
        "tasks": [
            {"task_id": "t_tech", "route": "A", "priority": 10, "order_index": 1, "requires_gpu": True, "est_gpu_hours": 1.0, "stall_timeout_sec": 60, "depends_on": [], "wait_after_terminal": []},
            {"task_id": "t_child", "route": "A", "priority": 20, "order_index": 2, "requires_gpu": True, "est_gpu_hours": 1.0, "stall_timeout_sec": 60, "depends_on": ["t_tech"], "wait_after_terminal": []},
            {"task_id": "t_sci", "route": "C", "priority": 30, "order_index": 3, "requires_gpu": True, "est_gpu_hours": 1.0, "stall_timeout_sec": 60, "depends_on": [], "wait_after_terminal": []},
        ]
    }
    rdir = tmp_path / "wd_run"
    eng = V2OvernightDAGEngine(mini_dag, rdir)

    # 1. CPU-progress guard: worker alive + stale heartbeat > 60s BUT cpu_progress_active=True -> MUST NOT kill!
    eng.state["tasks"]["t_tech"]["state"] = STATE_RUNNING
    eng.persist()
    write_v2_progress_heartbeat(rdir, task_id="t_tech", phase="A", status="CPU_SCORING")
    rep_cpu = inspect_v2_runtime_health(
        rdir, min_disk_free_gb=0.0, now_epoch=9e9, pid_alive_fn=lambda _p: True, read_cmdline_fn=lambda _p: "run_v2_overnight_worker.py", cpu_progress_active_fn=lambda _p: True
    )
    assert rep_cpu["recommended_action"] == "NOOP_HEALTHY"

    # Low-disk guard triggers cleanly without restarting worker
    rep_disk = inspect_v2_runtime_health(rdir, min_disk_free_gb=999999.0, pid_alive_fn=lambda _p: False)
    assert rep_disk["recommended_action"] == "ALERT_LOW_DISK_DO_NOT_RESTART"

    # 2. Recoverable technical failure -> HOLD_TECHNICAL_RECOVERABLE -> Watchdog heals & reopens child, NEVER touches t_sci!
    eng.record_task_result("t_tech", {"state": STATE_FAILED_TECHNICAL, "error_signature": "No module named 'uarcap_qfes'"})
    eng.record_task_result("t_tech", {"state": STATE_FAILED_TECHNICAL, "error_signature": "No module named 'uarcap_qfes'"})
    eng.record_task_result("t_sci", {"state": STATE_FAILED_SCIENTIFIC, "reason": "gate_rejected"})
    hold_rec = eng.emit_research_hold()
    assert hold_rec["hold_status"] == HOLD_TECHNICAL_RECOVERABLE
    assert eng.state["tasks"]["t_child"]["state"] == STATE_SKIPPED_BY_GATE

    rep_dead = inspect_v2_runtime_health(rdir, min_disk_free_gb=0.0, pid_alive_fn=lambda _p: False)
    assert rep_dead["recommended_action"] == "APPLY_WHITELIST_RECOVERY_AND_RESTART"

    heal1 = apply_whitelist_self_healing(rdir, mini_dag, repo_root=_REPO_ROOT, python_bin=sys.executable)
    assert len(heal1["remediated_tasks"]) == 1
    assert "t_sci" in heal1["scientific_failures_untouched"]
    eng_reloaded = V2OvernightDAGEngine(mini_dag, rdir)
    assert eng_reloaded.state["tasks"]["t_tech"]["state"] == STATE_PENDING
    assert eng_reloaded.state["tasks"]["t_child"]["state"] == STATE_PENDING
    assert eng_reloaded.state["tasks"]["t_sci"]["state"] == STATE_FAILED_SCIENTIFIC

    # 3. Repeated failure after 2 watchdog recoveries -> isolated (ISOLATED_TECHNICAL) so other routes run!
    for _ in range(2):
        eng_reloaded.record_task_result("t_tech", {"state": STATE_FAILED_TECHNICAL, "error_signature": "No module named 'uarcap_qfes'"})
        eng_reloaded.record_task_result("t_tech", {"state": STATE_FAILED_TECHNICAL, "error_signature": "No module named 'uarcap_qfes'"})
        heal_n = apply_whitelist_self_healing(rdir, mini_dag, repo_root=_REPO_ROOT, python_bin=sys.executable)
        eng_reloaded = V2OvernightDAGEngine(mini_dag, rdir)
    assert eng_reloaded.state["tasks"]["t_tech"]["state"] == STATE_ISOLATED_TECHNICAL


def test_15min_status_delivery_suppresses_duplicate_unchanged_state(tmp_path: Path) -> None:
    rdir = tmp_path / "stat_run"
    dag = {"tasks": build_v2_task_catalog()[:2]}
    eng = V2OvernightDAGEngine(dag, rdir)
    eng.emit_research_hold()

    d1 = deliver_status_if_changed(rdir, min_interval_sec=0.0)
    assert d1["action"] == "DELIVERED"
    d2 = deliver_status_if_changed(rdir, min_interval_sec=0.0)
    assert d2["action"] == "SKIPPED_NO_SUBSTANTIVE_CHANGE"


def test_full_13_step_env_acceptance_offline(tmp_path: Path) -> None:
    rep = run_13_step_acceptance(tmp_path / "acc", dry_run_offline=True)
    assert rep["overall_status"] == "PASS", rep["failed_steps"]
    assert rep["n_passed"] == 13 and rep["n_failed"] == 0
