"""Overnight Autonomous DAG Scheduler, Gate Routing, Retry, Resume & V3 Coexistence Tests."""

from __future__ import annotations

import sys
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
_PKG_SRC = _PKG_ROOT / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from uarcap_next.common.atomic_io import atomic_write_json, load_json
from uarcap_next.common.gpu_lock import (
    SharedGPULock,
    check_v3_research_hold_and_lock,
    run_with_oom_batch_backoff,
)
from uarcap_next.scheduler.dag_engine import (
    STATE_COMPLETE_VERIFIED,
    STATE_DEFERRED_BY_BUDGET,
    STATE_FAILED_SCIENTIFIC,
    STATE_FAILED_TECHNICAL,
    STATE_RUNNING,
    STATE_SKIPPED_BY_GATE,
    OvernightDAGEngine,
)
from uarcap_next.scheduler.task_executor import (
    evaluate_b1_mechanism_gate,
    evaluate_b2_dev_promotion_gate,
    make_offline_dry_run_executor,
)


def _load_frozen_specs() -> tuple[dict, dict, dict]:
    return (
        load_json(_PKG_ROOT / "EXPERIMENT_DAG.json"),
        load_json(_PKG_ROOT / "OVERNIGHT_EXECUTION_POLICY.json"),
        load_json(_PKG_ROOT / "SCIENTIFIC_GATE_POLICY.json"),
    )


def test_normal_success_path_and_independent_research_hold(tmp_path: Path) -> None:
    dag, policy, gate_pol = _load_frozen_specs()
    engine = OvernightDAGEngine(dag, policy, gate_pol, tmp_path / "run_normal")
    hold = engine.run_all(make_offline_dry_run_executor())

    assert (tmp_path / "run_normal" / "NEXT_METHOD_RESEARCH_HOLD.json").exists()
    assert hold["status"] == "HOLD_ACTIVE"
    assert hold["isolated_from_v3_research_hold"] is True
    assert hold["legacy_qfes_or_p10_revived"] is False
    # Normal path core + B reserves must run within 18.0 GPU hours
    assert hold["elapsed_gpu_hours"] <= 18.0
    assert hold["task_summary"]["b1_probe_96"]["state"] == STATE_COMPLETE_VERIFIED
    assert hold["task_summary"]["b2_train_512_dev300"]["state"] == STATE_COMPLETE_VERIFIED
    assert hold["task_summary"]["r1_b_replication_300"]["state"] == STATE_COMPLETE_VERIFIED
    assert hold["task_summary"]["a1_lcev_train_eval"]["state"] == STATE_COMPLETE_VERIFIED


def test_b1_scientific_failure_never_retries_and_routes_to_a_then_c(tmp_path: Path) -> None:
    dag, policy, gate_pol = _load_frozen_specs()
    engine = OvernightDAGEngine(dag, policy, gate_pol, tmp_path / "run_b1_fail")
    hold = engine.run_all(make_offline_dry_run_executor(force_b1_fail=True))

    # B1 failed scientifically -> NEVER retried; B2 & B reserves SKIPPED_BY_GATE
    assert hold["task_summary"]["b1_probe_96"]["state"] == STATE_FAILED_SCIENTIFIC
    assert engine.state["tasks"]["b1_probe_96"]["technical_retries"] == 0
    assert hold["task_summary"]["b2_train_512_dev300"]["state"] == STATE_SKIPPED_BY_GATE
    assert hold["task_summary"]["r1_b_replication_300"]["state"] == STATE_SKIPPED_BY_GATE
    assert hold["task_summary"]["r2_b_core_ablations"]["state"] == STATE_SKIPPED_BY_GATE

    # Automatically routed to A0 -> A1 -> C0 -> C1 -> R3
    assert hold["task_summary"]["a0_dispute_gate"]["state"] == STATE_COMPLETE_VERIFIED
    assert hold["task_summary"]["a1_lcev_train_eval"]["state"] == STATE_COMPLETE_VERIFIED
    assert hold["task_summary"]["c0_mrrb_pair_and_probe_gate"]["state"] == STATE_COMPLETE_VERIFIED
    assert hold["task_summary"]["c1_mrrb_train_vs_plain_ft"]["state"] == STATE_COMPLETE_VERIFIED
    assert hold["task_summary"]["r3_matched_cost_baselines"]["state"] == STATE_COMPLETE_VERIFIED


def test_all_scientific_failures_clean_early_stop(tmp_path: Path) -> None:
    dag, policy, gate_pol = _load_frozen_specs()
    engine = OvernightDAGEngine(dag, policy, gate_pol, tmp_path / "run_all_fail")
    hold = engine.run_all(
        make_offline_dry_run_executor(force_b1_fail=True, force_a0_fail=True, force_c0_fail=True)
    )
    assert hold["task_summary"]["b1_probe_96"]["state"] == STATE_FAILED_SCIENTIFIC
    assert hold["task_summary"]["a0_dispute_gate"]["state"] == STATE_FAILED_SCIENTIFIC
    assert hold["task_summary"]["a1_lcev_train_eval"]["state"] == STATE_SKIPPED_BY_GATE
    assert hold["task_summary"]["c0_mrrb_pair_and_probe_gate"]["state"] == STATE_FAILED_SCIENTIFIC
    assert hold["task_summary"]["c1_mrrb_train_vs_plain_ft"]["state"] == STATE_SKIPPED_BY_GATE
    assert hold["elapsed_gpu_hours"] < 8.0


def test_technical_retry_budget_deferral_and_crash_resume(tmp_path: Path) -> None:
    dag, policy, gate_pol = _load_frozen_specs()
    # Transient technical failure on b0_consistency recovers cleanly on retry
    engine = OvernightDAGEngine(dag, policy, gate_pol, tmp_path / "run_retry")
    hold = engine.run_all(make_offline_dry_run_executor(inject_single_tech_failure_task="b0_consistency"))
    assert hold["task_summary"]["b0_consistency"]["state"] == STATE_COMPLETE_VERIFIED
    assert engine.state["tasks"]["b0_consistency"]["technical_retries"] == 1

    # Tight budget defers remaining tasks cleanly
    tight_policy = dict(policy)
    tight_policy["max_overnight_gpu_hours"] = 4.0
    eng_tight = OvernightDAGEngine(dag, tight_policy, gate_pol, tmp_path / "run_tight")
    hold_tight = eng_tight.run_all(make_offline_dry_run_executor())
    assert hold_tight["elapsed_gpu_hours"] <= 4.0
    assert STATE_DEFERRED_BY_BUDGET in hold_tight["task_state_counts"]

    # Crash recovery: simulate interrupted RUNNING task on disk -> reloading recovers to PENDING
    crash_dir = tmp_path / "run_crash"
    eng_c1 = OvernightDAGEngine(dag, policy, gate_pol, crash_dir)
    eng_c1.state["tasks"]["stage0_cpu"]["state"] = STATE_COMPLETE_VERIFIED
    eng_c1.state["tasks"]["b0_consistency"]["state"] = STATE_RUNNING
    eng_c1.persist()
    eng_c2 = OvernightDAGEngine(dag, policy, gate_pol, crash_dir)
    assert eng_c2.state["tasks"]["b0_consistency"]["state"] == "PENDING"


def test_v3_coexistence_lock_oom_backoff_and_gate_evaluators(tmp_path: Path) -> None:
    # V3 coexistence check when RESEARCH_HOLD is absent vs active
    hold_f = tmp_path / "RESEARCH_HOLD.json"
    gpu_lock_f = tmp_path / "gpu.lock"
    coord_before = check_v3_research_hold_and_lock(v3_hold_path=hold_f, shared_gpu_lock_path=gpu_lock_f)
    assert coord_before["safe_for_next_method_gpu"] is False

    atomic_write_json(hold_f, {"status": "HOLD_ACTIVE"})
    coord_after = check_v3_research_hold_and_lock(v3_hold_path=hold_f, shared_gpu_lock_path=gpu_lock_f)
    assert coord_after["safe_for_next_method_gpu"] is True

    # Shared GPU lock acquire & non-destructive release (file NOT deleted)
    with SharedGPULock(gpu_lock_f, owner_tag="test_next") as lk:
        assert lk.acquire_nonblocking() is True
    assert gpu_lock_f.exists()

    # OOM batch backoff reduces batch size cleanly without altering semantics
    seen_bs: list[int] = []

    def _oom_once(bs: int) -> int:
        seen_bs.append(bs)
        if bs > 2:
            raise RuntimeError("CUDA out of memory")
        return bs * 10

    res, used_bs = run_with_oom_batch_backoff(_oom_once, initial_batch_size=8)
    assert res == 20 and used_bs == 2 and seen_bs == [8, 4, 2]

    # Gate evaluator checks
    g1 = evaluate_b1_mechanism_gate(0.35, 0.20, 0.30, 0.18, 0.05, 0.85)
    assert g1["gate_passed"] is True
    g1_fail = evaluate_b1_mechanism_gate(0.10, 0.25, 0.12, 0.22, 0.15, 0.85)
    assert g1_fail["gate_passed"] is False and g1_fail["status"] == STATE_FAILED_SCIENTIFIC

    g2 = evaluate_b2_dev_promotion_gate(
        best_baseline_cider=70.0,
        seed_double_ciders={42: 71.5, 43: 71.2, 44: 71.1},
        seed_single_ciders={42: 70.4, 43: 70.3, 44: 70.2},
        placebo_cider=70.1,
        nonsupport_delta_pp=0.3,
        latency_ratio_vs_baseline=1.08,
    )
    assert g2["promoted"] is True
