"""Real GPU Capacity & Five Stress-Test Scenario Estimator (Section 19.3).

Strictly distinguishes:
- Core pool vs Extended/Reserve pool hours
- QFES-independent guaranteed task capacity vs QFES-gate-conditional task capacity
- Completed actual GPU hours vs remaining runnable GPU hours
- Excludes tasks blocked by scientific gate failure or missing server assets from guaranteed capacity
- Models all 5 required stress-test scenarios:
  1. Nominal historical throughput (1.375h / 2990 text-only run)
  2. 2x inference throughput speedup (0.6875h / 2990 run)
  3. Heavy historical reuse (e.g., 16 additional P0/P1 runs already found valid on server)
  4. QFES fails extension gate (P3 & P6 QFES-conditional runs blocked)
  5. Cross-dataset/model assets missing (P6, P7, P9 blocked)
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .atomic_io import utc_now_iso
from .constants import (
    PROTOCOL_VERSION,
    STATE_BLOCKED_BY_ASSET,
    STATE_BLOCKED_BY_DEPENDENCY,
    STATE_COMPLETE_VERIFIED,
    STATE_FAILED,
    STATE_SCIENTIFIC_FAIL,
    STATE_SKIPPED_VALIDATED,
)


def estimate_gpu_capacity(
    tasks: Sequence[Mapping[str, Any]],
    unit_textonly_h: float = 1.375,
) -> dict[str, Any]:
    """Compute live and theoretical GPU budget + 5 mandatory stress-test scenarios from TASK_DAG."""
    non_runnable = {STATE_SCIENTIFIC_FAIL, STATE_FAILED, STATE_BLOCKED_BY_DEPENDENCY, STATE_BLOCKED_BY_ASSET}
    done_states = {STATE_COMPLETE_VERIFIED, STATE_SKIPPED_VALIDATED}

    by_phase: dict[str, dict[str, Any]] = {}
    core_est_h = 0.0
    extended_est_h = 0.0
    independent_est_h = 0.0
    qfes_conditional_est_h = 0.0
    actual_completed_h = 0.0
    remaining_runnable_h = 0.0
    remaining_runnable_tasks = 0
    remaining_samples = 0

    for t in tasks:
        ph = str(t["phase"])
        est = float(t.get("est_gpu_hours", 0.0))
        act = float(t.get("actual_gpu_hours", 0.0))
        st = str(t.get("state"))
        is_ext = bool(t.get("is_extended_pool", False))
        qfes_dep = bool(t.get("depends_on_qfes_gate", False))
        n_samp = int(t.get("n_eval_samples", 0))

        row = by_phase.setdefault(
            ph,
            {
                "n_tasks_total": 0,
                "n_eval_runs_new": 0,
                "n_reused": 0,
                "est_gpu_hours": 0.0,
                "actual_gpu_hours": 0.0,
                "depends_on_qfes_gate": qfes_dep,
                "is_extended_pool": is_ext,
            },
        )
        row["n_tasks_total"] += 1
        if t.get("task_type") in {"eval_2990", "eval_fusion_2990", "eval_msvd_670", "eval_vidhalluc"}:
            if st == STATE_SKIPPED_VALIDATED:
                row["n_reused"] += 1
            else:
                row["n_eval_runs_new"] += 1
        row["est_gpu_hours"] = round(row["est_gpu_hours"] + est, 3)
        row["actual_gpu_hours"] = round(row["actual_gpu_hours"] + act, 3)

        if st not in non_runnable:
            if is_ext:
                extended_est_h += est
            else:
                core_est_h += est
            if qfes_dep:
                qfes_conditional_est_h += est
            else:
                independent_est_h += est

        actual_completed_h += act
        if st not in (done_states | non_runnable):
            remaining_runnable_h += est
            remaining_runnable_tasks += 1
            remaining_samples += n_samp

    total_theoretical = core_est_h + extended_est_h

    # Five mandatory stress-test scenarios (§19.3)
    # 1) Normal historical throughput
    sc1_normal = round(total_theoretical, 2)
    # 2) ~2x faster GPU inference throughput (eval tasks halved, prep stays ~80%)
    eval_h = sum(float(t["est_gpu_hours"]) for t in tasks if t["task_type"].startswith("eval_") and t["state"] not in non_runnable)
    prep_h = total_theoretical - eval_h
    sc2_2x_speed = round(0.50 * eval_h + 0.85 * prep_h, 2)
    # 3) Heavy reuse (assume 16 extra P0/P1 2990 tasks already completed on server)
    sc3_heavy_reuse = round(max(0.0, total_theoretical - 16.0 * unit_textonly_h), 2)
    # 4) QFES fails extension gate (all QFES-conditional tasks excluded; only independent pool runs)
    sc4_qfes_gate_fail = round(independent_est_h, 2)
    # 5) Cross-dataset/model assets missing (P6, P7, P9 blocked)
    p679_h = sum(float(t["est_gpu_hours"]) for t in tasks if t["phase"] in {"P6", "P7", "P9"} and t["state"] not in non_runnable)
    sc5_cross_assets_missing = round(max(0.0, total_theoretical - p679_h), 2)
    # Combined worst-case stress: QFES fails AND P6/P7/P9 missing
    p679_indep_h = sum(
        float(t["est_gpu_hours"])
        for t in tasks
        if t["phase"] in {"P6", "P7", "P9"} and not t.get("depends_on_qfes_gate", False) and t["state"] not in non_runnable
    )
    sc6_combined_worst = round(max(0.0, independent_est_h - p679_indep_h), 2)

    return {
        "schema": "uarcap_v3.gpu_budget_estimate.v1",
        "protocol_version": PROTOCOL_VERSION,
        "generated_utc": utc_now_iso(),
        "target_primary_window_hours": [120.0, 168.0],
        "target_extended_pool_hours": [220.0, 250.0],
        "capacity_summary": {
            "core_pool_est_gpu_hours": round(core_est_h, 2),
            "extended_reserve_pool_est_gpu_hours": round(extended_est_h, 2),
            "total_theoretical_est_gpu_hours": round(total_theoretical, 2),
            "qfes_independent_est_gpu_hours": round(independent_est_h, 2),
            "qfes_conditional_est_gpu_hours": round(qfes_conditional_est_h, 2),
            "actual_completed_gpu_hours": round(actual_completed_h, 3),
            "remaining_runnable_tasks": remaining_runnable_tasks,
            "remaining_runnable_eval_samples": remaining_samples,
            "remaining_runnable_est_gpu_hours": round(remaining_runnable_h, 2),
        },
        "stress_test_scenarios_gpu_hours": {
            "S1_nominal_historical_throughput": sc1_normal,
            "S2_two_x_faster_inference": sc2_2x_speed,
            "S3_heavy_extra_reuse_minus_16_runs": sc3_heavy_reuse,
            "S4_qfes_extension_gate_fails_independent_only": sc4_qfes_gate_fail,
            "S5_cross_dataset_and_model_assets_missing": sc5_cross_assets_missing,
            "S6_combined_qfes_fail_and_p6_p7_p9_missing": sc6_combined_worst,
        },
        "meets_120h_capacity_under_all_5_single_stress_scenarios": all(
            v >= 120.0 for v in (sc1_normal, sc2_2x_speed, sc3_heavy_reuse, sc4_qfes_gate_fail, sc5_cross_assets_missing)
        ),
        "stopping_policy": (
            "120h is a scientific capacity target, NOT a quota to waste GPU cycles. "
            "Never degrade throughput or duplicate runs to pad time; stop cleanly once all scientifically valid runnable tasks finish."
        ),
        "by_phase": by_phase,
    }
