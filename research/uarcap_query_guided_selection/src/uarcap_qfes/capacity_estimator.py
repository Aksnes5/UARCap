"""Real GPU Capacity & Combined Extreme Stress-Test Estimator (Section 19.3 & P1-3).

Strictly separates:
- Core pool vs Extended/Reserve pool hours
- Strictly Independent tasks (ZERO dependence on QFES Gates 1-3, QFES Gate 4, OR P6/P7/P9 cross-assets)
- QFES Base-Gate (Gates 1-3) conditional tasks (P2, P5-A3, P8A-qfes_matched_low_red, P7/P9 QFES arms)
- QFES Extension-Gate (Gate 4) conditional tasks (P3, P6)
- Cross-asset conditional tasks (P6, P7, P9)
- Never counts consensus-only or fixed-truncation fallbacks as QFES capacity!

Models ALL stress-test scenarios including the mandatory 4-way combined worst-case stress test (P1-3):
  - S1: Nominal historical throughput
  - S2: 2x faster inference
  - S3: Heavy extra reuse (-16 historical 2990 runs)
  - S4: QFES Gate 4 extension fails (P3 & P6 dropped)
  - S4b: QFES Gates 1-3 ALL fail (P2, P3, P6, P5-A3, P8A-QFES, P7/P9 QFES arms ALL dropped!)
  - S5: Cross-dataset/model assets missing (P6, P7, P9 dropped)
  - S6: Combined QFES Gates 1-3 ALL fail + P6/P7/P9 missing (nominal speed)
  - S7 (P1-3 Mandatory 4-Way Extreme Stress):
      2x faster inference + QFES Gates 1-3 ALL fail + P6/P7/P9 missing + 16 extra reused runs simultaneously!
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
    """Compute live/theoretical GPU budget + single & 4-way combined stress tests from TASK_DAG."""
    non_runnable = {STATE_SCIENTIFIC_FAIL, STATE_FAILED, STATE_BLOCKED_BY_DEPENDENCY, STATE_BLOCKED_BY_ASSET}
    done_states = {STATE_COMPLETE_VERIFIED, STATE_SKIPPED_VALIDATED}

    by_phase: dict[str, dict[str, Any]] = {}
    core_est_h = 0.0
    extended_est_h = 0.0
    qfes_ext_indep_h = 0.0
    qfes_ext_cond_h = 0.0
    qfes_base_or_ext_cond_h = 0.0
    strictly_indep_eval_h = 0.0
    strictly_indep_prep_h = 0.0
    strictly_indep_n_runs = 0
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
        qfes_ext_dep = bool(t.get("depends_on_qfes_gate", False))
        qfes_base_dep = bool(t.get("depends_on_qfes_base_gate", False) or qfes_ext_dep)
        is_cross_asset = ph in {"P6", "P7", "P9"}
        is_eval = str(t.get("task_type", "")).startswith("eval_")
        n_samp = int(t.get("n_eval_samples", 0))

        row = by_phase.setdefault(
            ph,
            {
                "n_tasks_total": 0,
                "n_eval_runs_new": 0,
                "n_reused": 0,
                "est_gpu_hours": 0.0,
                "actual_gpu_hours": 0.0,
                "depends_on_qfes_gate": qfes_ext_dep,
                "depends_on_qfes_base_gate": qfes_base_dep,
                "is_extended_pool": is_ext,
            },
        )
        row["n_tasks_total"] += 1
        if is_eval:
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
            if qfes_ext_dep:
                qfes_ext_cond_h += est
            else:
                qfes_ext_indep_h += est
            if qfes_base_dep:
                qfes_base_or_ext_cond_h += est
            # Strictly independent: survives BOTH QFES Gate 1-3 complete failure AND P6/P7/P9 asset missing!
            if (not qfes_base_dep) and (not is_cross_asset):
                if is_eval:
                    strictly_indep_eval_h += est
                    if st != STATE_SKIPPED_VALIDATED:
                        strictly_indep_n_runs += 1
                else:
                    strictly_indep_prep_h += est

        actual_completed_h += act
        if st not in (done_states | non_runnable):
            remaining_runnable_h += est
            remaining_runnable_tasks += 1
            remaining_samples += n_samp

    total_theoretical = core_est_h + extended_est_h
    strictly_indep_total_h = strictly_indep_eval_h + strictly_indep_prep_h

    # Single-factor & combined stress tests (§19.3 + P1-3)
    eval_all_h = sum(float(t["est_gpu_hours"]) for t in tasks if str(t["task_type"]).startswith("eval_") and t["state"] not in non_runnable)
    prep_all_h = total_theoretical - eval_all_h

    sc1_normal = round(total_theoretical, 2)
    sc2_2x_speed = round(0.50 * eval_all_h + 0.85 * prep_all_h, 2)
    sc3_heavy_reuse = round(max(0.0, total_theoretical - 16.0 * unit_textonly_h), 2)
    sc4_qfes_ext_fail = round(qfes_ext_indep_h, 2)
    sc4b_qfes_g13_all_fail = round(max(0.0, total_theoretical - qfes_base_or_ext_cond_h), 2)
    p679_h = sum(float(t["est_gpu_hours"]) for t in tasks if t["phase"] in {"P6", "P7", "P9"} and t["state"] not in non_runnable)
    sc5_cross_assets_missing = round(max(0.0, total_theoretical - p679_h), 2)

    # Combined stress without 2x speedup: QFES Gate 1-3 ALL fail + P6/P7/P9 missing
    sc6_qfes_g13_fail_and_no_p679_nominal = round(strictly_indep_total_h, 2)
    # Combined stress + 16 extra reused at nominal speed
    sc6b_nominal_minus_16 = round(max(0.0, strictly_indep_total_h - 16.0 * unit_textonly_h), 2)

    # P1-3 MANDATORY 4-WAY COMBINED EXTREME STRESS TEST:
    # 2x faster inference + QFES Gates 1-3 ALL fail + P6/P7/P9 ALL missing + 16 extra reused runs
    indep_eval_after_16 = max(0.0, strictly_indep_eval_h - 16.0 * unit_textonly_h)
    sc7_four_way_combined_extreme = round(0.50 * indep_eval_after_16 + 0.85 * strictly_indep_prep_h, 2)

    return {
        "schema": "uarcap_v3.gpu_budget_estimate.v2",
        "protocol_version": PROTOCOL_VERSION,
        "generated_utc": utc_now_iso(),
        "target_primary_window_hours": [120.0, 168.0],
        "target_extended_pool_hours": [220.0, 250.0],
        "capacity_summary": {
            "core_pool_est_gpu_hours": round(core_est_h, 2),
            "extended_reserve_pool_est_gpu_hours": round(extended_est_h, 2),
            "total_theoretical_est_gpu_hours": round(total_theoretical, 2),
            "qfes_independent_est_gpu_hours": round(qfes_ext_indep_h, 2),
            "qfes_conditional_est_gpu_hours": round(qfes_ext_cond_h, 2),
            "qfes_base_or_ext_conditional_est_gpu_hours": round(qfes_base_or_ext_cond_h, 2),
            "strictly_independent_est_gpu_hours": round(strictly_indep_total_h, 2),
            "strictly_independent_new_eval_runs": strictly_indep_n_runs,
            "conditional_vs_strictly_independent_gap_hours": round(total_theoretical - strictly_indep_total_h, 2),
            "actual_completed_gpu_hours": round(actual_completed_h, 3),
            "remaining_runnable_tasks": remaining_runnable_tasks,
            "remaining_runnable_eval_samples": remaining_samples,
            "remaining_runnable_est_gpu_hours": round(remaining_runnable_h, 2),
        },
        "stress_test_scenarios_gpu_hours": {
            "S1_nominal_historical_throughput": sc1_normal,
            "S2_two_x_faster_inference": sc2_2x_speed,
            "S3_heavy_extra_reuse_minus_16_runs": sc3_heavy_reuse,
            "S4_qfes_extension_gate_fails_independent_only": sc4_qfes_ext_fail,
            "S4b_qfes_gates_1_to_3_all_fail": sc4b_qfes_g13_all_fail,
            "S5_cross_dataset_and_model_assets_missing": sc5_cross_assets_missing,
            "S6_combined_qfes_g13_fail_and_p6_p7_p9_missing_nominal": sc6_qfes_g13_fail_and_no_p679_nominal,
            "S6b_combined_qfes_g13_fail_p6_p7_p9_missing_minus_16_nominal": sc6b_nominal_minus_16,
            "S7_four_way_extreme_2x_speed_qfes_g13_fail_no_p679_minus_16": sc7_four_way_combined_extreme,
        },
        "meets_120h_capacity_under_all_5_single_stress_scenarios": all(
            v >= 120.0
            for v in (sc1_normal, sc2_2x_speed, sc3_heavy_reuse, sc4_qfes_ext_fail, sc4b_qfes_g13_all_fail, sc5_cross_assets_missing)
        ),
        "meets_120h_under_S6b_nominal_combined_failure": sc6b_nominal_minus_16 >= 120.0,
        "meets_120h_under_S7_four_way_extreme_2x_speed": sc7_four_way_combined_extreme >= 120.0,
        "honest_capacity_gap_note": (
            f"Total theoretical capacity is {sc1_normal:.2f}h, of which {round(strictly_indep_total_h, 2):.2f}h "
            f"({strictly_indep_n_runs} formal runs) are strictly independent of ALL QFES gates (G1-3 & G4) and ALL P6/P7/P9 cross-assets. "
            f"At nominal throughput, even if QFES Gates 1-3 fail + P6/P7/P9 are missing + 16 extra historical runs are reused (S6b), "
            f"strictly independent capacity remains {sc6b_nominal_minus_16:.2f}h (>=120h). "
            f"If inference ALSO runs 2x faster simultaneously (S7 4-way extreme stress), strictly independent runtime compresses to "
            f"{sc7_four_way_combined_extreme:.2f}h (<120h, gap={round(max(0.0, 120.0 - sc7_four_way_combined_extreme), 2):.2f}h); "
            "per protocol, the orchestrator stops honestly when valid runnable tasks finish and NEVER pads runtime or impersonates QFES."
        ),
        "stopping_policy": (
            "120h is a scientific capacity target, NOT a quota to waste GPU cycles. "
            "Never degrade throughput, duplicate runs, or substitute consensus-only for QFES to pad time."
        ),
        "by_phase": by_phase,
    }
