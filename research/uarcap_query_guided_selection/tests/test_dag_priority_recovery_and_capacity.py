"""Tests for V3.0 DAG counts, Priority 0->4 ordering, 9-state isolation, crash recovery, disk guard, & 5 stress capacities."""

from __future__ import annotations

from pathlib import Path

from uarcap_qfes.atomic_io import atomic_write_json, load_json
from uarcap_qfes.constants import (
    REPO_ROOT,
    STATE_BLOCKED_BY_ASSET,
    STATE_BLOCKED_BY_DEPENDENCY,
    STATE_COMPLETE_VERIFIED,
    STATE_FAILED,
    STATE_RUNNING,
    STATE_SCIENTIFIC_FAIL,
)
from uarcap_qfes.dag_builder import build_v3_frozen_artifacts, write_all_v3_frozen_artifacts
from uarcap_qfes.dag_orchestrator import TaskOutcome, V3DAGOrchestrator
from uarcap_qfes.server_runner import V3TaskDispatcher


def test_frozen_v3_matrix_counts_and_five_stress_scenarios_exceed_120h() -> None:
    docs = build_v3_frozen_artifacts(repo_root=REPO_ROOT)
    mat = docs["FROZEN_EXPERIMENT_MATRIX.json"]
    cap = docs["GPU_BUDGET_ESTIMATE.json"]
    reuse = docs["ASSET_REUSE_MANIFEST.json"]

    # All 8 committed baseline runs must verify cleanly locally
    assert reuse["n_reusable_verified_locally"] == 8
    assert mat["counts"]["core_pool_reused_verified"] == 8
    assert mat["counts"]["core_pool_new_gpu_runs"] == 89  # P0(20) + P1(17) + P2(24) + P3(16) + P4A(12)
    assert mat["counts"]["extended_and_reserve_gpu_runs"] == 119  # P5(15)+P6(12)+P7(14)+P9(6)+P10(40)+P4B(12)+P8A(12)+P8B(8)
    assert mat["counts"]["total_formal_gpu_runs_new"] == 208

    # All 5 single-factor stress-test scenarios MUST exceed 120h without artificial padding!
    assert cap["meets_120h_capacity_under_all_5_single_stress_scenarios"] is True
    sc = cap["stress_test_scenarios_gpu_hours"]
    assert sc["S1_nominal_historical_throughput"] >= 220.0
    assert sc["S2_two_x_faster_inference"] >= 120.0
    assert sc["S3_heavy_extra_reuse_minus_16_runs"] >= 120.0
    assert sc["S4_qfes_extension_gate_fails_independent_only"] >= 120.0
    assert sc["S5_cross_dataset_and_model_assets_missing"] >= 120.0


def test_priority_ordering_scientific_fail_and_asset_block_isolation_with_backfill(tmp_path: Path) -> None:
    docs = write_all_v3_frozen_artifacts(tmp_path / "frozen", repo_root=REPO_ROOT)
    dag_path = tmp_path / "TASK_DAG_LIVE.json"
    atomic_write_json(dag_path, docs["TASK_DAG.json"])

    orch = V3DAGOrchestrator(dag_path, tmp_path / "events.jsonl", min_disk_free_gb=0.0)
    exec_order: list[str] = []

    def sim_executor(task: dict) -> TaskOutcome:
        tid = task["task_id"]
        exec_order.append(tid)
        # Simulate QFES extension gate failing scientifically AND MSVD assets missing on server
        if tid == "gate__qfes_extension_authorized":
            return TaskOutcome(status=STATE_SCIENTIFIC_FAIL, reason="SIMULATED_DEV300_NEGATIVE")
        if tid == "gate__p7_msvd_authentic_assets":
            return TaskOutcome(status=STATE_BLOCKED_BY_ASSET, reason="SIMULATED_MSVD_MISSING")
        return TaskOutcome(status=STATE_COMPLETE_VERIFIED, actual_gpu_hours=0.1)

    summary = orch.run_until_complete(sim_executor)
    assert summary["verdict"] == "COMPLETE_WITH_SCIENTIFIC_OR_ASSET_BLOCKS"
    # Priority 0 all k=7 P0 tasks must execute BEFORE any k=5/3/1 P0 task!
    p0_k7_positions = [exec_order.index(t) for t in exec_order if t.startswith("p0__") and t.endswith("__k7")]
    p0_k5_positions = [exec_order.index(t) for t in exec_order if t.startswith("p0__") and t.endswith("__k5")]
    assert p0_k7_positions and p0_k5_positions and max(p0_k7_positions) < min(p0_k5_positions)

    # Downstream P3, P6, and P7 tasks must be BLOCKED_BY_DEPENDENCY (never executed and gate never retried!)
    assert "p3__videoufo_10k__f5_qfes_joint__k7" in summary["blocked_dep_ids"]
    assert "p6__videoufo_full__f5_qfes_joint__k7" in summary["blocked_dep_ids"]
    assert "p7__msvd_orig__original__k3" in summary["blocked_dep_ids"]
    assert "p7__videoufo_full__f5_qfes_joint__k3" in summary["blocked_dep_ids"]
    assert exec_order.count("gate__qfes_extension_authorized") == 1
    assert exec_order.count("gate__p7_msvd_authentic_assets") == 1

    # Independent branches (P4A, P4B, P5, P8A, P8B, P9, P10) MUST all backfill and complete!
    assert "p10__videoufo_500k__d__k7" in exec_order
    assert "p4a__chain_b_videoufo_10k__original__k7" in exec_order
    assert "p8a__videoufo_full__high_rel_low_red__k7" in exec_order
    assert "final__v3_unified_report_and_delivery" in exec_order


def test_crash_recovery_from_running_and_disk_guard_and_mock_dispatcher(tmp_path: Path) -> None:
    docs = build_v3_frozen_artifacts(repo_root=REPO_ROOT)
    dag = docs["TASK_DAG.json"]
    # Simulate crash while stage0 was RUNNING
    dag["tasks"][0]["state"] = STATE_RUNNING
    dag_path = tmp_path / "dag_crash.json"
    atomic_write_json(dag_path, dag)

    # First test disk guard trip with impossible threshold
    orch_disk = V3DAGOrchestrator(dag_path, tmp_path / "ev_disk.jsonl", min_disk_free_gb=1e9)
    rec = orch_disk.recover_interrupted_running()
    assert rec == ["stage0__scientific_preflight"]
    s_disk = orch_disk.run_until_complete(lambda t: TaskOutcome(status=STATE_COMPLETE_VERIFIED), max_steps=5)
    assert s_disk["state_counts"][STATE_FAILED] == 1

    # Full mock_dry_run via V3TaskDispatcher executes every task cleanly end-to-end
    rt = tmp_path / "mock_rt"
    dag_ok = rt / "TASK_DAG_LIVE.json"
    atomic_write_json(dag_ok, build_v3_frozen_artifacts(repo_root=REPO_ROOT)["TASK_DAG.json"])
    orch_ok = V3DAGOrchestrator(dag_ok, rt / "events.jsonl", min_disk_free_gb=0.0)
    disp = V3TaskDispatcher(runtime_root=rt, repo_root=REPO_ROOT, mode="mock_dry_run")
    # Contract audit: verify all frozen config keys referenced by server_runner exist
    assert disp.qfes_cfg["random_seeds"]["f2a_seed"] == 2026120611
    assert disp.qfes_cfg["random_seeds"]["f2b_seed"] == 2026120629
    assert len(disp.qfes_cfg["finite_dev300_grid"]["joint_visual_weights_alpha"]) == 3
    assert "gate_4_dev300_performance" in disp.qfes_cfg["scientific_gates"]
    assert disp.xmod_cfg["p7_msvd_cross_dataset"]["databases"] == ["msvd_orig", "videoufo_full"]
    assert disp.xmod_cfg["p9_vidhalluc_factuality"]["representative_models"] == ["mistral", "qwen35_9b"]
    res = orch_ok.run_until_complete(disp.execute_task)
    assert res["verdict"] == "ALL_COMPLETE_VERIFIED"
