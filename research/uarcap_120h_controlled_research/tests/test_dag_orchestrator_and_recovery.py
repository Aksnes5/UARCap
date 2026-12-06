"""Tests for DAG matrix counts, dependency failure isolation, crash recovery, shard promotion, & reserves."""

from __future__ import annotations

import json
from pathlib import Path

from uarcap_120h.atomic_io import append_jsonl_fsync, atomic_write_json, load_json
from uarcap_120h.constants import (
    CONFIGS_DIR,
    REPO_ROOT,
    STATE_BLOCKED_BY_DEPENDENCY,
    STATE_COMPLETE_VERIFIED,
    STATE_FAILED,
    STATE_RUNNING,
    STATE_SKIPPED_VALIDATED,
)
from uarcap_120h.dag_builder import build_frozen_matrix_and_dag
from uarcap_120h.dag_orchestrator import DAGOrchestrator, TaskExecOutcome
from uarcap_120h.eval_adapter import merge_and_verify_shards


def test_frozen_matrix_and_dag_exact_counts() -> None:
    matrix, dag, budget = build_frozen_matrix_and_dag(REPO_ROOT, CONFIGS_DIR)
    c = matrix["counts"]
    assert c["p0_total"] == 28
    assert c["p0_reused_verified"] == 8
    assert c["p0_new_gpu_runs"] == 20
    assert c["p1_new_d_cf_runs"] == 56
    assert c["p1_zero_retrieval_runs"] == 1
    assert c["p2_formal_runs"] == 20
    assert c["p3_independent_chain_runs"] == 24
    assert c["main_pool_new_gpu_eval_runs"] == 121
    assert c["reserve_a_runs"] == 24
    assert c["reserve_b_runs"] == 12
    assert budget["main_pool_breakdown"]["total_main_est_gpu_hours"] >= 160.0

    # Verify strict P0 k=7 priority ahead of k=5, k=3, k=1
    by_id = {t["task_id"]: t for t in dag["tasks"]}
    assert by_id["p0__videoufo_10k__original__k7"]["priority"] < by_id["p0__videoufo_10k__original__k5"]["priority"]
    assert by_id["p1__videoufo_full__d__k7"]["priority"] < by_id["p1__msrvtt_orig__d__k7"]["priority"]
    assert by_id["p1__msrvtt_orig__d__k7"]["priority"] < by_id["p1__videoufo_500k__d__k7"]["priority"]
    # Verify all 8 reused tasks initialized as SKIPPED_VALIDATED
    assert by_id["p0__msrvtt_orig__original__k7"]["state"] == STATE_SKIPPED_VALIDATED
    assert by_id["p0__videoufo_full__original__k7"]["state"] == STATE_SKIPPED_VALIDATED


def test_dag_dependency_isolation_and_no_deceptive_done(tmp_path: Path) -> None:
    _, dag, _ = build_frozen_matrix_and_dag(REPO_ROOT, CONFIGS_DIR)
    dag_path = tmp_path / "TASK_DAG.json"
    atomic_write_json(dag_path, dag)

    orch = DAGOrchestrator(
        dag_state_path=dag_path,
        event_log_path=tmp_path / "events.jsonl",
        min_disk_free_gb=0.0,
        target_min_gpu_hours=120.0,
        disk_check_path=tmp_path,
    )
    executed_ids: list[str] = []

    def sim_executor(task: dict) -> TaskExecOutcome:
        tid = task["task_id"]
        executed_ids.append(tid)
        # Simulate missing MSR-VTT raw Top-20 -> scientific block ONLY on msrvtt_orig D/CF
        if tid == "prep__rerank_msrvtt_orig_d_cf":
            return TaskExecOutcome(status=STATE_BLOCKED_BY_DEPENDENCY, retryable=False, reason="MSRVTT_RAW_TOP20_MISSING")
        return TaskExecOutcome(status=STATE_COMPLETE_VERIFIED, actual_gpu_hours=1.4 if task["task_type"] == "eval_2990" else 0.1)

    summary = orch.run_until_complete(sim_executor)
    # Independent external tasks MUST still execute and succeed!
    assert "p1__videoufo_full__d__k7" in executed_ids
    assert "p2__videoufo_full__f5_joint_span__k7" in executed_ids
    assert "p3__chain_b_videoufo_10k__original__k7" in executed_ids
    # Downstream msrvtt_orig D/CF tasks MUST be BLOCKED_BY_DEPENDENCY and NEVER executed
    assert "p1__msrvtt_orig__d__k7" not in executed_ids
    assert "p1__msrvtt_orig__d__k7" in summary["blocked_task_ids"]
    # Terminal verdict MUST NOT falsely claim ALL_COMPLETE_VERIFIED
    assert summary["verdict"] == "COMPLETE_WITH_DEPENDENCY_BLOCKS"
    # Reused 8 tasks MUST NEVER be re-executed (duplicate compute detection!)
    assert "p0__msrvtt_orig__original__k7" not in executed_ids
    assert "p0__videoufo_full__original__k7" not in executed_ids
    # Because actual GPU hours > 120h, Reserve pool must NOT activate
    assert summary["reserve_pool_activated"] is False


def test_dag_retries_crash_recovery_and_reserve_activation(tmp_path: Path) -> None:
    _, dag, _ = build_frozen_matrix_and_dag(REPO_ROOT, CONFIGS_DIR)
    # Simulate an interrupted RUNNING task on crash restart
    for t in dag["tasks"]:
        if t["task_id"] == "stage0__scientific_preflight":
            t["state"] = STATE_RUNNING
    dag_path = tmp_path / "TASK_DAG.json"
    atomic_write_json(dag_path, dag)

    orch = DAGOrchestrator(
        dag_state_path=dag_path,
        event_log_path=tmp_path / "events.jsonl",
        min_disk_free_gb=0.0,
        target_min_gpu_hours=120.0,
        disk_check_path=tmp_path,
    )
    seen_counts: dict[str, int] = {}

    def fast_executor_with_transient_oom(task: dict) -> TaskExecOutcome:
        tid = task["task_id"]
        seen_counts[tid] = seen_counts.get(tid, 0) + 1
        # First attempt of p0__videoufo_10k__original__k7 fails transiently (OOM), 2nd succeeds
        if tid == "p0__videoufo_10k__original__k7" and seen_counts[tid] == 1:
            return TaskExecOutcome(status=STATE_FAILED, retryable=True, reason="TRANSIENT_CUDA_OOM")
        # Simulate fast server (0.5h per task -> main pool ~60h < 120h -> MUST activate P4 reserves!)
        return TaskExecOutcome(status=STATE_COMPLETE_VERIFIED, actual_gpu_hours=0.5 if task["task_type"] == "eval_2990" else 0.05)

    summary = orch.run_until_complete(fast_executor_with_transient_oom)
    assert seen_counts["stage0__scientific_preflight"] == 1  # Recovered cleanly from RUNNING
    assert seen_counts["p0__videoufo_10k__original__k7"] == 2  # Retried once and succeeded
    assert summary["reserve_pool_activated"] is True
    assert "reserve_a__chain_d_videoufo_10k__original__k7" in seen_counts
    assert "reserve_b__videoufo_100k__f5_joint_span__k7" in seen_counts
    assert summary["verdict"] == "ALL_COMPLETE_VERIFIED"


def test_sharded_checkpoint_never_promotes_partial_or_corrupt_shards(tmp_path: Path) -> None:
    expected = {"v1", "v2", "v3"}
    shard_file = tmp_path / "predictions_shards.jsonl"
    out_final = tmp_path / "generated_captions.json"

    # Write only 2 of 3 records plus a corrupted truncated trailing JSON line
    append_jsonl_fsync(shard_file, {"image_name": "v1", "captions": ["c1"], "prediction": "p1"})
    append_jsonl_fsync(shard_file, {"image_name": "v2", "captions": ["c2"], "prediction": "p2"})
    with open(shard_file, "a", encoding="utf-8") as f:
        f.write("{truncated_json_from_power_loss\n")

    res_partial = merge_and_verify_shards(shard_file, expected_ids=expected, out_final_json=out_final)
    assert res_partial["promoted"] is False
    assert not out_final.exists()

    # Now append final valid record -> promotion succeeds atomically
    append_jsonl_fsync(shard_file, {"image_name": "v3", "captions": ["c3"], "prediction": "p3"})
    res_full = merge_and_verify_shards(shard_file, expected_ids=expected, out_final_json=out_final)
    assert res_full["promoted"] is True
    assert out_final.exists()
    assert len(load_json(out_final)) == 3


def test_dag_disk_guard_and_permanent_failure_verdict(tmp_path: Path) -> None:
    _, dag, _ = build_frozen_matrix_and_dag(REPO_ROOT, CONFIGS_DIR)
    dag_path = tmp_path / "TASK_DAG.json"
    atomic_write_json(dag_path, dag)

    orch = DAGOrchestrator(
        dag_state_path=dag_path,
        event_log_path=tmp_path / "events.jsonl",
        min_disk_free_gb=1e9,  # Guaranteed below threshold to test disk guard deterministically
        target_min_gpu_hours=120.0,
        disk_check_path=tmp_path,
    )
    summary = orch.run_until_complete(lambda t: TaskExecOutcome(status=STATE_COMPLETE_VERIFIED))
    assert summary["verdict"] == "PARTIAL_COMPLETE_WITH_FAILURES"
    assert "stage0__scientific_preflight" in summary["failed_task_ids"]
    # Downstream tasks depending on preflight are strictly marked BLOCKED_BY_DEPENDENCY
    assert "prep__retrieval_main_6scales_fixed" in summary["blocked_task_ids"]

