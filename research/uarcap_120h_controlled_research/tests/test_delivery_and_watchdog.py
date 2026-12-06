"""Tests for 30-min Watchdog health classification, milestone delivery packaging, and upload safety."""

from __future__ import annotations

from pathlib import Path

import pytest

from uarcap_120h.constants import STATE_RUNNING
from uarcap_120h.milestone_delivery import audit_delivery_directory_safety, package_milestone_delivery
from uarcap_120h.watchdog import classify_runtime_health


def _mock_dag(verdict: str = "IN_PROGRESS", active_type: str = "eval_2990") -> dict:
    return {
        "dag_status": verdict,
        "summary": {"verdict": verdict, "actual_gpu_hours_total": 12.5, "state_counts": {"RUNNING": 1}},
        "tasks": [{"task_id": "t1", "task_type": active_type, "state": STATE_RUNNING}] if verdict == "IN_PROGRESS" else [],
    }


def test_watchdog_distinguishes_legitimate_compute_from_crashes_and_deadlocks() -> None:
    # 1) Active GPU inference -> NOOP
    h_gpu = classify_runtime_health(
        dag_state=_mock_dag(),
        orchestrator_alive=True,
        worker_alive=True,
        gpu_util_pct=92.0,
        gpu_mem_mb=24000.0,
        gpu_lock_held_by_other=False,
        active_log_age_sec=900.0,
        active_log_tail="processed=1200",
        free_disk_gb=250.0,
    )
    assert h_gpu["healthy"] is True
    assert h_gpu["phase_class"] == "ACTIVE_GPU_INFERENCE"

    # 2) Waiting on shared gpu.lock -> NOOP (do NOT kill!)
    h_lock = classify_runtime_health(
        dag_state=_mock_dag(),
        orchestrator_alive=True,
        worker_alive=False,
        gpu_util_pct=100.0,
        gpu_mem_mb=42000.0,
        gpu_lock_held_by_other=True,
        active_log_age_sec=1200.0,
        active_log_tail="",
        free_disk_gb=250.0,
    )
    assert h_lock["healthy"] is True
    assert h_lock["phase_class"] == "WAITING_GPU_LOCK"

    # 3) Legitimate CPU rerank stage -> NOOP
    h_cpu = classify_runtime_health(
        dag_state=_mock_dag(active_type="prep_rerank"),
        orchestrator_alive=True,
        worker_alive=True,
        gpu_util_pct=0.0,
        gpu_mem_mb=10.0,
        gpu_lock_held_by_other=False,
        active_log_age_sec=1800.0,
        active_log_tail="rerank 1500/2990",
        free_disk_gb=250.0,
    )
    assert h_cpu["healthy"] is True
    assert h_cpu["phase_class"] == "CPU_PREPROCESS"

    # 4) OOM signature -> restart
    h_oom = classify_runtime_health(
        dag_state=_mock_dag(),
        orchestrator_alive=False,
        worker_alive=False,
        gpu_util_pct=0.0,
        gpu_mem_mb=0.0,
        gpu_lock_held_by_other=False,
        active_log_age_sec=30.0,
        active_log_tail="RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB",
        free_disk_gb=250.0,
    )
    assert h_oom["healthy"] is False
    assert h_oom["phase_class"] == "OOM_DETECTED"

    # 5) Suspected deadlock (worker alive, 0% GPU, stale log > 2400s)
    h_dead = classify_runtime_health(
        dag_state=_mock_dag(),
        orchestrator_alive=True,
        worker_alive=True,
        gpu_util_pct=0.0,
        gpu_mem_mb=500.0,
        gpu_lock_held_by_other=False,
        active_log_age_sec=3000.0,
        active_log_tail="stuck",
        free_disk_gb=250.0,
    )
    assert h_dead["healthy"] is False
    assert h_dead["phase_class"] == "SUSPECTED_DEADLOCK"

    # 6) Low disk alert
    h_disk = classify_runtime_health(
        dag_state=_mock_dag(),
        orchestrator_alive=True,
        worker_alive=True,
        gpu_util_pct=80.0,
        gpu_mem_mb=20000.0,
        gpu_lock_held_by_other=False,
        active_log_age_sec=10.0,
        active_log_tail="",
        free_disk_gb=12.0,
    )
    assert h_disk["healthy"] is False
    assert h_disk["phase_class"] == "DISK_LOW_ALERT"


def test_milestone_delivery_packaging_and_prohibited_upload_guard(tmp_path: Path) -> None:
    receipt_f = tmp_path / "RUN_RECEIPT.json"
    receipt_f.write_text('{"task_id": "t1"}', encoding="utf-8")

    results = {
        "test2690": {
            "p0__msrvtt_orig__original__k7": {"CIDEr": 70.79, "Bleu_4": 49.85, "METEOR": 32.35, "ROUGE_L": 66.49},
            "p0__videoufo_10k__original__k7": {"CIDEr": 69.10, "Bleu_4": 48.50, "METEOR": 32.10, "ROUGE_L": 65.80},
            "p0__videoufo_full__original__k7": {"CIDEr": 68.52, "Bleu_4": 47.68, "METEOR": 32.36, "ROUGE_L": 65.38},
        },
        "test2990": {},
        "dev300": {},
    }
    deliv = package_milestone_delivery(
        stage_name="M1_P0_K7_CURVE",
        dag_state=_mock_dag("ALL_COMPLETE_VERIFIED"),
        results_table_by_split=results,
        stats_report={"status": "OK"},
        diagnostics_report={"status": "OK"},
        receipt_paths=[receipt_f],
        delivery_root=tmp_path / "delivery",
    )
    stage_dir = Path(deliv["stage_dir"])
    assert (stage_dir / "RESULTS_TABLE.json").exists()
    assert (stage_dir / "SHA256SUMS.txt").exists()
    assert (stage_dir / "STAGE_SUMMARY.md").exists()
    assert (stage_dir / "figures" / "fig_rq1_scaling.png").exists()
    assert deliv["safety_audit"]["safe"] is True

    # Inject a prohibited model weight file and confirm safety audit catches it
    (stage_dir / "leaked_model.pt").write_bytes(b"weights")
    audit_bad = audit_delivery_directory_safety(stage_dir)
    assert audit_bad["safe"] is False
    assert any("leaked_model.pt" in v for v in audit_bad["violations"])
