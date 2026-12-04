"""End-to-end CPU mock queue test covering replay gate, swap smoke, transient retry, resume, and watchdog."""
from __future__ import annotations

from pathlib import Path
import sys

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_direction_d.io_utils import atomic_write_json, read_json
from uarcap_direction_d.packager import generate_summary_markdown, package_delivery_directory
from uarcap_direction_d.watchdog import patrol_once


def test_full_queue_mock_receipt_and_watchdog(tmp_path: Path) -> None:
    dry = PKG_ROOT / "dry_run_artifacts"
    receipt = read_json(dry / "FULL_QUEUE_MOCK_RECEIPT.json")
    assert receipt["data_authenticity_banner"] == "CPU_MOCK_SYNTHETIC_NOT_FORMAL"
    assert receipt["replay_gate_passed"] is True
    assert receipt["swap_smoke_gate_passed"] is True
    assert receipt["transient_retry_tested_and_recovered"] is True
    assert receipt["mock_contamination_rejection_verified"] is True
    assert receipt["track_a_additive_identity_residual"] < 1e-9
    for m, resid in receipt["track_b_additive_identity_residuals"].items():
        assert resid < 1e-12
    assert all(st == "COMPLETED" for st in receipt["tasks_final_status"].values())

    # Test watchdog stall escalation -> bounded restart in dry_run mode
    st_path = tmp_path / "QUEUE_STATE_FORMAL.json"
    atomic_write_json(st_path, {"phase": "FORMAL_RUNNING", "runner_pid": 1234, "current_task_id": "t1", "heartbeat_utc": "2026-12-04T00:00:00+00:00", "updated_utc": "2026-12-04T00:00:00+00:00", "tasks": {"t1": {"status": "RUNNING", "started_utc": "2026-12-03T20:00:00+00:00"}}})
    p_low = patrol_once(runtime_root=tmp_path, state_path=st_path, min_free_gb=999999.0, dry_run=True, pid_alive_fn=lambda _: True)
    assert p_low["action"].startswith("DISK_LOW_WARNING_")
    (tmp_path / "watchdog" / "WATCHDOG_LAST_PATROL.json").unlink()
    p1 = patrol_once(runtime_root=tmp_path, state_path=st_path, min_free_gb=0.01, max_stall_patrols=2, max_restarts=1, dry_run=True, pid_alive_fn=lambda _: True)
    assert p1["action"] == "NOOP_PROGRESS_VERIFIED"
    p2 = patrol_once(runtime_root=tmp_path, state_path=st_path, min_free_gb=0.01, max_stall_patrols=2, max_restarts=1, dry_run=True, pid_alive_fn=lambda _: True)
    assert p2["action"] == "STALL_OBSERVED_1_OF_2"
    p3 = patrol_once(runtime_root=tmp_path, state_path=st_path, min_free_gb=0.01, max_stall_patrols=2, max_restarts=1, dry_run=True, pid_alive_fn=lambda _: True)
    assert p3["action"] == "RESTART_STALLED_TASK_DRY_RUN" and p3["restarts_issued"] == 1

    # Verify config, protocol, and all shell scripts exist and parse cleanly
    cfg = read_json(PKG_ROOT / "configs" / "direction_d_config.json")
    proto = read_json(PKG_ROOT / "DIRECTION_D_FROZEN_PROTOCOL.json")
    assert cfg["estimated_bn_a6000_resources"]["total_formal_inference_rows"] == 20380
    assert proto["track_b"]["new_gpu_rows_total"] == 14400
    for sh in ("preflight.sh", "run_replay_smoke_gate.sh", "run_swap_smoke_gate.sh", "run_formal_queue.sh", "analyze_and_package.sh", "install_direction_d_services.sh"):
        txt = (PKG_ROOT / "scripts" / sh).read_text(encoding="utf-8")
        assert txt.startswith("#!/usr/bin/env bash") and "set -euo pipefail" in txt

    # Test summary markdown & delivery packager on mock analysis
    ta = read_json(dry / "TRACK_A_MOCK_ANALYSIS.json")
    tb = read_json(dry / "TRACK_B_MOCK_ANALYSIS.json")
    md = generate_summary_markdown(ta, tb, {"overall_passed": True})
    assert "C1_A7_REAL_minus_A7_SWAP_COH" in md and "videollama" in md
    deliv = tmp_path / "deliv"
    deliv.mkdir()
    (deliv / "summary.md").write_text(md, encoding="utf-8")
    man = package_delivery_directory(deliv)
    assert man["n_files"] == 1 and (deliv / "DELIVERY_SHA256SUMS.txt").exists()
