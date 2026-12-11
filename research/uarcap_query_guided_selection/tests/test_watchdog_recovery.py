"""Safe simulation tests for the 2026-12-11 watchdog incident and recovery policy.

No live worker is signalled; every test uses a temp runtime root, fake /proc data and
injected clocks.  Covers the 12 required scenarios.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from uarcap_qfes.dag_orchestrator import V3DAGOrchestrator
from uarcap_qfes.watchdog import inspect_runtime_health, verify_own_worker_process
from uarcap_qfes.watchdog_recovery import (
    BACKOFF_SEC,
    build_start_command,
    decide,
    find_scheduler_pids,
    gpu_lock_is_free,
    load_state,
    record_attempt,
    record_success,
    save_state,
    verify_fixed_code,
    verify_started,
)

REPO = Path(__file__).resolve().parents[3]
PKG = Path(__file__).resolve().parents[1]


def _task(tid="prep__p2_formal_qfes_assets", state="RUNNING", est=0.9, phase="P2", samples=0):
    return {
        "task_id": tid, "state": state, "task_type": "prep_p2_assets", "phase": phase,
        "est_gpu_hours": est, "actual_gpu_hours": 0.0, "actual_cpu_hours": 0.0,
        "priority_tier": 1, "priority_rank": 500, "n_eval_samples": samples,
        "attempts": 1, "depends_on": [], "config": {}, "milestone_stage": "M4",
        "started_utc": "2026-12-11T08:03:30+00:00",
    }


def _dag(tmp: Path, tasks, verdict="IN_PROGRESS"):
    doc = {"schema": "uarcap_v3.task_dag.v1", "protocol_version": "3.0.0-frozen-20261206",
           "dag_status": verdict, "summary": {"verdict": verdict, "state_counts": {}},
           "live_capacity": {}, "tasks": tasks, "updated_utc": "2026-12-11T08:03:30+00:00"}
    p = tmp / "TASK_DAG_LIVE.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def _heartbeat(tmp: Path, epoch=1_000_000.0, task="prep__p2_formal_qfes_assets"):
    (tmp / "worker.pid").write_text("4242\n", encoding="utf-8")
    (tmp / "HEARTBEAT.json").write_text(json.dumps({
        "epoch": epoch, "pid": 4242, "task_id": task, "worker_activity": "GPU_INFERENCE_ACTIVE",
        "utc": "2026-12-11T08:03:30+00:00"}), encoding="utf-8")


def _inspect(tmp: Path, *, alive=True, verified_cmd=True, gpu_util=0.0, mem=33.0,
             now=1_003_100.0, ticks=None, args=()):
    cb = (lambda pid: "python -m uarcap_qfes.server_runner --runtime-root %s" % tmp) if verified_cmd else (lambda pid: "sleep 1")
    return inspect_runtime_health(
        dag_state_path=tmp / "TASK_DAG_LIVE.json", runtime_root=tmp,
        min_disk_free_gb=0.01,
        proc_alive_fn=lambda pid: alive, read_cmdline_fn=cb,
        gpu_util_fn=lambda: {"available": True, "gpu_util_pct": gpu_util, "mem_used_mb": mem, "mem_total_mb": 49140},
        proc_cpu_ticks_fn=(lambda pid: ticks) if ticks is not None else (lambda pid: None),
        now_epoch=now,
    )


def test_01_healthy_worker_not_intervened(tmp_path, monkeypatch):
    monkeypatch.setattr("uarcap_qfes.watchdog.utc_now_iso", lambda: "2026-12-11T09:00:00+00:00")
    _dag(tmp_path, [_task(state="RUNNING")])
    _heartbeat(tmp_path, epoch=1_003_000.0)
    rep = _inspect(tmp_path, alive=True, now=1_003_060.0)
    assert rep["health_status"] == "ACTIVE_GPU_INFERENCE"
    assert rep["recommended_action"] == "HEALTHY_NO_INTERVENTION"
    assert decide(rep, {})["action"] == "NO_ACTION"


def test_02_crashed_worker_requests_restart(tmp_path, monkeypatch):
    monkeypatch.setattr("uarcap_qfes.watchdog.utc_now_iso", lambda: "2026-12-11T09:00:00+00:00")
    _dag(tmp_path, [_task(state="RUNNING")])
    _heartbeat(tmp_path, epoch=1_000_000.0)
    rep = _inspect(tmp_path, alive=False, now=1_003_100.0)
    assert rep["health_status"] == "CRASHED_WORKER"
    assert rep["recommended_action"] == "RESTART_RUNNER_WITH_CRASH_RECOVERY"
    assert rep["orphan_running_task"] == "prep__p2_formal_qfes_assets"
    assert decide(rep, {"attempts": 0})["action"] == "ATTEMPT_RESTART"


def test_03_orphan_running_recovered_by_orchestrator(tmp_path):
    _dag(tmp_path, [_task(state="RUNNING")])
    orch = V3DAGOrchestrator(tmp_path / "TASK_DAG_LIVE.json", tmp_path / "DAG_EVENTS.jsonl")
    recovered = orch.recover_interrupted_running()
    assert recovered == ["prep__p2_formal_qfes_assets"]
    assert orch._by_id["prep__p2_formal_qfes_assets"]["state"] == "PENDING"
    assert orch._by_id["prep__p2_formal_qfes_assets"]["failure_reason"] == "RECOVERED_FROM_INTERRUPTED_RUNNING"


def test_04_completed_tasks_not_rerun(tmp_path):
    _dag(tmp_path, [_task(tid="a", state="COMPLETE_VERIFIED")], verdict="ALL_COMPLETE_VERIFIED")
    orch = V3DAGOrchestrator(tmp_path / "TASK_DAG_LIVE.json", tmp_path / "DAG_EVENTS.jsonl")
    orch.refresh_states()
    assert orch.next_ready_task() is None
    assert orch.compute_summary()["verdict"] == "ALL_COMPLETE_VERIFIED"


def test_05_gpu_lock_held_blocks_restart(tmp_path):
    lock = tmp_path / "gpu.lock"
    fcntl = pytest.importorskip("fcntl")
    fh = open(lock, "a+")
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        assert gpu_lock_is_free(lock)["free"] is False
    finally:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()
    assert gpu_lock_is_free(lock)["free"] is True


def test_06_stale_lock_and_no_scheduler_identified(tmp_path):
    pytest.importorskip("fcntl")
    assert find_scheduler_pids(tmp_path) == []
    lock = tmp_path / "gpu.lock"
    lock.write_text("")
    assert gpu_lock_is_free(lock) == {"free": True, "reason": "acquired_and_released"}


def test_07_pid_reuse_rejected(tmp_path):
    fake = lambda pid: "python -m some.other.module"
    assert verify_own_worker_process(4242, tmp_path, read_cmdline_fn=fake) is False
    real = lambda pid: f"python -m uarcap_qfes.server_runner --runtime-root {tmp_path}"
    assert verify_own_worker_process(4242, tmp_path, read_cmdline_fn=real) is True


def test_08_backoff_and_critical(tmp_path):
    state = {"attempts": 0, "next_allowed_epoch": 0.0, "critical": False}
    rep = {"recommended_action": "RESTART_RUNNER_WITH_CRASH_RECOVERY"}
    d = decide(rep, state, now_epoch=1000)
    assert d["action"] == "ATTEMPT_RESTART"
    state = record_attempt(state, now_epoch=1000, reason="test")
    assert state["next_allowed_epoch"] == 1000 + BACKOFF_SEC[0]
    assert decide(rep, state, now_epoch=1030)["action"] == "WAIT_BACKOFF"
    for i in range(1, 5):
        state = record_attempt(state, now_epoch=1000 + i * 2000, reason="test")
    assert state["attempts"] == 5 and state["critical"] is True
    assert decide(rep, state, now_epoch=99999)["action"] == "CRITICAL_NO_RETRY"
    assert record_success(state)["attempts"] == 0


def test_09_scientific_negative_not_restarted(tmp_path, monkeypatch):
    monkeypatch.setattr("uarcap_qfes.watchdog.utc_now_iso", lambda: "2026-12-11T09:00:00+00:00")
    _dag(tmp_path, [_task(tid="g", state="SCIENTIFIC_FAIL")], verdict="COMPLETE_WITH_SCIENTIFIC_OR_ASSET_BLOCKS")
    _heartbeat(tmp_path, epoch=1_000_000.0)
    rep = _inspect(tmp_path, alive=False, now=1_003_100.0)
    assert rep["recommended_action"] == "STOP_WATCHDOG_AND_ARCHIVE_FINAL_RECEIPT"
    assert decide(rep, {})["action"] == "NO_RESTART"


def test_10_all_complete_no_restart(tmp_path, monkeypatch):
    monkeypatch.setattr("uarcap_qfes.watchdog.utc_now_iso", lambda: "2026-12-11T09:00:00+00:00")
    _dag(tmp_path, [_task(tid="a", state="COMPLETE_VERIFIED")], verdict="ALL_COMPLETE_VERIFIED")
    _heartbeat(tmp_path, epoch=1_000_000.0)
    rep = _inspect(tmp_path, alive=False, now=1_003_100.0)
    assert decide(rep, {})["action"] == "NO_RESTART"


def test_11_restart_uses_verified_fixed_code():
    code = verify_fixed_code(REPO)
    assert code["ok"] is True, code
    assert code["has_fix_marker"] is True
    cmd = build_start_command("/tmp/rt", "/tmp/repo", "/tmp/py")
    assert cmd[0] == "systemd-run" and "--collect" in cmd and "--unit=uarcap-v3-worker" in cmd
    assert any("run_task_worker.sh" in x for x in cmd)
    assert "nohup" not in " ".join(cmd)
    # A tampered copy must be refused.
    tampered = REPO / "research/uarcap_query_guided_selection/src/uarcap_qfes/eval_adapter.py"
    assert verify_fixed_code(REPO, allowed_sha256=("0" * 64))["ok"] is False


def test_12_cpu_progress_guard_prevents_false_stall(tmp_path, monkeypatch):
    monkeypatch.setattr("uarcap_qfes.watchdog.utc_now_iso", lambda: "2026-12-11T09:00:00+00:00")
    _dag(tmp_path, [_task(state="RUNNING")])
    _heartbeat(tmp_path, epoch=1_000_000.0)
    # First patrol has no CPU baseline (heartbeat already past the 90-min window) -> wait.
    rep1 = _inspect(tmp_path, alive=True, now=1_006_100.0, ticks=5000)
    assert rep1["health_status"] == "CPU_BASELINE_PENDING"
    assert rep1["recommended_action"] == "WAIT_NO_INTERVENTION"
    # Second patrol: CPU advanced between patrols -> legitimate long computation.
    rep2 = _inspect(tmp_path, alive=True, now=1_006_400.0, ticks=5300)
    assert rep2["health_status"] == "ACTIVE_PROCESS_COMPUTE"
    assert rep2["recommended_action"] == "WAIT_NO_INTERVENTION"
    # Third patrol: CPU flat for > stall timeout -> a true stall can still be detected.
    rep3 = _inspect(tmp_path, alive=True, now=1_012_000.0, ticks=5300)
    assert rep3["health_status"] == "STALLED_OR_DEADLOCK"
    assert rep3["recommended_action"] == "BOUNDED_STALL_RECOVERY_OWN_WORKER"


def test_13_report_reflects_true_state(tmp_path, monkeypatch):
    monkeypatch.setattr("uarcap_qfes.watchdog.utc_now_iso", lambda: "2026-12-11T09:00:00+00:00")
    _dag(tmp_path, [_task(state="RUNNING")])
    _heartbeat(tmp_path, epoch=1_000_000.0)
    rep = _inspect(tmp_path, alive=False, now=1_003_100.0)
    assert rep["worker_alive"] is False
    assert rep["orphan_running_task"] == "prep__p2_formal_qfes_assets"
    assert rep["gpu_idle_since_utc"] == "2026-12-11T08:03:30+00:00"
    json.dumps(rep)  # serializable for a report


def test_14_verify_started_detects_dead_restart(tmp_path):
    (tmp_path / "worker.pid").write_text("999999\n")
    out = verify_started(tmp_path, heartbeat_epoch_before=0, timeout_sec=0.0,
                         sleep_fn=lambda _: None, now_fn=lambda: 0.0)
    assert out["ok"] is False
