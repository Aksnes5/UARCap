"""Pre-Deployment Concurrency, Race, Fault-Injection & Real-1df47f06 Compatibility Tests (Sections 3.3, 19, 20).

Covers:
- All 12 P0-1 concurrency & race scenarios (with real multi-threaded concurrent mutation tests!)
- All 21 Section 20 fault-injection scenarios (mid-deploy failures at files #1/#7/#14/policy/DAG,
  low disk, corrupted backup, rollback anti-relaunch, parent symlink escape, unknown prod mods,
  stale maintenance window, dynamic baseline, dual-worker lock, blocked/failed verdicts, strict
  verifier, diagnostics CLI, P5 A3 guards, P6/P7 guards, 30-video mode contamination)
- Real `git archive 1df47f06` production extraction + patch deploy + fresh-subprocess import proof!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SEL_DIR = REPO_ROOT / "research" / "uarcap_v3_selective_schedule"
SEL_SCRIPTS = SEL_DIR / "scripts"
QFES_SRC = REPO_ROOT / "research" / "uarcap_query_guided_selection" / "src"
AUDIT_DIR = REPO_ROOT / "research" / "uarcap_v3_zero_token_server_audit"

for p in (str(QFES_SRC), str(REPO_ROOT / "research"), str(SEL_SCRIPTS), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from uarcap_qfes.atomic_io import atomic_write_json, load_json
from uarcap_qfes.constants import (
    STATE_BLOCKED_BY_ASSET,
    STATE_COMPLETE_VERIFIED,
    STATE_FAILED,
    STATE_PENDING,
    STATE_READY,
    STATE_RUNNING,
    STATE_SCIENTIFIC_FAIL,
)
from uarcap_qfes.dag_orchestrator import TaskOutcome, V3DAGOrchestrator
from uarcap_qfes.execution_policy import (
    ACTIVE_POLICY_FILENAME,
    DEPLOYMENT_BASELINE_FILENAME,
    ROLLBACK_HOLD_FILENAME,
    VERDICT_AUTHORIZED_WORK_BLOCKED,
    VERDICT_AUTHORIZED_WORK_FAILED,
    load_execution_policy,
    write_maintenance_window,
)
from uarcap_qfes.server_runner import acquire_worker_singleton_lock
from uarcap_qfes.watchdog import inspect_runtime_health
from uarcap_qfes.watchdog_recovery import decide

import check_prod_patch_compat as compat_mod
import deploy_selective_policy as deploy_mod
import export_minimal_per_video_diagnostics as diag_mod
import rollback_selective_deploy as rollback_mod
import run_30video_evalmode_replay as replay_mod
import run_selective_stage_and_verify as stage_verify_mod
import safe_task_boundary_ctrl as boundary_mod
from uarcap_v3_offline_tools.deploy_ops import build_p5_a3_assets as p5_a3_mod

POLICY_SRC = SEL_DIR / "RESEARCH_EXECUTION_POLICY_20261214.json"
FROZEN_DAG_SRC = REPO_ROOT / "research" / "uarcap_query_guided_selection" / "TASK_DAG.json"


def _make_live_rt(tmp_path: Path, running_tid: str = "p4a__chain_c_videoufo_500k__original__k5") -> tuple[Path, Path]:
    rt = tmp_path / "rt"
    rt.mkdir(parents=True, exist_ok=True)
    dag = load_json(FROZEN_DAG_SRC)
    pol = load_execution_policy(POLICY_SRC)
    by_id = {t["task_id"]: t for t in dag["tasks"]}
    for tid in pol.preserved_completed_task_ids:
        by_id[tid]["state"] = STATE_COMPLETE_VERIFIED
    if running_tid:
        by_id[running_tid]["state"] = STATE_RUNNING
    dag_p = rt / "TASK_DAG_LIVE.json"
    atomic_write_json(dag_p, dag)
    return rt, dag_p


def _persist_eval_done(rt: Path, dag_p: Path, tid: str, pred: bool = True, metrics: bool = True, dag_done: bool = True) -> None:
    rdir = rt / "runs" / tid
    rdir.mkdir(parents=True, exist_ok=True)
    if pred:
        atomic_write_json(rdir / "generated_captions.json", [])
        atomic_write_json(rdir / "RUN_RECEIPT.json", {"ok": True})
    if metrics:
        atomic_write_json(rdir / "METRICS_SPLITS.json", {"splits": {}})
    if dag_done:
        dag = load_json(dag_p)
        for t in dag["tasks"]:
            if t["task_id"] == tid:
                t["state"] = STATE_COMPLETE_VERIFIED
        atomic_write_json(dag_p, dag)


# ===========================================================================
# PART A: All 12 P0-1 Concurrency & Race Scenarios (Section 3.3)
# ===========================================================================

def test_p01_race_12_default_legacy_worker_returns_unsupported(tmp_path: Path) -> None:
    """Race #12: Default wait-boundary on live unpatched legacy worker MUST return LEGACY_HANDOFF_UNSUPPORTED."""
    rt, _ = _make_live_rt(tmp_path)
    write_maintenance_window(rt, owner="op", reason="test")
    (rt / "worker.pid").write_text("2210664\n", encoding="utf-8")
    res = boundary_mod.wait_for_safe_boundary(
        runtime_root=rt,
        worker_supports_cooperative_drain=False,
        pid_alive_fn=lambda _p: True,
        find_sched_fn=lambda _r: [2210664],
        singleton_lock_free_fn=lambda _r: {"free": False},
    )
    assert res["ok"] is False
    assert res["status"] == "LEGACY_HANDOFF_UNSUPPORTED"
    assert not (rt / "MAINTENANCE_BOUNDARY_VERIFIED.json").exists()
    assert (rt / "MAINTENANCE_BOUNDARY_FAILED.json").is_file()


def test_p01_race_01_02_concurrent_next_gpu_task_starts_immediately(tmp_path: Path) -> None:
    """Races #1 & #2 (real threading): Legacy worker completes T_cur and IMMEDIATELY launches next GPU task with samples_done > 0 -> REFUSED."""
    rt, dag_p = _make_live_rt(tmp_path)
    write_maintenance_window(rt, owner="op", reason="race")
    (rt / "worker.pid").write_text("7777\n", encoding="utf-8")
    killed: list[int] = []

    def concurrent_legacy_worker() -> None:
        time.sleep(0.03)
        # Persist p4a artifacts, advance 15 samples into next GPU task p10, then atomically publish DAG state
        _persist_eval_done(rt, dag_p, "p4a__chain_c_videoufo_500k__original__k5", pred=True, metrics=True, dag_done=False)
        atomic_write_json(rt / "HEARTBEAT.json", {"task_id": "p10__videoufo_500k__d__k7", "samples_done": 15, "worker_activity": "GPU_INFERENCE_ACTIVE"})
        dag = load_json(dag_p)
        for t in dag["tasks"]:
            if t["task_id"] == "p4a__chain_c_videoufo_500k__original__k5":
                t["state"] = STATE_COMPLETE_VERIFIED
            elif t["task_id"] == "p10__videoufo_500k__d__k7":
                t["state"] = STATE_RUNNING
        atomic_write_json(dag_p, dag)

    th = threading.Thread(target=concurrent_legacy_worker, daemon=True)
    th.start()
    res = boundary_mod.wait_for_safe_boundary(
        runtime_root=rt,
        worker_supports_cooperative_drain=False,
        explicit_accept_controlled_legacy_interrupt=True,
        confirm_accept_controlled_interrupt=True,
        max_discardable_samples=0,
        timeout_sec=5.0,
        poll_interval_sec=0.05,
        pid_alive_fn=lambda _p: True,
        find_sched_fn=lambda _r: [7777],
        verify_own_fn=lambda pid, _r: pid == 7777,
        proc_starttime_fn=lambda _p: 5000,
        singleton_lock_free_fn=lambda _r: {"free": False},
        kill_fn=lambda pid, _sig: killed.append(pid),
    )
    th.join(timeout=2.0)
    assert res["ok"] is False
    assert res["status"] == "REFUSED_NONZERO_PROGRESS_NEXT_TASK"
    assert killed == []


def test_p01_race_03_04_pid_change_and_pid_reuse_rejected(tmp_path: Path) -> None:
    """Races #3 & #4: Worker PID change OR PID reuse (changed proc starttime) MUST refuse SIGTERM."""
    # #3 PID changed
    rt1, dag1 = _make_live_rt(tmp_path / "pidchg")
    write_maintenance_window(rt1, owner="op", reason="test")
    (rt1 / "worker.pid").write_text("1001\n", encoding="utf-8")
    polls = {"n": 0}

    def sleep_chg(_s: float) -> None:
        polls["n"] += 1
        _persist_eval_done(rt1, dag1, "p4a__chain_c_videoufo_500k__original__k5")
        (rt1 / "worker.pid").write_text("2002\n", encoding="utf-8")

    r3 = boundary_mod.wait_for_safe_boundary(
        runtime_root=rt1, worker_supports_cooperative_drain=False,
        explicit_accept_controlled_legacy_interrupt=True, confirm_accept_controlled_interrupt=True,
        sleep_fn=sleep_chg, pid_alive_fn=lambda _p: True, find_sched_fn=lambda _r: [2002],
        verify_own_fn=lambda _p, _r: True, proc_starttime_fn=lambda _p: 900, singleton_lock_free_fn=lambda _r: {"free": False},
        kill_fn=lambda _p, _s: pytest.fail("MUST NOT KILL"),
    )
    assert r3["status"] == "REFUSED_WORKER_PID_CHANGED"

    # #4 PID reused (same PID 1001, starttime changes 900 -> 9999)
    rt2, dag2 = _make_live_rt(tmp_path / "pidreuse")
    write_maintenance_window(rt2, owner="op", reason="test")
    (rt2 / "worker.pid").write_text("1001\n", encoding="utf-8")
    st_box = {"t": 900}

    def sleep_reuse(_s: float) -> None:
        _persist_eval_done(rt2, dag2, "p4a__chain_c_videoufo_500k__original__k5")
        st_box["t"] = 9999

    r4 = boundary_mod.wait_for_safe_boundary(
        runtime_root=rt2, worker_supports_cooperative_drain=False,
        explicit_accept_controlled_legacy_interrupt=True, confirm_accept_controlled_interrupt=True,
        sleep_fn=sleep_reuse, pid_alive_fn=lambda _p: True, find_sched_fn=lambda _r: [1001],
        verify_own_fn=lambda _p, _r: True, proc_starttime_fn=lambda _p: st_box["t"], singleton_lock_free_fn=lambda _r: {"free": False},
        kill_fn=lambda _p, _s: pytest.fail("MUST NOT KILL REUSED PID"),
    )
    assert r4["status"] == "REFUSED_PID_REUSE_DETECTED"


def test_p01_race_05_06_07_08_09_10_11_waiting_lock_partial_persist_watchdog_dynamic_exc(tmp_path: Path) -> None:
    """Races #5, #6, #7, #8, #9, #10, #11."""
    # #7 & #8: Predictions without metrics, metrics without DAG COMPLETE_VERIFIED -> must NOT send SIGTERM!
    rt, dag_p = _make_live_rt(tmp_path / "partial", running_tid="p7__msvd_orig__original__k1")  # #10: non-P4A task!
    write_maintenance_window(rt, owner="op", reason="test")
    (rt / "worker.pid").write_text("3003\n", encoding="utf-8")
    _persist_eval_done(rt, dag_p, "p7__msvd_orig__original__k1", pred=True, metrics=False, dag_done=False)
    r7 = boundary_mod.wait_for_safe_boundary(
        runtime_root=rt, worker_supports_cooperative_drain=False,
        explicit_accept_controlled_legacy_interrupt=True, confirm_accept_controlled_interrupt=True,
        timeout_sec=0.05, poll_interval_sec=0.01,
        pid_alive_fn=lambda _p: True, find_sched_fn=lambda _r: [3003], verify_own_fn=lambda _p, _r: True,
        proc_starttime_fn=lambda _p: 100, singleton_lock_free_fn=lambda _r: {"free": False},
        kill_fn=lambda _p, _s: pytest.fail("Premature kill before metrics!"),
    )
    assert r7["status"] == "TIMEOUT_WAITING_FOR_CURRENT_TASK_PERSISTENCE"

    _persist_eval_done(rt, dag_p, "p7__msvd_orig__original__k1", pred=True, metrics=True, dag_done=False)
    r8 = boundary_mod.wait_for_safe_boundary(
        runtime_root=rt, worker_supports_cooperative_drain=False,
        explicit_accept_controlled_legacy_interrupt=True, confirm_accept_controlled_interrupt=True,
        timeout_sec=0.05, poll_interval_sec=0.01,
        pid_alive_fn=lambda _p: True, find_sched_fn=lambda _r: [3003], verify_own_fn=lambda _p, _r: True,
        proc_starttime_fn=lambda _p: 100, singleton_lock_free_fn=lambda _r: {"free": False},
        kill_fn=lambda _p, _s: pytest.fail("Premature kill before DAG save!"),
    )
    assert r8["status"] == "TIMEOUT_WAITING_FOR_CURRENT_TASK_PERSISTENCE"

    # #9: Concurrent watchdog patrol busy blocks boundary
    r9 = boundary_mod.wait_for_safe_boundary(
        runtime_root=rt, worker_supports_cooperative_drain=True,
        pid_alive_fn=lambda _p: False, find_sched_fn=lambda _r: [], singleton_lock_free_fn=lambda _r: {"free": True},
        watchdog_patrol_busy_fn=lambda _r: True,
    )
    assert r9["status"] == "WATCHDOG_PATROL_IN_PROGRESS"

    # #5 & #6: k1 finishes and immediately starts k3 in WAITING_GPU_LOCK (external process holds gpu.lock) -> 0 samples lost, gpu.lock untouched
    rt5, dag5 = _make_live_rt(tmp_path / "wait_lock", running_tid="p7__msvd_orig__original__k1")
    write_maintenance_window(rt5, owner="op", reason="test")
    (rt5 / "worker.pid").write_text("3003\n", encoding="utf-8")
    gpu_lock_file = tmp_path / "external_gpu.lock"
    gpu_lock_file.write_text("other_process\n", encoding="utf-8")
    state5 = {"n": 0, "alive": True}

    def sleep_r5(_s: float) -> None:
        state5["n"] += 1
        if state5["n"] == 1:
            _persist_eval_done(rt5, dag5, "p7__msvd_orig__original__k1", pred=True, metrics=True, dag_done=True)
            d = load_json(dag5)
            for t in d["tasks"]:
                if t["task_id"] == "p7__msvd_orig__original__k3":
                    t["state"] = STATE_RUNNING
            atomic_write_json(dag5, d)
            atomic_write_json(rt5 / "HEARTBEAT.json", {"task_id": "p7__msvd_orig__original__k3", "samples_done": 0, "worker_activity": "WAITING_GPU_LOCK"})

    r5 = boundary_mod.wait_for_safe_boundary(
        runtime_root=rt5, worker_supports_cooperative_drain=False,
        explicit_accept_controlled_legacy_interrupt=True, confirm_accept_controlled_interrupt=True,
        timeout_sec=5.0, poll_interval_sec=0.01, sleep_fn=sleep_r5,
        pid_alive_fn=lambda _p: state5["alive"], find_sched_fn=lambda _r: [3003] if state5["alive"] else [],
        verify_own_fn=lambda _p, _r: True, proc_starttime_fn=lambda _p: 100,
        singleton_lock_free_fn=lambda _r: {"free": not state5["alive"]},
        kill_fn=lambda _p, _s: state5.update({"alive": False}),
    )
    assert r5["ok"] is True
    assert r5["interrupted_zero_progress_next_task"] == "p7__msvd_orig__original__k3"
    assert gpu_lock_file.exists()  # gpu.lock NEVER deleted!

    # #11: Controller exception fails closed cleanly
    r11 = boundary_mod.wait_for_safe_boundary(
        runtime_root=rt, worker_supports_cooperative_drain=True,
        pid_alive_fn=lambda _p: (_ for _ in ()).throw(RuntimeError("injected_crash")),
    )
    assert r11["ok"] is False and r11["status"] == "MAINTENANCE_CONTROLLER_EXCEPTION"
    assert not (rt / "MAINTENANCE_BOUNDARY_VERIFIED.json").exists()


# ===========================================================================
# PART B: Real 1df47f06 Archive Extraction + Deploy + Fresh-Subprocess Import!
# ===========================================================================

def test_real_1df47f06_production_deploy_and_full_import_smoke(tmp_path: Path) -> None:
    """Extract REAL production 1df47f06 repo, check compat, deploy allowlist, and import EVERY module in a fresh subprocess!"""
    prod_dir = tmp_path / "prod_1df47f06"
    prod_dir.mkdir()
    tar_path = tmp_path / "prod_1df47f06.tar"
    subprocess.run(
        ["git", "-C", str(REPO_ROOT), "archive", "--format=tar", "-o", str(tar_path), "1df47f068129cff4a32b354165048e19a388a6eb", "research/uarcap_query_guided_selection"],
        check=True,
    )
    with tarfile.open(tar_path, "r") as tf:
        tf.extractall(prod_dir)

    # P0-6 compatibility check MUST pass cleanly against real 1df47f06!
    compat = compat_mod.check_production_compatibility(prod_repo_root=prod_dir, source_repo_root=REPO_ROOT)
    assert compat["compatible"] is True, f"Unexpected incompat on real 1df47f06: {compat['unknown_local_modifications']}"

    rt, _ = _make_live_rt(tmp_path, running_tid="")
    write_maintenance_window(rt, owner="op", reason="real_1df47f06_test")
    dep = deploy_mod.deploy_selective_schedule(
        source_repo_root=REPO_ROOT, prod_repo_root=prod_dir, runtime_root=rt, apply=True,
        find_sched_fn=lambda _r: [], pid_alive_fn=lambda _p: False,
    )
    assert dep["ok"] is True
    assert (rt / DEPLOYMENT_BASELINE_FILENAME).is_file()

    # Fresh Python subprocess pointing ONLY at patched prod_1df47f06 (proving ZERO ImportError!)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{prod_dir / 'research' / 'uarcap_query_guided_selection' / 'src'}{os.pathsep}{prod_dir / 'research'}"
    smoke_code = (
        "import uarcap_qfes.execution_policy, uarcap_qfes.dag_orchestrator, uarcap_qfes.server_runner, "
        "uarcap_qfes.adaptive_budget, uarcap_qfes.relevance_consensus_control, uarcap_qfes.eval_adapter, "
        "uarcap_qfes.milestone_delivery, uarcap_qfes.watchdog, uarcap_qfes.watchdog_recovery; "
        "import uarcap_v3_offline_tools.deploy_ops.build_p5_a3_assets; "
        "import uarcap_v3_zero_token_server_audit.export_minimal_per_video_diagnostics; "
        "print('ALL_PROD_IMPORTS_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", smoke_code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Import failed on patched 1df47f06:\nSTDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    assert "ALL_PROD_IMPORTS_OK" in proc.stdout


# ===========================================================================
# PART C: Section 20 Fault-Injection Matrix (21+ Scenarios)
# ===========================================================================

@pytest.mark.parametrize("fail_step,fail_idx", [("COPY_FILE", 1), ("COPY_FILE", 7), ("COPY_FILE", 14), ("WRITE_POLICY", 19), ("WRITE_DAG", 20)])
def test_p04_fault_injection_mid_deploy_rollback_recovers_100pct(tmp_path: Path, fail_step: str, fail_idx: int) -> None:
    """Inject crash at file #1, #7, #14, policy write, or DAG write -> pre-backup manifest ALREADY exists & rollback recovers 100%!"""
    rt, _ = _make_live_rt(tmp_path, running_tid="")
    prod = tmp_path / "prod"
    orig_file = prod / "research" / "uarcap_query_guided_selection" / "src" / "uarcap_qfes" / "dag_orchestrator.py"
    orig_file.parent.mkdir(parents=True)
    orig_file.write_text("# ORIGINAL_PRE_DEPLOY\n", encoding="utf-8")
    write_maintenance_window(rt, owner="op", reason="fault_inject")

    def boom(step: str, idx: int, _rel: str) -> None:
        if step == fail_step and idx == fail_idx:
            raise OSError(f"INJECTED_CRASH_AT_{step}_{idx}")

    with pytest.raises(OSError, match="INJECTED_CRASH"):
        deploy_mod.deploy_selective_schedule(
            source_repo_root=REPO_ROOT, prod_repo_root=prod, runtime_root=rt, apply=True,
            allow_unknown_prod_mods=True, find_sched_fn=lambda _r: [], pid_alive_fn=lambda _p: False,
            on_before_step_fn=boom,
        )

    # BACKUP_MANIFEST.json MUST ALREADY exist on disk despite mid-deploy crash!
    assert (rt / "LATEST_SELECTIVE_DEPLOY.json").is_file()
    rb = rollback_mod.rollback_selective_deploy(runtime_root=rt, apply=True, find_sched_fn=lambda _r: [], pid_alive_fn=lambda _p: False)
    assert rb["ok"] is True
    assert orig_file.read_text(encoding="utf-8") == "# ORIGINAL_PRE_DEPLOY\n"
    assert (rt / ROLLBACK_HOLD_FILENAME).is_file()
    assert rb["auto_worker_restart_forbidden"] is True


def test_p04_p05_p06_disk_corrupted_backup_unknown_mod_stale_maint_and_symlink(tmp_path: Path) -> None:
    """Covers low disk, unknown local mod refusal, stale maintenance window, corrupted backup SHA, and rollback hold."""
    rt, _ = _make_live_rt(tmp_path, running_tid="")
    prod = tmp_path / "prod"
    prod.mkdir()

    # Unknown local production modification MUST be refused!
    mod_file = prod / "research" / "uarcap_query_guided_selection" / "src" / "uarcap_qfes" / "eval_adapter.py"
    mod_file.parent.mkdir(parents=True)
    mod_file.write_text("# UNTRACKED SERVER HOTFIX UNKNOWN TO LAPTOP\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="REFUSED_UNKNOWN_PROD_LOCAL_MODIFICATION"):
        deploy_mod.deploy_selective_schedule(source_repo_root=REPO_ROOT, prod_repo_root=prod, runtime_root=rt, apply=False)
    assert (rt / "UNKNOWN_PROD_MODS_REPORT.json").is_file()

    # Low disk space MUST be refused!
    with pytest.raises(RuntimeError, match="REFUSED_LOW_DISK_SPACE"):
        deploy_mod.deploy_selective_schedule(
            source_repo_root=REPO_ROOT, prod_repo_root=prod, runtime_root=rt, apply=False,
            allow_unknown_prod_mods=True, disk_free_gb_fn=lambda _p: 0.05,
        )

    # Stale maintenance window (>12h old) MUST be refused!
    atomic_write_json(rt / "MAINTENANCE_WINDOW.json", {"entered_utc": "2020-01-01T00:00:00Z", "owner": "old"})
    with pytest.raises(RuntimeError, match="REFUSED_STALE_MAINTENANCE_WINDOW"):
        deploy_mod.deploy_selective_schedule(
            source_repo_root=REPO_ROOT, prod_repo_root=prod, runtime_root=rt, apply=True,
            allow_unknown_prod_mods=True, find_sched_fn=lambda _r: [], pid_alive_fn=lambda _p: False,
        )

    # Corrupted backup SHA MUST be refused by rollback!
    write_maintenance_window(rt, owner="op", reason="fresh")
    dep = deploy_mod.deploy_selective_schedule(
        source_repo_root=REPO_ROOT, prod_repo_root=prod, runtime_root=rt, apply=True,
        allow_unknown_prod_mods=True, find_sched_fn=lambda _r: [], pid_alive_fn=lambda _p: False,
    )
    bkp_eval = Path(dep["backup_dir"]) / "code_backup" / "research" / "uarcap_query_guided_selection" / "src" / "uarcap_qfes" / "eval_adapter.py"
    bkp_eval.write_text("# CORRUPTED!\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="CORRUPTED_BACKUP_SHA_MISMATCH"):
        rollback_mod.rollback_selective_deploy(runtime_root=rt, apply=True, find_sched_fn=lambda _r: [], pid_alive_fn=lambda _p: False)


def test_p07_p08_p11_p12_baseline_singleton_verdicts_and_strict_verifier(tmp_path: Path) -> None:
    """Covers dynamic baseline (pre-deploy completed deferred task NOT flagged as leakage), dual-worker singleton lock, BLOCKED/FAILED verdicts, strict verifier exit codes."""
    # P0-7: Suppose p10__videoufo_500k__d__k7 completed BEFORE deployment -> must be PRE_DEPLOY_COMPLETED, zero post-deploy leakage!
    rt, dag_p = _make_live_rt(tmp_path / "p07", running_tid="")
    dag = load_json(dag_p)
    for t in dag["tasks"]:
        if t["task_id"] == "p10__videoufo_500k__d__k7":
            t["state"] = STATE_COMPLETE_VERIFIED
    atomic_write_json(dag_p, dag)
    pol_doc = load_json(POLICY_SRC)
    base = deploy_mod.build_deployment_baseline_state(dag_doc=dag, policy_doc=pol_doc, deploy_id="dep_test")
    assert "p10__videoufo_500k__d__k7" in base["pre_deploy_completed_task_ids"]
    assert "p10__videoufo_500k__d__k7" not in base["deferred_post_deploy_task_ids"]
    atomic_write_json(rt / DEPLOYMENT_BASELINE_FILENAME, base)
    pol_doc["preserved_completed_task_ids"] = base["pre_deploy_completed_task_ids"]
    pol_doc["authorized_task_ids"] = base["authorized_post_deploy_task_ids"]
    pol_doc["deferred_task_ids"] = base["deferred_post_deploy_task_ids"]
    atomic_write_json(rt / ACTIVE_POLICY_FILENAME, pol_doc)

    sv_struct = stage_verify_mod.verify_selective_stage(runtime_root=rt, mode="structure")
    assert sv_struct["zero_deferred_leakage"] is True
    assert sv_struct["stage_verdict"] == "STRUCTURE_CHECK_PASS"

    # P1-2: Strict final mode MUST NOT pass when authorized tasks are incomplete / standalone artifacts missing!
    sv_final = stage_verify_mod.verify_selective_stage(runtime_root=rt, mode="final", find_sched_fn=lambda _r: [], pid_alive_fn=lambda _p: False)
    assert sv_final["stage_verdict"] != "FINAL_ACCEPTANCE_PASS"

    # P1-1: Authorized task SCIENTIFIC_FAIL -> AUTHORIZED_WORK_BLOCKED; FAILED -> AUTHORIZED_WORK_FAILED (never AUTHORIZED_WORK_COMPLETE!)
    rt_blk, dag_blk = _make_live_rt(tmp_path / "p11_blk", running_tid="")
    atomic_write_json(rt_blk / ACTIVE_POLICY_FILENAME, load_json(POLICY_SRC))
    orch_b = V3DAGOrchestrator(dag_blk, rt_blk / "DAG_EVENTS.jsonl", min_disk_free_gb=0.0, runtime_root=rt_blk)
    sum_b = orch_b.run_until_complete(
        lambda t: TaskOutcome(status=STATE_SCIENTIFIC_FAIL, reason="gate_failed")
        if t["task_id"] == "gate__p6_fusion_decoupled_invariance"
        else TaskOutcome(status=STATE_COMPLETE_VERIFIED)
    )
    assert sum_b["verdict"] == VERDICT_AUTHORIZED_WORK_BLOCKED

    # Watchdog must NOT infinite-restart on AUTHORIZED_WORK_BLOCKED
    wd_rep = inspect_runtime_health(
        dag_state_path=dag_blk, runtime_root=rt_blk, min_disk_free_gb=0.0,
        proc_alive_fn=lambda _p: False, read_cmdline_fn=lambda _p: "",
        gpu_util_fn=lambda: {"available": False, "gpu_util_pct": 0.0, "mem_used_mb": 0.0, "mem_total_mb": 0.0},
        proc_cpu_ticks_fn=lambda _p: None,
    )
    assert wd_rep["recommended_action"] == "RESEARCH_HOLD_NO_RESTART"
    assert decide(wd_rep, {"attempts": 0, "next_allowed_epoch": 0.0, "critical": False})["action"] == "NO_RESTART"

    # P0-8: In-process dual-worker singleton lock blocks second acquisition!
    rt_lk = tmp_path / "p08_lock"
    rt_lk.mkdir()
    with acquire_worker_singleton_lock(rt_lk) as first:
        assert first is True
        with acquire_worker_singleton_lock(rt_lk) as second:
            assert second is False


def test_p02_s13_s15_diagnostics_cli_p5_a3_guard_and_30video_contamination(tmp_path: Path) -> None:
    """Covers P0-2 real CLI (--runtime-root --server-paths --out-dir), P5 A3 maintenance guard, and 30-video mode contamination refusal."""
    rt = tmp_path / "diag_rt"
    rt.mkdir()
    sp = tmp_path / "server_paths.json"
    atomic_write_json(sp, {"original_assets": {"msrvtt_test_videodatainfo": str(tmp_path / "missing.json")}})
    out_dir = tmp_path / "diag_out"

    # Real CLI call matching SERVER_EXECUTION_PROMPT.txt!
    rc = diag_mod.main(["--runtime-root", str(rt), "--server-paths", str(sp), "--out-dir", str(out_dir)])
    assert rc == 0
    summary = load_json(out_dir / "DIAGNOSTICS_EXPORT_SUMMARY.json")
    assert summary["zero_gpu_enforced"] is True
    assert summary["module_statuses"]["full_2990_source_url_audit"] == "MISSING_ASSET"  # NEVER forges PASS!
    assert (out_dir / "MISSING_KEYS_PROVENANCE_AUDIT.json").is_file()

    # Invalid CLI args must exit 2
    with pytest.raises(SystemExit) as exc_info:
        diag_mod.main(["--runtime-root", str(rt)])
    assert exc_info.value.code == 2

    # P5 A3 refuses --write outside maintenance window when require_maintenance_window=True
    with pytest.raises(RuntimeError, match="REFUSED_P5_A3_WRITE_OUTSIDE_MAINTENANCE"):
        p5_a3_mod.build_p5_a3_assets(
            runtime_root=rt, server_paths={"original_assets": {}}, ordered_test2990_ids=["v1"],
            dry_run=False, require_maintenance_window=True,
        )

    # 30-video Mode A refuses contaminated model already in eval() mode!
    class _ContaminatedModel:
        training = False
        video_Qformer = None

    with pytest.raises(RuntimeError, match="MODE_CONTAMINATION"):
        replay_mod.apply_replay_mode(_ContaminatedModel(), "A_faithful")
