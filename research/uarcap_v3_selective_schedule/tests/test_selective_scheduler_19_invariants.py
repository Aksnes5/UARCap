"""Comprehensive 19-Invariant Offline Regression Suite for UARCap V3 Selective Contraction (Section 14).

Tests every mandatory control flow #1-#19 against the REAL 249-task frozen DAG and
REAL 2026-12-14 selective execution policy (`RESEARCH_EXECUTION_POLICY_20261214.json`),
honestly distinguishing CPU-verified logic vs Linux-kernel/CUDA items that require
on-server verification.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SEL_DIR = REPO_ROOT / "research" / "uarcap_v3_selective_schedule"
SEL_SCRIPTS = SEL_DIR / "scripts"
QFES_SRC = REPO_ROOT / "research" / "uarcap_query_guided_selection" / "src"

for p in (str(QFES_SRC), str(REPO_ROOT / "research"), str(SEL_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from uarcap_qfes.atomic_io import atomic_write_json, load_json
from uarcap_qfes.constants import (
    STATE_BLOCKED_BY_ASSET,
    STATE_BLOCKED_BY_DEPENDENCY,
    STATE_COMPLETE_VERIFIED,
    STATE_FAILED,
    STATE_PENDING,
    STATE_READY,
    STATE_RUNNING,
)
from uarcap_qfes.dag_orchestrator import TaskOutcome, V3DAGOrchestrator
from uarcap_qfes.execution_policy import (
    ACTIVE_POLICY_FILENAME,
    VERDICT_AUTHORIZED_WORK_COMPLETE,
    VERDICT_DRAINED_FOR_MAINTENANCE,
    authorize_phase_resume,
    load_execution_policy,
    read_drain_reached,
    read_research_hold,
    write_drain_request,
    write_maintenance_window,
)
from uarcap_qfes.milestone_delivery import audit_delivery_directory_safety
from uarcap_qfes.watchdog import inspect_runtime_health
from uarcap_qfes.watchdog_recovery import decide

import deploy_selective_policy as deploy_mod
import generate_p7_original6_partial_report as p7_rep_mod
import preflight_selective_prod as preflight_mod
import rollback_selective_deploy as rollback_mod
import run_30video_evalmode_replay as replay_mod
import run_selective_stage_and_verify as stage_verify_mod
import safe_task_boundary_ctrl as boundary_mod
import verify_p5_conf8_eligibility as conf8_mod


POLICY_SRC = SEL_DIR / "RESEARCH_EXECUTION_POLICY_20261214.json"
FROZEN_DAG_SRC = REPO_ROOT / "research" / "uarcap_query_guided_selection" / "TASK_DAG.json"


def _build_realistic_live_dag_at_40d0be6(tmp_path: Path) -> tuple[Path, Path]:
    """Construct a realistic 249-task TASK_DAG_LIVE.json matching live server snapshot 40d0be6."""
    rt = tmp_path / "runtime"
    rt.mkdir(parents=True, exist_ok=True)
    dag = load_json(FROZEN_DAG_SRC)
    policy = load_execution_policy(POLICY_SRC)

    by_id = {t["task_id"]: t for t in dag["tasks"]}
    for tid in policy.preserved_completed_task_ids:
        by_id[tid]["state"] = STATE_COMPLETE_VERIFIED

    # Replicate exact 40d0be6 live states
    by_id["p4a__chain_c_videoufo_500k__original__k5"]["state"] = STATE_RUNNING
    for tid in ("milestone__M4_P2_QFES_FREEZE", "milestone__M5_P2_QFES_CORE_24", "milestone__M6_P3_QFES_SCALES", "gate__p6_fusion_decoupled_invariance"):
        by_id[tid]["state"] = STATE_FAILED
    for tid in ("p5__msrvtt_orig__a3_joint_qfes_adaptive", "p5__videoufo_100k__a3_joint_qfes_adaptive", "p5__videoufo_full__a3_joint_qfes_adaptive"):
        by_id[tid]["state"] = STATE_BLOCKED_BY_ASSET
    by_id["milestone__M7_P5_ADAPTIVE_15"]["state"] = STATE_BLOCKED_BY_DEPENDENCY
    for tid, t in by_id.items():
        if t["phase"] == "P6" and tid != "gate__p6_fusion_decoupled_invariance":
            t["state"] = STATE_BLOCKED_BY_DEPENDENCY
    by_id["milestone__M8_P6_FUSION_12"]["state"] = STATE_BLOCKED_BY_DEPENDENCY

    dag_path = rt / "TASK_DAG_LIVE.json"
    atomic_write_json(dag_path, dag)
    return rt, dag_path


def _install_policy(rt: Path) -> Path:
    dst = rt / ACTIVE_POLICY_FILENAME
    dst.write_bytes(POLICY_SRC.read_bytes())
    return dst


def _simulate_requeues_as_deployed(dag_path: Path) -> None:
    dag = load_json(dag_path)
    for t in dag["tasks"]:
        tid = t["task_id"]
        if tid in deploy_mod.AUTHORIZED_REQUEUE_TASKS:
            t["state"] = STATE_PENDING
            t["failure_reason"] = None
            t["blocked_reason"] = None
    atomic_write_json(dag_path, dag)


def test_01_03_04_05_06_07_08_full_249_dag_selective_execution_and_hold(tmp_path: Path) -> None:
    """Covers Invariants #1, #3, #4, #5, #6, #7, #8, #10 on the REAL 249-task DAG."""
    rt, dag_path = _build_realistic_live_dag_at_40d0be6(tmp_path)
    _install_policy(rt)
    _simulate_requeues_as_deployed(dag_path)
    policy = load_execution_policy(POLICY_SRC)

    executed: list[str] = []

    def fake_exec(task: dict[str, Any]) -> TaskOutcome:
        executed.append(str(task["task_id"]))
        return TaskOutcome(status=STATE_COMPLETE_VERIFIED, actual_gpu_hours=0.01)

    orch = V3DAGOrchestrator(dag_path, rt / "DAG_EVENTS.jsonl", min_disk_free_gb=0.0, runtime_root=rt)
    summary = orch.run_until_complete(fake_exec)

    # #1: ZERO of the 122 completed historical tasks were re-run
    assert set(executed).isdisjoint(policy.preserved_completed_task_ids)

    # #3, #4, #5, #6, #7, #8: Executed set equals EXACTLY the 17 authorized remaining tasks!
    assert set(executed) == set(policy.authorized_task_ids), f"Diff: {set(executed) ^ set(policy.authorized_task_ids)}"
    assert len(executed) == 17

    # #5: P6 gate ran & passed, yet NONE of the 12 P6 formal evals or M8 ran!
    assert "gate__p6_fusion_decoupled_invariance" in executed
    assert not any(tid.startswith("p6__") for tid in executed)
    assert "milestone__M8_P6_FUSION_12" not in executed

    # #6 & #10: P7 ran ONLY gate + 6 Original; NONE of 8 QFES/F2A or M10 ran!
    p7_ran = {tid for tid in executed if tid.startswith("p7__")}
    assert p7_ran == set(p7_rep_mod.AUTHORIZED_P7_ORIGINAL_6)
    assert "milestone__M10_P7_MSVD_14" not in executed

    # #7 & #8: NONE of P10 (40 READY), P4B (14), P8A (13), P8B (9), P9 (7), FINAL ran!
    for forbidden_prefix in ("p10__", "p4b__", "prep__p4b__", "p8a__", "prep__p8a", "p8b__", "prep__p8b", "p9__", "gate__p9", "final__"):
        assert not any(tid.startswith(forbidden_prefix) for tid in executed), f"Leakage: {forbidden_prefix}"

    # Deferred tasks were NEVER mutated to COMPLETE_VERIFIED or FAILED!
    dag_after = load_json(dag_path)
    by_id = {t["task_id"]: t for t in dag_after["tasks"]}
    assert len(by_id) == 249
    for tid in policy.deferred_task_ids:
        assert by_id[tid]["state"] in {STATE_PENDING, STATE_READY, STATE_BLOCKED_BY_DEPENDENCY}, (
            f"Deferred task {tid} unexpectedly became {by_id[tid]['state']}"
        )

    # Verdict is AUTHORIZED_WORK_COMPLETE and RESEARCH_HOLD.json was written automatically
    assert summary["verdict"] == VERDICT_AUTHORIZED_WORK_COMPLETE
    hold = read_research_hold(rt)
    assert hold is not None
    assert hold["hold_state"] == "RESEARCH_HOLD"
    assert hold["auto_resume_on_reboot"] is False


def test_02_running_task_completes_cleanly_before_drain_and_legacy_handoff(tmp_path: Path) -> None:
    """Covers Invariant #2: cooperative drain finishes current task AND legacy boundary refuses premature SIGTERM."""
    rt, dag_path = _build_realistic_live_dag_at_40d0be6(tmp_path)
    _install_policy(rt)
    _simulate_requeues_as_deployed(dag_path)

    executed: list[str] = []

    def exec_and_request_drain(task: dict[str, Any]) -> TaskOutcome:
        executed.append(str(task["task_id"]))
        # Request drain mid-task; current task MUST finish, then orchestrator MUST stop before next task!
        write_drain_request(rt, owner="test", reason="boundary_check")
        return TaskOutcome(status=STATE_COMPLETE_VERIFIED)

    orch = V3DAGOrchestrator(dag_path, rt / "DAG_EVENTS.jsonl", min_disk_free_gb=0.0, runtime_root=rt)
    summary = orch.run_until_complete(exec_and_request_drain)
    assert len(executed) == 1
    assert summary["verdict"] == VERDICT_DRAINED_FOR_MAINTENANCE
    reached = read_drain_reached(rt)
    assert reached is not None and reached["last_completed_task_id"] == executed[0]

    # Legacy worker handoff refuses if MAINTENANCE_WINDOW not set
    rt2, dag2 = _build_realistic_live_dag_at_40d0be6(tmp_path / "legacy")
    res_no_maint = boundary_mod.wait_for_safe_boundary(
        runtime_root=rt2,
        worker_supports_cooperative_drain=False,
        explicit_accept_controlled_legacy_interrupt=True,
        confirm_accept_controlled_interrupt=True,
        timeout_sec=1.0,
    )
    assert res_no_maint["ok"] is False
    assert res_no_maint["status"] == "REFUSED_MAINTENANCE_WINDOW_NOT_ACTIVE"

    # Legacy worker handoff waits while active task is RUNNING, then sends SIGTERM ONLY after task fully persisted
    write_maintenance_window(rt2, owner="test", reason="handoff")
    (rt2 / "worker.pid").write_text("99999\n", encoding="utf-8")
    killed: list[tuple[int, int]] = []
    tick = {"n": 0, "alive": True}

    def fake_sleep(_s: float) -> None:
        tick["n"] += 1
        if tick["n"] == 1:
            d = load_json(dag2)
            for t in d["tasks"]:
                if t["task_id"] == "p4a__chain_c_videoufo_500k__original__k5":
                    t["state"] = STATE_COMPLETE_VERIFIED
            atomic_write_json(dag2, d)
            rdir = rt2 / "runs" / "p4a__chain_c_videoufo_500k__original__k5"
            rdir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(rdir / "generated_captions.json", [])
            atomic_write_json(rdir / "RUN_RECEIPT.json", {"ok": True})
            atomic_write_json(rdir / "METRICS_SPLITS.json", {"splits": {}})
        elif killed:
            tick["alive"] = False

    def fake_kill(pid: int, sig: int) -> None:
        killed.append((pid, sig))

    res_ok = boundary_mod.wait_for_safe_boundary(
        runtime_root=rt2,
        worker_supports_cooperative_drain=False,
        explicit_accept_controlled_legacy_interrupt=True,
        confirm_accept_controlled_interrupt=True,
        timeout_sec=60.0,
        poll_interval_sec=0.01,
        sleep_fn=fake_sleep,
        pid_alive_fn=lambda _p: tick["alive"],
        find_sched_fn=lambda _rt: [99999] if tick["alive"] else [],
        verify_own_fn=lambda pid, _rt: pid == 99999,
        proc_starttime_fn=lambda _p: 123456,
        singleton_lock_free_fn=lambda _rt: {"free": not tick["alive"]},
        kill_fn=fake_kill,
    )
    assert res_ok["ok"] is True
    assert len(killed) == 1 and killed[0][0] == 99999
    assert (rt2 / "MAINTENANCE_BOUNDARY_VERIFIED.json").is_file()


def test_04_p5_conf8_requires_dev300_fixed_k(tmp_path: Path) -> None:
    """Covers Section 4.2 CONF8 guard: refuses completion when dev300 fixed-k is missing."""
    rt = tmp_path / "rt_conf8"
    rt.mkdir()
    res_missing = conf8_mod.verify_p5_conf8_eligibility(rt)
    assert res_missing["conf8_all_databases_eligible"] is False
    assert res_missing["status"] == "CONF8_BLOCKED_MISSING_REQUIRED_ASSETS"

    # Populate all 3 A3 test2690 + all 4 fixed-k dev300 scores -> eligible
    for db in conf8_mod.P5_DATABASES:
        p = rt / "runs" / f"p5__{db}__a3_joint_qfes_adaptive"
        p.mkdir(parents=True)
        atomic_write_json(p / "METRICS_SPLITS.json", {"splits": {"test2690": {"CIDEr_x100": 71.2}}})
        for k in (1, 3, 5, 7):
            pk = rt / "runs" / f"p0__{db}__original__k{k}"
            pk.mkdir(parents=True)
            atomic_write_json(pk / "METRICS_SPLITS.json", {"splits": {"dev300": {"CIDEr_x100": 65.0 + (2.0 if k == 5 else 0.0)}}})
    res_ok = conf8_mod.verify_p5_conf8_eligibility(rt)
    assert res_ok["conf8_all_databases_eligible"] is True
    assert res_ok["databases"]["videoufo_full"]["dev300_selected_strongest_fixed_k"] == "k5"


def test_09_m4_m5_m6_zero_gpu_safety_audit_passes(tmp_path: Path) -> None:
    """Covers Invariant #9: M4/M5/M6 delivery safety audit passes with frozen *token* paths while still blocking real secrets."""
    stage_dir = tmp_path / "M6_P3_QFES_SCALES"
    for db in ("msrvtt_orig", "videoufo_100k", "videoufo_full"):
        d = stage_dir / "run_summaries" / f"p5__{db}__fixed_mean_token_matched_ctrl"
        d.mkdir(parents=True)
        atomic_write_json(d / "RUN_RECEIPT.json", {"ok": True})
        atomic_write_json(d / "METRICS_SPLITS.json", {"splits": {}})
    audit_ok = audit_delivery_directory_safety(stage_dir)
    assert audit_ok["safe"] is True

    # Real secret token file inside same dir MUST still be rejected!
    (stage_dir / "run_summaries" / "p5__msrvtt_orig__fixed_mean_token_matched_ctrl" / "api_token.txt").write_text("x")
    audit_bad = audit_delivery_directory_safety(stage_dir)
    assert audit_bad["safe"] is False


def test_10_p7_partial_report_never_forges_m10_complete(tmp_path: Path) -> None:
    """Covers Invariant #10: P7 partial 6-Original report marks M10 DEFERRED and refuses forged M10 COMPLETE."""
    rt, dag_path = _build_realistic_live_dag_at_40d0be6(tmp_path)
    dag = load_json(dag_path)
    for t in dag["tasks"]:
        if t["task_id"] in p7_rep_mod.AUTHORIZED_P7_ORIGINAL_6:
            t["state"] = STATE_COMPLETE_VERIFIED
            rdir = rt / "runs" / t["task_id"]
            rdir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(rdir / "RUN_RECEIPT.json", {"ok": True})
            atomic_write_json(rdir / "METRICS_SPLITS.json", {"splits": {"test670": {"n_queries": 670, "CIDEr_x100": 95.5, "Bleu_4": 0.45, "METEOR": 0.35, "ROUGE_L": 0.68}}})
    atomic_write_json(dag_path, dag)

    rep = p7_rep_mod.generate_p7_original6_partial_report(runtime_root=rt)
    assert rep["all_6_authorized_complete"] is True
    assert rep["m10_full_14_status"] == "DEFERRED_NOT_COMPLETE"
    assert (rt / "reports" / "MSVD_EXTERNAL_VAL_ISOLATION_POLICY.json").is_file()

    # Forged M10 COMPLETE_VERIFIED must raise RuntimeError!
    for t in dag["tasks"]:
        if t["task_id"] == "milestone__M10_P7_MSVD_14":
            t["state"] = STATE_COMPLETE_VERIFIED
    atomic_write_json(dag_path, dag)
    with pytest.raises(RuntimeError, match="INTEGRITY_VIOLATION"):
        p7_rep_mod.generate_p7_original6_partial_report(runtime_root=rt)


def test_11_watchdog_recognizes_maintenance_and_research_hold_without_restart(tmp_path: Path) -> None:
    """Covers Invariant #11: Watchdog NEVER restarts or trips CRITICAL during MAINTENANCE_HOLD or RESEARCH_HOLD."""
    rt, dag_path = _build_realistic_live_dag_at_40d0be6(tmp_path)
    (rt / "worker.pid").write_text("55555\n", encoding="utf-8")

    # 1. Maintenance hold with dead worker -> MAINTENANCE_HOLD_NO_INTERVENTION -> NO_RESTART, critical=False
    write_maintenance_window(rt, owner="op", reason="deploy")
    rep_m = inspect_runtime_health(
        dag_state_path=dag_path, runtime_root=rt, min_disk_free_gb=0.0,
        proc_alive_fn=lambda _p: False, read_cmdline_fn=lambda _p: "",
        gpu_util_fn=lambda: {"available": True, "gpu_util_pct": 0.0, "mem_used_mb": 0.0, "mem_total_mb": 49140.0},
        proc_cpu_ticks_fn=lambda _p: None,
    )
    dec_m = decide(rep_m, {"attempts": 0, "next_allowed_epoch": 0.0, "critical": False})
    assert rep_m["health_status"] == "MAINTENANCE_HOLD"
    assert rep_m["recommended_action"] == "MAINTENANCE_HOLD_NO_INTERVENTION"
    assert dec_m["action"] == "NO_RESTART" and dec_m["critical"] is False

    # 2. Clear maintenance, enter RESEARCH_HOLD -> RESEARCH_HOLD_NO_RESTART -> NO_RESTART, critical=False
    (rt / "MAINTENANCE_WINDOW.json").unlink()
    atomic_write_json(rt / "RESEARCH_HOLD.json", {"hold_state": "RESEARCH_HOLD", "policy_id": "test"})
    rep_h = inspect_runtime_health(
        dag_state_path=dag_path, runtime_root=rt, min_disk_free_gb=0.0,
        proc_alive_fn=lambda _p: False, read_cmdline_fn=lambda _p: "",
        gpu_util_fn=lambda: {"available": True, "gpu_util_pct": 0.0, "mem_used_mb": 0.0, "mem_total_mb": 49140.0},
        proc_cpu_ticks_fn=lambda _p: None,
    )
    dec_h = decide(rep_h, {"attempts": 0, "next_allowed_epoch": 0.0, "critical": False})
    assert rep_h["health_status"] == "AUTHORIZED_RESEARCH_HOLD"
    assert rep_h["recommended_action"] == "RESEARCH_HOLD_NO_RESTART"
    assert dec_h["action"] == "NO_RESTART" and dec_h["critical"] is False
    assert (rt / "RESEARCH_HOLD_WATCHDOG_RECEIPT.json").is_file()


def test_12_13_14_worker_restart_reboot_persistence_and_explicit_phase_resume(tmp_path: Path) -> None:
    """Covers Invariants #12, #13, #14: restart & reboot obey policy/RESEARCH_HOLD; explicit resume releases ONLY chosen phase."""
    from uarcap_qfes import server_runner

    rt, dag_path = _build_realistic_live_dag_at_40d0be6(tmp_path)
    _install_policy(rt)
    _simulate_requeues_as_deployed(dag_path)

    # First run completes all 17 authorized tasks and enters RESEARCH_HOLD
    orch1 = V3DAGOrchestrator(dag_path, rt / "DAG_EVENTS.jsonl", min_disk_free_gb=0.0, runtime_root=rt)
    orch1.run_until_complete(lambda _t: TaskOutcome(status=STATE_COMPLETE_VERIFIED))
    assert read_research_hold(rt) is not None

    # #12 & #13: Simulate Worker restart & OS reboot (fresh orchestrator + server_runner.main with NO --policy-file arg!)
    rc = server_runner.main(["--runtime-root", str(rt), "--repo-root", str(REPO_ROOT), "--mode", "mock_dry_run", "--min-disk-free-gb", "0"])
    assert rc == 0
    hb = load_json(rt / "HEARTBEAT.json")
    assert hb["worker_activity"] == "RESEARCH_HOLD"

    orch_reboot = V3DAGOrchestrator(dag_path, rt / "DAG_EVENTS.jsonl", min_disk_free_gb=0.0, runtime_root=rt)
    assert orch_reboot.next_ready_task() is None

    # #14: Operator explicitly authorizes ONLY P4B -> clears hold and runs ONLY P4B (14 tasks), while P10 remains held!
    res = authorize_phase_resume(
        runtime_root=rt,
        dag_state_path=dag_path,
        phases=["P4B"],
        operator="user",
        reason="authorized_p4b_only",
        dry_run=False,
    )
    assert res["changed"] is True
    assert len(res["newly_authorized_task_ids"]) == 14
    assert read_research_hold(rt) is None

    ran_after_resume: list[str] = []
    orch2 = V3DAGOrchestrator(dag_path, rt / "DAG_EVENTS.jsonl", min_disk_free_gb=0.0, runtime_root=rt)
    sum2 = orch2.run_until_complete(lambda t: (ran_after_resume.append(t["task_id"]), TaskOutcome(status=STATE_COMPLETE_VERIFIED))[1])
    assert len(ran_after_resume) == 14
    assert all("p4b__" in tid for tid in ran_after_resume)
    assert not any(tid.startswith("p10__") for tid in ran_after_resume)
    assert sum2["verdict"] == VERDICT_AUTHORIZED_WORK_COMPLETE
    assert read_research_hold(rt) is not None


def test_15_16_17_18_deploy_singleton_symlink_preservation_and_progress_preserving_rollback(tmp_path: Path) -> None:
    """Covers Invariants #15, #16, #17, #18: singleton refusal, symlink/config preservation, safe rollback preserving post-deploy progress."""
    rt, dag_path = _build_realistic_live_dag_at_40d0be6(tmp_path)
    prod = tmp_path / "prod_repo"
    prod.mkdir()

    # Pre-existing prod files & sacred config that MUST NOT be overwritten
    sacred_cfg = prod / "research" / "uarcap_query_guided_selection" / "configs" / "server_paths.json"
    sacred_cfg.parent.mkdir(parents=True)
    sacred_cfg.write_text('{"local_prod_custom": true}\n', encoding="utf-8")

    old_orch = prod / "research" / "uarcap_query_guided_selection" / "src" / "uarcap_qfes" / "dag_orchestrator.py"
    old_orch.parent.mkdir(parents=True)
    old_orch.write_text("# OLD PROD ORCHESTRATOR\n", encoding="utf-8")

    # Dry-run succeeds read-only (allow_unknown_prod_mods=True here because synthetic stub old_orch is not a real git commit)
    plan = deploy_mod.deploy_selective_schedule(
        source_repo_root=REPO_ROOT, prod_repo_root=prod, runtime_root=rt, apply=False, allow_unknown_prod_mods=True
    )
    assert plan["mode"] == "DRY_RUN_READ_ONLY"
    assert len(plan["planned_dag_requeues"]) == 8  # M4, M5, M6, gate P6, 3 P5-A3, M7

    # #17: Apply refused without maintenance window
    with pytest.raises(RuntimeError, match="MAINTENANCE_WINDOW"):
        deploy_mod.deploy_selective_schedule(
            source_repo_root=REPO_ROOT, prod_repo_root=prod, runtime_root=rt, apply=True, allow_unknown_prod_mods=True,
            find_sched_fn=lambda _r: [], pid_alive_fn=lambda _p: False,
        )

    # #17: Apply refused if a worker PID is still active (no duplicate worker!)
    write_maintenance_window(rt, owner="op", reason="deploy")
    (rt / "worker.pid").write_text("4242\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="active worker still running"):
        deploy_mod.deploy_selective_schedule(
            source_repo_root=REPO_ROOT, prod_repo_root=prod, runtime_root=rt, apply=True, allow_unknown_prod_mods=True,
            find_sched_fn=lambda _r: [4242], pid_alive_fn=lambda _p: True,
        )

    # Apply cleanly when boundary is clear
    receipt = deploy_mod.deploy_selective_schedule(
        source_repo_root=REPO_ROOT, prod_repo_root=prod, runtime_root=rt, apply=True, allow_unknown_prod_mods=True,
        find_sched_fn=lambda _r: [], pid_alive_fn=lambda _p: False,
    )
    assert receipt["ok"] is True
    # #18: Sacred local server_paths.json untouched!
    assert json.loads(sacred_cfg.read_text(encoding="utf-8")) == {"local_prod_custom": True}
    assert "V3DAGOrchestrator" in old_orch.read_text(encoding="utf-8")

    # Simulate new post-deploy research progress (e.g. P5 A3 finishes & writes prediction + DAG update!)
    post_run_dir = rt / "runs" / "p5__videoufo_full__a3_joint_qfes_adaptive"
    post_run_dir.mkdir(parents=True)
    atomic_write_json(post_run_dir / "RUN_RECEIPT.json", {"post_deploy_progress": True})
    dag_now = load_json(dag_path)
    for t in dag_now["tasks"]:
        if t["task_id"] == "p5__videoufo_full__a3_joint_qfes_adaptive":
            t["state"] = STATE_COMPLETE_VERIFIED
    atomic_write_json(dag_path, dag_now)

    # #15 & #16: Rollback restores old code & removes newly added files, YET preserves post-deploy DAG & runs!
    rb = rollback_mod.rollback_selective_deploy(
        runtime_root=rt, apply=True, find_sched_fn=lambda _r: [], pid_alive_fn=lambda _p: False
    )
    assert rb["ok"] is True
    assert old_orch.read_text(encoding="utf-8") == "# OLD PROD ORCHESTRATOR\n"
    assert not (prod / "research" / "uarcap_query_guided_selection" / "src" / "uarcap_qfes" / "execution_policy.py").exists()
    assert not (rt / ACTIVE_POLICY_FILENAME).exists()
    # Post-deploy progress strictly preserved!
    assert (post_run_dir / "RUN_RECEIPT.json").is_file()
    dag_post_rb = load_json(dag_path)
    by_id_rb = {t["task_id"]: t for t in dag_post_rb["tasks"]}
    assert by_id_rb["p5__videoufo_full__a3_joint_qfes_adaptive"]["state"] == STATE_COMPLETE_VERIFIED
    assert json.loads(sacred_cfg.read_text(encoding="utf-8")) == {"local_prod_custom": True}


def test_19_30video_replay_respects_isolation_and_gpu_lock(tmp_path: Path) -> None:
    """Covers Invariant #19: 30-video GPU probe refuses formal runs/ dir and acquires shared GPU lock."""
    rt = tmp_path / "rt_replay"
    rt.mkdir()
    vids = replay_mod.load_frozen_30_video_ids()
    assert len(vids) == 30

    # Refuses writing inside formal runs/
    with pytest.raises(ValueError, match="REFUSED"):
        replay_mod.assert_isolated_output_dir(rt / "runs" / "sneaky_audit", rt)

    # Runs cleanly to isolated dir and acquires gpu.lock path
    gpu_lock = tmp_path / "gpu.lock"

    def mock_arm(mode: str, rep: int, ids: list[str]) -> dict[str, Any]:
        preds = {}
        scores = {}
        for i, vid in enumerate(ids):
            # Simulate stochasticity in Mode A only, deterministic in Mode B & C
            suffix = f"_r{rep}" if (mode == "A_faithful" and i < 5) else ""
            preds[vid] = f"a person doing action {i}{suffix}"
            scores[vid] = 70.0 + (0.5 if mode == "C_full_model_eval" else 0.0)
        return {
            "predictions": preds,
            "per_sample_cider_x100": scores,
            "training_flags": {
                "video_Qformer": mode == "A_faithful",
                "root_model_training": mode != "C_full_model_eval",
            },
        }

    rep = replay_mod.run_30video_replay_suite(
        runtime_root=rt,
        out_dir=rt / "runs_audit_30video_evalmode",
        video_ids=vids,
        arm_runner_fn=mock_arm,
        gpu_lock_path=gpu_lock,
        use_gpu_lock=True,
    )
    assert gpu_lock.exists()  # Lock file touched/used and NEVER deleted!
    assert rep["isolated_audit_only"] is True
    assert rep["mixed_into_formal_results"] is False
    assert rep["within_mode_repeatability"]["A_faithful"]["exact_match_count"] == 25
    assert rep["within_mode_repeatability"]["B_video_qformer_eval_only"]["exact_match_count"] == 30
    assert rep["within_mode_repeatability"]["C_full_model_eval"]["exact_match_count"] == 30
    assert (rt / "runs_audit_30video_evalmode" / "REPLAY_30VIDEO_EVALMODE_REPORT.json").is_file()


def test_20_preflight_and_stage_verifier_end_to_end(tmp_path: Path) -> None:
    """Verify read-only preflight SHA validation and final selective-stage verifier zero-leakage reporting."""
    rt, dag_path = _build_realistic_live_dag_at_40d0be6(tmp_path)
    _install_policy(rt)
    _simulate_requeues_as_deployed(dag_path)
    prod = tmp_path / "prod"
    prod.mkdir()

    pf = preflight_mod.run_selective_prod_preflight(
        runtime_root=rt, prod_repo_root=prod, source_repo_root=REPO_ROOT
    )
    assert pf["readonly"] is True
    assert pf["patch_allowlist_source_verified"] is True
    assert pf["patch_allowlist_mismatches"] == []
    assert pf["dag"]["n_tasks"] == 249

    orch = V3DAGOrchestrator(dag_path, rt / "DAG_EVENTS.jsonl", min_disk_free_gb=0.0, runtime_root=rt)
    orch.run_until_complete(lambda _t: TaskOutcome(status=STATE_COMPLETE_VERIFIED))

    # Populate required standalone artifacts so strict final mode passes!
    (rt / "runs_audit_30video_evalmode").mkdir(parents=True)
    atomic_write_json(rt / "runs_audit_30video_evalmode" / "REPLAY_30VIDEO_EVALMODE_REPORT.json", {"ok": True})
    (rt / "reports").mkdir(parents=True)
    atomic_write_json(rt / "reports" / "P7_MSVD_ORIGINAL_6_PARTIAL_DELIVERY.json", {"ok": True})
    (rt / "audit_exports" / "per_video_diagnostics_20261214").mkdir(parents=True)
    atomic_write_json(rt / "audit_exports" / "per_video_diagnostics_20261214" / "DIAGNOSTICS_EXPORT_SUMMARY.json", {"ok": True})

    ver = stage_verify_mod.verify_selective_stage(runtime_root=rt, mode="final", find_sched_fn=lambda _r: [], pid_alive_fn=lambda _p: False)
    assert ver["claims_full_249_complete"] is False
    assert ver["historical_preserved_ok"] is True
    assert ver["authorized_dag_succeeded"] == 17
    assert ver["zero_deferred_leakage"] is True
    assert ver["research_hold_active"] is True
    assert ver["stage_verdict"] == "FINAL_ACCEPTANCE_PASS"
