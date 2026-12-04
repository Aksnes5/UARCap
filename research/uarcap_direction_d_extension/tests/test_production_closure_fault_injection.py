"""Production-closure & fault-injection regression tests for UARCap Direction D Extension (P0 & P1).

Real fault-injection coverage (6 mandatory scenarios + all 10 CLI exit-code paths):
  FI-1: After E1 completes, E2 stalls -> Full Watchdog ignores log growth, heartbeat, unrelated GPU PIDs,
        and mock lines; triggers bounded recovery (<=3 restarts) and distinguishes WAITING_ORIGINAL_D /
        model-load grace / CPU analysis grace / terminal phases; refuses to target original Direction D.
  FI-2: Gate failures (E1 preflight, E2 preflight, E2 Track A visual parity) block dependent formal tasks
        while independent tasks proceed cleanly; direct E2 Track A/B calls fail closed without passed preflight.
  FI-3: Analysis failure (E1 analyze exception OR E2 incomplete/scoped analysis) is NEVER marked COMPLETED
        and emits PARTIAL_FAILURE_RECEIPT.json with non-zero exit code.
  FI-4: Partial Track B model failure preserves all valid models, lists failed tasks + recoverable entrypoints,
        and sets complete_5model_claim_permitted=False.
  FI-5: Restart skips already-validated tasks, preserves partial/mock outputs under attempts/preserved_* without
        silent overwrite, rejects mock promotion, and promotes only after strict validation passes.
  FI-6: Shared extension_master.lock prevents concurrent E1-only & Full Extension execution (exit 5); busy
        original Direction D yields BLOCKED_EXTERNAL (exit 3) while leaving original Direction D untouched;
        original D process exit != scientific completion.
  FI-7: All 10 required CLI subcommands return non-zero exit codes on BOTH returned failure objects AND
        raised exceptions; shell scripts & systemd units satisfy zero `|| true`, shared master lock, and
        full-watchdog wiring invariants.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from uarcap_direction_d.io_utils import atomic_write_json, read_json
from uarcap_direction_d_extension import cli as ext_cli
from uarcap_direction_d_extension.ext_watchdog import run_full_extension_watchdog_patrol
from uarcap_direction_d_extension.full_queue_orchestrator import (
    E2_TRACK_B_ORDER,
    EXIT_EXTERNAL_BLOCKED,
    EXIT_GATE_BLOCKED,
    EXIT_LOCK_CONFLICT,
    EXIT_OK,
    EXIT_PARTIAL_OR_TASK_FAILURE,
    FULL_QUEUE_PHASES,
    acquire_extension_master_lock,
    check_original_direction_d_scientific_completion,
    count_valid_track_b_records,
    load_or_init_full_queue_state,
    mark_stage_outcome,
    prepare_safe_resume_or_attempt,
    promote_validated_attempt,
    run_full_extension_orchestrator,
    set_active_stage,
)
from uarcap_direction_d_extension.real_disp_pipeline import (
    run_e2_track_a_server,
    run_e2_track_b_server,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
EXT_ROOT = REPO_ROOT / "research" / "uarcap_direction_d_extension"
DIR_D_ROOT = REPO_ROOT / "research" / "uarcap_direction_d"
E1_CFG = EXT_ROOT / "configs" / "two_27b_extension_config.json"
FULL_CFG = EXT_ROOT / "configs" / "full_extension_config.json"


def _make_all_pass_hooks(called: list[str]) -> dict[str, Any]:
    return {
        "wait_original_d": lambda: (called.append("wait_original_d"), {"ready": True})[1],
        "check_original_d_scientific": lambda: {
            "original_d_queue_phase": "COMPLETED",
            "track_a_scientifically_complete": True,
            "track_b_3model_scientifically_complete": True,
            "fully_scientifically_complete": True,
        },
        "check_historical_artifacts": lambda: {
            "all_ready": True,
            "track_a_historical": {"A1_T1V1": {"ready": True}, "A2_T7V1_REAL": {"ready": True}},
            "track_b_historical": {m: {"ready": True} for m in E2_TRACK_B_ORDER},
        },
        "e1_preflight": lambda: (called.append("e1_preflight"), {"overall_passed": True, "status": "PREFLIGHT_PASS"})[1],
        "e1_replay_smoke": lambda: (called.append("e1_replay_smoke"), {"overall_passed": True})[1],
        "e1_swap_smoke": lambda: (called.append("e1_swap_smoke"), {"overall_passed": True})[1],
        "e1_formal_queue": lambda: (
            called.append("e1_formal_queue"),
            {
                "phase": "COMPLETED",
                "tasks": {
                    "e1_track_b_qwen35_27b": {"status": "COMPLETED", "validation": {"passed": True}},
                    "e1_track_b_qwen38": {"status": "COMPLETED", "validation": {"passed": True}},
                },
            },
        )[1],
        "e1_analyze": lambda: (called.append("e1_analyze"), {"status": "COMPLETED", "e1_2model_analysis_written": True})[1],
        "e2_preflight": lambda: (called.append("e2_preflight"), {"overall_passed": True})[1],
        "e2_track_a": lambda **_: (
            called.append("e2_track_a"),
            {"status": "COMPLETED", "visual_parity": {"passed": True}, "validation": {"passed": True}},
        )[1],
        "e2_track_b": lambda **_: (
            called.append("e2_track_b"),
            {
                "overall_status": "COMPLETED",
                "models": {
                    m: {"status": "COMPLETED", "validation": {"passed": True}} for m in E2_TRACK_B_ORDER
                },
            },
        )[1],
        "e2_analyze": lambda: (
            called.append("e2_analyze"),
            {
                "overall_complete": True,
                "complete_5model_claim_permitted": True,
                "track_a": {"status": "ANALYZED"},
                "track_b": {"status": "ANALYZED", "models_analyzed": list(E2_TRACK_B_ORDER)},
            },
        )[1],
    }


def test_fi1_watchdog_detects_e2_stall_after_e1_completed_and_ignores_fake_signals(tmp_path: Path) -> None:
    rt = tmp_path / "ext_rt"
    state_p = rt / "FULL_EXTENSION_QUEUE_STATE.json"
    st = load_or_init_full_queue_state(state_p, runtime_root=rt, git_sha="a" * 40)

    # All required 16 phases exist in canonical enum
    assert len(FULL_QUEUE_PHASES) == 16

    # Guardrail: watchdog must NEVER allow targeting original Direction D service
    with pytest.raises(ValueError, match="FORBIDDEN_WATCHDOG_TARGET_ORIGINAL_D_SERVICE"):
        run_full_extension_watchdog_patrol(
            runtime_root=rt,
            runner_service="uarcap-direction-d-runner.service",
            dry_run=True,
        )

    # Phase A: Legitimate WAITING_ORIGINAL_D with live runner must NOT stall
    t0 = datetime(2026, 12, 4, 15, 0, 0, tzinfo=timezone.utc)
    st["phase"] = "WAITING_ORIGINAL_D"
    st["runner_pid"] = 1001
    atomic_write_json(state_p, st)
    p_wait = run_full_extension_watchdog_patrol(
        runtime_root=rt,
        now_utc=t0,
        pid_alive_probe=lambda pid: pid == 1001,
        gpu_probe=lambda: {"available": True, "gpu_util_pct": 99.0, "gpu_mem_mib": 40000, "compute_apps": [{"pid": 7777, "used_memory_mib": 40000}]},
        dry_run=True,
    )
    assert p_wait["action"] == "NOOP_LEGITIMATE_WAIT_ORIGINAL_D"

    # Phase B: E1 completed, now E2 Track B qwen35_27b starts -> inside model_load_grace_sec (300s < 900s) -> NOOP_MODEL_LOAD_GRACE
    for sid in ("wait_original_d", "e1_preflight", "e1_replay_smoke", "e1_swap_smoke", "e1_formal_qwen35_27b", "e1_formal_qwen38", "e1_analysis", "e2_preflight"):
        mark_stage_outcome(st, state_p, stage_id=sid, status="COMPLETED")
    out_dir = rt / "e2_real_disp" / "formal" / "track_b_real_disp_qwen35_27b"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_p = out_dir / "predictions.jsonl"
    log_p = out_dir / "runner.log"
    pred_p.write_text("", encoding="utf-8")
    set_active_stage(
        st, state_p, phase="E2_TRACK_B_FORMAL", stage_id="e2_track_b_formal_qwen35_27b",
        model="qwen35_27b", expected_records=2400, output_path=str(pred_p), child_pid=2002,
    )
    st["stages"]["e2_track_b_formal_qwen35_27b"]["started_utc"] = t0.isoformat()
    st["stage_started_utc"] = t0.isoformat()
    atomic_write_json(state_p, st)

    # First patrol sees stage advancement -> NOOP_PROGRESS_VERIFIED
    p1 = run_full_extension_watchdog_patrol(
        runtime_root=rt,
        now_utc=t0 + timedelta(seconds=60),
        pid_alive_probe=lambda pid: pid in (1001, 2002),
        gpu_probe=lambda: {"available": True, "gpu_util_pct": 10.0, "gpu_mem_mib": 20000, "compute_apps": [{"pid": 2002, "used_memory_mib": 20000}]},
        dry_run=True,
    )
    assert p1["action"] == "NOOP_PROGRESS_VERIFIED"

    # Second patrol still within 900s load grace -> NOOP_MODEL_LOAD_GRACE
    p_grace = run_full_extension_watchdog_patrol(
        runtime_root=rt,
        now_utc=t0 + timedelta(seconds=300),
        pid_alive_probe=lambda pid: pid in (1001, 2002),
        gpu_probe=lambda: {"available": True, "gpu_util_pct": 5.0, "gpu_mem_mib": 20000, "compute_apps": [{"pid": 2002, "used_memory_mib": 20000}]},
        dry_run=True,
    )
    assert p_grace["action"] == "NOOP_MODEL_LOAD_GRACE"

    # Phase C: Past 900s load grace, E2 truly stalls!
    # Inject FAKE signals: log growth, heartbeat update, OTHER PID GPU util=99%, AND a MOCK row in predictions.jsonl!
    log_p.write_text("still alive spam...\n" * 500, encoding="utf-8")
    pred_p.write_text(
        json.dumps({"item_id": "x1", "condition": "REAL_DISP_NEU_TOP1", "backend_mode": "MOCK_FAKE", "ok": True}) + "\n",
        encoding="utf-8",
    )
    st["updated_utc"] = (t0 + timedelta(seconds=1800)).isoformat()
    atomic_write_json(state_p, st)

    restarts_called: list[str] = []
    other_gpu = lambda: {
        "available": True, "gpu_util_pct": 99.0, "gpu_mem_mib": 44000,
        "compute_apps": [{"pid": 88888, "used_memory_mib": 44000}],  # NOT our PID!
    }

    # Stall patrol 1 -> stall_count=1 (WARNING)
    s1 = run_full_extension_watchdog_patrol(
        runtime_root=rt,
        now_utc=t0 + timedelta(seconds=1800),
        pid_alive_probe=lambda pid: pid in (1001, 2002),
        gpu_probe=other_gpu,
        restart_callback=lambda svc: restarts_called.append(svc),
        dry_run=False,
    )
    assert s1["valid_records"] == 0  # Mock row rejected!
    assert s1["owned_gpu_active"] is False
    assert s1["other_gpu_apps_ignored"] == 1
    assert s1["stall_count"] == 1
    assert s1["action"] == "STALL_WARNING_OBSERVED"

    # More log spam does NOT fool watchdog -> Stall patrol 2 -> triggers bounded restart #1
    log_p.write_text("more log spam...\n" * 2000, encoding="utf-8")
    s2 = run_full_extension_watchdog_patrol(
        runtime_root=rt,
        now_utc=t0 + timedelta(seconds=3600),
        pid_alive_probe=lambda pid: pid in (1001, 2002),
        gpu_probe=other_gpu,
        restart_callback=lambda svc: restarts_called.append(svc),
        dry_run=False,
    )
    assert s2["action"] == "BOUNDED_RESTART_CONFIRMED"
    assert s2["restart_outcome"] == "RESTART_CONFIRMED"
    assert s2["restarts"] == 1
    assert restarts_called == ["uarcap-direction-d-ext-runner.service"]

    # Exhaust max_restarts=3 -> must refuse infinite restarts!
    for step in range(4):
        res_x = run_full_extension_watchdog_patrol(
            runtime_root=rt,
            now_utc=t0 + timedelta(seconds=5400 + step * 1800),
            pid_alive_probe=lambda pid: pid in (1001, 2002),
            gpu_probe=other_gpu,
            restart_callback=lambda svc: restarts_called.append(svc),
            dry_run=False,
        )
    assert len(restarts_called) == 3  # Bounded at max_restarts=3!
    res_cap = run_full_extension_watchdog_patrol(
        runtime_root=rt,
        now_utc=t0 + timedelta(seconds=15000),
        pid_alive_probe=lambda pid: False,
        gpu_probe=other_gpu,
        restart_callback=lambda svc: restarts_called.append(svc),
        dry_run=False,
    )
    assert res_cap["action"] == "MAX_RESTARTS_EXHAUSTED_MANUAL_CHECK_REQUIRED"
    assert len(restarts_called) == 3

    # Phase D: CPU analysis grace & terminal phase NOOP
    st["phase"] = "E2_ANALYSIS"
    st["current_stage"] = "e2_analysis"
    st["stages"]["e2_analysis"]["started_utc"] = (t0 + timedelta(seconds=16000)).isoformat()
    atomic_write_json(state_p, st)
    p_cpu = run_full_extension_watchdog_patrol(
        runtime_root=rt,
        now_utc=t0 + timedelta(seconds=16100),
        pid_alive_probe=lambda pid: True,
        gpu_probe=lambda: {"available": True, "gpu_util_pct": 0.0, "gpu_mem_mib": 0, "compute_apps": []},
        dry_run=True,
    )
    assert p_cpu["action"] == "NOOP_PROGRESS_VERIFIED"
    p_cpu2 = run_full_extension_watchdog_patrol(
        runtime_root=rt,
        now_utc=t0 + timedelta(seconds=16500),
        pid_alive_probe=lambda pid: True,
        gpu_probe=lambda: {"available": True, "gpu_util_pct": 0.0, "gpu_mem_mib": 0, "compute_apps": []},
        dry_run=True,
    )
    assert p_cpu2["action"] == "NOOP_CPU_STAGE_GRACE"

    st["phase"] = "PARTIAL_FAILURE"
    atomic_write_json(state_p, st)
    p_term = run_full_extension_watchdog_patrol(runtime_root=rt, dry_run=True)
    assert p_term["action"] == "TERMINAL_PARTIAL_FAILURE_NOOP"


def test_fi2_gate_failure_blocks_dependent_tasks_and_preserves_independent(tmp_path: Path) -> None:
    # Case 2A: E1 preflight fails -> E1 smokes/formal/analyze NEVER run, but independent E2 DOES run!
    rt_a = tmp_path / "rt_e1_gate_fail"
    called_a: list[str] = []
    hooks_a = _make_all_pass_hooks(called_a)
    hooks_a["e1_preflight"] = lambda: (called_a.append("e1_preflight"), {"overall_passed": False, "status": "PREFLIGHT_BLOCKED"})[1]
    rec_a, rc_a = run_full_extension_orchestrator(
        ext_root=EXT_ROOT, direction_d_root=DIR_D_ROOT,
        e1_config_path=E1_CFG, full_config_path=FULL_CFG,
        runtime_root=rt_a, stage_hooks=hooks_a,
    )
    assert rc_a == EXIT_PARTIAL_OR_TASK_FAILURE
    assert rec_a["phase"] == "PARTIAL_FAILURE"
    assert not (rt_a / "FINAL_COMPLETION_RECEIPT.json").exists()
    assert (rt_a / "PARTIAL_FAILURE_RECEIPT.json").exists()
    # Dependent E1 stages NEVER invoked
    for forbidden in ("e1_replay_smoke", "e1_swap_smoke", "e1_formal_queue", "e1_analyze"):
        assert forbidden not in called_a
    # Independent E2 stages DID run
    assert "e2_preflight" in called_a and "e2_track_a" in called_a and "e2_track_b" in called_a

    # Case 2B: Both E1 preflight AND E2 preflight fail -> ZERO formal tasks run -> BLOCKED_BY_GATE (exit 2)
    rt_b = tmp_path / "rt_both_gate_fail"
    called_b: list[str] = []
    hooks_b = _make_all_pass_hooks(called_b)
    hooks_b["e1_preflight"] = lambda: {"overall_passed": False, "status": "PREFLIGHT_BLOCKED"}
    hooks_b["e2_preflight"] = lambda: {"overall_passed": False}
    rec_b, rc_b = run_full_extension_orchestrator(
        ext_root=EXT_ROOT, direction_d_root=DIR_D_ROOT,
        e1_config_path=E1_CFG, full_config_path=FULL_CFG,
        runtime_root=rt_b, stage_hooks=hooks_b,
    )
    assert rc_b == EXIT_GATE_BLOCKED
    assert rec_b["phase"] == "BLOCKED_BY_GATE"
    assert (rt_b / "BLOCKED_BY_GATE_RECEIPT.json").exists()
    assert "e2_track_a" not in called_b and "e2_track_b" not in called_b and "e2_analyze" not in called_b

    # Case 2C: Direct calls to run_e2_track_a_server / run_e2_track_b_server fail closed without passed preflight receipt!
    rt_direct = tmp_path / "rt_direct_no_preflight"
    with pytest.raises(RuntimeError, match="E2_GATE_BLOCKED_MISSING_PREFLIGHT_RECEIPT"):
        run_e2_track_a_server(ext_root=EXT_ROOT, config_path=FULL_CFG, runtime_root=rt_direct)
    (rt_direct / "gates").mkdir(parents=True, exist_ok=True)
    atomic_write_json(rt_direct / "gates" / "E2_PREFLIGHT_RECEIPT.json", {"overall_passed": False})
    with pytest.raises(RuntimeError, match="E2_GATE_BLOCKED_PREFLIGHT_NOT_PASSED"):
        run_e2_track_b_server(ext_root=EXT_ROOT, config_path=FULL_CFG, runtime_root=rt_direct)


def test_fi3_analysis_failure_never_marked_completed(tmp_path: Path) -> None:
    rt = tmp_path / "rt_analyze_fail"
    called: list[str] = []
    hooks = _make_all_pass_hooks(called)

    def _boom_e1_analyze() -> dict[str, Any]:
        called.append("e1_analyze")
        raise RuntimeError("E1_ANALYZE_DISK_ERROR")

    hooks["e1_analyze"] = _boom_e1_analyze
    rec, rc = run_full_extension_orchestrator(
        ext_root=EXT_ROOT, direction_d_root=DIR_D_ROOT,
        e1_config_path=E1_CFG, full_config_path=FULL_CFG,
        runtime_root=rt, stage_hooks=hooks,
    )
    assert rc == EXIT_PARTIAL_OR_TASK_FAILURE
    assert rec["phase"] == "PARTIAL_FAILURE"
    assert "e1_analysis" in rec["failed_tasks"]
    assert not (rt / "FINAL_COMPLETION_RECEIPT.json").exists()
    assert (rt / "PARTIAL_FAILURE_RECEIPT.json").exists()
    # Independent E2 outputs & analysis still preserved!
    assert rec["available_scoped_analyses"]["e2_track_a_available"] is True
    assert rec["available_scoped_analyses"]["complete_5model_claim_permitted"] is False


def test_fi4_partial_model_failure_preserves_valid_outputs_and_scoped_results(tmp_path: Path) -> None:
    rt = tmp_path / "rt_partial_model"
    called: list[str] = []
    hooks = _make_all_pass_hooks(called)

    # 4 of 5 Track B models succeed; qwen38 fails!
    hooks["e2_track_b"] = lambda **_: {
        "overall_status": "PARTIAL_FAILURE",
        "models": {
            "qwen35_9b": {"status": "COMPLETED", "validation": {"passed": True}},
            "mistral": {"status": "COMPLETED", "validation": {"passed": True}},
            "videollama": {"status": "COMPLETED", "validation": {"passed": True}},
            "qwen35_27b": {"status": "COMPLETED", "validation": {"passed": True}},
            "qwen38": {"status": "FAILED", "error": "CUDA_OOM_ON_QWEN38"},
        },
    }
    hooks["e2_analyze"] = lambda: {
        "overall_complete": False,
        "complete_5model_claim_permitted": False,
        "track_a": {"status": "ANALYZED"},
        "track_b": {
            "status": "ANALYZED_PARTIAL_SCOPED",
            "models_analyzed": ["qwen35_9b", "mistral", "videollama", "qwen35_27b"],
            "models_pending": {"qwen38": ["MISSING:real_disp"]},
        },
    }
    rec, rc = run_full_extension_orchestrator(
        ext_root=EXT_ROOT, direction_d_root=DIR_D_ROOT,
        e1_config_path=E1_CFG, full_config_path=FULL_CFG,
        runtime_root=rt, stage_hooks=hooks,
    )
    assert rc == EXIT_PARTIAL_OR_TASK_FAILURE
    assert rec["phase"] == "PARTIAL_FAILURE"
    assert "e2_track_b_formal_qwen38" in rec["failed_tasks"]
    assert "e2_analysis" in rec["failed_tasks"]
    assert rec["available_scoped_analyses"]["e1_2model_27b_available"] is True
    assert rec["available_scoped_analyses"]["e2_track_a_available"] is True
    assert rec["available_scoped_analyses"]["e2_track_b_models_available"] == [
        "qwen35_9b", "mistral", "videollama", "qwen35_27b"
    ]
    assert rec["available_scoped_analyses"]["complete_5model_claim_permitted"] is False
    assert any("--models qwen38" in cmd for cmd in rec["recoverable_entrypoints"])


def test_fi5_safe_resume_skips_validated_and_preserves_partial_or_mock_without_overwrite(tmp_path: Path) -> None:
    canon_dir = tmp_path / "formal" / "track_b_real_disp_qwen35_27b"
    canon_dir.mkdir(parents=True)
    pred_p = canon_dir / "predictions.jsonl"

    # Step 1: Contaminated / partial existing predictions -> must NOT be overwritten; must be preserved!
    pred_p.write_text(
        json.dumps({"item_id": "i1", "condition": "REAL_DISP_NEU_TOP1", "backend_mode": "MOCK_TEST", "ok": True}) + "\n",
        encoding="utf-8",
    )
    assert count_valid_track_b_records(pred_p, reject_mock=True) == 0

    def _strict_val(p: Path) -> dict[str, Any]:
        n = count_valid_track_b_records(p, reject_mock=True)
        return {"passed": n == 2, "n_valid": n}

    plan1 = prepare_safe_resume_or_attempt(canonical_dir=canon_dir, pred_relpath="predictions.jsonl", validate_fn=_strict_val)
    assert plan1["action"] == "RUN_ISOLATED_ATTEMPT"
    assert plan1["preserved_dir"] is not None
    preserved_copy = Path(plan1["preserved_dir"]) / "predictions.jsonl"
    assert preserved_copy.exists() and "MOCK_TEST" in preserved_copy.read_text(encoding="utf-8")

    # Step 2: Refuse promotion if attempt fails validation
    attempt_dir = Path(plan1["attempt_dir"])
    (attempt_dir / "predictions.jsonl").write_text(
        json.dumps({"item_id": "i1", "condition": "REAL_DISP_NEU_TOP1", "backend_mode": "VLLM_GPU_REAL", "ok": True}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="REFUSE_PROMOTE_UNVALIDATED_ATTEMPT"):
        promote_validated_attempt(
            attempt_dir=attempt_dir, canonical_dir=canon_dir, pred_relpath="predictions.jsonl",
            validation_receipt=_strict_val(attempt_dir / "predictions.jsonl"),
        )

    # Step 3: Complete valid attempt -> promotes cleanly -> subsequent restart SKIPS without re-running!
    (attempt_dir / "predictions.jsonl").write_text(
        json.dumps({"item_id": "i1", "condition": "REAL_DISP_NEU_TOP1", "backend_mode": "VLLM_GPU_REAL", "ok": True}) + "\n"
        + json.dumps({"item_id": "i2", "condition": "REAL_DISP_NEU_TOP1", "backend_mode": "VLLM_GPU_REAL", "ok": True}) + "\n",
        encoding="utf-8",
    )
    val_ok = _strict_val(attempt_dir / "predictions.jsonl")
    assert val_ok["passed"] is True
    promote_validated_attempt(
        attempt_dir=attempt_dir, canonical_dir=canon_dir, pred_relpath="predictions.jsonl", validation_receipt=val_ok
    )

    plan2 = prepare_safe_resume_or_attempt(canonical_dir=canon_dir, pred_relpath="predictions.jsonl", validate_fn=_strict_val)
    assert plan2["action"] == "SKIP_VALIDATED"
    assert plan2["attempt_dir"] is None


def test_fi6_mutual_exclusion_lock_and_external_block_leave_original_d_untouched(tmp_path: Path) -> None:
    rt = tmp_path / "ext_rt"
    lock_p = rt / "extension_master.lock"

    # 6A: Duplicate start while E1-only or another runner holds extension_master.lock -> EXIT_LOCK_CONFLICT (5)
    with acquire_extension_master_lock(lock_p, owner="e1_only_runner"):
        rec_dup, rc_dup = run_full_extension_orchestrator(
            ext_root=EXT_ROOT, direction_d_root=DIR_D_ROOT,
            e1_config_path=E1_CFG, full_config_path=FULL_CFG,
            runtime_root=rt, stage_hooks=_make_all_pass_hooks([]),
        )
        assert rc_dup == EXIT_LOCK_CONFLICT
        assert rec_dup["status"] == "LOCK_CONFLICT"

    # 6B: Original Direction D busy -> BLOCKED_EXTERNAL (exit 3), original D files 100% untouched!
    orig_d = tmp_path / "orig_d_runtime"
    orig_d.mkdir()
    orig_state_file = orig_d / "QUEUE_STATE_FORMAL.json"
    orig_payload = json.dumps({"phase": "FORMAL_RUNNING", "sentinel": "DO_NOT_TOUCH"})
    orig_state_file.write_text(orig_payload, encoding="utf-8")

    hooks_busy = _make_all_pass_hooks([])
    hooks_busy["wait_original_d"] = lambda: {"ready": False, "original_d_phase_observed": "FORMAL_RUNNING"}
    rec_ext, rc_ext = run_full_extension_orchestrator(
        ext_root=EXT_ROOT, direction_d_root=DIR_D_ROOT,
        e1_config_path=E1_CFG, full_config_path=FULL_CFG,
        runtime_root=rt, stage_hooks=hooks_busy,
    )
    assert rc_ext == EXIT_EXTERNAL_BLOCKED
    assert rec_ext["phase"] == "BLOCKED_EXTERNAL"
    assert (rt / "BLOCKED_EXTERNAL_RECEIPT.json").exists()
    assert orig_state_file.read_text(encoding="utf-8") == orig_payload

    # 6C: Original Direction D exited ("COMPLETED") WITHOUT valid prediction files -> NOT scientifically complete!
    orig_state_file.write_text(json.dumps({"phase": "COMPLETED"}), encoding="utf-8")
    sci = check_original_direction_d_scientific_completion(
        original_runtime_root=orig_d,
        bn_paths={
            "original_d_track_a_preds": {"A3_SWAP_COH": str(orig_d / "missing_coh.json"), "A4_SWAP_DISP": str(orig_d / "missing_disp.json")},
            "original_d_track_b_preds": {m: str(orig_d / f"missing_{m}.jsonl") for m in ("videollama", "mistral", "qwen35_9b")},
        },
    )
    assert sci["original_d_queue_phase"] == "COMPLETED"
    assert sci["fully_scientifically_complete"] is False

    # 6D: Full all-pass happy path writes FINAL_COMPLETION_RECEIPT.json and returns EXIT_OK (0)
    rt_ok = tmp_path / "ext_rt_ok"
    rec_ok, rc_ok = run_full_extension_orchestrator(
        ext_root=EXT_ROOT, direction_d_root=DIR_D_ROOT,
        e1_config_path=E1_CFG, full_config_path=FULL_CFG,
        runtime_root=rt_ok, stage_hooks=_make_all_pass_hooks([]),
    )
    assert rc_ok == EXIT_OK
    assert rec_ok["phase"] == "COMPLETED"
    assert (rt_ok / "FINAL_COMPLETION_RECEIPT.json").exists()
    assert not (rt_ok / "PARTIAL_FAILURE_RECEIPT.json").exists()


def test_fi7_cli_exit_codes_all_10_commands_both_return_and_exception_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify every required CLI command exits non-zero on BOTH failure return objects AND raised exceptions."""
    cfg_dummy = tmp_path / "cfg.json"
    atomic_write_json(
        cfg_dummy,
        {"bn_paths": {"original_direction_d_runtime": str(tmp_path), "shared_gpu_lock": str(tmp_path / "gpu.lock")}},
    )

    cases: list[tuple[str, str, list[str], dict[str, Any], int]] = [
        ("wait-for-original-d", "wait_for_original_direction_d_and_gpu_lock", ["--config", str(cfg_dummy)], {"ready": False}, EXIT_EXTERNAL_BLOCKED),
        ("e1-preflight", "run_e1_preflight", ["--ext-root", str(EXT_ROOT), "--direction-d-root", str(DIR_D_ROOT), "--config", str(E1_CFG), "--runtime-root", str(tmp_path)], {"overall_passed": False, "status": "PREFLIGHT_BLOCKED"}, EXIT_GATE_BLOCKED),
        ("e1-replay-smoke", "run_e1_replay_smoke_gate", ["--ext-root", str(EXT_ROOT), "--direction-d-root", str(DIR_D_ROOT), "--config", str(E1_CFG), "--runtime-root", str(tmp_path)], {"overall_passed": False}, EXIT_GATE_BLOCKED),
        ("e1-swap-smoke", "run_e1_swap_smoke_gate", ["--ext-root", str(EXT_ROOT), "--direction-d-root", str(DIR_D_ROOT), "--config", str(E1_CFG), "--runtime-root", str(tmp_path)], {"overall_passed": False}, EXIT_GATE_BLOCKED),
        ("e1-formal-queue", "run_e1_formal_queue", ["--ext-root", str(EXT_ROOT), "--direction-d-root", str(DIR_D_ROOT), "--config", str(E1_CFG), "--runtime-root", str(tmp_path)], {"phase": "PARTIAL_FAILURE"}, EXIT_PARTIAL_OR_TASK_FAILURE),
        ("e1-analyze", "run_e1_analyze_and_package", ["--ext-root", str(EXT_ROOT), "--direction-d-root", str(DIR_D_ROOT), "--config", str(E1_CFG), "--runtime-root", str(tmp_path)], {"e1_2model_analysis_written": False, "status": "FAILED"}, EXIT_PARTIAL_OR_TASK_FAILURE),
        ("e2-preflight", "run_e2_preflight", ["--ext-root", str(EXT_ROOT), "--config", str(FULL_CFG), "--runtime-root", str(tmp_path)], {"overall_passed": False}, EXIT_GATE_BLOCKED),
        ("e2-run-track-a", "run_e2_track_a_server", ["--ext-root", str(EXT_ROOT), "--config", str(FULL_CFG), "--runtime-root", str(tmp_path)], {"status": "FAILED", "visual_parity": {"passed": False}, "validation": {"passed": False}}, EXIT_GATE_BLOCKED),
        ("e2-run-track-b", "run_e2_track_b_server", ["--ext-root", str(EXT_ROOT), "--config", str(FULL_CFG), "--runtime-root", str(tmp_path)], {"overall_status": "PARTIAL_FAILURE", "models": {"qwen38": {"status": "FAILED"}}}, EXIT_PARTIAL_OR_TASK_FAILURE),
        ("e2-analyze", "run_e2_unified_analysis", ["--ext-root", str(EXT_ROOT), "--config", str(FULL_CFG), "--e1-runtime-root", str(tmp_path), "--e2-runtime-root", str(tmp_path)], {"overall_complete": False, "track_a": {"status": "PENDING_OR_INVALID_INPUTS"}}, EXIT_PARTIAL_OR_TASK_FAILURE),
    ]

    for cmd, fn_name, argv_tail, fail_obj, exp_rc in cases:
        # Path 1: Underlying function returns failure object
        monkeypatch.setattr(ext_cli, fn_name, lambda *a, _o=fail_obj, **k: _o)
        rc_ret = ext_cli.main([cmd] + argv_tail)
        assert rc_ret == exp_rc and rc_ret != 0, f"{cmd} return-failure path exited {rc_ret}, expected {exp_rc}"

        # Path 2: Underlying function raises exception
        def _raise(*a: Any, _c: str = cmd, **k: Any) -> Any:
            raise RuntimeError(f"INJECTED_FAILURE_{_c.upper()}")

        monkeypatch.setattr(ext_cli, fn_name, _raise)
        rc_exc = ext_cli.main([cmd] + argv_tail)
        assert rc_exc != 0, f"{cmd} exception path unexpectedly exited 0"

    # Static production script & systemd invariants
    full_sh = (EXT_ROOT / "scripts" / "run_full_extension_queue.sh").read_text(encoding="utf-8")
    e1_sh = (EXT_ROOT / "scripts" / "run_e1_two_27b_queue.sh").read_text(encoding="utf-8")
    wd_svc = (EXT_ROOT / "services" / "uarcap-direction-d-ext-watchdog.service").read_text(encoding="utf-8")

    assert "|| true" not in full_sh, "Pseudo-completion `|| true` forbidden in run_full_extension_queue.sh"
    assert "full-extension-queue" in full_sh
    assert "extension_master.lock" in e1_sh
    assert "full-watchdog" in wd_svc and "FULL_EXTENSION_QUEUE_STATE.json" in wd_svc
    assert "e1-watchdog" not in wd_svc and "QUEUE_STATE_E1_FORMAL.json" not in wd_svc
