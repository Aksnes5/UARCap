"""Targeted real-execution-path fault-injection tests for E1 multi-model real-time sync,
attempt directory monitoring, baseline reset, original-D scientific completion gating,
and terminal receipt archiving (Scenarios A-F).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from uarcap_direction_d.io_utils import atomic_write_json, read_json, read_jsonl, resolve_git_sha, utcnow
from uarcap_direction_d_extension.ext_watchdog import run_full_extension_watchdog_patrol
from uarcap_direction_d_extension.full_queue_orchestrator import (
    E2_TRACK_B_ORDER,
    EXIT_OK,
    EXIT_PARTIAL_OR_TASK_FAILURE,
    TERMINAL_RECEIPT_FILENAMES,
    load_or_init_full_queue_state,
    mark_stage_outcome,
    run_full_extension_orchestrator,
    set_active_stage,
)
from uarcap_direction_d_extension.protocol_ext import (
    EXT_EXPECTED_REAL_BACKEND_MODES,
    EXT_TRACK_B_MODEL_IDS,
    TRACK_B_SWAP_CONDITIONS,
)
from uarcap_direction_d_extension.two_27b_pipeline import (
    _e1_manifest_bundle_sha,
    run_e1_formal_queue,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
EXT_ROOT = REPO_ROOT / "research" / "uarcap_direction_d_extension"
DIR_D_ROOT = REPO_ROOT / "research" / "uarcap_direction_d"
E1_CFG = EXT_ROOT / "configs" / "two_27b_extension_config.json"
FULL_CFG = EXT_ROOT / "configs" / "full_extension_config.json"


def _seed_passed_e1_gates(e1_rt: Path) -> str:
    """Create cryptographically fresh passed E1 preflight/replay/swap receipts matching current HEAD & frozen manifests."""
    gates = e1_rt / "gates"
    gates.mkdir(parents=True, exist_ok=True)
    git_sha = resolve_git_sha(EXT_ROOT)
    bundle_sha = _e1_manifest_bundle_sha(DIR_D_ROOT / "manifests")
    for name in ("E1_PREFLIGHT_RECEIPT.json", "E1_REPLAY_SMOKE_GATE_RECEIPT.json", "E1_SWAP_SMOKE_GATE_RECEIPT.json"):
        atomic_write_json(
            gates / name,
            {
                "overall_passed": True,
                "is_synthetic_mock": False,
                "source_git_sha": git_sha,
                "manifest_bundle_sha256": bundle_sha,
                "created_utc": utcnow(),
            },
        )
    return git_sha


def _write_valid_e1_rows(pred_path: Path, *, model_key: str, git_sha: str, items: list[dict[str, Any]], count: int) -> None:
    """Write `count` valid non-mock E1 prediction rows passing strict validate_ext_track_b_predictions."""
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    lines: list[str] = []
    for it in items:
        gt = str(it["correct_presented_letter"]).strip().upper()
        for cond in TRACK_B_SWAP_CONDITIONS:
            if written >= count:
                break
            lines.append(
                json.dumps(
                    {
                        "item_id": it["item_id"],
                        "condition": cond,
                        "model_id": EXT_TRACK_B_MODEL_IDS[model_key],
                        "backend_mode": EXT_EXPECTED_REAL_BACKEND_MODES[model_key],
                        "source_git_sha": git_sha,
                        "parsed_letter": gt,
                        "is_correct": True,
                        "ok": True,
                        "error": None,
                    }
                )
            )
            written += 1
        if written >= count:
            break
    pred_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _extract_out_dir(cmd: list[str]) -> Path:
    return Path(cmd[cmd.index("--out-dir") + 1])


def _extract_model_key(cmd: list[str]) -> str:
    mid = cmd[cmd.index("--model-id") + 1]
    return "qwen35_27b" if "3.5" in mid else "qwen38"


def test_a_real_e1_formal_queue_qwen35_then_qwen38_progress_no_false_restart(tmp_path: Path) -> None:
    """Scenario A: Real run_e1_formal_queue switches qwen35_27b -> qwen38; Watchdog tracks qwen38 live
    attempt path and sees 0->1200->2400->4800 progress with ZERO false restarts."""
    rt = tmp_path / "full_rt"
    e1_rt = rt / "e1_two_27b"
    git_sha = _seed_passed_e1_gates(e1_rt)
    state_p = rt / "FULL_EXTENSION_QUEUE_STATE.json"
    full_state = load_or_init_full_queue_state(state_p, runtime_root=rt, git_sha=git_sha)
    items = read_jsonl(DIR_D_ROOT / "manifests" / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")

    restarts: list[str] = []
    patrol_records: list[dict[str, Any]] = []
    base_dt = datetime.now(timezone.utc)

    def _sim_runner(cmd: list[str], **kwargs: Any) -> None:
        m = _extract_model_key(cmd)
        out_dir = _extract_out_dir(cmd)
        pred_p = out_dir / "predictions.jsonl"
        f_state = kwargs["full_state"]
        f_path = kwargs["full_state_path"]
        f_sid = kwargs["full_stage_id"]

        # Simulate live subprocess PID recorded in FULL_EXTENSION_QUEUE_STATE.json
        fake_pid = 41001 if m == "qwen35_27b" else 42002
        f_state["child_pid"] = fake_pid
        f_state["stages"][f_sid]["pid"] = fake_pid
        atomic_write_json(f_path, f_state)

        disk_full = read_json(f_path)
        assert disk_full["current_model"] == m
        assert disk_full["current_stage"] == f"e1_formal_{m}"
        assert str(pred_p) == disk_full["current_output_path"]

        if m == "qwen35_27b":
            _write_valid_e1_rows(pred_p, model_key=m, git_sha=git_sha, items=items, count=4800)
            p = run_full_extension_watchdog_patrol(
                runtime_root=rt,
                now_utc=base_dt + timedelta(minutes=30),
                pid_alive_probe=lambda pid: pid in (os.getpid(), fake_pid),
                gpu_probe=lambda: {"available": True, "gpu_util_pct": 95.0, "gpu_mem_mib": 43000, "compute_apps": [{"pid": fake_pid, "used_memory_mib": 43000}]},
                restart_callback=lambda svc: restarts.append(svc),
            )
            patrol_records.append(p)
            assert p["current_model"] == "qwen35_27b"
            assert p["valid_records"] == 4800
            assert p["action"] == "NOOP_PROGRESS_VERIFIED"
        else:
            # Qwen3.8 streams progress across 3 consecutive 30-min patrols: 1200 -> 2400 -> 4800
            # Notice 1200 < 4800 (previous model's count)! Watchdog MUST reset baseline cleanly and NEVER false-restart!
            for step_idx, cnt in enumerate((1200, 2400, 4800), start=1):
                _write_valid_e1_rows(pred_p, model_key=m, git_sha=git_sha, items=items, count=cnt)
                p = run_full_extension_watchdog_patrol(
                    runtime_root=rt,
                    now_utc=base_dt + timedelta(minutes=30 * (step_idx + 1)),
                    pid_alive_probe=lambda pid: pid in (os.getpid(), fake_pid),
                    gpu_probe=lambda: {"available": True, "gpu_util_pct": 96.0, "gpu_mem_mib": 43000, "compute_apps": [{"pid": fake_pid, "used_memory_mib": 43000}]},
                    restart_callback=lambda svc: restarts.append(svc),
                )
                patrol_records.append(p)
                assert p["current_model"] == "qwen38"
                assert p["monitored_output_path"] == str(pred_p)
                assert p["valid_records"] == cnt
                assert p["progressed"] is True
                assert p["action"] == "NOOP_PROGRESS_VERIFIED"

    res = run_e1_formal_queue(
        ext_root=EXT_ROOT,
        direction_d_root=DIR_D_ROOT,
        config_path=E1_CFG,
        runtime_root=e1_rt,
        full_state=full_state,
        full_state_path=state_p,
        subprocess_runner=_sim_runner,
        retry_sleep_sec=0,
    )
    assert res["phase"] == "COMPLETED"
    assert restarts == []
    assert len(patrol_records) == 4


def test_b_real_e1_formal_queue_qwen38_genuine_stall_detected_by_watchdog(tmp_path: Path) -> None:
    """Scenario B: After Qwen3.5-27B completes, Qwen3.8-27B genuinely stalls at 50 rows ->
    Watchdog detects stall on Qwen3.8's live attempt path after 2 consecutive stalled patrols."""
    rt = tmp_path / "full_rt_stall"
    e1_rt = rt / "e1_two_27b"
    git_sha = _seed_passed_e1_gates(e1_rt)
    state_p = rt / "FULL_EXTENSION_QUEUE_STATE.json"
    full_state = load_or_init_full_queue_state(state_p, runtime_root=rt, git_sha=git_sha)
    items = read_jsonl(DIR_D_ROOT / "manifests" / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")

    restarts: list[str] = []
    qwen38_patrols: list[dict[str, Any]] = []
    base_dt = datetime.now(timezone.utc)

    def _sim_runner(cmd: list[str], **kwargs: Any) -> None:
        m = _extract_model_key(cmd)
        out_dir = _extract_out_dir(cmd)
        pred_p = out_dir / "predictions.jsonl"
        f_state = kwargs["full_state"]
        f_path = kwargs["full_state_path"]
        f_sid = kwargs["full_stage_id"]
        fake_pid = 51001 if m == "qwen35_27b" else 52002
        f_state["child_pid"] = fake_pid
        f_state["stages"][f_sid]["pid"] = fake_pid
        atomic_write_json(f_path, f_state)

        if m == "qwen35_27b":
            _write_valid_e1_rows(pred_p, model_key=m, git_sha=git_sha, items=items, count=4800)
            return

        # Qwen3.8 writes 50 valid rows, then freezes past grace window across 3 patrols!
        _write_valid_e1_rows(pred_p, model_key=m, git_sha=git_sha, items=items, count=50)
        p1 = run_full_extension_watchdog_patrol(
            runtime_root=rt,
            now_utc=base_dt + timedelta(minutes=20),
            pid_alive_probe=lambda pid: pid in (os.getpid(), fake_pid),
            gpu_probe=lambda: {"available": True, "gpu_util_pct": 0.0, "gpu_mem_mib": 43000, "compute_apps": []},
            restart_callback=lambda svc: restarts.append(svc),
        )
        # Patrol 2 (30 min later, still 50 rows, log grows, other PID uses GPU) -> stall_count=1
        (out_dir / "runner.log").write_text("spam\n" * 500, encoding="utf-8")
        p2 = run_full_extension_watchdog_patrol(
            runtime_root=rt,
            now_utc=base_dt + timedelta(minutes=50),
            pid_alive_probe=lambda pid: pid in (os.getpid(), fake_pid),
            gpu_probe=lambda: {"available": True, "gpu_util_pct": 99.0, "gpu_mem_mib": 44000, "compute_apps": [{"pid": 99999, "used_memory_mib": 44000}]},
            restart_callback=lambda svc: restarts.append(svc),
        )
        # Patrol 3 (30 min later, still 50 rows) -> stall_count=2 -> BOUNDED_RESTART_TRIGGERED!
        p3 = run_full_extension_watchdog_patrol(
            runtime_root=rt,
            now_utc=base_dt + timedelta(minutes=80),
            pid_alive_probe=lambda pid: pid in (os.getpid(), fake_pid),
            gpu_probe=lambda: {"available": True, "gpu_util_pct": 99.0, "gpu_mem_mib": 44000, "compute_apps": [{"pid": 99999, "used_memory_mib": 44000}]},
            restart_callback=lambda svc: restarts.append(svc),
        )
        qwen38_patrols.extend([p1, p2, p3])
        # Complete rows so queue finishes cleanly after test observations
        _write_valid_e1_rows(pred_p, model_key=m, git_sha=git_sha, items=items, count=4800)

    run_e1_formal_queue(
        ext_root=EXT_ROOT,
        direction_d_root=DIR_D_ROOT,
        config_path=E1_CFG,
        runtime_root=e1_rt,
        full_state=full_state,
        full_state_path=state_p,
        subprocess_runner=_sim_runner,
        retry_sleep_sec=0,
    )
    assert qwen38_patrols[0]["current_model"] == "qwen38"
    assert "e1_track_b_qwen38" in str(qwen38_patrols[0]["monitored_output_path"])
    assert qwen38_patrols[1]["action"] == "STALL_WARNING_OBSERVED"
    assert qwen38_patrols[1]["stall_count"] == 1
    assert qwen38_patrols[2]["action"] == "BOUNDED_RESTART_CONFIRMED"
    assert qwen38_patrols[2]["restart_outcome"] == "RESTART_CONFIRMED"
    assert restarts == ["uarcap-direction-d-ext-runner.service"]


def test_c_retry_isolated_attempt_dir_monitored_instead_of_stale_canonical(tmp_path: Path) -> None:
    """Scenario C: Canonical dir has 200 historical incomplete rows; Attempt 1 fails with 100 rows;
    Attempt 2 runs in a fresh isolated attempt dir with 10 -> 25 -> 4800 rows.
    Watchdog monitors Attempt 2 (NOT canonical 200 or Attempt 1's 100) and preserves canonical untouched!"""
    rt = tmp_path / "full_rt_retry"
    e1_rt = rt / "e1_two_27b"
    git_sha = _seed_passed_e1_gates(e1_rt)
    state_p = rt / "FULL_EXTENSION_QUEUE_STATE.json"
    full_state = load_or_init_full_queue_state(state_p, runtime_root=rt, git_sha=git_sha)
    items = read_jsonl(DIR_D_ROOT / "manifests" / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")

    # Seed incomplete canonical predictions.jsonl with 200 valid rows
    canon_dir = e1_rt / "formal" / "e1_track_b_qwen35_27b"
    _write_valid_e1_rows(canon_dir / "predictions.jsonl", model_key="qwen35_27b", git_sha=git_sha, items=items, count=200)

    attempts_seen: dict[str, list[Path]] = {"qwen35_27b": [], "qwen38": []}
    restarts: list[str] = []
    attempt2_patrols: list[dict[str, Any]] = []
    base_dt = datetime.now(timezone.utc)

    def _sim_runner(cmd: list[str], **kwargs: Any) -> None:
        m = _extract_model_key(cmd)
        out_dir = _extract_out_dir(cmd)
        pred_p = out_dir / "predictions.jsonl"
        attempts_seen[m].append(out_dir)

        if m == "qwen35_27b" and len(attempts_seen[m]) == 1:
            # Attempt 1 writes 100 rows, Watchdog records 100, then subprocess crashes!
            _write_valid_e1_rows(pred_p, model_key=m, git_sha=git_sha, items=items, count=100)
            p1 = run_full_extension_watchdog_patrol(
                runtime_root=rt,
                now_utc=base_dt + timedelta(minutes=10),
                pid_alive_probe=lambda pid: True,
                gpu_probe=lambda: {"available": True, "gpu_util_pct": 80.0, "gpu_mem_mib": 40000, "compute_apps": []},
                restart_callback=lambda svc: restarts.append(svc),
            )
            assert p1["monitored_output_path"] == str(pred_p)
            assert p1["valid_records"] == 100
            raise RuntimeError("TRANSIENT_CUDA_ERROR_ATTEMPT_1")

        if m == "qwen35_27b" and len(attempts_seen[m]) == 2:
            # Attempt 2 is a NEW isolated directory distinct from Attempt 1 and distinct from canonical!
            assert out_dir != attempts_seen[m][0]
            assert out_dir != canon_dir
            for step_i, cnt in enumerate((10, 25), start=1):
                _write_valid_e1_rows(pred_p, model_key=m, git_sha=git_sha, items=items, count=cnt)
                p = run_full_extension_watchdog_patrol(
                    runtime_root=rt,
                    now_utc=base_dt + timedelta(minutes=10 + 30 * step_i),
                    pid_alive_probe=lambda pid: True,
                    gpu_probe=lambda: {"available": True, "gpu_util_pct": 85.0, "gpu_mem_mib": 41000, "compute_apps": []},
                    restart_callback=lambda svc: restarts.append(svc),
                )
                attempt2_patrols.append(p)
                assert p["monitored_output_path"] == str(pred_p)
                assert p["valid_records"] == cnt
                assert p["progressed"] is True
                assert p["action"] == "NOOP_PROGRESS_VERIFIED"
            _write_valid_e1_rows(pred_p, model_key=m, git_sha=git_sha, items=items, count=4800)
            return

        _write_valid_e1_rows(pred_p, model_key=m, git_sha=git_sha, items=items, count=4800)

    res = run_e1_formal_queue(
        ext_root=EXT_ROOT,
        direction_d_root=DIR_D_ROOT,
        config_path=E1_CFG,
        runtime_root=e1_rt,
        full_state=full_state,
        full_state_path=state_p,
        subprocess_runner=_sim_runner,
        retry_sleep_sec=0,
    )
    assert res["phase"] == "COMPLETED"
    assert len(attempts_seen["qwen35_27b"]) == 2
    assert restarts == []
    assert len(attempt2_patrols) == 2
    # Prior canonical 200-row incomplete file was preserved under attempts/preserved_*
    preserved_dirs = list((canon_dir / "attempts").glob("preserved_*"))
    assert len(preserved_dirs) >= 1
    assert sum(1 for _ in (preserved_dirs[0] / "predictions.jsonl").open("rb")) == 200


def test_d_stage_reentry_resets_started_utc_record_baseline_and_updates_retries(tmp_path: Path) -> None:
    """Scenario D: Re-entering a failed stage refreshes stage_started_utc, resets valid_records=0,
    preserves incremented retry count, and resets Watchdog baseline cleanly."""
    rt = tmp_path / "full_rt_reentry"
    state_p = rt / "FULL_EXTENSION_QUEUE_STATE.json"
    st = load_or_init_full_queue_state(state_p, runtime_root=rt, git_sha="b" * 40)

    old_start = "2026-12-04T10:00:00+00:00"
    att1 = rt / "e2_real_disp" / "formal" / "track_b_real_disp_mistral" / "attempts" / "attempt_1"
    att2 = rt / "e2_real_disp" / "formal" / "track_b_real_disp_mistral" / "attempts" / "attempt_2"
    att1.mkdir(parents=True, exist_ok=True)
    att2.mkdir(parents=True, exist_ok=True)

    set_active_stage(
        st, state_p, phase="E2_TRACK_B_FORMAL", stage_id="e2_track_b_formal_mistral",
        model="mistral", expected_records=2400, output_path=str(att1 / "predictions.jsonl"),
        attempt_dir=str(att1), retries=0, reset_attempt=True,
    )
    st["stages"]["e2_track_b_formal_mistral"]["started_utc"] = old_start
    st["stages"]["e2_track_b_formal_mistral"]["valid_records"] = 350
    st["stage_started_utc"] = old_start
    atomic_write_json(state_p, st)

    # Mark failed -> retries becomes 1
    mark_stage_outcome(st, state_p, stage_id="e2_track_b_formal_mistral", status="FAILED", failure_reason="OOM_1")
    assert st["stages"]["e2_track_b_formal_mistral"]["retries"] == 1

    # Re-enter stage with attempt_2
    set_active_stage(
        st, state_p, phase="E2_TRACK_B_FORMAL", stage_id="e2_track_b_formal_mistral",
        model="mistral", expected_records=2400, output_path=str(att2 / "predictions.jsonl"),
        attempt_dir=str(att2), retries=1, reset_attempt=True,
    )
    reloaded = read_json(state_p)
    entry = reloaded["stages"]["e2_track_b_formal_mistral"]
    assert entry["started_utc"] != old_start
    assert entry["valid_records"] == 0
    assert entry["retries"] == 1
    assert reloaded["retries"] == 1
    assert reloaded["current_output_path"] == str(att2 / "predictions.jsonl")

    # Watchdog sees re-entry as fresh stage/attempt with grace window intact
    now_dt = datetime.fromisoformat(entry["started_utc"])
    p1 = run_full_extension_watchdog_patrol(
        runtime_root=rt, now_utc=now_dt + timedelta(seconds=60),
        pid_alive_probe=lambda pid: True,
        gpu_probe=lambda: {"available": True, "gpu_util_pct": 10.0, "gpu_mem_mib": 20000, "compute_apps": []},
        dry_run=True,
    )
    assert p1["action"] == "NOOP_PROGRESS_VERIFIED"
    p2 = run_full_extension_watchdog_patrol(
        runtime_root=rt, now_utc=now_dt + timedelta(seconds=300),
        pid_alive_probe=lambda pid: True,
        gpu_probe=lambda: {"available": True, "gpu_util_pct": 10.0, "gpu_mem_mib": 20000, "compute_apps": []},
        dry_run=True,
    )
    assert p2["action"] == "NOOP_MODEL_LOAD_GRACE"


def _all_pass_hooks_base() -> dict[str, Any]:
    return {
        "wait_original_d": lambda: {"ready": True},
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
        "e1_preflight": lambda: {"overall_passed": True, "status": "PREFLIGHT_PASS"},
        "e1_replay_smoke": lambda: {"overall_passed": True},
        "e1_swap_smoke": lambda: {"overall_passed": True},
        "e1_formal_queue": lambda: {
            "phase": "COMPLETED",
            "tasks": {
                "e1_track_b_qwen35_27b": {"status": "COMPLETED", "validation": {"passed": True}},
                "e1_track_b_qwen38": {"status": "COMPLETED", "validation": {"passed": True}},
            },
        },
        "e1_analyze": lambda: {"status": "COMPLETED", "e1_2model_analysis_written": True},
        "e2_preflight": lambda: {"overall_passed": True},
        "e2_track_a": lambda **_: {"status": "COMPLETED", "visual_parity": {"passed": True}, "validation": {"passed": True}},
        "e2_track_b": lambda **_: {
            "overall_status": "COMPLETED",
            "models": {m: {"status": "COMPLETED", "validation": {"passed": True}} for m in E2_TRACK_B_ORDER},
        },
        "e2_analyze": lambda: {
            "overall_complete": True,
            "complete_5model_claim_permitted": True,
            "track_a": {"status": "ANALYZED"},
            "track_b": {"status": "ANALYZED", "models_analyzed": list(E2_TRACK_B_ORDER)},
        },
    }


def test_e_final_completion_requires_original_d_scientific_and_historical_artifacts(tmp_path: Path) -> None:
    """Scenario E: Original D exited ('COMPLETED') and all extension hooks passed, BUT original D
    scientific artifacts (or required historical artifacts) are incomplete -> MUST NOT emit COMPLETED!"""
    # E-1: Original D scientific artifacts missing
    rt1 = tmp_path / "rt_orig_d_incomplete"
    hooks1 = _all_pass_hooks_base()
    hooks1["check_original_d_scientific"] = lambda: {
        "original_d_queue_phase": "COMPLETED",
        "track_a_scientifically_complete": False,
        "track_b_3model_scientifically_complete": True,
        "fully_scientifically_complete": False,
    }
    rec1, rc1 = run_full_extension_orchestrator(
        ext_root=EXT_ROOT, direction_d_root=DIR_D_ROOT,
        e1_config_path=E1_CFG, full_config_path=FULL_CFG,
        runtime_root=rt1, stage_hooks=hooks1,
    )
    assert rc1 == EXIT_PARTIAL_OR_TASK_FAILURE
    assert rec1["phase"] == "PARTIAL_FAILURE"
    assert "ORIGINAL_D_SCIENTIFIC_ARTIFACTS_INCOMPLETE" in rec1["external_dependency_failures"]
    assert not (rt1 / "FINAL_COMPLETION_RECEIPT.json").exists()
    assert (rt1 / "PARTIAL_FAILURE_RECEIPT.json").exists()

    # E-2: Required historical Package 2 / Track A artifacts incomplete
    rt2 = tmp_path / "rt_hist_incomplete"
    hooks2 = _all_pass_hooks_base()
    hooks2["check_historical_artifacts"] = lambda: {"all_ready": False}
    rec2, rc2 = run_full_extension_orchestrator(
        ext_root=EXT_ROOT, direction_d_root=DIR_D_ROOT,
        e1_config_path=E1_CFG, full_config_path=FULL_CFG,
        runtime_root=rt2, stage_hooks=hooks2,
    )
    assert rc2 == EXIT_PARTIAL_OR_TASK_FAILURE
    assert rec2["phase"] == "PARTIAL_FAILURE"
    assert "REQUIRED_HISTORICAL_ARTIFACTS_INCOMPLETE" in rec2["external_dependency_failures"]
    assert not (rt2 / "FINAL_COMPLETION_RECEIPT.json").exists()


def test_f_recovery_run_archives_prior_failure_receipt_leaving_single_authoritative_terminal_receipt(tmp_path: Path) -> None:
    """Scenario F: Run 1 fails -> PARTIAL_FAILURE_RECEIPT.json; Run 2 recovers and succeeds ->
    old PARTIAL_FAILURE_RECEIPT.json is archived to receipt_history/ and ONLY FINAL_COMPLETION_RECEIPT.json
    exists at top-level runtime_root!"""
    rt = tmp_path / "rt_recover_receipts"

    # Run 1: e1_analyze fails -> PARTIAL_FAILURE_RECEIPT.json at top-level
    hooks_fail = _all_pass_hooks_base()
    hooks_fail["e1_analyze"] = lambda: (_ for _ in ()).throw(RuntimeError("TRANSIENT_ANALYZE_ERR"))
    rec1, rc1 = run_full_extension_orchestrator(
        ext_root=EXT_ROOT, direction_d_root=DIR_D_ROOT,
        e1_config_path=E1_CFG, full_config_path=FULL_CFG,
        runtime_root=rt, stage_hooks=hooks_fail,
    )
    assert rc1 == EXIT_PARTIAL_OR_TASK_FAILURE
    assert rec1["phase"] == "PARTIAL_FAILURE"
    top_receipts_r1 = [n for n in TERMINAL_RECEIPT_FILENAMES if (rt / n).exists()]
    assert top_receipts_r1 == ["PARTIAL_FAILURE_RECEIPT.json"]

    # Run 2: Recovery succeeds -> old failure receipt archived, ONLY FINAL_COMPLETION_RECEIPT.json remains at top-level!
    rec2, rc2 = run_full_extension_orchestrator(
        ext_root=EXT_ROOT, direction_d_root=DIR_D_ROOT,
        e1_config_path=E1_CFG, full_config_path=FULL_CFG,
        runtime_root=rt, stage_hooks=_all_pass_hooks_base(),
    )
    assert rc2 == EXIT_OK
    assert rec2["phase"] == "COMPLETED"
    top_receipts_r2 = [n for n in TERMINAL_RECEIPT_FILENAMES if (rt / n).exists()]
    assert top_receipts_r2 == ["FINAL_COMPLETION_RECEIPT.json"]
    archived = list((rt / "receipt_history").glob("*_PARTIAL_FAILURE_RECEIPT.json"))
    assert len(archived) == 1
    assert len(rec2["archived_prior_receipts"]) >= 1
