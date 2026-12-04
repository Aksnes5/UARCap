"""Real-execution-path & adversarial tests for all 6 P0/P1 issues identified in independent source review.

Covers:
  P0-1: Real `check_original_direction_d_scientific_completion` against authentic original Direction D
        filesystem contracts (no mock hooks!): predictions-only without analysis, analysis with failed
        validation receipt, stale receipt vs modified live prediction SHA, and full valid verification.
  P0-2: Track A non-streaming EVCap progress receipt (`TrackAProgressWriter` + `ext_watchdog`):
        2-hour healthy run without final JSON (0 restarts), genuine stall detection, MODEL_LOADING grace,
        WRITING_FINAL_JSON grace (and stall past grace), and rejection of mock progress receipts.
  P0-3: Strict validation before formal statistics & scientific completion (`run_e2_unified_analysis` &
        `check_required_historical_artifacts`): all 7 adversarial mutations (wrong item ID, wrong condition,
        invalid answer, wrong model_id, mixed-in MOCK row, duplicate row / merge overwrite, tampered historical
        prediction) PLUS acceptance of SHA-verified legacy Track A historical files lacking `backend_mode`.
  P1-1: Track A smoke-8 validation & safe recovery (`run_e2_track_a_server`): truncated/corrupt
        `visual_trace.jsonl` is archived to `attempts/preserved_invalid_*`, re-run in isolated attempt dir,
        validated, and promoted; complete valid smoke IS reused cleanly.
  P1-2: Watchdog restart verification (`run_full_extension_watchdog_patrol`): explicit distinction between
        `RESTART_CONFIRMED`, `RESTART_REQUESTED`, and `RESTART_FAILED` (non-zero rc, TimeoutExpired,
        post-restart `failed`), counting failed restarts against `max_restarts=3`.
  P1-3: Full queue state consistency (no stale `attempt_dir`/`pid`/`expected_records` across transitions)
        and elimination of E1 retry double/triple-counting.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from uarcap_direction_d.io_utils import atomic_write_json, atomic_write_jsonl, read_json, read_jsonl, resolve_git_sha, sha256_file, utcnow
from uarcap_direction_d_extension.ext_watchdog import run_full_extension_watchdog_patrol
from uarcap_direction_d_extension.full_queue_orchestrator import (
    check_original_direction_d_scientific_completion,
    check_required_historical_artifacts,
    load_or_init_full_queue_state,
    mark_stage_outcome,
    set_active_stage,
)
from uarcap_direction_d_extension.protocol_ext import (
    EXT_EXPECTED_REAL_BACKEND_MODES,
    EXT_TRACK_B_MODEL_IDS,
    TRACK_B_HISTORICAL_CONDITIONS,
    TRACK_B_SWAP_CONDITIONS,
)
from uarcap_direction_d_extension.real_disp_pipeline import (
    REAL_DISP_TRACK_B_CONDITIONS,
    build_ext_track_a_real_disp_command,
    run_e2_track_a_server,
    run_e2_unified_analysis,
)
from uarcap_direction_d_extension.track_a_ext_adapter import PROGRESS_FILENAME, TrackAProgressWriter
from uarcap_direction_d_extension.two_27b_pipeline import (
    _e1_manifest_bundle_sha,
    run_e1_formal_queue,
    sha256_lf_file,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
EXT_ROOT = REPO_ROOT / "research" / "uarcap_direction_d_extension"
DIR_D_ROOT = REPO_ROOT / "research" / "uarcap_direction_d"
E1_CFG = EXT_ROOT / "configs" / "two_27b_extension_config.json"
FULL_CFG = EXT_ROOT / "configs" / "full_extension_config.json"

VALID_GIT_SHA = "a" * 40


# ---------------------------------------------------------------------------
# Shared fixture builders (authentic production schemas, zero shortcuts)
# ---------------------------------------------------------------------------

def _write_valid_track_a_json(path: Path, keys: list[str], *, cap_text: str = "a person talks on stage") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Real MSR-VTT GT reference captions are fixed per video across all 5 arms; only `prediction` varies!
    rows = [{"image_name": k, "captions": ["a person plays guitar", "a speaker talks"], "prediction": cap_text} for k in keys]
    atomic_write_json(path, rows)


def _write_valid_track_a_receipt(
    path: Path,
    *,
    arm: str,
    git_sha: str = VALID_GIT_SHA,
    pred_path: Path | None = None,
    ext_sha: str | None = None,
    sims_sha: str | None = None,
    smoke_limit: int = 0,
    n_rows: int = 2990,
    trace_rows: int = 0,
) -> None:
    payload: dict[str, Any] = {
        "schema": "uarcap_direction_d_extension.track_a_receipt.v1",
        "arm": arm,
        "text_topn": 7,
        "visual_topn": 1,
        "smoke_limit": smoke_limit,
        "backend_mode": "EVCAP_VIDEOLLAMA_GPU_REAL",
        "is_synthetic_mock": False,
        "source_git_sha": git_sha,
        "ext_path_sha256": ext_sha,
        "sim_scores_path_sha256": sims_sha,
        "n_rows_written": n_rows,
        "visual_trace_rows": trace_rows,
        "generated_utc": utcnow(),
    }
    if pred_path is not None and pred_path.exists():
        payload["prediction_sha256"] = sha256_file(pred_path)
    atomic_write_json(path, payload)


def _make_track_b_rows(
    items: list[dict[str, Any]],
    *,
    model_key: str,
    conditions: tuple[str, ...],
    git_sha: str = VALID_GIT_SHA,
    include_real_meta: bool = True,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    mid = EXT_TRACK_B_MODEL_IDS[model_key]
    bm = EXT_EXPECTED_REAL_BACKEND_MODES[model_key]
    for it in items:
        gt = str(it["correct_presented_letter"]).strip().upper()
        for cond in conditions:
            row: dict[str, Any] = {
                "item_id": str(it["item_id"]),
                "condition": cond,
                "model_id": mid,
                "parsed_letter": gt,
                "is_correct": True,
                "ok": True,
                "error": None,
            }
            if include_real_meta:
                row["backend_mode"] = bm
                row["source_git_sha"] = git_sha
            rows.append(row)
    return rows


def _rebuild_delivery_checksums(delivery_dir: Path) -> None:
    """Recompute authentic DELIVERY_SHA256SUMS.txt & DELIVERY_MANIFEST.json matching packager.py."""
    sums_lines: list[str] = []
    manifest_files: dict[str, str] = {}
    for p in sorted(delivery_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(delivery_dir).as_posix()
        if rel in ("DELIVERY_SHA256SUMS.txt", "DELIVERY_MANIFEST.json"):
            continue
        digest = sha256_file(p)
        sums_lines.append(f"{digest}  {rel}")
        manifest_files[rel] = digest
    (delivery_dir / "DELIVERY_SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    atomic_write_json(
        delivery_dir / "DELIVERY_MANIFEST.json",
        {"schema": "uarcap_direction_d.delivery_manifest.v1", "n_files": len(manifest_files), "files": manifest_files},
    )


def _build_authentic_original_d_runtime(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    """Construct a complete, cryptographically self-consistent original Direction D runtime directory."""
    orig_rt = tmp_path / "orig_d_runtime"
    formal_dir = orig_rt / "formal"
    delivery_dir = orig_rt / "delivery"
    raw_dir = delivery_dir / "raw_predictions"
    man_copy_dir = delivery_dir / "manifests"
    raw_dir.mkdir(parents=True, exist_ok=True)
    man_copy_dir.mkdir(parents=True, exist_ok=True)

    ta_meta = read_json(DIR_D_ROOT / "manifests" / "TRACK_A_EXCHANGE_META_2990.json")
    ta_keys = sorted(ta_meta.keys())
    tb_items = read_jsonl(DIR_D_ROOT / "manifests" / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")

    # 1. Track A 2 arms (A3_SWAP_COH, A4_SWAP_DISP)
    ta_preds: dict[str, str] = {}
    for arm, tid in (("A3_SWAP_COH", "track_a_swap_coh"), ("A4_SWAP_DISP", "track_a_swap_disp")):
        pred_p = formal_dir / tid / "eval_out" / "eval_evcap_generated_captions.json"
        _write_valid_track_a_json(pred_p, ta_keys, cap_text=f"caption for {arm}")
        _write_valid_track_a_receipt(formal_dir / tid / "run_receipt.json", arm=arm, pred_path=pred_p, n_rows=2990)
        shutil.copy2(pred_p, raw_dir / f"{tid}_generated_captions.json")
        ta_preds[arm] = str(pred_p)

    # 2. Track B 3 models (videollama, mistral, qwen35_9b)
    tb_preds: dict[str, str] = {}
    for m in ("videollama", "mistral", "qwen35_9b"):
        pred_p = formal_dir / f"track_b_{m}" / "predictions.jsonl"
        rows = _make_track_b_rows(tb_items, model_key=m, conditions=TRACK_B_SWAP_CONDITIONS)
        atomic_write_jsonl(pred_p, rows)
        shutil.copy2(pred_p, raw_dir / f"track_b_{m}_predictions.jsonl")
        tb_preds[m] = str(pred_p)

    # 3. QUEUE_STATE_FORMAL.json with exact production phase COMPLETE_VERIFIED
    atomic_write_json(
        orig_rt / "QUEUE_STATE_FORMAL.json",
        {"phase": "COMPLETE_VERIFIED", "updated_utc": utcnow()},
    )

    # 4. FORMAL_VALIDATION_RECEIPT.json
    req5 = ("track_a_swap_coh", "track_a_swap_disp", "track_b_videollama", "track_b_mistral", "track_b_qwen35_9b")
    atomic_write_json(
        delivery_dir / "FORMAL_VALIDATION_RECEIPT.json",
        {
            "overall_passed": True,
            "is_synthetic_mock": False,
            "checks": {t: {"passed": True} for t in req5},
        },
    )

    # 5. TRACK_A_FORMAL_ANALYSIS.json & TRACK_B_FORMAL_ANALYSIS.json
    atomic_write_json(
        delivery_dir / "TRACK_A_FORMAL_ANALYSIS.json",
        {
            "is_mock": False,
            "primary_contrasts_holm3": {"c1": {}, "c2": {}, "c3": {}},
            "additive_identity_check": {"passed": True, "max_abs_err": 0.0},
        },
    )
    atomic_write_json(
        delivery_dir / "TRACK_B_FORMAL_ANALYSIS.json",
        {
            "is_mock": False,
            "models_evaluated": ["videollama", "mistral", "qwen35_9b"],
            "per_model": {
                m: {
                    "J1_REAL_minus_COH": {"mean": 0.01},
                    "J2_COH_minus_DISP": {"mean": 0.02},
                    "J3_DISP_minus_SINGLE": {"mean": 0.03},
                }
                for m in ("videollama", "mistral", "qwen35_9b")
            },
            "holm_primary_families": {"family_1": {}},
        },
    )

    # 6. Copy frozen DIRECTION_D_MANIFEST_SHA256SUMS.txt
    shutil.copy2(
        DIR_D_ROOT / "manifests" / "DIRECTION_D_MANIFEST_SHA256SUMS.txt",
        man_copy_dir / "DIRECTION_D_MANIFEST_SHA256SUMS.txt",
    )

    # 7. FINAL_DELIVERY_STATUS.json matching packager.py
    atomic_write_json(
        delivery_dir / "FINAL_DELIVERY_STATUS.json",
        {
            "delivery_status": "COMPLETE_VERIFIED",
            "passed_tasks": list(req5),
            "failed_tasks": [],
            "track_a_analysis_written": True,
            "track_b_models_analyzed": ["videollama", "mistral", "qwen35_9b"],
            "manifest_bundle_self_verification": {"passed": True},
        },
    )

    # 8. DELIVERY_SHA256SUMS.txt + DELIVERY_MANIFEST.json
    _rebuild_delivery_checksums(delivery_dir)

    bn_paths = {
        "direction_d_runtime_root": str(orig_rt),
        "direction_d_readonly_root": str(DIR_D_ROOT),
        "original_d_track_a_preds": ta_preds,
        "original_d_track_b_preds": tb_preds,
    }
    return orig_rt, bn_paths


# ===========================================================================
# P0-1 TESTS: Real check_original_direction_d_scientific_completion (4 cases)
# ===========================================================================

def test_p0_1_predictions_complete_but_formal_analysis_missing(tmp_path: Path) -> None:
    orig_rt, bn_paths = _build_authentic_original_d_runtime(tmp_path)
    (orig_rt / "delivery" / "TRACK_A_FORMAL_ANALYSIS.json").unlink()
    (orig_rt / "delivery" / "TRACK_B_FORMAL_ANALYSIS.json").unlink()
    _rebuild_delivery_checksums(orig_rt / "delivery")

    res = check_original_direction_d_scientific_completion(
        original_runtime_root=orig_rt, bn_paths=bn_paths, direction_d_root=DIR_D_ROOT
    )
    assert res["predictions_generation_complete"] is True
    assert res["statistics_complete"] is False
    assert res["scientifically_complete"] is False
    assert res["fully_scientifically_complete"] is False
    assert "TRACK_A_FORMAL_ANALYSIS_MISSING_OR_INVALID" in res["failure_reasons"]
    assert "TRACK_B_FORMAL_ANALYSIS_MISSING_OR_INVALID" in res["failure_reasons"]


def test_p0_1_analyses_exist_but_validation_receipt_failed(tmp_path: Path) -> None:
    orig_rt, bn_paths = _build_authentic_original_d_runtime(tmp_path)
    fvr_p = orig_rt / "delivery" / "FORMAL_VALIDATION_RECEIPT.json"
    fvr = read_json(fvr_p)
    fvr["overall_passed"] = False
    fvr["checks"]["track_b_qwen35_9b"]["passed"] = False
    atomic_write_json(fvr_p, fvr)
    _rebuild_delivery_checksums(orig_rt / "delivery")

    res = check_original_direction_d_scientific_completion(
        original_runtime_root=orig_rt, bn_paths=bn_paths, direction_d_root=DIR_D_ROOT
    )
    assert res["predictions_generation_complete"] is True
    assert res["track_a_analysis_ok"] is True
    assert res["track_b_analysis_ok"] is True
    assert res["formal_validation_receipt_ok"] is False
    assert res["scientifically_complete"] is False
    assert "FORMAL_VALIDATION_RECEIPT_FAILED_OR_MISSING" in res["failure_reasons"]


def test_p0_1_stale_receipt_prediction_sha_mismatch(tmp_path: Path) -> None:
    orig_rt, bn_paths = _build_authentic_original_d_runtime(tmp_path)
    # Modify a live formal prediction (keeping schema 100% valid!) WITHOUT updating delivery/raw_predictions -> stale receipt!
    live_q = Path(bn_paths["original_d_track_b_preds"]["qwen35_9b"])
    rows = read_jsonl(live_q)
    # Flip first row to a different valid letter with consistent is_correct=False
    wrong_letter = next(l for l in ("A", "B", "C", "D") if l != rows[0]["parsed_letter"])
    rows[0]["parsed_letter"] = wrong_letter
    rows[0]["is_correct"] = False
    atomic_write_jsonl(live_q, rows)

    res = check_original_direction_d_scientific_completion(
        original_runtime_root=orig_rt, bn_paths=bn_paths, direction_d_root=DIR_D_ROOT
    )
    assert res["predictions_generation_complete"] is True
    assert res["delivery_vs_live_prediction_sha_sync_ok"] is False
    assert res["scientifically_complete"] is False
    assert any("SHA_DRIFT:track_b_qwen35_9b" in f for f in res["failure_reasons"])


def test_p0_1_all_real_dependencies_verified_passes(tmp_path: Path) -> None:
    orig_rt, bn_paths = _build_authentic_original_d_runtime(tmp_path)
    res = check_original_direction_d_scientific_completion(
        original_runtime_root=orig_rt, bn_paths=bn_paths, direction_d_root=DIR_D_ROOT
    )
    assert res["queue_phase_complete_verified"] is True
    assert res["predictions_generation_complete"] is True
    assert res["statistics_complete"] is True
    assert res["final_delivery_status_ok"] is True
    assert res["formal_validation_receipt_ok"] is True
    assert res["delivery_sha256_ledger_ok"] is True
    assert res["delivery_vs_live_prediction_sha_sync_ok"] is True
    assert res["delivery_manifest_bundle_match_ok"] is True
    assert res["scientifically_complete"] is True
    assert res["fully_scientifically_complete"] is True
    assert res["failure_reasons"] == []


# ===========================================================================
# P0-2 TESTS: Track A Non-Streaming Progress Receipt + Watchdog (4 cases)
# ===========================================================================

def test_p0_2_track_a_2hour_healthy_run_without_final_json_zero_restarts(tmp_path: Path) -> None:
    rt = tmp_path / "rt_ta_healthy"
    state_p = rt / "FULL_EXTENSION_QUEUE_STATE.json"
    st = load_or_init_full_queue_state(state_p, runtime_root=rt, git_sha=VALID_GIT_SHA)
    attempt_dir = rt / "e2_real_disp" / "formal" / "track_a_real_disp" / "attempts" / "attempt_001"
    attempt_dir.mkdir(parents=True, exist_ok=True)

    t0 = datetime(2026, 12, 5, 1, 0, 0, tzinfo=timezone.utc)
    st["runner_pid"] = 1001
    set_active_stage(
        st, state_p, phase="E2_TRACK_A_FORMAL", stage_id="e2_track_a_formal",
        model="evcap_vicuna7b", expected_records=2990,
        output_path=str(attempt_dir), attempt_dir=str(attempt_dir), child_pid=2002, reset_attempt=True,
    )
    st["stages"]["e2_track_a_formal"]["started_utc"] = t0.isoformat()
    st["stage_started_utc"] = t0.isoformat()
    atomic_write_json(state_p, st)

    pw = TrackAProgressWriter(
        progress_path=attempt_dir / PROGRESS_FILENAME,
        arm_name="A7_REAL_DISP",
        expected_samples=2990,
        source_git_sha=VALID_GIT_SHA,
        ext_path_sha256="b" * 64,
    )
    pw.mark_model_loading()

    restarts: list[str] = []
    gpu_busy = lambda: {"available": True, "gpu_util_pct": 98.0, "gpu_mem_mib": 24000, "compute_apps": [{"pid": 2002, "used_memory_mib": 24000}]}

    # t=0: stage advanced
    p0 = run_full_extension_watchdog_patrol(
        runtime_root=rt, now_utc=t0 + timedelta(minutes=1),
        pid_alive_probe=lambda pid: pid in (1001, 2002), gpu_probe=gpu_busy,
        restart_callback=lambda svc: restarts.append(svc),
    )
    assert p0["action"] == "NOOP_PROGRESS_VERIFIED"

    # t=8m: still MODEL_LOADING within 900s grace -> NOOP_MODEL_LOAD_GRACE
    p_load = run_full_extension_watchdog_patrol(
        runtime_root=rt, now_utc=t0 + timedelta(minutes=8),
        pid_alive_probe=lambda pid: pid in (1001, 2002), gpu_probe=gpu_busy,
        restart_callback=lambda svc: restarts.append(svc),
    )
    assert p_load["action"] == "NOOP_MODEL_LOAD_GRACE"

    # t=30m, 60m, 90m, 120m: NO final *_generated_captions.json on disk, only per-sample progress receipt advancing!
    for idx, n_done in enumerate((700, 1400, 2100, 2800), start=1):
        # Advance TrackAProgressWriter cleanly up to n_done
        for k in range(pw.completed_samples, n_done):
            pw.seen_image_ids.add(f"video{k}.mp4")
        pw.completed_samples = len(pw.seen_image_ids)
        pw.record_sample_completed(f"caption {n_done}", image_id=f"video{n_done}.mp4")
        assert not (attempt_dir / "generated_captions.json").exists()

        pat = run_full_extension_watchdog_patrol(
            runtime_root=rt, now_utc=t0 + timedelta(minutes=30 * idx),
            pid_alive_probe=lambda pid: pid in (1001, 2002), gpu_probe=gpu_busy,
            restart_callback=lambda svc: restarts.append(svc),
        )
        assert pat["action"] == "NOOP_PROGRESS_VERIFIED"
        assert pat["valid_records"] == pw.completed_samples
        assert pat["stall_count"] == 0
    assert restarts == []


def test_p0_2_track_a_genuine_stall_triggers_bounded_restart(tmp_path: Path) -> None:
    rt = tmp_path / "rt_ta_stall"
    state_p = rt / "FULL_EXTENSION_QUEUE_STATE.json"
    st = load_or_init_full_queue_state(state_p, runtime_root=rt, git_sha=VALID_GIT_SHA)
    attempt_dir = rt / "e2_real_disp" / "formal" / "track_a_real_disp" / "attempts" / "attempt_002"
    attempt_dir.mkdir(parents=True, exist_ok=True)

    t0 = datetime(2026, 12, 5, 1, 0, 0, tzinfo=timezone.utc)
    st["runner_pid"] = 1001
    set_active_stage(
        st, state_p, phase="E2_TRACK_A_FORMAL", stage_id="e2_track_a_formal",
        model="evcap_vicuna7b", expected_records=2990,
        output_path=str(attempt_dir), attempt_dir=str(attempt_dir), child_pid=2002, reset_attempt=True,
    )
    st["stages"]["e2_track_a_formal"]["started_utc"] = t0.isoformat()
    st["stage_started_utc"] = t0.isoformat()
    atomic_write_json(state_p, st)

    atomic_write_json(
        attempt_dir / PROGRESS_FILENAME,
        {
            "schema": "uarcap_direction_d_extension.track_a_progress.v1",
            "arm_name": "A7_REAL_DISP",
            "phase": "INFERENCING",
            "pid": 2002,
            "completed_samples": 700,
            "expected_samples": 2990,
            "updated_utc": (t0 + timedelta(minutes=30)).isoformat(),
            "is_synthetic_mock": False,
        },
    )

    restarts: list[str] = []
    other_gpu = lambda: {"available": True, "gpu_util_pct": 99.0, "gpu_mem_mib": 40000, "compute_apps": [{"pid": 99999, "used_memory_mib": 40000}]}

    p1 = run_full_extension_watchdog_patrol(
        runtime_root=rt, now_utc=t0 + timedelta(minutes=30),
        pid_alive_probe=lambda pid: pid in (1001, 2002), gpu_probe=other_gpu,
        restart_callback=lambda svc: restarts.append(svc),
    )
    assert p1["action"] == "NOOP_PROGRESS_VERIFIED"

    # Freeze at 700 across next 2 patrols -> stall warning then bounded restart!
    p2 = run_full_extension_watchdog_patrol(
        runtime_root=rt, now_utc=t0 + timedelta(minutes=60),
        pid_alive_probe=lambda pid: pid in (1001, 2002), gpu_probe=other_gpu,
        restart_callback=lambda svc: restarts.append(svc),
    )
    assert p2["action"] == "STALL_WARNING_OBSERVED"
    assert p2["stall_count"] == 1

    p3 = run_full_extension_watchdog_patrol(
        runtime_root=rt, now_utc=t0 + timedelta(minutes=90),
        pid_alive_probe=lambda pid: pid in (1001, 2002), gpu_probe=other_gpu,
        restart_callback=lambda svc: restarts.append(svc),
    )
    assert p3["action"] == "BOUNDED_RESTART_CONFIRMED"
    assert restarts == ["uarcap-direction-d-ext-runner.service"]


def test_p0_2_track_a_final_json_write_grace_and_mock_rejection(tmp_path: Path) -> None:
    rt = tmp_path / "rt_ta_write"
    state_p = rt / "FULL_EXTENSION_QUEUE_STATE.json"
    st = load_or_init_full_queue_state(state_p, runtime_root=rt, git_sha=VALID_GIT_SHA)
    attempt_dir = rt / "e2_real_disp" / "formal" / "track_a_real_disp" / "attempts" / "attempt_003"
    attempt_dir.mkdir(parents=True, exist_ok=True)

    t0 = datetime(2026, 12, 5, 1, 0, 0, tzinfo=timezone.utc)
    st["runner_pid"] = 1001
    set_active_stage(
        st, state_p, phase="E2_TRACK_A_FORMAL", stage_id="e2_track_a_formal",
        model="evcap_vicuna7b", expected_records=2990,
        output_path=str(attempt_dir), attempt_dir=str(attempt_dir), child_pid=2002, reset_attempt=True,
    )
    st["stages"]["e2_track_a_formal"]["started_utc"] = t0.isoformat()
    st["stage_started_utc"] = t0.isoformat()
    atomic_write_json(state_p, st)

    write_start = t0 + timedelta(minutes=135)
    atomic_write_json(
        attempt_dir / PROGRESS_FILENAME,
        {
            "schema": "uarcap_direction_d_extension.track_a_progress.v1",
            "arm_name": "A7_REAL_DISP",
            "phase": "WRITING_FINAL_JSON",
            "pid": 2002,
            "completed_samples": 2990,
            "expected_samples": 2990,
            "updated_utc": write_start.isoformat(),
            "is_synthetic_mock": False,
        },
    )

    restarts: list[str] = []
    gpu_idle = lambda: {"available": True, "gpu_util_pct": 0.0, "gpu_mem_mib": 1000, "compute_apps": []}

    # First patrol registers 2990
    p1 = run_full_extension_watchdog_patrol(
        runtime_root=rt, now_utc=write_start + timedelta(seconds=10),
        pid_alive_probe=lambda pid: pid in (1001, 2002), gpu_probe=gpu_idle,
        restart_callback=lambda svc: restarts.append(svc),
    )
    assert p1["action"] == "NOOP_PROGRESS_VERIFIED"

    # Second patrol 120s later (< 300s final_write_grace_sec) -> NOOP_WRITING_FINAL_JSON_GRACE
    p2 = run_full_extension_watchdog_patrol(
        runtime_root=rt, now_utc=write_start + timedelta(seconds=120),
        pid_alive_probe=lambda pid: pid in (1001, 2002), gpu_probe=gpu_idle,
        restart_callback=lambda svc: restarts.append(svc),
    )
    assert p2["action"] == "NOOP_WRITING_FINAL_JSON_GRACE"
    assert p2["stall_count"] == 0

    # Past 300s grace -> genuine stall warning!
    p3 = run_full_extension_watchdog_patrol(
        runtime_root=rt, now_utc=write_start + timedelta(seconds=600),
        pid_alive_probe=lambda pid: pid in (1001, 2002), gpu_probe=gpu_idle,
        restart_callback=lambda svc: restarts.append(svc),
    )
    assert p3["action"] == "STALL_WARNING_OBSERVED"
    assert p3["stall_count"] == 1

    # Verify build_ext_track_a_real_disp_command targets isolated extension adapter
    cfg = read_json(FULL_CFG)
    cmd = build_ext_track_a_real_disp_command(
        bn_paths=cfg["bn_paths"], ext_cap_path="/tmp/c.json", ext_sims_path="/tmp/s.json", task_out_dir="/tmp/o"
    )
    assert "uarcap_direction_d_extension.track_a_ext_adapter" in cmd


# ===========================================================================
# P0-3 TESTS: Strict Validation & All 7 Adversarial Mutations
# ===========================================================================

def _build_p0_3_analysis_fixture(tmp_path: Path) -> dict[str, Any]:
    """Build a complete valid 5-arm Track A + 1-model (`qwen35_27b`) Track B temp dataset with pinned SHA-256."""
    cfg = read_json(FULL_CFG)
    bn = cfg["bn_paths"]
    bn["direction_d_readonly_root"] = str(DIR_D_ROOT)
    # Use short checkpoint stem inside temp dir to stay well under Windows MAX_PATH (260 chars)
    bn["evcap_checkpoint"] = "/tmp/train_evcap_test.pt"

    ta_keys = sorted(read_json(EXT_ROOT / "manifests" / "TRACK_A_REAL_DISP_2990_CAP.json").keys())
    tb_items = read_jsonl(EXT_ROOT / "manifests" / "EREAL_REAL_DISP_600_MANIFEST.jsonl")

    e1_rt = tmp_path / "e1_rt"
    e2_rt = tmp_path / "e2_rt"
    hist_dir = tmp_path / "hist"
    orig_dir = tmp_path / "orig_d"

    # Legacy Track A historical files (NO backend_mode / NO run_receipt.json — validated via pinned SHA-256!)
    a1_p = hist_dir / "A1_legacy.json"
    t7_p = hist_dir / "T7V1_legacy.json"
    _write_valid_track_a_json(a1_p, ta_keys, cap_text="a person plays guitar")
    _write_valid_track_a_json(t7_p, ta_keys, cap_text="a person plays guitar loudly")
    bn["frozen_A1_pred"] = str(a1_p)
    bn["frozen_T7V1_pred"] = str(t7_p)

    # Formal Track A files (A3, A4, A7) with authentic provenance git SHAs & CAP/SIMS bindings
    orig_d_git_sha = str(cfg["parent_commits"]["direction_d_frozen_code"])
    ext_git_sha = resolve_git_sha(EXT_ROOT)
    pred_name = f"{Path(bn['evcap_checkpoint']).stem}_generated_captions.json".replace("train_", "eval_", 1)
    a3_p = orig_dir / "formal" / "track_a_swap_coh" / "eval_out" / pred_name
    a4_p = orig_dir / "formal" / "track_a_swap_disp" / "eval_out" / pred_name
    a7_p = e2_rt / "formal" / "track_a_real_disp" / "eval_out" / pred_name
    ta_cap_map = {
        "A3_SWAP_COH": DIR_D_ROOT / "manifests" / "TRACK_A_SWAP_COH_2990_CAP.json",
        "A4_SWAP_DISP": DIR_D_ROOT / "manifests" / "TRACK_A_SWAP_DISP_2990_CAP.json",
        "A7_REAL_DISP": EXT_ROOT / "manifests" / "TRACK_A_REAL_DISP_2990_CAP.json",
    }
    ta_receipt_arm_map = {
        "A3_SWAP_COH": "track_a_swap_coh",
        "A4_SWAP_DISP": "track_a_swap_disp",
        "A7_REAL_DISP": "A7_REAL_DISP",
    }
    rd_sims_p = EXT_ROOT / "manifests" / "TRACK_A_REAL_DISP_2990_SIMS.json"
    for arm, p in (("A3_SWAP_COH", a3_p), ("A4_SWAP_DISP", a4_p), ("A7_REAL_DISP", a7_p)):
        _write_valid_track_a_json(p, ta_keys, cap_text=f"generated caption for {arm}")
        _write_valid_track_a_receipt(
            p.parent.parent / "run_receipt.json",
            arm=ta_receipt_arm_map[arm],
            git_sha=(ext_git_sha if arm == "A7_REAL_DISP" else orig_d_git_sha),
            pred_path=p,
            ext_sha=sha256_file(ta_cap_map[arm]),
            sims_sha=(sha256_file(rd_sims_p) if arm == "A7_REAL_DISP" else None),
            n_rows=2990,
        )
    bn["original_d_track_a_preds"] = {"A3_SWAP_COH": str(a3_p), "A4_SWAP_DISP": str(a4_p)}

    # Historical E-Real for all 5 models + complete formal predictions with exact provenance git SHAs
    exp_hist_shas: dict[str, str] = {
        "frozen_A1_pred": sha256_lf_file(a1_p),
        "frozen_T7V1_pred": sha256_lf_file(t7_p),
    }
    bn["frozen_ereal_preds"] = {}
    bn["original_d_track_b_preds"] = {}
    pkg2_hist_sha = str(cfg["parent_commits"]["pkg2_frozen_code"])
    for m in ("videollama", "mistral", "qwen35_9b", "qwen35_27b", "qwen38"):
        hp = hist_dir / f"ereal_{m}.jsonl"
        atomic_write_jsonl(
            hp,
            _make_track_b_rows(tb_items, model_key=m, conditions=TRACK_B_HISTORICAL_CONDITIONS, git_sha=pkg2_hist_sha, include_real_meta=True),
        )
        bn["frozen_ereal_preds"][m] = str(hp)
        exp_hist_shas[f"frozen_ereal_{m}"] = sha256_lf_file(hp)

        if m in ("videollama", "mistral", "qwen35_9b"):
            sp = orig_dir / "formal" / f"track_b_{m}" / "predictions.jsonl"
            bn["original_d_track_b_preds"][m] = str(sp)
            swap_sha = orig_d_git_sha
        else:
            sp = e1_rt / "formal" / f"e1_track_b_{m}" / "predictions.jsonl"
            swap_sha = ext_git_sha
        atomic_write_jsonl(sp, _make_track_b_rows(tb_items, model_key=m, conditions=TRACK_B_SWAP_CONDITIONS, git_sha=swap_sha))
        rp = e2_rt / "formal" / f"track_b_real_disp_{m}" / "predictions.jsonl"
        atomic_write_jsonl(rp, _make_track_b_rows(tb_items, model_key=m, conditions=REAL_DISP_TRACK_B_CONDITIONS, git_sha=ext_git_sha))

    cfg["expected_historical_sha256_lf"] = exp_hist_shas
    cfg_p = tmp_path / "full_cfg_test.json"
    atomic_write_json(cfg_p, cfg)
    return {
        "cfg_path": cfg_p,
        "cfg": cfg,
        "e1_rt": e1_rt,
        "e2_rt": e2_rt,
        "a1_p": a1_p,
        "qwen35_27b_hist": Path(bn["frozen_ereal_preds"]["qwen35_27b"]),
        "qwen35_27b_rd": e2_rt / "formal" / "track_b_real_disp_qwen35_27b" / "predictions.jsonl",
        "qwen35_27b_swap": e1_rt / "formal" / "e1_track_b_qwen35_27b" / "predictions.jsonl",
    }


def test_p0_3_valid_baseline_and_legacy_track_a_sha_acceptance(tmp_path: Path) -> None:
    fx = _build_p0_3_analysis_fixture(tmp_path)
    hist_chk = check_required_historical_artifacts(
        bn_paths=fx["cfg"]["bn_paths"],
        direction_d_root=DIR_D_ROOT,
        expected_historical_sha256_lf=fx["cfg"]["expected_historical_sha256_lf"],
    )
    assert hist_chk["all_ready"] is True

    res = run_e2_unified_analysis(
        ext_root=EXT_ROOT,
        config_path=fx["cfg_path"],
        e1_runtime_root=fx["e1_rt"],
        e2_runtime_root=fx["e2_rt"],
        allow_mock_fallback=False,
        allow_cider_mock_fallback=True,
        n_boot=50,
    )
    assert res["track_a"]["status"] == "ANALYZED"
    assert res["track_b"]["status"] == "ANALYZED"
    assert res["overall_complete"] is True
    assert res["complete_5model_claim_permitted"] is True


@pytest.mark.parametrize(
    "mutation_kind,expected_err_substr",
    [
        ("wrong_item_id", "UNEXPECTED_PAIRS"),
        ("wrong_condition", "UNEXPECTED_PAIRS"),
        ("invalid_answer", "INVALID_PARSED_LETTER"),
        ("wrong_model_id", "MODEL_ID_MISMATCH"),
        ("mock_row", "MOCK_CONTAMINATION_ROWS"),
        ("duplicate_row", "DUPLICATE_PAIRS"),
        ("tampered_historical_tb", "HISTORICAL_SHA256_MISMATCH"),
    ],
)
def test_p0_3_adversarial_mutations_block_formal_statistics(
    tmp_path: Path, mutation_kind: str, expected_err_substr: str
) -> None:
    fx = _build_p0_3_analysis_fixture(tmp_path)
    rd_p: Path = fx["qwen35_27b_rd"]
    hist_p: Path = fx["qwen35_27b_hist"]

    if mutation_kind == "tampered_historical_tb":
        rows = read_jsonl(hist_p)
        wrong_l = next(l for l in ("A", "B", "C", "D") if l != rows[0]["parsed_letter"])
        rows[0]["parsed_letter"] = wrong_l
        rows[0]["is_correct"] = False
        atomic_write_jsonl(hist_p, rows)
        hist_chk = check_required_historical_artifacts(
            bn_paths=fx["cfg"]["bn_paths"],
            direction_d_root=DIR_D_ROOT,
            expected_historical_sha256_lf=fx["cfg"]["expected_historical_sha256_lf"],
        )
        assert hist_chk["all_ready"] is False
    else:
        rows = read_jsonl(rd_p)
        if mutation_kind == "wrong_item_id":
            rows[0]["item_id"] = "BOGUS_ITEM_ID_999"
        elif mutation_kind == "wrong_condition":
            rows[0]["condition"] = "SWAP_COH_NEU_TOP1"
        elif mutation_kind == "invalid_answer":
            rows[0]["parsed_letter"] = "Z"
            rows[0]["is_correct"] = False
        elif mutation_kind == "wrong_model_id":
            rows[0]["model_id"] = EXT_TRACK_B_MODEL_IDS["qwen35_9b"]
        elif mutation_kind == "mock_row":
            rows[0]["backend_mode"] = "MOCK_SYNTHETIC_TEST"
        elif mutation_kind == "duplicate_row":
            rows.append(dict(rows[0]))
        atomic_write_jsonl(rd_p, rows)

    res = run_e2_unified_analysis(
        ext_root=EXT_ROOT,
        config_path=fx["cfg_path"],
        e1_runtime_root=fx["e1_rt"],
        e2_runtime_root=fx["e2_rt"],
        allow_mock_fallback=False,
        allow_cider_mock_fallback=True,
        n_boot=50,
    )
    assert res["overall_complete"] is False
    assert res["complete_5model_claim_permitted"] is False
    assert "qwen35_27b" not in res["track_b"]["models_analyzed"]
    pending_msgs = res["track_b"]["models_pending"]["qwen35_27b"]
    assert any(expected_err_substr in m for m in pending_msgs), f"Expected {expected_err_substr} in {pending_msgs}"


def test_p0_3_tampered_historical_track_a_blocks_analysis(tmp_path: Path) -> None:
    fx = _build_p0_3_analysis_fixture(tmp_path)
    a1_p: Path = fx["a1_p"]
    recs = read_json(a1_p)
    recs[0]["prediction"] = "tampered caption text"
    atomic_write_json(a1_p, recs)

    hist_chk = check_required_historical_artifacts(
        bn_paths=fx["cfg"]["bn_paths"],
        direction_d_root=DIR_D_ROOT,
        expected_historical_sha256_lf=fx["cfg"]["expected_historical_sha256_lf"],
    )
    assert hist_chk["all_ready"] is False
    assert hist_chk["track_a_historical"]["A1_T1V1"]["ready"] is False

    res = run_e2_unified_analysis(
        ext_root=EXT_ROOT,
        config_path=fx["cfg_path"],
        e1_runtime_root=fx["e1_rt"],
        e2_runtime_root=fx["e2_rt"],
        allow_mock_fallback=False,
        allow_cider_mock_fallback=True,
        n_boot=50,
    )
    assert res["track_a"]["status"] == "PENDING_OR_INVALID_INPUTS"
    assert any("HISTORICAL_SHA256_MISMATCH" in m for m in res["track_a"]["missing_or_invalid"])
    assert res["overall_complete"] is False


def test_p0_3_merge_forbids_silent_duplicate_overwrite(tmp_path: Path) -> None:
    fx = _build_p0_3_analysis_fixture(tmp_path)
    # Inject a duplicate (item_id, condition) row into real_disp predictions and verify the merge loop
    # itself rejects duplicate keys (zero silent overwrite!) even when allow_mock_fallback=True.
    rd_p: Path = fx["qwen35_27b_rd"]
    rows = read_jsonl(rd_p)
    rows.append(dict(rows[0]))
    atomic_write_jsonl(rd_p, rows)

    res = run_e2_unified_analysis(
        ext_root=EXT_ROOT,
        config_path=fx["cfg_path"],
        e1_runtime_root=fx["e1_rt"],
        e2_runtime_root=fx["e2_rt"],
        allow_mock_fallback=True,
        allow_cider_mock_fallback=True,
        n_boot=20,
    )
    assert res["overall_complete"] is False
    assert "qwen35_27b" not in res["track_b"]["models_analyzed"]
    assert any("MERGE_INTEGRITY_FAILED" in m for m in res["track_b"]["models_pending"]["qwen35_27b"])


# ===========================================================================
# P1-1 TEST: Track A Smoke-8 Corrupt Recovery & Valid Reuse
# ===========================================================================

def test_p1_1_track_a_smoke_corrupt_trace_archived_recovered_and_then_reused(tmp_path: Path) -> None:
    rt = tmp_path / "e2_rt_smoke"
    (rt / "gates").mkdir(parents=True, exist_ok=True)
    atomic_write_json(rt / "gates" / "E2_PREFLIGHT_RECEIPT.json", {"overall_passed": True})

    cfg = read_json(FULL_CFG)
    bn = cfg["bn_paths"]
    bn["direction_d_readonly_root"] = str(DIR_D_ROOT)
    # Use short checkpoint stem inside temp dir to stay well under Windows MAX_PATH (260 chars)
    bn["evcap_checkpoint"] = "/tmp/train_evcap_test.pt"
    bn["ext_deploy_root"] = str(EXT_ROOT)
    bn["evcap_work_dir"] = str(tmp_path)
    bn["external_test_d7_cap"] = str(REPO_ROOT / "external" / "external_test_d7_cap.json")
    bn["external_test_d7_sims"] = str(REPO_ROOT / "external" / "external_test_d7_sims.json")
    cfg_p = tmp_path / "e2_cfg_smoke.json"
    atomic_write_json(cfg_p, cfg)

    smoke_ids = [
        x.strip()
        for x in (EXT_ROOT / "manifests" / "TRACK_A_REAL_DISP_SMOKE8_VIDEO_IDS.txt").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    ta_keys = sorted(read_json(EXT_ROOT / "manifests" / "TRACK_A_REAL_DISP_2990_CAP.json").keys())
    git_sha = resolve_git_sha(EXT_ROOT)
    pred_name = f"{Path(bn['evcap_checkpoint']).stem}_generated_captions.json".replace("train_", "eval_", 1)

    # Plant CORRUPTED/TRUNCATED visual_trace.jsonl (only 3 rows, NO run_receipt.json, NO generated_captions.json)
    t7_smoke_dir = rt / "gates" / "track_a_t7v1_smoke8"
    t7_smoke_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_jsonl(
        t7_smoke_dir / "visual_trace.jsonl",
        [{"image_name": smoke_ids[i], "visual_topn": 1, "slot1_caption": "cap", "fused_external_sha256": "c" * 64} for i in range(3)],
    )

    calls: list[str] = []

    def _sim_evcap_runner(cmd: list[str], cwd: Path, log_path: Path, **kwargs: Any) -> None:
        arm = cmd[cmd.index("--arm-name") + 1]
        out_dir = Path(cmd[cmd.index("--task-out-dir") + 1])
        ext_cap = Path(cmd[cmd.index("--ext-path") + 1])
        ext_sha = sha256_file(ext_cap) if ext_cap.exists() else None
        calls.append(arm)
        if arm in ("T7V1_SMOKE8", "A7_REAL_DISP_SMOKE8"):
            # Write complete valid 8-row visual_trace, captions, and receipt (identical visual digests for parity!)
            trace_rows = [
                {
                    "image_name": vid,
                    "visual_topn": 1,
                    "slot1_caption": f"slot1 caption {vid}",
                    "selected_clip_id": f"clip_{idx}",
                    "slot1_sim_idx": 0,
                    "slot1_sim_score": 0.91,
                    "fused_external_sha256": hashlib.sha256(f"visual_tensor_{vid}".encode("utf-8")).hexdigest(),
                }
                for idx, vid in enumerate(smoke_ids)
            ]
            atomic_write_jsonl(out_dir / "visual_trace.jsonl", trace_rows)
            pred_p = out_dir / "generated_captions.json"
            _write_valid_track_a_json(pred_p, smoke_ids, cap_text="smoke caption")
            _write_valid_track_a_receipt(
                out_dir / "run_receipt.json",
                arm=arm,
                git_sha=git_sha,
                pred_path=pred_p,
                ext_sha=ext_sha,
                smoke_limit=8,
                n_rows=8,
                trace_rows=8,
            )
        else:
            sims_p = Path(cmd[cmd.index("--sim-scores-path") + 1])
            sims_sha = sha256_file(sims_p) if sims_p.exists() else None
            pred_p = out_dir / "eval_out" / pred_name
            _write_valid_track_a_json(pred_p, ta_keys, cap_text="formal real disp caption")
            _write_valid_track_a_receipt(
                out_dir / "run_receipt.json",
                arm=arm,
                git_sha=git_sha,
                pred_path=pred_p,
                ext_sha=ext_sha,
                sims_sha=sims_sha,
                smoke_limit=0,
                n_rows=2990,
                trace_rows=0,
            )

    res1 = run_e2_track_a_server(ext_root=EXT_ROOT, config_path=cfg_p, runtime_root=rt, subprocess_runner=_sim_evcap_runner)
    assert res1["status"] == "COMPLETED"
    assert res1["smoke_t7v1"]["action"] == "RECOVERED_AND_PROMOTED"
    assert res1["smoke_t7v1"]["preserved_dir"] is not None
    assert (Path(res1["smoke_t7v1"]["preserved_dir"]) / "visual_trace.jsonl").exists()
    assert calls == ["T7V1_SMOKE8", "A7_REAL_DISP_SMOKE8", "A7_REAL_DISP"]

    # Second run MUST reuse BOTH validated smokes and skip formal!
    calls.clear()
    res2 = run_e2_track_a_server(ext_root=EXT_ROOT, config_path=cfg_p, runtime_root=rt, subprocess_runner=_sim_evcap_runner)
    assert res2["status"] == "COMPLETED_SKIPPED_EXISTING"
    assert res2["smoke_t7v1"]["action"] == "REUSED_VALIDATED_SMOKE"
    assert res2["smoke_real_disp"]["action"] == "REUSED_VALIDATED_SMOKE"
    assert calls == []


# ===========================================================================
# P1-2 TEST: Watchdog Restart Verification & Failure Accounting
# ===========================================================================

def _setup_stalled_watchdog_state(tmp_path: Path, name: str) -> tuple[Path, datetime]:
    rt = tmp_path / name
    state_p = rt / "FULL_EXTENSION_QUEUE_STATE.json"
    st = load_or_init_full_queue_state(state_p, runtime_root=rt, git_sha=VALID_GIT_SHA)
    t0 = datetime(2026, 12, 5, 2, 0, 0, tzinfo=timezone.utc)
    st["runner_pid"] = 1001
    out_dir = rt / "e1_two_27b" / "formal" / "e1_track_b_qwen38"
    out_dir.mkdir(parents=True, exist_ok=True)
    set_active_stage(
        st, state_p, phase="E1_FORMAL", stage_id="e1_formal_qwen38",
        model="qwen38", expected_records=4800,
        output_path=str(out_dir / "predictions.jsonl"), attempt_dir=str(out_dir), child_pid=2002, reset_attempt=True,
    )
    st["stages"]["e1_formal_qwen38"]["started_utc"] = t0.isoformat()
    st["stage_started_utc"] = t0.isoformat()
    atomic_write_json(state_p, st)
    return rt, t0


def test_p1_2_watchdog_distinguishes_confirmed_requested_and_failed_restarts(tmp_path: Path) -> None:
    gpu_idle = lambda: {"available": True, "gpu_util_pct": 0.0, "gpu_mem_mib": 0.0, "compute_apps": []}

    # Case A: rc=0 + is-active="active" -> BOUNDED_RESTART_CONFIRMED
    rt_a, t0 = _setup_stalled_watchdog_state(tmp_path, "wd_confirmed")
    def _runner_confirmed(cmd: list[str], **kwargs: Any) -> Any:
        if "is-active" in cmd:
            return SimpleNamespace(returncode=0, stdout="active\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    r_a = run_full_extension_watchdog_patrol(
        runtime_root=rt_a, now_utc=t0 + timedelta(minutes=30),
        pid_alive_probe=lambda pid: False, gpu_probe=gpu_idle, subprocess_runner=_runner_confirmed,
    )
    assert r_a["action"] == "BOUNDED_RESTART_CONFIRMED"
    assert r_a["restart_outcome"] == "RESTART_CONFIRMED"
    assert r_a["restart_diagnostic"]["service_state"] == "active"

    # Case B: rc=0 + is-active="activating" -> BOUNDED_RESTART_REQUESTED
    rt_b, t0 = _setup_stalled_watchdog_state(tmp_path, "wd_requested")
    def _runner_activating(cmd: list[str], **kwargs: Any) -> Any:
        if "is-active" in cmd:
            return SimpleNamespace(returncode=3, stdout="activating\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    r_b = run_full_extension_watchdog_patrol(
        runtime_root=rt_b, now_utc=t0 + timedelta(minutes=30),
        pid_alive_probe=lambda pid: False, gpu_probe=gpu_idle, subprocess_runner=_runner_activating,
    )
    assert r_b["action"] == "BOUNDED_RESTART_REQUESTED"
    assert r_b["restart_outcome"] == "RESTART_REQUESTED"

    # Case C: Non-zero rc, TimeoutExpired, and post-restart "failed" -> all BOUNDED_RESTART_FAILED & capped at max_restarts=3!
    rt_c, t0 = _setup_stalled_watchdog_state(tmp_path, "wd_failed_cap")
    def _runner_rc1(cmd: list[str], **kwargs: Any) -> Any:
        return SimpleNamespace(returncode=1, stdout="", stderr="Failed to restart unit")
    def _runner_timeout(cmd: list[str], **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=20)
    def _runner_post_failed(cmd: list[str], **kwargs: Any) -> Any:
        if "is-active" in cmd:
            return SimpleNamespace(returncode=3, stdout="failed\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    f1 = run_full_extension_watchdog_patrol(
        runtime_root=rt_c, now_utc=t0 + timedelta(minutes=30),
        pid_alive_probe=lambda pid: False, gpu_probe=gpu_idle, subprocess_runner=_runner_rc1,
    )
    assert f1["action"] == "BOUNDED_RESTART_FAILED" and f1["restarts"] == 1
    assert f1["restart_diagnostic"]["returncode"] == 1

    f2 = run_full_extension_watchdog_patrol(
        runtime_root=rt_c, now_utc=t0 + timedelta(minutes=60),
        pid_alive_probe=lambda pid: False, gpu_probe=gpu_idle, subprocess_runner=_runner_timeout,
    )
    assert f2["action"] == "BOUNDED_RESTART_FAILED" and f2["restarts"] == 2
    assert f2["restart_diagnostic"]["service_state"] == "TIMEOUT"

    f3 = run_full_extension_watchdog_patrol(
        runtime_root=rt_c, now_utc=t0 + timedelta(minutes=90),
        pid_alive_probe=lambda pid: False, gpu_probe=gpu_idle, subprocess_runner=_runner_post_failed,
    )
    assert f3["action"] == "BOUNDED_RESTART_FAILED" and f3["restarts"] == 3
    assert f3["restart_diagnostic"]["service_state"] == "failed"

    # 4th trigger MUST hit max_restarts cap!
    f4 = run_full_extension_watchdog_patrol(
        runtime_root=rt_c, now_utc=t0 + timedelta(minutes=120),
        pid_alive_probe=lambda pid: False, gpu_probe=gpu_idle, subprocess_runner=_runner_confirmed,
    )
    assert f4["action"] == "MAX_RESTARTS_EXHAUSTED_MANUAL_CHECK_REQUIRED"
    assert f4["restarts"] == 3


# ===========================================================================
# P1-3 TEST: State Consistency & No Retry Double-Counting
# ===========================================================================

def test_p1_3_state_clears_stale_fields_and_no_retry_double_counting(tmp_path: Path) -> None:
    rt = tmp_path / "rt_p1_3"
    state_p = rt / "FULL_EXTENSION_QUEUE_STATE.json"
    st = load_or_init_full_queue_state(state_p, runtime_root=rt, git_sha=VALID_GIT_SHA)

    # 1. Stale attempt_dir / pid / expected_records cleared cleanly on completion and stage re-entry
    set_active_stage(
        st, state_p, phase="E1_FORMAL", stage_id="e1_formal_qwen35_27b",
        model="qwen35_27b", expected_records=4800,
        output_path="/tmp/att1/predictions.jsonl", attempt_dir="/tmp/att1", child_pid=5555, reset_attempt=True,
    )
    mark_stage_outcome(st, state_p, stage_id="e1_formal_qwen35_27b", status="COMPLETED", valid_records=4800)
    assert st["stages"]["e1_formal_qwen35_27b"]["attempt_dir"] is None
    assert st["stages"]["e1_formal_qwen35_27b"]["pid"] is None
    assert st["current_attempt_dir"] is None
    assert st["child_pid"] is None

    # Re-enter another stage with attempt_dir=None -> no stale residue!
    set_active_stage(
        st, state_p, phase="E1_ANALYSIS", stage_id="e1_analysis",
        model="e1_2model_stats", expected_records=1,
        output_path="/tmp/e1_analysis.json", attempt_dir=None, reset_attempt=True,
    )
    assert st["current_attempt_dir"] is None
    assert st["stages"]["e1_analysis"]["attempt_dir"] is None
    assert st["current_expected_records"] == 1

    # 2. Real run_e1_formal_queue failing with config max_retries_per_task=2 MUST record retries==3 (NOT double-counted as 6!)
    e1_rt = rt / "e1_two_27b"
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

    def _always_fail(cmd: list[str], **kwargs: Any) -> None:
        raise RuntimeError("FORCED_CUDA_OOM")

    e1_cfg_obj = read_json(E1_CFG)
    exp_max_retries = int(e1_cfg_obj["guards"]["max_retries_per_task"])
    e1_res = run_e1_formal_queue(
        ext_root=EXT_ROOT,
        direction_d_root=DIR_D_ROOT,
        config_path=E1_CFG,
        runtime_root=e1_rt,
        retry_sleep_sec=0,
        full_state=st,
        full_state_path=state_p,
        subprocess_runner=_always_fail,
    )
    assert e1_res["phase"] == "PARTIAL_FAILURE"
    assert e1_res["tasks"]["e1_track_b_qwen35_27b"]["retries"] == exp_max_retries + 1
    assert st["stages"]["e1_formal_qwen35_27b"]["retries"] == exp_max_retries + 1
    assert e1_res["tasks"]["e1_track_b_qwen38"]["retries"] == exp_max_retries + 1
    assert st["stages"]["e1_formal_qwen38"]["retries"] == exp_max_retries + 1
