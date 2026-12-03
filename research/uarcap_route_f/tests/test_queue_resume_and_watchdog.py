"""Tests for persistent append-only queue resume, lock guards, and 30-minute watchdog state machine."""
from __future__ import annotations

from pathlib import Path
import time
import pytest

from uarcap_route_f.config import DEFAULT_CONFIG_PATH, MODULE_ROOT, load_config
from uarcap_route_f.dual_protocol_runner import run_dual_protocol
from uarcap_route_f.io_utils import (
    FileLockBusyError,
    acquire_exclusive_file_lock,
    atomic_write_json,
    read_json,
    read_jsonl,
)
from uarcap_route_f.queue_state import deduplicate_jsonl_records, load_completed_keys
from uarcap_route_f.watchdog import run_watchdog_patrol


def test_resume_skips_completed_rows_without_overwriting_or_duplicating(tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    pilot_manifest = MODULE_ROOT / "manifests" / "ROUTE_F_PILOT_MANIFEST.jsonl"
    run_dir = tmp_path / "pilot_resume"

    # First run: only 3 items (3 x 6 = 18 pairs)
    r1 = run_dual_protocol(
        cfg=cfg, manifest_path=pilot_manifest, run_dir=run_dir, run_mode="pilot",
        mock_backend=True, limit_items=3,
    )
    assert r1["receipt"]["completed_pairs"] == 18
    cap_before = read_jsonl(run_dir / "predictions_caption.jsonl")
    assert len(cap_before) == 18

    # Second run (resume): expand to 5 items (5 x 6 = 30 pairs); first 18 MUST NOT be duplicated!
    r2 = run_dual_protocol(
        cfg=cfg, manifest_path=pilot_manifest, run_dir=run_dir, run_mode="pilot",
        mock_backend=True, limit_items=5,
    )
    assert r2["receipt"]["completed_pairs"] == 30
    cap_after = read_jsonl(run_dir / "predictions_caption.jsonl")
    assert len(cap_after) == 30
    assert cap_after[:18] == cap_before

    # Third run (idempotent resume): 0 new rows written!
    r3 = run_dual_protocol(
        cfg=cfg, manifest_path=pilot_manifest, run_dir=run_dir, run_mode="pilot",
        mock_backend=True, limit_items=5,
    )
    assert r3["receipt"]["completed_pairs"] == 30
    assert len(read_jsonl(run_dir / "predictions_caption.jsonl")) == 30

    deduped, n_dup = deduplicate_jsonl_records(read_jsonl(run_dir / "predictions_caption.jsonl"))
    assert n_dup == 0 and len(deduped) == 30


def test_exclusive_lock_prevents_concurrent_runs(tmp_path: Path) -> None:
    lp = tmp_path / "runner.lock"
    with acquire_exclusive_file_lock(lp):
        with pytest.raises(FileLockBusyError):
            with acquire_exclusive_file_lock(lp):
                pass


def test_watchdog_state_machine_transitions(tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    run_dir = tmp_path / "formal_sim"
    wd_dir = tmp_path / "watchdog_sim"
    run_dir.mkdir(parents=True, exist_ok=True)
    m_path = tmp_path / "m.jsonl"
    m_path.write_text('{"item_id": "x"}\n', encoding="utf-8")
    from uarcap_route_f.io_utils import sha256_file

    def _write_state(status: str, retry_count: int = 0, pid: int = 999999) -> None:
        atomic_write_json(run_dir / "runtime_state.json", {
            "status": status,
            "pid": pid,
            "manifest_path": str(m_path),
            "manifest_sha256": sha256_file(m_path),
            "total_pairs": 12,
            "completed_pairs": 4,
            "retry_count": retry_count,
        })

    # 1. Healthy alive + recent progress -> HEALTHY_RUNNING
    _write_state("RUNNING", retry_count=0, pid=12345)
    p1 = run_watchdog_patrol(
        cfg, run_dir, wd_dir, dry_run_no_spawn=True,
        pid_check_fn=lambda _: True, disk_free_gb_override=100.0,
        gpu_probe_fn=lambda _: {"available": True, "gpu_util_pct": 85, "vram_used_mib": 18000, "vram_total_mib": 49140},
        active_apps_fn=lambda _: (True, [], "ok"),
    )
    assert p1["action"] == "HEALTHY_RUNNING"

    # 2. Dead runner + foreign GPU process active -> DEFERRED_FOREIGN_GPU_BUSY (never kills foreign job!)
    _write_state("RUNNING", retry_count=0, pid=12345)
    p2 = run_watchdog_patrol(
        cfg, run_dir, wd_dir, dry_run_no_spawn=True,
        pid_check_fn=lambda _: False, disk_free_gb_override=100.0,
        gpu_probe_fn=lambda _: {"available": True, "gpu_util_pct": 90, "vram_used_mib": 25000, "vram_total_mib": 49140},
        active_apps_fn=lambda _: (True, ["5555, python, 25000 MiB"], "ok"),
    )
    assert p2["action"] == "DEFERRED_FOREIGN_GPU_BUSY"

    # 3. Dead runner + idle GPU + retry_count < max -> WOULD_TRIGGER_BOUNDED_RESUME_DRY_RUN & increments retry_count
    p3 = run_watchdog_patrol(
        cfg, run_dir, wd_dir, dry_run_no_spawn=True,
        pid_check_fn=lambda _: False, disk_free_gb_override=100.0,
        gpu_probe_fn=lambda _: {"available": True, "gpu_util_pct": 0, "vram_used_mib": 100, "vram_total_mib": 49140},
        active_apps_fn=lambda _: (True, [], "ok"),
    )
    assert p3["action"] == "WOULD_TRIGGER_BOUNDED_RESUME_DRY_RUN"
    assert read_json(run_dir / "runtime_state.json")["retry_count"] == 1

    # 4. Retry budget exhausted -> MARKED_FAILED_EXHAUSTED_RETRIES
    _write_state("RUNNING", retry_count=3, pid=12345)
    p4 = run_watchdog_patrol(
        cfg, run_dir, wd_dir, dry_run_no_spawn=True,
        pid_check_fn=lambda _: False, disk_free_gb_override=100.0,
        gpu_probe_fn=lambda _: {"available": True, "gpu_util_pct": 0, "vram_used_mib": 100, "vram_total_mib": 49140},
        active_apps_fn=lambda _: (True, [], "ok"),
    )
    assert p4["action"] == "MARKED_FAILED_EXHAUSTED_RETRIES"
    assert read_json(run_dir / "runtime_state.json")["status"] == "FAILED_EXHAUSTED_RETRIES"

    # 5. Low disk -> MARKED_BLOCKED_EXTERNAL
    _write_state("RUNNING", retry_count=0, pid=12345)
    p5 = run_watchdog_patrol(
        cfg, run_dir, wd_dir, dry_run_no_spawn=True,
        pid_check_fn=lambda _: True, disk_free_gb_override=5.0,
        gpu_probe_fn=lambda _: {"available": False},
        active_apps_fn=lambda _: (False, [], "none"),
    )
    assert p5["action"] == "MARKED_BLOCKED_EXTERNAL"
    assert read_json(run_dir / "runtime_state.json")["status"] == "BLOCKED_EXTERNAL"

    # 6. Technical/scientific gate failure is NEVER bypassed or retried!
    _write_state("FAILED_TECHNICAL_GATE", retry_count=0, pid=12345)
    p6 = run_watchdog_patrol(
        cfg, run_dir, wd_dir, dry_run_no_spawn=True,
        pid_check_fn=lambda _: False, disk_free_gb_override=100.0,
        gpu_probe_fn=lambda _: {"available": False},
        active_apps_fn=lambda _: (False, [], "none"),
    )
    assert p6["action"] == "NOOP_TERMINAL_BLOCKED"
    assert read_json(run_dir / "runtime_state.json")["status"] == "FAILED_TECHNICAL_GATE"

    # 7. Manifest SHA drift -> MARKED_BLOCKED_EXTERNAL
    _write_state("RUNNING", retry_count=0, pid=12345)
    m_path.write_text('{"item_id": "TAMPERED"}\n', encoding="utf-8")
    p7 = run_watchdog_patrol(
        cfg, run_dir, wd_dir, dry_run_no_spawn=True,
        pid_check_fn=lambda _: True, disk_free_gb_override=100.0,
        gpu_probe_fn=lambda _: {"available": False},
        active_apps_fn=lambda _: (False, [], "none"),
    )
    assert p7["action"] == "MARKED_BLOCKED_EXTERNAL"
    assert p7["blocking_evidence"]["type"] == "MANIFEST_SHA_DRIFT"
