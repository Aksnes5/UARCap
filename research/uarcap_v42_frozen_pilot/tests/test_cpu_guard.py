"""D03 CPU Persistent Budget & Strict Old-V3 S0 Terminal State Machine Tests."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from uarcap_v42_pilot.atomic_io import read_json, sha256_file
from uarcap_v42_pilot.cpu_budget import (
    STATE_V3_ACTIVE_HEALTHY,
    STATE_V3_PAUSED_OR_UNKNOWN,
    STATE_V3_TERMINAL_SEALED,
    CPUBudgetExceededError,
    PersistentCPUBudget,
    _extract_task_state_map,
    _extract_whitelist_ids,
    inspect_old_v3_state,
)
from uarcap_v42_pilot.media_pdq_fingerprint import OldV3HealthWatcher, run_sharded_fingerprint_campaign

_V3_FIXTURES_DIR = _ROOT / "tests" / "fixtures" / "v3_real_status"


def test_persistent_cpu_budget_across_restarts_never_resets(tmp_path: Path) -> None:
    t = [1000.0]
    ledger_p = tmp_path / "cpu_budget_ledger.json"

    # Session 1: authorized 100s, uses 60s
    b1 = PersistentCPUBudget(ledger_p, max_wall_seconds=100.0, clock_fn=lambda: t[0])
    t[0] += 60.0
    assert abs(b1.remaining_wall_seconds() - 40.0) < 1e-6
    b1.save()

    # Session 2: tries to pass larger 500s cap -> MUST NOT inflate above 100s (remaining stays 40s)!
    b2 = PersistentCPUBudget(ledger_p, max_wall_seconds=500.0, clock_fn=lambda: t[0])
    assert b2.authorized_wall_seconds == 100.0
    assert abs(b2.remaining_wall_seconds() - 40.0) < 1e-6

    # Uses 45s more -> exceeds 100s cumulative -> MUST raise CPUBudgetExceededError!
    t[0] += 45.0
    with pytest.raises(CPUBudgetExceededError):
        b2.check_budget("extract")


def test_old_v3_s0_state_machine_all_edge_cases(tmp_path: Path) -> None:
    now_epoch = 1_800_000_000.0
    wl_p = tmp_path / "wl.json"
    st_p = tmp_path / "st.json"
    tr_p = tmp_path / "tr.json"
    hb_p = tmp_path / "hb.json"
    wd_p = tmp_path / "wd.json"

    # 1. Missing heartbeat/files -> UNKNOWN -> MUST pause (never treat missing as safe!)
    r_miss = inspect_old_v3_state(
        disk_check_path=tmp_path,
        min_free_disk_gib=0.01,
        heartbeat_path=tmp_path / "missing_hb.json",
        now_epoch_fn=lambda: now_epoch,
    )
    assert r_miss["state"] == STATE_V3_PAUSED_OR_UNKNOWN and r_miss["should_pause"] is True

    # 2. Full disk -> MUST pause
    r_disk = inspect_old_v3_state(
        disk_check_path=tmp_path,
        min_free_disk_gib=20.0,
        disk_free_gib_fn=lambda _: 5.0,
        now_epoch_fn=lambda: now_epoch,
    )
    assert r_disk["should_pause"] is True and "LOW_DISK_HEADROOM" in r_disk["reason"]

    # 3. Stale ACTIVE heartbeat while V3 NOT sealed -> MUST pause
    hb_content = json.dumps({"status": "GPU_INFERENCE_ACTIVE", "timestamp_epoch": now_epoch - 3600.0})
    hb_p.write_text(hb_content, encoding="utf-8")
    r_stale = inspect_old_v3_state(
        disk_check_path=tmp_path,
        min_free_disk_gib=0.01,
        heartbeat_path=hb_p,
        now_epoch_fn=lambda: now_epoch,
    )
    assert r_stale["state"] == STATE_V3_PAUSED_OR_UNKNOWN and r_stale["should_pause"] is True

    # 4. Normal V3 TERMINAL_SEALED (48/48 COMPLETE_VERIFIED + sealed receipt + worker exited)
    #    Even with old stale ACTIVE heartbeat still on disk, MUST NOT pause infinitely!
    wl_ids = [f"v3_task_{i:02d}" for i in range(48)]
    wl_p.write_text(json.dumps(wl_ids), encoding="utf-8")
    st_p.write_text(json.dumps({"task_states": {k: "COMPLETE_VERIFIED" for k in wl_ids}, "worker_state": "EXITED"}), encoding="utf-8")
    tr_p.write_text(json.dumps({"sealed": True, "status": "TERMINAL_SEALED", "worker_state": "EXITED"}), encoding="utf-8")
    wd_p.write_text(json.dumps({"status": "OK"}), encoding="utf-8")

    r_sealed = inspect_old_v3_state(
        disk_check_path=tmp_path,
        min_free_disk_gib=0.01,
        whitelist_path=wl_p,
        status_path=st_p,
        terminal_receipt_path=tr_p,
        heartbeat_path=hb_p,
        watchdog_path=wd_p,
        now_epoch_fn=lambda: now_epoch,
    )
    assert r_sealed["state"] == STATE_V3_TERMINAL_SEALED and r_sealed["should_pause"] is False

    # 5. Forged/partial terminal receipt (47/48 COMPLETE_VERIFIED, 1 RUNNING) -> MUST reject & pause!
    bad_states = {k: "COMPLETE_VERIFIED" for k in wl_ids}
    bad_states["v3_task_47"] = "RUNNING"
    st_p.write_text(json.dumps({"task_states": bad_states, "worker_state": "EXITED"}), encoding="utf-8")
    r_forged = inspect_old_v3_state(
        disk_check_path=tmp_path,
        min_free_disk_gib=0.01,
        whitelist_path=wl_p,
        status_path=st_p,
        terminal_receipt_path=tr_p,
        heartbeat_path=hb_p,
        now_epoch_fn=lambda: now_epoch,
    )
    assert r_forged["state"] == STATE_V3_PAUSED_OR_UNKNOWN and r_forged["should_pause"] is True
    assert "CONTRADICTION" in r_forged["reason"]

    # 6. Active healthy V3: pauses without overlap permission, allowed only with explicit overlap permission
    hb_fresh = json.dumps({"status": "HEALTHY", "timestamp_epoch": now_epoch - 10.0})
    hb_p.write_text(hb_fresh, encoding="utf-8")
    r_act_no = inspect_old_v3_state(
        disk_check_path=tmp_path, min_free_disk_gib=0.01, heartbeat_path=hb_p,
        allow_active_v3_overlap=False, now_epoch_fn=lambda: now_epoch,
    )
    assert r_act_no["state"] == STATE_V3_ACTIVE_HEALTHY and r_act_no["should_pause"] is True

    r_act_yes = inspect_old_v3_state(
        disk_check_path=tmp_path, min_free_disk_gib=0.01, heartbeat_path=hb_p,
        allow_active_v3_overlap=True, now_epoch_fn=lambda: now_epoch,
    )
    assert r_act_yes["state"] == STATE_V3_ACTIVE_HEALTHY and r_act_yes["should_pause"] is False

    # Confirm V3 heartbeat file was NEVER modified!
    assert hb_p.read_text(encoding="utf-8") == hb_fresh


def test_slow_single_clip_timeout_pauses_campaign_cleanly(tmp_path: Path) -> None:
    f1 = tmp_path / "slow.mp4"
    f1.write_bytes(b"dummy_bytes")

    def _slow_decode(_path: str | Path):
        time.sleep(0.25)
        return [(0.0, 0, np.zeros((64, 64, 3), dtype=np.uint8))], 1.0

    watcher = OldV3HealthWatcher(disk_check_path=tmp_path, min_free_disk_gib=0.01, v3_guard_enabled=False)
    res = run_sharded_fingerprint_campaign(
        items=[{"clip_id": "slow_0", "file_path": str(f1), "source_key": "SlowSrc0001.0"}],
        output_dir=tmp_path / "camp",
        per_clip_timeout_sec=0.05,
        watcher=watcher,
        decode_fn=_slow_decode,
    )
    assert res["complete"] is False
    assert "SINGLE_CLIP_TIMEOUT_PAUSE" in str(res["stopped_reason"])
    assert res["cpu_budget_snapshot"]["resumable_cursor"]["timed_out_clip_id"] == "slow_0"


def test_real_github_v3_fixtures_whitelist_and_state_machine_compatibility(tmp_path: Path) -> None:
    """Regression test using exact verbatim GitHub V3 JSONs (commits 594fd469 & 7c8a2085)."""
    policy_path = _V3_FIXTURES_DIR / "ACTIVE_EXECUTION_POLICY.json"
    auth_path = _V3_FIXTURES_DIR / "RESERVE_RECOVERY_AUTHORIZATION_20261215.json"
    live_status_path = _V3_FIXTURES_DIR / "V3_RESERVE_LIVE_STATUS.json"
    watchdog_path = _V3_FIXTURES_DIR / "WATCHDOG_LATEST.json"
    hold_receipt_path = _V3_FIXTURES_DIR / "RESEARCH_HOLD_WATCHDOG_RECEIPT.json"

    policy_obj = read_json(policy_path)
    auth_obj = read_json(auth_path)
    live_obj = read_json(live_status_path)
    wd_obj = read_json(watchdog_path)
    hold_obj = read_json(hold_receipt_path)

    # 1. Whitelist extraction matches across ALL real V3 schemas (48 exact task IDs)
    wl_from_policy = _extract_whitelist_ids(policy_obj)  # `authorized_task_ids`
    wl_from_auth = _extract_whitelist_ids(auth_obj)  # `whitelist`
    wl_from_live = _extract_whitelist_ids(live_obj)  # `authorized_task_ids`
    live_only_authorized_tasks = {"authorized_tasks": live_obj["authorized_tasks"]}
    wl_from_task_dicts = _extract_whitelist_ids(live_only_authorized_tasks)  # `authorized_tasks` list[dict]

    assert len(wl_from_policy) == 48
    assert wl_from_policy == wl_from_auth == wl_from_live == wl_from_task_dicts

    # 2. Real task-state map parses `authorized_tasks` list[dict] cleanly (45 COMPLETE_VERIFIED, 1 RUNNING, 2 READY)
    ts_map = _extract_task_state_map(live_obj)
    assert len(ts_map) == 48
    assert sum(1 for v in ts_map.values() if v == "COMPLETE_VERIFIED") == 45
    assert sum(1 for v in ts_map.values() if v == "RUNNING") == 1
    assert sum(1 for v in ts_map.values() if v == "READY") == 2

    # 3. Active healthy real V3 snapshot (uses embedded `heartbeat.epoch` and real `WATCHDOG_LATEST.json`)
    hb_epoch = float(live_obj["heartbeat"]["epoch"])
    r_act_pause = inspect_old_v3_state(
        disk_check_path=tmp_path,
        min_free_disk_gib=0.01,
        whitelist_path=policy_path,
        status_path=live_status_path,
        watchdog_path=watchdog_path,
        allow_active_v3_overlap=False,
        now_epoch_fn=lambda: hb_epoch + 15.0,
    )
    assert r_act_pause["state"] == STATE_V3_ACTIVE_HEALTHY and r_act_pause["should_pause"] is True

    r_act_overlap = inspect_old_v3_state(
        disk_check_path=tmp_path,
        min_free_disk_gib=0.01,
        whitelist_path=policy_path,
        status_path=live_status_path,
        watchdog_path=watchdog_path,
        allow_active_v3_overlap=True,
        now_epoch_fn=lambda: hb_epoch + 15.0,
    )
    assert r_act_overlap["state"] == STATE_V3_ACTIVE_HEALTHY and r_act_overlap["should_pause"] is False

    # Stale embedded heartbeat on active unsealed V3 -> MUST pause
    r_act_stale = inspect_old_v3_state(
        disk_check_path=tmp_path,
        min_free_disk_gib=0.01,
        whitelist_path=policy_path,
        status_path=live_status_path,
        watchdog_path=watchdog_path,
        allow_active_v3_overlap=True,
        now_epoch_fn=lambda: hb_epoch + 3600.0,
    )
    assert r_act_stale["state"] == STATE_V3_PAUSED_OR_UNKNOWN and r_act_stale["should_pause"] is True
    assert "OLD_V3_HEARTBEAT_STALE" in r_act_stale["reason"]

    # 4. Contradiction: real terminal receipt against STILL-ACTIVE `V3_RESERVE_LIVE_STATUS.json` -> MUST pause!
    r_contra = inspect_old_v3_state(
        disk_check_path=tmp_path,
        min_free_disk_gib=0.01,
        whitelist_path=policy_path,
        status_path=live_status_path,
        terminal_receipt_path=hold_receipt_path,
        watchdog_path=watchdog_path,
        now_epoch_fn=lambda: hb_epoch + 15.0,
    )
    assert r_contra["state"] == STATE_V3_PAUSED_OR_UNKNOWN and r_contra["should_pause"] is True
    assert "V3_TERMINAL_CONTRADICTION" in r_contra["reason"]

    # 5. Terminal-sealed real V3 schema (48/48 COMPLETE_VERIFIED, worker_alive=False, real RESEARCH_HOLD receipt,
    #    AUTHORIZED_RESEARCH_HOLD watchdog, PLUS 10-hour-old stale GPU_INFERENCE_ACTIVE heartbeat!) -> MUST NOT pause!
    sealed_live = json.loads(json.dumps(live_obj))
    for item in sealed_live["authorized_tasks"]:
        item["state"] = "COMPLETE_VERIFIED"
    sealed_live["authorized_task_states"] = {"COMPLETE_VERIFIED": 48}
    sealed_live["dag_verdict"] = "AUTHORIZED_WORK_COMPLETE"
    sealed_live["worker_alive"] = False
    sealed_live["current_running_tasks"] = []
    sealed_live["watchdog"]["worker_alive"] = False
    sealed_live["watchdog"]["health_status"] = "AUTHORIZED_RESEARCH_HOLD"
    sealed_live["watchdog"]["recommended_action"] = "RESEARCH_HOLD_NO_RESTART"
    sealed_live["watchdog"]["active_task_id"] = None

    sealed_wd = json.loads(json.dumps(wd_obj))
    sealed_wd["worker_alive"] = False
    sealed_wd["active_task_id"] = None
    sealed_wd["dag_verdict"] = "AUTHORIZED_WORK_COMPLETE"
    sealed_wd["health_status"] = "AUTHORIZED_RESEARCH_HOLD"
    sealed_wd["recommended_action"] = "RESEARCH_HOLD_NO_RESTART"
    sealed_wd["research_hold_active"] = True

    stale_hb_path = tmp_path / "HEARTBEAT.json"
    stale_hb_path.write_text(json.dumps(live_obj["heartbeat"]), encoding="utf-8")
    sealed_live_p = tmp_path / "V3_RESERVE_LIVE_STATUS_SEALED.json"
    sealed_live_p.write_text(json.dumps(sealed_live), encoding="utf-8")
    sealed_wd_p = tmp_path / "WATCHDOG_SEALED.json"
    sealed_wd_p.write_text(json.dumps(sealed_wd), encoding="utf-8")
    hold_copy_p = tmp_path / "RESEARCH_HOLD_WATCHDOG_RECEIPT.json"
    hold_copy_p.write_text(json.dumps(hold_obj), encoding="utf-8")

    r_sealed = inspect_old_v3_state(
        disk_check_path=tmp_path,
        min_free_disk_gib=0.01,
        whitelist_path=policy_path,
        status_path=sealed_live_p,
        terminal_receipt_path=hold_copy_p,
        heartbeat_path=stale_hb_path,
        watchdog_path=sealed_wd_p,
        now_epoch_fn=lambda: hb_epoch + 36000.0,  # 10 hours stale ACTIVE heartbeat!
    )
    assert r_sealed["state"] == STATE_V3_TERMINAL_SEALED
    assert r_sealed["should_pause"] is False
    assert r_sealed["whitelist_verified_count"] == 48

    # 6. Watchdog real alert fields (orphan task / restart action / maintenance hold) -> MUST pause!
    for mutate_fn, expected_tok in (
        (lambda d: d.__setitem__("orphan_running_task", "p4b__chain_e"), "ORPHAN"),
        (lambda d: d.__setitem__("recommended_action", "RESTART_WORKER"), "ACTION_ALERT"),
        (lambda d: d.__setitem__("maintenance_hold_active", True), "MAINTENANCE_HOLD"),
    ):
        bad_wd = json.loads(json.dumps(wd_obj))
        mutate_fn(bad_wd)
        bad_wd_p = tmp_path / f"wd_bad_{expected_tok}.json"
        bad_wd_p.write_text(json.dumps(bad_wd), encoding="utf-8")
        r_bad = inspect_old_v3_state(
            disk_check_path=tmp_path,
            min_free_disk_gib=0.01,
            whitelist_path=policy_path,
            status_path=live_status_path,
            watchdog_path=bad_wd_p,
            allow_active_v3_overlap=True,
            now_epoch_fn=lambda: hb_epoch + 10.0,
        )
        assert r_bad["state"] == STATE_V3_PAUSED_OR_UNKNOWN and r_bad["should_pause"] is True
        assert expected_tok in r_bad["reason"]


def test_benchmark_to_full_budget_handoff_preserves_old_ledger_and_spent_time(tmp_path: Path) -> None:
    """Verify standalone benchmark budget (100s) hands off cleanly to separately authorized full cap (5000s)
    without mutating benchmark ledger or trapping full extraction inside the benchmark cap, while still
    refusing cap inflation across restarts within the same phase!
    """
    t = [2000.0]
    bench_ledger = tmp_path / "cpu_budget_benchmark_ledger.json"
    extract_ledger = tmp_path / "cpu_budget_extract_ledger.json"

    # Phase 1: Benchmark (cap 100s, spends 60s)
    b_bench = PersistentCPUBudget(bench_ledger, max_wall_seconds=100.0, phase="benchmark", clock_fn=lambda: t[0])
    t[0] += 60.0
    b_bench.save()
    bench_bytes_before = bench_ledger.read_bytes()
    bench_sha_before = sha256_file(bench_ledger)

    # Phase 2: Separately authorized full extraction (cap 5000s, links prior benchmark ledger)
    b_ext = PersistentCPUBudget(
        extract_ledger,
        max_wall_seconds=5000.0,
        phase="full_extract",
        prior_ledger_paths=[bench_ledger],
        clock_fn=lambda: t[0],
    )
    assert b_ext.authorized_wall_seconds == 5000.0  # NOT trapped inside benchmark's 100s cap!
    assert abs(b_ext.prior_cumulative_wall_seconds - 60.0) < 1e-6
    t[0] += 150.0  # Exceeds old 100s benchmark cap cleanly under new 5000s authorized cap!
    b_ext.check_budget("full_extract_step")
    snap = b_ext.snapshot()
    assert abs(snap["cumulative_wall_seconds"] - 150.0) < 1e-4
    assert abs(snap["prior_cumulative_wall_seconds"] - 60.0) < 1e-4
    assert abs(snap["combined_cumulative_wall_seconds"] - 210.0) < 1e-4
    assert len(snap["prior_ledgers"]) == 1
    assert snap["prior_ledgers"][0]["ledger_sha256"] == bench_sha_before
    assert snap["prior_ledgers"][0]["cumulative_wall_seconds"] == 60.0

    # Old benchmark ledger on disk MUST remain byte-for-byte untouched!
    assert bench_ledger.read_bytes() == bench_bytes_before

    # Phase 2 restart: attempting to inflate cap from 5000s -> 99999s MUST stay clamped to 5000s!
    b_ext_resume = PersistentCPUBudget(
        extract_ledger,
        max_wall_seconds=99999.0,
        phase="full_extract",
        prior_ledger_paths=[bench_ledger],
        clock_fn=lambda: t[0],
    )
    assert b_ext_resume.authorized_wall_seconds == 5000.0
    assert abs(b_ext_resume.elapsed_wall_seconds() - 150.0) < 1e-4
    assert abs(b_ext_resume.combined_elapsed_wall_seconds() - 210.0) < 1e-4
