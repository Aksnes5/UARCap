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

from uarcap_v42_pilot.cpu_budget import (
    STATE_V3_ACTIVE_HEALTHY,
    STATE_V3_PAUSED_OR_UNKNOWN,
    STATE_V3_TERMINAL_SEALED,
    CPUBudgetExceededError,
    PersistentCPUBudget,
    inspect_old_v3_state,
)
from uarcap_v42_pilot.media_pdq_fingerprint import OldV3HealthWatcher, run_sharded_fingerprint_campaign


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
