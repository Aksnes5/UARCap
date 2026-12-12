"""Negative controls for restart attribution and milestone file selection."""
import json

import pytest

from uarcap_qfes import watchdog_recovery as wd
from uarcap_qfes.milestone_delivery import audit_delivery_directory_safety


@pytest.mark.parametrize("owner,expected", [(13, True), (27, False), (None, False)])
def test_heartbeat_belongs_to_live_pid(tmp_path, monkeypatch, owner, expected):
    monkeypatch.setattr(wd, "pid_alive", lambda pid: pid == 13)
    (tmp_path / "worker.pid").write_text("13")
    data = {"epoch": 4, "pid": owner}
    (tmp_path / "HEARTBEAT.json").write_text(json.dumps(data))
    clock = iter([0, 1, 5])
    status = wd.verify_started(tmp_path, 2, timeout_sec=3,
                               now_fn=lambda: next(clock), sleep_fn=lambda _: None)
    assert status["ok"] is expected


def test_only_frozen_summary_paths_are_exempt(tmp_path):
    for db in ("msrvtt_orig", "videoufo_full", "videoufo_100k"):
        folder = tmp_path / "run_summaries" / f"p5__{db}__fixed_mean_token_matched_ctrl"
        folder.mkdir(parents=True)
        for filename in ("METRICS_SPLITS.json", "RUN_RECEIPT.json"):
            (folder / filename).write_text("{}")
    assert audit_delivery_directory_safety(tmp_path)["safe"]
    bad = folder / "other_token_directory"
    bad.mkdir()
    (bad / "RUN_RECEIPT.json").write_text("{}")
    (folder / "unexpected.json").write_text("{}")
    report = audit_delivery_directory_safety(tmp_path)
    assert not report["safe"]
    assert len(report["violations"]) == 2
