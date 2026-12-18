"""Regression tests for server-observed V4.2 hardening fixes.

- All-decode-failure campaign must never return COMPLETE / production_eligible.
- Campaign summary records decode error counts.
- PyAV 11 frame.duration compatibility is covered by real decode tests in existing suite.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from uarcap_v42_pilot.server_ops import _fingerprint_campaign_status
from uarcap_v42_pilot.media_pdq_fingerprint import run_sharded_fingerprint_campaign


def test_campaign_status_fails_when_all_decode_failures() -> None:
    res = {"complete": True, "n_processed_new": 4, "n_resumed_cached": 0, "n_ok": 0, "n_unchecked": 4, "n_decode_errors": 4, "all_decodes_failed": True, "stopped_reason": None}
    assert _fingerprint_campaign_status(res) == "FAILED_NO_VALID_FINGERPRINTS"


def test_campaign_status_complete_with_some_unchecked_static_clips() -> None:
    res = {"complete": True, "n_processed_new": 1024, "n_resumed_cached": 0, "n_ok": 1014, "n_unchecked": 10, "n_decode_errors": 0, "all_decodes_failed": False, "stopped_reason": None}
    assert _fingerprint_campaign_status(res) == "COMPLETE"


def test_campaign_status_paused_or_incomplete() -> None:
    assert _fingerprint_campaign_status({"complete": False, "stopped_reason": "CPU_WALL_BUDGET_EXCEEDED"}) == "PAUSED_BY_WATCHER_OR_BUDGET"
    assert _fingerprint_campaign_status({"complete": False, "stopped_reason": None}) == "INCOMPLETE"


def test_campaign_summary_counts_decode_errors_without_complete_ok(tmp_path: Path) -> None:
    f = tmp_path / "fake.mp4"
    f.write_bytes(b"not-a-real-video")

    def _boom(_path):
        raise RuntimeError("synthetic decode failure")

    res = run_sharded_fingerprint_campaign(
        items=[{"clip_id": "c1", "file_path": str(f), "source_key": "c1", "roles": ["donor"]}],
        output_dir=tmp_path / "out",
        shard_size=4,
        backend_mode="numpy_locked",
        decode_fn=_boom,
        ledger_filename="cpu_budget_unit_ledger.json",
        budget_phase="unit_test",
        summary_filename="CAMPAIGN_SUMMARY_UNIT.json",
    )
    assert res["complete"] is True
    assert res["n_ok"] == 0
    assert res["n_unchecked"] == 1
    assert res["n_decode_errors"] == 1
    assert res["all_decodes_failed"] is True
    assert _fingerprint_campaign_status(res) == "FAILED_NO_VALID_FINGERPRINTS"
