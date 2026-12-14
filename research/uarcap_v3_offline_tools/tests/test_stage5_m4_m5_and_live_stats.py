"""Regression tests for Stage 5: M4/M5 consistency-copy recovery & dynamic 94-run live-status regeneration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from uarcap_v3_offline_tools.deploy_ops.milestone_recovery_repackager import (
    repackage_milestone_from_live_snapshot,
    verify_milestone_dependencies,
)
from uarcap_v3_offline_tools.live_status_patch.incremental_stats_collector import (
    compute_content_aware_stats_cache_key,
)
from uarcap_v3_offline_tools.live_status_patch.live_status_report_regenerator import (
    regenerate_live_status_reports,
)

LIVE_SNAPSHOT_DIR = Path(
    r"D:\Antigravity\UARCap_V3_Offline_Dev_20261212\wt_live_latest\research\uarcap_v3_live_status"
)


def test_verify_milestone_dependencies_rejects_incomplete_upstream():
    tasks = {
        "prep__p2_formal_qfes_assets": {"task_id": "prep__p2_formal_qfes_assets", "state": "RUNNING"},
    }
    res = verify_milestone_dependencies("M4_P2_QFES_FREEZE", tasks)
    assert res["all_dependencies_complete"] is False
    assert res["incomplete_dependencies"] == {"prep__p2_formal_qfes_assets": "RUNNING"}


def test_content_aware_cache_key_invalidates_when_metrics_bytes_change(tmp_path: Path):
    m1 = tmp_path / "m1.json"
    m1.write_text('{"CIDEr": 0.70}', encoding="utf-8")
    runs = [{"task_id": "t1", "state": "COMPLETE_VERIFIED", "prediction_sha256": "abc", "metrics_path": str(m1)}]
    k1 = compute_content_aware_stats_cache_key(runs, "test2690", 2000)

    # Same prediction_sha256 and same path, different metric file content -> MUST invalidate cache!
    m1.write_text('{"CIDEr": 0.71}', encoding="utf-8")
    k2 = compute_content_aware_stats_cache_key(runs, "test2690", 2000)
    assert k1 != k2


@pytest.mark.skipif(not LIVE_SNAPSHOT_DIR.is_dir(), reason="Live snapshot worktree not present")
def test_m4_and_m5_consistency_copy_repackage_and_negative_security_control(tmp_path: Path):
    for stage in ("M4_P2_QFES_FREEZE", "M5_P2_QFES_CORE_24", "M6_P3_QFES_SCALES"):
        res = repackage_milestone_from_live_snapshot(
            stage,
            LIVE_SNAPSHOT_DIR,
            tmp_path / "delivery",
            verify_security_negative_control=True,
        )
        assert res["production_runtime_modified"] is False
        assert res["production_dag_modified"] is False
        assert res["production_git_pushed"] is False
        assert res["gpu_rerun_required"] is False
        assert res["dependency_check"]["all_dependencies_complete"] is True
        assert res["safety_audit"]["safe"] is True
        assert res["safety_audit"]["violations"] == []
        assert res["sha256sums_exists"] is True
        assert res["security_negative_control"]["negative_control_passed"] is True


@pytest.mark.skipif(not LIVE_SNAPSHOT_DIR.is_dir(), reason="Live snapshot worktree not present")
def test_dynamic_live_status_regeneration_eliminates_hardcoded_62_and_blocked_p2(tmp_path: Path):
    out_dir = tmp_path / "regen"
    res = regenerate_live_status_reports(LIVE_SNAPSHOT_DIR, out_dir, n_boot=200, seed=42)

    assert res["n_verified_formal_eval_runs"] >= 94
    assert res["n_confirmatory_available"] == 24
    assert res["n_confirmatory_total"] == 25
    assert res["missing_confirmatory_keys"] == ["CONF_8_ADAPTIVE_A3_VS_BEST_FIXED_FULL"]

    md_text = (out_dir / "STATISTICAL_CORRECTION_REPORT.md").read_text(encoding="utf-8")
    assert f"**{res['n_verified_formal_eval_runs']}**" in md_text
    assert "62 verified runs" not in md_text
    assert "blocked by the P2 gate" not in md_text
    assert "CORPUS_METEOR" in md_text
    assert "MEAN_SENTENCE_METEOR" in md_text

    stats_json = json.loads((out_dir / "STATISTICAL_RESULTS.json").read_text(encoding="utf-8"))
    assert stats_json["n_verified_formal_eval_runs"] == res["n_verified_formal_eval_runs"]
    assert stats_json["exploratory"]["P3_PARTIAL_SCALING"]["videoufo_10k"]["status"] in ("PARTIAL", "COMPLETE")
    assert stats_json["exploratory"]["P3_PARTIAL_SCALING"]["videoufo_250k"]["status"] in ("PARTIAL", "COMPLETE", "MISSING_ARMS")
