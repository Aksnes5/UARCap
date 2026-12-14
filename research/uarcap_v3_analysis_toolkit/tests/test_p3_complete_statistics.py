"""Unit test for Section 8 P3 Complete 16-Arm + FULL Cross-Scale Paired Statistics."""

from __future__ import annotations

from pathlib import Path

import pytest

from uarcap_v3_analysis_toolkit.p3_complete_statistics import compute_complete_p3_statistics

LIVE_DIR = Path(r"D:\Antigravity\UARCap_V3_Offline_Dev_20261212\wt_live_latest\research\uarcap_v3_live_status")


@pytest.mark.skipif(not LIVE_DIR.is_dir(), reason="Live snapshot worktree not available")
def test_p3_complete_16_arm_cross_scale_statistics_and_5_5_point_split():
    res = compute_complete_p3_statistics(LIVE_DIR, n_boot=400)
    hl = res["summary_headline"]
    assert hl["n_scale_k_cells"] == 10
    assert hl["f5_vs_f2a_point_estimate_wins"] == 5
    assert hl["f5_vs_f2a_point_estimate_losses"] == 5
    assert hl["f5_vs_f2a_holm_significant_count"] == 0
    assert len(res["table_rows"]) == 10
    # Verify exact 500K k7 & 250K k5 numbers match latest snapshot
    by_key = {(r["database"], r["k"]): r for r in res["table_rows"]}
    assert by_key[("videoufo_250k", 5)]["F5_test2690_CIDEr_x100"] == 70.3612
    assert by_key[("videoufo_500k", 7)]["F5_test2690_CIDEr_x100"] == 69.9991
