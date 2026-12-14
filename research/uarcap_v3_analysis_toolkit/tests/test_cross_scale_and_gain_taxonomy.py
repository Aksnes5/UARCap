"""Unit test for Section 7.1 cross-scale P3 & Section 7.2 QFES true-gain taxonomy."""

from __future__ import annotations

from pathlib import Path

import pytest

from uarcap_v3_analysis_toolkit.cross_scale_and_qfes_gain_taxonomy import (
    analyze_cross_scale_p3,
    analyze_qfes_gain_taxonomy,
)

LIVE_DIR = Path(r"D:\Antigravity\UARCap_V3_Offline_Dev_20261212\wt_live_latest\research\uarcap_v3_live_status")


@pytest.mark.skipif(not LIVE_DIR.is_dir(), reason="Live snapshot worktree unavailable")
def test_cross_scale_leaves_missing_arms_blank_and_gain_taxonomy_sums_exactly():
    p3 = analyze_cross_scale_p3(LIVE_DIR, n_boot=200)
    # P3 does not run F2B; unexecuted F2B arms must remain explicitly MISSING_ARM (never fabricated!)
    assert p3["videoufo_250k"]["by_k"]["k5"]["arms"]["F2B"]["status"] == "MISSING_ARM"
    assert p3["videoufo_100k"]["by_k"]["k5"]["arms"]["F2A"]["status"] == "COMPLETE_VERIFIED"

    tax = analyze_qfes_gain_taxonomy(LIVE_DIR)
    f7 = tax["videoufo_full__k7"]
    b = f7["mutually_exclusive_buckets"]
    # Mutually exclusive counts must sum to exact 2690
    assert sum(x["n"] for x in b.values()) == 2690
    assert abs(f7["net_delta_cider_x100"] - 1.4278) < 0.002
    assert "NOT human-verified" in f7["proxy_disclaimer"]
