"""Tests for frozen E-Real manifests (all 7 Section-5 input controls) and G2-CPU audit artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_pkg2.ereal_manifest_builder import EREAL_CONDITIONS, validate_ereal_manifest
from uarcap_pkg2.io_utils import read_json, read_jsonl, sha256_file


def test_frozen_ereal_manifests_pass_all_seven_controls() -> None:
    meta = read_json(PKG_ROOT / "manifests" / "EREAL_MANIFEST_META.json")
    formal_p = PKG_ROOT / "manifests" / "EREAL_600_MANIFEST.jsonl"
    smoke_p = PKG_ROOT / "manifests" / "EREAL_SMOKE30_MANIFEST.jsonl"

    assert sha256_file(formal_p, normalize_lf=True) == meta["formal_manifest_sha256"]
    assert sha256_file(smoke_p, normalize_lf=True) == meta["smoke_manifest_sha256"]

    formal_items = read_jsonl(formal_p)
    smoke_items = read_jsonl(smoke_p)

    fa = validate_ereal_manifest(formal_items, expected_n=600)
    sa = validate_ereal_manifest(smoke_items, expected_n=30)

    assert fa["all_seven_controls_passed"] is True
    assert fa["n_unique_query_sources"] == 554
    assert fa["n_unique_neg_sources"] == 554
    assert fa["n_unique_top1_real_clips"] == 507
    assert fa["total_rows_per_model"] == 3600
    assert sa["all_seven_controls_passed"] is True
    assert sa["total_rows_per_model"] == 180

    # Verify wrapper consistency across S1 and R6 arms
    sample = formal_items[0]["conditions"]
    for cname in EREAL_CONDITIONS:
        ev = sample[cname]["evidence"]
        assert ev.startswith("External retrieved evidence (Top-")
        assert "from VideoUFO" not in ev


def test_g2_cpu_retrospective_audit_schema_and_guardrails() -> None:
    g2_p = PKG_ROOT / "results" / "g2_cpu" / "G2_CPU_RETROSPECTIVE_AUDIT.json"
    rep = read_json(g2_p)
    assert rep["analysis_type"] == "RETROSPECTIVE_HISTORICAL_REANALYSIS"
    assert rep["is_preregistered"] is False
    assert len(rep["val497_paired_breakdowns"]) == 16
    assert len(rep["test2690_caption_string_shifts"]) == 6
    assert len(rep["track_b_e1_r1_r3_r7_trajectories"]) == 5

    # Verify raw caption strings were matched 497/497 and tracked separately from CIDEr changes
    for row in rep["val497_paired_breakdowns"]:
        assert row["raw_caption_strings_available"] is True
        assert row["raw_caption_matched_n"] == 497
        assert row["caption_str_changed_n"] >= row["cider_changed_n"]
        assert row["cider_improved_n"] + row["cider_degraded_n"] == row["cider_changed_n"]
