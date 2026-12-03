"""Tests for frozen Route F manifests, source disjointness, and sample size precision tables."""
from __future__ import annotations

import collections
from pathlib import Path

from uarcap_route_f.config import DEFAULT_CONFIG_PATH, MODULE_ROOT, load_config
from uarcap_route_f.io_utils import read_json, read_jsonl, sha256_file
from uarcap_route_f.sample_planner import build_route_f_manifests, compute_precision_table


def test_frozen_manifests_exist_and_satisfy_disjointness() -> None:
    mdir = MODULE_ROOT / "manifests"
    pilot = read_jsonl(mdir / "ROUTE_F_PILOT_MANIFEST.jsonl")
    formal = read_jsonl(mdir / "ROUTE_F_FORMAL_MANIFEST.jsonl")
    reserve = read_jsonl(mdir / "ROUTE_F_RESERVE_MANIFEST.jsonl")
    flow = read_json(mdir / "ROUTE_F_SAMPLE_FLOW.json")
    split = read_json(mdir / "ROUTE_F_PILOT_FORMAL_SPLIT.json")

    assert len(pilot) == 40
    assert len(formal) == 800
    assert len(reserve) == 179
    assert flow["source_total_items"] == 2783
    assert flow["eligible_independent_source_components"] == 40 + 800 + 179

    # Strict disjointness on BOTH source_id AND negative_source_id
    p_src = {r["source_id"] for r in pilot} | {r["negative_source_id"] for r in pilot}
    f_src = {r["source_id"] for r in formal} | {r["negative_source_id"] for r in formal}
    r_src = {r["source_id"] for r in reserve} | {r["negative_source_id"] for r in reserve}
    assert p_src.isdisjoint(f_src)
    assert p_src.isdisjoint(r_src)
    assert f_src.isdisjoint(r_src)
    assert split["pilot_vs_formal_source_overlap"] == 0

    # Zero background-action overlap and balanced GF/FG order blocks across all splits
    for name, rows in (("PILOT", pilot), ("FORMAL", formal), ("RESERVE", reserve)):
        assert all(r["background_lexical_overlap_count"] == 0 for r in rows), f"Overlap in {name}"
        ob = collections.Counter(r["order_block"] for r in rows)
        assert abs(ob["GF"] - ob["FG"]) <= 1
        # Every item has 1 unique source_id and 1 unique source_component_id
        assert len({r["source_id"] for r in rows}) == len(rows)
        assert len({r["source_component_id"] for r in rows}) == len(rows)
        # Gold and distractor letters are valid and distinct
        for r in rows:
            assert r["correct_presented_letter"] in ("A", "B", "C", "D")
            assert r["distractor_presented_letter"] in ("A", "B", "C", "D")
            assert r["correct_presented_letter"] != r["distractor_presented_letter"]


def test_manifest_builder_is_deterministic_on_synthetic_source(tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    # Build minimal synthetic source manifest with 50 independent items
    src_rows = []
    for i in range(50):
        src_rows.append({
            "item_id": f"vh3c_clip{i:03d}_aaaa{i:04d}",
            "legacy_item_id": f"vh3_clip{i:03d}_bbbb{i:04d}",
            "query_id": f"q_{i:03d}",
            "query_clip": f"src{i:03d}_clip_0",
            "source_id": f"src{i:03d}",
            "negative_clip": f"src{i:03d}_clip_1",
            "negative_source_id": f"src{i:03d}",
            "question": "What is the primary action in the video?",
            "question_source": "ach_mcq.json:Question",
            "correct_action": f"playing piano {i}",
            "negative_action": f"washing hands {i}",
            "presented_choices": {
                "A": f"playing piano {i}",
                "B": f"washing hands {i}",
                "C": f"baking cookies {i}",
                "D": f"shoveling snow {i}",
            },
            "correct_presented_letter": "A",
            "eligible_for_confirmatory": True,
        })
    src_path = tmp_path / "src.jsonl"
    from uarcap_route_f.io_utils import atomic_write_jsonl

    atomic_write_jsonl(src_path, src_rows)
    cfg_small = load_config(DEFAULT_CONFIG_PATH)
    cfg_small.raw["sample_plan"]["pilot_n"] = 10
    cfg_small.raw["sample_plan"]["formal_primary_n"] = 30

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    build_route_f_manifests(src_path, cfg_small, out1, verify_source_lf_sha=False)
    build_route_f_manifests(src_path, cfg_small, out2, verify_source_lf_sha=False)
    assert sha256_file(out1 / "ROUTE_F_PILOT_MANIFEST.jsonl") == sha256_file(out2 / "ROUTE_F_PILOT_MANIFEST.jsonl")
    assert sha256_file(out1 / "ROUTE_F_FORMAL_MANIFEST.jsonl") == sha256_file(out2 / "ROUTE_F_FORMAL_MANIFEST.jsonl")


def test_precision_table_monotonicity() -> None:
    tbl = compute_precision_table()
    # At fixed sigma=0.70 and coverage=1.0, half-width strictly decreases as N increases
    cov1 = [r for r in tbl if r["effective_coverage"] == 1.0]
    hws = [r["half_width_pp_by_sigma"]["sigma_0.70"] for r in cov1]
    assert hws == sorted(hws, reverse=True)
    # N=800 at sigma=0.70, coverage=1.0 meets <= 5.0 pp precision target
    n800 = next(r for r in cov1 if r["n_items"] == 800)
    assert n800["half_width_pp_by_sigma"]["sigma_0.70"] <= 5.0
