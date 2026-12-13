"""Unit tests for Stage 3 & Stage 4 supplementary analysis toolkit (P2/P3 paired stats,
return-to-k5 decomposition, reference duplication sensitivity, and cross-split near-duplicate audit).
"""

from __future__ import annotations

import numpy as np
import pytest

from uarcap_v3_analysis_toolkit.supplementary_p2_p3_ref_audit import (
    compute_cider_d_per_video,
    cross_split_near_duplicate_audit,
    holm_bonferroni_with_missing,
    paired_bootstrap_cider,
    paired_did_bootstrap,
)


def test_paired_bootstrap_and_did_deterministic():
    a = {f"v{i}": 0.70 + (0.05 if i % 2 == 0 else 0.01) for i in range(60)}
    b = {f"v{i}": 0.65 + (0.05 if i % 2 == 0 else 0.01) for i in range(60)}
    r = paired_bootstrap_cider(a, b, n_boot=500, seed=42)
    assert r["mean_diff"] == pytest.approx(5.0, abs=1e-4)
    assert r["ci95_low"] > 0.0 and r["wins"] == 60 and r["losses"] == 0

    c = {f"v{i}": 0.60 for i in range(60)}
    d = {f"v{i}": 0.62 for i in range(60)}
    did = paired_did_bootstrap(a, b, c, d, n_boot=500, seed=42)
    assert did["mean_diff"] == pytest.approx(7.0, abs=1e-4)


def test_holm_conservative_holds_missing_family_at_one():
    res25 = holm_bonferroni_with_missing({"H1": 0.002, "H2": 0.01}, declared_family_size=25)
    res29 = holm_bonferroni_with_missing({"H1": 0.002, "H2": 0.01}, declared_family_size=29)
    assert res25["H1"]["adjusted_p_holm"] == pytest.approx(0.05, abs=1e-6)
    assert res29["H1"]["adjusted_p_holm"] == pytest.approx(0.058, abs=1e-6)
    assert res29["H1"]["missing_tests_held_at_1"] == 27


def test_cider_d_dedup_changes_score_when_duplicate_refs_removed():
    preds = {"v1": "a cat is jumping on a sofa", "v2": "a dog runs in a park"}
    raw_refs = {
        "v1": ["a cat is jumping on a sofa"] * 3 + ["a man is cooking dinner"],
        "v2": ["a dog runs in a park", "a dog runs in the grass"],
    }
    dedup_refs = {
        "v1": ["a cat is jumping on a sofa", "a man is cooking dinner"],
        "v2": ["a dog runs in a park", "a dog runs in the grass"],
    }
    r_raw, df = compute_cider_d_per_video(preds, raw_refs)
    r_ded, _ = compute_cider_d_per_video(preds, dedup_refs, df_override=df)
    assert r_raw["v1"] > r_ded["v1"]
    assert r_raw["v2"] == pytest.approx(r_ded["v2"], abs=1e-9)


def test_cross_split_near_duplicate_audit_detects_url_hash_and_cosine():
    meta = [
        {"video_id": "dev1", "url": "https://yt/abc", "start_time": 10.0, "end_time": 25.0, "content_sha256": "h1"},
        {"video_id": "test1", "url": "https://yt/abc", "start_time": 20.0, "end_time": 35.0, "content_sha256": "h2"},
        {"video_id": "dev2", "url": "https://yt/xyz", "start_time": 0.0, "end_time": 10.0, "content_sha256": "same"},
        {"video_id": "test2", "url": "https://yt/uvw", "start_time": 0.0, "end_time": 10.0, "content_sha256": "same"},
    ]
    emb = {
        "dev1": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "test1": np.array([0.995, 0.05, 0.0], dtype=np.float32),
        "dev2": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "test2": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    }
    out = cross_split_near_duplicate_audit(
        meta, dev_ids={"dev1", "dev2"}, test_ids={"test1", "test2"}, embeddings_by_id=emb, cosine_threshold=0.98
    )
    assert len(out["url_cross_split_matches"]) == 1
    assert out["url_cross_split_matches"][0]["time_overlap_seconds"] == pytest.approx(5.0)
    assert len(out["content_hash_cross_split_matches"]) == 1
    assert len(out["embedding_near_duplicate_matches"]) == 1
    assert out["embedding_near_duplicate_matches"][0]["test_video_id"] == "test1"
