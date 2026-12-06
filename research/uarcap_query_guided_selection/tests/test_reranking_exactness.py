"""Tests for exact Original (beta=1.2), Historical D (beta=1.0 j!=i), CF reranking, & anti-fabrication."""

from __future__ import annotations

import pytest

from uarcap_qfes.reranking import (
    build_all_rankings_from_top20,
    normalize_msrvtt_raw_top20_to_entries,
    pycocoevalcap_rouge_calc_score,
    rank_cf_raw_xclip,
    rank_historical_d_sentence_rouge,
    rank_original_phrase_rouge,
    rouge_l_sentence_f1_historical_d,
    verify_ranking_consistency,
)


def test_rouge_formulas_exact_beta_and_self_exclusion() -> None:
    # pycocoevalcap ROUGE beta=1.2 vs historical D beta=1.0
    s_orig = pycocoevalcap_rouge_calc_score("a man riding a horse", ["a man riding"], beta=1.2)
    # LCS=3, len_c=5 -> P=0.6, len_r=3 -> R=1.0 -> (1+1.44)*0.6*1.0 / (1.0 + 1.44*0.6)
    expected_orig = (2.44 * 0.6) / (1.0 + 1.44 * 0.6)
    assert abs(s_orig - expected_orig) < 1e-12

    s_d = rouge_l_sentence_f1_historical_d("A man riding a horse", "a man riding")
    # LCS=3, P=0.6, R=1.0 -> 2*0.6*1.0/(1.6) = 0.75
    assert abs(s_d - 0.75) < 1e-12


def test_rankings_original_d_cf_deterministic_and_consistent() -> None:
    entries = [
        {"caption": "a man plays guitar on a stage", "score": 0.42, "clip_ids": ["c1"]},
        {"caption": "a man plays guitar on a stage loudly", "score": 0.39, "clip_ids": ["c2"]},
        {"caption": "a man plays guitar on stage", "score": 0.35, "clip_ids": ["c3"]},
        {"caption": "completely unrelated ocean wave sunset", "score": 0.45, "clip_ids": ["c4"]},
    ]
    # CF must strictly order by raw X-CLIP score descending (c4 first!)
    cf_caps, cf_scores, _, _ = rank_cf_raw_xclip(entries)
    assert cf_caps[0] == "completely unrelated ocean wave sunset"
    assert cf_scores == sorted(cf_scores, reverse=True)

    # Historical D must put consensus guitar captions ahead of unrelated outlier c4
    d_caps, d_scores, _, _ = rank_historical_d_sentence_rouge(entries)
    assert d_caps[-1] == "completely unrelated ocean wave sunset"
    assert d_scores[-1] == 0.0

    # Original phrase-ROUGE includes self-match (j==i) -> even outlier gets positive score 1/N
    segs = [[e["caption"]] for e in entries]
    o_caps, o_scores, _, _ = rank_original_phrase_rouge(entries, segs, beta=1.2)
    assert o_caps[-1] == "completely unrelated ocean wave sunset"
    assert abs(o_scores[-1] - 0.25) < 1e-12

    # Full builder consistency audit
    top20 = {"q1": entries}
    all_r = build_all_rankings_from_top20(top20)
    for rname in ("original", "d", "cf"):
        cons = verify_ranking_consistency(top20, all_r[rname])
        assert cons["passed"] is True


def test_refuses_to_fabricate_msrvtt_top20_from_top7() -> None:
    fake_top7_only = {
        "video0": [[f"cap {i}" for i in range(7)], [0.5 - 0.01 * i for i in range(7)], [[f"v{i}"] for i in range(7)]],
        "video1": [[f"cap {i}" for i in range(7)], [0.5 - 0.01 * i for i in range(7)], [[f"v{i}"] for i in range(7)]],
    }
    with pytest.raises(ValueError, match="refusing to fabricate Top-20 from Top-7"):
        normalize_msrvtt_raw_top20_to_entries(fake_top7_only)
