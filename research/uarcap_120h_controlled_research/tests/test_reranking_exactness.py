"""Mathematical exactness tests for Original, historical D, and CF ranking algorithms."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from uarcap_120h.constants import REPO_ROOT
from uarcap_120h.reranking import (
    build_all_rankings_from_top20,
    normalize_msrvtt_raw_top20_to_entries,
    pycocoevalcap_rouge_calc_score,
    rank_cf_raw_xclip,
    rank_historical_d_sentence_rouge,
    rank_original_phrase_rouge,
    rouge_l_sentence_f1_historical_d,
    verify_ranking_consistency,
)


def test_pycocoevalcap_rouge_exact_parity() -> None:
    eval_dir = REPO_ROOT / "evcap_external" / "evaluation"
    if eval_dir.exists():
        sys.path.insert(0, str(eval_dir))
        from pycocoevalcap.rouge.rouge import Rouge  # type: ignore

        r = Rouge()
        cand = "a man is playing a black piano on stage"
        refs = ["a man", "is playing", "a black piano", "on stage"]
        expected, _ = r.compute_score({"q": refs}, {"q": [cand]})
        got = pycocoevalcap_rouge_calc_score(cand, refs, beta=1.2)
        assert abs(got - float(expected)) < 1e-12


def test_historical_d_sentence_rouge_formula_and_tiebreak() -> None:
    # Verify beta=1.0 F1 exact formula
    # "a man plays guitar" (4 words) vs "a man plays piano" (4 words): LCS=3 => P=0.75, R=0.75, F1=0.75
    assert abs(rouge_l_sentence_f1_historical_d("A man plays guitar", "a man plays piano") - 0.75) < 1e-12
    assert rouge_l_sentence_f1_historical_d("", "hello") == 0.0

    # Tie-break must preserve original Top-20 rank index
    entries = [
        {"caption": "alpha beta", "score": 0.90, "clip_ids": ["c0"]},
        {"caption": "gamma delta", "score": 0.80, "clip_ids": ["c1"]},
    ]
    caps, scores, _, order = rank_historical_d_sentence_rouge(entries)
    assert scores == [0.0, 0.0]
    assert order == [0, 1]
    assert caps == ["alpha beta", "gamma delta"]


def test_original_vs_d_vs_cf_share_same_top20_and_distinguish_consensus_vs_sim() -> None:
    entries = [
        # High X-CLIP similarity outlier (rank 0 in CF, low consensus in Original/D)
        {"caption": "red helicopter flying over snowy mountains", "score": 0.39, "clip_ids": ["c0"]},
        # High consensus cluster (lower X-CLIP sim, higher ROUGE consensus)
        {"caption": "a person playing piano on a wooden stage", "score": 0.31, "clip_ids": ["c1"]},
        {"caption": "a man playing piano on a stage", "score": 0.30, "clip_ids": ["c2"]},
        {"caption": "someone playing piano on a small stage", "score": 0.29, "clip_ids": ["c3"]},
        {"caption": "a woman playing piano on stage", "score": 0.28, "clip_ids": ["c4"]},
    ]
    top20 = {"q1": entries}
    all_r = build_all_rankings_from_top20(top20, rankings=("original", "d", "cf"))

    for rname in ("original", "d", "cf"):
        audit = verify_ranking_consistency(top20, all_r[rname])
        assert audit["passed"] is True

    # CF keeps highest X-CLIP outlier at rank 0
    assert all_r["cf"]["q1"][0][0] == "red helicopter flying over snowy mountains"
    # D and Original promote consensus piano captions ahead of the helicopter outlier
    assert "piano" in all_r["d"]["q1"][0][0]
    assert "piano" in all_r["original"]["q1"][0][0]


def test_original_includes_self_match_unlike_historical_d() -> None:
    # With 2 disjoint captions: D excludes j==i -> score 0.0; Original includes j==i -> score > 0.0
    entries = [
        {"caption": "dogs running", "score": 0.5, "clip_ids": ["c1"]},
        {"caption": "cars parked", "score": 0.4, "clip_ids": ["c2"]},
    ]
    _, scores_d, _, _ = rank_historical_d_sentence_rouge(entries)
    _, scores_o, _, _ = rank_original_phrase_rouge(entries, [["dogs", "running"], ["cars", "parked"]])
    assert scores_d == [0.0, 0.0]
    assert all(s > 0.0 for s in scores_o)


def test_msrvtt_raw_top20_refuses_fabricating_from_top7() -> None:
    fake_top7 = {
        "datasets/MSRVTT-v2/videos/video7010.mp4": [
            [f"cap {i}" for i in range(7)],
            [0.5 - 0.01 * i for i in range(7)],
            [[f"v{i}"] for i in range(7)],
        ]
    }
    with pytest.raises(ValueError, match="refusing to fabricate Top-20 from Top-7"):
        normalize_msrvtt_raw_top20_to_entries(fake_top7)
