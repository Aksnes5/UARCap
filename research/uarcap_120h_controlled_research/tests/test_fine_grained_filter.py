"""Tests for P2 true intra-caption fine-grained filtering (F1..F5), safety, and non-leakage."""

from __future__ import annotations

import pytest

from uarcap_120h.fine_grained_filter import (
    audit_p2_filter_integrity_and_non_leakage,
    decompose_caption_rule_based,
    default_word_token_count,
    filter_query_topk,
    select_and_freeze_p2_from_dev300,
)


def _sample_pool() -> list[str]:
    return [
        "a man is playing piano on a dark stage near a red curtain with bright spotlights",
        "a woman is playing piano on a wooden stage near a crowd in a hall",
        "a musician is not singing while playing piano in a bright concert hall",
        "someone is playing piano on a small stage wearing a blue jacket with white buttons",
        "a person is playing piano inside a studio with microphones near a window",
        "a pianist plays piano during a live concert in a theater",
        "hands are playing piano keys on a grand piano in a room",
    ]


def _synthetic_visual_scorer(texts: list[str]) -> list[float]:
    # Reward spans mentioning "piano" or "stage" or "concert"; penalize "curtain", "buttons", "window"
    scores = []
    for t in texts:
        low = t.lower()
        sc = 0.20
        if "piano" in low:
            sc += 0.15
        if "stage" in low:
            sc += 0.12
        if "concert" in low:
            sc += 0.10
        if "curtain" in low or "buttons" in low or "window" in low:
            sc -= 0.12
        scores.append(sc)
    return scores


def test_decomposition_preserves_order_and_protects_core_and_negation() -> None:
    cap = "a musician is not singing while playing piano in a bright concert hall"
    units = decompose_caption_rule_based(cap)
    assert len(units) >= 2
    # Strict monotonic character order
    starts = [u.start_char for u in units]
    assert starts == sorted(starts)
    # Negation must be protected
    neg_units = [u for u in units if "not" in u.text.lower().split()]
    assert neg_units and all(u.protected for u in neg_units)
    # Lead core SVO protected
    assert units[0].protected is True


def test_all_five_methods_integrity_order_budget_and_signal_selectivity() -> None:
    pool = _sample_pool()
    topk = pool[:5]
    methods = ["f1_whole_budget", "f2_random_span", "f3_consensus_span", "f4_visual_span", "f5_joint_span"]
    recs_by_method = {}
    for m in methods:
        rec = filter_query_topk(
            query_id="video7010",
            pool_top20_captions=pool,
            original_topk_captions=topk,
            method=m,
            retention_ratio=0.70,
            alpha=0.50,
            random_seed=2026120602,
            decompose_fn=decompose_caption_rule_based,
            query_text_sim_fn=_synthetic_visual_scorer if m in {"f4_visual_span", "f5_joint_span"} else None,
            token_count_fn=default_word_token_count,
        )
        recs_by_method[m] = [rec]
        assert rec["final_tokens"] < rec["orig_tokens"]
        # F2..F5 preserve exact caption count k while deleting internal spans
        if m != "f1_whole_budget":
            assert rec["n_output_captions"] == len(topk)
        else:
            assert 1 <= rec["n_output_captions"] <= len(topk)

    audit = audit_p2_filter_integrity_and_non_leakage(recs_by_method)
    assert audit["passed"] is True
    assert audit["leakage_violations"] == []

    # F4 visual filter should preferentially drop low-visual spans ("curtain"/"buttons"/"window") while retaining "stage"/"concert"
    f4_joined = " ".join(recs_by_method["f4_visual_span"][0]["filtered_captions"]).lower()
    assert "not" in f4_joined  # Negation strictly preserved!
    assert "stage" in f4_joined

    # F2 determinism under same seed
    rec_f2_repeat = filter_query_topk(
        query_id="video7010",
        pool_top20_captions=pool,
        original_topk_captions=topk,
        method="f2_random_span",
        retention_ratio=0.70,
        alpha=0.50,
        random_seed=2026120602,
        decompose_fn=decompose_caption_rule_based,
        token_count_fn=default_word_token_count,
    )
    assert rec_f2_repeat["filtered_captions"] == recs_by_method["f2_random_span"][0]["filtered_captions"]


def test_p2_dev300_selection_blocks_test2690_leakage() -> None:
    allowed = {f"datasets/MSRVTT-v2/videos/video{i}.mp4" for i in range(10)}
    leaked_row = {
        "retention_ratio": 0.75,
        "alpha": 0.50,
        "evaluated_query_ids": list(allowed) + ["datasets/MSRVTT-v2/videos/video9999.mp4"],
        "integrity_passed": True,
        "signal_stability_passed": True,
        "dev300_mean_cider_f4_f5": 72.0,
    }
    with pytest.raises(RuntimeError, match="DATA LEAKAGE BLOCKED"):
        select_and_freeze_p2_from_dev300([leaked_row], allowed_dev300_ids=allowed)

    clean_rows = [
        {
            "retention_ratio": 0.65,
            "alpha": 0.40,
            "evaluated_query_ids": list(allowed),
            "integrity_passed": True,
            "signal_stability_passed": True,
            "dev300_mean_cider_f4_f5": 69.5,
            "dev300_cider_f5": 69.6,
        },
        {
            "retention_ratio": 0.75,
            "alpha": 0.50,
            "evaluated_query_ids": list(allowed),
            "integrity_passed": True,
            "signal_stability_passed": True,
            "dev300_mean_cider_f4_f5": 70.4,
            "dev300_cider_f5": 70.5,
        },
    ]
    frozen = select_and_freeze_p2_from_dev300(clean_rows, allowed_dev300_ids=allowed)
    assert frozen["frozen_status"] == "FROZEN_FROM_DEV300"
    assert frozen["selected_retention_ratio"] == 0.75
    assert frozen["selected_alpha"] == 0.50
    assert frozen["test2690_accessed"] is False
