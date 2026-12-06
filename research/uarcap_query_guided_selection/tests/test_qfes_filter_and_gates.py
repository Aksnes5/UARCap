"""Tests for QFES decomposition, SVO/negation protection, Signal 1/2, all 6 controls, & 4-tier gates."""

from __future__ import annotations

import pytest

from uarcap_qfes.constants import P2_METHODS
from uarcap_qfes.qfes_filter import (
    apply_qfes_method_to_query,
    compute_dedup_support_weights,
    compute_pool_idf_weighted,
    decompose_caption_rule_based,
    evaluate_qfes_four_tier_gates,
    score_span_cross_caption_support,
)


def test_svo_negation_protection_and_conservative_fallback() -> None:
    # Negation inside modifier clause must stay protected
    spans, fb = decompose_caption_rule_based("a boy rides a bicycle without any helmet in the park")
    assert fb is False
    neg_spans = [u for u in spans if "without" in u.text.lower()]
    assert neg_spans and all(u.protected for u in neg_spans)
    assert spans[0].protected is True  # Core SVO protected

    # Short caption with no safe removable modifier triggers conservative fallback
    short_spans, short_fb = decompose_caption_rule_based("a dog runs fast")
    assert short_fb is True
    assert len(short_spans) == 1 and short_spans[0].protected is True


def test_signal2_self_exclusion_and_near_duplicate_downweighting() -> None:
    # 3 near-duplicate copies of the same caption from the same source video vs 2 independent captions
    pool = [
        "a chef slices carrots in a bright kitchen with wooden cabinets",
        "a chef slices carrots in a bright kitchen with wooden cabinets",
        "a chef slices carrots in a bright kitchen with wooden cabinets",
        "a woman chops vegetables on a counter",
        "someone cooks food indoors",
    ]
    cids = [["vidA.0"], ["vidA.1"], ["vidA.2"], ["vidB.0"], ["vidC.0"]]
    w = compute_dedup_support_weights(pool, pool_clip_ids=cids, near_dup_jaccard=0.85)
    # Repeated copies from vidA must be strongly down-weighted relative to independent sources vidB/vidC
    assert w[0] <= 1.0 / 3.0 + 1e-9
    assert w[3] == 1.0 and w[4] == 1.0

    # Unique span appearing ONLY in host caption (index 3) must get 0.0 self-excluded support
    pool_no_dup = [
        "a chef slices carrots in a kitchen with rarexylophone",
        "a chef slices carrots in a kitchen",
        "a woman cooks soup at home",
    ]
    w2 = compute_dedup_support_weights(pool_no_dup)
    idf2 = compute_pool_idf_weighted(pool_no_dup, w2)
    segs2 = [[c] for c in pool_no_dup]
    sup_unique = score_span_cross_caption_support("with rarexylophone", 0, pool_no_dup, segs2, w2, idf2)
    sup_shared = score_span_cross_caption_support("in a kitchen", 0, pool_no_dup, segs2, w2, idf2)
    assert sup_shared > sup_unique


def test_qfes_six_methods_budget_matching_seed_repro_and_four_tier_gates() -> None:
    pool = [
        "a man plays a guitar on a wooden stage wearing a black jacket in front of lights",
        "a musician plays acoustic guitar on stage during a live concert in a hall",
        "a man sings and plays guitar on a small stage with bright spotlights behind him",
        "a guitarist performs on stage in a dark room with people watching nearby",
        "a person plays a guitar inside a music studio with microphones on the table",
        "a performer strums an instrument on a stage wearing sunglasses near a speaker",
        "a man holds a guitar on a stage with red curtains in the background",
        "a singer plays guitar during a performance at night",
    ]
    orig_k5 = pool[:5]

    def mock_visual_sim(texts: list[str]) -> list[float]:
        # Higher score for visually grounded "stage / guitar" spans, lower for spurious "wooden / dark / red curtains"
        out = []
        for t in texts:
            tl = t.lower()
            sc = 0.25 + 0.15 * ("stage" in tl) + 0.12 * ("guitar" in tl) - 0.10 * ("wearing" in tl) - 0.08 * ("behind" in tl)
            out.append(sc)
        return out

    recs_by_method = {}
    for m in P2_METHODS:
        rec = apply_qfes_method_to_query(
            query_id="q_dev_1",
            pool_top20_captions=pool,
            original_topk_captions=orig_k5,
            method=m,
            deletion_ratio=0.25,
            alpha=0.50,
            seed_a=20261206,
            seed_b=20261207,
            decompose_fn=decompose_caption_rule_based,
            query_text_sim_fn=mock_visual_sim if m in {"f4_visual_only", "f5_qfes_joint"} else None,
        )
        recs_by_method[m] = [rec]

    # Deterministic seed reproducibility for F2-A
    rec_a2 = apply_qfes_method_to_query(
        query_id="q_dev_1", pool_top20_captions=pool, original_topk_captions=orig_k5,
        method="f2a_random_span_seedA", deletion_ratio=0.25, alpha=0.50,
        seed_a=20261206, seed_b=20261207, decompose_fn=decompose_caption_rule_based,
    )
    assert rec_a2["filtered_captions"] == recs_by_method["f2a_random_span_seedA"][0]["filtered_captions"]

    # Evaluate 4-tier gates: passes when dev300 F5 > Original & F5 > Random
    gate_pass = evaluate_qfes_four_tier_gates(
        recs_by_method,
        dev300_cider_by_method={"f5_qfes_joint": 71.5, "f2a_random_span_seedA": 70.1, "f2b_random_span_seedB": 70.3},
        dev300_original_k7_cider=70.8,
        allowed_dev300_ids={"q_dev_1"},
    )
    assert gate_pass["gate_1_engineering_pass"] is True
    assert gate_pass["gate_2_intervention_validity_pass"] is True
    assert gate_pass["gate_3_budget_matching_pass"] is True
    assert gate_pass["p2_formal_authorized"] is True
    assert gate_pass["gate_4_extension_authorized"] is True

    # Negative dev300 result must authorize P2 (for honest negative reporting) but BLOCK Gate 4 extension!
    gate_neg = evaluate_qfes_four_tier_gates(
        recs_by_method,
        dev300_cider_by_method={"f5_qfes_joint": 69.5, "f2a_random_span_seedA": 70.1, "f2b_random_span_seedB": 70.3},
        dev300_original_k7_cider=70.8,
        allowed_dev300_ids={"q_dev_1"},
    )
    assert gate_neg["p2_formal_authorized"] is True
    assert gate_neg["gate_4_extension_authorized"] is False

    # Leakage violation (non-dev300 query ID) MUST fail Gate 1 immediately!
    gate_leak = evaluate_qfes_four_tier_gates(recs_by_method, allowed_dev300_ids={"q_other_only"})
    assert gate_leak["gate_1_engineering_pass"] is False
    assert len(gate_leak["leakage_violations"]) > 0
