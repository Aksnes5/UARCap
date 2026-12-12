"""Comprehensive CPU unit & real-case tests for Work Packages F, G (G1-G4), and K."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from uarcap_v3_next_research.candidates.g1_entity_aware_qfes import (
    ENABLED_BY_DEFAULT as G1_DEFAULT,
    PRODUCTION_AUTHORIZATION_STATUS as G1_AUTH,
    G1EntityAwareConfig,
    apply_g1_entity_aware_qfes,
)
from uarcap_v3_next_research.candidates.g2_adaptive_deletion_qfes import (
    ENABLED_BY_DEFAULT as G2_DEFAULT,
    G2AdaptiveDeletionConfig,
    compute_mean_matched_ratio_on_dev,
    select_adaptive_deletion_ratio,
)
from uarcap_v3_next_research.candidates.g3_dual_db_fusion import (
    ENABLED_BY_DEFAULT as G3_DEFAULT,
    G3DualDBConfig,
    detect_cross_db_scale_mismatch,
    fit_dev300_score_calibration,
    fuse_dual_database_candidates,
)
from uarcap_v3_next_research.interventions.mechanism_interventions import (
    ENABLED_BY_DEFAULT as F_DEFAULT,
    audit_frozen_p8a_p8b_conditions,
    build_core_entity_conflict_intervention,
    build_expression_style_intervention,
    build_length_control_intervention,
    build_local_modifier_intervention,
    build_redundancy_control_intervention,
    build_visual_retrieval_interaction_protocol,
)
from uarcap_v3_next_research.reserve_matrix import (
    REQUIRED_18_FIELDS,
    build_optional_experiment_matrix,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
ALL_CASES_JSON = REPO_ROOT / "research" / "uarcap_v3_live_status" / "retrieval_case_analysis" / "ALL_CASES.json"


# ---------------------------------------------------------------------------
# Work Package F: P8 Audit & Controlled Interventions F-A..F-F
# ---------------------------------------------------------------------------

def test_wp_f_p8_audit_and_interventions_fa_to_ff() -> None:
    assert F_DEFAULT is False

    # P8A/P8B audit (verifies observational downgrade when min cell < 70%)
    p8 = audit_frozen_p8a_p8b_conditions(
        p8a_packs={
            "high_rel_low_red": {"q1": ["a camel walks in desert", "two tourists ride animals"]},
            "high_rel_high_red": {"q1": ["a camel walks in desert", "a camel is walking in desert"]},
        },
        p8b_state_counts={"high_rel_high_sup": 1400, "high_rel_low_sup": 900, "low_rel_high_sup": 300, "low_rel_low_sup": 390},
        n_total_queries=2990,
    )
    assert p8["p8b_downgraded_to_observational"] is True
    assert p8["p8a_arm_diagnostics"]["high_rel_high_red"]["mean_pairwise_jaccard_redundancy"] > p8["p8a_arm_diagnostics"]["high_rel_low_red"]["mean_pairwise_jaccard_redundancy"]

    # F-A Length control
    caps = [
        "A small robotic arm is moving slowly inside a clean science laboratory.",
        "A toy robot climbs smoothly up a glass wall during a demonstration.",
        "Engineers test a miniature climbing machine on a vertical surface.",
    ]
    fa = build_length_control_intervention(caps, target_token_budgets=(15, 30, 50))
    assert fa["validity_check"]["all_non_empty"] is True
    assert fa["variants"]["budget_15"]["realized_tokens"] <= fa["variants"]["budget_50"]["realized_tokens"]

    # F-B Redundancy control
    pool20 = [
        {"caption": "a man plays volleyball on the beach", "score": 0.34},
        {"caption": "a man is playing volleyball on the beach", "score": 0.33},
        {"caption": "men are playing beach volleyball outdoors", "score": 0.32},
        {"caption": "athletes jump near a sports net", "score": 0.31},
        {"caption": "spectators watch a sunny coastal tournament", "score": 0.30},
        {"caption": "a ball flies over a white net in daylight", "score": 0.29},
    ]
    fb = build_redundancy_control_intervention(pool20, k=3)
    assert fb["validity_check"]["redundancy_separated"] is True

    # F-C Local modifier pruning (strips `in a laboratory` while preserving core)
    fc = build_local_modifier_intervention(["A robotic arm is being controlled by a computer in a laboratory."])
    assert fc["validity_check"]["n_captions_modified"] == 1
    assert fc["validity_check"]["all_core_clauses_preserved"] is True
    assert "laboratory" not in fc["modifier_pruned_captions"][0].lower()
    assert "robotic arm" in fc["modifier_pruned_captions"][0].lower()

    # F-D Synthetic entity conflict (explicitly marked synthetic!)
    fd = build_core_entity_conflict_intervention(["A camel walks across the desert."], {"camel": "kangaroo"})
    assert fd["is_synthetic_intervention"] is True
    assert "kangaroo" in fd["entity_conflict_captions"][0].lower()

    # F-E Expression style transform (volleyball case)
    fe = build_expression_style_intervention("people are playing volleyball")
    assert fe["variants"]["passive_event"] == "a volleyball game is being played"
    assert fe["est_gpu_hours_test2690"] == 0.0

    # F-F Visual x retrieval protocol reuses existing k=0
    ff = build_visual_retrieval_interaction_protocol()
    assert "p1__zero_text__none__k0" in ff["reusable_existing_arms"]


# ---------------------------------------------------------------------------
# Work Package G1: Core-Entity-Aware QFES (Robot Case `video9141`)
# ---------------------------------------------------------------------------

def test_wp_g1_entity_aware_qfes_rejects_or_replaces_robotic_arm_from_pool() -> None:
    assert G1_DEFAULT is False and G1_AUTH == "NOT_AUTHORIZED_FOR_PRODUCTION"

    topk = [
        "A robotic arm is being controlled by a computer in a laboratory.",
        "A small wall climbing robot moves up a smooth surface.",
        "A tiny climbing robot crawls on a vertical glass wall.",
    ]
    pool20 = topk + [
        "A miniature robot climbs vertically across a glass panel.",
        "A remote controlled robot moves along a wall.",
    ]

    def mock_sim_fn(texts):
        # Assign low similarity to `robotic arm` core phrase, high similarity to `climbing robot`
        out = []
        for t in texts:
            tl = t.lower()
            if "arm" in tl:
                out.append(0.14 if "laboratory" not in tl else 0.23)
            elif "climbing" in tl or "climbs" in tl:
                out.append(0.32)
            else:
                out.append(0.25)
        return out

    cfg_rr = G1EntityAwareConfig(enabled=False, mode="sentence_risk_only", action_policy="reject_or_replace", min_entity_visual_sim=0.22, min_entity_consensus=0.20)
    res_rr = apply_g1_entity_aware_qfes(query_id="video9141", topk_captions=topk, pool_top20_captions=pool20, query_text_sim_fn=mock_sim_fn, config=cfg_rr)
    assert len(res_rr["rejected_captions"]) == 1
    assert "robotic arm" in res_rr["rejected_captions"][0].lower()
    assert len(res_rr["replaced_from_pool"]) == 1
    assert all(c in pool20 for c in res_rr["filtered_captions"])  # NEVER hallucinates non-pool text!

    # Verify all control modes run cleanly
    for mode in ("original", "frozen_qfes_span_only", "combined_entity_plus_span", "random_matched_budget"):
        r = apply_g1_entity_aware_qfes(
            query_id="video9141", topk_captions=topk, pool_top20_captions=pool20,
            query_text_sim_fn=mock_sim_fn,
            config=G1EntityAwareConfig(mode=mode),
            span_filter_fn=lambda xs: [x.replace(" in a laboratory", "") for x in xs],
        )
        assert len(r["filtered_captions"]) >= 1


# ---------------------------------------------------------------------------
# Work Package G2: Adaptive Deletion Ratio QFES
# ---------------------------------------------------------------------------

def test_wp_g2_adaptive_deletion_ratio_all_controls() -> None:
    assert G2_DEFAULT is False
    caps_noisy = [
        "A robotic arm in a lab is tested by researchers.",
        "A metallic machine sits on a bright table in a studio.",
        "A person talks about engineering in an office.",
    ]
    caps_clean = [
        "A camel walks in the desert.",
        "A camel walks across sand.",
        "A camel is walking.",
    ]
    cfg_zero = G2AdaptiveDeletionConfig(mode="zero_tuning_deterministic_adaptive", r_min=0.05, r_max=0.35)
    sel_noisy = select_adaptive_deletion_ratio("q_noisy", caps_noisy, [0.22, 0.19, 0.14], legal_removable_token_frac=0.40, config=cfg_zero)
    sel_clean = select_adaptive_deletion_ratio("q_clean", caps_clean, [0.35, 0.34, 0.33], legal_removable_token_frac=0.12, config=cfg_zero)

    assert sel_noisy["distinct_from_p5_a3"] is True
    assert sel_noisy["uses_test_cider_at_runtime"] is False
    # Clean caption capped strictly by core preservation ceiling (0.12)
    assert sel_clean["selected_deletion_ratio"] <= 0.12
    assert sel_noisy["selected_deletion_ratio"] > sel_clean["selected_deletion_ratio"]

    mean_r = compute_mean_matched_ratio_on_dev([sel_noisy, sel_clean])
    for mode in ("fixed_20pct_baseline", "random_budget_ctrl", "mean_token_matched_ctrl", "dev300_calibrated_adaptive"):
        res = select_adaptive_deletion_ratio(
            "q_test", caps_noisy, [0.24, 0.21, 0.18], 0.30,
            G2AdaptiveDeletionConfig(mode=mode),
            mean_matched_ratio_override=mean_r,
        )
        assert 0.0 <= res["selected_deletion_ratio"] <= 0.30


# ---------------------------------------------------------------------------
# Work Package G3: Dual-Database Complementary Retrieval (Tested on REAL Cases!)
# ---------------------------------------------------------------------------

def test_wp_g3_dual_db_fusion_scale_guard_and_real_cases() -> None:
    assert G3_DEFAULT is False

    # Confirm test-split calibration is explicitly forbidden
    with pytest.raises(ValueError, match="FORBIDDEN_TEST_CALIBRATION"):
        fit_dev300_score_calibration([26.0, 27.0], [0.26, 0.28], split_name="test2690")

    # Test on REAL retrieval Top-20 data from ALL_CASES.json (actual ~26 logit vs ~0.26 cosine scales!)
    assert ALL_CASES_JSON.exists()
    raw_cases = json.loads(ALL_CASES_JSON.read_text(encoding="utf-8"))
    sample_case = next(
        c for c in raw_cases["cases"]
        if c.get("retrieval", {}).get("msrvtt", {}).get("raw_top20")
        and c.get("retrieval", {}).get("videoufo", {}).get("raw_top20")
    )
    m_raw = sample_case["retrieval"]["msrvtt"]["raw_top20"]
    v_raw = sample_case["retrieval"]["videoufo"]["raw_top20"]
    m_cands = [{"caption": e["caption"], "score": float(e.get("similarity_raw", e.get("score", 0.0)))} for e in m_raw]
    v_cands = [{"caption": e["caption"], "score": float(e.get("similarity_raw", e.get("score", 0.0)))} for e in v_raw]

    # Verify scale mismatch detection catches REAL MSR-VTT (~26) vs VideoUFO (~0.26) gap!
    mismatch = detect_cross_db_scale_mismatch([x["score"] for x in m_cands], [x["score"] for x in v_cands])
    assert mismatch["scale_mismatch_detected"] is True
    assert mismatch["raw_score_mixing_forbidden"] is True

    cal = fit_dev300_score_calibration([x["score"] for x in m_cands], [x["score"] for x in v_cands], split_name="dev300")
    for mode in (
        "fixed_ratio_mix",
        "within_db_rank_fusion_rrf",
        "dev300_calibrated_score_fusion",
        "cross_db_dedup_fusion",
        "dual_db_plus_frozen_qfes",
        "query_level_source_routing",
    ):
        res = fuse_dual_database_candidates(
            query_id=str(sample_case.get("video_id", "case0")),
            msrvtt_candidates=m_cands,
            videoufo_candidates=v_cands,
            config=G3DualDBConfig(mode=mode, k=5, msrvtt_quota=3),
            calibration=cal,
            frozen_qfes_fn=lambda pool, caps: [c.strip() for c in caps],
        )
        assert res["k_returned"] == 5
        assert res["uses_test_gt"] is False
        assert res["production_authorization"] == "NOT_AUTHORIZED_FOR_PRODUCTION"
        if mode == "fixed_ratio_mix":
            assert res["n_from_msrvtt"] == 3 and res["n_from_videoufo"] == 2


# ---------------------------------------------------------------------------
# Work Package K: Optional Experiment Reserve Matrix (18 Fields, Non-Production)
# ---------------------------------------------------------------------------

def test_wp_k_optional_experiment_matrix_schema_and_isolation() -> None:
    mat = build_optional_experiment_matrix()
    assert mat["total_optional_experiments"] == 11
    assert mat["default_production_authorization"] == "NOT_AUTHORIZED_FOR_PRODUCTION"
    for exp in mat["experiments"]:
        for field in REQUIRED_18_FIELDS:
            assert field in exp
        assert exp["production_authorization_status"] == "NOT_AUTHORIZED_FOR_PRODUCTION"
        assert exp["is_exploratory"] is True
