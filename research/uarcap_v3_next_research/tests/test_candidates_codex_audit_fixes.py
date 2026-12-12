"""Regression tests for Codex Audit issues I01, I02 & isolated G4 pool-invariant standardization candidate."""

from __future__ import annotations

import pytest

from uarcap_v3_next_research.candidates.g1_entity_aware_qfes import (
    G1EntityAwareConfig,
    apply_g1_entity_aware_qfes,
    score_sentence_entity_risk,
)
from uarcap_v3_next_research.candidates.g3_dual_db_fusion import (
    G3DualDBConfig,
    fuse_dual_database_candidates,
)
from uarcap_v3_next_research.candidates.g4_pool_invariant_standardization import (
    ENABLED_BY_DEFAULT as G4_DEFAULT,
    PRODUCTION_AUTHORIZATION_STATUS as G4_AUTH,
    G4StandardizationConfig,
    fit_dev300_signal_scale,
    measure_cross_k_standardization_drift,
    score_spans_with_standardization,
)


def test_i01_g3_forbids_missing_qfes_callback_and_sums_rrf_across_both_dbs() -> None:
    """I01 (P2): dual_db_plus_frozen_qfes MUST raise when callback is None, and RRF must sum across DBs."""
    m = [
        {"caption": "shared camel caption", "score": 27.0},
        {"caption": "msrvtt only caption one", "score": 26.5},
        {"caption": "msrvtt only caption two", "score": 26.0},
    ]
    v = [
        {"caption": "videoufo only caption one", "score": 0.34},
        {"caption": "shared camel caption", "score": 0.33},
        {"caption": "videoufo only caption two", "score": 0.30},
    ]

    with pytest.raises(ValueError, match="MISSING_REQUIRED_CALLBACK"):
        fuse_dual_database_candidates(
            query_id="q1",
            msrvtt_candidates=m,
            videoufo_candidates=v,
            config=G3DualDBConfig(mode="dual_db_plus_frozen_qfes", k=3),
            frozen_qfes_fn=None,
        )

    # Verify RRF aggregates 1/(c+rank) across BOTH DBs for shared canonical caption!
    rrf = fuse_dual_database_candidates(
        query_id="q1",
        msrvtt_candidates=m,
        videoufo_candidates=v,
        config=G3DualDBConfig(mode="within_db_rank_fusion_rrf", k=3, rrf_c=60.0, msrvtt_weight=0.5),
    )
    top = rrf["selected_entries"][0]
    assert top["caption"] == "shared camel caption"
    assert set(top["contributing_dbs"]) == {"msrvtt_orig", "videoufo_full"}
    expected_sum = 0.5 / 61.0 + 0.5 / 62.0
    assert top["fusion_score"] == pytest.approx(expected_sum, abs=1e-9)

    # Callback count mismatch is rejected explicitly
    with pytest.raises(ValueError, match="QFES_CALLBACK_COUNT_MISMATCH"):
        fuse_dual_database_candidates(
            query_id="q1",
            msrvtt_candidates=m,
            videoufo_candidates=v,
            config=G3DualDBConfig(mode="dual_db_plus_frozen_qfes", k=3),
            frozen_qfes_fn=lambda pool, caps: caps[:1],
        )


def test_i02_g1_singleton_consensus_unknown_and_missing_span_callback_rejected() -> None:
    """I02 (P2): singleton caption gets consensus=None (UNKNOWN_SINGLETON), never 1.0; missing callback raises."""
    scored = score_sentence_entity_risk(
        ["A robotic arm is moving in a lab."],
        query_text_sim_fn=lambda xs: [0.15 for _ in xs],
    )
    assert len(scored) == 1
    assert scored[0]["core_entity_consensus"] is None
    assert scored[0]["consensus_status"] == "UNKNOWN_SINGLETON"

    for mode in ("frozen_qfes_span_only", "combined_entity_plus_span"):
        with pytest.raises(ValueError, match="MISSING_REQUIRED_CALLBACK"):
            apply_g1_entity_aware_qfes(
                query_id="q1",
                topk_captions=["A robotic arm is moving."],
                pool_top20_captions=["A robotic arm is moving."],
                query_text_sim_fn=lambda xs: [0.25 for _ in xs],
                config=G1EntityAwareConfig(mode=mode),
                span_filter_fn=None,
            )


def test_g4_pool_invariant_and_dev300_standardization_eliminates_cross_k_drift() -> None:
    """G4 candidate: fixed-Top20-pool and dev300-calibrated z-scoring eliminate cross-k Z(S) shift."""
    assert G4_DEFAULT is False
    assert G4_AUTH == "NOT_AUTHORIZED_FOR_PRODUCTION"

    with pytest.raises(ValueError, match="FORBIDDEN_TEST_CALIBRATION"):
        fit_dev300_signal_scale([0.2, 0.3], [0.1, 0.4], split_name="test2690")

    ids_k5 = ["s0", "s1", "s2", "s3", "s4"]
    v_k5 = [0.20, 0.30, 0.25, 0.22, 0.28]
    s_k5 = [0.10, 0.40, 0.20, 0.15, 0.35]

    ids_k7 = ids_k5 + ["s5", "s6"]
    v_k7 = v_k5 + [0.05, 0.08]
    s_k7 = s_k5 + [0.80, 0.90]  # rank 6/7 spans shift within-query mean & std!

    pool_v = v_k7 + [0.12, 0.18, 0.26, 0.31]
    pool_s = s_k7 + [0.05, 0.25, 0.45, 0.55]

    # 1. Baseline within-k standardization reproduces Codex's cross-k shift
    cfg_base = G4StandardizationConfig(mode="within_query_k_dependent")
    d_base = measure_cross_k_standardization_drift(
        score_spans_with_standardization(span_ids=ids_k5, visual_raw=v_k5, support_raw=s_k5, config=cfg_base),
        score_spans_with_standardization(span_ids=ids_k7, visual_raw=v_k7, support_raw=s_k7, config=cfg_base),
    )
    assert d_base["n_raw_support_unchanged"] == 5
    assert d_base["n_support_z_changed"] == 5
    assert d_base["cross_k_invariant"] is False

    # 2. Fixed Top-20 pool standardization achieves 0/5 drift across k=5 -> k=7!
    cfg_pool = G4StandardizationConfig(mode="fixed_pool_top20_standardization")
    d_pool = measure_cross_k_standardization_drift(
        score_spans_with_standardization(
            span_ids=ids_k5, visual_raw=v_k5, support_raw=s_k5, config=cfg_pool, pool_visual_raw=pool_v, pool_support_raw=pool_s
        ),
        score_spans_with_standardization(
            span_ids=ids_k7, visual_raw=v_k7, support_raw=s_k7, config=cfg_pool, pool_visual_raw=pool_v, pool_support_raw=pool_s
        ),
    )
    assert d_pool["cross_k_invariant"] is True
    assert d_pool["n_support_z_changed"] == 0 and d_pool["n_joint_score_changed"] == 0

    # 3. dev300 frozen global scale achieves 0/5 drift across k=5 -> k=7!
    dev_scale = fit_dev300_signal_scale(pool_v, pool_s, split_name="dev300")
    cfg_dev = G4StandardizationConfig(mode="dev300_frozen_scale_calibration")
    d_dev = measure_cross_k_standardization_drift(
        score_spans_with_standardization(span_ids=ids_k5, visual_raw=v_k5, support_raw=s_k5, config=cfg_dev, dev_scale=dev_scale),
        score_spans_with_standardization(span_ids=ids_k7, visual_raw=v_k7, support_raw=s_k7, config=cfg_dev, dev_scale=dev_scale),
    )
    assert d_dev["cross_k_invariant"] is True
    assert d_dev["n_joint_score_changed"] == 0
