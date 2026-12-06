"""Tests for P5 Adaptive Evidence Budget (historical SimGap, A1/A2/A3, dev300 lock, Oracle) & P8-A/B."""

from __future__ import annotations

import pytest

from uarcap_qfes.adaptive_budget import (
    build_adaptive_ext_payload,
    calibrate_adaptive_policy_on_dev300,
    compute_exploratory_oracle_upper_bound,
    select_k_a1_query_relevance,
    select_k_a2_marginal_info_gain,
    select_k_a3_joint_qfes,
    select_k_historical_similarity_gap,
)
from uarcap_qfes.constants import P5_POLICIES
from uarcap_qfes.relevance_consensus_control import (
    build_p8a_relevance_redundancy_subset,
    build_p8b_four_state_conflict_packs,
)


def test_adaptive_policies_abstain_and_anti_leakage_calibration() -> None:
    # Historical similarity gap exact behavior
    assert select_k_historical_similarity_gap([0.45, 0.20, 0.19, 0.18, 0.17, 0.16, 0.15]) == 1
    assert select_k_historical_similarity_gap([0.40, 0.39, 0.38, 0.20, 0.19, 0.18, 0.17]) == 3

    # A1 abstains to k=0 when Top-1 similarity < threshold
    assert select_k_a1_query_relevance([0.12, 0.11, 0.10], abstain_sim_threshold=0.20) == 0
    assert select_k_a1_query_relevance([0.40, 0.39, 0.38, 0.37, 0.36, 0.35, 0.34], abstain_sim_threshold=0.20) == 7

    # A2 stops early when captions are near-identical (low lexical novelty)
    dup_caps = ["a cat jumps on a sofa"] * 7
    assert select_k_a2_marginal_info_gain(dup_caps, min_novel_gain_ratio=0.40) == 1

    # A3 joint QFES abstains on weak signal
    assert select_k_a3_joint_qfes(dup_caps, [0.10] * 7, [0.0] * 7, abstain_sim_threshold=0.20) == 0

    # All 5 P5 policies build valid ext payloads
    base_ext = {
        "q1": [[f"person action {i} scene {i}" for i in range(7)], [0.40 - 0.02 * i for i in range(7)], [[f"c{i}"] for i in range(7)]],
        "q2": [[f"quiet water {i}" for i in range(7)], [0.12 - 0.01 * i for i in range(7)], [[f"d{i}"] for i in range(7)]],
    }
    for pol in P5_POLICIES:
        ext, diag = build_adaptive_ext_payload(["q1", "q2"], base_ext, policy=pol, params={"a1_abstain_sim": 0.20, "frozen_mean_target_tokens": 12})
        assert set(ext.keys()) == {"q1", "q2"}
        assert diag["n_queries"] == 2

    # Calibration strictly rejects any query outside dev300
    with pytest.raises(RuntimeError, match="DATA LEAKAGE BLOCKED"):
        calibrate_adaptive_policy_on_dev300(
            [{"params": {"a": 1}, "dev300_cider": 71.0, "evaluated_query_ids": ["dev1", "test2690_leak"]}],
            allowed_dev300_ids={"dev1", "dev2"},
            default_params={"a": 0},
        )

    # Exploratory Oracle is strictly tagged NON-DEPLOYABLE
    orc = compute_exploratory_oracle_upper_bound(
        {1: {"q1": 0.50, "q2": 0.80}, 7: {"q1": 0.70, "q2": 0.60}}, ["q1", "q2"]
    )
    assert orc["classification"] == "EXPLORATORY_UPPER_BOUND_NON_DEPLOYABLE"
    assert abs(orc["oracle_mean_cider_x100"] - 75.0) < 1e-6


def test_p8a_redundancy_control_and_p8b_observational_downgrade() -> None:
    top20 = []
    # Mix redundant guitar captions and diverse sports/cooking/travel captions at comparable similarities
    base_caps = [
        "a man plays guitar on a stage",
        "a man plays guitar on a stage with lights",
        "a man plays guitar on a stage loudly",
        "a man plays guitar on a wooden stage",
        "a man plays guitar on stage indoors",
        "a woman paints a portrait in an art studio",
        "two dogs chase a red ball across green grass",
        "a chef pours hot soup into a ceramic bowl",
        "a cyclist climbs a steep mountain road at sunrise",
        "children build a large sandcastle near ocean waves",
        "a violinist tunes strings before a symphony rehearsal",
        "passengers board a blue train at a busy station",
    ]
    for i, c in enumerate(base_caps):
        top20.append({"caption": c, "score": 0.40 - 0.002 * i, "clip_ids": [f"src{i}.0"]})

    low_red = build_p8a_relevance_redundancy_subset(top20, k=5, mode="high_rel_low_red")
    high_red = build_p8a_relevance_redundancy_subset(top20, k=5, mode="high_rel_high_red")
    assert low_red["selected_indices"][0] == 0 and high_red["selected_indices"][0] == 0
    assert low_red["pairwise_jaccard"] < high_red["pairwise_jaccard"]

    # P8-B automatic downgrade to OBSERVATIONAL_STRATIFIED_ANALYSIS when token spread exceeds tight bound
    res = build_p8b_four_state_conflict_packs({"q1": top20, "q2": top20}, k=5, max_token_diff_frac=0.001)
    assert res["downgraded_to_observational"] is True
    assert res["interpretation_level"] == "OBSERVATIONAL_STRATIFIED_ANALYSIS"
    assert set(res["ext_by_state"].keys()) == {"high_rel_high_sup", "high_rel_low_sup", "low_rel_high_sup", "low_rel_low_sup"}
