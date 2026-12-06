"""Tests for source-clustered paired statistics, Holm-Bonferroni, interactions, and CPU diagnostics."""

from __future__ import annotations

import numpy as np

from uarcap_120h.evidence_diagnostics import (
    compute_ranking_topk_overlap,
    diagnose_generated_outputs_and_lexical_adoption,
    diagnose_input_evidence_pack,
    pairwise_jaccard_mean,
    pairwise_tfidf_cosine_mean,
)
from uarcap_120h.stats_analysis import (
    holm_bonferroni,
    paired_difference,
    paired_interaction,
    run_unified_statistical_suite,
)


def test_holm_bonferroni_exact_step_down() -> None:
    raw = [0.01, 0.04, 0.03, 0.005]
    # Sorted: 0.005 (*4=0.02), 0.01 (*3=0.03), 0.03 (*2=0.06), 0.04 (*1=0.04 -> monotonic max=0.06)
    adj = holm_bonferroni(raw)
    assert abs(adj[3] - 0.02) < 1e-12
    assert abs(adj[0] - 0.03) < 1e-12
    assert abs(adj[2] - 0.06) < 1e-12
    assert abs(adj[1] - 0.06) < 1e-12


def test_source_clustered_paired_diff_and_formal_interaction() -> None:
    rng = np.random.default_rng(123)
    qids = [f"v{i:03d}" for i in range(120)]
    clusters = {q: f"yt_{i // 2:02d}" for i, q in enumerate(qids)}

    base = {q: float(0.70 + rng.normal(0, 0.05)) for q in qids}
    # Effect A = -0.025 (x100 = -2.5), Effect B = -0.005 (x100 = -0.5) => Interaction = -2.0
    a0 = dict(base)
    a1 = {q: base[q] - 0.025 + float(rng.normal(0, 0.005)) for q in qids}
    b0 = dict(base)
    b1 = {q: base[q] - 0.005 + float(rng.normal(0, 0.005)) for q in qids}

    diff = paired_difference(a1, a0, clusters, n_boot=500, seed=42)
    assert -3.0 < diff["estimate"] < -2.0
    assert diff["p_value"] < 1e-4
    assert diff["n_clusters"] == 60

    inter = paired_interaction(a1, a0, b1, b0, clusters, n_boot=500, seed=42)
    assert -2.5 < inter["interaction"]["estimate"] < -1.5
    assert inter["interaction"]["p_value"] < 1e-4
    assert "component_effect_a" in inter and "component_effect_b" in inter


def test_unified_statistical_suite_separates_confirmatory_and_exploratory() -> None:
    rng = np.random.default_rng(7)
    qids = [f"v{i:03d}" for i in range(60)]
    clusters = {q: f"src_{i // 2}" for i, q in enumerate(qids)}

    def gen(mean: float) -> dict[str, float]:
        return {q: float(mean + rng.normal(0, 0.02)) for q in qids}

    scores = {
        "p0__msrvtt_orig__original__k7": gen(0.708),
        "p0__msrvtt_orig__original__k5": gen(0.709),
        "p0__videoufo_full__original__k7": gen(0.685),
        "p0__videoufo_full__original__k5": gen(0.697),
        "p0__videoufo_full__original__k1": gen(0.684),
        "p1__videoufo_full__d__k7": gen(0.680),
        "p1__videoufo_full__d__k1": gen(0.710),
        "p2__videoufo_full__f5_joint_span__k7": gen(0.699),
        "p2__videoufo_full__f2_random_span__k7": gen(0.687),
    }
    report = run_unified_statistical_suite(scores, clusters, split_name="test2690", n_boot=300, seed=99)
    assert "CONF_1_FULL_VS_ORIG_K7" in report["confirmatory_family"]
    assert "CONF_2_DB_X_K5_TO_K7" in report["confirmatory_family"]
    assert "CONF_4_VIDEOUFO_FULL_F5_VS_ORIG_K7" in report["confirmatory_family"]
    assert "CONF_5_VIDEOUFO_FULL_F5_VS_F2_RAND_K7" in report["confirmatory_family"]
    assert "holm_p" in report["confirmatory_family"]["CONF_1_FULL_VS_ORIG_K7"]
    assert len(report["exploratory_family"]) >= 4


def test_evidence_diagnostics_metrics() -> None:
    redundant_pack = ["a man plays guitar on stage", "a man plays guitar on stage", "a man plays guitar on a stage"]
    diverse_pack = ["a chef slices tomatoes", "a plane lands at sunset", "kids swim in blue pool"]
    assert pairwise_jaccard_mean(redundant_pack) > pairwise_jaccard_mean(diverse_pack)
    assert pairwise_tfidf_cosine_mean(redundant_pack) > pairwise_tfidf_cosine_mean(diverse_pack)

    ext_a = {"q1": [redundant_pack, [0.35, 0.34, 0.33], [["c1"], ["c2"], ["c3"]]]}
    ext_b = {"q1": [diverse_pack, [0.30, 0.29, 0.28], [["d1"], ["d2"], ["d3"]]]}
    ov = compute_ranking_topk_overlap(ext_a, ext_b, k=3)
    assert ov["mean_set_overlap_frac"] == 0.0

    in_diag = diagnose_input_evidence_pack(ext_a, k=3)
    assert in_diag["invalid_or_empty_input_rate"] == 0.0
    assert in_diag["mean_pack_jaccard"] > 0.7

    out_diag = diagnose_generated_outputs_and_lexical_adoption(
        preds_target={"q1": "a man plays acoustic guitar on stage"},
        ext_payload=ext_a,
        k=3,
        preds_baseline={"q1": "a person performs music"},
    )
    assert out_diag["mean_novel_word_adoption_from_pack"] > 0.5
    assert out_diag["pct_captions_changed_vs_baseline"] == 100.0
