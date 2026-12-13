"""Tests for upgraded G2 Adaptive Budget QFES (Zero-Prune Option, Input-Only Features, EVCap Payload & Priority Order)."""

from __future__ import annotations

import pytest

from uarcap_v3_next_research.candidates.g2_adaptive_deletion_qfes import (
    G2AdaptiveDeletionConfig,
    build_g2_adaptive_evcap_payload,
    select_adaptive_deletion_ratio,
)
from uarcap_v3_next_research.reserve_matrix import build_optional_experiment_matrix


def test_g2_zero_prune_triggers_on_compact_high_relevance_msrvtt_like_query():
    cfg = G2AdaptiveDeletionConfig(mode="zero_prune_tiered_adaptive", allow_zero_prune=True)
    # Compact in-domain MSR-VTT style top-5 (~30 words), high visual relevance, low redundancy
    caps = [
        "a man is playing guitar",
        "someone plays an acoustic guitar",
        "a person strums a guitar",
        "a musician performs a song",
        "a boy sings with guitar",
    ]
    scores = [0.34, 0.33, 0.33, 0.32, 0.32]
    res = select_adaptive_deletion_ratio("video7010", caps, scores, legal_removable_token_frac=0.18, config=cfg)

    assert res["zero_pruned"] is True
    assert res["selected_deletion_ratio"] == 0.0
    assert res["uses_test_cider_at_runtime"] is False
    assert res["uses_test_gt_at_runtime"] is False
    assert res["production_authorization"] == "NOT_AUTHORIZED_FOR_PRODUCTION"


def test_g2_nonzero_pruning_triggers_on_long_noisy_redundant_videoufo_like_query():
    cfg = G2AdaptiveDeletionConfig(mode="zero_prune_tiered_adaptive", allow_zero_prune=True)
    # Long verbose noisy VideoUFO k=7 style (~100 words), weak relevance, high redundancy, abundant modifiers
    caps = [
        "a robotic arm is being controlled by a computer in a modern bright laboratory room with white tables",
        "a robotic arm is being controlled by a computer inside a dark laboratory room with monitors",
        "a robotic arm moves slowly inside a bright laboratory with green lights on the computer screen",
        "a robotic arm is operating on a workbench in a bright laboratory room with wires",
        "a robotic arm is displayed on a television screen inside a bright laboratory room",
        "a robotic arm is tested by an engineer in a bright laboratory room with cables",
        "a robotic arm is shown in an advertisement video inside a bright laboratory room",
    ]
    scores = [0.24, 0.21, 0.19, 0.17, 0.16, 0.15, 0.14]
    res = select_adaptive_deletion_ratio("video9141", caps, scores, legal_removable_token_frac=0.45, config=cfg)

    assert res["zero_pruned"] is False
    assert res["selected_deletion_ratio"] in {0.10, 0.20, 0.30}
    assert res["signals"]["total_evidence_tokens"] > 80


def test_g2_evcap_payload_builder_preserves_verbatim_on_zero_prune_and_requires_callback_on_prune():
    cfg = G2AdaptiveDeletionConfig(mode="zero_prune_tiered_adaptive", allow_zero_prune=True)
    compact_q = {
        "query_id": "q_compact",
        "captions": ["a man talks", "a person speaks", "man speaking", "someone talks", "man talking"],
        "retrieval_scores": [0.35, 0.34, 0.34, 0.33, 0.33],
        "legal_removable_token_frac": 0.12,
    }
    noisy_q = {
        "query_id": "q_noisy",
        "captions": [
            "a long noisy caption with many redundant laboratory modifiers in the bright background room " + str(i)
            for i in range(7)
        ],
        "retrieval_scores": [0.22, 0.19, 0.18, 0.16, 0.15, 0.14, 0.13],
        "legal_removable_token_frac": 0.45,
    }

    # Zero-prune query works cleanly even without callback and preserves verbatim captions
    out_zero = build_g2_adaptive_evcap_payload([compact_q], cfg, qfes_filter_fn=None)
    assert out_zero["n_zero_pruned"] == 1
    assert out_zero["queries"]["q_compact"]["retrieved_captions"] == compact_q["captions"]

    # Non-zero prune query MUST fail-fast if qfes_filter_fn is omitted
    with pytest.raises(ValueError, match="qfes_filter_fn"):
        build_g2_adaptive_evcap_payload([noisy_q], cfg, qfes_filter_fn=None)

    # With callback supplied, both queries build a valid EVCap retrieval payload
    def _mock_qfes(caps, *, target_deletion_ratio, query_id):
        keep_frac = max(0.2, 1.0 - target_deletion_ratio)
        return [" ".join(c.split()[: max(3, int(len(c.split()) * keep_frac))]) for c in caps]

    out_both = build_g2_adaptive_evcap_payload([compact_q, noisy_q], cfg, qfes_filter_fn=_mock_qfes)
    assert out_both["n_queries"] == 2
    assert out_both["n_zero_pruned"] == 1
    assert out_both["queries"]["q_compact"]["zero_pruned"] is True
    assert out_both["queries"]["q_noisy"]["zero_pruned"] is False
    assert out_both["queries"]["q_noisy"]["output_evidence_tokens"] < out_both["queries"]["q_noisy"]["input_evidence_tokens"]


def test_reserve_matrix_candidate_priority_order_matches_section_22():
    mat = build_optional_experiment_matrix()
    assert mat["candidate_priority_order"] == [
        "OPT_G2_ADAPTIVE_DELETION_RATIO_QFES",
        "OPT_G1_CORE_ENTITY_AWARE_QFES",
        "OPT_G4_POOL_INVARIANT_STANDARDIZATION",
        "OPT_G3_DUAL_DB_COMPLEMENTARY_FUSION",
    ]
    by_id = {e["experiment_id"]: e for e in mat["experiments"]}
    assert by_id["OPT_G2_ADAPTIVE_DELETION_RATIO_QFES"]["priority"] == "P1_FIRST_PRIORITY_CANDIDATE_G2"
    assert by_id["OPT_G1_CORE_ENTITY_AWARE_QFES"]["priority"] == "P2_SECOND_PRIORITY_CANDIDATE_G1"
    assert by_id["OPT_G4_POOL_INVARIANT_STANDARDIZATION"]["priority"] == "P3_THIRD_PRIORITY_CANDIDATE_G4"
    assert by_id["OPT_G3_DUAL_DB_COMPLEMENTARY_FUSION"]["priority"] == "P4_FOURTH_PRIORITY_CANDIDATE_G3"


def test_g2_signals_include_dispersion_and_density_and_entrypoint_blocks_unauthorized_gpu(tmp_path):
    from uarcap_v3_next_research.run_isolated_candidate_entrypoint import build_execution_plan

    cfg = G2AdaptiveDeletionConfig(mode="zero_prune_tiered_adaptive", allow_zero_prune=True)
    res = select_adaptive_deletion_ratio(
        "q_sig",
        ["a man plays guitar in a studio", "a woman sings loudly on stage"],
        [0.35, 0.15],
        0.30,
        cfg,
    )
    assert res["signals"]["relevance_dispersion_std"] > 0.0
    assert 0.0 < res["signals"]["evidence_lexical_density"] <= 1.0

    with pytest.raises(PermissionError, match="NOT_AUTHORIZED_FOR_PRODUCTION"):
        build_execution_plan("G2", authorized_isolated=False, dry_run_cpu=False, out_dir=tmp_path)

    plan = build_execution_plan("G2", authorized_isolated=False, dry_run_cpu=True, out_dir=tmp_path)
    assert plan["priority_rank"] == 1
    assert plan["production_dag_touched"] is False
