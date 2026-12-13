"""Regression tests for Codex Supplementary Audit items S02, S03, S04, and S05."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from uarcap_qfes.adaptive_budget import (
    HISTORICAL_29EC97D_CALIBRATION_GRID,
    calibrate_adaptive_policy_on_dev300,
    compute_dual_scope_oracle_report,
    compute_exploratory_oracle_upper_bound,
    load_single_source_calibration_grid,
    validate_calibration_grid_consistency,
)
from uarcap_qfes.constants import CONFIGS_DIR
from uarcap_qfes.stats_analysis import (
    METRIC_ESTIMAND_CONTRACT,
    summarize_metric_estimand_paired,
)


# ---------------------------------------------------------------------------
# S02: Adaptive Budget Grid Consistency (Config JSON vs Executed Code)
# ---------------------------------------------------------------------------

def test_s02_detects_historical_29ec97d_config_discrepancy_and_validates_single_source():
    cfg = json.loads((CONFIGS_DIR / "adaptive_budget_config.json").read_text(encoding="utf-8"))
    # Historical receipt params (0.22, 0.90, 0.45, 0.30) from 29ec97d row 3 are NOT in config JSON
    hist_winner = {"a1_abstain_sim": 0.22, "a1_rel_drop_ratio": 0.90, "a2_novel_gain_min": 0.45, "a3_joint_stop": 0.30}
    hist_chk = validate_calibration_grid_consistency(cfg, HISTORICAL_29EC97D_CALIBRATION_GRID, hist_winner)
    assert hist_chk["consistent"] is False
    assert hist_chk["grid_matches_config"] is False
    assert hist_chk["selected_in_executed_grid"] is True
    assert hist_chk["selected_in_config_grid"] is False
    assert set(hist_chk["off_config_fields"].keys()) == {
        "a1_abstain_sim", "a1_rel_drop_ratio", "a2_novel_gain_min", "a3_joint_stop"
    }

    # Single-source loader produces consistent grid matching config JSON
    cfg_grid, meta = load_single_source_calibration_grid(cfg, use_historical_29ec97d_grid=False)
    assert meta["matches_config_json"] is True
    assert len(cfg_grid) == 3
    ok_chk = validate_calibration_grid_consistency(cfg, cfg_grid, cfg_grid[2])
    assert ok_chk["consistent"] is True
    assert ok_chk["off_config_fields"] == {}


# ---------------------------------------------------------------------------
# S03: Strict Full dev300 Coverage Calibration Guard (6 Mandatory Cases)
# ---------------------------------------------------------------------------

def _make_dev300_ids() -> list[str]:
    return [f"video{7000 + i}" for i in range(300)]


def test_s03_rejects_1_sample_and_299_samples_and_duplicates_and_leakage_and_wrong_evaluator():
    dev_ids = _make_dev300_ids()
    dev_set = set(dev_ids)
    p0 = {"a1_abstain_sim": 0.16}
    p1 = {"a1_abstain_sim": 0.20}
    full_scores = {q: 0.65 for q in dev_ids}
    valid_cand = {
        "params": p0,
        "dev300_cider": 65.0,
        "mean_k": 5.0,
        "evaluated_query_ids": list(dev_ids),
        "per_sample_scores": dict(full_scores),
        "evaluator_identity": {"evaluator": "cocoeval.py", "is_official_cocoeval": True},
    }

    # Case 1: 1 high-scoring sample MUST fail (reproduces Codex S03 counterexample and proves it is blocked!)
    one_sample = {
        "params": p1,
        "dev300_cider": 99.9,
        "evaluated_query_ids": [dev_ids[0]],
    }
    with pytest.raises(RuntimeError, match="S03_INCOMPLETE_DEV300_COVERAGE"):
        calibrate_adaptive_policy_on_dev300([valid_cand, one_sample], dev_set, p0)

    # Case 2: 299 samples MUST fail
    c299 = {
        "params": p1,
        "dev300_cider": 70.0,
        "evaluated_query_ids": dev_ids[:299],
    }
    with pytest.raises(RuntimeError, match="S03_INCOMPLETE_DEV300_COVERAGE"):
        calibrate_adaptive_policy_on_dev300([valid_cand, c299], dev_set, p0)

    # Case 3: Duplicate IDs masquerading as 300 entries MUST fail
    dup300 = {
        "params": p1,
        "dev300_cider": 70.0,
        "evaluated_query_ids": dev_ids[:299] + [dev_ids[0]],
    }
    with pytest.raises(RuntimeError, match="S03_DUPLICATE_IDS_BLOCKED"):
        calibrate_adaptive_policy_on_dev300([valid_cand, dup300], dev_set, p0)

    # Case 4: Test-split contamination MUST fail
    leaked = {
        "params": p1,
        "dev300_cider": 70.0,
        "evaluated_query_ids": dev_ids[:299] + ["video9999_test"],
    }
    with pytest.raises(RuntimeError, match="DATA LEAKAGE BLOCKED"):
        calibrate_adaptive_policy_on_dev300([valid_cand, leaked], dev_set, p0)

    # Case 5: Wrong evaluator MUST fail
    wrong_eval = {
        **valid_cand,
        "params": p1,
        "dev300_cider": 71.0,
        "evaluator_identity": {"evaluator": "mock_proxy_scorer", "is_official_cocoeval": False},
    }
    with pytest.raises(RuntimeError, match="S03_WRONG_EVALUATOR_BLOCKED"):
        calibrate_adaptive_policy_on_dev300([valid_cand, wrong_eval], dev_set, p0, require_official_evaluator=True)

    # Missing expected candidates MUST fail
    with pytest.raises(RuntimeError, match="INCOMPLETE_CALIBRATION_GRID"):
        calibrate_adaptive_policy_on_dev300([valid_cand], dev_set, p0, expected_num_candidates=3)

    # Case 6: Complete 300 valid samples PASSES
    valid_cand_2 = {
        "params": p1,
        "dev300_cider": 66.0,
        "mean_k": 5.2,
        "evaluated_query_ids": list(dev_ids),
        "per_sample_scores": {q: 0.66 for q in dev_ids},
        "evaluator_identity": {"evaluator": "cocoeval.py", "is_official_cocoeval": True},
    }
    res = calibrate_adaptive_policy_on_dev300(
        [valid_cand, valid_cand_2], dev_set, p0, expected_num_candidates=2, require_official_evaluator=True
    )
    assert res["status"] == "FROZEN_FROM_DEV300"
    assert res["params"] == p1
    assert res["dev300_full_coverage_verified"] is True
    assert res["n_candidates_verified"] == 2


# ---------------------------------------------------------------------------
# S04: Dual-Scope Tie-Aware Offline Oracle (4-tier vs 5-tier + Coverage)
# ---------------------------------------------------------------------------

def test_s04_dual_scope_oracle_ties_and_complete_coverage():
    qids = ["v1", "v2", "v3", "v4"]
    cider_by_k = {
        0: {"v1": 0.90, "v2": 0.80, "v3": 0.50, "v4": 0.60},  # v1 strict win, v2 tied with k=1
        1: {"v1": 0.70, "v2": 0.80, "v3": 0.75, "v4": 0.60},  # v3 strict win in 4-tier, v4 tied across all
        3: {"v1": 0.70, "v2": 0.50, "v3": 0.50, "v4": 0.60},
        5: {"v1": 0.70, "v2": 0.50, "v3": 0.50, "v4": 0.60},
        7: {"v1": 0.70, "v2": 0.50, "v3": 0.50, "v4": 0.60},
    }
    prompt_shas = {0: "cd1779aa", 1: "119769a1", 3: "119769a1", 5: "119769a1", 7: "119769a1"}
    rep = compute_dual_scope_oracle_report(cider_by_k, qids, prompt_sha_by_k=prompt_shas)
    f4 = rep["four_tier_positive_k"]
    f5 = rep["five_tier_with_k0"]

    assert f4["mixed_prompt_templates"] is False
    assert f5["mixed_prompt_templates"] is True
    assert f4["n_multiple_best_ties"] == 2  # v1 (all 4 tied at 0.70) and v4 (all 4 tied at 0.60)
    assert f4["strict_unique_wins_by_k"]["1"] == 2  # v2, v3
    assert f4["min_k_tiebreak_assignment_by_k"]["1"] == 4
    assert f5["strict_unique_wins_by_k"]["0"] == 1  # only v1 strictly won by k=0
    assert f5["min_k_tiebreak_assignment_by_k"]["0"] == 3  # v1, v2, v4 assigned to k=0 under min-k tie-break
    assert rep["five_minus_four_cider_x100"] == pytest.approx(5.0, abs=1e-4)

    # Incomplete arm coverage MUST be rejected (no silent set.intersection)
    incomplete = {**cider_by_k, 7: {"v1": 0.70, "v2": 0.50}}
    with pytest.raises(ValueError, match="S04_INCOMPLETE_QUERY_COVERAGE"):
        compute_exploratory_oracle_upper_bound(incomplete, qids, expected_ks=(1, 3, 5, 7))


# ---------------------------------------------------------------------------
# S05: CORPUS_METEOR vs MEAN_SENTENCE_METEOR Estimand Separation
# ---------------------------------------------------------------------------

def test_s05_meteor_estimand_separation_blocks_per_sample_ci_on_corpus():
    assert METRIC_ESTIMAND_CONTRACT["CORPUS_METEOR"]["per_sample_bootstrap_valid"] is False
    assert METRIC_ESTIMAND_CONTRACT["MEAN_SENTENCE_METEOR"]["per_sample_bootstrap_valid"] is True

    # Real MSR-VTT k=7 direction reversal: corpus METEOR drops while sentence mean rises
    c_res = summarize_metric_estimand_paired(
        "CORPUS_METEOR", corpus_score_a=0.322747, corpus_score_b=0.324258
    )
    assert c_res["ci_status"] == "POINT_ESTIMATE_ONLY_CORPUS_ESTIMAND"
    assert c_res["diff_a_minus_b"] < 0.0
    assert c_res["ci95_low"] is None

    # Attempting to force per-sample CI onto CORPUS_METEOR MUST raise ValueError
    with pytest.raises(ValueError, match="S05_ESTIMAND_VIOLATION"):
        summarize_metric_estimand_paired(
            "CORPUS_METEOR",
            corpus_score_a=0.322747,
            corpus_score_b=0.324258,
            allow_per_sample_ci_on_corpus=True,
        )

    # MEAN_SENTENCE_METEOR runs valid paired bootstrap
    s_a = {f"v{i}": 0.4002 + (0.01 if i % 2 == 0 else -0.005) for i in range(40)}
    s_b = {f"v{i}": 0.3995 + (0.01 if i % 2 == 0 else -0.005) for i in range(40)}
    m_res = summarize_metric_estimand_paired(
        "MEAN_SENTENCE_METEOR", per_sample_a=s_a, per_sample_b=s_b, n_boot=500, seed=42
    )
    assert m_res["ci_status"] == "PER_SAMPLE_PAIRED_BOOTSTRAP"
    assert m_res["diff_a_minus_b"] > 0.0
    assert m_res["ci95_low"] is not None and m_res["ci95_high"] is not None
