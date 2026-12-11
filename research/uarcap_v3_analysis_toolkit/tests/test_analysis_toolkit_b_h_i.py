"""Comprehensive CPU unit & end-to-end tests for Work Packages B, H, and I."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from uarcap_v3_analysis_toolkit.optional_evaluators import EvaluatorRegistry
from uarcap_v3_analysis_toolkit.paper_pipeline import generate_paper_tables_and_figures
from uarcap_v3_analysis_toolkit.qfes_analyzer import (
    classify_qfes_decision_scenario,
    holm_bonferroni,
    paired_cluster_bootstrap,
    pool_random_seeds_per_query,
    run_full_qfes_analysis,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
LIVE_STATUS_DIR = REPO_ROOT / "research" / "uarcap_v3_live_status"
FROZEN_PROTO = REPO_ROOT / "research" / "uarcap_query_guided_selection" / "FROZEN_STATISTICAL_PROTOCOL.json"


# ---------------------------------------------------------------------------
# Work Package B: Automated Formal Analysis & Decision System
# ---------------------------------------------------------------------------

def test_wp_b_bootstrap_seed_pooling_and_holm() -> None:
    rng = np.random.default_rng(123)
    qids = [f"video{i}" for i in range(120)]
    base = {q: float(0.65 + 0.05 * rng.standard_normal()) for q in qids}
    seed_a = {q: base[q] + 0.004 + 0.002 * float(rng.standard_normal()) for q in qids}
    seed_b = {q: base[q] + 0.006 + 0.002 * float(rng.standard_normal()) for q in qids}
    f5 = {q: base[q] + 0.025 + 0.002 * float(rng.standard_normal()) for q in qids}

    pooled, meta = pool_random_seeds_per_query(seed_a, seed_b)
    assert meta["n_common"] == 120
    assert pooled["video0"] == pytest.approx(0.5 * (seed_a["video0"] + seed_b["video0"]))

    res = paired_cluster_bootstrap(f5, pooled, n_boot=500, seed=42)
    assert res["n_paired"] == 120
    assert res["mean_diff"] > 1.5
    assert res["p_two_sided"] < 0.01
    assert res["effect_sizes"]["cohen_d_paired"] > 0.5
    assert res["effect_sizes"]["wins"] > res["effect_sizes"]["losses"]

    hb = holm_bonferroni({"h1": 0.001, "h2": 0.03, "h3": 0.40}, alpha=0.05)
    assert hb["h1"]["reject_holm"] is True
    assert hb["h2"]["reject_holm"] is False  # 0.03 * 2 = 0.06 > 0.05
    assert hb["h3"]["reject_holm"] is False


def test_wp_b_all_five_decision_scenarios_a_to_e_and_pending() -> None:
    # Pending F5
    d_pend = classify_qfes_decision_scenario(
        db="videoufo_full", k=7,
        scores_by_method={"original": 69.36, "f1_whole_budget": 69.94, "f2a_random_span_seedA": 70.43, "f5_qfes_joint": None},
        confirmatory_tests={},
    )
    assert d_pend["scenario_code"] == "PENDING_FORMAL_F5"

    # Case A: F5 beats Orig, F1, and Pooled Random (with Holm reject)
    d_a = classify_qfes_decision_scenario(
        db="videoufo_full", k=7,
        scores_by_method={"original": 69.36, "f1_whole_budget": 69.94, "f2a_random_span_seedA": 70.40, "f2b_random_span_seedB": 70.44, "f3_consensus_only": 70.60, "f4_visual_only": 70.70, "f5_qfes_joint": 71.30},
        confirmatory_tests={
            "CONF_4_QFES_VS_ORIGINAL_FULL_K7": {"reject_holm": True},
            "CONF_5_QFES_VS_RANDOM_POOLED_FULL_K7": {"reject_holm": True},
            "CONF_6_QFES_VS_F1_WHOLE_FULL_K7": {"reject_holm": True},
        },
    )
    assert d_a["scenario_code"] == "A"

    # Case B: F5 beats Orig, NOT F1
    d_b = classify_qfes_decision_scenario(
        db="videoufo_full", k=7,
        scores_by_method={"original": 69.36, "f1_whole_budget": 70.50, "f2a_random_span_seedA": 70.20, "f2b_random_span_seedB": 70.20, "f3_consensus_only": 70.10, "f4_visual_only": 70.10, "f5_qfes_joint": 70.40},
        confirmatory_tests={
            "CONF_4_QFES_VS_ORIGINAL_FULL_K7": {"reject_holm": True},
            "CONF_6_QFES_VS_F1_WHOLE_FULL_K7": {"reject_holm": False},
        },
    )
    assert d_b["scenario_code"] == "B"

    # Case C: F5 beats Orig & F1, NOT Random
    d_c = classify_qfes_decision_scenario(
        db="videoufo_full", k=7,
        scores_by_method={"original": 69.36, "f1_whole_budget": 69.94, "f2a_random_span_seedA": 70.43, "f2b_random_span_seedB": 70.50, "f3_consensus_only": 70.40, "f4_visual_only": 70.45, "f5_qfes_joint": 70.55},
        confirmatory_tests={
            "CONF_4_QFES_VS_ORIGINAL_FULL_K7": {"reject_holm": True},
            "CONF_6_QFES_VS_F1_WHOLE_FULL_K7": {"reject_holm": True},
            "CONF_5_QFES_VS_RANDOM_POOLED_FULL_K7": {"reject_holm": False},
        },
    )
    assert d_c["scenario_code"] == "C"

    # Case D: Single signal (F4) beats F5 joint by >0.15
    d_d = classify_qfes_decision_scenario(
        db="videoufo_full", k=7,
        scores_by_method={"original": 69.36, "f1_whole_budget": 69.94, "f2a_random_span_seedA": 70.10, "f2b_random_span_seedB": 70.10, "f3_consensus_only": 70.20, "f4_visual_only": 71.10, "f5_qfes_joint": 70.60},
        confirmatory_tests={"CONF_4_QFES_VS_ORIGINAL_FULL_K7": {"reject_holm": True}},
    )
    assert d_d["scenario_code"] == "D"

    # Case E: No confirmed gain over Original
    d_e = classify_qfes_decision_scenario(
        db="videoufo_full", k=7,
        scores_by_method={"original": 69.36, "f1_whole_budget": 69.94, "f2a_random_span_seedA": 70.43, "f5_qfes_joint": 69.20},
        confirmatory_tests={"CONF_4_QFES_VS_ORIGINAL_FULL_K7": {"reject_holm": False}},
    )
    assert d_e["scenario_code"] == "E"


def test_wp_b_real_live_status_end_to_end_and_cache(tmp_path: Path) -> None:
    out_dir = tmp_path / "out_b"
    cache_dir = tmp_path / "cache_b"
    res1 = run_full_qfes_analysis(
        live_status_dir=LIVE_STATUS_DIR,
        out_dir=out_dir,
        frozen_protocol_path=FROZEN_PROTO,
        split_primary="test2690",
        n_boot=200,
        cache_dir=cache_dir,
    )
    assert res1["loaded_from_cache"] is False
    assert res1["n_p2_completed"] == 2  # F1 & F2A completed at 1825def4; F2B/F3/F4/F5 pending!
    for fn in res1["files_written"]:
        assert (out_dir / fn).exists()

    # Second run hits incremental SHA cache cleanly
    res2 = run_full_qfes_analysis(
        live_status_dir=LIVE_STATUS_DIR,
        out_dir=out_dir,
        frozen_protocol_path=FROZEN_PROTO,
        split_primary="test2690",
        n_boot=200,
        cache_dir=cache_dir,
    )
    assert res2["loaded_from_cache"] is True

    # Verify baseline consistency captures both dev300 original and dev300 F2A cross-run deltas
    bc = json.loads((out_dir / "QFES_BASELINE_CONSISTENCY_REPORT.json").read_text(encoding="utf-8"))
    assert bc["dev300_original_k7_cross_check"]["diff_in_run_minus_p0"] == pytest.approx(-0.2843, abs=1e-4)
    assert bc["dev300_formal_vs_gate_f2a_check"]["diff_formal_minus_gate"] == pytest.approx(1.0564, abs=1e-4)


# ---------------------------------------------------------------------------
# Work Package H: Optional Semantic, Factuality & Efficiency Evaluators
# ---------------------------------------------------------------------------

def test_wp_h_optional_evaluators_registry_and_real_robot_case() -> None:
    reg = EvaluatorRegistry()
    assert all(not item["enabled"] for item in reg.list_status())

    for name in (
        "public_gt_content_overlap",
        "oov_evidence_conflict_diagnostic",
        "clipscore_video_text_proxy",
        "bertscore_semantic_proxy",
        "vidhalluc_official_ach_mcq",
        "efficiency_pareto_analyzer",
    ):
        reg.enable(name)

    robot_sample = {
        "query_id": "video9141",
        "prediction": "a robotic arm is being controlled by a computer in a laboratory",
        "references": [
            "a small robot climbs up a glass wall",
            "a wall climbing robot moves across the wall",
            "a toy robot is climbing up a wall",
        ],
        "retrieved_captions": [
            "A robotic arm is being controlled by a computer in a laboratory.",
        ],
    }
    res = reg.run_enabled(
        {
            "public_gt_content_overlap": {"samples": [robot_sample]},
            "oov_evidence_conflict_diagnostic": {"samples": [robot_sample]},
            "clipscore_video_text_proxy": {
                "samples": [robot_sample],
                "video_embeddings": {"video9141": np.array([1.0, 0.0, 0.0])},
                "text_embeddings": {"video9141": np.array([0.8, 0.6, 0.0])},
            },
            "bertscore_semantic_proxy": {"samples": [robot_sample]},
            "vidhalluc_official_ach_mcq": {
                "samples": [
                    {"condition": "NEU", "parsed_letter": "A", "correct_presented_letter": "A"},
                    {"condition": "NEG", "parsed_letter": "B", "correct_presented_letter": "A"},
                ]
            },
            "efficiency_pareto_analyzer": {
                "samples": [
                    {"method": "orig_k7", "quality_cider_x100": 69.36, "mean_prompt_tokens": 127.9, "gpu_hours": 1.85, "filter_overhead_gpu_h": 0.0},
                    {"method": "f1_whole", "quality_cider_x100": 69.94, "mean_prompt_tokens": 110.2, "gpu_hours": 1.65, "filter_overhead_gpu_h": 0.02},
                    {"method": "f2a_rand", "quality_cider_x100": 70.43, "mean_prompt_tokens": 105.0, "gpu_hours": 1.54, "filter_overhead_gpu_h": 0.05},
                ]
            },
        }
    )
    assert res["public_gt_content_overlap"]["is_certified_factuality"] is False
    # Robot intrusion diagnostic flags `arm`, `computer`, `laboratory`, `robotic`!
    intr = res["oov_evidence_conflict_diagnostic"]["flagged_examples"][0]["candidate_intrusion_words"]
    assert "laboratory" in intr and "robotic" in intr and "arm" in intr
    assert res["clipscore_video_text_proxy"]["mean_clipscore"] == pytest.approx(2.0, abs=1e-4)
    assert res["vidhalluc_official_ach_mcq"]["is_certified_factuality"] is True
    assert res["vidhalluc_official_ach_mcq"]["overall_accuracy"] == pytest.approx(0.5)
    assert "f2a_rand" in res["efficiency_pareto_analyzer"]["pareto_frontier_quality_vs_gpu_hours"]


# ---------------------------------------------------------------------------
# Work Package I: Automated Paper Tables, SVG/PDF/PNG Figures & Dual Narratives
# ---------------------------------------------------------------------------

def test_wp_i_paper_pipeline_on_real_live_status(tmp_path: Path) -> None:
    out_dir = tmp_path / "paper_out"
    res = generate_paper_tables_and_figures(live_status_dir=LIVE_STATUS_DIR, out_dir=out_dir, split="test2690")
    assert res["n_experiments_in_provenance"] == 65
    for tbl in res["tables_written"]:
        assert (out_dir / "tables" / tbl).exists()
    # 4 figures x 3 formats (png, pdf, svg) = 12 figure files
    assert len(res["figures_written"]) == 12
    for fg in res["figures_written"]:
        assert (out_dir / "figures" / fg).stat().st_size > 500
    # Verify PENDING appears honestly in Table2_P2_QFES_Core.tex (no fabricated F5!)
    t2_tex = (out_dir / "tables" / "Table2_P2_QFES_Core.tex").read_text(encoding="utf-8")
    assert "PENDING" in t2_tex
    assert "70.43" in t2_tex  # real F2A test2690 score
    assert "69.94" in t2_tex  # real F1 test2690 score
    for nf in res["narratives_written"]:
        assert (out_dir / "narratives" / nf).exists()
