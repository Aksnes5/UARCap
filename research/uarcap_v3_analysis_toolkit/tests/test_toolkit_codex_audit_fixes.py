"""Regression tests for Codex Audit issues K01 (P0), K02 (P1), K03 (P2) & evaluator/paper hardening."""

from __future__ import annotations

import json
import lzma
from pathlib import Path

import pytest

from uarcap_v3_analysis_toolkit.optional_evaluators import VidHallucOfficialGTEvaluator
from uarcap_v3_analysis_toolkit.qfes_analyzer import (
    classify_qfes_decision_scenario,
    overlay_public_artifacts_metrics,
    overlay_runtime_per_sample_metrics,
    pool_random_seeds_per_query,
    run_full_qfes_analysis,
)


def _dump(path: Path, data: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_k01_bad_sha_and_fake_evaluator_overlay_quarantined_never_overwrites(tmp_path: Path) -> None:
    """K01 (P0): Mismatched receipt SHA or fake evaluator MUST NOT overwrite official score with 777!"""
    tid = "p2__videoufo_full__f5_qfes_joint__k7"
    experiments = {
        tid: {
            "task_id": tid,
            "prediction_sha256": "a" * 64,
            "test2690_CIDEr_x100": 70.792,
            "per_sample": {},
        }
    }
    runs_dir = tmp_path / "runs"
    _dump(runs_dir / tid / "RUN_RECEIPT.json", {"prediction_sha256": "0" * 64})
    _dump(
        runs_dir / tid / "METRICS_SPLITS.json",
        {"prediction_sha256": "0" * 64, "splits": {"test2690": {"CIDEr_x100": 777.0, "evaluator": "official_pycocoevalcap", "per_sample_cider": {"q": 7.77}}}},
    )

    info = overlay_runtime_per_sample_metrics(experiments, runs_dir)
    assert info["runtime_runs_loaded"] == 0
    assert len(info["sha_mismatches"]) == 1
    assert len(info["quarantined_runs"]) == 1
    # Official score MUST remain intact (never overwritten with 777.0)!
    assert experiments[tid]["test2690_CIDEr_x100"] == 70.792
    assert experiments[tid]["per_sample"] == {}

    # Also reject forged evaluator even if SHA matches!
    _dump(runs_dir / tid / "RUN_RECEIPT.json", {"prediction_sha256": "a" * 64})
    _dump(
        runs_dir / tid / "METRICS_SPLITS.json",
        {"prediction_sha256": "a" * 64, "splits": {"test2690": {"CIDEr_x100": 777.0, "evaluator": "fake_eval", "per_sample_cider": {"q": 7.77}}}},
    )
    info2 = overlay_runtime_per_sample_metrics(experiments, runs_dir)
    assert info2["runtime_runs_loaded"] == 0
    assert experiments[tid]["test2690_CIDEr_x100"] == 70.792


def test_k01_public_artifacts_xz_loader_verifies_sha_and_loads_per_sample(tmp_path: Path) -> None:
    """K01 + K02: compressed public_artifacts/*.metrics_splits.json.xz auto-loaded only after SHA check."""
    tid = "p2__videoufo_full__f5_qfes_joint__k7"
    ls_dir = tmp_path / "live_status"
    pa = ls_dir / "public_artifacts"
    pa.mkdir(parents=True)
    ms_payload = {
        "prediction_sha256": "b" * 64,
        "splits": {
            "test2690": {
                "evaluator": "official_pycocoevalcap",
                "CIDEr_x100": 70.792,
                "per_sample_cider": {"v1": 0.71, "v2": 0.70},
            }
        },
    }
    xz_path = pa / f"{tid}.metrics_splits.json.xz"
    xz_path.write_bytes(lzma.compress(json.dumps(ms_payload).encode("utf-8")))
    rec_path = _dump(pa / f"{tid}.receipt.json", {"prediction_sha256": "b" * 64})
    _dump(
        pa / "index.json",
        {
            "entries": {
                tid: {
                    "metrics_xz": xz_path.name,
                    "receipt": rec_path.name,
                    "prediction_sha256": "b" * 64,
                }
            }
        },
    )
    exps = {tid: {"task_id": tid, "prediction_sha256": "b" * 64, "test2690_CIDEr_x100": 70.792, "per_sample": {}}}
    res = overlay_public_artifacts_metrics(exps, ls_dir)
    assert res["public_artifacts_loaded"] == 1
    assert exps[tid]["per_sample"]["test2690"] == {"v1": 0.71, "v2": 0.70}


def test_k02_missing_p_values_never_classified_as_case_e_and_partial_seed_rejected() -> None:
    """K02 (P1): Point estimates without p-values must yield PENDING_STATISTICAL_INFERENCE, NOT Case E!"""
    dec = classify_qfes_decision_scenario(
        db="videoufo_full",
        k=7,
        scores_by_method={
            "original": 69.3642,
            "f1_whole_budget": 69.9431,
            "f2a_random_span_seedA": 70.4309,
            "f2b_random_span_seedB": 70.2985,
            "f3_consensus_only": 70.5700,
            "f4_visual_only": 70.7085,
            "f5_qfes_joint": 70.7920,
        },
        # Point-estimate-only dict (no p_two_sided, no reject_holm!)
        confirmatory_tests={
            "CONF_4_QFES_VS_ORIGINAL_FULL_K7": {"mean_diff": 1.4278, "has_per_sample_bootstrap": False}
        },
    )
    assert dec["scenario_code"] == "PENDING_STATISTICAL_INFERENCE"
    assert dec["scenario_code"] != "E"
    assert dec["statistical_inference_present"] is False

    # Partial random seed mismatch rejected
    pooled, meta = pool_random_seeds_per_query({"q1": 0.7, "q2": 0.8}, {"q1": 0.72})
    assert pooled == {} and meta["error"] == "RANDOM_SEED_KEY_SET_MISMATCH"


def test_k03_no_hardcoded_205_300_or_proven_dropout_when_receipt_missing(tmp_path: Path) -> None:
    """K03 (P2): Missing gate receipt must leave dev300_identical_predictions=None & mark root cause hypothesis."""
    ls_dir = tmp_path / "empty_live"
    ls_dir.mkdir()
    (ls_dir / "ALL_EXPERIMENT_RESULTS.csv").write_text(
        "task_id,phase,database,ranking,k,filter_method,adaptive_policy,chain_id,n_queries,CIDEr_x100,dev300_CIDEr_x100,test2690_CIDEr_x100,Bleu_1,Bleu_2,Bleu_3,Bleu_4,METEOR,ROUGE_L,prediction_path,prediction_sha256\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_k03"
    run_full_qfes_analysis(live_status_dir=ls_dir, out_dir=out_dir, split_primary="test2690", n_boot=50)
    bc = json.loads((out_dir / "QFES_BASELINE_CONSISTENCY_REPORT.json").read_text(encoding="utf-8"))
    assert bc["dev300_original_k7_cross_check"]["dev300_identical_predictions"] is None
    assert bc["dev300_original_k7_cross_check"]["root_cause_status"] == "HYPOTHESIS_PENDING_GPU_SAME_INPUT_TRACE"
    zh = (out_dir / "QFES_SCIENTIFIC_SUMMARY_ZH.md").read_text(encoding="utf-8")
    assert "205/300" not in zh
    assert "64.1653" not in zh


def test_optional_vidhalluc_evaluator_enforces_independent_gt() -> None:
    ev = VidHallucOfficialGTEvaluator()
    with pytest.raises(ValueError, match="CONTRADICTORY_ROW_GT"):
        ev.evaluate(
            [{"question_id": "q1", "condition": "NEU", "parsed_letter": "B", "correct_presented_letter": "B"}],
            official_gt_by_qid={"q1": "A"},
        )
    ok = ev.evaluate(
        [{"question_id": "q1", "condition": "NEU", "parsed_letter": "A"}],
        official_gt_by_qid={"q1": "A"},
    )
    assert ok["independent_gt_verified"] is True and ok["overall_accuracy"] == 1.0
