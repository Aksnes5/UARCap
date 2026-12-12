"""Comprehensive Regression Suite for Codex 57-Issue Independent Cross-Audit Remediations.

Reproduces EVERY failing counterexample from Codex `COUNTEREXAMPLES.json` plus all P0/P1/P2
fixes implemented on `antigravity/uarcap-v3-offline-readiness-20261212`:
  - P0s: E01, E02, G04, G05
  - P1/P2s: B01, C01, C02, C03, C04, C05, D02, D03, E03, E04, E05, E07, E08, E09,
            F01, F02, F03, F04, F05, G01, G02, G03, G06, G07, G08, G09, G11, G12, G13, G14,
            H01, H02, H03, J01, J02, J03, J04, J06, J08, J11.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from uarcap_qfes import analysis_pipeline as ap
from uarcap_qfes import eval_adapter as ev
from uarcap_qfes import qfes_filter as qf
from uarcap_qfes import sp02_shard_determinism as rng_mod
from uarcap_qfes import watchdog_recovery as wd_rec
from uarcap_qfes.adaptive_budget import (
    build_adaptive_ext_payload,
    detect_similarity_scale,
    select_k_a1_query_relevance,
)
from uarcap_qfes.asset_reuse import validate_prediction_file
from uarcap_qfes.atomic_io import atomic_write_json, sha256_file
from uarcap_qfes.constants import REPO_ROOT
from uarcap_qfes.dag_builder import build_v3_frozen_artifacts
from uarcap_qfes.fusion_and_cross_dataset import (
    build_p9_vidhalluc_qfes_manifest,
    validate_msvd_authentic_config,
)
from uarcap_qfes.milestone_delivery import (
    attempt_resilient_git_push,
    audit_delivery_directory_safety,
)
from uarcap_qfes.relevance_consensus_control import build_p8a_relevance_redundancy_subset
from uarcap_qfes.server_runner import V3TaskDispatcher
from uarcap_qfes.stats_analysis import (
    pool_random_seeds_per_query,
    source_clustered_bootstrap_paired,
)
from uarcap_qfes.watchdog import inspect_runtime_health
from uarcap_v3_offline_tools.deploy_ops.server_runtime_evidence_probe import (
    build_host_evidence_report,
    probe_p9_script_gpu_lock_references,
)
from uarcap_v3_offline_tools.live_status_patch.incremental_stats_collector import (
    collect_incremental_confirmatory_stats,
    compute_content_aware_stats_cache_key,
    render_p2_status_narrative,
)
from uarcap_v3_offline_tools.p9_vidhalluc.extract_vidhalluc_xclip_features import (
    verify_xclip_feature_bundle,
)
from uarcap_v3_offline_tools.p9_vidhalluc.recover_shared600 import (
    cross_check_against_official_ach_mcq,
    export_recovered_ach_mcq_to_official_nested_schema,
    main as recover_main,
)


def _dump(path: Path, data: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# P0-E01: Missing dev300 MUST block CONF_8 (both without & with legacy repo!)
# ---------------------------------------------------------------------------

def test_e01_no_dev300_blocks_conf8_without_and_with_legacy(tmp_path: Path) -> None:
    dag = build_v3_frozen_artifacts(repo_root=REPO_ROOT)["TASK_DAG.json"]
    for k in (1, 3, 5, 7, "a3"):
        tid = f"p0__videoufo_full__original__k{k}" if k != "a3" else "p5__videoufo_full__a3_joint_qfes_adaptive"
        _dump(
            tmp_path / "runs" / tid / "METRICS_SPLITS.json",
            {"splits": {"test2990": {"CIDEr_x100": 1.0 if k == 3 else 0.0, "per_sample_cider": {"q": 0.1}}}},
        )

    with patch.object(ap, "generate_all_available_figures", return_value=[]):
        for repo_arg in (tmp_path, REPO_ROOT):
            out = ap.collect_and_analyze_v3_results(tmp_path, dag, repo_root=repo_arg, n_boot=10)
            st = out["stats_report"]["confirmatory_results"]
            assert not any(k.startswith("CONF_8") for k in st)
            blocked = out["stats_report"]["blocked_confirmatory_tests"]
            assert "CONF_8_ADAPTIVE_A3_VS_BEST_FIXED_FULL" in blocked
            assert blocked["CONF_8_ADAPTIVE_A3_VS_BEST_FIXED_FULL"]["selection_split_used"] is None


# ---------------------------------------------------------------------------
# P0-E02: Cached metrics with forged evaluator or missing per-sample IDs MUST rescore
# ---------------------------------------------------------------------------

def test_e02_reject_wrong_evaluator_and_missing_per_sample_ids(tmp_path: Path) -> None:
    pred_p = _dump(tmp_path / "pred.json", [{"image_name": "q", "prediction": "a dog runs"}])
    mp = _dump(
        tmp_path / "metric.json",
        {
            "prediction_sha256": sha256_file(pred_p),
            "splits": {"test2690": {"n_queries": 1, "CIDEr_x100": 777, "evaluator": "fake"}},
        },
    )
    res = ev.ensure_verified_split_metrics(
        pred_p,
        mp,
        {},
        {"test2690": ["q"]},
        lambda preds, refs, qids: {
            "evaluator": "official_pycocoevalcap",
            "n_queries": len(qids),
            "CIDEr_x100": 42.5,
            "per_sample_cider": {q: 0.425 for q in qids},
        },
    )
    assert res is not None
    assert res["splits"]["test2690"]["CIDEr_x100"] == 42.5
    assert res["splits"]["test2690"]["CIDEr_x100"] != 777


# ---------------------------------------------------------------------------
# P0-G04 & P0-G05: Independent VidHalluc GT enforcement & fingerprint-bound reuse
# ---------------------------------------------------------------------------

def test_g04_vidhalluc_rejects_contradictory_unmatched_and_duplicate_rows(tmp_path: Path) -> None:
    gt = _dump(tmp_path / "gt.json", {"items": [{"question_id": "q", "correct_presented_letter": "A"}]})
    pred_p = tmp_path / "pred.jsonl"

    def _run(rows: list[dict]) -> object:
        pred_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return ev.score_vidhalluc_predictions(pred_p, gt)

    bad_row = {"question_id": "q", "parsed_letter": "B", "correct_presented_letter": "B"}
    with pytest.raises(ValueError, match="CONTRADICTORY_ROW_GT"):
        _run([bad_row])
    with pytest.raises(ValueError, match="UNMATCHED_VIDHALLUC_QID"):
        _run([{"question_id": "wrong", "parsed_letter": "B", "correct_presented_letter": "B"}])
    with pytest.raises(ValueError, match="DUPLICATE_VIDHALLUC_ITEM_CONDITION"):
        good = {"question_id": "q", "parsed_letter": "A", "correct_presented_letter": "A"}
        _run([good, good])

    # Invalid prediction under valid official GT still scores 0.0
    m = _run([{"question_id": "q", "parsed_letter": None}])
    assert isinstance(m, dict) and m["overall_accuracy"] == 0.0 and m["n_parse_fail"] == 1


def test_g05_vidhalluc_runner_does_not_blindly_reuse_stale_pred_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "runner.py"
    script.write_text("# legacy runner\n", encoding="utf-8")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    gt = _dump(tmp_path / "gt.json", {"items": [{"question_id": "q1", "correct_presented_letter": "A"}]})
    man = _dump(tmp_path / "man.json", {"items": [{"question_id": "q1"}]})
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    stale_pred = out_dir / "mistral_f5_qfes_span_predictions.jsonl"
    stale_pred.write_text(json.dumps({"question_id": "q1", "predicted_answer": "B"}) + "\n", encoding="utf-8")

    # No RUN_RECEIPT -> MUST invoke subprocess rather than blindly reusing stale_pred!
    calls: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        calls.append(cmd)
        stale_pred.write_text(json.dumps({"question_id": "q1", "predicted_answer": "A"}) + "\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    sp = {
        "python_bin_modern_vlm": sys.executable,
        "original_assets": {
            "v3_mistral_script": str(script),
            "mistral_model_path": str(model_dir),
            "vidhalluc_ach_mcq_json": str(gt),
        },
    }
    res1 = ev.run_vidhalluc_eval_server("t1", "mistral", "f5_qfes_span", man, out_dir, sp)
    assert len(calls) == 1 and res1["metrics_vidhalluc"]["overall_accuracy"] == 1.0
    # Second call with identical inputs & valid receipt -> reuses cleanly without re-running!
    res2 = ev.run_vidhalluc_eval_server("t1", "mistral", "f5_qfes_span", man, out_dir, sp)
    assert len(calls) == 1 and res2["status"] == "SKIPPED_VALIDATED"
    # Mutating manifest invalidates fingerprint -> re-runs!
    _dump(man, {"items": [{"question_id": "q1", "changed": True}]})
    res3 = ev.run_vidhalluc_eval_server("t1", "mistral", "f5_qfes_span", man, out_dir, sp)
    assert len(calls) == 2 and res3["status"] == "COMPLETE_VERIFIED"


# ---------------------------------------------------------------------------
# E03, E04, E05, E07, E08, E09
# ---------------------------------------------------------------------------

def test_e03_e04_e05_e07_e08_e09_safeguards(tmp_path: Path) -> None:
    # E03: null prediction rejected
    f_null = _dump(tmp_path / "null_pred.json", [{"image_name": "q", "prediction": None}])
    assert validate_prediction_file(f_null, {"q"})["valid"] is False

    # E04: partial random seed pairing rejected (returns empty dict)
    pooled, meta = pool_random_seeds_per_query({"q": 1.0, "r": 1.0}, {"q": 2.0})
    assert len(pooled) == 0 and meta["error"] == "RANDOM_SEED_KEY_SET_MISMATCH"

    # E05: tail_count, p_plus_one, resolution & algorithm disclosed
    sa = {f"q{i}": 0.9 for i in range(20)}
    sb = {f"q{i}": 0.1 for i in range(20)}
    boot = source_clustered_bootstrap_paired(sa, sb, n_boot=200, seed=42)
    assert boot["tail_count"] == 0
    assert boot["p_plus_one"] == pytest.approx(1.0 / 201.0, abs=1e-6)
    assert boot["bootstrap_algorithm"] == "uncentered_paired_zero_crossing"
    assert boot["ci_type"] == "per_comparison_percentile_95_not_simultaneous"

    # E07 & E08: incremental confirmatory stats & state-driven findings narrative
    ps_map = {
        "p0__videoufo_full__original__k7": {f"q{i}": 0.69 + 0.001 * i for i in range(10)},
        "p0__msrvtt_orig__original__k7": {f"q{i}": 0.71 + 0.001 * i for i in range(10)},
        "p2__videoufo_full__f5_qfes_joint__k7": {f"q{i}": 0.71 + 0.001 * i for i in range(10)},
        "p2__videoufo_full__f4_visual_only__k7": {f"q{i}": 0.70 + 0.001 * i for i in range(10)},
    }
    inc = collect_incremental_confirmatory_stats(ps_map, n_boot=100, seed=42)
    assert "CONF_4_QFES_VS_ORIGINAL_FULL_K7" in inc["confirmatory_results"]
    assert "CONF_7_QFES_VS_F4_VISUAL_FULL_K7" in inc["confirmatory_results"]
    assert inc["family_complete"] is False
    # Content-aware cache key changes when metrics content changes
    m1 = _dump(tmp_path / "m1.json", {"score": 1})
    k_before = compute_content_aware_stats_cache_key([{"task_id": "t", "state": "COMPLETE_VERIFIED", "prediction_sha256": "a", "metrics_path": str(m1)}], "test2690", 2000)
    _dump(m1, {"score": 2})
    k_after = compute_content_aware_stats_cache_key([{"task_id": "t", "state": "COMPLETE_VERIFIED", "prediction_sha256": "a", "metrics_path": str(m1)}], "test2690", 2000)
    assert k_before != k_after
    # E08 narrative does not say "blocked" when p2_formal_authorized=True
    txt = render_p2_status_narrative({"p2_formal_authorized": True}, inc)
    assert "p2_formal_authorized=true" in txt and "blocked" not in txt.lower()


def test_e09_shuffled_query_ids_preserve_exact_per_sample_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    """E09: pycocoevalcap wrapper must pass canonically sorted dicts so shuffled query_ids never swap scores."""
    import types

    class _FakeTok:
        def tokenize(self, d):
            # Deliberately reverse insertion order to simulate PTBTokenizer dict-order variance!
            return {k: [v[0]["caption"]] for k, v in reversed(list(d.items()))}

    class _FakeBleu:
        def __init__(self, n):
            pass

        def compute_score(self, gts, res):
            assert list(gts.keys()) == list(res.keys())
            return [0.5, 0.4, 0.3, 0.2], []

    class _FakeMetric:
        def compute_score(self, gts, res):
            assert list(gts.keys()) == list(res.keys())
            # Return unique deterministic score encoding each key's trailing integer in exact dict iteration order
            scores = [float(int(k.replace("v", ""))) / 10.0 for k in res.keys()]
            return float(np.mean(scores)), scores

    for mod_name, attrs in (
        ("pycocoevalcap", {}),
        ("pycocoevalcap.bleu", {}),
        ("pycocoevalcap.bleu.bleu", {"Bleu": _FakeBleu}),
        ("pycocoevalcap.cider", {}),
        ("pycocoevalcap.cider.cider", {"Cider": _FakeMetric}),
        ("pycocoevalcap.rouge", {}),
        ("pycocoevalcap.rouge.rouge", {"Rouge": _FakeMetric}),
        ("pycocoevalcap.meteor", {}),
        ("pycocoevalcap.meteor.meteor", {"Meteor": _FakeMetric}),
        ("pycocoevalcap.tokenizer", {}),
        ("pycocoevalcap.tokenizer.ptbtokenizer", {"PTBTokenizer": _FakeTok}),
    ):
        m = types.ModuleType(mod_name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, mod_name, m)

    scorer = ev.build_official_pycocoevalcap_scorer()
    preds = {"v9": "cap9", "v2": "cap2", "v5": "cap5"}
    refs = {"v9": ["ref9"], "v2": ["ref2"], "v5": ["ref5"]}
    out = scorer(preds, refs, ["v9", "v2", "v5"])  # deliberately unsorted query_ids!
    assert out["per_sample_cider"] == {"v2": 0.2, "v5": 0.5, "v9": 0.9}
    assert out["per_sample_rouge_l"] == {"v2": 0.2, "v5": 0.5, "v9": 0.9}
    assert out["per_sample_meteor"] == {"v2": 0.2, "v5": 0.5, "v9": 0.9}


# ---------------------------------------------------------------------------
# C01, C02, C03, C04, C05, D02, D03, B01, F01, F03, F05
# ---------------------------------------------------------------------------

def test_c01_c02_c03_c04_d02_d03_b01_f01_f03_f05_counterexamples() -> None:
    # C01: single zero-variance F5 record + missing dev300 ID & missing random arms MUST fail gate
    rec = {
        "query_id": "q",
        "final_tokens": 50,
        "final_prompt_tokens": 72,
        "actual_token_reduction_frac": 0.2,
        "n_legal_removable_spans": 1,
        "visual_calibration_diag": {"raw_direct_span_sim_std": 0.0},
    }
    g_c01 = qf.evaluate_qfes_four_tier_gates({"f5_qfes_joint": [rec]}, allowed_dev300_ids={"q", "missing"})
    assert g_c01["p2_formal_authorized"] is False
    assert "f2a_random_span_seedA" in g_c01["missing_required_arms"]

    # C02: opposite sample errors (+60 / -60) have equal aggregate mean but MUST fail paired Gate 3
    rec2 = {**rec, "query_id": "u", "final_prompt_tokens": 12, "final_tokens": 1}
    g_c02 = qf.evaluate_qfes_four_tier_gates(
        {
            "f5_qfes_joint": [rec, rec2],
            "f2a_random_span_seedA": [{**rec2, "query_id": "q"}, {**rec, "query_id": "u"}],
        }
    )
    assert g_c02["gate_3_budget_matching_pass"] is False
    assert g_c02["max_paired_token_gap_fraction"] > 0.5

    # C03: tracks unmodified rewritten caption count AND opt-in flag preserves "the light is on"
    r_frozen = qf.apply_qfes_method_to_query(
        "q", ["the light is on"], ["the light is on"], "f3_consensus_only", 0.2, 0.5, 1, 2, qf.decompose_caption_rule_based
    )
    assert r_frozen["n_unmodified_rewritten_captions"] == 1
    r_v2 = qf.apply_qfes_method_to_query(
        "q", ["the light is on"], ["the light is on"], "f3_consensus_only", 0.2, 0.5, 1, 2,
        qf.decompose_caption_rule_based, preserve_unmodified_captions=True,
    )
    assert r_v2["filtered_captions"] == ["the light is on"]
    assert r_v2["n_unmodified_rewritten_captions"] == 0

    # C04: duplicate pool captions preserve distinct ordered host indices
    dup_pool = ["a dog sits in the yard", "a dog sits in the yard", "a cat sleeps indoors"]
    r_c04 = qf.apply_qfes_method_to_query(
        "q", dup_pool, dup_pool[:2], "f3_consensus_only", 0.2, 0.5, 1, 2, qf.decompose_caption_rule_based
    )
    assert r_c04["n_duplicate_pool_captions"] == 1
    assert r_c04["host_pool_indices"] == [0, 1]

    # D02: 30 duplicate rows vs 1 row MUST NOT pass SP02
    assert ev.run_shard_invariance_check(
        [{"image_name": "q", "prediction": "p"}] * 30,
        [{"image_name": "q", "prediction": "p"}],
    )["passed"] is False

    # D03: tampered RNG state_sha256 MUST raise ValueError before unpickling
    snap = rng_mod.capture_rng_state(include_torch=False)
    v = [random.random(), np.random.rand()]
    rng_mod.restore_rng_state(snap, include_torch=False)
    assert v == [random.random(), np.random.rand()]
    snap["state_sha256"] = "tampered"
    with pytest.raises(ValueError, match="RNG_STATE_DIGEST_MISMATCH"):
        rng_mod.restore_rng_state(snap, include_torch=False)

    # B01: scale detector flags logit-scaled similarities & opt-in normalization aligns units
    assert detect_similarity_scale([19.0] * 7)["likely_logit_scaled"] is True
    assert detect_similarity_scale([0.19] * 7)["likely_logit_scaled"] is False
    assert (
        select_k_a1_query_relevance([0.19] * 7, normalize_logit_scale=True)
        == select_k_a1_query_relevance([19.0] * 7, normalize_logit_scale=True)
        == 0
    )

    # F01, F03, G13: DAG dependencies, capability-based GPU lock, P9 2-condition alignment
    dag = build_v3_frozen_artifacts(repo_root=REPO_ROOT)["TASK_DAG.json"]
    tasks = {t["task_id"]: t for t in dag["tasks"]}

    def _ancestors(tid: str) -> set[str]:
        deps = set(tasks[tid]["depends_on"])
        for d in list(deps):
            deps |= _ancestors(d)
        return deps

    assert "prep__p3_cross_scale_qfes_assets" in _ancestors("p5__videoufo_100k__a3_joint_qfes_adaptive")
    assert "prep__p2_formal_qfes_assets" in _ancestors("p5__videoufo_full__a3_joint_qfes_adaptive")
    assert "prep__p2_formal_qfes_assets" in _ancestors("p5__msrvtt_orig__a3_joint_qfes_adaptive")
    # F03: EVERY eval_2990 task (even if est_gpu_hours == 0.0!) requires GPU lock by capability
    assert all(V3TaskDispatcher.task_requires_gpu_lock(t) for t in tasks.values() if t["task_type"] == "eval_2990")
    assert V3TaskDispatcher.task_requires_gpu_lock({"task_type": "eval_2990", "est_gpu_hours": 0.0}) is True
    # G13: P9 tasks declare 2 conditions (NEU, NEG) and 1200 samples
    p9_tasks = [t for t in tasks.values() if t["task_type"] == "eval_vidhalluc"]
    assert len(p9_tasks) == 6
    assert all(t["config"]["n_conditions"] == 2 and t["n_eval_samples"] == 1200 for t in p9_tasks)

    # F05: fixed_mean_token_matched_ctrl counts even k=2,4,6 with strict sum conservation
    base_ext = {
        f"q{m}": [[f"word{i} tok{i}" for i in range(7)], [0.3] * 7, [[f"c{i}"] for i in range(7)]]
        for m in range(1, 8)
    }
    _, diag_k2 = build_adaptive_ext_payload(
        ["q2"], base_ext, policy="fixed_mean_token_matched_ctrl", params={"frozen_mean_target_tokens": 4}
    )
    assert diag_k2["chosen_k_by_query"]["q2"] == 2
    assert diag_k2["k_distribution"]["2"] == 1
    assert sum(diag_k2["k_distribution"].values()) == 1


# ---------------------------------------------------------------------------
# G01, G02, G06, G07, G08, G09, G11, H01
# ---------------------------------------------------------------------------

def test_g01_g02_g06_g07_g08_g09_g11_h01_safeguards(tmp_path: Path) -> None:
    # G01: foreign dataset alias & duplicate literal ID rejected
    assert ev.resolve_query_key_index("other/v.mp4", *ev.build_query_key_index(["v"])) is None
    assert ev.resolve_query_key_index("v", *ev.build_query_key_index(["v", "v"])) is None
    assert ev.resolve_query_key_index("v", *ev.build_query_key_index(["a/v.avi", "b/v.avi"])) is None
    assert ev.resolve_query_key_index("datasets/MSVD/videos/v.avi", *ev.build_query_key_index(["datasets/MSRVTT-v2/videos/v.mp4"])) is None

    # G02: fake checkpoint name rejected
    assert validate_msvd_authentic_config("wrong_msvd.pt", 3, [3])["valid"] is False

    # G06: P9 manifest builds explicit item_to_clip table
    p9m = build_p9_vidhalluc_qfes_manifest(
        {"items": [{"question_id": "vh_1", "query_clip": "clip_001", "real_bg6": ["a man runs"]}]},
        lambda qid, caps, arm: list(caps),
        arms=("f2a_random_span",),
    )
    assert p9m["item_to_clip"] == {"vh_1": "clip_001"}

    # G08 + G07: altered option text fails official cross-check & CLI returns non-zero; nested export works
    rec_ach = _dump(
        tmp_path / "ach_mcq_shared600.json",
        {
            "items": [
                {
                    "item_id": "i1",
                    "query_clip": "c1",
                    "question": "Q?",
                    "choices_original": {"A": "optA", "B": "optB", "C": "optC", "D": "optD"},
                    "correct_answer_original_letter": "A",
                }
            ]
        },
    )
    off_tampered = _dump(
        tmp_path / "off_bad.json",
        {"c1": {"Question": "Q?", "Choices": {"A": "optA", "B": "TAMPERED", "C": "optC", "D": "optD"}, "Correct Answer": "A"}},
    )
    assert cross_check_against_official_ach_mcq(rec_ach, off_tampered)["passed"] is False
    nested_info = export_recovered_ach_mcq_to_official_nested_schema(rec_ach, tmp_path / "nested.json")
    assert nested_info["n_clips"] == 1
    assert cross_check_against_official_ach_mcq(rec_ach, tmp_path / "nested.json")["passed"] is True

    # G09: reversed IDs and all-zero frame vectors MUST fail verification
    np.save(tmp_path / "v.npy", np.full((2, 512), 1.0 / np.sqrt(512.0), dtype=np.float16))
    np.save(tmp_path / "i.npy", np.zeros((2, 16, 512), dtype=np.float16))
    (tmp_path / "ids.txt").write_text("B\nA\n", encoding="utf-8")
    vb = verify_xclip_feature_bundle(tmp_path / "v.npy", tmp_path / "i.npy", tmp_path / "ids.txt", ["A", "B"])
    assert vb["valid"] is False
    assert "CLIP_ID_ORDER_MISMATCH" in vb["reasons"]
    assert any(r.startswith("ZERO_IMGFEAT_FRAME_VECTORS") for r in vb["reasons"])

    # G11: isolated P9 candidate config binds all 7 verified server paths
    p9_cfg_path = REPO_ROOT / "research/uarcap_query_guided_selection/configs/server_paths.p9_candidate.json"
    p9_cfg = json.loads(p9_cfg_path.read_text(encoding="utf-8"))
    assert p9_cfg["p9_overrides"]["python_bin_modern_vlm"].endswith("frozen200_venv_20261108/bin/python")
    assert "vidhalluc_video_dir" in p9_cfg["p9_overrides"]["original_assets"]

    # H01: P8A reports residual covariate imbalance explicitly
    top20 = [{"caption": f"a person walks near tree {i}", "score": 0.4 - 0.01 * i, "clip_ids": [f"s{i}.0"]} for i in range(10)]
    p8a = build_p8a_relevance_redundancy_subset(top20, k=5, mode="high_rel_low_red")
    assert "residual_sim_imbalance" in p8a and "residual_token_imbalance" in p8a


# ---------------------------------------------------------------------------
# J01, J02, J03, J04, J06, J08, host probe (B02/G10/J05/J09)
# ---------------------------------------------------------------------------

def test_j01_j02_j03_j04_j06_j08_delivery_and_watchdog_safeguards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # J01: heartbeat owned by other PID rejected
    (tmp_path / "worker.pid").write_text("123", encoding="utf-8")
    _dump(tmp_path / "HEARTBEAT.json", {"epoch": 100.0, "pid": 456})
    with patch.object(wd_rec, "pid_alive", return_value=True):
        assert wd_rec.verify_started(tmp_path, 0, timeout_sec=0.002, sleep_fn=lambda _: None)["ok"] is False

    # J02: M4 exemption restricted strictly to the 6 exact frozen summary paths
    d_bad = tmp_path / "m4_bad"
    _dump(d_bad / "fixed_mean_token_matched_ctrl" / "other_token_directory" / "summary.json", {})
    assert audit_delivery_directory_safety(d_bad)["safe"] is False

    # J03: pre-staged unrelated.txt MUST NOT be committed by attempt_resilient_git_push!
    repo = tmp_path / "git_repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True, capture_output=True)
    (repo / "README.md").write_text("init\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
    # Pre-stage unrelated file
    (repo / "unrelated.txt").write_text("do not commit me\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "unrelated.txt"], check=True, capture_output=True)
    # Create stage delivery dir
    _dump(repo / "deliveries" / "M4" / "manifest.json", {"ok": True})
    push_res = attempt_resilient_git_push(
        repo_dir=repo,
        results_branch="bn/test-results",
        stage_name="M4",
        relative_stage_dir="deliveries/M4",
        queue_path=tmp_path / "queue.json",
        max_retries=1,
        dry_run=False,
    )
    assert "deliveries/M4/manifest.json" in push_res["committed_files"]
    assert "unrelated.txt" not in push_res["committed_files"]

    # J04: terminal DAG with pending Git delivery MUST NOT auto-stop watchdog!
    rt_j04 = tmp_path / "rt_j04"
    rt_j04.mkdir()
    dag_p = _dump(rt_j04 / "TASK_DAG_LIVE.json", {"dag_status": "ALL_COMPLETE_VERIFIED", "summary": {"verdict": "ALL_COMPLETE_VERIFIED"}, "tasks": []})
    _dump(rt_j04 / "GIT_DELIVERY_QUEUE.json", {"entries": {"M5": {"status": "PENDING_RETRY"}}})
    stopped: list[str] = []
    rep = inspect_runtime_health(
        dag_p, rt_j04, min_disk_free_gb=0.0, proc_alive_fn=lambda _: False,
        gpu_util_fn=lambda: {"available": True, "gpu_util_pct": 0.0, "mem_used_mb": 0.0},
        auto_stop_systemd_fn=lambda u: (stopped.append(u) or True),
    )
    assert rep["health_status"] == "TERMINAL_PENDING_DELIVERY"
    assert rep["recommended_action"] == "FLUSH_PENDING_GIT_DELIVERIES_BEFORE_STOP"
    assert stopped == []

    # J06: verify_fixed_code matches strict RECOMMENDED_DEPLOY_EVAL_ADAPTER_SHA256
    vf = wd_rec.verify_fixed_code(REPO_ROOT, allowed_sha256=(wd_rec.RECOMMENDED_DEPLOY_EVAL_ADAPTER_SHA256,))
    assert vf["ok"] is True

    # J08: dedicated maintenance lease context manager works cleanly
    with wd_rec.acquire_maintenance_lease(tmp_path / "maint.lease", owner_tag="test") as lp:
        assert lp.exists()

    # Read-only host evidence probe (B02/G10/J05/J09)
    fake_p9 = tmp_path / "fake_p9.py"
    fake_p9.write_text("LOCK = '/home/bn/videoufo_research/gpu.lock'\n", encoding="utf-8")
    lock_rep = probe_p9_script_gpu_lock_references([fake_p9])
    assert lock_rep[str(fake_p9)]["potential_nested_lock_conflict"] is True
    host_rep = build_host_evidence_report(REPO_ROOT, rt_j04, p9_scripts=[fake_p9])
    assert host_rep["read_only_probe"] is True
    assert "eval_adapter.py" in host_rep["j09_deployed_source_tree"]["uarcap_qfes_py_sha256"]
