"""Comprehensive CPU unit & integration tests for Work Packages C, D, E, and J."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from uarcap_qfes.dag_builder import build_v3_frozen_artifacts


def _load_real_dag() -> dict[str, Any]:
    return build_v3_frozen_artifacts()["TASK_DAG.json"]
from uarcap_qfes.fusion_and_cross_dataset import build_p9_vidhalluc_qfes_manifest
from uarcap_v3_offline_tools.deploy_ops.server_preflight import (
    audit_dag_dependencies_and_dry_run,
    audit_version_diff_and_reuse,
    build_safe_handover_plan,
    check_python_and_packages,
    check_server_asset_manifest,
    check_stats_completeness,
    simulate_git_push_retry_policy,
    simulate_watchdog_fault_scenarios,
)
from uarcap_v3_offline_tools.p3_p5_p6_checks.phase_auditors import (
    audit_p3_cross_scale_configs,
    audit_p5_a3_configs,
    audit_p6_fusion_12_configs,
    check_adaptive_budget_fairness,
    compute_xclip_cache_key,
    simulate_p6_visual_text_index_alignment_cpu,
    verify_xclip_cache_reuse_safety,
)
from uarcap_v3_offline_tools.p7_msvd.msvd_readiness import (
    audit_msvd_splits,
    build_msvd_split_manifest_from_historical_preds,
    check_msvd_id_alignment,
    generate_msvd_server_smoke_commands,
    validate_p7_formal_14_configs,
)
from uarcap_v3_offline_tools.p9_vidhalluc.evaluate_vidhalluc_diagnostics import (
    analyze_vidhalluc_predictions,
    diagnose_p9_asset_gaps,
    parse_mcq_answer_strict,
    verify_historical_baseline_reuse,
)
from uarcap_v3_offline_tools.p9_vidhalluc.extract_vidhalluc_xclip_features import (
    plan_extraction_dry_run,
    uniform_frame_indices,
    verify_xclip_feature_bundle,
)
from uarcap_v3_offline_tools.p9_vidhalluc.recover_shared600 import (
    cross_check_against_official_ach_mcq,
    export_p9_arms_to_v3_clean_jsonl,
    recover_shared600_assets,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = REPO_ROOT / "research" / "uarcap_query_guided_selection" / "configs"


def _load_server_paths() -> dict[str, Any]:
    return json.loads((CONFIGS_DIR / "server_paths.json").read_text(encoding="utf-8"))


def _make_synthetic_shared600_jsonl(path: Path, n_items: int = 600) -> Path:
    letters = ["A", "B", "C", "D"]
    rows = []
    for i in range(n_items):
        clip = f"clip_{i % 598:04d}"
        orig_ans = letters[i % 4]
        pres_ans = letters[(i + 1) % 4]
        orig_choices = {ch: f"action_{i}_{ch}" for ch in letters}
        # Shift letters by 1 to simulate deterministic option shuffling
        pres_choices = {letters[(idx + 1) % 4]: orig_choices[ch] for idx, ch in enumerate(letters)}
        rows.append(
            {
                "item_id": f"vh3c_{clip}_{i:04d}",
                "legacy_item_id": f"vh3_{clip}_{i:04d}",
                "protocol_version": "v3_clean_post_audit_revised",
                "query_id": f"vidhalluc_clean_{clip}__p{i:04d}",
                "query_clip": clip,
                "source_id": clip.split("_")[0],
                "question": "What is the key action shown in the video?",
                "question_source": "ach_mcq.json:Question",
                "choices_original": orig_choices,
                "correct_answer_original_letter": orig_ans,
                "presented_choices": pres_choices,
                "correct_presented_letter": pres_ans,
                "option_order_original_letters": ["D", "A", "B", "C"],
                "correct_action": orig_choices[orig_ans],
                "negative_action": "wrong action",
                "conditions": {
                    "NEU": {"evidence": "External retrieved evidence: neutral background cue.", "evidence_clip": "c_neu", "evidence_source": "s_neu"},
                    "NEG": {"evidence": "External retrieved evidence: conflicting action cue.", "evidence_clip": "c_neg", "evidence_source": "s_neg"},
                },
                "available_conditions": ["A0", "NEU", "NEG", "R6_NEU_TOP7", "R6_NEG_TOP7"],
                "ereal_meta": {
                    "r6_real_captions": [f"A person is performing action {j} outdoors." for j in range(6)]
                },
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Work Package C: P9 VidHalluc Recovery, Feature Bundle & Diagnostics
# ---------------------------------------------------------------------------

def test_wp_c_shared600_recovery_crosscheck_and_v3clean_export(tmp_path: Path) -> None:
    src_jsonl = _make_synthetic_shared600_jsonl(tmp_path / "EREAL_DIRECTION_D_600_MANIFEST.jsonl", n_items=600)
    out_dir = tmp_path / "recovered"
    rec = recover_shared600_assets(src_jsonl, out_dir, require_exact_frozen_sha=False)
    assert rec["source_audit"]["n_items"] == 600
    assert rec["source_audit"]["n_unique_clips"] == 598
    assert rec["zero_new_human_annotation"] is True

    # Cross-check against synthetic official ach_mcq.json
    official = {
        f"clip_{i % 598:04d}": [
            {"Question": "What is the key action shown in the video?", "Correct Answer": ["A", "B", "C", "D"][i % 4]}
            for i in range(600)
            if (i % 598) == (i % 598)
        ][:4]
        for i in range(598)
    }
    # Ensure exact entry for all 600 items
    off_map: dict[str, list[dict[str, str]]] = {}
    for i in range(600):
        off_map.setdefault(f"clip_{i % 598:04d}", []).append(
            {"Question": "What is the key action shown in the video?", "Correct Answer": ["A", "B", "C", "D"][i % 4]}
        )
    off_path = tmp_path / "ach_mcq.json"
    off_path.write_text(json.dumps(off_map), encoding="utf-8")
    chk = cross_check_against_official_ach_mcq(out_dir / "ach_mcq_shared600.json", off_path)
    assert chk["passed"] is True
    assert chk["n_exact_match"] == 600

    # Build V3 P9 QFES manifest & export back to v3_clean JSONL
    tb_man = json.loads((out_dir / "track_b_shared600_manifest.json").read_text(encoding="utf-8"))
    p9_man_path = tmp_path / "p9_qfes.json"
    build_p9_vidhalluc_qfes_manifest(
        tb_man,
        lambda qid, caps, arm: [c.replace(" outdoors.", ".") for c in caps[:4]],
        arms=("f5_qfes_span", "f2a_random_span"),
        out_path=p9_man_path,
    )
    exported_jsonl = tmp_path / "v3_clean_with_p9.jsonl"
    exp = export_p9_arms_to_v3_clean_jsonl(p9_man_path, src_jsonl, exported_jsonl)
    assert exp["n_items"] == 600
    assert set(exp["added_conditions"]) == {"f5_qfes_span_NEU", "f5_qfes_span_NEG", "f2a_random_span_NEU", "f2a_random_span_NEG"}
    first = json.loads(exported_jsonl.read_text(encoding="utf-8").splitlines()[0])
    assert "f5_qfes_span_NEU" in first["conditions"]
    assert first["conditions"]["f5_qfes_span_NEU"]["evidence"].startswith("External retrieved evidence: (1)")


def test_wp_c_xclip_feature_bundle_and_diagnostics(tmp_path: Path) -> None:
    assert len(uniform_frame_indices(120, 16)) == 16
    assert uniform_frame_indices(1, 16) == [0] * 16

    clips = [f"clip_{i:03d}" for i in range(10)]
    ids_p = tmp_path / "ids.txt"
    ids_p.write_text("\n".join(clips) + "\n", encoding="utf-8")
    dry = plan_extraction_dry_run(ids_p, tmp_path / "videos_missing", tmp_path / "out")
    assert dry["mode"] == "DRY_RUN_NO_GPU"
    assert dry["n_clips_requested"] == 10
    assert dry["gpu_required_for_execution"] is True

    v_arr = np.random.RandomState(42).randn(10, 512).astype(np.float32)
    v_arr /= np.linalg.norm(v_arr, axis=1, keepdims=True)
    i_arr = np.random.RandomState(7).randn(10, 16, 512).astype(np.float16)
    v_p, i_p = tmp_path / "v.npy", tmp_path / "i.npy"
    np.save(v_p, v_arr.astype(np.float16))
    np.save(i_p, i_arr)
    ver = verify_xclip_feature_bundle(v_p, i_p, ids_p, expected_clip_ids=clips)
    assert ver["valid"] is True
    assert ver["min_l2_norm"] == pytest.approx(1.0, abs=0.02)

    # Answer parser & option-position bias audit
    assert parse_mcq_answer_strict("Answer: (C)") == "C"
    assert parse_mcq_answer_strict("B.") == "B"
    assert parse_mcq_answer_strict("I cannot determine") is None

    # Create heavily A-biased predictions to verify bias detector triggers
    rows = []
    for i in range(40):
        gt = ["A", "B", "C", "D"][i % 4]
        rows.append({"condition": "f5_qfes_span_NEU", "raw_output": "A", "correct_presented_letter": gt})
        rows.append({"condition": "f5_qfes_span_NEG", "raw_output": "A" if i % 5 else "unparseable", "correct_presented_letter": gt})
    diag = analyze_vidhalluc_predictions(rows)
    assert diag["option_position_bias"]["position_bias_flag"] is True
    assert diag["n_parse_fail"] == 8
    assert "f5_qfes_span" in diag["conflict_harm_neg_minus_neu_pp"]

    # Diagnose real V3 server_paths.json P9 mismatches
    gaps = diagnose_p9_asset_gaps(_load_server_paths(), check_filesystem=False)
    assert gaps["n_path_mismatches_detected"] == 7

    # Historical baseline reuse verification
    hist_p = tmp_path / "ereal_mistral.jsonl"
    hist_rows = [{"condition": c, "item_id": f"i{k}"} for c in ("A0", "R6_NEU_TOP7", "R6_NEG_TOP7") for k in range(600)]
    hist_p.write_text("\n".join(json.dumps(r) for r in hist_rows) + "\n", encoding="utf-8")
    reuse = verify_historical_baseline_reuse(hist_p, "mistral")
    assert reuse["reusable"] is True


# ---------------------------------------------------------------------------
# Work Package D: P7 MSVD Cross-Dataset Readiness
# ---------------------------------------------------------------------------

def test_wp_d_msvd_splits_alignment_and_14_configs(tmp_path: Path) -> None:
    tr = [f"tr_{i:04d}" for i in range(1200)]
    va = [f"va_{i:04d}" for i in range(100)]
    te = [f"datasets/MSVD/videos/te_{i:04d}.avi" for i in range(670)]
    ok = audit_msvd_splits(tr, va, te)
    assert ok["valid"] is True

    # Detect overlap + MSR-VTT leakage
    bad = audit_msvd_splits(tr, va + ["tr_0001"], te[:-1] + ["datasets/MSRVTT-v2/videos/video7010.mp4"])
    assert bad["valid"] is False
    assert bad["overlaps"]["train_val"] == 1
    assert bad["msrvtt_leakage_count"] == 1

    # Stem alignment check catches raw path-vs-stem mismatch (Bug A-03)
    align = check_msvd_id_alignment(
        rerank_keys=["datasets/MSVD/videos/eyhzdC936uk_15_27.avi"],
        xclip_ids=["eyhzdC936uk_15_27"],
        gt_keys=["eyhzdC936uk_15_27"],
    )
    assert align["aligned_by_stem"] is True
    assert align["requires_stem_alias_fix_bug_a03"] is True

    # Historical pred extraction
    hist_pred = tmp_path / "msvd_d3.json"
    hist_pred.write_text(
        json.dumps([{"image_name": f"datasets/MSVD/videos/clip_{i}.avi", "captions": ["a man walks", "man walking"]} for i in range(5)]),
        encoding="utf-8",
    )
    man = build_msvd_split_manifest_from_historical_preds(hist_pred, tmp_path / "msvd_out")
    assert man["n_test_videos"] == 5 and man["msrvtt_leakage_count"] == 0

    # Validate all 14 P7 formal tasks in REAL frozen V3 DAG
    dag = _load_real_dag()
    p7_val = validate_p7_formal_14_configs(dag["tasks"], _load_server_paths())
    assert p7_val["valid"] is True
    assert p7_val["n_eval_tasks"] == 14
    assert len(generate_msvd_server_smoke_commands()) >= 2


# ---------------------------------------------------------------------------
# Work Package E: P3 Cross-Scale, P5-A3 Adaptive & P6 Fusion Verification
# ---------------------------------------------------------------------------

def test_wp_e_p3_p5_p6_audits_on_real_dag() -> None:
    dag = _load_real_dag()
    sp = _load_server_paths()
    adp_cfg = json.loads((CONFIGS_DIR / "adaptive_budget_config.json").read_text(encoding="utf-8"))

    # P3 Cross-Scale
    p3 = audit_p3_cross_scale_configs(dag["tasks"])
    assert p3["valid"] is True
    assert p3["n_p3_eval_tasks"] == 16
    k1 = compute_xclip_cache_key("a camel walks", "sha_a")
    k2 = compute_xclip_cache_key("a camel walks", "sha_b")
    assert k1 != k2
    assert verify_xclip_cache_reuse_safety(
        {
            "model_ckpt_sha256": "sha_a",
            "context_length": 77,
            "tokenizer_contract": "openai_clip_truncate_true_v1",
            "preprocessing_version": "xclip_16f_224_clipnorm_v1",
            "exact_consistency_verified": True,
        },
        target_model_ckpt_sha256="sha_a",
    )["reuse_authorized"] is True
    assert verify_xclip_cache_reuse_safety(
        {"model_ckpt_sha256": "sha_a", "exact_consistency_verified": False},
        target_model_ckpt_sha256="sha_a",
    )["reuse_authorized"] is False

    # P5-A3 catches videoufo_100k dependency mismatch & checks budget fairness
    p5 = audit_p5_a3_configs(dag["tasks"], adp_cfg)
    assert p5["adapts_intra_sentence_deletion_ratio"] is False
    assert p5["distinct_from_candidate_g2"] is True
    assert any(f["issue"] == "DEPENDENCY_MISMATCH_NEEDS_P3_CROSS_SCALE_UTILITY_JSON" for f in p5["findings"])
    fair = check_adaptive_budget_fairness({"mean_full_prompt_tokens": 96.0}, {"mean_full_prompt_tokens": 98.0})
    assert fair["fair_budget_match"] is True

    # P6 Fusion 12-config dry run & index alignment
    p6 = audit_p6_fusion_12_configs(dag["tasks"], sp)
    assert p6["valid"] is True
    assert p6["n_eval_tasks"] == 12
    vis_ext = {"v1": [["a man jumps high", "a dog runs fast"], [0.3, 0.25], [["c1"], ["c2"]]]}
    vis_sims = {"v1": [["a man jumps high", "a dog runs fast"], [0.3, 0.25], [["c1"], ["c2"]]]}
    txt_filt = {"v1": [["a man jumps", "a dog runs"], [0.3, 0.25], [["c1"], ["c2"]]]}
    sim_p6 = simulate_p6_visual_text_index_alignment_cpu(vis_ext, vis_sims, txt_filt, k=2)
    assert sim_p6["passed"] is True and sim_p6["n_clip_index_drift"] == 0


# ---------------------------------------------------------------------------
# Work Package J: Deployment Preflight & Unattended Ops Tools
# ---------------------------------------------------------------------------

def test_wp_j_deploy_ops_preflight_and_simulations(tmp_path: Path) -> None:
    env_rep = check_python_and_packages()
    assert env_rep["python_compatible"] is True
    assert env_rep["all_required_cpu_packages_present"] is True

    assets_rep = check_server_asset_manifest(_load_server_paths())
    assert set(assets_rep.keys()) == {"CORE", "P2_P3", "P6", "P7", "P9"}

    dag = _load_real_dag()
    dag_aud = audit_dag_dependencies_and_dry_run(dag)
    assert dag_aud["valid"] is True
    assert dag_aud["n_tasks"] == 249
    assert dag_aud["is_acyclic"] is True

    diff_aud = audit_version_diff_and_reuse({"a.py": "111", "b.py": "222"}, {"a.py": "111", "b.py": "333"})
    assert diff_aud["changed_files"] == ["b.py"]
    assert diff_aud["preserves_existing_runs"] is True

    # Git push retry recovers on 3rd try without force push
    retry_ok = simulate_git_push_retry_policy(lambda att: (0, "ok") if att == 3 else (1, "transient network"), max_retries=4)
    assert retry_ok["pushed"] is True and retry_ok["attempts"] == 3 and retry_ok["force_push_used"] is False

    stats_chk = check_stats_completeness(
        [{"phase": "P2", "prediction_sha256": "abc"}, {"phase": "P0", "prediction_sha256": "def"}],
        expected_p2_count=24,
    )
    assert stats_chk["p2_complete"] is False and stats_chk["integrity_clean"] is True

    wd = simulate_watchdog_fault_scenarios(tmp_path / "wd_sim")
    assert wd["all_scenarios_passed"] is True

    plan = build_safe_handover_plan(dry_run=True)
    assert plan["mode"] == "DRY_RUN_READ_ONLY"
    assert "No force push" in plan["safety_guarantees"]
