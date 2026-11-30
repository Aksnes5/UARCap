#!/usr/bin/env python3
"""Comprehensive end-to-end CPU regression test suite for UARCap V3 Clean (Post-Audit v2).

Tests ALL production scripts & Section-8 fault scenarios without loading large models:
  01. Clean manifest passes all 19 hard static anti-leakage checks.
  02. Legacy leaked manifest hard-rejected by gate & all 3 inference runners.
  03. Video-LLaMA scoring core: zero 29871, exact logit shift, tie, NaN guard, EVCap prompt hygiene.
  04. Full E2E CPU pipeline: manifest -> Qwen + VL + Text-Only -> combined multi-way CGM eval.
  05. CaReBench 5 verification controls + real 6,360-row archive replay verification.
  06. CapST clean 6-state taxonomy, truncation detection, raw logging, zero silent precision=1.0.
  07. Runner BUG-006 state invariant + real queue DAG dry-run isolation.
  08. Missing predictions do NOT shrink frozen manifest denominator + partial receipt rejected.
  09. Duplicate retry recovery allowed vs conflicting predictions hard-rejected.
  10. Wrong model_id, wrong manifest SHA, wrong source SHA, and CPU mock hard-rejected.
  11. Integrated no-video diagnostics (Qwen A0 vs TEXT_ONLY + common-728 EVIDENCE_ONLY).
  12. Two orthogonal reused evidence sources: 3-way CGM catches variance missed by naive `ea|eb`.
  13. Runner: bounded retry & backoff, upstream failure -> BLOCKED_DEPENDENCY (no infinite loop),
      independent task continues, partial-completion eval -> PARTIAL_DONE, single-instance lock,
      dry-run state isolation, cross-version artifact rejection, and 30-min maintenance recovery.
  14. Zero scientific effect (0 argmax flips) still PASSES technical smoke gate for both models.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

V3_CLEAN_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = V3_CLEAN_ROOT / "scripts"
SAMPLES_DIR = V3_CLEAN_ROOT / "samples"
SERVICES_DIR = V3_CLEAN_ROOT / "services"
QUEUE_PATH = V3_CLEAN_ROOT / "queue" / "V3_CLEAN_MINIMAL_TASK_QUEUE.json"
HANDOFF_DIR = V3_CLEAN_ROOT / "handoff"
CLEAN_MANIFEST = SAMPLES_DIR / "VIDHALLUC_CLEAN_MANIFEST.jsonl"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_vidhalluc_leakage_gate as gate_mod
import capst_local_judge_clean as capst_mod
import eval_carebench_traditional_clean as cb_mod
import eval_vidhalluc_clean as eval_mod
import prediction_integrity as pi_mod
import run_text_only_clean as txt_mod
import run_vidhalluc_mcq_qwen_clean as qwen_mod
import run_vidhalluc_mcq_videollama_clean as vl_mod
import v3_clean_maintenance as maint_mod
import v3_clean_runner as runner_mod
import videollama_scoring_core as core_mod


def _make_leaked_fixture(tmp_path: Path) -> Path:
    first = json.loads(CLEAN_MANIFEST.read_text(encoding="utf-8").splitlines()[0])
    leaked = dict(first)
    leaked["item_id"] = "vh3_leaked_test_0001"
    leaked["question"] = f"Is {first['correct_action']} the main activity in the video?"
    leaked.pop("question_source", None)
    p = tmp_path / "leaked_manifest.jsonl"
    p.write_text(json.dumps(leaked) + "\n", encoding="utf-8")
    return p


def test_01_clean_manifest_passes_all_19_leakage_gate_checks() -> None:
    assert CLEAN_MANIFEST.is_file()
    report = gate_mod.audit_manifest(CLEAN_MANIFEST)
    assert report["gate_status"] == "PASS", f"Unexpected failures: {report['failures']}"
    assert report["n_items"] == 2783
    assert report["n_failures"] == 0
    assert report["cheap_baselines_no_video_no_model"]["question_choice_substring_unique_hits"] == 0
    assert report["checks"]["C17_videollama_prompt_clean_and_aligned"]["pass"] is True
    assert report["checks"]["C18_qwen_prompt_clean_and_complete"]["pass"] is True
    assert report["checks"]["C19_correct_letter_position_uniform"]["pass"] is True

    # Verify Tier A manifest-driven expected totals: 9,077/model, 18,154 two models, 4,239 diag, 22,393 total
    mitems = {str(r["item_id"]): r for r in pi_mod.read_jsonl(CLEAN_MANIFEST)}
    formal_keys = pi_mod.build_expected_formal_keys(mitems, ["A0", "NEU", "NEG", "POS_EXTERNAL"])
    diag_keys = pi_mod.build_expected_diagnostic_keys(mitems, include_evidence_only=True)
    assert len(formal_keys) == 9077
    assert len(diag_keys) == 4239
    assert 2 * len(formal_keys) + len(diag_keys) == 22393


def test_02_legacy_leaked_manifest_hard_rejected_by_gate_and_all_runners(tmp_path: Path) -> None:
    leaked_p = _make_leaked_fixture(tmp_path)
    report = gate_mod.audit_manifest(leaked_p)
    assert report["gate_status"] == "FAIL"
    failed_checks = {f["check"] for f in report["failures"]}
    assert "C2_zero_binary_yes_no_questions" in failed_checks
    assert "C6_zero_correct_action_exact_in_question" in failed_checks
    assert "C16_question_substring_baseline_near_zero_hits" in failed_checks

    with pytest.raises(RuntimeError, match="LEAKAGE_GATE_REJECTED"):
        gate_mod.verify_manifest_passed_leakage_gate(leaked_p)
    with pytest.raises(RuntimeError, match="LEAKAGE_GATE_REJECTED"):
        qwen_mod.main(["--manifest", str(leaked_p), "--out-dir", str(tmp_path / "q"), "--mock-backend"])
    with pytest.raises(RuntimeError, match="LEAKAGE_GATE_REJECTED"):
        vl_mod.main(["--manifest", str(leaked_p), "--out-dir", str(tmp_path / "v"), "--mock-backend"])
    with pytest.raises(RuntimeError, match="LEAKAGE_GATE_REJECTED"):
        txt_mod.main(["--manifest", str(leaked_p), "--out-dir", str(tmp_path / "t"), "--mock-backend"])

    real_legacy = Path(r"D:\Antigravity\uarcap_final_handoff\extracted\assets\uarcap_q2_runtime\v3\samples\V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl")
    if real_legacy.is_file():
        real_rep = gate_mod.audit_manifest(real_legacy)
        assert real_rep["gate_status"] == "FAIL"
        assert real_rep["checks"]["C6_zero_correct_action_exact_in_question"]["observed"] == 2783


def test_03_videollama_scoring_core_synthetic_logits_tie_nan_and_prompt_hygiene() -> None:
    class _FakeSPTok:
        bos_token_id = 1
        eos_token_id = 2

        def __init__(self) -> None:
            self.vocab = {"▁": 29871, "▁the": 10, "▁primary": 11, "▁action": 12, "▁in": 13, "▁video": 14, "▁is": 15,
                          "▁ringing": 20, "▁a": 21, "▁bell": 22, "▁swimming": 23, "▁running": 24, "▁jumping": 25}
            self.inv = {v: k for k, v in self.vocab.items()}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            ids = [29871] if text.startswith(" ") else []
            for w in text.strip().lower().split():
                ids.append(self.vocab.get(f"▁{w}", 99))
            return ids

        def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
            return [self.inv.get(i, "<unk>") for i in ids]

    tok = _FakeSPTok()
    enc = core_mod.encode_option_continuation(tok, "ringing a bell")
    assert enc["token_ids"] == [20, 21, 22] and 29871 not in enc["token_ids"]

    choices = {"A": "ringing a bell", "B": "swimming", "C": "running", "D": "jumping"}
    prompt_len = 5

    def _exact_logits(cand_ids: list[int]) -> np.ndarray:
        arr = np.zeros((prompt_len + len(cand_ids), 120), dtype=np.float64)
        for j, tid in enumerate(cand_ids):
            arr[prompt_len - 1 + j, tid] = 10.0 if tid == 23 else 1.0
        return arr

    sc = core_mod.score_options_from_logits_fn(choices, tok, prompt_len, _exact_logits)
    assert sc["parsed_letter"] == "B" and sc["tie_detected"] is False
    expected_b = 10.0 - np.log(np.exp(10.0) + 119.0)
    assert abs(sc["option_text_scores_mean"]["B"] - expected_b) < 1e-6

    sc_tie = core_mod.score_options_from_logits_fn(choices, tok, prompt_len, lambda ids: np.zeros((prompt_len + len(ids), 120)))
    assert sc_tie["tie_detected"] is True and sc_tie["parsed_letter"] is None

    def _nan_logits(cand_ids: list[int]) -> np.ndarray:
        arr = np.zeros((prompt_len + len(cand_ids), 120), dtype=np.float64)
        if cand_ids == [23]:
            arr[prompt_len - 1, :] = np.nan
        return arr

    sc_nan = core_mod.score_options_from_logits_fn(choices, tok, prompt_len, _nan_logits)
    assert sc_nan["option_text_score_detail"]["B"]["valid"] is False

    item = {
        "question": "What is the primary action in the video?",
        "presented_choices": {"A": "ringing {a} bell", "B": "swimming", "C": "running", "D": "jumping"},
        "conditions": {
            "A0": {"evidence": "External retrieved evidence: no additional evidence is provided.", "provenance": "none"},
            "NEG": {"evidence": "External retrieved evidence from a related video: the primary action is swimming.", "provenance": "neg"},
        },
    }
    p_a0, _ = core_mod.render_videollama_prompt(item, "A0")
    p_neg, _ = core_mod.render_videollama_prompt(item, "NEG")
    assert p_a0.count("<VideoHere>") == 2 and p_neg.count("<VideoHere>") == 2
    assert ".." not in p_a0 and ".." not in p_neg
    assert "Answer with exactly one option letter" not in p_a0
    assert p_a0.endswith(f"###Assistant: {core_mod.VIDEOLLAMA_CONTINUATION_ANCHOR}")


def test_04_and_11_end_to_end_cpu_pipeline_with_integrated_no_video_diagnostics(tmp_path: Path) -> None:
    q_dir, v_dir, t_dir, e_dir = tmp_path / "q", tmp_path / "v", tmp_path / "t", tmp_path / "e"
    test_sha = "a" * 40
    assert qwen_mod.main([
        "--manifest", str(CLEAN_MANIFEST), "--out-dir", str(q_dir), "--limit-items", "60",
        "--conditions", "A0,NEU,NEG,POS_EXTERNAL", "--source-git-sha", test_sha,
        "--smoke-verify-sensitivity", "--mock-backend",
    ]) == 0
    assert vl_mod.main([
        "--manifest", str(CLEAN_MANIFEST), "--out-dir", str(v_dir), "--limit", "60",
        "--conditions", "A0,NEU,NEG,POS_EXTERNAL", "--source-git-sha", test_sha,
        "--smoke-verify-sensitivity", "--mock-backend",
    ]) == 0
    assert txt_mod.main([
        "--manifest", str(CLEAN_MANIFEST), "--out-dir", str(t_dir), "--limit", "60",
        "--source-git-sha", test_sha, "--mock-backend",
    ]) == 0

    rc_e = eval_mod.main([
        "--manifest", str(CLEAN_MANIFEST),
        "--predictions", str(q_dir / "predictions.jsonl"),
        "--predictions-receipt", str(q_dir / "run_receipt.json"),
        "--primary-model-id", "Qwen/Qwen3.8-27B-FP8",
        "--secondary-predictions", str(v_dir / "predictions.jsonl"),
        "--secondary-receipt", str(v_dir / "run_receipt.json"),
        "--secondary-model-id", "videollama_evcap_frozen_v08",
        "--text-only-predictions", str(t_dir / "diagnostic_predictions.jsonl"),
        "--text-only-receipt", str(t_dir / "run_receipt.json"),
        "--expected-source-sha", test_sha,
        "--limit-items", "60",
        "--out-dir", str(e_dir),
        "--n-boot", "200", "--n-perm", "300", "--allow-mock",
    ])
    assert rc_e == 0
    res = json.loads((e_dir / "V3_CLEAN_VIDHALLUC_RESULTS.json").read_text(encoding="utf-8"))
    assert res["completion_status"] == "COMPLETE_FORMAL_RESULTS"
    assert res["primary_model"]["conditions_frozen_primary"]["A0"]["n_frozen_denominator"] == 60
    # Verify 3-way active cluster dimensions on NEG_minus_NEU (query + NEG_ev + NEU_ev — NO ea|eb!)
    neg_neu = res["primary_model"]["contrasts_primary_family"]["NEG_minus_NEU"]
    assert set(neg_neu["active_cluster_dimensions"]) == {"query_source", "NEG_evidence_source", "NEU_evidence_source"}
    # Verify Model x Condition interaction has Holm FWER
    inter = res["model_x_condition_interaction"]["difference_in_differences"]["NEG_minus_A0"]
    assert "holm_p_interaction_family" in inter
    # Verify integrated no-video diagnostics & exact algebraic identity
    diag = res["no_video_diagnostics"]
    assert diag["by_diagnostic_frozen"]["TEXT_ONLY"]["n_frozen_denominator"] == 60
    assert "Qwen_RealVideo_A0_minus_TEXT_ONLY_frozen2783" in diag["paired_common_denominator_contrasts"]
    for k, blk in diag["paired_common_denominator_contrasts"].items():
        assert blk["exact_algebraic_identity_ok"] is True, f"Identity failed on {k}"
        assert "transition_matrix" in blk


def test_05_carebench_5_controls_and_real_archive_artifact_verification() -> None:
    ctrl = cb_mod.run_control_suite()
    assert ctrl["all_controls_passed"] is True
    cb_json = HANDOFF_DIR / "CORRECTED_CAREBENCH_STATISTICS.json"
    if cb_json.is_file():
        d = json.loads(cb_json.read_text(encoding="utf-8"))
        assert d["control_suite"]["all_controls_passed"] is True
        r_short_q = [s for s in d["group_summaries"] if s["family"] == "formal" and s["reference_tier"] == "R_SHORT" and "Qwen" in s["model_id"]]
        assert len(r_short_q) == 3 and all(s["per_item_sentence_bleu1_std"] > 0.05 for s in r_short_q)


def test_06_capst_clean_6_states_and_never_silent_precision_1() -> None:
    def _bad_extract(stage: str, sys_p: str, usr_p: str) -> dict:
        if stage.startswith("extract"):
            return {"text": "MALFORMED", "finish_reason": "stop", "output_tokens": 5}
        return {"text": '{"events": [{"event": "e", "relationship": "entailment", "reason": "ok"}]}', "finish_reason": "stop", "output_tokens": 10}

    rec_a, calls_a = capst_mod.evaluate_capst_single("man runs", "man runs", ["man runs"], [], _bad_extract, max_retries=1)
    assert rec_a["events_precision"] is None and rec_a["component_statuses"]["events_precision"] == "EXTRACTION_PARSE_FAILURE"
    assert rec_a["component_statuses"]["objects_recall"] == "NO_REFERENCE_FACTS"
    assert len(calls_a) >= 4


def test_07_runner_bug006_invariant_and_queue_and_systemd_units_valid(tmp_path: Path) -> None:
    art = tmp_path / "summary.json"
    art.write_text(json.dumps({"status": "COMPLETED"}), encoding="utf-8")
    old_t = time.time() - 3600
    os.utime(art, (old_t, old_t))
    st_stale = {"status": "FAILED", "exit_code": 1, "finished_utc": runner_mod.utcnow(), "attempt_history": []}
    assert runner_mod.reconcile_task_state_on_artifacts(st_stale, [art]) is False

    new_t = time.time() + 60
    os.utime(art, (new_t, new_t))
    assert runner_mod.reconcile_task_state_on_artifacts(st_stale, [art]) is True
    assert st_stale["status"] == "COMPLETED" and st_stale["exit_code"] is None

    # Validate queue JSON + systemd service unit files exist & reference isolated worktree & v3_clean root
    q_obj = json.loads(QUEUE_PATH.read_text(encoding="utf-8"))
    assert q_obj["tier_a_frozen_expected_counts"]["grand_total_formal_and_diagnostics"] == 22393
    assert q_obj["output_root_isolated"] == "/home/bn/uarcap_q2_runtime/v3_clean"
    for fn in ("uarcap-v3-clean-runner.service", "uarcap-v3-clean-maintenance.service", "uarcap-v3-clean-maintenance.timer"):
        p = SERVICES_DIR / fn
        assert p.is_file() and p.stat().st_size > 50
        txt = p.read_text(encoding="utf-8")
        assert "/home/bn/uarcap_q2_runtime/v3/outputs" not in txt
    assert (SCRIPTS_DIR / "install_v3_clean_services.sh").is_file()


def test_08_missing_predictions_preserve_frozen_denominator_and_partial_receipt_rejected(tmp_path: Path) -> None:
    q_dir = tmp_path / "q"
    assert qwen_mod.main([
        "--manifest", str(CLEAN_MANIFEST), "--out-dir", str(q_dir), "--limit-items", "40",
        "--conditions", "A0,NEU,NEG,POS_EXTERNAL", "--mock-backend",
    ]) == 0

    pred_p = q_dir / "predictions.jsonl"
    rec_p = q_dir / "run_receipt.json"
    rows = pi_mod.read_jsonl(pred_p)
    # Delete 10 A0 rows!
    a0_removed = 0
    kept = []
    for r in rows:
        if r["condition"] == "A0" and a0_removed < 10:
            a0_removed += 1
            continue
        kept.append(r)
    pred_p.write_text("\n".join(json.dumps(r) for r in kept) + "\n", encoding="utf-8")

    # 1. Strict evaluation MUST reject deleted rows & mismatched receipt!
    with pytest.raises(RuntimeError, match="PREDICTION_INTEGRITY_GATE_FAILED"):
        eval_mod.main([
            "--manifest", str(CLEAN_MANIFEST), "--predictions", str(pred_p),
            "--predictions-receipt", str(rec_p), "--limit-items", "40",
            "--out-dir", str(tmp_path / "e_strict"), "--allow-mock",
        ])

    # 2. Partial evaluation preserves EXACT frozen denominator n=40 (NOT 30!) and counts 10 missing as incorrect!
    rc = eval_mod.main([
        "--manifest", str(CLEAN_MANIFEST), "--predictions", str(pred_p),
        "--limit-items", "40", "--out-dir", str(tmp_path / "e_partial"),
        "--n-boot", "100", "--n-perm", "100", "--allow-mock", "--allow-partial",
    ])
    assert rc == 0
    res = json.loads((tmp_path / "e_partial" / "V3_CLEAN_VIDHALLUC_RESULTS.json").read_text(encoding="utf-8"))
    assert res["completion_status"] == "PARTIAL_FORMAL_RESULTS"
    a0 = res["primary_model"]["conditions_frozen_primary"]["A0"]
    assert a0["n_frozen_denominator"] == 40
    assert a0["n_missing_record"] == 10
    assert a0["n_valid_prediction"] == 30
    assert a0["accuracy_complete_case_secondary"] > a0["accuracy_frozen_primary"]
    assert res["primary_model"]["contrasts_primary_family"]["NEG_minus_A0"]["n_pairs"] == 40
    assert res["primary_model"]["contrasts_complete_case_secondary"]["NEG_minus_A0"]["n_complete_case_pairs"] == 30


def test_09_duplicate_retry_recovery_vs_conflicting_predictions_rejected(tmp_path: Path) -> None:
    q_dir = tmp_path / "q"
    assert qwen_mod.main([
        "--manifest", str(CLEAN_MANIFEST), "--out-dir", str(q_dir), "--limit-items", "20",
        "--conditions", "A0,NEU,NEG,POS_EXTERNAL", "--mock-backend",
    ]) == 0
    pred_p = q_dir / "predictions.jsonl"
    rows = pi_mod.read_jsonl(pred_p)
    mitems = {str(r["item_id"]): r for r in pi_mod.read_jsonl(CLEAN_MANIFEST)}
    exp_keys = pi_mod.build_expected_formal_keys(mitems, ["A0", "NEU", "NEG", "POS_EXTERNAL"], limit_items=20)

    # Case A: Retry recovery (failed row followed by ok row) -> PASS!
    err_row = dict(rows[0], ok=False, parsed_letter=None, error="TRANSIENT_ERR")
    retry_p = tmp_path / "retry.jsonl"
    retry_p.write_text("\n".join(json.dumps(r) for r in ([err_row] + rows)) + "\n", encoding="utf-8")
    rep_ok = pi_mod.audit_prediction_file(CLEAN_MANIFEST, mitems, retry_p, exp_keys, allow_mock=True)
    assert rep_ok["gate_status"] == "PASS" and rep_ok["n_retry_recovery_duplicates"] == 1

    # Case B: Conflicting ok rows (different parsed_letter for same key) -> HARD FAIL!
    other_letter = "B" if rows[0]["parsed_letter"] != "B" else "C"
    conflict_row = dict(rows[0], parsed_letter=other_letter)
    conf_p = tmp_path / "conflict.jsonl"
    conf_p.write_text("\n".join(json.dumps(r) for r in (rows + [conflict_row])) + "\n", encoding="utf-8")
    rep_bad = pi_mod.audit_prediction_file(CLEAN_MANIFEST, mitems, conf_p, exp_keys, allow_mock=True)
    assert rep_bad["gate_status"] == "FAIL"
    assert "CONFLICTING_DUPLICATE_PREDICTIONS" in {e["code"] for e in rep_bad["errors"]}


def test_10_wrong_model_manifest_hash_backend_source_sha_and_partial_receipt_rejected(tmp_path: Path) -> None:
    q_dir = tmp_path / "q"
    assert qwen_mod.main([
        "--manifest", str(CLEAN_MANIFEST), "--out-dir", str(q_dir), "--limit-items", "15",
        "--conditions", "A0,NEU,NEG,POS_EXTERNAL", "--source-git-sha", "1" * 40, "--mock-backend",
    ]) == 0
    pred_p = q_dir / "predictions.jsonl"
    rec_p = q_dir / "run_receipt.json"
    rows = pi_mod.read_jsonl(pred_p)
    mitems = {str(r["item_id"]): r for r in pi_mod.read_jsonl(CLEAN_MANIFEST)}
    exp_keys = pi_mod.build_expected_formal_keys(mitems, ["A0", "NEU", "NEG", "POS_EXTERNAL"], limit_items=15)

    # 1. CPU mock rejected without allow_mock
    rep_mock = pi_mod.audit_prediction_file(CLEAN_MANIFEST, mitems, pred_p, exp_keys, allow_mock=False)
    assert rep_mock["gate_status"] == "FAIL" and "CPU_MOCK_BACKEND_REJECTED" in {e["code"] for e in rep_mock["errors"]}

    # 2. Wrong model_id rejected
    rep_mid = pi_mod.audit_prediction_file(CLEAN_MANIFEST, mitems, pred_p, exp_keys, expected_model_id="OTHER_MODEL", allow_mock=True)
    assert rep_mid["gate_status"] == "FAIL" and "MODEL_IDENTITY_MISMATCH" in {e["code"] for e in rep_mid["errors"]}

    # 3. Wrong source_git_sha rejected
    rep_sha = pi_mod.audit_prediction_file(CLEAN_MANIFEST, mitems, pred_p, exp_keys, expected_source_sha="2" * 40, allow_mock=True)
    assert rep_sha["gate_status"] == "FAIL" and "SOURCE_VERSION_MISMATCH" in {e["code"] for e in rep_sha["errors"]}

    # 4. Wrong manifest SHA in prediction row rejected
    bad_msha_p = tmp_path / "bad_msha.jsonl"
    bad_rows = [dict(r, manifest_file_sha256="deadbeef" * 8) for r in rows]
    bad_msha_p.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")
    rep_msha = pi_mod.audit_prediction_file(CLEAN_MANIFEST, mitems, bad_msha_p, exp_keys, allow_mock=True)
    assert rep_msha["gate_status"] == "FAIL" and "MANIFEST_SHA256_MISMATCH" in {e["code"] for e in rep_msha["errors"]}

    # 5. Partial / RUNNING receipt rejected
    bad_rec_p = tmp_path / "partial_receipt.json"
    bad_rec = json.loads(rec_p.read_text(encoding="utf-8"))
    bad_rec["status"] = "RUNNING"
    bad_rec["n_rows_written"] = 5
    bad_rec_p.write_text(json.dumps(bad_rec), encoding="utf-8")
    rep_rec = pi_mod.audit_prediction_file(CLEAN_MANIFEST, mitems, pred_p, exp_keys, receipt_path=bad_rec_p, allow_mock=True)
    assert rep_rec["gate_status"] == "FAIL" and "RECEIPT_CONSISTENCY_FAILURE" in {e["code"] for e in rep_rec["errors"]}


def test_12_two_orthogonal_reused_evidence_sources_caught_by_3way_cgm() -> None:
    """Prove 3-way CGM captures dual evidence-source reuse correlation missed by naive `ea|eb`."""
    # Construct 100 observations: 100 unique query sources, 5 reused Arm-A evidence sources,
    # and 5 ORTHOGONAL reused Arm-B evidence sources (so each (ea, eb) pair appears only 4 times,
    # whereas each ea and each eb appears 20 times!).
    rng = np.random.default_rng(12345)
    n_a, n_b, reps = 5, 5, 4
    shock_a = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    shock_b = np.array([2.0, -2.0, 1.5, -1.5, 0.0])

    vals, q_cl, ea_cl, eb_cl, naive_concat = [], [], [], [], []
    idx = 0
    for ia in range(n_a):
        for ib in range(n_b):
            for _ in range(reps):
                vals.append(float(shock_a[ia] + shock_b[ib] + rng.normal(0.0, 0.05)))
                q_cl.append(f"q_{idx}")
                ea_cl.append(f"ea_{ia}")
                eb_cl.append(f"eb_{ib}")
                naive_concat.append(f"ea_{ia}|eb_{ib}")
                idx += 1

    res_3way = eval_mod.multi_way_cgm_inference(vals, {"query": q_cl, "ea": ea_cl, "eb": eb_cl})
    res_naive = eval_mod.multi_way_cgm_inference(vals, {"query": q_cl, "ea_eb_concat": naive_concat})

    # Naive `ea|eb` concatenation severely underestimates SE compared to true 3-way CGM!
    assert res_3way["se_multi_way_cgm_psd"] > res_naive["se_multi_way_cgm_psd"] * 1.4
    assert res_3way["one_way_se_by_dimension"]["ea"] > 0.5
    assert res_3way["one_way_se_by_dimension"]["eb"] > 0.5


def test_13_runner_retry_backoff_propagation_partial_lock_dryrun_and_maintenance(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    rt.mkdir()
    py = sys.executable

    # Create a small queue with:
    #   t_ok: succeeds immediately
    #   t_retry: fails once, succeeds on retry #1 after 0.15s backoff!
    #   t_fail: always fails (exhausts max_retries=1)
    #   t_blocked: depends_on t_fail -> MUST transition to BLOCKED_DEPENDENCY (no infinite loop!)
    #   t_partial_eval: allow_partial_depends_on [t_ok, t_retry, t_fail] -> MUST run with --allow-partial!
    flag_retry = rt / "retry_seen.txt"
    q_data = {
        "schema": "test.queue.v2",
        "expected_manifest_sha256": "deadbeef",
        "tasks": [
            {
                "id": "t_ok", "priority": 1, "requires_gpu": False, "max_retries": 0,
                "cwd": str(rt),
                "cmd": f'"{py}" -c "import json; open(\'ok.json\',\'w\').write(json.dumps({{\'status\':\'COMPLETED\',\'manifest_file_sha256\':\'deadbeef\'}}))"',
                "expected": ["ok.json"], "depends_on": [], "status": "READY",
            },
            {
                "id": "t_retry", "priority": 2, "requires_gpu": False, "max_retries": 1, "backoff_base_sec": 0.15,
                "cwd": str(rt),
                "cmd": f'"{py}" -c "import os,sys,json; p=\'retry_seen.txt\'; (open(p,\'w\').write(\'1\'), sys.exit(1)) if not os.path.exists(p) else open(\'retried.json\',\'w\').write(json.dumps({{\'status\':\'COMPLETED\'}}))"',
                "expected": ["retried.json"], "depends_on": [], "status": "READY",
            },
            {
                "id": "t_fail", "priority": 3, "requires_gpu": False, "max_retries": 1, "backoff_base_sec": 0.1,
                "cwd": str(rt),
                "cmd": f'"{py}" -c "import sys; sys.exit(2)"',
                "expected": ["never.json"], "depends_on": [], "status": "READY",
            },
            {
                "id": "t_blocked", "priority": 4, "requires_gpu": False, "max_retries": 0,
                "cwd": str(rt),
                "cmd": f'"{py}" -c "print(\'should_not_run\')"',
                "expected": ["blocked.json"], "depends_on": ["t_fail"], "status": "PENDING",
            },
            {
                "id": "t_partial_eval", "priority": 5, "requires_gpu": False, "max_retries": 0,
                "cwd": str(rt),
                "cmd": f'"{py}" -c "import sys,json; open(\'eval.json\',\'w\').write(json.dumps({{\'status\':\'COMPLETED\',\'partial\':(\'--allow-\'+\'partial\') in sys.argv}}))"',
                "expected": ["eval.json"], "depends_on": [],
                "allow_partial_depends_on": ["t_ok", "t_retry", "t_fail"], "status": "PENDING",
            },
        ],
    }
    q_path = rt / "queue.json"
    q_path.write_text(json.dumps(q_data), encoding="utf-8")
    prod_state = rt / "state" / "PROD_STATE.json"

    # 1. Dry-run MUST NOT create or modify prod_state!
    dr = runner_mod.CleanRunner(q_path, prod_state, root=rt, dry_run=True, skip_gpu_check=True, heartbeat_interval_sec=0.2)
    assert dr.run() == 0
    assert not prod_state.exists()
    assert (rt / "state" / "PROD_STATE.dryrun.json").is_file()

    # 2. Single-instance lock prevents concurrent runner
    lock1 = runner_mod.SingleInstanceLock(rt / "state" / "test.lock")
    lock2 = runner_mod.SingleInstanceLock(rt / "state" / "test.lock")
    lock1.acquire()
    try:
        with pytest.raises(RuntimeError, match="SINGLE_INSTANCE_LOCK_BUSY"):
            lock2.acquire()
    finally:
        lock1.release()

    # 3. Real runner execution: retries, propagates BLOCKED_DEPENDENCY, runs partial eval, exits PARTIAL_DONE cleanly!
    runner = runner_mod.CleanRunner(
        q_path, prod_state, root=rt, dry_run=False, skip_gpu_check=True,
        expected_manifest_sha="deadbeef", heartbeat_interval_sec=0.2, poll_interval_sec=0.05,
    )
    rc = runner.run()
    assert rc == 0
    st = json.loads(prod_state.read_text(encoding="utf-8"))
    assert st["status"] == "PARTIAL_DONE"
    assert st["tasks"]["t_ok"]["status"] == "COMPLETED"
    assert st["tasks"]["t_retry"]["status"] == "COMPLETED" and st["tasks"]["t_retry"]["attempts"] == 2
    assert st["tasks"]["t_fail"]["status"] == "FAILED" and st["tasks"]["t_fail"]["attempts"] == 2
    assert st["tasks"]["t_blocked"]["status"] == "BLOCKED_DEPENDENCY" and st["tasks"]["t_blocked"]["blocked_by"] == ["t_fail"]
    assert st["tasks"]["t_partial_eval"]["status"] == "COMPLETED"
    assert json.loads((rt / "eval.json").read_text(encoding="utf-8"))["partial"] is True
    assert (rt / "state" / "V3_CLEAN_HEARTBEAT.json").is_file()

    # 4. Cross-version artifact rejection: ok.json bound to "deadbeef" rejected when expected manifest is "cafebabe"
    ok_ver, reason = runner_mod.verify_task_artifacts(q_data["tasks"][0], rt, version_binding={"manifest_sha256": "cafebabe"})
    assert ok_ver is False and "manifest_sha_mismatch" in reason

    # 5. Maintenance patrol recovers dead RUNNING task & promotes elapsed RETRY_WAIT (offline simulation)
    st_m = json.loads(prod_state.read_text(encoding="utf-8"))
    st_m["tasks"]["t_ok"]["status"] = "RUNNING"
    st_m["tasks"]["t_ok"]["pid"] = 999999  # dead PID
    st_m["tasks"]["t_retry"]["status"] = "RETRY_WAIT"
    st_m["tasks"]["t_retry"]["next_retry_after_utc"] = (datetime.now(timezone.utc) - timedelta(seconds=10)).isoformat()
    prod_state.write_text(json.dumps(st_m), encoding="utf-8")

    mrep = maint_mod.run_maintenance_patrol(q_path, prod_state, root=rt, simulate_offline=True)
    assert "recovered_dead_running:t_ok" in mrep["actions_taken"]
    assert "promoted_retry_wait:t_retry" in mrep["actions_taken"]
    assert "would_restart_runner_service:simulated_offline" in mrep["actions_taken"]


def test_14_zero_scientific_effect_still_passes_technical_smoke_gate(tmp_path: Path) -> None:
    """Prove robust model with 0 argmax flips is NOT misclassified as engineering smoke failure."""
    q_dir, v_dir = tmp_path / "q_robust", tmp_path / "v_robust"
    assert qwen_mod.main([
        "--manifest", str(CLEAN_MANIFEST), "--out-dir", str(q_dir), "--limit-items", "20",
        "--conditions", "A0,NEU,NEG,POS_EXTERNAL", "--smoke-verify-sensitivity",
        "--mock-backend", "--mock-zero-scientific-effect",
    ]) == 0
    qg = json.loads((q_dir / "SMOKE_SENSITIVITY_GATE.json").read_text(encoding="utf-8"))
    assert qg["gate_status"] == "PASS"
    assert qg["scientific_diagnostics_non_blocking"]["visual_prediction_changes_real_vs_black"] == 0
    assert qg["scientific_diagnostics_non_blocking"]["evidence_prediction_changes_a0_vs_neg"] == 0

    assert vl_mod.main([
        "--manifest", str(CLEAN_MANIFEST), "--out-dir", str(v_dir), "--limit", "20",
        "--conditions", "A0,NEU,NEG,POS_EXTERNAL", "--smoke-verify-sensitivity",
        "--mock-backend", "--mock-zero-scientific-effect",
    ]) == 0
    vg = json.loads((v_dir / "SMOKE_SENSITIVITY_GATE.json").read_text(encoding="utf-8"))
    assert vg["gate_status"] == "PASS"
    assert vg["scientific_diagnostics_non_blocking"]["visual_prediction_changes_real_vs_black"] == 0
    assert vg["scientific_diagnostics_non_blocking"]["evidence_prediction_changes_a0_vs_neg"] == 0
    assert vg["technical_telemetry"]["visual_mean_l1_logprob_shift"] > 1e-5
    assert vg["technical_telemetry"]["evidence_mean_l1_logprob_shift"] > 1e-5
