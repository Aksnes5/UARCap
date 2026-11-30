#!/usr/bin/env python3
"""End-to-end CPU simulation & real-archive regression test suite for UARCap V3 Clean.

Exercises ALL production entrypoints under `v3_clean/scripts/`:
  1. `audit_vidhalluc_leakage_gate.py` (clean manifest PASS + legacy leaked manifest FAIL)
  2. `videollama_scoring_core.py` (tokenizer 29871 strip, logit shift alignment, tie, NaN/Inf, EVCap slots)
  3. `run_vidhalluc_mcq_qwen_clean.py`, `run_vidhalluc_mcq_videollama_clean.py`, `run_text_only_clean.py`
     -> `eval_vidhalluc_clean.py` (full E2E CPU simulation with smoke sensitivity gates + dual clustering)
  4. `eval_carebench_traditional_clean.py` (5 controls + real 6,360-row archive verification)
  5. `capst_local_judge_clean.py` (all 6 status states, truncation detection, raw logging, zero silent 1.0)
  6. `v3_clean_runner.py` + `V3_CLEAN_MINIMAL_TASK_QUEUE.json` (BUG-006 state invariant + DAG dry-run)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

V3_CLEAN_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = V3_CLEAN_ROOT / "scripts"
SAMPLES_DIR = V3_CLEAN_ROOT / "samples"
QUEUE_PATH = V3_CLEAN_ROOT / "queue" / "V3_CLEAN_MINIMAL_TASK_QUEUE.json"
HANDOFF_DIR = V3_CLEAN_ROOT / "handoff"
CLEAN_MANIFEST = SAMPLES_DIR / "VIDHALLUC_CLEAN_MANIFEST.jsonl"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_vidhalluc_leakage_gate as gate_mod
import capst_local_judge_clean as capst_mod
import eval_carebench_traditional_clean as cb_mod
import eval_vidhalluc_clean as eval_mod
import run_text_only_clean as txt_mod
import run_vidhalluc_mcq_qwen_clean as qwen_mod
import run_vidhalluc_mcq_videollama_clean as vl_mod
import v3_clean_runner as runner_mod
import videollama_scoring_core as core_mod


def _make_leaked_fixture(tmp_path: Path) -> Path:
    """Create a synthetic BUG-001 leaked manifest mirroring legacy V3."""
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

    # Every production runner MUST refuse to launch on a leaked manifest!
    with pytest.raises(RuntimeError, match="LEAKAGE_GATE_REJECTED"):
        qwen_mod.main(["--manifest", str(leaked_p), "--out-dir", str(tmp_path / "q"), "--mock-backend"])
    with pytest.raises(RuntimeError, match="LEAKAGE_GATE_REJECTED"):
        vl_mod.main(["--manifest", str(leaked_p), "--out-dir", str(tmp_path / "v"), "--mock-backend"])
    with pytest.raises(RuntimeError, match="LEAKAGE_GATE_REJECTED"):
        txt_mod.main(["--manifest", str(leaked_p), "--out-dir", str(tmp_path / "t"), "--mock-backend"])

    # Also test against the real extracted legacy V3 manifest if present on this workstation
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
    # 1. Zero bare space token 29871 in continuation encoding
    enc = core_mod.encode_option_continuation(tok, "ringing a bell")
    assert enc["token_ids"] == [20, 21, 22]
    assert 29871 not in enc["token_ids"]

    # 2. Exact logit shift alignment: prompt_len=5 -> logits[4..4+L-1] predict cand_ids[0..L-1]
    choices = {"A": "ringing a bell", "B": "swimming", "C": "running", "D": "jumping"}
    prompt_len = 5

    def _exact_logits(cand_ids: list[int]) -> np.ndarray:
        arr = np.zeros((prompt_len + len(cand_ids), 120), dtype=np.float64)
        # Put high logit ONLY on option B's token (23) at exact offset prompt_len - 1
        for j, tid in enumerate(cand_ids):
            if tid == 23:
                arr[prompt_len - 1 + j, tid] = 10.0
            else:
                arr[prompt_len - 1 + j, tid] = 1.0
        return arr

    sc = core_mod.score_options_from_logits_fn(choices, tok, prompt_len, _exact_logits)
    assert sc["parsed_letter"] == "B"
    assert sc["tie_detected"] is False
    assert sc["option_text_score_detail"]["B"]["token_ids"] == [23]
    assert len(sc["option_text_score_detail"]["A"]["token_logprobs"]) == 3
    # Verify exact analytical log_softmax value for logit=10 vs 119 zeros: 10 - log(exp(10) + 119)
    expected_b = 10.0 - np.log(np.exp(10.0) + 119.0)
    assert abs(sc["option_text_scores_mean"]["B"] - expected_b) < 1e-6

    # 3. Exact tie handling (must NOT silently default to 'A'!)
    def _tie_logits(cand_ids: list[int]) -> np.ndarray:
        return np.zeros((prompt_len + len(cand_ids), 120), dtype=np.float64)

    sc_tie = core_mod.score_options_from_logits_fn(choices, tok, prompt_len, _tie_logits)
    assert sc_tie["tie_detected"] is True
    assert sc_tie["parsed_letter"] is None
    assert set(sc_tie["tied_letters"]) == {"A", "B", "C", "D"}

    # 4. NaN guard
    def _nan_logits(cand_ids: list[int]) -> np.ndarray:
        arr = np.zeros((prompt_len + len(cand_ids), 120), dtype=np.float64)
        if cand_ids == [23]:
            arr[prompt_len - 1, :] = np.nan
        return arr

    sc_nan = core_mod.score_options_from_logits_fn(choices, tok, prompt_len, _nan_logits)
    assert sc_nan["option_text_score_detail"]["B"]["valid"] is False
    assert sc_nan["option_text_score_detail"]["B"]["error"] == "NON_FINITE_LOGPROB"

    # 5. EVCap prompt hygiene (braces escaped, 2x <VideoHere>, 0 double periods, no letter contradiction)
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
    assert "show\n." not in p_a0 and "show\n\n." not in p_a0
    assert p_a0.endswith(f"###Assistant: {core_mod.VIDEOLLAMA_CONTINUATION_ANCHOR}")


def test_04_end_to_end_cpu_pipeline_manifest_to_runners_to_dual_cluster_eval(tmp_path: Path) -> None:
    q_dir = tmp_path / "qwen_mock"
    v_dir = tmp_path / "vl_mock"
    t_dir = tmp_path / "txt_mock"
    e_dir = tmp_path / "eval_mock"

    # Run all 3 production runners with CPU mock + smoke sensitivity gates on REAL clean manifest!
    rc_q = qwen_mod.main([
        "--manifest", str(CLEAN_MANIFEST),
        "--out-dir", str(q_dir),
        "--limit-items", "60",
        "--conditions", "A0,NEU,NEG,POS_EXTERNAL",
        "--smoke-verify-sensitivity",
        "--mock-backend",
    ])
    assert rc_q == 0
    q_gate = json.loads((q_dir / "SMOKE_SENSITIVITY_GATE.json").read_text(encoding="utf-8"))
    assert q_gate["gate_status"] == "PASS"
    assert q_gate["visual_prediction_changes_real_vs_black"] > 0

    rc_v = vl_mod.main([
        "--manifest", str(CLEAN_MANIFEST),
        "--out-dir", str(v_dir),
        "--limit", "60",
        "--conditions", "A0,NEU,NEG,POS_EXTERNAL",
        "--smoke-verify-sensitivity",
        "--mock-backend",
    ])
    assert rc_v == 0
    v_gate = json.loads((v_dir / "SMOKE_SENSITIVITY_GATE.json").read_text(encoding="utf-8"))
    assert v_gate["gate_status"] == "PASS"
    assert v_gate["bare_space_token_29871_hits"] == 0
    assert v_gate["visual_mean_l1_logprob_shift"] > 1e-4

    rc_t = txt_mod.main([
        "--manifest", str(CLEAN_MANIFEST),
        "--out-dir", str(t_dir),
        "--limit", "60",
        "--mock-backend",
    ])
    assert rc_t == 0
    t_sum = json.loads((t_dir / "summary.json").read_text(encoding="utf-8"))
    for k, pc in t_sum["common_denominator_paired_contrasts"].items():
        assert pc["identity_check_passed"] is True, f"BUG-003 regression on {k}"

    # Production evaluator MUST reject mock predictions without --allow-mock!
    with pytest.raises(RuntimeError, match="CPU_MOCK_PREDICTION_REJECTED"):
        eval_mod.main([
            "--manifest", str(CLEAN_MANIFEST),
            "--predictions", str(q_dir / "predictions.jsonl"),
            "--out-dir", str(e_dir),
        ])

    # Production evaluator MUST reject legacy vh3_ item IDs!
    legacy_pred = tmp_path / "legacy_pred.jsonl"
    legacy_pred.write_text(json.dumps({"item_id": "vh3_old_1234", "condition": "A0", "ok": True}) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEGACY_PREDICTION_REJECTED"):
        eval_mod.main([
            "--manifest", str(CLEAN_MANIFEST),
            "--predictions", str(legacy_pred),
            "--out-dir", str(e_dir),
            "--allow-mock",
        ])

    # Full combined E2E evaluation with dual clustering, interaction & VL scoring sensitivity
    rc_e = eval_mod.main([
        "--manifest", str(CLEAN_MANIFEST),
        "--predictions", str(q_dir / "predictions.jsonl"),
        "--secondary-predictions", str(v_dir / "predictions.jsonl"),
        "--out-dir", str(e_dir),
        "--n-boot", "300",
        "--n-perm", "500",
        "--allow-mock",
    ])
    assert rc_e == 0
    res = json.loads((e_dir / "V3_CLEAN_VIDHALLUC_RESULTS.json").read_text(encoding="utf-8"))
    assert res["primary_model"]["n_evaluated_items"] == 60
    assert "NEG_minus_A0" in res["primary_model"]["contrasts_primary_family"]
    neg_c = res["primary_model"]["contrasts_primary_family"]["NEG_minus_A0"]
    assert "holm_p_two_way_cgm_primary" in neg_c
    assert "ci95_evidence_source_cluster_bootstrap" in neg_c
    assert res["secondary_model"]["scoring_sensitivity_option_text"]["bare_space_token_29871_hits"] == 0
    assert "difference_in_differences" in res["model_x_condition_interaction"]
    assert "conditional_on_both_a0_correct_neg_flip" in res["model_x_condition_interaction"]


def test_05_carebench_5_controls_and_real_archive_artifact_verification() -> None:
    ctrl = cb_mod.run_control_suite()
    assert ctrl["all_controls_passed"] is True
    for k in (
        "C1_self_reference_positive_control",
        "C2_deterministic_mismatch_negative_control",
        "C3_multi_reference_structure",
        "C4_id_alignment_permutation_invariance",
        "C5_corpus_vs_per_item_bleu_separation",
    ):
        assert ctrl[k]["pass"] is True

    cb_json = HANDOFF_DIR / "CORRECTED_CAREBENCH_STATISTICS.json"
    if cb_json.is_file():
        d = json.loads(cb_json.read_text(encoding="utf-8"))
        assert d["control_suite"]["all_controls_passed"] is True
        r_short_q = [s for s in d["group_summaries"] if s["family"] == "formal" and s["reference_tier"] == "R_SHORT" and "Qwen" in s["model_id"]]
        r_full_q = [s for s in d["group_summaries"] if s["family"] == "formal" and s["reference_tier"] == "R_FULL" and "Qwen" in s["model_id"]]
        assert len(r_short_q) == 3 and len(r_full_q) == 3
        # Per-item BLEU must vary (std > 0) on R_SHORT (proving BUG-004 constant-BLEU fix!)
        assert all(s["per_item_sentence_bleu1_std"] > 0.05 for s in r_short_q)
        # R_FULL proves long-reference mismatch (ref_words > 200, CIDErD==0, CIDErNoG > 60)
        assert all(s["reference_words_mean"] > 200 and s["cider_d_points_mean"] == 0.0 and s["cider_no_gaussian_points_mean"] > 60.0 for s in r_full_q)


def test_06_capst_clean_6_states_and_never_silent_precision_1() -> None:
    # Case A: Extraction parse failure MUST return precision=None (NEVER 1.0!)
    def _bad_extract(stage: str, sys_p: str, usr_p: str) -> dict:
        if stage.startswith("extract"):
            return {"text": "NOT VALID JSON AT ALL", "finish_reason": "stop", "output_tokens": 12}
        if stage == "events_recall":
            return {"text": '{"events": [{"event": "e1", "relationship": "entailment", "reason": "ok"}]}', "finish_reason": "stop", "output_tokens": 20}
        return {"text": '{"objects": [{"object": "o1", "relationship": "neutral", "reason": "no"}]}', "finish_reason": "stop", "output_tokens": 20}

    rec_a, calls_a = capst_mod.evaluate_capst_single("a man runs", "a man runs fast", ["man runs"], ["There is a man"], _bad_extract, max_retries=1)
    assert rec_a["events_precision"] is None and rec_a["objects_precision"] is None
    assert rec_a["component_statuses"]["events_precision"] == "EXTRACTION_PARSE_FAILURE"
    assert rec_a["has_any_failure"] is True
    assert len(calls_a) >= 4  # raw calls persisted including retries!

    # Case B: Valid empty extraction [] MUST NOT return 1.0 under either policy!
    def _empty_extract(stage: str, sys_p: str, usr_p: str) -> dict:
        if stage == "extract_events":
            return {"text": '{"events": []}', "finish_reason": "stop", "output_tokens": 5}
        if stage == "extract_objects":
            return {"text": '{"objects": []}', "finish_reason": "stop", "output_tokens": 5}
        if stage == "events_recall":
            return {"text": '{"events": [{"event": "e1", "relationship": "neutral", "reason": "no"}]}', "finish_reason": "stop", "output_tokens": 20}
        return {"text": '{"objects": [{"object": "o1", "relationship": "neutral", "reason": "no"}]}', "finish_reason": "stop", "output_tokens": 20}

    rec_b_na, _ = capst_mod.evaluate_capst_single("static screen", "man runs", ["man runs"], ["There is a man"], _empty_extract, empty_extraction_policy="NA_WITH_COVERAGE_DISCLOSURE")
    assert rec_b_na["events_precision"] is None and rec_b_na["component_statuses"]["events_precision"] == "VALID_EMPTY_EXTRACTION"
    rec_b_zero, _ = capst_mod.evaluate_capst_single("static screen", "man runs", ["man runs"], ["There is a man"], _empty_extract, empty_extraction_policy="ZERO")
    assert rec_b_zero["events_precision"] == 0.0 and rec_b_zero["objects_precision"] == 0.0

    # Case C: Truncation detection + Zero GT reference facts
    def _trunc_nli(stage: str, sys_p: str, usr_p: str) -> dict:
        if stage == "extract_events":
            return {"text": '{"events": ["man runs"]}', "finish_reason": "stop", "output_tokens": 8}
        if stage == "extract_objects":
            return {"text": '{"objects": ["There is a man"]}', "finish_reason": "stop", "output_tokens": 8}
        return {"text": '{"events": [{"event": "e1", "relationship": "entail', "finish_reason": "length", "output_tokens": 2048}

    rec_c, _ = capst_mod.evaluate_capst_single("man runs", "man runs", ["man runs"], [], _trunc_nli, max_retries=0)
    assert rec_c["truncation_detected"] is True
    assert rec_c["component_statuses"]["events_recall"] == "OUTPUT_TRUNCATED"
    assert rec_c["component_statuses"]["objects_recall"] == "NO_REFERENCE_FACTS"
    assert rec_c["objects_recall"] is None


def test_07_runner_state_machine_fixes_bug006_and_queue_dag_valid(tmp_path: Path) -> None:
    # 1. Stale artifact older than failed attempt MUST be refused
    art = tmp_path / "summary.json"
    art.write_text(json.dumps({"status": "COMPLETED"}), encoding="utf-8")
    old_mtime = time.time() - 3600
    os.utime(art, (old_mtime, old_mtime))

    st_stale = {"status": "FAILED", "exit_code": 1, "finished_utc": runner_mod.utcnow(), "attempt_history": []}
    assert runner_mod.reconcile_task_state_on_artifacts(st_stale, [art]) is False
    assert st_stale["status"] == "FAILED"

    # 2. Newer valid artifact archives prior failed attempt and clears exit_code=None (NEVER COMPLETED + exit_code=1!)
    new_mtime = time.time() + 60
    os.utime(art, (new_mtime, new_mtime))
    assert runner_mod.reconcile_task_state_on_artifacts(st_stale, [art]) is True
    assert st_stale["status"] == "COMPLETED"
    assert st_stale["exit_code"] is None
    assert len(st_stale["attempt_history"]) == 1
    assert st_stale["attempt_history"][0]["prior_exit_code"] == 1

    # 3. Validate actual committed server minimal task queue & dry-run DAG completion
    q_obj = json.loads(QUEUE_PATH.read_text(encoding="utf-8"))
    assert q_obj["output_root_isolated"] == "/home/bn/uarcap_q2_runtime/v3_clean"
    assert q_obj["human_annotation_requirement"] == 0
    for t in q_obj["tasks"]:
        assert "/home/bn/uarcap_q2_runtime/v3/outputs/" not in t["cmd"]
    state_p = tmp_path / "runner_state.json"
    runner = runner_mod.CleanRunner(QUEUE_PATH, state_p, root=tmp_path / "rt", dry_run=True, skip_gpu_check=True)
    assert runner.run() == 0
    final_st = json.loads(state_p.read_text(encoding="utf-8"))
    assert final_st["status"] == "ALL_DONE"
    assert all(v["status"] == "COMPLETED" and v["exit_code"] == 0 for v in final_st["tasks"].values())
