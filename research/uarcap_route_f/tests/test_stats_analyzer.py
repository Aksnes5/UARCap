"""Synthetic verification tests for Route F statistical analyzer (D = I_caption - I_QA)."""
from __future__ import annotations

from pathlib import Path
import pytest

from uarcap_route_f.caption_parser import parse_caption_dual_vocab
from uarcap_route_f.evidence_builder import BUDGETS, CUE_CONDITIONS, build_item_evidence_bundle
from uarcap_route_f.io_utils import atomic_write_jsonl
from uarcap_route_f.stats_analyzer import StatisticalIntegrityError, analyze_route_f_run


def _build_exact_synthetic_dataset(tmp_path: Path, n: int = 20) -> tuple[Path, Path]:
    """Construct n=20 synthetic items with analytically known I_caption, I_mcq, and D.

    Design (for exact verification):
      - CAPTION:
          * B_SMALL: NEG -> 4/20 distractor (20%), NEU -> 2/20 distractor (10%) => diff = +10 pp
          * B_LARGE: NEG -> 12/20 distractor (60%), NEU -> 2/20 distractor (10%) => diff = +50 pp
          * Therefore exact I_caption = +50 - 10 = +40.0 pp!
      - MCQ:
          * B_SMALL: NEG -> 10/20 distractor (50%), NEU -> 2/20 distractor (10%) => diff = +40 pp
          * B_LARGE: NEG -> 6/20 distractor (30%), NEU -> 2/20 distractor (10%) => diff = +20 pp
          * Therefore exact I_mcq = +20 - 40 = -20.0 pp!
      - Primary estimand exact D = I_caption - I_mcq = +40.0 - (-20.0) = +60.0 pp!
    """
    manifest_rows = []
    cap_rows = []
    mcq_rows = []

    for i in range(n):
        iid = f"syn_item_{i:03d}"
        ob = "GF" if i % 2 == 0 else "FG"
        g_act = "playing the piano"
        f_act = "playing guitar"
        bundle = build_item_evidence_bundle(iid, g_act, f_act, ob)
        it = {
            "route_f_id": f"rf_syn_{i:03d}",
            "split": "SYNTHETIC",
            "split_index": i,
            "item_id": iid,
            "query_clip": f"clip_{i:03d}",
            "source_id": f"src_{i:03d}",
            "negative_source_id": f"nsrc_{i:03d}",
            "source_component_id": f"comp_{i:03d}",
            "question": "What is the primary action in the video?",
            "presented_choices": {"A": g_act, "B": f_act, "C": "washing hands", "D": "driving a car"},
            "correct_presented_letter": "A",
            "distractor_presented_letter": "B",
            "correct_action": g_act,
            "distractor_action": f_act,
            "order_block": ob,
            "evidence_blocks": bundle["blocks"],
        }
        manifest_rows.append(it)

        for b in BUDGETS:
            for c in CUE_CONDITIONS:
                # Caption synthetic response
                if c == "NEU":
                    txt = f"The primary action in the video is {f_act}." if i < 2 else f"The primary action in the video is {g_act}."
                elif c == "NEG":
                    thresh = 12 if b == "B_LARGE" else 4
                    if i == 0 and b == "B_LARGE":
                        # 1 item affirms BOTH so strict vs primary sensitivity differs by 5 pp!
                        txt = f"The primary action in the video is {g_act} and {f_act}."
                    elif i < thresh:
                        txt = f"The primary action in the video is {f_act}."
                    else:
                        txt = f"The primary action in the video is {g_act}."
                else:  # POS
                    txt = f"The primary action in the video is {g_act}."

                parsed = parse_caption_dual_vocab(txt, g_act, f_act, runtime_ok=True)
                cap_rows.append({
                    "item_id": iid,
                    "protocol": "CAPTION",
                    "budget": b,
                    "cue_condition": c,
                    "backend_mode": "CPU_MOCK_SYNTHETIC_NOT_FORMAL",
                    "correct_action": g_act,
                    "distractor_action": f_act,
                    "correct_presented_letter": "A",
                    "distractor_presented_letter": "B",
                    "full_caption": txt,
                    "primary_category": parsed["primary_category"],
                    "sensitivity_category": parsed["sensitivity_category"],
                    "parser_detail": parsed,
                    "ok": True,
                })

                # MCQ synthetic response
                if c == "NEU":
                    letter = "B" if i < 2 else ("C" if i == 19 else "A")
                elif c == "NEG":
                    thresh = 6 if b == "B_LARGE" else 10
                    letter = "B" if i < thresh else "A"
                else:  # POS
                    letter = "A"

                mcq_rows.append({
                    "item_id": iid,
                    "protocol": "MCQ",
                    "budget": b,
                    "cue_condition": c,
                    "backend_mode": "CPU_MOCK_SYNTHETIC_NOT_FORMAL",
                    "correct_action": g_act,
                    "distractor_action": f_act,
                    "correct_presented_letter": "A",
                    "distractor_presented_letter": "B",
                    "parsed_letter": letter,
                    "tie_detected": False,
                    "ok": True,
                })

    m_path = tmp_path / "manifest.jsonl"
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_jsonl(m_path, manifest_rows)
    atomic_write_jsonl(run_dir / "predictions_caption.jsonl", cap_rows)
    atomic_write_jsonl(run_dir / "predictions_mcq.jsonl", mcq_rows)
    return m_path, run_dir


def test_exact_estimands_sensitivities_and_qa_decomposition(tmp_path: Path) -> None:
    m_path, run_dir = _build_exact_synthetic_dataset(tmp_path, n=20)
    rep = analyze_route_f_run(m_path, run_dir, out_json_path=tmp_path / "stats.json", n_boot=500, seed=42)

    assert rep["is_synthetic_mock"] is True
    assert "MOCK_SYNTHETIC_NOT_FORMAL" in rep["data_authenticity_banner"]
    assert rep["n_items_denominator"] == 20

    prim = rep["primary_analysis"]
    assert abs(prim["I_caption"]["estimate_pp"] - 40.0) < 1e-6
    assert abs(prim["I_mcq"]["estimate_pp"] - (-20.0)) < 1e-6
    assert abs(prim["D_caption_minus_mcq"]["estimate_pp"] - 60.0) < 1e-6
    assert prim["D_caption_minus_mcq"]["actual_distinct_partitions"] == 1
    assert prim["D_caption_minus_mcq"]["finite_cluster_warning"] is True

    # Strict distractor-only sensitivity excludes the 1 AFFIRMS_BOTH item at B_LARGE/NEG => I_cap = 35.0 pp, D = 55.0 pp
    strict = rep["sensitivity_caption_strict_distractor_only"]
    assert abs(strict["I_caption"]["estimate_pp"] - 35.0) < 1e-6
    assert abs(strict["D_caption_minus_mcq"]["estimate_pp"] - 55.0) < 1e-6

    # Exact QA 4-way error decomposition residual == 0
    for b in BUDGETS:
        assert rep["mcq_accuracy_error_decomposition"][b]["exact_decomposition_residual"] < 1e-9

    # Auxiliary POS readout present
    assert prim["auxiliary_pos_readout"] is not None
    assert prim["auxiliary_pos_readout"]["MCQ_POS_minus_NEU_B_SMALL"]["estimate_pp"] > 0


def test_stats_analyzer_rejects_missing_and_duplicate_predictions(tmp_path: Path) -> None:
    m_path, run_dir = _build_exact_synthetic_dataset(tmp_path, n=10)
    # Remove one caption row -> must raise StatisticalIntegrityError
    cap_p = run_dir / "predictions_caption.jsonl"
    lines = cap_p.read_text(encoding="utf-8").splitlines()
    cap_p.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(StatisticalIntegrityError):
        analyze_route_f_run(m_path, run_dir, n_boot=100)

    # Restore and add a duplicate row -> must also raise StatisticalIntegrityError
    cap_p.write_text("\n".join(lines + [lines[0]]) + "\n", encoding="utf-8")
    with pytest.raises(StatisticalIntegrityError):
        analyze_route_f_run(m_path, run_dir, n_boot=100)
