"""Tests for historical replay equivalence gate and formal validator rejection of corrupt/mock outputs."""
from __future__ import annotations

from pathlib import Path
import sys

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_direction_d.io_utils import atomic_write_json, atomic_write_jsonl
from uarcap_direction_d.protocol import TRACK_B_NEW_CONDITIONS
from uarcap_direction_d.replay_equivalence_gate import (
    verify_track_a_replay_equivalence,
    verify_track_b_replay_equivalence,
)
from uarcap_direction_d.validator import validate_track_a_predictions, validate_track_b_predictions


def test_replay_gate_passes_on_exact_and_blocks_on_drift() -> None:
    hist_a = [{"image_name": f"v{i}.mp4", "prediction": f"caption {i}"} for i in range(16)]
    ok_a = verify_track_a_replay_equivalence(replay_records=hist_a, historical_records=hist_a)
    assert ok_a["passed"] is True

    drifted_a = [{"image_name": f"v{i}.mp4", "prediction": "completely different" if i < 4 else f"caption {i}"} for i in range(16)]
    bad_a = verify_track_a_replay_equivalence(replay_records=drifted_a, historical_records=hist_a)
    assert bad_a["passed"] is False and bad_a["blocker_reason"] is not None

    hist_b = {(f"it{i}", "S1_NEG"): {"parsed_letter": "A", "is_correct": True, "ok": True, "backend_mode": "MISTRAL_VLLM_GPU_REAL"} for i in range(20)}
    rep_b_ok = [{"item_id": f"it{i}", "condition": "S1_NEG", "parsed_letter": "A", "is_correct": True, "ok": True, "backend_mode": "MISTRAL_VLLM_GPU_REAL"} for i in range(20)]
    assert verify_track_b_replay_equivalence(model_key="mistral", replay_rows=rep_b_ok, historical_indexed=hist_b, require_real_backend=True)["passed"] is True

    rep_b_bad = [{"item_id": f"it{i}", "condition": "S1_NEG", "parsed_letter": "B" if i < 3 else "A", "is_correct": i >= 3, "ok": True, "backend_mode": "MISTRAL_VLLM_GPU_REAL"} for i in range(20)]
    assert verify_track_b_replay_equivalence(model_key="mistral", replay_rows=rep_b_bad, historical_indexed=hist_b, require_real_backend=True)["passed"] is False


def test_validator_rejects_missing_dup_error_and_mock_contamination(tmp_path: Path) -> None:
    p_mock = tmp_path / "mock_b.jsonl"
    ids = {"it0", "it1"}
    gt = {"it0": "A", "it1": "A"}
    rows = [
        {"item_id": iid, "condition": c, "parsed_letter": "A", "correct_presented_letter": "A", "is_correct": True, "ok": True, "backend_mode": "CPU_MOCK_SYNTHETIC", "model_id": "CPU_MOCK/qwen35_9b", "source_git_sha": "0" * 40}
        for iid in ids for c in TRACK_B_NEW_CONDITIONS
    ]
    atomic_write_jsonl(p_mock, rows)
    v_mock = validate_track_b_predictions(p_mock, model_key="qwen35_9b", expected_item_ids=ids, correct_letter_by_item=gt, require_real_backend=True)
    assert v_mock["passed"] is False and any("MOCK_CONTAMINATION" in e for e in v_mock["errors"])

    p_bad = tmp_path / "bad_b.jsonl"
    bad_rows = [
        {"item_id": "it0", "condition": c, "parsed_letter": "A", "correct_presented_letter": "A", "is_correct": True, "ok": (c != TRACK_B_NEW_CONDITIONS[0]), "backend_mode": "VLLM_GPU_REAL", "model_id": "Qwen/Qwen3.5-9B", "source_git_sha": "a" * 40}
        for c in TRACK_B_NEW_CONDITIONS
    ] + [{"item_id": "it0", "condition": TRACK_B_NEW_CONDITIONS[0], "parsed_letter": "A", "correct_presented_letter": "A", "is_correct": True, "ok": True, "backend_mode": "VLLM_GPU_REAL", "model_id": "Qwen/Qwen3.5-9B", "source_git_sha": "a" * 40}]
    atomic_write_jsonl(p_bad, bad_rows)
    v_bad = validate_track_b_predictions(p_bad, model_key="qwen35_9b", expected_item_ids=ids, correct_letter_by_item=gt, require_real_backend=True)
    assert v_bad["passed"] is False
    assert v_bad["n_missing"] == len(TRACK_B_NEW_CONDITIONS)
    assert v_bad["n_duplicates"] == 1
    assert v_bad["n_not_ok"] == 1

    p_ta = tmp_path / "bad_a.json"
    atomic_write_json(p_ta, [
        {"image_name": "v0.mp4", "prediction": "", "backend_mode": "EVCAP_VIDEOLLAMA_GPU_REAL"},
        {"image_name": "v1.mp4", "prediction": "[MOCK] cap", "backend_mode": "CPU_MOCK"},
    ])
    v_ta = validate_track_a_predictions(p_ta, expected_keys={"v0.mp4", "v1.mp4", "v2.mp4"}, require_real_backend=True)
    assert v_ta["passed"] is False
    assert v_ta["n_missing"] == 1 and v_ta["n_empty"] == 1 and v_ta["n_mock_rows"] == 1
