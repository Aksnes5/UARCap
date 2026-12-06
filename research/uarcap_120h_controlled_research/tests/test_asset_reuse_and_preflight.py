"""Tests for Stage 1 asset reuse verification, frozen split integrity, and preflight audits."""

from __future__ import annotations

from pathlib import Path

from uarcap_120h.asset_reuse import (
    build_asset_reuse_manifest,
    load_frozen_splits,
    validate_prediction_file,
)
from uarcap_120h.atomic_io import atomic_write_json, load_json
from uarcap_120h.constants import CONFIGS_DIR, REPO_ROOT
from uarcap_120h.eval_adapter import filter_predictions_by_split
from uarcap_120h.preflight import check_msvd_reserve_c_eligibility, run_preflight


def test_frozen_splits_exact_partition_and_zero_overlap() -> None:
    splits = load_frozen_splits(REPO_ROOT)
    assert len(splits["test2990"]) == 2990
    assert len(splits["dev300"]) == 300
    assert len(splits["test2690"]) == 2690
    assert len(splits["dev300_set"] & splits["test2690_set"]) == 0
    assert (splits["dev300_set"] | splits["test2690_set"]) == splits["test2990_set"]


def test_asset_reuse_verifies_8_baseline_runs_and_rejects_corrupted_predictions(tmp_path: Path) -> None:
    sp = load_json(CONFIGS_DIR / "server_paths.json")
    manifest = build_asset_reuse_manifest(REPO_ROOT, sp)
    assert manifest["n_reusable_verified_locally"] == 8

    # Test strict validator rejects empty prediction, missing ID, or config_id mismatch
    expected = {"v1", "v2"}
    bad_file = tmp_path / "bad_preds.json"
    atomic_write_json(
        bad_file,
        [
            {"image_name": "v1", "captions": ["a"], "prediction": ""},
            {"image_name": "v1", "captions": ["a"], "prediction": "ok"},
        ],
    )
    res = validate_prediction_file(bad_file, expected_ids=expected)
    assert res["valid"] is False
    assert any("EMPTY_PREDICTIONS" in r for r in res["reasons"])
    assert any("MISSING_IDS" in r for r in res["reasons"])
    assert any("DUPLICATE_IDS" in r for r in res["reasons"])

    good_file = tmp_path / "good_preds.json"
    atomic_write_json(
        good_file,
        [
            {"image_name": "v1", "captions": ["a"], "prediction": "a cat"},
            {"image_name": "v2", "captions": ["b"], "prediction": "a dog"},
        ],
    )
    bad_receipt = {"inference_config_id": "wrong_fusion_model", "prediction_sha256": "deadbeef"}
    res_mismatch = validate_prediction_file(
        good_file,
        expected_ids=expected,
        expected_receipt=bad_receipt,
        required_config_id="textonly_orig_v2_faithful",
    )
    assert res_mismatch["valid"] is False
    assert any("CONFIG_ID_MISMATCH" in r for r in res_mismatch["reasons"])
    assert any("RECEIPT_PREDICTION_SHA_MISMATCH" in r for r in res_mismatch["reasons"])


def test_split_slicing_on_real_reused_baseline_without_gpu() -> None:
    splits = load_frozen_splits(REPO_ROOT)
    pred_path = REPO_ROOT / "research" / "original_paper_faithful_baseline" / "results" / "textonly_probe" / "generated_captions.json"
    rows = load_json(pred_path)
    dev_rows = filter_predictions_by_split(rows, splits["dev300_set"])
    t2690_rows = filter_predictions_by_split(rows, splits["test2690_set"])
    assert len(dev_rows) == 300
    assert len(t2690_rows) == 2690


def test_preflight_local_dry_run_flags_server_required_and_detects_legacy_risks() -> None:
    receipt = run_preflight(mode="local_dry_run", repo_root=REPO_ROOT)
    assert receipt["overall_local_or_server_pass"] is True
    assert receipt["reusable_baseline_count"] == 8
    assert receipt["eval_script_mode_audit"]["calls_model_eval"] is False
    assert receipt["legacy_10k_clip_leakage_audit"]["audit"]["leaked_clips"] > 0
    assert receipt["shard_invariance_gate"]["status"] == "SERVER_PREFLIGHT_REQUIRED"
    assert receipt["msrvtt_raw_top20_provenance"]["status"] == "SERVER_PREFLIGHT_REQUIRED"


def test_reserve_c_msvd_forbids_fusion_or_msrvtt_substitution(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    # Only a fusion MSVD checkpoint and an MSR-VTT checkpoint exist
    (ckpt_dir / "train_evcap_top3_bs1_load_video_feature_fusion_msvd.pt").write_bytes(b"fake")
    (ckpt_dir / "train_evcap_top7_bs1_prompt.pt").write_bytes(b"fake")
    yaml_file = tmp_path / "test_16frames.yaml"
    yaml_file.write_text("dummy", encoding="utf-8")

    res = check_msvd_reserve_c_eligibility(ckpt_dir, yaml_file)
    assert res["eligible"] is False
    assert res["status"] == "BLOCKED_AUTHENTIC_ASSET_MISSING"
