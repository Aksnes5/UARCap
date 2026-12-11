"""Regression tests for the 2026-12-11 milestone-delivery secret-audit false positive.

The audit must still reject real secret/weight/video assets, but must not reject the
frozen scientific method directory `fixed_mean_token_matched_ctrl`.
"""

from __future__ import annotations

from pathlib import Path

from uarcap_qfes.milestone_delivery import audit_delivery_directory_safety


def _touch(root: Path, rel: str, data: bytes = b"{}") -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def test_frozen_token_method_path_is_safe(tmp_path):
    _touch(tmp_path, "run_summaries/p5__msrvtt_orig__fixed_mean_token_matched_ctrl/METRICS_SPLITS.json")
    _touch(tmp_path, "run_summaries/p5__msrvtt_orig__fixed_mean_token_matched_ctrl/RUN_RECEIPT.json")
    _touch(tmp_path, "run_summaries/p5__videoufo_full__fixed_mean_token_matched_ctrl/METRICS_SPLITS.json")
    out = audit_delivery_directory_safety(tmp_path)
    assert out["safe"] is True, out["violations"]
    assert out["n_files_checked"] == 3


def test_secret_filenames_still_rejected(tmp_path):
    for idx, rel in enumerate(("token.json", "secrets.env", "credentials.json", "id_rsa", "api_token.txt")):
        root = tmp_path / f"case{idx}"
        _touch(root, rel)
        out = audit_delivery_directory_safety(root)
        assert out["safe"] is False and out["violations"], rel


def test_secret_filename_inside_allowlisted_directory_still_rejected(tmp_path):
    _touch(tmp_path, "run_summaries/p5__x__fixed_mean_token_matched_ctrl/token.json")
    out = audit_delivery_directory_safety(tmp_path)
    assert out["safe"] is False
    assert out["violations"][0]["path"].endswith("token.json")


def test_weights_videos_and_large_files_rejected(tmp_path):
    for rel in ("model.pth", "clip.mp4", "features.npy"):
        root = tmp_path / rel.replace(".", "_")
        _touch(root, rel)
        assert audit_delivery_directory_safety(root)["safe"] is False
    big = tmp_path / "big"
    _touch(big, "ok.json", b"x" * (2 * 1024 * 1024))
    assert audit_delivery_directory_safety(big, max_single_file_mb=1.0)["safe"] is False


def test_ordinary_metrics_safe(tmp_path):
    _touch(tmp_path, "run_summaries/p2__videoufo_full__f1_whole_budget__k7/METRICS_SPLITS.json")
    _touch(tmp_path, "SHA256SUMS.txt", b"abc  x\n")
    assert audit_delivery_directory_safety(tmp_path)["safe"] is True
