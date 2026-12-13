"""End-to-end offline regression test for the Zero-Token Server Read-Only Audit Closed Loop.

Simulates a realistic Ubuntu server directory (MSR-VTT YAML/TSV/manifest/caption, frozen 29ec97d
loader file, P5 calib_cand_*, F4/F5 assets, test_videodatainfo.json, P9 600q/598v assets, DAG_STATE
with failed M4/M5, gpu.lock) -> runs `run_server_readonly_audit.py` -> verifies archive & secret
sanitization -> runs `import_server_audit.py` -> runs `analyze_server_audit.py`!
"""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

AUDIT_DIR = Path(__file__).resolve().parents[1]
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

from analyze_server_audit import analyze_verified_audit_bundle
from import_server_audit import import_server_audit_bundle
from run_server_readonly_audit import run_all_modules, sanitize_and_seal_bundle


def _png_b64(val: int) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (val % 255, (val * 3) % 255, (val * 7) % 255)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_full_zero_token_server_audit_to_laptop_import_and_analysis_closed_loop(tmp_path: Path):
    # 1. Build realistic mock server layout
    rt = tmp_path / "uarcap_v3_runtime"
    repo = tmp_path / "UARCap"
    ds_dir = repo / "datasets" / "MSRVTT-v2"
    ev_dir = repo / "evcap_external" / "dataset" / "msrvtt"
    (rt / "assets" / "manifests").mkdir(parents=True)
    (rt / "assets" / "reranked").mkdir(parents=True)
    (rt / "assets" / "qfes").mkdir(parents=True)
    (rt / "runs" / "p2__videoufo_full__f5_qfes_joint__k7").mkdir(parents=True)
    (rt / "p5_adaptive" / "calib_cand_0").mkdir(parents=True)
    ds_dir.mkdir(parents=True)
    ev_dir.mkdir(parents=True)

    # Video TSV (4 clean 16-frame videos) + caption TSV + manifest + YAML
    ok16 = [_png_b64(i) for i in range(1, 17)]
    ids = ["video7351", "video9859", "video7101", "video7919"]
    (ds_dir / "test_16frames.tsv").write_text(
        "\n".join("\t".join([vid, "m"] + ok16) for vid in ids) + "\n", encoding="utf-8"
    )
    (ds_dir / "test_caption.tsv").write_text(
        "\n".join(f"{vid}\t[]" for vid in ids) + "\n", encoding="utf-8"
    )
    (ds_dir / "test_16frames.yaml").write_text(
        "img: test_16frames.tsv\ncaption: test_caption.tsv\ncomposite: false\n", encoding="utf-8"
    )
    (rt / "assets" / "manifests" / "test2990_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    # Official videodatainfo.json for Module E (cross-split 4-pair check)
    (ds_dir / "test_videodatainfo.json").write_text(
        json.dumps(
            {
                "videos": [
                    {"video_id": "video7351", "url": "https://youtube.com/watch?v=AAA", "start time": 10.0, "end time": 20.0, "category": 5},
                    {"video_id": "video9859", "url": "https://youtube.com/watch?v=AAA", "start time": 22.0, "end time": 35.0, "category": 5},
                    {"video_id": "video7101", "url": "https://youtube.com/watch?v=BBB", "start time": 1.0, "end time": 11.0, "category": 3},
                    {"video_id": "video7919", "url": "https://youtube.com/watch?v=CCC", "start time": 5.0, "end time": 15.0, "category": 3},
                ]
            }
        ),
        encoding="utf-8",
    )

    # P5 historical calib_cand_0 (exact 300/300 dev300)
    dev_ids = [f"dev_{i:03d}" for i in range(300)]
    (rt / "assets" / "manifests" / "dev300_ids.txt").write_text("\n".join(dev_ids) + "\n", encoding="utf-8")
    (rt / "p5_adaptive" / "calib_cand_0" / "generated_captions.json").write_text(
        json.dumps([{"image_name": d, "prediction": "a video"} for d in dev_ids]), encoding="utf-8"
    )

    # F4/F5 input assets for Module C
    orig_data = {vid: [[f"a long sentence {j} in a bright room for {vid}" for j in range(7)]] for vid in ids}
    f4_data = {vid: [[f"a sentence {j} for {vid}" for j in range(7)]] for vid in ids}
    f5_data = {vid: [[f"a sentence {j} for {vid}" if j < 6 else f"different {vid}" for j in range(7)]] for vid in ids}
    (rt / "assets" / "reranked" / "chain_a_full_original.json").write_text(json.dumps(orig_data), encoding="utf-8")
    for k in (5, 7):
        (rt / "assets" / "qfes" / f"videoufo_full__f4_visual_only__k{k}.json").write_text(json.dumps(f4_data), encoding="utf-8")
        (rt / "assets" / "qfes" / f"videoufo_full__f5_qfes_joint__k{k}.json").write_text(json.dumps(f5_data), encoding="utf-8")

    # Run receipt + DAG_STATE (with failed M4/M5 & completed P2)
    (rt / "runs" / "p2__videoufo_full__f5_qfes_joint__k7" / "RUN_RECEIPT.json").write_text(
        json.dumps(
            {
                "task_id": "p2__videoufo_full__f5_qfes_joint__k7",
                "checkpoint_sha256": "ckpt_abc",
                "load_audit": {"n_missing_keys": 0, "n_unexpected_keys": 0, "model_eval_called": True},
            }
        ),
        encoding="utf-8",
    )
    (rt / "DAG_STATE.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {"task_id": "prep__p2_formal_qfes_assets", "phase": "P2", "state": "COMPLETE_VERIFIED", "actual_gpu_hours": 0.5},
                    {"task_id": "p2__videoufo_full__f5_qfes_joint__k7", "phase": "P2", "state": "COMPLETE_VERIFIED", "actual_gpu_hours": 1.54},
                    {"task_id": "milestone__M4_P2_QFES_FREEZE", "phase": "DELIVERY", "state": "FAILED", "depends_on": "prep__p2_formal_qfes_assets", "failure_reason": "PROHIBITED_PATTERN:*token*"},
                    {"task_id": "milestone__M5_P2_QFES_CORE_24", "phase": "DELIVERY", "state": "FAILED", "depends_on": "p2__videoufo_full__f5_qfes_joint__k7", "failure_reason": "PROHIBITED_PATTERN:*token*"},
                ]
            }
        ),
        encoding="utf-8",
    )
    (rt / "gpu.lock").write_text("locked", encoding="utf-8")

    # P9 VidHalluc 600-question -> 598-video assets + server_paths.json
    p9_dir = tmp_path / "p9_assets"
    p9_dir.mkdir()
    p9_items = [{"question_id": f"q{i:04d}", "video_id": f"v{i if i < 598 else i - 598:04d}"} for i in range(600)]
    p9_mcq = [{**it, "answer": "A"} for it in p9_items]
    (p9_dir / "track_b_shared600_manifest.json").write_text(json.dumps(p9_items), encoding="utf-8")
    (p9_dir / "ach_mcq_shared600.json").write_text(json.dumps(p9_mcq), encoding="utf-8")
    (p9_dir / "vidhalluc_shared600_xclip_ids.txt").write_text(
        "\n".join(f"v{i:04d}" for i in range(598)) + "\n", encoding="utf-8"
    )
    (p9_dir / "vidhalluc_shared600_xclip_video_fp16.npy").write_bytes(b"mock")
    (p9_dir / "vidhalluc_shared600_xclip_imgfeat_fp16.npy").write_bytes(b"mock")

    cfg_dir = repo / "research" / "uarcap_query_guided_selection" / "configs"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "server_paths.json").write_text(
        json.dumps(
            {
                "msrvtt_test_yaml": str(ds_dir / "test_16frames.yaml"),
                "msrvtt_test_videodatainfo": str(ds_dir / "test_videodatainfo.json"),
                "vidhalluc_manifest": str(p9_dir / "track_b_shared600_manifest.json"),
                "vidhalluc_ach_mcq": str(p9_dir / "ach_mcq_shared600.json"),
                "vidhalluc_xclip_ids": str(p9_dir / "vidhalluc_shared600_xclip_ids.txt"),
                "vidhalluc_xclip_video_npy": str(p9_dir / "vidhalluc_shared600_xclip_video_fp16.npy"),
                "vidhalluc_xclip_imgfeat_npy": str(p9_dir / "vidhalluc_shared600_xclip_imgfeat_fp16.npy"),
            }
        ),
        encoding="utf-8",
    )

    # 2. Run zero-token server audit runner
    out_dir = tmp_path / "server_out" / "audit_bundle_test"
    res = run_all_modules(
        out_dir=out_dir,
        runtime_root=rt,
        repo_root=repo,
        decode_mode="all",
    )
    archive = Path(res["seal"]["archive_path"])
    assert archive.is_file()
    assert Path(str(archive) + ".sha256").is_file()

    # 3. Laptop-side import & SHA256 verification
    imp = import_server_audit_bundle(archive, tmp_path / "laptop_imported")
    assert imp["sha256sums_verification"]["ok"] is True
    assert imp["required_files_complete"] is True

    # 4. Laptop-side deep analysis
    bundle_dir = Path(imp["verified_bundle_dir"])
    dec = analyze_verified_audit_bundle(bundle_dir)
    assert dec["p5_calibration"]["status"] == "VERIFIED_EXACT_DEV300"
    assert dec["f4_f5_input_evidence"]["status"] == "OK"
    assert dec["f4_f5_input_evidence"]["by_k"]["5"]["n_identical_input_evidence"] == 4
    assert dec["f4_f5_input_evidence"]["by_k"]["7"]["n_different_input_evidence"] == 4
    assert dec["cross_split_media"]["n_pairs_same_official_url"] == 1
    assert dec["p7_p9_readiness"]["p9_alignment_status"] == "OK"
    assert dec["p7_p9_readiness"]["p9_missing"] == []
    assert "M4_M5_ZERO_GPU_RECOVERY_READY_AT_NEXT_CLEAN_WINDOW" in dec["recommended_next_actions"]
    assert (bundle_dir / "LAPTOP_SERVER_AUDIT_DIAGNOSIS_ZH.md").is_file()


def test_sanitization_guard_blocks_secret_or_weight_leak(tmp_path: Path):
    bad_dir = tmp_path / "bad_bundle"
    bad_dir.mkdir()
    (bad_dir / "leak.json").write_text('{"key": "ghp_1234567890abcdefghijklmnop"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="sanitization FAILED"):
        sanitize_and_seal_bundle(bad_dir)
