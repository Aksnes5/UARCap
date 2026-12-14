"""Regression tests covering all 7 real production server audit tool fixes (Sections 5.1–5.7)."""

from __future__ import annotations

import base64
import io
import json
import sys
import time
from pathlib import Path

from PIL import Image

AUDIT_DIR = Path(__file__).resolve().parents[1]
S01_DIR = AUDIT_DIR.parent / "uarcap_v3_offline_development" / "S01_VIDEO_INPUT_AUDIT"
for d in (AUDIT_DIR, S01_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from FRAME_INVENTORY_TOOL import inspect_from_yaml, inspect_p5_historical_calibration
from export_minimal_per_video_diagnostics import (
    build_2x2_input_output_alignment,
    build_full_2990_source_url_audit,
    summarize_missing_keys,
)
from run_server_readonly_audit import (
    _classify_dag_task_query_dataset,
    _flatten_server_paths,
    run_all_modules,
)


def _png_b64(val: int) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (val % 255, 100, 150)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_5_1_yaml_supports_verified_alternate_img_and_caption_coco_format(tmp_path: Path):
    ok16 = [_png_b64(i) for i in range(1, 17)]
    (tmp_path / "vis.tsv").write_text("\t".join(["v1", "m"] + ok16) + "\n", encoding="utf-8")
    (tmp_path / "cap.tsv").write_text("v1\t[]\n", encoding="utf-8")
    (tmp_path / "ids.txt").write_text("v1\n", encoding="utf-8")
    yml = tmp_path / "test_16frames.yaml"
    yml.write_text(
        "img: vis.tsv\ncaption: cap.tsv\ncaption_coco_format: test_coco.json\nalternate_img: old.tsv\ncomposite: false\n",
        encoding="utf-8",
    )

    res = inspect_from_yaml(
        yml,
        manifest=tmp_path / "ids.txt",
        decode_mode="all",
        expected_query_count=1,
        loader_identity_verified=True,
    )
    assert res["yaml_layout_known"] is True
    assert res["unknown_yaml_keys"] == []
    assert res["ignored_legacy_yaml_keys"] == ["alternate_img"]
    assert res["overall_verdict"] == "PRODUCTION_CONTRACT_VERIFIED"
    assert res["impact_scenario"]["code"] == "A"

    # Truly unknown key must STILL be rejected!
    yml.write_text("img: vis.tsv\ncaption: cap.tsv\nweird_unverified_key: foo\n", encoding="utf-8")
    res_bad = inspect_from_yaml(yml, manifest=tmp_path / "ids.txt", decode_mode="all", loader_identity_verified=True)
    assert res_bad["yaml_layout_known"] is False
    assert res_bad["unknown_yaml_keys"] == ["weird_unverified_key"]


def test_5_2_dag_distinguishes_query_dataset_from_retrieval_database():
    # VideoUFO retrieval task STILL queries MSR-VTT 2990 videos!
    assert _classify_dag_task_query_dataset({"task_id": "p3__videoufo_500k__f5_qfes_joint__k7", "phase": "P3", "task_type": "eval_2990"}) == "MSRVTT_2990"
    assert _classify_dag_task_query_dataset({"task_id": "p6__videoufo_full__f5_qfes_joint__k7", "phase": "P6", "task_type": "eval_fusion_2990"}) == "MSRVTT_2990"
    assert _classify_dag_task_query_dataset({"task_id": "p7__videoufo_full__f5_qfes_joint__k5", "phase": "P7", "task_type": "eval_msvd_670"}) == "MSVD_670"
    assert _classify_dag_task_query_dataset({"task_id": "p9__mistral__f5_qfes_span", "phase": "P9", "task_type": "eval_vidhalluc"}) == "VIDHALLUC_600"
    assert _classify_dag_task_query_dataset({"task_id": "milestone__M6_P3_QFES_SCALES", "phase": "DELIVERY", "task_type": "milestone_delivery"}) == "NON_EVAL"


def test_5_4_p5_receipt_reads_real_params_and_dev300_cider_and_separates_scoring_verification(tmp_path: Path):
    p5_dir = tmp_path / "p5_adaptive"
    p5_dir.mkdir()
    (p5_dir / "P5_DEV300_CALIBRATION_RECEIPT.json").write_text(
        json.dumps(
            {
                "dev300_cider": 64.4657,
                "params": {"a1_abstain_sim": 0.22, "a3_joint_stop": 0.30},
                "selection_split": "dev300",
                "status": "FROZEN",
                "test2690_accessed": False,
            }
        ),
        encoding="utf-8",
    )
    dev_ids = [f"v{i}" for i in range(300)]
    (p5_dir / "calib_cand_0_ext.json").write_text(json.dumps({vid: [["cap"]] for vid in dev_ids}), encoding="utf-8")

    res = inspect_p5_historical_calibration(p5_dir, dev300_ids=dev_ids)
    assert res["receipt_files"][0]["selected_params"] == {"a1_abstain_sim": 0.22, "a3_joint_stop": 0.30}
    assert res["receipt_files"][0]["best_dev300_cider"] == 64.4657
    assert res["evidence_pack_coverage_verified"] is True
    # Input ext.json packs alone do NOT certify candidate predictions/evaluator scoring!
    assert res["candidate_scoring_process_verified"] is False


def test_5_3_and_5_7_nested_server_paths_separate_prod_root_and_module_timeout(tmp_path: Path, monkeypatch):
    flat = _flatten_server_paths(
        {
            "gpu_lock_file": "/home/bn/videoufo_research/gpu.lock",
            "original_assets": {
                "test_yaml_16frames": "/data/test_16frames.yaml",
                "vicuna_tokenizer_dir": "/models/vicuna-7b-v1.3",
                "prompt_original": "/prompts/orig.txt",
            },
        }
    )
    assert flat["gpu_lock_file"] == "/home/bn/videoufo_research/gpu.lock"
    assert flat["msrvtt_test_yaml"] == "/data/test_16frames.yaml"
    assert flat["vicuna_dir"] == "/models/vicuna-7b-v1.3"

    # Real timeout test: force module B to hang 1.5s under 0.2s timeout -> TIMEOUT recorded while other modules complete!
    import run_server_readonly_audit as rsra

    def _slow_b(_disc):
        time.sleep(1.5)
        return {"status": "OK"}

    monkeypatch.setattr(rsra, "module_b_p5_calibration", _slow_b)
    prod_rt = tmp_path / "prod_rt"
    ev_rt = tmp_path / "tmp_ev_rt"
    prod_rt.mkdir()
    ev_rt.mkdir()
    (prod_rt / "gpu.lock").write_text("1", encoding="utf-8")

    out_res = run_all_modules(
        out_dir=tmp_path / "audit_out",
        runtime_root=ev_rt,
        production_runtime_root=prod_rt,
        module_timeout_seconds=0.2,
    )
    assert out_res["manifest"]["module_statuses"]["B_P5_CALIBRATION"] == "TIMEOUT"
    rt_json = json.loads((tmp_path / "audit_out" / "RUNTIME_IDENTITY_AUDIT.json").read_text(encoding="utf-8"))
    assert Path(rt_json["gpu_lock"]["path"]) == prod_rt / "gpu.lock"
    assert rt_json["gpu_lock"]["exists"] is True


def test_4_1_4_3_6_7_minimal_per_video_exporter_utilities(tmp_path: Path):
    # 1. Missing-key 5-group classifier
    mk = summarize_missing_keys(
        [
            "visual_encoder.cls_token",
            "Qformer.bert.encoder.layer.0.weight",
            "llama_model.model.layers.0.weight",
            "video_Qformer.bert.encoder.layer.0.weight",
            "llama_proj.weight",
        ]
    )
    assert mk["critical_trainable_missing_count"] == 1
    assert mk["counts_by_group"]["INTENTIONALLY_OMITTED_FROZEN_VISUAL_ENCODER"] == 1

    # 2. Full source-URL cross-split audit
    vdi = tmp_path / "test_videodatainfo.json"
    vdi.write_text(
        json.dumps(
            {
                "videos": [
                    {"video_id": "video7351", "url": "https://yt/A", "start time": 10, "end time": 20, "category": 1},
                    {"video_id": "video9859", "url": "https://yt/A", "start time": 30, "end time": 40, "category": 1},
                    {"video_id": "video7000", "url": "https://yt/B", "start time": 1, "end time": 10, "category": 2},
                ]
            }
        ),
        encoding="utf-8",
    )
    url_res = build_full_2990_source_url_audit(vdi, dev300_ids=["video9859"], test2690_ids=["video7351", "video7000"])
    assert url_res["n_cross_split_shared_source_urls"] == 1
    assert url_res["n_time_overlapping_cross_split_pairs"] == 0
    assert url_res["affected_test2690_ids"] == ["video7351"]

    # 3. 2x2 Input x Output alignment
    aln = build_2x2_input_output_alignment(
        ext_a={"v1": [["a"]], "v2": [["a"]], "v3": [["a"]]},
        ext_b={"v1": [["a"]], "v2": [["a"]], "v3": [["b"]]},
        preds_a={"v1": "cap1", "v2": "cap1", "v3": "cap1"},
        preds_b={"v1": "cap1", "v2": "cap2", "v3": "cap1"},
        cider_a={"v1": 0.5, "v2": 0.5, "v3": 0.5},
        cider_b={"v1": 0.5, "v2": 0.8, "v3": 0.5},
        k=1,
        ids=["v1", "v2", "v3"],
    )
    assert aln["table_2x2"]["input_same__output_same"]["n"] == 1
    assert aln["table_2x2"]["input_same__output_diff"]["n"] == 1
    assert aln["table_2x2"]["input_diff__output_same"]["n"] == 1
