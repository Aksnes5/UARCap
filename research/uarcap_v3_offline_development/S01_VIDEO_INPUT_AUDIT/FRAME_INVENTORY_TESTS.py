"""Comprehensive CPU regression tests for S01 (frozen reproduction + inventory tool + candidate reader).

Covers:
- Real frozen 29ec97d reader reproduction (16 -> 16 distinct; 15, 8, 1 -> 1 distinct, last-frame duplicated)
- Candidate reader frame counts: 0, 1, 8, 15, 16, 17
- Empty frame field, corrupt base64, invalid image bytes
- Duplicate ID, out-of-order ID, missing video ID, unknown ID
- Real single-image dataset mode preserved
- Online video decoding path (valid + missing file / None decode)
- Composite TSV (`composite: true` + `caption_linelist` + multi-shard TSV)
- YAML parsing (MSR-VTT + MSVD) and P9 VidHalluc manifest/X-CLIP ID alignment
- Static video (16 identical valid frames) NOT falsely flagged as corrupt
"""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from FRAME_INVENTORY_TOOL import (
    FROZEN_29EC97D_VISION_TSV_SHA256,
    inspect_from_yaml,
    inspect_single_visual_tsv,
    inspect_vidhalluc_alignment,
)
from candidate_video_reader import (
    CandidateReaderConfig,
    CandidateVisionLanguageTSVReader,
    VideoFrameContractError,
    VideoFrameDecodeError,
    VideoManifestContractError,
    decode_base64_bgr,
)


def _make_png_b64(val: int, size: tuple[int, int] = (32, 32)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, (val, val, val)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _load_frozen_29ec97d_blob() -> bytes:
    """Load exact LF-normalized frozen 29ec97d vision_language_tsv.py blob and verify SHA-256."""
    repo_root = HERE.parents[2]
    local_file = repo_root / "evcap_external" / "dataset" / "msrvtt" / "vision_language_tsv.py"
    if local_file.exists():
        blob = local_file.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(blob).hexdigest() == FROZEN_29EC97D_VISION_TSV_SHA256:
            return blob
    blob = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo_root),
            "show",
            "29ec97deb49b3c355c80f11ad2577b68957b7358:evcap_external/dataset/msrvtt/vision_language_tsv.py",
        ]
    )
    assert hashlib.sha256(blob).hexdigest() == FROZEN_29EC97D_VISION_TSV_SHA256
    return blob


def _build_frozen_probe_instance():
    blob = _load_frozen_29ec97d_blob()

    class _LastStage:
        def __init__(self, images):
            self.x = np.array([np.asarray(i) for i in images]).transpose(3, 0, 1, 2)

        def permute(self, *dims):
            return self.x.transpose(*dims)

    cls = next(
        node
        for node in ast.parse(blob).body
        if isinstance(node, ast.ClassDef) and node.name == "VisionLanguageTSVDataset"
    )
    names = [
        "get_row_from_tsv",
        "get_image",
        "get_frames_from_tsv",
        "get_visual_data",
        "apply_augmentations",
        "get_image_cap_index",
        "get_caption_and_timeinfo_wrapper",
        "__getitem__",
    ]
    keep = [x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name in names]
    assert len(keep) == len(names)
    ns = dict(np=np, Image=Image, img_from_base64=decode_base64_bgr, json=json)
    exec(compile(ast.Module(body=keep, type_ignores=[]), "frozen_vision_language_tsv.py", "exec"), ns)
    obj = type("FrozenLoaderProbe", (), {k: ns[k] for k in names})()
    obj.is_composite = False
    obj.img_line_list = obj.cap_line_list = [0]
    obj.args = SimpleNamespace(debug_speed=False)
    obj.image_keys = ["video_test"]
    obj.img_res = 32
    obj.decoder_num_frames = 16
    obj.is_train = False
    obj.raw_video_prcoess = _LastStage
    obj.cap_tsv = [["video_test", json.dumps([{"caption": "synthetic"}])]]
    return obj


def _make_candidate(
    rows: list[list[str]],
    *,
    cap_rows: list[list[str]] | None = None,
    keys: list[str] | None = None,
    modality: str = "video",
    short_policy: str = "error",
    is_composite: bool = False,
    online_decoder=None,
) -> CandidateVisionLanguageTSVReader:
    if keys is None:
        keys = [r[0] for r in rows]
    if cap_rows is None:
        cap_rows = [[r[0], json.dumps([{"caption": f"cap for {r[0]}"}])] for r in rows]
    cfg = CandidateReaderConfig(
        decoder_num_frames=16,
        img_res=32,
        input_modality=modality,
        short_video_policy=short_policy,
        is_composite=is_composite,
        is_train=False,
    )
    return CandidateVisionLanguageTSVReader(
        visual_tsv=rows,
        cap_tsv=cap_rows,
        image_keys=keys,
        config=cfg,
        online_decoder=online_decoder,
    )


def test_frozen_reader_reproduces_codex_s01_counterexample():
    """Exact reproduction on frozen 29ec97d VisionLanguageTSVDataset: 15, 8, 1 collapse to 1 frame."""
    probe = _build_frozen_probe_instance()
    observed = {}
    for count in (16, 15, 8, 1):
        probe.visual_tsv = [["video_test", "meta"] + [_make_png_b64(i) for i in range(1, count + 1)]]
        raw, is_video = probe.get_visual_data(0, 0, 0)
        sample = probe[0]
        frames = sample["image"]
        vals = frames[:, 0, 0, 0].tolist()
        assert frames.shape == (16, 3, 32, 32)
        if count == 16:
            assert is_video is True and len(raw) == 16 and vals == list(range(1, 17))
        else:
            assert is_video is False and len(raw) == 1 and vals == [count] * 16
        observed[count] = len(set(vals))
    assert observed == {16: 16, 15: 1, 8: 1, 1: 1}


@pytest.mark.parametrize("n_frames", [0, 1, 8, 15])
def test_candidate_reader_rejects_short_video_rows_by_default(n_frames: int):
    row = ["video_short", "meta"] + [_make_png_b64(i) for i in range(1, n_frames + 1)]
    reader = _make_candidate([row], modality="video", short_policy="error")
    with pytest.raises(VideoFrameContractError) as exc_info:
        _ = reader[0]
    assert exc_info.value.video_id == "video_short"
    assert exc_info.value.actual_frames == n_frames
    assert exc_info.value.expected_frames == 16
    assert len(reader.anomaly_log) == 1


@pytest.mark.parametrize("n_frames", [16, 17])
def test_candidate_reader_accepts_16_and_17_frame_videos(n_frames: int):
    row = ["video_ok", "meta"] + [_make_png_b64(i) for i in range(1, n_frames + 1)]
    reader = _make_candidate([row], modality="video", short_policy="error")
    item = reader[0]
    frames = item["image"]
    vals = frames[:, 0, 0, 0].tolist()
    assert frames.shape == (16, 3, 32, 32)
    assert item["is_video"] is True
    assert item["actual_frame_count"] == n_frames
    assert len(set(vals)) == 16
    assert vals[0] == 1 and vals[-1] == n_frames


def test_candidate_reader_uniform_resample_opt_in_never_duplicates_single_frame():
    # 8 and 15 frames uniformly resampled across all distinct frames (not last-frame copy!)
    for n_frames in (8, 15):
        row = ["video_resamp", "meta"] + [_make_png_b64(i) for i in range(1, n_frames + 1)]
        reader = _make_candidate([row], modality="video", short_policy="uniform_resample")
        vals = reader[0]["image"][:, 0, 0, 0].tolist()
        assert len(vals) == 16
        assert len(set(vals)) == n_frames
        assert vals[0] == 1 and vals[-1] == n_frames

    # 0 and 1 frame STILL rejected even under uniform_resample
    for n_frames in (0, 1):
        row = ["video_too_short", "meta"] + [_make_png_b64(i) for i in range(1, n_frames + 1)]
        reader = _make_candidate([row], modality="video", short_policy="uniform_resample")
        with pytest.raises(VideoFrameContractError):
            _ = reader[0]


def test_candidate_reader_rejects_empty_corrupt_base64_and_invalid_image():
    # Empty field inside 16-frame row
    bad_empty = ["v_empty", "meta"] + [_make_png_b64(i) for i in range(1, 16)] + [""]
    r_empty = _make_candidate([bad_empty])
    with pytest.raises(VideoFrameDecodeError):
        _ = r_empty[0]

    # Corrupt base64
    bad_b64 = ["v_b64", "meta"] + [_make_png_b64(i) for i in range(1, 16)] + ["!!!not_base64!!!"]
    r_b64 = _make_candidate([bad_b64])
    with pytest.raises(VideoFrameDecodeError):
        _ = r_b64[0]

    # Valid base64 but not an image
    not_img = base64.b64encode(b"plain text not a png").decode("ascii")
    bad_img = ["v_notimg", "meta"] + [_make_png_b64(i) for i in range(1, 16)] + [not_img]
    r_img = _make_candidate([bad_img])
    with pytest.raises(VideoFrameDecodeError):
        _ = r_img[0]


def test_candidate_reader_manifest_duplicate_out_of_order_and_missing():
    ok_frames = [_make_png_b64(i) for i in range(1, 17)]
    # Duplicate ID
    with pytest.raises(VideoManifestContractError):
        _make_candidate([["v1", "m"] + ok_frames, ["v1", "m"] + ok_frames])

    # Out-of-order manifest vs visual TSV
    with pytest.raises(VideoManifestContractError):
        _make_candidate(
            [["v1", "m"] + ok_frames, ["v2", "m"] + ok_frames],
            keys=["v2", "v1"],
        )

    # Missing row vs manifest
    with pytest.raises(VideoManifestContractError):
        _make_candidate(
            [["v1", "m"] + ok_frames],
            keys=["v1", "v2"],
            cap_rows=[["v1", json.dumps([{"caption": "a"}])], ["v2", json.dumps([{"caption": "b"}])]],
        )


def test_candidate_reader_preserves_explicit_single_image_mode():
    row = ["img_001", _make_png_b64(42)]
    reader = _make_candidate([row], modality="image")
    item = reader[0]
    assert item["is_video"] is False
    assert item["visual_route"] == "explicit_image_mode"
    assert item["image"].shape == (16, 3, 32, 32)
    assert item["image"][:, 0, 0, 0].tolist() == [42] * 16


def test_candidate_reader_online_video_decoding_and_failure():
    def _mock_decoder(path: str, start, end):
        if "missing" in path:
            return None
        return np.stack([np.full((3, 32, 32), i, dtype=np.uint8) for i in range(1, 17)], axis=0)

    row_ok = ["clips/demo.mp4", "clips/demo.mp4"]
    r_ok = _make_candidate([row_ok], online_decoder=_mock_decoder)
    item = r_ok[0]
    assert item["is_video"] is True
    assert item["visual_route"] == "online_video_decode"
    assert item["image"][:, 0, 0, 0].tolist() == list(range(1, 17))

    row_missing = ["clips/missing.mp4", "clips/missing.mp4"]
    r_miss = _make_candidate([row_missing], online_decoder=_mock_decoder)
    with pytest.raises(VideoFrameContractError):
        _ = r_miss[0]


def test_candidate_reader_composite_tsv_contract():
    ok_frames = [_make_png_b64(i) for i in range(1, 17)]
    row = ["video7000", "meta"] + ok_frames
    reader = _make_candidate(
        [row],
        keys=["shard0_video7000"],
        cap_rows=[["video7000", json.dumps([{"caption": "composite ok"}])]],
        is_composite=True,
    )
    assert reader[0]["image_id"] == "shard0_video7000"
    assert reader[0]["image"][:, 0, 0, 0].tolist() == list(range(1, 17))


def test_static_video_16_identical_valid_frames_not_flagged_corrupt(tmp_path: Path):
    """Static videos legitimately have identical frames; neither tool nor reader may mark them corrupt."""
    same_png = _make_png_b64(77)
    visual = tmp_path / "static_visual.tsv"
    ids = tmp_path / "ids.txt"
    ids.write_text("video_static\n", encoding="utf-8")
    visual.write_text("\t".join(["video_static", "meta"] + [same_png] * 16) + "\n", encoding="utf-8")

    inv = inspect_single_visual_tsv(visual, manifest=ids, expected_frames=16, decode_mode="all")
    assert inv["review"] is False
    assert inv["layout_status"] == "LAYOUT_PASS"
    assert inv["decode_status"] == "DECODE_PASS"
    assert inv["routes"]["video_branch_nonempty"] == 1
    # Without caption_tsv & loader verification, strict Scenario A must NOT be prematurely granted
    assert inv["impact_scenario"]["code"] == "B_INCOMPLETE_CERTIFICATION"

    reader = _make_candidate([["video_static", "meta"] + [same_png] * 16])
    item = reader[0]
    assert item["is_video"] is True and item["image"].shape == (16, 3, 32, 32)


def test_inventory_tool_yaml_single_online_composite_and_vidhalluc(tmp_path: Path):
    ok16 = [_make_png_b64(i) for i in range(1, 17)]
    # 1. Single TSV via YAML (MSR-VTT / MSVD layout) with mixed normal + short + corrupt + caption alignment
    vis = tmp_path / "test_16frames.tsv"
    cap = tmp_path / "test_caption.tsv"
    ids = tmp_path / "ordered_ids.txt"
    yml = tmp_path / "test_16frames.yaml"

    ids.write_text("v1\nv2\nv3\nv4\n", encoding="utf-8")
    vis.write_text(
        "\n".join(
            [
                "\t".join(["v1", "m"] + ok16),  # clean 16 frames
                "\t".join(["v2", "m"] + ok16[:15]),  # short 15 frames -> single_image_branch
                "\t".join(["v2", "m"] + ok16),  # duplicate_id
                "\t".join(["v_extra", "m"] + ok16[:8]),  # unknown_id + short 8 frames
                "\t".join(["v4", "m"] + ok16[:15] + ["!!!bad_b64!!!"]),  # corrupt frame in 16-frame row
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cap.write_text(
        "\n".join([f"{k}\t[]" for k in ("v1", "v2", "v3", "v4")]) + "\n",
        encoding="utf-8",
    )
    yml.write_text("img: test_16frames.tsv\ncaption: test_caption.tsv\ncomposite: false\n", encoding="utf-8")

    res = inspect_from_yaml(yml, manifest=ids, expected_frames=16, decode_mode="all")
    assert res["review"] is True
    assert res["routes"]["single_image_branch"] == 2
    assert res["counts"]["duplicate_id"] == 1
    assert res["counts"]["unknown_id"] == 1
    assert res["counts"]["missing_ids"] == 1  # v3 missing
    assert res["counts"]["corrupt_or_invalid_frame"] == 1
    assert res["caption_alignment"]["caption_row_count_mismatch"] == 1

    # 2. Online video path YAML
    vid_file = tmp_path / "clip1.mp4"
    vid_file.write_bytes(b"fake-mp4-header")
    vis_online = tmp_path / "online.tsv"
    vis_online.write_text(f"{vid_file}\t{vid_file}\nmissing.mp4\tmissing.mp4\n", encoding="utf-8")
    yml_online = tmp_path / "online.yaml"
    yml_online.write_text("img: online.tsv\ncomposite: false\n", encoding="utf-8")
    res_on = inspect_from_yaml(yml_online, expected_frames=16)
    assert res_on["routes"]["online_decode_branch"] == 2
    assert res_on["counts"]["missing_online_video_file"] == 1

    # 3. Composite TSV YAML
    shard0 = tmp_path / "shard0.tsv"
    shard1 = tmp_path / "shard1.tsv"
    shard0.write_text("\t".join(["c1", "m"] + ok16) + "\n", encoding="utf-8")
    shard1.write_text("\t".join(["c2", "m"] + ok16[:15]) + "\n", encoding="utf-8")
    tsv_list = tmp_path / "shards.tsvlist"
    tsv_list.write_text("shard0.tsv\nshard1.tsv\n", encoding="utf-8")
    linelist = tmp_path / "cap.linelist.tsv"
    linelist.write_text("0\t0\t0\n1\t0\t0\n", encoding="utf-8")
    yml_comp = tmp_path / "comp.yaml"
    yml_comp.write_text("img: shards.tsvlist\ncaption_linelist: cap.linelist.tsv\ncomposite: true\n", encoding="utf-8")
    res_comp = inspect_from_yaml(yml_comp, expected_frames=16)
    assert res_comp["mode"] == "composite_tsv"
    assert res_comp["routes"]["video_branch_nonempty"] == 1
    assert res_comp["routes"]["single_image_branch"] == 1
    assert res_comp["review"] is True

    # 4. P9 VidHalluc alignment check
    vh_man = tmp_path / "track_b_shared600_manifest.json"
    vh_ids = tmp_path / "vidhalluc_shared600_xclip_ids.txt"
    vh_mcq = tmp_path / "ach_mcq_shared600.json"
    vh_man.write_text(json.dumps([{"question_id": "q1", "video_id": "vh1"}, {"question_id": "q2", "video_id": "vh2"}]), encoding="utf-8")
    vh_ids.write_text("vh1\nvh2\n", encoding="utf-8")
    vh_mcq.write_text(json.dumps([{"question_id": "q1", "video_id": "vh1", "answer": "A"}, {"question_id": "q2", "video_id": "vh2", "answer": "B"}]), encoding="utf-8")
    res_vh = inspect_vidhalluc_alignment(vh_man, vh_ids, vh_mcq)
    assert res_vh["review"] is False and res_vh["order_exact_match"] is True


def test_section_2_1_strict_scenario_a_blocked_when_identity_or_decode_incomplete(tmp_path: Path):
    from FRAME_INVENTORY_TOOL import inspect_single_visual_tsv

    ok16 = [_make_png_b64(i) for i in range(1, 17)]
    vis = tmp_path / "clean.tsv"
    cap = tmp_path / "clean_cap.tsv"
    ids = tmp_path / "ids.txt"
    vis.write_text("\n".join(["\t".join([f"v{i}", "m"] + ok16) for i in range(1, 5)]) + "\n", encoding="utf-8")
    cap.write_text("\n".join([f"v{i}\t[]" for i in range(1, 5)]) + "\n", encoding="utf-8")
    ids.write_text("v1\nv2\nv3\nv4\n", encoding="utf-8")

    # Missing manifest + loader unverified + no decode -> CANNOT claim Scenario A!
    res_lax = inspect_single_visual_tsv(vis, manifest=None, caption_tsv=None, decode_mode="none", loader_identity_verified=False)
    assert res_lax["layout_status"] == "LAYOUT_PASS"
    assert res_lax["impact_scenario"]["code"] != "A"
    assert res_lax["identity_status"] == "UNKNOWN"

    # Full manifest + caption + loader verified + full decode -> strict PRODUCTION_CONTRACT_VERIFIED & Scenario A!
    res_strict = inspect_single_visual_tsv(
        vis,
        manifest=ids,
        caption_tsv=cap,
        decode_mode="all",
        expected_query_count=4,
        loader_identity_verified=True,
    )
    assert res_strict["layout_status"] == "LAYOUT_PASS"
    assert res_strict["decode_status"] == "DECODE_PASS"
    assert res_strict["identity_status"] == "IDENTITY_VERIFIED"
    assert res_strict["overall_verdict"] == "PRODUCTION_CONTRACT_VERIFIED"
    assert res_strict["impact_scenario"]["code"] == "A"


def test_section_2_2_sample_decode_and_pillow_missing_never_equals_image_valid(tmp_path: Path):
    from FRAME_INVENTORY_TOOL import inspect_single_visual_tsv

    ok16 = [_make_png_b64(i) for i in range(1, 17)]
    # Valid base64 syntax, but corrupt image payload inside a normal 16-frame row!
    bad_img_b64 = base64.b64encode(b"NOT_A_VALID_PNG_OR_JPEG_HEADER_12345").decode("ascii")
    vis = tmp_path / "normal_width_corrupt.tsv"
    vis.write_text(
        "\n".join(
            [
                "\t".join(["v1", "m"] + ok16),
                "\t".join(["v2", "m"] + ok16[:15] + [bad_img_b64]),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Without Pillow: valid base64 MUST NOT be reported as DECODE_PASS!
    res_nopil = inspect_single_visual_tsv(vis, decode_mode="all", pil_module=None)
    assert res_nopil["pillow_available"] is False
    assert res_nopil["decode_status"] == "BASE64_ONLY_NOT_IMAGE_VERIFIED"
    assert res_nopil["impact_scenario"]["code"] != "A"
    assert res_nopil["review"] is True

    # With Pillow under deterministic 'sample' mode (sample_size=2): catches normal-width corrupt image!
    res_sample = inspect_single_visual_tsv(vis, decode_mode="sample", sample_size=2, sample_seed=42)
    assert res_sample["counts"]["corrupt_or_invalid_frame"] == 1
    assert res_sample["decode_status"] == "REVIEW_REQUIRED"
    assert res_sample["impact_scenario"]["code"] != "A"

    # Clean sample mode NEVER masquerades as full 'all' decode
    vis_clean = tmp_path / "clean_sample.tsv"
    vis_clean.write_text("\n".join(["\t".join([f"v{i}", "m"] + ok16) for i in range(1, 11)]) + "\n", encoding="utf-8")
    res_clean_sample = inspect_single_visual_tsv(vis_clean, decode_mode="sample", sample_size=3, sample_seed=42)
    assert res_clean_sample["decode_status"] == "DECODE_PASS_SAMPLE_ONLY"
    assert res_clean_sample["decode_summary"]["n_normal_rows_decoded"] == 3


def test_section_2_3_four_tier_code_provenance_separation(tmp_path: Path):
    from FRAME_INVENTORY_TOOL import inspect_four_tier_code_provenance

    rec = tmp_path / "RUN_RECEIPT.json"
    rec.write_text(json.dumps({"task_id": "p0__test", "git_commit": "29ec97d"}), encoding="utf-8")
    fake_src = tmp_path / "vision_language_tsv.py"
    fake_src.write_text("# modified", encoding="utf-8")

    prov = inspect_four_tier_code_provenance([fake_src], historical_receipt_paths=[rec])
    assert "tier_1_github_frozen_reference" in prov
    assert "tier_2_server_disk_files" in prov
    assert prov["tier_3_resident_worker_live_code"]["status"] == "UNKNOWN_WITHOUT_LIVE_PROCESS_PROOF"
    assert prov["tier_4_historical_run_receipts"]["can_prove_historical_loader_from_disk_alone"] is False
    assert prov["tier_4_historical_run_receipts"]["n_receipts_inspected"] == 1


def test_section_2_4_p9_vidhalluc_600_questions_598_unique_videos_legitimate(tmp_path: Path):
    # Real P9 structure: 600 unique questions mapped to 598 unique videos (2 videos legitimately shared by 2 questions each!)
    items = []
    mcq = []
    for i in range(600):
        qid = f"ach_q_{i:04d}"
        if i == 598:
            vid = "vid_0000"  # legitimate shared video #1
        elif i == 599:
            vid = "vid_0001"  # legitimate shared video #2
        else:
            vid = f"vid_{i:04d}"
        items.append({"question_id": qid, "video_id": vid})
        mcq.append({"question_id": qid, "video_id": vid, "answer": "A" if i % 2 == 0 else "B"})

    man_p = tmp_path / "track_b_shared600_manifest.json"
    xclip_p = tmp_path / "vidhalluc_shared600_xclip_ids.txt"
    mcq_p = tmp_path / "ach_mcq_shared600.json"
    man_p.write_text(json.dumps(items), encoding="utf-8")
    xclip_p.write_text("\n".join(f"vid_{i:04d}" for i in range(598)) + "\n", encoding="utf-8")
    mcq_p.write_text(json.dumps(mcq), encoding="utf-8")

    res = inspect_vidhalluc_alignment(man_p, xclip_p, mcq_p, expected_questions=600, expected_unique_videos=598)
    assert res["status"] == "OK"
    assert res["review"] is False
    assert res["n_unique_questions"] == 600
    assert res["n_unique_videos"] == 598
    assert res["shared_videos_legitimate_many_to_one"] == {"vid_0000": 2, "vid_0001": 2}
    assert res["video_coverage_ok"] is True
    assert res["feature_order_matches_unique_manifest"] is True

    # Negative check: duplicate question_id MUST still be rejected!
    bad_items = list(items)
    bad_items[-1] = {"question_id": "ach_q_0000", "video_id": "vid_0001"}
    man_p.write_text(json.dumps(bad_items), encoding="utf-8")
    res_bad = inspect_vidhalluc_alignment(man_p, xclip_p, mcq_p, expected_questions=600, expected_unique_videos=598)
    assert res_bad["review"] is True
    assert "duplicate_or_conflicting_question_ids" in res_bad["problems"]


def test_section_2_5_p5_historical_calibration_audit_missing_and_coverage(tmp_path: Path):
    from FRAME_INVENTORY_TOOL import inspect_p5_historical_calibration

    # 1. Missing dir -> EVIDENCE_MISSING
    r_miss = inspect_p5_historical_calibration(tmp_path / "no_such_dir")
    assert r_miss["status"] == "EVIDENCE_MISSING"

    # 2. Dir with receipt but no calib_cand_* -> CALIB_CAND_EVIDENCE_MISSING
    p5_dir = tmp_path / "p5_adaptive"
    p5_dir.mkdir()
    (p5_dir / "P5_DEV300_CALIBRATION_RECEIPT.json").write_text(
        json.dumps({"best_dev300_cider": 64.4657, "selected_params": {"a": 0.22}}), encoding="utf-8"
    )
    r_nocand = inspect_p5_historical_calibration(p5_dir)
    assert r_nocand["status"] == "CALIB_CAND_EVIDENCE_MISSING"

    # 3. Incomplete calib_cand (only 1 sample) -> REVIEW_REQUIRED_COVERAGE_GAP
    dev_ids = [f"video{i}" for i in range(300)]
    c1 = p5_dir / "calib_cand_0"
    c1.mkdir()
    (c1 / "generated_captions.json").write_text(json.dumps([{"image_name": "video0", "prediction": "a"}]), encoding="utf-8")
    r_gap = inspect_p5_historical_calibration(p5_dir, dev300_ids=dev_ids)
    assert r_gap["status"] == "REVIEW_REQUIRED_COVERAGE_GAP"
    assert r_gap["candidates"][0]["n_missing_dev300"] == 299

    # 4. Exact 300 unique dev300 IDs -> VERIFIED_EXACT_DEV300
    (c1 / "generated_captions.json").write_text(
        json.dumps([{"image_name": vid, "prediction": "a"} for vid in dev_ids]), encoding="utf-8"
    )
    r_ok = inspect_p5_historical_calibration(p5_dir, dev300_ids=dev_ids)
    assert r_ok["status"] == "VERIFIED_EXACT_DEV300"
    assert r_ok["all_candidates_exact_dev300"] is True
