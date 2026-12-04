"""Targeted regression & adversarial tests for the 4 final acceptance-boundary patches.

Covers:
  1. P0-1: Strict Track A formal receipt binding (`validate_ext_track_a_formal_predictions`) across
     initial validation, safe resume (`run_e2_track_a_server`), and formal statistics (`run_e2_unified_analysis`).
     Adversarial: 1 modified caption with valid 2,990 IDs & old receipt MUST fail; valid file passes cleanly.
  2. P0-2: Fail-closed 7-historical-SHA verification, provenance-specific `expected_git_sha`
     (Package 2 history vs original D vs E1/E2), frozen manifest verification, and explicit `ok`/`error` checks.
  3. P1-3: Real `uarcap_direction_d.packager.package_delivery_directory` first-run PASS vs repeat-packaging
     self-reference drift diagnosis (`REPEAT_PACKAGING_SELF_REFERENCE_DRIFT:DELIVERY_MANIFEST.json`),
     verifiable remediation handoff, and zero tolerance for tampering any non-manifest delivery file.
  4. Real CPU integration test executing `run_ext_track_a_evcap_task` end-to-end with signature-faithful
     EVCap doubles (`EVCap.prompt_wrap`, `search.beam_search`, `vl_dataloader.make_data_loader`),
     verifying unchanged return values, atomic per-sample progress, receipt generation, and full hook
     restoration on exception.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from uarcap_direction_d.io_utils import atomic_write_json, atomic_write_jsonl, read_json, read_jsonl, resolve_git_sha, sha256_file
from uarcap_direction_d.packager import package_delivery_directory
from uarcap_direction_d_extension.full_queue_orchestrator import (
    _verify_delivery_sha256sums,
    check_original_direction_d_scientific_completion,
    check_required_historical_artifacts,
    prepare_safe_resume_or_attempt,
)
from uarcap_direction_d_extension.real_disp_pipeline import (
    REAL_DISP_TRACK_B_CONDITIONS,
    TRACK_A_FORMAL_RECEIPT_ARM_MAP,
    run_e2_track_a_server,
    run_e2_unified_analysis,
    validate_ext_track_a_formal_predictions,
)
from uarcap_direction_d_extension.track_a_ext_adapter import PROGRESS_FILENAME, run_ext_track_a_evcap_task
from uarcap_direction_d_extension.two_27b_pipeline import validate_ext_track_b_predictions

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_p0_p1_review_fixes import (
    DIR_D_ROOT,
    EXT_ROOT,
    FULL_CFG,
    _build_authentic_original_d_runtime,
    _build_p0_3_analysis_fixture,
    _write_valid_track_a_json,
    _write_valid_track_a_receipt,
)


# ---------------------------------------------------------------------------
# 1. P0: Formal Track A Prediction <-> Run Receipt Complete Binding
# ---------------------------------------------------------------------------

def test_boundary_1_track_a_formal_receipt_binding_adversarial_and_valid_reuse(tmp_path: Path) -> None:
    fx = _build_p0_3_analysis_fixture(tmp_path)
    ext_git_sha = resolve_git_sha(EXT_ROOT)
    rd_cap_p = EXT_ROOT / "manifests" / "TRACK_A_REAL_DISP_2990_CAP.json"
    rd_sims_p = EXT_ROOT / "manifests" / "TRACK_A_REAL_DISP_2990_SIMS.json"
    expected_keys = set(read_json(rd_cap_p).keys())

    pred_name = f"{Path(fx['cfg']['bn_paths']['evcap_checkpoint']).stem}_generated_captions.json".replace("train_", "eval_", 1)
    a7_dir = fx["e2_rt"] / "formal" / "track_a_real_disp"
    a7_pred = a7_dir / "eval_out" / pred_name
    a7_receipt = a7_dir / "run_receipt.json"

    # A. Valid file + complete receipt passes strict wrapper AND safe resume skips cleanly without re-inference!
    def _strict_val(p: Path) -> dict[str, Any]:
        return validate_ext_track_a_formal_predictions(
            p,
            expected_keys=expected_keys,
            receipt_path=a7_receipt,
            expected_arm="A7_REAL_DISP",
            expected_git_sha=ext_git_sha,
            expected_ext_cap_path=rd_cap_p,
            expected_ext_sims_path=rd_sims_p,
            require_sims_sha256=True,
        )

    ok_val = _strict_val(a7_pred)
    assert ok_val["passed"] is True, ok_val
    # Write prior VALIDATION_RECEIPT.json (as promote_validated_attempt does) -> safe resume skips cleanly!
    atomic_write_json(a7_dir / "VALIDATION_RECEIPT.json", ok_val)
    plan_ok = prepare_safe_resume_or_attempt(
        canonical_dir=a7_dir,
        pred_relpath=f"eval_out/{pred_name}",
        validate_fn=_strict_val,
    )
    assert plan_ok["action"] == "SKIP_VALIDATED"

    # B. Adversarial: keep ALL 2,990 video IDs & valid fields, modify ONE generated caption, keep old receipt!
    recs = read_json(a7_pred)
    recs[0]["prediction"] = "tampered single caption text after receipt"
    atomic_write_json(a7_pred, recs)

    bad_val = _strict_val(a7_pred)
    assert bad_val["passed"] is False
    assert any("PREDICTION_SHA256_MISMATCH_VS_RECEIPT" in e for e in bad_val["errors"])

    # Safe resume MUST NOT skip the tampered file (preserves it and creates isolated attempt dir)!
    plan_bad = prepare_safe_resume_or_attempt(
        canonical_dir=a7_dir,
        pred_relpath=f"eval_out/{pred_name}",
        validate_fn=_strict_val,
    )
    assert plan_bad["action"] == "RUN_ISOLATED_ATTEMPT"
    assert plan_bad["preserved_dir"] is not None

    # Formal statistics entrypoint MUST reject tampered A7_REAL_DISP!
    an_bad = run_e2_unified_analysis(
        ext_root=EXT_ROOT,
        config_path=fx["cfg_path"],
        e1_runtime_root=fx["e1_rt"],
        e2_runtime_root=fx["e2_rt"],
        allow_mock_fallback=False,
        allow_cider_mock_fallback=True,
        n_boot=20,
    )
    assert an_bad["track_a"]["status"] == "PENDING_OR_INVALID_INPUTS"
    assert any("PREDICTION_SHA256_MISMATCH_VS_RECEIPT" in m for m in an_bad["track_a"]["missing_or_invalid"])
    assert an_bad["overall_complete"] is False

    # C. Missing SIMS SHA or wrong arm/topn/smoke_limit MUST also fail
    rc_orig = read_json(a7_receipt)
    rc_no_sims = dict(rc_orig)
    rc_no_sims["prediction_sha256"] = sha256_file(a7_pred)
    rc_no_sims.pop("sim_scores_path_sha256", None)
    atomic_write_json(a7_receipt, rc_no_sims)
    bad_sims = validate_ext_track_a_formal_predictions(
        a7_pred,
        expected_keys=expected_keys,
        receipt_path=a7_receipt,
        expected_arm="A7_REAL_DISP",
        expected_git_sha=ext_git_sha,
        expected_ext_cap_path=rd_cap_p,
        expected_ext_sims_path=rd_sims_p,
        require_sims_sha256=True,
    )
    assert bad_sims["passed"] is False
    assert any("MISSING_OR_INVALID_RECEIPT_SIMS_SHA256" in e for e in bad_sims["errors"])


# ---------------------------------------------------------------------------
# 2. P0: Fail-Closed 7 Historical SHAs, Provenance Git SHAs, Manifests, ok/error
# ---------------------------------------------------------------------------

def test_boundary_2_wrong_source_git_sha_and_ok_error_consistency_rejected(tmp_path: Path) -> None:
    fx = _build_p0_3_analysis_fixture(tmp_path)
    # Exact 2,400 rows, exact item IDs, exact conditions, valid 40-hex git SHA — but WRONG provenance SHA!
    rd_p: Path = fx["qwen35_27b_rd"]
    rows = read_jsonl(rd_p)
    bogus_sha = "deadbeef" * 5
    for r in rows:
        r["source_git_sha"] = bogus_sha
    atomic_write_jsonl(rd_p, rows)

    res = run_e2_unified_analysis(
        ext_root=EXT_ROOT,
        config_path=fx["cfg_path"],
        e1_runtime_root=fx["e1_rt"],
        e2_runtime_root=fx["e2_rt"],
        allow_mock_fallback=False,
        allow_cider_mock_fallback=True,
        n_boot=20,
    )
    assert res["overall_complete"] is False
    assert "qwen35_27b" not in res["track_b"]["models_analyzed"]
    assert any("INVALID_OR_MISMATCHED_GIT_SHA" in m for m in res["track_b"]["models_pending"]["qwen35_27b"])

    # Explicit non-empty `error` field while `ok: True` MUST be rejected!
    tb_items = read_jsonl(EXT_ROOT / "manifests" / "EREAL_REAL_DISP_600_MANIFEST.jsonl")
    ext_sha = resolve_git_sha(EXT_ROOT)
    for r in rows:
        r["source_git_sha"] = ext_sha
    rows[0]["ok"] = True
    rows[0]["error"] = "vllm_transient_decode_error"
    atomic_write_jsonl(rd_p, rows)
    v_err = validate_ext_track_b_predictions(
        rd_p,
        model_key="qwen35_27b",
        expected_item_ids={str(it["item_id"]) for it in tb_items},
        expected_conditions=REAL_DISP_TRACK_B_CONDITIONS,
        correct_letter_by_item={str(it["item_id"]): str(it["correct_presented_letter"]).upper() for it in tb_items},
        require_real_backend=True,
        expected_git_sha=ext_sha,
    )
    assert v_err["passed"] is False
    assert any("OK_FALSE_ROWS" in e for e in v_err["errors"])


def test_boundary_2_missing_historical_sha_fails_closed(tmp_path: Path) -> None:
    fx = _build_p0_3_analysis_fixture(tmp_path)
    # Remove 1 of the 7 required historical SHAs -> MUST fail closed (never silently skip!)
    cfg = read_json(fx["cfg_path"])
    cfg["expected_historical_sha256_lf"].pop("frozen_ereal_qwen38")
    atomic_write_json(fx["cfg_path"], cfg)

    hist_chk = check_required_historical_artifacts(
        bn_paths=cfg["bn_paths"],
        expected_historical_sha256_lf=cfg["expected_historical_sha256_lf"],
        direction_d_root=DIR_D_ROOT,
    )
    assert hist_chk["all_ready"] is False
    assert "frozen_ereal_qwen38" in hist_chk["missing_or_invalid_expected_historical_shas"]
    assert hist_chk["track_b_historical"]["qwen38"]["ready"] is False

    res = run_e2_unified_analysis(
        ext_root=EXT_ROOT,
        config_path=fx["cfg_path"],
        e1_runtime_root=fx["e1_rt"],
        e2_runtime_root=fx["e2_rt"],
        allow_mock_fallback=False,
        allow_cider_mock_fallback=True,
        n_boot=20,
    )
    assert res["overall_complete"] is False
    assert "frozen_ereal_qwen38" in res["missing_or_invalid_expected_historical_shas"]
    assert any("MISSING_OR_INVALID_EXPECTED_HISTORICAL_SHAS" in e for e in res["global_gate_errors"])


def test_boundary_2_frozen_manifest_mismatch_fails_closed(tmp_path: Path) -> None:
    fx = _build_p0_3_analysis_fixture(tmp_path)
    # Clone extension manifests dir and corrupt 1 frozen manifest file
    fake_ext_root = tmp_path / "tampered_ext_root"
    shutil.copytree(EXT_ROOT / "manifests", fake_ext_root / "manifests")
    smoke_p = fake_ext_root / "manifests" / "TRACK_A_REAL_DISP_SMOKE8_VIDEO_IDS.txt"
    smoke_p.write_text(smoke_p.read_text(encoding="utf-8") + "\nTAMPERED_ID\n", encoding="utf-8")

    res = run_e2_unified_analysis(
        ext_root=fake_ext_root,
        config_path=fx["cfg_path"],
        e1_runtime_root=fx["e1_rt"],
        e2_runtime_root=fx["e2_rt"],
        expected_ext_git_sha=resolve_git_sha(EXT_ROOT),
        allow_mock_fallback=False,
        allow_cider_mock_fallback=True,
        n_boot=20,
    )
    assert res["overall_complete"] is False
    assert any("FROZEN_EXT_MANIFEST_MISMATCH" in e for e in res["global_gate_errors"])
    assert res["track_a"]["status"] == "PENDING_OR_INVALID_INPUTS"
    assert res["track_b"]["models_analyzed"] == []


# ---------------------------------------------------------------------------
# 3. P1: Original Direction D Repeat-Packaging Compatibility & Diagnosis
# ---------------------------------------------------------------------------

def test_boundary_3_real_packager_first_run_passes_and_repeat_run_diagnosed(tmp_path: Path) -> None:
    orig_rt, bn_paths = _build_authentic_original_d_runtime(tmp_path)
    delivery_dir = orig_rt / "delivery"

    # Remove helper-generated ledger files and invoke REAL original Direction D packager ONCE
    (delivery_dir / "DELIVERY_SHA256SUMS.txt").unlink()
    (delivery_dir / "DELIVERY_MANIFEST.json").unlink()
    package_delivery_directory(delivery_dir)

    first_ledger = _verify_delivery_sha256sums(delivery_dir)
    assert first_ledger["passed"] is True
    assert first_ledger["repeat_packaging_self_reference_detected"] is False
    first_sci = check_original_direction_d_scientific_completion(
        original_runtime_root=orig_rt, bn_paths=bn_paths, direction_d_root=DIR_D_ROOT
    )
    assert first_sci["scientifically_complete"] is True

    # Invoke REAL original packager a SECOND time on the same delivery_dir -> reproduces self-reference drift!
    package_delivery_directory(delivery_dir)
    second_ledger = _verify_delivery_sha256sums(delivery_dir)
    assert second_ledger["passed"] is False
    assert second_ledger["repeat_packaging_self_reference_detected"] is True
    assert "REPEAT_PACKAGING_SELF_REFERENCE_DRIFT:DELIVERY_MANIFEST.json" in second_ledger["mismatches"]
    assert second_ledger["non_manifest_mismatches"] == []
    assert second_ledger["remediation_handoff"]["all_other_delivery_files_verified"] is True

    # Tampering ANY OTHER delivery file alongside repeat packaging MUST NEVER be silently ignored!
    ta_an_p = delivery_dir / "TRACK_A_FORMAL_ANALYSIS.json"
    orig_ta_bytes = ta_an_p.read_bytes()
    ta_an_p.write_text('{"tampered": true}\n', encoding="utf-8")
    tampered_ledger = _verify_delivery_sha256sums(delivery_dir)
    assert tampered_ledger["passed"] is False
    assert tampered_ledger["remediation_handoff"]["all_other_delivery_files_verified"] is False
    assert "SHA_MISMATCH:TRACK_A_FORMAL_ANALYSIS.json" in tampered_ledger["non_manifest_mismatches"]

    # Restore tampered file and execute the documented independent remediation handoff -> returns to 100% PASS!
    ta_an_p.write_bytes(orig_ta_bytes)
    (delivery_dir / "DELIVERY_MANIFEST.json").unlink()
    (delivery_dir / "DELIVERY_SHA256SUMS.txt").unlink()
    package_delivery_directory(delivery_dir)
    fixed_ledger = _verify_delivery_sha256sums(delivery_dir)
    assert fixed_ledger["passed"] is True
    assert fixed_ledger["repeat_packaging_self_reference_detected"] is False


# ---------------------------------------------------------------------------
# 4. Real Integration Test of `run_ext_track_a_evcap_task` Observer Contract
# ---------------------------------------------------------------------------

def test_boundary_4_real_track_a_ext_adapter_observer_contract_and_exception_cleanup(tmp_path: Path) -> None:
    work_dir = tmp_path / "fake_evcap_work"
    (work_dir / "models").mkdir(parents=True, exist_ok=True)
    (work_dir / "dataset" / "msrvtt").mkdir(parents=True, exist_ok=True)

    # Signature-faithful EVCap CPU doubles matching real eval_evcap_fix_video_llama_xclip_msrvtt_fusion_gate_prompt5.py
    (work_dir / "models" / "__init__.py").write_text("", encoding="utf-8")
    (work_dir / "models" / "evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5.py").write_text(
        """
class EVCap:
    def prompt_wrap(self, img_embeds, atts_img, prompt_list, image_id, video_proj):
        return ("PROMPT_WRAP_OK", img_embeds, atts_img, prompt_list, tuple(image_id), video_proj)
""",
        encoding="utf-8",
    )
    (work_dir / "search.py").write_text(
        """
def beam_search(model, embeds, image_id=None):
    return [f"caption for {image_id}", "alt_beam"]
""",
        encoding="utf-8",
    )
    (work_dir / "dataset" / "__init__.py").write_text("", encoding="utf-8")
    (work_dir / "dataset" / "msrvtt" / "__init__.py").write_text("", encoding="utf-8")
    (work_dir / "dataset" / "msrvtt" / "vl_dataloader.py").write_text(
        """
def make_data_loader(*args, **kwargs):
    items = ["video1.mp4", "video2.mp4", "video3.mp4", "video4.mp4", "video5.mp4"]
    return iter(items), "selector"
""",
        encoding="utf-8",
    )

    progress_snapshots_p = tmp_path / "progress_snapshots.json"
    eval_script = work_dir / "eval_evcap_double.py"
    eval_script.write_text(
        f"""
import argparse, json, pathlib, sys
from dataset.msrvtt.vl_dataloader import make_data_loader
from models.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5 import EVCap
import search

ap = argparse.ArgumentParser()
ap.add_argument("--out_path", required=True)
ap.add_argument("--ckpt_name", required=True)
args, _ = ap.parse_known_args()

out_dir = pathlib.Path(args.out_path)
prog_p = out_dir.parent / "{PROGRESS_FILENAME}"
model = EVCap()
it, _ = make_data_loader()
predicts = []
snapshots = []

for vid in it:
    # Verify prompt_wrap return value is bit-for-bit unchanged by observer wrapper!
    pw_ret = model.prompt_wrap("E", "A", ["P"], [vid], "VP")
    assert pw_ret == ("PROMPT_WRAP_OK", "E", "A", ["P"], (vid,), "VP"), f"prompt_wrap altered: {{pw_ret}}"
    # Verify beam_search return value is bit-for-bit unchanged by observer wrapper!
    bs_ret = search.beam_search(model, pw_ret, image_id=vid)
    assert bs_ret == [f"caption for {{vid}}", "alt_beam"], f"beam_search altered: {{bs_ret}}"
    snap = json.loads(prog_p.read_text(encoding="utf-8"))
    snapshots.append({{"completed_samples": snap["completed_samples"], "last_image_id": snap["last_image_id"], "phase": snap["phase"]}})
    predicts.append({{"image_name": vid, "captions": ["gt1", "gt2"], "prediction": bs_ret[0]}})

pathlib.Path(r"{progress_snapshots_p}").write_text(json.dumps(snapshots), encoding="utf-8")
stem = pathlib.Path(args.ckpt_name).stem.replace("train_", "eval_", 1)
(out_dir / f"{{stem}}_generated_captions.json").write_text(json.dumps(predicts), encoding="utf-8")
""",
        encoding="utf-8",
    )

    ckpt_p = tmp_path / "train_evcap_cpu_double.pt"
    ckpt_p.write_bytes(b"fake_ckpt_bytes")
    ext_cap_p = tmp_path / "ext_cap.json"
    ext_cap_p.write_text('{"video1.mp4": [["c1"]]}', encoding="utf-8")
    ext_sims_p = tmp_path / "ext_sims.json"
    ext_sims_p.write_text('{"video1.mp4": [["c1"], [0.9]]}', encoding="utf-8")
    ids_p = tmp_path / "smoke3_ids.txt"
    ids_p.write_text("video1.mp4\nvideo2.mp4\nvideo3.mp4\n", encoding="utf-8")
    task_out = tmp_path / "task_out_ok"
    git_sha = "b" * 40

    # Clear any cached test-double module names before & after
    double_mods = [
        "dataset", "dataset.msrvtt", "dataset.msrvtt.vl_dataloader",
        "models", "models.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5",
        "search",
    ]
    for m in double_mods:
        sys.modules.pop(m, None)

    orig_cwd = os.getcwd()
    orig_argv = list(sys.argv)
    try:
        receipt = run_ext_track_a_evcap_task(
            evcap_work_dir=work_dir,
            eval_script=eval_script,
            canonical_checkpoint=ckpt_p,
            task_out_dir=task_out,
            arm_name="A7_REAL_DISP_DOUBLE",
            text_topn=7,
            visual_topn=1,
            test_yaml="test.yaml",
            ext_path=str(ext_cap_p),
            sim_scores_path=str(ext_sims_p),
            video_feature_dir="/tmp/feat",
            prompt_path="prompt.txt",
            llm_model="/tmp/vicuna",
            torch_home="/tmp/torch",
            hf_cache="/tmp/hf",
            smoke_limit=3,
            expected_video_ids_file=ids_p,
            record_visual_trace=False,
            source_git_sha=git_sha,
        )

        # 1. Per-sample progress incremented uniquely 1 -> 2 -> 3 BEFORE final JSON existed
        snaps = read_json(progress_snapshots_p)
        assert [s["completed_samples"] for s in snaps] == [1, 2, 3]
        assert [s["last_image_id"] for s in snaps] == ["video1.mp4", "video2.mp4", "video3.mp4"]
        assert snaps[0]["phase"] == "INFERENCING"
        assert snaps[2]["phase"] == "WRITING_FINAL_JSON"

        # 2. Final progress & receipt artifacts complete and bound by SHA-256
        final_prog = read_json(task_out / PROGRESS_FILENAME)
        assert final_prog["phase"] == "COMPLETED"
        assert final_prog["completed_samples"] == 3
        assert receipt["prediction_sha256"] == sha256_file(Path(receipt["prediction_file"]))
        assert receipt["ext_path_sha256"] == sha256_file(ext_cap_p)
        assert receipt["sim_scores_path_sha256"] == sha256_file(ext_sims_p)
        assert receipt["source_git_sha"] == git_sha
        assert (task_out / "run_receipt.json").exists()
        assert (task_out / "generated_captions.json").exists()

        # 3. Verify all wrapped hooks were restored cleanly
        evcap_mod = importlib.import_module("models.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5")
        search_mod = importlib.import_module("search")
        loader_mod = importlib.import_module("dataset.msrvtt.vl_dataloader")
        orig_pw = evcap_mod.EVCap.prompt_wrap
        orig_bs = search_mod.beam_search
        orig_mk = loader_mod.make_data_loader
        assert orig_pw.__name__ == "prompt_wrap"
        assert orig_bs.__name__ == "beam_search"
        assert orig_mk.__name__ == "make_data_loader"

        # 4. Exception path MUST restore every single wrapped function, sys.argv, and cwd!
        crash_script = work_dir / "eval_evcap_crash.py"
        crash_script.write_text('raise RuntimeError("SIMULATED_EVCAP_CRASH")\n', encoding="utf-8")
        with pytest.raises(RuntimeError, match="SIMULATED_EVCAP_CRASH"):
            run_ext_track_a_evcap_task(
                evcap_work_dir=work_dir,
                eval_script=crash_script,
                canonical_checkpoint=ckpt_p,
                task_out_dir=tmp_path / "task_out_crash",
                arm_name="A7_REAL_DISP_CRASH",
                text_topn=7,
                visual_topn=1,
                test_yaml="test.yaml",
                ext_path=str(ext_cap_p),
                sim_scores_path=str(ext_sims_p),
                video_feature_dir="/tmp/feat",
                prompt_path="prompt.txt",
                llm_model="/tmp/vicuna",
                torch_home="/tmp/torch",
                hf_cache="/tmp/hf",
                smoke_limit=3,
                source_git_sha=git_sha,
            )
        assert evcap_mod.EVCap.prompt_wrap is orig_pw
        assert search_mod.beam_search is orig_bs
        assert loader_mod.make_data_loader is orig_mk
        assert os.getcwd() == orig_cwd
        assert list(sys.argv) == orig_argv
    finally:
        for m in double_mods:
            sys.modules.pop(m, None)
        if str(work_dir) in sys.path:
            sys.path.remove(str(work_dir))


# ---------------------------------------------------------------------------
# 5. Real Original Direction D (`a47c2518`) Receipt Arm Mapping & Prompt Paths
# ---------------------------------------------------------------------------

def test_real_orig_d_receipt_arm_mapping_and_prompt_manifest_paths(tmp_path: Path) -> None:
    """Verify exact compatibility with real original Direction D (`a47c2518`) receipts (`track_a_swap_coh` /
    `track_a_swap_disp`), strict `A7_REAL_DISP` enforcement, and BN deployment prompt `sha256sum -c` paths."""
    assert TRACK_A_FORMAL_RECEIPT_ARM_MAP == {
        "A3_SWAP_COH": "track_a_swap_coh",
        "A4_SWAP_DISP": "track_a_swap_disp",
        "A7_REAL_DISP": "A7_REAL_DISP",
    }

    fx = _build_p0_3_analysis_fixture(tmp_path)
    # 1. Authentic original-D receipt arm names (`track_a_swap_coh` / `track_a_swap_disp`) with exact
    #    production `source_git_sha` (`42e2b63103fc62fc94ae2effe2f5556eb184768e`) and CAP SHA-256 pass cleanly!
    res_ok = run_e2_unified_analysis(
        ext_root=EXT_ROOT,
        config_path=fx["cfg_path"],
        e1_runtime_root=fx["e1_rt"],
        e2_runtime_root=fx["e2_rt"],
        allow_mock_fallback=False,
        allow_cider_mock_fallback=True,
        n_boot=20,
    )
    assert res_ok["track_a"]["status"] == "ANALYZED"
    assert res_ok["overall_complete"] is True
    ta_json = read_json(Path(res_ok["track_a"]["path"]))
    # Internal statistical analysis arm keys remain A3_SWAP_COH / A4_SWAP_DISP / A7_REAL_DISP
    assert {"A3_SWAP_COH", "A4_SWAP_DISP", "A7_REAL_DISP"}.issubset(set(ta_json["arm_mean_cider"].keys()))

    # 2. Swapped/mismatched arm on original-D receipt MUST fail with RECEIPT_ARM_MISMATCH!
    a3_rr_p = Path(fx["cfg"]["bn_paths"]["original_d_track_a_preds"]["A3_SWAP_COH"]).parent.parent / "run_receipt.json"
    a3_rr = read_json(a3_rr_p)
    orig_a3_arm = a3_rr["arm"]
    a3_rr["arm"] = "track_a_swap_disp"
    atomic_write_json(a3_rr_p, a3_rr)
    res_bad_a3 = run_e2_unified_analysis(
        ext_root=EXT_ROOT,
        config_path=fx["cfg_path"],
        e1_runtime_root=fx["e1_rt"],
        e2_runtime_root=fx["e2_rt"],
        allow_mock_fallback=False,
        allow_cider_mock_fallback=True,
        n_boot=20,
    )
    assert res_bad_a3["track_a"]["status"] == "PENDING_OR_INVALID_INPUTS"
    assert any("RECEIPT_ARM_MISMATCH" in m for m in res_bad_a3["track_a"]["missing_or_invalid"])
    a3_rr["arm"] = orig_a3_arm
    atomic_write_json(a3_rr_p, a3_rr)

    # 3. Fourth state A7_REAL_DISP STILL strictly requires arm == "A7_REAL_DISP"!
    a7_rr_p = fx["e2_rt"] / "formal" / "track_a_real_disp" / "run_receipt.json"
    a7_rr = read_json(a7_rr_p)
    a7_rr["arm"] = "track_a_real_disp"
    atomic_write_json(a7_rr_p, a7_rr)
    res_bad_a7 = run_e2_unified_analysis(
        ext_root=EXT_ROOT,
        config_path=fx["cfg_path"],
        e1_runtime_root=fx["e1_rt"],
        e2_runtime_root=fx["e2_rt"],
        allow_mock_fallback=False,
        allow_cider_mock_fallback=True,
        n_boot=20,
    )
    assert res_bad_a7["track_a"]["status"] == "PENDING_OR_INVALID_INPUTS"
    assert any("RECEIPT_ARM_MISMATCH" in m for m in res_bad_a7["track_a"]["missing_or_invalid"])

    # 4. Deployment prompt manifest verification paths match exact relative directories
    prompt_txt = (EXT_ROOT / "EXTENSION_SERVER_EXECUTION_PROMPT.md").read_text(encoding="utf-8")
    assert "cd /home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d\nsha256sum -c manifests/DIRECTION_D_MANIFEST_SHA256SUMS.txt" in prompt_txt
    assert "cd /home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension/manifests\nsha256sum -c EXTENSION_MANIFEST_SHA256SUMS.txt" in prompt_txt

