"""Real-call-path & real-BN-asset regression tests for:
  1. P0-1: Extension-native 27B replay equivalence gate (`verify_ext_track_b_replay_equivalence` &
     real `run_e1_replay_smoke_gate` execution for BOTH `qwen35_27b` and `qwen38` — NO mocked gate!).
  2. P0-2: Explicit per-task execution SHA binding (`42e2b631` orig D + `8c6f07ca` completed E2 +
     current fixed SHA E1 + separate analysis_code_git_sha), zero E2 GPU re-execution (`e2_gpu_calls == 0`),
     fail-fast protection of tampered E2 (never silently archived or re-run), and rejection of arbitrary SHAs.
  3. Real BN asset compatibility directly verified against all 14,990 real predictions, receipts,
     visual traces, smoke-30 files, and SHA256SUMS.txt extracted from commit `f467acee7442a4554a2f177653d81d4de0978bfe`.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from uarcap_direction_d.io_utils import (
    atomic_write_json,
    atomic_write_jsonl,
    read_json,
    read_jsonl,
    resolve_git_sha,
    sha256_file,
)
from uarcap_direction_d_extension.cli import main as cli_main
from uarcap_direction_d_extension.full_queue_orchestrator import (
    E2_TRACK_B_ORDER,
    EXIT_GATE_BLOCKED,
    EXIT_OK,
    run_e1_recovery_and_finalize,
)
from uarcap_direction_d_extension.protocol_ext import (
    COMPLETED_E2_PARTIAL_DELIVERY_COMMIT,
    COMPLETED_E2_REAL_EXECUTION_GIT_SHA,
    COMPLETED_E2_VERIFIED_SHA256,
    EXT_EXPECTED_REAL_BACKEND_MODES,
    EXT_TRACK_B_MODEL_IDS,
    ORIGINAL_D_FROZEN_GIT_SHA,
    TRACK_B_HISTORICAL_CONDITIONS,
    TRACK_B_SWAP_CONDITIONS,
)
from uarcap_direction_d_extension.real_disp_pipeline import (
    REAL_DISP_TRACK_B_CONDITIONS,
    run_e2_track_a_server,
    run_e2_track_b_server,
    run_e2_unified_analysis,
    verify_completed_e2_assets_strict,
)
from uarcap_direction_d_extension.two_27b_pipeline import (
    run_e1_replay_smoke_gate,
    sha256_lf_file,
    verify_ext_track_b_replay_equivalence,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_p0_p1_review_fixes import (
    DIR_D_ROOT,
    EXT_ROOT,
    FULL_CFG,
    _build_authentic_original_d_runtime,
    _build_p0_3_analysis_fixture,
    _make_track_b_rows,
    _write_valid_track_a_json,
    _write_valid_track_a_receipt,
)

REPO_ROOT = EXT_ROOT.parent.parent
E1_CFG = EXT_ROOT / "configs" / "two_27b_extension_config.json"


def _make_replay_rows(
    items: list[dict[str, Any]],
    *,
    model_key: str,
    conditions: tuple[str, ...] = ("R6_NEU_TOP1", "R6_NEG_TOP1"),
    git_sha: str,
    wrong_indices: set[int] | None = None,
) -> list[dict[str, Any]]:
    wrong_indices = wrong_indices or set()
    rows: list[dict[str, Any]] = []
    idx = 0
    for it in items:
        iid = str(it["item_id"])
        gt = str(it["correct_presented_letter"]).strip().upper()
        alt = next(c for c in ("A", "B", "C", "D") if c != gt)
        for cond in conditions:
            ans = alt if idx in wrong_indices else gt
            rows.append(
                {
                    "item_id": iid,
                    "condition": cond,
                    "model_id": EXT_TRACK_B_MODEL_IDS[model_key],
                    "backend_mode": EXT_EXPECTED_REAL_BACKEND_MODES[model_key],
                    "source_git_sha": git_sha,
                    "correct_letter": gt,
                    "parsed_letter": ans,
                    "is_correct": bool(ans == gt),
                    "ok": True,
                    "error": None,
                }
            )
            idx += 1
    return rows


def _write_e1_replay_fixture(tmp_path: Path) -> dict[str, Any]:
    e1_cfg = read_json(E1_CFG)
    rep_man = DIR_D_ROOT / "manifests" / "EREAL_DIRECTION_D_REPLAY20_MANIFEST.jsonl"
    rep_items = read_jsonl(rep_man)
    hist_dir = tmp_path / "hist_ereal"
    hist_dir.mkdir(parents=True, exist_ok=True)
    pkg2_sha = str(e1_cfg["parent_commits"]["pkg2_frozen_code"])

    hist_paths: dict[str, Path] = {}
    for m in ("qwen35_27b", "qwen38"):
        hp = hist_dir / f"ereal_{m}.jsonl"
        # Include all 6 historical conditions on the 20 replay items (120 rows)
        hrows = _make_replay_rows(
            rep_items,
            model_key=m,
            conditions=TRACK_B_HISTORICAL_CONDITIONS,
            git_sha=pkg2_sha,
        )
        atomic_write_jsonl(hp, hrows)
        e1_cfg["bn_paths"]["frozen_ereal_preds"][m] = str(hp)
        e1_cfg["expected_sha256"][f"frozen_ereal_{m}"] = sha256_lf_file(hp)
        hist_paths[m] = hp

    cfg_path = tmp_path / "e1_cfg_replay.json"
    atomic_write_json(cfg_path, e1_cfg)
    return {
        "cfg_path": cfg_path,
        "cfg": e1_cfg,
        "rep_items": rep_items,
        "hist_paths": hist_paths,
        "runtime_root": tmp_path / "e1_rt",
    }


def _parse_cmd_arg(cmd: list[str], flag: str) -> str:
    idx = cmd.index(flag)
    return cmd[idx + 1]


def _parse_cmd_conditions(cmd: list[str]) -> tuple[str, ...]:
    idx = cmd.index("--conditions")
    conds: list[str] = []
    for tok in cmd[idx + 1 :]:
        if tok.startswith("--"):
            break
        for part in tok.split(","):
            part = part.strip()
            if part:
                conds.append(part)
    return tuple(conds)


# ===========================================================================
# 1. P0-1 REAL CALL PATH: run_e1_replay_smoke_gate (NO mocked verification!)
# ===========================================================================

def test_p0_1_real_run_e1_replay_smoke_gate_both_27b_pass_and_stale_dir_archived(tmp_path: Path) -> None:
    fx = _write_e1_replay_fixture(tmp_path)
    cur_sha = resolve_git_sha(EXT_ROOT)
    rt: Path = fx["runtime_root"]

    # Pre-seed stale replay file from a DIFFERENT prior commit SHA (reproducing BN failed-run stale state!)
    stale_sha = "1" * 40 if cur_sha != "1" * 40 else "2" * 40
    stale_dir = rt / "gates" / "e1_replay_smoke" / "qwen35_27b"
    stale_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_jsonl(
        stale_dir / "predictions.jsonl",
        _make_replay_rows(fx["rep_items"], model_key="qwen35_27b", git_sha=stale_sha),
    )

    sub_calls: list[tuple[str, str]] = []

    def _fake_gpu_runner(cmd: list[str], **kwargs: Any) -> None:
        out_dir = Path(_parse_cmd_arg(cmd, "--out-dir"))
        model_id = _parse_cmd_arg(cmd, "--model-id")
        git_sha = _parse_cmd_arg(cmd, "--source-git-sha")
        conds = _parse_cmd_conditions(cmd)
        mkey = next(k for k, v in EXT_TRACK_B_MODEL_IDS.items() if v == model_id)
        sub_calls.append((mkey, git_sha))
        # Confirm stale predictions.jsonl was archived before v3_clean was invoked!
        assert not (out_dir / "predictions.jsonl").exists()
        atomic_write_jsonl(
            out_dir / "predictions.jsonl",
            _make_replay_rows(fx["rep_items"], model_key=mkey, conditions=conds, git_sha=git_sha),
        )

    receipt = run_e1_replay_smoke_gate(
        ext_root=EXT_ROOT,
        direction_d_root=DIR_D_ROOT,
        config_path=fx["cfg_path"],
        runtime_root=rt,
        subprocess_runner=_fake_gpu_runner,
    )
    assert receipt["overall_passed"] is True
    assert sub_calls == [("qwen35_27b", cur_sha), ("qwen38", cur_sha)]
    for m in ("qwen35_27b", "qwen38"):
        chk = receipt["checks"][f"e1_replay_{m}"]
        assert chk["passed"] is True
        assert chk["equivalence"]["n_compared"] == 40
        assert chk["equivalence"]["exact_answer_match_rate"] == 1.0
        assert chk["equivalence"]["historical_sha256_verified"] is True
    assert receipt["checks"]["e1_replay_qwen35_27b"]["preserved_stale_dir"] is not None

    # Re-running under the SAME git_sha cleanly reuses validated 40/40 replay with 0 GPU calls!
    sub_calls.clear()
    receipt2 = run_e1_replay_smoke_gate(
        ext_root=EXT_ROOT,
        direction_d_root=DIR_D_ROOT,
        config_path=fx["cfg_path"],
        runtime_root=rt,
        subprocess_runner=_fake_gpu_runner,
    )
    assert receipt2["overall_passed"] is True
    assert sub_calls == []
    assert receipt2["checks"]["e1_replay_qwen35_27b"]["reused_existing"] is True
    assert receipt2["checks"]["e1_replay_qwen38"]["reused_existing"] is True


@pytest.mark.parametrize(
    "fault_kind,expected_err_token",
    [
        ("match_below_95", "EXACT_ANSWER_MATCH_BELOW_MIN"),
        ("bad_backend", "BAD_BACKEND_ROWS"),
        ("wrong_model_id", "MODEL_ID_MISMATCH"),
        ("duplicate_replay_key", "REPLAY_DUPLICATE_KEYS"),
        ("missing_replay_key", "REPLAY_MISSING_KEYS"),
        ("gt_inconsistent", "GT_CONSISTENCY_MISMATCH"),
        ("runtime_error_row", "RUNTIME_ERROR_ROWS"),
        ("bad_git_sha", "GIT_SHA_MISMATCH"),
        ("duplicate_historical_key", "HISTORICAL_DUPLICATE_KEYS"),
        ("historical_sha_mismatch", "HISTORICAL_SHA256_MISMATCH"),
    ],
)
def test_p0_1_real_run_e1_replay_smoke_gate_adversarial_mutations_fail_cleanly(
    tmp_path: Path, fault_kind: str, expected_err_token: str
) -> None:
    fx = _write_e1_replay_fixture(tmp_path)
    rt: Path = fx["runtime_root"]

    if fault_kind == "duplicate_historical_key":
        hp = fx["hist_paths"]["qwen38"]
        hrows = read_jsonl(hp)
        hrows.append(dict(hrows[0]))
        atomic_write_jsonl(hp, hrows)
        # Update config SHA so duplicate-key detector itself triggers
        fx["cfg"]["expected_sha256"]["frozen_ereal_qwen38"] = sha256_lf_file(hp)
        atomic_write_json(fx["cfg_path"], fx["cfg"])
    elif fault_kind == "historical_sha_mismatch":
        hp = fx["hist_paths"]["qwen38"]
        hrows = read_jsonl(hp)
        hrows[0]["parsed_letter"] = next(c for c in ("A", "B", "C", "D") if c != hrows[0]["parsed_letter"])
        atomic_write_jsonl(hp, hrows)

    def _mutated_gpu_runner(cmd: list[str], **kwargs: Any) -> None:
        out_dir = Path(_parse_cmd_arg(cmd, "--out-dir"))
        model_id = _parse_cmd_arg(cmd, "--model-id")
        git_sha = _parse_cmd_arg(cmd, "--source-git-sha")
        conds = _parse_cmd_conditions(cmd)
        mkey = next(k for k, v in EXT_TRACK_B_MODEL_IDS.items() if v == model_id)

        wrong_idx = {0, 1, 2} if (fault_kind == "match_below_95" and mkey == "qwen38") else set()
        rows = _make_replay_rows(fx["rep_items"], model_key=mkey, conditions=conds, git_sha=git_sha, wrong_indices=wrong_idx)
        if mkey == "qwen38":
            if fault_kind == "bad_backend":
                rows[0]["backend_mode"] = "MOCK_SYNTHETIC_TEST"
            elif fault_kind == "wrong_model_id":
                rows[0]["model_id"] = EXT_TRACK_B_MODEL_IDS["qwen35_9b"]
            elif fault_kind == "duplicate_replay_key":
                rows.append(dict(rows[0]))
            elif fault_kind == "missing_replay_key":
                rows = rows[:-1]
            elif fault_kind == "gt_inconsistent":
                rows[0]["is_correct"] = not bool(rows[0]["is_correct"])
            elif fault_kind == "runtime_error_row":
                rows[0]["ok"] = False
                rows[0]["error"] = "vLLM_OOM"
            elif fault_kind == "bad_git_sha":
                rows[0]["source_git_sha"] = "deadbeef" * 5
        atomic_write_jsonl(out_dir / "predictions.jsonl", rows)

    with pytest.raises(RuntimeError, match="E1_REPLAY_SMOKE_GATE_FAILED"):
        run_e1_replay_smoke_gate(
            ext_root=EXT_ROOT,
            direction_d_root=DIR_D_ROOT,
            config_path=fx["cfg_path"],
            runtime_root=rt,
            subprocess_runner=_mutated_gpu_runner,
        )

    rec = read_json(rt / "gates" / "E1_REPLAY_SMOKE_GATE_RECEIPT.json")
    assert rec["overall_passed"] is False
    eq_errs = rec["checks"]["e1_replay_qwen38"]["equivalence"]["errors"]
    assert any(expected_err_token in e for e in eq_errs), f"Expected {expected_err_token} in {eq_errs}"


# ===========================================================================
# 2. P0-2 MIXED-PROVENANCE RECOVERY & ZERO E2 GPU RE-EXECUTION
# ===========================================================================

def _build_mixed_sha_recovery_fixture(tmp_path: Path) -> dict[str, Any]:
    """Build a realistic BN runtime snapshot matching f467acee:
      - Original D formal predictions & delivery: 42e2b631...
      - Completed E2 (14,990 formal rows + smoke8 + visual parity + smoke30 + receipts): 8c6f07ca...
      - Prior 3-model scoped partial E2_ANALYSIS on disk
      - E1 two-27B formal rows: NOT YET EXECUTED (0 rows)
    """
    orig_rt, orig_bn = _build_authentic_original_d_runtime(tmp_path / "orig_d_box")
    cfg = read_json(FULL_CFG)
    e1_cfg = read_json(E1_CFG)
    bn = cfg["bn_paths"]
    bn["direction_d_readonly_root"] = str(DIR_D_ROOT)
    bn["original_direction_d_runtime"] = str(orig_rt)
    bn["original_d_track_a_preds"] = orig_bn["original_d_track_a_preds"]
    bn["original_d_track_b_preds"] = orig_bn["original_d_track_b_preds"]

    rt_root = tmp_path / "ext_rt"
    e1_rt = rt_root / "e1_two_27b"
    e2_rt = rt_root / "e2_real_disp"
    hist_dir = tmp_path / "pkg2_hist"
    hist_dir.mkdir(parents=True, exist_ok=True)
    (e2_rt / "gates").mkdir(parents=True, exist_ok=True)
    (e2_rt / "analysis").mkdir(parents=True, exist_ok=True)

    # Historical Track A (A1, A2) + external_test_d7_cap
    rd_cap_p = EXT_ROOT / "manifests" / "TRACK_A_REAL_DISP_2990_CAP.json"
    rd_sims_p = EXT_ROOT / "manifests" / "TRACK_A_REAL_DISP_2990_SIMS.json"
    ta_keys = sorted(read_json(rd_cap_p).keys())
    a1_p = hist_dir / "A1.json"
    t7_p = hist_dir / "T7V1.json"
    d7_cap_p = REPO_ROOT / "external" / "external_test_d7_cap.json"
    d7_sims_p = REPO_ROOT / "external" / "external_test_d7_sims.json"
    _write_valid_track_a_json(a1_p, ta_keys, cap_text="a person plays guitar")
    _write_valid_track_a_json(t7_p, ta_keys, cap_text="a person plays guitar loudly")
    bn["frozen_A1_pred"] = str(a1_p)
    bn["frozen_T7V1_pred"] = str(t7_p)
    bn["external_test_d7_cap"] = str(d7_cap_p)
    bn["external_test_d7_sims"] = str(d7_sims_p)

    # Completed E2 preflight + Track A smoke8 + visual parity + Track A formal A7 (2,990 rows, SHA 8c6f07ca)
    atomic_write_json(e2_rt / "gates" / "E2_PREFLIGHT_RECEIPT.json", {"overall_passed": True})
    smoke8_ids = [
        x.strip()
        for x in (EXT_ROOT / "manifests" / "TRACK_A_REAL_DISP_SMOKE8_VIDEO_IDS.txt").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    for arm_dir_name, arm_name, cap_p in (
        ("track_a_t7v1_smoke8", "T7V1_SMOKE8", d7_cap_p),
        ("track_a_real_disp_smoke8", "A7_REAL_DISP_SMOKE8", rd_cap_p),
    ):
        sd = e2_rt / "gates" / arm_dir_name
        sd.mkdir(parents=True, exist_ok=True)
        trace_rows = [
            {
                "image_name": vid,
                "visual_topn": 1,
                "slot1_caption": "a person plays guitar",
                "selected_clip_id": "clip_0001",
                "slot1_sim_idx": 0,
                "slot1_sim_score": 0.25,
                "fused_external_sha256": "a" * 64,
            }
            for vid in smoke8_ids
        ]
        atomic_write_jsonl(sd / "visual_trace.jsonl", trace_rows)
        pred_s = sd / "generated_captions.json"
        _write_valid_track_a_json(pred_s, smoke8_ids, cap_text=f"smoke caption {arm_name}")
        atomic_write_json(
            sd / "run_receipt.json",
            {
                "arm": arm_name,
                "backend_mode": "EVCAP_VIDEOLLAMA_GPU_REAL",
                "is_synthetic_mock": False,
                "source_git_sha": COMPLETED_E2_REAL_EXECUTION_GIT_SHA,
                "ext_path_sha256": sha256_file(cap_p),
                "prediction_sha256": sha256_file(pred_s),
                "n_rows_written": len(smoke8_ids),
                "visual_trace_rows": len(smoke8_ids),
                "text_topn": 7,
                "visual_topn": 1,
                "smoke_limit": len(smoke8_ids),
            },
        )
    atomic_write_json(e2_rt / "gates" / "E2_TRACK_A_VISUAL_PARITY_RECEIPT.json", {"passed": True})

    pred_name = f"{Path(bn['evcap_checkpoint']).stem}_generated_captions.json".replace("train_", "eval_", 1)
    a7_dir = e2_rt / "formal" / "track_a_real_disp"
    a7_pred = a7_dir / "eval_out" / pred_name
    _write_valid_track_a_json(a7_pred, ta_keys, cap_text="real disp formal caption")
    _write_valid_track_a_receipt(
        a7_dir / "run_receipt.json",
        arm="A7_REAL_DISP",
        git_sha=COMPLETED_E2_REAL_EXECUTION_GIT_SHA,
        pred_path=a7_pred,
        ext_sha=sha256_file(rd_cap_p),
        sims_sha=sha256_file(rd_sims_p),
        n_rows=2990,
    )
    atomic_write_json(a7_dir / "VALIDATION_RECEIPT.json", {"passed": True})

    # Re-stamp authentic original D Track A (A3/A4) receipts & Track B (3 models) predictions with exact 42e2b631... SHA
    # (so both original D scientific completion AND unified 4-condition analysis pass with authentic provenance!)
    d_man_dir = DIR_D_ROOT / "manifests"
    for arm, rec_arm, cap_name in (
        ("A3_SWAP_COH", "track_a_swap_coh", "TRACK_A_SWAP_COH_2990_CAP.json"),
        ("A4_SWAP_DISP", "track_a_swap_disp", "TRACK_A_SWAP_DISP_2990_CAP.json"),
    ):
        ap = Path(bn["original_d_track_a_preds"][arm])
        _write_valid_track_a_receipt(
            ap.parent.parent / "run_receipt.json",
            arm=rec_arm,
            git_sha=ORIGINAL_D_FROZEN_GIT_SHA,
            pred_path=ap,
            ext_sha=sha256_file(d_man_dir / cap_name),
            sims_sha=None,
            n_rows=2990,
        )
    full_man = EXT_ROOT / "manifests" / "EREAL_REAL_DISP_600_MANIFEST.jsonl"
    smoke_man = EXT_ROOT / "manifests" / "EREAL_REAL_DISP_SMOKE30_MANIFEST.jsonl"
    full_items = read_jsonl(full_man)
    smoke_items = read_jsonl(smoke_man)
    for m3 in ("videollama", "mistral", "qwen35_9b"):
        live_p = Path(bn["original_d_track_b_preds"][m3])
        rows_m3 = _make_track_b_rows(full_items, model_key=m3, conditions=TRACK_B_SWAP_CONDITIONS, git_sha=ORIGINAL_D_FROZEN_GIT_SHA)
        atomic_write_jsonl(live_p, rows_m3)
        deliv_pred_p = orig_rt / "delivery" / "raw_predictions" / f"track_b_{m3}_predictions.jsonl"
        if deliv_pred_p.exists():
            atomic_write_jsonl(deliv_pred_p, rows_m3)
    # Also update DELIVERY_MANIFEST.json git_sha & refresh original D SHA-256 ledger cleanly
    orig_deliv = orig_rt / "delivery"
    dm_p = orig_deliv / "DELIVERY_MANIFEST.json"
    if dm_p.exists():
        dm = read_json(dm_p)
        dm["git_sha"] = ORIGINAL_D_FROZEN_GIT_SHA
        atomic_write_json(dm_p, dm)
        from uarcap_direction_d.packager import package_delivery_directory
        (orig_deliv / "DELIVERY_MANIFEST.json").unlink(missing_ok=True)
        (orig_deliv / "DELIVERY_SHA256SUMS.txt").unlink(missing_ok=True)
        package_delivery_directory(orig_deliv)

    # Historical E-Real (all 5 models) + Completed E2 Track B (5 x 2,400 = 12,000 rows + smoke30 + run_receipt, SHA 8c6f07ca)
    full_man_sha = sha256_lf_file(full_man)
    pkg2_sha = str(cfg["parent_commits"]["pkg2_frozen_code"])

    exp_hist_shas = {"frozen_A1_pred": sha256_lf_file(a1_p), "frozen_T7V1_pred": sha256_lf_file(t7_p)}
    bn["frozen_ereal_preds"] = {}
    for m in E2_TRACK_B_ORDER:
        hp = hist_dir / f"ereal_{m}.jsonl"
        atomic_write_jsonl(
            hp,
            _make_track_b_rows(full_items, model_key=m, conditions=TRACK_B_HISTORICAL_CONDITIONS, git_sha=pkg2_sha, include_real_meta=True),
        )
        bn["frozen_ereal_preds"][m] = str(hp)
        h_sha = sha256_lf_file(hp)
        exp_hist_shas[f"frozen_ereal_{m}"] = h_sha
        if m in ("qwen35_27b", "qwen38"):
            e1_cfg["bn_paths"]["frozen_ereal_preds"][m] = str(hp)
            e1_cfg["expected_sha256"][f"frozen_ereal_{m}"] = h_sha
        else:
            e1_cfg["bn_paths"]["optional_original_ereal_preds"][m] = str(hp)
            e1_cfg["bn_paths"]["optional_original_d_formal_preds"][m] = orig_bn["original_d_track_b_preds"][m]

        # E2 Track B smoke-30 (120 rows, SHA 8c6f07ca)
        s_dir = e2_rt / "gates" / f"track_b_real_disp_smoke30_{m}"
        atomic_write_jsonl(
            s_dir / "predictions.jsonl",
            _make_track_b_rows(smoke_items, model_key=m, conditions=REAL_DISP_TRACK_B_CONDITIONS, git_sha=COMPLETED_E2_REAL_EXECUTION_GIT_SHA),
        )
        atomic_write_json(s_dir / "VALIDATION_RECEIPT.json", {"passed": True})

        # E2 Track B formal (2,400 rows + run_receipt.json + VALIDATION_RECEIPT.json, SHA 8c6f07ca)
        f_dir = e2_rt / "formal" / f"track_b_real_disp_{m}"
        atomic_write_jsonl(
            f_dir / "predictions.jsonl",
            _make_track_b_rows(full_items, model_key=m, conditions=REAL_DISP_TRACK_B_CONDITIONS, git_sha=COMPLETED_E2_REAL_EXECUTION_GIT_SHA),
        )
        atomic_write_json(
            f_dir / "run_receipt.json",
            {
                "status": "COMPLETED",
                "backend_mode": EXT_EXPECTED_REAL_BACKEND_MODES[m],
                "model_id": EXT_TRACK_B_MODEL_IDS[m],
                "manifest_file_sha256": full_man_sha,
                "source_git_sha": COMPLETED_E2_REAL_EXECUTION_GIT_SHA,
                "conditions": list(REAL_DISP_TRACK_B_CONDITIONS),
                "n_rows_written": 2400,
                "n_error": 0,
                "dry_run": False,
            },
        )
        atomic_write_json(f_dir / "VALIDATION_RECEIPT.json", {"passed": True})

    # Pre-existing 3-model scoped partial E2_ANALYSIS (must be archived cleanly during recovery!)
    atomic_write_json(
        e2_rt / "analysis" / "E2_UNIFIED_ANALYSIS_SUMMARY.json",
        {"overall_complete": False, "track_b": {"status": "ANALYZED_PARTIAL_SCOPED", "models_analyzed": ["videollama", "mistral", "qwen35_9b"]}},
    )
    atomic_write_json(rt_root / "PARTIAL_FAILURE_RECEIPT.json", {"status": "PARTIAL_FAILURE", "source_git_sha": COMPLETED_E2_REAL_EXECUTION_GIT_SHA})

    cfg["expected_historical_sha256_lf"] = exp_hist_shas
    full_cfg_p = tmp_path / "full_cfg_recovery.json"
    e1_cfg_p = tmp_path / "e1_cfg_recovery.json"
    atomic_write_json(full_cfg_p, cfg)
    atomic_write_json(e1_cfg_p, e1_cfg)
    return {
        "full_cfg_path": full_cfg_p,
        "e1_cfg_path": e1_cfg_p,
        "rt_root": rt_root,
        "e1_rt": e1_rt,
        "e2_rt": e2_rt,
        "orig_rt": orig_rt,
        "full_items": full_items,
        "a7_pred": a7_pred,
    }


def test_p0_2_mixed_sha_recovery_zero_e2_gpu_calls_and_complete_5model_analysis(tmp_path: Path) -> None:
    fx = _build_mixed_sha_recovery_fixture(tmp_path)
    cur_sha = resolve_git_sha(EXT_ROOT)
    e1_rt: Path = fx["e1_rt"]
    e2_rt: Path = fx["e2_rt"]
    rt_root: Path = fx["rt_root"]

    # 1. Verify E2 standalone protection: run_e2_track_a_server & run_e2_track_b_server execute ZERO GPU calls!
    e2_gpu_calls: list[str] = []

    def _forbid_e2_gpu(*args: Any, **kwargs: Any) -> None:
        e2_gpu_calls.append("FORBIDDEN_E2_GPU_CALL")
        raise AssertionError("E2 GPU execution MUST NOT be called when completed E2 assets are valid!")

    ta_skip = run_e2_track_a_server(
        ext_root=EXT_ROOT,
        config_path=fx["full_cfg_path"],
        runtime_root=e2_rt,
        expected_existing_git_sha=COMPLETED_E2_REAL_EXECUTION_GIT_SHA,
        protect_existing_e2=True,
        subprocess_runner=_forbid_e2_gpu,
    )
    assert ta_skip["status"] == "COMPLETED_SKIPPED_EXISTING"

    tb_skip = run_e2_track_b_server(
        ext_root=EXT_ROOT,
        config_path=fx["full_cfg_path"],
        runtime_root=e2_rt,
        expected_existing_git_sha=COMPLETED_E2_REAL_EXECUTION_GIT_SHA,
        protect_existing_e2=True,
        subprocess_runner=_forbid_e2_gpu,
    )
    assert tb_skip["overall_status"] == "COMPLETED"
    assert all(v["status"] == "COMPLETED_SKIPPED_EXISTING" for v in tb_skip["models"].values())
    assert e2_gpu_calls == []

    # 2. Run dedicated recovery orchestrator (`run_e1_recovery_and_finalize`) with REAL E1 gates, REAL E2 asset verifier,
    #    REAL E1 analysis, and REAL unified 5-model E2 analysis!
    def _write_e1_formal_for_recovery() -> dict[str, Any]:
        for m in ("qwen35_27b", "qwen38"):
            f_dir = e1_rt / "formal" / f"e1_track_b_{m}"
            atomic_write_jsonl(
                f_dir / "predictions.jsonl",
                _make_track_b_rows(fx["full_items"], model_key=m, conditions=TRACK_B_SWAP_CONDITIONS, git_sha=cur_sha),
            )
            atomic_write_json(f_dir / "VALIDATION_RECEIPT.json", {"passed": True})
        return {
            "phase": "COMPLETED",
            "tasks": {
                "e1_track_b_qwen35_27b": {"status": "COMPLETED", "retries": 0, "validation": {"passed": True, "n_rows": 4800}},
                "e1_track_b_qwen38": {"status": "COMPLETED", "retries": 0, "validation": {"passed": True, "n_rows": 4800}},
            },
        }

    rep_items = read_jsonl(DIR_D_ROOT / "manifests" / "EREAL_DIRECTION_D_REPLAY20_MANIFEST.jsonl")

    def _e1_replay_runner(cmd: list[str], **kwargs: Any) -> None:
        out_dir = Path(_parse_cmd_arg(cmd, "--out-dir"))
        model_id = _parse_cmd_arg(cmd, "--model-id")
        git_sha = _parse_cmd_arg(cmd, "--source-git-sha")
        conds = _parse_cmd_conditions(cmd)
        mkey = next(k for k, v in EXT_TRACK_B_MODEL_IDS.items() if v == model_id)
        atomic_write_jsonl(
            out_dir / "predictions.jsonl",
            _make_replay_rows(rep_items, model_key=mkey, conditions=conds, git_sha=git_sha),
        )

    receipt, rc = run_e1_recovery_and_finalize(
        ext_root=EXT_ROOT,
        direction_d_root=DIR_D_ROOT,
        e1_config_path=fx["e1_cfg_path"],
        full_config_path=fx["full_cfg_path"],
        runtime_root=rt_root,
        expected_e2_git_sha=COMPLETED_E2_REAL_EXECUTION_GIT_SHA,
        allow_cider_mock_fallback=True,
        n_boot=40,
        stage_hooks={
            "wait_original_d": lambda: {"ready": True},
            "e1_preflight": lambda: {"overall_passed": True, "status": "PREFLIGHT_PASS"},
            "e1_replay_smoke": lambda: run_e1_replay_smoke_gate(
                ext_root=EXT_ROOT,
                direction_d_root=DIR_D_ROOT,
                config_path=fx["e1_cfg_path"],
                runtime_root=e1_rt,
                subprocess_runner=_e1_replay_runner,
            ),
            "e1_swap_smoke": lambda: {"overall_passed": True},
            "e1_formal_queue": _write_e1_formal_for_recovery,
        },
    )

    assert rc == EXIT_OK, receipt
    assert receipt["status"] == "COMPLETED"
    assert (rt_root / "FINAL_COMPLETION_RECEIPT.json").exists()
    assert not (rt_root / "PARTIAL_FAILURE_RECEIPT.json").exists()  # archived cleanly!
    assert receipt["e2_protection_summary"]["e2_gpu_reexecutions"] == 0
    assert receipt["e2_protection_summary"]["verified_e2_formal_rows"] == 14990

    # Verify all 13 E2 execution stages are recorded as SKIPPED_VALIDATED in FULL_EXTENSION_QUEUE_STATE.json
    state = read_json(rt_root / "FULL_EXTENSION_QUEUE_STATE.json")
    for sid in (
        ["e2_preflight", "e2_track_a_smoke", "e2_track_a_formal"]
        + [f"e2_track_b_smoke_{m}" for m in E2_TRACK_B_ORDER]
        + [f"e2_track_b_formal_{m}" for m in E2_TRACK_B_ORDER]
    ):
        assert state["stages"][sid]["status"] == "SKIPPED_VALIDATED", f"Expected SKIPPED_VALIDATED for {sid}"

    # Verify separate provenance SHAs & archived prior partial 3-model analysis!
    an_sum = read_json(e2_rt / "analysis" / "E2_UNIFIED_ANALYSIS_SUMMARY.json")
    assert an_sum["overall_complete"] is True
    assert an_sum["complete_5model_claim_permitted"] is True
    assert an_sum["archived_prior_analysis_dir"] is not None
    assert Path(an_sum["archived_prior_analysis_dir"]).exists()
    prov = an_sum["provenance_git_shas"]
    assert prov["analysis_code_git_sha"] == cur_sha
    assert prov["original_direction_d"] == ORIGINAL_D_FROZEN_GIT_SHA
    assert prov["e1_two_27b_execution"] == cur_sha
    assert prov["e2_real_disp_execution"] == COMPLETED_E2_REAL_EXECUTION_GIT_SHA


def test_p0_2_corrupted_protected_e2_blocks_immediately_never_archives_or_reruns(tmp_path: Path) -> None:
    fx = _build_mixed_sha_recovery_fixture(tmp_path)
    # Tamper 1 caption in protected Track A A7_REAL_DISP (keep old receipt!)
    a7_pred: Path = fx["a7_pred"]
    recs = read_json(a7_pred)
    recs[0]["prediction"] = "tampered caption"
    atomic_write_json(a7_pred, recs)
    tampered_sha = sha256_file(a7_pred)

    e1_called = {"called": False}
    receipt, rc = run_e1_recovery_and_finalize(
        ext_root=EXT_ROOT,
        direction_d_root=DIR_D_ROOT,
        e1_config_path=fx["e1_cfg_path"],
        full_config_path=fx["full_cfg_path"],
        runtime_root=fx["rt_root"],
        expected_e2_git_sha=COMPLETED_E2_REAL_EXECUTION_GIT_SHA,
        stage_hooks={
            "wait_original_d": lambda: {"ready": True},
            "e1_preflight": lambda: e1_called.__setitem__("called", True) or {"overall_passed": True},
        },
    )
    assert rc == EXIT_GATE_BLOCKED
    assert receipt["status"] == "BLOCKED_BY_GATE"
    assert receipt["e2_protection_summary"]["e2_gpu_reexecutions"] == 0
    assert e1_called["called"] is False
    # Protected file MUST NOT have been archived, moved, or overwritten!
    assert a7_pred.exists() and sha256_file(a7_pred) == tampered_sha
    assert not (a7_pred.parent.parent / "attempts").exists()


def test_p0_2_arbitrary_or_mixed_e2_git_sha_strictly_rejected(tmp_path: Path) -> None:
    fx = _build_mixed_sha_recovery_fixture(tmp_path)
    cur_sha = resolve_git_sha(EXT_ROOT)
    # Write valid E1 formal predictions under cur_sha
    for m in ("qwen35_27b", "qwen38"):
        atomic_write_jsonl(
            fx["e1_rt"] / "formal" / f"e1_track_b_{m}" / "predictions.jsonl",
            _make_track_b_rows(fx["full_items"], model_key=m, conditions=TRACK_B_SWAP_CONDITIONS, git_sha=cur_sha),
        )

    # Case A: Arbitrary 40-hex SHA injected into 1 E2 model MUST BE REJECTED!
    q38_rd = fx["e2_rt"] / "formal" / "track_b_real_disp_qwen38" / "predictions.jsonl"
    rows = read_jsonl(q38_rd)
    rows[0]["source_git_sha"] = "a" * 40
    atomic_write_jsonl(q38_rd, rows)

    an_res = run_e2_unified_analysis(
        ext_root=EXT_ROOT,
        config_path=fx["full_cfg_path"],
        e1_runtime_root=fx["e1_rt"],
        e2_runtime_root=fx["e2_rt"],
        orig_d_runtime_root=fx["orig_rt"],
        expected_orig_d_git_sha=ORIGINAL_D_FROZEN_GIT_SHA,
        expected_e1_git_sha=cur_sha,
        expected_e2_git_sha=COMPLETED_E2_REAL_EXECUTION_GIT_SHA,
        allow_cider_mock_fallback=True,
        n_boot=20,
    )
    assert an_res["overall_complete"] is False
    assert "qwen38" not in an_res["track_b"]["models_analyzed"]
    assert any("INVALID_OR_MISMATCHED_GIT_SHA" in e for e in an_res["track_b"]["models_pending"]["qwen38"])


# ===========================================================================
# 3. DIRECT COMPATIBILITY VERIFICATION AGAINST REAL BN ASSETS IN f467acee
# ===========================================================================

def _git_extract_blob(commit: str, repo_relpath: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", f"{commit}:{repo_relpath}"],
        check=True,
        capture_output=True,
    )
    dst.write_bytes(proc.stdout)


def test_real_bn_f467acee_all_14990_e2_assets_and_qwen35_27b_replay_compatible(tmp_path: Path) -> None:
    """Directly extract the REAL 14,990 E2 formal predictions, receipts, visual traces, smoke-30 files,
    and real BN qwen35_27b replay predictions from commit `f467acee7442a4554a2f177653d81d4de0978bfe`,
    and verify 100% pass through `verify_completed_e2_assets_strict(..., verify_sha256_ledger=True)`
    and `verify_ext_track_b_replay_equivalence`!
    """
    # Confirm f467acee is present in local git object store
    chk_commit = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "-e", f"{COMPLETED_E2_PARTIAL_DELIVERY_COMMIT}^{{commit}}"],
        capture_output=True,
    )
    if chk_commit.returncode != 0:
        pytest.skip(f"Commit {COMPLETED_E2_PARTIAL_DELIVERY_COMMIT} not fetched locally")

    prefix = "research/uarcap_direction_d_extension/results/extension_partial_20261205"
    e2_rt = tmp_path / "real_bn_e2_rt"

    # Extract all canonical E2 files from f467acee into e2_rt matching BN runtime layout
    pred_name = "eval_evcap_top7_bs1_load_video_feature_sim_score_cross_fusion_gate_not_share_linear_prompt5_review_generated_captions.json"
    file_pairs = [
        (f"{prefix}/E2_GATES/E2_PREFLIGHT_RECEIPT.json", e2_rt / "gates" / "E2_PREFLIGHT_RECEIPT.json"),
        (f"{prefix}/E2_GATES/E2_TRACK_A_VISUAL_PARITY_RECEIPT.json", e2_rt / "gates" / "E2_TRACK_A_VISUAL_PARITY_RECEIPT.json"),
        (f"{prefix}/E2_GATES/track_a_t7v1_smoke8/run_receipt.json", e2_rt / "gates" / "track_a_t7v1_smoke8" / "run_receipt.json"),
        (f"{prefix}/E2_GATES/track_a_t7v1_smoke8/visual_trace.jsonl", e2_rt / "gates" / "track_a_t7v1_smoke8" / "visual_trace.jsonl"),
        (f"{prefix}/E2_GATES/track_a_t7v1_smoke8/generated_captions.json", e2_rt / "gates" / "track_a_t7v1_smoke8" / "generated_captions.json"),
        (f"{prefix}/E2_GATES/track_a_real_disp_smoke8/run_receipt.json", e2_rt / "gates" / "track_a_real_disp_smoke8" / "run_receipt.json"),
        (f"{prefix}/E2_GATES/track_a_real_disp_smoke8/visual_trace.jsonl", e2_rt / "gates" / "track_a_real_disp_smoke8" / "visual_trace.jsonl"),
        (f"{prefix}/E2_GATES/track_a_real_disp_smoke8/generated_captions.json", e2_rt / "gates" / "track_a_real_disp_smoke8" / "generated_captions.json"),
        (f"{prefix}/E2_FORMAL/track_a_real_disp/eval_out/{pred_name}", e2_rt / "formal" / "track_a_real_disp" / "eval_out" / pred_name),
        (f"{prefix}/E2_FORMAL/track_a_real_disp/run_receipt.json", e2_rt / "formal" / "track_a_real_disp" / "run_receipt.json"),
    ]
    for m in E2_TRACK_B_ORDER:
        file_pairs.extend(
            [
                (f"{prefix}/E2_FORMAL/track_b_real_disp_{m}/predictions.jsonl", e2_rt / "formal" / f"track_b_real_disp_{m}" / "predictions.jsonl"),
                (f"{prefix}/E2_FORMAL/track_b_real_disp_{m}/run_receipt.json", e2_rt / "formal" / f"track_b_real_disp_{m}" / "run_receipt.json"),
                (f"{prefix}/E2_GATES/track_b_real_disp_smoke30_{m}/predictions.jsonl", e2_rt / "gates" / f"track_b_real_disp_smoke30_{m}" / "predictions.jsonl"),
            ]
        )

    for repo_rel, dst in file_pairs:
        _git_extract_blob(COMPLETED_E2_PARTIAL_DELIVERY_COMMIT, repo_rel, dst)

    cfg = read_json(FULL_CFG)
    cfg["bn_paths"]["direction_d_readonly_root"] = str(DIR_D_ROOT)
    cfg["bn_paths"]["external_test_d7_cap"] = str(REPO_ROOT / "external" / "external_test_d7_cap.json")
    cfg_p = tmp_path / "cfg_real_bn.json"
    atomic_write_json(cfg_p, cfg)

    # 1. Verify ALL 14,990 real BN formal predictions + receipts + visual parity + exact SHA-256 ledger!
    ver = verify_completed_e2_assets_strict(
        ext_root=EXT_ROOT,
        config_path=cfg_p,
        e2_runtime_root=e2_rt,
        expected_e2_git_sha=COMPLETED_E2_REAL_EXECUTION_GIT_SHA,
        require_smoke30=True,
        require_track_b_run_receipts=True,
        verify_sha256_ledger=True,
        expected_sha256_ledger=COMPLETED_E2_VERIFIED_SHA256,
    )
    assert ver["passed"] is True, f"Real BN E2 asset verification failed: {ver['errors']}"
    assert ver["total_verified_e2_formal_rows"] == 14990
    assert ver["sha256_ledger_check"]["passed"] is True
    assert ver["sha256_ledger_check"]["n_files_checked"] == len(COMPLETED_E2_VERIFIED_SHA256)

    # Also verify CLI `verify-e2-assets` returns exit code 0 on real BN assets!
    rc_cli = cli_main(
        [
            "verify-e2-assets",
            "--ext-root", str(EXT_ROOT),
            "--config", str(cfg_p),
            "--e2-runtime-root", str(e2_rt),
            "--e2-expected-git-sha", COMPLETED_E2_REAL_EXECUTION_GIT_SHA,
            "--verify-sha256-ledger",
        ]
    )
    assert rc_cli == EXIT_OK

    # 2. Verify REAL BN qwen35_27b 40-row replay predictions file from f467acee parses & passes our new replay gate!
    real_replay_p = tmp_path / "real_bn_qwen35_27b_replay.jsonl"
    _git_extract_blob(
        COMPLETED_E2_PARTIAL_DELIVERY_COMMIT,
        f"{prefix}/e1_two_27b/gates/e1_replay_smoke/qwen35_27b/predictions.jsonl",
        real_replay_p,
    )
    real_replay_rows = read_jsonl(real_replay_p)
    assert len(real_replay_rows) == 40
    rep_items = read_jsonl(DIR_D_ROOT / "manifests" / "EREAL_DIRECTION_D_REPLAY20_MANIFEST.jsonl")
    rep_ids = {str(it["item_id"]) for it in rep_items}
    rep_gt = {str(it["item_id"]): str(it["correct_presented_letter"]).strip().upper() for it in rep_items}

    eq_real = verify_ext_track_b_replay_equivalence(
        model_key="qwen35_27b",
        replay_rows=real_replay_rows,
        historical_rows=real_replay_rows,  # schema & self-equivalence verification against real BN row structure
        expected_item_ids=rep_ids,
        expected_conditions=("R6_NEU_TOP1", "R6_NEG_TOP1"),
        correct_letter_by_item=rep_gt,
        expected_git_sha=COMPLETED_E2_REAL_EXECUTION_GIT_SHA,
        require_real_backend=True,
        min_exact_answer_match=0.95,
        min_parse_rate=0.98,
    )
    assert eq_real["passed"] is True, eq_real
    assert eq_real["n_compared"] == 40
    assert eq_real["parse_rate"] == 1.0
