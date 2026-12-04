"""Production contract, historical Package 2 reuse, tokenizer audit, and E2E mock tests for Task E1 (Two 27B models)."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
EXT_ROOT = REPO_ROOT / "research" / "uarcap_direction_d_extension"
D_ROOT = REPO_ROOT / "research" / "uarcap_direction_d"
PKG2_FORMAL = REPO_ROOT / "research" / "uarcap_pkg2_strengthening" / "results" / "formal_20261204" / "formal"
LOCAL_QWEN_TOK = Path(r"D:\Antigravity\UARCap_Direction_D_Development\server_handoff_019a9a61\07_TOKENIZERS\qwen3.5-9b")

for p in (EXT_ROOT / "src", D_ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from uarcap_direction_d.io_utils import atomic_write_jsonl, read_json, read_jsonl
from uarcap_direction_d.tokenizer_audit import load_real_hf_tokenizer
from uarcap_direction_d_extension.ext_watchdog import run_ext_watchdog_patrol
from uarcap_direction_d_extension.protocol_ext import (
    ALL_FIVE_TRACK_B_MODELS,
    E1_MODELS,
    EXT_EXPECTED_REAL_BACKEND_MODES,
    EXT_TRACK_B_MODEL_IDS,
    TRACK_B_HISTORICAL_CONDITIONS,
    TRACK_B_SWAP_CONDITIONS,
)
from uarcap_direction_d_extension.two_27b_pipeline import (
    analyze_track_b_models_extension,
    audit_ext_track_b_tokenization,
    build_ext_track_b_command,
    run_e1_preflight,
    sha256_lf_file,
    validate_ext_track_b_predictions,
    wait_for_original_direction_d_and_gpu_lock,
)


def test_e1_cli_argv_exact_pkg2_parity():
    cfg = read_json(EXT_ROOT / "configs" / "two_27b_extension_config.json")
    bn = cfg["bn_paths"]
    for m, exp_id in [("qwen35_27b", "Qwen/Qwen3.5-27B-FP8"), ("qwen38", "Qwen/Qwen3.8-27B-FP8")]:
        cmd = build_ext_track_b_command(
            model_key=m,
            bn_paths=bn,
            manifest_path="/tmp/m.jsonl",
            conditions=TRACK_B_SWAP_CONDITIONS,
            out_dir="/tmp/out",
            resolved_git_sha="a" * 40,
        )
        assert "--num-frames" in cmd and cmd[cmd.index("--num-frames") + 1] == "16"
        assert "--max-model-len" in cmd and cmd[cmd.index("--max-model-len") + 1] == "32768"
        assert "--model-id" in cmd and cmd[cmd.index("--model-id") + 1] == exp_id
        assert "--model-path" in cmd and cmd[cmd.index("--model-path") + 1] == bn["model_paths"][m]
        # CRITICAL Package 2 FP8 contract: 27B FP8 models MUST NOT pass --quantization ""
        assert "--quantization" not in cmd


def test_e1_frozen_manifests_and_pkg2_historical_sha_exact():
    cfg = read_json(EXT_ROOT / "configs" / "two_27b_extension_config.json")
    exp = cfg["expected_sha256"]
    assert sha256_lf_file(D_ROOT / "manifests" / "EREAL_DIRECTION_D_600_MANIFEST.jsonl") == exp["manifest_600"]
    assert sha256_lf_file(D_ROOT / "manifests" / "EREAL_DIRECTION_D_REPLAY20_MANIFEST.jsonl") == exp["manifest_replay20"]
    assert sha256_lf_file(D_ROOT / "manifests" / "EREAL_DIRECTION_D_SMOKE30_MANIFEST.jsonl") == exp["manifest_smoke30"]
    assert sha256_lf_file(PKG2_FORMAL / "ereal_qwen35_27b" / "predictions.jsonl") == exp["frozen_ereal_qwen35_27b"]
    assert sha256_lf_file(PKG2_FORMAL / "ereal_qwen38" / "predictions.jsonl") == exp["frozen_ereal_qwen38"]


def test_e1_preflight_real_qwen_tokenizer_and_pkg2_assets(tmp_path: Path):
    cfg = read_json(EXT_ROOT / "configs" / "two_27b_extension_config.json")
    # Point historical preds to local checked-out Package 2 files
    cfg["bn_paths"]["frozen_ereal_preds"]["qwen35_27b"] = str(PKG2_FORMAL / "ereal_qwen35_27b" / "predictions.jsonl")
    cfg["bn_paths"]["frozen_ereal_preds"]["qwen38"] = str(PKG2_FORMAL / "ereal_qwen38" / "predictions.jsonl")
    cfg["guards"]["min_free_disk_gb"] = 0.1  # Windows pytest tmp_path may reside on C:
    local_cfg = tmp_path / "cfg.json"
    local_cfg.write_text(json.dumps(cfg), encoding="utf-8")

    overrides = {m: LOCAL_QWEN_TOK for m in E1_MODELS} if LOCAL_QWEN_TOK.exists() else None
    receipt = run_e1_preflight(
        ext_root=EXT_ROOT,
        direction_d_root=D_ROOT,
        config_path=local_cfg,
        runtime_root=tmp_path / "rt",
        allow_proxy_tokenizer=(overrides is None),
        local_tokenizer_override=overrides,
    )
    assert receipt["overall_passed"] is True
    assert receipt["status"] == "PREFLIGHT_PASS"
    for m in E1_MODELS:
        pm = receipt["tokenizer_audit_27b"]["per_model"][m]
        assert pm["truncation_zero_verified"] is True
        assert pm["cue_lookup_zero_failures_verified"] is True
        assert pm["context_window_limit"] == 32768
        for diff in pm["paired_real_vs_compared_diffs"].values():
            assert diff["full_prompt_text_abs_delta_tokens"]["p95"] <= 10


def test_e1_validator_rejects_mock_and_accepts_real_27b(tmp_path: Path):
    items = read_jsonl(D_ROOT / "manifests" / "EREAL_DIRECTION_D_SMOKE30_MANIFEST.jsonl")
    ids = {r["item_id"] for r in items}
    gt = {r["item_id"]: r["correct_presented_letter"] for r in items}
    sha = "b" * 40

    rows = []
    for it in items:
        for c in TRACK_B_SWAP_CONDITIONS:
            ans = it["correct_presented_letter"]
            rows.append({
                "item_id": it["item_id"],
                "condition": c,
                "model_id": EXT_TRACK_B_MODEL_IDS["qwen35_27b"],
                "backend_mode": EXT_EXPECTED_REAL_BACKEND_MODES["qwen35_27b"],
                "source_git_sha": sha,
                "parsed_letter": ans,
                "is_correct": True,
                "ok": True,
            })
    p_ok = tmp_path / "ok.jsonl"
    atomic_write_jsonl(p_ok, rows)
    v_ok = validate_ext_track_b_predictions(
        p_ok,
        model_key="qwen35_27b",
        expected_item_ids=ids,
        expected_conditions=TRACK_B_SWAP_CONDITIONS,
        correct_letter_by_item=gt,
        require_real_backend=True,
        expected_git_sha=sha,
    )
    assert v_ok["passed"] is True

    # Mock contamination must fail
    rows[0]["backend_mode"] = "SYNTHETIC_MOCK"
    p_bad = tmp_path / "bad.jsonl"
    atomic_write_jsonl(p_bad, rows)
    v_bad = validate_ext_track_b_predictions(
        p_bad,
        model_key="qwen35_27b",
        expected_item_ids=ids,
        expected_conditions=TRACK_B_SWAP_CONDITIONS,
        correct_letter_by_item=gt,
        require_real_backend=True,
        expected_git_sha=sha,
    )
    assert v_bad["passed"] is False
    assert any("INVALID_BACKEND_MODE" in e for e in v_bad["errors"])


def test_e1_analysis_real_pkg2_history_plus_mock_swaps_exact_identities():
    items = read_jsonl(D_ROOT / "manifests" / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")
    hist = {
        "qwen35_27b": read_jsonl(PKG2_FORMAL / "ereal_qwen35_27b" / "predictions.jsonl"),
        "qwen38": read_jsonl(PKG2_FORMAL / "ereal_qwen38" / "predictions.jsonl"),
    }
    rng = random.Random(20261204)
    swaps = {}
    for m in E1_MODELS:
        rows = []
        for it in items:
            gt = it["correct_presented_letter"]
            for c in TRACK_B_SWAP_CONDITIONS:
                ok_hit = rng.random() < (0.94 if "NEU" in c else 0.91)
                pred = gt if ok_hit else ("A" if gt != "A" else "B")
                rows.append({
                    "item_id": it["item_id"],
                    "condition": c,
                    "parsed_letter": pred,
                    "is_correct": (pred == gt),
                    "ok": True,
                })
        swaps[m] = rows

    res = analyze_track_b_models_extension(
        manifest_items=items,
        historical_preds_by_model=hist,
        new_swap_preds_by_model=swaps,
        models_to_analyze=E1_MODELS,
        n_boot=200,
        is_mock=True,
    )
    assert res["n_items"] == 600
    assert res["n_exchange_blocks"] == 29
    for m in E1_MODELS:
        pm = res["per_model"][m]
        assert pm["additive_identity_check"]["exact_verified"] is True
        # Check exact match to v3.0.2 historical H2 (+0.0833 for qwen35_27b, -0.4167 for qwen38)
        h2_est = pm["contrasts"]["H2_REAL_minus_SINGLE"]["estimate"]
        if m == "qwen35_27b":
            assert abs(h2_est - 0.0833) < 0.01
        else:
            assert abs(h2_est - (-0.4167)) < 0.01
        assert "holm_p" in pm["contrasts"]["J1_REAL_minus_COH"]


def test_e1_wait_and_watchdog_contracts(tmp_path: Path):
    orig_rt = tmp_path / "orig_d"
    orig_rt.mkdir()
    (orig_rt / "QUEUE_STATE_FORMAL.json").write_text(json.dumps({"phase": "FORMAL_RUNNING"}), encoding="utf-8")
    res_busy = wait_for_original_direction_d_and_gpu_lock(
        original_runtime_root=orig_rt,
        shared_gpu_lock=tmp_path / "gpu.lock",
        poll_interval_sec=1,
        max_wait_sec=0,
    )
    assert res_busy["ready"] is False
    assert res_busy["original_d_phase_observed"] == "FORMAL_RUNNING"

    (orig_rt / "QUEUE_STATE_FORMAL.json").write_text(json.dumps({"phase": "COMPLETED"}), encoding="utf-8")
    res_ready = wait_for_original_direction_d_and_gpu_lock(
        original_runtime_root=orig_rt,
        shared_gpu_lock=tmp_path / "gpu.lock",
        poll_interval_sec=1,
        max_wait_sec=0,
    )
    assert res_ready["ready"] is True

    # Watchdog detects stall on non-growing predictions.jsonl (ignoring runner heartbeat!)
    ext_rt = tmp_path / "ext_rt"
    out_d = ext_rt / "formal" / "e1_track_b_qwen35_27b"
    out_d.mkdir(parents=True)
    (out_d / "predictions.jsonl").write_text("{}\n", encoding="utf-8")
    (ext_rt / "QUEUE_STATE_E1_FORMAL.json").write_text(
        json.dumps({
            "phase": "FORMAL_RUNNING",
            "current_task_id": "e1_track_b_qwen35_27b",
            "tasks": {"e1_track_b_qwen35_27b": {"output_dir": str(out_d), "log_path": str(out_d / "runner.log")}},
        }),
        encoding="utf-8",
    )
    p1 = run_ext_watchdog_patrol(runtime_root=ext_rt, dry_run=True)
    assert p1["action"] == "NOOP_PROGRESS_VERIFIED"
    p2 = run_ext_watchdog_patrol(runtime_root=ext_rt, dry_run=True)
    assert p2["stall_count"] == 1
    p3 = run_ext_watchdog_patrol(runtime_root=ext_rt, dry_run=True)
    assert p3["action"] == "BOUNDED_RESTART_DRY_RUN"
