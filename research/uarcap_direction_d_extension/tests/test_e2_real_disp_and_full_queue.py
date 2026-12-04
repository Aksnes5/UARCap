"""Comprehensive regression + CPU E2E mock test suite for Direction D Extension Task E2 (REAL-DISP) & Full Queue."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from uarcap_direction_d.historical_loader import verify_track_a_swap_visual_input_contract
from uarcap_direction_d.io_utils import read_json, read_jsonl
from uarcap_direction_d_extension.real_disp_builder import load_real_local_tokenizers
from uarcap_direction_d_extension.real_disp_pipeline import (
    REAL_DISP_TRACK_B_CONDITIONS,
    audit_e2_track_a_tokenization,
    audit_e2_track_b_tokenization,
    build_ext_track_a_real_disp_command,
    build_ext_track_b_real_disp_command,
    run_full_cpu_mock_e2e,
    verify_extension_manifest_checksums,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
EXT_ROOT = REPO_ROOT / "research" / "uarcap_direction_d_extension"
DIR_D_ROOT = REPO_ROOT / "research" / "uarcap_direction_d"
LOCAL_TOKENIZERS_DIR = Path(
    r"D:\Antigravity\UARCap_Direction_D_Development\server_handoff_019a9a61\07_TOKENIZERS"
)


def test_extension_manifest_sha256_sums_match_config() -> None:
    res = verify_extension_manifest_checksums(EXT_ROOT)
    assert res["passed"], f"Extension manifest checksum failure: {res}"
    assert res["n_checked"] == 6

    cfg = read_json(EXT_ROOT / "configs" / "full_extension_config.json")
    for fname, exp_sha in cfg["expected_extension_manifest_sha256_lf"].items():
        assert res["checked"][fname] == exp_sha, f"Config SHA mismatch for {fname}"


def test_track_a_real_disp_hard_invariants_and_real_vicuna_tokenizer() -> None:
    d7_cap = read_json(REPO_ROOT / "external" / "external_test_d7_cap.json")
    d7_sims = read_json(REPO_ROOT / "external" / "external_test_d7_sims.json")
    rd_cap = read_json(EXT_ROOT / "manifests" / "TRACK_A_REAL_DISP_2990_CAP.json")
    rd_sims = read_json(EXT_ROOT / "manifests" / "TRACK_A_REAL_DISP_2990_SIMS.json")
    rd_meta = read_json(EXT_ROOT / "manifests" / "TRACK_A_REAL_DISP_META_2990.json")

    assert len(rd_cap) == 2990 and len(rd_sims) == 2990 and len(rd_meta) == 2990
    contract = verify_track_a_swap_visual_input_contract(d7_cap, d7_sims, rd_cap, rd_sims, arm_name="A7_REAL_DISP")
    assert contract["passed"], f"Track A visual input contract failed: {contract}"

    for k, v in rd_cap.items():
        caps7 = v[0]
        assert len(caps7) == 7
        assert len(set(caps7)) == 7, f"Duplicate caption in {k}"
        q_yt = rd_meta[k]["query_youtube_source_id"]
        assert q_yt not in set(rd_meta[k]["real_disp_tail_youtube_sources"]), f"Self YouTube leak in {k}"

    if LOCAL_TOKENIZERS_DIR.exists():
        toks = load_real_local_tokenizers(LOCAL_TOKENIZERS_DIR)
        vic_fn, vic_lbl = toks["vicuna"]
        dev300 = {
            x.strip()
            for x in (DIR_D_ROOT / "manifests" / "dev300_queries.txt").read_text(encoding="utf-8").splitlines()
            if x.strip()
        }
        heldout_keys = [k for k in sorted(d7_cap.keys()) if Path(k).stem not in dev300]
        tok_audit = audit_e2_track_a_tokenization(d7_cap, rd_cap, heldout_keys, vic_fn, vic_lbl, True)
        assert tok_audit["preflight_token_gate_pass"]
        assert tok_audit["truncated_rows"] == 0
        assert tok_audit["abs_delta_tokens_vs_real"]["p95"] <= 5
        assert tok_audit["abs_delta_tokens_vs_real"]["max"] <= 5


def test_track_b_real_disp_hard_invariants_and_real_3d_tokenizers() -> None:
    tb_items = read_jsonl(EXT_ROOT / "manifests" / "EREAL_REAL_DISP_600_MANIFEST.jsonl")
    smoke_items = read_jsonl(EXT_ROOT / "manifests" / "EREAL_REAL_DISP_SMOKE30_MANIFEST.jsonl")
    assert len(tb_items) == 600
    assert len(smoke_items) == 30

    for it in tb_items:
        qs, ns = str(it["source_id"]), str(it["negative_source_id"])
        rdm = it["real_disp_meta"]
        caps6 = rdm["real_disp_captions"]
        assert len(caps6) == 6 and len(set(caps6)) == 6
        rd_srcs = set(rdm["real_disp_sources"])
        assert qs not in rd_srcs and ns not in rd_srcs
        shas = set()
        for cname in REAL_DISP_TRACK_B_CONDITIONS:
            assert cname in it["conditions"]
            shas.add(it["conditions"][cname]["real_disp_captions_sha256"])
        assert len(shas) == 1, "Background captions must be identical across NEU/NEG/TOP1/TOP7"

    if LOCAL_TOKENIZERS_DIR.exists():
        toks = load_real_local_tokenizers(LOCAL_TOKENIZERS_DIR)
        tok_map = {
            "videollama": (toks["vicuna"][0], toks["vicuna"][1], True),
            "mistral": (toks["mistral"][0], toks["mistral"][1], True),
            "qwen35_9b": (toks["qwen35"][0], toks["qwen35"][1], True),
            "qwen35_27b": (toks["qwen35"][0], toks["qwen35"][1], True),
            "qwen38": (toks["qwen35"][0], toks["qwen35"][1], True),
        }
        tb_audit = audit_e2_track_b_tokenization(tb_items, tok_map)
        assert tb_audit["preflight_token_gate_pass"]
        for mkey, mres in tb_audit["per_model"].items():
            assert mres["truncated_rows"] == 0, f"Truncation in {mkey}"
            assert mres["cue_lookup_failures"] == 0, f"Cue lookup fail in {mkey}"
            for pk, pv in mres["paired_real_vs_real_disp_diffs"].items():
                assert pv["full_prompt_abs_delta_tokens"]["p95"] <= 5, f"p95>5 in {mkey} {pk}"


def test_cli_contracts_all5_models_and_gpu_lock_discipline() -> None:
    cfg = read_json(EXT_ROOT / "configs" / "full_extension_config.json")
    bn = cfg["bn_paths"]

    # Track A MUST wrap in flock gpu.lock and enforce visual_topn=1, text_topn=7
    cmd_ta = build_ext_track_a_real_disp_command(
        bn_paths=bn,
        ext_cap_path="/tmp/cap.json",
        ext_sims_path="/tmp/sims.json",
        task_out_dir="/tmp/ta_out",
        wrap_flock_gpu_lock=True,
    )
    assert cmd_ta[:2] == ["flock", "/home/bn/videoufo_research/gpu.lock"]
    assert "--visual-topn" in cmd_ta and cmd_ta[cmd_ta.index("--visual-topn") + 1] == "1"
    assert "--text-topn" in cmd_ta and cmd_ta[cmd_ta.index("--text-topn") + 1] == "7"

    # Track B MUST NEVER wrap in outer flock gpu.lock; qwen35_9b keeps --quantization "", 27B FP8 omits it!
    for mkey in ("videollama", "mistral", "qwen35_9b", "qwen35_27b", "qwen38"):
        cmd = build_ext_track_b_real_disp_command(
            model_key=mkey,
            bn_paths=bn,
            manifest_path="/tmp/man.jsonl",
            out_dir=f"/tmp/{mkey}",
            resolved_git_sha="deadbeef",
        )
        assert cmd[0] != "flock", f"Track B {mkey} must not have outer flock gpu.lock"
        cond_arg = cmd[cmd.index("--conditions") + 1]
        assert cond_arg == ",".join(REAL_DISP_TRACK_B_CONDITIONS)
        if mkey == "qwen35_9b":
            assert "--quantization" in cmd
        elif mkey in ("qwen35_27b", "qwen38"):
            assert "--quantization" not in cmd, f"FP8 27B model {mkey} must omit --quantization"


def test_shell_and_systemd_files_have_clean_lf_endings() -> None:
    for folder in (EXT_ROOT / "scripts", EXT_ROOT / "services"):
        for p in folder.iterdir():
            if p.is_file():
                raw = p.read_bytes()
                assert b"\r\n" not in raw, f"CRLF detected in Linux deployment file: {p.name}"


def test_full_cpu_mock_e2e_pipeline(tmp_path: Path) -> None:
    res = run_full_cpu_mock_e2e(repo_root=REPO_ROOT, ext_root=EXT_ROOT, tmp_runtime=tmp_path)
    assert res["status"] == "PASS"
    assert res["manifest_checksums_passed"] is True
    assert res["track_a_mock_validation"]["passed"] is True
    assert res["track_a_mock_validation"]["n_rows"] == 2990
    assert res["track_a_mock_n_heldout"] == 2690
    assert len(res["track_b_mock_models_analyzed"]) == 5
    for mkey, v in res["track_b_mock_validations"].items():
        assert v["passed"] is True and v["n_rows"] == 2400
    assert set(res["track_b_mock_holm_families"]) == {
        "all5_unified_sensitivity_holm",
        "orig3_extension_holm",
    }
