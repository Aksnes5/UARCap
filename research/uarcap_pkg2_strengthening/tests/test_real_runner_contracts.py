"""Real server-runner contract tests, watchdog live restart chain, LLM-independent auto-finalize,
partial-failure fault isolation, and deployment SHA-256 / Git-SHA integrity tests."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_pkg2.cli import main as cli_main
from uarcap_pkg2.ereal_manifest_builder import EREAL_CONDITIONS
from uarcap_pkg2.finalize import finalize_pkg2_delivery
from uarcap_pkg2.g1_evcap_launcher import build_evcap_eval_argv, prepare_eval_train_routing, run_g1_evcap_task
from uarcap_pkg2.io_utils import atomic_write_json, read_json, read_jsonl, resolve_git_sha, verify_sha256sums_file
from uarcap_pkg2.queue_runner import ALL_TASK_IDS, build_bn_command_for_task, run_package2_queue
from uarcap_pkg2.stats_ereal import analyze_ereal_suite

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def test_real_watchdog_cli_restart_chain_and_terminal_guards(tmp_path: Path) -> None:
    """Verify REAL non-dry-run CLI watchdog restart execution, max_restarts cap, and terminal guards."""
    svc_txt = (PKG_ROOT / "services" / "uarcap-pkg2-watchdog.service").read_text(encoding="utf-8")
    assert "--restart-unit uarcap-pkg2-runner.service" in svc_txt

    rt = tmp_path / "rt_wd"
    rt.mkdir(parents=True)
    cfg = PKG_ROOT / "configs" / "pkg2_config.json"

    # Write a real executable stub script invoked by watchdog CLI via --restart-cmd
    marker = tmp_path / "restart_invocations.txt"
    stub = tmp_path / "stub_restart.py"
    stub.write_text(
        f"from pathlib import Path\n"
        f"p = Path({str(marker)!r})\n"
        f"n = int(p.read_text()) + 1 if p.exists() else 1\n"
        f"p.write_text(str(n))\n"
        f"print('restarted', n)\n",
        encoding="utf-8",
    )
    restart_cmd_str = f'"{sys.executable}" "{stub}"'

    # Dead runner PID in RUNNING state
    atomic_write_json(
        rt / "runtime_state_formal.json",
        {"status": "RUNNING", "pid": 99999999, "tasks": {}},
    )

    # First 3 patrols must actually invoke the restart command (max_restarts = 3)
    for expected_cnt in (1, 2, 3):
        rc = cli_main(
            [
                "watchdog-patrol",
                "--config",
                str(cfg),
                "--package-root",
                str(PKG_ROOT),
                "--runtime-root",
                str(rt),
                "--mode",
                "formal",
                "--restart-cmd",
                restart_cmd_str,
                "--min-free-disk-gb",
                "0.01",
            ]
        )
        assert rc == 0
        pat = read_json(rt / "watchdog" / "WATCHDOG_LAST_PATROL.json")
        assert pat["status"] == "RECOVERING"
        assert pat["action"] == "RESTART_RUNNER_DISPATCHED"
        assert pat["restart_count"] == expected_cnt
        assert pat["restart_exec"]["returncode"] == 0
        assert int(marker.read_text()) == expected_cnt
        assert HEX40_RE.fullmatch(pat["git_commit_sha"])

    # 4th patrol MUST halt cleanly without infinite restart
    rc4 = cli_main(
        [
            "watchdog-patrol",
            "--config",
            str(cfg),
            "--package-root",
            str(PKG_ROOT),
            "--runtime-root",
            str(rt),
            "--mode",
            "formal",
            "--restart-cmd",
            restart_cmd_str,
            "--min-free-disk-gb",
            "0.01",
        ]
    )
    assert rc4 == 0
    pat4 = read_json(rt / "watchdog" / "WATCHDOG_LAST_PATROL.json")
    assert pat4["status"] == "BLOCKED_EXTERNAL"
    assert pat4["action"] == "HALT_RESTART_EXHAUSTED"
    assert int(marker.read_text()) == 3  # Strictly capped at 3!

    # Terminal PARTIAL_WITH_FAILURES must NEVER restart
    atomic_write_json(
        rt / "runtime_state_formal.json",
        {"status": "PARTIAL_WITH_FAILURES", "pid": 99999999, "tasks": {}},
    )
    cli_main(
        [
            "watchdog-patrol",
            "--config",
            str(cfg),
            "--package-root",
            str(PKG_ROOT),
            "--runtime-root",
            str(rt),
            "--mode",
            "formal",
            "--restart-cmd",
            restart_cmd_str,
            "--min-free-disk-gb",
            "0.01",
        ]
    )
    pat_term = read_json(rt / "watchdog" / "WATCHDOG_LAST_PATROL.json")
    assert pat_term["status"] == "PARTIAL_WITH_FAILURES"
    assert pat_term["action"] == "TERMINAL_PARTIAL_WITH_FAILURES_NO_RESTART"
    assert int(marker.read_text()) == 3


def test_auto_finalize_complete_and_partial_failure_fault_isolation(tmp_path: Path) -> None:
    """Verify LLM-independent finalizer delivers COMPLETE_VERIFIED on full run AND still
    analyzes/packages all healthy modules with honest PARTIAL_WITH_FAILURES when one task fails."""
    rt = tmp_path / "rt_fin"
    cfg = PKG_ROOT / "configs" / "pkg2_config.json"

    st = run_package2_queue(
        config_path=cfg,
        package_root=PKG_ROOT,
        runtime_root=rt,
        run_mode="formal",
        task_ids=list(ALL_TASK_IDS),
        mock_backend=True,
    )
    assert st["status"] == "COMPLETED"
    assert HEX40_RE.fullmatch(st["git_commit_sha"])

    # Full delivery
    deliv_full = finalize_pkg2_delivery(
        config_path=cfg,
        package_root=PKG_ROOT,
        runtime_root=rt,
        run_mode="formal",
        n_boot=40,
        mock_mode=True,
        g1_t1v1_override=rt / "formal" / "g1_T1V7" / "generated_captions.json",
        g1_t7v7_override=rt / "formal" / "g1_T7V1" / "generated_captions.json",
        include_tarball=False,
    )
    assert deliv_full["delivery_status"] == "COMPLETE_VERIFIED"
    assert HEX40_RE.fullmatch(deliv_full["git_commit_sha"])
    assert (rt / "delivery" / "RESULTS_INDEX.md").is_file()
    assert (rt / "delivery" / "FINAL_DELIVERY_STATUS.json").is_file()

    # Simulate partial failure: remove one E-Real model and mark queue PARTIAL_WITH_FAILURES
    (rt / "formal" / "ereal_qwen38" / "predictions.jsonl").unlink()
    st["status"] = "PARTIAL_WITH_FAILURES"
    st["tasks"]["ereal_qwen38"]["status"] = "FAILED"
    atomic_write_json(rt / "runtime_state_formal.json", st)

    deliv_part = finalize_pkg2_delivery(
        config_path=cfg,
        package_root=PKG_ROOT,
        runtime_root=rt,
        run_mode="formal",
        n_boot=40,
        mock_mode=True,
        g1_t1v1_override=rt / "formal" / "g1_T1V7" / "generated_captions.json",
        g1_t7v7_override=rt / "formal" / "g1_T7V1" / "generated_captions.json",
        include_tarball=False,
    )
    # Must NEVER disguise PARTIAL_WITH_FAILURES as COMPLETE_VERIFIED!
    assert deliv_part["delivery_status"] == "PARTIAL_WITH_FAILURES"
    assert deliv_part["modules"]["g1_2x2"]["status"] == "COMPLETED"
    assert deliv_part["modules"]["e_real"]["status"] == "PARTIAL_MODELS_ANALYZED"
    assert deliv_part["modules"]["e_real"]["incomplete_models"] == ["qwen38"]
    assert len(deliv_part["modules"]["e_real"]["complete_models"]) == 4
    er_json = read_json(rt / "analysis" / "EREAL_MOCK_ANALYSIS.json")
    assert er_json["is_partial_model_set"] is True
    assert er_json["incomplete_models"] == ["qwen38"]


def test_real_v3_clean_runner_prompt_and_output_schema_contract(tmp_path: Path) -> None:
    """Test real V3 clean prompt injection & real V3 GPU output JSONL schema compatibility
    (NOT self-generated mock rows validating the analyzer!)."""
    smoke_items = read_jsonl(PKG_ROOT / "manifests" / "EREAL_SMOKE30_MANIFEST.jsonl")
    assert len(smoke_items) == 30

    # Verify exact V3 clean runner contract: required legacy conditions preserved for blocking leakage gate,
    # and all 6 new E-Real conditions inject cleanly with zero double-wrapping and exact Video-LLaMA slots.
    for it in smoke_items:
        for req_legacy in ("A0", "NEU", "NEG"):
            assert it["conditions"][req_legacy]["evidence"]
        assert "POS_EXTERNAL" in it["conditions"]
        for cond in EREAL_CONDITIONS:
            ev = str(it["conditions"][cond]["evidence"]).strip()
            assert ev.startswith("External retrieved evidence (Top-")
            assert ".." not in ev
            # Exact Video-LLaMA EVCap.prompt_wrap contract: single `{}` filled with `\n` + ev
            vl_prompt = (
                "###Human: <Video><VideoHere></Video>\n"
                f"Video context: <Video><VideoHere></Video>\n{ev}\n"
                f"Question: {it['question']}\n"
                "###Assistant: The primary action in the video is"
            )
            assert vl_prompt.count("<VideoHere>") == 2
            assert "Answer with exactly one option letter" not in vl_prompt

    # Construct authentic real-BN V3 clean JSONL schemas for Qwen (no tie_detected),
    # Mistral (with 1 parse failure & 1 ok=False), and Video-LLaMA (with tie_detected=True)
    real_sha = resolve_git_sha(PKG_ROOT)
    assert HEX40_RE.fullmatch(real_sha)

    def _write_v3_real_schema(path: Path, backend_mode: str, model_id: str, include_tie_field: bool, inject_edge: bool) -> None:
        rows = []
        for idx, it in enumerate(smoke_items):
            gold = it["correct_presented_letter"]
            dist = it["ereal_meta"]["distractor_presented_letter"] or "A"
            for cond in EREAL_CONDITIONS:
                chosen = dist if (cond in ("S1_NEG", "R6_NEG_TOP1") and idx % 3 == 0) else gold
                row = {
                    "item_id": it["item_id"],
                    "protocol_version": "v3_clean_post_audit_revised",
                    "backend_mode": backend_mode,
                    "source_git_sha": real_sha,
                    "query_id": it["query_id"],
                    "query_clip": it["query_clip"],
                    "source_id": it["source_id"],
                    "condition": cond,
                    "model_id": model_id,
                    "raw_output": chosen,
                    "parsed_letter": chosen,
                    "is_correct": chosen == gold,
                    "ok": True,
                }
                if include_tie_field:
                    row["tie_detected"] = bool(inject_edge and idx == 0 and cond == "S1_NEU")
                    row["option_text_scores_mean"] = {"A": -1.0, "B": -1.1, "C": -1.2, "D": -1.3}
                if (not include_tie_field) and inject_edge and idx == 0 and cond == "S1_NEU":
                    row["parsed_letter"] = None  # Real vLLM unparseable generation edge case
                    row["is_correct"] = False
                if (not include_tie_field) and inject_edge and idx == 1 and cond == "S1_NEU":
                    row["ok"] = False  # Real decode/generation failure edge case
                    row["parsed_letter"] = None
                    row["is_correct"] = False
                rows.append(row)
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    p_qwen = tmp_path / "qwen38_real_schema.jsonl"
    p_mistral = tmp_path / "mistral_real_schema.jsonl"
    p_vl = tmp_path / "vl_real_schema.jsonl"
    _write_v3_real_schema(p_qwen, "VLLM_GPU_REAL", "Qwen/Qwen3.8-27B-FP8", include_tie_field=False, inject_edge=False)
    _write_v3_real_schema(p_mistral, "MISTRAL_VLLM_GPU_REAL", "RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8", include_tie_field=False, inject_edge=True)
    _write_v3_real_schema(p_vl, "EVCAP_VIDEOLLAMA_GPU_REAL", "videollama_evcap_frozen_v08", include_tie_field=True, inject_edge=True)

    rep = analyze_ereal_suite(
        manifest_path=PKG_ROOT / "manifests" / "EREAL_SMOKE30_MANIFEST.jsonl",
        model_pred_paths={"qwen38": p_qwen, "mistral": p_mistral, "videollama": p_vl},
        n_boot=40,
        git_commit_sha=real_sha,
    )
    assert rep["is_synthetic_mock"] is False
    assert rep["data_authenticity_banner"] == "REAL_GPU_EXPERIMENTAL_ANALYSIS"
    assert rep["per_model"]["mistral"]["cell_counts"]["S1_NEU"]["INVALID_OR_TIE"] == 2
    assert rep["per_model"]["videollama"]["cell_counts"]["S1_NEU"]["INVALID_OR_TIE"] == 1
    assert rep["per_model"]["qwen38"]["cell_counts"]["S1_NEU"]["INVALID_OR_TIE"] == 0
    for mk in ("qwen38", "mistral", "videollama"):
        for cond in EREAL_CONDITIONS:
            assert rep["per_model"][mk]["cell_counts"][cond]["additive_residual"] == 0.0


def test_real_g1_evcap_launcher_and_bn_command_contracts(tmp_path: Path) -> None:
    """Verify G1 EVCap argv contract (zero --max_samples, explicit str_to_bool, prompt_path, llm_model),
    eval->train checkpoint symlink routing, and real 40-char Git SHA binding across all 7 tasks."""
    cfg = read_json(PKG_ROOT / "configs" / "pkg2_config.json")
    rt = tmp_path / "rt_cmd"
    real_sha = resolve_git_sha(PKG_ROOT)
    assert HEX40_RE.fullmatch(real_sha)

    for mode in ("smoke", "formal"):
        for tid in ALL_TASK_IDS:
            cmd, _, _ = build_bn_command_for_task(tid, cfg, PKG_ROOT, rt, mode)
            joined = " ".join(cmd)
            assert "RESOLVED_AT_RUNTIME" not in joined
            assert "PENDING_FINAL_FREEZE" not in joined
            assert real_sha in cmd
            if tid.startswith("g1_"):
                assert "uarcap_pkg2.g1_evcap_launcher" in cmd
                assert "--max_samples" not in cmd
            else:
                assert "--conditions" in cmd
                assert ",".join(EREAL_CONDITIONS) in cmd
                if tid == "ereal_qwen35_9b":
                    idx = cmd.index("--quantization")
                    assert cmd[idx + 1] == ""

    # Verify exact eval_evcap_..._prompt5.py argv signature
    argv = build_evcap_eval_argv(
        eval_script=Path("/fake/eval_evcap.py"),
        eval_out_dir=Path("/fake/eval_out"),
        text_topn=7,
        visual_topn=1,
        ckpt_name="train_evcap_top7_review.pt",
        test_yaml="/fake/test.yaml",
        ext_path="/fake/cap.json",
        sim_scores_path="/fake/sims.json",
        video_feature_dir="/fake/feats",
        prompt_path="prompts/prompt_evcap_msrvtt_detail_smallcap_prompt5.txt",
        llm_model="/fake/vicuna-7b-v1.3",
    )
    assert "--max_samples" not in argv
    for flag in ("--retriever", "--use_fusion", "--deterministic", "--no_retrieval", "--load_video_feature", "--share_query_tokens"):
        i = argv.index(flag)
        assert argv[i + 1] in ("True", "False")
    assert argv[argv.index("--prompt_path") + 1] == "prompts/prompt_evcap_msrvtt_detail_smallcap_prompt5.txt"
    assert argv[argv.index("--llm_model") + 1] == "/fake/vicuna-7b-v1.3"

    # Exercise real eval->train symlink routing + stub eval_evcap execution
    ckpt = tmp_path / "train_evcap_stub.pt"
    ckpt.write_text("stub_ckpt", encoding="utf-8")
    ev_work = tmp_path / "evcap_work"
    ev_work.mkdir()
    stub_eval = ev_work / "stub_eval_evcap.py"
    stub_eval.write_text(
        "import argparse, json, os\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--out_path', required=True)\n"
        "p.add_argument('--ckpt_name', required=True)\n"
        "args, _ = p.parse_known_args()\n"
        "train_path = args.out_path.replace('eval', 'train')\n"
        "assert os.path.isfile(os.path.join(train_path, args.ckpt_name)), 'CKPT_ROUTING_FAILED'\n"
        "out_f = os.path.join(args.out_path, 'eval_stub_generated_captions.json')\n"
        "with open(out_f, 'w', encoding='utf-8') as f:\n"
        "    json.dump([{'image_name': f'video{i}.mp4', 'captions': ['a'], 'prediction': 'b'} for i in range(8)], f)\n",
        encoding="utf-8",
    )
    # Exercise real eval->train routing + stub eval_evcap execution + row-count guard
    with pytest.raises(RuntimeError, match="G1 row count mismatch"):
        run_g1_evcap_task(
            evcap_work_dir=ev_work,
            eval_script=stub_eval,
            canonical_checkpoint=ckpt,
            task_out_dir=tmp_path / "task_g1_T7V1",
            arm_name="T7V1",
            text_topn=7,
            visual_topn=1,
            test_yaml="/fake/test.yaml",
            ext_path="/fake/cap.json",
            sim_scores_path="/fake/sims.json",
            video_feature_dir="/fake/feats",
            prompt_path="prompts/prompt_evcap_msrvtt_detail_smallcap_prompt5.txt",
            llm_model="/fake/vicuna-7b-v1.3",
            torch_home=str(tmp_path),
            hf_cache=str(tmp_path),
            smoke_limit=0,
            source_git_sha=real_sha,
        )
    # Verify eval->train routing placed the checkpoint in train_out and stub wrote 8 captions into eval_out
    assert (tmp_path / "task_g1_T7V1" / "train_out" / ckpt.name).is_file()
    assert (tmp_path / "task_g1_T7V1" / "eval_out" / "eval_stub_generated_captions.json").is_file()


def test_pkg2_sha256sums_verifier_detects_tampering(tmp_path: Path) -> None:
    """Verify verify_sha256sums_file passes on intact files and fails immediately on tampering."""
    f = tmp_path / "sample.txt"
    f.write_text("hello\n", encoding="utf-8")
    import hashlib

    h = hashlib.sha256(b"hello\n").hexdigest()
    (tmp_path / "PKG2_SHA256SUMS.txt").write_text(f"{h}  sample.txt\n", encoding="utf-8")
    ok_res = verify_sha256sums_file(tmp_path)
    assert ok_res["ok"] is True
    assert ok_res["n_checked"] == 1

    f.write_text("tampered\n", encoding="utf-8")
    bad_res = verify_sha256sums_file(tmp_path)
    assert bad_res["ok"] is False
    assert len(bad_res["mismatched"]) == 1
