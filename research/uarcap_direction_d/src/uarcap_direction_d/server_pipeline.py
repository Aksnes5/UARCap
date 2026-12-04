"""BN Ubuntu RTX A6000 production execution pipeline (replay smoke -> swap smoke -> formal -> analyze/package).

Designed for fully autonomous execution under `/home/bn/videoufo_research/gpu.lock` after preflight passes.
Never modifies historical frozen outputs, checkpoints, or system services.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .historical_loader import (
    load_evcap_generated_captions,
    load_historical_ereal_predictions,
    load_msrvtt_youtube_cluster_map,
)
from .io_utils import atomic_write_json, atomic_write_text, read_json, read_jsonl, resolve_git_sha, sha256_file, utcnow
from .packager import generate_summary_markdown, package_delivery_directory
from .protocol import TRACK_B_MODELS, TRACK_B_NEW_CONDITIONS
from .queue_runner import FORMAL_TASKS, load_or_init_queue_state
from .replay_equivalence_gate import (
    evaluate_full_historical_reuse_gate,
    verify_track_a_replay_equivalence,
    verify_track_b_replay_equivalence,
)
from .stats_track_a import analyze_track_a
from .stats_track_b import analyze_track_b
from .track_a_adapter import launch_evcap_task
from .track_b_adapter import build_track_b_command
from .validator import validate_track_a_predictions, validate_track_b_predictions, write_validation_receipt


def _run_subprocess(cmd: list[str], cwd: Path, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n[{utcnow()}] EXEC: {' '.join(cmd)}\n")
        lf.flush()
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=lf, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Subprocess exited {proc.returncode}; inspect {log_path}")


def run_server_replay_smoke_gate(package_root: Path, config_path: Path, runtime_root: Path) -> dict[str, Any]:
    """Run frozen same-condition replay smoke (Track A 16 videos + Track B 20 items x 3 models)."""
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    man_dir = package_root / "manifests"
    rep_dir = runtime_root / "replay_smoke"
    rep_dir.mkdir(parents=True, exist_ok=True)
    git_sha = resolve_git_sha(package_root)

    # 1. Track A same-condition replay (T7V1 on first 16 test2990 items)
    ta_rep_dir = rep_dir / "track_a_t7v1_replay16"
    launch_evcap_task(
        task_id="replay_track_a_t7v1",
        task_out_dir=ta_rep_dir,
        evcap_work_dir=Path(bn["evcap_work_dir"]),
        eval_script=Path(bn["evcap_eval_script"]),
        canonical_checkpoint=Path(bn["evcap_checkpoint"]),
        text_topn=7,
        visual_topn=1,
        test_yaml=bn["msrvtt_test_yaml"],
        ext_path=bn["external_test_d7_cap"],
        sim_scores_path=bn["external_test_d7_sims"],
        video_feature_dir=bn["video_feature_dir"],
        prompt_path=bn["evcap_prompt_path"],
        llm_model=bn["vicuna_dir"],
        torch_home=bn["torch_home"],
        hf_cache=bn["hf_cache"],
        sample_limit=16,
    )
    ta_replay_recs = load_evcap_generated_captions(ta_rep_dir / "generated_captions.json")
    hist_t7v1_recs = load_evcap_generated_captions(bn["frozen_T7V1_pred"])
    ta_gate = verify_track_a_replay_equivalence(
        replay_records=ta_replay_recs,
        historical_records=hist_t7v1_recs,
        min_exact_string_match=float(cfg["guards"]["replay_min_track_a_exact_match"]),
    )

    # 2. Track B same-condition replay (20 items x {S1_NEG, R6_NEG_TOP1} across 3 models)
    rep20_path = man_dir / "EREAL_DIRECTION_D_REPLAY20_MANIFEST.jsonl"
    rep20_ids = {r["item_id"] for r in read_jsonl(rep20_path)}
    hist_tb = load_historical_ereal_predictions(bn["frozen_ereal_preds"], rep20_ids)
    tb_gates: dict[str, dict[str, Any]] = {}
    for m in TRACK_B_MODELS:
        m_out = rep_dir / f"track_b_{m}_replay20"
        m_out.mkdir(parents=True, exist_ok=True)
        cmd = build_track_b_command(
            model_key=m,
            bn_paths=bn,
            manifest_path=rep20_path,
            conditions=("S1_NEG", "R6_NEG_TOP1"),
            out_dir=m_out,
            resolved_git_sha=git_sha,
        )
        _run_subprocess(cmd, runtime_root, m_out / "runner.log")
        rep_rows = read_jsonl(m_out / "predictions.jsonl")
        tb_gates[m] = verify_track_b_replay_equivalence(
            model_key=m,
            replay_rows=rep_rows,
            historical_indexed=hist_tb[m],
            min_exact_answer_match=float(cfg["guards"]["replay_min_track_b_answer_match"]),
        )

    receipt = evaluate_full_historical_reuse_gate(
        asset_sha_checks={},
        track_a_replay=ta_gate,
        track_b_replays=tb_gates,
        out_path=runtime_root / "gates" / "REPLAY_SMOKE_GATE_RECEIPT.json",
    )
    if not receipt["overall_passed"]:
        raise RuntimeError(f"HISTORICAL_REPLAY_GATE_FAILED: {receipt['blockers']}")
    return receipt


def run_server_swap_smoke_gate(package_root: Path, config_path: Path, runtime_root: Path) -> dict[str, Any]:
    """Run minimal swap smoke (8 videos Track A x 2 arms + 30 items Track B x 8 conds x 3 models)."""
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    man_dir = package_root / "manifests"
    smk_dir = runtime_root / "swap_smoke"
    smk_dir.mkdir(parents=True, exist_ok=True)
    git_sha = resolve_git_sha(package_root)

    checks: dict[str, dict[str, Any]] = {}
    for arm, cap_fn, sims_fn in (
        ("A7_SWAP_COH", "TRACK_A_SWAP_COH_2990_CAP.json", "TRACK_A_SWAP_COH_2990_SIMS.json"),
        ("A7_SWAP_DISP", "TRACK_A_SWAP_DISP_2990_CAP.json", "TRACK_A_SWAP_DISP_2990_SIMS.json"),
    ):
        out_d = smk_dir / f"track_a_{arm.lower()}"
        launch_evcap_task(
            task_id=f"smoke_{arm}",
            task_out_dir=out_d,
            evcap_work_dir=Path(bn["evcap_work_dir"]),
            eval_script=Path(bn["evcap_eval_script"]),
            canonical_checkpoint=Path(bn["evcap_checkpoint"]),
            text_topn=7,
            visual_topn=1,
            test_yaml=bn["msrvtt_test_yaml"],
            ext_path=str(man_dir / cap_fn),
            sim_scores_path=str(man_dir / sims_fn),
            video_feature_dir=bn["video_feature_dir"],
            prompt_path=bn["evcap_prompt_path"],
            llm_model=bn["vicuna_dir"],
            torch_home=bn["torch_home"],
            hf_cache=bn["hf_cache"],
            sample_limit=8,
        )
        recs = load_evcap_generated_captions(out_d / "generated_captions.json")
        checks[f"smoke_{arm}"] = validate_track_a_predictions(
            out_d / "generated_captions.json",
            expected_keys={str(r["image_name"]) for r in recs},
            require_real_backend=True,
            receipt_path=out_d / "run_receipt.json",
        )

    smk30_path = man_dir / "EREAL_DIRECTION_D_SMOKE30_MANIFEST.jsonl"
    smk30_ids = {r["item_id"] for r in read_jsonl(smk30_path)}
    for m in TRACK_B_MODELS:
        out_d = smk_dir / f"track_b_{m}"
        out_d.mkdir(parents=True, exist_ok=True)
        cmd = build_track_b_command(
            model_key=m,
            bn_paths=bn,
            manifest_path=smk30_path,
            conditions=TRACK_B_NEW_CONDITIONS,
            out_dir=out_d,
            resolved_git_sha=git_sha,
        )
        _run_subprocess(cmd, runtime_root, out_d / "runner.log")
        checks[f"smoke_track_b_{m}"] = validate_track_b_predictions(
            out_d / "predictions.jsonl",
            expected_item_ids=smk30_ids,
            expected_conditions=TRACK_B_NEW_CONDITIONS,
            require_real_backend=True,
            min_parse_rate=float(cfg["guards"]["smoke_min_parse_rate"]),
        )

    receipt = write_validation_receipt(checks, runtime_root / "gates" / "SWAP_SMOKE_GATE_RECEIPT.json", is_mock=False)
    if not receipt["overall_passed"]:
        raise RuntimeError(f"SWAP_SMOKE_GATE_FAILED: {receipt}")
    return receipt


def run_server_formal_queue(package_root: Path, config_path: Path, runtime_root: Path) -> dict[str, Any]:
    """Execute serial formal queue with hard gate prerequisites, resume, and bounded retries."""
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    man_dir = package_root / "manifests"
    gates_dir = runtime_root / "gates"
    formal_dir = runtime_root / "formal"
    formal_dir.mkdir(parents=True, exist_ok=True)
    state_path = runtime_root / "QUEUE_STATE_FORMAL.json"
    state = load_or_init_queue_state(state_path, mode="FORMAL_GPU")

    # Enforce hard gate receipts exist and passed before formal GPU execution!
    for req_gate in ("PREFLIGHT_RECEIPT.json", "REPLAY_SMOKE_GATE_RECEIPT.json", "SWAP_SMOKE_GATE_RECEIPT.json"):
        gp = gates_dir / req_gate
        if not gp.exists() or not read_json(gp).get("overall_passed"):
            state["phase"] = "BLOCKED_BY_GATE"
            state["updated_utc"] = utcnow()
            atomic_write_json(state_path, state)
            raise RuntimeError(f"FORMAL_QUEUE_BLOCKED: prerequisite gate {req_gate} missing or failed")

    state["replay_gate_passed"] = True
    state["swap_smoke_gate_passed"] = True
    state["phase"] = "FORMAL_RUNNING"
    atomic_write_json(state_path, state)

    max_retries = int(cfg["guards"]["max_retries_per_task"])
    git_sha = resolve_git_sha(package_root)
    tb_man_path = man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl"
    tb_ids = {r["item_id"] for r in read_jsonl(tb_man_path)}
    ta_all_keys = set(read_json(man_dir / "TRACK_A_SWAP_COH_2990_CAP.json").keys())

    for tid in FORMAL_TASKS:
        tstate = state["tasks"][tid]
        if tstate["status"] == "COMPLETED":
            continue
        while tstate["retries"] <= max_retries:
            tstate["status"] = "RUNNING"
            tstate["updated_utc"] = utcnow()
            atomic_write_json(state_path, state)
            try:
                out_d = formal_dir / tid
                out_d.mkdir(parents=True, exist_ok=True)
                if tid.startswith("track_b_"):
                    m = tid.replace("track_b_", "")
                    cmd = build_track_b_command(
                        model_key=m,
                        bn_paths=bn,
                        manifest_path=tb_man_path,
                        conditions=TRACK_B_NEW_CONDITIONS,
                        out_dir=out_d,
                        resolved_git_sha=git_sha,
                    )
                    _run_subprocess(cmd, runtime_root, out_d / "runner.log")
                    val = validate_track_b_predictions(
                        out_d / "predictions.jsonl",
                        expected_item_ids=tb_ids,
                        expected_conditions=TRACK_B_NEW_CONDITIONS,
                        require_real_backend=True,
                    )
                    if not val["passed"]:
                        raise RuntimeError(f"Validation failed for {tid}: {val['errors']}")
                elif tid in ("track_a_swap_coh", "track_a_swap_disp"):
                    cap_fn = "TRACK_A_SWAP_COH_2990_CAP.json" if tid == "track_a_swap_coh" else "TRACK_A_SWAP_DISP_2990_CAP.json"
                    sims_fn = "TRACK_A_SWAP_COH_2990_SIMS.json" if tid == "track_a_swap_coh" else "TRACK_A_SWAP_DISP_2990_SIMS.json"
                    launch_evcap_task(
                        task_id=tid,
                        task_out_dir=out_d,
                        evcap_work_dir=Path(bn["evcap_work_dir"]),
                        eval_script=Path(bn["evcap_eval_script"]),
                        canonical_checkpoint=Path(bn["evcap_checkpoint"]),
                        text_topn=7,
                        visual_topn=1,
                        test_yaml=bn["msrvtt_test_yaml"],
                        ext_path=str(man_dir / cap_fn),
                        sim_scores_path=str(man_dir / sims_fn),
                        video_feature_dir=bn["video_feature_dir"],
                        prompt_path=bn["evcap_prompt_path"],
                        llm_model=bn["vicuna_dir"],
                        torch_home=bn["torch_home"],
                        hf_cache=bn["hf_cache"],
                        sample_limit=0,
                    )
                    val = validate_track_a_predictions(
                        out_d / "generated_captions.json",
                        expected_keys=ta_all_keys,
                        require_real_backend=True,
                        receipt_path=out_d / "run_receipt.json",
                    )
                    if not val["passed"]:
                        raise RuntimeError(f"Validation failed for {tid}: {val['errors']}")

                tstate["status"] = "COMPLETED"
                tstate["last_error"] = None
                tstate["updated_utc"] = utcnow()
                atomic_write_json(state_path, state)
                break
            except Exception as exc:
                tstate["retries"] += 1
                tstate["last_error"] = str(exc)
                tstate["status"] = "FAILED" if tstate["retries"] > max_retries else "RETRYING"
                tstate["updated_utc"] = utcnow()
                atomic_write_json(state_path, state)
                if tstate["retries"] > max_retries:
                    state["phase"] = "FAILED_MAX_RETRIES"
                    atomic_write_json(state_path, state)
                    raise
                time.sleep(10)

    state["phase"] = "FORMAL_INFERENCE_COMPLETED"
    state["updated_utc"] = utcnow()
    atomic_write_json(state_path, state)
    return state


def run_server_analyze_and_package(package_root: Path, config_path: Path, runtime_root: Path) -> dict[str, Any]:
    """Merge frozen historical baselines + formal swap predictions, analyze, validate, and package."""
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    man_dir = package_root / "manifests"
    formal_dir = runtime_root / "formal"
    analysis_dir = runtime_root / "analysis"
    delivery_dir = runtime_root / "delivery"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    delivery_dir.mkdir(parents=True, exist_ok=True)

    # 1. Validate all 5 formal tasks strictly
    tb_items = read_jsonl(man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")
    tb_ids = {r["item_id"] for r in tb_items}
    ta_meta = read_json(man_dir / "TRACK_A_EXCHANGE_META_2990.json")
    ta_all_keys = set(ta_meta.keys())

    checks: dict[str, dict[str, Any]] = {
        "track_a_swap_coh": validate_track_a_predictions(
            formal_dir / "track_a_swap_coh" / "generated_captions.json",
            expected_keys=ta_all_keys,
            require_real_backend=True,
            receipt_path=formal_dir / "track_a_swap_coh" / "run_receipt.json",
        ),
        "track_a_swap_disp": validate_track_a_predictions(
            formal_dir / "track_a_swap_disp" / "generated_captions.json",
            expected_keys=ta_all_keys,
            require_real_backend=True,
            receipt_path=formal_dir / "track_a_swap_disp" / "run_receipt.json",
        ),
    }
    for m in TRACK_B_MODELS:
        checks[f"track_b_{m}"] = validate_track_b_predictions(
            formal_dir / f"track_b_{m}" / "predictions.jsonl",
            expected_item_ids=tb_ids,
            expected_conditions=TRACK_B_NEW_CONDITIONS,
            require_real_backend=True,
        )
    val_receipt = write_validation_receipt(checks, analysis_dir / "FORMAL_VALIDATION_RECEIPT.json", is_mock=False)
    if not val_receipt["overall_passed"]:
        raise RuntimeError(f"FORMAL_VALIDATION_FAILED: {val_receipt}")

    # 2. Track A Formal Analysis
    dev300 = {x.strip() for x in (man_dir / "dev300_queries.txt").read_text(encoding="utf-8").splitlines() if x.strip()}
    yt_map = load_msrvtt_youtube_cluster_map(bn["msrvtt_videodatainfo"])
    ext_real = read_json(bn["external_test_d7_cap"])
    cap_coh = read_json(man_dir / "TRACK_A_SWAP_COH_2990_CAP.json")
    cap_disp = read_json(man_dir / "TRACK_A_SWAP_DISP_2990_CAP.json")
    arm_recs = {
        "A1": load_evcap_generated_captions(bn["frozen_A1_pred"]),
        "A7_REAL": load_evcap_generated_captions(bn["frozen_T7V1_pred"]),
        "A7_SWAP_COH": load_evcap_generated_captions(formal_dir / "track_a_swap_coh" / "generated_captions.json"),
        "A7_SWAP_DISP": load_evcap_generated_captions(formal_dir / "track_a_swap_disp" / "generated_captions.json"),
    }
    shown_caps = {
        "A7_REAL": {k: ext_real[k][0] for k in ext_real},
        "A7_SWAP_COH": {k: cap_coh[k][0] for k in cap_coh},
        "A7_SWAP_DISP": {k: cap_disp[k][0] for k in cap_disp},
    }
    ta_analysis = analyze_track_a(
        arm_records=arm_recs,
        dev300_ids=dev300,
        track_a_meta=ta_meta,
        shown_caps_by_arm=shown_caps,
        youtube_source_map=yt_map,
        allow_mock_fallback=False,
        n_boot=2000,
    )
    atomic_write_json(analysis_dir / "TRACK_A_FORMAL_ANALYSIS.json", ta_analysis)

    # 3. Track B Formal Analysis (merge frozen 6 historical + 8 new swap conditions per model)
    hist_tb = load_historical_ereal_predictions(bn["frozen_ereal_preds"], tb_ids)
    merged_tb: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for m in TRACK_B_MODELS:
        mp = dict(hist_tb[m])
        for r in read_jsonl(formal_dir / f"track_b_{m}" / "predictions.jsonl"):
            mp[(str(r["item_id"]), str(r["condition"]))] = r
        merged_tb[m] = mp
    tb_analysis = analyze_track_b(
        manifest_items=tb_items,
        predictions_by_model=merged_tb,
        is_mock=False,
        n_boot=2000,
    )
    atomic_write_json(analysis_dir / "TRACK_B_FORMAL_ANALYSIS.json", tb_analysis)

    # 4. Write automated summary report & package delivery hashes
    summary_md = generate_summary_markdown(ta_analysis, tb_analysis, val_receipt)
    atomic_write_text(delivery_dir / "DIRECTION_D_SUMMARY_REPORT.md", summary_md)
    atomic_write_json(delivery_dir / "TRACK_A_FORMAL_ANALYSIS.json", ta_analysis)
    atomic_write_json(delivery_dir / "TRACK_B_FORMAL_ANALYSIS.json", tb_analysis)
    atomic_write_json(delivery_dir / "FORMAL_VALIDATION_RECEIPT.json", val_receipt)
    deliv_manifest = package_delivery_directory(delivery_dir)

    state_path = runtime_root / "QUEUE_STATE_FORMAL.json"
    if state_path.exists():
        st = read_json(state_path)
        st["phase"] = "FORMAL_DELIVERED"
        st["updated_utc"] = utcnow()
        atomic_write_json(state_path, st)
    return deliv_manifest
