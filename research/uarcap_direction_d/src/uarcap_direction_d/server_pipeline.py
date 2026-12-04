"""BN Ubuntu RTX A6000 production execution pipeline (fixes P0 #1/#3, P1 #6/#7/#8/#9).

Key production guarantees:
  1. Track A runs ONLY via isolated subprocess under `/home/bn/anaconda3/envs/videollama2/bin/python`
     (`build_track_a_subprocess_cmd`), releasing 100% of VRAM and module state on process exit.
  2. `preflight` checks ALL configured historical SHA-256s, ALL manifest SHA-256s, ALL 3 real
     model tokenizers, AND checks Track A for BOTH direct query-donor YouTube collisions AND
     cross-block YouTube source edges (supporting deterministic pre-inference Track A-only rebuild!).
  3. Every gate receipt is version-bound to `(source_git_sha, manifest_bundle_sha256)`; stale
     receipts HARD-BLOCK formal execution.
  4. `run_server_formal_queue` tracks real `runner_pid`, `child_pid`, `heartbeat_utc`, `log_path`,
     `output_dir` for the progress-aware watchdog, and if ONE independent task fails beyond
     `max_retries`, marks ONLY that task FAILED and continues all unaffected tasks!
  5. `run_server_analyze_and_package` preserves ALL raw evidence (raw captions, all 14,400 raw
     Track B predictions, run receipts, gate receipts, manifests, audits, analyses, log index,
     SHA-256SUMS) and distinguishes `COMPLETE_VERIFIED` vs `PARTIAL_WITH_FAILURES`.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from .block_exchange_builder import build_track_a_direction_d_manifests
from .dependency_and_power_audit import audit_track_a_dependency_and_power
from .historical_loader import (
    load_evcap_generated_captions,
    load_historical_ereal_predictions,
    load_msrvtt_youtube_cluster_map,
    verify_file_sha256,
    verify_track_a_swap_visual_input_contract,
    verify_track_a_t1v1_t7v1_nesting,
)
from .io_utils import (
    atomic_write_json,
    atomic_write_text,
    read_json,
    read_jsonl,
    resolve_git_sha,
    sha256_file,
    utcnow,
)
from .packager import generate_summary_markdown, package_delivery_directory
from .protocol import EXCHANGE_SEED, TRACK_B_MODELS, TRACK_B_NEW_CONDITIONS
from .queue_runner import FORMAL_TASKS, load_or_init_queue_state
from .replay_equivalence_gate import (
    evaluate_full_historical_reuse_gate,
    verify_gate_receipt_freshness,
    verify_track_a_replay_equivalence,
    verify_track_a_visual_trace_parity,
    verify_track_b_replay_equivalence,
)
from .stats_track_a import analyze_track_a
from .stats_track_b import analyze_track_b
from .tokenizer_audit import (
    audit_track_a_tokenization,
    audit_track_b_tokenization,
    build_server_tokenizers_or_local_proxy,
)
from .track_a_adapter import build_track_a_subprocess_cmd
from .track_b_adapter import build_track_b_command
from .validator import validate_track_a_predictions, validate_track_b_predictions, write_validation_receipt


def _manifest_bundle_sha(package_root: Path) -> str:
    return sha256_file(package_root / "manifests" / "DIRECTION_D_MANIFEST_SHA256SUMS.txt")


def _verify_manifest_checksums(package_root: Path) -> dict[str, Any]:
    sums_p = package_root / "manifests" / "DIRECTION_D_MANIFEST_SHA256SUMS.txt"
    if not sums_p.exists():
        return {"passed": False, "n_checked": 0, "mismatches": ["MISSING_MANIFEST_SHA256SUMS"]}
    mismatches = []
    n_checked = 0
    for line in sums_p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        exp, rel = line.split("  ", 1)
        p = package_root / rel
        n_checked += 1
        if not p.exists() or sha256_file(p).lower() != exp.lower():
            mismatches.append(rel)
    return {"passed": len(mismatches) == 0 and n_checked > 0, "n_checked": n_checked, "mismatches": mismatches}


def _check_track_a_youtube_isolation(
    ta_meta: dict[str, Any],
    heldout_keys: list[str],
    yt_map: dict[str, str],
) -> dict[str, Any]:
    """Check BOTH direct query-donor YouTube collisions AND cross-block shared YouTube source edges."""
    direct_collisions = 0
    blocks_by_yt: dict[str, set[str]] = {}
    for k in heldout_keys:
        vid = Path(k).stem
        q_yt = yt_map.get(vid, vid)
        m = ta_meta[k]
        blocks_by_yt.setdefault(q_yt, set()).add(str(m["exchange_block_id"]))
        if yt_map.get(m["swap_coh_donor_video_id"], m["swap_coh_donor_video_id"]) == q_yt:
            direct_collisions += 1
        for dvid in m["swap_disp_donor_video_ids"]:
            if yt_map.get(dvid, dvid) == q_yt:
                direct_collisions += 1
    cross_block_yt_sources = sum(1 for bs in blocks_by_yt.values() if len(bs) > 1)
    return {
        "n_unique_youtube_clusters": len(blocks_by_yt),
        "direct_query_donor_collisions": direct_collisions,
        "cross_block_shared_youtube_sources": cross_block_yt_sources,
        "strict_youtube_isolation_passed": (direct_collisions == 0 and cross_block_yt_sources == 0),
    }


def _task_externally_marked_failed(state_path: Path | None, task_id: str | None) -> bool:
    """Return True if watchdog already terminated/marked this task FAILED on disk."""
    if not state_path or not task_id or not state_path.exists():
        return False
    try:
        disk_state = read_json(state_path)
        return str((disk_state.get("tasks") or {}).get(task_id, {}).get("status", "")) == "FAILED"
    except Exception:
        return False


def _mark_queue_state_blocked(runtime_root: Path, reason: str) -> None:
    """Persist terminal BLOCKED_BY_GATE phase so neither systemd nor watchdog restarts a failed gate."""
    state_path = runtime_root / "QUEUE_STATE_FORMAL.json"
    state = load_or_init_queue_state(state_path, mode="FORMAL_GPU")
    state["phase"] = "BLOCKED_BY_GATE"
    state["block_reason"] = str(reason)
    state["current_task_id"] = None
    state["child_pid"] = None
    state["updated_utc"] = utcnow()
    atomic_write_json(state_path, state)


def _run_subprocess_tracked(
    cmd: list[str],
    *,
    cwd: Path,
    log_path: Path,
    env_extra: dict[str, str] | None = None,
    state_path: Path | None = None,
    state: dict[str, Any] | None = None,
    task_id: str | None = None,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n[{utcnow()}] EXEC: {' '.join(cmd)}\n")
        lf.flush()
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=lf, stderr=subprocess.STDOUT, text=True, env=env)
        if state_path and state is not None and task_id and not _task_externally_marked_failed(state_path, task_id):
            state["runner_pid"] = os.getpid()
            state["child_pid"] = proc.pid
            state["tasks"][task_id]["child_pid"] = proc.pid
            state["runner_heartbeat_utc"] = utcnow()
            state["updated_utc"] = utcnow()
            atomic_write_json(state_path, state)
        while proc.poll() is None:
            time.sleep(30)
            if state_path and state is not None:
                if _task_externally_marked_failed(state_path, task_id):
                    # Watchdog already stopped/failed this task; do NOT overwrite state!
                    break
                # Runner liveness timestamp ONLY (never treated as inference progress by watchdog).
                state["runner_heartbeat_utc"] = utcnow()
                state["updated_utc"] = utcnow()
                atomic_write_json(state_path, state)
        rc = proc.wait()
    if state_path and state is not None and task_id and not _task_externally_marked_failed(state_path, task_id):
        state["child_pid"] = None
        state["tasks"][task_id]["child_pid"] = None
        state["runner_heartbeat_utc"] = utcnow()
        atomic_write_json(state_path, state)
    if rc != 0:
        raise RuntimeError(f"Subprocess exited {rc}; inspect {log_path}")


def run_server_preflight(
    package_root: Path,
    config_path: Path,
    runtime_root: Path,
    *,
    allow_proxy_tokenizer: bool = False,
    rebuild_track_a_on_yt_collision: bool = False,
) -> dict[str, Any]:
    """Complete pre-inference gate covering ALL historical SHA-256s, manifests, real tokenizers, & YT sources."""
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    exp_sha = cfg["expected_sha256"]
    man_dir = package_root / "manifests"
    gates_dir = runtime_root / "gates"
    gates_dir.mkdir(parents=True, exist_ok=True)

    git_sha = resolve_git_sha(package_root)
    usage = shutil.disk_usage(str(runtime_root if runtime_root.exists() else Path.cwd()))
    free_gb = round(usage.free / (1024 ** 3), 2)
    disk_ok = free_gb >= float(cfg["guards"]["min_free_disk_gb"])

    # 1. Verify ALL configured historical SHA-256 assets (P1 #6!)
    asset_checks = {
        "evcap_eval_script": (bn["evcap_eval_script"], exp_sha["evcap_eval_script"]),
        "evcap_checkpoint": (bn["evcap_checkpoint"], exp_sha["evcap_checkpoint"]),
        "msrvtt_test_yaml": (bn["msrvtt_test_yaml"], exp_sha["msrvtt_test_yaml"]),
        "msrvtt_frame_tsv": (bn["msrvtt_frame_tsv"], exp_sha["msrvtt_frame_tsv"]),
        "external_test_d7_cap": (bn["external_test_d7_cap"], exp_sha["external_test_d7_cap"]),
        "external_test_d7_sims": (bn["external_test_d7_sims"], exp_sha["external_test_d7_sims"]),
        "frozen_A1_predictions": (bn["frozen_A1_pred"], exp_sha["frozen_A1_predictions"]),
        "frozen_T7V1_predictions": (bn["frozen_T7V1_pred"], exp_sha["frozen_T7V1_predictions"]),
        "frozen_ereal_videollama": (bn["frozen_ereal_preds"]["videollama"], exp_sha["frozen_ereal_videollama"]),
        "frozen_ereal_mistral": (bn["frozen_ereal_preds"]["mistral"], exp_sha["frozen_ereal_mistral"]),
        "frozen_ereal_qwen35_9b": (bn["frozen_ereal_preds"]["qwen35_9b"], exp_sha["frozen_ereal_qwen35_9b"]),
    }
    reuse_receipt = evaluate_full_historical_reuse_gate(asset_sha_checks=asset_checks)

    # 2. Verify frozen manifest SHA-256SUMS before any rebuild check
    man_sha_check = _verify_manifest_checksums(package_root)

    # 3. Load real 3-model tokenizers BEFORE any optional Track A rebuild
    model_dirs = {
        "videollama": bn["vicuna_dir"],
        "mistral": bn["model_paths"]["mistral"],
        "qwen35_9b": bn["model_paths"]["qwen35_9b"],
    }
    toks = build_server_tokenizers_or_local_proxy(model_dirs, require_real=not allow_proxy_tokenizer)

    # 4. Check Track A true EVCap CAP/SIMS input contract + YouTube source isolation
    ext_real = read_json(bn["external_test_d7_cap"])
    ext_sims = read_json(bn["external_test_d7_sims"])
    dev300 = {x.strip() for x in (man_dir / "dev300_queries.txt").read_text(encoding="utf-8").splitlines() if x.strip()}
    d7_cap_sims_alignment = verify_track_a_t1v1_t7v1_nesting(ext_real, ext_sims, dev300)
    heldout_keys = [k for k in sorted(ext_real.keys()) if Path(k).stem not in dev300]
    yt_map = load_msrvtt_youtube_cluster_map(bn["msrvtt_videodatainfo"])
    ta_meta = read_json(man_dir / "TRACK_A_EXCHANGE_META_2990.json")
    yt_audit_before = _check_track_a_youtube_isolation(ta_meta, heldout_keys, yt_map)

    rebuild_receipt = None
    if (not yt_audit_before["strict_youtube_isolation_passed"]) and rebuild_track_a_on_yt_collision:
        # Deterministic pre-inference Track A ONLY rebuild (fixed seed=20261204; real Vicuna tokenizer + real d7_sims!)
        cap_coh_new, sims_coh_new, cap_disp_new, sims_disp_new, ta_meta_new, ta_audit_new = build_track_a_direction_d_manifests(
            ext_real,
            dev300,
            ext_test_sims=ext_sims,
            youtube_source_map=yt_map,
            vicuna_tok_fn=toks["videollama"][0],
            vicuna_tok_label=toks["videollama"][1],
            is_real_tokenizer=toks["videollama"][2],
            seed=EXCHANGE_SEED,
        )
        yt_audit_after = _check_track_a_youtube_isolation(ta_meta_new, heldout_keys, yt_map)
        dep_after = audit_track_a_dependency_and_power(ta_meta_new, ext_real, yt_map, None)
        assert yt_audit_after["strict_youtube_isolation_passed"], f"Track A YT rebuild still failed: {yt_audit_after}"
        assert dep_after["block_isolation_verified"], f"Track A YT rebuild cross-block edges > 0: {dep_after}"

        old_bundle_sha = _manifest_bundle_sha(package_root)
        atomic_write_json(man_dir / "TRACK_A_SWAP_COH_2990_CAP.json", cap_coh_new, indent=None)
        atomic_write_json(man_dir / "TRACK_A_SWAP_COH_2990_SIMS.json", sims_coh_new, indent=None)
        atomic_write_json(man_dir / "TRACK_A_SWAP_DISP_2990_CAP.json", cap_disp_new, indent=None)
        atomic_write_json(man_dir / "TRACK_A_SWAP_DISP_2990_SIMS.json", sims_disp_new, indent=None)
        atomic_write_json(man_dir / "TRACK_A_EXCHANGE_META_2990.json", ta_meta_new)

        # Update DATA_MATCHING_AUDIT & DONOR_DEPENDENCY_AND_POWER_AUDIT (Track A sections only!)
        dma = read_json(man_dir / "audits" / "DATA_MATCHING_AUDIT.json")
        dma["track_a_exchange_audit"] = ta_audit_new
        atomic_write_json(man_dir / "audits" / "DATA_MATCHING_AUDIT.json", dma)

        dda = read_json(man_dir / "audits" / "DONOR_DEPENDENCY_AND_POWER_AUDIT.json")
        dda["track_a"] = dep_after
        atomic_write_json(man_dir / "audits" / "DONOR_DEPENDENCY_AND_POWER_AUDIT.json", dda)

        # Re-seal DIRECTION_D_MANIFEST_SHA256SUMS.txt
        old_lines = (man_dir / "DIRECTION_D_MANIFEST_SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
        new_lines = []
        for l in old_lines:
            if not l.strip():
                continue
            _, rel = l.split("  ", 1)
            new_lines.append(f"{sha256_file(package_root / rel)}  {rel}")
        atomic_write_text(man_dir / "DIRECTION_D_MANIFEST_SHA256SUMS.txt", "\n".join(new_lines) + "\n")
        new_bundle_sha = _manifest_bundle_sha(package_root)
        ta_meta = ta_meta_new
        man_sha_check = _verify_manifest_checksums(package_root)
        rebuild_receipt = {
            "triggered": True,
            "seed_unchanged": EXCHANGE_SEED,
            "track_b_untouched": True,
            "before": yt_audit_before,
            "after": yt_audit_after,
            "old_manifest_bundle_sha256": old_bundle_sha,
            "new_manifest_bundle_sha256": new_bundle_sha,
        }
        atomic_write_json(gates_dir / "TRACK_A_YT_REBUILD_DIFF_AUDIT.json", rebuild_receipt)
        yt_audit_final = yt_audit_after
    else:
        yt_audit_final = yt_audit_before

    # 5. Verify Track A swapped CAP/SIMS visual input invariance against historical d7_cap & d7_sims
    cap_coh = read_json(man_dir / "TRACK_A_SWAP_COH_2990_CAP.json")
    sims_coh = read_json(man_dir / "TRACK_A_SWAP_COH_2990_SIMS.json")
    cap_disp = read_json(man_dir / "TRACK_A_SWAP_DISP_2990_CAP.json")
    sims_disp = read_json(man_dir / "TRACK_A_SWAP_DISP_2990_SIMS.json")
    swap_visual_contracts = {
        "A7_SWAP_COH": verify_track_a_swap_visual_input_contract(ext_real, ext_sims, cap_coh, sims_coh, arm_name="A7_SWAP_COH"),
        "A7_SWAP_DISP": verify_track_a_swap_visual_input_contract(ext_real, ext_sims, cap_disp, sims_disp, arm_name="A7_SWAP_DISP"),
    }
    swap_visual_contracts_ok = all(v["passed"] for v in swap_visual_contracts.values())

    # 6. Real 3-model tokenizer & exact prompt preflight check
    tb_items = read_jsonl(man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")
    tb_tok = audit_track_b_tokenization(tb_items, toks)

    prompt_file = Path(bn["evcap_work_dir"]) / bn["evcap_prompt_path"]
    prompt_tmpl = prompt_file.read_text(encoding="utf-8").strip() if prompt_file.exists() else None
    ta_tok = audit_track_a_tokenization(
        ext_real,
        cap_coh,
        cap_disp,
        heldout_keys,
        toks["videollama"][0],
        toks["videollama"][1],
        toks["videollama"][2],
        prompt_template_text=prompt_tmpl,
    )

    bundle_sha = _manifest_bundle_sha(package_root)
    passed = (
        disk_ok
        and reuse_receipt["overall_passed"]
        and d7_cap_sims_alignment["strict_nesting_verified"]
        and swap_visual_contracts_ok
        and man_sha_check["passed"]
        and yt_audit_final["strict_youtube_isolation_passed"]
        and tb_tok["preflight_token_gate_pass"]
        and ta_tok["preflight_token_gate_pass"]
    )
    receipt = {
        "schema": "uarcap_direction_d.server_preflight_receipt.v2",
        "generated_utc": utcnow(),
        "source_git_sha": git_sha,
        "manifest_bundle_sha256": bundle_sha,
        "overall_passed": passed,
        "disk_free_gb": free_gb,
        "disk_ok": disk_ok,
        "asset_sha_ok": reuse_receipt["overall_passed"],
        "asset_blockers": reuse_receipt["blockers"],
        "asset_sha_checks": reuse_receipt["asset_sha_checks"],
        "d7_cap_sims_alignment": d7_cap_sims_alignment,
        "track_a_swap_visual_input_contracts": swap_visual_contracts,
        "track_a_swap_visual_contracts_ok": swap_visual_contracts_ok,
        "manifest_checksum_audit": man_sha_check,
        "track_a_youtube_isolation": yt_audit_final,
        "track_a_youtube_rebuild_receipt": rebuild_receipt,
        "track_a_token_gate_pass": ta_tok["preflight_token_gate_pass"],
        "track_b_token_gate_pass": tb_tok["preflight_token_gate_pass"],
        "track_a_token_audit": ta_tok,
        "track_b_token_audit": tb_tok,
    }
    atomic_write_json(gates_dir / "PREFLIGHT_RECEIPT.json", receipt)
    if not passed:
        _mark_queue_state_blocked(runtime_root, f"PREFLIGHT_FAILED:{gates_dir / 'PREFLIGHT_RECEIPT.json'}")
        raise RuntimeError(f"PREFLIGHT_FAILED: see {gates_dir / 'PREFLIGHT_RECEIPT.json'}")
    return receipt


def run_server_replay_smoke_gate(package_root: Path, config_path: Path, runtime_root: Path) -> dict[str, Any]:
    """Run same-condition historical replay in isolated model subprocesses & verify visual/output parity."""
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    man_dir = package_root / "manifests"
    rep_dir = runtime_root / "replay_smoke"
    rep_dir.mkdir(parents=True, exist_ok=True)
    git_sha = resolve_git_sha(package_root)
    bundle_sha = _manifest_bundle_sha(package_root)
    py_env = {"PYTHONPATH": f"{package_root / 'src'}:{os.environ.get('PYTHONPATH', '')}"}

    # 1. Track A same-condition replay (16 videos via isolated videollama2 subprocess + visual trace!)
    ta_rep_dir = rep_dir / "track_a_t7v1_replay16"
    ta_rep_ids_file = man_dir / "TRACK_A_REPLAY16_VIDEO_IDS.txt"
    exp_rep_ids = [x.strip() for x in ta_rep_ids_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    cmd_ta = build_track_a_subprocess_cmd(
        python_videollama=bn["python_videollama"],
        evcap_work_dir=bn["evcap_work_dir"],
        eval_script=bn["evcap_eval_script"],
        canonical_checkpoint=bn["evcap_checkpoint"],
        task_out_dir=ta_rep_dir,
        arm_name="replay_T7V1",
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
        smoke_limit=16,
        expected_video_ids_file=ta_rep_ids_file,
        record_visual_trace=True,
        source_git_sha=git_sha,
    )
    _run_subprocess_tracked(cmd_ta, cwd=runtime_root, log_path=ta_rep_dir / "runner.log", env_extra=py_env)
    ta_replay_recs = load_evcap_generated_captions(ta_rep_dir / "generated_captions.json")
    hist_t7v1_recs = load_evcap_generated_captions(bn["frozen_T7V1_pred"])
    ta_gate = verify_track_a_replay_equivalence(
        replay_records=ta_replay_recs,
        historical_records=hist_t7v1_recs,
        expected_video_ids=exp_rep_ids,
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
        _run_subprocess_tracked(cmd, cwd=runtime_root, log_path=m_out / "runner.log")
        rep_rows = read_jsonl(m_out / "predictions.jsonl")
        tb_gates[m] = verify_track_b_replay_equivalence(
            model_key=m,
            replay_rows=rep_rows,
            historical_indexed=hist_tb[m],
            require_real_backend=True,
            min_exact_answer_match=float(cfg["guards"]["replay_min_track_b_answer_match"]),
        )

    receipt = evaluate_full_historical_reuse_gate(
        asset_sha_checks={},
        track_a_replay=ta_gate,
        track_b_replays=tb_gates,
        source_git_sha=git_sha,
        manifest_bundle_sha256=bundle_sha,
        out_path=runtime_root / "gates" / "REPLAY_SMOKE_GATE_RECEIPT.json",
    )
    if not receipt["overall_passed"]:
        _mark_queue_state_blocked(runtime_root, f"HISTORICAL_REPLAY_GATE_FAILED:{receipt['blockers']}")
        raise RuntimeError(f"HISTORICAL_REPLAY_GATE_FAILED: {receipt['blockers']}")
    return receipt


def run_server_swap_smoke_gate(package_root: Path, config_path: Path, runtime_root: Path) -> dict[str, Any]:
    """Run swap smoke with pre-determined expected IDs + hard GPU visual tensor parity check (P0 #3, P1 #7)."""
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    man_dir = package_root / "manifests"
    smk_dir = runtime_root / "swap_smoke"
    smk_dir.mkdir(parents=True, exist_ok=True)
    git_sha = resolve_git_sha(package_root)
    bundle_sha = _manifest_bundle_sha(package_root)
    py_env = {"PYTHONPATH": f"{package_root / 'src'}:{os.environ.get('PYTHONPATH', '')}"}

    smoke8_file = man_dir / "TRACK_A_SMOKE8_VIDEO_IDS.txt"
    exp_smoke8_list = [x.strip() for x in smoke8_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    exp_smoke8 = set(exp_smoke8_list)
    replay16_file = man_dir / "TRACK_A_REPLAY16_VIDEO_IDS.txt"
    exp_replay16_list = [x.strip() for x in replay16_file.read_text(encoding="utf-8").splitlines() if x.strip()]

    checks: dict[str, dict[str, Any]] = {}
    swap_traces: dict[str, Path] = {}
    for arm, cap_fn, sims_fn in (
        ("A7_SWAP_COH", "TRACK_A_SWAP_COH_2990_CAP.json", "TRACK_A_SWAP_COH_2990_SIMS.json"),
        ("A7_SWAP_DISP", "TRACK_A_SWAP_DISP_2990_CAP.json", "TRACK_A_SWAP_DISP_2990_SIMS.json"),
    ):
        out_d = smk_dir / f"track_a_{arm.lower()}"
        cmd_ta = build_track_a_subprocess_cmd(
            python_videollama=bn["python_videollama"],
            evcap_work_dir=bn["evcap_work_dir"],
            eval_script=bn["evcap_eval_script"],
            canonical_checkpoint=bn["evcap_checkpoint"],
            task_out_dir=out_d,
            arm_name=f"smoke_{arm}",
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
            smoke_limit=8,
            expected_video_ids_file=smoke8_file,
            record_visual_trace=True,
            source_git_sha=git_sha,
        )
        _run_subprocess_tracked(cmd_ta, cwd=runtime_root, log_path=out_d / "runner.log", env_extra=py_env)
        checks[f"smoke_{arm}"] = validate_track_a_predictions(
            out_d / "generated_captions.json",
            expected_keys=exp_smoke8,
            require_real_backend=True,
            receipt_path=out_d / "run_receipt.json",
            expected_git_sha=git_sha,
        )
        swap_traces[arm] = out_d / "visual_trace.jsonl"

    # Hard GPU visual tensor parity check vs replay T7V1 trace (fail-closed if trace missing or incomplete)!
    base_trace = runtime_root / "replay_smoke" / "track_a_t7v1_replay16" / "visual_trace.jsonl"
    checks["track_a_visual_tensor_parity"] = verify_track_a_visual_trace_parity(
        baseline_trace_path=base_trace,
        swap_trace_paths=swap_traces,
        expected_baseline_ids=exp_replay16_list,
        expected_swap_ids=exp_smoke8_list,
    )

    smk30_path = man_dir / "EREAL_DIRECTION_D_SMOKE30_MANIFEST.jsonl"
    smk30_items = read_jsonl(smk30_path)
    smk30_ids = {r["item_id"] for r in smk30_items}
    smk30_gt = {r["item_id"]: r["correct_presented_letter"] for r in smk30_items}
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
        _run_subprocess_tracked(cmd, cwd=runtime_root, log_path=out_d / "runner.log")
        checks[f"smoke_track_b_{m}"] = validate_track_b_predictions(
            out_d / "predictions.jsonl",
            model_key=m,
            expected_item_ids=smk30_ids,
            expected_conditions=TRACK_B_NEW_CONDITIONS,
            correct_letter_by_item=smk30_gt,
            require_real_backend=True,
            expected_git_sha=git_sha,
            min_parse_rate=float(cfg["guards"]["smoke_min_parse_rate"]),
        )

    receipt = write_validation_receipt(checks, runtime_root / "gates" / "SWAP_SMOKE_GATE_RECEIPT.json", is_mock=False)
    receipt["source_git_sha"] = git_sha
    receipt["manifest_bundle_sha256"] = bundle_sha
    atomic_write_json(runtime_root / "gates" / "SWAP_SMOKE_GATE_RECEIPT.json", receipt)
    if not receipt["overall_passed"]:
        _mark_queue_state_blocked(runtime_root, "SWAP_SMOKE_GATE_FAILED")
        raise RuntimeError(f"SWAP_SMOKE_GATE_FAILED: {receipt}")
    return receipt


def run_server_formal_queue(package_root: Path, config_path: Path, runtime_root: Path) -> dict[str, Any]:
    """Execute serial formal queue; enforces non-stale gate receipts and preserves unaffected tasks on failure."""
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    man_dir = package_root / "manifests"
    gates_dir = runtime_root / "gates"
    formal_dir = runtime_root / "formal"
    formal_dir.mkdir(parents=True, exist_ok=True)
    state_path = runtime_root / "QUEUE_STATE_FORMAL.json"
    state = load_or_init_queue_state(state_path, mode="FORMAL_GPU")

    git_sha = resolve_git_sha(package_root)
    bundle_sha = _manifest_bundle_sha(package_root)
    py_env = {"PYTHONPATH": f"{package_root / 'src'}:{os.environ.get('PYTHONPATH', '')}"}

    # Reject missing, failed, OR stale gate receipts (P1 #6!)
    for req_gate in ("PREFLIGHT_RECEIPT.json", "REPLAY_SMOKE_GATE_RECEIPT.json", "SWAP_SMOKE_GATE_RECEIPT.json"):
        ok, err = verify_gate_receipt_freshness(
            gates_dir / req_gate,
            expected_git_sha=git_sha,
            expected_manifest_bundle_sha256=bundle_sha,
        )
        if not ok:
            state["phase"] = "BLOCKED_BY_GATE"
            state["updated_utc"] = utcnow()
            atomic_write_json(state_path, state)
            raise RuntimeError(f"FORMAL_QUEUE_BLOCKED: {err}")

    state["runner_pid"] = os.getpid()
    state["replay_gate_passed"] = True
    state["swap_smoke_gate_passed"] = True
    state["phase"] = "FORMAL_RUNNING"
    atomic_write_json(state_path, state)

    max_retries = int(cfg["guards"]["max_retries_per_task"])
    tb_man_path = man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl"
    tb_items = read_jsonl(tb_man_path)
    tb_ids = {r["item_id"] for r in tb_items}
    tb_gt = {r["item_id"]: r["correct_presented_letter"] for r in tb_items}
    ta_all_keys = set(read_json(man_dir / "TRACK_A_SWAP_COH_2990_CAP.json").keys())

    for tid in FORMAL_TASKS:
        tstate = state["tasks"][tid]
        if tstate["status"] in ("COMPLETED", "FAILED"):
            continue
        out_d = formal_dir / tid
        out_d.mkdir(parents=True, exist_ok=True)
        log_p = out_d / "runner.log"
        tstate["output_dir"] = str(out_d)
        tstate["log_path"] = str(log_p)
        tstate["started_utc"] = tstate.get("started_utc") or utcnow()
        state["current_task_id"] = tid
        state["current_task_started_utc"] = tstate["started_utc"]
        state["current_task_output_dir"] = str(out_d)
        state["current_task_log_path"] = str(log_p)

        while tstate["retries"] <= max_retries:
            if _task_externally_marked_failed(state_path, tid):
                state = read_json(state_path)
                break
            tstate["status"] = "RUNNING"
            tstate["updated_utc"] = utcnow()
            state["runner_heartbeat_utc"] = utcnow()
            atomic_write_json(state_path, state)
            try:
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
                    _run_subprocess_tracked(cmd, cwd=runtime_root, log_path=log_p, state_path=state_path, state=state, task_id=tid)
                    val = validate_track_b_predictions(
                        out_d / "predictions.jsonl",
                        model_key=m,
                        expected_item_ids=tb_ids,
                        expected_conditions=TRACK_B_NEW_CONDITIONS,
                        correct_letter_by_item=tb_gt,
                        require_real_backend=True,
                        expected_git_sha=git_sha,
                    )
                    if not val["passed"]:
                        raise RuntimeError(f"Validation failed for {tid}: {val['errors']}")
                else:
                    cap_fn = "TRACK_A_SWAP_COH_2990_CAP.json" if tid == "track_a_swap_coh" else "TRACK_A_SWAP_DISP_2990_CAP.json"
                    sims_fn = "TRACK_A_SWAP_COH_2990_SIMS.json" if tid == "track_a_swap_coh" else "TRACK_A_SWAP_DISP_2990_SIMS.json"
                    cmd_ta = build_track_a_subprocess_cmd(
                        python_videollama=bn["python_videollama"],
                        evcap_work_dir=bn["evcap_work_dir"],
                        eval_script=bn["evcap_eval_script"],
                        canonical_checkpoint=bn["evcap_checkpoint"],
                        task_out_dir=out_d,
                        arm_name=tid,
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
                        smoke_limit=0,
                        source_git_sha=git_sha,
                    )
                    _run_subprocess_tracked(cmd_ta, cwd=runtime_root, log_path=log_p, env_extra=py_env, state_path=state_path, state=state, task_id=tid)
                    val = validate_track_a_predictions(
                        out_d / "generated_captions.json",
                        expected_keys=ta_all_keys,
                        require_real_backend=True,
                        receipt_path=out_d / "run_receipt.json",
                        expected_git_sha=git_sha,
                    )
                    if not val["passed"]:
                        raise RuntimeError(f"Validation failed for {tid}: {val['errors']}")

                if _task_externally_marked_failed(state_path, tid):
                    state = read_json(state_path)
                    break
                tstate["status"] = "COMPLETED"
                tstate["finished_utc"] = utcnow()
                tstate["last_error"] = None
                tstate["updated_utc"] = utcnow()
                atomic_write_json(state_path, state)
                break
            except Exception as exc:
                if _task_externally_marked_failed(state_path, tid):
                    # Watchdog already stopped/failed this task; preserve FAILED without overwriting!
                    state = read_json(state_path)
                    break
                tstate["retries"] += 1
                tstate["last_error"] = str(exc)
                tstate["status"] = "FAILED" if tstate["retries"] > max_retries else "RETRYING"
                tstate["updated_utc"] = utcnow()
                atomic_write_json(state_path, state)
                if tstate["retries"] > max_retries:
                    # Preserve & continue independent unaffected tasks (P1 #9)!
                    break
                time.sleep(10)

    state["current_task_id"] = None
    state["current_task_started_utc"] = None
    failed_tasks = [k for k, v in state["tasks"].items() if v["status"] != "COMPLETED"]
    state["phase"] = "FORMAL_INFERENCE_PARTIAL" if failed_tasks else "FORMAL_INFERENCE_COMPLETED"
    state["updated_utc"] = utcnow()
    atomic_write_json(state_path, state)
    return state


def copy_self_verifiable_manifest_bundle(package_root: Path, delivery_dir: Path) -> dict[str, Any]:
    """Copy ALL files listed in DIRECTION_D_MANIFEST_SHA256SUMS.txt + the checksum file itself into delivery_dir."""
    sums_src = package_root / "manifests" / "DIRECTION_D_MANIFEST_SHA256SUMS.txt"
    if not sums_src.exists():
        raise FileNotFoundError(f"Missing manifest checksum file: {sums_src}")
    sums_dst = delivery_dir / "manifests" / "DIRECTION_D_MANIFEST_SHA256SUMS.txt"
    sums_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sums_src, sums_dst)
    copied: list[str] = []
    for line in sums_src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        _exp, rel = line.split("  ", 1)
        src_p = package_root / rel
        if not src_p.exists():
            raise FileNotFoundError(f"Manifest bundle missing source file: {src_p}")
        dst_p = delivery_dir / rel
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, dst_p)
        copied.append(rel)
    verify = _verify_manifest_checksums(delivery_dir)
    if not verify["passed"]:
        raise RuntimeError(f"DELIVERY_MANIFEST_BUNDLE_SELF_VERIFY_FAILED: {verify}")
    return {"copied_files": copied, "n_copied": len(copied), "self_verification": verify}


def run_server_analyze_and_package(package_root: Path, config_path: Path, runtime_root: Path) -> dict[str, Any]:
    """Bundle ALL raw outputs, receipts, complete self-verifiable manifests, audits, analyses, and status."""
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    man_dir = package_root / "manifests"
    gates_dir = runtime_root / "gates"
    formal_dir = runtime_root / "formal"
    analysis_dir = runtime_root / "analysis"
    delivery_dir = runtime_root / "delivery"
    for d in (analysis_dir, delivery_dir, delivery_dir / "raw_predictions", delivery_dir / "receipts", delivery_dir / "gates", delivery_dir / "manifests"):
        d.mkdir(parents=True, exist_ok=True)

    git_sha = resolve_git_sha(package_root)
    tb_items = read_jsonl(man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")
    tb_ids = {r["item_id"] for r in tb_items}
    tb_gt = {r["item_id"]: r["correct_presented_letter"] for r in tb_items}
    ta_meta = read_json(man_dir / "TRACK_A_EXCHANGE_META_2990.json")
    ta_all_keys = set(ta_meta.keys())

    # Validate each independent task
    checks: dict[str, dict[str, Any]] = {
        "track_a_swap_coh": validate_track_a_predictions(
            formal_dir / "track_a_swap_coh" / "generated_captions.json",
            expected_keys=ta_all_keys,
            require_real_backend=True,
            receipt_path=formal_dir / "track_a_swap_coh" / "run_receipt.json",
            expected_git_sha=git_sha,
        ),
        "track_a_swap_disp": validate_track_a_predictions(
            formal_dir / "track_a_swap_disp" / "generated_captions.json",
            expected_keys=ta_all_keys,
            require_real_backend=True,
            receipt_path=formal_dir / "track_a_swap_disp" / "run_receipt.json",
            expected_git_sha=git_sha,
        ),
    }
    for m in TRACK_B_MODELS:
        checks[f"track_b_{m}"] = validate_track_b_predictions(
            formal_dir / f"track_b_{m}" / "predictions.jsonl",
            model_key=m,
            expected_item_ids=tb_ids,
            expected_conditions=TRACK_B_NEW_CONDITIONS,
            correct_letter_by_item=tb_gt,
            require_real_backend=True,
            expected_git_sha=git_sha,
        )
    val_receipt = write_validation_receipt(checks, analysis_dir / "FORMAL_VALIDATION_RECEIPT.json", is_mock=False)

    # Read real-tokenizer strict IDs from PREFLIGHT_RECEIPT.json if available
    pf_path = gates_dir / "PREFLIGHT_RECEIPT.json"
    pf_rec = read_json(pf_path) if pf_path.exists() else {}
    real_ta_strict = set(pf_rec.get("track_a_token_audit", {}).get("strict_sensitivity_video_keys", [])) or None
    real_tb_strict = set(pf_rec.get("track_b_token_audit", {}).get("strict_sensitivity_item_ids", [])) or None

    # Copy ALL raw evidence, run receipts, gate receipts, manifests, and audits into delivery_dir (P1 #9!)
    log_index: dict[str, Any] = {}
    for tid in FORMAL_TASKS:
        td = formal_dir / tid
        if (td / "generated_captions.json").exists():
            shutil.copy2(td / "generated_captions.json", delivery_dir / "raw_predictions" / f"{tid}_generated_captions.json")
        if (td / "predictions.jsonl").exists():
            shutil.copy2(td / "predictions.jsonl", delivery_dir / "raw_predictions" / f"{tid}_predictions.jsonl")
        if (td / "run_receipt.json").exists():
            shutil.copy2(td / "run_receipt.json", delivery_dir / "receipts" / f"{tid}_run_receipt.json")
        if (td / "runner.log").exists():
            log_index[tid] = {"path": str(td / "runner.log"), "bytes": (td / "runner.log").stat().st_size}

    for gf in sorted(gates_dir.glob("*.json")):
        shutil.copy2(gf, delivery_dir / "gates" / gf.name)
    manifest_bundle_audit = copy_self_verifiable_manifest_bundle(package_root, delivery_dir)

    # Run Track A analysis if both Track A arms passed
    ta_analysis = None
    if checks["track_a_swap_coh"]["passed"] and checks["track_a_swap_disp"]["passed"]:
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
        heldout_set = {k for k in ext_real if Path(k).stem not in dev300}
        ta_analysis = analyze_track_a(
            arm_records=arm_recs,
            dev300_ids=dev300,
            track_a_meta=ta_meta,
            shown_caps_by_arm=shown_caps,
            expected_heldout_keys=heldout_set,
            youtube_source_map=yt_map,
            real_tokenizer_strict_keys=real_ta_strict,
            allow_mock_fallback=False,
            n_boot=2000,
        )
        atomic_write_json(analysis_dir / "TRACK_A_FORMAL_ANALYSIS.json", ta_analysis)
        atomic_write_json(delivery_dir / "TRACK_A_FORMAL_ANALYSIS.json", ta_analysis)

    # Run Track B analysis for all Track B models that passed (never discard passed models!)
    passed_tb_models = [m for m in TRACK_B_MODELS if checks[f"track_b_{m}"]["passed"]]
    tb_analysis = None
    if passed_tb_models:
        hist_tb = load_historical_ereal_predictions(bn["frozen_ereal_preds"], tb_ids, require_real_backend=True)
        merged_tb: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
        for m in passed_tb_models:
            mp = dict(hist_tb[m])
            for r in read_jsonl(formal_dir / f"track_b_{m}" / "predictions.jsonl"):
                mp[(str(r["item_id"]), str(r["condition"]))] = r
            merged_tb[m] = mp
        tb_analysis = analyze_track_b(
            manifest_items=tb_items,
            predictions_by_model=merged_tb,
            models_to_evaluate=passed_tb_models,
            real_tokenizer_strict_item_ids=real_tb_strict,
            is_mock=False,
            n_boot=2000,
        )
        atomic_write_json(analysis_dir / "TRACK_B_FORMAL_ANALYSIS.json", tb_analysis)
        atomic_write_json(delivery_dir / "TRACK_B_FORMAL_ANALYSIS.json", tb_analysis)

    if ta_analysis and tb_analysis:
        summary_md = generate_summary_markdown(ta_analysis, tb_analysis, val_receipt)
        atomic_write_text(delivery_dir / "DIRECTION_D_SUMMARY_REPORT.md", summary_md)

    delivery_status = "COMPLETE_VERIFIED" if val_receipt["overall_passed"] else "PARTIAL_WITH_FAILURES"
    status_payload = {
        "schema": "uarcap_direction_d.final_delivery_status.v1",
        "generated_utc": utcnow(),
        "source_git_sha": git_sha,
        "delivery_status": delivery_status,
        "failed_tasks": [k for k, v in checks.items() if not v["passed"]],
        "passed_tasks": [k for k, v in checks.items() if v["passed"]],
        "track_a_analysis_written": ta_analysis is not None,
        "track_b_models_analyzed": passed_tb_models,
        "manifest_bundle_self_verification": manifest_bundle_audit["self_verification"],
    }
    atomic_write_json(delivery_dir / "FORMAL_VALIDATION_RECEIPT.json", val_receipt)
    atomic_write_json(delivery_dir / "LOG_INDEX.json", log_index)
    atomic_write_json(delivery_dir / "FINAL_DELIVERY_STATUS.json", status_payload)
    deliv_manifest = package_delivery_directory(delivery_dir)

    state_path = runtime_root / "QUEUE_STATE_FORMAL.json"
    if state_path.exists():
        st = read_json(state_path)
        st["phase"] = delivery_status
        st["updated_utc"] = utcnow()
        atomic_write_json(state_path, st)
    return {**deliv_manifest, "delivery_status": delivery_status}
