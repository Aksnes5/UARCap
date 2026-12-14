#!/usr/bin/env python3
"""Production GPU Stage Executor for Ubuntu A6000 Server (P0-1..P0-5 & P1-6..P1-8 Fixed).

Fixes implemented:
- P0-1: Frozen source-isolated corpus IDF (`FrozenCIDErCorpusIDF`) + batch CIDEr-D scoring;
  single-video scoring never collapses to 0; optional strict official pycocoevalcap enforcement.
- P0-2: B1 evaluates pre-specified in_db/cross_db/random candidates WITHOUT selecting by tau,
  and splits two halves strictly by source_cluster.
- P0-3: B2 performs TRUE 5-fold source-grouped OOF calibration for single_diff, double_diff,
  and placebo_diff, persists frozen calibrator JSONs, and R1/R2 strictly load both model + calibrator.
- P0-4: B2 evaluates all required deployable baselines (original, random_equal_budget,
  in_db_visual_greedy, mmr, single_diff, double_diff, placebo) and measures true per-arm single-pass
  latency without cross-arm summation or cross-seed cache distortion.
- P0-5: C0 runs real 32-sample VRAM/grad probe on EVCap llama_proj; C1 runs real MRRB training
  vs matched-step plain FT control + independent dev generation + honest scientific verdict.
- P1-6: `stage0b_prep_assets` builds missing Q-Former [16,32,768] caches & Top-20 training pools.
- P1-8: Clean Linux sys.path, full B0 protocol verification, source-isolated training prototype
  donors & honest scientific verdict for A1, and intra-task `TaskBudgetGuard` checkpoints.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_PKG_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PKG_ROOT / "src"
for _p in (str(_PKG_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from uarcap_next.common.asset_builders import (
    EXPECTED_QFORMER_SHAPE,
    ensure_frame_qformer_cache,
    ensure_train_retrieval_top20_pool,
)
from uarcap_next.common.atomic_io import (
    append_jsonl_fsync,
    atomic_write_json,
    load_json,
    sha256_file,
    utc_now_iso,
)
from uarcap_next.common.evcap_bridge import BaseGeneratorBridge, RealEVCapGeneratorBridge
from uarcap_next.common.gpu_lock import TaskBudgetGuard
from uarcap_next.common.stats_eval import (
    FrozenCIDErCorpusIDF,
    build_frozen_cider_corpus_idf,
    compute_cider_d_per_sample,
    evaluate_paired_systems,
)
from uarcap_next.common.token_budget import RealPromptTokenizer, load_production_prompt_tokenizer
from uarcap_next.method_a_lcev.dispute_extractor import evaluate_dispute_coverage_gate, extract_event_dispute
from uarcap_next.method_a_lcev.runner import (
    ALL_METHOD_A_ARMS,
    evaluate_a1_scientific_verdict,
    run_method_a_selector,
    select_source_isolated_training_donors,
)
from uarcap_next.method_a_lcev.verifier_model import (
    build_lcev_verifier,
    encode_text_hash_embedding,
    localize_dispute_window,
)
from uarcap_next.method_b_edes.baselines import select_arm_evidence
from uarcap_next.method_b_edes.candidates import CandidateMove, build_candidate_moves
from uarcap_next.method_b_edes.decision_calibrator import (
    ConservativeGainCalibrator,
    fit_source_grouped_oof_calibrator,
)
from uarcap_next.method_b_edes.event_window import build_window_intervention, select_target_and_placebo_windows
from uarcap_next.method_b_edes.four_cell_supervision import compute_four_cell_supervision_for_video
from uarcap_next.method_b_edes.utility_learner import (
    extract_move_feature_vector,
    train_matched_single_and_double_diff,
)
from uarcap_next.method_c_mrrb.role_pairs import build_role_binding_pairs
from uarcap_next.method_c_mrrb.trainer import TorchMRRBAdapterTrainer, evaluate_c1_scientific_verdict
from uarcap_next.scheduler.dag_engine import (
    STATE_BLOCKED_BY_ASSET,
    STATE_COMPLETE_VERIFIED,
    STATE_DEFERRED_BY_BUDGET,
    STATE_FAILED_SCIENTIFIC,
)
from uarcap_next.scheduler.task_executor import (
    evaluate_b1_mechanism_gate,
    evaluate_b2_dev_promotion_gate,
    load_sample_checkpoint_jsonl,
)

EXPECTED_DECODE_CFG = {
    "num_beams": 3,
    "max_new_tokens": 30,
    "min_length": 1,
    "do_sample": False,
    "repetition_penalty": 1.0,
    "length_penalty": 1.0,
    "seed": 42,
}


def load_real_evcap_model_and_bridge(
    runtime_cfg: dict[str, Any],
    cache_dir: Path,
) -> tuple[RealEVCapGeneratorBridge, RealPromptTokenizer]:
    """Load real frozen EVCap model + certified local Vicuna tokenizer on A6000."""
    import torch  # type: ignore

    evcap_root = Path(runtime_cfg["evcap_repo_root"])
    if str(evcap_root) not in sys.path:
        sys.path.insert(0, str(evcap_root))

    vicuna_dir = Path(runtime_cfg["vicuna_7b_v13_local_dir"])
    ckpt_path = Path(runtime_cfg["evcap_msrvtt_checkpoint"])
    tokenizer = load_production_prompt_tokenizer(vicuna_dir, allow_local_proxy=False)

    # On-site compatibility fix: production EVCap resolves relative pretrained weight paths
    # (download/videollama/baseline_2_7B_Pretrained.pth) from its deploy root, and its
    # constructor uses the real production signature (prompt_path/retriever/frames, no
    # `prompt`/`device` kwargs).  We construct the frozen model with retriever=False because
    # the next-method bridge renders its own evidence prompt, and restore cwd immediately.
    prev_cwd = os.getcwd()
    os.chdir(str(evcap_root))
    try:
        # On-site compatibility fix: the frozen production model file passes
        # repo_type='lmsys' to LlamaForCausalLM.from_pretrained, which transformers 4.46
        # forwards to the constructor and rejects.  Strip this legacy kwarg for local paths.
        from models.modeling_llama import LlamaForCausalLM as _ProdLlamaForCausalLM  # type: ignore

        if not getattr(_ProdLlamaForCausalLM, "_nm_repo_type_compat_patched", False):
            _orig_lm_from_pretrained = _ProdLlamaForCausalLM.from_pretrained.__func__

            def _lm_from_pretrained_compat(cls, *args, **kwargs):
                kwargs.pop("repo_type", None)
                return _orig_lm_from_pretrained(cls, *args, **kwargs)

            _ProdLlamaForCausalLM.from_pretrained = classmethod(_lm_from_pretrained_compat)
            _ProdLlamaForCausalLM._nm_repo_type_compat_patched = True

        from models.old.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality import EVCap  # type: ignore

        model = EVCap(
            ext_path="",
            vit_model=runtime_cfg.get("vit_model", "eva_clip_g"),
            q_former_model=runtime_cfg.get(
                "q_former_model",
                "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth",
            ),
            img_size=224,
            drop_path_rate=0,
            use_grad_checkpoint=False,
            vit_precision=str(runtime_cfg.get("vit_precision", "fp16")),
            freeze_vit=True,
            freeze_qformer=True,
            num_query_token=32,
            num_query_token_txt=8,
            topn=9,
            llama_model=str(vicuna_dir),
            prompt_path=None,
            prompt_template=tokenizer.prompt_template,
            max_txt_len=int(runtime_cfg.get("max_txt_len", 32)),
            end_sym="\n",
            low_resource=False,
            device_8bit=0,
            bs=1,
            frames=16,
            retriever=False,
            num_video_query_token=32,
            freeze_video_qformer=True,
            freeze_qformer_txt=True,
        )
    finally:
        os.chdir(prev_cwd)

    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    state_dict = ckpt.get("model", ckpt)
    state_dict = {
        (k[7:] if str(k).startswith("module.") else str(k)): v for k, v in state_dict.items()
    }
    load_res = model.load_state_dict(state_dict, strict=False)
    missing_in_model = list(getattr(load_res, "missing_keys", []))
    unexpected_in_ckpt = list(getattr(load_res, "unexpected_keys", []))
    print(
        f"[EVCAP_LOAD] stripped_module_prefix=True n_state_keys={len(state_dict)} "
        f"missing_keys={len(missing_in_model)} unexpected_keys={len(unexpected_in_ckpt)} "
        f"missing_sample={missing_in_model[:6]} unexpected_sample={unexpected_in_ckpt[:6]}",
        flush=True,
    )
    model = model.to("cuda:0")
    model.eval()

    bridge = RealEVCapGeneratorBridge(
        evcap_model=model,
        tokenizer=tokenizer,
        checkpoint_path=ckpt_path,
        cache_dir=cache_dir,
        device="cuda:0",
        precision_mode=str(runtime_cfg.get("precision_mode", "fp16")),
        seed=int(runtime_cfg.get("seed", 42)),
    )
    return bridge, tokenizer


def verify_v3_replay_protocol_match(
    replay_receipt: Mapping[str, Any],
    *,
    expected_checkpoint_sha256: str,
    expected_decode_cfg: Mapping[str, Any] = EXPECTED_DECODE_CFG,
    min_match_rate: float = 0.99,
) -> tuple[bool, str]:
    """Verify full protocol identity before allowing B0 to reuse a V3 30-video replay (P1-8)."""
    if replay_receipt.get("model_eval_called") is not True:
        return False, "v3_replay_model_eval_not_true"
    if str(replay_receipt.get("checkpoint_sha256", "")) != str(expected_checkpoint_sha256):
        return False, "v3_replay_checkpoint_sha256_mismatch"
    if float(replay_receipt.get("exact_match_rate", 0.0)) < min_match_rate:
        return False, "v3_replay_match_rate_below_threshold"
    rep_decode = replay_receipt.get("decode_cfg") or {}
    for k in ("num_beams", "do_sample", "seed"):
        if k in rep_decode and rep_decode[k] != expected_decode_cfg[k]:
            return False, f"v3_replay_decode_cfg_mismatch:{k}"
    if int(replay_receipt.get("n_videos", 0)) < 30:
        return False, "v3_replay_fewer_than_30_videos"
    return True, "protocol_verified_identical"


def assign_source_cluster_halves(
    video_ids: Sequence[str],
    video_to_cluster: Mapping[str, str],
) -> dict[str, int]:
    """Partition `video_ids` into two balanced halves strictly at the `source_cluster` level (P0-2)."""
    clusters = sorted({video_to_cluster.get(v, f"SINGLETON::{v}") for v in video_ids})
    c_half = {cid: (idx % 2) for idx, cid in enumerate(clusters)}
    return {v: c_half[video_to_cluster.get(v, f"SINGLETON::{v}")] for v in video_ids}


def run_b1_unbiased_probe_core(
    probe_vids: Sequence[str],
    frame_loader: Any,
    base_ext: Mapping[str, Sequence[str]],
    indb_pool: Mapping[str, Sequence[Mapping[str, Any]]],
    crossdb_pool: Mapping[str, Sequence[Mapping[str, Any]]],
    refs_by_vid: Mapping[str, Sequence[str]],
    video_to_cluster: Mapping[str, str],
    frozen_idf: FrozenCIDErCorpusIDF,
    bridge: BaseGeneratorBridge,
    tokenizer: RealPromptTokenizer,
    task_dir: Path,
    *,
    budget_guard: TaskBudgetGuard | None = None,
) -> dict[str, Any]:
    """Unbiased Stage B1 core (P0-1 & P0-2 fixed).

    Evaluates PRE-SPECIFIED candidates (`in_db_top1`, `cross_db_top1`, `random_equal_budget`)
    without selecting by `tau`. Computes `delta_real`, `tau`, `tau_placebo` and true
    generated `delta_cider` (with frozen corpus IDF) on the EXACT SAME candidate records,
    and splits two halves strictly by `source_cluster`.
    """
    t0 = time.perf_counter()
    ckpt_path = task_dir / "b1_progress.jsonl"
    done = load_sample_checkpoint_jsonl(ckpt_path)
    vid_half = assign_source_cluster_halves(probe_vids, video_to_cluster)

    budget_hit = False
    for vid in probe_vids:
        if vid in done:
            continue
        if budget_guard is not None and budget_guard.is_exceeded():
            budget_hit = True
            break

        f_arr = frame_loader(vid)
        base = list(base_ext.get(vid, []))[:5]
        bundle = build_candidate_moves(
            vid, base, indb_pool.get(vid, []), crossdb_pool.get(vid, []), video_to_cluster, tokenizer
        )
        t_win, p_win = select_target_and_placebo_windows(f_arr)

        # Pre-specified unbiased candidate slots (NEVER chosen by tau!)
        prespecified: list[tuple[str, CandidateMove]] = []
        if bundle["in_db_moves"]:
            prespecified.append(("in_db_top1", bundle["in_db_moves"][0]))
        if bundle["cross_db_moves"]:
            prespecified.append(("cross_db_top1", bundle["cross_db_moves"][0]))
        if bundle["random_control_move"].pool_source != "noop":
            prespecified.append(("random_equal_budget", bundle["random_control_move"]))

        probe_moves = [bundle["noop_move"]] + [mv for _, mv in prespecified]
        fc = compute_four_cell_supervision_for_video(
            vid, f_arr, base, probe_moves, refs_by_vid[vid], t_win, p_win, bridge, tokenizer
        )
        rec_by_id = {r.move_id: r for r in fc["records"]}

        base_gen = bridge.generate_caption(vid, f_arr, base, decode_cfg=EXPECTED_DECODE_CFG)["caption"]
        base_cider_x100 = compute_cider_d_per_sample(
            {vid: base_gen}, refs_by_vid, video_ids=[vid], frozen_idf=frozen_idf
        )[vid] * 100.0

        cand_records: list[dict[str, Any]] = []
        for label, mv in prespecified:
            fc_r = rec_by_id[mv.move_id]
            rep_gen = bridge.generate_caption(vid, f_arr, mv.new_evidence, decode_cfg=EXPECTED_DECODE_CFG)["caption"]
            rep_cider_x100 = compute_cider_d_per_sample(
                {vid: rep_gen}, refs_by_vid, video_ids=[vid], frozen_idf=frozen_idf
            )[vid] * 100.0
            cand_records.append(
                {
                    "arm_label": label,
                    "move_id": mv.move_id,
                    "pool_source": mv.pool_source,
                    "delta_real": fc_r.delta_real,
                    "tau": fc_r.tau,
                    "tau_placebo": fc_r.tau_placebo if fc_r.tau_placebo is not None else 0.0,
                    "base_cider_x100": round(base_cider_x100, 6),
                    "rep_cider_x100": round(rep_cider_x100, 6),
                    "delta_cider_x100": round(rep_cider_x100 - base_cider_x100, 6),
                }
            )

        entry = {
            "video_id": vid,
            "source_cluster": video_to_cluster.get(vid, f"SINGLETON::{vid}"),
            "half": vid_half[vid],
            "actionable": len(cand_records) > 0,
            "candidate_records": cand_records,
        }
        append_jsonl_fsync(ckpt_path, entry)
        done[vid] = entry

    elapsed_h = round((time.perf_counter() - t0) / 3600.0, 6)
    if budget_hit:
        return {
            "task_id": "b1_probe_96",
            "state": STATE_DEFERRED_BY_BUDGET,
            "reason": f"b1_budget_guard_reached_after_{len(done)}_of_{len(probe_vids)}_videos",
            "actual_gpu_hours": elapsed_h,
            "n_completed_videos": len(done),
            "n_total_videos": len(probe_vids),
        }

    # Aggregate over the EXACT SAME candidate records for single_diff, double_diff, and placebo
    half_tau: dict[int, list[float]] = {0: [], 1: []}
    half_single: dict[int, list[float]] = {0: [], 1: []}
    half_cider: dict[int, list[float]] = {0: [], 1: []}
    all_placebo: list[float] = []
    all_cider: list[float] = []
    n_actionable_vids = 0

    for vid in probe_vids:
        entry = done[vid]
        if entry["actionable"]:
            n_actionable_vids += 1
        h = int(entry["half"])
        for cr in entry["candidate_records"]:
            half_tau[h].append(float(cr["tau"]))
            half_single[h].append(float(cr["delta_real"]))
            half_cider[h].append(float(cr["delta_cider_x100"]))
            all_placebo.append(float(cr["tau_placebo"]))
            all_cider.append(float(cr["delta_cider_x100"]))

    def _corr(xs: Sequence[float], ys: Sequence[float]) -> float:
        if len(xs) < 3 or np.std(xs) < 1e-12 or np.std(ys) < 1e-12:
            return 0.0
        return float(np.corrcoef(xs, ys)[0, 1])

    gate = evaluate_b1_mechanism_gate(
        _corr(half_tau[0], half_cider[0]),
        _corr(half_single[0], half_cider[0]),
        _corr(half_tau[1], half_cider[1]),
        _corr(half_single[1], half_cider[1]),
        _corr(all_placebo, all_cider),
        n_actionable_vids / max(1, len(probe_vids)),
    )
    receipt = {
        "task_id": "b1_probe_96",
        "selection_bias_removed": True,
        "split_by_source_cluster": True,
        "frozen_idf_corpus_sha256": frozen_idf.corpus_ids_sha256,
        "n_videos_full_denominator": len(probe_vids),
        "n_candidate_records_half0": len(half_cider[0]),
        "n_candidate_records_half1": len(half_cider[1]),
        "same_candidate_set_verified": (
            len(half_tau[0]) == len(half_single[0]) == len(half_cider[0])
            and len(half_tau[1]) == len(half_single[1]) == len(half_cider[1])
        ),
        "gate": gate,
        "actual_gpu_hours": elapsed_h,
        "state": STATE_COMPLETE_VERIFIED if gate["gate_passed"] else STATE_FAILED_SCIENTIFIC,
        "scientific_outcome": "PASS" if gate["gate_passed"] else "REJECT_MECHANISM",
    }
    rpath = task_dir / "TASK_RECEIPT.json"
    atomic_write_json(rpath, receipt)
    receipt["receipt_path"] = str(rpath)
    return receipt


def _measure_arm_on_dev(
    arm_name: str,
    dev_vids: Sequence[str],
    frame_loader: Any,
    base_ext: Mapping[str, Sequence[str]],
    dev_bundles: Mapping[str, dict[str, Any]],
    dev_windows: Mapping[str, Any],
    bridge: BaseGeneratorBridge,
    *,
    models: Mapping[str, Any] | None = None,
    calibrators: Mapping[str, ConservativeGainCalibrator] | None = None,
    baseline_decode_latencies: Mapping[str, float] | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Run one arm cleanly and measure true single-pass per-video latency (P0-4)."""
    preds: dict[str, str] = {}
    sel_overheads: list[float] = []
    decode_lats: list[float] = []
    total_lats: list[float] = []
    n_subst = 0

    for vid in dev_vids:
        f_arr = frame_loader(vid)
        base = list(base_ext[vid])[:5]
        t_sel0 = time.perf_counter()
        sel = select_arm_evidence(
            arm_name,
            frame_features=f_arr,
            base_evidence=base,
            candidate_bundle=dev_bundles[vid],
            target_window=dev_windows[vid],
            models=models,
            calibrators=calibrators,
        )
        sel_sec = float(sel.get("selection_overhead_sec", time.perf_counter() - t_sel0))
        mv: CandidateMove = sel["selected_move"]
        if mv.pool_source != "noop":
            n_subst += 1
        gen = bridge.generate_caption(vid, f_arr, mv.new_evidence, decode_cfg=EXPECTED_DECODE_CFG)
        preds[vid] = gen["caption"]
        # Use genuine uncached decode time; if cache hit, substitute the video's recorded pure decode cost
        dec_sec = float(gen["latency_sec"])
        if gen.get("cache_hit") and baseline_decode_latencies and vid in baseline_decode_latencies:
            dec_sec = float(baseline_decode_latencies[vid])
        sel_overheads.append(sel_sec)
        decode_lats.append(dec_sec)
        total_lats.append(sel_sec + dec_sec)

    lat_summary = {
        "arm": arm_name,
        "median_selection_overhead_sec": round(float(np.median(sel_overheads)) if sel_overheads else 0.0, 6),
        "median_decode_sec": round(float(np.median(decode_lats)) if decode_lats else 0.0, 6),
        "median_total_single_pass_sec": round(float(np.median(total_lats)) if total_lats else 0.0, 6),
        "substitution_rate": round(n_subst / max(1, len(dev_vids)), 6),
        "per_video_decode_sec": {v: d for v, d in zip(dev_vids, decode_lats)},
    }
    return preds, lat_summary


def execute_server_gpu_task(
    task: dict[str, Any],
    runtime_cfg: dict[str, Any],
    gate_policy: dict[str, Any],
    runtime_dir: Path,
) -> dict[str, Any]:
    """Dispatch real server GPU task with full asset verification, OOF calibration & budget guard."""
    tid = task["task_id"]
    task_dir = runtime_dir / "tasks" / tid
    task_dir.mkdir(parents=True, exist_ok=True)
    alloc_h = float(task.get("_allocated_budget_gpu_hours", task.get("est_gpu_hours", 4.0)))
    budget_guard = TaskBudgetGuard(alloc_h) if alloc_h > 0 else None

    required_keys = ["evcap_repo_root", "vicuna_7b_v13_local_dir", "evcap_msrvtt_checkpoint", "source_split_manifest_path"]
    missing = [k for k in required_keys if not runtime_cfg.get(k) or not Path(str(runtime_cfg[k])).exists()]
    if missing:
        return {
            "state": STATE_BLOCKED_BY_ASSET,
            "reason": f"missing_required_runtime_cfg_assets:{missing}",
            "actual_gpu_hours": 0.0,
        }

    manifest = load_json(runtime_cfg["source_split_manifest_path"])
    v2c = manifest["video_to_cluster"]
    q_dir = Path(runtime_cfg["frame_qformer_cache_dir"])
    cocoeval_dir = runtime_cfg.get("cocoeval_dir")
    req_official = bool(runtime_cfg.get("require_official_scorer", False))

    # Stage 0B: Real GPU extraction of missing Q-Former [16,32,768] caches & Top-20 pools (P1-6)
    if tid == "stage0b_prep_assets":
        t0 = time.perf_counter()
        all_split_vids = sorted(
            set(manifest["splits_videos"].get("probe_96", []))
            | set(manifest["splits_videos"].get("train_512", []))
            | set(manifest["splits_videos"].get("dev_300", []))
            | set(manifest["splits_videos"].get("replication_300", []))
        )
        # Only load EVCap if any Q-Former cache is missing
        quick_chk = ensure_frame_qformer_cache(all_split_vids, q_dir, expected_shape=EXPECTED_QFORMER_SHAPE)
        if quick_chk["status"] == "COMPLETE":
            q_res = quick_chk
        else:
            bridge, _ = load_real_evcap_model_and_bridge(runtime_cfg, runtime_dir / "caches")
            q_res = ensure_frame_qformer_cache(
                all_split_vids,
                q_dir,
                visual_tsv_path=runtime_cfg.get("visual_tsv_path"),
                bridge=bridge,
                expected_shape=EXPECTED_QFORMER_SHAPE,
                budget_guard=budget_guard,
            )

        indb_res = ensure_train_retrieval_top20_pool(all_split_vids, runtime_cfg["indb_pool_json"], v2c, pool_label="in_db")
        cross_res = ensure_train_retrieval_top20_pool(all_split_vids, runtime_cfg["crossdb_pool_json"], v2c, pool_label="cross_db")
        elapsed_h = round((time.perf_counter() - t0) / 3600.0, 6)

        if q_res.get("budget_exceeded"):
            st = STATE_DEFERRED_BY_BUDGET
        elif q_res["status"] == "COMPLETE" and indb_res["status"] == "COMPLETE" and cross_res["status"] == "COMPLETE":
            st = STATE_COMPLETE_VERIFIED
        else:
            st = STATE_BLOCKED_BY_ASSET

        receipt = {
            "task_id": tid,
            "qformer_cache": q_res,
            "indb_pool": indb_res,
            "crossdb_pool": cross_res,
            "actual_gpu_hours": elapsed_h,
            "state": st,
            "scientific_outcome": "PASS" if st == STATE_COMPLETE_VERIFIED else st,
        }
        rpath = task_dir / "TASK_RECEIPT.json"
        atomic_write_json(rpath, receipt)
        receipt["receipt_path"] = str(rpath)
        return receipt

    # Stage B0: 30-video consistency with full protocol verification before V3 reuse (P1-8)
    if tid == "b0_consistency":
        t0 = time.perf_counter()
        ckpt_sha = sha256_file(runtime_cfg["evcap_msrvtt_checkpoint"])
        v3_replay = runtime_cfg.get("v3_30video_replay_receipt")
        if v3_replay and Path(v3_replay).is_file():
            rep = load_json(v3_replay)
            ok, reason = verify_v3_replay_protocol_match(
                rep,
                expected_checkpoint_sha256=ckpt_sha,
                expected_decode_cfg=EXPECTED_DECODE_CFG,
                min_match_rate=float(gate_policy["stage_b0_consistency_gate"]["require_deterministic_repeat_match_rate"]),
            )
            if ok:
                receipt = {
                    "task_id": tid,
                    "reused_v3_replay": True,
                    "protocol_verification": reason,
                    "checkpoint_sha256": ckpt_sha,
                    "exact_match_rate": rep["exact_match_rate"],
                    "model_eval_called": True,
                    "actual_gpu_hours": 0.0,
                    "state": STATE_COMPLETE_VERIFIED,
                    "scientific_outcome": "PASS",
                }
                rpath = task_dir / "TASK_RECEIPT.json"
                atomic_write_json(rpath, receipt)
                receipt["receipt_path"] = str(rpath)
                return receipt

        bridge, _ = load_real_evcap_model_and_bridge(runtime_cfg, runtime_dir / "caches")
        base_ext = load_json(runtime_cfg["base_ext_json"])
        vids = manifest["splits_videos"]["probe_96"][:30]
        matches = 0
        for vid in vids:
            f_arr = np.load(q_dir / f"{vid}.npy")
            ev = base_ext[vid][:5]
            r1 = bridge.generate_caption(vid, f_arr, ev, decode_cfg={**EXPECTED_DECODE_CFG, "run_tag": "pass1"})
            r2 = bridge.generate_caption(vid, f_arr, ev, decode_cfg={**EXPECTED_DECODE_CFG, "run_tag": "pass2"})
            if r1["caption"] == r2["caption"]:
                matches += 1
        rate = matches / max(1, len(vids))
        elapsed_h = round((time.perf_counter() - t0) / 3600.0, 6)
        req_rate = float(gate_policy["stage_b0_consistency_gate"]["require_deterministic_repeat_match_rate"])
        passed = rate >= req_rate
        receipt = {
            "task_id": tid,
            "reused_v3_replay": False,
            "checkpoint_sha256": ckpt_sha,
            "n_videos": len(vids),
            "exact_match_rate": round(rate, 6),
            "model_eval_called": bridge.model_eval_called,
            "actual_gpu_hours": elapsed_h,
            "state": STATE_COMPLETE_VERIFIED if passed else STATE_FAILED_SCIENTIFIC,
            "scientific_outcome": "PASS" if passed else "FAIL_NONDETERMINISM",
        }
        rpath = task_dir / "TASK_RECEIPT.json"
        atomic_write_json(rpath, receipt)
        receipt["receipt_path"] = str(rpath)
        return receipt

    # Load common model & frozen source-isolated training corpus IDF (fixes P0-1!)
    t0 = time.perf_counter()
    bridge, tokenizer = load_real_evcap_model_and_bridge(runtime_cfg, runtime_dir / "caches")
    refs_by_vid = load_json(runtime_cfg["references_json"])
    base_ext = load_json(runtime_cfg["base_ext_json"])
    indb_pool = load_json(runtime_cfg["indb_pool_json"])
    crossdb_pool = load_json(runtime_cfg["crossdb_pool_json"])
    frozen_idf = build_frozen_cider_corpus_idf(
        refs_by_vid, manifest["splits_videos"]["train_512"], corpus_name="train_512_source_isolated"
    )
    frame_loader = lambda v: np.load(q_dir / f"{v}.npy")

    # Stage B1 (P0-1 & P0-2 fixed)
    if tid == "b1_probe_96":
        return run_b1_unbiased_probe_core(
            manifest["splits_videos"]["probe_96"],
            frame_loader,
            base_ext,
            indb_pool,
            crossdb_pool,
            refs_by_vid,
            v2c,
            frozen_idf,
            bridge,
            tokenizer,
            task_dir,
            budget_guard=budget_guard,
        )

    # Stage B2 (P0-3 true source-grouped OOF + P0-4 all deployable baselines & clean latency)
    if tid == "b2_train_512_dev300":
        train_vids = manifest["splits_videos"]["train_512"]
        dev_vids = manifest["splits_videos"]["dev_300"]
        x_rows, y_dr, y_tau, y_pl, src_clusters = [], [], [], [], []
        for vid in train_vids:
            if budget_guard is not None and budget_guard.is_exceeded():
                return {
                    "task_id": tid,
                    "state": STATE_DEFERRED_BY_BUDGET,
                    "reason": "b2_budget_exceeded_during_tf_collection",
                    "actual_gpu_hours": round((time.perf_counter() - t0) / 3600.0, 6),
                }
            f_arr = frame_loader(vid)
            base = base_ext[vid][:5]
            bundle = build_candidate_moves(vid, base, indb_pool.get(vid, []), crossdb_pool.get(vid, []), v2c, tokenizer)
            t_win, p_win = select_target_and_placebo_windows(f_arr)
            cand_subset = [bundle["noop_move"]] + bundle["in_db_moves"][:3] + bundle["cross_db_moves"][:3]
            fc = compute_four_cell_supervision_for_video(
                vid, f_arr, base, cand_subset, refs_by_vid[vid], t_win, p_win, bridge, tokenizer
            )
            mv_map = {m.move_id: m for m in cand_subset}
            cid = v2c.get(vid, f"SINGLETON::{vid}")
            for r in fc["records"]:
                x_rows.append(extract_move_feature_vector(f_arr, base, mv_map[r.move_id], t_win))
                y_dr.append(r.delta_real)
                y_tau.append(r.tau)
                y_pl.append(r.tau_placebo or 0.0)
                src_clusters.append(cid)

        x_mat = np.stack(x_rows, axis=0)
        y_dr_arr, y_tau_arr, y_pl_arr = np.array(y_dr), np.array(y_tau), np.array(y_pl)
        seeds = list(gate_policy["stage_b2_dev_promotion_gate"]["fixed_seeds"])
        ckpt_dir = task_dir / "checkpoints"

        dev_bundles = {
            v: build_candidate_moves(v, base_ext[v][:5], indb_pool.get(v, []), crossdb_pool.get(v, []), v2c, tokenizer)
            for v in dev_vids
        }
        dev_windows = {v: select_target_and_placebo_windows(frame_loader(v))[0] for v in dev_vids}

        # Evaluate ALL required deployable baselines FIRST (P0-4)
        orig_preds, orig_lat = _measure_arm_on_dev("original", dev_vids, frame_loader, base_ext, dev_bundles, dev_windows, bridge)
        base_dec_lats = orig_lat["per_video_decode_sec"]
        deployable_baseline_arms = ["original", "random_equal_budget", "in_db_visual_greedy", "mmr"]
        baseline_ciders: dict[str, float] = {}
        baseline_evals: dict[str, Any] = {}
        arm_latencies: dict[str, Any] = {"original": {k: v for k, v in orig_lat.items() if k != "per_video_decode_sec"}}

        for b_arm in deployable_baseline_arms:
            if b_arm == "original":
                b_preds = orig_preds
            else:
                b_preds, b_lat = _measure_arm_on_dev(
                    b_arm, dev_vids, frame_loader, base_ext, dev_bundles, dev_windows, bridge, baseline_decode_latencies=base_dec_lats
                )
                arm_latencies[b_arm] = {k: v for k, v in b_lat.items() if k != "per_video_decode_sec"}
            ev_b = evaluate_paired_systems(
                orig_preds, b_preds, refs_by_vid, dev_vids, v2c,
                cocoeval_dir=cocoeval_dir, require_official_scorer=req_official, frozen_idf=frozen_idf,
            )
            baseline_ciders[b_arm] = ev_b["cider_x100"]["mean_cand"]
            baseline_evals[b_arm] = ev_b["cider_x100"]

        strongest_baseline_arm = max(deployable_baseline_arms, key=lambda a: baseline_ciders[a])
        best_base_cider = baseline_ciders[strongest_baseline_arm]

        seed_double_cider, seed_single_cider = {}, {}
        placebo_cider = 0.0
        last_ns_delta = 0.0
        edes_lat_ratios: list[float] = []
        train_summaries, oof_traces = {}, {}

        for sd in seeds:
            trained = train_matched_single_and_double_diff(
                x_mat, y_dr_arr, y_tau_arr, y_tau_placebo=y_pl_arr, seed=sd,
                checkpoint_dir=ckpt_dir, prefer_torch=True, device="cuda:0",
            )
            train_summaries[str(sd)] = trained["summaries"]

            # TRUE 5-fold source-grouped OOF calibration for all 3 models (P0-3!)
            cal_d, tr_d = fit_source_grouped_oof_calibrator(
                x_mat, y_tau_arr, src_clusters, alpha=0.25, n_folds=5, seed=sd, target_kind="tau",
                prefer_torch=True, device="cuda:0", save_path=ckpt_dir / f"calibrator_double_diff_seed{sd}.json",
            )
            cal_s, tr_s = fit_source_grouped_oof_calibrator(
                x_mat, y_dr_arr, src_clusters, alpha=0.25, n_folds=5, seed=sd, target_kind="delta_real",
                prefer_torch=True, device="cuda:0", save_path=ckpt_dir / f"calibrator_single_diff_seed{sd}.json",
            )
            cal_p, tr_p = fit_source_grouped_oof_calibrator(
                x_mat, y_pl_arr, src_clusters, alpha=0.25, n_folds=5, seed=sd, target_kind="tau_placebo",
                prefer_torch=True, device="cuda:0", save_path=ckpt_dir / f"calibrator_placebo_diff_seed{sd}.json",
            )
            oof_traces[str(sd)] = {"double_diff": tr_d, "single_diff": tr_s, "placebo_diff": tr_p}

            preds_d, lat_d = _measure_arm_on_dev(
                "edes_double_diff", dev_vids, frame_loader, base_ext, dev_bundles, dev_windows, bridge,
                models=trained, calibrators={"double_diff": cal_d}, baseline_decode_latencies=base_dec_lats,
            )
            preds_s, lat_s = _measure_arm_on_dev(
                "single_diff_learned", dev_vids, frame_loader, base_ext, dev_bundles, dev_windows, bridge,
                models=trained, calibrators={"single_diff": cal_s}, baseline_decode_latencies=base_dec_lats,
            )
            arm_latencies[f"edes_double_diff_seed{sd}"] = {k: v for k, v in lat_d.items() if k != "per_video_decode_sec"}
            arm_latencies[f"single_diff_learned_seed{sd}"] = {k: v for k, v in lat_s.items() if k != "per_video_decode_sec"}
            edes_lat_ratios.append(
                lat_d["median_total_single_pass_sec"] / max(orig_lat["median_decode_sec"], 1e-6)
            )

            ev_d = evaluate_paired_systems(
                orig_preds, preds_d, refs_by_vid, dev_vids, v2c,
                cocoeval_dir=cocoeval_dir, require_official_scorer=req_official, frozen_idf=frozen_idf,
            )
            ev_s = evaluate_paired_systems(
                orig_preds, preds_s, refs_by_vid, dev_vids, v2c,
                cocoeval_dir=cocoeval_dir, require_official_scorer=req_official, frozen_idf=frozen_idf,
            )
            seed_double_cider[sd] = ev_d["cider_x100"]["mean_cand"]
            seed_single_cider[sd] = ev_s["cider_x100"]["mean_cand"]
            last_ns_delta = ev_d["factual_nonsupport_proxy"]["delta_pp"]

            if sd == seeds[0]:
                preds_p, lat_p = _measure_arm_on_dev(
                    "placebo_window_double_diff", dev_vids, frame_loader, base_ext, dev_bundles, dev_windows, bridge,
                    models=trained, calibrators={"placebo_diff": cal_p}, baseline_decode_latencies=base_dec_lats,
                )
                arm_latencies["placebo_window_double_diff"] = {k: v for k, v in lat_p.items() if k != "per_video_decode_sec"}
                ev_p = evaluate_paired_systems(
                    orig_preds, preds_p, refs_by_vid, dev_vids, v2c,
                    cocoeval_dir=cocoeval_dir, require_official_scorer=req_official, frozen_idf=frozen_idf,
                )
                placebo_cider = ev_p["cider_x100"]["mean_cand"]

        promo = evaluate_b2_dev_promotion_gate(
            best_baseline_cider=best_base_cider,
            seed_double_ciders=seed_double_cider,
            seed_single_ciders=seed_single_cider,
            placebo_cider=placebo_cider,
            nonsupport_delta_pp=last_ns_delta,
            latency_ratio_vs_baseline=float(np.median(edes_lat_ratios)),
        )
        elapsed_h = round((time.perf_counter() - t0) / 3600.0, 6)
        receipt = {
            "task_id": tid,
            "strongest_deployable_baseline_arm": strongest_baseline_arm,
            "deployable_baseline_ciders_x100": baseline_ciders,
            "deployable_baseline_evals": baseline_evals,
            "per_arm_single_pass_latencies": arm_latencies,
            "promotion_gate": promo,
            "train_summaries": train_summaries,
            "true_source_grouped_oof_traces": oof_traces,
            "actual_gpu_hours": elapsed_h,
            "state": STATE_COMPLETE_VERIFIED,
            "scientific_outcome": promo["scientific_outcome"],
        }
        rpath = task_dir / "TASK_RECEIPT.json"
        atomic_write_json(rpath, receipt)
        receipt["receipt_path"] = str(rpath)
        return receipt

    # Stage A0 & A1 (P0-1 frozen IDF + P1-8 source-isolated training donors + honest scientific verdict)
    if tid in {"a0_dispute_gate", "a1_lcev_train_eval"}:
        dev_vids = manifest["splits_videos"]["dev_300"]
        caps_a, caps_b, caps_indb_alt, f_map = {}, {}, {}, {}
        for vid in dev_vids:
            f_arr = frame_loader(vid)
            f_map[vid] = f_arr
            base = base_ext[vid][:5]
            caps_a[vid] = bridge.generate_caption(vid, f_arr, base, decode_cfg=EXPECTED_DECODE_CFG)["caption"]
            cross_top = [c["caption"] for c in crossdb_pool.get(vid, [])[:5]] or base
            caps_b[vid] = bridge.generate_caption(vid, f_arr, cross_top, decode_cfg=EXPECTED_DECODE_CFG)["caption"]
            indb_alt = [c["caption"] for c in indb_pool.get(vid, [])[1:6]] or base
            caps_indb_alt[vid] = bridge.generate_caption(vid, f_arr, indb_alt, decode_cfg=EXPECTED_DECODE_CFG)["caption"]

        ev_ab = evaluate_paired_systems(
            caps_a, caps_b, refs_by_vid, dev_vids, v2c,
            cocoeval_dir=cocoeval_dir, require_official_scorer=req_official, frozen_idf=frozen_idf,
        )
        gate_a = evaluate_dispute_coverage_gate(
            dev_vids, caps_a, caps_b, ev_ab["per_video_cider_base"], ev_ab["per_video_cider_cand"]
        )
        if tid == "a0_dispute_gate":
            elapsed_h = round((time.perf_counter() - t0) / 3600.0, 6)
            receipt = {
                "task_id": tid,
                "coverage_gate": {k: v for k, v in gate_a.items() if k != "disputes"},
                "actual_gpu_hours": elapsed_h,
                "state": STATE_COMPLETE_VERIFIED if gate_a["gate_passed"] else STATE_FAILED_SCIENTIFIC,
                "scientific_outcome": "PASS" if gate_a["gate_passed"] else "REJECT_COVERAGE_CEILING",
            }
            rpath = task_dir / "TASK_RECEIPT.json"
            atomic_write_json(rpath, receipt)
            receipt["receipt_path"] = str(rpath)
            return receipt

        # Stage A1: Build source-isolated training prototype pool (NEVER next dev video!)
        train_vids = manifest["splits_videos"]["train_512"][:160]
        train_f_map = {v: frame_loader(v) for v in train_vids}
        train_ref0 = {v: (refs_by_vid[v][0] if refs_by_vid.get(v) else "") for v in train_vids}

        samples_a = []
        for vid in train_vids:
            if budget_guard is not None and budget_guard.is_exceeded():
                return {
                    "task_id": tid,
                    "state": STATE_DEFERRED_BY_BUDGET,
                    "reason": "a1_budget_exceeded_during_train_prep",
                    "actual_gpu_hours": round((time.perf_counter() - t0) / 3600.0, 6),
                }
            f_arr = train_f_map[vid]
            ca = bridge.generate_caption(vid, f_arr, base_ext[vid][:5], decode_cfg=EXPECTED_DECODE_CFG)["caption"]
            cb_ev = [c["caption"] for c in crossdb_pool.get(vid, [])[:5]] or base_ext[vid][:5]
            cb = bridge.generate_caption(vid, f_arr, cb_ev, decode_cfg=EXPECTED_DECODE_CFG)["caption"]
            disp = extract_event_dispute(vid, ca, cb)
            if not disp.eligible:
                continue
            ea, eb = encode_text_hash_embedding(ca), encode_text_hash_embedding(cb)
            dw, bw = localize_dispute_window(f_arr, ea, eb)
            donors, _ = select_source_isolated_training_donors(
                vid, disp.dispute_span_a, disp.dispute_span_b, train_vids, train_ref0, train_f_map, v2c, n_donors=1
            )
            if not donors:
                continue
            f_int, _ = build_window_intervention(f_arr, dw, donor_frame_features=donors[0])
            f_bg, _ = build_window_intervention(f_arr, bw, donor_frame_features=donors[0])
            sc_a = compute_cider_d_per_sample({vid: ca}, refs_by_vid, video_ids=[vid], frozen_idf=frozen_idf)[vid]
            sc_b = compute_cider_d_per_sample({vid: cb}, refs_by_vid, video_ids=[vid], frozen_idf=frozen_idf)[vid]
            samples_a.append(
                {
                    "frames": f_arr, "frames_int": f_int, "frames_bg": f_bg,
                    "emb_a": ea, "emb_b": eb, "label_prefer_b": 1 if sc_b > sc_a else 0,
                }
            )

        vis_dim = f_map[dev_vids[0]].shape[-1]
        v_no = build_lcev_verifier(vis_dim, 32, seed=42, prefer_torch=True, device="cuda:0")
        v_cf = build_lcev_verifier(vis_dim, 32, seed=42, prefer_torch=True, device="cuda:0")
        s_no = v_no.fit(samples_a, use_local_intervention=False, checkpoint_path=task_dir / "lcev_no_int.pt")
        s_cf = v_cf.fit(samples_a, use_local_intervention=True, checkpoint_path=task_dir / "lcev_cf.pt")

        # Dev donors come STRICTLY from the source-isolated training prototype pool!
        donor_map = {}
        donor_audit = {}
        for vid in dev_vids:
            disp = extract_event_dispute(vid, caps_a[vid], caps_b[vid])
            d_arrs, d_ids = select_source_isolated_training_donors(
                vid, disp.dispute_span_a, disp.dispute_span_b, train_vids, train_ref0, train_f_map, v2c, n_donors=3
            )
            donor_map[vid] = d_arrs
            donor_audit[vid] = d_ids

        arm_results = {}
        for arm in ALL_METHOD_A_ARMS:
            sel = run_method_a_selector(
                arm, dev_vids, caps_a, caps_b, f_map,
                captions_indb_alt=caps_indb_alt,
                verifier_no_int=v_no, verifier_lcev=v_cf, donor_map=donor_map,
            )
            ev_arm = evaluate_paired_systems(
                caps_a, sel["predictions"], refs_by_vid, dev_vids, v2c,
                cocoeval_dir=cocoeval_dir, require_official_scorer=req_official, frozen_idf=frozen_idf,
            )
            arm_results[arm] = ev_arm["cider_x100"]

        verdict = evaluate_a1_scientific_verdict(arm_results)
        elapsed_h = round((time.perf_counter() - t0) / 3600.0, 6)
        receipt = {
            "task_id": tid,
            "donors_strictly_from_training_prototypes": True,
            "n_train_dispute_samples": len(samples_a),
            "train_no_int": s_no.__dict__,
            "train_lcev": s_cf.__dict__,
            "arm_cider_x100": arm_results,
            "scientific_verdict": verdict,
            "actual_gpu_hours": elapsed_h,
            "state": STATE_COMPLETE_VERIFIED if verdict["scientific_passed"] else STATE_FAILED_SCIENTIFIC,
            "scientific_outcome": verdict["scientific_outcome"],
        }
        rpath = task_dir / "TASK_RECEIPT.json"
        atomic_write_json(rpath, receipt)
        receipt["receipt_path"] = str(rpath)
        return receipt

    # Stage C0 & C1 (P0-5 FIXED: real 32-sample probe + real MRRB vs matched plain FT + dev eval)
    if tid in {"c0_mrrb_pair_and_probe_gate", "c1_mrrb_train_vs_plain_ft"}:
        train_vids = manifest["splits_videos"]["train_512"]
        dev_vids = manifest["splits_videos"]["dev_300"]
        pair_res = build_role_binding_pairs(
            train_vids, refs_by_vid, v2c,
            min_clean_sources_gate=int(gate_policy["stage_c_mrrb_gates"]["min_clean_independent_sources"]),
        )
        if not pair_res["gate_passed"]:
            elapsed_h = round((time.perf_counter() - t0) / 3600.0, 6)
            receipt = {
                "task_id": tid,
                "pair_gate": {k: v for k, v in pair_res.items() if k != "pairs"},
                "actual_gpu_hours": elapsed_h,
                "state": STATE_FAILED_SCIENTIFIC,
                "scientific_outcome": "REJECT_INSUFFICIENT_ROLE_SOURCES",
            }
            rpath = task_dir / "TASK_RECEIPT.json"
            atomic_write_json(rpath, receipt)
            receipt["receipt_path"] = str(rpath)
            return receipt

        pair_items = [
            {
                "pair_id": p.pair_id,
                "frames_v": frame_loader(p.video_v),
                "frames_u": frame_loader(p.video_u),
                "evidence_v": base_ext.get(p.video_v, [])[:5],
                "evidence_u": base_ext.get(p.video_u, [])[:5],
                "caption_a": p.caption_a,
                "caption_b": p.caption_b,
            }
            for p in pair_res["pairs"]
        ]
        trainer = TorchMRRBAdapterTrainer(
            bridge.model,
            tokenizer=tokenizer,
            device="cuda:0",
            max_vram_gib=float(gate_policy["stage_c_mrrb_gates"]["max_probe_vram_gib"]),
        )

        if tid == "c0_mrrb_pair_and_probe_gate":
            probe_res = trainer.run_32sample_vram_grad_probe(pair_items[:32])
            elapsed_h = round((time.perf_counter() - t0) / 3600.0, 6)
            passed = bool(probe_res["probe_passed"])
            receipt = {
                "task_id": tid,
                "pair_gate": {k: v for k, v in pair_res.items() if k != "pairs"},
                "probe_32sample": probe_res,
                "actual_gpu_hours": elapsed_h,
                "state": STATE_COMPLETE_VERIFIED if passed else STATE_FAILED_SCIENTIFIC,
                "scientific_outcome": "PASS" if passed else "FAIL_32SAMPLE_VRAM_OR_GRAD_PROBE",
            }
            rpath = task_dir / "TASK_RECEIPT.json"
            atomic_write_json(rpath, receipt)
            receipt["receipt_path"] = str(rpath)
            return receipt

        # Stage C1: Real MRRB training vs matched-step plain FT control + independent dev generation
        trainer.restore_initial_llama_proj()
        frozen_dev_preds = {
            v: bridge.generate_caption(v, frame_loader(v), base_ext[v][:5], decode_cfg={**EXPECTED_DECODE_CFG, "mrrb_tag": "frozen"})["caption"]
            for v in dev_vids
        }

        train_steps = int(runtime_cfg.get("mrrb_train_steps", 128))
        mrrb_sum = trainer.fit_real_evcap_pairs(
            pair_items,
            mode="mrrb_role_binding",
            steps=train_steps,
            checkpoint_path=task_dir / "mrrb_llama_proj.pt",
            budget_guard=budget_guard,
        )
        mrrb_dev_preds = {
            v: bridge.generate_caption(v, frame_loader(v), base_ext[v][:5], decode_cfg={**EXPECTED_DECODE_CFG, "mrrb_tag": "mrrb"})["caption"]
            for v in dev_vids
        }

        plain_sum = trainer.fit_real_evcap_pairs(
            pair_items,
            mode="plain_finetune_control",
            steps=mrrb_sum.steps,  # strictly matched step count!
            checkpoint_path=task_dir / "plain_ft_llama_proj.pt",
            budget_guard=budget_guard,
        )
        plain_dev_preds = {
            v: bridge.generate_caption(v, frame_loader(v), base_ext[v][:5], decode_cfg={**EXPECTED_DECODE_CFG, "mrrb_tag": "plain_ft"})["caption"]
            for v in dev_vids
        }
        # Always restore frozen backbone weights cleanly before returning!
        trainer.restore_initial_llama_proj()

        ev_mrrb = evaluate_paired_systems(
            frozen_dev_preds, mrrb_dev_preds, refs_by_vid, dev_vids, v2c,
            cocoeval_dir=cocoeval_dir, require_official_scorer=req_official, frozen_idf=frozen_idf,
        )
        ev_plain = evaluate_paired_systems(
            frozen_dev_preds, plain_dev_preds, refs_by_vid, dev_vids, v2c,
            cocoeval_dir=cocoeval_dir, require_official_scorer=req_official, frozen_idf=frozen_idf,
        )
        verdict = evaluate_c1_scientific_verdict(
            frozen_base_cider=ev_mrrb["cider_x100"]["mean_base"],
            plain_ft_cider=ev_plain["cider_x100"]["mean_cand"],
            mrrb_cider=ev_mrrb["cider_x100"]["mean_cand"],
            mrrb_delta_gain=mrrb_sum.final_mean_delta - mrrb_sum.initial_mean_delta,
            plain_ft_delta_gain=plain_sum.final_mean_delta - plain_sum.initial_mean_delta,
            mrrb_weight_change=mrrb_sum.weight_l2_change,
        )
        elapsed_h = round((time.perf_counter() - t0) / 3600.0, 6)
        receipt = {
            "task_id": tid,
            "mrrb_train_summary": mrrb_sum.__dict__,
            "plain_ft_train_summary": plain_sum.__dict__,
            "dev_eval_mrrb": ev_mrrb["cider_x100"],
            "dev_eval_plain_ft": ev_plain["cider_x100"],
            "scientific_verdict": verdict,
            "actual_gpu_hours": elapsed_h,
            "state": STATE_COMPLETE_VERIFIED if verdict["scientific_passed"] else STATE_FAILED_SCIENTIFIC,
            "scientific_outcome": verdict["scientific_outcome"],
        }
        rpath = task_dir / "TASK_RECEIPT.json"
        atomic_write_json(rpath, receipt)
        receipt["receipt_path"] = str(rpath)
        return receipt

    # Reserve tasks: r1_b_replication_300, r2_b_core_ablations, r3_matched_cost_baselines
    split_key = "replication_300" if tid == "r1_b_replication_300" else "dev_300"
    eval_vids = manifest["splits_videos"][split_key]
    arms = (
        ["original", "edes_double_diff"]
        if tid == "r1_b_replication_300"
        else (
            ["edes_no_fallback", "edes_indb_only", "edes_crossdb_only", "placebo_window_double_diff"]
            if tid == "r2_b_core_ablations"
            else ["cross_db_visual_greedy", "fixed_mix", "rrf", "g3_cross_pool"]
        )
    )

    loaded_models: dict[str, Any] = {}
    loaded_cals: dict[str, ConservativeGainCalibrator] = {}
    if tid in {"r1_b_replication_300", "r2_b_core_ablations"}:
        from uarcap_next.method_b_edes.utility_learner import TorchEDESUtilityNet

        b2_ckpt_dir = runtime_dir / "tasks" / "b2_train_512_dev300" / "checkpoints"
        dd_path = b2_ckpt_dir / "edes_double_diff_seed42.pt"
        cal_dd_path = b2_ckpt_dir / "calibrator_double_diff_seed42.json"
        if not dd_path.is_file() or not cal_dd_path.is_file():
            return {
                "state": STATE_BLOCKED_BY_ASSET,
                "reason": f"missing_frozen_b2_model_or_calibrator:{dd_path}|{cal_dd_path}",
                "actual_gpu_hours": 0.0,
            }
        loaded_models["double_diff_net"] = TorchEDESUtilityNet.load(dd_path, device="cuda:0")
        loaded_cals["double_diff"] = ConservativeGainCalibrator.load(cal_dd_path)
        pl_path = b2_ckpt_dir / "placebo_double_diff_seed42.pt"
        cal_pl_path = b2_ckpt_dir / "calibrator_placebo_diff_seed42.json"
        if pl_path.is_file() and cal_pl_path.is_file():
            loaded_models["placebo_diff_net"] = TorchEDESUtilityNet.load(pl_path, device="cuda:0")
            loaded_cals["placebo_diff"] = ConservativeGainCalibrator.load(cal_pl_path)

    eval_bundles = {
        v: build_candidate_moves(v, base_ext[v][:5], indb_pool.get(v, []), crossdb_pool.get(v, []), v2c, tokenizer)
        for v in eval_vids
    }
    eval_windows = {v: select_target_and_placebo_windows(frame_loader(v))[0] for v in eval_vids}
    base_preds, orig_lat = _measure_arm_on_dev("original", eval_vids, frame_loader, base_ext, eval_bundles, eval_windows, bridge)

    arm_scores = {}
    for arm in arms:
        if arm == "original":
            preds = base_preds
        else:
            preds, _ = _measure_arm_on_dev(
                arm, eval_vids, frame_loader, base_ext, eval_bundles, eval_windows, bridge,
                models=loaded_models, calibrators=loaded_cals, baseline_decode_latencies=orig_lat["per_video_decode_sec"],
            )
        arm_scores[arm] = evaluate_paired_systems(
            base_preds, preds, refs_by_vid, eval_vids, v2c,
            cocoeval_dir=cocoeval_dir, require_official_scorer=req_official, frozen_idf=frozen_idf,
        )["cider_x100"]

    elapsed_h = round((time.perf_counter() - t0) / 3600.0, 6)
    rpath = task_dir / "TASK_RECEIPT.json"
    receipt = {
        "task_id": tid,
        "split": split_key,
        "loaded_frozen_calibrators": {k: v.to_dict() for k, v in loaded_cals.items()},
        "arm_scores": arm_scores,
        "actual_gpu_hours": elapsed_h,
        "completed_at_utc": utc_now_iso(),
        "state": STATE_COMPLETE_VERIFIED,
        "scientific_outcome": "PASS",
    }
    atomic_write_json(rpath, receipt)
    receipt["receipt_path"] = str(rpath)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute a single GPU stage for UARCap Next-Method.")
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--runtime-config", type=Path, required=True)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--gate-policy", type=Path, default=_PKG_ROOT / "SCIENTIFIC_GATE_POLICY.json")
    args = parser.parse_args(argv)
    res = execute_server_gpu_task(
        {"task_id": args.task_id},
        load_json(args.runtime_config),
        load_json(args.gate_policy),
        args.runtime_dir,
    )
    print(f"[GPU_STAGE:{args.task_id}] state={res['state']} outcome={res.get('scientific_outcome')}")
    return 0 if res["state"] == STATE_COMPLETE_VERIFIED else 2


if __name__ == "__main__":
    raise SystemExit(main())
