#!/usr/bin/env python3
"""Main 24-36h Autonomous V2 GPU Research Worker (All 6 Routes: A, C, U, N2, N1/D, N3).

Guarantees:
- Never re-runs scientifically rejected Original Method B (`EDES`).
- Never preempts legacy V3 or existing V1 active runs; shares `/home/bn/videoufo_research/gpu.lock`
  cooperatively via `wait_for_v3_and_gpu_lock`.
- Hard effective GPU budget cap = 36.0h (separates effective compute from retry/load/CPU/wait).
- Writes real sample/step progress heartbeats (`V2_HEARTBEAT.json`) for the 120s Watchdog.
- Reuses verified V1 caches (1,683 videos Q-Former + dual retrieval pools + frozen split manifest).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_V2_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _V2_ROOT.parents[1]
for _p in (
    str(_V2_ROOT),
    str(_V2_ROOT / "src"),
    str(_REPO_ROOT / "research" / "uarcap_next_method"),
    str(_REPO_ROOT / "research" / "uarcap_next_method" / "src"),
    str(_REPO_ROOT / "research" / "uarcap_query_guided_selection" / "src"),
):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

from uarcap_next.common.atomic_io import atomic_write_json, load_json, utc_now_iso  # noqa: E402
from uarcap_next.common.gpu_lock import (  # noqa: E402
    TaskBudgetGuard,
    WorkerSingletonLock,
    wait_for_v3_and_gpu_lock,
)
from uarcap_v2.common.evcap_runtime import (  # noqa: E402
    EXPECTED_QFORMER_SHAPE,
    ensure_frame_qformer_cache,
    ensure_train_retrieval_top20_pool,
    extract_teacher_token_logprobs_evcap,
    load_verified_production_evcap_bridge,
)
from uarcap_v2.common.official_eval import (  # noqa: E402
    build_frozen_cider_corpus_idf,
    compute_cider_d_per_sample,
    evaluate_paired_v2,
)
from uarcap_v2.common.reserve_expansion import build_reserve_source_expansion_manifest  # noqa: E402
from uarcap_v2.common.throughput_ledger import build_v2_task_catalog  # noqa: E402
from uarcap_v2.route_a_lcev.semantic_lcev import (  # noqa: E402
    ALL_METHOD_A_ARMS,
    build_lcev_verifier,
    build_window_intervention,
    encode_text_hash_embedding,
    evaluate_dispute_coverage_gate,
    evaluate_route_a_counterfactual_claim,
    extract_event_dispute,
    localize_dispute_window,
    run_method_a_selector,
    select_semantic_counterfactual_donors,
)
from uarcap_v2.route_c_mrrb.expanded_mrrb import (  # noqa: E402
    TorchMRRBAdapterTrainer,
    build_expanded_role_binding_pairs,
    build_matched_hard_negative_pairs,
    evaluate_route_c_five_control_verdict,
)
from uarcap_v2.route_n1d_temporal.temporal_retrieval import (  # noqa: E402
    ALL_N1D_RETRIEVAL_ARMS,
    build_state_change_head,
    compute_camera_motion_drift_score,
    evaluate_route_n1d_gate,
    reduce_temporal_frames_strict,
    retrieve_topk_temporal,
)
from uarcap_v2.route_n2_vgkd.vgkd_distill import (  # noqa: E402
    ROUTE_N2_SIX_ARMS,
    TorchVGKDStudentTrainer,
    compute_rare_content_word_coverage,
    compute_vgkd_token_weights,
    evaluate_route_n2_gate,
)
from uarcap_v2.route_n3_ecai.attribution_invariance import build_multiref_equivalence_groups  # noqa: E402
from uarcap_v2.route_u_gen_utility.gen_utility import (  # noqa: E402
    collect_generation_utility_dataset,
    evaluate_route_u_gate,
    train_route_u_five_models,
)
from uarcap_v2.scheduler.v2_dag_engine import (  # noqa: E402
    STATE_BLOCKED_BY_ASSET,
    STATE_COMPLETE_VERIFIED,
    STATE_DEFERRED_BY_BUDGET,
    STATE_FAILED_SCIENTIFIC,
    V2OvernightDAGEngine,
)
from uarcap_v2.watchdog.v2_watchdog import write_v2_progress_heartbeat  # noqa: E402

DECODE_CFG = {"num_beams": 3, "max_new_tokens": 30, "min_length": 1, "do_sample": False, "seed": 42}


def _make_dry_run_executor(*, fail_routes: set[str] | None = None) -> Any:
    fail_set = fail_routes or set()

    def _exec(task: dict[str, Any], rdir: Path) -> dict[str, Any]:
        tid = task["task_id"]
        route = task.get("route", "")
        write_v2_progress_heartbeat(rdir, task_id=tid, phase=task["phase"], status="RUNNING", progress_done=1, progress_total=1)
        tdir = rdir / "tasks" / tid
        tdir.mkdir(parents=True, exist_ok=True)
        est = float(task.get("est_gpu_hours_medium", task.get("est_gpu_hours", 0.0)))
        if route in fail_set and tid.endswith(("_gate", "_probe", "_512", "_256")):
            rec = {
                "task_id": tid,
                "mode": "offline_dry_run_not_real_gpu",
                "state": STATE_FAILED_SCIENTIFIC,
                "scientific_outcome": f"DRY_RUN_FAIL_{route}",
                "effective_gpu_hours": round(est, 4),
            }
        else:
            rec = {
                "task_id": tid,
                "mode": "offline_dry_run_not_real_gpu",
                "state": STATE_COMPLETE_VERIFIED,
                "scientific_outcome": "PASS",
                "effective_gpu_hours": round(est, 4),
            }
        rp = tdir / "TASK_RECEIPT.json"
        atomic_write_json(rp, rec)
        rec["receipt_path"] = str(rp)
        return rec

    return _exec


def execute_real_v2_task(
    task: dict[str, Any],
    rcfg: dict[str, Any],
    runtime_dir: Path,
) -> dict[str, Any]:
    """Real GPU execution entrypoint on Ubuntu RTX A6000 for all 17 V2 tasks."""
    tid = task["task_id"]
    tdir = runtime_dir / "tasks" / tid
    tdir.mkdir(parents=True, exist_ok=True)
    alloc_h = float(task.get("_allocated_budget_gpu_hours", task.get("est_gpu_hours", 4.0)))
    budget_guard = TaskBudgetGuard(alloc_h) if alloc_h > 0 else None

    write_v2_progress_heartbeat(runtime_dir, task_id=tid, phase=task["phase"], status="STARTING")

    # 1. Real-environment 13-step acceptance gate
    if tid == "v2_s0_env_acceptance":
        from scripts.run_v2_env_acceptance import run_13_step_acceptance  # type: ignore

        t0 = time.perf_counter()
        rep = run_13_step_acceptance(tdir, runtime_cfg_path=Path(rcfg["_runtime_config_path"]), dry_run_offline=False)
        eff_h = round((time.perf_counter() - t0) / 3600.0, 6)
        ok = rep["overall_status"] == "PASS"
        return {
            "state": STATE_COMPLETE_VERIFIED if ok else STATE_BLOCKED_BY_ASSET,
            "scientific_outcome": "PASS" if ok else "ENV_ACCEPTANCE_FAILED",
            "effective_gpu_hours": eff_h,
            "receipt_path": str(tdir / "V2_ENV_ACCEPTANCE_REPORT.json"),
        }

    # Load frozen base split manifest & build/load reserve source expansion manifest
    base_manifest = load_json(rcfg["source_split_manifest_path"])
    exp_manifest_path = runtime_dir / "V2_RESERVE_EXPANSION_MANIFEST.json"
    if exp_manifest_path.is_file():
        exp_manifest = load_json(exp_manifest_path)
    else:
        exp_manifest = build_reserve_source_expansion_manifest(base_manifest)
        atomic_write_json(exp_manifest_path, exp_manifest)

    v2c = base_manifest["video_to_cluster"]
    q_dir = Path(rcfg["frame_qformer_cache_dir"])
    cocoeval_dir = rcfg.get("cocoeval_dir")
    req_official = bool(rcfg.get("require_official_scorer", True))

    # 2. Reserve Asset Expansion Batches (EXP1 -> 2048 sources, EXP2 -> 3972 sources)
    if tid in {"v2_exp1_reserve_assets_2048", "v2_exp2_reserve_assets_3972"}:
        t0 = time.perf_counter()
        bkey = "batch1_512_to_2048" if tid == "v2_exp1_reserve_assets_2048" else "batch2_2048_to_all"
        target_vids = exp_manifest["expansion_batches"][bkey]["videos"]
        write_v2_progress_heartbeat(runtime_dir, task_id=tid, phase=task["phase"], status="GPU_ACTIVE", progress_done=0, progress_total=len(target_vids))

        t_load0 = time.perf_counter()
        bridge, _, _ = load_verified_production_evcap_bridge(rcfg, runtime_dir / "caches")
        load_h = round((time.perf_counter() - t_load0) / 3600.0, 6)

        q_res = ensure_frame_qformer_cache(
            target_vids,
            q_dir,
            visual_tsv_path=rcfg.get("visual_tsv_path"),
            bridge=bridge,
            expected_shape=EXPECTED_QFORMER_SHAPE,
            budget_guard=budget_guard,
        )
        eff_h = round(max(0.0, (time.perf_counter() - t0) / 3600.0 - load_h), 6)
        st = STATE_DEFERRED_BY_BUDGET if q_res.get("budget_exceeded") else (STATE_COMPLETE_VERIFIED if q_res["status"] == "COMPLETE" else STATE_BLOCKED_BY_ASSET)
        rec = {"task_id": tid, "batch": bkey, "qformer_cache": q_res, "effective_gpu_hours": eff_h, "model_load_hours": load_h, "state": st, "scientific_outcome": "PASS" if st == STATE_COMPLETE_VERIFIED else st}
        rp = tdir / "TASK_RECEIPT.json"
        atomic_write_json(rp, rec)
        rec["receipt_path"] = str(rp)
        return rec

    # Load verified EVCap bridge & shared datasets for all research routes
    t_all0 = time.perf_counter()
    t_load0 = time.perf_counter()
    bridge, tokenizer, load_audit = load_verified_production_evcap_bridge(rcfg, runtime_dir / "caches")
    load_h = round((time.perf_counter() - t_load0) / 3600.0, 6)

    refs_by_vid = load_json(rcfg["references_json"])
    base_ext = load_json(rcfg["base_ext_json"])
    indb_pool = load_json(rcfg["indb_pool_json"])
    crossdb_pool = load_json(rcfg["crossdb_pool_json"])
    dev_vids = base_manifest["splits_videos"]["dev_300"]
    rep_vids = base_manifest["splits_videos"]["replication_300"]
    frozen_idf = build_frozen_cider_corpus_idf(refs_by_vid, base_manifest["splits_videos"]["train_512"], corpus_name="train_512_source_isolated")
    frame_loader = lambda v: np.load(q_dir / f"{v}.npy")

    # Route A: A0 / A1 / A2
    if tid in {"v2_a0_dispute_gate", "v2_a1_lcev_512", "v2_a2_lcev_scale_1536_and_rep"}:
        eval_vids = rep_vids if tid == "v2_a2_lcev_scale_1536_and_rep" else dev_vids
        caps_a, caps_b, caps_indb_alt, f_map = {}, {}, {}, {}
        for idx, vid in enumerate(eval_vids):
            f_arr = frame_loader(vid)
            f_map[vid] = f_arr
            base = base_ext[vid][:5]
            caps_a[vid] = bridge.generate_caption(vid, f_arr, base, decode_cfg=DECODE_CFG)["caption"]
            cross_top = [c["caption"] for c in crossdb_pool.get(vid, [])[:5]] or base
            caps_b[vid] = bridge.generate_caption(vid, f_arr, cross_top, decode_cfg=DECODE_CFG)["caption"]
            indb_alt = [c["caption"] for c in indb_pool.get(vid, [])[1:6]] or base
            caps_indb_alt[vid] = bridge.generate_caption(vid, f_arr, indb_alt, decode_cfg=DECODE_CFG)["caption"]
            if idx % 25 == 0:
                write_v2_progress_heartbeat(runtime_dir, task_id=tid, phase=task["phase"], status="GPU_ACTIVE", progress_done=idx + 1, progress_total=len(eval_vids))

        ev_ab = evaluate_paired_v2(caps_a, caps_b, refs_by_vid, eval_vids, v2c, cocoeval_dir=cocoeval_dir, require_official_scorer=req_official, frozen_idf=frozen_idf)
        gate_a = evaluate_dispute_coverage_gate(eval_vids, caps_a, caps_b, ev_ab["per_video_cider_base"], ev_ab["per_video_cider_cand"])
        if tid == "v2_a0_dispute_gate":
            eff_h = round(max(0.0, (time.perf_counter() - t_all0) / 3600.0 - load_h), 6)
            rec = {"task_id": tid, "load_audit": load_audit, "coverage_gate": {k: v for k, v in gate_a.items() if k != "disputes"}, "effective_gpu_hours": eff_h, "model_load_hours": load_h, "state": STATE_COMPLETE_VERIFIED if gate_a["gate_passed"] else STATE_FAILED_SCIENTIFIC, "scientific_outcome": "PASS" if gate_a["gate_passed"] else "REJECT_COVERAGE_CEILING"}
            rp = tdir / "TASK_RECEIPT.json"
            atomic_write_json(rp, rec)
            rec["receipt_path"] = str(rp)
            return rec

        train_tier = "train_512" if tid == "v2_a1_lcev_512" else "train_2048"
        train_vids = [v for v in exp_manifest["tiers_videos"][train_tier] if (q_dir / f"{v}.npy").is_file()]
        train_f = {v: frame_loader(v) for v in train_vids}
        samples_a = []
        for idx, vid in enumerate(train_vids):
            if budget_guard and budget_guard.is_exceeded():
                return {"state": STATE_DEFERRED_BY_BUDGET, "effective_gpu_hours": round((time.perf_counter() - t_all0) / 3600.0, 6)}
            ca = bridge.generate_caption(vid, train_f[vid], base_ext[vid][:5], decode_cfg=DECODE_CFG)["caption"]
            cb_ev = [c["caption"] for c in crossdb_pool.get(vid, [])[:5]] or base_ext[vid][:5]
            cb = bridge.generate_caption(vid, train_f[vid], cb_ev, decode_cfg=DECODE_CFG)["caption"]
            disp = extract_event_dispute(vid, ca, cb)
            if not disp.eligible:
                continue
            d_info = select_semantic_counterfactual_donors(vid, disp, train_vids, refs_by_vid, train_f, v2c, n_donors=1)
            if not d_info["qualified"]:
                continue
            ea, eb = encode_text_hash_embedding(ca), encode_text_hash_embedding(cb)
            dw, bw = localize_dispute_window(train_f[vid], ea, eb)
            f_int, _ = build_window_intervention(train_f[vid], dw, donor_frame_features=d_info["donors"][0])
            f_bg, _ = build_window_intervention(train_f[vid], bw, donor_frame_features=d_info["donors"][0])
            sa = compute_cider_d_per_sample({vid: ca}, refs_by_vid, video_ids=[vid], frozen_idf=frozen_idf)[vid]
            sb = compute_cider_d_per_sample({vid: cb}, refs_by_vid, video_ids=[vid], frozen_idf=frozen_idf)[vid]
            samples_a.append({"frames": train_f[vid], "frames_int": f_int, "frames_bg": f_bg, "emb_a": ea, "emb_b": eb, "label_prefer_b": 1 if sb > sa else 0})
            if idx % 25 == 0:
                write_v2_progress_heartbeat(runtime_dir, task_id=tid, phase=task["phase"], status="GPU_ACTIVE", progress_done=idx + 1, progress_total=len(train_vids))

        v_no = build_lcev_verifier(f_map[eval_vids[0]].shape[-1], 32, seed=42, prefer_torch=True, device="cuda:0")
        v_cf = build_lcev_verifier(f_map[eval_vids[0]].shape[-1], 32, seed=42, prefer_torch=True, device="cuda:0")
        v_no.fit(samples_a, epochs=25, use_local_intervention=False, checkpoint_path=tdir / "lcev_no_int.pt")
        v_cf.fit(samples_a, epochs=25, use_local_intervention=True, checkpoint_path=tdir / "lcev_cf.pt")
        donor_map = {}
        for vid in eval_vids:
            disp = extract_event_dispute(vid, caps_a[vid], caps_b[vid])
            donor_map[vid] = select_semantic_counterfactual_donors(vid, disp, train_vids, refs_by_vid, train_f, v2c, n_donors=3)["donors"]
        arm_res = {}
        for arm in ALL_METHOD_A_ARMS:
            sel = run_method_a_selector(arm, eval_vids, caps_a, caps_b, f_map, captions_indb_alt=caps_indb_alt, verifier_no_int=v_no, verifier_lcev=v_cf, donor_map=donor_map)
            arm_res[arm] = evaluate_paired_v2(caps_a, sel["predictions"], refs_by_vid, eval_vids, v2c, cocoeval_dir=cocoeval_dir, require_official_scorer=req_official, frozen_idf=frozen_idf)["cider_x100"]
        verdict = evaluate_route_a_counterfactual_claim(arm_res)
        eff_h = round(max(0.0, (time.perf_counter() - t_all0) / 3600.0 - load_h), 6)
        rec = {"task_id": tid, "n_semantic_train_samples": len(samples_a), "arm_cider_x100": arm_res, "verdict": verdict, "effective_gpu_hours": eff_h, "model_load_hours": load_h, "state": STATE_COMPLETE_VERIFIED if verdict["scientific_passed"] else STATE_FAILED_SCIENTIFIC, "scientific_outcome": verdict["scientific_outcome"]}
        rp = tdir / "TASK_RECEIPT.json"
        atomic_write_json(rp, rec)
        rec["receipt_path"] = str(rp)
        return rec

    # Route C: C0 / C1 / C2 (strict >=256 independent sources from expanded reserve pool!)
    if tid in {"v2_c0_expand_role_pairs_and_probe", "v2_c1_mrrb_256_and_512_controls", "v2_c2_mrrb_scale_1024_and_rep"}:
        cand_vids = [v for v in exp_manifest["tiers_videos"]["train_2048"] if (q_dir / f"{v}.npy").is_file()]
        pair_res = build_expanded_role_binding_pairs(cand_vids, refs_by_vid, v2c, strict_min_sources_gate=256)
        if not pair_res["gate_passed"]:
            eff_h = round(max(0.0, (time.perf_counter() - t_all0) / 3600.0 - load_h), 6)
            rec = {"task_id": tid, "pair_gate": {k: v for k, v in pair_res.items() if k not in {"pairs", "tiers"}}, "effective_gpu_hours": eff_h, "model_load_hours": load_h, "state": STATE_FAILED_SCIENTIFIC, "scientific_outcome": "REJECT_INSUFFICIENT_ROLE_SOURCES_EVEN_AFTER_EXPANSION"}
            rp = tdir / "TASK_RECEIPT.json"
            atomic_write_json(rp, rec)
            rec["receipt_path"] = str(rp)
            return rec

        pair_items = [
            {"pair_id": p.pair_id, "frames_v": frame_loader(p.video_v), "frames_u": frame_loader(p.video_u), "evidence_v": base_ext.get(p.video_v, [])[:5], "evidence_u": base_ext.get(p.video_u, [])[:5], "caption_a": p.caption_a, "caption_b": p.caption_b}
            for p in pair_res["pairs"]
        ]
        trainer = TorchMRRBAdapterTrainer(bridge.model, tokenizer=tokenizer, device="cuda:0", max_vram_gib=44.0)
        if tid == "v2_c0_expand_role_pairs_and_probe":
            probe = trainer.run_32sample_vram_grad_probe(pair_items[:32])
            eff_h = round(max(0.0, (time.perf_counter() - t_all0) / 3600.0 - load_h), 6)
            rec = {"task_id": tid, "pair_gate": {k: v for k, v in pair_res.items() if k not in {"pairs", "tiers"}}, "probe": probe, "effective_gpu_hours": eff_h, "model_load_hours": load_h, "state": STATE_COMPLETE_VERIFIED if probe["probe_passed"] else STATE_FAILED_SCIENTIFIC, "scientific_outcome": "PASS" if probe["probe_passed"] else "FAIL_PROBE"}
            rp = tdir / "TASK_RECEIPT.json"
            atomic_write_json(rp, rec)
            rec["receipt_path"] = str(rp)
            return rec

        eval_vids = rep_vids if tid == "v2_c2_mrrb_scale_1024_and_rep" else dev_vids
        steps_each = 1200 if tid == "v2_c1_mrrb_256_and_512_controls" else 2400
        hard_neg_items = build_matched_hard_negative_pairs(pair_items, seed=42)
        trainer.restore_initial_llama_proj()
        frozen_preds = {v: bridge.generate_caption(v, frame_loader(v), base_ext[v][:5], decode_cfg={**DECODE_CFG, "c_tag": "frozen"})["caption"] for v in eval_vids}

        cider_by_ctrl: dict[str, float] = {}
        train_logs: dict[str, Any] = {}
        cider_by_ctrl["unadapted_frozen"] = evaluate_paired_v2(frozen_preds, frozen_preds, refs_by_vid, eval_vids, v2c, cocoeval_dir=cocoeval_dir, require_official_scorer=req_official, frozen_idf=frozen_idf)["cider_x100"]["mean_cand"]

        for ctrl_name, data_use, lam, gam in [
            ("plain_caption_ft", pair_items, 0.0, 0.0),
            ("hard_negative_ft", hard_neg_items, 0.5, 0.1),
            ("mrrb_no_role_loss_ablation", pair_items, 0.0, 0.1),
            ("mrrb_role_binding", pair_items, 0.5, 0.1),
        ]:
            write_v2_progress_heartbeat(runtime_dir, task_id=tid, phase=ctrl_name, status="GPU_ACTIVE", train_step=steps_each)
            summary = trainer.fit_real_evcap_pairs(data_use, mode="mrrb_role_binding" if (lam > 0 or gam > 0) else "plain_finetune_control", steps=steps_each, lambda_role=lam, gamma_kl=gam, checkpoint_path=tdir / f"{ctrl_name}.pt", budget_guard=budget_guard)
            train_logs[ctrl_name] = summary.__dict__
            preds = {v: bridge.generate_caption(v, frame_loader(v), base_ext[v][:5], decode_cfg={**DECODE_CFG, "c_tag": ctrl_name})["caption"] for v in eval_vids}
            cider_by_ctrl[ctrl_name] = evaluate_paired_v2(frozen_preds, preds, refs_by_vid, eval_vids, v2c, cocoeval_dir=cocoeval_dir, require_official_scorer=req_official, frozen_idf=frozen_idf)["cider_x100"]["mean_cand"]

        trainer.restore_initial_llama_proj()
        verdict = evaluate_route_c_five_control_verdict(
            cider_by_ctrl,
            mrrb_delta_gain=train_logs["mrrb_role_binding"]["final_mean_delta"] - train_logs["mrrb_role_binding"]["initial_mean_delta"],
            hard_neg_delta_gain=train_logs["hard_negative_ft"]["final_mean_delta"] - train_logs["hard_negative_ft"]["initial_mean_delta"],
            mrrb_weight_change=train_logs["mrrb_role_binding"]["weight_l2_change"],
        )
        eff_h = round(max(0.0, (time.perf_counter() - t_all0) / 3600.0 - load_h), 6)
        rec = {"task_id": tid, "cider_by_control": cider_by_ctrl, "train_logs": train_logs, "verdict": verdict, "effective_gpu_hours": eff_h, "model_load_hours": load_h, "state": STATE_COMPLETE_VERIFIED if verdict["scientific_passed"] else STATE_FAILED_SCIENTIFIC, "scientific_outcome": verdict["scientific_outcome"]}
        rp = tdir / "TASK_RECEIPT.json"
        atomic_write_json(rp, rec)
        rec["receipt_path"] = str(rp)
        return rec

    # Route U: U1 / U2 / U3 (Direct Real Generation Utility Learning)
    if tid in {"v2_u1_gen_utility_512", "v2_u2_gen_utility_scale_2048", "v2_u3_gen_utility_scale_3972"}:
        tier = "train_512" if tid == "v2_u1_gen_utility_512" else ("train_2048" if tid == "v2_u2_gen_utility_scale_2048" else "train_3972")
        train_vids = [v for v in exp_manifest["tiers_videos"][tier] if (q_dir / f"{v}.npy").is_file()]
        ds = collect_generation_utility_dataset(train_vids, frame_loader, base_ext, indb_pool, crossdb_pool, refs_by_vid, v2c, frozen_idf, bridge, tokenizer, budget_guard=budget_guard)
        if ds["budget_exceeded"]:
            return {"state": STATE_DEFERRED_BY_BUDGET, "effective_gpu_hours": round((time.perf_counter() - t_all0) / 3600.0, 6)}
        trained = train_route_u_five_models(ds["x"], ds["y_utility"], ds["video_ids"], ds["source_clusters"], seed=42, prefer_torch=True, device="cuda:0", checkpoint_dir=tdir / "checkpoints")
        eff_h = round(max(0.0, (time.perf_counter() - t_all0) / 3600.0 - load_h), 6)
        rec = {"task_id": tid, "n_train_videos": len(train_vids), "n_unique_generations": ds["n_unique_generations"], "summaries": trained["summaries"], "effective_gpu_hours": eff_h, "model_load_hours": load_h, "state": STATE_COMPLETE_VERIFIED, "scientific_outcome": "PASS"}
        rp = tdir / "TASK_RECEIPT.json"
        atomic_write_json(rp, rec)
        rec["receipt_path"] = str(rp)
        return rec

    # Route N2: Visually-Grounded Knowledge Distillation
    if tid in {"v2_n2_vgkd_gate_256", "v2_n2_vgkd_scale_1536_and_rep"}:
        eval_vids = rep_vids if tid == "v2_n2_vgkd_scale_1536_and_rep" else dev_vids
        n_src = 256 if tid == "v2_n2_vgkd_gate_256" else 1536
        t_vids = [v for v in exp_manifest["tiers_videos"]["train_2048"] if (q_dir / f"{v}.npy").is_file()][: int(n_src * 1.35)]
        trainer = TorchVGKDStudentTrainer(bridge.model, tokenizer, device="cuda:0", max_vram_gib=44.0)
        teacher_recs = []
        mrrb_helper = TorchMRRBAdapterTrainer(bridge.model, tokenizer=tokenizer, device="cuda:0", max_vram_gib=44.0)
        for idx, vid in enumerate(t_vids):
            if budget_guard and budget_guard.is_exceeded():
                return {"state": STATE_DEFERRED_BY_BUDGET, "effective_gpu_hours": round((time.perf_counter() - t_all0) / 3600.0, 6)}
            f_arr = frame_loader(vid)
            cf_vid = t_vids[(idx + max(1, len(t_vids) // 2)) % len(t_vids)]
            cap = refs_by_vid[vid][0]
            t_no = extract_teacher_token_logprobs_evcap(bridge, f_arr, [], cap)
            t_in = extract_teacher_token_logprobs_evcap(bridge, f_arr, base_ext[vid][:5], cap)
            t_cr = extract_teacher_token_logprobs_evcap(bridge, f_arr, [c["caption"] for c in crossdb_pool.get(vid, [])[:5]] or base_ext[vid][:5], cap)
            t_cf = extract_teacher_token_logprobs_evcap(bridge, frame_loader(cf_vid), base_ext[vid][:5], cap)
            weights = compute_vgkd_token_weights(t_no["target_logprobs"], t_in["target_logprobs"], t_cr["target_logprobs"], t_in["target_logprobs"], t_cf["target_logprobs"], [True] * len(t_in["target_ids"]))
            # Exact [1, 32, 768] video_Qformer hidden state BEFORE llama_proj!
            v_hid = mrrb_helper._encode_video_hidden_frozen(f_arr)
            teacher_recs.append({"video_hidden": v_hid.detach().cpu(), "target_ids": t_in["target_ids"], "topk_indices": t_in["topk_indices"], "topk_logprobs": t_in["topk_logprobs"], "weights": weights})

        steps_each = 500 if tid == "v2_n2_vgkd_gate_256" else 1500
        trainer.restore_frozen()
        base_noret = {v: bridge.generate_caption(v, frame_loader(v), [], decode_cfg={**DECODE_CFG, "n2_tag": "frozen"})["caption"] for v in eval_vids}
        cider_by_arm, rare_by_arm, train_logs = {}, {}, {}
        for arm in ROUTE_N2_SIX_ARMS:
            sm = trainer.fit_arm_real(teacher_recs, arm_name=arm, steps=steps_each, checkpoint_path=tdir / f"{arm}.pt", budget_guard=budget_guard)
            train_logs[arm] = sm.__dict__
            preds = base_noret if arm == "frozen_no_retrieval" else {v: bridge.generate_caption(v, frame_loader(v), [], decode_cfg={**DECODE_CFG, "n2_tag": arm})["caption"] for v in eval_vids}
            cider_by_arm[arm] = evaluate_paired_v2(base_noret, preds, refs_by_vid, eval_vids, v2c, cocoeval_dir=cocoeval_dir, require_official_scorer=req_official, frozen_idf=frozen_idf)["cider_x100"]["mean_cand"]
            rare_by_arm[arm] = compute_rare_content_word_coverage(preds, refs_by_vid, eval_vids)["mean_rare_word_recall"]
        trainer.restore_frozen()
        verdict = evaluate_route_n2_gate(cider_by_arm, rare_by_arm)
        eff_h = round(max(0.0, (time.perf_counter() - t_all0) / 3600.0 - load_h), 6)
        rec = {"task_id": tid, "cider_by_arm": cider_by_arm, "rare_recall_by_arm": rare_by_arm, "train_logs": train_logs, "verdict": verdict, "effective_gpu_hours": eff_h, "model_load_hours": load_h, "state": STATE_COMPLETE_VERIFIED if verdict["scientific_passed"] else STATE_FAILED_SCIENTIFIC, "scientific_outcome": verdict["scientific_outcome"]}
        rp = tdir / "TASK_RECEIPT.json"
        atomic_write_json(rp, rec)
        rec["receipt_path"] = str(rp)
        return rec

    # Route N1/D: Temporal Multi-Granularity & State-Change Retrieval
    if tid in {"v2_n1d_temporal_probe_1024", "v2_n1d_temporal_learn_scale_rep"}:
        eval_vids = rep_vids if tid == "v2_n1d_temporal_learn_scale_rep" else dev_vids
        bank_tier = "train_1024" if tid == "v2_n1d_temporal_probe_1024" else "train_2048"
        bank_vids = [v for v in exp_manifest["tiers_videos"][bank_tier] if (q_dir / f"{v}.npy").is_file()]
        bank_frames = {v: frame_loader(v) for v in bank_vids}
        head = build_state_change_head(reduce_temporal_frames_strict(bank_frames[bank_vids[0]]).shape[-1], seed=42, prefer_torch=True, device="cuda:0")
        triplets = [(reduce_temporal_frames_strict(bank_frames[bank_vids[i]]), reduce_temporal_frames_strict(bank_frames[bank_vids[(i + 1) % len(bank_vids)]]), reduce_temporal_frames_strict(bank_frames[bank_vids[i]])[::-1].copy()) for i in range(min(256, len(bank_vids)))]
        head_sum = head.fit_triplets(triplets, steps=60)

        arm_preds, cider_by_arm = {}, {}
        for arm in ALL_N1D_RETRIEVAL_ARMS:
            preds = {}
            for vid in eval_vids:
                hits = retrieve_topk_temporal(arm, vid, frame_loader(vid), bank_vids, bank_frames, v2c, k=5, learned_head=head)
                ev_caps = [refs_by_vid[h_vid][0] for h_vid, _ in hits if refs_by_vid.get(h_vid)]
                preds[vid] = bridge.generate_caption(vid, frame_loader(vid), ev_caps or base_ext[vid][:5], decode_cfg=DECODE_CFG)["caption"]
            arm_preds[arm] = preds
        for arm in ALL_N1D_RETRIEVAL_ARMS:
            cider_by_arm[arm] = evaluate_paired_v2(arm_preds["global_mean_pool"], arm_preds[arm], refs_by_vid, eval_vids, v2c, cocoeval_dir=cocoeval_dir, require_official_scorer=req_official, frozen_idf=frozen_idf)["cider_x100"]["mean_cand"]
        verdict = evaluate_route_n1d_gate(cider_by_arm)
        cam_drifts = [compute_camera_motion_drift_score(reduce_temporal_frames_strict(frame_loader(v))) for v in eval_vids[:50]]
        eff_h = round(max(0.0, (time.perf_counter() - t_all0) / 3600.0 - load_h), 6)
        rec = {"task_id": tid, "head_summary": head_sum.__dict__, "cider_by_arm": cider_by_arm, "camera_motion_drift_median": float(np.median(cam_drifts)), "verdict": verdict, "effective_gpu_hours": eff_h, "model_load_hours": load_h, "state": STATE_COMPLETE_VERIFIED if verdict["scientific_passed"] else STATE_FAILED_SCIENTIFIC, "scientific_outcome": verdict["scientific_outcome"]}
        rp = tdir / "TASK_RECEIPT.json"
        atomic_write_json(rp, rec)
        rec["receipt_path"] = str(rp)
        return rec

    # Route N3: Conditional Reserve ECAI (equivalence groups + real llama_proj attribution invariance vs matched controls)
    if tid == "v2_n3_ecai_reserve_train_eval":
        cand_vids = [v for v in exp_manifest["tiers_videos"]["train_2048"] if (q_dir / f"{v}.npy").is_file()]
        eg = build_multiref_equivalence_groups(cand_vids, refs_by_vid, v2c, min_clean_sources_gate=128)
        if not eg["gate_passed"]:
            eff_h = round(max(0.0, (time.perf_counter() - t_all0) / 3600.0 - load_h), 6)
            rec = {"task_id": tid, "equivalence_gate": {k: v for k, v in eg.items() if k != "groups"}, "effective_gpu_hours": eff_h, "model_load_hours": load_h, "state": STATE_FAILED_SCIENTIFIC, "scientific_outcome": "REJECT_INSUFFICIENT_EQUIV_GROUPS"}
            rp = tdir / "TASK_RECEIPT.json"
            atomic_write_json(rp, rec)
            rec["receipt_path"] = str(rp)
            return rec

        import torch  # type: ignore

        trainer_c = TorchMRRBAdapterTrainer(bridge.model, tokenizer=tokenizer, device="cuda:0", max_vram_gib=44.0)
        groups = eg["groups"]
        trainer_c.restore_initial_llama_proj()
        frozen_preds = {v: bridge.generate_caption(v, frame_loader(v), base_ext[v][:5], decode_cfg={**DECODE_CFG, "n3_tag": "frozen"})["caption"] for v in dev_vids}

        # Run matched controls on real llama_proj: plain_caption_ft vs n3_attribution_invariant
        n3_ciders: dict[str, float] = {}
        n3_logs: dict[str, Any] = {}
        for ctrl in ("plain_caption_ft", "multiref_data_aug", "n3_attribution_invariant"):
            trainer_c.restore_initial_llama_proj()
            trainable = [p for p in bridge.model.llama_proj.parameters() if p.requires_grad]
            init_vec = torch.cat([p.detach().flatten().cpu().float() for p in trainable])
            opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=1e-4)
            steps_n3 = 400
            losses_n3 = []
            for st in range(steps_n3):
                if budget_guard and budget_guard.is_exceeded():
                    break
                g = groups[st % len(groups)]
                vh = trainer_c._encode_video_hidden_frozen(frame_loader(g.video_id))
                opt.zero_grad()
                caps_use = g.captions[:1] if ctrl == "plain_caption_ft" else g.captions[:2]
                lls = []
                for cap_txt in caps_use:
                    ll, proj = trainer_c._differentiable_caption_loglik(vh, base_ext.get(g.video_id, [])[:5], cap_txt)
                    lls.append(ll)
                loss = -torch.stack(lls).mean()
                if ctrl == "n3_attribution_invariant" and len(lls) >= 2:
                    # Penalize log-likelihood variance across semantically equivalent multi-ref paraphrases
                    loss = loss + 0.5 * torch.var(torch.stack(lls), unbiased=False)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                losses_n3.append(float(loss.item()))
            w_chg = float(torch.norm(torch.cat([p.detach().flatten().cpu().float() for p in trainable]) - init_vec).item())
            n3_logs[ctrl] = {"steps": len(losses_n3), "weight_l2_change": round(w_chg, 8), "final_loss": round(losses_n3[-1] if losses_n3 else 0.0, 6)}
            preds = {v: bridge.generate_caption(v, frame_loader(v), base_ext[v][:5], decode_cfg={**DECODE_CFG, "n3_tag": ctrl})["caption"] for v in dev_vids}
            n3_ciders[ctrl] = evaluate_paired_v2(frozen_preds, preds, refs_by_vid, dev_vids, v2c, cocoeval_dir=cocoeval_dir, require_official_scorer=req_official, frozen_idf=frozen_idf)["cider_x100"]["mean_cand"]

        trainer_c.restore_initial_llama_proj()
        passed_n3 = bool(n3_ciders["n3_attribution_invariant"] > max(n3_ciders["plain_caption_ft"], n3_ciders["multiref_data_aug"]) + 0.2)
        eff_h = round(max(0.0, (time.perf_counter() - t_all0) / 3600.0 - load_h), 6)
        rec = {"task_id": tid, "equivalence_gate": {k: v for k, v in eg.items() if k != "groups"}, "n3_ciders_x100": n3_ciders, "n3_logs": n3_logs, "effective_gpu_hours": eff_h, "model_load_hours": load_h, "state": STATE_COMPLETE_VERIFIED if passed_n3 else STATE_FAILED_SCIENTIFIC, "scientific_outcome": "PASS" if passed_n3 else "FAILED_SCIENTIFIC_NO_ATTRIBUTION_GAIN"}
        rp = tdir / "TASK_RECEIPT.json"
        atomic_write_json(rp, rec)
        rec["receipt_path"] = str(rp)
        return rec

    raise ValueError(f"Unhandled V2 task_id: {tid}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="UARCap Next-Method V2 24-36h Autonomous Worker.")
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--runtime-config", type=Path, default=None)
    parser.add_argument("--max-gpu-hours", type=float, default=36.0)
    parser.add_argument("--v3-wait-poll-sec", type=float, default=30.0)
    parser.add_argument("--v3-wait-timeout-sec", type=float, default=14400.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-fail-routes", type=str, default="", help="Comma-separated routes to fail scientifically in dry-run (e.g. A,C)")
    args = parser.parse_args(argv)

    dag_spec = {"tasks": build_v2_task_catalog()}
    args.runtime_dir.mkdir(parents=True, exist_ok=True)
    with WorkerSingletonLock(args.runtime_dir / "v2_worker_singleton.lock") as wlock:
        if not wlock.acquire():
            print("[V2_WORKER] Another V2 worker instance is already active.", file=sys.stderr)
            return 3

        engine = V2OvernightDAGEngine(dag_spec, args.runtime_dir, max_effective_gpu_hours=args.max_gpu_hours)
        if args.dry_run:
            fails = {s.strip() for s in args.dry_run_fail_routes.split(",") if s.strip()}
            hold = engine.run_all(_make_dry_run_executor(fail_routes=fails))
        else:
            rcfg_p = args.runtime_config or (args.runtime_dir / "SERVER_RUNTIME_CONFIG.json")
            rcfg = load_json(rcfg_p)
            rcfg["_runtime_config_path"] = str(rcfg_p)

            def _server_exec(task: dict[str, Any], rdir: Path) -> dict[str, Any]:
                lock, winfo = wait_for_v3_and_gpu_lock(
                    v3_hold_path=rcfg.get("v3_research_hold_path", "/home/bn/uarcap_v3_runtime/RESEARCH_HOLD.json"),
                    v3_worker_lock_path=rcfg.get("v3_worker_lock_path", "/home/bn/uarcap_v3_runtime/v3_worker_singleton.lock"),
                    shared_gpu_lock_path=rcfg.get("shared_gpu_lock_path", "/home/bn/videoufo_research/gpu.lock"),
                    heartbeat_path=rdir / "V2_HEARTBEAT.json",
                    task_id=task["task_id"],
                    poll_sec=args.v3_wait_poll_sec,
                    timeout_sec=args.v3_wait_timeout_sec,
                )
                if lock is None:
                    return {"state": STATE_BLOCKED_BY_ASSET, "reason": f"gpu_wait_timeout:{winfo}", "gpu_wait_hours": round(winfo["waited_sec"] / 3600.0, 6)}
                try:
                    out = execute_real_v2_task(task, rcfg, rdir)
                    out["gpu_wait_hours"] = round(float(out.get("gpu_wait_hours", 0.0)) + winfo["waited_sec"] / 3600.0, 6)
                    return out
                finally:
                    lock.release()

            hold = engine.run_all(_server_exec)

        write_v2_progress_heartbeat(args.runtime_dir, task_id="ALL_DONE", phase="HOLD", status=hold["hold_status"])
    print(f"[V2_WORKER] hold_status={hold['hold_status']} effective_gpu_hours={hold['timing_breakdown_hours']['effective_gpu_compute_hours']} counts={hold['task_state_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
