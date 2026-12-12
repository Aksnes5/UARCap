"""Deterministic V3.0 Builder for FROZEN_EXPERIMENT_MATRIX, FROZEN_RESERVE_TASKS, FROZEN_STATISTICAL_PROTOCOL, TASK_DAG, & GPU_BUDGET_ESTIMATE."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .asset_reuse import build_asset_reuse_manifest
from .atomic_io import atomic_write_json, load_json, sha256_json, utc_now_iso
from .capacity_estimator import estimate_gpu_capacity
from .constants import (
    CONFIGS_DIR,
    DATABASES_ALL,
    INFERENCE_CONFIG_ID_FAITHFUL,
    INFERENCE_CONFIG_ID_FUSION_DECOUPLED,
    INFERENCE_CONFIG_ID_MSVD_DECOUPLED,
    P2_METHODS,
    P5_POLICIES,
    PROTOCOL_VERSION,
    REPO_ROOT,
    REUSED_BASELINE_TASK_MAP,
    STATE_PENDING,
    STATE_SKIPPED_VALIDATED,
    VIDEOUFO_SCALES_ALL,
    VIDEOUFO_SMALL_SCALES,
)


def _mk_task(
    task_id: str,
    phase: str,
    priority_tier: int,
    priority_rank: int,
    task_type: str,
    depends_on: list[str],
    est_gpu_h: float,
    est_cpu_h: float,
    milestone: str,
    config: dict[str, Any],
    is_extended_pool: bool = False,
    depends_on_qfes_gate: bool = False,
    depends_on_qfes_base_gate: bool = False,
    scientific_gate: str | None = None,
    n_eval_samples: int = 0,
    initial_state: str = STATE_PENDING,
    reuse_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "phase": phase,
        "priority_tier": priority_tier,  # 0 (highest) .. 4 (lowest) per §20
        "priority_rank": priority_rank,
        "task_type": task_type,
        "depends_on": list(depends_on),
        "scientific_gate": scientific_gate,
        "depends_on_qfes_gate": depends_on_qfes_gate,
        "depends_on_qfes_base_gate": bool(depends_on_qfes_base_gate or depends_on_qfes_gate),
        "is_extended_pool": is_extended_pool,
        "milestone_stage": milestone,
        "state": initial_state,
        "n_eval_samples": n_eval_samples,
        "est_gpu_hours": round(est_gpu_h, 4),
        "est_cpu_hours": round(est_cpu_h, 4),
        "actual_gpu_hours": 0.0,
        "actual_cpu_hours": 0.0,
        "attempts": 0,
        "max_retries": 2,
        "config": config,
        "config_sha256": sha256_json(config),
        "model_sha256": None,
        "input_sha256": None,
        "input_text_fingerprint": None,
        "output_validation_result": reuse_info,
        "reuse_justification": "Baseline 8-run LF-SHA256 & 2990-ID verified" if reuse_info else None,
        "scientific_validity_note": None,
        "failure_reason": None,
        "blocked_reason": None,
        "started_utc": None,
        "finished_utc": None,
    }


def build_v3_frozen_artifacts(
    repo_root: str | Path = REPO_ROOT,
    configs_dir: str | Path = CONFIGS_DIR,
) -> dict[str, dict[str, Any]]:
    cfg = Path(configs_dir)
    proto = load_json(cfg / "protocol_v3_config.json")
    qfes_cfg = load_json(cfg / "qfes_frozen_config.json")
    adp_cfg = load_json(cfg / "adaptive_budget_config.json")
    nest_cfg = load_json(cfg / "nested_chains_config.json")
    xmod_cfg = load_json(cfg / "cross_model_p6_p9_config.json")
    sp = load_json(cfg / "server_paths.json")

    reuse_man = build_asset_reuse_manifest(repo_root, sp)
    reuse_map = {r["task_id"]: r for r in reuse_man["reusable_completed_predictions"]}

    h_txt = float(proto["gpu_budget"]["est_hours_textonly_2990"])
    h_fus = float(proto["gpu_budget"]["est_hours_fusion_2990"])
    h_msvd = float(proto["gpu_budget"]["est_hours_msvd_670"])
    h_vh = float(proto["gpu_budget"]["est_hours_vidhalluc_arm"])
    h_dev = float(proto["gpu_budget"]["est_hours_dev300_eval"])
    h_ret = float(proto["gpu_budget"]["est_hours_retrieval_6scales"])
    h_span = float(proto["gpu_budget"]["est_hours_qfes_span_xclip"])

    tasks: list[dict[str, Any]] = []
    core_matrix: list[dict[str, Any]] = []
    reserve_matrix: list[dict[str, Any]] = []
    rk = 10

    def nrk() -> int:
        nonlocal rk
        v = rk
        rk += 10
        return v

    # =========================================================================
    # STAGE 0: Scientific Preflight & Fixed 6-Scale Nested Retrieval / Rerank
    # =========================================================================
    tasks.append(_mk_task("stage0__scientific_preflight", "STAGE0", 0, nrk(), "preflight", [], 0.25, 0.10, "M0_PREFLIGHT", {"mode": "server"}))
    tasks.append(_mk_task("prep__retrieval_chain_a_6scales", "PREP", 0, nrk(), "prep_retrieval", ["stage0__scientific_preflight"], h_ret, 0.15, "M0_PREFLIGHT", {"chain_id": "chain_a", "scales": list(VIDEOUFO_SCALES_ALL), "strict_manifest_clip_filter": True}))
    tasks.append(_mk_task("prep__rerank_chain_a_6scales", "PREP", 0, nrk(), "prep_rerank", ["prep__retrieval_chain_a_6scales"], 0.0, 1.50, "M0_PREFLIGHT", {"scales": list(VIDEOUFO_SCALES_ALL), "rankings": ["original", "d", "cf"]}))
    tasks.append(_mk_task("prep__rerank_msrvtt_orig_d_cf", "PREP", 1, nrk(), "prep_rerank", ["stage0__scientific_preflight"], 0.0, 0.20, "M0_PREFLIGHT", {"database": "msrvtt_orig", "rankings": ["d", "cf"], "forbid_fabricate_from_top7": True}, scientific_gate="SP05_MSRVTT_RAW_TOP20_PROVENANCE"))

    # =========================================================================
    # PRIORITY 0 — P0: Advisor Strict Original Scaling (28 total: 8 reused + 20 new)
    # Order: ALL k=7 FIRST -> k=5 -> k=3 -> k=1
    # =========================================================================
    p0_k7_ids, p0_all_ids = [], []
    for k in (7, 5, 3, 1):
        for db in DATABASES_ALL:
            tid = f"p0__{db}__original__k{k}"
            reused = (db, "original", k) in REUSED_BASELINE_TASK_MAP
            ri = reuse_map.get(tid)
            skip = bool(reused and ri and ri.get("eligible_for_skip_validated"))
            deps = ["stage0__scientific_preflight"] if reused else ["prep__rerank_chain_a_6scales"]
            c = {"phase": "P0", "database": db, "ranking": "original", "k": k, "config_id": INFERENCE_CONFIG_ID_FAITHFUL}
            ms = "M1_P0_K7_CURVE" if k == 7 else "M2_P0_COMPLETE_28"
            tasks.append(_mk_task(tid, "P0", 0, nrk(), "eval_2990", deps, 0.0 if skip else h_txt, 0.02 if skip else 0.05, ms, c, n_eval_samples=0 if skip else 2990, initial_state=STATE_SKIPPED_VALIDATED if skip else STATE_PENDING, reuse_info=ri if skip else None))
            core_matrix.append({"task_id": tid, "reused": skip, **c})
            p0_all_ids.append(tid)
            if k == 7:
                p0_k7_ids.append(tid)

    tasks.append(_mk_task("milestone__M1_P0_K7_CURVE", "DELIVERY", 0, nrk(), "milestone_delivery", p0_k7_ids, 0.0, 0.10, "M1_P0_K7_CURVE", {"stage": "M1_P0_K7_CURVE"}))
    tasks.append(_mk_task("milestone__M2_P0_COMPLETE_28", "DELIVERY", 0, nrk(), "milestone_delivery", p0_all_ids, 0.0, 0.15, "M2_P0_COMPLETE_28", {"stage": "M2_P0_COMPLETE_28"}))

    # =========================================================================
    # PRIORITY 1 — P1: Core CF/D Controls (16) + k=0 Control (1) = 17 new runs
    # =========================================================================
    p1_ids = []
    k0_tid = "p1__zero_text__none__k0"
    k0_c = {"phase": "P1", "database": "none", "ranking": "none", "k": 0, "config_id": INFERENCE_CONFIG_ID_FAITHFUL, "prompt": "prompt_evcap_msrvtt_k0_notext.txt"}
    tasks.append(_mk_task(k0_tid, "P1", 1, nrk(), "eval_2990", ["stage0__scientific_preflight"], h_txt, 0.05, "M3_P1_CORE_RANKING", k0_c, scientific_gate="SP06_K0_PROMPT_INTERFACE_AST_CHECK", n_eval_samples=2990))
    core_matrix.append({"task_id": k0_tid, "reused": False, **k0_c})
    p1_ids.append(k0_tid)

    for db, deps in [("videoufo_full", ["prep__rerank_chain_a_6scales"]), ("msrvtt_orig", ["prep__rerank_msrvtt_orig_d_cf"])]:
        for ranking in ("d", "cf"):
            for k in (7, 5, 3, 1):
                tid = f"p1__{db}__{ranking}__k{k}"
                c = {"phase": "P1", "database": db, "ranking": ranking, "k": k, "config_id": INFERENCE_CONFIG_ID_FAITHFUL}
                tasks.append(_mk_task(tid, "P1", 1, nrk(), "eval_2990", deps, h_txt, 0.05, "M3_P1_CORE_RANKING", c, n_eval_samples=2990))
                core_matrix.append({"task_id": tid, "reused": False, **c})
                p1_ids.append(tid)

    tasks.append(_mk_task("milestone__M3_P1_CORE_RANKING", "DELIVERY", 1, nrk(), "milestone_delivery", p1_ids, 0.0, 0.15, "M3_P1_CORE_RANKING", {"stage": "M3_P1_CORE_RANKING"}))

    # =========================================================================
    # PRIORITY 1 — P2: QFES dev300 Finite Gate + 24 Core Ablations
    # =========================================================================
    tasks.append(_mk_task("p2__dev300_qfes_gate_and_freeze", "P2", 1, nrk(), "dev300_qfes_gate", ["prep__rerank_chain_a_6scales"], round(h_span + 12 * h_dev, 2), 0.50, "M4_P2_QFES_FREEZE", {"grid": qfes_cfg["finite_dev300_grid"], "forbid_test2690": True}, depends_on_qfes_base_gate=True, scientific_gate="SP07_P2_DEV300_XCLIP_SIGNAL_AND_4TIER_GATES"))
    tasks.append(_mk_task("prep__p2_formal_qfes_assets", "P2", 1, nrk(), "prep_p2_assets", ["p2__dev300_qfes_gate_and_freeze"], round(2 * h_span, 2), 0.70, "M4_P2_QFES_FREEZE", {"databases": ["msrvtt_orig", "videoufo_full"], "budgets": [5, 7], "methods": list(P2_METHODS)}, depends_on_qfes_base_gate=True))
    tasks.append(_mk_task("milestone__M4_P2_QFES_FREEZE", "DELIVERY", 1, nrk(), "milestone_delivery", ["prep__p2_formal_qfes_assets"], 0.0, 0.10, "M4_P2_QFES_FREEZE", {"stage": "M4_P2_QFES_FREEZE"}, depends_on_qfes_base_gate=True))

    p2_ids = []
    for db in ("videoufo_full", "msrvtt_orig"):
        for k in (7, 5):
            for method in P2_METHODS:
                tid = f"p2__{db}__{method}__k{k}"
                c = {"phase": "P2", "database": db, "ranking": "original", "filter_method": method, "k": k, "config_id": INFERENCE_CONFIG_ID_FAITHFUL}
                tasks.append(_mk_task(tid, "P2", 1, nrk(), "eval_2990", ["prep__p2_formal_qfes_assets"], h_txt, 0.05, "M5_P2_QFES_CORE_24", c, depends_on_qfes_base_gate=True, n_eval_samples=2990))
                core_matrix.append({"task_id": tid, "reused": False, **c})
                p2_ids.append(tid)

    tasks.append(_mk_task("milestone__M5_P2_QFES_CORE_24", "DELIVERY", 1, nrk(), "milestone_delivery", p2_ids, 0.0, 0.20, "M5_P2_QFES_CORE_24", {"stage": "M5_P2_QFES_CORE_24"}, depends_on_qfes_base_gate=True))

    # =========================================================================
    # PRIORITY 2 — P3 (QFES Cross-Scale 16), P5 (Adaptive Budget 15), P6 (Fusion 12)
    # =========================================================================
    tasks.append(_mk_task("gate__qfes_extension_authorized", "P3", 2, nrk(), "qfes_extension_gate", ["p2__dev300_qfes_gate_and_freeze"], 0.0, 0.02, "M6_P3_QFES_SCALES", {"requires": "gate_4_extension_authorized"}, depends_on_qfes_gate=True, scientific_gate="QFES_GATE_4_EXTENSION"))
    tasks.append(_mk_task("prep__p3_cross_scale_qfes_assets", "P3", 2, nrk(), "prep_p2_assets", ["gate__qfes_extension_authorized", "prep__rerank_chain_a_6scales"], round(2 * h_span, 2), 0.80, "M6_P3_QFES_SCALES", {"databases": ["videoufo_10k", "videoufo_100k", "videoufo_250k", "videoufo_500k"], "budgets": [5, 7], "methods": ["f5_qfes_joint", "f2a_random_span_seedA"]}, depends_on_qfes_gate=True))

    p3_ids = []
    for scale in ("10k", "100k", "250k", "500k"):
        db = f"videoufo_{scale}"
        for k in (7, 5):
            for method in ("f5_qfes_joint", "f2a_random_span_seedA"):
                tid = f"p3__{db}__{method}__k{k}"
                c = {"phase": "P3", "database": db, "ranking": "original", "filter_method": method, "k": k, "config_id": INFERENCE_CONFIG_ID_FAITHFUL}
                tasks.append(_mk_task(tid, "P3", 2, nrk(), "eval_2990", ["prep__p3_cross_scale_qfes_assets"], h_txt, 0.05, "M6_P3_QFES_SCALES", c, depends_on_qfes_gate=True, n_eval_samples=2990))
                core_matrix.append({"task_id": tid, "reused": False, **c})
                p3_ids.append(tid)
    tasks.append(_mk_task("milestone__M6_P3_QFES_SCALES", "DELIVERY", 2, nrk(), "milestone_delivery", p3_ids, 0.0, 0.15, "M6_P3_QFES_SCALES", {"stage": "M6_P3_QFES_SCALES"}, depends_on_qfes_gate=True))

    # P5: Adaptive Evidence Budget (15 runs across MSR-VTT, 100K, FULL x 5 policies)
    # Non-A3 policies (hist_simgap, A1, A2, fixed_ctrl) do NOT depend on QFES Gates 1-3; only A3 uses QFES span utility!
    tasks.append(_mk_task("p5__dev300_adaptive_calibrate_and_prep", "P5", 2, nrk(), "prep_p5_adaptive", ["prep__rerank_chain_a_6scales"], round(8 * h_dev, 2), 0.50, "M7_P5_ADAPTIVE_15", {"databases": list(adp_cfg["formal_databases"]), "policies": list(P5_POLICIES)}, is_extended_pool=True))
    p5_ids = []
    for db in adp_cfg["formal_databases"]:
        for pol in P5_POLICIES:
            tid = f"p5__{db}__{pol}"
            is_a3 = pol == "a3_joint_qfes_adaptive"
            if is_a3:
                # Fixes F01 (P1): videoufo_100k A3 utility JSON is produced by prep__p3_cross_scale_qfes_assets!
                util_producer = "prep__p3_cross_scale_qfes_assets" if db == "videoufo_100k" else "prep__p2_formal_qfes_assets"
                p5_deps = ["p5__dev300_adaptive_calibrate_and_prep", util_producer]
            else:
                p5_deps = ["p5__dev300_adaptive_calibrate_and_prep"]
            c = {"phase": "P5", "database": db, "adaptive_policy": pol, "k": 7, "config_id": INFERENCE_CONFIG_ID_FAITHFUL}
            tasks.append(_mk_task(tid, "P5", 2, nrk(), "eval_2990", p5_deps, h_txt, 0.05, "M7_P5_ADAPTIVE_15", c, is_extended_pool=True, depends_on_qfes_base_gate=is_a3, n_eval_samples=2990))
            reserve_matrix.append({"task_id": tid, "pool": "EXTENDED_P5_ADAPTIVE", **c})
            p5_ids.append(tid)
    tasks.append(_mk_task("milestone__M7_P5_ADAPTIVE_15", "DELIVERY", 2, nrk(), "milestone_delivery", p5_ids, 0.0, 0.15, "M7_P5_ADAPTIVE_15", {"stage": "M7_P5_ADAPTIVE_15"}, is_extended_pool=True))

    # P6: Full Visual+Text Fusion Migration (12 runs with DecoupledFusionAdapter)
    tasks.append(_mk_task("gate__p6_fusion_decoupled_invariance", "P6", 2, nrk(), "fusion_gate", ["gate__qfes_extension_authorized", "prep__p2_formal_qfes_assets"], 0.15, 0.05, "M8_P6_FUSION_12", {"check": "SP08_P6_FUSION_DECOUPLED_VISUAL_INVARIANCE"}, is_extended_pool=True, depends_on_qfes_gate=True, scientific_gate="SP08_P6_FUSION_DECOUPLED_VISUAL_INVARIANCE"))
    p6_ids = []
    for db in xmod_cfg["p6_fusion_migration"]["databases"]:
        for k in (7, 5):
            for method in xmod_cfg["p6_fusion_migration"]["methods"]:
                tid = f"p6__{db}__{method}__k{k}"
                c = {"phase": "P6", "database": db, "filter_method": method, "k": k, "config_id": INFERENCE_CONFIG_ID_FUSION_DECOUPLED, "decoupled_visual_branch": True}
                tasks.append(_mk_task(tid, "P6", 2, nrk(), "eval_fusion_2990", ["gate__p6_fusion_decoupled_invariance"], h_fus, 0.05, "M8_P6_FUSION_12", c, is_extended_pool=True, depends_on_qfes_gate=True, n_eval_samples=2990))
                reserve_matrix.append({"task_id": tid, "pool": "EXTENDED_P6_FUSION", **c})
                p6_ids.append(tid)
    tasks.append(_mk_task("milestone__M8_P6_FUSION_12", "DELIVERY", 2, nrk(), "milestone_delivery", p6_ids, 0.0, 0.15, "M8_P6_FUSION_12", {"stage": "M8_P6_FUSION_12"}, is_extended_pool=True, depends_on_qfes_gate=True))

    # =========================================================================
    # PRIORITY 3 — P4-A (Core Independent Chains 12), P7 (MSVD 14), P9 (VidHalluc 6)
    # =========================================================================
    p4a_ids = []
    for chain in nest_cfg["p4a_core_chains"]:
        cid = chain["chain_id"]
        pt = f"prep__p4a__{cid}_manifests_retrieval_rerank"
        tasks.append(_mk_task(pt, "P4A", 3, nrk(), "prep_nested_chain", ["stage0__scientific_preflight"], h_ret, 0.90, "M9_P4A_INDEP_12", {"chain_id": cid, "chain_seed": chain["chain_seed"], "scales": list(nest_cfg["scale_names"])}))
        for sc in nest_cfg["scale_names"]:
            for k in (7, 5):
                tid = f"p4a__{cid}_videoufo_{sc}__original__k{k}"
                c = {"phase": "P4A", "chain_id": cid, "database": f"videoufo_{sc}", "ranking": "original", "k": k, "config_id": INFERENCE_CONFIG_ID_FAITHFUL}
                tasks.append(_mk_task(tid, "P4A", 3, nrk(), "eval_2990", [pt], h_txt, 0.05, "M9_P4A_INDEP_12", c, n_eval_samples=2990))
                core_matrix.append({"task_id": tid, "reused": False, **c})
                p4a_ids.append(tid)
    tasks.append(_mk_task("milestone__M9_P4A_INDEP_12", "DELIVERY", 3, nrk(), "milestone_delivery", p4a_ids, 0.0, 0.15, "M9_P4A_INDEP_12", {"stage": "M9_P4A_INDEP_12"}))

    # P7: MSVD Cross-Dataset Validation (authentic top3 anchor + zero-tuning QFES transfer = 14 runs)
    tasks.append(_mk_task("gate__p7_msvd_authentic_assets", "P7", 3, nrk(), "msvd_gate", ["stage0__scientific_preflight", "prep__p2_formal_qfes_assets"], 0.10, 0.15, "M10_P7_MSVD_14", {"trained_budget_anchor": 3, "forbid_msrvtt_ckpt": True}, is_extended_pool=True, scientific_gate="SP09_P7_MSVD_AUTHENTIC_ASSET_GATE"))
    p7_ids = []
    for db in xmod_cfg["p7_msvd_cross_dataset"]["databases"]:
        for k in (3, 1, 5):
            tid = f"p7__{db}__original__k{k}"
            c = {"phase": "P7", "dataset": "msvd", "database": db, "filter_method": "original", "k": k, "config_id": INFERENCE_CONFIG_ID_MSVD_DECOUPLED}
            tasks.append(_mk_task(tid, "P7", 3, nrk(), "eval_msvd_670", ["gate__p7_msvd_authentic_assets"], h_msvd, 0.04, "M10_P7_MSVD_14", c, is_extended_pool=True, n_eval_samples=670))
            reserve_matrix.append({"task_id": tid, "pool": "EXTENDED_P7_MSVD", **c})
            p7_ids.append(tid)
        for k in (3, 5):
            for m in ("f5_qfes_joint", "f2a_random_span_seedA"):
                tid = f"p7__{db}__{m}__k{k}"
                is_qfes_m = m == "f5_qfes_joint"
                c = {"phase": "P7", "dataset": "msvd", "database": db, "filter_method": m, "k": k, "config_id": INFERENCE_CONFIG_ID_MSVD_DECOUPLED, "zero_tuning_transfer": True}
                tasks.append(_mk_task(tid, "P7", 3, nrk(), "eval_msvd_670", ["gate__p7_msvd_authentic_assets"], h_msvd, 0.04, "M10_P7_MSVD_14", c, is_extended_pool=True, depends_on_qfes_base_gate=is_qfes_m, n_eval_samples=670))
                reserve_matrix.append({"task_id": tid, "pool": "EXTENDED_P7_MSVD", **c})
                p7_ids.append(tid)
    tasks.append(_mk_task("milestone__M10_P7_MSVD_14", "DELIVERY", 3, nrk(), "milestone_delivery", p7_ids, 0.0, 0.15, "M10_P7_MSVD_14", {"stage": "M10_P7_MSVD_14"}, is_extended_pool=True))

    # P9: Independent Ground-Truth Factuality (VidHalluc shared600: 2 models x 3 filtered arms = 6 runs)
    # Fixes G13 (P1): align n_conditions (2: {arm}_NEU, {arm}_NEG) and n_eval_samples (1200 = 2 x 600)
    # strictly with `build_vidhalluc_runner_command` and `export_p9_arms_to_v3_clean_jsonl`.
    # Fixes G14 (P1): include `p5__dev300_adaptive_calibrate_and_prep` in P9 gate dependencies when A3 is requested.
    tasks.append(_mk_task("gate__p9_vidhalluc_assets_and_manifest", "P9", 3, nrk(), "vidhalluc_gate", ["stage0__scientific_preflight", "prep__p2_formal_qfes_assets", "p5__dev300_adaptive_calibrate_and_prep"], 0.10, 0.25, "M11_P9_VIDHALLUC_6", {"models": list(xmod_cfg["p9_vidhalluc_factuality"]["representative_models"])}, is_extended_pool=True, scientific_gate="SP10_P9_VIDHALLUC_SHARED600_ASSET_GATE"))
    p9_ids = []
    for mk in xmod_cfg["p9_vidhalluc_factuality"]["representative_models"]:
        for arm in xmod_cfg["p9_vidhalluc_factuality"]["new_evidence_arms"]:
            tid = f"p9__vidhalluc__{mk}__{arm}"
            needs_qfes = arm in {"f5_qfes_span", "a3_joint_adaptive"}
            exp_conds = [f"{arm}_NEU", f"{arm}_NEG"]
            c = {"phase": "P9", "dataset": "vidhalluc_shared600", "model_key": mk, "evidence_arm": arm, "n_conditions": len(exp_conds), "expected_conditions": exp_conds}
            tasks.append(_mk_task(tid, "P9", 3, nrk(), "eval_vidhalluc", ["gate__p9_vidhalluc_assets_and_manifest"], h_vh, 0.05, "M11_P9_VIDHALLUC_6", c, is_extended_pool=True, depends_on_qfes_base_gate=needs_qfes, n_eval_samples=600 * len(exp_conds)))
            reserve_matrix.append({"task_id": tid, "pool": "EXTENDED_P9_VIDHALLUC", **c})
            p9_ids.append(tid)
    tasks.append(_mk_task("milestone__M11_P9_VIDHALLUC_6", "DELIVERY", 3, nrk(), "milestone_delivery", p9_ids, 0.0, 0.15, "M11_P9_VIDHALLUC_6", {"stage": "M11_P9_VIDHALLUC_6"}, is_extended_pool=True))

    # =========================================================================
    # PRIORITY 4 — Independent Extended / Reserve Pool (P10 [40], P4-B [12], P8-A [12], P8-B [8])
    # ALL 72 runs below are 100% QFES-gate-INDEPENDENT!
    # =========================================================================
    # P10: Remaining 5 scales x (D, CF) x (1,3,5,7) = 40 runs
    p10_ids = []
    for sc in ("500k", "250k", "100k", "50k", "10k"):
        db = f"videoufo_{sc}"
        for ranking in ("d", "cf"):
            for k in (7, 5, 3, 1):
                tid = f"p10__{db}__{ranking}__k{k}"
                c = {"phase": "P10", "database": db, "ranking": ranking, "k": k, "config_id": INFERENCE_CONFIG_ID_FAITHFUL}
                tasks.append(_mk_task(tid, "P10", 4, nrk(), "eval_2990", ["prep__rerank_chain_a_6scales"], h_txt, 0.05, "M12_P10_CFD_40", c, is_extended_pool=True, n_eval_samples=2990))
                reserve_matrix.append({"task_id": tid, "pool": "RESERVE_P10_CFD_40", **c})
                p10_ids.append(tid)
    tasks.append(_mk_task("milestone__M12_P10_CFD_40", "DELIVERY", 4, nrk(), "milestone_delivery", p10_ids, 0.0, 0.20, "M12_P10_CFD_40", {"stage": "M12_P10_CFD_40"}, is_extended_pool=True))

    # P4-B: Extended Independent Nested Chains (Chain D, Chain E = 12 runs)
    p4b_ids = []
    for chain in nest_cfg["p4b_extended_chains"]:
        cid = chain["chain_id"]
        pt = f"prep__p4b__{cid}_manifests_retrieval_rerank"
        tasks.append(_mk_task(pt, "P4B", 4, nrk(), "prep_nested_chain", ["stage0__scientific_preflight"], h_ret, 0.90, "M13_P4B_INDEP_12", {"chain_id": cid, "chain_seed": chain["chain_seed"], "scales": list(nest_cfg["scale_names"])}, is_extended_pool=True))
        for sc in nest_cfg["scale_names"]:
            for k in (7, 5):
                tid = f"p4b__{cid}_videoufo_{sc}__original__k{k}"
                c = {"phase": "P4B", "chain_id": cid, "database": f"videoufo_{sc}", "ranking": "original", "k": k, "config_id": INFERENCE_CONFIG_ID_FAITHFUL}
                tasks.append(_mk_task(tid, "P4B", 4, nrk(), "eval_2990", [pt], h_txt, 0.05, "M13_P4B_INDEP_12", c, is_extended_pool=True, n_eval_samples=2990))
                reserve_matrix.append({"task_id": tid, "pool": "RESERVE_P4B_INDEP_12", **c})
                p4b_ids.append(tid)
    tasks.append(_mk_task("milestone__M13_P4B_INDEP_12", "DELIVERY", 4, nrk(), "milestone_delivery", p4b_ids, 0.0, 0.15, "M13_P4B_INDEP_12", {"stage": "M13_P4B_INDEP_12"}, is_extended_pool=True))

    # P8-A: Relevance x Redundancy Control (12 runs; ONLY qfes_matched_low_red depends on QFES base gate!)
    tasks.append(_mk_task("prep__p8a_relevance_redundancy_packs", "P8A", 4, nrk(), "prep_p8a", ["prep__retrieval_chain_a_6scales"], 0.0, 0.60, "M14_P8_MECHANISM_20", {"databases": list(xmod_cfg["p8_relevance_consensus_control"]["p8a_databases"]), "budgets": [5, 7], "arms": list(xmod_cfg["p8_relevance_consensus_control"]["p8a_arms"])}, is_extended_pool=True))
    p8_ids = []
    for db in xmod_cfg["p8_relevance_consensus_control"]["p8a_databases"]:
        for k in (7, 5):
            for arm in xmod_cfg["p8_relevance_consensus_control"]["p8a_arms"]:
                tid = f"p8a__{db}__{arm}__k{k}"
                is_qfes_arm = arm == "qfes_matched_low_red"
                p8a_deps = ["prep__p8a_relevance_redundancy_packs", "prep__p2_formal_qfes_assets"] if is_qfes_arm else ["prep__p8a_relevance_redundancy_packs"]
                c = {"phase": "P8A", "database": db, "control_arm": arm, "k": k, "config_id": INFERENCE_CONFIG_ID_FAITHFUL}
                tasks.append(_mk_task(tid, "P8A", 4, nrk(), "eval_2990", p8a_deps, h_txt, 0.05, "M14_P8_MECHANISM_20", c, is_extended_pool=True, depends_on_qfes_base_gate=is_qfes_arm, n_eval_samples=2990))
                reserve_matrix.append({"task_id": tid, "pool": "RESERVE_P8A_REL_RED_12", **c})
                p8_ids.append(tid)

    # P8-B: 4-State Query Relevance x Cross-Caption Consensus Conflict (8 runs)
    tasks.append(_mk_task("prep__p8b_four_state_conflict_packs", "P8B", 4, nrk(), "prep_p8b", ["prep__retrieval_chain_a_6scales"], 0.0, 0.40, "M14_P8_MECHANISM_20", {"databases": list(xmod_cfg["p8_relevance_consensus_control"]["p8b_databases"]), "k": 5, "states": list(xmod_cfg["p8_relevance_consensus_control"]["p8b_states"])}, is_extended_pool=True))
    for db in xmod_cfg["p8_relevance_consensus_control"]["p8b_databases"]:
        for st in xmod_cfg["p8_relevance_consensus_control"]["p8b_states"]:
            tid = f"p8b__{db}__{st}__k5"
            c = {"phase": "P8B", "database": db, "conflict_state": st, "k": 5, "config_id": INFERENCE_CONFIG_ID_FAITHFUL}
            tasks.append(_mk_task(tid, "P8B", 4, nrk(), "eval_2990", ["prep__p8b_four_state_conflict_packs"], h_txt, 0.05, "M14_P8_MECHANISM_20", c, is_extended_pool=True, n_eval_samples=2990))
            reserve_matrix.append({"task_id": tid, "pool": "RESERVE_P8B_CONFLICT_8", **c})
            p8_ids.append(tid)

    tasks.append(_mk_task("milestone__M14_P8_MECHANISM_20", "DELIVERY", 4, nrk(), "milestone_delivery", p8_ids, 0.0, 0.20, "M14_P8_MECHANISM_20", {"stage": "M14_P8_MECHANISM_20"}, is_extended_pool=True))

    # Final Terminal Synthesis (runs even if some extended branches were scientifically blocked!)
    tasks.append(_mk_task("final__v3_unified_report_and_delivery", "FINAL", 4, nrk(), "final_report", ["milestone__M2_P0_COMPLETE_28"], 0.0, 0.50, "M15_TERMINAL_SUMMARY", {"generate_all_figures": True, "generate_final_summary": True}, is_extended_pool=True))

    # Capacity estimate & statistical protocol docs
    budget_doc = estimate_gpu_capacity(tasks, unit_textonly_h=h_txt)

    stat_protocol = {
        "schema": "uarcap_v3.frozen_statistical_protocol.v1",
        "protocol_version": PROTOCOL_VERSION,
        "generated_utc": utc_now_iso(),
        "primary_metric": "CIDEr (x100)",
        "secondary_metrics": ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L", "SPICE"],
        "aggregation_policy": {
            "per_sample_cluster_bootstrap_metrics": ["CIDEr_per_sample", "ROUGE_L", "METEOR"],
            "corpus_level_cluster_resampled_metrics": ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "CIDEr_corpus_idf"],
            "note": "Corpus-level metrics such as BLEU-1..4 and corpus-IDF CIDEr are NEVER erroneously treated as independent per-sample averages; cluster resampling recomputes corpus-level aggregates on each cluster bootstrap draw.",
        },
        "random_seed_pooling_rule": (
            "F2-A and F2-B random deletion seeds are reported individually AND averaged per query BEFORE paired inference "
            "(never stacked as 2N independent video samples)."
        ),
        "multiple_testing": "Holm-Bonferroni strictly separated between Confirmatory Family and Exploratory Family (A-K).",
        "interaction_discipline": (
            "All interactions (Database x Budget, Ranking x Budget) are tested directly via paired difference-in-differences "
            "(A-B)-(C-D). Never infer a significant difference between two effects merely because one is significant and the other is not."
        ),
        "confirmatory_family": [
            {"id": "CONF_1_FULL_VS_ORIG_K7", "desc": "FULL vs MSR-VTT Original at k=7 (Original reranking)"},
            {"id": "CONF_2_DB_X_K5_TO_K7", "desc": "(FULL_k7 - FULL_k5) - (ORIG_k7 - ORIG_k5)"},
            {"id": "CONF_3_RANK_X_K1_TO_K7", "desc": "Original vs D and Original vs CF interaction on k=1 -> k=7"},
            {"id": "CONF_4_QFES_VS_ORIGINAL", "desc": "QFES (F5) vs Original full captions (FULL & ORIG, k=5,7)"},
            {"id": "CONF_5_QFES_VS_RANDOM_POOLED", "desc": "QFES (F5) vs pooled F2-A/F2-B matched-budget random span deletion"},
            {"id": "CONF_6_QFES_VS_F1_WHOLE_BUDGET", "desc": "QFES (F5) vs F1 whole-caption token-budget control"},
            {"id": "CONF_7_QFES_VS_SINGLE_SIGNAL_F3_F4", "desc": "QFES (F5) vs F3 (consensus-only) and F4 (visual-only)"},
            {"id": "CONF_8_ADAPTIVE_A3_VS_BEST_FIXED", "desc": "Adaptive A3 vs dev300-selected strongest fixed budget baseline"},
        ],
        "non_factuality_disclaimer": "CIDEr, BLEU, METEOR, ROUGE-L, SPICE, and surface lexical adoption are NOT factual correctness.",
    }

    matrix_doc = {
        "schema": "uarcap_v3.frozen_experiment_matrix.v1",
        "protocol_version": PROTOCOL_VERSION,
        "generated_utc": utc_now_iso(),
        "counts": {
            "core_pool_new_gpu_runs": sum(1 for x in core_matrix if not x.get("reused")),
            "core_pool_reused_verified": sum(1 for x in core_matrix if x.get("reused")),
            "extended_and_reserve_gpu_runs": len(reserve_matrix),
            "total_formal_gpu_runs_new": sum(1 for x in core_matrix if not x.get("reused")) + len(reserve_matrix),
            "total_formal_configs_including_reused": len(core_matrix) + len(reserve_matrix),
        },
        "core_entries": core_matrix,
        "extended_entries_summary": {
            pool: sum(1 for x in reserve_matrix if x["pool"] == pool)
            for pool in sorted({x["pool"] for x in reserve_matrix})
        },
    }

    reserve_doc = {
        "schema": "uarcap_v3.frozen_reserve_tasks.v1",
        "protocol_version": PROTOCOL_VERSION,
        "generated_utc": utc_now_iso(),
        "n_extended_and_reserve_runs": len(reserve_matrix),
        "entries": reserve_matrix,
    }

    dag_doc = {
        "schema": "uarcap_v3.task_dag.v1",
        "protocol_version": PROTOCOL_VERSION,
        "generated_utc": utc_now_iso(),
        "dag_status": "INITIALIZED",
        "n_tasks_total": len(tasks),
        "n_core_tasks": sum(1 for t in tasks if not t["is_extended_pool"]),
        "n_extended_tasks": sum(1 for t in tasks if t["is_extended_pool"]),
        "tasks": tasks,
    }

    return {
        "ASSET_REUSE_MANIFEST.json": reuse_man,
        "FROZEN_EXPERIMENT_MATRIX.json": matrix_doc,
        "FROZEN_RESERVE_TASKS.json": reserve_doc,
        "FROZEN_STATISTICAL_PROTOCOL.json": stat_protocol,
        "TASK_DAG.json": dag_doc,
        "GPU_BUDGET_ESTIMATE.json": budget_doc,
    }


def write_all_v3_frozen_artifacts(
    out_dir: str | Path,
    repo_root: str | Path = REPO_ROOT,
    configs_dir: str | Path = CONFIGS_DIR,
) -> dict[str, dict[str, Any]]:
    out = Path(out_dir)
    docs = build_v3_frozen_artifacts(repo_root=repo_root, configs_dir=configs_dir)
    for fname, payload in docs.items():
        atomic_write_json(out / fname, payload)
    return docs
