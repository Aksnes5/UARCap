"""Deterministic builder for FROZEN_EXPERIMENT_MATRIX.json, TASK_DAG.json, and GPU_BUDGET_ESTIMATE.json."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .asset_reuse import build_asset_reuse_manifest
from .atomic_io import atomic_write_json, load_json, sha256_json, utc_now_iso
from .constants import (
    BUDGETS_ALL,
    CONFIGS_DIR,
    DATABASES_ALL,
    INFERENCE_CONFIG_ID_FAITHFUL,
    P2_BUDGETS,
    P2_DATABASES,
    P2_METHODS,
    P3_BUDGETS,
    P3_RANKINGS,
    P3_SCALES,
    PROTOCOL_VERSION,
    REPO_ROOT,
    REUSED_BASELINE_TASK_MAP,
    STATE_PENDING,
    STATE_SKIPPED_VALIDATED,
    VIDEOUFO_SCALES_ALL,
)


def _make_task(
    task_id: str,
    phase: str,
    task_type: str,
    priority: int,
    depends_on: list[str],
    est_gpu_hours: float,
    est_cpu_hours: float,
    milestone_stage: str,
    config_payload: dict[str, Any],
    is_reserve: bool = False,
    reserve_tier: str | None = None,
    initial_state: str = STATE_PENDING,
    reuse_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "phase": phase,
        "task_type": task_type,  # preflight | prep_retrieval | prep_rerank | prep_p2 | prep_p3 | dev300_pilot | eval_2990 | stats_diag | milestone_delivery
        "priority": priority,
        "depends_on": list(depends_on),
        "state": initial_state,
        "is_reserve": is_reserve,
        "reserve_tier": reserve_tier,
        "milestone_stage": milestone_stage,
        "est_gpu_hours": round(est_gpu_hours, 4),
        "est_cpu_hours": round(est_cpu_hours, 4),
        "actual_gpu_hours": 0.0,
        "actual_cpu_hours": 0.0,
        "attempts": 0,
        "max_retries": 2,
        "config": config_payload,
        "config_sha256": sha256_json(config_payload),
        "input_sha256": None,
        "model_sha256": None,
        "output_validation_result": reuse_info if reuse_info else None,
        "failure_reason": None,
        "blocked_reason": None,
        "started_utc": None,
        "finished_utc": None,
    }


def build_frozen_matrix_and_dag(
    repo_root: str | Path = REPO_ROOT,
    configs_dir: str | Path = CONFIGS_DIR,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build FROZEN_EXPERIMENT_MATRIX, TASK_DAG, and GPU_BUDGET_ESTIMATE deterministically."""
    cfg_dir = Path(configs_dir)
    proto = load_json(cfg_dir / "protocol_config.json")
    p2_cfg = load_json(cfg_dir / "p2_filter_frozen_config.json")
    p3_cfg = load_json(cfg_dir / "p3_nested_chains_config.json")
    sp = load_json(cfg_dir / "server_paths.json")
    reuse_manifest = build_asset_reuse_manifest(repo_root=repo_root, server_paths_config=sp)
    reuse_by_key = {r["task_key"]: r for r in reuse_manifest["reusable_completed_predictions"]}

    est_eval_h = float(proto["gpu_budget"]["est_hours_per_2990_eval"])
    est_dev300_h = float(proto["gpu_budget"]["est_hours_per_dev300_eval"])
    est_ret_h = float(proto["gpu_budget"]["est_hours_per_retrieval_pass_6scales"])
    est_p2_span_h = float(proto["gpu_budget"]["est_hours_per_p2_span_xclip_pass"])

    tasks: list[dict[str, Any]] = []
    matrix_entries: list[dict[str, Any]] = []
    prio = 10

    def next_prio(step: int = 10) -> int:
        nonlocal prio
        cur = prio
        prio += step
        return cur

    # ------------------------------------------------------------------
    # Stage 0: Scientific Preflight & Fixed 6-Scale Retrieval / Rerank Prep
    # ------------------------------------------------------------------
    tasks.append(
        _make_task(
            task_id="stage0__scientific_preflight",
            phase="STAGE0",
            task_type="preflight",
            priority=next_prio(),
            depends_on=[],
            est_gpu_hours=0.20,
            est_cpu_hours=0.10,
            milestone_stage="M0_PREFLIGHT_AND_REUSE",
            config_payload={"mode": "server", "run_evalmode_probe": True, "run_shard_invariance_gate": True},
        )
    )
    tasks.append(
        _make_task(
            task_id="prep__retrieval_main_6scales_fixed",
            phase="PREP",
            task_type="prep_retrieval",
            priority=next_prio(),
            depends_on=["stage0__scientific_preflight"],
            est_gpu_hours=est_ret_h,
            est_cpu_hours=0.10,
            milestone_stage="M0_PREFLIGHT_AND_REUSE",
            config_payload={"chain_id": "chain_a_canonical", "scales": list(VIDEOUFO_SCALES_ALL), "strict_manifest_filter": True},
        )
    )
    tasks.append(
        _make_task(
            task_id="prep__rerank_main_external_6scales",
            phase="PREP",
            task_type="prep_rerank",
            priority=next_prio(),
            depends_on=["prep__retrieval_main_6scales_fixed"],
            est_gpu_hours=0.0,
            est_cpu_hours=1.50,
            milestone_stage="M0_PREFLIGHT_AND_REUSE",
            config_payload={"scales": list(VIDEOUFO_SCALES_ALL), "rankings": ["original", "d", "cf"]},
        )
    )
    tasks.append(
        _make_task(
            task_id="prep__rerank_msrvtt_orig_d_cf",
            phase="PREP",
            task_type="prep_rerank",
            priority=next_prio(),
            depends_on=["stage0__scientific_preflight"],
            est_gpu_hours=0.0,
            est_cpu_hours=0.20,
            milestone_stage="M0_PREFLIGHT_AND_REUSE",
            config_payload={
                "database": "msrvtt_orig",
                "rankings": ["d", "cf"],
                "requires_raw_msrvtt_top20": True,
                "forbid_reconstruct_from_top7": True,
            },
        )
    )

    # ------------------------------------------------------------------
    # P0: Strict Advisor Scaling Matrix (7 DBs x Original x k in {1,3,5,7} = 28)
    # Order: ALL remaining scales k=7 FIRST, then k=5, k=3, k=1.
    # ------------------------------------------------------------------
    p0_k7_ids: list[str] = []
    p0_all_ids: list[str] = []
    for k in (7, 5, 3, 1):
        for db in DATABASES_ALL:
            tid = f"p0__{db}__original__k{k}"
            reused = (db, "original", k) in REUSED_BASELINE_TASK_MAP
            r_info = reuse_by_key.get(tid)
            is_skip = bool(reused and r_info and r_info.get("eligible_for_skip_validated"))
            deps = ["stage0__scientific_preflight"] if reused else ["prep__rerank_main_external_6scales"]
            cfg = {
                "experiment_group": "P0_STRICT_SCALING",
                "database": db,
                "ranking": "original",
                "k": k,
                "chain_id": "msrvtt_orig" if db == "msrvtt_orig" else "chain_a_canonical",
                "inference_config_id": INFERENCE_CONFIG_ID_FAITHFUL,
                "checkpoint": proto["model_contract"]["checkpoint_name"],
                "prompt": proto["model_contract"]["prompt_name"],
            }
            mstage = "M1_P0_K7_CURVE" if k == 7 else "M2_P0_COMPLETE_28"
            tasks.append(
                _make_task(
                    task_id=tid,
                    phase="P0",
                    task_type="eval_2990",
                    priority=next_prio(),
                    depends_on=deps,
                    est_gpu_hours=0.0 if is_skip else est_eval_h,
                    est_cpu_hours=0.02 if is_skip else 0.05,
                    milestone_stage=mstage,
                    config_payload=cfg,
                    initial_state=STATE_SKIPPED_VALIDATED if is_skip else STATE_PENDING,
                    reuse_info=r_info if is_skip else None,
                )
            )
            matrix_entries.append({"task_id": tid, "phase": "P0", "reused_from_baseline": is_skip, **cfg})
            p0_all_ids.append(tid)
            if k == 7:
                p0_k7_ids.append(tid)

    tasks.append(
        _make_task(
            task_id="milestone__M1_P0_K7_CURVE",
            phase="DELIVERY",
            task_type="milestone_delivery",
            priority=next_prio(),
            depends_on=p0_k7_ids,
            est_gpu_hours=0.0,
            est_cpu_hours=0.10,
            milestone_stage="M1_P0_K7_CURVE",
            config_payload={"stage": "M1_P0_K7_CURVE", "description": "Deliver advisor 7-scale k=7 absolute CIDEr curve"},
        )
    )
    tasks.append(
        _make_task(
            task_id="milestone__M2_P0_COMPLETE_28",
            phase="DELIVERY",
            task_type="milestone_delivery",
            priority=next_prio(),
            depends_on=p0_all_ids,
            est_gpu_hours=0.0,
            est_cpu_hours=0.15,
            milestone_stage="M2_P0_COMPLETE_28",
            config_payload={"stage": "M2_P0_COMPLETE_28", "description": "Deliver complete 28-config P0 scaling matrix"},
        )
    )

    # ------------------------------------------------------------------
    # P1: Three-Factor Ranking Control (D and CF across 7 DBs x 4 k = 56) + k=0 control (1)
    # Order (§7): 1. FULL D/CF -> 2. MSR-VTT D/CF -> 3. k=0 -> 4. Remaining 5 external scales D/CF
    # ------------------------------------------------------------------
    p1_tier12_ids: list[str] = []
    p1_all_ids: list[str] = []

    # P1 zero-retrieval text-only control (same checkpoint, external text removed)
    k0_tid = "p1__zero_text__none__k0"
    k0_cfg = {
        "experiment_group": "P1_ZERO_RETRIEVAL_CONTROL",
        "database": "none",
        "ranking": "none",
        "k": 0,
        "chain_id": "none",
        "inference_config_id": INFERENCE_CONFIG_ID_FAITHFUL,
        "checkpoint": proto["model_contract"]["checkpoint_name"],
        "prompt": proto["model_contract"]["prompt_k0_name"],
        "query_video_visual_enabled": True,
        "external_text_removed": True,
    }
    tasks.append(
        _make_task(
            task_id=k0_tid,
            phase="P1",
            task_type="eval_2990",
            priority=next_prio(),
            depends_on=["stage0__scientific_preflight"],
            est_gpu_hours=est_eval_h,
            est_cpu_hours=0.05,
            milestone_stage="M3_P1_FULL_AND_MSRVTT_RANKING",
            config_payload=k0_cfg,
        )
    )
    matrix_entries.append({"task_id": k0_tid, "phase": "P1", "reused_from_baseline": False, **k0_cfg})
    p1_tier12_ids.append(k0_tid)
    p1_all_ids.append(k0_tid)

    p1_db_order = [
        ("videoufo_full", "M3_P1_FULL_AND_MSRVTT_RANKING", ["prep__rerank_main_external_6scales"]),
        ("msrvtt_orig", "M3_P1_FULL_AND_MSRVTT_RANKING", ["prep__rerank_msrvtt_orig_d_cf"]),
        ("videoufo_500k", "M4_P1_COMPLETE_85", ["prep__rerank_main_external_6scales"]),
        ("videoufo_250k", "M4_P1_COMPLETE_85", ["prep__rerank_main_external_6scales"]),
        ("videoufo_100k", "M4_P1_COMPLETE_85", ["prep__rerank_main_external_6scales"]),
        ("videoufo_50k", "M4_P1_COMPLETE_85", ["prep__rerank_main_external_6scales"]),
        ("videoufo_10k", "M4_P1_COMPLETE_85", ["prep__rerank_main_external_6scales"]),
    ]
    for db, mstage, deps in p1_db_order:
        for ranking in ("d", "cf"):
            for k in (7, 5, 3, 1):
                tid = f"p1__{db}__{ranking}__k{k}"
                cfg = {
                    "experiment_group": "P1_THREE_FACTOR_RANKING",
                    "database": db,
                    "ranking": ranking,
                    "k": k,
                    "chain_id": "msrvtt_orig" if db == "msrvtt_orig" else "chain_a_canonical",
                    "inference_config_id": INFERENCE_CONFIG_ID_FAITHFUL,
                    "checkpoint": proto["model_contract"]["checkpoint_name"],
                    "prompt": proto["model_contract"]["prompt_name"],
                }
                tasks.append(
                    _make_task(
                        task_id=tid,
                        phase="P1",
                        task_type="eval_2990",
                        priority=next_prio(),
                        depends_on=deps,
                        est_gpu_hours=est_eval_h,
                        est_cpu_hours=0.05,
                        milestone_stage=mstage,
                        config_payload=cfg,
                    )
                )
                matrix_entries.append({"task_id": tid, "phase": "P1", "reused_from_baseline": False, **cfg})
                p1_all_ids.append(tid)
                if mstage == "M3_P1_FULL_AND_MSRVTT_RANKING":
                    p1_tier12_ids.append(tid)

    tasks.append(
        _make_task(
            task_id="milestone__M3_P1_FULL_AND_MSRVTT_RANKING",
            phase="DELIVERY",
            task_type="milestone_delivery",
            priority=next_prio(),
            depends_on=p1_tier12_ids,
            est_gpu_hours=0.0,
            est_cpu_hours=0.15,
            milestone_stage="M3_P1_FULL_AND_MSRVTT_RANKING",
            config_payload={"stage": "M3_P1_FULL_AND_MSRVTT_RANKING", "description": "Deliver FULL & MSR-VTT D/CF + k=0 results"},
        )
    )
    tasks.append(
        _make_task(
            task_id="milestone__M4_P1_COMPLETE_85",
            phase="DELIVERY",
            task_type="milestone_delivery",
            priority=next_prio(),
            depends_on=p1_all_ids,
            est_gpu_hours=0.0,
            est_cpu_hours=0.20,
            milestone_stage="M4_P1_COMPLETE_85",
            config_payload={"stage": "M4_P1_COMPLETE_85", "description": "Deliver full 7x3x4 + k=0 ranking matrix"},
        )
    )

    # ------------------------------------------------------------------
    # P2: Fine-Grained Intra-Caption Filtering (dev300 finite pilot+freeze -> 20 formal 2990 runs)
    # ------------------------------------------------------------------
    tasks.append(
        _make_task(
            task_id="p2__dev300_pilot_and_freeze",
            phase="P2",
            task_type="dev300_pilot",
            priority=next_prio(),
            depends_on=["prep__rerank_main_external_6scales"],
            est_gpu_hours=round(est_p2_span_h + 6 * est_dev300_h, 2),
            est_cpu_hours=0.35,
            milestone_stage="M5_P2_DEV300_FREEZE",
            config_payload={
                "split": "dev300",
                "finite_grid": p2_cfg["finite_dev300_grid"],
                "forbid_test2690_access": True,
            },
        )
    )
    tasks.append(
        _make_task(
            task_id="prep__p2_formal_filtered_assets",
            phase="P2",
            task_type="prep_p2",
            priority=next_prio(),
            depends_on=["p2__dev300_pilot_and_freeze"],
            est_gpu_hours=round(2 * est_p2_span_h, 2),
            est_cpu_hours=0.60,
            milestone_stage="M5_P2_DEV300_FREEZE",
            config_payload={"databases": list(P2_DATABASES), "budgets": list(P2_BUDGETS), "methods": list(P2_METHODS)},
        )
    )
    tasks.append(
        _make_task(
            task_id="milestone__M5_P2_DEV300_FREEZE",
            phase="DELIVERY",
            task_type="milestone_delivery",
            priority=next_prio(),
            depends_on=["prep__p2_formal_filtered_assets"],
            est_gpu_hours=0.0,
            est_cpu_hours=0.10,
            milestone_stage="M5_P2_DEV300_FREEZE",
            config_payload={"stage": "M5_P2_DEV300_FREEZE", "description": "Commit frozen P2 dev300 hyperparameters before test2690 evaluation"},
        )
    )

    p2_formal_ids: list[str] = []
    for db in P2_DATABASES:
        for k in (7, 5):
            for method in P2_METHODS:
                tid = f"p2__{db}__{method}__k{k}"
                cfg = {
                    "experiment_group": "P2_FINE_GRAINED_FILTERING",
                    "database": db,
                    "ranking": "original",
                    "filter_method": method,
                    "k": k,
                    "chain_id": "msrvtt_orig" if db == "msrvtt_orig" else "chain_a_canonical",
                    "inference_config_id": INFERENCE_CONFIG_ID_FAITHFUL,
                    "checkpoint": proto["model_contract"]["checkpoint_name"],
                    "prompt": proto["model_contract"]["prompt_name"],
                }
                tasks.append(
                    _make_task(
                        task_id=tid,
                        phase="P2",
                        task_type="eval_2990",
                        priority=next_prio(),
                        depends_on=["prep__p2_formal_filtered_assets"],
                        est_gpu_hours=est_eval_h,
                        est_cpu_hours=0.05,
                        milestone_stage="M6_P2_FORMAL_20",
                        config_payload=cfg,
                    )
                )
                matrix_entries.append({"task_id": tid, "phase": "P2", "reused_from_baseline": False, **cfg})
                p2_formal_ids.append(tid)

    tasks.append(
        _make_task(
            task_id="milestone__M6_P2_FORMAL_20",
            phase="DELIVERY",
            task_type="milestone_delivery",
            priority=next_prio(),
            depends_on=p2_formal_ids,
            est_gpu_hours=0.0,
            est_cpu_hours=0.20,
            milestone_stage="M6_P2_FORMAL_20",
            config_payload={"stage": "M6_P2_FORMAL_20", "description": "Deliver 20 formal P2 fine-grained filtering runs + stats"},
        )
    )

    # ------------------------------------------------------------------
    # P3: Independent Nested Corpus Chains (Chain B & Chain C: 2 x 3 scales x 2 rankings x 2 k = 24)
    # ------------------------------------------------------------------
    p3_formal_ids: list[str] = []
    for chain in p3_cfg["p3_primary_chains"]:
        cid = chain["chain_id"]
        prep_tid = f"prep__p3__{cid}_manifests_retrieval_rerank"
        tasks.append(
            _make_task(
                task_id=prep_tid,
                phase="P3",
                task_type="prep_p3",
                priority=next_prio(),
                depends_on=["stage0__scientific_preflight"],
                est_gpu_hours=est_ret_h,
                est_cpu_hours=0.90,
                milestone_stage="M7_P3_NESTED_STABILITY_24",
                config_payload={"chain_id": cid, "chain_seed": chain["chain_seed"], "scales": list(P3_SCALES), "rankings": list(P3_RANKINGS)},
            )
        )
        for scale in P3_SCALES:
            for ranking in P3_RANKINGS:
                for k in (7, 3):
                    tid = f"p3__{cid}_videoufo_{scale}__{ranking}__k{k}"
                    cfg = {
                        "experiment_group": "P3_INDEPENDENT_NESTED_CHAINS",
                        "chain_id": cid,
                        "chain_seed": chain["chain_seed"],
                        "database": f"videoufo_{scale}",
                        "ranking": ranking,
                        "k": k,
                        "inference_config_id": INFERENCE_CONFIG_ID_FAITHFUL,
                        "checkpoint": proto["model_contract"]["checkpoint_name"],
                        "prompt": proto["model_contract"]["prompt_name"],
                    }
                    tasks.append(
                        _make_task(
                            task_id=tid,
                            phase="P3",
                            task_type="eval_2990",
                            priority=next_prio(),
                            depends_on=[prep_tid],
                            est_gpu_hours=est_eval_h,
                            est_cpu_hours=0.05,
                            milestone_stage="M7_P3_NESTED_STABILITY_24",
                            config_payload=cfg,
                        )
                    )
                    matrix_entries.append({"task_id": tid, "phase": "P3", "reused_from_baseline": False, **cfg})
                    p3_formal_ids.append(tid)

    tasks.append(
        _make_task(
            task_id="milestone__M7_P3_NESTED_STABILITY_24",
            phase="DELIVERY",
            task_type="milestone_delivery",
            priority=next_prio(),
            depends_on=p3_formal_ids,
            est_gpu_hours=0.0,
            est_cpu_hours=0.20,
            milestone_stage="M7_P3_NESTED_STABILITY_24",
            config_payload={"stage": "M7_P3_NESTED_STABILITY_24", "description": "Deliver 24 P3 independent nested chain stability runs"},
        )
    )

    # ------------------------------------------------------------------
    # P4 Pre-Frozen Reserve Pool (activated ONLY if actual main GPU hours < 120h)
    # ------------------------------------------------------------------
    reserve_a_ids: list[str] = []
    for chain in p3_cfg["reserve_a_chains"]:
        cid = chain["chain_id"]
        prep_tid = f"prep__reserve_a__{cid}_manifests_retrieval_rerank"
        tasks.append(
            _make_task(
                task_id=prep_tid,
                phase="P4_RESERVE_A",
                task_type="prep_p3",
                priority=next_prio(),
                depends_on=["milestone__M7_P3_NESTED_STABILITY_24"],
                est_gpu_hours=est_ret_h,
                est_cpu_hours=0.90,
                milestone_stage="M8_RESERVE_AND_TERMINAL",
                config_payload={"chain_id": cid, "chain_seed": chain["chain_seed"], "scales": list(P3_SCALES), "rankings": list(P3_RANKINGS)},
                is_reserve=True,
                reserve_tier="RESERVE_A",
            )
        )
        for scale in P3_SCALES:
            for ranking in P3_RANKINGS:
                for k in (7, 3):
                    tid = f"reserve_a__{cid}_videoufo_{scale}__{ranking}__k{k}"
                    cfg = {
                        "experiment_group": "P4_RESERVE_A_NESTED_CHAINS",
                        "chain_id": cid,
                        "chain_seed": chain["chain_seed"],
                        "database": f"videoufo_{scale}",
                        "ranking": ranking,
                        "k": k,
                        "inference_config_id": INFERENCE_CONFIG_ID_FAITHFUL,
                    }
                    tasks.append(
                        _make_task(
                            task_id=tid,
                            phase="P4_RESERVE_A",
                            task_type="eval_2990",
                            priority=next_prio(),
                            depends_on=[prep_tid],
                            est_gpu_hours=est_eval_h,
                            est_cpu_hours=0.05,
                            milestone_stage="M8_RESERVE_AND_TERMINAL",
                            config_payload=cfg,
                            is_reserve=True,
                            reserve_tier="RESERVE_A",
                        )
                    )
                    matrix_entries.append({"task_id": tid, "phase": "P4_RESERVE_A", "reused_from_baseline": False, "is_reserve": True, **cfg})
                    reserve_a_ids.append(tid)

    # Reserve B: Mid-scale P2 validation (100k, 500k x k=5,7 x F4, F5, F2 = 12 runs)
    tasks.append(
        _make_task(
            task_id="prep__reserve_b_midscale_p2_assets",
            phase="P4_RESERVE_B",
            task_type="prep_p2",
            priority=next_prio(),
            depends_on=["milestone__M6_P2_FORMAL_20", "prep__rerank_main_external_6scales"],
            est_gpu_hours=round(2 * est_p2_span_h, 2),
            est_cpu_hours=0.40,
            milestone_stage="M8_RESERVE_AND_TERMINAL",
            config_payload={"databases": ["videoufo_100k", "videoufo_500k"], "budgets": [5, 7], "methods": ["f4_visual_span", "f5_joint_span", "f2_random_span"]},
            is_reserve=True,
            reserve_tier="RESERVE_B",
        )
    )
    reserve_b_ids: list[str] = []
    for db in ("videoufo_100k", "videoufo_500k"):
        for k in (7, 5):
            for method in ("f4_visual_span", "f5_joint_span", "f2_random_span"):
                tid = f"reserve_b__{db}__{method}__k{k}"
                cfg = {
                    "experiment_group": "P4_RESERVE_B_MIDSCALE_P2",
                    "database": db,
                    "ranking": "original",
                    "filter_method": method,
                    "k": k,
                    "chain_id": "chain_a_canonical",
                    "inference_config_id": INFERENCE_CONFIG_ID_FAITHFUL,
                }
                tasks.append(
                    _make_task(
                        task_id=tid,
                        phase="P4_RESERVE_B",
                        task_type="eval_2990",
                        priority=next_prio(),
                        depends_on=["prep__reserve_b_midscale_p2_assets"],
                        est_gpu_hours=est_eval_h,
                        est_cpu_hours=0.05,
                        milestone_stage="M8_RESERVE_AND_TERMINAL",
                        config_payload=cfg,
                        is_reserve=True,
                        reserve_tier="RESERVE_B",
                    )
                )
                matrix_entries.append({"task_id": tid, "phase": "P4_RESERVE_B", "reused_from_baseline": False, "is_reserve": True, **cfg})
                reserve_b_ids.append(tid)

    # Reserve C: Conditional MSVD authentic text-only cross-dataset verification
    tasks.append(
        _make_task(
            task_id="reserve_c__msvd_authentic_textonly_gate",
            phase="P4_RESERVE_C",
            task_type="preflight",
            priority=next_prio(),
            depends_on=["stage0__scientific_preflight"],
            est_gpu_hours=0.0,
            est_cpu_hours=0.05,
            milestone_stage="M8_RESERVE_AND_TERMINAL",
            config_payload={
                "dataset": "msvd",
                "forbid_msrvtt_ckpt_substitution": True,
                "require_authentic_msvd_textonly_ckpt": True,
            },
            is_reserve=True,
            reserve_tier="RESERVE_C",
        )
    )

    # Final unified statistics + diagnostics + figures + terminal delivery
    tasks.append(
        _make_task(
            task_id="final__unified_stats_diagnostics_and_delivery",
            phase="FINAL",
            task_type="stats_diag",
            priority=next_prio(),
            depends_on=["milestone__M2_P0_COMPLETE_28", "milestone__M4_P1_COMPLETE_85", "milestone__M6_P2_FORMAL_20", "milestone__M7_P3_NESTED_STABILITY_24"],
            est_gpu_hours=0.0,
            est_cpu_hours=0.50,
            milestone_stage="M8_RESERVE_AND_TERMINAL",
            config_payload={"generate_figures": True, "generate_confirmatory_stats": True, "push_results_branch": True},
        )
    )

    # Summaries
    main_eval_tasks = [t for t in tasks if t["task_type"] == "eval_2990" and not t["is_reserve"]]
    main_eval_new = [t for t in main_eval_tasks if t["state"] != STATE_SKIPPED_VALIDATED]
    main_eval_reused = [t for t in main_eval_tasks if t["state"] == STATE_SKIPPED_VALIDATED]
    main_gpu_hours = sum(t["est_gpu_hours"] for t in tasks if not t["is_reserve"])
    reserve_a_gpu_hours = sum(t["est_gpu_hours"] for t in tasks if t["reserve_tier"] == "RESERVE_A")
    reserve_b_gpu_hours = sum(t["est_gpu_hours"] for t in tasks if t["reserve_tier"] == "RESERVE_B")

    matrix_doc = {
        "schema": "uarcap_120h.frozen_experiment_matrix.v1",
        "protocol_version": PROTOCOL_VERSION,
        "generated_utc": utc_now_iso(),
        "counts": {
            "p0_total": 28,
            "p0_reused_verified": len(main_eval_reused),
            "p0_new_gpu_runs": sum(1 for t in main_eval_new if t["phase"] == "P0"),
            "p1_new_d_cf_runs": sum(1 for t in main_eval_new if t["phase"] == "P1" and t["config"]["k"] > 0),
            "p1_zero_retrieval_runs": sum(1 for t in main_eval_new if t["phase"] == "P1" and t["config"]["k"] == 0),
            "p2_formal_runs": sum(1 for t in main_eval_new if t["phase"] == "P2"),
            "p3_independent_chain_runs": sum(1 for t in main_eval_new if t["phase"] == "P3"),
            "main_pool_new_gpu_eval_runs": len(main_eval_new),
            "main_pool_total_eval_configs": len(main_eval_tasks),
            "reserve_a_runs": len(reserve_a_ids),
            "reserve_b_runs": len(reserve_b_ids),
        },
        "entries": matrix_entries,
    }

    dag_doc = {
        "schema": "uarcap_120h.task_dag.v1",
        "protocol_version": PROTOCOL_VERSION,
        "generated_utc": utc_now_iso(),
        "dag_status": "INITIALIZED",
        "reserve_pool_activated": False,
        "reserve_activation_reason": None,
        "n_tasks_total": len(tasks),
        "n_main_tasks": sum(1 for t in tasks if not t["is_reserve"]),
        "n_reserve_tasks": sum(1 for t in tasks if t["is_reserve"]),
        "tasks": tasks,
    }

    n_new = len(main_eval_new)
    prep_gpu_h = round(sum(t["est_gpu_hours"] for t in tasks if not t["is_reserve"] and t["task_type"] != "eval_2990"), 2)
    budget_doc = {
        "schema": "uarcap_120h.gpu_budget_estimate.v1",
        "protocol_version": PROTOCOL_VERSION,
        "generated_utc": utc_now_iso(),
        "target_window_hours": [120.0, 168.0],
        "unit_assumptions": {
            "historical_msrvtt_2990_fusion_hours": 1.67,
            "assumed_textonly_2990_hours": est_eval_h,
            "sensitivity_fast_textonly_hours": 1.05,
            "sensitivity_conservative_textonly_hours": 1.45,
            "retrieval_6scales_hours": est_ret_h,
            "p2_dev300_pilot_and_span_hours": round(est_p2_span_h * 3 + 6 * est_dev300_h, 2),
        },
        "main_pool_breakdown": {
            "p0_new_20_runs_gpu_h": round(20 * est_eval_h, 2),
            "p1_new_56_d_cf_runs_gpu_h": round(56 * est_eval_h, 2),
            "p1_zero_retrieval_1_run_gpu_h": round(1 * est_eval_h, 2),
            "p2_formal_20_runs_gpu_h": round(20 * est_eval_h, 2),
            "p3_independent_24_runs_gpu_h": round(24 * est_eval_h, 2),
            "prep_preflight_retrieval_dev300_gpu_h": prep_gpu_h,
            "total_main_new_eval_runs": n_new,
            "total_main_est_gpu_hours": round(main_gpu_hours, 2),
        },
        "sensitivity_scenarios_main_pool_gpu_hours": {
            "fast_1.05h_per_eval": round(n_new * 1.05 + prep_gpu_h, 2),
            "nominal_1.37h_per_eval": round(n_new * 1.37 + prep_gpu_h, 2),
            "conservative_1.45h_per_eval": round(n_new * 1.45 + prep_gpu_h, 2),
        },
        "reserve_pool_capacity": {
            "reserve_a_24_runs_plus_prep_gpu_h": round(reserve_a_gpu_hours, 2),
            "reserve_b_12_runs_plus_prep_gpu_h": round(reserve_b_gpu_hours, 2),
            "reserve_c_msvd": "CONDITIONAL_ON_AUTHENTIC_MSVD_TEXTONLY_CKPT",
            "activation_rule": "Only execute P4 reserves in priority order (A -> B -> C) if main pool verified+projected GPU time falls below 120.0h; stop cleanly once all valid scientific tasks finish.",
        },
    }
    return matrix_doc, dag_doc, budget_doc


def write_frozen_planning_artifacts(
    out_dir: str | Path,
    repo_root: str | Path = REPO_ROOT,
    configs_dir: str | Path = CONFIGS_DIR,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    out = Path(out_dir)
    matrix_doc, dag_doc, budget_doc = build_frozen_matrix_and_dag(repo_root=repo_root, configs_dir=configs_dir)
    atomic_write_json(out / "FROZEN_EXPERIMENT_MATRIX.json", matrix_doc)
    atomic_write_json(out / "TASK_DAG.json", dag_doc)
    atomic_write_json(out / "GPU_BUDGET_ESTIMATE.json", budget_doc)
    return matrix_doc, dag_doc, budget_doc
