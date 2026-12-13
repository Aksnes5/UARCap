"""Unified Real Results Collection, Statistical Wiring, P8-B Downgrade Enforcement, & Figure Generation (P1-1).

Eliminates empty placeholder figure/stats calls (`generate_all_available_figures({}, ...)` / `stats_report=None`):
- Collects real `METRICS_SPLITS.json` from all completed V3.0 runs AND verified reused baseline results.
- Collects real `METRICS_VIDHALLUC.json` for P9 ground-truth ACH-MCQ runs.
- Executes all available frozen Confirmatory (`CONF_1..CONF_8`) & Exploratory paired cluster bootstraps,
  explicit paired DiD interactions, per-query pooled F2-A/F2-B inference, and separated Holm-Bonferroni.
- Strictly enforces P8-B observational downgrade: if covariate matching failed, routes P8-B exclusively
  into `observational_stratified_analyses` (NEVER into formal controlled/confirmatory tables).
- Builds real `summary_data` for publication figures and writes `UNIFIED_STATISTICAL_REPORT.json` &
  `FINAL_SCIENTIFIC_SUMMARY.md`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .adaptive_budget import compute_dual_scope_oracle_report, compute_exploratory_oracle_upper_bound
from .atomic_io import atomic_write_json, load_json, utc_now_iso
from .capacity_estimator import estimate_gpu_capacity
from .constants import PROTOCOL_VERSION, REPO_ROOT, REUSED_BASELINE_TASK_MAP
from .figures import generate_all_available_figures
from .milestone_delivery import generate_final_summary_markdown
from .stats_analysis import (
    paired_did_interaction,
    pool_random_seeds_per_query,
    run_unified_statistical_suite,
    source_clustered_bootstrap_paired,
)


def _load_split_entry(metrics_path: Path, split_name: str = "test2990") -> dict[str, Any] | None:
    if not metrics_path.exists():
        return None
    try:
        data = load_json(metrics_path)
    except Exception:
        return None
    sp = data.get("splits", {}).get(split_name)
    if not isinstance(sp, Mapping) or "CIDEr_x100" not in sp:
        return None
    return dict(sp)


def _load_all_run_metrics(
    runtime_root: Path,
    repo_root: Path,
    split_name: str = "test2990",
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return `(msrvtt_runs, msvd_runs, vidhalluc_runs)` keyed by task_id."""
    msrvtt_runs: dict[str, dict[str, Any]] = {}
    msvd_runs: dict[str, dict[str, Any]] = {}
    vidhalluc_runs: dict[str, dict[str, Any]] = {}

    # 1. Load verified reused historical baseline runs (P0 8 runs)
    for (db, ranking, k), meta in REUSED_BASELINE_TASK_MAP.items():
        tid = f"p0__{db}__{ranking}__k{k}"
        # Prefer runtime rescored split metrics (which include per-sample CIDEr).
        # NEVER substitute legacy test2990 METRICS.json when split_name != "test2990"
        # (fixes E01: dev300 selection must NEVER read legacy test2990 METRICS.json!).
        rt_ms = runtime_root / "runs" / tid / "METRICS_SPLITS.json"
        sp = _load_split_entry(rt_ms, split_name)
        if sp is not None:
            sp.setdefault("provenance_source", "runtime_metrics_splits")
            msrvtt_runs[tid] = sp
        elif split_name == "test2990":
            b_m = repo_root / meta["result_dir"] / "METRICS.json"
            if b_m.exists():
                raw = load_json(b_m)
                if "CIDEr" in raw:
                    msrvtt_runs[tid] = {
                        "evaluator": "reused_historical_baseline_metrics_json",
                        "provenance_source": "legacy_metrics_json_test2990_only",
                        "CIDEr": float(raw["CIDEr"]),
                        "CIDEr_x100": round(float(raw["CIDEr"]) * 100.0, 4),
                        "per_sample_cider": {},
                    }

    # 2. Load all completed V3.0 runtime runs
    runs_dir = runtime_root / "runs"
    if runs_dir.exists():
        for rdir in sorted(runs_dir.iterdir()):
            if not rdir.is_dir():
                continue
            tid = rdir.name
            ms_p = rdir / "METRICS_SPLITS.json"
            vh_p = rdir / "METRICS_VIDHALLUC.json"
            if vh_p.exists():
                try:
                    vidhalluc_runs[tid] = load_json(vh_p)
                except Exception:
                    pass
            elif ms_p.exists():
                if tid.startswith("p7__"):
                    sp7 = _load_split_entry(ms_p, "test670")
                    if sp7 is not None:
                        msvd_runs[tid] = sp7
                else:
                    sp = _load_split_entry(ms_p, split_name)
                    if sp is not None:
                        msrvtt_runs[tid] = sp

    return msrvtt_runs, msvd_runs, vidhalluc_runs


def _per_sample(runs: Mapping[str, Mapping[str, Any]], tid: str) -> dict[str, float] | None:
    entry = runs.get(tid)
    if not entry:
        return None
    ps = entry.get("per_sample_cider")
    if isinstance(ps, Mapping) and len(ps) > 0:
        return {str(k): float(v) for k, v in ps.items()}
    return None


def collect_and_analyze_v3_results(
    runtime_root: str | Path,
    dag_state: Mapping[str, Any],
    repo_root: str | Path = REPO_ROOT,
    split_name: str = "test2990",
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Collect real metrics across P0-P10, run unified Holm-Bonferroni stats, generate real figures & summary."""
    rt = Path(runtime_root)
    repo = Path(repo_root)
    msrvtt_runs, msvd_runs, vh_runs = _load_all_run_metrics(rt, repo, split_name=split_name)

    confirmatory: dict[str, dict[str, Any]] = {}
    exploratory: dict[str, dict[str, Any]] = {}
    observational_stratified: dict[str, Any] = {}

    def _add_paired(target: dict[str, dict[str, Any]], key: str, tid_a: str, tid_b: str, runs_map: Mapping[str, Mapping[str, Any]] = msrvtt_runs) -> None:
        pa, pb = _per_sample(runs_map, tid_a), _per_sample(runs_map, tid_b)
        if pa and pb:
            target[key] = source_clustered_bootstrap_paired(pa, pb, n_boot=n_boot, seed=42)

    # --- Confirmatory Family (CONF_1..CONF_8) ---
    _add_paired(confirmatory, "CONF_1_FULL_VS_ORIG_K7", "p0__videoufo_full__original__k7", "p0__msrvtt_orig__original__k7")

    p_f7, p_f5 = _per_sample(msrvtt_runs, "p0__videoufo_full__original__k7"), _per_sample(msrvtt_runs, "p0__videoufo_full__original__k5")
    p_o7, p_o5 = _per_sample(msrvtt_runs, "p0__msrvtt_orig__original__k7"), _per_sample(msrvtt_runs, "p0__msrvtt_orig__original__k5")
    if p_f7 and p_f5 and p_o7 and p_o5:
        confirmatory["CONF_2_DB_X_K5_TO_K7"] = paired_did_interaction(p_f7, p_f5, p_o7, p_o5, n_boot=n_boot, seed=42)

    p_f1 = _per_sample(msrvtt_runs, "p0__videoufo_full__original__k1")
    p_d7, p_d1 = _per_sample(msrvtt_runs, "p1__videoufo_full__d__k7"), _per_sample(msrvtt_runs, "p1__videoufo_full__d__k1")
    p_cf7, p_cf1 = _per_sample(msrvtt_runs, "p1__videoufo_full__cf__k7"), _per_sample(msrvtt_runs, "p1__videoufo_full__cf__k1")
    if p_f7 and p_f1 and p_d7 and p_d1:
        confirmatory["CONF_3_RANK_ORIG_VS_D_K1_TO_K7"] = paired_did_interaction(p_f7, p_f1, p_d7, p_d1, n_boot=n_boot, seed=42)
    if p_f7 and p_f1 and p_cf7 and p_cf1:
        confirmatory["CONF_3_RANK_ORIG_VS_CF_K1_TO_K7"] = paired_did_interaction(p_f7, p_f1, p_cf7, p_cf1, n_boot=n_boot, seed=42)

    # CONF_4..CONF_7 across pre-registered (database, k) pairs in FROZEN_STATISTICAL_PROTOCOL.json
    for db_tag, db_key in [("FULL", "videoufo_full"), ("ORIG", "msrvtt_orig")]:
        for k_val in (7, 5):
            suffix = f"{db_tag}_K{k_val}"
            f5_tid = f"p2__{db_key}__f5_qfes_joint__k{k_val}"
            orig_tid = f"p0__{db_key}__original__k{k_val}"
            f1_tid = f"p2__{db_key}__f1_whole_budget__k{k_val}"
            f2a_tid = f"p2__{db_key}__f2a_random_span_seedA__k{k_val}"
            f2b_tid = f"p2__{db_key}__f2b_random_span_seedB__k{k_val}"
            f3_tid = f"p2__{db_key}__f3_consensus_only__k{k_val}"
            f4_tid = f"p2__{db_key}__f4_visual_only__k{k_val}"

            _add_paired(confirmatory, f"CONF_4_QFES_VS_ORIGINAL_{suffix}", f5_tid, orig_tid)
            p_f5_qfes = _per_sample(msrvtt_runs, f5_tid)
            p_f2a = _per_sample(msrvtt_runs, f2a_tid)
            p_f2b = _per_sample(msrvtt_runs, f2b_tid)
            if p_f5_qfes and p_f2a and p_f2b:
                pooled_rand, pool_meta = pool_random_seeds_per_query(p_f2a, p_f2b)
                if pooled_rand:
                    res_r = source_clustered_bootstrap_paired(p_f5_qfes, pooled_rand, n_boot=n_boot, seed=42)
                    res_r["random_seed_pooling"] = pool_meta
                    confirmatory[f"CONF_5_QFES_VS_RANDOM_POOLED_{suffix}"] = res_r
            _add_paired(confirmatory, f"CONF_6_QFES_VS_F1_WHOLE_{suffix}", f5_tid, f1_tid)
            _add_paired(confirmatory, f"CONF_7_QFES_VS_F3_CONSENSUS_{suffix}", f5_tid, f3_tid)
            _add_paired(confirmatory, f"CONF_7_QFES_VS_F4_VISUAL_{suffix}", f5_tid, f4_tid)

    # CONF_8: Adaptive A3 vs dev300-selected strongest fixed budget baseline (per FROZEN_STATISTICAL_PROTOCOL.json).
    # Fixes E01 (P0): require ALL 4 fixed-k tasks (k=1,3,5,7) to have verified same-provenance runtime
    # dev300 per-sample metrics. NEVER fall back to test2990 or legacy METRICS.json!
    blocked_confirmatory: dict[str, dict[str, Any]] = {}
    all_fixed_cands = [f"p0__videoufo_full__original__k{k}" for k in (1, 3, 5, 7)]
    if "p5__videoufo_full__a3_joint_qfes_adaptive" in msrvtt_runs:
        dev300_runs, _, _ = _load_all_run_metrics(rt, repo, split_name="dev300")
        verified_dev_cands = [
            t
            for t in all_fixed_cands
            if t in dev300_runs
            and t in msrvtt_runs
            and dev300_runs[t].get("provenance_source") != "legacy_metrics_json_test2990_only"
            and isinstance(dev300_runs[t].get("per_sample_cider"), Mapping)
            and len(dev300_runs[t].get("per_sample_cider", {})) > 0
        ]
        dev_id_sets = [set(dev300_runs[t]["per_sample_cider"].keys()) for t in verified_dev_cands]
        same_dev_ids = bool(dev_id_sets) and all(s == dev_id_sets[0] for s in dev_id_sets)
        if len(verified_dev_cands) == len(all_fixed_cands) and same_dev_ids:
            best_fixed_tid = max(all_fixed_cands, key=lambda t: float(dev300_runs[t]["CIDEr_x100"]))
            _add_paired(confirmatory, "CONF_8_ADAPTIVE_A3_VS_BEST_FIXED_FULL", "p5__videoufo_full__a3_joint_qfes_adaptive", best_fixed_tid)
            if "CONF_8_ADAPTIVE_A3_VS_BEST_FIXED_FULL" in confirmatory:
                confirmatory["CONF_8_ADAPTIVE_A3_VS_BEST_FIXED_FULL"]["selected_best_fixed_task_id"] = best_fixed_tid
                confirmatory["CONF_8_ADAPTIVE_A3_VS_BEST_FIXED_FULL"]["selection_split_used"] = "dev300"
                confirmatory["CONF_8_ADAPTIVE_A3_VS_BEST_FIXED_FULL"]["selection_dev300_n_queries"] = len(dev_id_sets[0])
        else:
            missing_dev = [t for t in all_fixed_cands if t not in verified_dev_cands]
            blocked_confirmatory["CONF_8_ADAPTIVE_A3_VS_BEST_FIXED_FULL"] = {
                "status": "BLOCKED_MISSING_OR_MISMATCHED_DEV300",
                "missing_dev300_tasks": missing_dev,
                "same_dev_id_set": same_dev_ids,
                "selection_split_used": None,
                "reason": "Strict anti-leakage guard (E01): CONF_8 requires verified runtime dev300 per-sample metrics for all 4 fixed-k candidates; test2990/legacy fallback is forbidden.",
            }

    # --- Exploratory Family (P6 Fusion, P7 MSVD, P8-A Redundancy) ---
    _add_paired(exploratory, "EXP_P6_FUSION_QFES_VS_ORIG_FULL_K7", "p6__videoufo_full__f5_qfes_joint__k7", "p6__videoufo_full__original__k7")
    _add_paired(exploratory, "EXP_P6_FUSION_QFES_VS_RAND_FULL_K7", "p6__videoufo_full__f5_qfes_joint__k7", "p6__videoufo_full__f2a_random_span_seedA__k7")
    _add_paired(exploratory, "EXP_P7_MSVD_QFES_VS_ORIG_FULL_K3", "p7__videoufo_full__f5_qfes_joint__k3", "p7__videoufo_full__original__k3", runs_map=msvd_runs)
    _add_paired(exploratory, "EXP_P8A_LOW_VS_HIGH_RED_FULL_K7", "p8a__videoufo_full__high_rel_low_red__k7", "p8a__videoufo_full__high_rel_high_red__k7")

    # --- P8-B Strict Observational Downgrade Handling (P1-1) ---
    p8b_downgraded_any = True
    p8b_state_scores: dict[str, float] = {}
    for db in ("videoufo_full", "msrvtt_orig"):
        aud_p = rt / "assets" / "p8b" / f"{db}__audit.json"
        aud = load_json(aud_p) if aud_p.exists() else {"downgraded_to_observational": True, "interpretation_level": "OBSERVATIONAL_STRATIFIED_ANALYSIS"}
        db_scores = {}
        for st in ("high_rel_high_sup", "high_rel_low_sup", "low_rel_high_sup", "low_rel_low_sup"):
            tid = f"p8b__{db}__{st}__k5"
            if tid in msrvtt_runs:
                db_scores[st] = float(msrvtt_runs[tid]["CIDEr_x100"])
        if db_scores:
            if db == "videoufo_full":
                p8b_state_scores = db_scores
                p8b_downgraded_any = bool(aud.get("downgraded_to_observational", True))
            if aud.get("downgraded_to_observational", True):
                observational_stratified[f"p8b_{db}"] = {
                    "interpretation_level": "OBSERVATIONAL_STRATIFIED_ANALYSIS",
                    "strictly_excluded_from_controlled_claims": True,
                    "state_cider_x100": db_scores,
                    "audit": aud,
                }
            else:
                _add_paired(exploratory, f"EXP_P8B_HH_VS_HL_{db}", f"p8b__{db}__high_rel_high_sup__k5", f"p8b__{db}__high_rel_low_sup__k5")

    stats_report = run_unified_statistical_suite(confirmatory, exploratory, alpha=0.05)
    stats_report["split_evaluated"] = split_name
    stats_report["n_boot_used"] = n_boot
    stats_report["blocked_confirmatory_tests"] = blocked_confirmatory
    stats_report["protocol_sensitivity_note"] = (
        "E06 audit note: FROZEN_STATISTICAL_PROTOCOL.json declares 10,000 bootstrap draws; "
        f"this run used n_boot={n_boot} on split={split_name}. Partial-family Holm adjustments "
        "over available tests are interim only and MUST NOT be substituted for full-family inference."
    )
    stats_report["n_msrvtt_runs_collected"] = len(msrvtt_runs)
    stats_report["n_msvd_runs_collected"] = len(msvd_runs)
    stats_report["n_vidhalluc_runs_collected"] = len(vh_runs)
    stats_report["p6_fusion_summary_cider_x100"] = {k: v["CIDEr_x100"] for k, v in sorted(msrvtt_runs.items()) if k.startswith("p6__")}
    stats_report["p7_msvd_summary_cider_x100"] = {k: v["CIDEr_x100"] for k, v in sorted(msvd_runs.items())}
    stats_report["p9_vidhalluc_summary"] = {
        k: {"overall_accuracy": v.get("overall_accuracy"), "n_scored": v.get("n_scored"), "by_condition": v.get("by_condition")}
        for k, v in sorted(vh_runs.items())
    }
    stats_report["observational_stratified_analyses"] = observational_stratified

    # --- Build REAL summary_data for publication figures (NEVER empty `{}`!) ---
    rq1_scaling: dict[int, dict[str, float]] = {}
    for k in (7, 5, 3, 1):
        row = {}
        for db in ("msrvtt_orig", "videoufo_10k", "videoufo_50k", "videoufo_100k", "videoufo_250k", "videoufo_500k", "videoufo_full"):
            tid = f"p0__{db}__original__k{k}"
            if tid in msrvtt_runs:
                row[db] = float(msrvtt_runs[tid]["CIDEr_x100"])
        if row:
            rq1_scaling[k] = row

    rq3_qfes: dict[str, dict[str, float]] = {}
    for db, lbl in [("videoufo_full", "FULL"), ("msrvtt_orig", "MSR-VTT")]:
        for k in (7, 5):
            grp = {}
            orig_t = f"p0__{db}__original__k{k}"
            if orig_t in msrvtt_runs:
                grp["original"] = float(msrvtt_runs[orig_t]["CIDEr_x100"])
            for m in ("f1_whole_budget", "f2a_random_span_seedA", "f2b_random_span_seedB", "f3_consensus_only", "f4_visual_only", "f5_qfes_joint"):
                tid = f"p2__{db}__{m}__k{k}"
                if tid in msrvtt_runs:
                    grp[m] = float(msrvtt_runs[tid]["CIDEr_x100"])
            if len(grp) >= 2:
                rq3_qfes[f"{lbl} k={k}"] = grp

    rq4_adaptive: dict[str, Any] = {}
    p5_pols = {}
    for pol, plbl in [
        ("hist_simgap_fair", "SimGap (Hist)"),
        ("a1_query_relevance_adaptive", "A1 Rel"),
        ("a2_marginal_info_gain_adaptive", "A2 Nov"),
        ("a3_joint_qfes_adaptive", "A3 QFES"),
        ("fixed_mean_token_matched_ctrl", "Fixed TokCtrl"),
    ]:
        tid = f"p5__videoufo_full__{pol}"
        if tid in msrvtt_runs:
            p5_pols[plbl] = float(msrvtt_runs[tid]["CIDEr_x100"])
    if p5_pols:
        fixed_k_scores = {k: float(msrvtt_runs[f"p0__videoufo_full__original__k{k}"]["CIDEr_x100"]) for k in (1, 3, 5, 7) if f"p0__videoufo_full__original__k{k}" in msrvtt_runs}
        # Compute strictly non-deployable dual-scope Oracle upper bound (fixes S04: complete 4-tier vs 5-tier + ties)
        oracle_val = None
        cider_by_k_full: dict[int, dict[str, float]] = {}
        prompt_sha_by_k: dict[int, str] = {}
        for k in (1, 3, 5, 7):
            tid_k = f"p0__videoufo_full__original__k{k}"
            ps = _per_sample(msrvtt_runs, tid_k)
            if ps:
                cider_by_k_full[k] = ps
                if tid_k in msrvtt_runs and msrvtt_runs[tid_k].get("prompt_sha256"):
                    prompt_sha_by_k[k] = str(msrvtt_runs[tid_k]["prompt_sha256"])
        tid_k0 = "p1__zero_text__none__k0"
        ps_k0 = _per_sample(msrvtt_runs, tid_k0)
        if ps_k0:
            cider_by_k_full[0] = ps_k0
            if tid_k0 in msrvtt_runs and msrvtt_runs[tid_k0].get("prompt_sha256"):
                prompt_sha_by_k[0] = str(msrvtt_runs[tid_k0]["prompt_sha256"])

        if all(k in cider_by_k_full for k in (1, 3, 5, 7)):
            ref_q = sorted(cider_by_k_full[1].keys())
            if all(set(cider_by_k_full[k].keys()) == set(ref_q) for k in (3, 5, 7)):
                if 0 in cider_by_k_full and set(cider_by_k_full[0].keys()) != set(ref_q):
                    cider_by_k_full.pop(0)
                dual_orc = compute_dual_scope_oracle_report(
                    cider_by_k_full, ref_q, prompt_sha_by_k=prompt_sha_by_k or None
                )
                oracle_val = float(dual_orc["four_tier_positive_k"]["oracle_mean_cider_x100"])
                stats_report["exploratory_oracle_upper_bound_full"] = dual_orc
        rq4_adaptive = {"policy_scores": p5_pols, "fixed_scores_by_k": fixed_k_scores, "oracle_upper_bound": oracle_val}

    summary_data: dict[str, Any] = {}
    if rq1_scaling:
        summary_data["rq1_scaling"] = rq1_scaling
    if rq3_qfes:
        summary_data["rq3_qfes"] = rq3_qfes
    if rq4_adaptive:
        summary_data["rq4_adaptive"] = rq4_adaptive
    if p8b_state_scores:
        summary_data["p8b_conflict"] = {"state_scores": p8b_state_scores, "downgraded_to_observational": p8b_downgraded_any}

    reports_dir = rt / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(reports_dir / "UNIFIED_STATISTICAL_REPORT.json", stats_report)
    figures = generate_all_available_figures(summary_data, rt / "figures")
    cap = estimate_gpu_capacity(dag_state.get("tasks", []))
    summary_md = generate_final_summary_markdown(
        dag_state=dag_state,
        stats_report=stats_report,
        capacity_report=cap,
        out_md_path=reports_dir / "FINAL_SCIENTIFIC_SUMMARY.md",
    )
    return {
        "schema": "uarcap_v3.analysis_pipeline_receipt.v1",
        "generated_utc": utc_now_iso(),
        "stats_report_path": str(reports_dir / "UNIFIED_STATISTICAL_REPORT.json"),
        "final_summary_md": str(summary_md),
        "figures_generated": figures,
        "stats_report": stats_report,
    }
