"""Isolated Candidate Patch for Server Live-Status Statistics & Rendering (Addresses E07 & E08).

IMPORTANT ISOLATION NOTICE:
    This module lives strictly under `research/uarcap_v3_offline_tools/live_status_patch/` and does
    NOT modify the live server branch `bn/uarcap-v3-stage1-preflight-20261206` directly.

Problems Resolved:
    - E07 (`live_status_collect.py`):
        1. Dynamically collects ALL available pre-registered confirmatory comparisons
           (`CONF_1..CONF_7` across both databases and `k=5, 7`, including per-query pooled F2A+F2B
           random control) rather than hardcoding only `CONF_1..CONF_3`.
        2. Includes metric file content SHA256 (`metrics_sha256`) inside the statistics cache key so
           re-scored metric updates always invalidate stale caches.
        3. Reports explicit family completeness (`n_available` vs `n_preregistered_total`) and NEVER
           presents partial-family Holm p-values as full-family confirmation.
    - E08 (`live_status_render.py`):
        1. Drives the P2/QFES narrative strictly from the current snapshot's `p2_gate_result` and
           completed task count — eliminating stale hardcoded `"blocked by the P2 gate failure"` text
           when `p2_formal_authorized=True` and P2 formal runs have already completed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from uarcap_qfes.stats_analysis import (
    holm_bonferroni,
    paired_did_interaction,
    pool_random_seeds_per_query,
    source_clustered_bootstrap_paired,
)

# Pre-registered 25-comparison expanded confirmatory universe (CONF_1..CONF_8)
PREREGISTERED_CONFIRMATORY_KEYS: tuple[str, ...] = (
    "CONF_1_FULL_VS_ORIG_K7",
    "CONF_2_DB_X_K5_TO_K7",
    "CONF_3_RANK_ORIG_VS_D_K1_TO_K7",
    "CONF_3_RANK_ORIG_VS_CF_K1_TO_K7",
    *(
        f"{prefix}_{db_tag}_K{k_val}"
        for db_tag in ("FULL", "ORIG")
        for k_val in (7, 5)
        for prefix in (
            "CONF_4_QFES_VS_ORIGINAL",
            "CONF_5_QFES_VS_RANDOM_POOLED",
            "CONF_6_QFES_VS_F1_WHOLE",
            "CONF_7_QFES_VS_F3_CONSENSUS",
            "CONF_7_QFES_VS_F4_VISUAL",
        )
    ),
    "CONF_8_ADAPTIVE_A3_VS_BEST_FIXED_FULL",
)


def compute_content_aware_stats_cache_key(
    completed_runs: Sequence[Mapping[str, Any]],
    primary_split: str,
    n_boot: int,
    schema_tag: str = "live_stats_v3_e07",
) -> str:
    """Compute cache key binding BOTH prediction_sha256 AND metrics file content SHA256 (E07)."""
    parts: list[str] = []
    for r in completed_runs:
        if r.get("state") != "COMPLETE_VERIFIED":
            continue
        m_sha = r.get("metrics_sha256")
        if not m_sha and r.get("metrics_path") and Path(str(r["metrics_path"])).is_file():
            m_sha = hashlib.sha256(Path(str(r["metrics_path"])).read_bytes()).hexdigest()
        parts.append(f"{r.get('task_id')}:{r.get('prediction_sha256')}:{m_sha or 'none'}")
    payload = "|".join(sorted(parts)) + f"|{primary_split}|{n_boot}|{schema_tag}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def collect_incremental_confirmatory_stats(
    per_sample_by_task: Mapping[str, Mapping[str, float]],
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run all available pre-registered confirmatory comparisons (`CONF_1..CONF_7`) dynamically (E07)."""
    available: dict[str, dict[str, Any]] = {}

    def _paired(key: str, tid_a: str, tid_b: str) -> None:
        pa = per_sample_by_task.get(tid_a)
        pb = per_sample_by_task.get(tid_b)
        if pa and pb:
            res = source_clustered_bootstrap_paired(pa, pb, n_boot=n_boot, seed=seed)
            if "error" not in res:
                available[key] = {**res, "comparison": f"{tid_a} - {tid_b}"}

    _paired("CONF_1_FULL_VS_ORIG_K7", "p0__videoufo_full__original__k7", "p0__msrvtt_orig__original__k7")

    p_f7 = per_sample_by_task.get("p0__videoufo_full__original__k7")
    p_f5 = per_sample_by_task.get("p0__videoufo_full__original__k5")
    p_o7 = per_sample_by_task.get("p0__msrvtt_orig__original__k7")
    p_o5 = per_sample_by_task.get("p0__msrvtt_orig__original__k5")
    if p_f7 and p_f5 and p_o7 and p_o5:
        available["CONF_2_DB_X_K5_TO_K7"] = paired_did_interaction(p_f7, p_f5, p_o7, p_o5, n_boot=n_boot, seed=seed)

    p_f1 = per_sample_by_task.get("p0__videoufo_full__original__k1")
    for rank, tag in (("d", "D"), ("cf", "CF")):
        pr7 = per_sample_by_task.get(f"p1__videoufo_full__{rank}__k7")
        pr1 = per_sample_by_task.get(f"p1__videoufo_full__{rank}__k1")
        if p_f7 and p_f1 and pr7 and pr1:
            available[f"CONF_3_RANK_ORIG_VS_{tag}_K1_TO_K7"] = paired_did_interaction(
                p_f7, p_f1, pr7, pr1, n_boot=n_boot, seed=seed
            )

    for db_tag, db_key in (("FULL", "videoufo_full"), ("ORIG", "msrvtt_orig")):
        for k_val in (7, 5):
            suffix = f"{db_tag}_K{k_val}"
            f5_tid = f"p2__{db_key}__f5_qfes_joint__k{k_val}"
            orig_tid = f"p0__{db_key}__original__k{k_val}"
            f1_tid = f"p2__{db_key}__f1_whole_budget__k{k_val}"
            f2a_tid = f"p2__{db_key}__f2a_random_span_seedA__k{k_val}"
            f2b_tid = f"p2__{db_key}__f2b_random_span_seedB__k{k_val}"
            f3_tid = f"p2__{db_key}__f3_consensus_only__k{k_val}"
            f4_tid = f"p2__{db_key}__f4_visual_only__k{k_val}"

            _paired(f"CONF_4_QFES_VS_ORIGINAL_{suffix}", f5_tid, orig_tid)
            pf5 = per_sample_by_task.get(f5_tid)
            pf2a = per_sample_by_task.get(f2a_tid)
            pf2b = per_sample_by_task.get(f2b_tid)
            if pf5 and pf2a and pf2b:
                pooled, pool_meta = pool_random_seeds_per_query(pf2a, pf2b)
                if pooled:
                    res_r = source_clustered_bootstrap_paired(pf5, pooled, n_boot=n_boot, seed=seed)
                    res_r["random_seed_pooling"] = pool_meta
                    res_r["comparison"] = f"{f5_tid} - pooled({f2a_tid},{f2b_tid})"
                    available[f"CONF_5_QFES_VS_RANDOM_POOLED_{suffix}"] = res_r
            _paired(f"CONF_6_QFES_VS_F1_WHOLE_{suffix}", f5_tid, f1_tid)
            _paired(f"CONF_7_QFES_VS_F3_CONSENSUS_{suffix}", f5_tid, f3_tid)
            _paired(f"CONF_7_QFES_VS_F4_VISUAL_{suffix}", f5_tid, f4_tid)

    missing_keys = [k for k in PREREGISTERED_CONFIRMATORY_KEYS if k not in available]
    family_complete = len(missing_keys) == 0

    # Conservative full-family Holm sensitivity: reserve missing arms at p=1.0 so partial Holm never overstates!
    if available:
        raw_p_avail = {k: float(v["p_two_sided"]) for k, v in available.items()}
        hb_avail = holm_bonferroni(raw_p_avail, alpha=alpha)
        raw_p_full = {k: raw_p_avail.get(k, 1.0) for k in PREREGISTERED_CONFIRMATORY_KEYS}
        hb_full = holm_bonferroni(raw_p_full, alpha=alpha)
        for k in available:
            available[k]["interim_holm_available_subset"] = hb_avail[k]
            available[k]["conservative_holm_full_25_family"] = hb_full[k]

    return {
        "schema": "uarcap_v3.incremental_confirmatory_stats.v1",
        "n_boot": n_boot,
        "seed": seed,
        "alpha": alpha,
        "n_preregistered_total": len(PREREGISTERED_CONFIRMATORY_KEYS),
        "n_available": len(available),
        "n_missing": len(missing_keys),
        "family_complete": family_complete,
        "missing_confirmatory_keys": missing_keys,
        "confirmatory_results": available,
    }


def render_p2_status_narrative(
    p2_gate_result: Mapping[str, Any] | None,
    stats_summary: Mapping[str, Any],
) -> str:
    """State-driven P2/QFES findings paragraph eliminating stale 'blocked' text (E08)."""
    n_avail = int(stats_summary.get("n_available", 0))
    n_tot = int(stats_summary.get("n_preregistered_total", len(PREREGISTERED_CONFIRMATORY_KEYS)))
    missing = list(stats_summary.get("missing_confirmatory_keys", []))

    gate_ok = bool((p2_gate_result or {}).get("p2_formal_authorized", False))
    if not gate_ok:
        return (
            f"P2 formal QFES runs are currently not authorized by `P2_GATE_RESULT.json`. "
            f"Only {n_avail}/{n_tot} pre-registered confirmatory comparisons are available; "
            f"missing: {', '.join(missing[:6])}{'...' if len(missing) > 6 else ''}."
        )
    if stats_summary.get("family_complete"):
        return (
            f"P2 dev300 gate is authorized (`p2_formal_authorized=true`) and all {n_tot}/{n_tot} "
            "pre-registered confirmatory comparisons are complete with full-family Holm-Bonferroni control."
        )
    return (
        f"P2 dev300 gate is authorized (`p2_formal_authorized=true`) and formal QFES results are "
        f"accumulating ({n_avail}/{n_tot} pre-registered confirmatory comparisons currently testable; "
        f"{len(missing)} remaining, e.g., {', '.join(missing[:5])}). "
        "Available-subset Holm values are interim; conservative full-25-family Holm sensitivity is reported alongside."
    )
