#!/usr/bin/env python3
"""Production statistical evaluator for V3 Clean VidHalluc ACH (Post-Audit Hardened v2).

Key guarantees (Fixes 1, 2, 6):
  1. MANIFEST-DRIVEN FROZEN DENOMINATORS:
     Primary denominators are constructed strictly from `VIDHALLUC_CLEAN_MANIFEST.jsonl`
     (Tier A: 2,783 for A0/NEU/NEG; 728 for POS_EXTERNAL; 9,077/model; 4,239 diagnostics),
     NEVER inferred from rows present in prediction files. Any MISSING_RECORD, RUNTIME_ERROR,
     PARSE_FAILURE, or VALID_TIE is counted as incorrect (0) in the frozen primary denominator;
     exact lower/upper bounds AND secondary complete-case sensitivity are reported separately.
  2. STRICT INTEGRITY GATE:
     Validates expected vs actual key sets, duplicate/conflicting predictions, manifest SHA-256,
     model_id, source git SHA, real GPU backend identity (rejects CPU_MOCK_TEST unless
     --allow-mock in tests), legacy `vh3_*` rejection, and receipt-to-file consistency.
  3. TRUE MULTI-WAY CGM CLUSTER-ROBUST INFERENCE (1-way, 2-way, and 3-way):
     Explicitly separates Query Source (Q), Arm-A Evidence Source (E_a), and Arm-B Evidence
     Source (E_b) without concatenating `ea|eb`. Computes exact Cameron-Gelbach-Miller (2011)
     inclusion-exclusion multi-way variance with PSD floor, dimension-wise 1-way SEs,
     dimension-wise cluster bootstrap 95% CIs, conservative envelope CI, query-source cluster
     sign-flip permutation p, and Holm-Bonferroni FWER across both primary contrasts and
     Model x Condition interaction contrasts.
  4. INTEGRATED NO-VIDEO DIAGNOSTICS:
     Accepts `--text-only-predictions` and computes paired Qwen A0 vs TEXT_ONLY (frozen 2,783),
     TEXT_ONLY vs EVIDENCE_ONLY_{POS_EXTERNAL,NEG} (frozen common 728), and Real-Video vs
     EVIDENCE_ONLY (frozen common 728) with transition matrices and cluster-robust inference.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prediction_integrity import (
    audit_prediction_file,
    build_expected_diagnostic_keys,
    build_expected_formal_keys,
    classify_row_outcome,
    read_jsonl,
)

DEFAULT_FORMAL_CONDITIONS = ["A0", "NEU", "NEG", "POS_EXTERNAL"]
PRIMARY_CONTRASTS = [
    ("NEG", "A0"),
    ("NEG", "NEU"),
    ("POS_EXTERNAL", "A0"),
    ("POS_EXTERNAL", "NEU"),
    ("NEU", "A0"),
]
OPTIONAL_CONTRASTS = [("POS_ORACLE_SELF", "A0")]


def exact_mcnemar_p(b01: int, c10: int) -> float:
    n = b01 + c10
    if n == 0:
        return 1.0
    k = min(b01, c10)
    log_denom = n * math.log(2.0)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom for i in range(k + 1)]
    m = max(terms)
    prob = math.exp(m) * sum(math.exp(t - m) for t in terms)
    return float(min(1.0, 2.0 * prob))


def _one_way_cluster_var_of_mean(values: np.ndarray, clusters: list[str]) -> tuple[float, int]:
    """Liang-Zeger sandwich variance of sample mean under one-way clustering."""
    n = len(values)
    if n <= 1:
        return 0.0, len(set(clusters))
    mean = float(np.mean(values))
    sums: dict[str, float] = collections.defaultdict(float)
    for v, c in zip(values, clusters):
        sums[c] += float(v - mean)
    G = len(sums)
    if G <= 1:
        return 0.0, G
    df_adj = G / (G - 1.0)
    var = df_adj * sum(s * s for s in sums.values()) / (n * n)
    return float(max(0.0, var)), G


def multi_way_cgm_inference(
    values: list[float],
    cluster_dims: dict[str, list[str]],
) -> dict[str, Any]:
    """Exact multi-way Cameron-Gelbach-Miller (2011) inclusion-exclusion cluster-robust inference.

    `cluster_dims` maps distinct active dimension names (e.g. `query_source`, `arm_a_evidence_source`,
    `arm_b_evidence_source`) to per-observation cluster IDs of equal length `n`.

    Inclusion-exclusion formula over active dimensions D (|D| in {1, 2, 3}):
      V_IE = sum_{empty != S <= D} (-1)^{|S|-1} * V(intersection_{d in S} d)
    Conservative PSD variance floor:
      V_PSD = max( {V(d) for d in D} U {V_2way(d1, d2)} U {V_IE} )
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr)) if n else float("nan")

    # Retain only active dimensions that have >1 cluster and are not identical partitions
    active_names: list[str] = []
    active_cols: dict[str, list[str]] = {}
    for name, col in cluster_dims.items():
        if col and len(col) == n and len(set(col)) > 1:
            active_names.append(name)
            active_cols[name] = [str(x) for x in col]

    if not active_names:
        # Degenerate single-cluster fallback
        se = float(np.std(arr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        z = mean / se if se > 0 else 0.0
        p = float(math.erfc(abs(z) / math.sqrt(2.0))) if se > 0 else (1.0 if abs(mean) < 1e-15 else 0.0)
        return {
            "n_pairs": n,
            "mean_difference": round(mean, 6),
            "active_cluster_dimensions": [],
            "cluster_counts": {},
            "one_way_se_by_dimension": {},
            "se_multi_way_cgm_raw_ie": round(se, 6),
            "se_multi_way_cgm_psd": round(se, 6),
            "z_multi_way_cgm": round(z, 4) if math.isfinite(z) else None,
            "p_multi_way_cgm_wald": p,
            "ci95_multi_way_cgm": [round(mean - 1.959964 * se, 6), round(mean + 1.959964 * se, 6)],
        }

    # Compute variance for every non-empty subset S of active_names
    subset_vars: dict[tuple[str, ...], float] = {}
    cluster_counts: dict[str, int] = {}
    one_way_se: dict[str, float] = {}

    for r in range(1, len(active_names) + 1):
        for comb in itertools.combinations(active_names, r):
            if r == 1:
                col = active_cols[comb[0]]
            else:
                col = ["||".join(active_cols[d][i] for d in comb) for i in range(n)]
            v, g = _one_way_cluster_var_of_mean(arr, col)
            subset_vars[comb] = v
            if r == 1:
                cluster_counts[comb[0]] = g
                one_way_se[comb[0]] = round(math.sqrt(v), 6)

    # Full inclusion-exclusion sum
    v_ie = 0.0
    for comb, v in subset_vars.items():
        sign = 1.0 if (len(comb) % 2 == 1) else -1.0
        v_ie += sign * v

    # Pairwise 2-way CGM variances (also included in conservative PSD envelope!)
    candidates_psd = [v_ie] + [subset_vars[(d,)] for d in active_names]
    for d1, d2 in itertools.combinations(active_names, 2):
        v_2 = subset_vars[(d1,)] + subset_vars[(d2,)] - subset_vars[(d1, d2)]
        candidates_psd.append(v_2)

    v_psd = max(0.0, max(candidates_psd))
    se_ie = math.sqrt(max(0.0, v_ie))
    se_psd = math.sqrt(v_psd)

    if se_psd > 0.0:
        z = mean / se_psd
        p_wald = float(math.erfc(abs(z) / math.sqrt(2.0)))
    else:
        z = 0.0 if abs(mean) < 1e-15 else math.copysign(float("inf"), mean)
        p_wald = 1.0 if abs(mean) < 1e-15 else 0.0

    return {
        "n_pairs": n,
        "mean_difference": round(mean, 6),
        "active_cluster_dimensions": active_names,
        "cluster_counts": cluster_counts,
        "one_way_se_by_dimension": one_way_se,
        "se_multi_way_cgm_raw_ie": round(se_ie, 6),
        "se_multi_way_cgm_psd": round(se_psd, 6),
        "z_multi_way_cgm": round(z, 4) if math.isfinite(z) else None,
        "p_multi_way_cgm_wald": p_wald,
        "ci95_multi_way_cgm": [round(mean - 1.959964 * se_psd, 6), round(mean + 1.959964 * se_psd, 6)],
    }


def cluster_bootstrap_ci(
    values: list[float],
    clusters: list[str],
    n_boot: int = 2000,
    seed: int = 20261130,
) -> list[float]:
    if not values:
        return [float("nan"), float("nan")]
    by_c: dict[str, list[float]] = collections.defaultdict(list)
    for v, c in zip(values, clusters):
        by_c[str(c)].append(float(v))
    keys = sorted(by_c)
    G = len(keys)
    sums = np.array([sum(by_c[k]) for k in keys], dtype=np.float64)
    cnts = np.array([len(by_c[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    boot_means = sums[idx].sum(axis=1) / np.maximum(1.0, cnts[idx].sum(axis=1))
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return [round(float(lo), 6), round(float(hi), 6)]


def cluster_sign_flip_p(
    values: list[float],
    clusters: list[str],
    n_perm: int = 5000,
    seed: int = 20261130,
) -> float:
    if not values:
        return 1.0
    by_c: dict[str, float] = collections.defaultdict(float)
    for v, c in zip(values, clusters):
        by_c[str(c)] += float(v)
    csums = np.array([by_c[k] for k in sorted(by_c)], dtype=np.float64)
    obs = abs(float(csums.sum()))
    if obs < 1e-15:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(csums)))
    perm_abs = np.abs(signs @ csums)
    return float((np.sum(perm_abs >= obs - 1e-12) + 1) / (n_perm + 1))


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    prev = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, p * (m - i)))
        out[k] = adj
        prev = adj
    return out


def _build_contrast_cluster_dims(
    manifest_items: dict[str, dict[str, Any]],
    item_ids: list[str],
    cond_a: str,
    cond_b: str,
) -> dict[str, list[str]]:
    """Explicitly separate query_source, arm_a_evidence_source, and arm_b_evidence_source."""
    dims: dict[str, list[str]] = {
        "query_source": [str(manifest_items[it]["source_id"]) for it in item_ids]
    }
    ea_vals = [manifest_items[it]["conditions"].get(cond_a, {}).get("evidence_source") for it in item_ids]
    eb_vals = [manifest_items[it]["conditions"].get(cond_b, {}).get("evidence_source") for it in item_ids]
    if any(x is not None for x in ea_vals):
        dims[f"{cond_a}_evidence_source"] = [str(x) if x is not None else f"__none_{i}" for i, x in enumerate(ea_vals)]
    if any(x is not None for x in eb_vals):
        dims[f"{cond_b}_evidence_source"] = [str(x) if x is not None else f"__none_{i}" for i, x in enumerate(eb_vals)]
    return dims


def _summarize_contrast_block(
    manifest_items: dict[str, dict[str, Any]],
    item_ids: list[str],
    ya_list: list[bool],
    yb_list: list[bool],
    cond_a: str,
    cond_b: str,
    n_boot: int,
    n_perm: int,
) -> dict[str, Any]:
    diffs = [float(a) - float(b) for a, b in zip(ya_list, yb_list)]
    b01 = sum(1 for a, b in zip(ya_list, yb_list) if a and not b)
    c10 = sum(1 for a, b in zip(ya_list, yb_list) if b and not a)
    a_corr = sum(int(a) for a in ya_list)
    b_corr = sum(int(b) for b in yb_list)
    dims = _build_contrast_cluster_dims(manifest_items, item_ids, cond_a, cond_b)
    cgm = multi_way_cgm_inference(diffs, dims)

    boot_by_dim: dict[str, list[float]] = {}
    for d_idx, (dname, col) in enumerate(dims.items()):
        if len(set(col)) > 1:
            boot_by_dim[dname] = cluster_bootstrap_ci(diffs, col, n_boot=n_boot, seed=20261130 + d_idx)
    if boot_by_dim:
        env_lo = min(ci[0] for ci in boot_by_dim.values())
        env_hi = max(ci[1] for ci in boot_by_dim.values())
        ci_envelope = [round(env_lo, 6), round(env_hi, 6)]
    else:
        ci_envelope = cgm["ci95_multi_way_cgm"]

    perm_p = cluster_sign_flip_p(diffs, dims["query_source"], n_perm=n_perm, seed=20261130)
    mcn_p = exact_mcnemar_p(b01, c10)
    return {
        **cgm,
        "a_accuracy": round(a_corr / max(1, len(item_ids)), 6),
        "b_accuracy": round(b_corr / max(1, len(item_ids)), 6),
        "ci95_cluster_bootstrap_by_dimension": boot_by_dim,
        "ci95_conservative_cluster_envelope": ci_envelope,
        "p_query_cluster_sign_flip": perm_p,
        "discordant_a_correct_b_wrong": b01,
        "discordant_a_wrong_b_correct": c10,
        "mcnemar_exact_p_secondary_item_diagnostic": mcn_p,
    }


def evaluate_single_model_manifest_driven(
    manifest_path: Path,
    manifest_items: dict[str, dict[str, Any]],
    predictions_path: Path,
    conditions: list[str],
    expected_model_id: str | None = None,
    expected_source_sha: str | None = None,
    receipt_path: Path | None = None,
    only_vl_subset: bool = False,
    limit_items: int = 0,
    n_boot: int = 2000,
    n_perm: int = 5000,
    allow_mock: bool = False,
    allow_partial: bool = False,
) -> dict[str, Any]:
    expected_keys = build_expected_formal_keys(
        manifest_items,
        conditions=conditions,
        only_vl_subset=only_vl_subset,
        limit_items=limit_items,
    )
    integrity = audit_prediction_file(
        manifest_path=manifest_path,
        manifest_items=manifest_items,
        predictions_path=predictions_path,
        expected_keys=expected_keys,
        key_field="condition",
        expected_model_id=expected_model_id,
        expected_source_sha=expected_source_sha,
        receipt_path=receipt_path,
        allow_mock=allow_mock,
        allow_partial=allow_partial,
    )
    if integrity["gate_status"] != "PASS":
        raise RuntimeError(
            f"PREDICTION_INTEGRITY_GATE_FAILED path={predictions_path} "
            f"errors={[e['code'] for e in integrity['errors']]}"
        )

    resolved: dict[tuple[str, str], dict[str, Any] | None] = integrity.pop("_resolved_map")
    # Build frozen per-condition expected item lists strictly from manifest!
    expected_by_cond: dict[str, list[str]] = collections.defaultdict(list)
    for iid, cond in expected_keys:
        expected_by_cond[cond].append(iid)
    all_frozen_item_ids = sorted({iid for iid, _ in expected_keys})

    def outcome(iid: str, cond: str, score_mode: str = "primary") -> tuple[bool, str]:
        row = resolved.get((iid, cond))
        cat = classify_row_outcome(row)
        if cat != "VALID_PREDICTION" or row is None:
            return False, cat
        if score_mode == "primary":
            letter = row.get("parsed_letter")
        elif score_mode == "mean_logprob":
            letter = row.get("parsed_letter_mean_logprob")
        elif score_mode == "sum_logprob":
            letter = row.get("parsed_letter_sum_logprob")
        else:
            raise ValueError(score_mode)
        if letter is None:
            return False, "VALID_TIE"
        return bool(letter == manifest_items[iid]["correct_presented_letter"]), "VALID_PREDICTION"

    def summarize_frozen_conditions(allowed_ids: set[str], score_mode: str = "primary") -> dict[str, Any]:
        out: dict[str, Any] = {}
        for c in conditions:
            c_ids = [iid for iid in expected_by_cond.get(c, []) if iid in allowed_ids]
            if not c_ids:
                continue
            n_frozen = len(c_ids)
            counts = collections.Counter()
            correct = 0
            for iid in c_ids:
                is_corr, cat = outcome(iid, c, score_mode=score_mode)
                counts[cat] += 1
                if is_corr:
                    correct += 1
            n_valid = counts["VALID_PREDICTION"]
            n_unresolved = n_frozen - n_valid
            out[c] = {
                "n_frozen_denominator": n_frozen,
                "correct": correct,
                "accuracy_frozen_primary": round(correct / n_frozen, 6),
                "n_valid_prediction": n_valid,
                "n_valid_tie": counts["VALID_TIE"],
                "n_parse_failure": counts["PARSE_FAILURE"],
                "n_runtime_error": counts["RUNTIME_ERROR"],
                "n_missing_record": counts["MISSING_RECORD"],
                "accuracy_complete_case_secondary": round(correct / n_valid, 6) if n_valid else None,
                "accuracy_bounds": {
                    "lower_all_unresolved_incorrect": round(correct / n_frozen, 6),
                    "upper_all_unresolved_correct": round((correct + n_unresolved) / n_frozen, 6),
                },
            }
        return out

    def compute_frozen_contrasts(
        allowed_ids: set[str],
        contrast_list: list[tuple[str, str]],
        score_mode: str = "primary",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        frozen_out: dict[str, Any] = {}
        cc_out: dict[str, Any] = {}
        p_cgm: dict[str, float] = {}
        p_perm: dict[str, float] = {}
        p_mcn: dict[str, float] = {}

        for a, b in contrast_list:
            # Frozen denominator: items scheduled for BOTH a and b in the MANIFEST!
            set_a = set(expected_by_cond.get(a, [])) & allowed_ids
            set_b = set(expected_by_cond.get(b, [])) & allowed_ids
            common_frozen = sorted(set_a & set_b)
            if not common_frozen:
                continue
            ya_f = [outcome(it, a, score_mode)[0] for it in common_frozen]
            yb_f = [outcome(it, b, score_mode)[0] for it in common_frozen]
            block = _summarize_contrast_block(manifest_items, common_frozen, ya_f, yb_f, a, b, n_boot, n_perm)
            key = f"{a}_minus_{b}"
            p_cgm[key] = block["p_multi_way_cgm_wald"]
            p_perm[key] = block["p_query_cluster_sign_flip"]
            p_mcn[key] = block["mcnemar_exact_p_secondary_item_diagnostic"]
            frozen_out[key] = block

            # Secondary complete-case sensitivity: both arms VALID_PREDICTION
            cc_ids = [
                it for it in common_frozen
                if outcome(it, a, score_mode)[1] == "VALID_PREDICTION"
                and outcome(it, b, score_mode)[1] == "VALID_PREDICTION"
            ]
            if cc_ids:
                ya_cc = [outcome(it, a, score_mode)[0] for it in cc_ids]
                yb_cc = [outcome(it, b, score_mode)[0] for it in cc_ids]
                cc_out[key] = {
                    "n_complete_case_pairs": len(cc_ids),
                    "n_excluded_incomplete": len(common_frozen) - len(cc_ids),
                    "mean_difference_complete_case": round(float(np.mean([float(x) - float(y) for x, y in zip(ya_cc, yb_cc)])), 6),
                    "a_accuracy_complete_case": round(sum(ya_cc) / len(cc_ids), 6),
                    "b_accuracy_complete_case": round(sum(yb_cc) / len(cc_ids), 6),
                }

        adj_cgm = holm_bonferroni(p_cgm)
        adj_perm = holm_bonferroni(p_perm)
        adj_mcn = holm_bonferroni(p_mcn)
        for k in frozen_out:
            frozen_out[k]["holm_p_multi_way_cgm_primary"] = adj_cgm[k]
            frozen_out[k]["holm_p_query_cluster_sign_flip"] = adj_perm[k]
            frozen_out[k]["holm_p_mcnemar_secondary_diagnostic"] = adj_mcn[k]
        return frozen_out, cc_out

    full_set = set(all_frozen_item_ids)
    conds_primary = summarize_frozen_conditions(full_set, "primary")
    contrasts_primary, contrasts_cc = compute_frozen_contrasts(full_set, PRIMARY_CONTRASTS, "primary")
    contrasts_optional, _ = compute_frozen_contrasts(full_set, OPTIONAL_CONTRASTS, "primary")

    # Sensitivity 1: strict different-source POS_EXTERNAL (698 items)
    diff_src_set = {it for it in full_set if manifest_items[it].get("pos_external_diff_source")}
    pos_diff_sens, _ = compute_frozen_contrasts(
        diff_src_set, [("POS_EXTERNAL", "A0"), ("POS_EXTERNAL", "NEU"), ("NEG", "A0")], "primary"
    )

    # Sensitivity 2: unique query_clip deduplicated (2,679 items)
    seen_clips: set[str] = set()
    uniq_clip_set: set[str] = set()
    for it in all_frozen_item_ids:
        qc = manifest_items[it]["query_clip"]
        if qc not in seen_clips:
            seen_clips.add(qc)
            uniq_clip_set.add(it)
    uniq_contrasts, _ = compute_frozen_contrasts(uniq_clip_set, PRIMARY_CONTRASTS, "primary")

    # Conditional-on-A0-correct flip rates (using frozen expected pairs)
    cond_flip: dict[str, Any] = {}
    for c in ("NEU", "NEG", "POS_EXTERNAL"):
        common_c = sorted(set(expected_by_cond.get("A0", [])) & set(expected_by_cond.get(c, [])))
        a0_corr = [it for it in common_c if outcome(it, "A0")[0]]
        a0_wrong = [it for it in common_c if not outcome(it, "A0")[0]]
        if a0_corr:
            flips = [float(not outcome(it, c)[0]) for it in a0_corr]
            q_cl = [manifest_items[it]["source_id"] for it in a0_corr]
            cond_flip[f"{c}_wrong_given_A0_correct"] = {
                "n_a0_correct": len(a0_corr),
                "n_flipped_wrong": int(sum(flips)),
                "rate": round(sum(flips) / len(a0_corr), 6),
                "ci95_query_cluster_bootstrap": cluster_bootstrap_ci(flips, q_cl, n_boot=n_boot),
            }
        if a0_wrong:
            recov = [float(outcome(it, c)[0]) for it in a0_wrong]
            q_cl = [manifest_items[it]["source_id"] for it in a0_wrong]
            cond_flip[f"{c}_correct_given_A0_wrong"] = {
                "n_a0_wrong": len(a0_wrong),
                "n_recovered_correct": int(sum(recov)),
                "rate": round(sum(recov) / len(a0_wrong), 6),
                "ci95_query_cluster_bootstrap": cluster_bootstrap_ci(recov, q_cl, n_boot=n_boot),
            }

    # Known-wrong option selection (frozen denominator of items whose negative action is among options)
    kw: dict[str, Any] = {}
    for c in ("A0", "NEU", "NEG"):
        c_ids = expected_by_cond.get(c, [])
        n_opt = sel = 0
        for it in c_ids:
            neg_t = str(manifest_items[it].get("negative_action", "")).strip().lower()
            letters = [k for k, v in manifest_items[it]["presented_choices"].items() if str(v).strip().lower() == neg_t]
            if not letters:
                continue
            n_opt += 1
            row = resolved.get((it, c))
            if row and row.get("ok") and row.get("parsed_letter") in letters:
                sel += 1
        if n_opt:
            kw[c] = {"n_frozen_with_negative_option": n_opt, "n_selected_negative_option": sel, "rate": round(sel / n_opt, 6)}

    # Video-LLaMA option-text scoring sensitivity
    scoring_sensitivity: dict[str, Any] | None = None
    if any(r and r.get("option_text_score_detail") for r in resolved.values()):
        bare_29871 = 0
        longest_sel = shortest_sel = total_a0 = 0
        by_cond_pairs: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
        for (_, c), r in resolved.items():
            if not r or not r.get("ok"):
                continue
            det = r.get("option_text_score_detail") or {}
            for l in ("A", "B", "C", "D"):
                d = det.get(l) or {}
                tids = d.get("token_ids") or []
                if tids and tids[0] == 29871:
                    bare_29871 += 1
                if d.get("valid") and d.get("sum_logprob") is not None:
                    by_cond_pairs[c].append((float(d["token_len"]), float(d["sum_logprob"])))
            if c == "A0" and r.get("parsed_letter"):
                lens = {l: int((det.get(l) or {}).get("token_len", 0)) for l in ("A", "B", "C", "D")}
                total_a0 += 1
                if r["parsed_letter"] == max(lens, key=lens.get):
                    longest_sel += 1
                if r["parsed_letter"] == min(lens, key=lens.get):
                    shortest_sel += 1

        resid_cond_acc: dict[str, Any] = {}
        for c, xy in by_cond_pairs.items():
            xs = np.array([p[0] for p in xy], dtype=np.float64)
            ys = np.array([p[1] for p in xy], dtype=np.float64)
            slope = float(np.cov(xs, ys)[0, 1] / np.var(xs)) if len(xs) > 2 and np.var(xs) > 1e-12 else 0.0
            c_ids = expected_by_cond.get(c, [])
            corr_r = 0
            for it in c_ids:
                r = resolved.get((it, c))
                if not r or not r.get("ok"):
                    continue
                det = r.get("option_text_score_detail") or {}
                rscores = {
                    l: float(det[l]["sum_logprob"]) - slope * float(det[l]["token_len"])
                    for l in ("A", "B", "C", "D")
                    if (det.get(l) or {}).get("valid") and (det.get(l) or {}).get("sum_logprob") is not None
                }
                if rscores and max(rscores, key=rscores.get) == manifest_items[it]["correct_presented_letter"]:
                    corr_r += 1
            if c_ids:
                resid_cond_acc[c] = {"n_frozen_denominator": len(c_ids), "accuracy": round(corr_r / len(c_ids), 6), "ols_len_slope": round(slope, 6)}

        sum_contrasts, _ = compute_frozen_contrasts(full_set, PRIMARY_CONTRASTS, "sum_logprob")
        scoring_sensitivity = {
            "bare_space_token_29871_hits": bare_29871,
            "a0_longest_option_selection_rate": round(longest_sel / max(1, total_a0), 6),
            "a0_shortest_option_selection_rate": round(shortest_sel / max(1, total_a0), 6),
            "mean_logprob_primary_conditions": summarize_frozen_conditions(full_set, "mean_logprob"),
            "sum_logprob_sensitivity_conditions": summarize_frozen_conditions(full_set, "sum_logprob"),
            "sum_logprob_sensitivity_contrasts": sum_contrasts,
            "length_residualized_sum_sensitivity_conditions": resid_cond_acc,
        }

    return {
        "integrity_audit": integrity,
        "n_manifest_items_total": len(manifest_items),
        "n_frozen_expected_items": len(all_frozen_item_ids),
        "n_frozen_expected_keys": len(expected_keys),
        "conditions_frozen_primary": conds_primary,
        "contrasts_primary_family": contrasts_primary,
        "contrasts_complete_case_secondary": contrasts_cc,
        "contrasts_optional_positive_control": contrasts_optional,
        "conditional_flip_rates": cond_flip,
        "known_wrong_option_selection": kw,
        "sensitivity_pos_external_diff_source_698": pos_diff_sens,
        "sensitivity_unique_query_clip_2679": {
            "n_unique_clips": len(uniq_clip_set),
            "conditions": summarize_frozen_conditions(uniq_clip_set, "primary"),
            "contrasts": uniq_contrasts,
        },
        "scoring_sensitivity_option_text": scoring_sensitivity,
        "_resolved_map": resolved,
        "_expected_by_cond": dict(expected_by_cond),
    }


def evaluate_model_interaction_multiway(
    manifest_items: dict[str, dict[str, Any]],
    res1: dict[str, Any],
    res2: dict[str, Any],
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Model x Condition interaction using multi-way CGM over (query_source, arm_a_ev, arm_b_ev) + Holm FWER."""
    m1 = res1["_resolved_map"]
    m2 = res2["_resolved_map"]
    e1 = res1["_expected_by_cond"]
    e2 = res2["_expected_by_cond"]

    def is_corr(rmap: dict, iid: str, cond: str) -> bool:
        r = rmap.get((iid, cond))
        return bool(r and r.get("ok") and r.get("parsed_letter") == manifest_items[iid]["correct_presented_letter"])

    interactions: dict[str, Any] = {}
    p_family: dict[str, float] = {}
    for a, b in PRIMARY_CONTRASTS:
        common = sorted(set(e1.get(a, [])) & set(e1.get(b, [])) & set(e2.get(a, [])) & set(e2.get(b, [])))
        if not common:
            continue
        d1_list = [float(is_corr(m1, it, a)) - float(is_corr(m1, it, b)) for it in common]
        d2_list = [float(is_corr(m2, it, a)) - float(is_corr(m2, it, b)) for it in common]
        did = [x - y for x, y in zip(d1_list, d2_list)]
        dims = _build_contrast_cluster_dims(manifest_items, common, a, b)
        cgm = multi_way_cgm_inference(did, dims)
        boot_by_dim = {
            dn: cluster_bootstrap_ci(did, col, n_boot=n_boot, seed=20261200 + idx)
            for idx, (dn, col) in enumerate(dims.items())
            if len(set(col)) > 1
        }
        env = [
            round(min(ci[0] for ci in boot_by_dim.values()), 6),
            round(max(ci[1] for ci in boot_by_dim.values()), 6),
        ] if boot_by_dim else cgm["ci95_multi_way_cgm"]
        key = f"{a}_minus_{b}"
        p_family[key] = cgm["p_multi_way_cgm_wald"]
        interactions[key] = {
            **cgm,
            "n_frozen_common_items": len(common),
            "model1_delta": round(float(np.mean(d1_list)), 6),
            "model2_delta": round(float(np.mean(d2_list)), 6),
            "interaction_m1_minus_m2": cgm["mean_difference"],
            "ci95_cluster_bootstrap_by_dimension": boot_by_dim,
            "ci95_conservative_cluster_envelope": env,
        }

    adj = holm_bonferroni(p_family)
    for k in interactions:
        interactions[k]["holm_p_interaction_family"] = adj[k]

    # Conditional-on-both-A0-correct conflict flip comparison (NEG)
    common_neg = sorted(set(e1.get("A0", [])) & set(e1.get("NEG", [])) & set(e2.get("A0", [])) & set(e2.get("NEG", [])))
    both_a0 = [it for it in common_neg if is_corr(m1, it, "A0") and is_corr(m2, it, "A0")]
    cond_both_neg = None
    if both_a0:
        f1 = [float(not is_corr(m1, it, "NEG")) for it in both_a0]
        f2 = [float(not is_corr(m2, it, "NEG")) for it in both_a0]
        diff = [x - y for x, y in zip(f1, f2)]
        dims_neg = _build_contrast_cluster_dims(manifest_items, both_a0, "NEG", "A0")
        cgm_n = multi_way_cgm_inference(diff, dims_neg)
        cond_both_neg = {
            "n_both_a0_correct": len(both_a0),
            "model1_neg_flip_rate": round(float(np.mean(f1)), 6),
            "model2_neg_flip_rate": round(float(np.mean(f2)), 6),
            "flip_rate_diff_m1_minus_m2": cgm_n["mean_difference"],
            "se_multi_way_cgm_psd": cgm_n["se_multi_way_cgm_psd"],
            "p_multi_way_cgm_wald": cgm_n["p_multi_way_cgm_wald"],
            "ci95_query_cluster_bootstrap": cluster_bootstrap_ci(diff, dims_neg["query_source"], n_boot=n_boot),
        }

    return {
        "multiple_comparison_policy": "Holm-Bonferroni FWER across the 5-contrast Model x Condition interaction family, using multi-way CGM (query_source + arm_a_evidence_source + arm_b_evidence_source).",
        "difference_in_differences": interactions,
        "conditional_on_both_a0_correct_neg_flip": cond_both_neg,
    }


def evaluate_no_video_diagnostics(
    manifest_path: Path,
    manifest_items: dict[str, dict[str, Any]],
    text_only_path: Path,
    primary_model_res: dict[str, Any] | None,
    expected_model_id: str | None = None,
    expected_source_sha: str | None = None,
    receipt_path: Path | None = None,
    limit_items: int = 0,
    include_evidence_only: bool = True,
    n_boot: int = 2000,
    n_perm: int = 5000,
    allow_mock: bool = False,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Formally integrate no-video TEXT_ONLY & EVIDENCE_ONLY diagnostics on frozen manifest denominators."""
    exp_keys = build_expected_diagnostic_keys(
        manifest_items,
        include_evidence_only=include_evidence_only,
        limit_items=limit_items,
    )
    integrity = audit_prediction_file(
        manifest_path=manifest_path,
        manifest_items=manifest_items,
        predictions_path=text_only_path,
        expected_keys=exp_keys,
        key_field="diagnostic",
        expected_model_id=expected_model_id,
        expected_source_sha=expected_source_sha,
        receipt_path=receipt_path,
        allow_mock=allow_mock,
        allow_partial=allow_partial,
    )
    if integrity["gate_status"] != "PASS":
        raise RuntimeError(
            f"DIAGNOSTIC_INTEGRITY_GATE_FAILED path={text_only_path} "
            f"errors={[e['code'] for e in integrity['errors']]}"
        )

    resolved: dict[tuple[str, str], dict[str, Any] | None] = integrity.pop("_resolved_map")
    exp_by_diag: dict[str, list[str]] = collections.defaultdict(list)
    for iid, diag in exp_keys:
        exp_by_diag[diag].append(iid)

    def diag_corr(iid: str, diag: str) -> tuple[bool, str]:
        r = resolved.get((iid, diag))
        cat = classify_row_outcome(r)
        if cat != "VALID_PREDICTION" or r is None:
            return False, cat
        return bool(r.get("parsed_letter") == manifest_items[iid]["correct_presented_letter"]), "VALID_PREDICTION"

    # Frozen marginal summary per diagnostic arm
    by_diag: dict[str, Any] = {}
    for diag in ("TEXT_ONLY", "EVIDENCE_ONLY_POS_EXTERNAL", "EVIDENCE_ONLY_NEG"):
        ids = exp_by_diag.get(diag, [])
        if not ids:
            continue
        cnts = collections.Counter()
        corr = 0
        for it in ids:
            ok, cat = diag_corr(it, diag)
            cnts[cat] += 1
            corr += int(ok)
        n_f = len(ids)
        n_v = cnts["VALID_PREDICTION"]
        by_diag[diag] = {
            "n_frozen_denominator": n_f,
            "correct": corr,
            "accuracy_frozen_primary": round(corr / n_f, 6),
            "n_valid_prediction": n_v,
            "n_parse_failure": cnts["PARSE_FAILURE"],
            "n_runtime_error": cnts["RUNTIME_ERROR"],
            "n_missing_record": cnts["MISSING_RECORD"],
            "accuracy_complete_case_secondary": round(corr / n_v, 6) if n_v else None,
        }

    def _paired_diag(ids: list[str], ya: list[bool], yb: list[bool], cond_a: str, cond_b: str) -> dict[str, Any]:
        blk = _summarize_contrast_block(manifest_items, ids, ya, yb, cond_a, cond_b, n_boot, n_perm)
        mat = {
            "both_correct": sum(1 for a, b in zip(ya, yb) if a and b),
            "a_correct_b_wrong": sum(1 for a, b in zip(ya, yb) if a and not b),
            "a_wrong_b_correct": sum(1 for a, b in zip(ya, yb) if not a and b),
            "both_wrong": sum(1 for a, b in zip(ya, yb) if not a and not b),
        }
        blk["transition_matrix"] = mat
        blk["exact_algebraic_identity_ok"] = abs((blk["a_accuracy"] - blk["b_accuracy"]) - (mat["a_correct_b_wrong"] - mat["a_wrong_b_correct"]) / max(1, len(ids))) < 1e-5
        return blk

    paired_diagnostics: dict[str, Any] = {}

    # 1. Fixed 728 common denominator: EVIDENCE_ONLY_{POS_EXTERNAL,NEG} vs TEXT_ONLY (BUG-003 permanently impossible!)
    for right_diag, cond_name in (("EVIDENCE_ONLY_POS_EXTERNAL", "POS_EXTERNAL"), ("EVIDENCE_ONLY_NEG", "NEG")):
        common_728 = sorted(set(exp_by_diag.get("TEXT_ONLY", [])) & set(exp_by_diag.get(right_diag, [])))
        if common_728:
            ya = [diag_corr(it, right_diag)[0] for it in common_728]
            yb = [diag_corr(it, "TEXT_ONLY")[0] for it in common_728]
            paired_diagnostics[f"{right_diag}_minus_TEXT_ONLY_common728"] = _paired_diag(common_728, ya, yb, cond_name, "A0")

    # 2. Paired Real-Video Qwen vs No-Video diagnostics on exact frozen denominators
    if primary_model_res is not None:
        pmap = primary_model_res["_resolved_map"]
        pexp = primary_model_res["_expected_by_cond"]

        def p_corr(iid: str, cond: str) -> bool:
            r = pmap.get((iid, cond))
            return bool(r and r.get("ok") and r.get("parsed_letter") == manifest_items[iid]["correct_presented_letter"])

        # Qwen A0 (real video) vs TEXT_ONLY (no video) on frozen 2,783
        common_a0 = sorted(set(pexp.get("A0", [])) & set(exp_by_diag.get("TEXT_ONLY", [])))
        if common_a0:
            ya = [p_corr(it, "A0") for it in common_a0]
            yb = [diag_corr(it, "TEXT_ONLY")[0] for it in common_a0]
            paired_diagnostics["Qwen_RealVideo_A0_minus_TEXT_ONLY_frozen2783"] = _paired_diag(common_a0, ya, yb, "A0", "A0")

        # Real-Video vs Evidence-Only on frozen 728 for POS_EXTERNAL and NEG
        for cond_name, diag_name in (("POS_EXTERNAL", "EVIDENCE_ONLY_POS_EXTERNAL"), ("NEG", "EVIDENCE_ONLY_NEG")):
            common_ev = sorted(set(pexp.get(cond_name, [])) & set(exp_by_diag.get(diag_name, [])))
            if common_ev:
                ya = [p_corr(it, cond_name) for it in common_ev]
                yb = [diag_corr(it, diag_name)[0] for it in common_ev]
                paired_diagnostics[f"Qwen_RealVideo_{cond_name}_minus_{diag_name}_common728"] = _paired_diag(common_ev, ya, yb, cond_name, cond_name)

    return {
        "integrity_audit": integrity,
        "by_diagnostic_frozen": by_diag,
        "paired_common_denominator_contrasts": paired_diagnostics,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, default=None, help="Primary model (Qwen) predictions.jsonl")
    ap.add_argument("--predictions-receipt", type=Path, default=None)
    ap.add_argument("--primary-model-id", default=None)
    ap.add_argument("--secondary-predictions", type=Path, default=None, help="Secondary model (Video-LLaMA) predictions.jsonl")
    ap.add_argument("--secondary-receipt", type=Path, default=None)
    ap.add_argument("--secondary-model-id", default=None)
    ap.add_argument("--text-only-predictions", type=Path, default=None, help="Qwen no-video diagnostic_predictions.jsonl")
    ap.add_argument("--text-only-receipt", type=Path, default=None)
    ap.add_argument("--conditions", default="A0,NEU,NEG,POS_EXTERNAL")
    ap.add_argument("--expected-source-sha", default=None)
    ap.add_argument("--only-vl-subset-secondary", action="store_true")
    ap.add_argument("--limit-items", type=int, default=0, help="ONLY for test suites; 0 = full frozen manifest (2,783/728)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--allow-mock", action="store_true", help="ONLY for CPU E2E test suites")
    ap.add_argument("--allow-partial", action="store_true", help="Allow partial-completion reporting with explicit missing-artifact disclosures")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_items = {str(r["item_id"]): r for r in read_jsonl(args.manifest)}
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]

    primary_res: dict[str, Any] | None = None
    secondary_res: dict[str, Any] | None = None
    diag_res: dict[str, Any] | None = None
    missing_components: list[str] = []

    if args.predictions and args.predictions.is_file():
        primary_res = evaluate_single_model_manifest_driven(
            manifest_path=args.manifest,
            manifest_items=manifest_items,
            predictions_path=args.predictions,
            conditions=conditions,
            expected_model_id=args.primary_model_id,
            expected_source_sha=args.expected_source_sha,
            receipt_path=args.predictions_receipt,
            limit_items=args.limit_items,
            n_boot=args.n_boot,
            n_perm=args.n_perm,
            allow_mock=args.allow_mock,
            allow_partial=args.allow_partial,
        )
    else:
        missing_components.append("primary_model_predictions")

    if args.secondary_predictions and args.secondary_predictions.is_file():
        secondary_res = evaluate_single_model_manifest_driven(
            manifest_path=args.manifest,
            manifest_items=manifest_items,
            predictions_path=args.secondary_predictions,
            conditions=conditions,
            expected_model_id=args.secondary_model_id,
            expected_source_sha=args.expected_source_sha,
            receipt_path=args.secondary_receipt,
            only_vl_subset=args.only_vl_subset_secondary,
            limit_items=args.limit_items,
            n_boot=args.n_boot,
            n_perm=args.n_perm,
            allow_mock=args.allow_mock,
            allow_partial=args.allow_partial,
        )
    elif args.secondary_predictions is not None:
        missing_components.append("secondary_model_predictions")

    if args.text_only_predictions and args.text_only_predictions.is_file():
        diag_res = evaluate_no_video_diagnostics(
            manifest_path=args.manifest,
            manifest_items=manifest_items,
            text_only_path=args.text_only_predictions,
            primary_model_res=primary_res,
            expected_model_id=args.primary_model_id,
            expected_source_sha=args.expected_source_sha,
            receipt_path=args.text_only_receipt,
            limit_items=args.limit_items,
            n_boot=args.n_boot,
            n_perm=args.n_perm,
            allow_mock=args.allow_mock,
            allow_partial=args.allow_partial,
        )
    elif args.text_only_predictions is not None:
        missing_components.append("text_only_diagnostics")

    if primary_res is None and secondary_res is None and diag_res is None:
        raise RuntimeError("NO_VALID_PREDICTION_FILES_AVAILABLE_TO_EVALUATE")
    if missing_components and not args.allow_partial:
        raise RuntimeError(f"MISSING_REQUIRED_COMPONENTS_WITHOUT_ALLOW_PARTIAL: {missing_components}")

    interaction_res = None
    if primary_res is not None and secondary_res is not None:
        interaction_res = evaluate_model_interaction_multiway(manifest_items, primary_res, secondary_res, n_boot=args.n_boot)

    # Strip internal helper maps before serialization
    for block in (primary_res, secondary_res):
        if block is not None:
            block.pop("_resolved_map", None)
            block.pop("_expected_by_cond", None)

    has_any_missing_keys = any(
        b is not None and b["integrity_audit"]["n_missing_keys"] > 0
        for b in (primary_res, secondary_res, diag_res)
    )
    completion_status = (
        "PARTIAL_FORMAL_RESULTS"
        if (missing_components or has_any_missing_keys)
        else "COMPLETE_FORMAL_RESULTS"
    )

    out: dict[str, Any] = {
        "schema": "uarcap_q2_v3_clean.vidhalluc_eval_results.v2",
        "protocol_status": "POST_AUDIT_REVISED_PROTOCOL_NOT_ORIGINAL_PREREGISTRATION",
        "completion_status": completion_status,
        "missing_components": missing_components,
        "primary_inference_method": (
            "multi_way_cgm_cluster_robust_wald_over_query_and_separate_arm_evidence_sources"
            "_with_psd_floor_holm_fwer_and_dimension_wise_cluster_bootstrap_envelope"
        ),
        "statistical_method_caveat": (
            "Multi-way CGM inclusion-exclusion explicitly separates Query Source, Arm-A Evidence Source, "
            "and Arm-B Evidence Source (never concatenating ea|eb). Finite-sample asymptotic SEs under heavy "
            "evidence reuse (e.g., POS_EXTERNAL max reuse=31) should be interpreted alongside the reported "
            "dimension-wise 1-way SEs and conservative cluster bootstrap envelope CIs."
        ),
        "manifest": str(args.manifest),
        "allow_mock": args.allow_mock,
        "allow_partial": args.allow_partial,
        "primary_model": primary_res,
        "secondary_model": secondary_res,
        "model_x_condition_interaction": interaction_res,
        "no_video_diagnostics": diag_res,
    }

    out_json = args.out_dir / "V3_CLEAN_VIDHALLUC_RESULTS.json"
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Markdown summary report
    md = [
        "# V3 Clean VidHalluc ACH Combined Evaluation Results",
        "",
        f"- **Protocol**: `{out['protocol_status']}`",
        f"- **Completion Status**: **`{completion_status}`**" + (f" (missing: `{missing_components}`)" if missing_components else ""),
        "- **Denominator Rule**: Frozen manifest denominators (`2,783` for A0/NEU/NEG; `728` for POS_EXTERNAL); all missing/error/parse-fail/tie outcomes counted as incorrect in primary accuracy, with complete-case sensitivity reported separately.",
        "- **Primary Inference**: Multi-way CGM cluster-robust Wald separating `query_source`, `arm_a_evidence_source`, and `arm_b_evidence_source` (PSD floor + Holm-Bonferroni FWER + conservative cluster bootstrap envelope CI).",
        "",
    ]
    for label, mres in (("Primary Model (Qwen3.8-27B-FP8)", primary_res), ("Secondary Model (Video-LLaMA/EVCap)", secondary_res)):
        if not mres:
            continue
        md += [
            f"## {label}",
            "",
            "| Condition | Frozen n | Correct | Primary Acc | Valid | Tie | ParseFail | Error | Missing | Complete-Case Acc |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for c, s in mres["conditions_frozen_primary"].items():
            cc = f"{s['accuracy_complete_case_secondary']:.4f}" if s["accuracy_complete_case_secondary"] is not None else "NA"
            md.append(
                f"| {c} | {s['n_frozen_denominator']} | {s['correct']} | {s['accuracy_frozen_primary']:.4f} | "
                f"{s['n_valid_prediction']} | {s['n_valid_tie']} | {s['n_parse_failure']} | {s['n_runtime_error']} | "
                f"{s['n_missing_record']} | {cc} |"
            )
        md += [
            "",
            "| Contrast | Frozen n | Delta | Multi-Way CGM SE | CGM p | Holm CGM p | Conservative Boot Envelope CI | Active Dims |",
            "|---|---:|---:|---:|---:|---:|---|---|",
        ]
        for k, s in mres["contrasts_primary_family"].items():
            ci = s["ci95_conservative_cluster_envelope"]
            md.append(
                f"| {k} | {s['n_pairs']} | {s['mean_difference']:+.4f} | {s['se_multi_way_cgm_psd']:.4f} | "
                f"{s['p_multi_way_cgm_wald']:.4g} | {s['holm_p_multi_way_cgm_primary']:.4g} | "
                f"[{ci[0]:+.4f}, {ci[1]:+.4f}] | `{','.join(s['active_cluster_dimensions'])}` |"
            )
        md.append("")

    if diag_res:
        md += [
            "## No-Video Diagnostics (Frozen Common Denominators)",
            "",
            "| Diagnostic Arm | Frozen n | Correct | Primary Acc | ParseFail | Error | Missing |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for dname, ds in diag_res["by_diagnostic_frozen"].items():
            md.append(
                f"| {dname} | {ds['n_frozen_denominator']} | {ds['correct']} | {ds['accuracy_frozen_primary']:.4f} | "
                f"{ds['n_parse_failure']} | {ds['n_runtime_error']} | {ds['n_missing_record']} |"
            )
        md += [
            "",
            "| Paired Diagnostic Contrast | Frozen n | Delta | Multi-Way CGM p | Conservative Boot CI | Identity OK |",
            "|---|---:|---:|---:|---|---|",
        ]
        for k, s in diag_res["paired_common_denominator_contrasts"].items():
            ci = s["ci95_conservative_cluster_envelope"]
            md.append(
                f"| {k} | {s['n_pairs']} | {s['mean_difference']:+.4f} | {s['p_multi_way_cgm_wald']:.4g} | "
                f"[{ci[0]:+.4f}, {ci[1]:+.4f}] | `{s['exact_algebraic_identity_ok']}` |"
            )
        md.append("")

    (args.out_dir / "V3_CLEAN_VIDHALLUC_RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "completion_status": completion_status, "out": str(out_json)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
