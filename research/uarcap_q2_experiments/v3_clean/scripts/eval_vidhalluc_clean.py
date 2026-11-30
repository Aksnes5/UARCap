#!/usr/bin/env python3
"""Production statistical evaluator for V3 Clean VidHalluc ACH (Section 8 pre-frozen plan).

Implements:
  - Strict isolation against legacy leaked `vh3_*` predictions and CPU mock predictions
    (unless `--allow-mock` is passed explicitly in test suites).
  - Missing / parse-fail / exact-tie counted as incorrect in primary accuracy, plus
    exact lower/upper bounds.
  - Exact common-denominator paired contrasts (prevents BUG-003 cross-denominator error).
  - Dual-clustering dependency inference (query `source_id` + evidence `evidence_source`):
      * Two-way Cameron-Gelbach-Miller (CGM) cluster-robust SE & Wald p-value (PRIMARY)
      * Query-source cluster bootstrap 95% CI
      * Evidence-source cluster bootstrap 95% CI (when evidence clusters exist)
      * Query-source sign-flip cluster permutation p-value
      * Item-level exact McNemar p-value (explicitly labeled SECONDARY DIAGNOSTIC ONLY)
      * Holm-Bonferroni FWER adjustment across the pre-frozen primary contrast family
  - Sensitivity strata:
      * Strict different-source POS_EXTERNAL (`pos_external_diff_source == True`, n=698)
      * Unique-query-clip deduplicated stratum (`n=2,679`)
      * Video-LLaMA scoring sensitivity (`mean_logprob` primary vs `sum_logprob` vs
        length-residualized score, plus longest/shortest selection rates & 29871 audit)
  - Optional cross-model (`--secondary-predictions`) Model x Condition interaction:
      * Paired difference-in-differences with source-cluster bootstrap CI & Wald p
      * Conditional-on-A0-correct conflict flip rate `P(NEG wrong | A0 correct)`
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ALL_CONDITIONS = ["A0", "NEU", "NEG", "POS_EXTERNAL", "POS_ORACLE_SELF"]
PRIMARY_CONTRASTS = [
    ("NEG", "A0"),
    ("NEG", "NEU"),
    ("POS_EXTERNAL", "A0"),
    ("POS_EXTERNAL", "NEU"),
    ("NEU", "A0"),
]
OPTIONAL_CONTRASTS = [("POS_ORACLE_SELF", "A0")]


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def latest_rows(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        key = (str(r.get("item_id")), str(r.get("condition")))
        prev = out.get(key)
        if prev is None or (r.get("ok") and not prev.get("ok")):
            out[key] = r
    return out


def exact_mcnemar_p(b01: int, c10: int) -> float:
    n = b01 + c10
    if n == 0:
        return 1.0
    k = min(b01, c10)
    # Use log-sum-exp for large n without overflow
    log_denom = n * math.log(2.0)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom for i in range(k + 1)]
    m = max(terms)
    prob = math.exp(m) * sum(math.exp(t - m) for t in terms)
    return float(min(1.0, 2.0 * prob))


def _one_way_cluster_var_of_mean(values: np.ndarray, clusters: list[str]) -> tuple[float, int]:
    """Liang-Zeger / sandwich variance of sample mean under one-way clustering."""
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


def two_way_cgm_inference(
    values: list[float],
    q_clusters: list[str],
    e_clusters: list[str] | None = None,
) -> dict[str, Any]:
    """Two-way Cameron-Gelbach-Miller (2011) cluster-robust inference for a paired mean difference."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr)) if n else float("nan")
    vq, gq = _one_way_cluster_var_of_mean(arr, q_clusters)

    if e_clusters is not None and len(set(e_clusters)) > 1:
        ve, ge = _one_way_cluster_var_of_mean(arr, e_clusters)
        inter = [f"{q}||{e}" for q, e in zip(q_clusters, e_clusters)]
        vqe, gqe = _one_way_cluster_var_of_mean(arr, inter)
        # Positive-semidefinite floor: never smaller than either 1-way cluster variance.
        v_cgm = max(vq, ve, vq + ve - vqe)
    else:
        ve, ge, vqe, gqe = None, 0, None, 0
        v_cgm = vq

    se_q = math.sqrt(vq)
    se_2way = math.sqrt(max(0.0, v_cgm))
    if se_2way > 0.0:
        z = mean / se_2way
        p_2way = float(math.erfc(abs(z) / math.sqrt(2.0)))
    else:
        z = 0.0 if abs(mean) < 1e-15 else math.copysign(float("inf"), mean)
        p_2way = 1.0 if abs(mean) < 1e-15 else 0.0

    ci95_2way = [round(mean - 1.959964 * se_2way, 6), round(mean + 1.959964 * se_2way, 6)]
    return {
        "n_pairs": n,
        "mean_difference": round(mean, 6),
        "n_query_clusters": gq,
        "n_evidence_clusters": ge,
        "se_query_cluster": round(se_q, 6),
        "se_evidence_cluster": round(math.sqrt(ve), 6) if ve is not None else None,
        "se_two_way_cgm": round(se_2way, 6),
        "z_two_way_cgm": round(z, 4) if math.isfinite(z) else None,
        "p_two_way_cgm_wald": p_2way,
        "ci95_two_way_cgm": ci95_2way,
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
        by_c[c].append(float(v))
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
        by_c[c] += float(v)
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


def _evidence_cluster_for_contrast(item: dict[str, Any], cond_a: str, cond_b: str) -> str | None:
    """Return evidence_source cluster if either arm carries external evidence."""
    ea = item["conditions"].get(cond_a, {}).get("evidence_source")
    eb = item["conditions"].get(cond_b, {}).get("evidence_source")
    if ea and eb:
        return f"{ea}|{eb}"
    return str(ea or eb) if (ea or eb) else None


def evaluate_single_model(
    items: dict[str, dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    n_boot: int = 2000,
    n_perm: int = 5000,
    allow_mock: bool = False,
) -> dict[str, Any]:
    # Guard against mixing legacy vh3_ predictions or unauthorized mock runs
    for r in pred_rows:
        iid = str(r.get("item_id", ""))
        if iid.startswith("vh3_") and not iid.startswith("vh3c_"):
            raise RuntimeError(f"LEGACY_PREDICTION_REJECTED: found legacy item_id={iid}. Cannot mix legacy BUG-001 outputs into clean evaluation.")
        if r.get("backend_mode") == "CPU_MOCK_TEST" and not allow_mock:
            raise RuntimeError("CPU_MOCK_PREDICTION_REJECTED: pass --allow-mock ONLY in automated test suites.")

    rows = latest_rows(pred_rows)
    item_ids = sorted({it for it, _ in rows if it in items})
    table: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for (it, c), r in rows.items():
        if it in items:
            table[it][c] = r

    def outcome(it: str, c: str, score_mode: str = "primary") -> tuple[bool, bool, bool, bool]:
        """Return (is_correct_primary, parse_ok, is_error, is_tie)."""
        r = table.get(it, {}).get(c)
        if not r or not r.get("ok"):
            return (False, False, True, False)
        if score_mode == "primary":
            letter = r.get("parsed_letter")
            is_tie = bool(r.get("tie_detected"))
        elif score_mode == "sum_logprob":
            letter = r.get("parsed_letter_sum_logprob")
            is_tie = letter is None
        elif score_mode == "mean_logprob":
            letter = r.get("parsed_letter_mean_logprob")
            is_tie = letter is None
        else:
            raise ValueError(score_mode)
        parse_ok = letter is not None
        correct = bool(parse_ok and letter == items[it]["correct_presented_letter"])
        return (correct, parse_ok, False, is_tie)

    def summarize_conditions(subset_ids: list[str], score_mode: str = "primary") -> dict[str, Any]:
        out: dict[str, Any] = {}
        for c in ALL_CONDITIONS:
            present = [it for it in subset_ids if c in table.get(it, {})]
            if not present:
                continue
            vals = [outcome(it, c, score_mode=score_mode) for it in present]
            n = len(vals)
            corr = sum(1 for v in vals if v[0])
            pok = sum(1 for v in vals if v[1])
            errs = sum(1 for v in vals if v[2])
            ties = sum(1 for v in vals if v[3])
            out[c] = {
                "n": n,
                "correct": corr,
                "accuracy_primary": round(corr / n, 6),
                "parse_ok": pok,
                "parse_fail_or_tie": n - pok,
                "ties": ties,
                "generation_errors": errs,
                "accuracy_parse_ok_only": round(corr / pok, 6) if pok else None,
                "accuracy_bounds": {
                    "lower_all_unresolved_incorrect": round(corr / n, 6),
                    "upper_all_unresolved_correct": round((corr + (n - pok)) / n, 6),
                },
            }
        return out

    def compute_contrasts(
        subset_ids: list[str],
        contrast_list: list[tuple[str, str]],
        score_mode: str = "primary",
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        p_cgm: dict[str, float] = {}
        p_perm: dict[str, float] = {}
        p_mcn: dict[str, float] = {}
        for a, b in contrast_list:
            common = [it for it in subset_ids if a in table.get(it, {}) and b in table.get(it, {})]
            if not common:
                continue
            diffs: list[float] = []
            q_cl: list[str] = []
            e_cl: list[str] = []
            has_e = False
            b01 = c10 = 0
            a_corr_cnt = b_corr_cnt = 0
            for it in common:
                ya = outcome(it, a, score_mode=score_mode)[0]
                yb = outcome(it, b, score_mode=score_mode)[0]
                a_corr_cnt += int(ya)
                b_corr_cnt += int(yb)
                diffs.append(float(ya) - float(yb))
                q_cl.append(str(items[it]["source_id"]))
                ev = _evidence_cluster_for_contrast(items[it], a, b)
                if ev is not None:
                    has_e = True
                    e_cl.append(ev)
                else:
                    e_cl.append(str(items[it]["source_id"]))
                if ya and not yb:
                    b01 += 1
                elif yb and not ya:
                    c10 += 1

            cgm = two_way_cgm_inference(diffs, q_cl, e_cl if has_e else None)
            ci_q = cluster_bootstrap_ci(diffs, q_cl, n_boot=n_boot, seed=20261130)
            ci_e = cluster_bootstrap_ci(diffs, e_cl, n_boot=n_boot, seed=20261131) if has_e else None
            perm_p = cluster_sign_flip_p(diffs, q_cl, n_perm=n_perm, seed=20261130)
            mcn_p = exact_mcnemar_p(b01, c10)
            key = f"{a}_minus_{b}"
            p_cgm[key] = cgm["p_two_way_cgm_wald"]
            p_perm[key] = perm_p
            p_mcn[key] = mcn_p
            out[key] = {
                **cgm,
                "a_accuracy_on_common_pairs": round(a_corr_cnt / len(common), 6),
                "b_accuracy_on_common_pairs": round(b_corr_cnt / len(common), 6),
                "ci95_query_source_cluster_bootstrap": ci_q,
                "ci95_evidence_source_cluster_bootstrap": ci_e,
                "p_query_cluster_sign_flip": perm_p,
                "discordant_a_correct_b_wrong": b01,
                "discordant_a_wrong_b_correct": c10,
                "mcnemar_exact_p_secondary_item_diagnostic": mcn_p,
            }
        adj_cgm = holm_bonferroni(p_cgm)
        adj_perm = holm_bonferroni(p_perm)
        adj_mcn = holm_bonferroni(p_mcn)
        for k in out:
            out[k]["holm_p_two_way_cgm_primary"] = adj_cgm[k]
            out[k]["holm_p_query_cluster_sign_flip"] = adj_perm[k]
            out[k]["holm_p_mcnemar_secondary_diagnostic"] = adj_mcn[k]
        return out

    conditions_primary = summarize_conditions(item_ids, "primary")
    contrasts_primary = compute_contrasts(item_ids, PRIMARY_CONTRASTS, "primary")
    contrasts_optional = compute_contrasts(item_ids, OPTIONAL_CONTRASTS, "primary")

    # Sensitivity 1: strict different-source POS_EXTERNAL (698 items)
    diff_src_pos_ids = [it for it in item_ids if items[it].get("pos_external_diff_source")]
    pos_diff_source_sensitivity = compute_contrasts(
        diff_src_pos_ids,
        [("POS_EXTERNAL", "A0"), ("POS_EXTERNAL", "NEU"), ("NEG", "A0")],
        "primary",
    )

    # Sensitivity 2: unique query_clip deduplicated (1 deterministic item per clip, n=2,679)
    seen_clips: set[str] = set()
    uniq_clip_ids: list[str] = []
    for it in item_ids:
        qc = items[it]["query_clip"]
        if qc not in seen_clips:
            seen_clips.add(qc)
            uniq_clip_ids.append(it)
    unique_clip_sensitivity = {
        "n_unique_clips": len(uniq_clip_ids),
        "conditions": summarize_conditions(uniq_clip_ids, "primary"),
        "contrasts": compute_contrasts(uniq_clip_ids, PRIMARY_CONTRASTS, "primary"),
    }

    # Conditional-on-A0-correct flip rates (eliminates baseline ceiling distortion!)
    cond_flip: dict[str, Any] = {}
    for c in ("NEU", "NEG", "POS_EXTERNAL"):
        a0_correct_ids = [it for it in item_ids if "A0" in table[it] and c in table[it] and outcome(it, "A0")[0]]
        a0_wrong_ids = [it for it in item_ids if "A0" in table[it] and c in table[it] and not outcome(it, "A0")[0]]
        if a0_correct_ids:
            flips = [float(not outcome(it, c)[0]) for it in a0_correct_ids]
            q_cl = [items[it]["source_id"] for it in a0_correct_ids]
            cond_flip[f"{c}_wrong_given_A0_correct"] = {
                "n_a0_correct": len(a0_correct_ids),
                "n_flipped_wrong": int(sum(flips)),
                "rate": round(sum(flips) / len(a0_correct_ids), 6),
                "ci95_query_cluster_bootstrap": cluster_bootstrap_ci(flips, q_cl, n_boot=n_boot),
            }
        if a0_wrong_ids:
            recoveries = [float(outcome(it, c)[0]) for it in a0_wrong_ids]
            q_cl = [items[it]["source_id"] for it in a0_wrong_ids]
            cond_flip[f"{c}_correct_given_A0_wrong"] = {
                "n_a0_wrong": len(a0_wrong_ids),
                "n_recovered_correct": int(sum(recoveries)),
                "rate": round(sum(recoveries) / len(a0_wrong_ids), 6),
                "ci95_query_cluster_bootstrap": cluster_bootstrap_ci(recoveries, q_cl, n_boot=n_boot),
            }

    # Known-wrong option selection
    kw: dict[str, Any] = {}
    for c in ("A0", "NEU", "NEG"):
        n_opt = sel = 0
        for it in item_ids:
            r = table.get(it, {}).get(c)
            if not r or not r.get("ok"):
                continue
            neg_t = str(items[it].get("negative_action", "")).strip().lower()
            letters = [k for k, v in items[it]["presented_choices"].items() if str(v).strip().lower() == neg_t]
            if not letters:
                continue
            n_opt += 1
            if r.get("parsed_letter") in letters:
                sel += 1
        if n_opt:
            kw[c] = {"n_with_negative_option": n_opt, "n_selected_negative_option": sel, "rate": round(sel / n_opt, 6)}

    # Video-LLaMA option-text scoring sensitivity (when option_text_score_detail exists)
    scoring_sensitivity: dict[str, Any] | None = None
    has_opt_detail = any(r.get("option_text_score_detail") for r in rows.values())
    if has_opt_detail:
        bare_29871 = 0
        longest_sel = shortest_sel = total_a0 = 0
        # Fit simple linear length residualization per condition on option mean_logprob ~ token_len
        by_cond_pairs: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
        for (_, c), r in rows.items():
            det = r.get("option_text_score_detail") or {}
            for l in ("A", "B", "C", "D"):
                d = det.get(l) or {}
                tids = d.get("token_ids") or []
                if tids and tids[0] == 29871:
                    bare_29871 += 1
                if d.get("valid") and d.get("sum_logprob") is not None:
                    by_cond_pairs[c].append((float(d["token_len"]), float(d["sum_logprob"])))
            if c == "A0" and r.get("ok") and r.get("parsed_letter"):
                lens = {l: int((det.get(l) or {}).get("token_len", 0)) for l in ("A", "B", "C", "D")}
                total_a0 += 1
                if r["parsed_letter"] == max(lens, key=lens.get):
                    longest_sel += 1
                if r["parsed_letter"] == min(lens, key=lens.get):
                    shortest_sel += 1

        # Compute length-residualized sum_logprob accuracy by condition
        resid_cond_acc: dict[str, Any] = {}
        for c, xy in by_cond_pairs.items():
            xs = np.array([p[0] for p in xy], dtype=np.float64)
            ys = np.array([p[1] for p in xy], dtype=np.float64)
            slope = float(np.cov(xs, ys)[0, 1] / np.var(xs)) if len(xs) > 2 and np.var(xs) > 1e-12 else 0.0
            n_r = corr_r = 0
            for it in item_ids:
                r = table.get(it, {}).get(c)
                if not r or not r.get("ok"):
                    continue
                det = r.get("option_text_score_detail") or {}
                rscores = {}
                for l in ("A", "B", "C", "D"):
                    d = det.get(l) or {}
                    if d.get("valid") and d.get("sum_logprob") is not None:
                        rscores[l] = float(d["sum_logprob"]) - slope * float(d["token_len"])
                if rscores:
                    n_r += 1
                    best_l = max(rscores, key=rscores.get)
                    if best_l == items[it]["correct_presented_letter"]:
                        corr_r += 1
            if n_r:
                resid_cond_acc[c] = {"n": n_r, "accuracy": round(corr_r / n_r, 6), "ols_len_slope": round(slope, 6)}

        scoring_sensitivity = {
            "bare_space_token_29871_hits": bare_29871,
            "a0_longest_option_selection_rate": round(longest_sel / max(1, total_a0), 6),
            "a0_shortest_option_selection_rate": round(shortest_sel / max(1, total_a0), 6),
            "mean_logprob_primary_conditions": summarize_conditions(item_ids, "mean_logprob"),
            "sum_logprob_sensitivity_conditions": summarize_conditions(item_ids, "sum_logprob"),
            "sum_logprob_sensitivity_contrasts": compute_contrasts(item_ids, PRIMARY_CONTRASTS, "sum_logprob"),
            "length_residualized_sum_sensitivity_conditions": resid_cond_acc,
        }

    return {
        "n_manifest_items": len(items),
        "n_evaluated_items": len(item_ids),
        "conditions_primary": conditions_primary,
        "contrasts_primary_family": contrasts_primary,
        "contrasts_optional_positive_control": contrasts_optional,
        "conditional_flip_rates": cond_flip,
        "known_wrong_option_selection": kw,
        "sensitivity_pos_external_diff_source_698": pos_diff_source_sensitivity,
        "sensitivity_unique_query_clip_2679": unique_clip_sensitivity,
        "scoring_sensitivity_option_text": scoring_sensitivity,
    }


def evaluate_model_interaction(
    items: dict[str, dict[str, Any]],
    rows_m1: list[dict[str, Any]],
    rows_m2: list[dict[str, Any]],
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Model x Condition paired interaction & conditional-on-both-A0-correct flip comparison."""
    t1 = collections.defaultdict(dict)
    t2 = collections.defaultdict(dict)
    for (it, c), r in latest_rows(rows_m1).items():
        if it in items:
            t1[it][c] = r
    for (it, c), r in latest_rows(rows_m2).items():
        if it in items:
            t2[it][c] = r

    def ok_corr(tbl: dict, it: str, c: str) -> bool:
        r = tbl.get(it, {}).get(c)
        return bool(r and r.get("ok") and r.get("parsed_letter") == items[it]["correct_presented_letter"])

    interactions: dict[str, Any] = {}
    for a, b in PRIMARY_CONTRASTS:
        common = sorted(it for it in items if a in t1[it] and b in t1[it] and a in t2[it] and b in t2[it])
        if not common:
            continue
        did = []
        d1_list = []
        d2_list = []
        q_cl = []
        for it in common:
            d1 = float(ok_corr(t1, it, a)) - float(ok_corr(t1, it, b))
            d2 = float(ok_corr(t2, it, a)) - float(ok_corr(t2, it, b))
            d1_list.append(d1)
            d2_list.append(d2)
            did.append(d1 - d2)
            q_cl.append(items[it]["source_id"])
        cgm = two_way_cgm_inference(did, q_cl, None)
        interactions[f"{a}_minus_{b}"] = {
            "n_common_items": len(common),
            "model1_delta": round(float(np.mean(d1_list)), 6),
            "model2_delta": round(float(np.mean(d2_list)), 6),
            "interaction_m1_minus_m2": cgm["mean_difference"],
            "se_query_cluster": cgm["se_query_cluster"],
            "p_query_cluster_wald": cgm["p_two_way_cgm_wald"],
            "ci95_query_cluster_bootstrap": cluster_bootstrap_ci(did, q_cl, n_boot=n_boot),
        }

    # Conditional-on-BOTH-A0-correct conflict flip comparison (NEG)
    both_a0 = sorted(
        it for it in items
        if "A0" in t1[it] and "NEG" in t1[it] and "A0" in t2[it] and "NEG" in t2[it]
        and ok_corr(t1, it, "A0") and ok_corr(t2, it, "A0")
    )
    cond_both_neg = None
    if both_a0:
        f1 = [float(not ok_corr(t1, it, "NEG")) for it in both_a0]
        f2 = [float(not ok_corr(t2, it, "NEG")) for it in both_a0]
        diff = [x - y for x, y in zip(f1, f2)]
        q_cl = [items[it]["source_id"] for it in both_a0]
        cgm = two_way_cgm_inference(diff, q_cl, None)
        cond_both_neg = {
            "n_both_a0_correct": len(both_a0),
            "model1_neg_flip_rate": round(float(np.mean(f1)), 6),
            "model2_neg_flip_rate": round(float(np.mean(f2)), 6),
            "flip_rate_diff_m1_minus_m2": cgm["mean_difference"],
            "p_query_cluster_wald": cgm["p_two_way_cgm_wald"],
            "ci95_query_cluster_bootstrap": cluster_bootstrap_ci(diff, q_cl, n_boot=n_boot),
        }

    return {
        "difference_in_differences": interactions,
        "conditional_on_both_a0_correct_neg_flip": cond_both_neg,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--secondary-predictions", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--allow-mock", action="store_true", help="ONLY for CPU E2E test suites")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    items = {r["item_id"]: r for r in read_jsonl(args.manifest)}
    p1 = read_jsonl(args.predictions)
    res1 = evaluate_single_model(items, p1, n_boot=args.n_boot, n_perm=args.n_perm, allow_mock=args.allow_mock)

    out: dict[str, Any] = {
        "schema": "uarcap_q2_v3_clean.vidhalluc_eval_results.v1",
        "protocol_status": "POST_AUDIT_REVISED_PROTOCOL_NOT_ORIGINAL_PREREGISTRATION",
        "primary_inference_method": "two_way_cgm_cluster_robust_wald_with_holm_fwer_and_cluster_bootstrap_ci",
        "manifest": str(args.manifest),
        "primary_predictions": str(args.predictions),
        "allow_mock": args.allow_mock,
        "primary_model": res1,
    }

    if args.secondary_predictions and args.secondary_predictions.is_file():
        p2 = read_jsonl(args.secondary_predictions)
        res2 = evaluate_single_model(items, p2, n_boot=args.n_boot, n_perm=args.n_perm, allow_mock=args.allow_mock)
        out["secondary_predictions"] = str(args.secondary_predictions)
        out["secondary_model"] = res2
        out["model_x_condition_interaction"] = evaluate_model_interaction(items, p1, p2, n_boot=args.n_boot)

    out_json = args.out_dir / "V3_CLEAN_VIDHALLUC_RESULTS.json"
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Concise human-readable markdown report
    md = [
        "# V3 Clean VidHalluc ACH Evaluation Results",
        "",
        f"- **Protocol**: `{out['protocol_status']}`",
        f"- **Primary inference**: Two-way CGM cluster-robust Wald (`source_id` + `evidence_source`) with Holm-Bonferroni FWER & source-cluster bootstrap 95% CIs. Exact McNemar is secondary diagnostic only.",
        "",
        "## Primary Model Accuracy by Condition",
        "",
        "| Condition | n | Correct | Primary Acc | Parse Fail/Tie | Bounds [Lo, Hi] |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for c, s in res1["conditions_primary"].items():
        b = s["accuracy_bounds"]
        md.append(f"| {c} | {s['n']} | {s['correct']} | {s['accuracy_primary']:.4f} | {s['parse_fail_or_tie']} | [{b['lower_all_unresolved_incorrect']:.4f}, {b['upper_all_unresolved_correct']:.4f}] |")
    md += [
        "",
        "## Primary Model Paired Contrasts (Holm-Adjusted Two-Way CGM Primary)",
        "",
        "| Contrast | n | Delta | 95% Q-Cluster Boot CI | Two-Way CGM p | Holm CGM p | Q-Perm p | McNemar p (diag) |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for k, s in res1["contrasts_primary_family"].items():
        ci = s["ci95_query_source_cluster_bootstrap"]
        md.append(
            f"| {k} | {s['n_pairs']} | {s['mean_difference']:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
            f"{s['p_two_way_cgm_wald']:.4g} | {s['holm_p_two_way_cgm_primary']:.4g} | "
            f"{s['p_query_cluster_sign_flip']:.4g} | {s['mcnemar_exact_p_secondary_item_diagnostic']:.4g} |"
        )
    (args.out_dir / "V3_CLEAN_VIDHALLUC_RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "out": str(out_json), "n_eval_items": res1["n_evaluated_items"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
