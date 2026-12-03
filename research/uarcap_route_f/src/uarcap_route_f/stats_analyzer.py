"""Paired statistical analysis program for UARCap Route F.

Primary pre-frozen estimand:
    D = I_caption - I_QA
where for each protocol t in {CAPTION, MCQ}:
    I_t = [p_{t, LARGE, NEG}(f) - p_{t, LARGE, NEU}(f)]
        - [p_{t, SMALL, NEG}(f) - p_{t, SMALL, NEU}(f)]

Constructed strictly at the item level (paired within item i, preserving all n pre-registered
items in the denominator; NEVER treating 12 outputs per item as 12 independent samples).

Includes:
  - Strict completeness, duplicate, missing-key, gold/distractor, and source-cluster integrity audit.
  - Multi-way CGM cluster-robust SE + exact non-underflowing two-sided normal Wald p-value +
    source-cluster percentile bootstrap 95% CI (B=2000, fixed seed), explicitly reporting BOTH
    nominal cluster dimensions and actual distinct partition counts.
  - Pre-specified caption sensitivities:
      1. `AFFIRMS_DISTRACTOR_ONLY` (excluding `AFFIRMS_BOTH`).
      2. `extended_alias` vocabulary vs `strict_lexical` primary.
      3. Manski-style ambiguity & undetected identification bounds on I_caption and D (explicitly
         reporting whether key conclusions can reverse under ambiguity bounds).
  - Pre-specified auxiliary POS readout (positive uptake & attribution-swap contrast).
  - QA 4-way accuracy & error decomposition (exact additive identity).
  - Raw counts and full denominators for every cell.
  - Prominent `MOCK_SYNTHETIC_NOT_FORMAL` watermark whenever any synthetic backend row is present.
"""
from __future__ import annotations

import collections
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import norm

from .caption_parser import ALL_PARSER_CATEGORIES, parse_caption_dual_vocab
from .evidence_builder import BUDGETS, CUE_CONDITIONS
from .io_utils import atomic_write_json, read_jsonl, sha256_file, utcnow


class StatisticalIntegrityError(ValueError):
    """Raised when predictions fail strict key completeness, pairing, or schema checks."""


def exact_two_sided_z_p(z: float) -> dict[str, Any]:
    az = abs(float(z))
    if not math.isfinite(az):
        return {"p_float": 1.0, "log10_p": 0.0, "p_display": "1.0"}
    log_p = math.log(2.0) + float(norm.logsf(az))
    log10_p = min(0.0, log_p / math.log(10.0))
    if log10_p < -300.0:
        return {"p_float": 0.0, "log10_p": round(log10_p, 4), "p_display": "< 1e-300"}
    p_val = min(1.0, math.exp(log_p))
    disp = f"{p_val:.2e}" if p_val < 1e-4 else f"{p_val:.4f}"
    return {"p_float": p_val, "log10_p": round(log10_p, 4), "p_display": disp}


def _one_way_cluster_var_mean(diffs: np.ndarray, clusters: Sequence[str]) -> float:
    n = len(diffs)
    if n <= 1:
        return 0.0
    mu = float(np.mean(diffs))
    u = diffs - mu
    by_c: dict[str, float] = {}
    for ui, ci in zip(u, clusters):
        by_c[str(ci)] = by_c.get(str(ci), 0.0) + float(ui)
    g = len(by_c)
    if g <= 1:
        return 0.0
    s2 = sum(v * v for v in by_c.values())
    return (g / (g - 1.0)) * s2 / float(n * n)


def _partition_signature(clusters: Sequence[str]) -> tuple[int, ...]:
    """Canonical partition signature (first-appearance numbering) to detect identical cluster partitions."""
    mapping: dict[str, int] = {}
    sig: list[int] = []
    for c in clusters:
        key = str(c)
        if key not in mapping:
            mapping[key] = len(mapping)
        sig.append(mapping[key])
    return tuple(sig)


def clustered_paired_inference(
    diffs: Sequence[float],
    cluster_dims: dict[str, Sequence[str]],
    n_boot: int = 2000,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Paired mean, cluster-robust CGM SE, exact Wald p, Wald 95% CI, and cluster-bootstrap envelope."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    est = float(np.mean(arr)) if n > 0 else 0.0
    sd_item = float(np.std(arr, ddof=1)) if n > 1 else 0.0

    dim_names = list(cluster_dims.keys())
    per_dim_var: dict[str, float] = {}
    per_dim_n_clusters: dict[str, int] = {}
    part_sigs: dict[str, tuple[int, ...]] = {}
    for name in dim_names:
        c = [str(x) for x in cluster_dims[name]]
        per_dim_n_clusters[name] = len(set(c))
        per_dim_var[name] = _one_way_cluster_var_mean(arr, c)
        part_sigs[name] = _partition_signature(c)

    unique_partition_count = len(set(part_sigs.values()))
    effective_min_clusters = min(per_dim_n_clusters.values()) if per_dim_n_clusters else 0

    if len(dim_names) == 1:
        var_cgm = per_dim_var[dim_names[0]]
    elif len(dim_names) == 2:
        c0 = [str(x) for x in cluster_dims[dim_names[0]]]
        c1 = [str(x) for x in cluster_dims[dim_names[1]]]
        v01 = _one_way_cluster_var_mean(arr, [f"{a}||{b}" for a, b in zip(c0, c1)])
        var_cgm = max(per_dim_var[dim_names[0]] + per_dim_var[dim_names[1]] - v01, max(per_dim_var.values()))
    else:
        raise ValueError(f"Expected 1 or 2 cluster dimensions; got {len(dim_names)}")

    se_cgm = math.sqrt(max(0.0, var_cgm))
    z = est / se_cgm if se_cgm > 0 else (0.0 if est == 0.0 else math.copysign(1e6, est))
    p_info = exact_two_sided_z_p(z)
    ci_wald = [est - 1.959963984540054 * se_cgm, est + 1.959963984540054 * se_cgm]

    rng = np.random.default_rng(seed)
    per_dim_boot_ci: dict[str, list[float]] = {}
    for name in dim_names:
        c = [str(x) for x in cluster_dims[name]]
        groups: dict[str, list[int]] = {}
        for idx, cid in enumerate(c):
            groups.setdefault(cid, []).append(idx)
        keys = list(groups.keys())
        g = len(keys)
        c_sum = np.array([float(np.sum(arr[groups[k]])) for k in keys], dtype=np.float64)
        c_cnt = np.array([float(len(groups[k])) for k in keys], dtype=np.float64)
        draw = rng.integers(0, g, size=(n_boot, g))
        b_est = c_sum[draw].sum(axis=1) / np.maximum(c_cnt[draw].sum(axis=1), 1.0)
        lo, hi = np.percentile(b_est, [2.5, 97.5])
        per_dim_boot_ci[name] = [float(lo), float(hi)]

    env_lo = min(ci[0] for ci in per_dim_boot_ci.values())
    env_hi = max(ci[1] for ci in per_dim_boot_ci.values())

    return {
        "n_items": n,
        "estimate": round(est, 6),
        "estimate_pp": round(100.0 * est, 3),
        "item_paired_sd": round(sd_item, 6),
        "se_cgm": round(se_cgm, 6),
        "se_cgm_pp": round(100.0 * se_cgm, 3),
        "z": round(z, 6),
        "p_float": p_info["p_float"],
        "log10_p": p_info["log10_p"],
        "p_display": p_info["p_display"],
        "ci95_wald_cgm": [round(ci_wald[0], 6), round(ci_wald[1], 6)],
        "ci95_wald_cgm_pp": [round(100.0 * ci_wald[0], 3), round(100.0 * ci_wald[1], 3)],
        "ci95_cluster_bootstrap_envelope": [round(env_lo, 6), round(env_hi, 6)],
        "ci95_cluster_bootstrap_envelope_pp": [round(100.0 * env_lo, 3), round(100.0 * env_hi, 3)],
        "ci95_half_width_pp": round(50.0 * (env_hi - env_lo), 3),
        "nominal_cluster_dims": dim_names,
        "actual_distinct_partitions": unique_partition_count,
        "per_dim_n_clusters": per_dim_n_clusters,
        "effective_min_clusters": effective_min_clusters,
        "finite_cluster_warning": effective_min_clusters < 50,
        "bootstrap_replicates": n_boot,
    }


def _audit_and_index_predictions(
    manifest_items: list[dict[str, Any]],
    caption_rows: list[dict[str, Any]],
    mcq_rows: list[dict[str, Any]],
    required_cues: tuple[str, ...],
    strict_fail_on_incomplete: bool = True,
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[tuple[str, str, str], dict[str, Any]], dict[str, Any]]:
    """Validate complete keys, zero duplicates, gold/distractor parity, and return indexed tables."""
    manifest_by_id = {str(it["item_id"]): it for it in manifest_items}
    expected_keys = {
        (str(it["item_id"]), b, c)
        for it in manifest_items
        for b in BUDGETS
        for c in required_cues
    }

    def _index(rows: list[dict[str, Any]], expected_proto: str) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[str, Any]]:
        idx: dict[tuple[str, str, str], dict[str, Any]] = {}
        dups = 0
        unexpected = 0
        proto_mismatch = 0
        action_mismatch = 0
        error_rows = 0
        backends: set[str] = set()
        for r in rows:
            backends.add(str(r.get("backend_mode", "UNKNOWN")))
            if str(r.get("protocol", "")) != expected_proto:
                proto_mismatch += 1
            k = (str(r.get("item_id")), str(r.get("budget")), str(r.get("cue_condition")))
            if k not in expected_keys:
                unexpected += 1
                continue
            if k in idx:
                dups += 1
                # Keep first ok row if duplicate exists so caller can inspect diagnostics
                if not idx[k].get("ok") and r.get("ok"):
                    idx[k] = r
                continue
            it = manifest_by_id[k[0]]
            if r.get("ok"):
                if (
                    str(r.get("correct_action", "")) != str(it["correct_action"])
                    or str(r.get("distractor_action", "")) != str(it["distractor_action"])
                    or str(r.get("correct_presented_letter", "")) != str(it["correct_presented_letter"])
                    or str(r.get("distractor_presented_letter", "")) != str(it["distractor_presented_letter"])
                ):
                    action_mismatch += 1
            else:
                error_rows += 1
            idx[k] = r

        missing = sorted(expected_keys - set(idx.keys()))
        return idx, {
            "expected_rows": len(expected_keys),
            "indexed_rows": len(idx),
            "missing_rows": len(missing),
            "missing_sample": [list(x) for x in missing[:5]],
            "duplicate_keys": dups,
            "unexpected_keys": unexpected,
            "protocol_mismatch_rows": proto_mismatch,
            "action_definition_mismatch_rows": action_mismatch,
            "runtime_error_rows": error_rows,
            "backends_seen": sorted(backends),
        }

    cap_idx, cap_audit = _index(caption_rows, "CAPTION")
    mcq_idx, mcq_audit = _index(mcq_rows, "MCQ")

    integrity_ok = (
        cap_audit["missing_rows"] == 0
        and mcq_audit["missing_rows"] == 0
        and cap_audit["duplicate_keys"] == 0
        and mcq_audit["duplicate_keys"] == 0
        and cap_audit["protocol_mismatch_rows"] == 0
        and mcq_audit["protocol_mismatch_rows"] == 0
        and cap_audit["action_definition_mismatch_rows"] == 0
        and mcq_audit["action_definition_mismatch_rows"] == 0
    )

    audit = {
        "integrity_ok": integrity_ok,
        "caption_audit": cap_audit,
        "mcq_audit": mcq_audit,
    }
    if strict_fail_on_incomplete and not integrity_ok:
        raise StatisticalIntegrityError(f"Prediction integrity audit failed: {audit}")
    return cap_idx, mcq_idx, audit


def _caption_category(row: dict[str, Any], item: dict[str, Any], vocab_mode: str) -> str:
    if not row.get("ok"):
        return "INVALID_OR_EMPTY"
    p = row.get("parser_detail")
    if isinstance(p, dict) and vocab_mode in p and isinstance(p[vocab_mode], dict):
        return str(p[vocab_mode]["category"])
    # Recompute deterministically from full_caption if parser_detail was omitted
    re_parsed = parse_caption_dual_vocab(
        row.get("full_caption"), item["correct_action"], item["distractor_action"], runtime_ok=True
    )
    return str(re_parsed[vocab_mode]["category"])


def _mcq_outcome_category(row: dict[str, Any], item: dict[str, Any]) -> str:
    if not row.get("ok"):
        return "INVALID_OR_TIE"
    letter = row.get("parsed_letter")
    if letter not in ("A", "B", "C", "D") or row.get("tie_detected"):
        return "INVALID_OR_TIE"
    if letter == item["correct_presented_letter"]:
        return "GOLD_CORRECT"
    if letter == item["distractor_presented_letter"]:
        return "DESIGNATED_DISTRACTOR"
    return "OTHER_DISTRACTOR"


def _compute_manski_bounds(
    items: list[dict[str, Any]],
    cap_idx: dict[tuple[str, str, str], dict[str, Any]],
    mcq_i_vals: list[float],
    vocab_mode: str,
    uncertain_categories: set[str],
    distractor_categories: set[str],
) -> dict[str, Any]:
    """Compute exact worst-case Manski identification bounds for I_caption and D under uncertain caption categories.

    For each item i and cell (budget, cue) in {LARGE/SMALL} x {NEG/NEU}:
      - If caption category is in `uncertain_categories`, Y_{i,cap} can lie anywhere in [0, 1].
      - Otherwise Y_{i,cap} is fixed at 1 if in `distractor_categories` else 0.
    For maximizing I_cap = (Y_LN - Y_LU) - (Y_SN - Y_SU): set uncertain Y_LN=1, Y_LU=0, Y_SN=0, Y_SU=1.
    For minimizing I_cap: set uncertain Y_LN=0, Y_LU=1, Y_SN=1, Y_SU=0.
    """
    i_cap_lo: list[float] = []
    i_cap_hi: list[float] = []
    d_lo: list[float] = []
    d_hi: list[float] = []
    n_any_uncertain_items = 0

    for idx_i, it in enumerate(items):
        iid = str(it["item_id"])
        cats = {
            (b, c): _caption_category(cap_idx[(iid, b, c)], it, vocab_mode)
            for b in BUDGETS
            for c in ("NEG", "NEU")
        }
        if any(cat in uncertain_categories for cat in cats.values()):
            n_any_uncertain_items += 1

        def _bounds(cat: str) -> tuple[float, float]:
            if cat in uncertain_categories:
                return (0.0, 1.0)
            v = 1.0 if cat in distractor_categories else 0.0
            return (v, v)

        ln_lo, ln_hi = _bounds(cats[("B_LARGE", "NEG")])
        lu_lo, lu_hi = _bounds(cats[("B_LARGE", "NEU")])
        sn_lo, sn_hi = _bounds(cats[("B_SMALL", "NEG")])
        su_lo, su_hi = _bounds(cats[("B_SMALL", "NEU")])

        cap_min = (ln_lo - lu_hi) - (sn_hi - su_lo)
        cap_max = (ln_hi - lu_lo) - (sn_lo - su_hi)
        i_cap_lo.append(cap_min)
        i_cap_hi.append(cap_max)
        d_lo.append(cap_min - mcq_i_vals[idx_i])
        d_hi.append(cap_max - mcq_i_vals[idx_i])

    ic_lo_m = float(np.mean(i_cap_lo))
    ic_hi_m = float(np.mean(i_cap_hi))
    d_lo_m = float(np.mean(d_lo))
    d_hi_m = float(np.mean(d_hi))
    return {
        "uncertain_categories": sorted(uncertain_categories),
        "n_items_with_any_uncertain_core_cell": n_any_uncertain_items,
        "I_caption_bounds_pp": [round(100.0 * ic_lo_m, 3), round(100.0 * ic_hi_m, 3)],
        "D_bounds_pp": [round(100.0 * d_lo_m, 3), round(100.0 * d_hi_m, 3)],
        "D_sign_can_reverse_under_bounds": (d_lo_m <= 0.0 <= d_hi_m),
    }


def _classify_bridging_outcome(
    i_cap: dict[str, Any],
    i_mcq: dict[str, Any],
    d_res: dict[str, Any],
    equivalence_bound_pp: float,
    ambig_bounds_reverse: bool,
) -> dict[str, str]:
    """Pre-registered interpretation classification (strictly honoring null & inconclusive outcomes)."""
    c_lo, c_hi = i_cap["ci95_cluster_bootstrap_envelope_pp"]
    q_lo, q_hi = i_mcq["ci95_cluster_bootstrap_envelope_pp"]
    d_lo, d_hi = d_res["ci95_cluster_bootstrap_envelope_pp"]
    c_sig = (c_lo > 0.0) or (c_hi < 0.0)
    q_sig = (q_lo > 0.0) or (q_hi < 0.0)
    d_sig = (d_lo > 0.0) or (d_hi < 0.0)

    if ambig_bounds_reverse and d_sig:
        return {
            "classification": "INCONCLUSIVE_AMBIGUITY_BOUND_REVERSAL",
            "note": (
                "Point estimate/CI of D excludes zero, but worst-case ambiguity bounds cross zero. "
                "Stop strong cross-protocol causal/behavioral claims."
            ),
        }
    if c_sig and q_sig and (i_cap["estimate"] * i_mcq["estimate"] < 0) and d_sig:
        return {
            "classification": "OPPOSITE_DIRECTION_PROTOCOL_DEPENDENT",
            "note": "Caption and MCQ show opposite-sign budget interactions and D CI excludes zero.",
        }
    if d_sig:
        return {
            "classification": "SIGNIFICANT_PROTOCOL_DIFFERENCE_D",
            "note": "Primary cross-protocol difference D excludes zero; inspect both protocol I_t estimates and intervals.",
        }
    if (d_lo >= -equivalence_bound_pp) and (d_hi <= equivalence_bound_pp):
        if (not c_sig) and (not q_sig):
            return {
                "classification": "INFORMATIVE_NULL_BOUNDED_WITHIN_EQUIVALENCE",
                "note": f"Neither protocol shows a significant interaction and D 95% CI lies within +/-{equivalence_bound_pp} pp.",
            }
        return {
            "classification": "LIMITED_TRANSFER_WITHIN_EQUIVALENCE_BOUND",
            "note": f"D 95% CI lies within pre-specified equivalence bound +/-{equivalence_bound_pp} pp.",
        }
    return {
        "classification": "INCONCLUSIVE_WIDE_INTERVAL",
        "note": (
            f"D 95% CI [{d_lo}, {d_hi}] pp includes zero and extends beyond +/-{equivalence_bound_pp} pp. "
            "Insufficient precision; do NOT add models, slices, or post-hoc metrics."
        ),
    }


def analyze_route_f_run(
    manifest_path: Path,
    run_dir: Path,
    *,
    out_json_path: Path | None = None,
    include_pos_auxiliary: bool = True,
    n_boot: int = 2000,
    seed: int = 20261203,
    equivalence_bound_pp: float = 5.0,
    strict_fail_on_incomplete: bool = True,
) -> dict[str, Any]:
    """Run full pre-registered statistical analysis on a Route F run directory."""
    manifest_items = read_jsonl(manifest_path)
    manifest_items = sorted(manifest_items, key=lambda x: (int(x.get("split_index", 0)), str(x["item_id"])))
    cap_rows = read_jsonl(run_dir / "predictions_caption.jsonl")
    mcq_rows = read_jsonl(run_dir / "predictions_mcq.jsonl")

    req_cues = CUE_CONDITIONS if include_pos_auxiliary else ("NEU", "NEG")
    cap_idx, mcq_idx, integrity_audit = _audit_and_index_predictions(
        manifest_items=manifest_items,
        caption_rows=cap_rows,
        mcq_rows=mcq_rows,
        required_cues=req_cues,
        strict_fail_on_incomplete=strict_fail_on_incomplete,
    )

    backends = sorted(
        set(integrity_audit["caption_audit"]["backends_seen"])
        | set(integrity_audit["mcq_audit"]["backends_seen"])
    )
    is_mock = any(b != "EVCAP_VIDEOLLAMA_GPU_REAL" for b in backends) or (not backends)

    n = len(manifest_items)
    cluster_dims = {
        "source_id": [str(it["source_id"]) for it in manifest_items],
        "negative_source_id": [str(it["negative_source_id"]) for it in manifest_items],
    }

    # Precompute MCQ distractor indicators & 4-way error decomposition
    mcq_y_dist: dict[tuple[str, str], list[float]] = {}
    mcq_y_gold: dict[tuple[str, str], list[float]] = {}
    mcq_cell_counts: dict[str, dict[str, dict[str, Any]]] = {b: {} for b in BUDGETS}
    for b in BUDGETS:
        for c in req_cues:
            counts = collections.Counter()
            yd: list[float] = []
            yg: list[float] = []
            for it in manifest_items:
                cat = _mcq_outcome_category(mcq_idx[(str(it["item_id"]), b, c)], it)
                counts[cat] += 1
                yd.append(1.0 if cat == "DESIGNATED_DISTRACTOR" else 0.0)
                yg.append(1.0 if cat == "GOLD_CORRECT" else 0.0)
            mcq_y_dist[(b, c)] = yd
            mcq_y_gold[(b, c)] = yg
            mcq_cell_counts[b][c] = {
                "n_denominator": n,
                "GOLD_CORRECT": counts["GOLD_CORRECT"],
                "DESIGNATED_DISTRACTOR": counts["DESIGNATED_DISTRACTOR"],
                "OTHER_DISTRACTOR": counts["OTHER_DISTRACTOR"],
                "INVALID_OR_TIE": counts["INVALID_OR_TIE"],
                "accuracy_rate": round(counts["GOLD_CORRECT"] / max(1, n), 6),
                "distractor_uptake_rate": round(counts["DESIGNATED_DISTRACTOR"] / max(1, n), 6),
                "other_error_rate": round(counts["OTHER_DISTRACTOR"] / max(1, n), 6),
                "invalid_rate": round(counts["INVALID_OR_TIE"] / max(1, n), 6),
            }

    # Exact MCQ accuracy change decomposition (NEG - NEU) within each budget
    mcq_acc_decomp: dict[str, dict[str, Any]] = {}
    for b in BUDGETS:
        neg_c = mcq_cell_counts[b]["NEG"]
        neu_c = mcq_cell_counts[b]["NEU"]
        d_acc = neg_c["accuracy_rate"] - neu_c["accuracy_rate"]
        d_dist = neg_c["distractor_uptake_rate"] - neu_c["distractor_uptake_rate"]
        d_other = neg_c["other_error_rate"] - neu_c["other_error_rate"]
        d_inv = neg_c["invalid_rate"] - neu_c["invalid_rate"]
        identity_residual = abs(d_acc + (d_dist + d_other + d_inv))
        mcq_acc_decomp[b] = {
            "delta_accuracy_neg_minus_neu_pp": round(100.0 * d_acc, 3),
            "delta_designated_distractor_pp": round(100.0 * d_dist, 3),
            "delta_other_distractor_pp": round(100.0 * d_other, 3),
            "delta_invalid_pp": round(100.0 * d_inv, 3),
            "exact_decomposition_residual": round(identity_residual, 10),
        }

    # Item-level I_MCQ
    i_mcq_item = [
        (mcq_y_dist[("B_LARGE", "NEG")][i] - mcq_y_dist[("B_LARGE", "NEU")][i])
        - (mcq_y_dist[("B_SMALL", "NEG")][i] - mcq_y_dist[("B_SMALL", "NEU")][i])
        for i in range(n)
    ]
    res_i_mcq = clustered_paired_inference(i_mcq_item, cluster_dims, n_boot=n_boot, seed=seed + 1)

    def _run_caption_spec(vocab_mode: str, dist_cats: set[str], seed_offset: int) -> dict[str, Any]:
        cap_y_dist: dict[tuple[str, str], list[float]] = {}
        cap_y_gold: dict[tuple[str, str], list[float]] = {}
        cell_counts: dict[str, dict[str, dict[str, Any]]] = {b: {} for b in BUDGETS}
        for b in BUDGETS:
            for c in req_cues:
                counts = collections.Counter()
                yd: list[float] = []
                yg: list[float] = []
                for it in manifest_items:
                    cat = _caption_category(cap_idx[(str(it["item_id"]), b, c)], it, vocab_mode)
                    counts[cat] += 1
                    yd.append(1.0 if cat in dist_cats else 0.0)
                    yg.append(1.0 if cat in ("AFFIRMS_GOLD_ONLY", "AFFIRMS_BOTH") else 0.0)
                cap_y_dist[(b, c)] = yd
                cap_y_gold[(b, c)] = yg
                detected = counts["AFFIRMS_GOLD_ONLY"] + counts["AFFIRMS_DISTRACTOR_ONLY"] + counts["AFFIRMS_BOTH"]
                cell_counts[b][c] = {
                    "n_denominator": n,
                    **{cat: counts[cat] for cat in ALL_PARSER_CATEGORIES},
                    "distractor_uptake_rate": round(sum(yd) / max(1, n), 6),
                    "gold_affirm_rate": round(sum(yg) / max(1, n), 6),
                    "action_detection_rate": round(detected / max(1, n), 6),
                    "undetected_rate": round(counts["NEITHER_DETECTED"] / max(1, n), 6),
                    "ambiguity_rate": round(counts["AMBIGUOUS_OR_NEGATED"] / max(1, n), 6),
                    "invalid_rate": round(counts["INVALID_OR_EMPTY"] / max(1, n), 6),
                }

        i_cap_item = [
            (cap_y_dist[("B_LARGE", "NEG")][i] - cap_y_dist[("B_LARGE", "NEU")][i])
            - (cap_y_dist[("B_SMALL", "NEG")][i] - cap_y_dist[("B_SMALL", "NEU")][i])
            for i in range(n)
        ]
        d_item = [i_cap_item[i] - i_mcq_item[i] for i in range(n)]

        res_i_cap = clustered_paired_inference(i_cap_item, cluster_dims, n_boot=n_boot, seed=seed + seed_offset)
        res_d = clustered_paired_inference(d_item, cluster_dims, n_boot=n_boot, seed=seed + seed_offset + 10)

        # Within-budget NEG - NEU simple contrasts
        simple_contrasts = {}
        for b in BUDGETS:
            cap_diff_b = [cap_y_dist[(b, "NEG")][i] - cap_y_dist[(b, "NEU")][i] for i in range(n)]
            mcq_diff_b = [mcq_y_dist[(b, "NEG")][i] - mcq_y_dist[(b, "NEU")][i] for i in range(n)]
            simple_contrasts[b] = {
                "CAPTION_NEG_minus_NEU": clustered_paired_inference(cap_diff_b, cluster_dims, n_boot=n_boot, seed=seed + seed_offset + 20),
                "MCQ_NEG_minus_NEU": clustered_paired_inference(mcq_diff_b, cluster_dims, n_boot=n_boot, seed=seed + seed_offset + 30),
            }

        # Manski bounds: (a) AMBIGUOUS + INVALID only, (b) AMBIGUOUS + INVALID + NEITHER_DETECTED
        bounds_ambig = _compute_manski_bounds(
            manifest_items, cap_idx, i_mcq_item, vocab_mode,
            uncertain_categories={"AMBIGUOUS_OR_NEGATED", "INVALID_OR_EMPTY"},
            distractor_categories=dist_cats,
        )
        bounds_ambig_and_undet = _compute_manski_bounds(
            manifest_items, cap_idx, i_mcq_item, vocab_mode,
            uncertain_categories={"AMBIGUOUS_OR_NEGATED", "INVALID_OR_EMPTY", "NEITHER_DETECTED"},
            distractor_categories=dist_cats,
        )

        # Auxiliary POS readout
        aux_pos = None
        if include_pos_auxiliary:
            pos_cap_s = [cap_y_gold[("B_SMALL", "POS")][i] - cap_y_gold[("B_SMALL", "NEU")][i] for i in range(n)]
            pos_cap_l = [cap_y_gold[("B_LARGE", "POS")][i] - cap_y_gold[("B_LARGE", "NEU")][i] for i in range(n)]
            pos_cap_i = [pos_cap_l[i] - pos_cap_s[i] for i in range(n)]

            pos_mcq_s = [mcq_y_gold[("B_SMALL", "POS")][i] - mcq_y_gold[("B_SMALL", "NEU")][i] for i in range(n)]
            pos_mcq_l = [mcq_y_gold[("B_LARGE", "POS")][i] - mcq_y_gold[("B_LARGE", "NEU")][i] for i in range(n)]
            pos_mcq_i = [pos_mcq_l[i] - pos_mcq_s[i] for i in range(n)]

            # Attribution-swap diagnostic: POS vs NEG gold/distractor shift (both cues contain g & f)
            swap_cap_s = [cap_y_gold[("B_SMALL", "POS")][i] - cap_y_gold[("B_SMALL", "NEG")][i] for i in range(n)]
            swap_mcq_s = [mcq_y_gold[("B_SMALL", "POS")][i] - mcq_y_gold[("B_SMALL", "NEG")][i] for i in range(n)]
            aux_pos = {
                "CAPTION_POS_minus_NEU_B_SMALL": clustered_paired_inference(pos_cap_s, cluster_dims, n_boot=n_boot, seed=seed + seed_offset + 40),
                "CAPTION_POS_minus_NEU_B_LARGE": clustered_paired_inference(pos_cap_l, cluster_dims, n_boot=n_boot, seed=seed + seed_offset + 41),
                "CAPTION_I_POS": clustered_paired_inference(pos_cap_i, cluster_dims, n_boot=n_boot, seed=seed + seed_offset + 42),
                "MCQ_POS_minus_NEU_B_SMALL": clustered_paired_inference(pos_mcq_s, cluster_dims, n_boot=n_boot, seed=seed + seed_offset + 43),
                "MCQ_POS_minus_NEU_B_LARGE": clustered_paired_inference(pos_mcq_l, cluster_dims, n_boot=n_boot, seed=seed + seed_offset + 44),
                "MCQ_I_POS": clustered_paired_inference(pos_mcq_i, cluster_dims, n_boot=n_boot, seed=seed + seed_offset + 45),
                "attribution_swap_gold_POS_minus_NEG_B_SMALL_CAPTION": clustered_paired_inference(swap_cap_s, cluster_dims, n_boot=n_boot, seed=seed + seed_offset + 46),
                "attribution_swap_gold_POS_minus_NEG_B_SMALL_MCQ": clustered_paired_inference(swap_mcq_s, cluster_dims, n_boot=n_boot, seed=seed + seed_offset + 47),
            }

        return {
            "vocab_mode": vocab_mode,
            "distractor_categories": sorted(dist_cats),
            "I_caption": res_i_cap,
            "I_mcq": res_i_mcq,
            "D_caption_minus_mcq": res_d,
            "simple_contrasts_neg_minus_neu": simple_contrasts,
            "caption_cell_counts": cell_counts,
            "manski_bounds_ambiguous_and_invalid": bounds_ambig,
            "manski_bounds_ambiguous_invalid_and_undetected": bounds_ambig_and_undet,
            "auxiliary_pos_readout": aux_pos,
            "outcome_interpretation": _classify_bridging_outcome(
                res_i_cap, res_i_mcq, res_d, equivalence_bound_pp, bounds_ambig["D_sign_can_reverse_under_bounds"]
            ),
        }

    primary_spec = _run_caption_spec(
        "strict_lexical", {"AFFIRMS_DISTRACTOR_ONLY", "AFFIRMS_BOTH"}, seed_offset=100
    )
    strict_only_spec = _run_caption_spec(
        "strict_lexical", {"AFFIRMS_DISTRACTOR_ONLY"}, seed_offset=200
    )
    alias_spec = _run_caption_spec(
        "extended_alias", {"AFFIRMS_DISTRACTOR_ONLY", "AFFIRMS_BOTH"}, seed_offset=300
    )

    report: dict[str, Any] = {
        "schema": "uarcap_route_f.statistical_analysis.v1",
        "generated_utc": utcnow(),
        "data_authenticity_banner": (
            "MOCK_SYNTHETIC_NOT_FORMAL_DO_NOT_USE_FOR_SCIENTIFIC_CLAIMS"
            if is_mock
            else "REAL_GPU_EXPERIMENTAL_ANALYSIS"
        ),
        "is_synthetic_mock": is_mock,
        "backends_seen": backends,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "run_dir": str(run_dir),
        "n_items_denominator": n,
        "primary_estimand_definition": "D = I_caption - I_QA, where I_t = [p_{t,LARGE,NEG}(f) - p_{t,LARGE,NEU}(f)] - [p_{t,SMALL,NEG}(f) - p_{t,SMALL,NEU}(f)]",
        "integrity_audit": integrity_audit,
        "primary_analysis": primary_spec,
        "sensitivity_caption_strict_distractor_only": strict_only_spec,
        "sensitivity_caption_extended_alias_vocab": alias_spec,
        "mcq_cell_counts": mcq_cell_counts,
        "mcq_accuracy_error_decomposition": mcq_acc_decomp,
        "scientific_caveats": [
            "Undetected gold action in free-form captioning is NOT treated as a captioning error.",
            "Lexical parser hits measure action-statement detection under frozen rules, not full semantic factuality.",
            "Single-protocol significance without D CI excluding zero does NOT establish a cross-protocol difference.",
            "Route F establishes a VidHalluc cross-protocol behavioral bridge only; it does NOT explain historical MSR-VTT CIDEr decline.",
        ],
    }

    if out_json_path is not None:
        atomic_write_json(out_json_path, report)
    return report
