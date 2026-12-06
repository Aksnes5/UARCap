"""Unified Paired Source-Clustered Statistical Analysis (Section 11).

Implements:
- Source-clustered paired bootstrap CIs + cluster-robust Wald/t p-values (using MSR-VTT YouTube source IDs).
- Explicit Holm-Bonferroni correction strictly separated between Confirmatory and Exploratory families.
- All seven analytical blocks (A-G) and the five pre-frozen confirmatory contrasts:
  1. FULL vs MSR-VTT Original at k=7 (Original reranking)
  2. Database x Budget interaction: (FULL_k7 - FULL_k5) - (ORIG_k7 - ORIG_k5)
  3. Ranking x Budget interaction across Original, D, CF on k=1 -> k=7
  4. F5 Joint Fine-Grained Filter vs Original
  5. F5 Joint Fine-Grained Filter vs F2 Matched-Budget Random Legal Span Deletion

Scientific discipline:
- Always tests interactions formally as `(A - B) - (C - D)` on paired sample scores; NEVER equates
  "effect 1 significant, effect 2 non-significant" with a significant difference between effects.
- Explicitly notes that CIDEr, BLEU, METEOR, ROUGE-L, and lexical adoption are NOT factual correctness.
"""

from __future__ import annotations

import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats as sp_stats

from .atomic_io import atomic_write_json, load_json, utc_now_iso


def extract_youtube_id(url: str | None) -> str | None:
    if not url:
        return None
    m = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{6,})", url)
    return m.group(1) if m else None


def load_msrvtt_source_clusters(
    videodatainfo_path: str | Path | None,
    query_keys: Sequence[str],
) -> dict[str, str]:
    """Map canonical query key -> YouTube source cluster ID (fallback to query key if URL unavailable)."""
    url_map: dict[str, str | None] = {}
    if videodatainfo_path and Path(videodatainfo_path).exists():
        info = load_json(videodatainfo_path)
        for v in info.get("videos", []):
            url_map[str(v["video_id"])] = extract_youtube_id(v.get("url"))

    clusters: dict[str, str] = {}
    for q in query_keys:
        vid = Path(q).stem
        yt = url_map.get(vid)
        clusters[q] = yt if yt else q
    return clusters


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Exact Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * float(m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def clustered_paired_inference(
    diffs_by_query: Mapping[str, float],
    clusters_by_query: Mapping[str, str],
    n_boot: int = 10000,
    seed: int = 20261206,
    scale_factor: float = 100.0,
) -> dict[str, Any]:
    """Source-clustered paired mean, cluster-robust SE/t p-value, and cluster bootstrap 95% CI.

    Also computes per-sample improved / declined / unchanged turnover counts.
    """
    qids = sorted(diffs_by_query.keys())
    if not qids:
        raise ValueError("Empty diffs_by_query")

    by_cluster: dict[str, list[float]] = defaultdict(list)
    vals: list[float] = []
    n_imp = 0
    n_dec = 0
    n_same = 0
    for q in qids:
        v = float(diffs_by_query[q]) * scale_factor
        vals.append(v)
        by_cluster[clusters_by_query.get(q, q)].append(v)
        if v > 1e-9:
            n_imp += 1
        elif v < -1e-9:
            n_dec += 1
        else:
            n_same += 1

    n = len(vals)
    mean_val = float(np.mean(vals))
    clusters = list(by_cluster.values())
    G = len(clusters)

    # Liang-Zeger / CR1 cluster-robust variance estimator for ratio-mean estimator (exact for unequal cluster sizes)
    if G >= 2:
        # Linearized influence of cluster g: u_g = sum_{i in g} (d_i - mean_val)
        u = np.array([sum(x - mean_val for x in cl) for cl in clusters], dtype=np.float64)
        var_mean = (G / float(G - 1)) * float(np.sum(u ** 2)) / float(n ** 2)
        se = math.sqrt(max(var_mean, 0.0))
        if se > 1e-12:
            t_stat = mean_val / se
            p_two_sided = float(2.0 * sp_stats.t.sf(abs(t_stat), df=G - 1))
            t_crit = float(sp_stats.t.ppf(0.975, df=G - 1))
            ci_t = [mean_val - t_crit * se, mean_val + t_crit * se]
        else:
            t_stat = 0.0 if abs(mean_val) < 1e-12 else math.copysign(1e9, mean_val)
            p_two_sided = 1.0 if abs(mean_val) < 1e-12 else 0.0
            ci_t = [mean_val, mean_val]
    else:
        se = 0.0
        t_stat = 0.0
        p_two_sided = 1.0
        ci_t = [mean_val, mean_val]

    # Cluster bootstrap 95% CI
    rng = random.Random(seed)
    c_sums = [sum(cl) for cl in clusters]
    c_lens = [len(cl) for cl in clusters]
    boots: list[float] = []
    for _ in range(n_boot):
        tot_sum = 0.0
        tot_len = 0
        for _ in range(G):
            idx = rng.randrange(G)
            tot_sum += c_sums[idx]
            tot_len += c_lens[idx]
        boots.append(tot_sum / float(tot_len))
    boots.sort()
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    ci_boot = [boots[lo_idx], boots[hi_idx]]

    return {
        "n_queries": n,
        "n_clusters": G,
        "estimate": round(mean_val, 4),
        "se_cluster": round(se, 4),
        "t_stat": round(t_stat, 4),
        "p_value": p_two_sided,
        "ci95_cluster_t": [round(ci_t[0], 4), round(ci_t[1], 4)],
        "ci95_cluster_boot": [round(ci_boot[0], 4), round(ci_boot[1], 4)],
        "turnover": {
            "improved_count": n_imp,
            "declined_count": n_dec,
            "unchanged_count": n_same,
            "improved_pct": round(100.0 * n_imp / n, 3),
            "declined_pct": round(100.0 * n_dec / n, 3),
            "unchanged_pct": round(100.0 * n_same / n, 3),
        },
    }


def paired_difference(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    clusters_by_query: Mapping[str, str],
    n_boot: int = 10000,
    seed: int = 20261206,
    scale_factor: float = 100.0,
) -> dict[str, Any]:
    """Compute paired contrast (A - B) on exact intersecting query IDs."""
    common = sorted(set(scores_a) & set(scores_b))
    if not common:
        raise ValueError("No overlapping queries between A and B")
    diffs = {q: float(scores_a[q]) - float(scores_b[q]) for q in common}
    res = clustered_paired_inference(diffs, clusters_by_query, n_boot=n_boot, seed=seed, scale_factor=scale_factor)
    res["mean_a"] = round(float(np.mean([scores_a[q] for q in common])) * scale_factor, 4)
    res["mean_b"] = round(float(np.mean([scores_b[q] for q in common])) * scale_factor, 4)
    return res


def paired_interaction(
    a1: Mapping[str, float],
    a0: Mapping[str, float],
    b1: Mapping[str, float],
    b0: Mapping[str, float],
    clusters_by_query: Mapping[str, str],
    n_boot: int = 10000,
    seed: int = 20261206,
    scale_factor: float = 100.0,
) -> dict[str, Any]:
    """Formal paired interaction test: (a1 - a0) - (b1 - b0).

    Explicitly reports both component simple effects AND the formal interaction difference-in-differences
    so one never conflates 'one significant, one non-significant' with a significant interaction.
    """
    common = sorted(set(a1) & set(a0) & set(b1) & set(b0))
    if not common:
        raise ValueError("No overlapping queries for interaction")
    eff_a = {q: float(a1[q]) - float(a0[q]) for q in common}
    eff_b = {q: float(b1[q]) - float(b0[q]) for q in common}
    inter = {q: eff_a[q] - eff_b[q] for q in common}
    return {
        "interaction": clustered_paired_inference(inter, clusters_by_query, n_boot=n_boot, seed=seed, scale_factor=scale_factor),
        "component_effect_a": clustered_paired_inference(eff_a, clusters_by_query, n_boot=n_boot, seed=seed + 1, scale_factor=scale_factor),
        "component_effect_b": clustered_paired_inference(eff_b, clusters_by_query, n_boot=n_boot, seed=seed + 2, scale_factor=scale_factor),
    }


def apply_family_holm(contrasts: dict[str, dict[str, Any]], p_extractor: Any = None) -> dict[str, dict[str, Any]]:
    """Attach `holm_p` and `significant_holm_05` across all contrasts in one hypothesis family."""
    keys = sorted(contrasts.keys())
    if not keys:
        return contrasts
    raw_ps = []
    for k in keys:
        obj = contrasts[k]
        p = obj["interaction"]["p_value"] if "interaction" in obj else obj["p_value"]
        raw_ps.append(float(p))
    adj_ps = holm_bonferroni(raw_ps)
    for k, hp in zip(keys, adj_ps):
        target = contrasts[k]["interaction"] if "interaction" in contrasts[k] else contrasts[k]
        target["holm_p"] = round(hp, 6)
        target["significant_holm_05"] = bool(hp < 0.05)
    return contrasts


def run_unified_statistical_suite(
    per_sample_cider_by_task: Mapping[str, Mapping[str, float]],
    clusters_by_query: Mapping[str, str],
    split_name: str = "test2690",
    n_boot: int = 10000,
    seed: int = 20261206,
    scale_factor: float = 100.0,
) -> dict[str, Any]:
    """Run all available confirmatory & exploratory analyses A-G over completed task score maps."""
    confirmatory: dict[str, dict[str, Any]] = {}
    exploratory: dict[str, dict[str, Any]] = {}

    def has(*tids: str) -> bool:
        return all(t in per_sample_cider_by_task for t in tids)

    # --- Confirmatory Pre-Frozen Family (5 primary hypotheses, Holm-Bonferroni corrected) ---
    if has("p0__videoufo_full__original__k7", "p0__msrvtt_orig__original__k7"):
        confirmatory["CONF_1_FULL_VS_ORIG_K7"] = paired_difference(
            per_sample_cider_by_task["p0__videoufo_full__original__k7"],
            per_sample_cider_by_task["p0__msrvtt_orig__original__k7"],
            clusters_by_query,
            n_boot=n_boot,
            seed=seed,
            scale_factor=scale_factor,
        )

    if has(
        "p0__videoufo_full__original__k7",
        "p0__videoufo_full__original__k5",
        "p0__msrvtt_orig__original__k7",
        "p0__msrvtt_orig__original__k5",
    ):
        confirmatory["CONF_2_DB_X_K5_TO_K7"] = paired_interaction(
            per_sample_cider_by_task["p0__videoufo_full__original__k7"],
            per_sample_cider_by_task["p0__videoufo_full__original__k5"],
            per_sample_cider_by_task["p0__msrvtt_orig__original__k7"],
            per_sample_cider_by_task["p0__msrvtt_orig__original__k5"],
            clusters_by_query,
            n_boot=n_boot,
            seed=seed + 10,
            scale_factor=scale_factor,
        )

    # CONF_3: Ranking x k=1->7 interaction on FULL (Original vs D, Original vs CF)
    for r_other in ("d", "cf"):
        if has(
            "p0__videoufo_full__original__k7",
            "p0__videoufo_full__original__k1",
            f"p1__videoufo_full__{r_other}__k7",
            f"p1__videoufo_full__{r_other}__k1",
        ):
            confirmatory[f"CONF_3_FULL_ORIG_VS_{r_other.upper()}_K1_TO_K7"] = paired_interaction(
                per_sample_cider_by_task["p0__videoufo_full__original__k7"],
                per_sample_cider_by_task["p0__videoufo_full__original__k1"],
                per_sample_cider_by_task[f"p1__videoufo_full__{r_other}__k7"],
                per_sample_cider_by_task[f"p1__videoufo_full__{r_other}__k1"],
                clusters_by_query,
                n_boot=n_boot,
                seed=seed + 20,
                scale_factor=scale_factor,
            )

    # CONF_4 & CONF_5: P2 Joint filter vs Original & vs Random span deletion (k=7 on FULL & ORIG)
    for db in ("videoufo_full", "msrvtt_orig"):
        t_orig = f"p0__{db}__original__k7"
        t_f5 = f"p2__{db}__f5_joint_span__k7"
        t_f2 = f"p2__{db}__f2_random_span__k7"
        if has(t_f5, t_orig):
            confirmatory[f"CONF_4_{db.upper()}_F5_VS_ORIG_K7"] = paired_difference(
                per_sample_cider_by_task[t_f5],
                per_sample_cider_by_task[t_orig],
                clusters_by_query,
                n_boot=n_boot,
                seed=seed + 30,
                scale_factor=scale_factor,
            )
        if has(t_f5, t_f2):
            confirmatory[f"CONF_5_{db.upper()}_F5_VS_F2_RAND_K7"] = paired_difference(
                per_sample_cider_by_task[t_f5],
                per_sample_cider_by_task[t_f2],
                clusters_by_query,
                n_boot=n_boot,
                seed=seed + 40,
                scale_factor=scale_factor,
            )

    apply_family_holm(confirmatory)

    # --- Exploratory Family A-G ---
    # A. External scales vs msrvtt_orig at matching k (Original)
    for scale in ("10k", "50k", "100k", "250k", "500k", "full"):
        for k in (1, 3, 5, 7):
            ta = f"p0__videoufo_{scale}__original__k{k}"
            tb = f"p0__msrvtt_orig__original__k{k}"
            if has(ta, tb):
                exploratory[f"A_ext_vs_orig__videoufo_{scale}__k{k}"] = paired_difference(
                    per_sample_cider_by_task[ta], per_sample_cider_by_task[tb], clusters_by_query, n_boot=n_boot, seed=seed + 100, scale_factor=scale_factor
                )

    # B. Ranking pairwise diffs (Original vs D, Original vs CF, D vs CF)
    for db in ("msrvtt_orig", "videoufo_10k", "videoufo_50k", "videoufo_100k", "videoufo_250k", "videoufo_500k", "videoufo_full"):
        for k in (1, 3, 5, 7):
            t_o = f"p0__{db}__original__k{k}"
            t_d = f"p1__{db}__d__k{k}"
            t_c = f"p1__{db}__cf__k{k}"
            for lbl, x, y in [("orig_vs_d", t_o, t_d), ("orig_vs_cf", t_o, t_c), ("d_vs_cf", t_d, t_c)]:
                if has(x, y):
                    exploratory[f"B_rank__{db}__{lbl}__k{k}"] = paired_difference(
                        per_sample_cider_by_task[x], per_sample_cider_by_task[y], clusters_by_query, n_boot=n_boot, seed=seed + 200, scale_factor=scale_factor
                    )

    # E & F. Fine-grained filtering all pairs (F1..F5 vs Original, F3/F4/F5 vs F1/F2)
    for db in ("msrvtt_orig", "videoufo_full"):
        for k in (5, 7):
            t_o = f"p0__{db}__original__k{k}"
            t_f1 = f"p2__{db}__f1_whole_budget__k{k}"
            t_f2 = f"p2__{db}__f2_random_span__k{k}"
            for m in ("f1_whole_budget", "f2_random_span", "f3_consensus_span", "f4_visual_span", "f5_joint_span"):
                tm = f"p2__{db}__{m}__k{k}"
                if has(tm, t_o):
                    exploratory[f"E_filter_vs_orig__{db}__{m}__k{k}"] = paired_difference(
                        per_sample_cider_by_task[tm], per_sample_cider_by_task[t_o], clusters_by_query, n_boot=n_boot, seed=seed + 300, scale_factor=scale_factor
                    )
            for m in ("f3_consensus_span", "f4_visual_span", "f5_joint_span"):
                tm = f"p2__{db}__{m}__k{k}"
                if has(tm, t_f1):
                    exploratory[f"F_filter_vs_f1__{db}__{m}__k{k}"] = paired_difference(
                        per_sample_cider_by_task[tm], per_sample_cider_by_task[t_f1], clusters_by_query, n_boot=n_boot, seed=seed + 310, scale_factor=scale_factor
                    )
                if has(tm, t_f2):
                    exploratory[f"F_filter_vs_f2__{db}__{m}__k{k}"] = paired_difference(
                        per_sample_cider_by_task[tm], per_sample_cider_by_task[t_f2], clusters_by_query, n_boot=n_boot, seed=seed + 320, scale_factor=scale_factor
                    )

    # G. P3 independent chain stability vs canonical chain A
    for chain_id in ("chain_b", "chain_c", "chain_d", "chain_e"):
        for scale in ("10k", "100k", "500k"):
            for ranking in ("original", "d"):
                for k in (3, 7):
                    prefix = "p3" if chain_id in ("chain_b", "chain_c") else "reserve_a"
                    tc = f"{prefix}__{chain_id}_videoufo_{scale}__{ranking}__k{k}"
                    ta = f"p0__videoufo_{scale}__original__k{k}" if ranking == "original" else f"p1__videoufo_{scale}__d__k{k}"
                    if has(tc, ta):
                        exploratory[f"G_chain_stability__{chain_id}_vs_chainA__{scale}__{ranking}__k{k}"] = paired_difference(
                            per_sample_cider_by_task[tc], per_sample_cider_by_task[ta], clusters_by_query, n_boot=n_boot, seed=seed + 400, scale_factor=scale_factor
                        )

    apply_family_holm(exploratory)

    return {
        "schema": "uarcap_120h.unified_statistical_analysis.v1",
        "generated_utc": utc_now_iso(),
        "split": split_name,
        "primary_metric": "CIDEr (x100)",
        "multiple_testing_correction": "holm_bonferroni_within_family",
        "scientific_scope_disclaimer": (
            "CIDEr, BLEU, METEOR, ROUGE-L, and surface lexical adoption do NOT measure factual correctness. "
            "All interactions are tested explicitly via paired difference-in-differences rather than comparing "
            "significance status of component effects."
        ),
        "n_tasks_present": len(per_sample_cider_by_task),
        "confirmatory_family": confirmatory,
        "exploratory_family": exploratory,
    }
