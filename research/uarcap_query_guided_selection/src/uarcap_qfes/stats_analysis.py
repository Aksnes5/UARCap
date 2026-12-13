"""Unified Paired Statistical Inference Engine (Section 17).

Strict statistical disciplines enforced in code:
1. Source-video clustered paired bootstrap for per-sample metrics (CIDEr per-sample, ROUGE_L, METEOR).
2. Corpus-level cluster-resampled bootstrap for corpus-level metrics (BLEU-1..4) — NEVER erroneously
   averaging corpus metrics as independent per-sample values!
3. Random-seed pooling (F2-A and F2-B): reported individually AND averaged per query BEFORE paired
   inference so effective sample size `N` is NEVER inflated to `2N`.
4. Explicit paired difference-in-differences `(A - B) - (C - D)` for all interactions (Database x Budget,
   Ranking x Budget) — NEVER inferring a significant interaction merely because one effect is significant
   and another is not.
5. Holm-Bonferroni multiple-testing correction strictly separated between Confirmatory Family
   (`CONF_1..CONF_8`) and Exploratory Family (`EXP_A..EXP_K`).
6. Explicit non-factuality disclaimer embedded in every statistical artifact.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

from .atomic_io import utc_now_iso
from .constants import PROTOCOL_VERSION


# ---------------------------------------------------------------------------
# Holm-Bonferroni Multiple Testing Control
# ---------------------------------------------------------------------------

def holm_bonferroni(p_values: Mapping[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Step-down Holm-Bonferroni correction strictly within one declared hypothesis family."""
    items = sorted(((str(k), float(v)) for k, v in p_values.items()), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    still_rejecting = True
    for rank_idx, (hyp_id, raw_p) in enumerate(items):
        mult = m - rank_idx
        adj = min(1.0, max(running_max, raw_p * mult))
        running_max = adj
        if still_rejecting and adj < alpha:
            rej = True
        else:
            rej = False
            still_rejecting = False
        out[hyp_id] = {
            "raw_p": round(raw_p, 8),
            "adjusted_p_holm": round(adj, 8),
            "rank_in_family": rank_idx + 1,
            "family_size": m,
            "reject_at_alpha": rej,
            "alpha": alpha,
        }
    return out


# ---------------------------------------------------------------------------
# Per-Sample Source-Clustered Paired Bootstrap
# ---------------------------------------------------------------------------

def source_clustered_bootstrap_paired(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    cluster_by_query: Mapping[str, str] | None = None,
    n_boot: int = 10000,
    seed: int = 42,
    scale_factor: float = 100.0,
) -> dict[str, Any]:
    """Paired cluster bootstrap on `(scores_a[q] - scores_b[q]) * scale_factor` over video clusters."""
    common = sorted(set(scores_a) & set(scores_b))
    if not common:
        return {"error": "NO_OVERLAPPING_QUERIES", "n_queries": 0}

    diffs = np.asarray([(float(scores_a[q]) - float(scores_b[q])) * scale_factor for q in common], dtype=np.float64)
    clusters: dict[str, list[int]] = {}
    for idx, q in enumerate(common):
        cid = str(cluster_by_query[q]) if (cluster_by_query and q in cluster_by_query) else q
        clusters.setdefault(cid, []).append(idx)

    c_lists = list(clusters.values())
    n_c = len(c_lists)
    c_sums = np.asarray([float(np.sum(diffs[idxs])) for idxs in c_lists], dtype=np.float64)
    c_lens = np.asarray([len(idxs) for idxs in c_lists], dtype=np.float64)

    obs_mean = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    # Vectorized chunked sampling for fast CPU execution
    chunk = 1000
    for st in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - st)
        draw = rng.integers(0, n_c, size=(sz, n_c))
        num = np.sum(c_sums[draw], axis=1)
        den = np.sum(c_lens[draw], axis=1)
        boot_means[st : st + sz] = num / np.maximum(den, 1.0)

    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # Uncentered two-sided paired bootstrap zero-crossing proportion + finite-sample plus-one sensitivity (E05)
    n_ge = int(np.sum(boot_means >= 0.0))
    n_le = int(np.sum(boot_means <= 0.0))
    tail_count = min(n_ge, n_le)
    p_ge = float(n_ge) / float(n_boot)
    p_le = float(n_le) / float(n_boot)
    p_two = min(1.0, 2.0 * min(p_ge, p_le))
    p_plus_one = min(1.0, float(2 * tail_count + 1) / float(n_boot + 1))

    wins = int(np.sum(diffs > 1e-12))
    losses = int(np.sum(diffs < -1e-12))
    ties = int(len(diffs) - wins - losses)
    return {
        "n_queries": len(common),
        "n_clusters": n_c,
        "n_boot": n_boot,
        "mean_a": round(float(np.mean([scores_a[q] for q in common])) * scale_factor, 4),
        "mean_b": round(float(np.mean([scores_b[q] for q in common])) * scale_factor, 4),
        "mean_diff": round(obs_mean, 4),
        "ci95_low": round(float(ci_lo), 4),
        "ci95_high": round(float(ci_hi), 4),
        "p_two_sided": round(p_two, 8),
        "p_plus_one": round(p_plus_one, 8),
        "tail_count": tail_count,
        "p_resolution": round(1.0 / float(n_boot), 8),
        "bootstrap_algorithm": "uncentered_paired_zero_crossing",
        "ci_type": "per_comparison_percentile_95_not_simultaneous",
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": round(wins / float(len(common)), 6),
    }


# ---------------------------------------------------------------------------
# Corpus-Level Cluster-Resampled BLEU-1..4 (Never Per-Sample Averaged!)
# ---------------------------------------------------------------------------

def _ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _precompute_bleu_suff_stats(
    hyp_text: str,
    ref_texts: Sequence[str],
    max_n: int = 4,
) -> tuple[list[int], list[int], int, int]:
    """Sufficient n-gram statistics for exact corpus BLEU aggregation over arbitrary resamples."""
    htoks = hyp_text.lower().split()
    h_len = len(htoks)
    ref_tok_lists = [r.lower().split() for r in ref_texts if r.strip()]
    if not ref_tok_lists:
        return [0] * max_n, [0] * max_n, h_len, 0
    # Closest reference length (standard Papineni et al. / pycocoevalcap tie-break: shortest on tie)
    closest_r = min((len(rt) for rt in ref_tok_lists), key=lambda rl: (abs(rl - h_len), rl))
    clipped = []
    totals = []
    for n in range(1, max_n + 1):
        h_ng = _ngrams(htoks, n)
        max_ref: Counter[tuple[str, ...]] = Counter()
        for rt in ref_tok_lists:
            r_ng = _ngrams(rt, n)
            for k, v in r_ng.items():
                if v > max_ref[k]:
                    max_ref[k] = v
        c_hit = sum(min(cnt, max_ref[ng]) for ng, cnt in h_ng.items())
        clipped.append(c_hit)
        totals.append(max(0, h_len - n + 1))
    return clipped, totals, h_len, closest_r


def compute_corpus_bleu_from_stats(
    clipped_sums: Sequence[float],
    total_sums: Sequence[float],
    hyp_len_sum: float,
    ref_len_sum: float,
) -> dict[str, float]:
    if hyp_len_sum <= 0:
        return {f"Bleu_{n}": 0.0 for n in range(1, len(clipped_sums) + 1)}
    bp = 1.0 if hyp_len_sum > ref_len_sum else math.exp(1.0 - (ref_len_sum / max(hyp_len_sum, 1e-12)))
    out: dict[str, float] = {}
    log_sum = 0.0
    zero_hit = False
    for idx, (c, t) in enumerate(zip(clipped_sums, total_sums), start=1):
        if c <= 0 or t <= 0:
            zero_hit = True
            out[f"Bleu_{idx}"] = 0.0
        else:
            log_sum += math.log(c / t)
            out[f"Bleu_{idx}"] = 0.0 if zero_hit else round(bp * math.exp(log_sum / idx), 6)
    return out


def corpus_bleu_cluster_bootstrap(
    hyps_a: Mapping[str, str],
    hyps_b: Mapping[str, str],
    refs_by_query: Mapping[str, Sequence[str]],
    cluster_by_query: Mapping[str, str] | None = None,
    n_boot: int = 2000,
    seed: int = 42,
    max_n: int = 4,
) -> dict[str, Any]:
    """Exact corpus-level BLEU-1..4 paired cluster bootstrap (recomputes corpus BLEU on every draw!)."""
    common = sorted(set(hyps_a) & set(hyps_b) & set(refs_by_query))
    if not common:
        return {"error": "NO_OVERLAPPING_QUERIES", "n_queries": 0}

    # Precompute sufficient statistics per query, then aggregate per cluster for O(N_clusters) resampling
    clusters: dict[str, list[int]] = {}
    for idx, q in enumerate(common):
        cid = str(cluster_by_query[q]) if (cluster_by_query and q in cluster_by_query) else q
        clusters.setdefault(cid, []).append(idx)

    # Arrays of shape [N_queries, max_n] and [N_queries]
    ca_arr = np.zeros((len(common), max_n), dtype=np.float64)
    ta_arr = np.zeros((len(common), max_n), dtype=np.float64)
    ha_arr = np.zeros(len(common), dtype=np.float64)
    ra_arr = np.zeros(len(common), dtype=np.float64)

    cb_arr = np.zeros((len(common), max_n), dtype=np.float64)
    tb_arr = np.zeros((len(common), max_n), dtype=np.float64)
    hb_arr = np.zeros(len(common), dtype=np.float64)
    rb_arr = np.zeros(len(common), dtype=np.float64)

    for i, q in enumerate(common):
        refs = refs_by_query[q]
        c1, t1, h1, r1 = _precompute_bleu_suff_stats(hyps_a[q], refs, max_n=max_n)
        c2, t2, h2, r2 = _precompute_bleu_suff_stats(hyps_b[q], refs, max_n=max_n)
        ca_arr[i], ta_arr[i], ha_arr[i], ra_arr[i] = c1, t1, h1, r1
        cb_arr[i], tb_arr[i], hb_arr[i], rb_arr[i] = c2, t2, h2, r2

    obs_a = compute_corpus_bleu_from_stats(ca_arr.sum(0), ta_arr.sum(0), float(ha_arr.sum()), float(ra_arr.sum()))
    obs_b = compute_corpus_bleu_from_stats(cb_arr.sum(0), tb_arr.sum(0), float(hb_arr.sum()), float(rb_arr.sum()))

    c_lists = list(clusters.values())
    n_c = len(c_lists)
    c_ca = np.asarray([ca_arr[idxs].sum(0) for idxs in c_lists])
    c_ta = np.asarray([ta_arr[idxs].sum(0) for idxs in c_lists])
    c_ha = np.asarray([ha_arr[idxs].sum() for idxs in c_lists])
    c_ra = np.asarray([ra_arr[idxs].sum() for idxs in c_lists])

    c_cb = np.asarray([cb_arr[idxs].sum(0) for idxs in c_lists])
    c_tb = np.asarray([tb_arr[idxs].sum(0) for idxs in c_lists])
    c_hb = np.asarray([hb_arr[idxs].sum() for idxs in c_lists])
    c_rb = np.asarray([rb_arr[idxs].sum() for idxs in c_lists])

    rng = np.random.default_rng(seed)
    boot_diffs: dict[str, list[float]] = {f"Bleu_{n}": [] for n in range(1, max_n + 1)}
    for _ in range(n_boot):
        draw = rng.integers(0, n_c, size=n_c)
        ba = compute_corpus_bleu_from_stats(c_ca[draw].sum(0), c_ta[draw].sum(0), float(c_ha[draw].sum()), float(c_ra[draw].sum()))
        bb = compute_corpus_bleu_from_stats(c_cb[draw].sum(0), c_tb[draw].sum(0), float(c_hb[draw].sum()), float(c_rb[draw].sum()))
        for n in range(1, max_n + 1):
            k = f"Bleu_{n}"
            boot_diffs[k].append((ba[k] - bb[k]) * 100.0)

    metrics_res: dict[str, Any] = {}
    for n in range(1, max_n + 1):
        k = f"Bleu_{n}"
        arr = np.asarray(boot_diffs[k], dtype=np.float64)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p_two = min(1.0, 2.0 * min(float(np.mean(arr >= 0.0)), float(np.mean(arr <= 0.0))))
        metrics_res[k] = {
            "corpus_a_x100": round(obs_a[k] * 100.0, 4),
            "corpus_b_x100": round(obs_b[k] * 100.0, 4),
            "corpus_diff_x100": round((obs_a[k] - obs_b[k]) * 100.0, 4),
            "ci95_low": round(float(lo), 4),
            "ci95_high": round(float(hi), 4),
            "p_two_sided": round(p_two, 8),
        }

    return {
        "aggregation_method": "CORPUS_LEVEL_CLUSTER_RESAMPLED_BOOTSTRAP",
        "never_per_sample_averaged": True,
        "n_queries": len(common),
        "n_clusters": n_c,
        "n_boot": n_boot,
        "metrics": metrics_res,
    }


# ---------------------------------------------------------------------------
# Random-Seed Pooling (F2-A + F2-B Without Sample-Size Inflation!)
# ---------------------------------------------------------------------------

def pool_random_seeds_per_query(
    scores_seed_a: Mapping[str, float],
    scores_seed_b: Mapping[str, float],
    expected_ids: set[str] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Average F2-A and F2-B per query BEFORE paired inference so sample size N is NEVER doubled.

    Fixes E04 (P1): both seeds must cover the exact same non-empty query set (and `expected_ids` if
    provided); partial or mismatched random arms are rejected cleanly rather than silently paired.
    """
    keys_a = set(scores_seed_a)
    keys_b = set(scores_seed_b)
    if not keys_a or not keys_b or keys_a != keys_b:
        return {}, {
            "error": "RANDOM_SEED_KEY_SET_MISMATCH",
            "n_queries": 0,
            "n_seed_a": len(keys_a),
            "n_seed_b": len(keys_b),
            "only_in_seed_a": len(keys_a - keys_b),
            "only_in_seed_b": len(keys_b - keys_a),
            "sample_size_inflated": False,
        }
    if expected_ids is not None and keys_a != expected_ids:
        return {}, {
            "error": "RANDOM_SEED_EXPECTED_IDS_MISMATCH",
            "n_queries": 0,
            "n_expected": len(expected_ids),
            "n_missing": len(expected_ids - keys_a),
            "n_extra": len(keys_a - expected_ids),
            "sample_size_inflated": False,
        }
    common = sorted(keys_a)
    pooled = {q: 0.5 * (float(scores_seed_a[q]) + float(scores_seed_b[q])) for q in common}
    mean_a = float(np.mean([scores_seed_a[q] for q in common])) * 100.0
    mean_b = float(np.mean([scores_seed_b[q] for q in common])) * 100.0
    summary = {
        "n_queries": len(common),
        "sample_size_inflated": False,
        "exact_key_set_match": True,
        "seed_a_mean_x100": round(mean_a, 4),
        "seed_b_mean_x100": round(mean_b, 4),
        "pooled_mean_x100": round(0.5 * (mean_a + mean_b), 4),
        "seed_abs_diff_x100": round(abs(mean_a - mean_b), 4),
    }
    return pooled, summary


# ---------------------------------------------------------------------------
# Explicit Paired Difference-in-Differences (Interaction Testing)
# ---------------------------------------------------------------------------

def paired_did_interaction(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    scores_c: Mapping[str, float],
    scores_d: Mapping[str, float],
    cluster_by_query: Mapping[str, str] | None = None,
    n_boot: int = 10000,
    seed: int = 42,
    scale_factor: float = 100.0,
) -> dict[str, Any]:
    """Direct paired test of interaction `(A - B) - (C - D)` via cluster bootstrap."""
    common = sorted(set(scores_a) & set(scores_b) & set(scores_c) & set(scores_d))
    eff_ab = {q: float(scores_a[q]) - float(scores_b[q]) for q in common}
    eff_cd = {q: float(scores_c[q]) - float(scores_d[q]) for q in common}
    res = source_clustered_bootstrap_paired(
        eff_ab, eff_cd, cluster_by_query=cluster_by_query, n_boot=n_boot, seed=seed, scale_factor=scale_factor
    )
    res["effect_ab_mean"] = round(float(np.mean(list(eff_ab.values()))) * scale_factor, 4) if common else 0.0
    res["effect_cd_mean"] = round(float(np.mean(list(eff_cd.values()))) * scale_factor, 4) if common else 0.0
    res["interaction_test_type"] = "DIRECT_PAIRED_DIFFERENCE_IN_DIFFERENCES"
    return res


# ---------------------------------------------------------------------------
# Unified Separated Confirmatory vs Exploratory Statistical Suite
# ---------------------------------------------------------------------------

def run_unified_statistical_suite(
    confirmatory_tests: Mapping[str, dict[str, Any]],
    exploratory_tests: Mapping[str, dict[str, Any]],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Apply strictly separated Holm-Bonferroni corrections to Confirmatory vs Exploratory families."""
    conf_p = {k: float(v["p_two_sided"]) for k, v in confirmatory_tests.items() if "p_two_sided" in v}
    exp_p = {k: float(v["p_two_sided"]) for k, v in exploratory_tests.items() if "p_two_sided" in v}

    conf_hb = holm_bonferroni(conf_p, alpha=alpha) if conf_p else {}
    exp_hb = holm_bonferroni(exp_p, alpha=alpha) if exp_p else {}

    conf_out = {k: {**v, **conf_hb.get(k, {})} for k, v in confirmatory_tests.items()}
    exp_out = {k: {**v, **exp_hb.get(k, {})} for k, v in exploratory_tests.items()}

    return {
        "schema": "uarcap_v3.unified_statistical_report.v1",
        "protocol_version": PROTOCOL_VERSION,
        "generated_utc": utc_now_iso(),
        "multiple_testing_control": "SEPARATED_HOLM_BONFERRONI_CONFIRMATORY_VS_EXPLORATORY",
        "alpha": alpha,
        "confirmatory_family_size": len(conf_hb),
        "exploratory_family_size": len(exp_hb),
        "confirmatory_results": conf_out,
        "exploratory_results": exp_out,
        "non_factuality_disclaimer": (
            "CIDEr, BLEU-1..4, METEOR, ROUGE-L, SPICE, and surface lexical adoption measure n-gram/semantic "
            "reference similarity, NOT factual correctness. Only P9 VidHalluc ACH-MCQ evaluates official ground-truth "
            "action-conflict labels (as cross-task generalization)."
        ),
    }


# ---------------------------------------------------------------------------
# S05: Explicit Metric Estimand Separation (CORPUS vs MEAN_SENTENCE)
# ---------------------------------------------------------------------------

METRIC_ESTIMAND_CONTRACT: dict[str, dict[str, Any]] = {
    "CORPUS_METEOR": {
        "aggregation": "corpus_sufficient_statistics",
        "per_sample_bootstrap_valid": False,
        "ci_policy": "POINT_ESTIMATE_ONLY_UNLESS_CORPUS_RESAMPLED",
        "note": "Java METEOR 1.5 corpus score aggregates chunk/alignment counts across corpus; NEVER attach per-sample mean bootstrap CI.",
    },
    "MEAN_SENTENCE_METEOR": {
        "aggregation": "arithmetic_mean_per_video",
        "per_sample_bootstrap_valid": True,
        "ci_policy": "PER_SAMPLE_PAIRED_BOOTSTRAP_VALID",
        "note": "Mean of per-video METEOR scores; can move in the opposite direction from CORPUS_METEOR.",
    },
    "CORPUS_BLEU": {
        "aggregation": "corpus_clipped_ngrams_and_bp",
        "per_sample_bootstrap_valid": False,
        "ci_policy": "CORPUS_CLUSTER_BOOTSTRAP_OR_POINT_ESTIMATE_ONLY",
        "note": "Corpus BLEU-1..4 MUST be resampled via corpus sufficient-statistic re-aggregation, never sentence mean.",
    },
    "MEAN_SENTENCE_BLEU": {
        "aggregation": "arithmetic_mean_per_video",
        "per_sample_bootstrap_valid": True,
        "ci_policy": "OPT_IN_EXPLORATORY_ONLY",
        "note": "Sentence-level BLEU mean; distinct estimand from official CORPUS_BLEU.",
    },
    "MEAN_SENTENCE_ROUGE_L": {
        "aggregation": "arithmetic_mean_per_video",
        "per_sample_bootstrap_valid": True,
        "ci_policy": "PER_SAMPLE_PAIRED_BOOTSTRAP_VALID",
        "note": "COCO ROUGE-L overall equals arithmetic mean of per-video ROUGE-L.",
    },
    "CIDER_FIXED_IDF_MEAN": {
        "aggregation": "arithmetic_mean_per_video_fixed_split_idf",
        "per_sample_bootstrap_valid": True,
        "ci_policy": "PER_SAMPLE_PAIRED_BOOTSTRAP_FIXED_IDF",
        "note": "Per-video CIDEr under split fixed IDF.",
    },
}


def summarize_metric_estimand_paired(
    estimand: str,
    *,
    corpus_score_a: float | None = None,
    corpus_score_b: float | None = None,
    per_sample_a: Mapping[str, float] | None = None,
    per_sample_b: Mapping[str, float] | None = None,
    cluster_by_query: Mapping[str, str] | None = None,
    n_boot: int = 10000,
    seed: int = 42,
    scale_factor: float = 1.0,
    allow_per_sample_ci_on_corpus: bool = False,
) -> dict[str, Any]:
    """Enforce S05 estimand separation: never apply per-sample bootstrap CI to CORPUS_METEOR / CORPUS_BLEU."""
    if estimand not in METRIC_ESTIMAND_CONTRACT:
        raise ValueError(f"Unknown metric estimand: {estimand!r}. Allowed: {sorted(METRIC_ESTIMAND_CONTRACT)}")
    spec = METRIC_ESTIMAND_CONTRACT[estimand]

    if not spec["per_sample_bootstrap_valid"]:
        if allow_per_sample_ci_on_corpus:
            raise ValueError(
                f"S05_ESTIMAND_VIOLATION: Per-sample paired bootstrap CI is strictly forbidden for {estimand}; "
                f"re-aggregate corpus sufficient statistics per resample or report point estimate only."
            )
        if corpus_score_a is None or corpus_score_b is None:
            raise ValueError(f"{estimand} requires explicit corpus_score_a and corpus_score_b")
        diff = (float(corpus_score_a) - float(corpus_score_b)) * scale_factor
        return {
            "estimand": estimand,
            "aggregation": spec["aggregation"],
            "ci_status": "POINT_ESTIMATE_ONLY_CORPUS_ESTIMAND",
            "score_a": round(float(corpus_score_a) * scale_factor, 6),
            "score_b": round(float(corpus_score_b) * scale_factor, 6),
            "diff_a_minus_b": round(diff, 6),
            "ci95_low": None,
            "ci95_high": None,
            "note": spec["note"],
        }

    if per_sample_a is None or per_sample_b is None:
        raise ValueError(f"{estimand} requires per_sample_a and per_sample_b mappings")
    boot = source_clustered_bootstrap_paired(
        per_sample_a,
        per_sample_b,
        cluster_by_query=cluster_by_query,
        n_boot=n_boot,
        seed=seed,
        scale_factor=scale_factor,
    )
    return {
        "estimand": estimand,
        "aggregation": spec["aggregation"],
        "ci_status": "PER_SAMPLE_PAIRED_BOOTSTRAP",
        "score_a": boot["mean_a"],
        "score_b": boot["mean_b"],
        "diff_a_minus_b": boot["mean_diff"],
        "ci95_low": boot["ci95_low"],
        "ci95_high": boot["ci95_high"],
        "p_two_sided": boot["p_two_sided"],
        "p_plus_one": boot["p_plus_one"],
        "n_queries": boot["n_queries"],
        "n_boot": boot["n_boot"],
        "note": spec["note"],
    }
