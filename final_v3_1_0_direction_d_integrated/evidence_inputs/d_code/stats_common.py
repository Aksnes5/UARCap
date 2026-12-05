"""Cluster-robust statistical inference compatible with block-stratified matched exchange.

Provides:
  1. Primary block-clustered inference over the disjoint exchange blocks (exact zero cross-block
     donor dependence), using small-cluster Student-t (df = B - 1) CIs/p-values AND block-level
     percentile cluster bootstrap (n_boot=2000).
  2. Multi-way CGM inference over (exchange_block_id, auxiliary_cluster_dim) sensitivity check,
     taking the conservative wider CI where applicable.
  3. Holm-Bonferroni family-wise adjustment and TOST practical equivalence classification.
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Sequence

import numpy as np
from scipy.stats import norm, t as student_t


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running = 0.0
    for rank, (orig_idx, pval) in enumerate(indexed):
        val = min(1.0, max(running, (m - rank) * pval))
        running = val
        adj[orig_idx] = val
    return adj


def _one_way_cluster_var_mean(diffs: np.ndarray, clusters: Sequence[str]) -> tuple[float, int]:
    n = len(diffs)
    if n <= 1:
        return 0.0, 0
    mu = float(np.mean(diffs))
    u = diffs - mu
    by_c: dict[str, float] = {}
    for ui, ci in zip(u, clusters):
        key = str(ci)
        by_c[key] = by_c.get(key, 0.0) + float(ui)
    g = len(by_c)
    if g <= 1:
        return 0.0, g
    s2 = sum(v * v for v in by_c.values())
    return (g / (g - 1.0)) * s2 / float(n * n), g


def _block_cluster_bootstrap(
    diffs: np.ndarray,
    clusters: Sequence[str],
    *,
    n_boot: int = 2000,
    seed: int = 20261204,
) -> tuple[float, float]:
    by_c: dict[str, np.ndarray] = {}
    buckets: dict[str, list[float]] = {}
    for x, c in zip(diffs, clusters):
        buckets.setdefault(str(c), []).append(float(x))
    keys = sorted(buckets.keys())
    g = len(keys)
    if g <= 1:
        mu = float(np.mean(diffs))
        return mu, mu
    sums = np.array([sum(buckets[k]) for k in keys], dtype=np.float64)
    cnts = np.array([len(buckets[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_boot, g))
    boot_means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return float(lo), float(hi)


def block_and_cgm_paired_inference(
    diffs: Sequence[float],
    block_ids: Sequence[str],
    *,
    aux_cluster_dims: dict[str, Sequence[str]] | None = None,
    scale_mult: float = 100.0,
    unit_label: str = "pp",
    equiv_margin: float | None = None,
    n_boot: int = 2000,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Compute block-clustered t-inference + block bootstrap + multi-way CGM sensitivity."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    est_raw = float(np.mean(arr)) if n > 0 else 0.0
    sd_raw = float(np.std(arr, ddof=1)) if n > 1 else 0.0

    var_blk, g_blk = _one_way_cluster_var_mean(arr, block_ids)
    se_blk_raw = math.sqrt(max(0.0, var_blk))

    # Multi-way CGM including exchange_block_id + any auxiliary cluster dims (e.g. top1_real_clip)
    all_dims: dict[str, list[str]] = {"exchange_block": [str(x) for x in block_ids]}
    for k, vals in (aux_cluster_dims or {}).items():
        all_dims[k] = [str(x) for x in vals]

    dim_names = list(all_dims.keys())
    per_dim_se: dict[str, float] = {}
    per_dim_n: dict[str, int] = {}
    var_ie = 0.0
    for r in range(1, len(dim_names) + 1):
        sign = 1.0 if (r % 2 == 1) else -1.0
        for subset in itertools.combinations(dim_names, r):
            if r == 1:
                v_s, g_s = _one_way_cluster_var_mean(arr, all_dims[subset[0]])
                per_dim_se[subset[0]] = round(math.sqrt(max(0.0, v_s)) * scale_mult, 4)
                per_dim_n[subset[0]] = g_s
            else:
                joint = ["||".join(all_dims[d][i] for d in subset) for i in range(n)]
                v_s, _ = _one_way_cluster_var_mean(arr, joint)
            var_ie += sign * v_s

    # Conservative PSD floor: never smaller than the largest 1-way cluster variance
    max_1way = max((_one_way_cluster_var_mean(arr, all_dims[d])[0] for d in dim_names), default=0.0)
    se_cgm_raw = math.sqrt(max(var_ie, max_1way, 0.0))

    # Primary conservative SE = max(block SE, multi-way CGM SE)
    se_primary_raw = max(se_blk_raw, se_cgm_raw)
    df = max(1, g_blk - 1)
    t_crit = float(student_t.ppf(0.975, df)) if df < 200 else 1.959963984540054

    if se_primary_raw > 0.0:
        t_stat = est_raw / se_primary_raw
        p_val = float(2.0 * student_t.sf(abs(t_stat), df))
    else:
        t_stat = 0.0
        p_val = 1.0 if abs(est_raw) < 1e-12 else 0.0

    ci_t_lo = est_raw - t_crit * se_primary_raw
    ci_t_hi = est_raw + t_crit * se_primary_raw

    boot_lo, boot_hi = _block_cluster_bootstrap(arr, block_ids, n_boot=n_boot, seed=seed)
    # Envelope across all dims if aux dims present
    env_lo, env_hi = boot_lo, boot_hi
    for d in dim_names:
        if d == "exchange_block":
            continue
        blo, bhi = _block_cluster_bootstrap(arr, all_dims[d], n_boot=n_boot, seed=seed + 13)
        env_lo = min(env_lo, blo)
        env_hi = max(env_hi, bhi)

    est = est_raw * scale_mult
    se_p = se_primary_raw * scale_mult
    ci_t = [round(ci_t_lo * scale_mult, 3), round(ci_t_hi * scale_mult, 3)]
    ci_boot = [round(env_lo * scale_mult, 3), round(env_hi * scale_mult, 3)]

    # TOST equivalence status (uses conservative outer CI envelope vs ±equiv_margin)
    tost_status = None
    if equiv_margin is not None:
        outer_lo = min(ci_t[0], ci_boot[0])
        outer_hi = max(ci_t[1], ci_boot[1])
        if outer_lo > -equiv_margin and outer_hi < equiv_margin:
            tost_status = "EQUIVALENT_WITHIN_MARGIN"
        elif outer_lo > 0.0:
            tost_status = "SIGNIFICANT_POSITIVE"
        elif outer_hi < 0.0:
            tost_status = "SIGNIFICANT_NEGATIVE"
        else:
            tost_status = "INCONCLUSIVE"

    return {
        "n_items": n,
        "unit": unit_label,
        "estimate_raw": round(est_raw, 6),
        "estimate": round(est, 3),
        "item_sd_raw": round(sd_raw, 6),
        "se_block_raw": round(se_blk_raw, 6),
        "se_cgm_raw": round(se_cgm_raw, 6),
        "se_primary": round(se_p, 3),
        "df_blocks": df,
        "t_stat": round(t_stat, 4),
        "p_float": p_val,
        "p_display": f"{p_val:.2e}" if p_val < 1e-4 else f"{p_val:.4f}",
        "ci95_block_t": ci_t,
        "ci95_cluster_bootstrap_envelope": ci_boot,
        "ci95_half_width": round(0.5 * (ci_t[1] - ci_t[0]), 3),
        "per_dim_n_clusters": per_dim_n,
        "per_dim_se": per_dim_se,
        "equiv_margin": equiv_margin,
        "status_preliminary": tost_status,
        "bootstrap_replicates": n_boot,
    }
