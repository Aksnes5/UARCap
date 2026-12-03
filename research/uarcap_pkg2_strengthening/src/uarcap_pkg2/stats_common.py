"""Shared multi-way CGM cluster-robust inference, Holm adjustment, and partition diagnostics."""
from __future__ import annotations

import itertools
import math
from typing import Any, Sequence

import numpy as np
from scipy.stats import norm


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


def _one_way_cluster_var_mean(diffs: np.ndarray, clusters: Sequence[str]) -> float:
    n = len(diffs)
    if n <= 1:
        return 0.0
    mu = float(np.mean(diffs))
    u = diffs - mu
    by_c: dict[str, float] = {}
    for ui, ci in zip(u, clusters):
        key = str(ci)
        by_c[key] = by_c.get(key, 0.0) + float(ui)
    g = len(by_c)
    if g <= 1:
        return 0.0
    s2 = sum(v * v for v in by_c.values())
    return (g / (g - 1.0)) * s2 / float(n * n)


def _partition_signature(clusters: Sequence[str]) -> tuple[int, ...]:
    mapping: dict[str, int] = {}
    sig: list[int] = []
    for c in clusters:
        k = str(c)
        if k not in mapping:
            mapping[k] = len(mapping)
        sig.append(mapping[k])
    return tuple(sig)


def multiway_cgm_paired_inference(
    diffs: Sequence[float],
    cluster_dims: dict[str, Sequence[str]],
    *,
    scale_mult: float = 100.0,
    unit_label: str = "pp",
    n_boot: int = 2000,
    seed: int = 20261204,
) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    est = float(np.mean(arr)) if n > 0 else 0.0
    sd_item = float(np.std(arr, ddof=1)) if n > 1 else 0.0

    dim_names = list(cluster_dims.keys())
    if not (1 <= len(dim_names) <= 3):
        raise ValueError(f"Expected 1..3 cluster dimensions; got {len(dim_names)}")

    per_dim_var: dict[str, float] = {}
    per_dim_n: dict[str, int] = {}
    part_sigs: dict[str, tuple[int, ...]] = {}
    clean_cols: dict[str, list[str]] = {}
    for name in dim_names:
        col = [str(x) for x in cluster_dims[name]]
        if len(col) != n:
            raise ValueError(f"Cluster column {name} length {len(col)} != n {n}")
        clean_cols[name] = col
        per_dim_n[name] = len(set(col))
        per_dim_var[name] = _one_way_cluster_var_mean(arr, col)
        part_sigs[name] = _partition_signature(col)

    unique_partitions = len(set(part_sigs.values()))
    eff_min_clusters = min(per_dim_n.values())

    var_ie = 0.0
    for r in range(1, len(dim_names) + 1):
        sign = 1.0 if (r % 2 == 1) else -1.0
        for subset in itertools.combinations(dim_names, r):
            if r == 1:
                v_s = per_dim_var[subset[0]]
            else:
                joint = ["||".join(clean_cols[d][i] for d in subset) for i in range(n)]
                v_s = _one_way_cluster_var_mean(arr, joint)
            var_ie += sign * v_s

    var_cgm = max(var_ie, max(per_dim_var.values()))
    se_cgm = math.sqrt(max(0.0, var_cgm))
    z = est / se_cgm if se_cgm > 0 else (0.0 if est == 0.0 else math.copysign(1e6, est))
    p_info = exact_two_sided_z_p(z)
    z95 = 1.959963984540054
    ci_wald = [est - z95 * se_cgm, est + z95 * se_cgm]

    rng = np.random.default_rng(seed)
    per_dim_boot: dict[str, list[float]] = {}
    for name in dim_names:
        col = clean_cols[name]
        groups: dict[str, list[int]] = {}
        for idx, cid in enumerate(col):
            groups.setdefault(cid, []).append(idx)
        keys = list(groups.keys())
        g = len(keys)
        c_sum = np.array([float(np.sum(arr[groups[k]])) for k in keys], dtype=np.float64)
        c_cnt = np.array([float(len(groups[k])) for k in keys], dtype=np.float64)
        draw = rng.integers(0, g, size=(n_boot, g))
        b_est = c_sum[draw].sum(axis=1) / np.maximum(c_cnt[draw].sum(axis=1), 1.0)
        lo, hi = np.percentile(b_est, [2.5, 97.5])
        per_dim_boot[name] = [float(lo), float(hi)]

    env_lo = min(ci[0] for ci in per_dim_boot.values())
    env_hi = max(ci[1] for ci in per_dim_boot.values())

    return {
        "n_items": n,
        "unit": unit_label,
        "estimate_raw": round(est, 6),
        "estimate": round(scale_mult * est, 3),
        "item_sd_raw": round(sd_item, 6),
        "se_cgm_raw": round(se_cgm, 6),
        "se_cgm": round(scale_mult * se_cgm, 3),
        "z": round(z, 6),
        "p_float": p_info["p_float"],
        "log10_p": p_info["log10_p"],
        "p_display": p_info["p_display"],
        "ci95_wald": [round(scale_mult * ci_wald[0], 3), round(scale_mult * ci_wald[1], 3)],
        "ci95_boot_envelope": [round(scale_mult * env_lo, 3), round(scale_mult * env_hi, 3)],
        "ci95_half_width": round(0.5 * scale_mult * (env_hi - env_lo), 3),
        "nominal_cluster_dims": dim_names,
        "actual_distinct_partitions": unique_partitions,
        "per_dim_n_clusters": per_dim_n,
        "effective_min_clusters": eff_min_clusters,
        "finite_cluster_warning": eff_min_clusters < 50,
        "bootstrap_replicates": n_boot,
    }
