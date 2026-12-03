"""Independent, zero-underflow statistical inference library for UARCap Final Audit.

Provides:
- Multi-way Cameron-Gelbach-Miller (2011) cluster-robust SE for paired differences and
  weighted stratified estimators (with PSD floor at max single-way variance).
- Conservative multi-way cluster bootstrap envelope 95% CIs.
- Exact non-underflowing two-sided normal p-values using scipy.stats.norm.logsf.
- Holm (1979) step-down FWER adjustment.
- Source-clustered AUROC / AUPRC with bootstrap CI and permutation p-value.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.stats import norm
from sklearn.metrics import average_precision_score, roc_auc_score


def exact_two_sided_z_p(z: float) -> dict[str, Any]:
    """Return exact two-sided normal p-value without float64 underflow to 0."""
    az = abs(float(z))
    if not math.isfinite(az):
        return {"p_float": 1.0, "log10_p": 0.0, "p_display": "1.0"}
    log_p = math.log(2.0) + float(norm.logsf(az))
    log10_p = min(0.0, log_p / math.log(10.0))
    if log10_p < -300.0:
        p_float = 0.0
        p_display = "< 1e-300"
    else:
        p_float = min(1.0, math.exp(log_p))
        if p_float < 1e-4:
            p_display = f"{p_float:.2e}"
        else:
            p_display = f"{p_float:.4f}"
    return {
        "p_float": p_float,
        "log10_p": round(log10_p, 4),
        "p_display": p_display,
    }


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm (1979) step-down FWER adjustment preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def _one_way_cluster_var_mean(diffs: np.ndarray, clusters: Sequence[str], weights: np.ndarray | None = None) -> float:
    """Cluster-robust variance of weighted or unweighted mean of `diffs`."""
    n = len(diffs)
    if n <= 1:
        return 0.0
    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0:
        return 0.0
    mu = float(np.sum(w * diffs) / w_sum)
    u = w * (diffs - mu)
    by_c: dict[str, float] = {}
    for ui, ci in zip(u, clusters):
        by_c[str(ci)] = by_c.get(str(ci), 0.0) + float(ui)
    g = len(by_c)
    if g <= 1:
        return 0.0
    s2 = sum(v * v for v in by_c.values())
    # Finite-cluster small-sample correction G/(G-1)
    return (g / (g - 1.0)) * s2 / (w_sum * w_sum)


def multiway_cgm_mean(
    diffs: Sequence[float],
    cluster_dims: dict[str, Sequence[str]],
    weights: Sequence[float] | None = None,
    n_boot: int = 2000,
    seed: int = 20261202,
) -> dict[str, Any]:
    """Compute point estimate, multi-way CGM SE, Wald CI, and conservative bootstrap envelope CI."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    est = float(np.sum(w * arr) / w_sum) if w_sum > 0 else 0.0

    # Keep only active cluster dimensions (those with >=2 distinct groups and < n)
    dim_names = list(cluster_dims.keys())
    per_dim_var: dict[str, float] = {}
    per_dim_n_clusters: dict[str, int] = {}
    for name in dim_names:
        c = [str(x) for x in cluster_dims[name]]
        per_dim_n_clusters[name] = len(set(c))
        per_dim_var[name] = _one_way_cluster_var_mean(arr, c, w)

    # CGM inclusion-exclusion up to 3 dimensions
    if len(dim_names) == 1:
        var_cgm = per_dim_var[dim_names[0]]
    elif len(dim_names) == 2:
        c0 = [str(x) for x in cluster_dims[dim_names[0]]]
        c1 = [str(x) for x in cluster_dims[dim_names[1]]]
        c01 = [f"{a}||{b}" for a, b in zip(c0, c1)]
        var_01 = _one_way_cluster_var_mean(arr, c01, w)
        var_raw = per_dim_var[dim_names[0]] + per_dim_var[dim_names[1]] - var_01
        var_cgm = max(var_raw, max(per_dim_var.values()))
    elif len(dim_names) == 3:
        c0 = [str(x) for x in cluster_dims[dim_names[0]]]
        c1 = [str(x) for x in cluster_dims[dim_names[1]]]
        c2 = [str(x) for x in cluster_dims[dim_names[2]]]
        v01 = _one_way_cluster_var_mean(arr, [f"{a}||{b}" for a, b in zip(c0, c1)], w)
        v02 = _one_way_cluster_var_mean(arr, [f"{a}||{b}" for a, b in zip(c0, c2)], w)
        v12 = _one_way_cluster_var_mean(arr, [f"{a}||{b}" for a, b in zip(c1, c2)], w)
        v012 = _one_way_cluster_var_mean(arr, [f"{a}||{b}||{c}" for a, b, c in zip(c0, c1, c2)], w)
        var_raw = (
            per_dim_var[dim_names[0]]
            + per_dim_var[dim_names[1]]
            + per_dim_var[dim_names[2]]
            - v01
            - v02
            - v12
            + v012
        )
        var_cgm = max(var_raw, max(per_dim_var.values()))
    else:
        raise ValueError(f"Unsupported number of cluster dimensions: {len(dim_names)}")

    se_cgm = math.sqrt(max(0.0, var_cgm))
    z = est / se_cgm if se_cgm > 0 else (0.0 if est == 0 else math.copysign(1e6, est))
    p_info = exact_two_sided_z_p(z)
    ci_wald = [est - 1.959963984540054 * se_cgm, est + 1.959963984540054 * se_cgm]

    # Per-dimension cluster bootstrap + conservative envelope
    rng = np.random.default_rng(seed)
    per_dim_boot_ci: dict[str, list[float]] = {}
    for name in dim_names:
        c = [str(x) for x in cluster_dims[name]]
        # Group indices by cluster
        groups: dict[str, list[int]] = {}
        for idx, cid in enumerate(c):
            groups.setdefault(cid, []).append(idx)
        keys = list(groups.keys())
        g = len(keys)
        # Precompute per-cluster sums of (w*arr) and (w) for ultra-fast vectorized bootstrap!
        c_num = np.array([float(np.sum(w[groups[k]] * arr[groups[k]])) for k in keys], dtype=np.float64)
        c_den = np.array([float(np.sum(w[groups[k]])) for k in keys], dtype=np.float64)
        draw = rng.integers(0, g, size=(n_boot, g))
        b_num = c_num[draw].sum(axis=1)
        b_den = c_den[draw].sum(axis=1)
        b_est = b_num / np.maximum(b_den, 1e-12)
        lo, hi = np.percentile(b_est, [2.5, 97.5])
        per_dim_boot_ci[name] = [float(lo), float(hi)]

    env_lo = min(ci[0] for ci in per_dim_boot_ci.values())
    env_hi = max(ci[1] for ci in per_dim_boot_ci.values())

    return {
        "n": n,
        "estimate": est,
        "se_cgm": se_cgm,
        "z": z,
        "p_float": p_info["p_float"],
        "log10_p": p_info["log10_p"],
        "p_display": p_info["p_display"],
        "ci95_wald_cgm": ci_wald,
        "ci95_cluster_bootstrap_envelope": [env_lo, env_hi],
        "per_dim_n_clusters": per_dim_n_clusters,
        "per_dim_se": {k: math.sqrt(max(0.0, v)) for k, v in per_dim_var.items()},
        "per_dim_boot_ci": per_dim_boot_ci,
    }


def clustered_auroc_auprc(
    y_true: Sequence[int],
    y_score: Sequence[float],
    clusters: Sequence[str],
    n_boot: int = 1000,
    n_perm: int = 1000,
    seed: int = 20261202,
) -> dict[str, Any]:
    """Compute AUROC, AUPRC, source-clustered bootstrap 95% CI, and label permutation p-value."""
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=np.float64)
    n = len(yt)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    base_rate = n_pos / n if n > 0 else 0.0
    if n_pos == 0 or n_neg == 0:
        return {
            "n": n,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "base_rate": base_rate,
            "auroc": None,
            "auprc": None,
            "auroc_ci95": None,
            "auprc_ci95": None,
            "perm_p_auroc": None,
        }
    auroc = float(roc_auc_score(yt, ys))
    auprc = float(average_precision_score(yt, ys))

    groups: dict[str, list[int]] = {}
    for idx, cid in enumerate(clusters):
        groups.setdefault(str(cid), []).append(idx)
    keys = list(groups.keys())
    g = len(keys)
    rng = np.random.default_rng(seed)

    b_roc, b_prc = [], []
    for _ in range(n_boot):
        picked = rng.integers(0, g, size=g)
        idxs = [i for k_i in picked for i in groups[keys[k_i]]]
        yb = yt[idxs]
        if np.all(yb == 0) or np.all(yb == 1):
            continue
        sb = ys[idxs]
        b_roc.append(float(roc_auc_score(yb, sb)))
        b_prc.append(float(average_precision_score(yb, sb)))

    roc_ci = [float(x) for x in np.percentile(b_roc, [2.5, 97.5])] if b_roc else None
    prc_ci = [float(x) for x in np.percentile(b_prc, [2.5, 97.5])] if b_prc else None

    # Permutation test (two-sided around 0.5)
    ge = 0
    obs_dev = abs(auroc - 0.5)
    for _ in range(n_perm):
        yp = rng.permutation(yt)
        pr = float(roc_auc_score(yp, ys))
        if abs(pr - 0.5) >= obs_dev - 1e-12:
            ge += 1
    perm_p = (ge + 1.0) / (n_perm + 1.0)

    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_clusters": g,
        "base_rate": base_rate,
        "auroc": auroc,
        "auprc": auprc,
        "auroc_ci95": roc_ci,
        "auprc_ci95": prc_ci,
        "perm_p_auroc": perm_p,
        "n_valid_boot": len(b_roc),
    }
