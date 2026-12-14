"""Section 8 Complete P3 16-Arm + FULL Cross-Scale Paired Statistics & Research Analysis (snapshot 4ebec72)."""

from __future__ import annotations

import json
import lzma
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SCALES_ORDERED: tuple[tuple[str, str, int], ...] = (
    ("videoufo_10k", "p3", 10_000),
    ("videoufo_100k", "p3", 100_000),
    ("videoufo_250k", "p3", 250_000),
    ("videoufo_500k", "p3", 500_000),
    ("videoufo_full", "p2", 1_091_712),
)


def _load_metrics(live_dir: Path, tid: str) -> dict[str, Any]:
    p = live_dir / "public_artifacts" / "metrics" / f"{tid}.METRICS_SPLITS.json.xz"
    if not p.is_file():
        raise FileNotFoundError(f"Missing metrics artifact: {p}")
    return json.loads(lzma.decompress(p.read_bytes()).decode("utf-8"))


def _paired_bootstrap(
    a: Mapping[str, float],
    b: Mapping[str, float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
    exclude_ids: set[str] | None = None,
) -> dict[str, Any]:
    ids = sorted(set(a) & set(b))
    if exclude_ids:
        ids = [i for i in ids if Path(i).stem not in exclude_ids and i not in exclude_ids]
    va = np.array([float(a[i]) for i in ids], dtype=np.float64) * 100.0
    vb = np.array([float(b[i]) for i in ids], dtype=np.float64) * 100.0
    diff = va - vb
    n = len(diff)
    rng = np.random.default_rng(seed)
    # Chunked resampling for low peak RAM even at n_boot=10000
    means = np.empty(n_boot, dtype=np.float64)
    chunk = 2000
    for s in range(0, n_boot, chunk):
        e = min(n_boot, s + chunk)
        idx = rng.integers(0, n, size=(e - s, n))
        means[s:e] = diff[idx].mean(axis=1)
    obs = float(diff.mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    tail = int(min(np.sum(means <= 0.0), np.sum(means >= 0.0)))
    p_raw = min(1.0, 2.0 * tail / n_boot)
    p_plus_one = min(1.0, (2.0 * tail + 1.0) / (n_boot + 1.0))
    return {
        "n_queries": n,
        "n_boot": n_boot,
        "mean_a": round(float(va.mean()), 4),
        "mean_b": round(float(vb.mean()), 4),
        "mean_diff": round(obs, 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "p_two_sided_raw": round(p_raw, 6),
        "p_plus_one": round(p_plus_one, 6),
        "wins": int(np.sum(diff > 1e-9)),
        "losses": int(np.sum(diff < -1e-9)),
        "ties": int(np.sum(np.abs(diff) <= 1e-9)),
    }


def _did_bootstrap(
    a1: Mapping[str, float],
    a0: Mapping[str, float],
    b1: Mapping[str, float],
    b0: Mapping[str, float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    ids = sorted(set(a1) & set(a0) & set(b1) & set(b0))
    d = np.array(
        [(float(a1[i]) - float(a0[i])) - (float(b1[i]) - float(b0[i])) for i in ids],
        dtype=np.float64,
    ) * 100.0
    n = len(d)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, 2000):
        e = min(n_boot, s + 2000)
        idx = rng.integers(0, n, size=(e - s, n))
        means[s:e] = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    tail = int(min(np.sum(means <= 0.0), np.sum(means >= 0.0)))
    return {
        "n_queries": n,
        "did_mean": round(float(d.mean()), 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "p_two_sided_raw": round(min(1.0, 2.0 * tail / n_boot), 6),
    }


def _holm_adjust(pvals: Mapping[str, float]) -> dict[str, dict[str, Any]]:
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(ordered):
        adj = min(1.0, max(running_max, p * (m - rank)))
        running_max = adj
        out[k] = {"p_raw": round(p, 6), "p_holm": round(adj, 6), "significant_005": adj < 0.05}
    return out


def compute_complete_p3_statistics(live_dir: Path, n_boot: int = 10000) -> dict[str, Any]:
    """Compute full 5-scale (10K, 100K, 250K, 500K, FULL) x k={5,7} paired statistics on test2690."""
    ps_2690: dict[tuple[str, int, str], dict[str, float]] = {}
    table_rows: list[dict[str, Any]] = []

    for db, prefix, size_n in SCALES_ORDERED:
        for k in (5, 7):
            arms = {
                "Original": f"p0__{db}__original__k{k}",
                "F2A": f"{prefix}__{db}__f2a_random_span_seedA__k{k}",
                "F5": f"{prefix}__{db}__f5_qfes_joint__k{k}",
            }
            row: dict[str, Any] = {"database": db, "corpus_clips": size_n, "k": k}
            for arm, tid in arms.items():
                m = _load_metrics(live_dir, tid)
                sp = m["splits"]["test2690"]
                ps_2690[(db, k, arm)] = {str(x): float(y) for x, y in sp["per_sample_cider"].items()}
                row[f"{arm}_test2690_CIDEr_x100"] = round(float(sp["CIDEr_x100"]), 4)
                row[f"{arm}_CORPUS_METEOR"] = round(float(sp.get("METEOR", 0.0)), 6)
                row[f"{arm}_CORPUS_BLEU_4"] = round(float(sp.get("Bleu_4", 0.0)), 6)
                row[f"{arm}_MEAN_SENTENCE_ROUGE_L"] = round(float(sp.get("ROUGE_L", 0.0)), 6)
            table_rows.append(row)

    f5_vs_orig: dict[str, Any] = {}
    f2a_vs_orig: dict[str, Any] = {}
    f5_vs_f2a: dict[str, Any] = {}
    cross_k: dict[str, Any] = {}

    for db, _, _ in SCALES_ORDERED:
        for k in (5, 7):
            key = f"{db}__k{k}"
            f5_vs_orig[key] = _paired_bootstrap(ps_2690[(db, k, "F5")], ps_2690[(db, k, "Original")], n_boot=n_boot)
            f2a_vs_orig[key] = _paired_bootstrap(ps_2690[(db, k, "F2A")], ps_2690[(db, k, "Original")], n_boot=n_boot)
            f5_vs_f2a[key] = _paired_bootstrap(ps_2690[(db, k, "F5")], ps_2690[(db, k, "F2A")], n_boot=n_boot)
        cross_k[db] = {
            arm: _paired_bootstrap(ps_2690[(db, 7, arm)], ps_2690[(db, 5, arm)], n_boot=n_boot)
            for arm in ("Original", "F2A", "F5")
        }

    # Family-wise Holm adjustments within each 10-comparison exploratory cross-scale family
    for fam in (f5_vs_orig, f2a_vs_orig, f5_vs_f2a):
        hb = _holm_adjust({k: v["p_two_sided_raw"] for k, v in fam.items()})
        for k in fam:
            fam[k]["holm_10_family"] = hb[k]

    # Cross-scale interaction DiD: FULL vs 10K for (F5 - Orig) and (F5 - F2A)
    interactions = {}
    for k in (5, 7):
        interactions[f"FULL_minus_10K__F5_vs_Orig__k{k}"] = _did_bootstrap(
            ps_2690[("videoufo_full", k, "F5")],
            ps_2690[("videoufo_full", k, "Original")],
            ps_2690[("videoufo_10k", k, "F5")],
            ps_2690[("videoufo_10k", k, "Original")],
            n_boot=n_boot,
        )
        interactions[f"FULL_minus_10K__F5_vs_F2A__k{k}"] = _did_bootstrap(
            ps_2690[("videoufo_full", k, "F5")],
            ps_2690[("videoufo_full", k, "F2A")],
            ps_2690[("videoufo_10k", k, "F5")],
            ps_2690[("videoufo_10k", k, "F2A")],
            n_boot=n_boot,
        )

    # Same-URL confirmed pair exclusion sensitivity (`video7351`, `video9586`) on FULL k5/k7
    confirmed_same_url_test_ids = {"video7351", "video9586"}
    same_url_excl_sens = {}
    for db in ("videoufo_full", "videoufo_100k", "videoufo_10k"):
        for k in (5, 7):
            same_url_excl_sens[f"{db}__k{k}__F5_vs_Orig_excl_2_same_url"] = _paired_bootstrap(
                ps_2690[(db, k, "F5")],
                ps_2690[(db, k, "Original")],
                n_boot=2000,
                exclude_ids=confirmed_same_url_test_ids,
            )

    f5_point_wins_vs_f2a = sum(1 for v in f5_vs_f2a.values() if v["mean_diff"] > 0)
    f5_holm_sig_vs_f2a = sum(1 for v in f5_vs_f2a.values() if v["holm_10_family"]["significant_005"])
    f5_raw_sig_vs_f2a = sum(1 for v in f5_vs_f2a.values() if v["p_two_sided_raw"] < 0.05)

    return {
        "schema": "uarcap_v3.p3_complete_paired_statistics.v1",
        "live_snapshot_sha": "4ebec724c86334b7d11c2728c22b69c863401edb",
        "split": "test2690",
        "n_boot": n_boot,
        "summary_headline": {
            "n_scale_k_cells": 10,
            "f5_vs_f2a_point_estimate_wins": f5_point_wins_vs_f2a,
            "f5_vs_f2a_point_estimate_losses": 10 - f5_point_wins_vs_f2a,
            "f5_vs_f2a_raw_p_lt_005_count": f5_raw_sig_vs_f2a,
            "f5_vs_f2a_holm_significant_count": f5_holm_sig_vs_f2a,
            "f5_vs_orig_holm_significant_count": sum(1 for v in f5_vs_orig.values() if v["holm_10_family"]["significant_005"]),
            "f2a_vs_orig_holm_significant_count": sum(1 for v in f2a_vs_orig.values() if v["holm_10_family"]["significant_005"]),
        },
        "table_rows": table_rows,
        "f5_vs_original": f5_vs_orig,
        "f2a_vs_original": f2a_vs_orig,
        "f5_vs_f2a": f5_vs_f2a,
        "cross_k_delta_k7_minus_k5": cross_k,
        "cross_scale_did_interactions": interactions,
        "confirmed_same_url_exclusion_sensitivity": same_url_excl_sens,
    }
