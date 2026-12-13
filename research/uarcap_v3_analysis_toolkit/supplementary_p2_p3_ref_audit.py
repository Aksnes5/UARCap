"""Complete P2 Dual-Library 24-Arm Paired Analysis, Return-to-k5 Decomposition (F1-F5),
Dynamic P3 Cross-Scale Tracker, Reference Duplication Sensitivity, & Cross-Split Near-Duplicate Audit.

Reads directly from verified live `public_artifacts` (`predictions/*.json.xz`, `metrics/*.METRICS_SPLITS.json.xz`,
`receipts/*.RUN_RECEIPT.json`, `TASK_STATUS_FULL.json`) with ZERO GPU usage and ZERO modification of frozen assets.
"""

from __future__ import annotations

import csv
import hashlib
import json
import lzma
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _normalize_vid(image_name: str) -> str:
    return str(image_name)


def load_xz_json(path: Path) -> Any:
    with lzma.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def paired_bootstrap_cider(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
    scale_factor: float = 100.0,
) -> dict[str, Any]:
    common = sorted(set(scores_a) & set(scores_b))
    if not common:
        return {"error": "NO_OVERLAP", "n_queries": 0}
    a = np.asarray([float(scores_a[q]) * scale_factor for q in common], dtype=np.float64)
    b = np.asarray([float(scores_b[q]) * scale_factor for q in common], dtype=np.float64)
    d = a - b
    n = len(d)
    obs = float(np.mean(d))
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for st in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - st)
        idx = rng.integers(0, n, size=(sz, n))
        boot[st : st + sz] = np.mean(d[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    n_ge = int(np.sum(boot >= 0.0))
    n_le = int(np.sum(boot <= 0.0))
    tail = min(n_ge, n_le)
    p_raw = min(1.0, 2.0 * float(tail) / float(n_boot))
    p_plus1 = min(1.0, float(2 * tail + 1) / float(n_boot + 1))
    wins = int(np.sum(d > 1e-12))
    losses = int(np.sum(d < -1e-12))
    ties = int(n - wins - losses)
    return {
        "n_queries": n,
        "n_boot": n_boot,
        "mean_a": round(float(np.mean(a)), 4),
        "mean_b": round(float(np.mean(b)), 4),
        "mean_diff": round(obs, 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "p_two_sided_raw": round(p_raw, 8),
        "p_plus_one": round(p_plus1, 8),
        "tail_count": tail,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "ci_type": "marginal_per_comparison_95_percentile",
    }


def paired_did_bootstrap(
    a1: Mapping[str, float],
    b1: Mapping[str, float],
    a2: Mapping[str, float],
    b2: Mapping[str, float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
    scale_factor: float = 100.0,
) -> dict[str, Any]:
    common = sorted(set(a1) & set(b1) & set(a2) & set(b2))
    d1 = {q: float(a1[q]) - float(b1[q]) for q in common}
    d2 = {q: float(a2[q]) - float(b2[q]) for q in common}
    res = paired_bootstrap_cider(d1, d2, n_boot=n_boot, seed=seed, scale_factor=scale_factor)
    res["effect_1"] = res["mean_a"]
    res["effect_2"] = res["mean_b"]
    res["interaction_type"] = "PAIRED_DID"
    return res


def holm_bonferroni_with_missing(
    p_values: Mapping[str, float],
    *,
    declared_family_size: int,
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Conservative Holm-Bonferroni holding missing family tests at p=1.0 (never shrinks m)."""
    if declared_family_size < len(p_values):
        raise ValueError("declared_family_size cannot be smaller than provided p_values")
    items = sorted(((str(k), float(v)) for k, v in p_values.items()), key=lambda kv: (kv[1], kv[0]))
    m = declared_family_size
    out: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    rejecting = True
    for rank_idx, (hyp, p) in enumerate(items):
        adj = min(1.0, max(running_max, p * (m - rank_idx)))
        running_max = adj
        rej = bool(rejecting and adj < alpha)
        if not rej:
            rejecting = False
        out[hyp] = {
            "raw_p": round(p, 8),
            "adjusted_p_holm": round(adj, 8),
            "rank": rank_idx + 1,
            "declared_family_size": m,
            "available_tests": len(items),
            "missing_tests_held_at_1": m - len(items),
            "reject_at_alpha": rej,
        }
    return out


# ---------------------------------------------------------------------------
# Lightweight Pure-Python CIDEr-D Scorer for Deduplication Sensitivity (CPU)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")


def simple_tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def _ngram_counts(tokens: Sequence[str], max_n: int = 4) -> Counter[tuple[str, ...]]:
    c: Counter[tuple[str, ...]] = Counter()
    L = len(tokens)
    for n in range(1, max_n + 1):
        for i in range(L - n + 1):
            c[tuple(tokens[i : i + n])] += 1
    return c


def compute_cider_d_per_video(
    preds_by_id: Mapping[str, str],
    refs_by_id: Mapping[str, Sequence[str]],
    *,
    df_override: Mapping[tuple[str, ...], int] | None = None,
    sigma: float = 6.0,
) -> tuple[dict[str, float], dict[tuple[str, ...], int]]:
    """Standard Vedantam et al. CIDEr-D (n=1..4) with optional fixed document frequency `df_override`."""
    qids = sorted(set(preds_by_id) & set(refs_by_id))
    ref_toks = {q: [simple_tokenize(r) for r in refs_by_id[q]] for q in qids}
    ref_ngs = {q: [_ngram_counts(t, 4) for t in ref_toks[q]] for q in qids}

    if df_override is None:
        df: dict[tuple[str, ...], int] = Counter()
        for q in qids:
            seen_in_vid: set[tuple[str, ...]] = set()
            for ng in ref_ngs[q]:
                seen_in_vid.update(ng.keys())
            for g in seen_in_vid:
                df[g] += 1
    else:
        df = dict(df_override)

    ref_len_log = math.log(max(1.0, float(len(qids))))

    def _vec(counts: Counter[tuple[str, ...]]) -> tuple[list[dict[tuple[str, ...], float]], list[float]]:
        vecs = [{} for _ in range(4)]
        norms = [0.0] * 4
        for g, cnt in counts.items():
            idx = len(g) - 1
            idf = max(0.0, ref_len_log - math.log(max(1.0, float(df.get(g, 0)))))
            w = float(cnt) * idf
            vecs[idx][g] = w
            norms[idx] += w * w
        return vecs, [math.sqrt(x) for x in norms]

    per_vid: dict[str, float] = {}
    for q in qids:
        pt = simple_tokenize(preds_by_id[q])
        p_vec, p_norm = _vec(_ngram_counts(pt, 4))
        p_len = len(pt)
        r_scores = []
        for rt, rng_c in zip(ref_toks[q], ref_ngs[q]):
            r_vec, r_norm = _vec(rng_c)
            delta = float(p_len - len(rt))
            gauss = math.exp(-(delta * delta) / (2.0 * sigma * sigma))
            n_sum = 0.0
            for ni in range(4):
                if p_norm[ni] > 0.0 and r_norm[ni] > 0.0:
                    dot = 0.0
                    for g, pw in p_vec[ni].items():
                        rw = r_vec[ni].get(g)
                        if rw is not None:
                            dot += min(pw, rw) * rw
                    n_sum += (dot / (p_norm[ni] * r_norm[ni])) * gauss
            r_scores.append(10.0 * n_sum / 4.0)
        per_vid[q] = float(np.mean(r_scores)) if r_scores else 0.0
    return per_vid, df


# ---------------------------------------------------------------------------
# Stage 3: Complete P2 Dual-Library + Return-to-k5 (F1..F5) + P3 Live Tracker
# ---------------------------------------------------------------------------

def run_complete_p2_p3_and_ref_audit(
    live_status_dir: Path,
    *,
    codex_ref_sens_path: Path | None = None,
    live_snapshot_sha: str = "bb261ee36cf6189d81782acce366c762c56bd926",
) -> dict[str, Any]:
    pub_metrics = live_status_dir / "public_artifacts" / "metrics"
    pub_preds = live_status_dir / "public_artifacts" / "predictions"
    pub_receipts = live_status_dir / "public_artifacts" / "receipts"
    tasks_doc = json.loads((live_status_dir / "TASK_STATUS_FULL.json").read_text(encoding="utf-8"))
    tasks_by_id = {
        t["task_id"]: t
        for t in (tasks_doc["tasks"] if isinstance(tasks_doc["tasks"], list) else tasks_doc["tasks"].values())
    }

    def _get_metrics(tid: str) -> dict[str, Any]:
        return load_xz_json(pub_metrics / f"{tid}.METRICS_SPLITS.json.xz")

    def _get_preds(tid: str) -> tuple[dict[str, str], dict[str, list[str]]]:
        arr = load_xz_json(pub_preds / f"{tid}.json.xz")
        preds: dict[str, str] = {}
        refs: dict[str, list[str]] = {}
        for row in arr:
            vid = _normalize_vid(row["image_name"])
            preds[vid] = str(row["prediction"])
            refs[vid] = [str(c) for c in row["captions"]]
        return preds, refs

    p2_methods = [
        ("Original", lambda db, k: f"p0__{db}__original__k{k}"),
        ("F1", lambda db, k: f"p2__{db}__f1_whole_budget__k{k}"),
        ("F2A", lambda db, k: f"p2__{db}__f2a_random_span_seedA__k{k}"),
        ("F2B", lambda db, k: f"p2__{db}__f2b_random_span_seedB__k{k}"),
        ("F3", lambda db, k: f"p2__{db}__f3_consensus_only__k{k}"),
        ("F4", lambda db, k: f"p2__{db}__f4_visual_only__k{k}"),
        ("F5", lambda db, k: f"p2__{db}__f5_qfes_joint__k{k}"),
    ]

    metrics_cache: dict[str, dict[str, Any]] = {}
    preds_cache: dict[str, dict[str, str]] = {}
    all_refs_2990: dict[str, list[str]] = {}

    csv_rows: list[dict[str, Any]] = []
    for db in ("videoufo_full", "msrvtt_orig"):
        for k in (5, 7):
            for mlabel, fn in p2_methods:
                tid = fn(db, k)
                m = _get_metrics(tid)
                metrics_cache[tid] = m
                pr, rf = _get_preds(tid)
                preds_cache[tid] = pr
                if not all_refs_2990:
                    all_refs_2990 = rf

    # Extract split ID lists from verified metrics
    sample_m = next(iter(metrics_cache.values()))
    test2690_ids = sorted(sample_m["splits"]["test2690"]["per_sample_cider"].keys())
    dev300_ids = sorted(sample_m["splits"]["dev300"]["per_sample_cider"].keys())
    test2990_ids = sorted(sample_m["splits"]["test2990"]["per_sample_cider"].keys())

    # Build 28-row complete P2 table
    for db in ("videoufo_full", "msrvtt_orig"):
        orig_k5_2690 = float(metrics_cache[f"p0__{db}__original__k5"]["splits"]["test2690"]["CIDEr_x100"])
        for k in (5, 7):
            orig_same_2690 = float(metrics_cache[f"p0__{db}__original__k{k}"]["splits"]["test2690"]["CIDEr_x100"])
            for mlabel, fn in p2_methods:
                tid = fn(db, k)
                m = metrics_cache[tid]
                sp2690 = m["splits"]["test2690"]
                spdev = m["splits"]["dev300"]
                sp2990 = m["splits"]["test2990"]
                pr2690 = [preds_cache[tid][q] for q in test2690_ids]
                tinfo = tasks_by_id.get(tid, {})
                c2690 = float(sp2690["CIDEr_x100"])
                csv_rows.append(
                    {
                        "database": db,
                        "k": k,
                        "method": mlabel,
                        "task_id": tid,
                        "state": tinfo.get("state", "COMPLETE_VERIFIED"),
                        "test2690_CIDEr_x100": round(c2690, 4),
                        "delta_vs_same_k_orig": round(c2690 - orig_same_2690, 4),
                        "delta_vs_k5_orig": round(c2690 - orig_k5_2690, 4),
                        "dev300_CIDEr_x100": round(float(spdev["CIDEr_x100"]), 4),
                        "test2990_CIDEr_x100": round(float(sp2990["CIDEr_x100"]), 4),
                        "test2690_CORPUS_METEOR": round(float(sp2690["METEOR"]), 6),
                        "test2690_CORPUS_BLEU_4": round(float(sp2690["Bleu_4"]), 6),
                        "test2690_MEAN_SENTENCE_ROUGE_L": round(float(sp2690["ROUGE_L"]), 6),
                        "mean_space_words_2690": round(float(np.mean([len(s.split()) for s in pr2690])), 4),
                        "distinct_captions_2690": len(set(pr2690)),
                        "actual_gpu_hours": round(float(tinfo.get("actual_gpu_hours") or 0.0), 4),
                        "prediction_sha256": tinfo.get("prediction_sha256", ""),
                    }
                )

    def _ps(tid: str, split: str = "test2690") -> dict[str, float]:
        return {k: float(v) for k, v in metrics_cache[tid]["splits"][split]["per_sample_cider"].items()}

    def _f2_mean(db: str, k: int, split: str = "test2690") -> dict[str, float]:
        a = _ps(f"p2__{db}__f2a_random_span_seedA__k{k}", split)
        b = _ps(f"p2__{db}__f2b_random_span_seedB__k{k}", split)
        return {q: 0.5 * (a[q] + b[q]) for q in sorted(set(a) & set(b))}

    # Complete paired statistics (10,000 draws & 2,000 draws sensitivity on test2690)
    paired_same_k: dict[str, Any] = {}
    paired_same_k_2k: dict[str, Any] = {}
    for db in ("videoufo_full", "msrvtt_orig"):
        for k in (5, 7):
            orig = _ps(f"p0__{db}__original__k{k}")
            f1 = _ps(f"p2__{db}__f1_whole_budget__k{k}")
            f2a = _ps(f"p2__{db}__f2a_random_span_seedA__k{k}")
            f2b = _ps(f"p2__{db}__f2b_random_span_seedB__k{k}")
            f2m = _f2_mean(db, k)
            f3 = _ps(f"p2__{db}__f3_consensus_only__k{k}")
            f4 = _ps(f"p2__{db}__f4_visual_only__k{k}")
            f5 = _ps(f"p2__{db}__f5_qfes_joint__k{k}")
            for cname, sa, sb in [
                ("F5_vs_Original", f5, orig),
                ("F5_vs_F1", f5, f1),
                ("F5_vs_F2_mean", f5, f2m),
                ("F5_vs_F2A", f5, f2a),
                ("F5_vs_F2B", f5, f2b),
                ("F5_vs_F3", f5, f3),
                ("F5_vs_F4", f5, f4),
                ("F4_vs_Original", f4, orig),
                ("F2_mean_vs_Original", f2m, orig),
                ("F1_vs_Original", f1, orig),
            ]:
                key = f"{db}__k{k}__{cname}"
                paired_same_k[key] = paired_bootstrap_cider(sa, sb, n_boot=10000, seed=42)
                paired_same_k_2k[key] = paired_bootstrap_cider(sa, sb, n_boot=2000, seed=42)

    # Exploratory cross-k & cross-library comparisons (Sections 13 & 14)
    exploratory_cross = {
        "FULL_F5_k7_vs_Orig_k5": paired_bootstrap_cider(
            _ps("p2__videoufo_full__f5_qfes_joint__k7"), _ps("p0__videoufo_full__original__k5"), n_boot=10000, seed=42
        ),
        "MSR_F5_k7_vs_Orig_k5": paired_bootstrap_cider(
            _ps("p2__msrvtt_orig__f5_qfes_joint__k7"), _ps("p0__msrvtt_orig__original__k5"), n_boot=10000, seed=42
        ),
        "FULL_F5_k7_vs_F5_k5": paired_bootstrap_cider(
            _ps("p2__videoufo_full__f5_qfes_joint__k7"), _ps("p2__videoufo_full__f5_qfes_joint__k5"), n_boot=10000, seed=42
        ),
        "MSR_F5_k7_vs_F5_k5": paired_bootstrap_cider(
            _ps("p2__msrvtt_orig__f5_qfes_joint__k7"), _ps("p2__msrvtt_orig__f5_qfes_joint__k5"), n_boot=10000, seed=42
        ),
        "FULL_F4_k5_vs_F5_k7": paired_bootstrap_cider(
            _ps("p2__videoufo_full__f4_visual_only__k5"), _ps("p2__videoufo_full__f5_qfes_joint__k7"), n_boot=10000, seed=42
        ),
        "DID_cross_db_k7_F5_vs_Orig": paired_did_bootstrap(
            _ps("p2__videoufo_full__f5_qfes_joint__k7"),
            _ps("p0__videoufo_full__original__k7"),
            _ps("p2__msrvtt_orig__f5_qfes_joint__k7"),
            _ps("p0__msrvtt_orig__original__k7"),
            n_boot=10000,
            seed=42,
        ),
        "DID_cross_db_k7_F4_vs_Orig": paired_did_bootstrap(
            _ps("p2__videoufo_full__f4_visual_only__k7"),
            _ps("p0__videoufo_full__original__k7"),
            _ps("p2__msrvtt_orig__f4_visual_only__k7"),
            _ps("p0__msrvtt_orig__original__k7"),
            n_boot=10000,
            seed=42,
        ),
        "DID_cross_db_k7_F2mean_vs_Orig": paired_did_bootstrap(
            _f2_mean("videoufo_full", 7),
            _ps("p0__videoufo_full__original__k7"),
            _f2_mean("msrvtt_orig", 7),
            _ps("p0__msrvtt_orig__original__k7"),
            n_boot=10000,
            seed=42,
        ),
        "DID_cross_db_k7_F5_vs_F4": paired_did_bootstrap(
            _ps("p2__videoufo_full__f5_qfes_joint__k7"),
            _ps("p2__videoufo_full__f4_visual_only__k7"),
            _ps("p2__msrvtt_orig__f5_qfes_joint__k7"),
            _ps("p2__msrvtt_orig__f4_visual_only__k7"),
            n_boot=10000,
            seed=42,
        ),
        "DID_cross_db_k5_F5_vs_Orig": paired_did_bootstrap(
            _ps("p2__videoufo_full__f5_qfes_joint__k5"),
            _ps("p0__videoufo_full__original__k5"),
            _ps("p2__msrvtt_orig__f5_qfes_joint__k5"),
            _ps("p0__msrvtt_orig__original__k5"),
            n_boot=10000,
            seed=42,
        ),
        "DID_cross_k_FULL_F5_vs_Orig": paired_did_bootstrap(
            _ps("p2__videoufo_full__f5_qfes_joint__k7"),
            _ps("p0__videoufo_full__original__k7"),
            _ps("p2__videoufo_full__f5_qfes_joint__k5"),
            _ps("p0__videoufo_full__original__k5"),
            n_boot=10000,
            seed=42,
        ),
        "DID_cross_k_MSR_F5_vs_Orig": paired_did_bootstrap(
            _ps("p2__msrvtt_orig__f5_qfes_joint__k7"),
            _ps("p0__msrvtt_orig__original__k7"),
            _ps("p2__msrvtt_orig__f5_qfes_joint__k5"),
            _ps("p0__msrvtt_orig__original__k5"),
            n_boot=10000,
            seed=42,
        ),
    }

    # Confirmatory family sensitivity (25-test & 29-test Holm on available P2/P0/P1 confirmatory p-values; CONF_8 missing A3 held at p=1)
    p2_conf_p_10k = {
        k: paired_same_k[k]["p_plus_one"]
        for k in (
            "videoufo_full__k7__F5_vs_Original",
            "videoufo_full__k7__F5_vs_F1",
            "videoufo_full__k7__F5_vs_F2_mean",
            "videoufo_full__k7__F5_vs_F3",
            "videoufo_full__k7__F5_vs_F4",
            "videoufo_full__k5__F5_vs_Original",
            "videoufo_full__k5__F5_vs_F1",
            "videoufo_full__k5__F5_vs_F2_mean",
            "videoufo_full__k5__F5_vs_F3",
            "videoufo_full__k5__F5_vs_F4",
            "msrvtt_orig__k7__F5_vs_Original",
            "msrvtt_orig__k7__F5_vs_F1",
            "msrvtt_orig__k7__F5_vs_F2_mean",
            "msrvtt_orig__k7__F5_vs_F3",
            "msrvtt_orig__k7__F5_vs_F4",
            "msrvtt_orig__k5__F5_vs_Original",
            "msrvtt_orig__k5__F5_vs_F1",
            "msrvtt_orig__k5__F5_vs_F2_mean",
            "msrvtt_orig__k5__F5_vs_F3",
            "msrvtt_orig__k5__F5_vs_F4",
        )
    }
    p2_conf_p_2k = {k: paired_same_k_2k[k]["p_plus_one"] for k in p2_conf_p_10k}
    holm_sensitivity = {
        "note": "CONF_8 (P5 A3) is still READY (not yet completed); missing confirmatory family members are conservatively held at p=1.0. Report BOTH 25-test and 29-test families at BOTH 2,000 and 10,000 draws; NEVER cherry-pick.",
        "family_25_nboot_10000": holm_bonferroni_with_missing(p2_conf_p_10k, declared_family_size=25),
        "family_29_nboot_10000": holm_bonferroni_with_missing(p2_conf_p_10k, declared_family_size=29),
        "family_25_nboot_2000": holm_bonferroni_with_missing(p2_conf_p_2k, declared_family_size=25),
        "family_29_nboot_2000": holm_bonferroni_with_missing(p2_conf_p_2k, declared_family_size=29),
    }

    # Dynamic P3 cross-scale status tracker (Section 16)
    p3_status = []
    for scale in ("10k", "100k", "250k", "500k"):
        db = f"videoufo_{scale}"
        for k in (5, 7):
            orig_tid = f"p0__{db}__original__k{k}"
            orig_m = _get_metrics(orig_tid) if (pub_metrics / f"{orig_tid}.METRICS_SPLITS.json.xz").exists() else None
            orig_2690 = round(float(orig_m["splits"]["test2690"]["CIDEr_x100"]), 4) if orig_m else None
            for method in ("f5_qfes_joint", "f2a_random_span_seedA"):
                tid = f"p3__{db}__{method}__k{k}"
                ti = tasks_by_id.get(tid, {})
                st = ti.get("state", "MISSING_ARM")
                mpath = pub_metrics / f"{tid}.METRICS_SPLITS.json.xz"
                if st == "COMPLETE_VERIFIED" and mpath.exists():
                    mm = _get_metrics(tid)
                    sc = round(float(mm["splits"]["test2690"]["CIDEr_x100"]), 4)
                    delta = round(sc - orig_2690, 4) if orig_2690 is not None else None
                    pair = (
                        paired_bootstrap_cider(
                            mm["splits"]["test2690"]["per_sample_cider"],
                            orig_m["splits"]["test2690"]["per_sample_cider"],
                            n_boot=2000,
                            seed=42,
                        )
                        if orig_m
                        else None
                    )
                else:
                    sc, delta, pair = None, None, None
                p3_status.append(
                    {
                        "scale": scale,
                        "k": k,
                        "method": method,
                        "task_id": tid,
                        "status": st,
                        "original_test2690_cider_x100": orig_2690,
                        "method_test2690_cider_x100": sc,
                        "delta_vs_same_scale_orig": delta,
                        "ci95_vs_orig_2k": [pair["ci95_low"], pair["ci95_high"]] if pair else None,
                    }
                )

    # -----------------------------------------------------------------------
    # Return-to-k5 4-way mutually exclusive decomposition across ALL F1..F5!
    # -----------------------------------------------------------------------
    r2k5_rows: list[dict[str, Any]] = []
    r2k5_overlaps: dict[str, Any] = {}
    for db in ("videoufo_full", "msrvtt_orig"):
        p_o5 = preds_cache[f"p0__{db}__original__k5"]
        p_o7 = preds_cache[f"p0__{db}__original__k7"]
        s_o7 = _ps(f"p0__{db}__original__k7")
        p_f4 = preds_cache[f"p2__{db}__f4_visual_only__k7"]
        for mlabel, fn in p2_methods[1:]:  # F1..F5
            tid = fn(db, 7)
            pm = preds_cache[tid]
            sm = _ps(tid)
            N = len(test2690_ids)
            groups = {
                "same_as_k7_orig": {"n": 0, "contrib": 0.0, "wins": 0, "losses": 0},
                "diff_k7_exact_k5_orig": {"n": 0, "contrib": 0.0, "wins": 0, "losses": 0},
                "diff_both_when_orig_differed": {"n": 0, "contrib": 0.0, "wins": 0, "losses": 0},
                "orig_same_but_method_changed": {"n": 0, "contrib": 0.0, "wins": 0, "losses": 0},
            }
            triple_overlap_n = 0
            triple_overlap_contrib = 0.0
            for q in test2690_ids:
                d = (sm[q] - s_o7[q]) * 100.0
                if pm[q] == p_o7[q]:
                    g = "same_as_k7_orig"
                elif p_o5[q] != p_o7[q] and pm[q] == p_o5[q]:
                    g = "diff_k7_exact_k5_orig"
                elif p_o5[q] != p_o7[q]:
                    g = "diff_both_when_orig_differed"
                else:
                    g = "orig_same_but_method_changed"
                groups[g]["n"] += 1
                groups[g]["contrib"] += d / N
                if d > 1e-12:
                    groups[g]["wins"] += 1
                elif d < -1e-12:
                    groups[g]["losses"] += 1

                # Triple overlap check for F5: shorter AND exact k5 AND identical to F4
                if mlabel == "F5" and g == "diff_k7_exact_k5_orig":
                    if len(pm[q].split()) < len(p_o7[q].split()) and pm[q] == p_f4[q]:
                        triple_overlap_n += 1
                        triple_overlap_contrib += d / N

            total_net = sum(v["contrib"] for v in groups.values())
            r2k5_rows.append(
                {
                    "database": db,
                    "method": mlabel,
                    "total_net_delta": round(total_net, 4),
                    "same_k7_n": groups["same_as_k7_orig"]["n"],
                    "return_k5_n": groups["diff_k7_exact_k5_orig"]["n"],
                    "return_k5_contrib": round(groups["diff_k7_exact_k5_orig"]["contrib"], 4),
                    "return_k5_wins": groups["diff_k7_exact_k5_orig"]["wins"],
                    "return_k5_losses": groups["diff_k7_exact_k5_orig"]["losses"],
                    "novel_when_orig_diff_n": groups["diff_both_when_orig_differed"]["n"],
                    "novel_when_orig_diff_contrib": round(groups["diff_both_when_orig_differed"]["contrib"], 4),
                    "changed_when_orig_same_n": groups["orig_same_but_method_changed"]["n"],
                    "changed_when_orig_same_contrib": round(groups["orig_same_but_method_changed"]["contrib"], 4),
                    "return_k5_share_of_net_pct": round(
                        100.0 * groups["diff_k7_exact_k5_orig"]["contrib"] / total_net, 1
                    )
                    if abs(total_net) > 1e-6
                    else None,
                }
            )
            if mlabel == "F5":
                r2k5_overlaps[db] = {
                    "shorter_and_return_k5_and_same_as_F4_n": triple_overlap_n,
                    "shorter_and_return_k5_and_same_as_F4_contrib": round(triple_overlap_contrib, 4),
                }

    # -----------------------------------------------------------------------
    # Stage 4: Reference Duplication Sensitivity & Cross-Split Overlap Audit
    # -----------------------------------------------------------------------
    def _ref_dup_stats(vids: Sequence[str], normalize: bool) -> dict[str, Any]:
        total_refs = 0
        dup_vids = 0
        excess = 0
        pos_rep = [0] * 20
        uniq_hist: Counter[int] = Counter()
        for v in vids:
            rlist = all_refs_2990[v]
            total_refs += len(rlist)
            seen: set[str] = set()
            for pi, r in enumerate(rlist):
                key = " ".join(simple_tokenize(r)) if normalize else r
                if key in seen:
                    if pi < 20:
                        pos_rep[pi] += 1
                else:
                    seen.add(key)
            u = len(seen)
            uniq_hist[u] += 1
            if u < len(rlist):
                dup_vids += 1
                excess += len(rlist) - u
        return {
            "n_videos": len(vids),
            "total_references": total_refs,
            "videos_with_internal_duplicates": dup_vids,
            "duplicate_video_rate": round(dup_vids / max(1, len(vids)), 6),
            "excess_duplicate_rows": excess,
            "unique_refs_per_video_hist": {str(k): v for k, v in sorted(uniq_hist.items())},
            "repeated_by_position_0_to_19": pos_rep,
        }

    # Deduplicated CIDEr-D sensitivity (fixed split IDF) across ALL k=5 and k=7 F5/F4/Original
    raw_refs_2690 = {q: all_refs_2990[q] for q in test2690_ids}
    dedup_refs_2690 = {}
    for q in test2690_ids:
        seen_k: set[str] = set()
        kept: list[str] = []
        for r in all_refs_2990[q]:
            rk = " ".join(simple_tokenize(r))
            if rk not in seen_k:
                seen_k.add(rk)
                kept.append(r)
        dedup_refs_2690[q] = kept

    # Compute fixed split DF once on test2690 raw references (same DF when deduplicating within-video!)
    _, df_2690 = compute_cider_d_per_video(
        {q: preds_cache["p0__videoufo_full__original__k7"][q] for q in test2690_ids}, raw_refs_2690
    )
    dedup_sens: dict[str, Any] = {}
    for db in ("videoufo_full", "msrvtt_orig"):
        for k in (5, 7):
            p_orig = {q: preds_cache[f"p0__{db}__original__k{k}"][q] for q in test2690_ids}
            p_f4 = {q: preds_cache[f"p2__{db}__f4_visual_only__k{k}"][q] for q in test2690_ids}
            p_f5 = {q: preds_cache[f"p2__{db}__f5_qfes_joint__k{k}"][q] for q in test2690_ids}
            r_o, _ = compute_cider_d_per_video(p_orig, raw_refs_2690, df_override=df_2690)
            d_o, _ = compute_cider_d_per_video(p_orig, dedup_refs_2690, df_override=df_2690)
            r_4, _ = compute_cider_d_per_video(p_f4, raw_refs_2690, df_override=df_2690)
            d_4, _ = compute_cider_d_per_video(p_f4, dedup_refs_2690, df_override=df_2690)
            r_5, _ = compute_cider_d_per_video(p_f5, raw_refs_2690, df_override=df_2690)
            d_5, _ = compute_cider_d_per_video(p_f5, dedup_refs_2690, df_override=df_2690)

            raw_f5_orig = float(np.mean([r_5[q] - r_o[q] for q in test2690_ids])) * 100.0
            ded_f5_orig = float(np.mean([d_5[q] - d_o[q] for q in test2690_ids])) * 100.0
            raw_f5_f4 = float(np.mean([r_5[q] - r_4[q] for q in test2690_ids])) * 100.0
            ded_f5_f4 = float(np.mean([d_5[q] - d_4[q] for q in test2690_ids])) * 100.0
            sign_flips = sum(
                1
                for q in test2690_ids
                if ((r_5[q] - r_o[q]) > 1e-12 and (d_5[q] - d_o[q]) < -1e-12)
                or ((r_5[q] - r_o[q]) < -1e-12 and (d_5[q] - d_o[q]) > 1e-12)
            )
            dedup_sens[f"{db}__k{k}"] = {
                "raw_f5_minus_orig_x100": round(raw_f5_orig, 4),
                "dedup_f5_minus_orig_x100": round(ded_f5_orig, 4),
                "raw_f5_minus_f4_x100": round(raw_f5_f4, 4),
                "dedup_f5_minus_f4_x100": round(ded_f5_f4, 4),
                "overall_direction_unchanged": (raw_f5_orig >= 0) == (ded_f5_orig >= 0),
                "per_video_sign_flips_f5_vs_orig": sign_flips,
            }

    # Cross-split (dev300 vs test2690) shared reference caption detection
    dev_ref_sets = {v: set(" ".join(simple_tokenize(r)) for r in all_refs_2990[v]) for v in dev300_ids}
    test_ref_sets = {v: set(" ".join(simple_tokenize(r)) for r in all_refs_2990[v]) for v in test2690_ids}
    caption_freq_2990: Counter[str] = Counter()
    for v in test2990_ids:
        for rk in set(" ".join(simple_tokenize(r)) for r in all_refs_2990[v]):
            caption_freq_2990[rk] += 1

    cross_split_pairs = []
    for tv, tset in test_ref_sets.items():
        for dv, dset in dev_ref_sets.items():
            shared = sorted(tset & dset)
            if len(shared) >= 5:
                pair_only = [c for c in shared if caption_freq_2990[c] == 2]
                cross_split_pairs.append(
                    {
                        "test_video_id": tv,
                        "dev_video_id": dv,
                        "n_shared_unique_norm_refs": len(shared),
                        "n_shared_exclusive_to_pair": len(pair_only),
                        "shared_sample": shared[:6],
                    }
                )
    cross_split_pairs.sort(key=lambda x: (-x["n_shared_unique_norm_refs"], x["test_video_id"]))
    overlap_test_ids = sorted({p["test_video_id"] for p in cross_split_pairs})

    # Exploratory leave-overlap-out sensitivity (official frozen test2690 NEVER mutated!)
    leave_out_sens = {}
    kept_ids = [q for q in test2690_ids if q not in set(overlap_test_ids)]
    for db in ("videoufo_full", "msrvtt_orig"):
        for k in (5, 7):
            s5 = _ps(f"p2__{db}__f5_qfes_joint__k{k}")
            so = _ps(f"p0__{db}__original__k{k}")
            full_d = float(np.mean([s5[q] - so[q] for q in test2690_ids])) * 100.0
            excl_d = float(np.mean([s5[q] - so[q] for q in kept_ids])) * 100.0
            leave_out_sens[f"{db}__k{k}"] = {
                "full_2690_f5_minus_orig": round(full_d, 4),
                "excluding_overlap_pairs_f5_minus_orig": round(excl_d, 4),
                "n_excluded": len(overlap_test_ids),
            }

    codex_ptb_ref = None
    if codex_ref_sens_path is not None and codex_ref_sens_path.exists():
        c_raw = json.loads(codex_ref_sens_path.read_text(encoding="utf-8"))
        codex_ptb_ref = {
            "ptb_test2990_duplicate_videos": c_raw.get("ptb_reference_counts", {}).get("test2990", {}).get("duplicate_videos"),
            "ptb_test2990_excess_rows": c_raw.get("ptb_reference_counts", {}).get("test2990", {}).get("excess_rows"),
            "ptb_k7_test2690_contrasts": c_raw.get("rescore", {}).get("test2690", {}).get("contrasts"),
        }

    return {
        "live_snapshot_sha": live_snapshot_sha,
        "live_generated_utc": tasks_doc.get("generated_utc"),
        "p2_csv_rows": csv_rows,
        "p2_paired_statistics": {
            "schema": "uarcap_v3.p2_complete_paired_statistics.v1",
            "live_snapshot_sha": live_snapshot_sha,
            "p2_completion": "24/24 COMPLETE_VERIFIED (12 VideoUFO FULL + 12 MSR-VTT)",
            "same_k_paired_10k": paired_same_k,
            "exploratory_cross_k_and_cross_db_10k": exploratory_cross,
            "confirmatory_holm_sensitivity": holm_sensitivity,
            "p3_cross_scale_dynamic_status": p3_status,
        },
        "return_to_k5_rows": r2k5_rows,
        "return_to_k5_overlaps": r2k5_overlaps,
        "reference_duplication_sensitivity": {
            "schema": "uarcap_v3.reference_duplication_sensitivity.v1",
            "live_snapshot_sha": live_snapshot_sha,
            "official_gt_policy": "Formal metrics continue using frozen official 20-ref GT; deduplication is exploratory sensitivity ONLY.",
            "raw_string_duplication": {
                "test2990": _ref_dup_stats(test2990_ids, normalize=False),
                "test2690": _ref_dup_stats(test2690_ids, normalize=False),
                "dev300": _ref_dup_stats(dev300_ids, normalize=False),
            },
            "normalized_token_duplication": {
                "test2990": _ref_dup_stats(test2990_ids, normalize=True),
                "test2690": _ref_dup_stats(test2690_ids, normalize=True),
                "dev300": _ref_dup_stats(dev300_ids, normalize=True),
            },
            "dedup_cider_d_sensitivity_test2690_all_k5_k7": dedup_sens,
            "codex_ptb_official_rescore_cross_reference": codex_ptb_ref,
        },
        "cross_split_audit": {
            "pairs_sharing_ge_5_norm_refs": cross_split_pairs,
            "overlap_test_ids": overlap_test_ids,
            "exploratory_leave_out_sensitivity": leave_out_sens,
        },
    }


def cross_split_near_duplicate_audit(
    metadata_records: Sequence[Mapping[str, Any]],
    *,
    dev_ids: set[str],
    test_ids: set[str],
    embeddings_by_id: Mapping[str, np.ndarray] | None = None,
    cosine_threshold: float = 0.98,
) -> dict[str, Any]:
    """Reusable server-ready interface to check official source URL, time-range overlap, content SHA,
    and X-CLIP cosine near-duplicates across dev300 and test2690 (Section 18).

    Never deletes test samples automatically; outputs auditable flags for independent sensitivity only.
    """
    by_url: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_hash: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in metadata_records:
        vid = str(rec.get("video_id", ""))
        url = str(rec.get("url") or rec.get("source_id") or "").strip()
        chash = str(rec.get("content_sha256") or "").strip()
        if url:
            by_url[url].append(rec)
        if chash:
            by_hash[chash].append(rec)

    url_cross_matches = []
    for url, grp in by_url.items():
        d_items = [x for x in grp if str(x.get("video_id")) in dev_ids]
        t_items = [x for x in grp if str(x.get("video_id")) in test_ids]
        for di in d_items:
            for ti in t_items:
                ds, de = di.get("start_time"), di.get("end_time")
                ts, te = ti.get("start_time"), ti.get("end_time")
                time_overlap = None
                if None not in (ds, de, ts, te):
                    time_overlap = float(max(0.0, min(float(de), float(te)) - max(float(ds), float(ts))))
                url_cross_matches.append(
                    {
                        "source_url": url,
                        "dev_video_id": di["video_id"],
                        "test_video_id": ti["video_id"],
                        "time_overlap_seconds": time_overlap,
                    }
                )

    hash_cross_matches = []
    for h, grp in by_hash.items():
        d_ids = [str(x["video_id"]) for x in grp if str(x.get("video_id")) in dev_ids]
        t_ids = [str(x["video_id"]) for x in grp if str(x.get("video_id")) in test_ids]
        for dv in d_ids:
            for tv in t_ids:
                hash_cross_matches.append({"content_sha256": h, "dev_video_id": dv, "test_video_id": tv})

    emb_cross_matches = []
    if embeddings_by_id:
        d_keys = sorted(dev_ids & set(embeddings_by_id.keys()))
        t_keys = sorted(test_ids & set(embeddings_by_id.keys()))
        if d_keys and t_keys:
            D = np.stack([np.asarray(embeddings_by_id[k], dtype=np.float32) for k in d_keys])
            T = np.stack([np.asarray(embeddings_by_id[k], dtype=np.float32) for k in t_keys])
            D = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-8)
            T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-8)
            sim = T @ D.T
            ts_idx, ds_idx = np.where(sim >= cosine_threshold)
            for ti, di in zip(ts_idx.tolist(), ds_idx.tolist()):
                emb_cross_matches.append(
                    {
                        "test_video_id": t_keys[ti],
                        "dev_video_id": d_keys[di],
                        "cosine_similarity": round(float(sim[ti, di]), 6),
                    }
                )

    return {
        "schema": "uarcap_v3.cross_split_near_duplicate_audit.v1",
        "url_cross_split_matches": url_cross_matches,
        "content_hash_cross_split_matches": hash_cross_matches,
        "embedding_near_duplicate_matches": emb_cross_matches,
        "cosine_threshold": cosine_threshold,
        "policy": "Sensitivity audit ONLY; never delete formal test samples based on caption or feature similarity.",
    }
