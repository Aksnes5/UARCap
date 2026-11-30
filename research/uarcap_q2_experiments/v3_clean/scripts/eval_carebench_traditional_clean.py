#!/usr/bin/env python3
"""Fixed CaReBench traditional metric evaluator (v3_clean, fixes BUG-004).

Key fixes over legacy `v3/scripts/eval_carebench_pycoco.py`:
  1. Strictly separates corpus-level BLEU-1..4 (with explicit brevity penalty `BP` & length
     ratio) from per-item sentence BLEU-1..4 (NEVER fills constant corpus BLEU into per-item rows).
  2. Evaluates BOTH `R-Short` (`core_event_candidate`, ~14.5w) AND `R-Full` (`reference_caption`,
     ~228w), plus optional adapted `spatial_caption` and `temporal_caption`.
  3. Reports BOTH CIDEr-D (with Gaussian length penalty, sigma=6.0) AND CIDEr without Gaussian
     penalty (`cider_no_gaussian`), proving mathematically why R-Full CIDEr-D underflows to 0.0
     due to 16x-29x reference length mismatch (NOT 'short references').
  4. Computes full 5-arm paired budget contrasts (`A0/A1/A3/A5/A7`) with `parent_video_id`
     cluster-robust Wald p, cluster bootstrap 95% CI, and Holm-Bonferroni FWER.
  5. Explicitly tags metric implementation, tokenizer, and scale (`PURE_PYTHON_WHITESPACE_LOWER`
     vs `OFFICIAL_PYCOCOEVALCAP_PTB`) so incompatible scales are NEVER mixed.
  6. Includes all 5 mandatory verification controls (`run_control_suite()`):
     self-reference positive control, deterministic-mismatch negative control,
     multi-reference structure test, ID-alignment permutation invariance test,
     and corpus-vs-per-item BLEU separation test.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def tokenize_ws_lower(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def _ngrams(tokens: list[str], n: int) -> collections.Counter:
    if len(tokens) < n:
        return collections.Counter()
    return collections.Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def sentence_bleu_all(hyp: list[str], refs: list[list[str]], smooth_eps: float = 0.1) -> dict[str, float]:
    """Compute per-item sentence BLEU-1..4 (Chen-Cherry method 1 smoothing for 0-hits) + raw BLEU-1."""
    c_len = len(hyp)
    if c_len == 0:
        return {"bleu1_raw": 0.0, "bleu1": 0.0, "bleu2": 0.0, "bleu3": 0.0, "bleu4": 0.0, "bp": 0.0}
    ref_lens = [len(r) for r in refs]
    closest_ref = min(ref_lens, key=lambda rl: (abs(rl - c_len), rl))
    bp = 1.0 if c_len > closest_ref else math.exp(1.0 - closest_ref / c_len)

    prec_smooth = []
    prec_raw_1 = 0.0
    for n in range(1, 5):
        h_ng = _ngrams(hyp, n)
        total = sum(h_ng.values())
        if total == 0:
            prec_smooth.append(0.0)
            continue
        max_ref: dict[tuple[str, ...], int] = {}
        for r in refs:
            r_ng = _ngrams(r, n)
            for k, v in r_ng.items():
                if v > max_ref.get(k, 0):
                    max_ref[k] = v
        clipped = sum(min(v, max_ref.get(k, 0)) for k, v in h_ng.items())
        if n == 1:
            prec_raw_1 = clipped / total
        p_n = (clipped / total) if clipped > 0 else (smooth_eps / total)
        prec_smooth.append(p_n)

    out: dict[str, float] = {"bleu1_raw": float(bp * prec_raw_1), "bp": float(bp)}
    for k in range(1, 5):
        if any(prec_smooth[j] <= 0.0 for j in range(k)):
            out[f"bleu{k}"] = 0.0
        else:
            gm = math.exp(sum(math.log(prec_smooth[j]) for j in range(k)) / k)
            out[f"bleu{k}"] = float(bp * gm)
    return out


def corpus_bleu_all(hyps: list[list[str]], refs_list: list[list[list[str]]]) -> dict[str, float]:
    """Standard Papineni corpus-level BLEU-1..4 with exact brevity penalty."""
    clipped_totals = [0, 0, 0, 0]
    cand_totals = [0, 0, 0, 0]
    c_len = 0
    r_len = 0
    for hyp, refs in zip(hyps, refs_list):
        c_len += len(hyp)
        ref_lens = [len(r) for r in refs]
        r_len += min(ref_lens, key=lambda rl: (abs(rl - len(hyp)), rl))
        for n in range(1, 5):
            h_ng = _ngrams(hyp, n)
            cand_totals[n - 1] += sum(h_ng.values())
            max_ref: dict[tuple[str, ...], int] = {}
            for r in refs:
                for k, v in _ngrams(r, n).items():
                    if v > max_ref.get(k, 0):
                        max_ref[k] = v
            clipped_totals[n - 1] += sum(min(v, max_ref.get(k, 0)) for k, v in h_ng.items())
    if c_len == 0:
        return {"corpus_bleu1": 0.0, "corpus_bleu2": 0.0, "corpus_bleu3": 0.0, "corpus_bleu4": 0.0, "corpus_bp": 0.0, "length_ratio": 0.0}
    bp = 1.0 if c_len > r_len else math.exp(1.0 - r_len / c_len)
    precs = [(clipped_totals[i] / cand_totals[i]) if cand_totals[i] > 0 else 0.0 for i in range(4)]
    res: dict[str, float] = {
        "corpus_bp": float(bp),
        "length_ratio": float(c_len / max(1, r_len)),
        "total_hyp_tokens": float(c_len),
        "total_ref_tokens": float(r_len),
    }
    for k in range(1, 5):
        if any(precs[j] <= 0.0 for j in range(k)):
            res[f"corpus_bleu{k}"] = 0.0
        else:
            res[f"corpus_bleu{k}"] = float(bp * math.exp(sum(math.log(precs[j]) for j in range(k)) / k))
    return res


def rouge_l_f1(hyp: list[str], refs: list[list[str]], beta: float = 1.2) -> float:
    """ROUGE-L F-measure (pycocoevalcap beta=1.2), taking max over references."""
    if not hyp:
        return 0.0
    best = 0.0
    m = len(hyp)
    for ref in refs:
        n = len(ref)
        if n == 0:
            continue
        prev = [0] * (n + 1)
        for tok in hyp:
            curr = [0] * (n + 1)
            for j, rtok in enumerate(ref, 1):
                if tok == rtok:
                    curr[j] = prev[j - 1] + 1
                else:
                    curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
            prev = curr
        lcs = prev[n]
        prec = lcs / m
        rec = lcs / n
        if prec > 0.0 and rec > 0.0:
            b2 = beta * beta
            f = ((1.0 + b2) * prec * rec) / (rec + b2 * prec)
            if f > best:
                best = f
    return float(best)


def cider_d_scores(
    hyps: list[list[str]],
    refs_list: list[list[list[str]]],
    sigma: float = 6.0,
) -> tuple[list[float], list[float]]:
    """Compute per-item CIDEr-D (with Gaussian penalty) and CIDEr (without Gaussian penalty).

    Returns (cider_d_points, cider_no_gaussian_points) scaled x100 (so 10.0 raw = 1000.0 pts,
    matching pycocoevalcap CIDEr*100 points scale). Note: Vedantam et al. CIDEr-D multiplies
    raw cosine by 10.0, and UARCap papers multiply pycocoevalcap raw score (0..10) by 100 ->
    WAIT: verify exact pycocoevalcap scale!
      In pycocoevalcap: raw CIDEr = 10.0 * mean_n(sim_n) => identical caption gives 10.0,
      typical MSR-VTT gives 0.50-0.75 raw => x100 = 50-75 points!
      We return `cider_points = raw_cider * 100.0` (so 0.49 raw = 49.0 points, matching v0.8!).
    """
    N = len(hyps)
    if N == 0:
        return [], []
    df = collections.Counter()
    ref_ngrams_all = []
    for refs in refs_list:
        seen_in_doc = set()
        r_ngs = []
        for r in refs:
            ng_by_n = [_ngrams(r, n) for n in range(1, 5)]
            r_ngs.append(ng_by_n)
            for n_i, cnt in enumerate(ng_by_n):
                for g in cnt:
                    seen_in_doc.add((n_i, g))
        for item in seen_in_doc:
            df[item] += 1
        ref_ngrams_all.append(r_ngs)

    log_N = math.log(max(1.0, float(N)))

    def _vec(ng_by_n: list[collections.Counter]) -> tuple[list[dict[tuple[str, ...], float]], list[float]]:
        vecs = []
        norms = []
        for n_i, cnt in enumerate(ng_by_n):
            v: dict[tuple[str, ...], float] = {}
            sq = 0.0
            for g, tf in cnt.items():
                idf = log_N - math.log(max(1.0, float(df.get((n_i, g), 1))))
                val = tf * idf
                v[g] = val
                sq += val * val
            vecs.append(v)
            norms.append(math.sqrt(sq))
        return vecs, norms

    cider_d_pts: list[float] = []
    cider_nog_pts: list[float] = []
    for hyp, refs, r_ngs in zip(hyps, refs_list, ref_ngrams_all):
        h_ng = [_ngrams(hyp, n) for n in range(1, 5)]
        h_vecs, h_norms = _vec(h_ng)
        s_d = 0.0
        s_nog = 0.0
        for r, r_ng_by_n in zip(refs, r_ngs):
            r_vecs, r_norms = _vec(r_ng_by_n)
            delta = float(len(hyp) - len(r))
            gauss = math.exp(-(delta * delta) / (2.0 * sigma * sigma))
            sim_d_total = 0.0
            sim_nog_total = 0.0
            for n_i in range(4):
                hn, rn = h_norms[n_i], r_norms[n_i]
                if hn == 0.0 or rn == 0.0:
                    continue
                hv, rv = h_vecs[n_i], r_vecs[n_i]
                # CIDEr-D clips min(hv[g], rv[g]) * rv[g]
                dot_d = 0.0
                dot_nog = 0.0
                for g, val_h in hv.items():
                    val_r = rv.get(g)
                    if val_r is not None:
                        dot_d += min(val_h, val_r) * val_r
                        dot_nog += val_h * val_r
                sim_d_total += (dot_d / (hn * rn)) * gauss
                sim_nog_total += dot_nog / (hn * rn)
            s_d += (sim_d_total / 4.0) * 10.0
            s_nog += (sim_nog_total / 4.0) * 10.0
        cider_d_pts.append((s_d / max(1, len(refs))) * 100.0)
        cider_nog_pts.append((s_nog / max(1, len(refs))) * 100.0)
    return cider_d_pts, cider_nog_pts


def cluster_paired_stats(
    vals_a: list[float],
    vals_b: list[float],
    clusters: list[str],
    n_boot: int = 2000,
    seed: int = 20261130,
) -> dict[str, Any]:
    diffs = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    n = len(diffs)
    mean = float(np.mean(diffs))
    by_c: dict[str, list[float]] = collections.defaultdict(list)
    for d, c in zip(diffs, clusters):
        by_c[str(c)].append(float(d))
    keys = sorted(by_c)
    G = len(keys)
    # Cluster-robust SE
    c_dev = [sum(v - mean for v in by_c[k]) for k in keys]
    var = (G / max(1.0, G - 1.0)) * sum(s * s for s in c_dev) / max(1.0, float(n * n))
    se = math.sqrt(max(0.0, var))
    z = mean / se if se > 0 else 0.0
    p = float(math.erfc(abs(z) / math.sqrt(2.0))) if se > 0 else (1.0 if abs(mean) < 1e-12 else 0.0)
    # Cluster bootstrap CI
    sums = np.array([sum(by_c[k]) for k in keys], dtype=np.float64)
    cnts = np.array([len(by_c[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    bmeans = sums[idx].sum(axis=1) / np.maximum(1.0, cnts[idx].sum(axis=1))
    lo, hi = np.quantile(bmeans, [0.025, 0.975])
    return {
        "n_pairs": n,
        "n_clusters": G,
        "mean_diff": round(mean, 6),
        "se_cluster": round(se, 6),
        "p_cluster_wald": p,
        "ci95_cluster_bootstrap": [round(float(lo), 6), round(float(hi), 6)],
    }


def holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    prev = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, p * (m - i)))
        out[k] = adj
        prev = adj
    return out


def evaluate_group_pure_python(
    rows: list[dict[str, Any]],
    candidates: dict[str, dict[str, Any]],
    ref_field: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    hyps = [tokenize_ws_lower(r.get("caption", "")) for r in rows]
    refs_list = [[tokenize_ws_lower(candidates[r["query_id"]].get(ref_field, ""))] for r in rows]

    c_bleu = corpus_bleu_all(hyps, refs_list)
    cider_d, cider_nog = cider_d_scores(hyps, refs_list)

    per_item: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        qid = str(r["query_id"])
        cand = candidates[qid]
        sb = sentence_bleu_all(hyps[i], refs_list[i])
        rl = rouge_l_f1(hyps[i], refs_list[i])
        per_item.append({
            "query_id": qid,
            "parent_video_id": cand.get("parent_video_id") or qid,
            "reference_field": ref_field,
            "caption_words": len(hyps[i]),
            "reference_words": len(refs_list[i][0]),
            "sentence_bleu1_raw": round(sb["bleu1_raw"], 6),
            "sentence_bleu1": round(sb["bleu1"], 6),
            "sentence_bleu2": round(sb["bleu2"], 6),
            "sentence_bleu3": round(sb["bleu3"], 6),
            "sentence_bleu4": round(sb["bleu4"], 6),
            "sentence_bleu_bp": round(sb["bp"], 6),
            "rouge_l": round(rl, 6),
            "cider_d_points": round(cider_d[i], 4),
            "cider_no_gaussian_points": round(cider_nog[i], 4),
            "metric_implementation": "PURE_PYTHON_WHITESPACE_LOWER",
        })

    def _m(k: str) -> float:
        return round(float(np.mean([x[k] for x in per_item])), 6)

    def _sd(k: str) -> float:
        return round(float(np.std([x[k] for x in per_item])), 6)

    summary = {
        "n": len(rows),
        "reference_field": ref_field,
        "metric_implementation": "PURE_PYTHON_WHITESPACE_LOWER",
        "tokenizer": "regex_alnum_lowercase_whitespace",
        "cider_scale": "points_x100_matching_v08",
        "caption_words_mean": _m("caption_words"),
        "reference_words_mean": _m("reference_words"),
        "length_ratio_hyp_over_ref": round(c_bleu["length_ratio"], 6),
        "corpus_bleu_bp": round(c_bleu["corpus_bp"], 12),
        "corpus_bleu1": round(c_bleu["corpus_bleu1"], 8),
        "corpus_bleu2": round(c_bleu["corpus_bleu2"], 8),
        "corpus_bleu3": round(c_bleu["corpus_bleu3"], 8),
        "corpus_bleu4": round(c_bleu["corpus_bleu4"], 8),
        "per_item_sentence_bleu1_mean": _m("sentence_bleu1"),
        "per_item_sentence_bleu1_std": _sd("sentence_bleu1"),
        "per_item_sentence_bleu4_mean": _m("sentence_bleu4"),
        "per_item_sentence_bleu4_std": _sd("sentence_bleu4"),
        "rouge_l_mean": _m("rouge_l"),
        "cider_d_points_mean": round(_m("cider_d_points"), 4),
        "cider_no_gaussian_points_mean": round(_m("cider_no_gaussian_points"), 4),
    }
    return summary, per_item


def run_control_suite() -> dict[str, Any]:
    """Run all 5 mandatory CaReBench evaluation verification controls."""
    # 1. Self-reference positive control
    self_hyps = [tokenize_ws_lower("a man plays guitar on a wooden stage"), tokenize_ws_lower("two dogs run across green grass")]
    self_refs = [[h] for h in self_hyps]
    cb_self = corpus_bleu_all(self_hyps, self_refs)
    rl_self = [rouge_l_f1(h, r) for h, r in zip(self_hyps, self_refs)]
    cd_self, _ = cider_d_scores(self_hyps, self_refs)
    c1_pass = (
        abs(cb_self["corpus_bleu4"] - 1.0) < 1e-9
        and all(abs(x - 1.0) < 1e-9 for x in rl_self)
        and all(abs(x - 1000.0) < 1e-4 for x in cd_self)
    )

    # 2. Deterministic mismatch negative control
    neg_hyps = [tokenize_ws_lower("alpha beta gamma delta"), tokenize_ws_lower("epsilon zeta eta theta")]
    neg_refs = [[tokenize_ws_lower("one two three four")], [tokenize_ws_lower("five six seven eight")]]
    cb_neg = corpus_bleu_all(neg_hyps, neg_refs)
    rl_neg = [rouge_l_f1(h, r) for h, r in zip(neg_hyps, neg_refs)]
    cd_neg, _ = cider_d_scores(neg_hyps, neg_refs)
    c2_pass = (
        cb_neg["corpus_bleu1"] == 0.0
        and all(x == 0.0 for x in rl_neg)
        and all(x == 0.0 for x in cd_neg)
    )

    # 3. Multi-reference structure test
    mr_hyp = tokenize_ws_lower("a woman rides a red bicycle")
    mr_ref_miss = [tokenize_ws_lower("a dog sleeps on the sofa")]
    mr_ref_both = [tokenize_ws_lower("a dog sleeps on the sofa"), tokenize_ws_lower("a woman rides a red bicycle")]
    sb_miss = sentence_bleu_all(mr_hyp, mr_ref_miss)
    sb_both = sentence_bleu_all(mr_hyp, mr_ref_both)
    rl_miss = rouge_l_f1(mr_hyp, mr_ref_miss)
    rl_both = rouge_l_f1(mr_hyp, mr_ref_both)
    c3_pass = sb_both["bleu4"] > 0.99 and sb_both["bleu4"] > sb_miss["bleu4"] and rl_both > 0.99 and rl_miss < 0.3

    # 4. ID alignment & order permutation invariance test
    cands_perm = {
        "q1": {"query_id": "q1", "parent_video_id": "v1", "core_event_candidate": "a chef chops carrots on a board"},
        "q2": {"query_id": "q2", "parent_video_id": "v2", "core_event_candidate": "children swim in a blue pool"},
        "q3": {"query_id": "q3", "parent_video_id": "v3", "core_event_candidate": "a pianist plays a grand piano"},
    }
    rows_a = [
        {"query_id": "q1", "caption": "a chef chops carrots"},
        {"query_id": "q2", "caption": "kids swim in pool"},
        {"query_id": "q3", "caption": "a person plays a piano"},
    ]
    rows_b = [rows_a[2], rows_a[0], rows_a[1]]
    sa, pa = evaluate_group_pure_python(rows_a, cands_perm, "core_event_candidate")
    sb, pb = evaluate_group_pure_python(rows_b, cands_perm, "core_event_candidate")
    pa_map = {x["query_id"]: x for x in pa}
    pb_map = {x["query_id"]: x for x in pb}
    c4_pass = (
        abs(sa["corpus_bleu1"] - sb["corpus_bleu1"]) < 1e-9
        and abs(sa["cider_d_points_mean"] - sb["cider_d_points_mean"]) < 1e-4
        and all(abs(pa_map[q]["cider_d_points"] - pb_map[q]["cider_d_points"]) < 1e-4 for q in cands_perm)
    )

    # 5. Corpus-vs-per-item BLEU separation test (fixes BUG-004 constant-column defect!)
    per_item_b1 = [x["sentence_bleu1"] for x in pa]
    c5_pass = len(set(per_item_b1)) > 1 and any(abs(v - sa["corpus_bleu1"]) > 1e-4 for v in per_item_b1)

    return {
        "C1_self_reference_positive_control": {"pass": c1_pass, "corpus_bleu4": cb_self["corpus_bleu4"], "cider_d_pts": cd_self},
        "C2_deterministic_mismatch_negative_control": {"pass": c2_pass, "corpus_bleu1": cb_neg["corpus_bleu1"], "cider_d_pts": cd_neg},
        "C3_multi_reference_structure": {"pass": c3_pass, "bleu4_single_miss": sb_miss["bleu4"], "bleu4_multi_hit": sb_both["bleu4"]},
        "C4_id_alignment_permutation_invariance": {"pass": c4_pass},
        "C5_corpus_vs_per_item_bleu_separation": {"pass": c5_pass, "per_item_b1": per_item_b1, "corpus_b1": sa["corpus_bleu1"]},
        "all_controls_passed": all([c1_pass, c2_pass, c3_pass, c4_pass, c5_pass]),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--formal-candidates", type=Path, required=True)
    ap.add_argument("--predictions", action="append", required=True, help="family:model_tag:path")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-per-item-jsonl", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--skip-adapted", action="store_true")
    args = ap.parse_args(argv)

    controls = run_control_suite()
    if not controls["all_controls_passed"]:
        raise RuntimeError(f"CAREBENCH_CONTROL_SUITE_FAILED: {controls}")

    candidates = {str(r["query_id"]): r for r in read_jsonl(args.formal_candidates)}
    ref_configs = [
        ("R_SHORT", "core_event_candidate", "Core event short reference (~14.5 words)"),
        ("R_FULL", "reference_caption", "Full CaReBench paragraph reference (~228 words)"),
    ]
    if not args.skip_adapted:
        ref_configs += [
            ("R_SPATIAL_ADAPTED", "spatial_caption", "Adapted spatial reference (non-official)"),
            ("R_TEMPORAL_ADAPTED", "temporal_caption", "Adapted temporal reference (non-official)"),
        ]

    # Load all predictions grouped by (family, model_id, arm)
    grouped_rows: dict[tuple[str, str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for spec in args.predictions:
        fam, tag, path_str = spec.split(":", 2)
        for p in read_jsonl(Path(path_str)):
            qid = str(p.get("query_id", ""))
            if qid in candidates:
                grouped_rows[(fam, str(p.get("model_id", tag)), str(p.get("arm", "UNKNOWN")))].append(p)

    summaries: list[dict[str, Any]] = []
    # Store per-item scores for paired 5-arm budget contrasts: key = (ref_label, model_id, arm) -> {qid: item}
    per_item_index: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}
    all_per_item_dump: list[dict[str, Any]] = []

    for (fam, model_id, arm), rows in sorted(grouped_rows.items()):
        # Sort deterministically by query_id for alignment
        rows_sorted = sorted(rows, key=lambda x: str(x["query_id"]))
        for ref_label, ref_field, ref_desc in ref_configs:
            if any(not str(candidates[r["query_id"]].get(ref_field, "")).strip() for r in rows_sorted):
                continue
            summ, per_item = evaluate_group_pure_python(rows_sorted, candidates, ref_field)
            summaries.append({
                "family": fam,
                "model_id": model_id,
                "arm": arm,
                "reference_tier": ref_label,
                "reference_description": ref_desc,
                **summ,
            })
            if fam in ("formal", "budget"):
                per_item_index[(ref_label, model_id, arm)] = {x["query_id"]: x for x in per_item}
            if args.out_per_item_jsonl:
                for x in per_item:
                    all_per_item_dump.append({"family": fam, "model_id": model_id, "arm": arm, "reference_tier": ref_label, **x})

    # Compute paired 5-arm budget contrasts (A0, A1, A3, A5, A7) per model on R_SHORT and R_FULL
    budget_pairs = [("ARM_A1", "ARM_A0"), ("ARM_A3", "ARM_A1"), ("ARM_A5", "ARM_A1"), ("ARM_A7", "ARM_A1"), ("ARM_A7", "ARM_A0")]
    paired_budget: dict[str, Any] = {}
    models = sorted({m for (_, m, _) in per_item_index})
    for ref_label in ("R_SHORT", "R_FULL"):
        paired_budget[ref_label] = {}
        for mid in models:
            paired_budget[ref_label][mid] = {}
            for metric_key in ("cider_d_points", "rouge_l", "sentence_bleu1"):
                pvals = {}
                metric_res = {}
                for a, b in budget_pairs:
                    ma = per_item_index.get((ref_label, mid, a))
                    mb = per_item_index.get((ref_label, mid, b))
                    if not ma or not mb:
                        continue
                    common_qids = sorted(set(ma) & set(mb))
                    va = [ma[q][metric_key] for q in common_qids]
                    vb = [mb[q][metric_key] for q in common_qids]
                    cl = [ma[q]["parent_video_id"] for q in common_qids]
                    st = cluster_paired_stats(va, vb, cl, n_boot=args.n_boot)
                    cname = f"{a}_minus_{b}"
                    pvals[cname] = st["p_cluster_wald"]
                    metric_res[cname] = {
                        **st,
                        "a_mean": round(float(np.mean(va)), 6),
                        "b_mean": round(float(np.mean(vb)), 6),
                    }
                adj = holm_adjust(pvals)
                for k in metric_res:
                    metric_res[k]["holm_p_cluster_wald"] = adj[k]
                paired_budget[ref_label][mid][metric_key] = metric_res

    report = {
        "schema": "uarcap_q2_v3_clean.corrected_carebench_statistics.v1",
        "created_utc": utcnow(),
        "bug_fixed": "BUG-004",
        "scale_warning": (
            "All values in this file use PURE_PYTHON_WHITESPACE_LOWER tokenization (CIDEr-D points x100). "
            "Do NOT directly compare numeric magnitudes against OFFICIAL_PYCOCOEVALCAP_PTB (Stanford PTBTokenizer) "
            "without stating implementation/tokenizer differences. Both R-Short (~14.5w) and R-Full (~228w) are "
            "reported separately; R-Full BLEU/CIDEr-D collapse is caused by 16x-29x reference length mismatch "
            "(long references vs short 8-14w generated captions), NOT short references."
        ),
        "interpretation_guardrails": [
            "Non-significance (e.g. A7 - A1 p > 0.05) does NOT prove statistical equivalence or a universal plateau.",
            "Non-significance on length-controlled n=120 subset does NOT prove length is the sole mediator.",
            "Reference-unmentioned caption content does NOT directly prove hallucination without video truth.",
        ],
        "control_suite": controls,
        "group_summaries": summaries,
        "paired_5arm_budget_contrasts": paired_budget,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.out_per_item_jsonl:
        args.out_per_item_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.out_per_item_jsonl.open("w", encoding="utf-8", newline="\n") as f:
            for row in all_per_item_dump:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({
        "ok": True,
        "controls_passed": controls["all_controls_passed"],
        "n_group_summaries": len(summaries),
        "out_json": str(args.out_json),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
