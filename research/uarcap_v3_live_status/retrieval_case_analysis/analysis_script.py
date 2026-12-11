#!/usr/bin/env python3
"""MSR-VTT vs VideoUFO FULL retrieval case analysis (CPU only, existing P0 assets).

Reads only COMPLETE_VERIFIED P0 prediction/metric assets plus frozen retrieval/rerank
JSON.  Never launches GPU work, never touches the running worker, never rewrites frozen
protocols.  Produces deterministic JSON/CSV evidence bundles; the Chinese narrative
reports are written separately from these computed facts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats as scipy_stats

REPO = Path("/home/bn/UARCap_v3_repo")
RT = Path("/home/bn/uarcap_v3_runtime")
PKG = REPO / "research/uarcap_query_guided_selection"
sys.path.insert(0, str(PKG / "src"))

from uarcap_qfes.qfes_filter import STOPWORDS as QFES_STOPWORDS  # noqa: E402
from uarcap_qfes.reranking import pycocoevalcap_rouge_calc_score  # noqa: E402

SEED = 20261211
VIDEO_ROOT = Path("/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/lj/datasets/MSRVTT-v2/videos")
WORD_RE = re.compile(r"[A-Za-z0-9']+")
CONTENT_STOP = set(QFES_STOPWORDS) | {
    "s", "t", "re", "ve", "m", "ll", "d", "also", "then", "into", "out", "up", "down",
    "very", "some", "more", "most", "one", "two", "three", "video", "clip", "shows",
    "showing", "shown", "person", "people", "man", "woman",
}
PROMPT_TEMPLATE = "<Video><VideoHere></Video> \nSimilar videos show \n{}.\nThis video shows"
SCHEMA = "uarcap_v3.retrieval_case_analysis.v1"
K_VALUES = (1, 3, 5, 7)


def utc_now() -> str:
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def content_words(text: str) -> list[str]:
    return [w for w in (m.group(0).lower() for m in WORD_RE.finditer(text)) if w not in CONTENT_STOP]


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / float(len(a | b))


def pct(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summ(values: Sequence[float]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"n": 0, "mean": None, "std": None, "p5": None, "p25": None, "p50": None, "p75": None, "p95": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "mean": round(float(statistics.mean(vals)), 6),
        "std": round(float(statistics.pstdev(vals)), 6),
        "p5": round(pct(vals, 5), 6),
        "p25": round(pct(vals, 25), 6),
        "p50": round(pct(vals, 50), 6),
        "p75": round(pct(vals, 75), 6),
        "p95": round(pct(vals, 95), 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
    }


def spearman(xs: Sequence[float], ys: Sequence[float]) -> dict[str, Any]:
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pairs) < 3:
        return {"n": len(pairs), "rho": None, "p": None}
    x, y = zip(*pairs)
    if len(set(x)) < 2 or len(set(y)) < 2:
        return {"n": len(pairs), "rho": None, "p": None}
    r = scipy_stats.spearmanr(x, y)
    return {"n": len(pairs), "rho": round(float(r.statistic), 6), "p": float(r.pvalue)}


def pearson(xs: Sequence[float], ys: Sequence[float]) -> dict[str, Any]:
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pairs) < 3:
        return {"n": len(pairs), "r": None, "p": None}
    x, y = zip(*pairs)
    if len(set(x)) < 2 or len(set(y)) < 2:
        return {"n": len(pairs), "r": None, "p": None}
    r = scipy_stats.pearsonr(x, y)
    return {"n": len(pairs), "r": round(float(r.statistic), 6), "p": float(r.pvalue)}


def top_k(captions: Sequence[str], k: int) -> list[str]:
    return [str(c).strip() for c in captions[:k]]


def evidence_block(caps: Sequence[str]) -> str:
    return "\n" + "\n".join(caps)


def render_prompt(caps: Sequence[str]) -> str:
    return PROMPT_TEMPLATE.replace("{}", evidence_block(caps))


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------

def load_corpus() -> dict[str, Any]:
    from uarcap_qfes.atomic_io import load_json as _load

    paths = _load(PKG / "configs/server_paths.json")
    a = paths["original_assets"]
    gt_raw = load_json(Path(a["msrvtt_test_videodatainfo"]))
    gt: dict[str, list[str]] = {}
    for s in gt_raw["sentences"]:
        gt.setdefault(str(s["video_id"]), []).append(str(s["caption"]))
    vmeta = {str(v["video_id"]): v for v in gt_raw["videos"]}

    msrvtt_raw = load_json(Path(a["msrvtt_raw_top20_sim"]))
    msrvtt_rr = load_json(Path(a["msrvtt_reranked_rouge"]))
    vufo_raw = load_json(RT / "assets/retrieval/chain_a_full_top20.json")
    vufo_rr = load_json(RT / "assets/reranked/chain_a_full_original.json")

    test2690 = [ln.strip() for ln in (REPO / "manifests/msrvtt_untouched2690.tsv").read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev300 = {ln.strip() for ln in (REPO / "dev300_queries.txt").read_text(encoding="utf-8").splitlines() if ln.strip()}

    runs: dict[tuple[str, int], dict[str, Any]] = {}
    for db in ("msrvtt_orig", "videoufo_full"):
        for k in K_VALUES:
            d = RT / "runs" / f"p0__{db}__original__k{k}"
            pred = load_json(d / "generated_captions.json")
            metrics = load_json(d / "METRICS_SPLITS.json")
            receipt = load_json(d / "RUN_RECEIPT.json")
            runs[(db, k)] = {
                "dir": d,
                "pred_by_id": {str(r["image_name"]): str(r["prediction"]) for r in pred},
                "per_sample_cider": metrics["splits"]["test2690"]["per_sample_cider"],
                "aggregate": {kk: metrics["splits"]["test2690"].get(kk) for kk in ("CIDEr", "CIDEr_x100", "Bleu_4", "METEOR", "ROUGE_L", "n_queries")},
                "receipt": receipt,
            }
    return {
        "paths": paths, "a": a, "gt": gt, "vmeta": vmeta,
        "msrvtt_raw": msrvtt_raw, "msrvtt_rr": msrvtt_rr,
        "vufo_raw": vufo_raw, "vufo_rr": vufo_rr,
        "test2690": [p for p in test2690 if p not in dev300],
        "runs": runs,
    }


# ---------------------------------------------------------------------------
# Per-condition structured retrieval record
# ---------------------------------------------------------------------------

def build_condition(corpus: Mapping[str, Any], key: str, db: str) -> dict[str, Any]:
    if db == "msrvtt":
        raw = corpus["msrvtt_raw"][key]
        rr = corpus["msrvtt_rr"][key]
        raw_caps = [str(x).strip() for x in raw[0]]
        sims = [float(x) for x in raw[1]]
        sources = raw[2]
        sim_note = "author_msrvtt_similarity_raw_scale_about_x100_cosine"
        sim_map: dict[str, float] = {}
        for c, s in zip(raw_caps, sims):
            sim_map.setdefault(c, s)
        rerank_caps = [str(x).strip() for x in rr[0]]
        rerank_scores = [float(x) for x in rr[1]]
        rerank_sources = rr[2] if len(rr) > 2 else [[] for _ in rerank_caps]
        raw_rank_by_cap = {c: i for i, c in enumerate(raw_caps)}
        raw_by_rank = [
            {"rank": i + 1, "caption": c, "similarity_raw": round(sims[i], 6),
             "source_video_paths": list(sources[i]) if i < len(sources) else []}
            for i, c in enumerate(raw_caps)
        ]
        reranked = []
        for i, c in enumerate(rerank_caps):
            ridx = raw_rank_by_cap.get(c)
            reranked.append({
                "rank": i + 1, "caption": c, "rerank_score": round(rerank_scores[i], 6),
                "retrieval_rank": (ridx + 1) if ridx is not None else None,
                "similarity_raw": round(sim_map[c], 6) if c in sim_map else None,
                "source_video_paths": list(rerank_sources[i]) if i < len(rerank_sources) else [],
            })
    else:
        raw = corpus["vufo_raw"][key]
        rr = corpus["vufo_rr"][key]
        raw_caps = [str(x["caption"]).strip() for x in raw]
        sims = [float(x["score"]) for x in raw]
        sim_note = "videoufo_cosine_similarity_raw_scale_0_1"
        rerank_caps = [str(x).strip() for x in rr[0]]
        rerank_scores = [float(x) for x in rr[1]]
        rerank_ids = rr[2] if len(rr) > 2 else [[] for _ in rerank_caps]
        raw_rank_by_cap = {c: i for i, c in enumerate(raw_caps)}
        raw_by_rank = [
            {"rank": i + 1, "caption": x["caption"], "similarity_raw": round(float(x["score"]), 6),
             "clip_ids": list(x.get("clip_ids", [])), "topics": list(x.get("topics", []))}
            for i, x in enumerate(raw)
        ]
        reranked = []
        for i, c in enumerate(rerank_caps):
            ridx = raw_rank_by_cap.get(c)
            reranked.append({
                "rank": i + 1, "caption": c, "rerank_score": round(rerank_scores[i], 6),
                "retrieval_rank": (ridx + 1) if ridx is not None else None,
                "similarity_raw": round(sims[ridx], 6) if ridx is not None else None,
                "clip_ids": list(rerank_ids[i]) if i < len(rerank_ids) else [],
            })
    caps = [r["caption"] for r in reranked]
    out = {
        "database": db,
        "similarity_scale_note": sim_note,
        "raw_top20": raw_by_rank,
        "reranked_top20": reranked,
        "top_k": {f"k{k}": top_k(caps, k) for k in K_VALUES},
        "top_k_rerank_scores": {f"k{k}": [reranked[i]["rerank_score"] for i in range(k)] for k in K_VALUES},
        "top_k_similarity_raw": {f"k{k}": [reranked[i]["similarity_raw"] for i in range(k)] for k in K_VALUES},
        "evidence_block": {f"k{k}": evidence_block(top_k(caps, k)) for k in K_VALUES},
        "rendered_prompt": {f"k{k}": render_prompt(top_k(caps, k)) for k in K_VALUES},
    }
    for k in K_VALUES:
        out[f"raw_rerank_overlap_top{k}"] = overlap_sets([x["caption"] for x in raw_by_rank[:k]], caps[:k])
    return out


def overlap_sets(a: Sequence[str], b: Sequence[str]) -> int:
    return len(set(a) & set(b))


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def condition_features(cond: Mapping[str, Any], gt_refs: Sequence[str], k: int) -> dict[str, Any]:
    caps = cond["top_k"][f"k{k}"]
    words_per = [len(WORD_RE.findall(c)) for c in caps]
    content_sets = [set(content_words(c)) for c in caps]
    pairs = [(i, j) for i in range(len(caps)) for j in range(i + 1, len(caps))]
    pair_j = [jaccard(content_sets[i], content_sets[j]) for i, j in pairs]
    exact_dups = len(caps) - len(set(caps))
    near_dups = sum(1 for v in pair_j if v >= 0.85)
    ev_union: set[str] = set().union(*content_sets) if content_sets else set()
    gt_union: set[str] = set()
    for r in gt_refs:
        gt_union |= set(content_words(r))
    gtd = gt_union
    joined = " ".join(caps)
    rouge = max((pycocoevalcap_rouge_calc_score(joined, [r], beta=1.2) for r in gt_refs), default=0.0)
    sims = [s for s in cond["top_k_similarity_raw"][f"k{k}"] if s is not None]
    rr = cond["top_k_rerank_scores"][f"k{k}"]
    return {
        "k": k,
        "n_captions": len(caps),
        "total_words": int(sum(words_per)),
        "mean_words": round(float(np.mean(words_per)), 6) if words_per else None,
        "exact_duplicate_count": exact_dups,
        "exact_duplicate_rate": round(exact_dups / float(max(1, len(caps))), 6),
        "near_duplicate_pair_rate": round(near_dups / float(max(1, len(pairs))), 6),
        "mean_pairwise_jaccard": round(float(np.mean(pair_j)), 6) if pair_j else None,
        "max_pairwise_jaccard": round(float(np.max(pair_j)), 6) if pair_j else None,
        "gt_word_recall": round(len(ev_union & gtd) / float(max(1, len(gtd))), 6),
        "gt_word_precision": round(len(ev_union & gtd) / float(max(1, len(ev_union))), 6),
        "gt_rougeL_max": round(float(rouge), 6),
        "top1_similarity_raw": round(sims[0], 6) if sims else None,
        "mean_similarity_raw": round(float(np.mean(sims)), 6) if sims else None,
        "top1_rerank_score": round(rr[0], 6) if rr else None,
        "mean_rerank_score": round(float(np.mean(rr)), 6) if rr else None,
        "rerank_top1_topk_gap": round(rr[0] - rr[-1], 6) if rr else None,
        "raw_rerank_overlap": cond[f"raw_rerank_overlap_top{k}"],
    }


def final_caption_features(final: str, gt_refs: Sequence[str], cond: Mapping[str, Any], k: int) -> dict[str, Any]:
    fw = set(content_words(final))
    gt_union: set[str] = set()
    for r in gt_refs:
        gt_union |= set(content_words(r))
    ev_union = set(content_words(" ".join(cond["top_k"][f"k{k}"])))
    novel = fw - gt_union
    return {
        "final_words": len(WORD_RE.findall(final)),
        "final_gt_word_recall": round(len(fw & gt_union) / float(max(1, len(gt_union))), 6),
        "final_precision_vs_gt": round(len(fw & gt_union) / float(max(1, len(fw))), 6),
        "final_evidence_only_novel_rate": round(len(novel & ev_union) / float(max(1, len(novel))), 6) if novel else 0.0,
        "final_novel_term_count": len(novel),
    }


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def select_cases(common: Sequence[str], delta5: Mapping[str, float]) -> dict[str, Any]:
    ordered = sorted(common, key=lambda x: (delta5[x], x))
    vals = [delta5[x] for x in ordered]
    used: set[str] = set()

    worse = sorted([x for x in ordered if delta5[x] < 0], key=lambda x: (delta5[x], x))[:10]
    used |= set(worse)
    better = sorted([x for x in ordered if delta5[x] > 0 and x not in used], key=lambda x: (-delta5[x], x))[:10]
    used |= set(better)
    close_pool = sorted([x for x in common if x not in used], key=lambda x: (abs(delta5[x]), x))
    close = close_pool[:10]
    used |= set(close)
    remaining = sorted([x for x in common if x not in used])
    rng = random.Random(SEED)
    rand = sorted(rng.sample(remaining, 10))
    return {
        "worse_than_msrvtt": worse,
        "better_than_msrvtt": better,
        "close": close,
        "random_seed_sample": rand,
        "delta_percentiles": {f"p{q}": round(float(np.percentile(vals, q)), 6) for q in (1, 5, 10, 25, 50, 75, 90, 95, 99)},
        "worse_threshold_delta_max": round(max(delta5[x] for x in worse), 6),
        "better_threshold_delta_min": round(min(delta5[x] for x in better), 6),
        "close_abs_delta_max": round(max(abs(delta5[x]) for x in close), 6),
    }


# ---------------------------------------------------------------------------
# Case assembly
# ---------------------------------------------------------------------------

def build_case(corpus: Mapping[str, Any], key: str, group: str) -> dict[str, Any]:
    a = corpus["a"]
    vid = Path(key).stem
    gt_refs = corpus["gt"].get(vid, [])
    ms = build_condition(corpus, key, "msrvtt")
    vu = build_condition(corpus, key, "videoufo")
    preds: dict[str, Any] = {}
    cider: dict[str, Any] = {}
    for db, label in (("msrvtt_orig", "msrvtt"), ("videoufo_full", "videoufo")):
        for k in K_VALUES:
            run = corpus["runs"][(db, k)]
            p = run["pred_by_id"].get(key)
            c = run["per_sample_cider"].get(key)
            preds[f"{label}_k{k}"] = p
            cider[f"{label}_k{k}"] = round(float(c), 6) if c is not None else None
    for k in K_VALUES:
        if cider[f"msrvtt_k{k}"] is not None and cider[f"videoufo_k{k}"] is not None:
            cider[f"delta_k{k}"] = round(cider[f"videoufo_k{k}"] - cider[f"msrvtt_k{k}"], 6)
    conds = {"msrvtt": ms, "videoufo": vu}
    feats = {}
    finals = {}
    for db, cond in conds.items():
        feats[db] = {}
        finals[db] = {}
        for k in K_VALUES:
            feats[db][f"k{k}"] = condition_features(cond, gt_refs, k)
            finals[db][f"k{k}"] = final_caption_features(preds[f"{db}_k{k}"] or "", gt_refs, cond, k)
    vm = corpus["vmeta"].get(vid, {})
    vpath = VIDEO_ROOT / f"{vid}.mp4"
    return {
        "case_id": vid,
        "group": group,
        "video_id": vid,
        "query_video_image_key": key,
        "query_video_local_path": str(vpath),
        "query_video_exists": vpath.exists(),
        "official_video_metadata": vm,
        "official_gt_captions": gt_refs,
        "retrieval": conds,
        "final_generated_captions": preds,
        "sample_cider": cider,
        "evidence_features": feats,
        "generated_caption_features": finals,
    }


# ---------------------------------------------------------------------------
# Distribution statistics over test2690
# ---------------------------------------------------------------------------

FEATURE_KEYS = (
    "total_words", "mean_words", "exact_duplicate_rate", "near_duplicate_pair_rate",
    "mean_pairwise_jaccard", "gt_word_recall", "gt_word_precision", "gt_rougeL_max",
    "top1_similarity_raw", "mean_similarity_raw", "top1_rerank_score", "mean_rerank_score",
    "rerank_top1_topk_gap", "raw_rerank_overlap",
)


def compute_extra_stats(corpus: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    """Secondary statistics: final-caption identity, unique GT information, within-DB correlations."""
    n = len(keys)
    identical = {k: 0 for k in K_VALUES}
    exact_gt = {db: {k: 0 for k in K_VALUES} for db in ("msrvtt", "videoufo")}
    gt_terms_vufo_only: list[float] = []
    gt_terms_msrvtt_only: list[float] = []
    vufo_only_used = 0
    msrvtt_only_used = 0
    n_vufo_only_positive = 0
    n_msrvtt_only_positive = 0
    within: dict[str, Any] = {}
    for db in ("msrvtt", "videoufo"):
        within[db] = {f"k{k}": {"feature_vectors": {fk: [] for fk in FEATURE_KEYS + ("final_gt_word_recall", "final_precision_vs_gt", "final_evidence_only_novel_rate")},
                                 "cider": []} for k in K_VALUES}
    for key in keys:
        gt_refs = corpus["gt"].get(Path(key).stem, [])
        gt_union: set[str] = set()
        for r in gt_refs:
            gt_union |= set(content_words(r))
        conds = {"msrvtt": build_condition(corpus, key, "msrvtt"), "videoufo": build_condition(corpus, key, "videoufo")}
        for k in K_VALUES:
            pm = corpus["runs"][("msrvtt_orig", k)]["pred_by_id"].get(key) or ""
            pv = corpus["runs"][("videoufo_full", k)]["pred_by_id"].get(key) or ""
            if pm.strip().lower() == pv.strip().lower():
                identical[k] += 1
            for db, pred in (("msrvtt", pm), ("videoufo", pv)):
                if pred.strip().lower() in {r.strip().lower() for r in gt_refs}:
                    exact_gt[db][k] += 1
        # unique GT information beyond the other database (k=5)
        ev_m = set(content_words(" ".join(conds["msrvtt"]["top_k"]["k5"])))
        ev_v = set(content_words(" ".join(conds["videoufo"]["top_k"]["k5"])))
        v_only = gt_union & (ev_v - ev_m)
        m_only = gt_union & (ev_m - ev_v)
        gt_terms_vufo_only.append(len(v_only))
        gt_terms_msrvtt_only.append(len(m_only))
        fv = set(content_words(corpus["runs"][("videoufo_full", 5)]["pred_by_id"].get(key) or ""))
        fm = set(content_words(corpus["runs"][("msrvtt_orig", 5)]["pred_by_id"].get(key) or ""))
        if v_only:
            n_vufo_only_positive += 1
            if fv & v_only:
                vufo_only_used += 1
        if m_only:
            n_msrvtt_only_positive += 1
            if fm & m_only:
                msrvtt_only_used += 1
        # within-database correlation vectors (k=5,7)
        for db, cond, pred in (("msrvtt", conds["msrvtt"], pm), ("videoufo", conds["videoufo"], pv)):
            for k in (5, 7):
                c = corpus["runs"][("msrvtt_orig" if db == "msrvtt" else "videoufo_full", k)]["per_sample_cider"].get(key)
                if c is None:
                    continue
                f = condition_features(cond, gt_refs, k)
                ff = final_caption_features(pred, gt_refs, cond, k)
                within[db][f"k{k}"]["cider"].append(float(c))
                for fk in FEATURE_KEYS:
                    v = f.get(fk)
                    within[db][f"k{k}"]["feature_vectors"][fk].append(float(v) if isinstance(v, (int, float)) else float("nan"))
                for fk in ("final_gt_word_recall", "final_precision_vs_gt", "final_evidence_only_novel_rate"):
                    within[db][f"k{k}"]["feature_vectors"][fk].append(float(ff[fk]))
    const = {
        "n_samples": n,
        "final_caption_identical_rate": {f"k{k}": round(identical[k] / float(max(1, n)), 6) for k in K_VALUES},
        "final_caption_exact_gt_match_rate": {db: {f"k{k}": round(exact_gt[db][k] / float(max(1, n)), 6) for k in K_VALUES} for db in ("msrvtt", "videoufo")},
        "gt_terms_unique_to_videoufo": {**summ(gt_terms_vufo_only), "n_samples_with_any": n_vufo_only_positive,
                                        "n_where_videoufo_final_uses_at_least_one": vufo_only_used},
        "gt_terms_unique_to_msrvtt": {**summ(gt_terms_msrvtt_only), "n_samples_with_any": n_msrvtt_only_positive,
                                       "n_where_msrvtt_final_uses_at_least_one": msrvtt_only_used},
        "within_database_feature_vs_sample_cider": {
            db: {f"k{k}": {fk: {"pearson": pearson(vec, within[db][f"k{k}"]["cider"]),
                                 "spearman": spearman(vec, within[db][f"k{k}"]["cider"])}
                            for fk, vec in within[db][f"k{k}"]["feature_vectors"].items()}
                 for k in (5, 7)}
            for db in ("msrvtt", "videoufo")
        },
    }
    return const


def compute_corpus_stats(corpus: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    stats_out: dict[str, Any] = {}
    # per-condition feature vectors
    cond_rows: dict[str, dict[str, dict[str, list[float]]]] = {}
    delta5_by: dict[str, float] = {}
    delta7_by: dict[str, float] = {}
    for db in ("msrvtt", "videoufo"):
        cond_rows[db] = {f"k{k}": {fk: [] for fk in FEATURE_KEYS} for k in K_VALUES}
    final_rows = {db: {f"k{k}": {} for k in K_VALUES} for db in ("msrvtt", "videoufo")}
    final_keys = ("final_words", "final_gt_word_recall", "final_precision_vs_gt", "final_evidence_only_novel_rate", "final_novel_term_count")

    for key in keys:
        gt_refs = corpus["gt"].get(Path(key).stem, [])
        conds = {"msrvtt": build_condition(corpus, key, "msrvtt"), "videoufo": build_condition(corpus, key, "videoufo")}
        c5m = corpus["runs"][("msrvtt_orig", 5)]["per_sample_cider"].get(key)
        c5v = corpus["runs"][("videoufo_full", 5)]["per_sample_cider"].get(key)
        c7m = corpus["runs"][("msrvtt_orig", 7)]["per_sample_cider"].get(key)
        c7v = corpus["runs"][("videoufo_full", 7)]["per_sample_cider"].get(key)
        if c5m is not None and c5v is not None:
            delta5_by[key] = float(c5v) - float(c5m)
        if c7m is not None and c7v is not None:
            delta7_by[key] = float(c7v) - float(c7m)
        for db, cond in conds.items():
            for k in K_VALUES:
                f = condition_features(cond, gt_refs, k)
                for fk in FEATURE_KEYS:
                    v = f.get(fk)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        cond_rows[db][f"k{k}"][fk].append(float(v))
                for fk in final_keys:
                    final_rows[db][f"k{k}"].setdefault(fk, [])
                pred = corpus["runs"][("msrvtt_orig" if db == "msrvtt" else "videoufo_full", k)]["pred_by_id"].get(key) or ""
                ff = final_caption_features(pred, gt_refs, cond, k)
                for fk in final_keys:
                    final_rows[db][f"k{k}"][fk].append(float(ff[fk]))

    for db in ("msrvtt", "videoufo"):
        stats_out[db] = {}
        for k in K_VALUES:
            stats_out[db][f"k{k}"] = {
                "retrieval_features": {fk: summ(cond_rows[db][f"k{k}"][fk]) for fk in FEATURE_KEYS},
                "generated_caption_features": {fk: summ(final_rows[db][f"k{k}"][fk]) for fk in final_keys},
            }

    # Cross-database differences and correlation with delta CIDEr (k=5 primary, k=7 secondary)
    corr_out: dict[str, Any] = {}
    for k in (5, 7):
        # Recompute per-key difference vectors from stored rows: rebuild by iterating keys (upper bound 2690 x cheap features)
        diffs: dict[str, list[float]] = {fk: [] for fk in FEATURE_KEYS}
        dvals: list[float] = []
        fdiffs: dict[str, list[float]] = {fk: [] for fk in final_keys}
        for key in keys:
            delta = (delta5_by if k == 5 else delta7_by).get(key)
            if delta is None:
                continue
            gt_refs = corpus["gt"].get(Path(key).stem, [])
            fm = condition_features(build_condition(corpus, key, "msrvtt"), gt_refs, k)
            fv = condition_features(build_condition(corpus, key, "videoufo"), gt_refs, k)
            dvals.append(delta)
            for fk in FEATURE_KEYS:
                a, b = fm.get(fk), fv.get(fk)
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    diffs[fk].append(float(b) - float(a))
                else:
                    diffs[fk].append(float("nan"))
            for fk in final_keys:
                pm = corpus["runs"][("msrvtt_orig", k)]["pred_by_id"].get(key) or ""
                pv = corpus["runs"][("videoufo_full", k)]["pred_by_id"].get(key) or ""
                am = final_caption_features(pm, gt_refs, build_condition(corpus, key, "msrvtt"), k)
                av = final_caption_features(pv, gt_refs, build_condition(corpus, key, "videoufo"), k)
                fdiffs[fk].append(float(av[fk]) - float(am[fk]))
        corr_out[f"k{k}"] = {
            "n_pairs": len(dvals),
            "feature_difference_vs_delta_cider": {
                fk: {"pearson": pearson(diffs[fk], dvals), "spearman": spearman(diffs[fk], dvals)} for fk in FEATURE_KEYS
            },
            "generated_difference_vs_delta_cider": {
                fk: {"pearson": pearson(fdiffs[fk], dvals), "spearman": spearman(fdiffs[fk], dvals)} for fk in final_keys
            },
        }
    stats_out["cross_database"] = corr_out

    # Aggregate CIDEr by k (existing verified metrics only)
    agg = {"msrvtt": {}, "videoufo": {}}
    for db, label in (("msrvtt_orig", "msrvtt"), ("videoufo_full", "videoufo")):
        for k in K_VALUES:
            agg[label][f"k{k}"] = corpus["runs"][(db, k)]["aggregate"]
    stats_out["aggregate_test2690_verified_metrics"] = agg

    # Delta distribution
    ds = [delta5_by[x] for x in keys if x in delta5_by]
    stats_out["delta_cider_k5"] = {
        **summ(ds),
        "n_negative": sum(1 for d in ds if d < 0),
        "n_zero": sum(1 for d in ds if d == 0),
        "n_positive": sum(1 for d in ds if d > 0),
        "n_abs_gt_0_1": sum(1 for d in ds if abs(d) > 0.1),
        "n_abs_gt_0_5": sum(1 for d in ds if abs(d) > 0.5),
    }
    ds7 = [delta7_by[x] for x in keys if x in delta7_by]
    stats_out["delta_cider_k7"] = {
        **summ(ds7),
        "n_negative": sum(1 for d in ds7 if d < 0),
        "n_zero": sum(1 for d in ds7 if d == 0),
        "n_positive": sum(1 for d in ds7 if d > 0),
    }
    return stats_out


# ---------------------------------------------------------------------------
# Keyframes
# ---------------------------------------------------------------------------

def extract_keyframes(video: Path, out_dir: Path, vid: str) -> list[dict[str, Any]]:
    try:
        import av
        from PIL import Image
    except Exception as exc:  # pragma: no cover
        return [{"error": f"av/PIL unavailable: {type(exc).__name__}: {exc}"}]
    if not video.exists():
        return [{"error": "video_missing", "path": str(video)}]
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        container = av.open(str(video))
        stream = container.streams.video[0]
        v_width, v_height = stream.width, stream.height
        v_fps = float(stream.average_rate) if stream.average_rate else None
        duration = float(stream.duration * stream.time_base) if stream.duration else None
        # Sequential decode + index sampling.  Seeking to a timestamp lands on the nearest
        # keyframe, which for these short clips produces identical repeated frames.
        targets = [0.10, 0.35, 0.60, 0.85]
        if duration and v_fps:
            max_idx = max(int(t * duration * v_fps) for t in targets)
            target_idx = sorted({int(t * duration * v_fps) for t in targets})
        else:
            max_idx = 10_000
            target_idx = []
        selected: list[tuple[int, Any]] = []
        if target_idx:
            ti = 0
            for idx, frame in enumerate(container.decode(stream)):
                if ti < len(target_idx) and idx >= target_idx[ti]:
                    selected.append((idx, frame))
                    ti += 1
                if idx > max_idx:
                    break
        else:
            frames = []
            for idx, frame in enumerate(container.decode(stream)):
                frames.append(frame)
                if idx >= 90:
                    break
            if frames:
                target_idx = sorted({int(i * (len(frames) - 1) / 3) for i in range(4)})
                selected = [(i, frames[i]) for i in target_idx]
        container.close()
        out = []
        for idx, frame in selected:
            frac = round(idx / max(1.0, (duration * v_fps if duration and v_fps else idx + 1)), 4)
            p = out_dir / f"{vid}_f{idx:04d}.jpg"
            Image.fromarray(frame.to_ndarray(format="rgb24")).save(p, quality=88)
            out.append({"frame_index": idx, "t_frac": frac, "path": str(p), "sha256": sha256(p),
                        "width": frame.width, "height": frame.height})
        meta = {"video": str(video), "duration_sec": round(duration, 3) if duration else None,
                "width": v_width, "height": v_height, "fps": v_fps,
                "keyframes": out}
        return [meta]
    except Exception as exc:
        return [{"error": f"{type(exc).__name__}: {exc}", "path": str(video)}]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RT / "live_status/retrieval_case_analysis"))
    ap.add_argument("--skip-stats", action="store_true")
    ap.add_argument("--skip-keyframes", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    corpus = load_corpus()
    common = sorted(set(corpus["test2690"]) & set(corpus["runs"][("msrvtt_orig", 5)]["per_sample_cider"]) &
                    set(corpus["runs"][("videoufo_full", 5)]["per_sample_cider"]) &
                    set(corpus["msrvtt_raw"]) & set(corpus["vufo_raw"]))
    delta5 = {
        key: float(corpus["runs"][("videoufo_full", 5)]["per_sample_cider"][key]) - float(corpus["runs"][("msrvtt_orig", 5)]["per_sample_cider"][key])
        for key in common
    }
    sel = select_cases(common, delta5)
    groups = {
        "worse_than_msrvtt": sel["worse_than_msrvtt"],
        "better_than_msrvtt": sel["better_than_msrvtt"],
        "close": sel["close"],
        "random_seed_sample": sel["random_seed_sample"],
    }
    cases = []
    for group, keys in groups.items():
        for key in keys:
            cases.append(build_case(corpus, key, group))
    cases.sort(key=lambda c: (c["group"], c["sample_cider"].get("delta_k5", 0.0), c["video_id"]))

    # Representative set: 3 worst-delta from worse, 3 best-delta from better, 2 closest.
    rep: list[dict[str, Any]] = []
    for group, n in (("worse_than_msrvtt", 3), ("better_than_msrvtt", 3), ("close", 2)):
        subset = [c for c in cases if c["group"] == group]
        if group == "worse_than_msrvtt":
            subset.sort(key=lambda c: (c["sample_cider"]["delta_k5"], c["video_id"]))
        elif group == "better_than_msrvtt":
            subset.sort(key=lambda c: (-c["sample_cider"]["delta_k5"], c["video_id"]))
        else:
            subset.sort(key=lambda c: (abs(c["sample_cider"]["delta_k5"]), c["video_id"]))
        rep.extend(subset[:n])
    rep_ids = {c["video_id"] for c in rep}
    for c in cases:
        c["is_representative"] = c["video_id"] in rep_ids

    if not args.skip_keyframes:
        import shutil

        kf_dir = out / "keyframes"
        if kf_dir.exists():
            shutil.rmtree(kf_dir)
        # Every case carries representative keyframes; the 8 report cases are a subset.
        for c in cases:
            c["video_probe"] = extract_keyframes(Path(c["query_video_local_path"]), kf_dir, c["video_id"])
    else:
        for c in cases:
            c["video_probe"] = []

    # Sampling protocol
    protocol = {
        "schema": SCHEMA + ".sampling_protocol",
        "generated_utc": utc_now(),
        "sample_universe": "MSR-VTT test2690 (dev300 overlap excluded; manifests/msrvtt_untouched2690.tsv minus dev300_queries.txt)",
        "n_universe": len(common),
        "criterion": "delta_cider_k5 = per_sample_CIDEr(VideoUFO FULL k=5) - per_sample_CIDEr(MSR-VTT orig k=5), same query video, same model checkpoint, same original-paper reranking, same k",
        "grouping_rule": {
            "worse_than_msrvtt": "lowest 10 delta_cider_k5 values (all strictly negative); not hand-picked",
            "better_than_msrvtt": "highest 10 delta_cider_k5 values (all strictly positive); not hand-picked",
            "close": "10 smallest |delta_cider_k5| among samples not already selected",
            "random_seed_sample": "uniform random.sample(seed=20261211) of 10 from the remaining samples not already selected",
            "disjointness": "all 40 cases are unique; later groups exclude earlier selections",
        },
        "actual_thresholds": {
            "worse_max_delta": sel["worse_threshold_delta_max"],
            "better_min_delta": sel["better_threshold_delta_min"],
            "close_max_abs_delta": sel["close_abs_delta_max"],
        },
        "delta_percentiles": sel["delta_percentiles"],
        "random_seed": SEED,
        "representative_selection": {
            "rule": "3 with most negative delta (worse group), 3 with most positive delta (better group), 2 with smallest |delta| (close group); deterministic ties by video_id",
            "n": len(rep),
            "video_ids": sorted(rep_ids),
            "warning": "Representative cases are for exposition only; their frequency must NOT be interpreted as the population prevalence.",
        },
        "k_values": list(K_VALUES),
        "primary_k": 5,
        "secondary_k": 7,
        "source_assets": {
            "msrvtt_raw_top20": corpus["a"]["msrvtt_raw_top20_sim"],
            "msrvtt_reranked": corpus["a"]["msrvtt_reranked_rouge"],
            "videoufo_raw_top20": str(RT / "assets/retrieval/chain_a_full_top20.json"),
            "videoufo_reranked": str(RT / "assets/reranked/chain_a_full_original.json"),
            "p0_runs": [str(corpus["runs"][(db, k)]["dir"]) for db in ("msrvtt_orig", "videoufo_full") for k in K_VALUES],
            "ground_truth": corpus["a"]["msrvtt_test_videodatainfo"],
        },
    }

    stats_out = {} if args.skip_stats else compute_corpus_stats(corpus, common)
    if not args.skip_stats:
        stats_out["extra_secondary_stats"] = compute_extra_stats(corpus, common)
    stats_out["schema"] = SCHEMA + ".distribution_stats"
    stats_out["generated_utc"] = utc_now()
    stats_out["definitions"] = {
        "content_words": "lowercased [A-Za-z0-9']+ tokens minus a fixed English stopword list (uarcap_qfes.qfes_filter.STOPWORDS plus a small list); lexical proxy ONLY",
        "gt_word_recall": "|content(union of top-k evidence) ∩ content(union of 5 GT captions)| / |content(GT union)|",
        "gt_word_precision": "|intersection| / |content(evidence union)|",
        "gt_rougeL_max": "max over 5 GT references of ROUGE-L(joined top-k evidence, reference) using the project's pycocoevalcap scorer (beta=1.2)",
        "near_duplicate": "pairwise content-word Jaccard >= 0.85 between two evidence captions",
        "raw_vs_rerank_overlap": "size of the intersection between raw-similarity Top-k and rerank Top-k",
        "similarity_scale_warning": "MSR-VTT author similarities are on a ~x100 cosine scale; VideoUFO similarities are 0-1 cosine. Raw magnitudes are NOT cross-comparable; only ranks/within-database differences are used.",
        "cider_source": "existing verified METRICS_SPLITS.json per_sample_cider (official pycocoevalcap); no re-inference and no re-scoring was performed",
    }

    (out / "ALL_CASES.json").write_text(json.dumps({"schema": SCHEMA + ".all_cases", "generated_utc": utc_now(), "n_cases": len(cases), "cases": cases}, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(out / "ALL_CASES.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "group", "is_representative", "video_path", "gt_captions_joined",
                    "msrvtt_k5_top1", "videoufo_k5_top1", "msrvtt_k5_final", "videoufo_k5_final",
                    "cider_msrvtt_k5", "cider_videoufo_k5", "delta_k5",
                    "cider_msrvtt_k7", "cider_videoufo_k7", "delta_k7",
                    "msrvtt_k5_gt_word_recall", "videoufo_k5_gt_word_recall",
                    "msrvtt_k5_near_dup_rate", "videoufo_k5_near_dup_rate"])
        for c in cases:
            w.writerow([
                c["video_id"], c["group"], c["is_representative"], c["query_video_local_path"],
                " || ".join(c["official_gt_captions"]),
                c["retrieval"]["msrvtt"]["top_k"]["k5"][0], c["retrieval"]["videoufo"]["top_k"]["k5"][0],
                c["final_generated_captions"]["msrvtt_k5"], c["final_generated_captions"]["videoufo_k5"],
                c["sample_cider"].get("msrvtt_k5"), c["sample_cider"].get("videoufo_k5"), c["sample_cider"].get("delta_k5"),
                c["sample_cider"].get("msrvtt_k7"), c["sample_cider"].get("videoufo_k7"), c["sample_cider"].get("delta_k7"),
                c["evidence_features"]["msrvtt"]["k5"]["gt_word_recall"], c["evidence_features"]["videoufo"]["k5"]["gt_word_recall"],
                c["evidence_features"]["msrvtt"]["k5"]["near_duplicate_pair_rate"], c["evidence_features"]["videoufo"]["k5"]["near_duplicate_pair_rate"],
            ])
    (out / "SAMPLING_PROTOCOL.json").write_text(json.dumps(protocol, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "RETRIEVAL_DISTRIBUTION_STATS.json").write_text(json.dumps(stats_out, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "selected_cases_digest.json").write_text(json.dumps({
        "generated_utc": utc_now(),
        "representative_ids": sorted(rep_ids),
        "cases": [
            {
                "video_id": c["video_id"], "group": c["group"],
                "delta_k5": c["sample_cider"].get("delta_k5"), "delta_k7": c["sample_cider"].get("delta_k7"),
                "cider_msrvtt_k5": c["sample_cider"].get("msrvtt_k5"), "cider_videoufo_k5": c["sample_cider"].get("videoufo_k5"),
                "gt": c["official_gt_captions"],
                "msrvtt_top5": c["retrieval"]["msrvtt"]["top_k"]["k5"],
                "videoufo_top5": c["retrieval"]["videoufo"]["top_k"]["k5"],
                "msrvtt_k7": c["retrieval"]["msrvtt"]["top_k"]["k7"],
                "videoufo_k7": c["retrieval"]["videoufo"]["top_k"]["k7"],
                "final": c["final_generated_captions"],
                "features": {db: c["evidence_features"][db]["k5"] for db in ("msrvtt", "videoufo")},
                "video_probe": c.get("video_probe"),
            } for c in cases
        ],
    }, indent=1, ensure_ascii=False), encoding="utf-8")

    # Manifest of computed artefacts (reports added later by finalize step)
    arts = []
    for name in ("ALL_CASES.json", "ALL_CASES.csv", "SAMPLING_PROTOCOL.json", "RETRIEVAL_DISTRIBUTION_STATS.json", "selected_cases_digest.json"):
        p = out / name
        arts.append({"path": str(p), "size": p.stat().st_size, "sha256": sha256(p)})
    kf = sorted((out / "keyframes").glob("*.jpg")) if (out / "keyframes").exists() else []
    for p in kf:
        arts.append({"path": str(p), "size": p.stat().st_size, "sha256": sha256(p)})
    (out / "EVIDENCE_MANIFEST.json").write_text(json.dumps({
        "schema": SCHEMA + ".evidence_manifest", "generated_utc": utc_now(),
        "analysis_script": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
        "source_inputs": {
            "msrvtt_raw_top20": {"path": corpus["a"]["msrvtt_raw_top20_sim"], "sha256": sha256(Path(corpus["a"]["msrvtt_raw_top20_sim"]))},
            "msrvtt_reranked": {"path": corpus["a"]["msrvtt_reranked_rouge"], "sha256": sha256(Path(corpus["a"]["msrvtt_reranked_rouge"]))},
            "videoufo_raw_top20": {"path": str(RT / "assets/retrieval/chain_a_full_top20.json"), "sha256": sha256(RT / "assets/retrieval/chain_a_full_top20.json")},
            "videoufo_reranked": {"path": str(RT / "assets/reranked/chain_a_full_original.json"), "sha256": sha256(RT / "assets/reranked/chain_a_full_original.json")},
            "ground_truth": {"path": corpus["a"]["msrvtt_test_videodatainfo"], "sha256": sha256(Path(corpus["a"]["msrvtt_test_videodatainfo"]))},
            "runs": {f"{db}_k{k}": {
                "dir": str(corpus["runs"][(db, k)]["dir"]),
                "prediction_sha256": sha256(corpus["runs"][(db, k)]["dir"] / "generated_captions.json"),
                "metrics_sha256": sha256(corpus["runs"][(db, k)]["dir"] / "METRICS_SPLITS.json"),
                "receipt_sha256": sha256(corpus["runs"][(db, k)]["dir"] / "RUN_RECEIPT.json"),
            } for db in ("msrvtt_orig", "videoufo_full") for k in K_VALUES},
        },
        "outputs": arts,
        "gpu_work_performed": False,
        "new_human_annotation": False,
        "frozen_protocol_modified": False,
    }, indent=1, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({"ok": True, "n_cases": len(cases), "representative": sorted(rep_ids),
                      "elapsed_sec": round(time.time() - t0, 1), "out": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
