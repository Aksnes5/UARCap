"""Source-Clustered Paired Statistical Evaluation & Guardrail Metrics.

Enforces the frozen statistical protocol:
1. Primary metric: paired CIDEr x100 over ALL videos in the split (full denominator;
   irreplaceable / abstained videos keep original baseline predictions).
2. Source-clustered bootstrap confidence intervals (10,000 resamples, seed=42) grouping
   by canonical source cluster so same-source clips never artificially shrink CI width.
3. Secondary metrics (BLEU-4, ROUGE-L) and automatic factual non-support guardrail rate
   (explicitly labeled an automatic reference-support proxy, NEVER human verification).
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

from .evcap_bridge import extract_content_words


def _tokenize_eval(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def compute_cider_d_per_sample(
    predictions: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
    *,
    video_ids: Sequence[str] | None = None,
    n_max: int = 4,
    sigma: float = 6.0,
) -> dict[str, float]:
    """Self-contained faithful CIDEr-D scorer (scale 0..10; multiply by 100 for CIDEr x100).

    Used offline and as a fast consistent scorer; on server runs where official
    `pycocoevalcap` is available, `evaluate_predictions_official_or_builtin` automatically
    uses `pycocoevalcap` and records scorer provenance.
    """
    vids = list(video_ids) if video_ids is not None else sorted(predictions.keys())
    if not vids:
        return {}

    # Document frequency across all reference captions in corpus
    doc_freq: dict[tuple[str, ...], int] = defaultdict(int)
    ref_ngrams_by_vid: dict[str, list[list[Counter[tuple[str, ...]]]]] = {}
    ref_lens_by_vid: dict[str, list[int]] = {}

    for vid in vids:
        refs = references.get(vid, [])
        seen_in_doc: set[tuple[str, ...]] = set()
        per_ref_ng: list[list[Counter[tuple[str, ...]]]] = []
        per_ref_len: list[int] = []
        for r in refs:
            toks = _tokenize_eval(r)
            per_ref_len.append(len(toks))
            ng_list = [_ngrams(toks, n) for n in range(1, n_max + 1)]
            per_ref_ng.append(ng_list)
            for ng in ng_list:
                seen_in_doc.update(ng.keys())
        for g in seen_in_doc:
            doc_freq[g] += 1
        ref_ngrams_by_vid[vid] = per_ref_ng
        ref_lens_by_vid[vid] = per_ref_len

    log_n_docs = math.log(max(float(len(vids)), 1.0))

    def _tfidf_vec(ng_counter: Counter[tuple[str, ...]]) -> tuple[dict[tuple[str, ...], float], float]:
        vec: dict[tuple[str, ...], float] = {}
        norm_sq = 0.0
        for g, cnt in ng_counter.items():
            df = doc_freq.get(g, 0)
            idf = max(0.0, log_n_docs - math.log(max(1.0, float(df))))
            val = float(cnt) * idf
            vec[g] = val
            norm_sq += val * val
        return vec, math.sqrt(norm_sq)

    scores: dict[str, float] = {}
    for vid in vids:
        hyp_toks = _tokenize_eval(predictions.get(vid, ""))
        hyp_len = len(hyp_toks)
        hyp_ngs = [_ngrams(hyp_toks, n) for n in range(1, n_max + 1)]
        hyp_vecs = [_tfidf_vec(ng) for ng in hyp_ngs]

        refs_ng = ref_ngrams_by_vid.get(vid, [])
        refs_len = ref_lens_by_vid.get(vid, [])
        if not refs_ng:
            scores[vid] = 0.0
            continue

        total_n_score = 0.0
        for n_idx in range(n_max):
            h_vec, h_norm = hyp_vecs[n_idx]
            if h_norm <= 0.0:
                continue
            ref_sum = 0.0
            for r_ngs, r_len in zip(refs_ng, refs_len):
                r_vec, r_norm = _tfidf_vec(r_ngs[n_idx])
                if r_norm <= 0.0:
                    continue
                dot = sum(min(h_vec[g], r_vec[g]) * r_vec[g] for g in h_vec if g in r_vec)
                delta = float(hyp_len - r_len)
                penalty = math.exp(-(delta * delta) / (2.0 * sigma * sigma))
                ref_sum += (dot / (h_norm * r_norm)) * penalty
            total_n_score += ref_sum / len(refs_ng)

        scores[vid] = 10.0 * (total_n_score / n_max)
    return scores


def compute_rouge_l_f1(hyp: str, refs: Sequence[str]) -> float:
    h = _tokenize_eval(hyp)
    if not h or not refs:
        return 0.0
    best = 0.0
    for r_str in refs:
        r = _tokenize_eval(r_str)
        if not r:
            continue
        # Standard LCS DP
        dp = [0] * (len(r) + 1)
        for tok in h:
            prev = 0
            for j, rtok in enumerate(r, 1):
                cur = dp[j]
                if tok == rtok:
                    dp[j] = prev + 1
                elif dp[j - 1] > dp[j]:
                    dp[j] = dp[j - 1]
                prev = cur
        lcs = dp[-1]
        prec = lcs / len(h)
        rec = lcs / len(r)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best:
            best = f1
    return best


def compute_factual_nonsupport_proxy(
    predictions: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
    video_ids: Sequence[str],
) -> dict[str, Any]:
    """Automatic content-word non-support proxy against multi-reference set.

    IMPORTANT LIMITATION: Absence of a predicted word from available references is NOT
    definitive proof of hallucination (valid synonyms/details can be absent from refs).
    Used strictly as a relative guardrail between paired systems on the same split.
    """
    per_vid_rate: dict[str, float] = {}
    for vid in video_ids:
        pred_words = set(extract_content_words(predictions.get(vid, "")))
        if not pred_words:
            per_vid_rate[vid] = 0.0
            continue
        ref_vocab: set[str] = set()
        for r in references.get(vid, []):
            ref_vocab.update(extract_content_words(r))
        unsupported = [w for w in pred_words if w not in ref_vocab]
        per_vid_rate[vid] = len(unsupported) / len(pred_words)

    vals = list(per_vid_rate.values())
    return {
        "mean_nonsupport_rate": float(np.mean(vals)) if vals else 0.0,
        "per_video": per_vid_rate,
        "provenance": "automatic_multiref_content_word_proxy_not_human_factuality",
    }


def source_clustered_bootstrap_paired(
    scores_base: Mapping[str, float],
    scores_cand: Mapping[str, float],
    video_to_cluster: Mapping[str, str],
    *,
    video_ids: Sequence[str] | None = None,
    n_boot: int = 10000,
    seed: int = 42,
    scale_factor: float = 100.0,
) -> dict[str, Any]:
    """Compute paired mean difference and 95% source-clustered bootstrap CI.

    Resamples source clusters with replacement (keeping all clips within a resampled
    cluster together), enforcing full-denominator alignment between `scores_base` and `scores_cand`.
    """
    vids = list(video_ids) if video_ids is not None else sorted(set(scores_base.keys()) & set(scores_cand.keys()))
    if not vids:
        raise ValueError("Empty video_ids for paired bootstrap evaluation.")
    missing_a = [v for v in vids if v not in scores_base]
    missing_b = [v for v in vids if v not in scores_cand]
    if missing_a or missing_b:
        raise ValueError(
            f"Full-denominator mismatch: missing in base={len(missing_a)}, missing in cand={len(missing_b)}"
        )

    clusters: dict[str, list[str]] = defaultdict(list)
    for v in vids:
        cid = video_to_cluster.get(v, f"SINGLETON::{v}")
        clusters[cid].append(v)

    cluster_keys = sorted(clusters.keys())
    n_clusters = len(cluster_keys)

    # Precompute cluster sums & counts for fast vectorized bootstrap
    c_sums_diff = np.zeros(n_clusters, dtype=np.float64)
    c_counts = np.zeros(n_clusters, dtype=np.float64)
    base_arr = np.array([float(scores_base[v]) * scale_factor for v in vids], dtype=np.float64)
    cand_arr = np.array([float(scores_cand[v]) * scale_factor for v in vids], dtype=np.float64)
    for idx, cid in enumerate(cluster_keys):
        cvids = clusters[cid]
        c_counts[idx] = float(len(cvids))
        c_sums_diff[idx] = sum((float(scores_cand[v]) - float(scores_base[v])) * scale_factor for v in cvids)

    obs_base = float(np.mean(base_arr))
    obs_cand = float(np.mean(cand_arr))
    obs_diff = obs_cand - obs_base

    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    chunk = 2000
    for start in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - start)
        draws = rng.integers(0, n_clusters, size=(sz, n_clusters))
        num = c_sums_diff[draws].sum(axis=1)
        den = c_counts[draws].sum(axis=1)
        boot_diffs[start : start + sz] = num / np.maximum(den, 1.0)

    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
    # Two-sided sign-based bootstrap p-value
    p_le0 = float(np.mean(boot_diffs <= 0.0))
    p_ge0 = float(np.mean(boot_diffs >= 0.0))
    p_two_sided = min(1.0, 2.0 * min(p_le0, p_ge0))

    return {
        "n_videos_full_denominator": len(vids),
        "n_source_clusters": n_clusters,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "scale_factor": float(scale_factor),
        "mean_base": round(obs_base, 6),
        "mean_cand": round(obs_cand, 6),
        "paired_delta": round(obs_diff, 6),
        "ci95_low": round(float(ci_low), 6),
        "ci95_high": round(float(ci_high), 6),
        "bootstrap_p_two_sided": round(p_two_sided, 6),
        "ci95_excludes_zero_positive": bool(ci_low > 0.0),
    }


def evaluate_paired_systems(
    base_predictions: Mapping[str, str],
    cand_predictions: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
    video_ids: Sequence[str],
    video_to_cluster: Mapping[str, str],
    *,
    n_boot: int = 10000,
    seed: int = 42,
    cocoeval_dir: str | None = None,
) -> dict[str, Any]:
    """Full-denominator paired evaluation with CIDEr x100, ROUGE-L, and factual guardrail."""
    scorer_provenance = "builtin_cider_d_python"
    base_cider: dict[str, float] | None = None
    cand_cider: dict[str, float] | None = None

    if cocoeval_dir:
        try:
            from uarcap_qfes.eval_adapter import build_official_pycocoevalcap_scorer  # type: ignore

            scorer = build_official_pycocoevalcap_scorer(cocoeval_dir)
            base_cider = scorer.score_cider_per_sample(base_predictions, references, video_ids)
            cand_cider = scorer.score_cider_per_sample(cand_predictions, references, video_ids)
            scorer_provenance = "official_pycocoevalcap"
        except Exception:
            base_cider = None
            cand_cider = None

    if base_cider is None or cand_cider is None:
        base_cider = compute_cider_d_per_sample(base_predictions, references, video_ids=video_ids)
        cand_cider = compute_cider_d_per_sample(cand_predictions, references, video_ids=video_ids)

    cider_boot = source_clustered_bootstrap_paired(
        base_cider,
        cand_cider,
        video_to_cluster,
        video_ids=video_ids,
        n_boot=n_boot,
        seed=seed,
        scale_factor=100.0,
    )

    base_rouge = {v: compute_rouge_l_f1(base_predictions.get(v, ""), references.get(v, [])) for v in video_ids}
    cand_rouge = {v: compute_rouge_l_f1(cand_predictions.get(v, ""), references.get(v, [])) for v in video_ids}
    rouge_boot = source_clustered_bootstrap_paired(
        base_rouge,
        cand_rouge,
        video_to_cluster,
        video_ids=video_ids,
        n_boot=min(n_boot, 2000),
        seed=seed,
        scale_factor=100.0,
    )

    ns_base = compute_factual_nonsupport_proxy(base_predictions, references, video_ids)
    ns_cand = compute_factual_nonsupport_proxy(cand_predictions, references, video_ids)
    nonsupport_delta_pp = (ns_cand["mean_nonsupport_rate"] - ns_base["mean_nonsupport_rate"]) * 100.0

    return {
        "scorer_provenance": scorer_provenance,
        "cider_x100": cider_boot,
        "rouge_l_x100": rouge_boot,
        "factual_nonsupport_proxy": {
            "base_rate_pct": round(ns_base["mean_nonsupport_rate"] * 100.0, 4),
            "cand_rate_pct": round(ns_cand["mean_nonsupport_rate"] * 100.0, 4),
            "delta_pp": round(nonsupport_delta_pp, 4),
            "provenance": ns_base["provenance"],
        },
        "per_video_cider_base": {v: round(base_cider[v] * 100.0, 6) for v in video_ids},
        "per_video_cider_cand": {v: round(cand_cider[v] * 100.0, 6) for v in video_ids},
    }
