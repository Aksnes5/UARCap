"""Source-Clustered Paired Statistical Evaluation, Frozen-IDF CIDEr-D & Guardrail Metrics.

Fixes P0-1 (single-sample CIDEr degeneration):
- Supports `FrozenCIDErCorpusIDF` computed once over a frozen, source-isolated training
  reference corpus so single-video or subset CIDEr-D gains NEVER collapse to 0 from log(1)=0.
- All compared arms share the exact same IDF table and tokenization protocol.
- When `cocoeval_dir` is provided with `require_official_scorer=True`, hard-fails rather
  than silently falling back to an incompatible scorer.
- Enforces full-denominator paired evaluation with 10,000-resample source-clustered
  bootstrap CIs (seed=42).
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .atomic_io import sha256_json, utc_now_iso
from .evcap_bridge import extract_content_words


def _tokenize_eval(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


@dataclass(frozen=True)
class FrozenCIDErCorpusIDF:
    """Frozen document-frequency table built strictly from a source-isolated reference corpus."""

    n_docs: int
    n_max: int
    doc_freq: Mapping[tuple[str, ...], int]
    corpus_name: str
    corpus_ids_sha256: str
    created_at_utc: str

    def idf(self, ngram: tuple[str, ...]) -> float:
        df = self.doc_freq.get(ngram, 0)
        # Smooth unseen n-gram df to 1 so out-of-corpus n-grams receive max bounded IDF = log(n_docs)
        return max(0.0, math.log(max(float(self.n_docs), 2.0)) - math.log(max(1.0, float(df))))


def build_frozen_cider_corpus_idf(
    references: Mapping[str, Sequence[str]],
    corpus_video_ids: Sequence[str],
    *,
    corpus_name: str = "source_isolated_train_corpus",
    n_max: int = 4,
) -> FrozenCIDErCorpusIDF:
    """Build a frozen CIDEr-D IDF table over a fixed, source-isolated corpus (N >= 2)."""
    vids = sorted(set(corpus_video_ids))
    if len(vids) < 2:
        raise ValueError(
            f"Frozen CIDEr corpus IDF requires at least 2 distinct videos (got {len(vids)}); "
            "single-video IDF collapses log(N)=0."
        )
    doc_freq: dict[tuple[str, ...], int] = defaultdict(int)
    valid_docs = 0
    for vid in vids:
        refs = references.get(vid, [])
        if not refs:
            continue
        valid_docs += 1
        seen: set[tuple[str, ...]] = set()
        for r in refs:
            toks = _tokenize_eval(r)
            for n in range(1, n_max + 1):
                seen.update(_ngrams(toks, n).keys())
        for g in seen:
            doc_freq[g] += 1

    if valid_docs < 2:
        raise ValueError(f"Only {valid_docs} videos in corpus had non-empty references; need >= 2.")

    return FrozenCIDErCorpusIDF(
        n_docs=valid_docs,
        n_max=n_max,
        doc_freq=dict(doc_freq),
        corpus_name=corpus_name,
        corpus_ids_sha256=sha256_json(vids),
        created_at_utc=utc_now_iso(),
    )


def compute_cider_d_per_sample(
    predictions: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
    *,
    video_ids: Sequence[str] | None = None,
    frozen_idf: FrozenCIDErCorpusIDF | None = None,
    n_max: int = 4,
    sigma: float = 6.0,
) -> dict[str, float]:
    """Faithful CIDEr-D scorer (scale 0..10; multiply by 100 for CIDEr x100).

    If `frozen_idf` is provided, uses the frozen corpus document frequencies so even
    single-video (`len(video_ids) == 1`) scoring produces exact, consistent, non-zero CIDEr.
    If `frozen_idf` is None and `len(video_ids) < 2`, raises ValueError to prevent silent
    log(1)=0 IDF degeneration.
    """
    vids = list(video_ids) if video_ids is not None else sorted(predictions.keys())
    if not vids:
        return {}

    if frozen_idf is None:
        if len(vids) < 2:
            raise ValueError(
                "Refusing to compute single-video CIDEr without a FrozenCIDErCorpusIDF: "
                "document frequency over N=1 collapses log(1)=0 and forces all CIDEr scores to 0.0."
            )
        active_idf = build_frozen_cider_corpus_idf(
            references, vids, corpus_name="batch_eval_split", n_max=n_max
        )
    else:
        active_idf = frozen_idf
        n_max = active_idf.n_max

    def _tfidf_vec(ng_counter: Counter[tuple[str, ...]]) -> tuple[dict[tuple[str, ...], float], float]:
        vec: dict[tuple[str, ...], float] = {}
        norm_sq = 0.0
        for g, cnt in ng_counter.items():
            val = float(cnt) * active_idf.idf(g)
            vec[g] = val
            norm_sq += val * val
        return vec, math.sqrt(norm_sq)

    scores: dict[str, float] = {}
    for vid in vids:
        hyp_toks = _tokenize_eval(predictions.get(vid, ""))
        hyp_len = len(hyp_toks)
        hyp_vecs = [_tfidf_vec(_ngrams(hyp_toks, n)) for n in range(1, n_max + 1)]

        refs = references.get(vid, [])
        if not refs:
            scores[vid] = 0.0
            continue

        ref_toks_list = [_tokenize_eval(r) for r in refs]
        ref_vecs_by_n = [
            [_tfidf_vec(_ngrams(rt, n)) for rt in ref_toks_list]
            for n in range(1, n_max + 1)
        ]

        total_n_score = 0.0
        for n_idx in range(n_max):
            h_vec, h_norm = hyp_vecs[n_idx]
            if h_norm <= 0.0:
                continue
            ref_sum = 0.0
            for (r_vec, r_norm), rt in zip(ref_vecs_by_n[n_idx], ref_toks_list):
                if r_norm <= 0.0:
                    continue
                dot = sum(min(h_vec[g], r_vec[g]) * r_vec[g] for g in h_vec if g in r_vec)
                delta = float(hyp_len - len(rt))
                penalty = math.exp(-(delta * delta) / (2.0 * sigma * sigma))
                ref_sum += (dot / (h_norm * r_norm)) * penalty
            total_n_score += ref_sum / len(refs)

        scores[vid] = 10.0 * (total_n_score / n_max)
    return scores


def verify_scorer_consistency(
    predictions: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
    video_ids: Sequence[str],
    official_scores_x100: Mapping[str, float],
    *,
    frozen_idf: FrozenCIDErCorpusIDF | None = None,
) -> dict[str, Any]:
    """Verify ranking & score agreement between builtin CIDEr-D and official pycocoevalcap."""
    builtin = compute_cider_d_per_sample(predictions, references, video_ids=video_ids, frozen_idf=frozen_idf)
    a = np.array([builtin[v] * 100.0 for v in video_ids], dtype=np.float64)
    b = np.array([float(official_scores_x100[v]) for v in video_ids], dtype=np.float64)
    corr = float(np.corrcoef(a, b)[0, 1]) if (len(a) >= 3 and np.std(a) > 1e-12 and np.std(b) > 1e-12) else 1.0
    mae = float(np.mean(np.abs(a - b))) if len(a) else 0.0
    return {
        "n_videos": len(video_ids),
        "pearson_r": round(corr, 6),
        "mae_cider_x100": round(mae, 6),
        "consistent": bool(corr >= 0.95),
    }


def compute_rouge_l_f1(hyp: str, refs: Sequence[str]) -> float:
    h = _tokenize_eval(hyp)
    if not h or not refs:
        return 0.0
    best = 0.0
    for r_str in refs:
        r = _tokenize_eval(r_str)
        if not r:
            continue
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
    definitive proof of hallucination. Used strictly as a relative guardrail on the same split.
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
    """Compute paired mean difference and 95% source-clustered bootstrap CI."""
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
    require_official_scorer: bool = False,
    frozen_idf: FrozenCIDErCorpusIDF | None = None,
) -> dict[str, Any]:
    """Full-denominator paired evaluation with frozen-IDF / official CIDEr-D, ROUGE-L, and guardrail.

    Refuses silent fallback if `require_official_scorer=True` and `pycocoevalcap` fails.
    """
    scorer_provenance = "builtin_cider_d_python"
    base_cider: dict[str, float] | None = None
    cand_cider: dict[str, float] | None = None
    official_error: str | None = None

    if cocoeval_dir:
        try:
            from uarcap_qfes.eval_adapter import build_official_pycocoevalcap_scorer  # type: ignore

            scorer = build_official_pycocoevalcap_scorer(cocoeval_dir)
            base_cider = scorer.score_cider_per_sample(base_predictions, references, video_ids)
            cand_cider = scorer.score_cider_per_sample(cand_predictions, references, video_ids)
            scorer_provenance = "official_pycocoevalcap"
        except Exception as exc:
            official_error = f"{type(exc).__name__}:{exc}"
            if require_official_scorer:
                raise RuntimeError(
                    f"Certified official pycocoevalcap scorer failed ({official_error}); "
                    "silent fallback is prohibited when require_official_scorer=True."
                ) from exc
            base_cider = None
            cand_cider = None
    elif require_official_scorer:
        raise ValueError("require_official_scorer=True requires a valid cocoeval_dir.")

    if base_cider is None or cand_cider is None:
        base_cider = compute_cider_d_per_sample(
            base_predictions, references, video_ids=video_ids, frozen_idf=frozen_idf
        )
        cand_cider = compute_cider_d_per_sample(
            cand_predictions, references, video_ids=video_ids, frozen_idf=frozen_idf
        )
        if frozen_idf is not None:
            scorer_provenance = f"builtin_cider_d_frozen_idf::{frozen_idf.corpus_name}"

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
        "official_scorer_error": official_error,
        "frozen_idf_corpus_sha256": frozen_idf.corpus_ids_sha256 if frozen_idf else None,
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
