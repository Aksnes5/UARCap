"""CPU Evidence & Output Diagnostics (Section 12).

Computes all required evidence-input and generated-output diagnostics strictly on CPU
without any human annotation or LLM-judge factual scoring:
- Top-k overlap rate across rankings
- Retrieval similarity & text quality score distributions
- Within-pack Jaccard & TF-IDF cosine redundancy
- Local span retention ratio & actual token length
- Generated caption length, vocabulary richness, and surface lexical adoption
- Invalid or empty input rate
- Per-sample CIDEr improved / declined / unchanged turnover
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

from .fine_grained_filter import STOPWORDS, default_word_token_count


def _word_tokens(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z0-9']+", text)]


def _content_tokens(text: str) -> list[str]:
    return [w for w in _word_tokens(text) if w not in STOPWORDS and len(w) > 1]


def pairwise_jaccard_mean(captions: Sequence[str]) -> float:
    """Mean pairwise content-word Jaccard similarity across all pairs (i < j) in a retrieved pack."""
    sets = [set(_content_tokens(c)) for c in captions]
    n = len(sets)
    if n < 2:
        return 0.0
    vals: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            union = sets[i] | sets[j]
            vals.append(len(sets[i] & sets[j]) / float(len(union)) if union else 0.0)
    return float(np.mean(vals))


def pairwise_tfidf_cosine_mean(captions: Sequence[str]) -> float:
    """Mean pairwise unigram+bigram TF-IDF cosine similarity within a retrieved pack."""
    n = len(captions)
    if n < 2:
        return 0.0
    docs_feats: list[Counter[str]] = []
    df: Counter[str] = Counter()
    for cap in captions:
        toks = _content_tokens(cap)
        feats = list(toks) + [f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1)]
        cnt = Counter(feats)
        docs_feats.append(cnt)
        for f in cnt:
            df[f] += 1
    idf = {f: math.log((n + 1.0) / (c + 1.0)) + 1.0 for f, c in df.items()}

    vecs: list[dict[str, float]] = []
    norms: list[float] = []
    for cnt in docs_feats:
        v = {f: (1.0 + math.log(tf)) * idf[f] for f, tf in cnt.items()}
        norm = math.sqrt(sum(x * x for x in v.values()))
        vecs.append(v)
        norms.append(norm)

    sims: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            if norms[i] < 1e-12 or norms[j] < 1e-12:
                sims.append(0.0)
                continue
            dot = sum(val * vecs[j].get(f, 0.0) for f, val in vecs[i].items())
            sims.append(dot / (norms[i] * norms[j]))
    return float(np.mean(sims))


def compute_ranking_topk_overlap(
    ext_a: Mapping[str, Sequence[Any]],
    ext_b: Mapping[str, Sequence[Any]],
    k: int,
) -> dict[str, Any]:
    """Compute exact Top-k caption set overlap and position-wise agreement between two rankings."""
    keys = sorted(set(ext_a) & set(ext_b))
    if not keys:
        return {"n_queries": 0, "mean_set_overlap_frac": 0.0, "mean_rank_exact_frac": 0.0}
    set_overlaps: list[float] = []
    rank_matches: list[float] = []
    for q in keys:
        ca = [str(x).strip().lower() for x in ext_a[q][0][:k]]
        cb = [str(x).strip().lower() for x in ext_b[q][0][:k]]
        denom = max(1, min(k, len(ca), len(cb)))
        set_overlaps.append(len(set(ca) & set(cb)) / float(denom))
        rank_matches.append(sum(1 for x, y in zip(ca, cb) if x == y) / float(denom))
    return {
        "n_queries": len(keys),
        "k": k,
        "mean_set_overlap_frac": round(float(np.mean(set_overlaps)), 6),
        "mean_rank_exact_frac": round(float(np.mean(rank_matches)), 6),
    }


def diagnose_input_evidence_pack(
    ext_payload: Mapping[str, Sequence[Any]],
    k: int,
    token_count_fn: Any = default_word_token_count,
    filter_traces: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute full input evidence diagnostics for one ext_path JSON at budget k."""
    keys = sorted(ext_payload.keys())
    sims: list[float] = []
    jaccards: list[float] = []
    tfidfs: list[float] = []
    tok_lens: list[int] = []
    cap_counts: list[int] = []
    invalid_inputs = 0

    for q in keys:
        entry = ext_payload[q]
        caps = [str(c).strip() for c in entry[0][:k]]
        scores = [float(s) for s in entry[1][: len(caps)]] if len(entry) >= 2 else []
        valid_caps = [c for c in caps if c]
        if not valid_caps:
            invalid_inputs += 1
        cap_counts.append(len(valid_caps))
        tok_lens.append(sum(token_count_fn(c) for c in valid_caps))
        if scores:
            sims.append(float(np.mean(scores)))
        jaccards.append(pairwise_jaccard_mean(valid_caps))
        tfidfs.append(pairwise_tfidf_cosine_mean(valid_caps))

    res: dict[str, Any] = {
        "n_queries": len(keys),
        "k": k,
        "invalid_or_empty_input_rate": round(invalid_inputs / max(1, len(keys)), 6),
        "mean_captions_delivered": round(float(np.mean(cap_counts)) if cap_counts else 0.0, 4),
        "mean_total_tokens": round(float(np.mean(tok_lens)) if tok_lens else 0.0, 3),
        "std_total_tokens": round(float(np.std(tok_lens)) if tok_lens else 0.0, 3),
        "mean_score_or_quality": round(float(np.mean(sims)) if sims else 0.0, 6),
        "mean_pack_jaccard": round(float(np.mean(jaccards)) if jaccards else 0.0, 6),
        "mean_pack_tfidf_cosine": round(float(np.mean(tfidfs)) if tfidfs else 0.0, 6),
    }
    if filter_traces is not None:
        rets = [float(tr.get("actual_retention_ratio", 1.0)) for tr in filter_traces]
        res["mean_local_retention_ratio"] = round(float(np.mean(rets)) if rets else 1.0, 6)
    return res


def diagnose_generated_outputs_and_lexical_adoption(
    preds_target: Mapping[str, str],
    ext_payload: Mapping[str, Sequence[Any]],
    k: int,
    preds_baseline: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compute generated caption length, vocabulary statistics, and surface lexical adoption."""
    keys = sorted(set(preds_target) & set(ext_payload))
    lengths: list[int] = []
    vocab: Counter[str] = Counter()
    adoption_rates: list[float] = []
    novel_adoption_rates: list[float] = []
    changed_vs_base = 0

    for q in keys:
        pred = str(preds_target[q]).strip()
        toks = _word_tokens(pred)
        ctoks = set(_content_tokens(pred))
        lengths.append(len(toks))
        vocab.update(ctoks)

        pack_caps = [str(c) for c in ext_payload[q][0][:k]]
        pack_vocab: set[str] = set()
        for c in pack_caps:
            pack_vocab.update(_content_tokens(c))

        if ctoks:
            adoption_rates.append(len(ctoks & pack_vocab) / float(len(ctoks)))
        else:
            adoption_rates.append(0.0)

        if preds_baseline is not None and q in preds_baseline:
            base_pred = str(preds_baseline[q]).strip()
            if pred != base_pred:
                changed_vs_base += 1
            base_ctoks = set(_content_tokens(base_pred))
            novel_words = ctoks - base_ctoks
            if novel_words:
                novel_adoption_rates.append(len(novel_words & pack_vocab) / float(len(novel_words)))

    return {
        "n_queries": len(keys),
        "mean_pred_word_length": round(float(np.mean(lengths)) if lengths else 0.0, 4),
        "unique_content_vocab_size": len(vocab),
        "mean_surface_lexical_overlap_with_pack": round(float(np.mean(adoption_rates)) if adoption_rates else 0.0, 6),
        "mean_novel_word_adoption_from_pack": round(float(np.mean(novel_adoption_rates)) if novel_adoption_rates else 0.0, 6),
        "pct_captions_changed_vs_baseline": round(100.0 * changed_vs_base / max(1, len(keys)), 3)
        if preds_baseline is not None
        else None,
        "disclaimer": "Surface lexical adoption is a descriptive behavioral proxy, NOT factual hallucination or correctness.",
    }
