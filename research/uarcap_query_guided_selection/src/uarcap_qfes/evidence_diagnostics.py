"""Zero-Human Evidence & Mechanism Diagnostics Suite (Section 18).

Computes all 18 mandatory quantitative diagnostic indicators without any manual annotation
or external LLM arbitration:
  1. Top-k candidate overlap (across scales / rankings)
  2. Mean query-video X-CLIP similarity
  3. Mean Original phrase-ROUGE quality score
  4. Mean pairwise sentence ROUGE-L within Top-k
  5. Mean pairwise lexical Jaccard within Top-k
  6. Mean pairwise TF-IDF cosine similarity within Top-k
  7. Caption length & vocabulary diversity (mean length, TTR, corpus vocab size)
  8. Prompt token count (mean, median, p95 per query)
  9. Noun-phrase count per retrieved caption
 10. QFES local deletion ratio
 11. QFES protected structure ratio
 12. QFES order preservation rate
 13. QFES legal deletion query coverage
 14. QFES conservative fallback caption rate
 15. Unique source video count per query
 16. Generated caption lexical adoption rate (explicitly tagged: NOT factual accuracy!)
 17. Per-sample win / loss / tie breakdown (overall & stratified by similarity / redundancy quartiles)
 18. In-domain (MSR-VTT) vs Out-of-domain (VideoUFO) style & vocabulary comparison (JS divergence, overlap, length)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .atomic_io import utc_now_iso
from .qfes_filter import STOPWORDS, default_token_count
from .relevance_consensus_control import _pairwise_jaccard, _pairwise_tfidf
from .reranking import fallback_noun_chunks_rule, rouge_l_sentence_f1_historical_d


def _content_tokens(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z0-9']+", text) if w.lower() not in STOPWORDS and len(w) > 1]


def _all_words(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z0-9']+", text)]


def _pairwise_sentence_rouge_l(caps: Sequence[str]) -> float:
    n = len(caps)
    if n < 2:
        return 0.0
    vals = [rouge_l_sentence_f1_historical_d(caps[i], caps[j]) for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(vals))


def compute_topk_overlap(
    ext_a: Mapping[str, Sequence[Any]],
    ext_b: Mapping[str, Sequence[Any]],
    k: int = 7,
) -> dict[str, Any]:
    """Diagnostic #1: Top-k candidate overlap across two databases, chains, or rankings."""
    common = sorted(set(ext_a) & set(ext_b))
    jacc, exact_cnt = [], []
    for q in common:
        sa = {str(c).strip().lower() for c in ext_a[q][0][:k]}
        sb = {str(c).strip().lower() for c in ext_b[q][0][:k]}
        u = sa | sb
        jacc.append(len(sa & sb) / float(len(u)) if u else 1.0)
        exact_cnt.append(len(sa & sb))
    return {
        "n_queries": len(common),
        "k": k,
        "mean_topk_jaccard": round(float(np.mean(jacc)) if jacc else 0.0, 6),
        "mean_topk_shared_count": round(float(np.mean(exact_cnt)) if exact_cnt else 0.0, 4),
    }


def compute_evidence_pack_diagnostics(
    ext_payload: Mapping[str, Sequence[Any]],
    k: int = 7,
    sim_lookup: Mapping[str, Sequence[float]] | None = None,
    orig_quality_lookup: Mapping[str, Sequence[float]] | None = None,
    token_count_fn: Callable[[str], int] = default_token_count,
    noun_phrase_fn: Callable[[str], list[str]] = fallback_noun_chunks_rule,
) -> dict[str, Any]:
    """Diagnostics #2-#9 and #15 for any retrieved/reranked/filtered evidence pack."""
    xclip_sims: list[float] = []
    orig_quals: list[float] = []
    pair_rouges: list[float] = []
    pair_jaccs: list[float] = []
    pair_tfidfs: list[float] = []
    cap_lens: list[int] = []
    prompt_toks: list[int] = []
    np_counts: list[int] = []
    uniq_sources: list[int] = []
    vocab: Counter[str] = Counter()
    total_words = 0

    for q in sorted(ext_payload):
        entry = ext_payload[q]
        caps = [str(c) for c in entry[0][:k]]
        scores = [float(s) for s in entry[1][:k]] if len(entry) >= 2 else []
        cids = [list(c) for c in entry[2][:k]] if len(entry) >= 3 else []

        sims = list(sim_lookup[q][:k]) if (sim_lookup and q in sim_lookup) else scores
        if sims:
            xclip_sims.append(float(np.mean(sims)))
        quals = list(orig_quality_lookup[q][:k]) if (orig_quality_lookup and q in orig_quality_lookup) else scores
        if quals:
            orig_quals.append(float(np.mean(quals)))

        pair_rouges.append(_pairwise_sentence_rouge_l(caps))
        pair_jaccs.append(_pairwise_jaccard(caps))
        pair_tfidfs.append(_pairwise_tfidf(caps))

        q_tok = 0
        for c in caps:
            tc = token_count_fn(c)
            q_tok += tc
            w = _all_words(c)
            cap_lens.append(len(w))
            total_words += len(w)
            vocab.update(w)
            np_counts.append(len(noun_phrase_fn(c)))
        prompt_toks.append(q_tok)

        srcs = {str(cid_list[0]).rsplit(".", 1)[0] for cid_list in cids if cid_list}
        uniq_sources.append(len(srcs))

    return {
        "n_queries": len(ext_payload),
        "k": k,
        "mean_xclip_similarity": round(float(np.mean(xclip_sims)) if xclip_sims else 0.0, 6),
        "mean_original_quality_score": round(float(np.mean(orig_quals)) if orig_quals else 0.0, 6),
        "mean_pairwise_sentence_rouge_l": round(float(np.mean(pair_rouges)) if pair_rouges else 0.0, 6),
        "mean_pairwise_jaccard": round(float(np.mean(pair_jaccs)) if pair_jaccs else 0.0, 6),
        "mean_pairwise_tfidf_cosine": round(float(np.mean(pair_tfidfs)) if pair_tfidfs else 0.0, 6),
        "caption_length_mean_words": round(float(np.mean(cap_lens)) if cap_lens else 0.0, 4),
        "vocab_size_unique_words": len(vocab),
        "vocab_type_token_ratio": round(len(vocab) / float(max(1, total_words)), 6),
        "prompt_token_count_mean": round(float(np.mean(prompt_toks)) if prompt_toks else 0.0, 3),
        "prompt_token_count_median": round(float(np.median(prompt_toks)) if prompt_toks else 0.0, 3),
        "prompt_token_count_p95": round(float(np.percentile(prompt_toks, 95)) if prompt_toks else 0.0, 3),
        "mean_noun_phrase_count_per_caption": round(float(np.mean(np_counts)) if np_counts else 0.0, 4),
        "mean_unique_source_videos_per_query": round(float(np.mean(uniq_sources)) if uniq_sources else 0.0, 4),
    }


def compute_qfes_trace_diagnostics(qfes_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Diagnostics #10-#14 from QFES per-query trace records."""
    if not qfes_records:
        return {"n_queries": 0}
    del_ratios: list[float] = []
    prot_ratios: list[float] = []
    order_ok = 0
    total_caps = 0
    fallback_caps = 0
    legal_cov_q = 0

    for rec in qfes_records:
        del_ratios.append(float(rec.get("actual_token_reduction_frac", 0.0)))
        if int(rec.get("n_legal_removable_spans", 0)) > 0:
            legal_cov_q += 1
        for tr in rec.get("traces", []):
            total_caps += 1
            if tr.get("conservative_fallback"):
                fallback_caps += 1
            segs = tr.get("segments", [])
            n_prot = sum(1 for s in segs if s.get("protected", True))
            prot_ratios.append(n_prot / float(max(1, len(segs))))
            seg_txts = [s["text"] for s in segs]
            kept = list(tr.get("kept_spans", []))
            p = 0
            ok = True
            for ks in kept:
                found = False
                while p < len(seg_txts):
                    if seg_txts[p] == ks:
                        p += 1
                        found = True
                        break
                    p += 1
                if not found:
                    ok = False
                    break
            if ok:
                order_ok += 1

    return {
        "n_queries": len(qfes_records),
        "qfes_local_deletion_ratio_mean": round(float(np.mean(del_ratios)), 6),
        "qfes_protected_structure_ratio_mean": round(float(np.mean(prot_ratios)) if prot_ratios else 1.0, 6),
        "qfes_order_preservation_rate": round(order_ok / float(max(1, total_caps)), 6),
        "qfes_legal_deletion_coverage": round(legal_cov_q / float(len(qfes_records)), 6),
        "qfes_conservative_fallback_rate": round(fallback_caps / float(max(1, total_caps)), 6),
    }


def compute_lexical_adoption_rate(
    generated_by_id: Mapping[str, str],
    ext_payload: Mapping[str, Sequence[Any]],
    k: int = 7,
) -> dict[str, Any]:
    """Diagnostic #16: Generated caption surface lexical adoption from retrieved evidence (NOT factuality!)."""
    common = sorted(set(generated_by_id) & set(ext_payload))
    rates: list[float] = []
    for q in common:
        gen_c = set(_content_tokens(generated_by_id[q]))
        if not gen_c:
            rates.append(0.0)
            continue
        ev_c: set[str] = set()
        for cap in ext_payload[q][0][:k]:
            ev_c.update(_content_tokens(str(cap)))
        rates.append(len(gen_c & ev_c) / float(len(gen_c)))
    return {
        "n_queries": len(common),
        "mean_surface_lexical_adoption_rate": round(float(np.mean(rates)) if rates else 0.0, 6),
        "disclaimer": "Surface content-word overlap with retrieved text measures lexical adoption ONLY, NOT factual correctness.",
    }


def compute_win_loss_tie_breakdown(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    stratify_by: Mapping[str, float] | None = None,
    eps: float = 1e-9,
) -> dict[str, Any]:
    """Diagnostic #17: Per-sample win/loss/tie breakdown (overall + optional quartile stratification)."""
    common = sorted(set(scores_a) & set(scores_b))
    diffs = {q: float(scores_a[q]) - float(scores_b[q]) for q in common}

    def _agg(qs: Sequence[str]) -> dict[str, Any]:
        w = sum(1 for q in qs if diffs[q] > eps)
        l = sum(1 for q in qs if diffs[q] < -eps)
        t = len(qs) - w - l
        return {
            "n": len(qs),
            "wins": w,
            "losses": l,
            "ties": t,
            "win_rate": round(w / float(max(1, len(qs))), 6),
            "mean_diff_x100": round(float(np.mean([diffs[q] for q in qs])) * 100.0 if qs else 0.0, 4),
        }

    out: dict[str, Any] = {"overall": _agg(common)}
    if stratify_by:
        valid = [q for q in common if q in stratify_by]
        if len(valid) >= 4:
            vals = np.asarray([float(stratify_by[q]) for q in valid], dtype=np.float64)
            qs_edges = np.quantile(vals, [0.25, 0.50, 0.75])
            bins: dict[str, list[str]] = {"Q1_lowest": [], "Q2": [], "Q3": [], "Q4_highest": []}
            for q in valid:
                v = float(stratify_by[q])
                if v <= qs_edges[0]:
                    bins["Q1_lowest"].append(q)
                elif v <= qs_edges[1]:
                    bins["Q2"].append(q)
                elif v <= qs_edges[2]:
                    bins["Q3"].append(q)
                else:
                    bins["Q4_highest"].append(q)
            out["by_quartile"] = {bk: _agg(qlist) for bk, qlist in bins.items()}
    return out


def compute_indomain_vs_outofdomain_style_comparison(
    indomain_ext: Mapping[str, Sequence[Any]],
    outofdomain_ext: Mapping[str, Sequence[Any]],
    k: int = 7,
) -> dict[str, Any]:
    """Diagnostic #18: Quantitative lexical & style shift between in-domain (MSR-VTT) and external (VideoUFO)."""
    def _corpus_profile(ext: Mapping[str, Sequence[Any]]) -> tuple[Counter[str], list[int]]:
        cnt: Counter[str] = Counter()
        lens: list[int] = []
        for q in ext:
            for c in ext[q][0][:k]:
                w = _content_tokens(str(c))
                cnt.update(w)
                lens.append(len(_all_words(str(c))))
        return cnt, lens

    c_in, l_in = _corpus_profile(indomain_ext)
    c_out, l_out = _corpus_profile(outofdomain_ext)
    v_in, v_out = set(c_in), set(c_out)
    union = v_in | v_out

    # Jensen-Shannon divergence over content-word unigram distributions
    tot_in = float(max(1, sum(c_in.values())))
    tot_out = float(max(1, sum(c_out.values())))
    js = 0.0
    for w in union:
        p = c_in[w] / tot_in
        q = c_out[w] / tot_out
        m = 0.5 * (p + q)
        if p > 0:
            js += 0.5 * p * math.log(p / m, 2)
        if q > 0:
            js += 0.5 * q * math.log(q / m, 2)

    return {
        "schema": "uarcap_v3.domain_style_comparison.v1",
        "generated_utc": utc_now_iso(),
        "indomain_mean_caption_words": round(float(np.mean(l_in)) if l_in else 0.0, 4),
        "outofdomain_mean_caption_words": round(float(np.mean(l_out)) if l_out else 0.0, 4),
        "caption_length_ratio_out_over_in": round((float(np.mean(l_out)) / max(float(np.mean(l_in)), 1e-8)) if (l_in and l_out) else 0.0, 4),
        "indomain_content_vocab_size": len(v_in),
        "outofdomain_content_vocab_size": len(v_out),
        "vocab_jaccard_overlap": round(len(v_in & v_out) / float(max(1, len(union))), 6),
        "content_vocab_js_divergence_bits": round(js, 6),
    }
