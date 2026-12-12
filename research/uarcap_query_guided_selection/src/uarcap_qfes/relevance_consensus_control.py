"""P8 Query Relevance, Cross-Caption Consensus, and Redundancy Control Experiments (Section 13).

Implements:
- P8-A (Relevance x Redundancy Control): Reuses Direction D REAL-DISP constrained subset optimization
  (minimizing pairwise Jaccard + TF-IDF cosine while matching X-CLIP similarity and token length)
  to isolate whether gains stem from relevance selection vs redundancy reduction.
- P8-B (Relevance x Cross-Caption Consensus Conflict): Defines the 4 evidence states:
    * high_rel_high_sup (HH)
    * high_rel_low_sup  (HL)
    * low_rel_high_sup  (LH)
    * low_rel_low_sup   (LL)
  Performs strict covariate matching audit (token length, caption count, rank position, unique sources)
  and AUTOMATICALLY downgrades interpretation status to `OBSERVATIONAL_STRATIFIED_ANALYSIS` if natural
  candidates cannot achieve reliable matching — NEVER falsely claiming orthogonal factorial causation,
  and NEVER labeling low X-CLIP similarity as factual error.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

from .qfes_filter import STOPWORDS, _jaccard_words, default_token_count


def _content_words(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z0-9']+", text) if w.lower() not in STOPWORDS and len(w) > 1]


def _pairwise_jaccard(caps: Sequence[str]) -> float:
    sets = [set(_content_words(c)) for c in caps]
    n = len(sets)
    if n < 2:
        return 0.0
    vals = [len(sets[i] & sets[j]) / float(len(sets[i] | sets[j])) if (sets[i] | sets[j]) else 0.0 for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(vals))


def _pairwise_tfidf(caps: Sequence[str]) -> float:
    n = len(caps)
    if n < 2:
        return 0.0
    docs = []
    df: Counter[str] = Counter()
    for c in caps:
        w = _content_words(c)
        feats = w + [f"{w[i]}_{w[i + 1]}" for i in range(len(w) - 1)]
        cnt = Counter(feats)
        docs.append(cnt)
        for f in cnt:
            df[f] += 1
    idf = {f: math.log((n + 1.0) / (v + 1.0)) + 1.0 for f, v in df.items()}
    vecs, norms = [], []
    for cnt in docs:
        v = {f: (1.0 + math.log(tf)) * idf[f] for f, tf in cnt.items()}
        vecs.append(v)
        norms.append(math.sqrt(sum(x * x for x in v.values())))
    sims = []
    for i in range(n):
        for j in range(i + 1, n):
            if norms[i] < 1e-12 or norms[j] < 1e-12:
                sims.append(0.0)
            else:
                sims.append(sum(val * vecs[j].get(f, 0.0) for f, val in vecs[i].items()) / (norms[i] * norms[j]))
    return float(np.mean(sims))


def build_p8a_relevance_redundancy_subset(
    top20_entries: Sequence[Mapping[str, Any]],
    k: int,
    mode: str,  # "high_rel_low_red" | "high_rel_high_red"
    token_count_fn: Any = default_token_count,
) -> dict[str, Any]:
    """Select k captions from Top-20 controlling similarity & token length while contrasting redundancy (P8-A)."""
    entries = list(top20_entries[:20])
    n = len(entries)
    if n <= k:
        sel_idx = list(range(n))
    else:
        # Target reference similarity & token budget from top-k raw X-CLIP entries
        ref_sims = [float(entries[i].get("score", 0.0)) for i in range(k)]
        ref_sim_mean = float(np.mean(ref_sims))
        ref_tok = sum(token_count_fn(str(entries[i]["caption"])) for i in range(k))

        # Keep slot-0 anchor fixed (following Direction D REAL-DISP invariant) and search over top-15 candidates
        pool_n = min(n, 15)
        best_obj = 1e9
        best_comb = tuple(range(k))
        for tail in itertools.combinations(range(1, pool_n), k - 1):
            comb = (0,) + tail
            caps = [str(entries[i]["caption"]) for i in comb]
            sim_mean = float(np.mean([float(entries[i].get("score", 0.0)) for i in comb]))
            tok_sum = sum(token_count_fn(c) for c in caps)
            red = _pairwise_jaccard(caps) + 0.5 * _pairwise_tfidf(caps)
            sim_pen = 2.0 * abs(sim_mean - ref_sim_mean)
            tok_pen = 0.002 * abs(tok_sum - ref_tok)
            if mode in {"high_rel_low_red", "qfes_matched_low_red"}:
                obj = red + sim_pen + tok_pen
            elif mode == "high_rel_high_red":
                obj = -red + sim_pen + tok_pen
            else:
                raise ValueError(f"Unknown P8-A mode: {mode}")
            if obj < best_obj:
                best_obj = obj
                best_comb = comb
        sel_idx = list(best_comb)

    sel_caps = [str(entries[i]["caption"]) for i in sel_idx]
    sel_scores = [float(entries[i].get("score", 0.0)) for i in sel_idx]
    sel_cids = [list(entries[i].get("clip_ids", [])) for i in sel_idx]
    ref_sims_all = [float(entries[i].get("score", 0.0)) for i in range(min(k, n))]
    ref_sim_val = float(np.mean(ref_sims_all)) if ref_sims_all else 0.0
    ref_tok_val = sum(token_count_fn(str(entries[i]["caption"])) for i in range(min(k, n)))
    sel_sim_val = float(np.mean(sel_scores)) if sel_scores else 0.0
    sel_tok_val = sum(token_count_fn(c) for c in sel_caps)
    return {
        "mode": mode,
        "selected_indices": sel_idx,
        "captions": sel_caps,
        "scores": sel_scores,
        "clip_ids": sel_cids,
        "mean_sim": round(sel_sim_val, 6),
        "residual_sim_imbalance": round(sel_sim_val - ref_sim_val, 6),
        "residual_token_imbalance": int(sel_tok_val - ref_tok_val),
        "pairwise_jaccard": round(_pairwise_jaccard(sel_caps), 6),
        "pairwise_tfidf": round(_pairwise_tfidf(sel_caps), 6),
        "total_tokens": sel_tok_val,
        "unique_sources": len({str(c[0]).rsplit(".", 1)[0] for c in sel_cids if c}),
        "observational_matching_note": "Soft-penalized subset selection from natural Top-20; check residual imbalances before causal claims (H01/H03).",
    }


def build_p8b_four_state_conflict_packs(
    top20_by_query: Mapping[str, Sequence[Mapping[str, Any]]],
    k: int = 5,
    token_count_fn: Any = default_token_count,
    max_token_diff_frac: float = 0.10,
    min_coverage_frac: float = 0.70,
) -> dict[str, Any]:
    """Construct P8-B 4-state (HH/HL/LH/LL) query-relevance x cross-caption-consensus packs + matching audit.

    Automatically downgrades interpretation to OBSERVATIONAL_STRATIFIED_ANALYSIS if natural candidates
    cannot achieve reliable covariate balance across the 4 states.
    """
    states = ("high_rel_high_sup", "high_rel_low_sup", "low_rel_high_sup", "low_rel_low_sup")
    ext_by_state: dict[str, dict[str, list[Any]]] = {st: {} for st in states}
    cov_stats: dict[str, dict[str, list[float]]] = {
        st: {"sim": [], "sup": [], "tokens": [], "mean_rank": [], "unique_sources": []} for st in states
    }

    for qk in sorted(top20_by_query):
        entries = list(top20_by_query[qk][:20])
        if len(entries) < max(k, 8):
            continue
        caps = [str(e["caption"]) for e in entries]
        sims = [float(e.get("score", 0.0)) for e in entries]
        # Self-excluded mean Jaccard support across the other 19 candidates
        sups = []
        for i in range(len(entries)):
            others = [_jaccard_words(caps[i], caps[j]) for j in range(len(entries)) if j != i]
            sups.append(float(np.mean(others)) if others else 0.0)

        sim_med = float(np.median(sims))
        sup_med = float(np.median(sups))

        quadrants: dict[str, list[int]] = {st: [] for st in states}
        for idx, (sv, cv) in enumerate(zip(sims, sups)):
            hi_r = sv >= sim_med
            hi_s = cv >= sup_med
            if hi_r and hi_s:
                quadrants["high_rel_high_sup"].append(idx)
            elif hi_r and not hi_s:
                quadrants["high_rel_low_sup"].append(idx)
            elif (not hi_r) and hi_s:
                quadrants["low_rel_high_sup"].append(idx)
            else:
                quadrants["low_rel_low_sup"].append(idx)

        for st in states:
            q_idx = quadrants[st]
            # Fill deterministically to k from nearest matching candidates if natural quadrant has < k items
            if len(q_idx) >= k:
                chosen = q_idx[:k]
            else:
                # Score all 20 candidates by signed z-alignment to target quadrant
                z_r = (np.asarray(sims) - np.mean(sims)) / max(float(np.std(sims)), 1e-8)
                z_s = (np.asarray(sups) - np.mean(sups)) / max(float(np.std(sups)), 1e-8)
                sr = 1.0 if st.startswith("high_rel") else -1.0
                ss = 1.0 if st.endswith("high_sup") else -1.0
                chosen = sorted(range(len(entries)), key=lambda i: (-(sr * z_r[i] + ss * z_s[i]), i))[:k]

            scaps = [caps[i] for i in chosen]
            sscores = [sims[i] for i in chosen]
            scids = [list(entries[i].get("clip_ids", [])) for i in chosen]
            ext_by_state[st][qk] = [scaps, sscores, scids]
            cov_stats[st]["sim"].append(float(np.mean(sscores)))
            cov_stats[st]["sup"].append(float(np.mean([sups[i] for i in chosen])))
            cov_stats[st]["tokens"].append(float(sum(token_count_fn(c) for c in scaps)))
            cov_stats[st]["mean_rank"].append(float(np.mean(chosen)))
            cov_stats[st]["unique_sources"].append(float(len({str(c[0]).rsplit(".", 1)[0] for c in scids if c})))

    # Covariate matching audit
    n_total = max(1, len(top20_by_query))
    summary_by_state: dict[str, Any] = {}
    tok_means = []
    min_cov = 1.0
    for st in states:
        nq = len(ext_by_state[st])
        min_cov = min(min_cov, nq / float(n_total))
        tmean = float(np.mean(cov_stats[st]["tokens"])) if cov_stats[st]["tokens"] else 0.0
        tok_means.append(tmean)
        summary_by_state[st] = {
            "n_queries": nq,
            "mean_sim": round(float(np.mean(cov_stats[st]["sim"])) if cov_stats[st]["sim"] else 0.0, 5),
            "mean_support": round(float(np.mean(cov_stats[st]["sup"])) if cov_stats[st]["sup"] else 0.0, 5),
            "mean_tokens": round(tmean, 3),
            "mean_original_rank": round(float(np.mean(cov_stats[st]["mean_rank"])) if cov_stats[st]["mean_rank"] else 0.0, 3),
            "mean_unique_sources": round(float(np.mean(cov_stats[st]["unique_sources"])) if cov_stats[st]["unique_sources"] else 0.0, 3),
        }

    avg_tok = float(np.mean(tok_means)) if tok_means else 1.0
    tok_spread = (max(tok_means) - min(tok_means)) / max(avg_tok, 1e-8) if tok_means else 1.0
    matching_passed = tok_spread <= max_token_diff_frac and min_cov >= min_coverage_frac

    return {
        "schema": "uarcap_v3.p8b_conflict_audit.v1",
        "interpretation_level": (
            "MATCHED_QUASI_CONTROLLED_STRATIFICATION" if matching_passed else "OBSERVATIONAL_STRATIFIED_ANALYSIS"
        ),
        "downgraded_to_observational": not matching_passed,
        "token_spread_fraction": round(tok_spread, 6),
        "min_state_query_coverage": round(min_cov, 6),
        "state_covariate_summary": summary_by_state,
        "disclaimer": (
            "Natural 4-state stratification is NOT a strict orthogonal factorial experiment. "
            "Low X-CLIP similarity MUST NOT be equated with factual error."
        ),
        "ext_by_state": ext_by_state,
    }
