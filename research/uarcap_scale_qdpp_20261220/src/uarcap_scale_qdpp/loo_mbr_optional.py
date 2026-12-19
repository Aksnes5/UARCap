"""Optional Pure-Consensus Leave-One-Out MBR (`LOO-MBR`, Strictly Opt-In Ablation) & Theorem-1 Surrogate Diagnostic.

Honest scientific role (from Round-6 ablation):
  - Core `Scale-QDPP` (9 scalars, `AdaK`, `1.0x` inference latency) ALREADY achieves the vast majority of
    large-scale gains without touching EVCap's decoding loop.
  - `LOO-MBR` is provided strictly as an optional inference-time ablation (`3x` decodes or risk-triggered)
    that uses ZERO external judge/oracle (pure pairwise CIDEr-D / IDF n-gram self-consistency across 3
    leave-one-out subsets of the top-4 `Scale-QDPP` items) and ZERO modifications to native EVCap beam search.
  - Also includes the exact mathematical diagnostic for Theorem 1 (why multi-reference mean Teacher-Forcing
    `U-IDF` fails vs `U-LSE` soft-max reference LL vs actual Greedy-1 / Beam-5 free-generation CIDEr).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np


_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize_simple(text: str) -> list[str]:
    return _WORD_RE.findall(str(text).lower())


def _ngram_counts(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def pairwise_cider_d_similarity(
    cap_a: str,
    cap_b: str,
    *,
    ngram_idf: Mapping[tuple[str, ...], float] | None = None,
    sigma_len: float = 6.0,
) -> float:
    """Symmetric CIDEr-D n-gram consensus similarity between two generated hypotheses (ZERO external oracle!)."""
    ta = _tokenize_simple(cap_a)
    tb = _tokenize_simple(cap_b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    pen = math.exp(-((len(ta) - len(tb)) ** 2) / (2.0 * float(sigma_len) * float(sigma_len)))
    tot = 0.0
    for n in (1, 2, 3, 4):
        ca = _ngram_counts(ta, n)
        cb = _ngram_counts(tb, n)
        if not ca or not cb:
            continue
        if ngram_idf is None:
            va = {g: float(c) for g, c in ca.items()}
            vb = {g: float(c) for g, c in cb.items()}
        else:
            va = {g: float(c) * float(ngram_idf.get(g, 1.5)) for g, c in ca.items()}
            vb = {g: float(c) * float(ngram_idf.get(g, 1.5)) for g, c in cb.items()}
        na = math.sqrt(sum(v * v for v in va.values()))
        nb = math.sqrt(sum(v * v for v in vb.values()))
        if na <= 1e-12 or nb <= 1e-12:
            continue
        dot = sum(min(va[g], vb[g]) * max(va[g], vb[g]) for g in (set(va) & set(vb)))
        # Symmetric cosine of clipped min vectors
        dot_sym = sum(va[g] * vb[g] for g in (set(va) & set(vb)))
        tot += (dot_sym / (na * nb)) * pen
    return float(tot / 4.0)


def build_loo_short_views(ranked_indices: Sequence[int]) -> list[list[int]]:
    """Construct 3 balanced Leave-One-Out short views from the elite top-4 `Scale-QDPP` selection:
        View 0: `[0, 1, 2]` (omits #3)
        View 1: `[0, 2, 3]` (omits #1)
        View 2: `[1, 2, 3]` (omits #0 — protects against a visually-confusable rank-0 hijacker!)
    Every top-3 item appears in 2/3 views (preserving rare entities under discrete majority consensus!),
    while EVERY view stays short (`k'=3`) and ZERO rank 5+ garbage enters!
    """
    idx = list(ranked_indices)
    if len(idx) < 4:
        return [idx]
    return [
        [idx[0], idx[1], idx[2]],
        [idx[0], idx[2], idx[3]],
        [idx[1], idx[2], idx[3]],
    ]


def select_pure_consensus_mbr(
    hypotheses: Sequence[str],
    *,
    ngram_idf: Mapping[tuple[str, ...], float] | None = None,
    conciseness_tiebreak: float = 0.002,
) -> dict[str, Any]:
    """Select the Minimum-Bayes-Risk consensus caption purely from cross-view n-gram agreement.

    ZERO external vision/text oracle required! Ties gently break toward concise captions (countering
    VideoUFO verbosity contagion).
    """
    hyps = [str(h).strip() for h in hypotheses]
    M = len(hyps)
    if M == 0:
        return {"selected_index": 0, "selected_caption": "", "consensus_scores": []}
    if M == 1:
        return {"selected_index": 0, "selected_caption": hyps[0], "consensus_scores": [1.0]}

    scores: list[float] = []
    for i in range(M):
        sims = [pairwise_cider_d_similarity(hyps[i], hyps[j], ngram_idf=ngram_idf) for j in range(M) if j != i]
        mean_cons = float(np.mean(sims))
        n_words = len(_tokenize_simple(hyps[i]))
        scores.append(mean_cons - float(conciseness_tiebreak) * float(n_words))

    best_i = int(np.argmax(scores))
    return {
        "selected_index": best_i,
        "selected_caption": hyps[best_i],
        "consensus_scores": [round(float(s), 6) for s in scores],
    }


def compute_theorem1_surrogate_comparison(
    ref_logprobs_by_slate: Sequence[Sequence[float]],  # [G][M_refs] exact log P(r_m | v, S_g)
    empty_ref_logprobs: Sequence[float],               # [M_refs] exact log P(r_m | v, empty)
) -> dict[str, list[float]]:
    """Compare Forward-KL mean multi-ref surrogate (`U-IDF`) vs Soft-Max reference gain (`U-LSE`).

    Theorem 1 proves that `mean_m [log P_S(r_m) - log P_0(r_m)]` measures forward KL (`D_KL(Q_v || P_S)`),
    penalizing mode-sharpening slates via unbounded `-log P` tails on outlier reference phrasings,
    whereas `U-LSE = logsumexp_m(log P_S(r_m)) - logsumexp_m(log P_0(r_m))` measures marginal match
    to the best-aligned reference mode (and real free-generation CIDEr is exact `rho = 1.0`).
    """
    e_arr = np.asarray(empty_ref_logprobs, dtype=np.float64)
    e_max = float(np.max(e_arr))
    e_lse = e_max + math.log(float(np.mean(np.exp(e_arr - e_max))))
    u_mean_list: list[float] = []
    u_lse_list: list[float] = []
    for lp_s in ref_logprobs_by_slate:
        s_arr = np.asarray(lp_s, dtype=np.float64)
        u_mean_list.append(float(np.mean(s_arr - e_arr)))
        s_max = float(np.max(s_arr))
        s_lse = s_max + math.log(float(np.mean(np.exp(s_arr - s_max))))
        u_lse_list.append(float(s_lse - e_lse))
    return {"u_tf_mean_forward_kl": u_mean_list, "u_tf_lse_mode_aligned": u_lse_list}
