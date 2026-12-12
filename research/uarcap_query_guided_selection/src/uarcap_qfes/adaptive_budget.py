"""P5 Adaptive Retrieval Evidence Budget Engine (Section 10).

Explicitly preserves and distinguishes:
1. Historical Similarity-Gap Baseline (`hist_simgap_fair`): exact port of `scripts/oof_budget.py`
   on the current Text-only model (fair same-model baseline; NEVER repackaged as a new method).
2. A1 (`a1_query_relevance_adaptive`): query-relevance driven budget selection over k in {0,1,3,5,7}
   with explicit low-signal k=0 abstain when Top-1 X-CLIP similarity falls below dev300 threshold.
3. A2 (`a2_marginal_info_gain_adaptive`): marginal non-redundant content-token gain & redundancy
   stopping rule (explicitly noting lexical novelty != new factual truth).
4. A3 (`a3_joint_qfes_adaptive`): joint query-relevance + marginal information gain + QFES local
   span utility budget controller.
5. `fixed_mean_token_matched_ctrl`: equal-mean-token fixed control calibrated strictly on dev300.
6. `compute_exploratory_oracle_upper_bound`: offline exploratory upper bound ONLY (NEVER deployable!).
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

import numpy as np

from .qfes_filter import STOPWORDS, PromptTokenBudgetCounter, default_token_count


def _content_set(text: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[A-Za-z0-9']+", text) if w.lower() not in STOPWORDS and len(w) > 1}


def select_k_historical_similarity_gap(top7_sims: Sequence[float]) -> int:
    """Exact port of historical `scripts/oof_budget.py::gap_k` (zero fitted parameters).

    NOTE: Historical negative/mixed baseline on fusion model; evaluated fairly here on Text-only.
    """
    sims = [float(x) for x in top7_sims[:7]]
    if len(sims) < 2:
        return 1
    gaps = [sims[i] - sims[i + 1] for i in range(len(sims) - 1)]
    pos = int(np.argmax(gaps)) + 1  # 1-indexed position after largest drop
    return 1 if pos <= 1 else (3 if pos <= 3 else (5 if pos <= 5 else 7))


def detect_similarity_scale(sims: Sequence[float]) -> dict[str, Any]:
    """Detect whether similarity scores are cosine-scaled (~[0, 1]) or CLIP logit-scaled (~[5, 100]) (B01).

    Does NOT silently mutate frozen thresholds; provides transparent unit diagnostics so cross-corpus
    threshold drift (e.g. MSR-VTT logit median ~27.17 vs VideoUFO FULL cosine median ~0.275) is never hidden.
    """
    vals = [float(x) for x in sims if np.isfinite(float(x))]
    if not vals:
        return {"scale": "empty", "median": 0.0, "max": 0.0, "likely_logit_scaled": False}
    med = float(np.median(vals))
    mx = float(np.max(vals))
    likely_logit = mx > 1.5 or med > 1.5
    return {
        "scale": "logit_x100_approx" if likely_logit else "cosine_unit",
        "median": round(med, 6),
        "max": round(mx, 6),
        "likely_logit_scaled": likely_logit,
    }


def select_k_a1_query_relevance(
    top7_sims: Sequence[float],
    abstain_sim_threshold: float = 0.20,
    rel_drop_ratio: float = 0.85,
    normalize_logit_scale: bool = False,
) -> int:
    """A1: Query-relevance adaptive budget over k in {0, 1, 3, 5, 7}.

    Note (B01): `abstain_sim_threshold` defaults to cosine units (~0.20). Pass `normalize_logit_scale=True`
    only under a new pre-registered cross-corpus scale calibration protocol to divide logit-scaled (>1.5)
    similarities by 100.0; default remains `False` to preserve frozen P5 reproducibility.
    """
    sims = [float(x) for x in top7_sims[:7]]
    if normalize_logit_scale and sims and max(sims) > 1.5:
        sims = [s / 100.0 for s in sims]
    if not sims or sims[0] < abstain_sim_threshold:
        return 0
    s1 = max(sims[0], 1e-8)
    best_k = 1
    for k in (3, 5, 7):
        if len(sims) >= k:
            # Marginal block mean similarity must stay above rel_drop_ratio * s1
            block_mean = float(np.mean(sims[best_k:k]))
            if block_mean >= rel_drop_ratio * s1:
                best_k = k
            else:
                break
    return best_k


def select_k_a2_marginal_info_gain(
    top7_captions: Sequence[str],
    min_novel_gain_ratio: float = 0.40,
) -> int:
    """A2: Marginal novel content-word gain stopping rule over k in {1, 3, 5, 7}.

    Disclaimer: novel content-word ratio measures lexical novelty, NOT newly verified facts.
    """
    caps = [str(c) for c in top7_captions[:7]]
    if not caps:
        return 0
    covered = _content_set(caps[0])
    best_k = 1
    for k in (3, 5, 7):
        if len(caps) < k:
            break
        block_words: set[str] = set()
        for c in caps[best_k:k]:
            block_words |= _content_set(c)
        if not block_words:
            break
        novel_ratio = len(block_words - covered) / float(len(block_words))
        if novel_ratio >= min_novel_gain_ratio:
            covered |= block_words
            best_k = k
        else:
            break
    return best_k


def select_k_a3_joint_qfes(
    top7_captions: Sequence[str],
    top7_sims: Sequence[float],
    span_mean_qfes_per_cap: Sequence[float] | None,
    abstain_sim_threshold: float = 0.20,
    joint_stop_threshold: float = 0.25,
) -> int:
    """A3: Joint query relevance + marginal lexical gain + QFES local score budget controller."""
    caps = [str(c) for c in top7_captions[:7]]
    sims = [float(x) for x in top7_sims[:7]]
    if not caps or not sims or sims[0] < abstain_sim_threshold:
        return 0

    s1 = max(sims[0], 1e-8)
    covered = _content_set(caps[0])
    best_k = 1
    for k in (3, 5, 7):
        if len(caps) < k or len(sims) < k:
            break
        rel_ratio = float(np.mean(sims[best_k:k])) / s1
        block_words: set[str] = set()
        for c in caps[best_k:k]:
            block_words |= _content_set(c)
        novel_ratio = (len(block_words - covered) / float(len(block_words))) if block_words else 0.0
        qfes_bonus = 0.0
        if span_mean_qfes_per_cap and len(span_mean_qfes_per_cap) >= k:
            qfes_bonus = float(np.mean(span_mean_qfes_per_cap[best_k:k]))
        # Marginal utility balances relative visual alignment, non-redundant novelty, and QFES local utility
        marginal_util = 0.50 * (rel_ratio - 0.80) + 0.35 * (novel_ratio - 0.30) + 0.15 * qfes_bonus
        if marginal_util >= joint_stop_threshold - 0.25:
            covered |= block_words
            best_k = k
        else:
            break
    return best_k


def build_adaptive_ext_payload(
    query_ids: Sequence[str],
    base_ext: Mapping[str, Sequence[Any]],
    policy: str,
    params: Mapping[str, Any],
    sim_lookup: Mapping[str, Sequence[float]] | None = None,
    qfes_cap_utility: Mapping[str, Sequence[float]] | None = None,
    token_count_fn: Any = default_token_count,
    prompt_counter: PromptTokenBudgetCounter | None = None,
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Construct exact ext_path JSON and full-prompt token budget diagnostics for an adaptive policy (zero GT access)."""
    counter = prompt_counter or PromptTokenBudgetCounter(encode_len_fn=token_count_fn, tokenizer_provenance="local_cpu_regex_test_only")
    ext_out: dict[str, list[Any]] = {}
    chosen_ks: dict[str, int] = {}
    prompt_tok_counts: list[int] = []
    evidence_tok_counts: list[int] = []
    budget_abs_errs: list[int] = []

    for qk in query_ids:
        entry = base_ext[qk]
        caps = [str(c) for c in entry[0][:7]]
        scores = [float(s) for s in entry[1][:7]]
        cids = [list(c) for c in entry[2][:7]] if len(entry) >= 3 else [[] for _ in caps]
        sims = list(sim_lookup[qk][:7]) if sim_lookup and qk in sim_lookup else scores

        if policy == "hist_simgap_fair":
            k_sel = select_k_historical_similarity_gap(sims)
        elif policy == "a1_query_relevance_adaptive":
            k_sel = select_k_a1_query_relevance(
                sims,
                abstain_sim_threshold=float(params.get("a1_abstain_sim", 0.20)),
                rel_drop_ratio=float(params.get("a1_rel_drop_ratio", 0.85)),
            )
        elif policy == "a2_marginal_info_gain_adaptive":
            k_sel = select_k_a2_marginal_info_gain(
                caps, min_novel_gain_ratio=float(params.get("a2_novel_gain_min", 0.40))
            )
        elif policy == "a3_joint_qfes_adaptive":
            k_sel = select_k_a3_joint_qfes(
                caps,
                sims,
                span_mean_qfes_per_cap=qfes_cap_utility.get(qk) if qfes_cap_utility else None,
                abstain_sim_threshold=float(params.get("a1_abstain_sim", 0.20)),
                joint_stop_threshold=float(params.get("a3_joint_stop", 0.25)),
            )
        elif policy == "fixed_mean_token_matched_ctrl":
            # Fixed full-prompt token-budget matched control using frozen mean full-prompt tokens from dev300
            target_prompt_toks = int(params.get("frozen_mean_target_prompt_tokens", params.get("frozen_mean_target_tokens", 45) + counter.base_template_tokens))
            if target_prompt_toks <= counter.base_template_tokens:
                k_sel = 0
            else:
                plens = [counter.count_full_prompt_tokens(caps[:m]) for m in range(1, len(caps) + 1)]
                k_sel = min(range(1, len(caps) + 1), key=lambda m: (abs(plens[m - 1] - target_prompt_toks), m))
                budget_abs_errs.append(abs(plens[k_sel - 1] - target_prompt_toks))
        else:
            raise ValueError(f"Unsupported adaptive policy: {policy}")

        chosen_ks[qk] = k_sel
        sel_caps = caps[:k_sel]
        ext_out[qk] = [sel_caps, scores[:k_sel], cids[:k_sel]]
        ptok = counter.count_full_prompt_tokens(sel_caps)
        prompt_tok_counts.append(ptok)
        evidence_tok_counts.append(max(0, ptok - counter.base_template_tokens))

    # Fixes F05 (P2): count ALL reachable k values (including even k=2,4,6 for fixed_mean_token_matched_ctrl)
    # and assert strict conservation: sum(k_distribution.values()) == len(chosen_ks)!
    max_k_seen = max([7] + list(chosen_ks.values())) if chosen_ks else 7
    dist = {str(k): sum(1 for v in chosen_ks.values() if v == k) for k in range(0, max_k_seen + 1)}
    if sum(dist.values()) != len(chosen_ks):
        raise AssertionError(f"k_distribution conservation violated: sum={sum(dist.values())} != n={len(chosen_ks)}")
    all_top1_sims = [
        float((sim_lookup[qk][0] if (sim_lookup and qk in sim_lookup and sim_lookup[qk]) else base_ext[qk][1][0]))
        for qk in query_ids
        if base_ext[qk][1]
    ]
    sim_scale = detect_similarity_scale(all_top1_sims)
    diag = {
        "policy": policy,
        "tokenizer_provenance": counter.tokenizer_provenance,
        "base_template_tokens": counter.base_template_tokens,
        "n_queries": len(query_ids),
        "mean_k": round(float(np.mean(list(chosen_ks.values()))) if chosen_ks else 0.0, 4),
        "k_distribution": dist,
        "k_distribution_sum_verified": sum(dist.values()) == len(chosen_ks),
        "abstain_k0_rate": round(dist["0"] / max(1, len(query_ids)), 6),
        "similarity_scale_diagnostics": sim_scale,
        "similarity_scale_unit_warning": bool(
            sim_scale["likely_logit_scaled"]
            and policy in {"a1_query_relevance_adaptive", "a3_joint_qfes_adaptive"}
            and float(params.get("a1_abstain_sim", 0.20)) < 1.5
        ),
        "mean_full_prompt_tokens": round(float(np.mean(prompt_tok_counts)) if prompt_tok_counts else 0.0, 3),
        "mean_total_tokens": round(float(np.mean(evidence_tok_counts)) if evidence_tok_counts else 0.0, 3),
        "mean_abs_budget_error_tokens": round(float(np.mean(budget_abs_errs)) if budget_abs_errs else 0.0, 4),
        "budget_unmatchable_rate": round(sum(1 for e in budget_abs_errs if e > 3) / float(max(1, len(budget_abs_errs))), 6) if budget_abs_errs else 0.0,
        "chosen_k_by_query": chosen_ks,
    }
    return ext_out, diag


def calibrate_adaptive_policy_on_dev300(
    candidate_evals: Sequence[Mapping[str, Any]],
    allowed_dev300_ids: set[str],
    default_params: Mapping[str, Any],
) -> dict[str, Any]:
    """Select best adaptive parameters strictly on dev300; hard-block any non-dev300 query ID."""
    for row in candidate_evals:
        eval_ids = set(row.get("evaluated_query_ids", []))
        if not eval_ids or (eval_ids - allowed_dev300_ids):
            raise RuntimeError("DATA LEAKAGE BLOCKED: Adaptive calibration attempted outside dev300!")
    if not candidate_evals:
        return {"status": "FALLBACK_DEFAULT", "params": dict(default_params), "selection_split": "dev300"}
    best = max(candidate_evals, key=lambda r: (float(r["dev300_cider"]), -float(r.get("mean_k", 7.0))))
    return {
        "status": "FROZEN_FROM_DEV300",
        "params": dict(best["params"]),
        "dev300_cider": float(best["dev300_cider"]),
        "selection_split": "dev300",
        "test2690_accessed": False,
    }


def compute_exploratory_oracle_upper_bound(
    cider_by_k: Mapping[int, Mapping[str, float]],
    query_ids: Sequence[str],
) -> dict[str, Any]:
    """Offline exploratory Oracle budget upper bound ONLY — strictly non-deployable (§10)."""
    ks = sorted(cider_by_k.keys())
    oracle_vals = []
    best_ks = []
    for q in query_ids:
        vals = [float(cider_by_k[k][q]) for k in ks]
        mx = max(vals)
        oracle_vals.append(mx)
        best_ks.append(ks[vals.index(mx)])
    fixed_means = {k: float(np.mean([cider_by_k[k][q] for q in query_ids])) for k in ks}
    best_fixed_k = max(ks, key=lambda k: fixed_means[k])
    return {
        "classification": "EXPLORATORY_UPPER_BOUND_NON_DEPLOYABLE",
        "disclaimer": "Uses per-query test CIDEr; strictly an analytical ceiling and NEVER a deployable method.",
        "n_queries": len(query_ids),
        "oracle_mean_cider_x100": round(float(np.mean(oracle_vals)) * 100.0, 4),
        "best_fixed_k": best_fixed_k,
        "best_fixed_mean_cider_x100": round(fixed_means[best_fixed_k] * 100.0, 4),
        "oracle_headroom_cider_x100": round((float(np.mean(oracle_vals)) - fixed_means[best_fixed_k]) * 100.0, 4),
        "oracle_k_distribution": {str(k): best_ks.count(k) for k in ks},
    }
