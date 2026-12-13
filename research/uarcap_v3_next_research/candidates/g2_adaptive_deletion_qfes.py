"""Work Package G2 (Priority A): Adaptive Intra-Sentence Deletion-Ratio QFES (Independent Reserve).

Explicit Differentiation from Frozen P5-A3:
    - Frozen P5-A3 (`adaptive_budget.py:select_k_a3_joint_qfes`) adapts WHOLE-SENTENCE COUNT
      `k in {0, 1, 3, 5, 7}` using mean QFES span utility per sentence.
    - Candidate G2 holds `k` fixed and adapts the INTRA-SENTENCE SPAN DELETION RATIO `r(q) in [r_min, r_max]`
      per query based solely on runtime-observable evidence features (NEVER test CIDEr!):
        1. query-evidence relevance mean & dispersion,
        2. inter-caption lexical consensus & redundancy,
        3. top-1 vs rank-k similarity gap,
        4. fraction of legally removable modifier spans,
        5. hard core-information preservation floor (`r_max <= max_legal_removable_frac`).

Required Controls Included:
    - `fixed_20pct_baseline`
    - `random_budget_ctrl`
    - `mean_token_matched_ctrl`
    - `zero_tuning_deterministic_adaptive`
    - `dev300_calibrated_adaptive`

Strict Isolation: `ENABLED_BY_DEFAULT = False`, `NOT_AUTHORIZED_FOR_PRODUCTION`.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

ENABLED_BY_DEFAULT = False
PRODUCTION_AUTHORIZATION_STATUS = "NOT_AUTHORIZED_FOR_PRODUCTION"

_STOP = frozenset({"a", "an", "the", "is", "are", "in", "on", "at", "to", "of", "with", "by", "and", "or"})
_WORD_RE = re.compile(r"[a-zA-Z]+")


@dataclass(frozen=True)
class G2AdaptiveDeletionConfig:
    enabled: bool = False  # Strictly disabled by default!
    mode: str = "zero_tuning_deterministic_adaptive"
    r_min: float = 0.05
    r_max: float = 0.35
    fixed_ratio: float = 0.20
    # Weights calibrated strictly on dev300 (or zero-tuning equal priors when mode='zero_tuning_deterministic_adaptive')
    w_low_relevance: float = 0.25
    w_redundancy: float = 0.25
    w_rank_gap: float = 0.15
    w_removable_supply: float = 0.15
    w_length_pressure: float = 0.20
    # Zero-prune gate & tiered budget options (Section 22: do NOT assume every query needs fixed deletion!)
    allow_zero_prune: bool = False
    zero_prune_pressure_threshold: float = 0.35
    zero_prune_min_evidence_tokens: int = 42
    budget_tiers: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30)
    random_seed: int = 20261212


def _content_words(s: str) -> set[str]:
    return {w for w in _WORD_RE.findall(str(s).lower()) if len(w) > 2 and w not in _STOP}


def extract_query_evidence_signals(
    captions: Sequence[str],
    retrieval_scores: Sequence[float],
    legal_removable_token_frac: float,
    *,
    token_counter: Any = None,
) -> dict[str, float]:
    """Extract strictly runtime-observable query signals (ZERO test-GT / ZERO test-CIDEr access!)."""
    scores = [float(x) for x in retrieval_scores[: len(captions)]]
    mean_rel = float(np.mean(scores)) if scores else 0.0
    std_rel = float(np.std(scores)) if len(scores) >= 2 else 0.0
    rank_gap = float(scores[0] - scores[-1]) if len(scores) >= 2 else 0.0

    sets = [_content_words(c) for c in captions]
    union_content = set().union(*sets) if sets else set()
    pair_j = [
        len(sets[i] & sets[j]) / float(max(1, len(sets[i] | sets[j])))
        for i in range(len(sets))
        for j in range(i + 1, len(sets))
    ]
    redundancy = float(np.mean(pair_j)) if pair_j else 0.0
    consensus = float(np.mean([1.0 if j >= 0.15 else 0.0 for j in pair_j])) if pair_j else 1.0

    # Actual input evidence token length (pluggable Vicuna/CLIP counter or whitespace fallback)
    if token_counter is not None:
        total_evidence_tokens = int(sum(int(token_counter(str(c))) for c in captions))
    else:
        total_evidence_tokens = int(sum(len(str(c).split()) for c in captions))
    evidence_lexical_density = float(len(union_content) / max(1, total_evidence_tokens))
    # Compact in-domain MSR-VTT k=5 averages ~33.8 words; noisy VideoUFO k=7 averages ~77.9 words.
    length_pressure_norm = float(np.clip((total_evidence_tokens - 35.0) / 50.0, 0.0, 1.0))

    # Normalize proxy indicators into [0, 1] without peeking at any evaluation metric
    # Higher `low_rel_pressure` when retrieval cosine similarity is weaker (e.g., <0.30)
    low_rel_pressure = float(np.clip((0.35 - mean_rel) / 0.20, 0.0, 1.0)) if mean_rel <= 1.0 else float(np.clip((30.0 - mean_rel) / 10.0, 0.0, 1.0))
    rank_gap_norm = float(np.clip(rank_gap / 0.08, 0.0, 1.0)) if mean_rel <= 1.0 else float(np.clip(rank_gap / 5.0, 0.0, 1.0))
    removable_supply = float(np.clip(legal_removable_token_frac, 0.0, 1.0))

    return {
        "mean_relevance": round(mean_rel, 5),
        "relevance_dispersion_std": round(std_rel, 5),
        "rank_gap": round(rank_gap, 5),
        "mean_redundancy_jaccard": round(redundancy, 5),
        "inter_caption_consensus": round(consensus, 5),
        "total_evidence_tokens": float(total_evidence_tokens),
        "evidence_lexical_density": round(evidence_lexical_density, 5),
        "length_pressure_norm": round(length_pressure_norm, 5),
        "legal_removable_token_frac": round(removable_supply, 5),
        "low_rel_pressure_norm": round(low_rel_pressure, 5),
        "rank_gap_norm": round(rank_gap_norm, 5),
    }


def select_adaptive_deletion_ratio(
    query_id: str,
    captions: Sequence[str],
    retrieval_scores: Sequence[float],
    legal_removable_token_frac: float,
    config: G2AdaptiveDeletionConfig,
    *,
    mean_matched_ratio_override: float | None = None,
    token_counter: Any = None,
) -> dict[str, Any]:
    """Select per-query intra-sentence deletion ratio respecting core-preservation ceiling & optional zero-prune."""
    signals = extract_query_evidence_signals(
        captions,
        retrieval_scores,
        legal_removable_token_frac,
        token_counter=token_counter,
    )
    hard_cap = min(config.r_max, max(0.0, float(legal_removable_token_frac)))
    zero_pruned = False
    pressure_score: float | None = None

    if config.mode == "fixed_20pct_baseline":
        raw_r = config.fixed_ratio
    elif config.mode == "mean_token_matched_ctrl":
        raw_r = float(mean_matched_ratio_override) if mean_matched_ratio_override is not None else config.fixed_ratio
    elif config.mode == "random_budget_ctrl":
        h = int(hashlib.sha256(f"{config.random_seed}:{query_id}".encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(h)
        raw_r = rng.uniform(config.r_min, config.r_max)
    elif config.mode in {
        "zero_tuning_deterministic_adaptive",
        "dev300_calibrated_adaptive",
        "zero_prune_tiered_adaptive",
    }:
        if config.mode == "zero_tuning_deterministic_adaptive":
            w1 = w2 = w3 = w4 = w5 = 0.20
        else:
            w1, w2, w3, w4, w5 = (
                config.w_low_relevance,
                config.w_redundancy,
                config.w_rank_gap,
                config.w_removable_supply,
                config.w_length_pressure,
            )
            w_sum = max(1e-9, w1 + w2 + w3 + w4 + w5)
            w1, w2, w3, w4, w5 = w1 / w_sum, w2 / w_sum, w3 / w_sum, w4 / w_sum, w5 / w_sum
        # More aggressive pruning when relevance is weak, redundancy is high, rank gap is wide,
        # evidence is overly long, and removable modifiers are abundant.
        pressure_score = (
            w1 * signals["low_rel_pressure_norm"]
            + w2 * signals["mean_redundancy_jaccard"]
            + w3 * signals["rank_gap_norm"]
            + w4 * signals["legal_removable_token_frac"]
            + w5 * signals["length_pressure_norm"]
        )
        use_zero_gate = config.allow_zero_prune or (config.mode == "zero_prune_tiered_adaptive")
        if use_zero_gate and (
            pressure_score < config.zero_prune_pressure_threshold
            or signals["total_evidence_tokens"] < float(config.zero_prune_min_evidence_tokens)
            or signals["legal_removable_token_frac"] <= 0.05
        ):
            raw_r = 0.0
            zero_pruned = True
        elif config.mode == "zero_prune_tiered_adaptive":
            # Map continuous pressure above threshold onto discrete non-zero budget tiers (e.g. 0.10/0.20/0.30)
            tiers = sorted(t for t in config.budget_tiers if t > 0.0)
            if not tiers:
                raw_r = 0.0
                zero_pruned = True
            else:
                scaled = (pressure_score - config.zero_prune_pressure_threshold) / max(
                    1e-6, 1.0 - config.zero_prune_pressure_threshold
                )
                idx = min(len(tiers) - 1, max(0, int(scaled * len(tiers))))
                raw_r = float(tiers[idx])
        else:
            raw_r = config.r_min + pressure_score * (config.r_max - config.r_min)
    else:
        raise ValueError(f"Unsupported G2 mode: {config.mode}")

    if zero_pruned or hard_cap <= 0.0:
        final_r = 0.0
        zero_pruned = True
    else:
        floor_r = 0.0 if (config.allow_zero_prune or config.mode == "zero_prune_tiered_adaptive") else min(config.r_min, hard_cap)
        final_r = float(np.clip(raw_r, floor_r, hard_cap))
        zero_pruned = final_r == 0.0

    return {
        "query_id": query_id,
        "mode": config.mode,
        "selected_deletion_ratio": round(final_r, 5),
        "raw_unclamped_ratio": round(float(raw_r), 5),
        "zero_pruned": zero_pruned,
        "pressure_score": round(float(pressure_score), 5) if pressure_score is not None else None,
        "core_preservation_cap": round(hard_cap, 5),
        "signals": signals,
        "distinct_from_p5_a3": True,
        "uses_test_cider_at_runtime": False,
        "uses_test_gt_at_runtime": False,
        "production_authorization": PRODUCTION_AUTHORIZATION_STATUS,
    }


def build_g2_adaptive_evcap_payload(
    queries: Sequence[Mapping[str, Any]],
    config: G2AdaptiveDeletionConfig,
    *,
    qfes_filter_fn: Any = None,
    token_counter: Any = None,
    mean_matched_ratio_override: float | None = None,
) -> dict[str, Any]:
    """End-to-end CPU dataflow & EVCap retrieval payload interface for G2 Adaptive Budget QFES.

    Each query item in `queries` must contain:
      - `query_id`: str
      - `captions`: Sequence[str] (retrieved top-k captions)
      - `retrieval_scores`: Sequence[float]
      - `legal_removable_token_frac`: float (computed solely from input captions/syntax parser)

    When `selected_deletion_ratio == 0.0`, outputs the exact verbatim original captions (ZERO edits!).
    When `selected_deletion_ratio > 0.0`, delegates to `qfes_filter_fn(captions, target_deletion_ratio=...)`
    (fail-fast `ValueError` if `qfes_filter_fn` is omitted for non-zero pruning so callers never
    silently bypass filtering).
    """
    payload_by_query: dict[str, dict[str, Any]] = {}
    ratios: list[float] = []
    n_zero_pruned = 0

    for item in queries:
        qid = str(item["query_id"])
        caps = [str(c) for c in item["captions"]]
        scores = [float(s) for s in item["retrieval_scores"]]
        rem_frac = float(item["legal_removable_token_frac"])

        sel = select_adaptive_deletion_ratio(
            qid,
            caps,
            scores,
            rem_frac,
            config,
            mean_matched_ratio_override=mean_matched_ratio_override,
            token_counter=token_counter,
        )
        r = float(sel["selected_deletion_ratio"])
        ratios.append(r)

        if r <= 0.0:
            n_zero_pruned += 1
            out_caps = list(caps)
        else:
            if qfes_filter_fn is None:
                raise ValueError(
                    f"G2 query {qid} selected non-zero deletion ratio {r}, but `qfes_filter_fn` is None. "
                    "Pass the frozen QFES span filter callback explicitly."
                )
            out_caps = list(qfes_filter_fn(caps, target_deletion_ratio=r, query_id=qid))

        out_tokens = (
            int(sum(int(token_counter(c)) for c in out_caps))
            if token_counter is not None
            else int(sum(len(c.split()) for c in out_caps))
        )
        payload_by_query[qid] = {
            "query_id": qid,
            "retrieved_captions": out_caps,
            "selected_deletion_ratio": r,
            "zero_pruned": r <= 0.0,
            "input_evidence_tokens": int(sel["signals"]["total_evidence_tokens"]),
            "output_evidence_tokens": out_tokens,
            "signals": sel["signals"],
        }

    return {
        "schema": "uarcap_v3.g2_adaptive_evcap_payload.v1",
        "mode": config.mode,
        "allow_zero_prune": config.allow_zero_prune or (config.mode == "zero_prune_tiered_adaptive"),
        "n_queries": len(payload_by_query),
        "n_zero_pruned": n_zero_pruned,
        "zero_prune_rate": round(n_zero_pruned / float(max(1, len(payload_by_query))), 5),
        "mean_selected_deletion_ratio": round(float(np.mean(ratios)), 5) if ratios else 0.0,
        "uses_test_cider_at_runtime": False,
        "uses_test_gt_at_runtime": False,
        "production_authorization_status": PRODUCTION_AUTHORIZATION_STATUS,
        "queries": payload_by_query,
    }


def compute_mean_matched_ratio_on_dev(
    dev_selections: Sequence[Mapping[str, Any]],
) -> float:
    """Compute mean deletion ratio on dev300 for the fair `mean_token_matched_ctrl` baseline."""
    vals = [float(x["selected_deletion_ratio"]) for x in dev_selections]
    return round(float(np.mean(vals)), 5) if vals else 0.20
