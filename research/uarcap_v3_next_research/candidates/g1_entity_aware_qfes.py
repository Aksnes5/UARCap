"""Work Package G1 (Priority A): Core-Entity-Aware QFES Extension (Independent Reserve Candidate).

Motivation (Real Case `video9141` Wall-Climbing Robot):
    In `A robotic arm is being controlled by a computer in a laboratory.`, frozen QFES protects the
    syntactic subject/core clause (`robotic arm`) while deleting peripheral modifiers (`in a laboratory`).
    G1 introduces an independent, auditable *core-entity & whole-sentence risk* module that can keep,
    downweight, reject, or replace high-risk sentences from the existing Top-20 pool (NEVER hallucinating
    synthetic replacement entities!).

Strict Scientific Boundaries:
    - `ENABLED_BY_DEFAULT = False` and `PRODUCTION_AUTHORIZATION_STATUS = "NOT_AUTHORIZED_FOR_PRODUCTION"`.
    - CLIP / X-CLIP entity-video similarity is an automatic alignment proxy ONLY — NEVER certified proof
      of entity factual correctness!
    - Exposes clean isolated controls: `original`, `frozen_qfes_span_only`, `sentence_risk_only`,
      `combined_entity_plus_span`, `random_matched_budget`.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

ENABLED_BY_DEFAULT = False
PRODUCTION_AUTHORIZATION_STATUS = "NOT_AUTHORIZED_FOR_PRODUCTION"

_STOP = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "being", "been", "in", "on", "at",
        "to", "of", "with", "by", "for", "from", "and", "or", "while", "as", "into", "through",
        "over", "under", "very", "some", "there", "this", "that", "these", "those",
    }
)
_PREPS = frozenset({"in", "on", "at", "by", "with", "from", "near", "inside", "outside", "during", "under", "over"})
_WORD_RE = re.compile(r"[a-zA-Z]+")


@dataclass(frozen=True)
class G1EntityAwareConfig:
    enabled: bool = False  # Strictly disabled by default!
    mode: str = "sentence_risk_only"  # original | frozen_qfes_span_only | sentence_risk_only | combined_entity_plus_span | random_matched_budget
    action_policy: str = "reject_or_replace"  # keep | downweight | reject | reject_or_replace
    min_entity_visual_sim: float = 0.22
    min_entity_consensus: float = 0.15
    entity_weight: float = 0.65
    min_surviving_captions: int = 1
    random_seed: int = 20261212


def extract_core_entity_and_action_phrase(caption: str) -> dict[str, Any]:
    """Deterministic lightweight extractor for leading core subject/action tokens (CPU-only, spaCy-optional)."""
    tokens = _WORD_RE.findall(str(caption).lower())
    core_tokens: list[str] = []
    for tok in tokens:
        if tok in _PREPS and len(core_tokens) >= 2:
            break
        if tok not in _STOP and len(tok) > 2:
            core_tokens.append(tok)
        if len(core_tokens) >= 4:
            break
    core_phrase = " ".join(core_tokens) if core_tokens else str(caption).strip().lower()
    return {"core_tokens": core_tokens, "core_phrase": core_phrase}


def score_sentence_entity_risk(
    captions: Sequence[str],
    *,
    query_text_sim_fn: Callable[[Sequence[str]], Sequence[float]],
    entity_weight: float = 0.65,
) -> list[dict[str, Any]]:
    """Compute per-sentence core-entity alignment, cross-caption entity consensus, and composite risk."""
    if not captions:
        return []
    extracted = [extract_core_entity_and_action_phrase(c) for c in captions]
    core_phrases = [e["core_phrase"] for e in extracted]

    # Query-to-whole-caption & query-to-core-entity alignment (proxy signal ONLY, NOT certified factuality!)
    sent_sims = [float(x) for x in query_text_sim_fn(list(captions))]
    ent_sims = [float(x) for x in query_text_sim_fn(core_phrases)]

    # Cross-caption core-entity support (fraction of other captions sharing at least 1 core content token)
    token_sets = [set(e["core_tokens"]) for e in extracted]
    n = len(captions)
    out: list[dict[str, Any]] = []
    for i, cap in enumerate(captions):
        if n > 1 and token_sets[i]:
            others_hit = sum(1 for j in range(n) if j != i and bool(token_sets[i] & token_sets[j]))
            consensus: float | None = others_hit / float(n - 1)
            consensus_status = "COMPUTED"
        elif n == 1:
            # Fixes I02 (P2): singleton has no peer captions; NEVER fabricate consensus=1.0!
            consensus = None
            consensus_status = "UNKNOWN_SINGLETON"
        else:
            consensus = 0.0
            consensus_status = "EMPTY_CORE_TOKENS"

        # Entity conflict flag: low core-entity alignment AND low cross-caption consensus
        # Combined trust score in [0, 1] approx; risk = 1 - trust
        ent_s = ent_sims[i]
        sent_s = sent_sims[i]
        trust = ent_s if consensus is None else (entity_weight * ent_s + (1.0 - entity_weight) * consensus)
        risk = round(1.0 - trust, 5)
        out.append(
            {
                "index": i,
                "caption": str(cap),
                "core_phrase": core_phrases[i],
                "core_tokens": extracted[i]["core_tokens"],
                "sentence_visual_sim": round(sent_s, 5),
                "core_entity_visual_sim": round(ent_s, 5),
                "core_entity_consensus": round(consensus, 5) if consensus is not None else None,
                "consensus_status": consensus_status,
                "entity_risk_score": risk,
                "visual_drop_entity_vs_sentence": round(sent_s - ent_s, 5),
            }
        )
    return out


def apply_g1_entity_aware_qfes(
    *,
    query_id: str,
    topk_captions: Sequence[str],
    pool_top20_captions: Sequence[str],
    query_text_sim_fn: Callable[[Sequence[str]], Sequence[float]],
    config: G1EntityAwareConfig,
    span_filter_fn: Callable[[Sequence[str]], list[str]] | None = None,
) -> dict[str, Any]:
    """Run G1 core-entity risk filtering under explicit control mode (never fabricating new entities!)."""
    orig = [str(c) for c in topk_captions]
    k = len(orig)

    if config.mode == "original":
        return {
            "query_id": query_id,
            "mode": config.mode,
            "filtered_captions": orig,
            "rejected_captions": [],
            "replaced_from_pool": [],
            "clip_not_factuality_disclaimer": "CLIP similarity is an alignment proxy, NOT certified entity factuality.",
            "production_authorization": PRODUCTION_AUTHORIZATION_STATUS,
        }

    if config.mode in {"frozen_qfes_span_only", "combined_entity_plus_span"} and span_filter_fn is None:
        # Fixes I02 (P2): never silently degrade span-filtering modes into no-op when callback is absent!
        raise ValueError(f"MISSING_REQUIRED_CALLBACK: mode='{config.mode}' requires a non-None `span_filter_fn`.")

    if config.mode == "frozen_qfes_span_only":
        assert span_filter_fn is not None
        filt = span_filter_fn(orig)
        return {
            "query_id": query_id,
            "mode": config.mode,
            "filtered_captions": filt,
            "rejected_captions": [],
            "replaced_from_pool": [],
            "clip_not_factuality_disclaimer": "CLIP similarity is an alignment proxy, NOT certified entity factuality.",
            "production_authorization": PRODUCTION_AUTHORIZATION_STATUS,
        }

    scored = score_sentence_entity_risk(orig, query_text_sim_fn=query_text_sim_fn, entity_weight=config.entity_weight)
    high_risk_idxs = [
        r["index"]
        for r in scored
        if r["core_entity_visual_sim"] < config.min_entity_visual_sim
        and (
            r["core_entity_consensus"] is None
            or r["core_entity_consensus"] < config.min_entity_consensus
        )
    ]

    if config.mode == "random_matched_budget":
        n_drop = min(len(high_risk_idxs), max(0, k - config.min_surviving_captions))
        h = int(hashlib.sha256(f"{config.random_seed}:{query_id}".encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(h)
        drop_set = set(rng.sample(range(k), n_drop)) if n_drop > 0 else set()
        kept = [c for i, c in enumerate(orig) if i not in drop_set]
        return {
            "query_id": query_id,
            "mode": config.mode,
            "filtered_captions": kept,
            "rejected_captions": [orig[i] for i in sorted(drop_set)],
            "replaced_from_pool": [],
            "risk_trace": scored,
            "production_authorization": PRODUCTION_AUTHORIZATION_STATUS,
        }

    # Sentence-level risk action (`sentence_risk_only` or `combined_entity_plus_span`)
    rejected: list[str] = []
    replaced: list[dict[str, str]] = []
    kept_caps: list[str] = []

    # Prepare backup candidates from existing Top-20 pool (NEVER hallucinating synthetic text!)
    used_lower = {c.strip().lower() for c in orig}
    backups = [str(c) for c in pool_top20_captions if str(c).strip().lower() not in used_lower]
    backup_scored = (
        score_sentence_entity_risk(backups, query_text_sim_fn=query_text_sim_fn, entity_weight=config.entity_weight)
        if backups
        else []
    )
    backup_scored.sort(key=lambda r: r["entity_risk_score"])
    backup_cursor = 0

    if config.action_policy == "keep":
        kept_caps = list(orig)
    elif config.action_policy == "downweight":
        # Demote high-risk sentences to the tail of the prompt
        low_r = [orig[i] for i in range(k) if i not in set(high_risk_idxs)]
        high_r = [orig[i] for i in high_risk_idxs]
        kept_caps = low_r + high_r
    else:
        max_rejectable = max(0, k - config.min_surviving_captions)
        reject_set = set(high_risk_idxs[:max_rejectable])
        for i, cap in enumerate(orig):
            if i not in reject_set:
                kept_caps.append(cap)
                continue
            rejected.append(cap)
            if config.action_policy == "reject_or_replace":
                while backup_cursor < len(backup_scored):
                    cand = backup_scored[backup_cursor]
                    backup_cursor += 1
                    if cand["core_entity_visual_sim"] >= config.min_entity_visual_sim:
                        kept_caps.append(cand["caption"])
                        replaced.append({"rejected": cap, "replacement_from_pool": cand["caption"]})
                        break

    if not kept_caps:
        kept_caps = [orig[0]]

    if config.mode == "combined_entity_plus_span" and span_filter_fn is not None:
        kept_caps = span_filter_fn(kept_caps)

    return {
        "query_id": query_id,
        "mode": config.mode,
        "action_policy": config.action_policy,
        "filtered_captions": kept_caps,
        "rejected_captions": rejected,
        "replaced_from_pool": replaced,
        "risk_trace": scored,
        "clip_not_factuality_disclaimer": "CLIP similarity is an alignment proxy, NOT certified entity factuality.",
        "production_authorization": PRODUCTION_AUTHORIZATION_STATUS,
    }
