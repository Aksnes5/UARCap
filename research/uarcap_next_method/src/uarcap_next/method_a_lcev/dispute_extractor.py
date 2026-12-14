"""Multi-Word, Multi-Argument & Full-Event Dispute Extractor (Method A: LCEV).

Explicitly handles multi-word spans, subject/action/object role disagreements, and full-event
clause disagreements (NEVER restricting to single-word substitutions, whose empirical ceiling
is only +0.301 CIDEr).

Scientific discipline:
- Never treats absence of a word from references as proof of hallucination.
- All unaligned / identical / abstained videos fall back to the default caption and remain
  in the full evaluation denominator.
- Coverage gate checks whether the eligible multi-word/event dispute scope has ideal selection
  ceiling >= 1.0 CIDEr x100 before committing GPU training budget.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from ..common.evcap_bridge import extract_content_words

COMMON_VERBS = frozenset(
    {
        "playing", "walking", "running", "talking", "speaking", "singing", "dancing",
        "cooking", "eating", "drinking", "driving", "riding", "jumping", "swimming",
        "fighting", "punching", "kicking", "throwing", "catching", "holding", "cutting",
        "showing", "making", "doing", "sitting", "standing", "lying", "watching",
        "looking", "smiling", "laughing", "crying", "reading", "writing", "drawing",
        "painting", "washing", "cleaning", "opening", "closing", "pushing", "pulling",
        "chasing", "following", "helping", "teaching", "interviewing", "performing",
        "play", "plays", "walk", "walks", "run", "runs", "talk", "talks", "speak",
        "speaks", "sing", "sings", "dance", "dances", "cook", "cooks", "eat", "eats",
        "drive", "drives", "ride", "rides", "hit", "hits", "hitting", "kick", "kicks",
        "chase", "chases", "attack", "attacks", "hug", "hugs", "hugging", "feed", "feeds",
    }
)


@dataclass(frozen=True)
class SVORoles:
    subject: str
    action: str
    obj: str


@dataclass(frozen=True)
class DisputeRecord:
    video_id: str
    caption_a: str
    caption_b: str
    common_tokens: tuple[str, ...]
    dispute_span_a: str
    dispute_span_b: str
    dispute_span_len: int
    dispute_type: str  # "identical" | "single_word_diff" | "multi_word_span" | "multi_argument_role" | "full_event_clause"
    roles_a: SVORoles
    roles_b: SVORoles
    eligible: bool
    ineligible_reason: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["common_tokens"] = list(self.common_tokens)
        return d


def extract_svo_roles(caption: str) -> SVORoles:
    """Lightweight deterministic Subject-Action-Object parser for English video captions."""
    tokens = re.findall(r"[a-z0-9']+", caption.lower())
    action_idx = -1
    for i, tok in enumerate(tokens):
        if tok in COMMON_VERBS or (tok.endswith("ing") and len(tok) > 4):
            action_idx = i
            break
    if action_idx == -1:
        content = extract_content_words(caption)
        subj = content[0] if content else ""
        obj = " ".join(content[1:3]) if len(content) > 1 else ""
        return SVORoles(subject=subj, action="", obj=obj)

    subj_words = extract_content_words(" ".join(tokens[:action_idx]))
    obj_words = extract_content_words(" ".join(tokens[action_idx + 1 :]))
    return SVORoles(
        subject=" ".join(subj_words[-2:]) if subj_words else "",
        action=tokens[action_idx],
        obj=" ".join(obj_words[:3]) if obj_words else "",
    )


def extract_event_dispute(
    video_id: str,
    caption_a: str,
    caption_b: str,
) -> DisputeRecord:
    """Extract multi-word, multi-argument, or full-event dispute between captions `a` and `b`."""
    ca = str(caption_a).strip()
    cb = str(caption_b).strip()
    toks_a = re.findall(r"[a-z0-9']+", ca.lower())
    toks_b = re.findall(r"[a-z0-9']+", cb.lower())

    roles_a = extract_svo_roles(ca)
    roles_b = extract_svo_roles(cb)

    if toks_a == toks_b or not toks_a or not toks_b:
        return DisputeRecord(
            video_id=video_id,
            caption_a=ca,
            caption_b=cb,
            common_tokens=tuple(toks_a),
            dispute_span_a="",
            dispute_span_b="",
            dispute_span_len=0,
            dispute_type="identical",
            roles_a=roles_a,
            roles_b=roles_b,
            eligible=False,
            ineligible_reason="identical_or_empty_candidates",
        )

    sm = difflib.SequenceMatcher(None, toks_a, toks_b)
    common: list[str] = []
    diff_a: list[str] = []
    diff_b: list[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            common.extend(toks_a[i1:i2])
        else:
            diff_a.extend(toks_a[i1:i2])
            diff_b.extend(toks_b[j1:j2])

    span_a = " ".join(diff_a).strip()
    span_b = " ".join(diff_b).strip()
    content_diff_a = extract_content_words(span_a)
    content_diff_b = extract_content_words(span_b)
    span_len = max(len(diff_a), len(diff_b))

    if not content_diff_a and not content_diff_b:
        return DisputeRecord(
            video_id=video_id,
            caption_a=ca,
            caption_b=cb,
            common_tokens=tuple(common),
            dispute_span_a=span_a,
            dispute_span_b=span_b,
            dispute_span_len=span_len,
            dispute_type="function_word_only",
            roles_a=roles_a,
            roles_b=roles_b,
            eligible=False,
            ineligible_reason="only_stopwords_or_punctuation_differ",
        )

    # Determine role differences across subject / action / object
    role_diffs = sum(
        [
            roles_a.subject != roles_b.subject,
            roles_a.action != roles_b.action,
            roles_a.obj != roles_b.obj,
        ]
    )
    common_content = extract_content_words(" ".join(common))

    if len(common_content) == 0:
        dtype = "full_event_clause"
    elif role_diffs >= 2:
        dtype = "multi_argument_role"
    elif span_len >= 2:
        dtype = "multi_word_span"
    else:
        dtype = "single_word_diff"

    return DisputeRecord(
        video_id=video_id,
        caption_a=ca,
        caption_b=cb,
        common_tokens=tuple(common),
        dispute_span_a=span_a,
        dispute_span_b=span_b,
        dispute_span_len=span_len,
        dispute_type=dtype,
        roles_a=roles_a,
        roles_b=roles_b,
        eligible=True,
        ineligible_reason="",
    )


def evaluate_dispute_coverage_gate(
    video_ids: Sequence[str],
    captions_a: Mapping[str, str],
    captions_b: Mapping[str, str],
    cider_a_x100: Mapping[str, float],
    cider_b_x100: Mapping[str, float],
    *,
    min_oracle_ceiling_cider: float = 1.0,
) -> dict[str, Any]:
    """Compute Stage A0 coverage and ideal-selection ceiling gate on full denominator.

    If eligible dispute ceiling < `min_oracle_ceiling_cider` (default 1.0 CIDEr x100),
    Method A stops early (`FAILED_SCIENTIFIC`) instead of wasting GPU training hours.
    Note: Oracle ceiling is strictly a feasibility upper bound, NEVER an end-to-end result.
    """
    disputes: dict[str, DisputeRecord] = {}
    type_counts: dict[str, int] = {}
    base_scores: list[float] = []
    oracle_scores: list[float] = []
    oracle_single_word_only: list[float] = []

    for vid in video_ids:
        rec = extract_event_dispute(vid, captions_a.get(vid, ""), captions_b.get(vid, ""))
        disputes[vid] = rec
        type_counts[rec.dispute_type] = type_counts.get(rec.dispute_type, 0) + 1

        sa = float(cider_a_x100.get(vid, 0.0))
        sb = float(cider_b_x100.get(vid, 0.0))
        base_scores.append(sa)
        if rec.eligible:
            oracle_scores.append(max(sa, sb))
        else:
            oracle_scores.append(sa)
        if rec.dispute_type == "single_word_diff":
            oracle_single_word_only.append(max(sa, sb))
        else:
            oracle_single_word_only.append(sa)

    n_total = max(1, len(video_ids))
    n_eligible = sum(1 for r in disputes.values() if r.eligible)
    mean_base = float(np.mean(base_scores)) if base_scores else 0.0
    mean_oracle = float(np.mean(oracle_scores)) if oracle_scores else 0.0
    ceiling_gain = mean_oracle - mean_base
    single_word_ceiling = (float(np.mean(oracle_single_word_only)) - mean_base) if oracle_single_word_only else 0.0

    passed = ceiling_gain >= min_oracle_ceiling_cider
    return {
        "gate_passed": passed,
        "status": "PASS" if passed else "FAILED_SCIENTIFIC",
        "min_oracle_ceiling_cider": min_oracle_ceiling_cider,
        "n_videos_full_denominator": len(video_ids),
        "n_eligible_disputes": n_eligible,
        "eligible_rate": round(n_eligible / n_total, 6),
        "dispute_type_counts": dict(sorted(type_counts.items())),
        "base_mean_cider_x100": round(mean_base, 6),
        "eligible_oracle_ceiling_gain_cider_x100": round(ceiling_gain, 6),
        "single_word_only_ceiling_gain_cider_x100": round(single_word_ceiling, 6),
        "note": "Oracle ceiling is a feasibility gate upper bound only, NEVER an end-to-end method score.",
        "disputes": disputes,
    }
