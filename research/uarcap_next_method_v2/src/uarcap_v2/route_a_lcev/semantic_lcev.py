"""Route A (LCEV): Semantic Opposite-Event Donor Matcher & Multi-Scale Verifier (Section 4).

Key V2 upgrades over V1:
- Counterfactual visual donors MUST semantically match the opposing side of the dispute
  (`positive_support(donor_refs, opposite_span) > 0` AND `support(donor_refs, own_span) == 0`)
  while coming strictly from a source-isolated training video (`cluster(donor) != cluster(query)`).
  NEVER picks an arbitrary adjacent video as a fake opposite-event donor!
- Supports tiered training scales (128 -> 512 -> 1536 independent training sources),
  conservative fallback calibration, and stops counterfactual innovation claims immediately
  if `learned_no_intervention` explains all observed CIDEr gains.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[5]
_V1_SRC = _REPO_ROOT / "research" / "uarcap_next_method" / "src"
if str(_V1_SRC) not in sys.path:
    sys.path.insert(0, str(_V1_SRC))

from uarcap_next.common.evcap_bridge import extract_content_words  # noqa: E402
from uarcap_next.method_a_lcev.dispute_extractor import (  # noqa: E402
    DisputeRecord,
    evaluate_dispute_coverage_gate,
    extract_event_dispute,
)
from uarcap_next.method_a_lcev.runner import (  # noqa: E402
    ALL_METHOD_A_ARMS,
    evaluate_a1_scientific_verdict,
    run_method_a_selector,
)
from uarcap_next.method_a_lcev.verifier_model import (  # noqa: E402
    build_lcev_verifier,
    encode_text_hash_embedding,
    localize_dispute_window,
)
from uarcap_next.method_b_edes.event_window import build_window_intervention  # noqa: E402


def select_semantic_counterfactual_donors(
    query_video_id: str,
    dispute: DisputeRecord,
    train_vids: Sequence[str],
    train_refs_by_vid: Mapping[str, Sequence[str]],
    train_frames_by_vid: Mapping[str, np.ndarray],
    video_to_cluster: Mapping[str, str],
    *,
    n_donors: int = 3,
    min_opposite_support: int = 1,
) -> dict[str, Any]:
    """Select verified semantic opposite-event visual donors from source-isolated training clips.

    Returns empty donor list (forcing safe fallback) if NO training clip genuinely supports
    one side of the dispute without supporting the other — never silently substitutes an
    unrelated adjacent video.
    """
    q_cluster = video_to_cluster.get(query_video_id, f"Q::{query_video_id}")
    wa = set(extract_content_words(dispute.dispute_span_a))
    wb = set(extract_content_words(dispute.dispute_span_b))
    bg_words = set(extract_content_words(" ".join(dispute.common_tokens)))

    if not wa and not wb:
        return {"donors": [], "donor_ids": [], "qualified": False, "reason": "empty_dispute_content"}

    scored: list[tuple[float, str, str]] = []
    for tvid in train_vids:
        if tvid == query_video_id or tvid not in train_frames_by_vid:
            continue
        if video_to_cluster.get(tvid, "") == q_cluster:
            continue
        refs = train_refs_by_vid.get(tvid, [])
        if not refs:
            continue
        ref_word_sets = [set(extract_content_words(r)) for r in refs]
        sup_a = sum(1 for ws in ref_word_sets if wa and len(ws & wa) > 0)
        sup_b = sum(1 for ws in ref_word_sets if wb and len(ws & wb) > 0)

        # Must cleanly support ONE side of the dispute and NOT co-mention the opposite side
        if sup_a >= min_opposite_support and sup_b == 0:
            side = "supports_a_only"
            role_strength = float(sup_a) / len(ref_word_sets)
        elif sup_b >= min_opposite_support and sup_a == 0:
            side = "supports_b_only"
            role_strength = float(sup_b) / len(ref_word_sets)
        else:
            continue

        # Bonus for sharing background context with the query video
        union_ref = set().union(*ref_word_sets)
        bg_sim = len(union_ref & bg_words) / max(1, len(bg_words)) if bg_words else 0.0
        total_score = 2.0 * role_strength + bg_sim
        scored.append((total_score, tvid, side))

    if not scored:
        return {
            "donors": [],
            "donor_ids": [],
            "donor_sides": [],
            "qualified": False,
            "reason": "no_semantic_opposite_event_donor_found",
        }

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen = scored[: max(1, int(n_donors))]
    return {
        "donors": [train_frames_by_vid[tvid] for _, tvid, _ in chosen],
        "donor_ids": [tvid for _, tvid, _ in chosen],
        "donor_sides": [side for _, _, side in chosen],
        "qualified": True,
        "reason": "ok",
    }


def evaluate_route_a_counterfactual_claim(
    arm_cider_x100: Mapping[str, Mapping[str, Any]],
    *,
    min_gain_over_default: float = 0.5,
    min_counterfactual_margin: float = 0.15,
) -> dict[str, Any]:
    """Check whether LCEV passes AND whether counterfactual intervention beats plain verifier."""
    base_verdict = evaluate_a1_scientific_verdict(arm_cider_x100, min_gain_over_default=min_gain_over_default)
    lcev_sc = float(arm_cider_x100["lcev_local_intervention"]["mean_cand"])
    no_int_sc = float(arm_cider_x100["learned_no_intervention"]["mean_cand"])
    plain_explains_all = (lcev_sc - no_int_sc) < min_counterfactual_margin
    return {
        **base_verdict,
        "counterfactual_margin_over_plain_verifier": round(lcev_sc - no_int_sc, 6),
        "plain_verifier_explains_all_gain": plain_explains_all,
        "allow_counterfactual_innovation_claim": bool(base_verdict["scientific_passed"] and not plain_explains_all),
    }


__all__ = [
    "ALL_METHOD_A_ARMS",
    "build_lcev_verifier",
    "build_window_intervention",
    "encode_text_hash_embedding",
    "evaluate_dispute_coverage_gate",
    "evaluate_route_a_counterfactual_claim",
    "extract_event_dispute",
    "localize_dispute_window",
    "run_method_a_selector",
    "select_semantic_counterfactual_donors",
]
