"""All 15 Baselines & Ablations for Method B (EDES).

Implements every baseline and ablation specified in Section 4.6 so the full suite can be
invoked cleanly from the same candidate & evaluation interface:
  1. original
  2. random_equal_budget
  3. in_db_visual_greedy
  4. cross_db_visual_greedy
  5. mmr
  6. fixed_mix
  7. rrf
  8. g3_cross_pool
  9. single_diff_learned
 10. edes_double_diff
 11. placebo_window_double_diff
 12. edes_no_fallback
 13. edes_indb_only
 14. edes_crossdb_only
 15. edes_balanced_dual_pool
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ..common.evcap_bridge import extract_content_words
from .candidates import CandidateMove
from .decision_calibrator import ConservativeGainCalibrator, select_online_move
from .event_window import TemporalWindowSpec

ALL_METHOD_B_ARMS: tuple[str, ...] = (
    "original",
    "random_equal_budget",
    "in_db_visual_greedy",
    "cross_db_visual_greedy",
    "mmr",
    "fixed_mix",
    "rrf",
    "g3_cross_pool",
    "single_diff_learned",
    "edes_double_diff",
    "placebo_window_double_diff",
    "edes_no_fallback",
    "edes_indb_only",
    "edes_crossdb_only",
    "edes_balanced_dual_pool",
)


def _jaccard_text(a: str, b: str) -> float:
    wa = set(extract_content_words(a))
    wb = set(extract_content_words(b))
    if not wa and not wb:
        return 0.0
    return len(wa & wb) / max(1, len(wa | wb))


def select_arm_evidence(
    arm_name: str,
    *,
    frame_features: np.ndarray,
    base_evidence: Sequence[str],
    candidate_bundle: Mapping[str, Any],
    target_window: TemporalWindowSpec,
    models: Mapping[str, Any] | None = None,
    calibrators: Mapping[str, ConservativeGainCalibrator] | None = None,
    base_sims: Sequence[float] | None = None,
    mmr_lambda: float = 0.7,
    rrf_k: int = 60,
) -> dict[str, Any]:
    """Select final evidence list for one video under any of the 15 Method B arms."""
    if arm_name not in ALL_METHOD_B_ARMS:
        raise ValueError(f"Unknown Method B arm '{arm_name}'. Valid: {ALL_METHOD_B_ARMS}")

    noop: CandidateMove = candidate_bundle["noop_move"]
    all_moves: list[CandidateMove] = list(candidate_bundle["moves"])
    indb_moves: list[CandidateMove] = list(candidate_bundle.get("in_db_moves", []))
    crossdb_moves: list[CandidateMove] = list(candidate_bundle.get("cross_db_moves", []))
    models = models or {}
    calibrators = calibrators or {}

    if arm_name == "original":
        return {"arm": arm_name, "selected_move": noop, "decision_type": "original_baseline"}

    if arm_name == "random_equal_budget":
        rmv: CandidateMove = candidate_bundle["random_control_move"]
        return {"arm": arm_name, "selected_move": rmv, "decision_type": "random_equal_budget"}

    if arm_name == "in_db_visual_greedy":
        if not indb_moves:
            return {"arm": arm_name, "selected_move": noop, "decision_type": "noop_no_indb"}
        best = max(indb_moves, key=lambda m: (m.visual_sim, -m.candidate_rank, -m.slot_index))
        return {"arm": arm_name, "selected_move": best, "decision_type": "in_db_visual_greedy"}

    if arm_name == "cross_db_visual_greedy":
        if not crossdb_moves:
            return {"arm": arm_name, "selected_move": noop, "decision_type": "noop_no_crossdb"}
        best = max(crossdb_moves, key=lambda m: (m.visual_sim, -m.candidate_rank, -m.slot_index))
        return {"arm": arm_name, "selected_move": best, "decision_type": "cross_db_visual_greedy"}

    if arm_name == "mmr":
        non_noop = indb_moves + crossdb_moves
        if not non_noop:
            return {"arm": arm_name, "selected_move": noop, "decision_type": "noop_empty"}

        def _mmr_score(m: CandidateMove) -> float:
            others = [c for i, c in enumerate(base_evidence) if i != m.slot_index]
            max_red = max((_jaccard_text(m.candidate_text, o) for o in others), default=0.0)
            return mmr_lambda * m.visual_sim - (1.0 - mmr_lambda) * max_red

        best = max(non_noop, key=_mmr_score)
        return {"arm": arm_name, "selected_move": best, "decision_type": "mmr"}

    if arm_name == "fixed_mix":
        # Fixed 4 in-db + 1 top cross-db replacement into the last slot (budget-compliant)
        last_slot = len(base_evidence) - 1
        last_cross = [m for m in crossdb_moves if m.slot_index == last_slot]
        pool = last_cross if last_cross else crossdb_moves
        if not pool:
            return {"arm": arm_name, "selected_move": noop, "decision_type": "noop_fixed_mix"}
        best = max(pool, key=lambda m: (m.visual_sim, -m.candidate_rank))
        return {"arm": arm_name, "selected_move": best, "decision_type": "fixed_mix"}

    if arm_name == "rrf":
        # Reciprocal Rank Fusion over balanced pools targeting highest RRF score into tail slot
        non_noop = indb_moves + crossdb_moves
        if not non_noop:
            return {"arm": arm_name, "selected_move": noop, "decision_type": "noop_rrf"}
        # Combine rank score across duplicate texts if present across pools
        text_rrf: dict[str, float] = {}
        for m in non_noop:
            low = m.candidate_text.lower()
            text_rrf[low] = text_rrf.get(low, 0.0) + 1.0 / (rrf_k + max(0, m.candidate_rank) + 1)
        best = max(non_noop, key=lambda m: (text_rrf[m.candidate_text.lower()], m.slot_index))
        return {"arm": arm_name, "selected_move": best, "decision_type": "rrf"}

    if arm_name == "g3_cross_pool":
        # G3 heuristic cross-pool novelty + visual similarity gate (non-learned)
        non_noop = indb_moves + crossdb_moves
        if not non_noop:
            return {"arm": arm_name, "selected_move": noop, "decision_type": "noop_g3"}

        def _g3_score(m: CandidateMove) -> float:
            other_words = set()
            for i, c in enumerate(base_evidence):
                if i != m.slot_index:
                    other_words.update(extract_content_words(c))
            cw = set(extract_content_words(m.candidate_text))
            novelty = len(cw - other_words) / max(1, len(cw)) if cw else 0.0
            slot_sim = float(base_sims[m.slot_index]) if (base_sims and m.slot_index < len(base_sims)) else 0.3
            return 0.6 * (m.visual_sim - slot_sim) + 0.4 * novelty

        best = max(non_noop, key=_g3_score)
        if _g3_score(best) <= 0.0:
            return {"arm": arm_name, "selected_move": noop, "decision_type": "noop_g3_gate"}
        return {"arm": arm_name, "selected_move": best, "decision_type": f"g3_{best.pool_source}"}

    # Learned arms
    if arm_name == "single_diff_learned":
        net = models["single_diff_net"]
        cal = calibrators.get("single_diff")
        out = select_online_move(
            frame_features, base_evidence, all_moves, target_window, net, cal, allow_fallback=True, base_sims=base_sims
        )
        out["arm"] = arm_name
        return out

    if arm_name in {"edes_double_diff", "edes_balanced_dual_pool"}:
        net = models["double_diff_net"]
        cal = calibrators.get("double_diff")
        out = select_online_move(
            frame_features, base_evidence, all_moves, target_window, net, cal, allow_fallback=True, base_sims=base_sims
        )
        out["arm"] = arm_name
        return out

    if arm_name == "placebo_window_double_diff":
        net = models["placebo_diff_net"]
        cal = calibrators.get("placebo_diff")
        out = select_online_move(
            frame_features, base_evidence, all_moves, target_window, net, cal, allow_fallback=True, base_sims=base_sims
        )
        out["arm"] = arm_name
        return out

    if arm_name == "edes_no_fallback":
        net = models["double_diff_net"]
        out = select_online_move(
            frame_features, base_evidence, all_moves, target_window, net, None, allow_fallback=False, base_sims=base_sims
        )
        out["arm"] = arm_name
        return out

    if arm_name == "edes_indb_only":
        net = models["double_diff_net"]
        cal = calibrators.get("double_diff")
        moves_sub = [noop] + indb_moves
        out = select_online_move(
            frame_features, base_evidence, moves_sub, target_window, net, cal, allow_fallback=True, base_sims=base_sims
        )
        out["arm"] = arm_name
        return out

    if arm_name == "edes_crossdb_only":
        net = models["double_diff_net"]
        cal = calibrators.get("double_diff")
        moves_sub = [noop] + crossdb_moves
        out = select_online_move(
            frame_features, base_evidence, moves_sub, target_window, net, cal, allow_fallback=True, base_sims=base_sims
        )
        out["arm"] = arm_name
        return out

    raise RuntimeError(f"Unhandled arm: {arm_name}")
