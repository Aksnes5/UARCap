"""Method A (LCEV) Full 9-Arm Runner, Source-Isolated Training Donor Pool & Scientific Verdict (P1-8).

Fixes P1-8:
- Counterfactual visual donors are selected strictly from a source-isolated TRAINING
  prototype pool (`select_source_isolated_training_donors`), preferring training videos
  whose caption aligns with the opposing hypothesis while guaranteeing `cluster(donor) != cluster(query)`.
  NEVER uses `dev_vids[i+1]` as a semantic counterfactual donor!
- `evaluate_a1_scientific_verdict` renders an honest PASS vs FAILED_SCIENTIFIC verdict
  comparing `lcev_local_intervention` against `default_caption`, `learned_no_intervention`,
  `random_window_intervention`, and `in_db_two_decode_control`.
"""

from __future__ import annotations

import random
from typing import Any, Mapping, Sequence

import numpy as np

from ..common.evcap_bridge import extract_content_words
from .dispute_extractor import extract_event_dispute
from .verifier_model import (
    NumpyLCEVVerifier,
    TorchLCEVVerifier,
    encode_text_hash_embedding,
    localize_dispute_window,
)

ALL_METHOD_A_ARMS: tuple[str, ...] = (
    "default_caption",
    "random_choice",
    "text_confidence",
    "xclip_similarity",
    "plain_visual_match",
    "learned_no_intervention",
    "random_window_intervention",
    "lcev_local_intervention",
    "in_db_two_decode_control",
)


def select_source_isolated_training_donors(
    query_video_id: str,
    dispute_span_a: str,
    dispute_span_b: str,
    train_prototype_vids: Sequence[str],
    train_captions_by_vid: Mapping[str, str],
    train_frames_by_vid: Mapping[str, np.ndarray],
    video_to_cluster: Mapping[str, str],
    *,
    n_donors: int = 3,
) -> tuple[list[np.ndarray], list[str]]:
    """Select counterfactual visual donors strictly from source-isolated training prototypes.

    Excludes the query video and all videos in the query's `source_cluster`, prioritizing
    training prototypes whose captions share content vocabulary with one side of the dispute
    without matching the other (opposite-role / contrasting-event prototypes).
    """
    q_cluster = video_to_cluster.get(query_video_id, f"Q::{query_video_id}")
    wa = set(extract_content_words(dispute_span_a))
    wb = set(extract_content_words(dispute_span_b))
    dispute_union = wa | wb

    scored: list[tuple[float, str]] = []
    for tvid in train_prototype_vids:
        if tvid == query_video_id or tvid not in train_frames_by_vid:
            continue
        if video_to_cluster.get(tvid, "") == q_cluster:
            continue
        tw = set(extract_content_words(train_captions_by_vid.get(tvid, "")))
        # Prefer prototypes with asymmetric contrast (matches one side or distinct non-overlapping event)
        ov_a = len(tw & wa)
        ov_b = len(tw & wb)
        asymmetry = abs(ov_a - ov_b)
        distinctness = 1.0 if len(tw & dispute_union) == 0 else 0.0
        score = float(asymmetry) + 0.25 * distinctness
        scored.append((score, tvid))

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen_ids = [tvid for _, tvid in scored[: max(1, int(n_donors))]]
    return [train_frames_by_vid[tvid] for tvid in chosen_ids], chosen_ids


def evaluate_a1_scientific_verdict(
    arm_cider_x100: Mapping[str, Mapping[str, Any]],
    *,
    min_gain_over_default: float = 0.5,
) -> dict[str, Any]:
    """Honest scientific verdict for Stage A1 (LCEV) instead of unconditional PASS."""
    def _mean(arm: str) -> float:
        return float(arm_cider_x100[arm]["mean_cand"])

    default_sc = _mean("default_caption")
    lcev_sc = _mean("lcev_local_intervention")
    no_int_sc = _mean("learned_no_intervention")
    rand_win_sc = _mean("random_window_intervention")
    indb_2dec_sc = _mean("in_db_two_decode_control")

    checks = {
        "lcev_beats_default_by_margin": (lcev_sc - default_sc) >= min_gain_over_default,
        "lcev_beats_learned_no_intervention": lcev_sc > no_int_sc,
        "lcev_beats_random_window_intervention": lcev_sc > rand_win_sc,
        "lcev_beats_matched_2decode_indb_control": lcev_sc > indb_2dec_sc,
    }
    passed = all(checks.values())
    return {
        "scientific_passed": passed,
        "scientific_outcome": "PASS" if passed else "FAILED_SCIENTIFIC_LCEV_NO_ADVANTAGE",
        "default_cider_x100": round(default_sc, 6),
        "lcev_cider_x100": round(lcev_sc, 6),
        "learned_no_intervention_cider_x100": round(no_int_sc, 6),
        "random_window_cider_x100": round(rand_win_sc, 6),
        "in_db_two_decode_cider_x100": round(indb_2dec_sc, 6),
        "checks": checks,
    }


def run_method_a_selector(
    arm_name: str,
    video_ids: Sequence[str],
    captions_a: Mapping[str, str],
    captions_b: Mapping[str, str],
    frame_features_by_vid: Mapping[str, np.ndarray],
    *,
    text_conf_a: Mapping[str, float] | None = None,
    text_conf_b: Mapping[str, float] | None = None,
    xclip_sim_a: Mapping[str, float] | None = None,
    xclip_sim_b: Mapping[str, float] | None = None,
    captions_indb_alt: Mapping[str, str] | None = None,
    verifier_no_int: TorchLCEVVerifier | NumpyLCEVVerifier | None = None,
    verifier_lcev: TorchLCEVVerifier | NumpyLCEVVerifier | None = None,
    donor_map: Mapping[str, Sequence[np.ndarray]] | None = None,
    decision_threshold: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Select final caption per video for any Method A arm over the full denominator."""
    if arm_name not in ALL_METHOD_A_ARMS:
        raise ValueError(f"Unknown Method A arm '{arm_name}'.")

    rng = random.Random(seed)
    preds: dict[str, str] = {}
    n_switched = 0
    n_eligible = 0

    for vid in video_ids:
        ca = str(captions_a.get(vid, "")).strip()
        cb = (
            str(captions_indb_alt.get(vid, ca)).strip()
            if (arm_name == "in_db_two_decode_control" and captions_indb_alt is not None)
            else str(captions_b.get(vid, ca)).strip()
        )
        disp = extract_event_dispute(vid, ca, cb)
        if not disp.eligible or arm_name == "default_caption":
            preds[vid] = ca
            continue

        n_eligible += 1
        choose_b = False
        frames = frame_features_by_vid[vid]
        ea = encode_text_hash_embedding(ca)
        eb = encode_text_hash_embedding(cb)

        if arm_name == "random_choice":
            choose_b = rng.random() >= 0.5
        elif arm_name == "text_confidence":
            choose_b = float((text_conf_b or {}).get(vid, 0.0)) > float((text_conf_a or {}).get(vid, 0.0))
        elif arm_name == "xclip_similarity":
            choose_b = float((xclip_sim_b or {}).get(vid, 0.0)) > float((xclip_sim_a or {}).get(vid, 0.0))
        elif arm_name == "plain_visual_match":
            f_mean = frames.mean(axis=tuple(range(frames.ndim - 1)))
            d = min(len(f_mean), len(ea))
            sa = float(np.dot(f_mean[:d], ea[:d]))
            sb = float(np.dot(f_mean[:d], eb[:d]))
            choose_b = sb > sa
        elif arm_name == "learned_no_intervention":
            assert verifier_no_int is not None
            choose_b = verifier_no_int.score_diff(frames, ea, eb) > decision_threshold
        elif arm_name == "random_window_intervention":
            assert verifier_lcev is not None
            _, bg_win = localize_dispute_window(frames, ea, eb)
            donors = list((donor_map or {}).get(vid, []))
            res = verifier_lcev.score_counterfactual_gain(frames, ea, eb, bg_win, donors)
            choose_b = res["G"] > decision_threshold
        elif arm_name in {"lcev_local_intervention", "in_db_two_decode_control"}:
            assert verifier_lcev is not None
            disp_win, _ = localize_dispute_window(frames, ea, eb)
            donors = list((donor_map or {}).get(vid, []))
            res = verifier_lcev.score_counterfactual_gain(frames, ea, eb, disp_win, donors)
            choose_b = res["G"] > decision_threshold

        if choose_b:
            preds[vid] = cb
            n_switched += 1
        else:
            preds[vid] = ca

    return {
        "arm": arm_name,
        "predictions": preds,
        "n_videos_full_denominator": len(video_ids),
        "n_eligible_disputes": n_eligible,
        "n_switched_to_b": n_switched,
        "switch_rate_full_denominator": round(n_switched / max(1, len(video_ids)), 6),
    }
