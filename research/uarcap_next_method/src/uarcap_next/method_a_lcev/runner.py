"""Method A (LCEV) Full 8-Baseline + Matched 2-Decode Control Runner.

Compares all required baselines on the exact same candidate pairs `(a, b)` over the
full video denominator (ineligible / abstained videos keep `caption_a`):
  1. default_caption
  2. random_choice
  3. text_confidence
  4. xclip_similarity
  5. plain_visual_match
  6. learned_no_intervention
  7. random_window_intervention
  8. lcev_local_intervention
  + in_db_two_decode_control (matched 2-decode candidate budget using in-db only!)
"""

from __future__ import annotations

import random
from typing import Any, Mapping, Sequence

import numpy as np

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
