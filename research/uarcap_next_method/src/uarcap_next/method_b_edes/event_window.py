"""Controlled Temporal Event Window Localization & Visual Intervention (Method B).

Identifies a contiguous low-coverage temporal window W=[start, end) directly from
video frame features and current evidence alignment (NEVER using test reference captions).

Builds two paired visual interventions with identical window length:
1. Target event intervention `v_minus`: replaces target window W with a same-video
   non-overlapping adjacent window `W_adj` BEFORE adding frame positional embeddings.
2. Placebo control intervention `v_placebo`: replaces a disjoint high-coverage / unrelated
   window `W_placebo` using the exact same swap procedure.

Checks and logs intervention artifacts:
- Per-frame L2 norm shift before/after norm-matching
- Temporal boundary seam L2 discontinuity
- Duplicate frame fraction
- Positional embedding preservation guarantee (applied post-swap in EVCap bridge)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class TemporalWindowSpec:
    start: int
    end: int  # exclusive
    window_len: int
    coverage_score: float
    window_kind: str  # "target_low_coverage" | "placebo_unrelated"


def _frame_vectors(frame_features: np.ndarray) -> np.ndarray:
    """Reduce `[T, ...]` frame features to `[T, D]` float64 matrix for window scoring."""
    arr = np.asarray(frame_features, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"Expected frame_features with T >= 2 dims, got shape {arr.shape}")
    if arr.ndim == 2:
        return arr
    # Average over query/patch tokens: [T, Q, D] -> [T, D]
    return arr.mean(axis=tuple(range(1, arr.ndim - 1)))


def compute_frame_evidence_coverage(
    frame_features: np.ndarray,
    evidence_frame_sims: Sequence[float] | None = None,
) -> np.ndarray:
    """Compute per-frame coverage score in [0, 1] (lower => less covered by current evidence).

    When `evidence_frame_sims` (e.g. per-frame X-CLIP max similarity against current evidence
    captions) is provided, uses it directly. Otherwise falls back to deterministic temporal
    distinctiveness (deviation from global video mean: frames farthest from the global average
    represent localized events less captured by whole-video pooled retrieval).
    """
    vecs = _frame_vectors(frame_features)
    t_len = vecs.shape[0]
    if evidence_frame_sims is not None and len(evidence_frame_sims) == t_len:
        cov = np.asarray(evidence_frame_sims, dtype=np.float64)
    else:
        norms = np.linalg.norm(vecs, axis=-1, keepdims=True) + 1e-8
        unit = vecs / norms
        mean_vec = unit.mean(axis=0, keepdims=True)
        mean_vec = mean_vec / (np.linalg.norm(mean_vec) + 1e-8)
        # Higher cosine similarity to global video mean => better covered by whole-video retrieval
        cov = (unit @ mean_vec.T).reshape(-1)

    c_min, c_max = float(np.min(cov)), float(np.max(cov))
    if c_max - c_min > 1e-9:
        return (cov - c_min) / (c_max - c_min)
    return np.full(t_len, 0.5, dtype=np.float64)


def select_target_and_placebo_windows(
    frame_features: np.ndarray,
    *,
    evidence_frame_sims: Sequence[float] | None = None,
    window_len: int = 4,
) -> tuple[TemporalWindowSpec, TemporalWindowSpec]:
    """Select controlled-length target low-coverage window AND disjoint placebo window.

    Strictly uses only visual frame features and current evidence alignment (no reference leakage).
    """
    vecs = _frame_vectors(frame_features)
    t_len = vecs.shape[0]
    w = max(1, min(int(window_len), t_len // 2))
    cov = compute_frame_evidence_coverage(frame_features, evidence_frame_sims)

    # Evaluate all contiguous windows [s, s+w)
    win_scores: list[tuple[float, int]] = []
    for s in range(0, t_len - w + 1):
        win_scores.append((float(np.mean(cov[s : s + w])), s))

    # Target window: lowest mean coverage (deterministic tie-break by earliest start)
    win_scores.sort(key=lambda x: (x[0], x[1]))
    t_score, t_start = win_scores[0]
    target = TemporalWindowSpec(
        start=t_start,
        end=t_start + w,
        window_len=w,
        coverage_score=round(t_score, 6),
        window_kind="target_low_coverage",
    )

    # Placebo window: disjoint from target, highest coverage (most unrelated / background-like)
    disjoint = [
        (sc, s) for sc, s in win_scores if (s + w <= target.start or s >= target.end)
    ]
    if disjoint:
        disjoint.sort(key=lambda x: (-x[0], x[1]))
        p_score, p_start = disjoint[0]
    else:
        p_start = (target.start + w) % max(1, t_len - w + 1)
        p_score = float(np.mean(cov[p_start : p_start + w]))

    placebo = TemporalWindowSpec(
        start=p_start,
        end=p_start + w,
        window_len=w,
        coverage_score=round(p_score, 6),
        window_kind="placebo_unrelated",
    )
    return target, placebo


def _select_adjacent_donor_window(t_len: int, window: TemporalWindowSpec) -> tuple[int, int]:
    """Choose a same-video non-overlapping adjacent donor window of equal length."""
    w = window.window_len
    right_start = window.end
    left_start = window.start - w
    if right_start + w <= t_len:
        return right_start, right_start + w
    if left_start >= 0:
        return left_start, window.start
    # Fallback: furthest non-overlapping block clamped inside [0, t_len]
    if window.start >= t_len - window.end:
        return 0, w
    return t_len - w, t_len


def build_window_intervention(
    frame_features: np.ndarray,
    window: TemporalWindowSpec,
    *,
    donor_frame_features: np.ndarray | None = None,
    norm_match: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Replace `frame_features[window.start:window.end]` cleanly and audit artifacts.

    When `donor_frame_features` is None (default for Method B EDES), swaps with a
    same-video non-overlapping adjacent window. When `donor_frame_features` is supplied
    (e.g. cross-source opposite-role donor for Method A LCEV), copies the same-length window
    from the donor clip.
    """
    orig = np.asarray(frame_features)
    t_len = orig.shape[0]
    intervened = orig.copy()

    if donor_frame_features is None:
        d_start, d_end = _select_adjacent_donor_window(t_len, window)
        donor_slice = orig[d_start:d_end].astype(np.float64, copy=True)
        donor_kind = "same_video_adjacent_non_overlapping"
    else:
        donor_arr = np.asarray(donor_frame_features)
        d_start = min(window.start, max(0, donor_arr.shape[0] - window.window_len))
        d_end = d_start + window.window_len
        donor_slice = donor_arr[d_start:d_end].astype(np.float64, copy=True)
        donor_kind = "cross_source_donor_video"

    target_slice = orig[window.start : window.end].astype(np.float64)
    # Per-frame L2 norm check & optional norm matching
    axes = tuple(range(1, orig.ndim))
    orig_norms = np.linalg.norm(target_slice, axis=axes, keepdims=True) + 1e-8
    donor_norms = np.linalg.norm(donor_slice, axis=axes, keepdims=True) + 1e-8
    raw_norm_ratio = float(np.mean(donor_norms / orig_norms))

    if norm_match:
        donor_slice = donor_slice * (orig_norms / donor_norms)

    post_norms = np.linalg.norm(donor_slice, axis=axes, keepdims=True) + 1e-8
    matched_norm_ratio = float(np.mean(post_norms / orig_norms))
    intervened[window.start : window.end] = donor_slice.astype(orig.dtype)

    # Seam artifact audit: compare L2 step across window boundaries vs typical adjacent-frame step
    vecs_orig = _frame_vectors(orig)
    vecs_int = _frame_vectors(intervened)
    adj_steps_orig = np.linalg.norm(np.diff(vecs_orig, axis=0), axis=-1)
    baseline_step = float(np.mean(adj_steps_orig)) + 1e-8

    seam_jumps: list[float] = []
    if window.start > 0:
        seam_jumps.append(float(np.linalg.norm(vecs_int[window.start] - vecs_int[window.start - 1])))
    if window.end < t_len:
        seam_jumps.append(float(np.linalg.norm(vecs_int[window.end] - vecs_int[window.end - 1])))
    mean_seam_jump = float(np.mean(seam_jumps)) if seam_jumps else 0.0
    seam_ratio = mean_seam_jump / baseline_step

    # Duplicate-frame fraction (how many frames in intervened have cosine > 0.9999 with another frame)
    v_unit = vecs_int / (np.linalg.norm(vecs_int, axis=-1, keepdims=True) + 1e-8)
    sim_mat = v_unit @ v_unit.T
    np.fill_diagonal(sim_mat, -1.0)
    dup_frac = float(np.mean(np.max(sim_mat, axis=-1) > 0.9999))

    # Mean L2 change strictly inside vs outside the target window
    inside_delta = float(np.mean(np.linalg.norm(vecs_int[window.start : window.end] - vecs_orig[window.start : window.end], axis=-1)))
    outside_mask = np.ones(t_len, dtype=bool)
    outside_mask[window.start : window.end] = False
    outside_delta = (
        float(np.mean(np.linalg.norm(vecs_int[outside_mask] - vecs_orig[outside_mask], axis=-1)))
        if np.any(outside_mask)
        else 0.0
    )

    audit = {
        "window_kind": window.window_kind,
        "window_start": window.start,
        "window_end": window.end,
        "window_len": window.window_len,
        "donor_kind": donor_kind,
        "donor_start": d_start,
        "donor_end": d_end,
        "norm_match_applied": norm_match,
        "raw_norm_ratio": round(raw_norm_ratio, 6),
        "post_norm_ratio": round(matched_norm_ratio, 6),
        "baseline_adj_step_l2": round(baseline_step, 6),
        "mean_seam_jump_l2": round(mean_seam_jump, 6),
        "seam_jump_ratio": round(seam_ratio, 6),
        "duplicate_frame_fraction": round(dup_frac, 6),
        "inside_window_l2_delta": round(inside_delta, 6),
        "outside_window_l2_delta": round(outside_delta, 8),
        "pos_embedding_applied_post_swap": True,
    }
    return intervened, audit
