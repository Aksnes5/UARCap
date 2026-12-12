"""Work Package G4 (Candidate Reserve): Pool-Invariant & Dev-Calibrated Standardization for QFES.

Motivation (Codex Independent Cross-Audit `SUPPORT_PROBE_40.json`, 2026-12-12):
    In frozen QFES (`F5 = 0.65 * Z(V) + 0.35 * Z(S)`), `Z(·)` standardizes span scores strictly
    within the active query's current Top-k removable candidate set. When expanding from `k=5` to
    `k=7`, Codex observed on 40 public cases that:
      - 174 / 174 shared spans had UNCHANGED raw support scores `S`;
      - 173 / 174 shared spans CHANGED their standardized score `Z(S)` solely because newly added
        rank-6/7 candidate spans shifted the within-query mean and standard deviation!

    This module provides strictly isolated, disabled-by-default candidate standardization schemes
    to test whether candidate-set-dependent standardization contributes to F5's instability across
    `k=5` vs `k=7`:
      1. `within_query_k_dependent`        — reproduces current frozen QFES within-k z-scoring.
      2. `fixed_pool_top20_standardization` — standardizes using the fixed query Top-20 span pool
                                             (100% invariant to `k` for all shared spans!).
      3. `dev300_frozen_scale_calibration`  — standardizes using global `(mean, std)` frozen strictly
                                             on `dev300` (forbids `test*` splits; 100% invariant to `k`!).

Strict Isolation:
    - `ENABLED_BY_DEFAULT = False`
    - `PRODUCTION_AUTHORIZATION_STATUS = "NOT_AUTHORIZED_FOR_PRODUCTION"`
    - Does NOT modify frozen P2 QFES code or production DAG!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

ENABLED_BY_DEFAULT = False
PRODUCTION_AUTHORIZATION_STATUS = "NOT_AUTHORIZED_FOR_PRODUCTION"


@dataclass(frozen=True)
class DevFrozenSignalScale:
    """Global signal standardization parameters fitted STRICTLY on dev300."""

    visual_mean: float
    visual_std: float
    support_mean: float
    support_std: float
    calibration_split: str = "dev300"


@dataclass(frozen=True)
class G4StandardizationConfig:
    enabled: bool = False  # Strictly disabled by default!
    mode: str = "fixed_pool_top20_standardization"  # within_query_k_dependent | fixed_pool_top20_standardization | dev300_frozen_scale_calibration
    alpha: float = 0.65
    z_clip: float = 3.0


def fit_dev300_signal_scale(
    dev_visual_scores: Sequence[float],
    dev_support_scores: Sequence[float],
    split_name: str = "dev300",
) -> DevFrozenSignalScale:
    """Fit global `(mean, std)` strictly on dev300 (forbids test2690/test2990 calibration!)."""
    if "test" in split_name.lower():
        raise ValueError(f"FORBIDDEN_TEST_CALIBRATION: cannot fit G4 signal scale on '{split_name}'")
    v = np.asarray(list(dev_visual_scores), dtype=np.float64)
    s = np.asarray(list(dev_support_scores), dtype=np.float64)
    if v.size == 0 or s.size == 0:
        raise ValueError("Empty signal vectors supplied to fit_dev300_signal_scale")
    return DevFrozenSignalScale(
        visual_mean=float(np.mean(v)),
        visual_std=max(float(np.std(v)), 1e-6),
        support_mean=float(np.mean(s)),
        support_std=max(float(np.std(s)), 1e-6),
        calibration_split=split_name,
    )


def _z_apply(vals: Sequence[float], mean: float, std: float, clip: float) -> list[float]:
    if not vals:
        return []
    if std < 1e-8:
        return [0.0 for _ in vals]
    return [float(np.clip((float(x) - mean) / std, -clip, clip)) for x in vals]


def score_spans_with_standardization(
    *,
    span_ids: Sequence[str],
    visual_raw: Sequence[float],
    support_raw: Sequence[float],
    config: G4StandardizationConfig,
    pool_visual_raw: Sequence[float] | None = None,
    pool_support_raw: Sequence[float] | None = None,
    dev_scale: DevFrozenSignalScale | None = None,
) -> dict[str, Any]:
    """Compute standardized `(v_z, s_z, joint)` under the chosen candidate standardization regime."""
    if not (len(span_ids) == len(visual_raw) == len(support_raw)):
        raise ValueError("span_ids, visual_raw, and support_raw must have identical lengths")

    v_arr = np.asarray(list(visual_raw), dtype=np.float64)
    s_arr = np.asarray(list(support_raw), dtype=np.float64)

    if config.mode == "within_query_k_dependent":
        v_mean, v_std = (float(np.mean(v_arr)), float(np.std(v_arr))) if v_arr.size else (0.0, 0.0)
        s_mean, s_std = (float(np.mean(s_arr)), float(np.std(s_arr))) if s_arr.size else (0.0, 0.0)
    elif config.mode == "fixed_pool_top20_standardization":
        if pool_visual_raw is None or pool_support_raw is None or not pool_visual_raw or not pool_support_raw:
            raise ValueError("fixed_pool_top20_standardization requires non-empty pool_visual_raw and pool_support_raw")
        pv = np.asarray(list(pool_visual_raw), dtype=np.float64)
        ps = np.asarray(list(pool_support_raw), dtype=np.float64)
        v_mean, v_std = float(np.mean(pv)), float(np.std(pv))
        s_mean, s_std = float(np.mean(ps)), float(np.std(ps))
    elif config.mode == "dev300_frozen_scale_calibration":
        if dev_scale is None:
            raise ValueError("dev300_frozen_scale_calibration requires DevFrozenSignalScale fitted on dev300")
        v_mean, v_std = dev_scale.visual_mean, dev_scale.visual_std
        s_mean, s_std = dev_scale.support_mean, dev_scale.support_std
    else:
        raise ValueError(f"Unsupported G4 standardization mode: {config.mode}")

    v_z = _z_apply(visual_raw, v_mean, v_std, config.z_clip)
    s_z = _z_apply(support_raw, s_mean, s_std, config.z_clip)
    rows: dict[str, dict[str, float]] = {}
    for sid, vr, sr, vz, sz in zip(span_ids, visual_raw, support_raw, v_z, s_z):
        rows[str(sid)] = {
            "visual_raw": float(vr),
            "support_raw": float(sr),
            "visual_z": vz,
            "support_z": sz,
            "joint_score": float(config.alpha * vz + (1.0 - config.alpha) * sz),
        }

    return {
        "mode": config.mode,
        "alpha": config.alpha,
        "z_clip": config.z_clip,
        "reference_stats": {
            "visual_mean": round(v_mean, 6),
            "visual_std": round(v_std, 6),
            "support_mean": round(s_mean, 6),
            "support_std": round(s_std, 6),
        },
        "scores_by_span_id": rows,
        "production_authorization": PRODUCTION_AUTHORIZATION_STATUS,
    }


def measure_cross_k_standardization_drift(
    res_k5: Mapping[str, Any],
    res_k7: Mapping[str, Any],
    atol: float = 1e-9,
) -> dict[str, Any]:
    """Measure how many shared spans between k=5 and k=7 shifted in `support_z`, `visual_z`, or `joint_score`."""
    m5 = res_k5["scores_by_span_id"]
    m7 = res_k7["scores_by_span_id"]
    shared = sorted(set(m5) & set(m7))
    raw_unchanged = 0
    support_z_changed = 0
    joint_changed = 0
    max_abs_joint_drift = 0.0
    for sid in shared:
        if abs(m5[sid]["support_raw"] - m7[sid]["support_raw"]) <= atol:
            raw_unchanged += 1
        if abs(m5[sid]["support_z"] - m7[sid]["support_z"]) > atol:
            support_z_changed += 1
        jd = abs(m5[sid]["joint_score"] - m7[sid]["joint_score"])
        max_abs_joint_drift = max(max_abs_joint_drift, jd)
        if jd > atol:
            joint_changed += 1
    return {
        "n_shared_spans": len(shared),
        "n_raw_support_unchanged": raw_unchanged,
        "n_support_z_changed": support_z_changed,
        "n_joint_score_changed": joint_changed,
        "max_abs_joint_drift": round(max_abs_joint_drift, 6),
        "cross_k_invariant": (support_z_changed == 0 and joint_changed == 0),
    }
