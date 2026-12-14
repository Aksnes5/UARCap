"""Out-of-Fold Conservative Gain Calibrator & Single-Pass Online Selector (Method B).

Calibrates a conservative empirical lower-bound margin from out-of-fold (OOF) prediction
residuals on training sources:
    conservative_gain(m) = predicted_utility(m) - q_alpha_oof_overprediction

SCIENTIFIC TRANSPARENCY NOTE:
`q_alpha` is an empirical residual quantile calibrated on source-isolated OOF folds, NOT
a formal finite-sample distribution-free coverage guarantee.

Online inference executes strictly ONE caption generation call after selecting the winning
substitution move (or `noop` fallback when no move exceeds the conservative margin).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .candidates import CandidateMove
from .event_window import TemporalWindowSpec
from .utility_learner import extract_move_feature_vector


@dataclass
class CalibratorState:
    alpha: float
    quantile_margin: float
    n_oof_samples: int
    mean_abs_residual: float
    calibration_kind: str = "empirical_oof_residual_quantile_not_formal_coverage_guarantee"


class ConservativeGainCalibrator:
    """Empirical OOF residual quantile calibrator for safe `noop` fallback."""

    def __init__(self, alpha: float = 0.25) -> None:
        if not (0.0 <= alpha < 1.0):
            raise ValueError(f"alpha must lie in [0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.state = CalibratorState(
            alpha=self.alpha,
            quantile_margin=0.0,
            n_oof_samples=0,
            mean_abs_residual=0.0,
        )

    def fit_oof_residuals(self, y_oof_pred: np.ndarray, y_oof_true: np.ndarray) -> CalibratorState:
        """Fit conservative over-prediction quantile `q_{1-alpha}(y_pred - y_true)`."""
        pred = np.asarray(y_oof_pred, dtype=np.float64).reshape(-1)
        true = np.asarray(y_oof_true, dtype=np.float64).reshape(-1)
        if len(pred) != len(true) or len(pred) == 0:
            raise ValueError("Non-empty aligned OOF predictions and targets are required.")
        overpred = pred - true
        # Only penalize positive over-prediction risk (margin >= 0)
        q_level = max(0.0, min(1.0, 1.0 - self.alpha))
        margin = max(0.0, float(np.quantile(overpred, q_level)))
        self.state = CalibratorState(
            alpha=self.alpha,
            quantile_margin=round(margin, 8),
            n_oof_samples=len(pred),
            mean_abs_residual=round(float(np.mean(np.abs(overpred))), 8),
        )
        return self.state

    def conservative_lower_bound(self, predicted_utility: float) -> float:
        return float(predicted_utility) - self.state.quantile_margin

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.state)


def select_online_move(
    frame_features: np.ndarray,
    base_evidence: Sequence[str],
    moves: Sequence[CandidateMove],
    target_window: TemporalWindowSpec,
    utility_net: Any,
    calibrator: ConservativeGainCalibrator | None = None,
    *,
    allow_fallback: bool = True,
    base_sims: Sequence[float] | None = None,
    cand_window_sims: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Score candidate moves online (zero reference access) and pick one action.

    Returns the selected `CandidateMove`, predicted scores, lower bounds, and selection
    overhead latency. Downstream caption generation is executed strictly ONCE.
    """
    t0 = time.perf_counter()
    noop_move = next((m for m in moves if m.pool_source == "noop"), moves[0])
    non_noop = [m for m in moves if m.pool_source != "noop"]

    if not non_noop:
        return {
            "selected_move": noop_move,
            "decision_type": "noop_no_actionable_moves",
            "predicted_utility": 0.0,
            "conservative_lower_bound": 0.0,
            "n_scored_moves": 0,
            "selection_overhead_sec": round(time.perf_counter() - t0, 6),
        }

    x_mat = np.stack(
        [
            extract_move_feature_vector(
                frame_features,
                base_evidence,
                m,
                target_window,
                base_sims=base_sims,
                candidate_window_sim=(cand_window_sims.get(m.move_id) if cand_window_sims else None),
            )
            for m in non_noop
        ],
        axis=0,
    )
    preds = utility_net.predict(x_mat)
    lbs = (
        [calibrator.conservative_lower_bound(float(p)) for p in preds]
        if calibrator is not None
        else [float(p) for p in preds]
    )

    best_idx = int(np.argmax(lbs))
    best_move = non_noop[best_idx]
    best_pred = float(preds[best_idx])
    best_lb = float(lbs[best_idx])

    if allow_fallback and best_lb <= 0.0:
        return {
            "selected_move": noop_move,
            "decision_type": "noop_conservative_fallback",
            "best_rejected_move_id": best_move.move_id,
            "best_rejected_pool": best_move.pool_source,
            "predicted_utility": round(best_pred, 8),
            "conservative_lower_bound": round(best_lb, 8),
            "n_scored_moves": len(non_noop),
            "selection_overhead_sec": round(time.perf_counter() - t0, 6),
        }

    return {
        "selected_move": best_move,
        "decision_type": f"substitute_{best_move.pool_source}",
        "predicted_utility": round(best_pred, 8),
        "conservative_lower_bound": round(best_lb, 8),
        "n_scored_moves": len(non_noop),
        "selection_overhead_sec": round(time.perf_counter() - t0, 6),
    }
