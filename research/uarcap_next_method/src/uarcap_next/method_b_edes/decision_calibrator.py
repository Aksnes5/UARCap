"""True Source-Grouped Out-of-Fold (OOF) Conservative Gain Calibrator & Single-Pass Selector (P0-3).

Fixes P0-3 (pseudo-OOF calibration):
- NEVER fits residual quantiles on in-sample training predictions!
- `fit_source_grouped_oof_calibrator(...)` partitions training samples strictly by
  `source_cluster` into K disjoint folds, trains a matched-capacity model on each
  (K-1)-fold training subset, collects TRUE out-of-fold predictions on the held-out
  source clusters, and fits the conservative empirical quantile margin `q_{1-alpha}`.
- Supports atomic JSON persistence (`save` / `load`) so frozen calibrators travel
  together with trained checkpoints to `r1_b_replication_300` and `r2_b_core_ablations`.

SCIENTIFIC TRANSPARENCY NOTE:
`q_alpha` is an empirical residual quantile calibrated on source-isolated OOF folds, NOT
a formal finite-sample distribution-free coverage guarantee.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..common.atomic_io import atomic_write_json, load_json, sha256_json, utc_now_iso
from .candidates import CandidateMove
from .event_window import TemporalWindowSpec
from .utility_learner import build_utility_network, extract_move_feature_vector


@dataclass
class CalibratorState:
    alpha: float
    quantile_margin: float
    n_oof_samples: int
    n_oof_folds: int
    n_unique_source_clusters: int
    mean_abs_residual: float
    is_true_source_grouped_oof: bool
    oof_residual_sha256: str
    target_kind: str
    seed: int
    created_at_utc: str
    calibration_kind: str = "empirical_source_grouped_oof_residual_quantile_not_formal_coverage_guarantee"


class ConservativeGainCalibrator:
    """True source-grouped OOF residual quantile calibrator with frozen JSON persistence."""

    def __init__(self, alpha: float = 0.25) -> None:
        if not (0.0 <= alpha < 1.0):
            raise ValueError(f"alpha must lie in [0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.state = CalibratorState(
            alpha=self.alpha,
            quantile_margin=0.0,
            n_oof_samples=0,
            n_oof_folds=0,
            n_unique_source_clusters=0,
            mean_abs_residual=0.0,
            is_true_source_grouped_oof=False,
            oof_residual_sha256="",
            target_kind="unset",
            seed=42,
            created_at_utc=utc_now_iso(),
        )

    def fit_oof_residuals(
        self,
        y_oof_pred: np.ndarray,
        y_oof_true: np.ndarray,
        *,
        n_folds: int = 0,
        n_unique_source_clusters: int = 0,
        is_true_source_grouped_oof: bool = False,
        target_kind: str = "tau",
        seed: int = 42,
    ) -> CalibratorState:
        """Fit conservative over-prediction quantile `q_{1-alpha}(y_oof_pred - y_true)`."""
        pred = np.asarray(y_oof_pred, dtype=np.float64).reshape(-1)
        true = np.asarray(y_oof_true, dtype=np.float64).reshape(-1)
        if len(pred) != len(true) or len(pred) == 0:
            raise ValueError("Non-empty aligned OOF predictions and targets are required.")
        overpred = pred - true
        q_level = max(0.0, min(1.0, 1.0 - self.alpha))
        margin = max(0.0, float(np.quantile(overpred, q_level)))
        self.state = CalibratorState(
            alpha=self.alpha,
            quantile_margin=round(margin, 8),
            n_oof_samples=len(pred),
            n_oof_folds=int(n_folds),
            n_unique_source_clusters=int(n_unique_source_clusters),
            mean_abs_residual=round(float(np.mean(np.abs(overpred))), 8),
            is_true_source_grouped_oof=bool(is_true_source_grouped_oof),
            oof_residual_sha256=sha256_json([round(float(r), 6) for r in overpred]),
            target_kind=str(target_kind),
            seed=int(seed),
            created_at_utc=utc_now_iso(),
        )
        return self.state

    def conservative_lower_bound(self, predicted_utility: float) -> float:
        return float(predicted_utility) - self.state.quantile_margin

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.state)

    def save(self, path: str | Path) -> Path:
        return atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> "ConservativeGainCalibrator":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Frozen calibrator JSON missing: {p}")
        data = load_json(p)
        obj = cls(alpha=float(data["alpha"]))
        obj.state = CalibratorState(
            alpha=float(data["alpha"]),
            quantile_margin=float(data["quantile_margin"]),
            n_oof_samples=int(data["n_oof_samples"]),
            n_oof_folds=int(data.get("n_oof_folds", 0)),
            n_unique_source_clusters=int(data.get("n_unique_source_clusters", 0)),
            mean_abs_residual=float(data["mean_abs_residual"]),
            is_true_source_grouped_oof=bool(data.get("is_true_source_grouped_oof", False)),
            oof_residual_sha256=str(data.get("oof_residual_sha256", "")),
            target_kind=str(data.get("target_kind", "unknown")),
            seed=int(data.get("seed", 42)),
            created_at_utc=str(data.get("created_at_utc", "")),
            calibration_kind=str(
                data.get(
                    "calibration_kind",
                    "empirical_source_grouped_oof_residual_quantile_not_formal_coverage_guarantee",
                )
            ),
        )
        return obj


def build_source_grouped_folds(
    source_clusters: Sequence[str],
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, int]]:
    """Assign every sample to a fold strictly by `source_cluster` (zero cluster leakage across folds)."""
    uniq = sorted(set(str(c) for c in source_clusters))
    if len(uniq) < 2:
        raise ValueError(
            f"True source-grouped OOF calibration requires >= 2 distinct source clusters (got {len(uniq)})."
        )
    k = min(int(n_folds), len(uniq))
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(uniq))
    cluster_to_fold = {cid: int(idx % k) for idx, cid in enumerate(perm)}
    fold_ids = np.array([cluster_to_fold[str(c)] for c in source_clusters], dtype=np.int64)
    return fold_ids, cluster_to_fold


def fit_source_grouped_oof_calibrator(
    x_train: np.ndarray,
    y_train: np.ndarray,
    source_clusters: Sequence[str],
    *,
    alpha: float = 0.25,
    n_folds: int = 5,
    hidden_dim: int = 64,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-3,
    seed: int = 42,
    target_kind: str = "tau",
    prefer_torch: bool = True,
    device: str = "cpu",
    save_path: str | Path | None = None,
) -> tuple[ConservativeGainCalibrator, dict[str, Any]]:
    """Perform TRUE source-grouped K-fold OOF training & residual calibration (fixes P0-3).

    Every held-out fold is scored exclusively by a model that NEVER saw any sample from
    that fold's source clusters during training.
    """
    x = np.asarray(x_train, dtype=np.float32)
    y = np.asarray(y_train, dtype=np.float64).reshape(-1)
    if len(x) != len(y) or len(x) != len(source_clusters):
        raise ValueError("x_train, y_train, and source_clusters must have identical length.")

    fold_ids, cluster_to_fold = build_source_grouped_folds(source_clusters, n_folds=n_folds, seed=seed)
    k_actual = int(np.max(fold_ids)) + 1
    oof_preds = np.full(len(y), np.nan, dtype=np.float64)
    fold_audit: list[dict[str, Any]] = []

    for f in range(k_actual):
        val_mask = fold_ids == f
        tr_mask = ~val_mask
        tr_clusters = {str(source_clusters[i]) for i in np.where(tr_mask)[0]}
        val_clusters = {str(source_clusters[i]) for i in np.where(val_mask)[0]}
        if tr_clusters & val_clusters:
            raise RuntimeError(f"Source cluster leakage detected in OOF fold {f}!")

        fold_net = build_utility_network(
            input_dim=x.shape[1],
            hidden_dim=hidden_dim,
            seed=seed + 100 + f,
            prefer_torch=prefer_torch,
            device=device,
        )
        fold_net.fit(
            x[tr_mask],
            y[tr_mask],
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            model_name=f"oof_fold{f}_{target_kind}",
            target_kind=target_kind,
        )
        oof_preds[val_mask] = fold_net.predict(x[val_mask])
        fold_audit.append(
            {
                "fold": f,
                "n_train_samples": int(np.sum(tr_mask)),
                "n_val_samples": int(np.sum(val_mask)),
                "n_train_clusters": len(tr_clusters),
                "n_val_clusters": len(val_clusters),
                "cluster_overlap": 0,
            }
        )

    if np.any(np.isnan(oof_preds)):
        raise RuntimeError("NaN detected in OOF predictions.")

    cal = ConservativeGainCalibrator(alpha=alpha)
    cal.fit_oof_residuals(
        oof_preds,
        y,
        n_folds=k_actual,
        n_unique_source_clusters=len(cluster_to_fold),
        is_true_source_grouped_oof=True,
        target_kind=target_kind,
        seed=seed,
    )
    if save_path is not None:
        cal.save(save_path)

    trace = {
        "calibrator_state": cal.to_dict(),
        "fold_audit": fold_audit,
        "saved_path": str(save_path) if save_path is not None else None,
        "oof_pred_mean": round(float(np.mean(oof_preds)), 8),
        "oof_true_mean": round(float(np.mean(y)), 8),
    }
    return cal, trace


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
    """Score candidate moves online (zero reference access) and pick one action."""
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
