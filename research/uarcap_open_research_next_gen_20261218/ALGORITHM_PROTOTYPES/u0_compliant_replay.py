"""Strictly compliant offline replay on real MSR-VTT training-source U0 action logs.

COMPLIANCE GUARANTEE:
  - Reads ONLY `U0_RECOVERED_ACTIONS.jsonl.gz` from commit `e3173ec2752f9f7c73b83aa7a92f2bab9029dadc`.
  - Asserts EVERY video_id is strictly in MSR-VTT training range (`video0..video6512`).
  - ZERO contact with MSR-VTT validation (`video6513..video7009`) or test (`video7010..video9999`,
    including `test2690` / `test2990`).
  - Uses strict 5-fold cross-validation grouped by `source_anon_key` (zero cross-fold source leakage).

SCOPE & LIMITS:
  - This replay audits real UARCap single-slot action utilities (heavy negative tail, 75.8% flat-zero
    beam invariance, cross_db similarity-vs-utility inversion) and compares offline risk-averse
    vs. MSE vs. raw X-CLIP action scoring on compliant training videos.
  - Offline single-slot action replay is NOT a substitute for real GPU end-to-end captioning evaluation.
"""

from __future__ import annotations

import gzip
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


U0_COMMIT = "e3173ec2752f9f7c73b83aa7a92f2bab9029dadc"
U0_PATH = "research/uarcap_u0_evidence_recovery_20261215/U0_RECOVERED_ACTIONS.jsonl.gz"


def load_compliant_u0_records(repo_root: Optional[Path] = None) -> List[Dict]:
    """Load real compliant training-only U0 action records via git show with hard split guard."""
    cmd = ["git", "show", f"{U0_COMMIT}:{U0_PATH}"]
    raw = subprocess.check_output(cmd, cwd=str(repo_root) if repo_root else None)
    records = [json.loads(line) for line in gzip.decompress(raw).decode("utf-8").splitlines()]
    # HARD COMPLIANCE ASSERTION: never allow any val/test video (>= 6513)
    for r in records:
        vid_num = int(str(r["video_id"]).replace("video", ""))
        if vid_num >= 6513:
            raise RuntimeError(f"Compliance violation: non-training video_id {r['video_id']} detected!")
    return records


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def _extract_feature_vec(r: Dict) -> np.ndarray:
    """Observable retrieval/context features (strictly zero ground-truth label leakage)."""
    is_cross = 1.0 if r.get("pool_source") == "cross_db" else 0.0
    is_rand = 1.0 if r.get("pool_source") == "random_equal_budget" else 0.0
    vis_sim = float(r.get("visual_sim", 0.0))
    vis_cov = float(r.get("visual_coverage_score", 0.0))
    t_slot = float(r.get("text_similarity_to_slot", 0.0))
    t_base = float(r.get("text_similarity_to_any_base", 0.0))
    d_tok = float(r.get("delta_tokens", 0.0)) / 20.0
    rank_inv = 1.0 / max(float(r.get("candidate_rank", 1)) + 1.0, 1.0)
    return np.array(
        [
            vis_sim,
            vis_cov,
            t_slot,
            t_base,
            d_tok,
            rank_inv,
            is_cross,
            is_cross * vis_sim,  # captures cross-db similarity-vs-utility inversion!
            is_cross * d_tok,
            is_rand,
            1.0,
        ],
        dtype=np.float64,
    )


def run_u0_compliant_replay(repo_root: Optional[Path] = None) -> Dict[str, object]:
    """Audit real U0 training action geometry & run source-isolated 5-fold offline selection comparison."""
    records = load_compliant_u0_records(repo_root=repo_root)
    non_noop = [r for r in records if r.get("pool_source") != "noop"]

    # 1. Exact empirical distribution audit by pool_source
    pool_stats: Dict[str, Dict[str, float]] = {}
    for pool in ("in_db", "cross_db", "random_equal_budget"):
        sub = [r for r in non_noop if r.get("pool_source") == pool]
        ys = np.array([float(r["utility_y_cider_x100"]) for r in sub], dtype=np.float64)
        vs = np.array([float(r["visual_sim"]) for r in sub], dtype=np.float64)
        nz = ys[np.abs(ys) > 1e-9]
        p10 = float(np.percentile(ys, 10))
        cvar10 = float(ys[ys <= p10].mean()) if np.any(ys <= p10) else p10
        p90 = float(np.percentile(ys, 90))
        pool_stats[pool] = {
            "n_actions": int(len(ys)),
            "zero_rate": float(np.mean(np.abs(ys) <= 1e-9)),
            "mean_y": float(np.mean(ys)),
            "std_y": float(np.std(ys)),
            "pos_rate": float(np.mean(ys > 1e-9)),
            "neg_rate": float(np.mean(ys < -1e-9)),
            "p10_y": p10,
            "cvar10_y": cvar10,
            "p90_y": p90,
            "min_y": float(np.min(ys)),
            "max_y": float(np.max(ys)),
            "mean_nonzero_y": float(np.mean(nz)) if len(nz) else 0.0,
            "spearman_vis_sim_vs_y": _spearman_corr(vs, ys),
        }

    # 2. Group non-noop actions by video_id & assign strict source-isolated 5 folds by source_anon_key
    by_video: Dict[str, List[Dict]] = defaultdict(list)
    vid_to_src: Dict[str, str] = {}
    for r in non_noop:
        vid = str(r["video_id"])
        by_video[vid].append(r)
        vid_to_src[vid] = str(r["source_anon_key"])

    # Keep videos with >= 2 candidate actions so selection is non-trivial
    eval_vids = sorted([v for v, lst in by_video.items() if len(lst) >= 2])
    unique_srcs = sorted(set(vid_to_src[v] for v in eval_vids))
    src_to_fold = {s: i % 5 for i, s in enumerate(unique_srcs)}

    # Source-isolated 5-fold CV comparing:
    #   (a) Keep-original (0.0)
    #   (b) Raw X-CLIP visual_sim top-1 action
    #   (c) Standard MSE ridge regression (historical U-series failure baseline)
    #   (d) Risk-averse downside-weighted logistic utility ranker (abstain if predicted score <= tau_abstain)
    #   (e) Oracle upper bound (only for ceiling reference)
    chosen_raw_xclip: List[float] = []
    chosen_mse: List[float] = []
    chosen_mse_gated: List[float] = []
    chosen_risk_averse: List[float] = []
    chosen_oracle: List[float] = []
    chosen_worst: List[float] = []
    mse_oof_preds: List[float] = []
    mse_oof_trues: List[float] = []

    for fold in range(5):
        train_vids = [v for v in eval_vids if src_to_fold[vid_to_src[v]] != fold]
        val_vids = [v for v in eval_vids if src_to_fold[vid_to_src[v]] == fold]

        # Build training design matrix strictly from train_vids
        X_tr = np.vstack([_extract_feature_vec(r) for v in train_vids for r in by_video[v]])
        y_tr = np.array([float(r["utility_y_cider_x100"]) for v in train_vids for r in by_video[v]], dtype=np.float64)

        # Standardize non-bias features using train statistics ONLY
        mu = X_tr[:, :-1].mean(axis=0)
        sd = np.maximum(X_tr[:, :-1].std(axis=0), 1e-8)

        def _norm(X: np.ndarray) -> np.ndarray:
            out = X.copy()
            out[:, :-1] = (out[:, :-1] - mu) / sd
            return out

        Xn_tr = _norm(X_tr)

        # (c) Standard Ridge MSE (mirrors U1-U3 regression)
        d = Xn_tr.shape[1]
        reg = 25.0 * np.eye(d, dtype=np.float64)
        reg[-1, -1] = 1e-6
        w_mse = np.linalg.solve(Xn_tr.T @ Xn_tr + reg, Xn_tr.T @ y_tr)

        # (d) Risk-averse asymmetric weighted regression (downside penalty 2.5x on negative tails)
        y_ra = np.where(y_tr >= 0.0, y_tr, 2.5 * y_tr)
        # Clip extreme CIDEr outliers during fit to reduce heavy-tail leverage
        y_ra_clip = np.clip(y_ra, -40.0, 25.0)
        w_ra = np.linalg.solve(Xn_tr.T @ Xn_tr + 40.0 * reg / 25.0, Xn_tr.T @ y_ra_clip)

        # Evaluate strictly on held-out source-isolated val_vids
        for v in val_vids:
            acts = by_video[v]
            Xv = _norm(np.vstack([_extract_feature_vec(r) for r in acts]))
            yv = np.array([float(r["utility_y_cider_x100"]) for r in acts], dtype=np.float64)
            vsims = np.array([float(r["visual_sim"]) for r in acts], dtype=np.float64)

            pred_mse = Xv @ w_mse
            pred_ra = Xv @ w_ra
            mse_oof_preds.extend(pred_mse.tolist())
            mse_oof_trues.extend(yv.tolist())

            chosen_raw_xclip.append(float(yv[int(np.argmax(vsims))]))
            chosen_mse.append(float(yv[int(np.argmax(pred_mse))]))
            # Gated abstention: act only if predicted expected gain > 0, else keep original (0.0)
            best_m = int(np.argmax(pred_mse))
            chosen_mse_gated.append(float(yv[best_m]) if pred_mse[best_m] > 0.0 else 0.0)
            best_ra = int(np.argmax(pred_ra))
            chosen_risk_averse.append(float(yv[best_ra]) if pred_ra[best_ra] > 0.25 else 0.0)
            chosen_oracle.append(float(max(0.0, float(np.max(yv)))))
            chosen_worst.append(float(min(0.0, float(np.min(yv)))))

    def _summarize(arr: List[float]) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        p10 = float(np.percentile(a, 10))
        return {
            "mean_delta_cider": float(np.mean(a)),
            "nonzero_action_rate": float(np.mean(np.abs(a) > 1e-9)),
            "catastrophic_drop_lt_minus10_rate": float(np.mean(a < -10.0)),
            "cvar10": float(a[a <= p10].mean()) if np.any(a <= p10) else p10,
        }

    oof_p = np.asarray(mse_oof_preds)
    oof_t = np.asarray(mse_oof_trues)

    return {
        "compliance_verified": True,
        "video_id_range": "video1..video6512 (MSR-VTT train split ONLY; zero val/test contact)",
        "total_records_loaded": len(records),
        "total_non_noop_actions": len(non_noop),
        "eval_videos_with_ge2_actions": len(eval_vids),
        "eval_unique_sources": len(unique_srcs),
        "pool_distribution_audit": pool_stats,
        "oof_mse_vs_blind_zero_mae": {
            "mse_ridge_oof_mae": float(np.mean(np.abs(oof_p - oof_t))),
            "blind_zero_mae": float(np.mean(np.abs(0.0 - oof_t))),
            "oof_spearman": _spearman_corr(oof_p, oof_t),
        },
        "source_isolated_5fold_policy_replay": {
            "keep_original": {"mean_delta_cider": 0.0, "nonzero_action_rate": 0.0, "catastrophic_drop_lt_minus10_rate": 0.0, "cvar10": 0.0},
            "raw_xclip_top1": _summarize(chosen_raw_xclip),
            "mse_ridge_forced_top1": _summarize(chosen_mse),
            "mse_ridge_gated": _summarize(chosen_mse_gated),
            "risk_averse_gated": _summarize(chosen_risk_averse),
            "oracle_single_slot_ceiling": _summarize(chosen_oracle),
            "worst_single_slot_floor": _summarize(chosen_worst),
        },
    }
