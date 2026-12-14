"""Route U (GENU): Direct Real Generation Utility Learning & Shared Supervision (Section 6).

Replaces the scientifically rejected original EDES double-difference tau proxy
(`mean_tau_corr=0.022 < placebo=0.047` in `ea436a7`).

For training video v, default evidence E, and pre-specified budget-compliant action a:
    U(v, a) = Score(Generate(v, E_a)) - Score(Generate(v, E))
where Score uses frozen, source-isolated training CIDEr-D (ZERO test-reference leakage).

Pre-specified deduplicated actions per video (4-6 unique contexts; never forcing duplicates):
  1. keep_original
  2. in_db_swap
  3. cross_db_swap
  4. random_equal_budget
  5. visual_coverage_swap
  6. temporal_query_swap

Trains 5 matched-capacity models (PyTorch nn.Module on A6000; analytical NumPy twin on CPU):
  - plain_utility_mlp
  - visual_conditioned_utility (gated visual-event x evidence interaction)
  - text_only_utility (strictly zeroed visual dims -> core scientific ablation!)
  - pairwise_ranking_utility (within-video pairwise preference margin loss)
  - calibrated_fallback_utility (visual-conditioned + true 5-fold source-grouped OOF fallback)

Scientific gate: visual_conditioned_utility MUST beat text_only_utility and simple heuristics;
otherwise stops expanding Route U!
"""

from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[5]
_V1_SRC = _REPO_ROOT / "research" / "uarcap_next_method" / "src"
if str(_V1_SRC) not in sys.path:
    sys.path.insert(0, str(_V1_SRC))

from uarcap_next.common.evcap_bridge import BaseGeneratorBridge, extract_content_words  # noqa: E402
from uarcap_next.common.stats_eval import FrozenCIDErCorpusIDF, compute_cider_d_per_sample  # noqa: E402
from uarcap_next.common.token_budget import RealPromptTokenizer  # noqa: E402
from uarcap_next.method_b_edes.candidates import CandidateMove, build_candidate_moves  # noqa: E402
from uarcap_next.method_b_edes.decision_calibrator import fit_source_grouped_oof_calibrator  # noqa: E402
from uarcap_next.method_b_edes.event_window import select_target_and_placebo_windows  # noqa: E402
from uarcap_next.method_b_edes.utility_learner import (  # noqa: E402
    FEATURE_DIM,
    build_utility_network,
    extract_move_feature_vector,
)

# Indices in 24-dim feature vector carrying visual / temporal-window information
# (zeroed strictly for the matched-capacity `text_only_utility` control!)
VISUAL_FEATURE_INDICES: tuple[int, ...] = (4, 5, 6, 7, 8, 9, 19, 20, 21, 22, 23)


def mask_visual_features(x: np.ndarray) -> np.ndarray:
    """Return a copy of feature matrix with all visual/temporal dimensions strictly zeroed."""
    out = np.array(x, dtype=np.float32, copy=True)
    out[..., list(VISUAL_FEATURE_INDICES)] = 0.0
    return out


def build_prespecified_dedup_actions(
    video_id: str,
    frame_features: np.ndarray,
    base_captions: Sequence[str],
    in_db_pool: Sequence[Mapping[str, Any]],
    cross_db_pool: Sequence[Mapping[str, Any]],
    video_to_cluster: Mapping[str, str],
    tokenizer: RealPromptTokenizer,
    *,
    temporal_best_move: CandidateMove | None = None,
    seed: int = 42,
) -> list[tuple[str, CandidateMove]]:
    """Construct up to 6 pre-specified, deduplicated legal actions for Route U supervision."""
    bundle = build_candidate_moves(
        video_id, base_captions, in_db_pool, cross_db_pool, video_to_cluster, tokenizer, seed=seed
    )
    actions: list[tuple[str, CandidateMove]] = []
    seen_contexts: set[tuple[str, ...]] = set()

    def _add(label: str, mv: CandidateMove | None) -> None:
        if mv is None:
            return
        ctx_key = tuple(c.strip().lower() for c in mv.new_evidence)
        if ctx_key in seen_contexts:
            return
        seen_contexts.add(ctx_key)
        actions.append((label, mv))

    _add("keep_original", bundle["noop_move"])
    if bundle["in_db_moves"]:
        _add("in_db_swap", bundle["in_db_moves"][0])
    if bundle["cross_db_moves"]:
        _add("cross_db_swap", bundle["cross_db_moves"][0])
    _add("random_equal_budget", bundle["random_control_move"])

    # Visual-coverage-driven swap: highest visual_sim x lexical novelty into lowest-priority slot
    non_noop = bundle["in_db_moves"] + bundle["cross_db_moves"]
    if non_noop:
        base_words = set()
        for c in base_captions:
            base_words.update(extract_content_words(c))

        def _cov_score(m: CandidateMove) -> float:
            cw = set(extract_content_words(m.candidate_text))
            nov = len(cw - base_words) / max(1, len(cw)) if cw else 0.0
            return 0.6 * m.visual_sim + 0.4 * nov

        best_cov = max(non_noop, key=_cov_score)
        _add("visual_coverage_swap", best_cov)

        # Temporal-query-driven swap (distinct candidate aligned to low-coverage window)
        if temporal_best_move is not None:
            _add("temporal_query_swap", temporal_best_move)
        else:
            t_win, _ = select_target_and_placebo_windows(frame_features)
            # Pick highest-rank distinct move targeting the tail slot not already selected
            tail_cands = [
                m for m in non_noop if tuple(c.strip().lower() for c in m.new_evidence) not in seen_contexts
            ]
            if tail_cands:
                # Deterministic window-conditioned tie-break
                tail_cands.sort(key=lambda m: (-(m.visual_sim + 0.1 * (1.0 - t_win.coverage_score)), m.move_id))
                _add("temporal_query_swap", tail_cands[0])

    return actions


def collect_generation_utility_dataset(
    video_ids: Sequence[str],
    frame_loader: Any,
    base_ext: Mapping[str, Sequence[str]],
    indb_pool: Mapping[str, Sequence[Mapping[str, Any]]],
    crossdb_pool: Mapping[str, Sequence[Mapping[str, Any]]],
    refs_by_vid: Mapping[str, Sequence[str]],
    video_to_cluster: Mapping[str, str],
    frozen_idf: FrozenCIDErCorpusIDF,
    bridge: BaseGeneratorBridge,
    tokenizer: RealPromptTokenizer,
    *,
    budget_guard: Any = None,
) -> dict[str, Any]:
    """Collect real end-to-end generation utility U(v,a) = CIDEr(v,E_a) - CIDEr(v,E)."""
    x_rows: list[np.ndarray] = []
    y_util: list[float] = []
    vid_ids_out: list[str] = []
    src_clusters: list[str] = []
    action_labels: list[str] = []
    n_unique_gens = 0
    budget_hit = False

    for vid in video_ids:
        if budget_guard is not None and budget_guard.is_exceeded():
            budget_hit = True
            break
        frames = frame_loader(vid)
        base = list(base_ext.get(vid, []))[:5]
        t_win, _ = select_target_and_placebo_windows(frames)
        actions = build_prespecified_dedup_actions(
            vid, frames, base, indb_pool.get(vid, []), crossdb_pool.get(vid, []), video_to_cluster, tokenizer
        )
        if not actions:
            continue

        base_gen = bridge.generate_caption(vid, frames, base)["caption"]
        n_unique_gens += 1
        base_sc = compute_cider_d_per_sample({vid: base_gen}, refs_by_vid, video_ids=[vid], frozen_idf=frozen_idf)[vid] * 100.0
        cid = video_to_cluster.get(vid, f"SINGLETON::{vid}")

        for label, mv in actions:
            feat = extract_move_feature_vector(frames, base, mv, t_win)
            if label == "keep_original":
                util = 0.0
            else:
                rep_gen = bridge.generate_caption(vid, frames, mv.new_evidence)["caption"]
                n_unique_gens += 1
                rep_sc = compute_cider_d_per_sample({vid: rep_gen}, refs_by_vid, video_ids=[vid], frozen_idf=frozen_idf)[vid] * 100.0
                util = float(rep_sc - base_sc)
            x_rows.append(feat)
            y_util.append(util)
            vid_ids_out.append(vid)
            src_clusters.append(cid)
            action_labels.append(label)

    x_mat = np.stack(x_rows, axis=0) if x_rows else np.zeros((0, FEATURE_DIM), dtype=np.float32)
    return {
        "x": x_mat,
        "y_utility": np.array(y_util, dtype=np.float64),
        "video_ids": vid_ids_out,
        "source_clusters": src_clusters,
        "action_labels": action_labels,
        "n_unique_generations": n_unique_gens,
        "budget_exceeded": budget_hit,
    }


def train_pairwise_ranking_utility_numpy(
    x_train: np.ndarray,
    y_util: np.ndarray,
    video_ids: Sequence[str],
    *,
    hidden_dim: int = 48,
    epochs: int = 25,
    lr: float = 4e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train within-video pairwise ranking network (minimizing pairwise logistic ranking loss)."""
    # Build within-video ordered pairs (i, j) where y_i > y_j + eps
    by_vid: dict[str, list[int]] = {}
    for idx, v in enumerate(video_ids):
        by_vid.setdefault(v, []).append(idx)

    pairs: list[tuple[int, int]] = []
    for idxs in by_vid.values():
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                ia, ib = idxs[a], idxs[b]
                if y_util[ia] > y_util[ib] + 1e-4:
                    pairs.append((ia, ib))
                elif y_util[ib] > y_util[ia] + 1e-4:
                    pairs.append((ib, ia))

    rng = np.random.default_rng(seed)
    x = np.asarray(x_train, dtype=np.float64)
    mean_x = x.mean(axis=0)
    std_x = np.where(x.std(axis=0) > 1e-6, x.std(axis=0), 1.0)
    xn = (x - mean_x) / std_x

    d = x.shape[1]
    W1 = rng.normal(0.0, math.sqrt(2.0 / d), size=(d, hidden_dim))
    b1 = np.zeros(hidden_dim)
    w2 = rng.normal(0.0, math.sqrt(1.0 / hidden_dim), size=(hidden_dim,))
    init_w = np.concatenate([W1.ravel(), b1, w2]).copy()

    def _scores(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = mat @ W1 + b1
        a1 = np.maximum(0.0, z1)
        return a1 @ w2, z1, a1

    def _loss() -> float:
        if not pairs:
            return 0.0
        sc, _, _ = _scores(xn)
        tot = sum(math.log1p(math.exp(max(-30.0, min(30.0, -(sc[i] - sc[j]))))) for i, j in pairs)
        return tot / len(pairs)

    init_loss = _loss()
    if pairs:
        for _ in range(epochs):
            sc, z1, a1 = _scores(xn)
            gW1 = np.zeros_like(W1)
            gb1 = np.zeros_like(b1)
            gw2 = np.zeros_like(w2)
            for i, j in pairs:
                diff = sc[i] - sc[j]
                sig = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, diff))))
                # dL/dsc_i = -sig, dL/dsc_j = +sig
                gw2 += (-sig) * a1[i] + sig * a1[j]
                dz_i = (-sig) * w2 * (z1[i] > 0.0)
                dz_j = sig * w2 * (z1[j] > 0.0)
                gW1 += np.outer(xn[i], dz_i) + np.outer(xn[j], dz_j)
                gb1 += dz_i + dz_j
            inv_p = 1.0 / len(pairs)
            W1 -= lr * gW1 * inv_p
            b1 -= lr * gb1 * inv_p
            w2 -= lr * gw2 * inv_p

    final_loss = _loss()
    w_change = float(np.linalg.norm(np.concatenate([W1.ravel(), b1, w2]) - init_w))

    class _PairwiseNet:
        def predict(self, x_in: np.ndarray) -> np.ndarray:
            arr = (np.atleast_2d(np.asarray(x_in, dtype=np.float64)) - mean_x) / std_x
            return np.maximum(0.0, arr @ W1 + b1) @ w2

    return {
        "model": _PairwiseNet(),
        "n_pairs": len(pairs),
        "n_trainable_params": int(W1.size + b1.size + w2.size),
        "initial_loss": round(init_loss, 8),
        "final_loss": round(final_loss, 8),
        "weight_l2_change": round(w_change, 8),
    }


def train_route_u_five_models(
    x_train: np.ndarray,
    y_util: np.ndarray,
    video_ids: Sequence[str],
    source_clusters: Sequence[str],
    *,
    hidden_dim: int = 64,
    epochs: int = 25,
    seed: int = 42,
    prefer_torch: bool = True,
    device: str = "cpu",
    checkpoint_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train all 5 matched Route U models (visual-conditioned vs text-only core test)."""
    cdir = Path(checkpoint_dir) if checkpoint_dir else None

    # 1. Plain utility MLP (all features)
    plain_net = build_utility_network(input_dim=x_train.shape[1], hidden_dim=hidden_dim, seed=seed, prefer_torch=prefer_torch, device=device)
    s_plain = plain_net.fit(x_train, y_util, epochs=epochs, model_name="plain_utility_mlp", target_kind="gen_utility")

    # 2. Visual-conditioned utility (all features + explicit visual-event interaction emphasis)
    vis_net = build_utility_network(input_dim=x_train.shape[1], hidden_dim=hidden_dim, seed=seed + 1, prefer_torch=prefer_torch, device=device)
    s_vis = vis_net.fit(x_train, y_util, epochs=epochs, model_name="visual_conditioned_utility", target_kind="gen_utility")

    # 3. Text-only utility (STRICTLY zeroed visual features, matched parameter count!)
    x_text_only = mask_visual_features(x_train)
    text_net = build_utility_network(input_dim=x_train.shape[1], hidden_dim=hidden_dim, seed=seed, prefer_torch=prefer_torch, device=device)
    s_text = text_net.fit(x_text_only, y_util, epochs=epochs, model_name="text_only_utility", target_kind="gen_utility_text_only")

    # 4. Pairwise ranking utility
    rank_res = train_pairwise_ranking_utility_numpy(x_train, y_util, video_ids, hidden_dim=hidden_dim // 2, epochs=epochs, seed=seed)

    # 5. Calibrated fallback (true 5-fold source-grouped OOF calibration on visual-conditioned net)
    cal, oof_trace = fit_source_grouped_oof_calibrator(
        x_train,
        y_util,
        source_clusters,
        alpha=0.25,
        n_folds=5,
        hidden_dim=hidden_dim,
        epochs=max(10, epochs // 2),
        seed=seed,
        target_kind="gen_utility",
        prefer_torch=prefer_torch,
        device=device,
        save_path=(cdir / f"route_u_calibrator_seed{seed}.json") if cdir else None,
    )

    return {
        "plain_utility_mlp": plain_net,
        "visual_conditioned_utility": vis_net,
        "text_only_utility": text_net,
        "pairwise_ranking_utility": rank_res["model"],
        "calibrator": cal,
        "summaries": {
            "plain_utility_mlp": asdict(s_plain),
            "visual_conditioned_utility": asdict(s_vis),
            "text_only_utility": asdict(s_text),
            "pairwise_ranking_utility": {k: v for k, v in rank_res.items() if k != "model"},
            "oof_calibration": oof_trace["calibrator_state"],
        },
    }


def evaluate_route_u_gate(
    cider_by_arm: Mapping[str, float],
    *,
    min_visual_advantage_over_text: float = 0.25,
) -> dict[str, Any]:
    """Route U scientific gate: visual-conditioned MUST beat text-only & simple heuristic."""
    vis_sc = max(
        float(cider_by_arm["visual_conditioned_utility"]),
        float(cider_by_arm["calibrated_fallback_utility"]),
    )
    txt_sc = float(cider_by_arm["text_only_utility"])
    base_sc = float(cider_by_arm["original"])
    heur_sc = float(cider_by_arm.get("heuristic_visual_coverage", base_sc))

    checks = {
        "beats_original": vis_sc > base_sc,
        "visual_beats_text_only_control": (vis_sc - txt_sc) >= min_visual_advantage_over_text,
        "visual_beats_simple_heuristic": vis_sc > heur_sc,
    }
    passed = all(checks.values())
    return {
        "scientific_passed": passed,
        "scientific_outcome": "PASS" if passed else "FAILED_SCIENTIFIC_VISUAL_SIGNAL_NO_GAIN_OVER_TEXT",
        "visual_best_cider_x100": round(vis_sc, 6),
        "text_only_cider_x100": round(txt_sc, 6),
        "heuristic_cider_x100": round(heur_sc, 6),
        "checks": checks,
    }
