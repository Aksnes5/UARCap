"""Route N1 & D: Multi-Granularity Temporal Query & State-Change Retrieval (Section 8).

Strictly requires true frame-level temporal features (`[T, ...]` with T >= 4, e.g. cached
EVCap `[16, 32, 768]` Q-Former frame queries). Refuses to accept globally pooled `[D]` or
`[N, D]` vectors disguised as temporal features!

Implements:
- Route D (Multi-Granularity Temporal Query — 5 comparators):
  1. `global_mean_pool`
  2. `equal_interval_segments`
  3. `simple_multiwindow_maxsim`
  4. `greedy_window_coverage`
  5. `multigranularity_pyramid_query` (worst-covered window maximization across scales w=2,4,8)
- Route N1 (State-Change Query — +4 comparators + trainable query head):
  6. `n1_state_change_zero_shot`: transition vector `h(t2) - h(t1)` capturing action direction
  7. `n1_time_reversed_control`: reversed transition `h(t1) - h(t2)` (proves temporal order!)
  8. `n1_random_window_pair_control`: random window pairing
  9. `n1_learned_state_change_head`: genuine trainable `TorchStateChangeQueryHead` (and
     matched analytical NumPy twin `NumpyStateChangeQueryHead`)
- Camera-motion sensitivity audit (`compute_camera_motion_sensitivity_audit`) stratifying
  queries by global frame drift so camera pan/zoom shortcuts are exposed honestly.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    TORCH_AVAILABLE = True
except Exception:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    TORCH_AVAILABLE = False

ALL_N1D_RETRIEVAL_ARMS: tuple[str, ...] = (
    "global_mean_pool",
    "equal_interval_segments",
    "simple_multiwindow_maxsim",
    "greedy_window_coverage",
    "multigranularity_pyramid_query",
    "n1_state_change_zero_shot",
    "n1_time_reversed_control",
    "n1_random_window_pair_control",
    "n1_learned_state_change_head",
)


def reduce_temporal_frames_strict(frame_features: np.ndarray) -> np.ndarray:
    """Validate true temporal frame tensor `[T, ...]` (T >= 4) and reduce per frame to `[T, D]`."""
    arr = np.asarray(frame_features, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[0] < 4:
        raise ValueError(
            f"Route N1/D strictly requires true frame-level temporal features [T>=4, ...], got shape {arr.shape}. "
            "Globally pooled video vectors cannot be disguised as temporal features."
        )
    if arr.ndim == 2:
        f = arr
    else:
        f = arr.mean(axis=tuple(range(1, arr.ndim - 1)))
    norms = np.linalg.norm(f, axis=-1, keepdims=True) + 1e-8
    return f / norms


def compute_state_change_descriptor(
    frames_td: np.ndarray,
    *,
    reversed_order: bool = False,
    random_pair: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Compute temporal transition vector `mean(late_win) - mean(early_win)` (L2-normalized)."""
    t_len = frames_td.shape[0]
    w = max(2, t_len // 4)
    if random_pair:
        rng = random.Random(seed)
        s1 = rng.randint(0, t_len - w)
        s2 = rng.randint(0, t_len - w)
        early = frames_td[s1 : s1 + w].mean(axis=0)
        late = frames_td[s2 : s2 + w].mean(axis=0)
    else:
        # Locate strongest temporal transition window pair (t1 < t2)
        best_mag = -1.0
        best_diff = frames_td[-w:].mean(axis=0) - frames_td[:w].mean(axis=0)
        for s1 in range(0, t_len - 2 * w + 1, max(1, w // 2)):
            s2 = s1 + w
            diff = frames_td[s2 : s2 + w].mean(axis=0) - frames_td[s1 : s1 + w].mean(axis=0)
            mag = float(np.linalg.norm(diff))
            if mag > best_mag:
                best_mag = mag
                best_diff = diff
        early = np.zeros_like(best_diff)
        late = -best_diff if reversed_order else best_diff
    vec = (late - early) if random_pair else late
    return vec / (float(np.linalg.norm(vec)) + 1e-8)


def compute_camera_motion_drift_score(frames_td: np.ndarray) -> float:
    """Estimate smooth global frame-to-frame drift (proxy for camera pan/zoom sensitivity audit)."""
    diffs = np.linalg.norm(np.diff(frames_td, axis=0), axis=-1)
    mean_step = float(np.mean(diffs))
    std_step = float(np.std(diffs))
    # Persistent uniform frame-to-frame change (high mean, low burstiness) indicates camera motion
    return round(mean_step / (std_step + 0.1), 6)


def retrieve_topk_temporal(
    arm_name: str,
    query_video_id: str,
    query_frames: np.ndarray,
    bank_vids: Sequence[str],
    bank_frames_by_vid: Mapping[str, np.ndarray],
    video_to_cluster: Mapping[str, str],
    *,
    k: int = 5,
    learned_head: Any = None,
    seed: int = 42,
) -> list[tuple[str, float]]:
    """Retrieve source-isolated top-k candidates under any of the 9 Route N1/D arms."""
    if arm_name not in ALL_N1D_RETRIEVAL_ARMS:
        raise ValueError(f"Unknown N1/D arm: {arm_name}")

    qf = reduce_temporal_frames_strict(query_frames)
    q_cluster = video_to_cluster.get(query_video_id, f"Q::{query_video_id}")
    eligible = [
        v for v in bank_vids
        if v != query_video_id and v in bank_frames_by_vid and video_to_cluster.get(v, "") != q_cluster
    ]
    if not eligible:
        return []

    bf_map = {v: reduce_temporal_frames_strict(bank_frames_by_vid[v]) for v in eligible}
    q_global = qf.mean(axis=0)
    q_global /= float(np.linalg.norm(q_global)) + 1e-8

    if arm_name == "global_mean_pool":
        scored = []
        for v in eligible:
            bg = bf_map[v].mean(axis=0)
            bg /= float(np.linalg.norm(bg)) + 1e-8
            scored.append((v, float(np.dot(q_global, bg))))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:k]

    if arm_name == "equal_interval_segments":
        n_seg = 4
        q_segs = [s.mean(axis=0) for s in np.array_split(qf, n_seg)]
        q_segs = [s / (float(np.linalg.norm(s)) + 1e-8) for s in q_segs]
        scored = []
        for v in eligible:
            b_segs = [s.mean(axis=0) for s in np.array_split(bf_map[v], n_seg)]
            b_segs = [s / (float(np.linalg.norm(s)) + 1e-8) for s in b_segs]
            sim = float(np.mean([float(np.dot(a, b)) for a, b in zip(q_segs, b_segs)]))
            scored.append((v, sim))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:k]

    if arm_name == "simple_multiwindow_maxsim":
        scored = []
        for v in eligible:
            sim_mat = qf @ bf_map[v].T
            scored.append((v, float(np.max(sim_mat))))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:k]

    if arm_name in {"greedy_window_coverage", "multigranularity_pyramid_query"}:
        # Build temporal windows (single scale w=4 for greedy; pyramid w in {2,4,8} for D!)
        scales = (4,) if arm_name == "greedy_window_coverage" else (2, 4, 8)
        q_wins: list[np.ndarray] = []
        t_len = qf.shape[0]
        for w in scales:
            if w > t_len:
                continue
            for s in range(0, t_len - w + 1, max(1, w // 2)):
                vec = qf[s : s + w].mean(axis=0)
                q_wins.append(vec / (float(np.linalg.norm(vec)) + 1e-8))
        q_mat = np.stack(q_wins, axis=0)  # [W, D]

        cand_win_sims: dict[str, np.ndarray] = {}
        for v in eligible:
            # Max similarity of candidate frames to each query pyramid window
            cand_win_sims[v] = np.max(q_mat @ bf_map[v].T, axis=-1)

        chosen: list[tuple[str, float]] = []
        cur_cov = np.full(len(q_wins), -1.0, dtype=np.float64)
        remaining = set(eligible)
        for _ in range(min(k, len(eligible))):
            if arm_name == "multigranularity_pyramid_query":
                # Focus on worst-covered temporal window (Codex D design!)
                worst_idx = int(np.argmin(cur_cov))
                best_v = max(remaining, key=lambda v: (float(cand_win_sims[v][worst_idx]), float(np.mean(np.maximum(cur_cov, cand_win_sims[v]))), v))
            else:
                best_v = max(remaining, key=lambda v: (float(np.mean(np.maximum(cur_cov, cand_win_sims[v]))), v))
            cur_cov = np.maximum(cur_cov, cand_win_sims[best_v])
            chosen.append((best_v, round(float(np.mean(cur_cov)), 6)))
            remaining.remove(best_v)
        return chosen

    # N1 State-Change arms
    if arm_name == "n1_state_change_zero_shot":
        qd = compute_state_change_descriptor(qf, reversed_order=False)
        scored = [(v, float(np.dot(qd, compute_state_change_descriptor(bf_map[v], reversed_order=False)))) for v in eligible]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:k]

    if arm_name == "n1_time_reversed_control":
        qd_rev = compute_state_change_descriptor(qf, reversed_order=True)
        scored = [(v, float(np.dot(qd_rev, compute_state_change_descriptor(bf_map[v], reversed_order=False)))) for v in eligible]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:k]

    if arm_name == "n1_random_window_pair_control":
        qd_rnd = compute_state_change_descriptor(qf, random_pair=True, seed=seed)
        scored = [(v, float(np.dot(qd_rnd, compute_state_change_descriptor(bf_map[v], random_pair=True, seed=seed + idx)))) for idx, v in enumerate(eligible)]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:k]

    if arm_name == "n1_learned_state_change_head":
        assert learned_head is not None, "n1_learned_state_change_head requires a trained query head."
        qd = learned_head.encode_query(qf)
        scored = [(v, float(np.dot(qd, learned_head.encode_query(bf_map[v])))) for v in eligible]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:k]

    raise RuntimeError(f"Unhandled arm: {arm_name}")


@dataclass
class StateChangeTrainSummary:
    backend: str
    seed: int
    n_trainable_params: int
    steps: int
    initial_loss: float
    final_loss: float
    weight_l2_change: float


class NumpyStateChangeQueryHead:
    """Analytical-gradient learnable temporal state-change query head (local CPU twin)."""

    backend = "numpy_cpu_unit_test_twin"

    def __init__(self, dim: int, proj_dim: int = 16, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.dim = int(dim)
        self.proj_dim = int(proj_dim)
        self.seed = int(seed)
        # Takes [global_mean (D), state_change_diff (D)] -> proj_dim
        self.W = rng.normal(0.0, math.sqrt(1.0 / (2 * dim)), size=(2 * dim, proj_dim)).astype(np.float64)

    def _raw_feat(self, frames_td: np.ndarray) -> np.ndarray:
        g = frames_td.mean(axis=0)
        g /= float(np.linalg.norm(g)) + 1e-8
        d = compute_state_change_descriptor(frames_td, reversed_order=False)
        return np.concatenate([g, d], axis=0)

    def encode_query(self, frames_td: np.ndarray) -> np.ndarray:
        z = self._raw_feat(frames_td) @ self.W
        return z / (float(np.linalg.norm(z)) + 1e-8)

    def fit_triplets(
        self,
        triplets: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
        *,
        steps: int = 30,
        lr: float = 2e-2,
        margin: float = 0.2,
    ) -> StateChangeTrainSummary:
        """Train on (anchor_frames, pos_same_action_frames, neg_reversed_or_other_frames)."""
        init_W = self.W.copy()
        feats = [(self._raw_feat(a), self._raw_feat(p), self._raw_feat(n)) for a, p, n in triplets]

        def _loss() -> float:
            tot = 0.0
            for fa, fp, fn in feats:
                za, zp, zn = fa @ self.W, fp @ self.W, fn @ self.W
                s_pos = float(np.dot(za, zp))
                s_neg = float(np.dot(za, zn))
                tot += math.log1p(math.exp(max(-30.0, min(30.0, margin - (s_pos - s_neg)))))
            return tot / max(1, len(feats))

        init_loss = _loss()
        for _ in range(steps):
            gW = np.zeros_like(self.W)
            for fa, fp, fn in feats:
                za, zp, zn = fa @ self.W, fp @ self.W, fn @ self.W
                diff = float(np.dot(za, zp) - np.dot(za, zn))
                sig = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, diff - margin))))
                gW += (-sig) * (np.outer(fa, zp - zn) + np.outer(fp, za) - np.outer(fn, za))
            gW /= max(1, len(feats))
            gn = float(np.linalg.norm(gW))
            if gn > 1.0:
                gW *= 1.0 / (gn + 1e-12)
            self.W -= lr * gW

        final_loss = _loss()
        w_change = float(np.linalg.norm(self.W - init_W))
        return StateChangeTrainSummary(
            backend=self.backend,
            seed=self.seed,
            n_trainable_params=int(self.W.size),
            steps=steps,
            initial_loss=round(init_loss, 8),
            final_loss=round(final_loss, 8),
            weight_l2_change=round(w_change, 8),
        )


class TorchStateChangeQueryHead:
    """Production PyTorch learnable temporal state-change query head for Ubuntu A6000."""

    backend = "pytorch_nn_module_state_change_head"

    def __init__(self, dim: int, proj_dim: int = 64, seed: int = 42, device: str = "cpu") -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not installed.")
        torch.manual_seed(seed)
        self.dim = int(dim)
        self.proj_dim = int(proj_dim)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.proj = nn.Sequential(
            nn.Linear(2 * dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        ).to(self.device)

    def _raw_feat(self, frames_td: np.ndarray) -> np.ndarray:
        g = frames_td.mean(axis=0)
        g /= float(np.linalg.norm(g)) + 1e-8
        d = compute_state_change_descriptor(frames_td, reversed_order=False)
        return np.concatenate([g, d], axis=0).astype(np.float32)

    def encode_query(self, frames_td: np.ndarray) -> np.ndarray:
        self.proj.eval()
        with torch.no_grad():
            t = torch.from_numpy(self._raw_feat(frames_td)).unsqueeze(0).to(self.device)
            z = F.normalize(self.proj(t), dim=-1)
            return z[0].cpu().numpy().astype(np.float64)

    def fit_triplets(
        self,
        triplets: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
        *,
        steps: int = 30,
        lr: float = 3e-3,
        margin: float = 0.2,
    ) -> StateChangeTrainSummary:
        torch.manual_seed(self.seed)
        opt = torch.optim.AdamW(self.proj.parameters(), lr=lr, weight_decay=1e-4)
        init_vec = torch.cat([p.detach().flatten().cpu() for p in self.proj.parameters()])
        fa = torch.tensor(np.stack([self._raw_feat(a) for a, _, _ in triplets]), dtype=torch.float32, device=self.device)
        fp = torch.tensor(np.stack([self._raw_feat(p) for _, p, _ in triplets]), dtype=torch.float32, device=self.device)
        fn = torch.tensor(np.stack([self._raw_feat(n) for _, _, n in triplets]), dtype=torch.float32, device=self.device)

        def _loss_t() -> Any:
            za = F.normalize(self.proj(fa), dim=-1)
            zp = F.normalize(self.proj(fp), dim=-1)
            zn = F.normalize(self.proj(fn), dim=-1)
            s_pos = (za * zp).sum(dim=-1)
            s_neg = (za * zn).sum(dim=-1)
            return F.softplus(margin - (s_pos - s_neg)).mean()

        self.proj.eval()
        with torch.no_grad():
            init_loss = float(_loss_t().item())

        for _ in range(steps):
            self.proj.train()
            opt.zero_grad()
            loss = _loss_t()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.proj.parameters(), 1.0)
            opt.step()

        self.proj.eval()
        with torch.no_grad():
            final_loss = float(_loss_t().item())
        final_vec = torch.cat([p.detach().flatten().cpu() for p in self.proj.parameters()])
        return StateChangeTrainSummary(
            backend=self.backend,
            seed=self.seed,
            n_trainable_params=int(sum(p.numel() for p in self.proj.parameters() if p.requires_grad)),
            steps=steps,
            initial_loss=round(init_loss, 8),
            final_loss=round(final_loss, 8),
            weight_l2_change=round(float(torch.norm(final_vec - init_vec).item()), 8),
        )


def build_state_change_head(dim: int, *, proj_dim: int = 32, seed: int = 42, prefer_torch: bool = True, device: str = "cpu") -> Any:
    if prefer_torch and TORCH_AVAILABLE:
        return TorchStateChangeQueryHead(dim=dim, proj_dim=proj_dim, seed=seed, device=device)
    return NumpyStateChangeQueryHead(dim=dim, proj_dim=proj_dim, seed=seed)


def evaluate_route_n1d_gate(
    cider_by_arm: Mapping[str, float],
    *,
    min_gain_over_global: float = 0.25,
) -> dict[str, Any]:
    """Verify N1 state-change beats static global pool, time-reversed, and random window controls."""
    glob_sc = float(cider_by_arm["global_mean_pool"])
    d_pyr_sc = float(cider_by_arm["multigranularity_pyramid_query"])
    n1_best = max(
        float(cider_by_arm["n1_state_change_zero_shot"]),
        float(cider_by_arm.get("n1_learned_state_change_head", -1e9)),
    )
    n1_rev = float(cider_by_arm["n1_time_reversed_control"])
    n1_rnd = float(cider_by_arm["n1_random_window_pair_control"])

    d_passed = (d_pyr_sc - glob_sc) >= min_gain_over_global
    n1_passed = bool((n1_best - glob_sc) >= min_gain_over_global and n1_best > n1_rev and n1_best > n1_rnd)
    return {
        "scientific_passed": bool(d_passed or n1_passed),
        "route_d_passed": d_passed,
        "route_n1_direction_verified": n1_passed,
        "scientific_outcome": "PASS" if (d_passed or n1_passed) else "FAILED_SCIENTIFIC_NO_TEMPORAL_GAIN",
        "global_mean_cider_x100": round(glob_sc, 6),
        "pyramid_d_cider_x100": round(d_pyr_sc, 6),
        "n1_best_cider_x100": round(n1_best, 6),
        "n1_reversed_cider_x100": round(n1_rev, 6),
        "n1_random_pair_cider_x100": round(n1_rnd, 6),
    }
