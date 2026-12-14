"""Trainable Lightweight Utility Networks for EDES (Method B).

Implements matched-capacity trainable networks for the core scientific test:
1. `SingleDiffNet`: predicts `delta_real = L(v, E') - L(v, E)`
2. `DoubleDiffEDESNet`: predicts `tau = delta_real - delta_intervened`
(plus optional `PlaceboDoubleDiffNet` predicting `tau_placebo`)

All networks receive the EXACT same input feature representation, network capacity,
training split, optimizer (`AdamW`), Huber regression loss, training steps, and random seed.

Backend transparency:
- Production Ubuntu A6000 server: genuine PyTorch `nn.Module` (`TorchEDESUtilityNet`) with
  autograd, LayerNorm, GELU, Dropout, gradient clipping, and `.pt` checkpoints.
- Torch-free Windows laptop unit tests: matched analytical-gradient NumPy MLP
  (`NumpyEDESUtilityNet`) with genuine backprop, AdamW updates, Huber loss, and `.npz`
  checkpoints, explicitly tagged `backend="numpy_cpu_unit_test_twin"`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..common.evcap_bridge import extract_content_words
from .candidates import CandidateMove
from .event_window import TemporalWindowSpec

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    TORCH_AVAILABLE = True
except Exception:
    torch = None  # type: ignore
    nn = None  # type: ignore
    TORCH_AVAILABLE = False


FEATURE_DIM = 24


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def extract_move_feature_vector(
    frame_features: np.ndarray,
    base_evidence: Sequence[str],
    move: CandidateMove,
    target_window: TemporalWindowSpec,
    *,
    base_sims: Sequence[float] | None = None,
    candidate_window_sim: float | None = None,
) -> np.ndarray:
    """Extract identical fixed-length (24-dim) feature vector for SingleDiff & DoubleDiff nets.

    Strictly uses only online-available inputs (video visual features, retrieved evidence,
    candidate metadata, and target low-coverage window). NEVER accesses reference captions.
    """
    arr = np.asarray(frame_features, dtype=np.float64)
    if arr.ndim == 2:
        f_vecs = arr
    else:
        f_vecs = arr.mean(axis=tuple(range(1, arr.ndim - 1)))

    global_vec = f_vecs.mean(axis=0)
    win_vec = f_vecs[target_window.start : target_window.end].mean(axis=0)
    g_norm = float(np.linalg.norm(global_vec)) + 1e-8
    w_norm = float(np.linalg.norm(win_vec)) + 1e-8
    win_global_cos = float(np.dot(win_vec, global_vec) / (w_norm * g_norm))
    win_contrast_l2 = float(np.linalg.norm(win_vec / w_norm - global_vec / g_norm))

    k = max(1, len(base_evidence))
    is_noop = 1.0 if move.pool_source == "noop" else 0.0
    is_indb = 1.0 if move.pool_source == "in_db" else 0.0
    is_crossdb = 1.0 if move.pool_source == "cross_db" else 0.0

    slot_norm = (move.slot_index / max(1, k - 1)) if (move.slot_index >= 0 and k > 1) else 0.0
    cand_words = set(extract_content_words(move.candidate_text))
    slot_words = (
        set(extract_content_words(base_evidence[move.slot_index]))
        if 0 <= move.slot_index < len(base_evidence)
        else set()
    )
    other_words: set[str] = set()
    for idx, cap in enumerate(base_evidence):
        if idx != move.slot_index:
            other_words.update(extract_content_words(cap))

    all_base_words = slot_words | other_words
    novelty_vs_all = len(cand_words - all_base_words) / max(1, len(cand_words)) if cand_words else 0.0
    novelty_vs_other = len(cand_words - other_words) / max(1, len(cand_words)) if cand_words else 0.0
    overlap_with_slot = _jaccard(cand_words, slot_words)
    overlap_with_other = _jaccard(cand_words, other_words)
    slot_redundancy = _jaccard(slot_words, other_words)

    cand_len_norm = min(len(cand_words) / 15.0, 2.0)
    slot_len_norm = min(len(slot_words) / 15.0, 2.0)
    delta_tok_norm = float(move.delta_tokens) / 20.0
    rank_inv = 1.0 / (1.0 + max(0, move.candidate_rank)) if move.candidate_rank >= 0 else 0.0

    b_sims = list(base_sims) if base_sims is not None and len(base_sims) == len(base_evidence) else [0.3] * len(base_evidence)
    slot_sim = float(b_sims[move.slot_index]) if 0 <= move.slot_index < len(b_sims) else 0.0
    mean_base_sim = float(np.mean(b_sims)) if b_sims else 0.0
    sim_gain_over_slot = float(move.visual_sim) - slot_sim if not is_noop else 0.0
    sim_gain_over_mean = float(move.visual_sim) - mean_base_sim if not is_noop else 0.0
    win_sim = float(candidate_window_sim) if candidate_window_sim is not None else float(move.visual_sim)

    # Compact visual temporal signature projections (first 4 normalized stats)
    t_energy = np.linalg.norm(f_vecs, axis=-1)
    t_std = float(np.std(t_energy) / (np.mean(t_energy) + 1e-8))
    win_energy_ratio = float(np.mean(t_energy[target_window.start : target_window.end]) / (np.mean(t_energy) + 1e-8))

    feats = np.array(
        [
            is_noop,
            is_indb,
            is_crossdb,
            slot_norm,
            float(move.visual_sim),
            slot_sim,
            sim_gain_over_slot,
            sim_gain_over_mean,
            win_sim,
            win_sim - float(move.visual_sim),
            rank_inv,
            novelty_vs_all,
            novelty_vs_other,
            overlap_with_slot,
            overlap_with_other,
            slot_redundancy,
            cand_len_norm,
            slot_len_norm,
            delta_tok_norm,
            float(target_window.coverage_score),
            float(target_window.start) / max(1.0, float(f_vecs.shape[0])),
            win_global_cos,
            win_contrast_l2,
            0.5 * (t_std + win_energy_ratio),
        ],
        dtype=np.float32,
    )
    assert feats.shape == (FEATURE_DIM,)
    return feats


@dataclass
class TrainingSummary:
    model_name: str
    target_kind: str  # "delta_real" | "tau" | "tau_placebo"
    backend: str
    seed: int
    n_train_samples: int
    input_dim: int
    hidden_dim: int
    n_trainable_params: int
    epochs: int
    initial_loss: float
    final_loss: float
    mean_grad_norm_first_epoch: float
    mean_grad_norm_last_epoch: float
    weight_l2_change: float
    checkpoint_path: str | None


class NumpyEDESUtilityNet:
    """Genuine analytical-gradient 2-layer MLP + AdamW + Huber loss (local CPU twin).

    Explicitly tagged `backend="numpy_cpu_unit_test_twin"` when PyTorch is absent on
    the Windows laptop. Performs real forward, Huber loss, exact analytical backward
    pass, gradient clipping, and AdamW parameter updates.
    """

    backend = "numpy_cpu_unit_test_twin"

    def __init__(self, input_dim: int = FEATURE_DIM, hidden_dim: int = 64, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)

        # Xavier/He initialization
        self.params: dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, math.sqrt(2.0 / input_dim), size=(input_dim, hidden_dim)).astype(np.float64),
            "b1": np.zeros(hidden_dim, dtype=np.float64),
            "W2": rng.normal(0.0, math.sqrt(2.0 / hidden_dim), size=(hidden_dim, hidden_dim // 2)).astype(np.float64),
            "b2": np.zeros(hidden_dim // 2, dtype=np.float64),
            "W3": rng.normal(0.0, math.sqrt(1.0 / (hidden_dim // 2)), size=(hidden_dim // 2, 1)).astype(np.float64),
            "b3": np.zeros(1, dtype=np.float64),
        }
        self.mean_x = np.zeros(input_dim, dtype=np.float64)
        self.std_x = np.ones(input_dim, dtype=np.float64)

    @property
    def n_trainable_params(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    def _norm_x(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.mean_x) / self.std_x

    def _forward_cache(self, x_norm: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        z1 = x_norm @ self.params["W1"] + self.params["b1"]
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2 = np.maximum(0.0, z2)
        out = (a2 @ self.params["W3"] + self.params["b3"]).reshape(-1)
        return out, {"x": x_norm, "z1": z1, "a1": a1, "z2": z2, "a2": a2}

    def predict(self, x: np.ndarray) -> np.ndarray:
        x2 = np.atleast_2d(np.asarray(x, dtype=np.float64))
        out, _ = self._forward_cache(self._norm_x(x2))
        return out

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        *,
        epochs: int = 30,
        batch_size: int = 32,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        huber_delta: float = 0.25,
        grad_clip: float = 1.0,
        model_name: str = "edes_net",
        target_kind: str = "tau",
        checkpoint_path: str | Path | None = None,
    ) -> TrainingSummary:
        x = np.asarray(x_train, dtype=np.float64)
        y = np.asarray(y_train, dtype=np.float64).reshape(-1)
        self.mean_x = x.mean(axis=0)
        self.std_x = np.where(x.std(axis=0) > 1e-6, x.std(axis=0), 1.0)
        x_norm = self._norm_x(x)

        init_weights = np.concatenate([p.ravel() for p in self.params.values()]).copy()
        m_state = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_state = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        rng = np.random.default_rng(self.seed)

        def _huber_loss(pred: np.ndarray, tgt: np.ndarray) -> float:
            err = np.abs(pred - tgt)
            quad = np.minimum(err, huber_delta)
            lin = err - quad
            return float(np.mean(0.5 * quad * quad + huber_delta * lin))

        initial_loss = _huber_loss(self._forward_cache(x_norm)[0], y)
        epoch_grad_norms: list[float] = []
        n = len(y)

        for _ in range(epochs):
            perm = rng.permutation(n)
            gnorms: list[float] = []
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = x_norm[idx]
                yb = y[idx]
                pred, cache = self._forward_cache(xb)
                diff = pred - yb
                # Huber gradient wrt pred
                d_out = np.where(np.abs(diff) <= huber_delta, diff, huber_delta * np.sign(diff)) / len(yb)
                d_out_col = d_out.reshape(-1, 1)

                grads: dict[str, np.ndarray] = {}
                grads["W3"] = cache["a2"].T @ d_out_col
                grads["b3"] = d_out_col.sum(axis=0)

                da2 = d_out_col @ self.params["W3"].T
                dz2 = da2 * (cache["z2"] > 0.0)
                grads["W2"] = cache["a1"].T @ dz2
                grads["b2"] = dz2.sum(axis=0)

                da1 = dz2 @ self.params["W2"].T
                dz1 = da1 * (cache["z1"] > 0.0)
                grads["W1"] = cache["x"].T @ dz1
                grads["b1"] = dz1.sum(axis=0)

                total_gn = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
                gnorms.append(total_gn)
                if total_gn > grad_clip > 0:
                    scale = grad_clip / (total_gn + 1e-12)
                    for k in grads:
                        grads[k] *= scale

                step += 1
                for k in self.params:
                    if k.startswith("W"):
                        self.params[k] *= 1.0 - lr * weight_decay
                    m_state[k] = beta1 * m_state[k] + (1.0 - beta1) * grads[k]
                    v_state[k] = beta2 * v_state[k] + (1.0 - beta2) * (grads[k] * grads[k])
                    m_hat = m_state[k] / (1.0 - beta1**step)
                    v_hat = v_state[k] / (1.0 - beta2**step)
                    self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

            epoch_grad_norms.append(float(np.mean(gnorms)) if gnorms else 0.0)

        final_loss = _huber_loss(self._forward_cache(x_norm)[0], y)
        final_weights = np.concatenate([p.ravel() for p in self.params.values()])
        weight_change = float(np.linalg.norm(final_weights - init_weights))

        ckpt_str = None
        if checkpoint_path is not None:
            cp = Path(checkpoint_path)
            cp.parent.mkdir(parents=True, exist_ok=True)
            self.save(cp)
            ckpt_str = str(cp)

        return TrainingSummary(
            model_name=model_name,
            target_kind=target_kind,
            backend=self.backend,
            seed=self.seed,
            n_train_samples=n,
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            n_trainable_params=self.n_trainable_params,
            epochs=epochs,
            initial_loss=round(initial_loss, 8),
            final_loss=round(final_loss, 8),
            mean_grad_norm_first_epoch=round(epoch_grad_norms[0] if epoch_grad_norms else 0.0, 8),
            mean_grad_norm_last_epoch=round(epoch_grad_norms[-1] if epoch_grad_norms else 0.0, 8),
            weight_l2_change=round(weight_change, 8),
            checkpoint_path=ckpt_str,
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            mean_x=self.mean_x,
            std_x=self.std_x,
            input_dim=np.array([self.input_dim]),
            hidden_dim=np.array([self.hidden_dim]),
            seed=np.array([self.seed]),
            **self.params,
        )

    @classmethod
    def load(cls, path: str | Path) -> "NumpyEDESUtilityNet":
        data = np.load(path)
        net = cls(
            input_dim=int(data["input_dim"][0]),
            hidden_dim=int(data["hidden_dim"][0]),
            seed=int(data["seed"][0]),
        )
        net.mean_x = data["mean_x"]
        net.std_x = data["std_x"]
        for k in list(net.params.keys()):
            net.params[k] = data[k]
        return net


class TorchEDESUtilityNet:
    """Production PyTorch `nn.Module` Set/MLP Utility Learner for Ubuntu A6000 server."""

    backend = "pytorch_nn_module_autograd"

    def __init__(self, input_dim: int = FEATURE_DIM, hidden_dim: int = 64, seed: int = 42, device: str = "cpu") -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is not installed in this environment.")
        torch.manual_seed(seed)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)
        self.device = torch.device(device)

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        ).to(self.device)
        self.mean_x = np.zeros(input_dim, dtype=np.float32)
        self.std_x = np.ones(input_dim, dtype=np.float32)

    @property
    def n_trainable_params(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters() if p.requires_grad))

    def predict(self, x: np.ndarray) -> np.ndarray:
        self.net.eval()
        x_norm = (np.atleast_2d(np.asarray(x, dtype=np.float32)) - self.mean_x) / self.std_x
        with torch.no_grad():
            t = torch.from_numpy(x_norm).to(self.device)
            return self.net(t).squeeze(-1).cpu().numpy().astype(np.float64)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        *,
        epochs: int = 30,
        batch_size: int = 32,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        huber_delta: float = 0.25,
        grad_clip: float = 1.0,
        model_name: str = "edes_net",
        target_kind: str = "tau",
        checkpoint_path: str | Path | None = None,
    ) -> TrainingSummary:
        torch.manual_seed(self.seed)
        x = np.asarray(x_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.float32).reshape(-1)
        self.mean_x = x.mean(axis=0)
        self.std_x = np.where(x.std(axis=0) > 1e-6, x.std(axis=0), 1.0).astype(np.float32)
        x_t = torch.from_numpy((x - self.mean_x) / self.std_x).to(self.device)
        y_t = torch.from_numpy(y).to(self.device)

        loss_fn = nn.HuberLoss(delta=huber_delta)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)

        init_vec = torch.cat([p.detach().flatten().cpu() for p in self.net.parameters()])
        self.net.eval()
        with torch.no_grad():
            initial_loss = float(loss_fn(self.net(x_t).squeeze(-1), y_t).item())

        n = len(y)
        epoch_gnorms: list[float] = []
        for _ in range(epochs):
            self.net.train()
            perm = torch.randperm(n, device=self.device)
            gnorms: list[float] = []
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                opt.zero_grad()
                pred = self.net(x_t[idx]).squeeze(-1)
                loss = loss_fn(pred, y_t[idx])
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(self.net.parameters(), grad_clip).item())
                gnorms.append(gn)
                opt.step()
            epoch_gnorms.append(float(np.mean(gnorms)) if gnorms else 0.0)

        self.net.eval()
        with torch.no_grad():
            final_loss = float(loss_fn(self.net(x_t).squeeze(-1), y_t).item())
        final_vec = torch.cat([p.detach().flatten().cpu() for p in self.net.parameters()])
        weight_change = float(torch.norm(final_vec - init_vec).item())

        ckpt_str = None
        if checkpoint_path is not None:
            cp = Path(checkpoint_path)
            cp.parent.mkdir(parents=True, exist_ok=True)
            self.save(cp)
            ckpt_str = str(cp)

        return TrainingSummary(
            model_name=model_name,
            target_kind=target_kind,
            backend=self.backend,
            seed=self.seed,
            n_train_samples=n,
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            n_trainable_params=self.n_trainable_params,
            epochs=epochs,
            initial_loss=round(initial_loss, 8),
            final_loss=round(final_loss, 8),
            mean_grad_norm_first_epoch=round(epoch_gnorms[0] if epoch_gnorms else 0.0, 8),
            mean_grad_norm_last_epoch=round(epoch_gnorms[-1] if epoch_gnorms else 0.0, 8),
            weight_l2_change=round(weight_change, 8),
            checkpoint_path=ckpt_str,
        )

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "input_dim": self.input_dim,
                "hidden_dim": self.hidden_dim,
                "seed": self.seed,
                "mean_x": self.mean_x,
                "std_x": self.std_x,
                "state_dict": self.net.state_dict(),
            },
            str(path),
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "TorchEDESUtilityNet":
        ckpt = torch.load(str(path), map_location=device)
        obj = cls(
            input_dim=int(ckpt["input_dim"]),
            hidden_dim=int(ckpt["hidden_dim"]),
            seed=int(ckpt["seed"]),
            device=device,
        )
        obj.mean_x = ckpt["mean_x"]
        obj.std_x = ckpt["std_x"]
        obj.net.load_state_dict(ckpt["state_dict"])
        obj.net.eval()
        return obj


def build_utility_network(
    *,
    input_dim: int = FEATURE_DIM,
    hidden_dim: int = 64,
    seed: int = 42,
    prefer_torch: bool = True,
    device: str = "cpu",
) -> TorchEDESUtilityNet | NumpyEDESUtilityNet:
    if prefer_torch and TORCH_AVAILABLE:
        return TorchEDESUtilityNet(input_dim=input_dim, hidden_dim=hidden_dim, seed=seed, device=device)
    return NumpyEDESUtilityNet(input_dim=input_dim, hidden_dim=hidden_dim, seed=seed)


def train_matched_single_and_double_diff(
    x_train: np.ndarray,
    y_delta_real: np.ndarray,
    y_tau: np.ndarray,
    *,
    y_tau_placebo: np.ndarray | None = None,
    hidden_dim: int = 64,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-3,
    seed: int = 42,
    checkpoint_dir: str | Path | None = None,
    prefer_torch: bool = True,
    device: str = "cpu",
) -> dict[str, Any]:
    """Train matched-capacity SingleDiff (`delta_real`) vs DoubleDiff (`tau`) networks.

    Guarantees identical capacity, input features, split, epochs, batch size, optimizer,
    and random seed so any evaluation gain reflects the double-difference supervision signal.
    """
    cdir = Path(checkpoint_dir) if checkpoint_dir else None
    ext = ".pt" if (prefer_torch and TORCH_AVAILABLE) else ".npz"

    single_net = build_utility_network(
        input_dim=x_train.shape[1], hidden_dim=hidden_dim, seed=seed, prefer_torch=prefer_torch, device=device
    )
    single_summary = single_net.fit(
        x_train,
        y_delta_real,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        model_name="single_diff_learned",
        target_kind="delta_real",
        checkpoint_path=(cdir / f"single_diff_seed{seed}{ext}") if cdir else None,
    )

    double_net = build_utility_network(
        input_dim=x_train.shape[1], hidden_dim=hidden_dim, seed=seed, prefer_torch=prefer_torch, device=device
    )
    double_summary = double_net.fit(
        x_train,
        y_tau,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        model_name="edes_double_diff",
        target_kind="tau",
        checkpoint_path=(cdir / f"edes_double_diff_seed{seed}{ext}") if cdir else None,
    )

    assert single_summary.n_trainable_params == double_summary.n_trainable_params

    placebo_net = None
    placebo_summary = None
    if y_tau_placebo is not None:
        placebo_net = build_utility_network(
            input_dim=x_train.shape[1], hidden_dim=hidden_dim, seed=seed, prefer_torch=prefer_torch, device=device
        )
        placebo_summary = placebo_net.fit(
            x_train,
            y_tau_placebo,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            model_name="placebo_window_double_diff",
            target_kind="tau_placebo",
            checkpoint_path=(cdir / f"placebo_double_diff_seed{seed}{ext}") if cdir else None,
        )

    return {
        "single_diff_net": single_net,
        "double_diff_net": double_net,
        "placebo_diff_net": placebo_net,
        "summaries": {
            "single_diff": asdict(single_summary),
            "double_diff": asdict(double_summary),
            "placebo_diff": asdict(placebo_summary) if placebo_summary else None,
        },
        "capacity_matched": True,
        "n_trainable_params_each": double_summary.n_trainable_params,
    }
