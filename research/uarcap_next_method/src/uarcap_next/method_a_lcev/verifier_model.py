"""Trainable Local Counterfactual Event Verifier Head (Method A: LCEV).

Implements the mathematical formulation:
    d(v; a, b) = s(v, b) - s(v, a)          (strictly antisymmetric: d(v; b, a) = -d(v; a, b))
    v'         = v[W <- u_W]                (cross-source opposite-role visual swap on window W)
    G(v, a, b) = d(v) - E_u[d(v')]          (counterfactual event grounding gain)

Training objective:
    L = BCE_logits(d(v), y)
      + lambda_cf * softplus(margin - sgn(y) * G(v, a, b))
      + lambda_bg * (d(v_bg) - d(v))^2      (background-window invariance penalty)

Provides both:
- Production PyTorch `TorchLCEVVerifier` (`nn.Module` + AdamW + `.pt` checkpoints)
- Matched pure-NumPy analytical-gradient twin `NumpyLCEVVerifier` for Windows CPU tests.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..common.evcap_bridge import extract_content_words
from ..method_b_edes.event_window import TemporalWindowSpec, build_window_intervention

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


def encode_text_hash_embedding(text: str, dim: int = 32) -> np.ndarray:
    """Deterministic bag-of-content-words hashed unit embedding (used when X-CLIP text vecs absent)."""
    vec = np.zeros(dim, dtype=np.float32)
    words = extract_content_words(text)
    if not words:
        return vec
    for w in words:
        h = int(hashlib.sha256(w.encode("utf-8")).hexdigest()[:8], 16)
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def _reduce_frames(frame_features: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame_features, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    return arr.mean(axis=tuple(range(1, arr.ndim - 1)))


def localize_dispute_window(
    frame_features: np.ndarray,
    text_emb_a: np.ndarray,
    text_emb_b: np.ndarray,
    *,
    window_len: int = 4,
) -> tuple[TemporalWindowSpec, TemporalWindowSpec]:
    """Localize temporal window where candidate `a` vs `b` visual evidence diverges most."""
    f_vecs = _reduce_frames(frame_features)
    t_len, d_vis = f_vecs.shape
    w = max(1, min(int(window_len), t_len // 2))
    d_txt = len(text_emb_a)
    d_use = min(d_vis, d_txt)

    f_sub = f_vecs[:, :d_use]
    f_unit = f_sub / (np.linalg.norm(f_sub, axis=-1, keepdims=True) + 1e-8)
    diff_dir = (np.asarray(text_emb_b[:d_use], dtype=np.float64) - np.asarray(text_emb_a[:d_use], dtype=np.float64))
    diff_norm = float(np.linalg.norm(diff_dir)) + 1e-8
    diff_unit = diff_dir / diff_norm

    frame_disc = np.abs(f_unit @ diff_unit)
    win_scores = [(float(np.mean(frame_disc[s : s + w])), s) for s in range(0, t_len - w + 1)]
    win_scores.sort(key=lambda x: (-x[0], x[1]))
    best_sc, best_s = win_scores[0]
    dispute_win = TemporalWindowSpec(
        start=best_s, end=best_s + w, window_len=w, coverage_score=round(best_sc, 6), window_kind="dispute_event"
    )

    disjoint = [(sc, s) for sc, s in win_scores if (s + w <= dispute_win.start or s >= dispute_win.end)]
    if disjoint:
        disjoint.sort(key=lambda x: (x[0], x[1]))
        bg_sc, bg_s = disjoint[0]
    else:
        bg_s = (best_s + w) % max(1, t_len - w + 1)
        bg_sc = float(np.mean(frame_disc[bg_s : bg_s + w]))
    bg_win = TemporalWindowSpec(
        start=bg_s, end=bg_s + w, window_len=w, coverage_score=round(bg_sc, 6), window_kind="background_invariance"
    )
    return dispute_win, bg_win


@dataclass
class LCEVTrainSummary:
    backend: str
    seed: int
    n_trainable_params: int
    epochs: int
    initial_loss: float
    final_loss: float
    weight_l2_change: float
    antisymmetry_max_err: float
    checkpoint_path: str | None


class NumpyLCEVVerifier:
    """Analytical-gradient temporal-pooling verifier head (local CPU unit-test twin).

    Computes `s(v, c) = w^T tanh(W_v * pool(v) + W_t * e_c + b)` so `d(v; a, b) = s(v, b) - s(v, a)`
    is strictly antisymmetric (`d(v; b, a) == -d(v; a, b)` to machine precision).
    """

    backend = "numpy_cpu_unit_test_twin"

    def __init__(self, vis_dim: int, txt_dim: int, hidden_dim: int = 32, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.vis_dim = int(vis_dim)
        self.txt_dim = int(txt_dim)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)
        self.params: dict[str, np.ndarray] = {
            "W_att": rng.normal(0.0, math.sqrt(1.0 / vis_dim), size=(vis_dim, 1)).astype(np.float64),
            "W_v": rng.normal(0.0, math.sqrt(2.0 / vis_dim), size=(vis_dim, hidden_dim)).astype(np.float64),
            "W_t": rng.normal(0.0, math.sqrt(2.0 / txt_dim), size=(txt_dim, hidden_dim)).astype(np.float64),
            "b": np.zeros(hidden_dim, dtype=np.float64),
            "w_out": rng.normal(0.0, math.sqrt(1.0 / hidden_dim), size=(hidden_dim,)).astype(np.float64),
        }

    @property
    def n_trainable_params(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    def _pool_video(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = _reduce_frames(frames)[:, : self.vis_dim]
        logits = (f @ self.params["W_att"]).reshape(-1)
        logits = logits - np.max(logits)
        att = np.exp(logits)
        att = att / (np.sum(att) + 1e-12)
        pooled = att @ f
        return pooled, att

    def score_single(self, frames: np.ndarray, txt_emb: np.ndarray) -> float:
        pooled, _ = self._pool_video(frames)
        e = np.asarray(txt_emb, dtype=np.float64)[: self.txt_dim]
        h = np.tanh(pooled @ self.params["W_v"] + e @ self.params["W_t"] + self.params["b"])
        return float(h @ self.params["w_out"])

    def score_diff(self, frames: np.ndarray, emb_a: np.ndarray, emb_b: np.ndarray) -> float:
        return self.score_single(frames, emb_b) - self.score_single(frames, emb_a)

    def score_counterfactual_gain(
        self,
        frames: np.ndarray,
        emb_a: np.ndarray,
        emb_b: np.ndarray,
        dispute_window: TemporalWindowSpec,
        donor_frames_list: Sequence[np.ndarray],
    ) -> dict[str, float]:
        d_orig = self.score_diff(frames, emb_a, emb_b)
        d_ints: list[float] = []
        for donor in donor_frames_list:
            v_int, _ = build_window_intervention(frames, dispute_window, donor_frame_features=donor, norm_match=True)
            d_ints.append(self.score_diff(v_int, emb_a, emb_b))
        mean_d_int = float(np.mean(d_ints)) if d_ints else 0.0
        g_val = d_orig - mean_d_int
        return {"d_orig": d_orig, "mean_d_intervened": mean_d_int, "G": g_val}

    def _score_diff_and_grads(
        self, frames: np.ndarray, emb_a: np.ndarray, emb_b: np.ndarray
    ) -> tuple[float, dict[str, np.ndarray]]:
        f = _reduce_frames(frames)[:, : self.vis_dim]
        pooled, att = self._pool_video(frames)
        ea = np.asarray(emb_a, dtype=np.float64)[: self.txt_dim]
        eb = np.asarray(emb_b, dtype=np.float64)[: self.txt_dim]

        ha = np.tanh(pooled @ self.params["W_v"] + ea @ self.params["W_t"] + self.params["b"])
        hb = np.tanh(pooled @ self.params["W_v"] + eb @ self.params["W_t"] + self.params["b"])
        d_val = float((hb - ha) @ self.params["w_out"])

        dha = -(1.0 - ha * ha) * self.params["w_out"]
        dhb = (1.0 - hb * hb) * self.params["w_out"]
        d_pooled = (dha + dhb) @ self.params["W_v"].T

        # Backprop through softmax attention pooling
        # dL/d_att_t = f_t . d_pooled
        d_att = f @ d_pooled
        dot_att = float(np.sum(att * d_att))
        d_logits = att * (d_att - dot_att)

        grads = {
            "w_out": hb - ha,
            "b": dha + dhb,
            "W_v": np.outer(pooled, dha + dhb),
            "W_t": np.outer(eb, dhb) + np.outer(ea, dha),
            "W_att": (f.T @ d_logits).reshape(self.vis_dim, 1),
        }
        return d_val, grads

    def fit(
        self,
        samples: Sequence[dict[str, Any]],
        *,
        epochs: int = 20,
        lr: float = 5e-3,
        lambda_cf: float = 0.5,
        lambda_bg: float = 0.2,
        margin: float = 0.2,
        use_local_intervention: bool = True,
        checkpoint_path: str | Path | None = None,
    ) -> LCEVTrainSummary:
        init_vec = np.concatenate([p.ravel() for p in self.params.values()]).copy()
        m_st = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_st = {k: np.zeros_like(v) for k, v in self.params.items()}
        step = 0

        def _eval_loss() -> float:
            tot = 0.0
            for s in samples:
                y_sgn = 1.0 if int(s["label_prefer_b"]) == 1 else -1.0
                d_v = self.score_diff(s["frames"], s["emb_a"], s["emb_b"])
                loss_rank = math.log1p(math.exp(max(-30.0, min(30.0, -y_sgn * d_v))))
                loss_cf = 0.0
                loss_bg = 0.0
                if use_local_intervention and s.get("frames_int") is not None:
                    d_int = self.score_diff(s["frames_int"], s["emb_a"], s["emb_b"])
                    g_val = d_v - d_int
                    z = margin - y_sgn * g_val
                    loss_cf = math.log1p(math.exp(max(-30.0, min(30.0, z))))
                if use_local_intervention and s.get("frames_bg") is not None:
                    d_bg = self.score_diff(s["frames_bg"], s["emb_a"], s["emb_b"])
                    loss_bg = (d_bg - d_v) ** 2
                tot += loss_rank + lambda_cf * loss_cf + lambda_bg * loss_bg
            return tot / max(1, len(samples))

        init_loss = _eval_loss()
        for _ in range(epochs):
            agg_g = {k: np.zeros_like(v) for k, v in self.params.items()}
            for s in samples:
                y_sgn = 1.0 if int(s["label_prefer_b"]) == 1 else -1.0
                d_v, g_v = self._score_diff_and_grads(s["frames"], s["emb_a"], s["emb_b"])
                sig_rank = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, y_sgn * d_v))))
                coeff_dv = -y_sgn * sig_rank

                if use_local_intervention and s.get("frames_int") is not None:
                    d_int, g_int = self._score_diff_and_grads(s["frames_int"], s["emb_a"], s["emb_b"])
                    g_val = d_v - d_int
                    sig_cf = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, -(margin - y_sgn * g_val)))))
                    c_cf = -lambda_cf * y_sgn * sig_cf
                    coeff_dv += c_cf
                    for k in agg_g:
                        agg_g[k] += (-c_cf) * g_int[k]

                if use_local_intervention and s.get("frames_bg") is not None:
                    d_bg, g_bg = self._score_diff_and_grads(s["frames_bg"], s["emb_a"], s["emb_b"])
                    c_bg = 2.0 * lambda_bg * (d_bg - d_v)
                    coeff_dv -= c_bg
                    for k in agg_g:
                        agg_g[k] += c_bg * g_bg[k]

                for k in agg_g:
                    agg_g[k] += coeff_dv * g_v[k]

            step += 1
            inv_n = 1.0 / max(1, len(samples))
            for k in self.params:
                g = agg_g[k] * inv_n
                m_st[k] = 0.9 * m_st[k] + 0.1 * g
                v_st[k] = 0.999 * v_st[k] + 0.001 * (g * g)
                m_hat = m_st[k] / (1.0 - 0.9**step)
                v_hat = v_st[k] / (1.0 - 0.999**step)
                self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        final_loss = _eval_loss()
        final_vec = np.concatenate([p.ravel() for p in self.params.values()])
        w_change = float(np.linalg.norm(final_vec - init_vec))

        # Check exact antisymmetry across training samples
        anti_errs = [
            abs(self.score_diff(s["frames"], s["emb_a"], s["emb_b"]) + self.score_diff(s["frames"], s["emb_b"], s["emb_a"]))
            for s in samples[:10]
        ]
        max_anti = max(anti_errs) if anti_errs else 0.0

        ckpt_str = None
        if checkpoint_path is not None:
            cp = Path(checkpoint_path)
            cp.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cp, vis_dim=self.vis_dim, txt_dim=self.txt_dim, hidden_dim=self.hidden_dim, **self.params)
            ckpt_str = str(cp)

        return LCEVTrainSummary(
            backend=self.backend,
            seed=self.seed,
            n_trainable_params=self.n_trainable_params,
            epochs=epochs,
            initial_loss=round(init_loss, 8),
            final_loss=round(final_loss, 8),
            weight_l2_change=round(w_change, 8),
            antisymmetry_max_err=max_anti,
            checkpoint_path=ckpt_str,
        )


class TorchLCEVVerifier:
    """Production PyTorch `nn.Module` Temporal Event Verifier for Ubuntu A6000 server."""

    backend = "pytorch_nn_module_autograd"

    def __init__(self, vis_dim: int, txt_dim: int, hidden_dim: int = 64, seed: int = 42, device: str = "cpu") -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not installed.")
        torch.manual_seed(seed)
        self.vis_dim = int(vis_dim)
        self.txt_dim = int(txt_dim)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)
        self.device = torch.device(device)

        class _Head(nn.Module):
            def __init__(self, vd: int, td: int, hd: int) -> None:
                super().__init__()
                self.att = nn.Linear(vd, 1)
                self.v_proj = nn.Linear(vd, hd)
                self.t_proj = nn.Linear(td, hd)
                self.out = nn.Linear(hd, 1, bias=False)

            def score_single(self, frames_t: Any, txt_t: Any) -> Any:
                w = torch.softmax(self.att(frames_t).squeeze(-1), dim=-1)
                pooled = torch.sum(frames_t * w.unsqueeze(-1), dim=-2)
                h = torch.tanh(self.v_proj(pooled) + self.t_proj(txt_t))
                return self.out(h).squeeze(-1)

            def score_diff(self, frames_t: Any, emb_a: Any, emb_b: Any) -> Any:
                return self.score_single(frames_t, emb_b) - self.score_single(frames_t, emb_a)

        self.head = _Head(vis_dim, txt_dim, hidden_dim).to(self.device)

    @property
    def n_trainable_params(self) -> int:
        return int(sum(p.numel() for p in self.head.parameters() if p.requires_grad))

    def score_diff(self, frames: np.ndarray, emb_a: np.ndarray, emb_b: np.ndarray) -> float:
        self.head.eval()
        f = torch.from_numpy(_reduce_frames(frames)[:, : self.vis_dim].astype(np.float32)).unsqueeze(0).to(self.device)
        ea = torch.from_numpy(np.asarray(emb_a, dtype=np.float32)[: self.txt_dim]).unsqueeze(0).to(self.device)
        eb = torch.from_numpy(np.asarray(emb_b, dtype=np.float32)[: self.txt_dim]).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return float(self.head.score_diff(f, ea, eb).item())

    def score_counterfactual_gain(
        self,
        frames: np.ndarray,
        emb_a: np.ndarray,
        emb_b: np.ndarray,
        dispute_window: TemporalWindowSpec,
        donor_frames_list: Sequence[np.ndarray],
    ) -> dict[str, float]:
        d_orig = self.score_diff(frames, emb_a, emb_b)
        d_ints = []
        for donor in donor_frames_list:
            v_int, _ = build_window_intervention(frames, dispute_window, donor_frame_features=donor, norm_match=True)
            d_ints.append(self.score_diff(v_int, emb_a, emb_b))
        mean_d_int = float(np.mean(d_ints)) if d_ints else 0.0
        return {"d_orig": d_orig, "mean_d_intervened": mean_d_int, "G": d_orig - mean_d_int}

    def fit(
        self,
        samples: Sequence[dict[str, Any]],
        *,
        epochs: int = 20,
        lr: float = 5e-3,
        lambda_cf: float = 0.5,
        lambda_bg: float = 0.2,
        margin: float = 0.2,
        use_local_intervention: bool = True,
        checkpoint_path: str | Path | None = None,
    ) -> LCEVTrainSummary:
        torch.manual_seed(self.seed)
        opt = torch.optim.AdamW(self.head.parameters(), lr=lr, weight_decay=1e-4)
        init_vec = torch.cat([p.detach().flatten().cpu() for p in self.head.parameters()])

        def _compute_batch_loss() -> Any:
            losses = []
            for s in samples:
                y_sgn = 1.0 if int(s["label_prefer_b"]) == 1 else -1.0
                f = torch.from_numpy(_reduce_frames(s["frames"])[:, : self.vis_dim].astype(np.float32)).unsqueeze(0).to(self.device)
                ea = torch.from_numpy(np.asarray(s["emb_a"], dtype=np.float32)[: self.txt_dim]).unsqueeze(0).to(self.device)
                eb = torch.from_numpy(np.asarray(s["emb_b"], dtype=np.float32)[: self.txt_dim]).unsqueeze(0).to(self.device)
                d_v = self.head.score_diff(f, ea, eb)
                loss = F.softplus(-y_sgn * d_v)
                if use_local_intervention and s.get("frames_int") is not None:
                    f_int = torch.from_numpy(_reduce_frames(s["frames_int"])[:, : self.vis_dim].astype(np.float32)).unsqueeze(0).to(self.device)
                    d_int = self.head.score_diff(f_int, ea, eb)
                    g_val = d_v - d_int
                    loss = loss + lambda_cf * F.softplus(margin - y_sgn * g_val)
                if use_local_intervention and s.get("frames_bg") is not None:
                    f_bg = torch.from_numpy(_reduce_frames(s["frames_bg"])[:, : self.vis_dim].astype(np.float32)).unsqueeze(0).to(self.device)
                    d_bg = self.head.score_diff(f_bg, ea, eb)
                    loss = loss + lambda_bg * (d_bg - d_v).pow(2)
                losses.append(loss.mean())
            return torch.stack(losses).mean()

        self.head.eval()
        with torch.no_grad():
            init_loss = float(_compute_batch_loss().item())

        for _ in range(epochs):
            self.head.train()
            opt.zero_grad()
            loss = _compute_batch_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1.0)
            opt.step()

        self.head.eval()
        with torch.no_grad():
            final_loss = float(_compute_batch_loss().item())
        final_vec = torch.cat([p.detach().flatten().cpu() for p in self.head.parameters()])
        w_change = float(torch.norm(final_vec - init_vec).item())

        anti_errs = [
            abs(self.score_diff(s["frames"], s["emb_a"], s["emb_b"]) + self.score_diff(s["frames"], s["emb_b"], s["emb_a"]))
            for s in samples[:10]
        ]
        ckpt_str = None
        if checkpoint_path is not None:
            cp = Path(checkpoint_path)
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.head.state_dict(), str(cp))
            ckpt_str = str(cp)

        return LCEVTrainSummary(
            backend=self.backend,
            seed=self.seed,
            n_trainable_params=self.n_trainable_params,
            epochs=epochs,
            initial_loss=round(init_loss, 8),
            final_loss=round(final_loss, 8),
            weight_l2_change=round(w_change, 8),
            antisymmetry_max_err=max(anti_errs) if anti_errs else 0.0,
            checkpoint_path=ckpt_str,
        )


def build_lcev_verifier(
    vis_dim: int,
    txt_dim: int,
    *,
    hidden_dim: int = 32,
    seed: int = 42,
    prefer_torch: bool = True,
    device: str = "cpu",
) -> TorchLCEVVerifier | NumpyLCEVVerifier:
    if prefer_torch and TORCH_AVAILABLE:
        return TorchLCEVVerifier(vis_dim=vis_dim, txt_dim=txt_dim, hidden_dim=hidden_dim, seed=seed, device=device)
    return NumpyLCEVVerifier(vis_dim=vis_dim, txt_dim=txt_dim, hidden_dim=hidden_dim, seed=seed)
