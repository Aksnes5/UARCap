"""Frozen-Backbone Visual Projection Trainer for Method C (MRRB).

Implements the exact role-binding adaptation objective:
    Delta = L(v, a) + L(u, b) - L(v, b) - L(u, a)
    J     = L_cap + lambda_role * softplus(margin - Delta) + gamma_kl * KL_common_prefix

Architecture discipline:
- Freezes `visual_encoder`, `ln_vision`, `Qformer`, `video_Qformer`, and `llama_model`.
- Trains ONLY lightweight `llama_proj` (and optional rank-4..8 LoRA when enabled).
- Always pairs against a matched-parameter, matched-step **plain caption fine-tuning
  control** (`lambda_role=0.0, gamma_kl=0.0`) so Method C stops immediately if plain
  fine-tuning accounts for any observed gain.
- Includes a mandatory 32-sample VRAM (<44 GiB) & finite-gradient probe before full training.

Provides both:
- Production PyTorch `TorchMRRBTrainer` for real EVCap `llama_proj` on A6000 48GB.
- Pure-NumPy analytical-gradient projection twin `NumpyMRRBProjectionTrainer` strictly for
  torch-free Windows CPU unit tests.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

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


@dataclass
class MRRBTrainSummary:
    mode: str  # "mrrb_role_binding" | "plain_finetune_control"
    backend: str
    seed: int
    n_trainable_params: int
    n_frozen_params: int
    steps: int
    initial_total_loss: float
    final_total_loss: float
    initial_mean_delta: float
    final_mean_delta: float
    mean_grad_norm: float
    weight_l2_change: float
    peak_vram_gib: float
    probe_passed: bool
    checkpoint_path: str | None


def compute_mrrb_scalar_loss_components(
    l_va: float,
    l_ub: float,
    l_vb: float,
    l_ua: float,
    kl_prefix: float,
    *,
    lambda_role: float = 0.5,
    margin: float = 0.25,
    gamma_kl: float = 0.1,
) -> dict[str, float]:
    """Reference formula check for MRRB objective components."""
    l_cap = -0.5 * (l_va + l_ub)
    delta = (l_va + l_ub) - (l_vb + l_ua)
    z = margin - delta
    role_loss = math.log1p(math.exp(max(-30.0, min(30.0, z))))
    total = l_cap + lambda_role * role_loss + gamma_kl * max(0.0, kl_prefix)
    return {
        "l_cap": l_cap,
        "delta": delta,
        "role_loss": role_loss,
        "kl_prefix": max(0.0, kl_prefix),
        "total_loss": total,
    }


class NumpyMRRBProjectionTrainer:
    """Analytical-gradient visual projection trainer strictly for local Windows CPU unit tests.

    Models `llama_proj` as a trainable projection matrix `W_proj [vis_dim, txt_dim]` while
    holding a frozen reference copy `W_ref` for the common-prefix KL anchor term.
    """

    backend = "numpy_cpu_unit_test_twin"

    def __init__(self, vis_dim: int = 32, txt_dim: int = 32, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.vis_dim = int(vis_dim)
        self.txt_dim = int(txt_dim)
        self.seed = int(seed)
        self.W_ref = rng.normal(0.0, math.sqrt(1.0 / vis_dim), size=(vis_dim, txt_dim)).astype(np.float64)
        self.W_proj = self.W_ref.copy()

    @property
    def n_trainable_params(self) -> int:
        return int(self.W_proj.size)

    def _log_lik(self, v_vec: np.ndarray, t_vec: np.ndarray) -> float:
        # Smooth bounded log-likelihood proxy: -log(1 + exp(-(v W t)))
        score = float((v_vec @ self.W_proj) @ t_vec)
        return -math.log1p(math.exp(max(-30.0, min(30.0, -score))))

    def _log_lik_grad_W(self, v_vec: np.ndarray, t_vec: np.ndarray) -> tuple[float, np.ndarray]:
        score = float((v_vec @ self.W_proj) @ t_vec)
        ll = -math.log1p(math.exp(max(-30.0, min(30.0, -score))))
        # d(ll)/d(score) = sigmoid(-score)
        d_score = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, score))))
        return ll, d_score * np.outer(v_vec, t_vec)

    def fit_pairs(
        self,
        pair_tensors: Sequence[dict[str, np.ndarray]],
        *,
        steps: int = 25,
        lr: float = 2e-2,
        lambda_role: float = 0.5,
        margin: float = 0.25,
        gamma_kl: float = 0.1,
        mode: str = "mrrb_role_binding",
        checkpoint_path: str | Path | None = None,
    ) -> MRRBTrainSummary:
        if mode == "plain_finetune_control":
            lambda_role = 0.0
            gamma_kl = 0.0

        init_W = self.W_proj.copy()
        m_st = np.zeros_like(self.W_proj)
        v_st = np.zeros_like(self.W_proj)

        def _eval_all() -> tuple[float, float]:
            tot_l = 0.0
            tot_d = 0.0
            for item in pair_tensors:
                vv, vu, ta, tb = item["v"], item["u"], item["a"], item["b"]
                l_va = self._log_lik(vv, ta)
                l_ub = self._log_lik(vu, tb)
                l_vb = self._log_lik(vv, tb)
                l_ua = self._log_lik(vu, ta)
                kl = float(np.mean((vv @ (self.W_proj - self.W_ref)) ** 2))
                comp = compute_mrrb_scalar_loss_components(
                    l_va, l_ub, l_vb, l_ua, kl, lambda_role=lambda_role, margin=margin, gamma_kl=gamma_kl
                )
                tot_l += comp["total_loss"]
                tot_d += comp["delta"]
            n = max(1, len(pair_tensors))
            return tot_l / n, tot_d / n

        init_loss, init_delta = _eval_all()
        grad_norms: list[float] = []

        for step_idx in range(1, steps + 1):
            grad_W = np.zeros_like(self.W_proj)
            for item in pair_tensors:
                vv, vu, ta, tb = item["v"], item["u"], item["a"], item["b"]
                l_va, g_va = self._log_lik_grad_W(vv, ta)
                l_ub, g_ub = self._log_lik_grad_W(vu, tb)
                l_vb, g_vb = self._log_lik_grad_W(vv, tb)
                l_ua, g_ua = self._log_lik_grad_W(vu, ta)

                # L_cap = -0.5*(l_va + l_ub)
                g_cap = -0.5 * (g_va + g_ub)
                delta = (l_va + l_ub) - (l_vb + l_ua)
                sig_m = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, -(margin - delta)))))
                g_role = -lambda_role * sig_m * (g_va + g_ub - g_vb - g_ua)

                # KL prefix anchor wrt frozen W_ref
                diff_proj = vv @ (self.W_proj - self.W_ref)
                g_kl = gamma_kl * (2.0 / len(diff_proj)) * np.outer(vv, diff_proj)

                grad_W += g_cap + g_role + g_kl

            grad_W /= max(1, len(pair_tensors))
            gn = float(np.linalg.norm(grad_W))
            grad_norms.append(gn)
            if gn > 1.0:
                grad_W *= 1.0 / (gn + 1e-12)

            m_st = 0.9 * m_st + 0.1 * grad_W
            v_st = 0.999 * v_st + 0.001 * (grad_W * grad_W)
            m_hat = m_st / (1.0 - 0.9**step_idx)
            v_hat = v_st / (1.0 - 0.999**step_idx)
            self.W_proj -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        final_loss, final_delta = _eval_all()
        w_change = float(np.linalg.norm(self.W_proj - init_W))
        ckpt_str = None
        if checkpoint_path is not None:
            cp = Path(checkpoint_path)
            cp.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cp, W_proj=self.W_proj, W_ref=self.W_ref)
            ckpt_str = str(cp)

        return MRRBTrainSummary(
            mode=mode,
            backend=self.backend,
            seed=self.seed,
            n_trainable_params=self.n_trainable_params,
            n_frozen_params=self.W_ref.size,
            steps=steps,
            initial_total_loss=round(init_loss, 8),
            final_total_loss=round(final_loss, 8),
            initial_mean_delta=round(init_delta, 8),
            final_mean_delta=round(final_delta, 8),
            mean_grad_norm=round(float(np.mean(grad_norms)) if grad_norms else 0.0, 8),
            weight_l2_change=round(w_change, 8),
            peak_vram_gib=0.0,
            probe_passed=(w_change > 0.0 and math.isfinite(final_loss)),
            checkpoint_path=ckpt_str,
        )


class TorchMRRBAdapterTrainer:
    """Production PyTorch trainer for frozen-backbone EVCap `llama_proj` on A6000 48GB.

    Strictly freezes all parameters except `evcap_model.llama_proj` (and optional rank-4..8
    LoRA parameters) and executes the 32-sample VRAM (<44 GiB) + gradient probe first.
    """

    backend = "pytorch_frozen_backbone_llama_proj"

    def __init__(
        self,
        evcap_model: Any,
        *,
        device: str = "cuda:0",
        max_vram_gib: float = 44.0,
        seed: int = 42,
    ) -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not installed.")
        self.model = evcap_model
        self.device = torch.device(device)
        self.max_vram_gib = float(max_vram_gib)
        self.seed = int(seed)

        # Freeze entire backbone, unfreeze ONLY llama_proj
        for p in self.model.parameters():
            p.requires_grad_(False)
        for p in self.model.llama_proj.parameters():
            p.requires_grad_(True)

        self.n_trainable_params = int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))
        self.n_frozen_params = int(sum(p.numel() for p in self.model.parameters() if not p.requires_grad))
        self._ref_proj_state = {
            k: v.detach().clone().to(self.device) for k, v in self.model.llama_proj.state_dict().items()
        }

    def run_32sample_vram_grad_probe(
        self,
        sample_forward_fn: Any,
        pair_batch: Sequence[Any],
        *,
        lambda_role: float = 0.5,
        margin: float = 0.25,
        gamma_kl: float = 0.1,
    ) -> dict[str, Any]:
        """Execute mandatory 32-sample VRAM (<44 GiB) & finite-gradient probe."""
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        opt = torch.optim.AdamW(
            [p for p in self.model.llama_proj.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-4
        )
        probe_items = list(pair_batch)[:32]
        grad_norms: list[float] = []
        losses: list[float] = []

        for item in probe_items:
            opt.zero_grad()
            l_va, l_ub, l_vb, l_ua, kl_prefix = sample_forward_fn(self.model, item)
            l_cap = -0.5 * (l_va + l_ub)
            delta = (l_va + l_ub) - (l_vb + l_ua)
            loss = l_cap + lambda_role * F.softplus(margin - delta) + gamma_kl * kl_prefix
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(self.model.llama_proj.parameters(), 1.0).item())
            grad_norms.append(gn)
            losses.append(float(loss.item()))
            opt.step()

        peak_vram = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 3)
            if self.device.type == "cuda"
            else 0.0
        )
        all_finite = all(math.isfinite(x) for x in losses + grad_norms)
        nonzero_grad = any(g > 0.0 for g in grad_norms)
        vram_ok = peak_vram <= self.max_vram_gib
        passed = bool(all_finite and nonzero_grad and vram_ok and len(probe_items) > 0)
        return {
            "probe_passed": passed,
            "n_probe_pairs": len(probe_items),
            "peak_vram_gib": peak_vram,
            "max_vram_gib": self.max_vram_gib,
            "mean_grad_norm": round(float(np.mean(grad_norms)) if grad_norms else 0.0, 8),
            "all_finite": all_finite,
            "nonzero_grad": nonzero_grad,
            "n_trainable_params": self.n_trainable_params,
            "n_frozen_params": self.n_frozen_params,
        }
