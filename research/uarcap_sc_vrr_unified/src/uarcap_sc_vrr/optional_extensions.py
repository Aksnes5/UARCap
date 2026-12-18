"""Strictly Decoupled Optional Supplementary Extensions (NEVER Forced into Core `SC-VRR`).

Per P1 approval:
  - Pure-retriever `SC-VRR + EC-MULD` is the primary recommended method.
  - The two modules below are INDEPENDENT optional supplements requiring explicit opt-in:
      1. `IntrinsicAttentionVisualGateTorch` (`IA-VBG`, ~162 params) + `UniformRetBiasControlTorch`
         (1-param blanket-suppression control) + `evaluate_visual_swap_sensitivity`
      2. `RLOOLiteCalibrator` (2-sample RLOO Stage-B calibrator on `SCVRRRetrieverTorch.log_prob_slate`)
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .protocol import ensure_v5_validity_src_on_path
from .sc_vrr_model import SCVRRRetrieverTorch

ensure_v5_validity_src_on_path()
from uarcap_next_gen.gpu_ledger import PersistentGPUBudgetLedger  # noqa: E402
from uarcap_next_gen.vv_abg_torch import VVABGAttentionContext  # noqa: E402


# ---------------------------------------------------------------------------
# Optional Supplement 1: ~162-Parameter `IA-VBG` + 1-Parameter `Uniform-Ret-Bias`
# ---------------------------------------------------------------------------

class UniformRetBiasControlTorch(nn.Module):
    """1-parameter blanket-suppression control (`b_j = -alpha <= 0` for all retrieved tokens).

    Mandatory control: any learned generator gate MUST strictly beat this 1-param control AND
    degrade significantly under Visual-Swap to prove selective visual verification!
    """

    def __init__(self, num_llama_layers: int = 32) -> None:
        super().__init__()
        self.num_llama_layers = int(num_llama_layers)
        self.raw_alpha = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.register_buffer("_log2", torch.log(torch.tensor(2.0, dtype=torch.float32)), persistent=False)
        self.register_buffer("_ones_scales", torch.ones((self.num_llama_layers,), dtype=torch.float32), persistent=False)

    def effective_alpha(self) -> torch.Tensor:
        val = F.softplus(self.raw_alpha) - self._log2
        if (not torch.is_grad_enabled()) and float(self.raw_alpha.item()) <= 0.0:
            return torch.zeros_like(val)
        return val

    @torch.no_grad()
    def clamp_nonnegative_alpha_(self) -> None:
        self.raw_alpha.clamp_(min=0.0)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, retrieved_token_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = self.effective_alpha()
        mask = retrieved_token_mask.bool()
        bias = torch.where(mask, -alpha.expand_as(mask.float()), torch.zeros_like(mask.float()))
        if not self.training:
            bias = torch.clamp(bias, max=0.0)
        return bias, self._ones_scales

    def apply_to_llama(
        self,
        llama_model: nn.Module,
        token_bias: torch.Tensor,
        *,
        prompt_len: int,
        ret_end: int,
    ) -> VVABGAttentionContext:
        return VVABGAttentionContext(
            llama_model=llama_model,
            token_bias=token_bias,
            layer_scales=self._ones_scales,
            prompt_len=int(prompt_len),
            gate_start_pos=int(ret_end),
        )


class IntrinsicAttentionVisualGateTorch(nn.Module):
    """~162-parameter Intrinsic-Attention Visual Verification Gate (`IA-VBG`).

    Reads 6 scale-invariant verification features per retrieved token (ZERO 4096x128 matrices!):
      f_0: Frozen early-layer Llama attention mass from token j onto visual tokens
      f_1: Frozen early-layer Llama visual-attention peakiness (1 - normalized entropy)
      f_2: Calibrated X-CLIP retrieval z-score of parent caption
      f_3: Cross-caption lexical consensus support ratio in [0, 1]
      f_4: Normalized frozen training-corpus IDF of token j
      f_5: Normalized caption rank in [0, 1]

    Applies bias strictly at `q_abs >= ret_end` (zero 2-hop suffix leakage, V5-S2 fixed)
    with exact zero-init short-circuit when `alpha == 0`.
    """

    def __init__(self, *, num_llama_layers: int = 32, hidden_dim: int = 16, n_features: int = 6) -> None:
        super().__init__()
        self.num_llama_layers = int(num_llama_layers)
        self.n_features = int(n_features)
        self.mlp = nn.Sequential(
            nn.Linear(self.n_features, int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), 1),
        )
        nn.init.constant_(self.mlp[-1].bias, -1.0)
        self.raw_alpha = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.register_buffer("_log2", torch.log(torch.tensor(2.0, dtype=torch.float32)), persistent=False)
        self.raw_layer_scales = nn.Parameter(
            torch.full((self.num_llama_layers,), math.log(math.e - 1.0), dtype=torch.float32)
        )

    def effective_alpha(self) -> torch.Tensor:
        val = F.softplus(self.raw_alpha) - self._log2
        if (not torch.is_grad_enabled()) and float(self.raw_alpha.item()) <= 0.0:
            return torch.zeros_like(val)
        return val

    def effective_layer_scales(self) -> torch.Tensor:
        return F.softplus(self.raw_layer_scales)

    @torch.no_grad()
    def clamp_nonnegative_alpha_(self) -> None:
        self.raw_alpha.clamp_(min=0.0)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @staticmethod
    @torch.no_grad()
    def extract_intrinsic_visual_attention(
        llama_model: nn.Module,
        prompt_embeds: torch.Tensor,  # [1, L_p, H]
        vis_span: tuple[int, int],
        *,
        probe_layers: int = 2,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract frozen Llama early-layer visual attention mass & peakiness `[1, L_p]`."""
        dev = prompt_embeds.device
        L_p = int(prompt_embeds.shape[1])
        vis_start, vis_end = int(vis_span[0]), int(vis_span[1])
        attn_mask = torch.ones((1, L_p), dtype=torch.long, device=dev)
        out = llama_model(
            inputs_embeds=prompt_embeds,
            attention_mask=attn_mask,
            use_cache=False,
            output_attentions=True,
            return_dict=True,
        )
        attns = out.attentions
        n_use = min(int(probe_layers), len(attns))
        mass_acc = torch.zeros((1, L_p), dtype=torch.float32, device=dev)
        peak_acc = torch.zeros((1, L_p), dtype=torch.float32, device=dev)
        n_vis = max(1, vis_end - vis_start)
        log_n_vis = math.log(float(n_vis)) if n_vis > 1 else 1.0

        for l_idx in range(n_use):
            a_vis = attns[l_idx][:, :, :, vis_start:vis_end].float().mean(dim=1)  # [1, L_p, n_vis]
            mass = a_vis.sum(dim=-1)
            p_cond = a_vis / mass.clamp(min=1e-8).unsqueeze(-1)
            ent = -(p_cond * torch.log(p_cond.clamp(min=1e-12))).sum(dim=-1)
            peak = 1.0 - (ent / log_n_vis).clamp(min=0.0, max=1.0)
            mass_acc = mass_acc + mass
            peak_acc = peak_acc + peak

        return mass_acc / float(n_use), peak_acc / float(n_use)

    def forward(
        self,
        token_features: torch.Tensor,  # [B, L_p, 6]
        retrieved_token_mask: torch.Tensor,  # [B, L_p] bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = self.effective_alpha()
        penalty = F.softplus(self.mlp(token_features.float()).squeeze(-1))
        raw_bias = -alpha * penalty
        mask = retrieved_token_mask.bool()
        bias = torch.where(mask, raw_bias, torch.zeros_like(raw_bias))
        if not self.training:
            bias = torch.clamp(bias, max=0.0)
        return bias, self.effective_layer_scales()

    def apply_to_llama(
        self,
        llama_model: nn.Module,
        token_bias: torch.Tensor,
        layer_scales: torch.Tensor,
        *,
        prompt_len: int,
        ret_end: int,
    ) -> VVABGAttentionContext:
        return VVABGAttentionContext(
            llama_model=llama_model,
            token_bias=token_bias,
            layer_scales=layer_scales,
            prompt_len=int(prompt_len),
            gate_start_pos=int(ret_end),
        )


# ---------------------------------------------------------------------------
# Optional Supplement 2: `RLOO-Lite` 2-Sample Stage-B Real-Metric Calibrator
# ---------------------------------------------------------------------------

class RLOOLiteCalibrator:
    """Optional Stage-B 2-sample RLOO calibrator directly optimizing `SCVRRRetrieverTorch.log_prob_slate`.

    Estimator for two i.i.d. slates `pi_1, pi_2 ~ pi_theta`:
        G_R = 0.5 * (R(pi_1) - R(pi_2)) * (grad log pi_theta(pi_1) - grad log pi_theta(pi_2))
    Implemented via surrogate scalar loss:
        L_RLOO = -0.5 * (R(pi_1) - R(pi_2)) * (log pi_theta(pi_1) - log pi_theta(pi_2))
    Key mathematical advantages over V4.2 G_T:
      - Strictly unbiased (`E[G_R] == nabla E[R(pi)]`)
      - Strictly shift-invariant to ANY constant baseline shift `Delta_b`
      - Costs 2 cold decodes instead of 3 (33% cheaper!)
      - Naturally optimizes the sequential complementary policy `pi_theta(c_1..c_K | v)`!
    """

    def __init__(self, model: SCVRRRetrieverTorch, *, lr: float = 5e-3, tau: float = 0.08, seed: int = 42) -> None:
        self.model = model
        self.tau = float(tau)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=float(lr))
        self.rng = torch.Generator(device="cpu")
        self.rng.manual_seed(int(seed))

    def step_video(
        self,
        *,
        q_global: torch.Tensor,
        I_patches: torch.Tensor,
        pool_embs: torch.Tensor,
        pool_hubness_z: torch.Tensor | None,
        reward_fn: Callable[[Sequence[int]], float],
        k: int = 5,
        grad_clip: float = 1.0,
        ledger: PersistentGPUBudgetLedger | None = None,
        cur_vram_fn: Callable[[], float] | None = None,
        arm_name: str = "rloo_lite",
    ) -> dict[str, Any]:
        """Execute ONE 2-sample RLOO gradient step for a single video (with optional retriever-backward ledger)."""
        self.model.eval()
        pi1 = self.model.sample_slate_from_pool(
            q_global, I_patches, pool_embs, pool_hubness_z, k=k, tau=self.tau, generator=self.rng
        )
        pi2 = self.model.sample_slate_from_pool(
            q_global, I_patches, pool_embs, pool_hubness_z, k=k, tau=self.tau, generator=self.rng
        )
        r1 = float(reward_fn(pi1))
        r2 = float(reward_fn(pi2))
        diff = r1 - r2

        if abs(diff) < 1e-12:
            return {
                "pi1": pi1,
                "pi2": pi2,
                "r1": r1,
                "r2": r2,
                "reward_diff": 0.0,
                "grad_norm": 0.0,
                "skipped_tie": True,
            }

        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        lp1 = self.model.log_prob_slate(q_global, I_patches, pool_embs, pool_hubness_z, pi1, tau=self.tau)
        lp2 = self.model.log_prob_slate(q_global, I_patches, pool_embs, pool_hubness_z, pi2, tau=self.tau)
        surrogate_loss = -0.5 * float(diff) * (lp1 - lp2)
        vram_now = cur_vram_fn() if cur_vram_fn else 0.0
        if ledger is not None:
            ledger.reserve_retriever_backward_step(arm_name=arm_name, current_vram_gib=vram_now)
        tb = time.perf_counter()
        try:
            surrogate_loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(grad_clip)).item())
            self.opt.step()
            self.model.clamp_nonnegative_penalties_()
        except Exception as exc:
            if ledger is not None:
                ledger.record_retriever_backward_failure(
                    f"{type(exc).__name__}:{exc}",
                    arm_name=arm_name,
                    peak_vram_gib=cur_vram_fn() if cur_vram_fn else 0.0,
                )
            raise
        if ledger is not None:
            ledger.record_retriever_backward_completion(
                time.perf_counter() - tb,
                cur_vram_fn() if cur_vram_fn else 0.0,
                flush=True,
            )
        return {
            "pi1": pi1,
            "pi2": pi2,
            "r1": r1,
            "r2": r2,
            "reward_diff": diff,
            "grad_norm": gnorm,
            "skipped_tie": False,
        }
