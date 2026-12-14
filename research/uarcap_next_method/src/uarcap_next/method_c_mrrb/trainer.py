"""Frozen-Backbone Visual Projection Trainer for Method C (MRRB) — Full Real Execution (P0-5).

Implements the exact role-binding adaptation objective:
    Delta = L(v, a) + L(u, b) - L(v, b) - L(u, a)
    J     = L_cap + lambda_role * softplus(margin - Delta) + gamma_kl * KL_common_prefix

Fixes P0-5:
- `TorchMRRBAdapterTrainer` implements the real differentiable EVCap forward path through
  frozen `video_Qformer` -> TRAINABLE `llama_proj` -> frozen `llama_model` with exact
  causal decoder shift, computing all 4 log-likelihood terms + frozen-reference prefix KL!
- `run_32sample_vram_grad_probe` executes real optimizer/gradient steps on up to 32 pairs,
  verifies peak VRAM <= 44 GiB, finite non-zero gradients, and real weight updates, then
  cleanly restores original frozen `llama_proj` weights.
- `fit_real_evcap_pairs` executes genuine AdamW updates for BOTH `mrrb_role_binding` and
  matched-parameter, matched-step `plain_finetune_control` (`lambda_role=0, gamma_kl=0`),
  saving checkpoints and returning verifiable before/after Delta, loss, grad norm & weight delta.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..common.token_budget import RealPromptTokenizer, render_evcap_prompt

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


def evaluate_c1_scientific_verdict(
    *,
    frozen_base_cider: float,
    plain_ft_cider: float,
    mrrb_cider: float,
    mrrb_delta_gain: float,
    plain_ft_delta_gain: float,
    mrrb_weight_change: float,
    min_gain_over_plain_ft: float = 0.3,
) -> dict[str, Any]:
    """Render honest scientific verdict for C1 (MRRB vs frozen baseline & matched plain FT)."""
    checks = {
        "optimizer_updated_weights": mrrb_weight_change > 0.0,
        "mrrb_improves_role_delta_more_than_plain_ft": mrrb_delta_gain > plain_ft_delta_gain,
        "mrrb_beats_frozen_baseline_cider": mrrb_cider > frozen_base_cider,
        "mrrb_beats_plain_finetune_control": (mrrb_cider - plain_ft_cider) >= min_gain_over_plain_ft,
    }
    passed = all(checks.values())
    return {
        "scientific_passed": passed,
        "scientific_outcome": "PASS" if passed else "FAILED_PLAIN_FT_OR_NO_GAIN",
        "frozen_base_cider_x100": round(frozen_base_cider, 6),
        "plain_ft_cider_x100": round(plain_ft_cider, 6),
        "mrrb_cider_x100": round(mrrb_cider, 6),
        "mrrb_vs_plain_ft_cider": round(mrrb_cider - plain_ft_cider, 6),
        "mrrb_delta_gain": round(mrrb_delta_gain, 6),
        "plain_ft_delta_gain": round(plain_ft_delta_gain, 6),
        "checks": checks,
    }


class NumpyMRRBProjectionTrainer:
    """Analytical-gradient visual projection trainer strictly for local Windows CPU unit tests."""

    backend = "numpy_cpu_unit_test_twin"

    def __init__(self, vis_dim: int = 32, txt_dim: int = 32, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.vis_dim = int(vis_dim)
        self.txt_dim = int(txt_dim)
        self.seed = int(seed)
        self.W_ref = rng.normal(0.0, math.sqrt(1.0 / vis_dim), size=(vis_dim, txt_dim)).astype(np.float64)
        self.W_proj = self.W_ref.copy()

    def reset_to_frozen_ref(self) -> None:
        self.W_proj = self.W_ref.copy()

    @property
    def n_trainable_params(self) -> int:
        return int(self.W_proj.size)

    def _log_lik(self, v_vec: np.ndarray, t_vec: np.ndarray) -> float:
        score = float((v_vec @ self.W_proj) @ t_vec)
        return -math.log1p(math.exp(max(-30.0, min(30.0, -score))))

    def _log_lik_grad_W(self, v_vec: np.ndarray, t_vec: np.ndarray) -> tuple[float, np.ndarray]:
        score = float((v_vec @ self.W_proj) @ t_vec)
        ll = -math.log1p(math.exp(max(-30.0, min(30.0, -score))))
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
        budget_guard: Any = None,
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
        actual_steps = 0

        for step_idx in range(1, steps + 1):
            if budget_guard is not None and budget_guard.is_exceeded():
                break
            actual_steps += 1
            grad_W = np.zeros_like(self.W_proj)
            for item in pair_tensors:
                vv, vu, ta, tb = item["v"], item["u"], item["a"], item["b"]
                l_va, g_va = self._log_lik_grad_W(vv, ta)
                l_ub, g_ub = self._log_lik_grad_W(vu, tb)
                l_vb, g_vb = self._log_lik_grad_W(vv, tb)
                l_ua, g_ua = self._log_lik_grad_W(vu, ta)

                g_cap = -0.5 * (g_va + g_ub)
                delta = (l_va + l_ub) - (l_vb + l_ua)
                sig_m = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, -(margin - delta)))))
                g_role = -lambda_role * sig_m * (g_va + g_ub - g_vb - g_ua)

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
            steps=actual_steps,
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

    Freezes `visual_encoder`, `ln_vision`, `Qformer`, `video_Qformer`, and `llama_model`;
    trains ONLY `evcap_model.llama_proj` via differentiable causal-shifted teacher forcing.
    """

    backend = "pytorch_frozen_backbone_llama_proj"

    def __init__(
        self,
        evcap_model: Any,
        *,
        tokenizer: RealPromptTokenizer | None = None,
        device: str = "cuda:0",
        max_vram_gib: float = 44.0,
        precision_mode: str = "fp16",
        seed: int = 42,
    ) -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not installed.")
        self.model = evcap_model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.max_vram_gib = float(max_vram_gib)
        self.precision_mode = precision_mode
        self.seed = int(seed)

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        for p in self.model.llama_proj.parameters():
            p.requires_grad_(True)

        self.n_trainable_params = int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))
        self.n_frozen_params = int(sum(p.numel() for p in self.model.parameters() if not p.requires_grad))
        self._initial_proj_state = {
            k: v.detach().clone().cpu() for k, v in self.model.llama_proj.state_dict().items()
        }

    def restore_initial_llama_proj(self) -> None:
        """Restore `llama_proj` back to the exact frozen baseline weights."""
        state = {k: v.to(self.device) for k, v in self._initial_proj_state.items()}
        self.model.llama_proj.load_state_dict(state)

    def _autocast_ctx(self):
        dtype = torch.bfloat16 if self.precision_mode == "bf16" else torch.float16
        return torch.cuda.amp.autocast(enabled=(self.device.type == "cuda"), dtype=dtype)

    def _encode_video_hidden_frozen(self, frame_queries_np: np.ndarray) -> Any:
        """Run frozen `video_frame_position_embedding` + `video_Qformer` -> `[1, 32, 768]`."""
        with torch.no_grad(), self._autocast_ctx():
            h = torch.from_numpy(np.asarray(frame_queries_np)).to(self.device)
            if h.ndim == 3:
                h = h.unsqueeze(0)
            bs, t_frames, n_q, dim = h.shape
            pos_ids = torch.arange(t_frames, dtype=torch.long, device=self.device).unsqueeze(0).expand(bs, -1)
            pos_emb = self.model.video_frame_position_embedding(pos_ids).unsqueeze(-2)
            h = (h + pos_emb).reshape(bs, t_frames * n_q, dim)
            atts = torch.ones(h.size()[:-1], dtype=torch.long, device=self.device)
            vq_tokens = self.model.video_query_tokens.expand(bs, -1, -1)
            v_hidden = self.model.video_Qformer.bert(
                query_embeds=vq_tokens,
                encoder_hidden_states=h,
                encoder_attention_mask=atts,
                return_dict=True,
            ).last_hidden_state
            return v_hidden.detach()

    def _differentiable_caption_loglik(
        self,
        v_hidden: Any,
        evidence_captions: Sequence[str],
        target_caption: str,
    ) -> tuple[Any, Any]:
        """Compute differentiable mean target token log-likelihood & projected prefix tensor."""
        assert self.tokenizer is not None and self.tokenizer.raw_tokenizer is not None
        tok = self.tokenizer.raw_tokenizer
        emb_layer = self.model.llama_model.model.embed_tokens

        with self._autocast_ctx():
            proj = self.model.llama_proj(v_hidden)  # TRAINABLE [1, 32, 4096]
            prompt_text = render_evcap_prompt(evidence_captions, self.tokenizer.prompt_template)
            p_before, p_after = prompt_text.split("<VideoHere>")
            with torch.no_grad():
                before_ids = tok(p_before, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
                after_ids = tok(p_after, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
                bos_ids = torch.full((1, 1), self.tokenizer.bos_token_id, dtype=torch.long, device=self.device)
                t_ids = tok(target_caption.strip(), return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
                bos_emb = emb_layer(bos_ids)
                before_emb = emb_layer(before_ids)
                after_emb = emb_layer(after_ids)
                t_emb = emb_layer(t_ids)

            prompt_embeds = torch.cat([bos_emb, before_emb, proj, after_emb], dim=1)
            prefix_len = int(prompt_embeds.shape[1])
            t_len = int(t_ids.shape[1])
            inputs_embeds = torch.cat([prompt_embeds, t_emb], dim=1)
            attention_mask = torch.ones(inputs_embeds.size()[:-1], dtype=torch.long, device=self.device)

            logits = self.model.llama_model(
                inputs_embeds=inputs_embeds, attention_mask=attention_mask, return_dict=True
            ).logits
            shift_logits = logits[0, prefix_len - 1 : prefix_len + t_len - 1, :].float()
            log_probs = F.log_softmax(shift_logits, dim=-1)
            gathered = log_probs.gather(-1, t_ids[0].unsqueeze(-1)).squeeze(-1)
            valid_mask = t_ids[0] != int(self.tokenizer.pad_token_id)
            mean_ll = gathered[valid_mask].mean()
            return mean_ll, proj.float()

    def compute_evcap_mrrb_pair_terms(
        self,
        item: Mapping[str, Any],
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Real differentiable 4-term forward on one `(v, u, a, b)` pair through `llama_proj`."""
        vh_v = self._encode_video_hidden_frozen(item["frames_v"])
        vh_u = self._encode_video_hidden_frozen(item["frames_u"])
        ev_v = item.get("evidence_v", [])
        ev_u = item.get("evidence_u", [])
        cap_a = str(item["caption_a"])
        cap_b = str(item["caption_b"])

        l_va, proj_v = self._differentiable_caption_loglik(vh_v, ev_v, cap_a)
        l_ub, proj_u = self._differentiable_caption_loglik(vh_u, ev_u, cap_b)
        l_vb, _ = self._differentiable_caption_loglik(vh_v, ev_v, cap_b)
        l_ua, _ = self._differentiable_caption_loglik(vh_u, ev_u, cap_a)

        # Prefix drift KL proxy against frozen initial llama_proj distribution
        with torch.no_grad():
            ref_w = self._initial_proj_state["weight"].to(self.device).float()
            ref_b = self._initial_proj_state["bias"].to(self.device).float() if "bias" in self._initial_proj_state else None
            ref_pv = F.linear(vh_v.float(), ref_w, ref_b)
            ref_pu = F.linear(vh_u.float(), ref_w, ref_b)
        kl_prefix = 0.5 * (F.mse_loss(proj_v, ref_pv) + F.mse_loss(proj_u, ref_pu))
        return l_va, l_ub, l_vb, l_ua, kl_prefix

    def run_32sample_vram_grad_probe(
        self,
        pair_batch: Sequence[Mapping[str, Any]],
        *,
        sample_forward_fn: Callable[[Any, Mapping[str, Any]], tuple[Any, Any, Any, Any, Any]] | None = None,
        lambda_role: float = 0.5,
        margin: float = 0.25,
        gamma_kl: float = 0.1,
        lr: float = 1e-4,
    ) -> dict[str, Any]:
        """Execute mandatory 32-sample VRAM (<44 GiB) & real gradient/weight update probe."""
        torch.manual_seed(self.seed)
        self.restore_initial_llama_proj()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        fwd = sample_forward_fn or (lambda _m, it: self.compute_evcap_mrrb_pair_terms(it))
        trainable = [p for p in self.model.llama_proj.parameters() if p.requires_grad]
        init_vec = torch.cat([p.detach().flatten().cpu().float() for p in trainable])
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)

        probe_items = list(pair_batch)[:32]
        grad_norms: list[float] = []
        losses: list[float] = []

        for item in probe_items:
            opt.zero_grad()
            l_va, l_ub, l_vb, l_ua, kl_prefix = fwd(self.model, item)
            l_cap = -0.5 * (l_va + l_ub)
            delta = (l_va + l_ub) - (l_vb + l_ua)
            loss = l_cap + lambda_role * F.softplus(margin - delta) + gamma_kl * kl_prefix
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            grad_norms.append(gn)
            losses.append(float(loss.item()))
            opt.step()

        final_vec = torch.cat([p.detach().flatten().cpu().float() for p in trainable])
        w_change = float(torch.norm(final_vec - init_vec).item())
        peak_vram = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 3)
            if self.device.type == "cuda"
            else 0.0
        )
        # Restore frozen weights so probe leaves model clean
        self.restore_initial_llama_proj()

        all_finite = all(math.isfinite(x) for x in losses + grad_norms)
        nonzero_grad = any(g > 0.0 for g in grad_norms)
        vram_ok = peak_vram <= self.max_vram_gib
        passed = bool(all_finite and nonzero_grad and w_change > 0.0 and vram_ok and len(probe_items) > 0)
        return {
            "probe_passed": passed,
            "n_probe_pairs": len(probe_items),
            "peak_vram_gib": peak_vram,
            "max_vram_gib": self.max_vram_gib,
            "mean_grad_norm": round(float(np.mean(grad_norms)) if grad_norms else 0.0, 8),
            "weight_l2_change": round(w_change, 8),
            "all_finite": all_finite,
            "nonzero_grad": nonzero_grad,
            "n_trainable_params": self.n_trainable_params,
            "n_frozen_params": self.n_frozen_params,
        }

    def fit_real_evcap_pairs(
        self,
        pair_items: Sequence[Mapping[str, Any]],
        *,
        mode: str = "mrrb_role_binding",  # or "plain_finetune_control"
        steps: int = 128,
        lr: float = 1e-4,
        lambda_role: float = 0.5,
        margin: float = 0.25,
        gamma_kl: float = 0.1,
        checkpoint_path: str | Path | None = None,
        budget_guard: Any = None,
        sample_forward_fn: Callable[[Any, Mapping[str, Any]], tuple[Any, Any, Any, Any, Any]] | None = None,
    ) -> MRRBTrainSummary:
        """Run genuine optimizer training on `llama_proj` (MRRB or matched plain FT control)."""
        if mode == "plain_finetune_control":
            lambda_role = 0.0
            gamma_kl = 0.0

        torch.manual_seed(self.seed)
        self.restore_initial_llama_proj()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        fwd = sample_forward_fn or (lambda _m, it: self.compute_evcap_mrrb_pair_terms(it))
        trainable = [p for p in self.model.llama_proj.parameters() if p.requires_grad]
        init_vec = torch.cat([p.detach().flatten().cpu().float() for p in trainable])
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)

        eval_subset = list(pair_items)[: min(32, len(pair_items))]

        def _eval_subset() -> tuple[float, float]:
            tot_l, tot_d = 0.0, 0.0
            with torch.no_grad():
                for it in eval_subset:
                    l_va, l_ub, l_vb, l_ua, kl_p = fwd(self.model, it)
                    l_cap = -0.5 * (l_va + l_ub)
                    delta = (l_va + l_ub) - (l_vb + l_ua)
                    loss = l_cap + lambda_role * F.softplus(margin - delta) + gamma_kl * kl_p
                    tot_l += float(loss.item())
                    tot_d += float(delta.item())
            n = max(1, len(eval_subset))
            return tot_l / n, tot_d / n

        init_loss, init_delta = _eval_subset()
        grad_norms: list[float] = []
        actual_steps = 0
        n_pairs = len(pair_items)

        for step_idx in range(steps):
            if budget_guard is not None and budget_guard.is_exceeded():
                break
            item = pair_items[step_idx % n_pairs]
            opt.zero_grad()
            l_va, l_ub, l_vb, l_ua, kl_p = fwd(self.model, item)
            l_cap = -0.5 * (l_va + l_ub)
            delta = (l_va + l_ub) - (l_vb + l_ua)
            loss = l_cap + lambda_role * F.softplus(margin - delta) + gamma_kl * kl_p
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            grad_norms.append(gn)
            opt.step()
            actual_steps += 1

        final_loss, final_delta = _eval_subset()
        final_vec = torch.cat([p.detach().flatten().cpu().float() for p in trainable])
        w_change = float(torch.norm(final_vec - init_vec).item())
        peak_vram = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 3)
            if self.device.type == "cuda"
            else 0.0
        )

        ckpt_str = None
        if checkpoint_path is not None:
            cp = Path(checkpoint_path)
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "mode": mode,
                    "steps": actual_steps,
                    "seed": self.seed,
                    "llama_proj_state_dict": self.model.llama_proj.state_dict(),
                },
                str(cp),
            )
            ckpt_str = str(cp)

        return MRRBTrainSummary(
            mode=mode,
            backend=self.backend,
            seed=self.seed,
            n_trainable_params=self.n_trainable_params,
            n_frozen_params=self.n_frozen_params,
            steps=actual_steps,
            initial_total_loss=round(init_loss, 8),
            final_total_loss=round(final_loss, 8),
            initial_mean_delta=round(init_delta, 8),
            final_mean_delta=round(final_delta, 8),
            mean_grad_norm=round(float(np.mean(grad_norms)) if grad_norms else 0.0, 8),
            weight_l2_change=round(w_change, 8),
            peak_vram_gib=peak_vram,
            probe_passed=(w_change > 0.0 and math.isfinite(final_loss) and peak_vram <= self.max_vram_gib),
            checkpoint_path=ckpt_str,
        )
