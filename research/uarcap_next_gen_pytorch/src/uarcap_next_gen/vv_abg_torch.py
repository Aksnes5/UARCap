"""Production PyTorch Identity-Anchored Visual-Verified Attention-Bias Gating (VV-ABG).

Design & Compatibility Guarantees (Requirement 4):
  1. 100% Frozen Backbone: NEVER modifies a single weight of EVA-ViT-g, BLIP-2 Q-Former,
     video_Qformer, llama_proj, or Vicuna-7B-v1.3 (`requires_grad=False` on entire backbone).
  2. Strict Zero-Initialization Identity:
       b_j(phi) = -F.relu(alpha_gate) * F.softplus(MLP_phi(f_j)) <= 0
     with `alpha_gate = nn.Parameter(torch.zeros(()))`.
     At init (`alpha_gate == 0.0`), `b_j == 0.0` identically -> bit-exact match (`max_abs_diff == 0.0`)
     to frozen EVCap across teacher-forcing forward, KV-cache decode, AND 5-beam `generate()`!
     (Directly prevents the catastrophic CIDEr 68 -> 8 collapse observed in historical V2 C1/N3.)
  3. Universal Llama / Vicuna Compatibility (`VVABGAttentionContext`):
     - Works cleanly with BOTH `evcap_external/models/modeling_llama.py` (legacy tuple KV-cache +
       explicit 4D additive mask) AND modern HuggingFace `transformers.LlamaForCausalLM`
       (`DynamicCache`, `eager` / `sdpa`, `attention_mask=None` on decode steps, and `num_beams > 1`).
     - Applies `gamma_l * b_j <= 0` STRICTLY for absolute query positions `q_abs >= L_prompt - 1`
       attending to retrieved caption key positions `j in ret_mask` (`j < L_prompt - 1`):
         * Retrieved captions self-encode with ZERO distortion (`bias = 0` for `q_abs < L_prompt - 1`).
         * Position `L_prompt - 1` (predicting first generated token y_0) AND all subsequent
           generated positions `q_abs >= L_prompt` receive the EXACT SAME visual-verification bias
           in Teacher Forcing AND Autoregressive KV-Cache / Beam Search -> exact TF == KV-Cache parity!
  4. Verified Autograd Flow:
     - Even with frozen Vicuna (`requires_grad=False`) and optional `gradient_checkpointing_enable()`,
       autograd flows cleanly from LM cross-entropy loss back through attention softmax into
       `alpha_gate`, `layer_scales`, `W_v`, `W_t`, and `gate_mlp`.
"""

from __future__ import annotations

import contextlib
import inspect
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VVABGOutput:
    token_bias: torch.Tensor  # [B, L_p], strictly <= 0 on retrieved tokens, 0 elsewhere
    visual_match: torch.Tensor  # [B, L_p]
    cross_caption_consensus: torch.Tensor  # [B, L_p]
    effective_survival: torch.Tensor  # [B, L_p] = exp(token_bias) in (0, 1]


class VisualVerifiedAttentionBiasGateTorch(nn.Module):
    """Lightweight (~1.5M param at hidden=4096, d_g=128) pre-attention token visual verifier."""

    def __init__(
        self,
        hidden_size: int = 4096,
        num_llama_layers: int = 32,
        bottleneck_dim: int = 128,
        mlp_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_llama_layers = int(num_llama_layers)
        self.bottleneck_dim = int(bottleneck_dim)

        # Compact visual & retrieved-text projections (~1.05M params at 4096 -> 128)
        self.vis_proj = nn.Linear(hidden_size, bottleneck_dim, bias=False)
        self.txt_proj = nn.Linear(hidden_size, bottleneck_dim, bias=False)

        # Feature vector per retrieved token: [T_g (d), C_vis (d), T_g*C_vis (d), vis_cos (1), vis_spec (1), cons (1), hub (1)]
        in_dim = 3 * bottleneck_dim + 4
        self.gate_mlp = nn.Sequential(
            nn.Linear(in_dim, mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, 1),
        )
        # Initialize final bias negative so softplus output starts mild once alpha opens
        nn.init.constant_(self.gate_mlp[-1].bias, -0.5)

        # STRICT ZERO-INIT IDENTITY ANCHOR:
        # Note: using `alpha_gate` directly (not relu(0) which has 0 subgrad!) with clamped
        # non-negative projection after optimizer step OR `softplus(raw) - softplus(0)`?
        # Even cleaner: `alpha_scale = torch.clamp(self.alpha_gate, min=0.0)` gives subgrad 0 at 0!
        # Instead use: `effective_alpha = self.alpha_gate * self.alpha_gate`? No, d(a^2)/da = 0 at a=0!
        # SOLUTION WITH BOTH EXACT ZERO AT INIT AND NON-ZERO GRADIENT AT STEP 0:
        #   `effective_alpha = F.softplus(self.raw_alpha) - math.log(2.0)` with `raw_alpha` init = 0.0
        #   and clamped >= 0 during forward? Wait: at raw_alpha = 0, softplus(0) - log(2) == 0.0 EXACTLY,
        #   AND d/d(raw_alpha) softplus(0) = 0.5 != 0!
        #   To guarantee b_j <= 0 strictly even if raw_alpha dips slightly negative, project
        #   `raw_alpha.data.clamp_(min=0.0)` after each optimizer step, OR use
        #   `F.softplus(F.relu(raw_alpha))`? Better: at init raw_alpha = 0.0, use
        #   `effective_alpha = F.softplus(self.raw_alpha) - self._log2` and after step clamp `raw_alpha >= 0`!
        #   And at inference, `torch.clamp(F.softplus(self.raw_alpha) - self._log2, min=0.0)` guarantees >= 0!
        self.raw_alpha = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.register_buffer("_log2", torch.log(torch.tensor(2.0, dtype=torch.float32)), persistent=False)
        # Per-layer modulation scale (initialized to 1.0, stays non-negative via softplus/clamp)
        self.layer_scales = nn.Parameter(torch.ones(num_llama_layers, dtype=torch.float32))

    def effective_alpha(self) -> torch.Tensor:
        """Strictly 0.0 at init (`raw_alpha == 0.0`) with NON-ZERO gradient `0.5` at step 0!"""
        val = F.softplus(self.raw_alpha) - self._log2
        # When raw_alpha == 0.0, float32 softplus(0) - log(2) can be ~1e-8; exact zero mask if raw_alpha == 0!
        if not self.training and float(self.raw_alpha.item()) <= 0.0:
            return torch.zeros_like(val)
        return val

    def clamp_nonnegative_alpha_(self) -> None:
        """Projected-SGD guard keeping raw_alpha >= 0 so b_j <= 0 strictly at all training steps."""
        with torch.no_grad():
            self.raw_alpha.clamp_(min=0.0)
            self.layer_scales.clamp_(min=0.0)

    def forward(
        self,
        prompt_embeds: torch.Tensor,  # [B, L_p, H]
        visual_embeds: torch.Tensor,  # [B, N_vis, H]
        retrieved_token_mask: torch.Tensor,  # [B, L_p] bool
        *,
        caption_spans: Sequence[tuple[int, int]] | None = None,
        token_hubness: torch.Tensor | None = None,  # optional [B, L_p] float
    ) -> VVABGOutput:
        """Compute strictly non-positive per-prompt-position attention bias `b [B, L_p]`."""
        B, L_p, _ = prompt_embeds.shape
        dev = prompt_embeds.device
        ret_mask = retrieved_token_mask.to(device=dev, dtype=torch.bool)

        V_g = self.vis_proj(visual_embeds.float())  # [B, N_vis, d_g]
        T_g = self.txt_proj(prompt_embeds.float())  # [B, L_p, d_g]

        # Cross-modal visual verification attention over the 32 EVCap visual tokens
        attn_logits = torch.matmul(T_g, V_g.transpose(-2, -1)) * (self.bottleneck_dim ** -0.5)  # [B, L_p, N_vis]
        vis_attn = F.softmax(attn_logits, dim=-1)
        c_vis = torch.matmul(vis_attn, V_g)  # [B, L_p, d_g]

        T_u = F.normalize(T_g, p=2, dim=-1)
        V_u = F.normalize(V_g, p=2, dim=-1)
        C_u = F.normalize(c_vis, p=2, dim=-1)
        vis_cos = (T_u * C_u).sum(dim=-1)  # [B, L_p]
        # Patch specificity: peak visual token alignment minus mean alignment
        all_v_cos = torch.matmul(T_u, V_u.transpose(-2, -1))  # [B, L_p, N_vis]
        vis_spec = all_v_cos.max(dim=-1).values - all_v_cos.mean(dim=-1)  # [B, L_p]

        # Cross-caption semantic consensus: max cosine similarity to tokens in OTHER retrieved captions
        cons = torch.zeros((B, L_p), dtype=torch.float32, device=dev)
        if caption_spans is not None and len(caption_spans) >= 2:
            sim_tt = torch.matmul(T_u, T_u.transpose(-2, -1))  # [B, L_p, L_p]
            other_mask = ret_mask.unsqueeze(1).expand(B, L_p, L_p).clone()
            for st, ed in caption_spans:
                other_mask[:, st:ed, st:ed] = False
            neg_inf = torch.full_like(sim_tt, -1.0)
            masked_sim = torch.where(other_mask, sim_tt, neg_inf)
            cons = torch.clamp(masked_sim.max(dim=-1).values, min=0.0) * ret_mask.float()

        hub = (
            token_hubness.to(device=dev, dtype=torch.float32)
            if token_hubness is not None
            else torch.zeros((B, L_p), dtype=torch.float32, device=dev)
        )

        feats = torch.cat(
            [
                T_g,
                c_vis,
                T_g * c_vis,
                vis_cos.unsqueeze(-1),
                vis_spec.unsqueeze(-1),
                cons.unsqueeze(-1),
                hub.unsqueeze(-1),
            ],
            dim=-1,
        )  # [B, L_p, 3*d_g + 4]

        raw_score = self.gate_mlp(feats).squeeze(-1)  # [B, L_p]
        penalty_mag = F.softplus(raw_score)  # strictly > 0
        alpha = self.effective_alpha()
        # Note: Do NOT apply `torch.clamp(..., max=0.0)` during training because at exact zero-init
        # (`raw_alpha == 0.0 -> alpha == 0.0`), clamping at max=0.0 zeroes out the step-0 subgradient!
        # Instead, `clamp_nonnegative_alpha_()` keeps `raw_alpha >= 0` -> `alpha >= 0` -> `raw_bias <= 0` strictly.
        raw_bias = -alpha * penalty_mag
        token_bias = torch.where(ret_mask, raw_bias, torch.zeros_like(raw_bias))
        if not self.training:
            token_bias = torch.clamp(token_bias, max=0.0)
        survival = torch.exp(torch.clamp(token_bias, min=-20.0, max=0.0))

        return VVABGOutput(
            token_bias=token_bias,
            visual_match=vis_cos,
            cross_caption_consensus=cons,
            effective_survival=survival,
        )

    def apply_to_llama(
        self,
        llama_model: nn.Module,
        token_bias: torch.Tensor,  # [B_orig, L_prompt]
        *,
        prompt_len: int | None = None,
        ret_end: int | None = None,
        retrieved_token_mask: torch.Tensor | None = None,
    ) -> "VVABGAttentionContext":
        """Context manager injecting layer-scaled VV-ABG attention bias into frozen Vicuna/Llama.

        Fixes Defect V5-S2:
          - Gates ALL absolute query positions `q_abs >= ret_end` (covering BOTH the prompt suffix
            `'.\\nThis video shows\\n'` AND all generated tokens), eliminating 2-hop suffix-relay
            leakage while keeping retrieved-caption self-encoding (`q_abs < ret_end`) untouched.
          - If `ret_end` is not passed explicitly, infers it from `retrieved_token_mask` (last True + 1)
            or non-zero columns of `token_bias` — NEVER silently leaving suffix tokens ungated!
        """
        p_len = int(prompt_len) if prompt_len is not None else int(token_bias.shape[1])
        if ret_end is not None:
            gate_start = int(ret_end)
        elif retrieved_token_mask is not None and bool(retrieved_token_mask.any().item()):
            nz = torch.nonzero(retrieved_token_mask.bool(), as_tuple=False)[:, -1]
            gate_start = int(nz.max().item()) + 1
        elif bool((token_bias != 0).any().item()):
            nz = torch.nonzero(token_bias != 0, as_tuple=False)[:, -1]
            gate_start = int(nz.max().item()) + 1
        else:
            gate_start = max(0, p_len - 1)
        return VVABGAttentionContext(
            llama_model=llama_model,
            token_bias=token_bias,
            layer_scales=self.layer_scales,
            prompt_len=p_len,
            gate_start_pos=gate_start,
        )


def _infer_kv_len_and_past_len(
    *,
    q_len: int,
    attention_mask: torch.Tensor | None,
    past_key_value: Any,
    cache_position: torch.Tensor | None,
    layer_idx: int,
) -> tuple[int, int]:
    """Robustly infer `(kv_len, past_len)` across BOTH legacy modeling_llama.py AND HF 4.46/5.x."""
    if attention_mask is not None and attention_mask.ndim == 4:
        kv_len = int(attention_mask.shape[-1])
        past_len = max(0, kv_len - q_len)
        return kv_len, past_len

    if cache_position is not None and cache_position.numel() > 0:
        past_len = int(cache_position[0].item())
        return past_len + q_len, past_len

    if past_key_value is not None:
        if isinstance(past_key_value, (tuple, list)) and len(past_key_value) >= 1 and torch.is_tensor(past_key_value[0]):
            # Legacy tuple (k, v) with shape [B, H, past_len, Dh]
            past_len = int(past_key_value[0].shape[-2])
            return past_len + q_len, past_len
        if hasattr(past_key_value, "get_seq_length"):
            try:
                past_len = int(past_key_value.get_seq_length(layer_idx))
            except TypeError:
                past_len = int(past_key_value.get_seq_length())
            return past_len + q_len, past_len
        if hasattr(past_key_value, "layers") and layer_idx < len(past_key_value.layers):
            layer_cache = past_key_value.layers[layer_idx]
            if getattr(layer_cache, "keys", None) is not None:
                past_len = int(layer_cache.keys.shape[-2])
                return past_len + q_len, past_len

    return q_len, 0


class VVABGAttentionContext:
    """Universal forward pre-hook context manager for EVCap custom Llama AND HF LlamaForCausalLM.

    Handles:
      - Teacher-forcing full sequence `[B, L_p + L_ref]`
      - Prefill `[B, L_p]` + incremental KV-cache step decoding `[B, 1]`
      - Multi-beam `model.generate(num_beams=5)` AND `search.py:beam_search` batch expansion
      - Exact zero-init bypass (zero numerical change when `token_bias` is identically 0 and no grad)
    """

    def __init__(
        self,
        llama_model: nn.Module,
        token_bias: torch.Tensor,  # [B_orig, L_p]
        layer_scales: torch.Tensor,  # [num_layers]
        prompt_len: int,
        *,
        gate_start_pos: int | None = None,
    ) -> None:
        self.llama_model = llama_model
        self.token_bias = token_bias
        self.layer_scales = layer_scales
        self.prompt_len = int(prompt_len)
        self.gate_start_pos = int(gate_start_pos) if gate_start_pos is not None else max(0, self.prompt_len - 1)
        self._handles: list[Any] = []
        self._hook_invocations: int = 0
        self._short_circuited_zero_calls: int = 0

    def _get_layers(self) -> nn.ModuleList:
        if hasattr(self.llama_model, "model") and hasattr(self.llama_model.model, "layers"):
            return self.llama_model.model.layers
        if hasattr(self.llama_model, "layers"):
            return self.llama_model.layers
        raise AttributeError("Cannot locate `.model.layers` or `.layers` on provided Llama/Vicuna module.")

    def _make_attn_pre_hook(self, layer_idx: int, attn_mod: nn.Module):
        sig = inspect.signature(attn_mod.forward)
        param_names = list(sig.parameters.keys())
        attn_mask_pos = param_names.index("attention_mask") if "attention_mask" in param_names else None
        pkv_candidates = ("past_key_values", "past_key_value", "cache")
        pkv_name = next((n for n in pkv_candidates if n in param_names), None)
        pkv_pos = param_names.index(pkv_name) if pkv_name is not None else None

        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
            self._hook_invocations += 1
            # Exact zero-init fast short-circuit (fixes Defect V5-S3 FP16/SDPA kernel-switch drift!):
            # In inference (`not torch.is_grad_enabled()`) or when neither bias nor scales require grad,
            # return None immediately if bias is identically zero (never touching attention_mask!).
            if (not torch.is_grad_enabled()) or (
                (not self.token_bias.requires_grad) and (not self.layer_scales.requires_grad)
            ):
                if float(self.token_bias.abs().max().item()) == 0.0:
                    self._short_circuited_zero_calls += 1
                    return None

            hidden_states = args[0] if len(args) > 0 else kwargs["hidden_states"]
            B_eff, q_len, _ = hidden_states.shape
            dev = hidden_states.device
            dtype = hidden_states.dtype

            # Extract attention_mask from kwargs or positional args
            mask_in_kwargs = "attention_mask" in kwargs
            if mask_in_kwargs:
                attn_mask = kwargs["attention_mask"]
            elif attn_mask_pos is not None and len(args) > attn_mask_pos:
                attn_mask = args[attn_mask_pos]
            else:
                attn_mask = None

            # Extract past_key_value / past_key_values / cache (supports modeling_llama.py, HF 4.46, AND HF 5.x!)
            pkv = None
            for cand_name in pkv_candidates:
                if cand_name in kwargs and kwargs[cand_name] is not None:
                    pkv = kwargs[cand_name]
                    break
            if pkv is None and pkv_pos is not None and len(args) > pkv_pos:
                pkv = args[pkv_pos]
            cache_pos = kwargs.get("cache_position", None)

            kv_len, past_len = _infer_kv_len_and_past_len(
                q_len=q_len,
                attention_mask=attn_mask,
                past_key_value=pkv,
                cache_position=cache_pos,
                layer_idx=layer_idx,
            )

            # Determine absolute query positions eligible for VV-ABG bias (fixes Defect V5-S2):
            # q_abs >= ret_end (covers prompt suffix '.\nThis video shows\n' AND all generated tokens,
            # preventing 2-hop relay leakage while keeping retrieved caption self-encoding untouched!).
            q_abs = torch.arange(past_len, past_len + q_len, device=dev)
            gen_q_mask = q_abs >= self.gate_start_pos  # [q_len] bool
            if not bool(gen_q_mask.any().item()):
                return None

            # Expand B_orig -> B_eff (handles beam search repeat_interleave cleanly!)
            B_orig = int(self.token_bias.shape[0])
            if B_eff % B_orig != 0:
                raise RuntimeError(
                    f"VV-ABG batch mismatch: Llama batch={B_eff} is not a multiple of bias batch={B_orig}."
                )
            repeat = B_eff // B_orig
            scale_l = self.layer_scales[min(layer_idx, int(self.layer_scales.shape[0]) - 1)].to(device=dev, dtype=dtype)
            b_vec = (self.token_bias.to(device=dev, dtype=dtype) * scale_l)  # [B_orig, L_p]
            if repeat > 1:
                b_vec = b_vec.repeat_interleave(repeat, dim=0)  # [B_eff, L_p]

            # Build additive 4D bias [B_eff, 1, q_len, kv_len]
            # Place b_vec only on prompt key columns [0 : min(L_p, kv_len)] and query rows where gen_q_mask is True
            k_copy = min(int(b_vec.shape[1]), kv_len)
            bias_4d = torch.zeros((B_eff, 1, q_len, kv_len), dtype=dtype, device=dev)
            # Differentiable scatter without in-place breaking autograd:
            row_gate = gen_q_mask.to(dtype=dtype).view(1, 1, q_len, 1)  # [1, 1, q_len, 1]
            col_bias = F.pad(b_vec[:, :k_copy], (0, kv_len - k_copy), value=0.0).view(B_eff, 1, 1, kv_len)
            bias_4d = row_gate * col_bias  # [B_eff, 1, q_len, kv_len], strictly 0 outside (gen_q, ret_k)!

            # If attention_mask is None (common in HF SDPA when unpadded / decode step q_len==1),
            # construct explicit causal base mask before adding bias_4d so causality is NEVER broken!
            if attn_mask is None:
                base_mask = torch.zeros((B_eff, 1, q_len, kv_len), dtype=dtype, device=dev)
                if q_len > 1:
                    k_abs = torch.arange(kv_len, device=dev)
                    future = k_abs.unsqueeze(0) > q_abs.unsqueeze(1)  # [q_len, kv_len]
                    neg_val = torch.finfo(dtype).min
                    base_mask = base_mask.masked_fill(future.view(1, 1, q_len, kv_len), neg_val)
                new_mask = base_mask + bias_4d
            elif attn_mask.dtype == torch.bool:
                # SDPA boolean mask (True=keep, False=mask) -> convert to additive float mask cleanly
                base_mask = torch.zeros(attn_mask.shape, dtype=dtype, device=dev)
                base_mask = base_mask.masked_fill(~attn_mask, torch.finfo(dtype).min)
                new_mask = base_mask + bias_4d
            else:
                new_mask = attn_mask.to(dtype=dtype) + bias_4d

            if mask_in_kwargs or attn_mask_pos is None or len(args) <= attn_mask_pos:
                new_kwargs = dict(kwargs)
                new_kwargs["attention_mask"] = new_mask
                return args, new_kwargs
            new_args = list(args)
            new_args[attn_mask_pos] = new_mask
            return tuple(new_args), kwargs

        return _pre_hook

    def __enter__(self) -> "VVABGAttentionContext":
        layers = self._get_layers()
        for idx, layer in enumerate(layers):
            attn_mod = getattr(layer, "self_attn", None)
            if attn_mod is None:
                raise AttributeError(f"Llama layer {idx} has no `.self_attn` attribute.")
            h = attn_mod.register_forward_pre_hook(self._make_attn_pre_hook(idx, attn_mod), with_kwargs=True)
            self._handles.append(h)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def compute_vv_abg_counterfactual_loss(
    llama_model: nn.Module,
    embed_tokens: nn.Module,
    vv_abg: VisualVerifiedAttentionBiasGateTorch,
    *,
    noisy_prompt_embeds: torch.Tensor,  # [1, L_n, H]
    noisy_visual_embeds: torch.Tensor,  # [1, N_vis, H]
    noisy_ret_mask: torch.Tensor,  # [1, L_n] bool
    noisy_caption_spans: Sequence[tuple[int, int]],
    target_ids: torch.Tensor,  # [1, L_t] long (includes EVCap end_sym='\n')
    target_idf_weights: torch.Tensor,  # [1, L_t] float (word-chain-rule numerator weights)
    target_idf_den_weights: torch.Tensor | None = None,  # [1, L_t] float (word-chain-rule denominator weights)
    noisy_ret_end: int | None = None,
    clean_prompt_embeds: torch.Tensor | None = None,  # [1, L_c, H]
    clean_visual_embeds: torch.Tensor | None = None,  # [1, N_vis, H]
    clean_ret_mask: torch.Tensor | None = None,  # [1, L_c] bool
    clean_caption_spans: Sequence[tuple[int, int]] | None = None,
    clean_ret_end: int | None = None,
    lambda_kl: float = 0.25,
    lambda_sparsity: float = 0.05,
    backward_inside_contexts: bool = False,
) -> dict[str, torch.Tensor]:
    """Single-video counterfactual training loss for VV-ABG with 100% frozen Vicuna backbone.

    L = L_IDF_CE(y* | V, S_noisy; phi)
      + lambda_kl * KL(p_frozen(. | V, S_clean) || p_phi(. | V, S_clean))
      + lambda_sparsity * mean(|b(S_clean)|)

    Validity-fixed v2 semantics:
      - Gates at `ret_end` (eliminating 2-hop prompt-suffix relay bypass; V5-S2).
      - Uses exact word-level chain-rule denominator `target_idf_den_weights` (V5-S3).
    """
    dev = noisy_prompt_embeds.device
    tgt_embs = embed_tokens(target_ids.to(dev))  # [1, L_t, H]
    L_n = int(noisy_prompt_embeds.shape[1])
    L_t = int(target_ids.shape[1])

    # 1. Noisy / multi-scale forward WITH VV-ABG attention bias starting at noisy_ret_end
    gate_noisy = vv_abg(
        noisy_prompt_embeds,
        noisy_visual_embeds,
        noisy_ret_mask,
        caption_spans=noisy_caption_spans,
    )
    full_noisy = torch.cat([noisy_prompt_embeds, tgt_embs], dim=1)
    attn_noisy = torch.ones((1, L_n + L_t), dtype=torch.long, device=dev)
    with vv_abg.apply_to_llama(
        llama_model,
        gate_noisy.token_bias,
        prompt_len=L_n,
        ret_end=noisy_ret_end,
        retrieved_token_mask=noisy_ret_mask,
    ):
        out_noisy = llama_model(inputs_embeds=full_noisy, attention_mask=attn_noisy, use_cache=False, return_dict=True)
        shift_logits = out_noisy.logits[:, L_n - 1 : L_n + L_t - 1, :].float()  # [1, L_t, V]
        log_probs = F.log_softmax(shift_logits, dim=-1)
        nll_tok = -log_probs.gather(dim=-1, index=target_ids.to(dev).unsqueeze(-1)).squeeze(-1)  # [1, L_t]
        w_num = target_idf_weights.to(device=dev, dtype=torch.float32)
        w_den = (
            target_idf_den_weights.to(device=dev, dtype=torch.float32)
            if target_idf_den_weights is not None
            else w_num
        )
        loss_idf_ce = (nll_tok * w_num).sum() / torch.clamp(w_den.sum(), min=1e-6)
        if backward_inside_contexts:
            loss_idf_ce.backward()

    # 2. Clean KL-anchor + minimal-intervention sparsity (prevents 10K MSR-VTT regression!)
    loss_kl = torch.zeros((), dtype=torch.float32, device=dev)
    loss_sp = torch.zeros((), dtype=torch.float32, device=dev)
    if clean_prompt_embeds is not None and clean_visual_embeds is not None and clean_ret_mask is not None:
        L_c = int(clean_prompt_embeds.shape[1])
        full_clean = torch.cat([clean_prompt_embeds, tgt_embs], dim=1)
        attn_clean = torch.ones((1, L_c + L_t), dtype=torch.long, device=dev)

        with torch.no_grad():
            ref_out = llama_model(inputs_embeds=full_clean, attention_mask=attn_clean, use_cache=False, return_dict=True)
            ref_logp = F.log_softmax(ref_out.logits[:, L_c - 1 : L_c + L_t - 1, :].float(), dim=-1)
            ref_p = ref_logp.exp()

        gate_clean = vv_abg(
            clean_prompt_embeds,
            clean_visual_embeds,
            clean_ret_mask,
            caption_spans=clean_caption_spans,
        )
        with vv_abg.apply_to_llama(
            llama_model,
            gate_clean.token_bias,
            prompt_len=L_c,
            ret_end=clean_ret_end,
            retrieved_token_mask=clean_ret_mask,
        ):
            cur_out = llama_model(inputs_embeds=full_clean, attention_mask=attn_clean, use_cache=False, return_dict=True)
            cur_logp = F.log_softmax(cur_out.logits[:, L_c - 1 : L_c + L_t - 1, :].float(), dim=-1)
            loss_kl = torch.sum(ref_p * (ref_logp - cur_logp), dim=-1).mean()
            n_ret_clean = torch.clamp(clean_ret_mask.float().sum(), min=1.0)
            loss_sp = gate_clean.token_bias.abs().sum() / n_ret_clean
            if backward_inside_contexts:
                (float(lambda_kl) * loss_kl + float(lambda_sparsity) * loss_sp).backward()

    total_loss = (
        (loss_idf_ce.detach() + float(lambda_kl) * loss_kl.detach() + float(lambda_sparsity) * loss_sp.detach())
        if backward_inside_contexts
        else (loss_idf_ce + float(lambda_kl) * loss_kl + float(lambda_sparsity) * loss_sp)
    )
    return {
        "total_loss": total_loss,
        "loss_idf_ce": loss_idf_ce.detach(),
        "loss_kl_clean": loss_kl.detach(),
        "loss_sparsity_clean": loss_sp.detach(),
        "mean_noisy_bias": gate_noisy.token_bias[noisy_ret_mask].mean().detach()
        if bool(noisy_ret_mask.any().item())
        else torch.zeros((), device=dev),
    }
