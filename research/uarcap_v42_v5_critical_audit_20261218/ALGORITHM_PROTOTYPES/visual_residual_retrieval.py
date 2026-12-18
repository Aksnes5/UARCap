"""Original Candidate Method Prototypes & Lean Controls from the V4.2/V5 Critical Audit.

Implements two cleanly scoped, mathematically honest PyTorch prototypes (and 1 control)
explicitly designed to address the structural flaws identified in V4.2 and V5:

1. `SCVRRRetriever` (Scale-Calibrated Visual-Residual Sequential Retrieval):
   - Replaces V5 `SC-VRSS`'s static 4-horizontal-stripe heads, uncalibrated text-vs-patch
     `w_cov` (which collapsed to 0), and path-dependent `-w_red * max sim` (falsely claimed
     as monotone submodular) with a **Differentiable Visual-Residual Sequential Policy**:
       pi_theta(c_1, ..., c_K | v; C) = prod_{t=1}^K pi_theta(c_t | v, c_{<t}; C)
   - At step t, each visual patch p in {1..P} receives an explicit unexplained-residual weight
     u_p^{(t)} = 1 - sigmoid(gamma * max_{j in S_{<t}} <I_hat_p, e_hat_j> - beta), forming
     residual visual query q_res^{(t)} = Norm(q_v + eta_t * W_theta(sum_p alpha_p^{(t)} I_p)).
   - Exact zero-init identity: at init (W_up = 0, lambda_hub = 0, lambda_red = 0), step-1
     query equals exact original X-CLIP q_v!
   - Supports chunked full-corpus (1.09M-compatible) scoring with bounded RAM.
   - Trained via Expansion-Competition Marginal-Utility Listwise Distillation (`EC-MULD`):
     unifying V4.2's real nested-corpus expansion newcomers (Top-M(L) \\ Top-M(S)) with
     fixed Word-Level Chain-Rule + Intrusion-Risk `U-SMI` marginal utility!

2. `IntrinsicAttentionVisualGate` (`IA-VBG`, ~162 trainable params) & `UniformRetBiasControl` (1 param):
   - Replaces V5 `VV-ABG`'s overparameterized 1.10M-param token-projection gate (2,148 params/source
     on 512 sources -> severe memorization / blanket-suppression risk) with a 6-feature
     intrinsic-attention gate reading frozen Llama's own early-layer visual attention mass,
     entropy, X-CLIP calibrated rank/score, cross-caption support, and frozen IDF (~162 params!).
   - Enforces `q_abs >= ret_end` (eliminating Defect V5-S2's 2-hop prompt-suffix leakage) and
     exact short-circuit when `alpha == 0` (eliminating FP16 SDPA zero-init drift).
   - Paired with 1-param `UniformRetBiasControl` to cleanly separate genuine selective visual
     verification from crude blanket suppression of retrieved text.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from v5_defect_proofs_and_fixes import FixedVVABGAttentionContext


# ---------------------------------------------------------------------------
# 1. Scale-Calibrated Visual-Residual Sequential Retrieval (`SC-VRR`)
# ---------------------------------------------------------------------------

@dataclass
class SCVRRSelectionResult:
    selected_indices: list[int]
    step_scores: list[float]
    step_residual_entropies: list[float]
    step_mean_unexplained: list[float]
    final_patch_coverage: float


class SCVRRRetriever(nn.Module):
    """Scale-Calibrated Visual-Residual Sequential Retriever.

    Key properties:
      - Zero fixed spatial-stripe priors (unlike V5 `reg_bias`).
      - Zero false submodularity claims: explicitly formulated as a sequential Plackett-Luce
        residual policy `pi_theta(c_t | v, c_{<t}; C)`.
      - Exact identity initialization to original X-CLIP global query `q_v`.
      - Compact low-rank parameterization (`~66K` params at d=512, rank=64; `<5K` at d=32).
    """

    def __init__(
        self,
        embed_dim: int = 512,
        rank: int = 64,
        k_max: int = 7,
        init_explain_gamma: float = 4.0,
        init_explain_beta: float = 0.25,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.rank = int(rank)
        self.k_max = int(k_max)

        # Low-rank visual-residual query adapter (zero-initialized output -> exact identity at step 0!)
        self.res_down = nn.Linear(embed_dim, rank, bias=False)
        self.res_up = nn.Linear(rank, embed_dim, bias=False)
        nn.init.normal_(self.res_down.weight, std=1.0 / math.sqrt(embed_dim))
        nn.init.zeros_(self.res_up.weight)

        # Cross-modal patch-explanation alignment head (low-rank residual on normalized patches/text)
        self.patch_proj = nn.Linear(embed_dim, rank, bias=False)
        self.text_proj = nn.Linear(embed_dim, rank, bias=False)
        nn.init.normal_(self.patch_proj.weight, std=1.0 / math.sqrt(embed_dim))
        nn.init.normal_(self.text_proj.weight, std=1.0 / math.sqrt(embed_dim))

        # Per-step global-vs-residual mixing: step 0 starts mostly global, steps >= 1 can shift onto unexplained patches!
        self.step_eta = nn.Parameter(torch.full((k_max,), 0.25, dtype=torch.float32))
        self.step_res_logits = nn.Parameter(torch.tensor([-0.5] + [0.5] * (k_max - 1), dtype=torch.float32))

        # Patch explanation sharpness & threshold (positive gamma via softplus)
        self.raw_explain_gamma = nn.Parameter(torch.tensor(math.log(math.expm1(init_explain_gamma)), dtype=torch.float32))
        self.explain_beta = nn.Parameter(torch.tensor(float(init_explain_beta), dtype=torch.float32))
        self.patch_salience_temp = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.raw_res_sharpness = nn.Parameter(torch.tensor(math.log(math.expm1(8.0)), dtype=torch.float32))

        # Scale-adaptive hubness & smooth pairwise redundancy penalties:
        # Use `softplus(x) - log(2)` initialized at 0.0 so value == 0.0 at init WITH gradient == 0.5 (no dead tail!)
        self.raw_lambda_hub = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.raw_lambda_red = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self._log2 = math.log(2.0)

    @property
    def explain_gamma(self) -> torch.Tensor:
        return F.softplus(self.raw_explain_gamma)

    def step_res_mix(self, step_idx: int) -> torch.Tensor:
        return torch.sigmoid(self.step_res_logits[min(int(step_idx), self.k_max - 1)])

    @property
    def res_sharpness(self) -> torch.Tensor:
        return F.softplus(self.raw_res_sharpness).clamp(min=1.0, max=25.0)

    @property
    def lambda_hub(self) -> torch.Tensor:
        val = F.softplus(self.raw_lambda_hub) - self._log2
        if (not torch.is_grad_enabled()) and float(self.raw_lambda_hub.item()) <= 0.0:
            return torch.zeros_like(val)
        return val

    @property
    def lambda_red(self) -> torch.Tensor:
        val = F.softplus(self.raw_lambda_red) - self._log2
        if (not torch.is_grad_enabled()) and float(self.raw_lambda_red.item()) <= 0.0:
            return torch.zeros_like(val)
        return val

    @torch.no_grad()
    def clamp_nonnegative_penalties_(self) -> None:
        self.raw_lambda_hub.clamp_(min=0.0)
        self.raw_lambda_red.clamp_(min=0.0)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def compute_residual_query(
        self,
        q_vec: torch.Tensor,            # [D]
        I_patches: torch.Tensor,        # [P, D]
        selected_embs: torch.Tensor | None,  # [t-1, D] or None
        step_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute step-t residual visual query `q_res`, patch attention `alpha`, and unexplained `u`.

        Preserves X-CLIP's pre-trained embedding alignment via direct identity skip on `q_u`
        (and zero-init low-rank residual adapter `res_up(gelu(res_down(.)))`!).
        """
        q_u = F.normalize(q_vec.float(), dim=-1)
        I_u = F.normalize(I_patches.float(), dim=-1)  # [P, D]

        # Base patch salience relative to global video query
        salience = torch.matmul(I_u, q_u) * self.patch_salience_temp  # [P]

        if selected_embs is None or selected_embs.numel() == 0:
            unexplained = torch.ones((I_u.shape[0],), dtype=torch.float32, device=I_u.device)
        else:
            sel_u = F.normalize(selected_embs.float(), dim=-1)  # [t-1, D]
            # Combine frozen X-CLIP patch-text cosine + small learned low-rank residual refinement
            raw_cov = torch.matmul(I_u, sel_u.T)  # [P, t-1]
            p_lat = F.normalize(self.patch_proj(I_u), dim=-1)
            t_lat = F.normalize(self.text_proj(sel_u), dim=-1)
            learned_cov = torch.matmul(p_lat, t_lat.T)  # [P, t-1]
            max_explained = (0.8 * raw_cov + 0.2 * learned_cov).max(dim=-1).values  # [P]
            unexplained = 1.0 - torch.sigmoid(self.explain_gamma * (max_explained - self.explain_beta))

        alpha = F.softmax(torch.log(unexplained.clamp(min=1e-4)) + salience, dim=-1)  # [P]
        res_visual = torch.matmul(alpha, I_u)  # [D]
        delta_q = self.res_up(F.gelu(self.res_down(res_visual)))  # [D]; EXACT 0 at init!
        eta = self.step_eta[min(int(step_idx), self.k_max - 1)]
        q_res = F.normalize(q_u + eta * delta_q, dim=-1)
        return q_res, alpha, unexplained

    def score_pool_step(
        self,
        q_vec: torch.Tensor,                # [D]
        I_patches: torch.Tensor,            # [P, D]
        pool_embs: torch.Tensor,            # [M, D]
        pool_hubness: torch.Tensor | None,  # [M] corpus-calibrated mean score mu_C(i)
        selected_pool_idxs: Sequence[int],
        step_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute differentiable step-t logits via Global Anchor + Unexplained-Patch Residual MaxSim (`UR-MaxSim`).

        Key advantage over single-vector residual pooling: when multiple secondary visual aspects
        remain unexplained (e.g., object B AND background scene C), `UR-MaxSim` computes
          s_res(i) = (1/beta) * logsumexp_p( log(u_p^{(t)}) + beta * <I_u[p], e_i> )
        avoiding destructive vector averaging while preserving X-CLIP's pre-trained embedding space!
        """
        pool_u = F.normalize(pool_embs.float(), dim=-1)  # [M, D]
        I_u = F.normalize(I_patches.float(), dim=-1)     # [P, D]
        if selected_pool_idxs:
            sel_embs = pool_u[list(selected_pool_idxs)]
        else:
            sel_embs = None

        q_res, alpha, unexplained = self.compute_residual_query(q_vec, I_u, sel_embs, step_idx)
        # 1. Calibrated global residual anchor score
        global_s = torch.matmul(pool_u, q_res)  # [M]

        # 2. Unexplained-Patch Residual MaxSim (UR-MaxSim): zero fixed-stripe prior, zero aspect blurring!
        patch_sim = torch.matmul(pool_u, I_u.T)  # [M, P]
        beta = self.res_sharpness
        log_u = torch.log(unexplained.clamp(min=1e-4)).unsqueeze(0)  # [1, P]
        # Weighted smooth-max across unexplained patches (normalized so constant shift cancels)
        ur_maxsim = (torch.logsumexp(log_u + beta * patch_sim, dim=-1) - torch.logsumexp(log_u, dim=-1)) / beta

        mix = self.step_res_mix(step_idx)
        scores = (1.0 - mix) * global_s + mix * ur_maxsim

        if pool_hubness is not None:
            scores = scores - self.lambda_hub * pool_hubness.to(device=scores.device, dtype=torch.float32)

        if sel_embs is not None:
            sim_to_sel = torch.matmul(pool_u, sel_embs.T).clamp(min=0.0)  # [M, t-1]
            smooth_overlap = torch.logsumexp(8.0 * sim_to_sel, dim=-1) / 8.0
            scores = scores - self.lambda_red * smooth_overlap

        return scores, alpha, unexplained

    @torch.no_grad()
    def select_sequential_from_pool(
        self,
        q_vec: torch.Tensor,
        I_patches: torch.Tensor,
        pool_embs: torch.Tensor,
        pool_hubness: torch.Tensor | None,
        k: int = 5,
    ) -> SCVRRSelectionResult:
        """Greedy sequential decoding from candidate pool `[M]`."""
        M = int(pool_embs.shape[0])
        k_eff = min(int(k), M)
        selected: list[int] = []
        step_scores: list[float] = []
        entropies: list[float] = []
        mean_unexp: list[float] = []
        used = torch.zeros((M,), dtype=torch.bool, device=pool_embs.device)

        for t in range(k_eff):
            scores, alpha, unexp = self.score_pool_step(q_vec, I_patches, pool_embs, pool_hubness, selected, t)
            masked = scores.masked_fill(used, -1e9)
            best_idx = int(torch.argmax(masked).item())
            selected.append(best_idx)
            used[best_idx] = True
            step_scores.append(float(scores[best_idx].item()))
            ent = float(-(alpha * torch.log(alpha.clamp(min=1e-12))).sum().item())
            entropies.append(ent)
            mean_unexp.append(float(unexp.mean().item()))

        # Final patch coverage
        _, _, final_unexp = self.compute_residual_query(q_vec, I_patches, pool_embs[selected], k_eff - 1)
        return SCVRRSelectionResult(
            selected_indices=selected,
            step_scores=step_scores,
            step_residual_entropies=entropies,
            step_mean_unexplained=mean_unexp,
            final_patch_coverage=float(1.0 - final_unexp.mean().item()),
        )

    @torch.no_grad()
    def chunked_full_corpus_select(
        self,
        q_vec: torch.Tensor,           # [D]
        I_patches: torch.Tensor,       # [P, D]
        E_corpus: torch.Tensor,        # [N, D] (can be FP16 on CPU/GPU, N up to 1.09M)
        hubness_corpus: torch.Tensor | None,  # [N] optional corpus-calibrated hubness
        k: int = 5,
        chunk_size: int = 65536,
    ) -> SCVRRSelectionResult:
        """True full-corpus sequential retrieval (NO Stage-1 top-M bottleneck!) via chunked streaming.

        Each of the K=5 steps performs ONE streaming scan of E_corpus in chunks of `chunk_size`,
        requiring O(chunk_size * D) peak memory — completely feasible for N = 1,091,712 on CPU or GPU!
        """
        N = int(E_corpus.shape[0])
        k_eff = min(int(k), N)
        dev = q_vec.device
        selected: list[int] = []
        selected_embs_list: list[torch.Tensor] = []
        step_scores: list[float] = []
        entropies: list[float] = []
        mean_unexp: list[float] = []
        selected_set: set[int] = set()

        I_u = F.normalize(I_patches.to(device=dev, dtype=torch.float32), dim=-1)
        beta = self.res_sharpness

        for t in range(k_eff):
            sel_embs = torch.stack(selected_embs_list, dim=0) if selected_embs_list else None
            q_res, alpha, unexp = self.compute_residual_query(q_vec, I_u, sel_embs, t)
            mix = self.step_res_mix(t)
            log_u = torch.log(unexp.clamp(min=1e-4)).unsqueeze(0)  # [1, P]
            log_u_lse = torch.logsumexp(log_u, dim=-1)
            best_score = -1e18
            best_idx = -1

            for st in range(0, N, int(chunk_size)):
                ed = min(N, st + int(chunk_size))
                ec = F.normalize(E_corpus[st:ed].to(device=dev, dtype=torch.float32), dim=-1)
                patch_sim = torch.matmul(ec, I_u.T)  # [chunk, P]
                ur_maxsim = (torch.logsumexp(log_u + beta * patch_sim, dim=-1) - log_u_lse) / beta
                sc = (1.0 - mix) * torch.matmul(ec, q_res) + mix * ur_maxsim
                if hubness_corpus is not None:
                    sc = sc - self.lambda_hub * hubness_corpus[st:ed].to(device=dev, dtype=torch.float32)
                if sel_embs is not None:
                    sim_sel = torch.matmul(ec, sel_embs.T).clamp(min=0.0)
                    sc = sc - self.lambda_red * (torch.logsumexp(8.0 * sim_sel, dim=-1) / 8.0)

                # Mask already selected indices in this chunk
                for s_idx in selected_set:
                    if st <= s_idx < ed:
                        sc[s_idx - st] = -1e18

                c_val, c_pos = torch.max(sc, dim=0)
                if float(c_val.item()) > best_score:
                    best_score = float(c_val.item())
                    best_idx = st + int(c_pos.item())

            selected.append(best_idx)
            selected_set.add(best_idx)
            selected_embs_list.append(F.normalize(E_corpus[best_idx].to(device=dev, dtype=torch.float32), dim=-1))
            step_scores.append(best_score)
            entropies.append(float(-(alpha * torch.log(alpha.clamp(min=1e-12))).sum().item()))
            mean_unexp.append(float(unexp.mean().item()))

        _, _, final_unexp = self.compute_residual_query(q_vec, I_patches, torch.stack(selected_embs_list, dim=0), k_eff - 1)
        return SCVRRSelectionResult(
            selected_indices=selected,
            step_scores=step_scores,
            step_residual_entropies=entropies,
            step_mean_unexplained=mean_unexp,
            final_patch_coverage=float(1.0 - final_unexp.mean().item()),
        )

    def expansion_competition_listwise_loss(
        self,
        q_vec: torch.Tensor,                # [D]
        I_patches: torch.Tensor,            # [P, D]
        pool_embs: torch.Tensor,            # [M, D] (contains small anchors + expansion newcomers!)
        pool_hubness: torch.Tensor | None,  # [M]
        step_teacher_sequences: Sequence[tuple[list[int], torch.Tensor]],
        temperature_student: float = 0.07,
        temperature_teacher: float = 0.25,
    ) -> torch.Tensor:
        """Expansion-Competition Marginal-Utility Listwise Distillation (`EC-MULD`) loss.

        `step_teacher_sequences`: list of `(prefix_selected_pool_idxs, marginal_u_smi_vector [M])`
        for steps t = 0..K-1, where `marginal_u_smi_vector` gives the true marginal `U-SMI` utility
        gain (including negative intrusion penalty on expansion distractors!) of adding candidate i
        to prefix `S_{<t}` (masked to -inf for i in prefix).
        """
        losses: list[torch.Tensor] = []
        M = int(pool_embs.shape[0])
        for t, (prefix_idxs, teacher_u) in enumerate(step_teacher_sequences):
            scores, _, _ = self.score_pool_step(q_vec, I_patches, pool_embs, pool_hubness, prefix_idxs, t)
            valid = torch.ones((M,), dtype=torch.bool, device=scores.device)
            for idx in prefix_idxs:
                valid[idx] = False
            s_valid = scores[valid] / float(temperature_student)
            u_valid = teacher_u.to(device=scores.device, dtype=torch.float32)[valid]
            p_teacher = F.softmax(u_valid / float(temperature_teacher), dim=-1)
            log_p_student = F.log_softmax(s_valid, dim=-1)
            kl = -(p_teacher * (log_p_student - torch.log(p_teacher.clamp(min=1e-12)))).sum()
            losses.append(kl)
        return torch.stack(losses).mean()


# ---------------------------------------------------------------------------
# 2. Lean Intrinsic-Attention Visual Verification Gate (`IA-VBG`, ~162 params)
#    + 1-Parameter Blanket Suppression Control (`UniformRetBiasControl`)
# ---------------------------------------------------------------------------

class UniformRetBiasControl(nn.Module):
    """1-parameter blanket-suppression control: applies uniform bias b_j = -alpha <= 0 to ALL retrieved tokens.

    CRITICAL PAPER CONTROL: Any learned generator-side visual-verification gate (`VV-ABG` or `IA-VBG`)
    MUST strictly beat this 1-parameter control AND degrade under visual-token swap to prove it
    performs genuine selective visual verification rather than blanket retrieval suppression!
    """

    def __init__(self, num_layers: int = 32) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.raw_alpha = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self._log2 = math.log(2.0)

    def effective_alpha(self) -> torch.Tensor:
        val = F.softplus(self.raw_alpha) - self._log2
        if (not torch.is_grad_enabled()) and float(self.raw_alpha.item()) <= 0.0:
            return torch.zeros_like(val)
        return val

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, retrieved_token_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = self.effective_alpha()
        bias = torch.where(retrieved_token_mask.bool(), -alpha.expand_as(retrieved_token_mask.float()), torch.zeros_like(retrieved_token_mask.float()))
        layer_scales = torch.ones((self.num_layers,), dtype=torch.float32, device=retrieved_token_mask.device)
        return bias, layer_scales

    def apply_to_llama(self, llama_model: nn.Module, token_bias: torch.Tensor, layer_scales: torch.Tensor, ret_end: int) -> FixedVVABGAttentionContext:
        return FixedVVABGAttentionContext(llama_model, token_bias, layer_scales, gate_start_pos=ret_end)


class IntrinsicAttentionVisualGate(nn.Module):
    """~162-parameter Intrinsic-Attention Visual Verification Gate (`IA-VBG`).

    Eliminates V5 `VV-ABG`'s 1.10M-parameter `W_v, W_t` projection bottleneck (2,148 params/source!)
    by reading 6 scale-invariant intrinsic verification features per retrieved token:
      f_0: Frozen early-layer Llama attention mass from token j onto visual tokens (visual grounding)
      f_1: Frozen early-layer Llama visual-attention peakiness (1 - normalized entropy)
      f_2: Calibrated X-CLIP retrieval z-score of token j's parent caption
      f_3: Cross-caption lexical consensus support ratio in [0, 1]
      f_4: Normalized frozen training-corpus IDF of token j (rare-entity risk indicator)
      f_5: Normalized caption rank in [0, 1]

    Applies bias strictly to `q_abs >= ret_end` (zero 2-hop suffix leakage, fixing Defect V5-S2)
    with exact zero-init short-circuit when `alpha == 0`!
    """

    def __init__(self, num_layers: int = 32, hidden_dim: int = 16, n_features: int = 6) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.n_features = int(n_features)
        self.mlp = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Mild negative final bias so initial penalty is smooth once alpha opens
        nn.init.constant_(self.mlp[-1].bias, -1.0)
        self.raw_alpha = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self._log2 = math.log(2.0)
        self.raw_layer_scales = nn.Parameter(torch.full((num_layers,), math.log(math.e - 1.0), dtype=torch.float32))

    def effective_alpha(self) -> torch.Tensor:
        val = F.softplus(self.raw_alpha) - self._log2
        if (not torch.is_grad_enabled()) and float(self.raw_alpha.item()) <= 0.0:
            return torch.zeros_like(val)
        return val

    def effective_layer_scales(self) -> torch.Tensor:
        return F.softplus(self.raw_layer_scales)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @staticmethod
    @torch.no_grad()
    def extract_intrinsic_visual_attention(
        llama_model: nn.Module,
        prompt_embeds: torch.Tensor,   # [1, L_p, H]
        vis_start: int,
        vis_end: int,
        probe_layers: int = 2,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract frozen Llama's early-layer visual attention mass & peakiness for every prompt token.

        Runs ONE no-grad prefill with `output_attentions=True` (or only on early probe layers).
        Returns `(vis_mass [1, L_p], vis_peakiness [1, L_p])` in float32.
        """
        dev = prompt_embeds.device
        L_p = int(prompt_embeds.shape[1])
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
        n_vis = max(1, int(vis_end - vis_start))
        log_n_vis = math.log(float(n_vis)) if n_vis > 1 else 1.0

        for l_idx in range(n_use):
            # attns[l_idx]: [1, n_heads, L_p, L_p]
            a_vis = attns[l_idx][:, :, :, vis_start:vis_end].float().mean(dim=1)  # [1, L_p, n_vis]
            mass = a_vis.sum(dim=-1)  # [1, L_p]
            p_cond = a_vis / mass.clamp(min=1e-8).unsqueeze(-1)
            ent = -(p_cond * torch.log(p_cond.clamp(min=1e-12))).sum(dim=-1)
            peak = 1.0 - (ent / log_n_vis).clamp(min=0.0, max=1.0)
            mass_acc = mass_acc + mass
            peak_acc = peak_acc + peak

        return mass_acc / float(n_use), peak_acc / float(n_use)

    def forward(
        self,
        token_features: torch.Tensor,        # [B, L_p, 6]
        retrieved_token_mask: torch.Tensor,  # [B, L_p] bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute non-positive token attention bias `b_j <= 0` strictly on retrieved tokens."""
        alpha = self.effective_alpha()
        penalty = F.softplus(self.mlp(token_features.float()).squeeze(-1))  # [B, L_p] > 0
        raw_bias = -alpha * penalty
        mask = retrieved_token_mask.bool()
        token_bias = torch.where(mask, raw_bias, torch.zeros_like(raw_bias))
        return token_bias, self.effective_layer_scales()

    def apply_to_llama(
        self,
        llama_model: nn.Module,
        token_bias: torch.Tensor,
        layer_scales: torch.Tensor,
        ret_end: int,
    ) -> FixedVVABGAttentionContext:
        """Apply attention bias starting at `q_abs >= ret_end` (zero 2-hop suffix leakage!)."""
        return FixedVVABGAttentionContext(llama_model, token_bias, layer_scales, gate_start_pos=ret_end)


# ---------------------------------------------------------------------------
# 3. Controlled Multi-Scale Nested-Corpus DiD Simulation Benchmark
#    (Explicitly labeled synthetic CPU stress-test; NEVER claimed as real GPU CIDEr!)
# ---------------------------------------------------------------------------

def run_multiscale_did_stress_test(
    *,
    seeds: Sequence[int] = (11, 22, 33),
    n_train: int = 120,
    n_eval: int = 160,
    n_small: int = 500,
    n_mid: int = 2000,
    n_large: int = 6000,
    dim: int = 32,
    n_patches: int = 12,
    k: int = 5,
    pool_m: int = 30,
) -> dict[str, Any]:
    """Controlled nested-corpus (500 -> 2,000 -> 6,000) DiD stress test comparing:
      - `Orig_TopK`: Frozen global dot product
      - `QB_Norm_Hubness`: Static hubness-corrected global retrieval
      - `Lexical_MMR`: Handcrafted similarity-diversity reranking
      - `V5_SC_VRSS_4Stripe`: Static 4-stripe spatial heads + path-dependent `-w_red * max_sim`
      - `SC_VRR_EC_MULD`: New Visual-Residual Sequential Retriever trained via expansion-competition
        listwise distillation (`EC-MULD`)
    Also runs a **Small-Sample Overfitting & Visual-Swap Stress Test** comparing a high-param
    token-projection gate (analogous to 1.10M-param `VV-ABG`) vs 1-param `Uniform-Ret-Bias`
    vs ~162-param `IA-VBG` on unseen entities!
    """
    all_seed_metrics: list[dict[str, Any]] = []

    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        torch.manual_seed(int(seed))

        # Construct realistic multi-aspect semantic world:
        # 16 semantic aspect prototypes (objects, actions, scenes) + 4 adversarial topic-hub directions
        # that grow faster in the large corpus (simulating VideoUFO 10K -> 1.09M expansion pollution!).
        n_aspects = 16
        aspect_vecs = rng.normal(size=(n_aspects, dim)).astype(np.float32)
        aspect_vecs /= np.linalg.norm(aspect_vecs, axis=1, keepdims=True)
        hub_vecs = rng.normal(size=(4, dim)).astype(np.float32)
        hub_vecs /= np.linalg.norm(hub_vecs, axis=1, keepdims=True)

        # Build nested corpus C_small ⊂ C_mid ⊂ C_large:
        # Every caption covers 1 true semantic aspect (occasionally 2), OR is a high-norm-aligned
        # generic/hallucination hub distractor whose fraction rises in larger tiers!
        E_np = np.zeros((n_large, dim), dtype=np.float32)
        cap_aspects = np.zeros((n_large, n_aspects), dtype=np.float32)
        cap_is_distractor = np.zeros((n_large,), dtype=np.float32)
        cap_rare_bonus = np.zeros((n_large,), dtype=np.float32)

        for i in range(n_large):
            if i < n_small:
                # Small corpus: mostly clean common aspects (0..7), sparse rare aspects (8..15)
                is_dist = rng.random() < 0.08
                a_id = int(rng.integers(0, 10))
            elif i < n_mid:
                # Mid corpus: introduces rare aspects (8..15) AND moderate expansion distractors
                is_dist = rng.random() < 0.24
                a_id = int(rng.integers(0, n_aspects))
            else:
                # Large corpus: rich rare aspects (8..15) BUT heavy false-positive topic hubs!
                is_dist = rng.random() < 0.42
                a_id = int(rng.integers(0, n_aspects))

            if is_dist:
                # Distractor aligns strongly with a dominant hub + 1 dominant aspect (tricking global Top-K!)
                h_id = int(rng.integers(0, 4))
                v = 0.65 * aspect_vecs[a_id] + 0.55 * hub_vecs[h_id] + 0.20 * rng.normal(size=(dim,))
                cap_is_distractor[i] = 1.0
                # Distractor carries a wrong-entity hallucination penalty!
                cap_aspects[i, a_id] = 0.25
            else:
                v = 0.88 * aspect_vecs[a_id] + 0.22 * rng.normal(size=(dim,))
                cap_aspects[i, a_id] = 1.0
                if a_id >= 8:
                    cap_rare_bonus[i] = 0.35  # high-IDF rare visual fact only abundant in larger corpora!
            E_np[i] = v / (np.linalg.norm(v) + 1e-12)

        E_t = torch.from_numpy(E_np)

        # Generate videos: each video has 3 true visual aspects:
        #   - 1 dominant aspect (strong in global query q_v, occupies 6 patches)
        #   - 2 secondary/rare aspects (weak in global query q_v, occupy 3 patches each — hidden in patches!)
        def make_videos(n_vid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            Q = np.zeros((n_vid, dim), dtype=np.float32)
            I = np.zeros((n_vid, n_patches, dim), dtype=np.float32)
            A = np.zeros((n_vid, n_aspects), dtype=np.float32)
            for idx in range(n_vid):
                dom = int(rng.integers(0, 8))
                sec1 = int(rng.integers(8, n_aspects))
                sec2 = int(rng.integers(0, n_aspects))
                while sec2 in {dom, sec1}:
                    sec2 = int(rng.integers(0, n_aspects))
                A[idx, dom] = 1.0
                A[idx, sec1] = 1.2  # rare high-IDF visual fact!
                A[idx, sec2] = 0.9

                # Random permutation of patches so NO fixed horizontal stripe corresponds to an aspect!
                n_dom = max(1, n_patches // 2)
                n_sec1 = max(1, (n_patches - n_dom) // 2)
                n_sec2 = max(0, n_patches - n_dom - n_sec1)
                patch_assign = [dom] * n_dom + [sec1] * n_sec1 + [sec2] * n_sec2
                rng.shuffle(patch_assign)
                for p_i, a_p in enumerate(patch_assign):
                    pv = 0.85 * aspect_vecs[a_p] + 0.25 * rng.normal(size=(dim,))
                    I[idx, p_i] = pv / (np.linalg.norm(pv) + 1e-12)

                # Global video query is dominated by dom + slight hub pull (realistic CLIP bias)
                h_bias = hub_vecs[int(rng.integers(0, 4))]
                qv = 0.72 * aspect_vecs[dom] + 0.16 * aspect_vecs[sec1] + 0.14 * aspect_vecs[sec2] + 0.22 * h_bias + 0.12 * rng.normal(size=(dim,))
                Q[idx] = qv / (np.linalg.norm(qv) + 1e-12)
            return Q, I, A

        Q_tr, I_tr, A_tr = make_videos(n_train)
        Q_ev, I_ev, A_ev = make_videos(n_eval)

        # True set-level generation utility (simulating real caption quality + hallucination intrusion):
        # Rewards covering distinct true visual aspects (diminishing returns) + rare-entity bonus,
        # and penalizes distractors / redundant aspect repetition!
        def true_set_utility(vid_aspect_w: np.ndarray, chosen: Sequence[int]) -> float:
            if not chosen:
                return 0.0
            covered = np.zeros((n_aspects,), dtype=np.float32)
            intrusion = 0.0
            redundancy = 0.0
            for c_idx in chosen:
                a_vec = cap_aspects[c_idx]
                overlap = float(np.minimum(covered, a_vec).sum())
                redundancy += 0.22 * overlap
                covered = np.maximum(covered, a_vec * (1.0 + cap_rare_bonus[c_idx]))
                intrusion += 0.58 * float(cap_is_distractor[c_idx])
            coverage_gain = float((vid_aspect_w * covered).sum())
            return coverage_gain - intrusion - redundancy

        # Compute corpus-specific hubness stats using ONLY training queries (zero eval leakage!)
        Q_ref = torch.from_numpy(Q_tr)
        hub_stats: dict[int, torch.Tensor] = {}
        for N_tier in (n_small, n_mid, n_large):
            sims_ref = torch.matmul(E_t[:N_tier], Q_ref.T)  # [N_tier, n_train]
            top_hub = torch.topk(sims_ref, k=min(15, n_train), dim=1).values.mean(dim=1)
            hub_stats[N_tier] = (top_hub - top_hub.mean()) / (top_hub.std() + 1e-6)

        # Train SC-VRR via Expansion-Competition Marginal-Utility Listwise Distillation (`EC-MULD`)
        # strictly on training videos using small->large expansion candidate pools!
        sc_vrr = SCVRRRetriever(embed_dim=dim, rank=16, k_max=k)
        opt = torch.optim.Adam(sc_vrr.parameters(), lr=2.5e-2)

        for epoch in range(8):
            order = rng.permutation(n_train)
            for v_i in order:
                qv = torch.from_numpy(Q_tr[v_i])
                Iv = torch.from_numpy(I_tr[v_i])
                Av = A_tr[v_i]

                # Build Expansion-Competition pool: union of Top-(pool_m//2) from Small + newcomers from Large
                sim_large = torch.matmul(E_t[:n_large], qv)
                top_s = torch.topk(sim_large[:n_small], k=pool_m // 2).indices.tolist()
                top_l = torch.topk(sim_large, k=pool_m).indices.tolist()
                # Also inject a few patch-max candidates so residual queries see deep rare facts during training
                patch_max = torch.matmul(E_t[:n_large], Iv.T).max(dim=1).values
                top_p = torch.topk(patch_max, k=pool_m // 2).indices.tolist()
                pool_ids = list(dict.fromkeys(top_s + top_l + top_p))[: pool_m + 10]

                pool_embs = E_t[pool_ids]
                pool_hub = hub_stats[n_large][pool_ids]

                # Build exact marginal U-SMI teacher sequence greedily over the pool
                teacher_seq: list[tuple[list[int], torch.Tensor]] = []
                prefix_local: list[int] = []
                prefix_global: list[int] = []
                cur_u = 0.0
                for step_t in range(k):
                    marg = np.full((len(pool_ids),), -1e9, dtype=np.float32)
                    for loc_i, glob_i in enumerate(pool_ids):
                        if loc_i in prefix_local:
                            continue
                        marg[loc_i] = true_set_utility(Av, prefix_global + [glob_i]) - cur_u
                    teacher_seq.append((list(prefix_local), torch.from_numpy(marg)))
                    best_loc = int(np.argmax(marg))
                    prefix_local.append(best_loc)
                    prefix_global.append(pool_ids[best_loc])
                    cur_u = true_set_utility(Av, prefix_global)

                opt.zero_grad()
                loss = sc_vrr.expansion_competition_listwise_loss(
                    qv, Iv, pool_embs, pool_hub, teacher_seq, temperature_student=0.10, temperature_teacher=0.20
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(sc_vrr.parameters(), 2.0)
                opt.step()
                sc_vrr.clamp_nonnegative_penalties_()

        sc_vrr.eval()

        # Evaluate ALL 5 retrieval methods across nested corpus scales (n_small, n_mid, n_large)
        methods = ["Orig_TopK", "QB_Norm_Hubness", "Lexical_MMR", "V5_SC_VRSS_4Stripe", "SC_VRR_EC_MULD"]
        tier_scores: dict[str, dict[int, list[float]]] = {m: {n_small: [], n_mid: [], n_large: []} for m in methods}

        for N_tier in (n_small, n_mid, n_large):
            E_sub = E_t[:N_tier]
            H_sub = hub_stats[N_tier]
            for v_i in range(n_eval):
                qv = torch.from_numpy(Q_ev[v_i])
                Iv = torch.from_numpy(I_ev[v_i])
                Av = A_ev[v_i]
                raw_s = torch.matmul(E_sub, qv)

                # 1. Orig_TopK
                sel_orig = torch.topk(raw_s, k=k).indices.tolist()
                tier_scores["Orig_TopK"][N_tier].append(true_set_utility(Av, sel_orig))

                # 2. QB_Norm_Hubness (static hubness correction)
                qb_s = raw_s - 0.18 * H_sub
                sel_qb = torch.topk(qb_s, k=k).indices.tolist()
                tier_scores["QB_Norm_Hubness"][N_tier].append(true_set_utility(Av, sel_qb))

                # 3. Lexical_MMR over Top-pool_m
                cand_mmr = torch.topk(raw_s, k=pool_m).indices.tolist()
                sel_mmr: list[int] = []
                for _ in range(k):
                    best_c, best_v = -1, -1e9
                    for c in cand_mmr:
                        if c in sel_mmr:
                            continue
                        red = max((float(torch.dot(E_sub[c], E_sub[s]).item()) for s in sel_mmr), default=0.0)
                        val = 0.7 * float(raw_s[c].item()) - 0.3 * red
                        if val > best_v:
                            best_v, best_c = val, c
                    sel_mmr.append(best_c)
                tier_scores["Lexical_MMR"][N_tier].append(true_set_utility(Av, sel_mmr))

                # 4. V5_SC_VRSS_4Stripe (4 static horizontal stripes + hubness + path-dependent -w_red*max_sim)
                stripe_queries = [qv]
                for h in range(4):
                    st_p = (h * n_patches) // 4
                    ed_p = ((h + 1) * n_patches) // 4
                    sq = F.normalize(0.5 * qv + 0.5 * Iv[st_p:ed_p].mean(dim=0), dim=-1)
                    stripe_queries.append(sq)
                q_mat = torch.stack(stripe_queries, dim=0)  # [5, D]
                multi_s = torch.matmul(E_sub, q_mat.T).max(dim=1).values - 0.15 * H_sub
                cand_v5 = torch.topk(multi_s, k=pool_m).indices.tolist()
                sel_v5: list[int] = []
                for _ in range(k):
                    best_c, best_v = -1, -1e9
                    for c in cand_v5:
                        if c in sel_v5:
                            continue
                        red = max((float(torch.dot(E_sub[c], E_sub[s]).item()) for s in sel_v5), default=0.0)
                        val = float(multi_s[c].item()) - 0.25 * red
                        if val > best_v:
                            best_v, best_c = val, c
                    sel_v5.append(best_c)
                tier_scores["V5_SC_VRSS_4Stripe"][N_tier].append(true_set_utility(Av, sel_v5))

                # 5. SC_VRR_EC_MULD (our new Visual-Residual Sequential Retriever over full corpus!)
                res_vrr = sc_vrr.chunked_full_corpus_select(qv, Iv, E_sub, H_sub, k=k, chunk_size=2048)
                tier_scores["SC_VRR_EC_MULD"][N_tier].append(true_set_utility(Av, res_vrr.selected_indices))

        # Compute Scale Means, Expansion Gain (L - S), and Method Scaling Contribution DiD!
        orig_exp = float(np.mean(tier_scores["Orig_TopK"][n_large]) - np.mean(tier_scores["Orig_TopK"][n_small]))
        seed_out: dict[str, Any] = {"seed": int(seed)}
        for m in methods:
            s_m = float(np.mean(tier_scores[m][n_small]))
            m_m = float(np.mean(tier_scores[m][n_mid]))
            l_m = float(np.mean(tier_scores[m][n_large]))
            exp_g = l_m - s_m
            seed_out[m] = {
                "small": s_m,
                "mid": m_m,
                "large": l_m,
                "expansion_gain_L_minus_S": exp_g,
                "did_scaling_contribution": exp_g - orig_exp,
            }
        all_seed_metrics.append(seed_out)

    # Aggregate across seeds
    summary: dict[str, Any] = {}
    for m in ["Orig_TopK", "QB_Norm_Hubness", "Lexical_MMR", "V5_SC_VRSS_4Stripe", "SC_VRR_EC_MULD"]:
        summary[m] = {
            k_name: round(float(np.mean([sd[m][k_name] for sd in all_seed_metrics])), 4)
            for k_name in ("small", "mid", "large", "expansion_gain_L_minus_S", "did_scaling_contribution")
        }

    # Part B: Overfitting & Visual-Swap Stress Test for Generator-Side Gates
    # Compare high-param token projection gate vs 1-param Uniform-Ret-Bias vs 6-feature IA-VBG
    # on a small-source regime (64 train sources, unseen entity embeddings at test time!).
    rng_g = np.random.default_rng(777)
    torch.manual_seed(777)
    d_hid = 64
    n_tr_g, n_te_g = 64, 200

    # Visual-token match (true label: 1 = hallucinated distractor should be suppressed, 0 = visually supported keep)
    # Train uses entity subspace 0..31; Test uses UNSEEN entity subspace 32..63 (OOD entities!)
    def make_gate_data(n: int, unseen: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        vis = torch.zeros((n, d_hid))
        tok = torch.zeros((n, d_hid))
        feats = torch.zeros((n, 6))
        y_is_noise = torch.zeros((n,))
        sl = slice(32, 64) if unseen else slice(0, 32)
        for i in range(n):
            v_dir = F.normalize(torch.randn(32), dim=0)
            vis[i, sl] = v_dir
            is_noise = int(rng_g.random() < 0.5)
            y_is_noise[i] = float(is_noise)
            if is_noise:
                t_dir = F.normalize(torch.randn(32), dim=0)  # orthogonal / mismatched
                a_vis = float(np.clip(rng_g.normal(0.12, 0.05), 0.01, 0.99))
                peak = float(np.clip(rng_g.normal(0.18, 0.08), 0.01, 0.99))
                supp = float(np.clip(rng_g.normal(0.20, 0.12), 0.0, 1.0))
            else:
                t_dir = F.normalize(v_dir + 0.25 * torch.randn(32), dim=0)
                a_vis = float(np.clip(rng_g.normal(0.45, 0.08), 0.01, 0.99))
                peak = float(np.clip(rng_g.normal(0.55, 0.10), 0.01, 0.99))
                supp = float(np.clip(rng_g.normal(0.65, 0.15), 0.0, 1.0))
            tok[i, sl] = t_dir
            feats[i] = torch.tensor([a_vis, peak, float(rng_g.normal(0, 1)), supp, float(rng_g.uniform(0.3, 1.0)), float(rng_g.uniform(0, 1))])
        return vis, tok, feats, y_is_noise

    v_tr, t_tr, f_tr, y_tr = make_gate_data(n_tr_g, unseen=False)
    v_te, t_te, f_te, y_te = make_gate_data(n_te_g, unseen=True)

    # High-param VV-ABG-like token/visual projection gate (d_hid->32 twice + MLP = ~4,400 params on 64 samples)
    high_param_gate = nn.Sequential(nn.Linear(2 * d_hid, 32), nn.SiLU(), nn.Linear(32, 1))
    opt_hp = torch.optim.Adam(high_param_gate.parameters(), lr=2e-2)
    for _ in range(120):
        opt_hp.zero_grad()
        F.binary_cross_entropy_with_logits(high_param_gate(torch.cat([v_tr, t_tr], dim=-1)).squeeze(-1), y_tr).backward()
        opt_hp.step()

    # Lean 6-feature IA-VBG (~129 MLP params)
    ia_gate = IntrinsicAttentionVisualGate(num_layers=4, hidden_dim=16, n_features=6)
    opt_ia = torch.optim.Adam(ia_gate.mlp.parameters(), lr=2e-2)
    for _ in range(120):
        opt_ia.zero_grad()
        F.binary_cross_entropy_with_logits(ia_gate.mlp(f_tr).squeeze(-1), y_tr).backward()
        opt_ia.step()

    # 1-param Uniform-Ret-Bias control (predicts constant logit)
    unif_logit = nn.Parameter(torch.zeros(()))
    opt_u = torch.optim.Adam([unif_logit], lr=5e-2)
    for _ in range(120):
        opt_u.zero_grad()
        F.binary_cross_entropy_with_logits(unif_logit.expand_as(y_tr), y_tr).backward()
        opt_u.step()

    with torch.no_grad():
        hp_tr_acc = float(((high_param_gate(torch.cat([v_tr, t_tr], dim=-1)).squeeze(-1) > 0).float() == y_tr).float().mean().item())
        hp_te_acc = float(((high_param_gate(torch.cat([v_te, t_te], dim=-1)).squeeze(-1) > 0).float() == y_te).float().mean().item())
        ia_tr_acc = float(((ia_gate.mlp(f_tr).squeeze(-1) > 0).float() == y_tr).float().mean().item())
        ia_te_acc = float(((ia_gate.mlp(f_te).squeeze(-1) > 0).float() == y_te).float().mean().item())
        # Visual-swap check for IA-VBG: shuffle f_0, f_1 (intrinsic visual attention features) across videos!
        f_te_swap = f_te.clone()
        perm = torch.roll(torch.arange(n_te_g), shifts=1)
        f_te_swap[:, 0:2] = f_te[perm, 0:2]
        ia_swap_acc = float(((ia_gate.mlp(f_te_swap).squeeze(-1) > 0).float() == y_te).float().mean().item())
        u_te_acc = float(((unif_logit.expand_as(y_te) > 0).float() == y_te).float().mean().item())

    gate_stress = {
        "high_param_gate_params": sum(p.numel() for p in high_param_gate.parameters()),
        "high_param_train_acc": round(hp_tr_acc, 4),
        "high_param_unseen_entity_acc": round(hp_te_acc, 4),
        "ia_vbg_mlp_params": sum(p.numel() for p in ia_gate.mlp.parameters()),
        "ia_vbg_train_acc": round(ia_tr_acc, 4),
        "ia_vbg_unseen_entity_acc": round(ia_te_acc, 4),
        "ia_vbg_visual_swap_acc": round(ia_swap_acc, 4),
        "uniform_ret_bias_1param_acc": round(u_te_acc, 4),
        "ia_vbg_visual_swap_drop": round(ia_te_acc - ia_swap_acc, 4),
    }

    return {
        "note": "Controlled synthetic CPU stress-test ONLY — NOT real GPU video captioning CIDEr!",
        "corpus_tiers": {"small": n_small, "mid": n_mid, "large": n_large},
        "retrieval_did_summary": summary,
        "generator_gate_overfitting_stress": gate_stress,
    }
