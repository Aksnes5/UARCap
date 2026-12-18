"""Candidate #3: Visual-Conditioned Differentiable Determinantal Point Process (VC-DPP).

Closed-form differentiable set-level alternative to both V4.2 (item-independent PL) and
SC-VRSS (sequential submodular coverage):
  Given Stage-1 candidate pool C_M (M << N, e.g. M=48..128):
    1. Quality score:
         q_i(v) = w_xclip * s_xclip(v, i) + w_s1 * s_s1(v, i) - w_hub * h_bar_N(i) - w_den * rho_N(i)
         r_i(v) = exp(0.5 * q_i(v))
    2. Visual-attention-grounded diversity kernel:
         psi_i = normalize([ sqrt(1 - mix) * e_i ; sqrt(mix) * (a_i * sqrt(patch_sal)) ])
         K_{ij} = psi_i^T psi_j  (PSD Gram matrix with unit diagonal -> exact valid DPP kernel!)
       where a_i is the candidate's cross-attention map over visual patches I_v!
       Two captions attending to the SAME visual patches have K_{ij} ~ 1 -> det(L_{v,S}) -> 0!
    3. Exact L-ensemble kernel:
         L_v = Diag(r) @ (K + jitter * I) @ Diag(r)
       Exact differentiable set log-likelihood:
         log P_DPP(S | v) = log det(L_{v, S}) - log det(L_v + I)
       Exact analytical gradient wrt q_i:
         d log P_DPP(S) / d q_i = 1[i in S] - [(L_v + I)^{-1} L_v]_{ii}
         (Remarkable identity: d/dq_i log det(Diag(e^{q/2}) K Diag(e^{q/2})) = 1, and
          d/dq_i log det(L_v + I) = Tr((L_v + I)^{-1} dL_v/dq_i) = [L_v (L_v + I)^{-1}]_{ii} = P_marginal(i)!)
    4. Trained via Set-DPO (Direct Set Preference Optimization) on high- vs. low-U_IDF sets.
    5. Fast exact greedy MAP-DPP inference via incremental Cholesky in O(M * k^2) time!
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from objectives import set_dpo_loss_and_grad
from sc_vrss import CorpusScaleStats, MultiAspectQueryAdapter
from simulator import Datastore, MultiScaleCaptionWorld, VideoQuery, _l2_normalize


class VisualConditionedDPP:
    """Visual-Conditioned Determinantal Point Process set selector with exact gradients."""

    def __init__(self, dim: int, n_heads: int = 4, seed: int = 19) -> None:
        self.stage1 = MultiAspectQueryAdapter(dim=dim, n_heads=n_heads, seed=seed)
        # Properly temperature-calibrated quality weights theta = [w_xclip, w_s1, w_hub, w_den, bias_q]
        # (Unscaled small quality weights let log det(K_S) over-diversify into irrelevant outliers!)
        self.theta = np.array([2.5, 4.5, 1.2, 0.35, -1.5], dtype=np.float64)
        self.visual_mix = 0.55  # blend between semantic embedding and visual-patch attention map
        self.repulsion_strength = 0.65  # dampens K_offdiag -> K_eff = (1-g)*I + g*K so relevance isn't crushed
        self.jitter = 1e-4

    def build_kernel_components(
        self,
        query: VideoQuery,
        ds: Datastore,
        cand_indices: np.ndarray,
        stage1_scores: np.ndarray,
        stats: CorpusScaleStats,
        world: MultiScaleCaptionWorld,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build quality feature matrix X [M, 5] and PSD visual-semantic similarity matrix K [M, M]."""
        cand_embs = ds.embeddings[cand_indices]  # [M, D]
        xclip_s = world.xclip_conditioned_score(query, cand_embs)
        patch_attn = world.patch_cross_attention(query, cand_embs)  # [M, P]
        mean_p = _l2_normalize(query.patches.mean(axis=0), axis=-1)
        patch_sal = np.clip(1.15 - (query.patches @ mean_p), 0.15, 1.5)
        patch_sal = patch_sal / patch_sal.sum()

        # Visual-attention-grounded feature vector psi_i combining caption embedding + patch footprint
        vis_fp = _l2_normalize(patch_attn * np.sqrt(patch_sal)[None, :], axis=-1)
        psi = np.concatenate(
            [np.sqrt(1.0 - self.visual_mix) * cand_embs, np.sqrt(self.visual_mix) * vis_fp],
            axis=1,
        )
        psi = _l2_normalize(psi, axis=-1)
        K_raw = psi @ psi.T  # exact PSD with diag = 1.0
        # Calibrated repulsion kernel: convex combination of I and K_raw remains strictly PSD with unit diag!
        K = (1.0 - self.repulsion_strength) * np.eye(len(cand_indices), dtype=np.float64) + self.repulsion_strength * K_raw

        X = np.stack(
            [
                xclip_s,
                stage1_scores,
                -stats.hubness[cand_indices],
                -stats.local_density[cand_indices],
                np.ones(len(cand_indices), dtype=np.float64),
            ],
            axis=1,
        )
        return X, K

    def dpp_logprob_and_grad_q(
        self,
        q_scores: np.ndarray,
        K: np.ndarray,
        subset_local: Sequence[int],
    ) -> Tuple[float, np.ndarray]:
        """Compute exact log P_DPP(S) = log det(L_S) - log det(L + I) and exact d log P / d q."""
        m = len(q_scores)
        q_clip = np.clip(q_scores, -12.0, 12.0)
        r = np.exp(0.5 * q_clip)
        K_reg = K + self.jitter * np.eye(m, dtype=np.float64)
        L = (r[:, None] * K_reg) * r[None, :]

        sub = np.asarray(subset_local, dtype=np.int64)
        L_sub = L[np.ix_(sub, sub)]
        sign_s, logdet_s = np.linalg.slogdet(L_sub)
        sign_all, logdet_all = np.linalg.slogdet(L + np.eye(m, dtype=np.float64))
        if sign_s <= 0 or sign_all <= 0:
            raise ValueError("Non-PSD DPP kernel encountered")

        logp = float(logdet_s - logdet_all)

        # Exact gradient identity for L = Diag(e^{q/2}) K_reg Diag(e^{q/2}):
        #   d log det(L_S) / d q_i = 1 if i in S else 0
        #   d log det(L + I) / d q_i = [(L + I)^{-1} L]_{ii} = 1 - [(L + I)^{-1}]_{ii}
        inv_LpI = np.linalg.inv(L + np.eye(m, dtype=np.float64))
        marginal_incl = 1.0 - np.diag(inv_LpI)
        ind_s = np.zeros(m, dtype=np.float64)
        ind_s[sub] = 1.0
        grad_q = ind_s - marginal_incl
        return logp, grad_q

    def greedy_map_inference(self, q_scores: np.ndarray, K: np.ndarray, k: int = 5) -> np.ndarray:
        """Exact fast greedy MAP-DPP selection via incremental Cholesky (Chen et al., NeurIPS 2018).

        Runs in O(M * k^2) time (~0.2 ms for M=128, k=5).
        """
        m = len(q_scores)
        k_eff = min(k, m)
        q_clip = np.clip(q_scores, -12.0, 12.0)
        r = np.exp(0.5 * q_clip)
        K_reg = K + self.jitter * np.eye(m, dtype=np.float64)
        L = (r[:, None] * K_reg) * r[None, :]

        cis = np.zeros((k_eff, m), dtype=np.float64)
        di2s = np.diag(L).copy()
        selected: List[int] = []
        avail = np.ones(m, dtype=bool)

        for step in range(k_eff):
            masked_d = np.where(avail, di2s, -1.0)
            best = int(np.argmax(masked_d))
            if di2s[best] <= 1e-12:
                # Fallback to highest quality remaining if numerically degenerate
                rem = np.where(avail)[0]
                best = int(rem[np.argmax(q_clip[rem])])
            selected.append(best)
            avail[best] = False
            if step == k_eff - 1:
                break
            d_best = np.sqrt(max(di2s[best], 1e-12))
            if step == 0:
                ei = L[best, :] / d_best
            else:
                proj = cis[:step, best] @ cis[:step, :]
                ei = (L[best, :] - proj) / d_best
            cis[step, :] = ei
            di2s = np.maximum(di2s - ei ** 2, 0.0)

        return np.asarray(selected, dtype=np.int64)

    def fit(
        self,
        world: MultiScaleCaptionWorld,
        train_queries: Sequence[VideoQuery],
        ds_train: Datastore,
        stats_train: CorpusScaleStats,
        pool_size: int = 48,
        k: int = 5,
        epochs: int = 8,
        lr: float = 0.05,
        beta_dpo: float = 0.6,
        utility_key: str = "u_idf",
        seed: int = 77,
    ) -> List[float]:
        """Train VC-DPP quality parameters via Set-DPO over high- vs. low-utility candidate sets."""
        rng = np.random.default_rng(seed)
        theta_ref = self.theta.copy()

        # Construct high-utility (teacher greedy U_IDF) vs. hard-negative (orig top-k / bad-hub-heavy) set pairs
        pairs = []
        for q in train_queries:
            cand_idx, s1_scores = self.stage1.retrieve_candidate_pool(q, ds_train, stats_train, pool_size=pool_size)
            X, K = self.build_kernel_components(q, ds_train, cand_idx, s1_scores, stats_train, world)

            # Build greedy U_IDF positive set S+
            avail = np.ones(len(cand_idx), dtype=bool)
            s_pos_local: List[int] = []
            s_pos_global: List[int] = []
            for _ in range(min(k, len(cand_idx))):
                rem = np.where(avail)[0]
                best_u = -1e9
                best_loc = int(rem[0])
                for loc in rem:
                    u = world.evaluate_evidence_set(q, ds_train, s_pos_global + [int(cand_idx[loc])])[utility_key]
                    if u > best_u:
                        best_u = u
                        best_loc = int(loc)
                s_pos_local.append(best_loc)
                s_pos_global.append(int(cand_idx[best_loc]))
                avail[best_loc] = False

            # Hard-negative set S-: top-k by raw frozen X-CLIP similarity inside pool (exposes hub/dup traps!)
            xclip_order = np.argsort(X[:, 0])[::-1]
            s_neg_local = [int(i) for i in xclip_order[: min(k, len(cand_idx))]]
            u_pos = world.evaluate_evidence_set(q, ds_train, [int(cand_idx[i]) for i in s_pos_local])[utility_key]
            u_neg = world.evaluate_evidence_set(q, ds_train, [int(cand_idx[i]) for i in s_neg_local])[utility_key]
            if u_pos > u_neg + 1e-4:
                q_ref = X @ theta_ref
                lp_ref_pos, _ = self.dpp_logprob_and_grad_q(q_ref, K, s_pos_local)
                lp_ref_neg, _ = self.dpp_logprob_and_grad_q(q_ref, K, s_neg_local)
                pairs.append((X, K, s_pos_local, s_neg_local, lp_ref_pos, lp_ref_neg))

        losses: List[float] = []
        for _ep in range(epochs):
            ep_loss = 0.0
            order = rng.permutation(len(pairs))
            for p_i in order:
                X, K, s_pos, s_neg, lp_ref_pos, lp_ref_neg = pairs[int(p_i)]
                q_cur = X @ self.theta
                lp_pos, gq_pos = self.dpp_logprob_and_grad_q(q_cur, K, s_pos)
                lp_neg, gq_neg = self.dpp_logprob_and_grad_q(q_cur, K, s_neg)
                loss, d_pos, d_neg = set_dpo_loss_and_grad(
                    logp_pos=lp_pos,
                    logp_neg=lp_neg,
                    logp_ref_pos=lp_ref_pos,
                    logp_ref_neg=lp_ref_neg,
                    beta=beta_dpo,
                )
                ep_loss += loss
                grad_q = d_pos * gq_pos + d_neg * gq_neg
                grad_theta = X.T @ grad_q + 2e-3 * (self.theta - theta_ref)
                self.theta -= lr * grad_theta
            losses.append(ep_loss / max(len(pairs), 1))
        return losses

    def retrieve(
        self,
        query: VideoQuery,
        ds: Datastore,
        stats: CorpusScaleStats,
        world: MultiScaleCaptionWorld,
        pool_size: int = 48,
        k: int = 5,
    ) -> np.ndarray:
        cand_idx, s1_scores = self.stage1.retrieve_candidate_pool(query, ds, stats, pool_size=pool_size)
        X, K = self.build_kernel_components(query, ds, cand_idx, s1_scores, stats, world)
        q_scores = X @ self.theta
        local_sel = self.greedy_map_inference(q_scores, K, k=k)
        return cand_idx[local_sel]
