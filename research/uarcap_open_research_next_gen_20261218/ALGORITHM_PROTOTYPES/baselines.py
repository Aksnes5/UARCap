"""Fair baseline implementations for head-to-head comparison against Candidates #1-#3.

Includes:
  1. Orig-TopK: Frozen X-CLIP conditioned top-k ranking (UARCap P0 baseline).
  2. Lexical-MMR: Untrained P8A-style maximal marginal relevance diversity reranking.
  3. CompactDS-StaticHub: Post-hoc static hubness debiasing (no learned set selection).
  4. REPLUG-NLL: Pointwise uniform-NLL generator utility distillation (item-independent).
  5. V4.2-ECPL: Exact Plackett-Luce REINFORCE with antithetic real-expansion enter/exit
     involution swap conditioning on discrete 5-beam CIDEr reward!
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np

from objectives import (
    plackett_luce_logprob_and_grad,
    plackett_luce_sample,
    softmax,
    v42_antithetic_involution_estimator,
)
from sc_vrss import CorpusScaleStats
from simulator import Datastore, MultiScaleCaptionWorld, VideoQuery, _l2_normalize


def retrieve_orig_topk(
    query: VideoQuery,
    ds: Datastore,
    world: MultiScaleCaptionWorld,
    k: int = 5,
    prefilter_m: int = 128,
) -> np.ndarray:
    """Frozen X-CLIP top-k retrieval (prefiltered by high-recall static cosine when N is huge,
    or exact full-corpus scan when prefilter_m >= ds.size)."""
    if ds.size <= prefilter_m:
        cand = np.arange(ds.size, dtype=np.int64)
    else:
        raw_cos = ds.embeddings @ query.q_global
        cand = np.argpartition(raw_cos, -prefilter_m)[-prefilter_m:]
    scores = world.xclip_conditioned_score(query, ds.embeddings[cand])
    top_local = np.argpartition(scores, -k)[-k:]
    top_local = top_local[np.argsort(scores[top_local])[::-1]]
    return cand[top_local]


def retrieve_lexical_mmr(
    query: VideoQuery,
    ds: Datastore,
    world: MultiScaleCaptionWorld,
    k: int = 5,
    pool_m: int = 32,
    lam: float = 0.55,
) -> np.ndarray:
    """Untrained P8A-style diversity reranking over top-M X-CLIP candidates using token Jaccard."""
    raw_cos = ds.embeddings @ query.q_global
    pre = np.argpartition(raw_cos, -min(128, ds.size))[-min(128, ds.size) :]
    x_s = world.xclip_conditioned_score(query, ds.embeddings[pre])
    top_m_loc = np.argsort(x_s)[::-1][: min(pool_m, len(pre))]
    cand = pre[top_m_loc]
    cand_s = x_s[top_m_loc]
    toks = [set(int(t) for t in ds.token_ids[i]) for i in cand]

    selected_loc = [0]  # anchor slot-0 like P8A
    avail = np.ones(len(cand), dtype=bool)
    avail[0] = False
    for _ in range(min(k - 1, len(cand) - 1)):
        best_val = -1e9
        best_j = -1
        for j in np.where(avail)[0]:
            max_jacc = 0.0
            for s_i in selected_loc:
                inter = len(toks[j] & toks[s_i])
                union = max(len(toks[j] | toks[s_i]), 1)
                max_jacc = max(max_jacc, inter / union)
            val = lam * cand_s[j] - (1.0 - lam) * max_jacc
            if val > best_val:
                best_val = val
                best_j = int(j)
        selected_loc.append(best_j)
        avail[best_j] = False
    return cand[np.asarray(selected_loc, dtype=np.int64)]


def retrieve_static_hubness_debiased(
    query: VideoQuery,
    ds: Datastore,
    stats: CorpusScaleStats,
    world: MultiScaleCaptionWorld,
    k: int = 5,
    hub_weight: float = 0.14,
    prefilter_m: int = 128,
) -> np.ndarray:
    """Post-hoc CSLS / static hubness-debiased top-k (CompactDS / QB-Norm style baseline)."""
    raw_cos = ds.embeddings @ query.q_global - hub_weight * stats.hubness
    m = min(prefilter_m, ds.size)
    cand = np.argpartition(raw_cos, -m)[-m:]
    x_s = world.xclip_conditioned_score(query, ds.embeddings[cand]) - hub_weight * stats.hubness[cand]
    top_loc = np.argsort(x_s)[::-1][:k]
    return cand[top_loc]


class REPLUGPointwiseNLLRetriever:
    """Standard REPLUG / LSR pointwise uniform-NLL retrieval distillation baseline.

    Item-independent linear+low-rank scorer trained via KL(Q_uniform_NLL || P_retriever).
    """

    def __init__(self, dim: int, rank: int = 4, seed: int = 31) -> None:
        self.dim = dim
        self.rank = rank
        rng = np.random.default_rng(seed)
        # Low-rank query adapter q_tilde = normalize(q + U (V^T q))
        self.U = np.zeros((dim, rank), dtype=np.float64)
        self.V = rng.normal(0.0, 0.15, size=(dim, rank))
        self.hub_w = 0.0

    def score_candidates(
        self,
        query: VideoQuery,
        ds: Datastore,
        cand_indices: np.ndarray,
        stats: CorpusScaleStats,
        world: MultiScaleCaptionWorld,
    ) -> np.ndarray:
        dq = self.U @ (self.V.T @ query.q_global)
        q_mod = _l2_normalize(query.q_global + dq, axis=-1)
        embs = ds.embeddings[cand_indices]
        attn = world.patch_cross_attention(query, embs)
        cond = _l2_normalize(embs + 0.15 * (attn @ query.patches), axis=-1)
        return cond @ q_mod - self.hub_w * stats.hubness[cand_indices]

    def fit(
        self,
        world: MultiScaleCaptionWorld,
        train_queries: Sequence[VideoQuery],
        ds_train: Datastore,
        stats_train: CorpusScaleStats,
        pool_size: int = 48,
        epochs: int = 6,
        lr: float = 0.05,
        seed: int = 31,
    ) -> List[float]:
        rng = np.random.default_rng(seed)
        episodes = []
        for q in train_queries:
            raw_cos = ds_train.embeddings @ q.q_global
            cand = np.argpartition(raw_cos, -pool_size)[-pool_size:]
            embs = ds_train.embeddings[cand]
            attn = world.patch_cross_attention(q, embs)
            cond = _l2_normalize(embs + 0.15 * (attn @ q.patches), axis=-1)
            _, u_nll = world.single_candidate_token_gains(q, ds_train, cand)
            episodes.append((q, cand, cond, stats_train.hubness[cand], u_nll))

        losses: List[float] = []
        for _ep in range(epochs):
            ep_loss = 0.0
            for idx in rng.permutation(len(episodes)):
                q, _cand, cond, hub_c, u_nll = episodes[int(idx)]
                vq = self.V.T @ q.q_global  # [r]
                q_raw = q.q_global + self.U @ vq
                q_norm = max(float(np.linalg.norm(q_raw)), 1e-12)
                q_mod = q_raw / q_norm
                scores = cond @ q_mod - self.hub_w * hub_c

                q_target = softmax(u_nll, temp=0.15)
                p_ret = softmax(scores, temp=0.25)
                eps = 1e-15
                loss = float(np.sum(q_target * (np.log(np.maximum(q_target, eps)) - np.log(np.maximum(p_ret, eps)))))
                ep_loss += loss

                dL_ds = (p_ret - q_target) / 0.25
                dL_dqmod = cond.T @ dL_ds
                # Projection gradient through L2 normalization
                dL_dqraw = (dL_dqmod - float(np.dot(dL_dqmod, q_mod)) * q_mod) / q_norm
                grad_U = np.outer(dL_dqraw, vq) + 1e-3 * self.U
                grad_V = np.outer(q.q_global, self.U.T @ dL_dqraw) + 1e-3 * self.V
                grad_hub = float(-np.dot(dL_ds, hub_c))
                self.U -= lr * grad_U
                self.V -= lr * grad_V
                self.hub_w -= lr * grad_hub
            losses.append(ep_loss / max(len(episodes), 1))
        return losses

    def retrieve(
        self,
        query: VideoQuery,
        ds: Datastore,
        stats: CorpusScaleStats,
        world: MultiScaleCaptionWorld,
        k: int = 5,
        prefilter_m: int = 128,
    ) -> np.ndarray:
        dq = self.U @ (self.V.T @ query.q_global)
        q_mod = _l2_normalize(query.q_global + dq, axis=-1)
        raw = ds.embeddings @ q_mod - self.hub_w * stats.hubness
        m = min(prefilter_m, ds.size)
        cand = np.argpartition(raw, -m)[-m:]
        scores = self.score_candidates(query, ds, cand, stats, world)
        top_loc = np.argsort(scores)[::-1][:k]
        return cand[top_loc]


class V42ECPLRetriever:
    """Faithful prototype of V4.2 Real-Expansion Competition Plackett-Luce (ECPL).

    Models V4.2's exact algorithmic mechanics:
      - Low-rank adaptation on X-CLIP visual value projection:
          W_v = W_0 + U @ V^T  (zero-init U=0 -> exact frozen X-CLIP at step 0!)
        where conditioned text vector is z_i = norm(e_i + 0.15 * a_i @ (I_v + I_v V U^T)).
      - Item-independent additive score s_theta(v, i) = q_v^T z_i.
      - Trained via Plackett-Luce REINFORCE over discrete 5-beam CIDEr using real nested
        corpus (D_small subset D_large) enter/exit swaps and antithetic involution conditioning!
    """

    def __init__(self, dim: int, rank: int = 4, seed: int = 42) -> None:
        self.dim = dim
        self.rank = rank
        rng = np.random.default_rng(seed)
        self.U = np.zeros((dim, rank), dtype=np.float64)  # zero-init like V4.2!
        self.V = rng.normal(0.0, 0.25, size=(dim, rank))

    def score_and_vjp(
        self,
        query: VideoQuery,
        cand_embs: np.ndarray,
        patch_attn: np.ndarray,
        grad_scores: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward conditioned scores s_theta(v, i) and exact VJP wrt (U, V) given grad_scores."""
        # Visual context: base_ctx [M, D] = attn @ I_v
        base_ctx = patch_attn @ query.patches  # [M, D]
        # Low-rank delta V-projection: delta_ctx = (base_ctx @ V) @ U^T
        C_v = base_ctx @ self.V  # [M, r]
        delta_ctx = C_v @ self.U.T  # [M, D]
        raw_z = cand_embs + 0.15 * (base_ctx + delta_ctx)  # [M, D]
        norms = np.maximum(np.linalg.norm(raw_z, axis=1, keepdims=True), 1e-12)
        z = raw_z / norms
        scores = z @ query.q_global  # [M]

        if grad_scores is None:
            return scores, np.zeros_like(self.U), np.zeros_like(self.V)

        # Backprop through z @ q_global -> L2 norm -> 0.15 * (C_v @ U^T)
        # dL / dz_i = grad_scores[i] * q_global
        # dL / draw_z_i = (dL/dz_i - (dL/dz_i . z_i) z_i) / norm_i
        # Since dL/dz_i = g_i * q, (dL/dz_i . z_i) = g_i * scores[i]
        dL_draw = (grad_scores[:, None] * (query.q_global[None, :] - scores[:, None] * z)) / norms
        dL_ddelta = 0.15 * dL_draw  # [M, D]
        grad_U = dL_ddelta.T @ C_v  # [D, r]
        dL_dCv = dL_ddelta @ self.U  # [M, r]
        grad_V = base_ctx.T @ dL_dCv  # [D, r]
        return scores, grad_U, grad_V

    def fit_expansion_competition(
        self,
        world: MultiScaleCaptionWorld,
        train_queries: Sequence[VideoQuery],
        ds_small: Datastore,
        ds_large: Datastore,
        pool_size: int = 64,
        k: int = 5,
        tau: float = 0.08,
        epochs: int = 5,
        lr: float = 0.03,
        seed: int = 42,
    ) -> Dict[str, object]:
        """Train V4.2-ECPL using nested D_small subset D_large real enter/exit antithetic swaps."""
        rng = np.random.default_rng(seed)
        running_baseline = 67.5
        n_generations = 0
        history_grad_norms: List[float] = []
        nonzero_diff_pairs = 0
        total_pairs = 0

        # Pre-cache nested candidate pool & real enter/exit membership per training query
        episodes = []
        for q in train_queries:
            raw_l = ds_large.embeddings @ q.q_global
            cand = np.argpartition(raw_l, -pool_size)[-pool_size:]
            embs = ds_large.embeddings[cand]
            attn = world.patch_cross_attention(q, embs)
            in_small = cand < ds_small.size
            # Compute deterministic baseline top-k in small vs large to identify real enter/exit items!
            s0, _, _ = self.score_and_vjp(q, embs, attn)
            top_large = list(np.argsort(s0)[::-1][:k])
            small_locs = np.where(in_small)[0]
            top_small = list(small_locs[np.argsort(s0[small_locs])[::-1][:k]]) if len(small_locs) >= k else top_large
            entered = [i for i in top_large if i not in top_small]
            exited = [i for i in top_small if i not in top_large]
            episodes.append((q, cand, embs, attn, entered, exited))

        for _ep in range(epochs):
            ep_gnorms = []
            for idx in rng.permutation(len(episodes)):
                q, cand, embs, attn, entered, exited = episodes[int(idx)]
                scores, _, _ = self.score_and_vjp(q, embs, attn)
                pi = plackett_luce_sample(scores, k=k, tau=tau, rng=rng)
                # Construct deterministic involution T(pi): swap 1st entered <-> 1st exited if present
                pi_swap = pi.copy()
                if entered and exited:
                    ent0, ex0 = int(entered[0]), int(exited[0])
                    in_pi_ent = np.where(pi == ent0)[0]
                    in_pi_ex = np.where(pi == ex0)[0]
                    if len(in_pi_ent) > 0 and len(in_pi_ex) == 0:
                        pi_swap[in_pi_ent[0]] = ex0
                    elif len(in_pi_ex) > 0 and len(in_pi_ent) == 0:
                        pi_swap[in_pi_ex[0]] = ent0

                # Discrete 5-beam CIDEr rollouts (exactly like V4.2!)
                r_pi = world.evaluate_evidence_set(q, ds_large, cand[pi])["cider_beam"]
                n_generations += 1
                if np.array_equal(pi, pi_swap):
                    r_sw = r_pi
                else:
                    r_sw = world.evaluate_evidence_set(q, ds_large, cand[pi_swap])["cider_beam"]
                    n_generations += 1
                total_pairs += 1
                if abs(r_pi - r_sw) > 1e-6:
                    nonzero_diff_pairs += 1

                # Antithetic unbiased gradient wrt scores (maximize reward -> ascend)
                grad_scores, _w = v42_antithetic_involution_estimator(
                    scores=scores,
                    pi=pi,
                    pi_swap=pi_swap,
                    reward_pi=r_pi - running_baseline,
                    reward_swap=r_sw - running_baseline,
                    tau=tau,
                )
                running_baseline = 0.95 * running_baseline + 0.025 * (r_pi + r_sw)
                _, gU, gV = self.score_and_vjp(q, embs, attn, grad_scores=grad_scores)
                # Clip gradient norm to stabilize REINFORCE
                gnorm = float(np.sqrt(np.sum(gU ** 2) + np.sum(gV ** 2)))
                ep_gnorms.append(gnorm)
                scale = min(1.0, 2.0 / max(gnorm, 1e-8))
                self.U += lr * (scale * gU - 1e-3 * self.U)
                self.V += lr * (scale * gV - 1e-3 * self.V)
            history_grad_norms.append(float(np.mean(ep_gnorms)))

        return {
            "n_beam_generations": n_generations,
            "total_pairs": total_pairs,
            "nonzero_diff_pairs": nonzero_diff_pairs,
            "nonzero_diff_rate": nonzero_diff_pairs / max(total_pairs, 1),
            "mean_grad_norm_by_epoch": history_grad_norms,
        }

    def retrieve(
        self,
        query: VideoQuery,
        ds: Datastore,
        world: MultiScaleCaptionWorld,
        k: int = 5,
        prefilter_m: int = 128,
    ) -> np.ndarray:
        raw = ds.embeddings @ query.q_global
        m = min(prefilter_m, ds.size)
        cand = np.argpartition(raw, -m)[-m:]
        embs = ds.embeddings[cand]
        attn = world.patch_cross_attention(query, embs)
        scores, _, _ = self.score_and_vjp(query, embs, attn)
        top_loc = np.argsort(scores)[::-1][:k]
        return cand[top_loc]
