"""Controlled multi-scale video-caption datastore simulator calibrated to UARCap V3/U0/P8A.

WARNING: This module is strictly a controlled synthetic benchmark for testing algorithmic
mechanisms (hubness/distractor scaling, near-duplicate visual-aspect crowding, zero-inflated
discrete beam rewards vs. smooth multi-reference IDF-weighted likelihood, and generator-side
distractor gating). Synthetic results MUST NEVER be presented as real EVCap/GPU captioning
results on MSR-VTT or VideoUFO.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class SimulatorConfig:
    """Configuration for multi-scale datastore scaling simulation."""

    dim: int = 32
    n_patches: int = 16
    n_aspects: int = 4
    vocab_size: int = 240
    n_common_tokens: int = 40
    n_refs_per_video: int = 8
    n_train_sources: int = 90
    n_val_sources: int = 30
    n_test_sources: int = 60
    videos_per_source: int = 2
    k_select: int = 5
    beam_deadzone: float = 0.55  # calibrated to produce ~65-75% single-slot flat zeros
    ood_modifier_penalty: float = 0.65
    seed: int = 20261218


@dataclass
class VideoQuery:
    """Synthetic query video with global, patch-level, and multi-reference representations."""

    video_id: str
    source_id: str
    split: str  # "train", "val", "test"
    q_global: np.ndarray  # [D], unit norm
    patches: np.ndarray  # [P, D], unit norm rows
    patch_weights: np.ndarray  # [P], sums to 1 (true visual salience)
    aspect_concepts: np.ndarray  # [A], integer rare-entity concept IDs
    aspect_patch_map: np.ndarray  # [A, P], binary/soft mask of which patches show aspect a
    ref_tokens: List[np.ndarray]  # R reference token sequences (arrays of token ids)
    vision_base_probs: np.ndarray  # [V], base probability EVCap assigns from vision alone


@dataclass
class Datastore:
    """Scaled external caption datastore with explicit source provenance."""

    scale_name: str
    size: int
    embeddings: np.ndarray  # [N, D], unit norm rows
    concept_ids: np.ndarray  # [N], primary concept (-1 if distractor/hub)
    is_bad_hub: np.ndarray  # [N], bool: high cosine to many queries, harmful entity
    is_ood_verbose: np.ndarray  # [N], bool: carries unsupported modifier noise
    cluster_id: np.ndarray  # [N], near-duplicate cluster id
    token_ids: np.ndarray  # [N, 6], compact caption token ids
    modifier_noise_level: np.ndarray  # [N], float in [0, 1]
    source_ids: np.ndarray  # [N], string provenance for strict source isolation


def _l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


class MultiScaleCaptionWorld:
    """Multi-scale video captioning benchmark with controlled datastore expansion.

    Models four empirical failure modes observed in UARCap V3/U0/P8A:
      1. Rare-entity ceiling grows with corpus scale N (larger N covers more concepts).
      2. Bad-hub confounding distractors proliferate with N (high static cosine similarity,
         negative downstream captioning utility — mirroring U0 cross_db r = -0.153).
      3. Near-duplicate aspect crowding grows with N (top-k collapses onto 1 dominant aspect,
         mirroring P8A FULL +1.20/+1.53 low-vs-high redundancy spread vs 10K +0.15/-0.31).
      4. Out-of-domain modifier noise degrades a frozen generator unless gated or filtered.
    """

    def __init__(self, cfg: SimulatorConfig = SimulatorConfig()) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

        # Concept prototypes in R^D: first n_common_tokens are generic syntax/common words;
        # remaining (vocab_size - n_common_tokens) are rare visually-grounded entities/actions.
        self.n_rare = cfg.vocab_size - cfg.n_common_tokens
        self.concept_vecs = _l2_normalize(
            self.rng.normal(0.0, 1.0, size=(self.n_rare, cfg.dim)), axis=-1
        )
        # Hub directions: small subspace of "generic/popular" high-norm-overlap confounders
        self.n_hub_dirs = 6
        self.hub_dirs = _l2_normalize(
            self.rng.normal(0.0, 1.0, size=(self.n_hub_dirs, cfg.dim)), axis=-1
        )

        # Frozen training-corpus IDF weights (Zipfian: common tokens low IDF, rare tokens high IDF)
        idf = np.ones(cfg.vocab_size, dtype=np.float64)
        idf[: cfg.n_common_tokens] = self.rng.uniform(0.25, 0.70, size=cfg.n_common_tokens)
        idf[cfg.n_common_tokens :] = self.rng.uniform(2.5, 5.5, size=self.n_rare)
        self.token_idf = idf

        # Build strictly source-isolated splits
        self.queries: Dict[str, List[VideoQuery]] = {"train": [], "val": [], "test": []}
        self._build_queries()

    def _build_queries(self) -> None:
        cfg = self.cfg
        split_specs = [
            ("train", cfg.n_train_sources),
            ("val", cfg.n_val_sources),
            ("test", cfg.n_test_sources),
        ]
        vid_counter = 0
        src_counter = 0
        for split, n_src in split_specs:
            for _ in range(n_src):
                src_id = f"{split}_src_{src_counter:04d}"
                src_counter += 1
                # Source shares a base visual theme so videos in same source are correlated
                base_concepts = self.rng.choice(self.n_rare, size=cfg.n_aspects, replace=False)
                for local_idx in range(cfg.videos_per_source):
                    vid_id = f"vid_{vid_counter:05d}"
                    vid_counter += 1
                    concepts = base_concepts.copy()
                    if local_idx > 0:
                        # Swap 1 aspect within same source for intra-source variation
                        swap_pos = int(self.rng.integers(0, cfg.n_aspects))
                        candidates = [c for c in range(self.n_rare) if c not in concepts]
                        concepts[swap_pos] = int(self.rng.choice(candidates))

                    # Assign patches to aspects (aspect 0 is dominant visually, aspects 1..3 secondary)
                    aspect_patch_map = np.zeros((cfg.n_aspects, cfg.n_patches), dtype=np.float64)
                    # Aspect 0 gets 7 patches, aspect 1 gets 4, aspect 2 gets 3, aspect 3 gets 2
                    counts = [7, 4, 3, 2] if cfg.n_patches == 16 else self._split_counts(cfg.n_patches, cfg.n_aspects)
                    cursor = 0
                    patches = np.zeros((cfg.n_patches, cfg.dim), dtype=np.float64)
                    for a_idx, cnt in enumerate(counts):
                        c_vec = self.concept_vecs[concepts[a_idx]]
                        for _p in range(cnt):
                            aspect_patch_map[a_idx, cursor] = 1.0
                            # Dominant aspect has stronger hub overlap; secondary aspects cleaner
                            hub_mix = 0.22 * self.hub_dirs[concepts[a_idx] % self.n_hub_dirs] if a_idx == 0 else 0.05 * self.hub_dirs[concepts[a_idx] % self.n_hub_dirs]
                            noise = self.rng.normal(0.0, 0.16, size=cfg.dim)
                            patches[cursor] = c_vec + hub_mix + noise
                            cursor += 1
                    patches = _l2_normalize(patches, axis=-1)

                    # True salience weights across aspects (more balanced than raw patch count!)
                    patch_weights = np.zeros(cfg.n_patches, dtype=np.float64)
                    aspect_true_w = np.array([0.34, 0.26, 0.22, 0.18], dtype=np.float64)[: cfg.n_aspects]
                    aspect_true_w /= aspect_true_w.sum()
                    for a_idx in range(cfg.n_aspects):
                        mask = aspect_patch_map[a_idx] > 0.5
                        patch_weights[mask] = aspect_true_w[a_idx] / max(mask.sum(), 1)

                    # Global query q_global over-weights dominant patches + slight hub drift
                    # (models why single-vector global X-CLIP collapses onto dominant aspect!)
                    q_raw = patches.mean(axis=0) + 0.35 * self.concept_vecs[concepts[0]] + 0.18 * self.hub_dirs[concepts[0] % self.n_hub_dirs]
                    q_global = _l2_normalize(q_raw, axis=-1)

                    # Generate R official references combining common syntax + true rare concepts
                    refs: List[np.ndarray] = []
                    for _r in range(cfg.n_refs_per_video):
                        common = self.rng.choice(cfg.n_common_tokens, size=5, replace=False)
                        # Each reference mentions aspect 0 + 2 of the remaining 3 aspects
                        other_chosen = self.rng.choice(concepts[1:], size=min(2, len(concepts) - 1), replace=False)
                        rare_toks = cfg.n_common_tokens + np.concatenate([[concepts[0]], other_chosen])
                        refs.append(np.concatenate([common, rare_toks]).astype(np.int64))

                    # Frozen vision-only baseline probs: easy on common words & dominant aspect 0,
                    # weak on fine-grained rare aspects 1..3 (so datastore retrieval truly helps!)
                    v_probs = np.full(cfg.vocab_size, 0.002, dtype=np.float64)
                    v_probs[: cfg.n_common_tokens] = 0.32
                    v_probs[cfg.n_common_tokens + concepts[0]] = 0.42
                    for a_idx in range(1, cfg.n_aspects):
                        v_probs[cfg.n_common_tokens + concepts[a_idx]] = 0.08 + 0.03 * (cfg.n_aspects - a_idx)

                    self.queries[split].append(
                        VideoQuery(
                            video_id=vid_id,
                            source_id=src_id,
                            split=split,
                            q_global=q_global,
                            patches=patches,
                            patch_weights=patch_weights,
                            aspect_concepts=concepts,
                            aspect_patch_map=aspect_patch_map,
                            ref_tokens=refs,
                            vision_base_probs=v_probs,
                        )
                    )

    @staticmethod
    def _split_counts(total: int, parts: int) -> List[int]:
        base = total // parts
        rem = total % parts
        return [base + (1 if i < rem else 0) for i in range(parts)]

    def build_nested_datastore_chain(
        self,
        scales: Sequence[Tuple[str, int]] = (("small_1k", 1000), ("med_5k", 5000), ("large_20k", 20000)),
        seed_offset: int = 101,
    ) -> Dict[str, Datastore]:
        """Build strictly nested datastores D_small ⊂ D_med ⊂ D_large with realistic scaling physics.

        Key scaling properties:
          - Small corpus covers ~55% of rare concepts with low duplicate density & few bad hubs.
          - Medium corpus expands coverage to ~82%, adds near-duplicate clusters & bad hubs.
          - Large corpus covers ~98% of rare concepts (HIGHEST oracle ceiling!), while also
            accumulating dense near-duplicate clusters, OOD verbose modifiers, and bad hubs
            that hijack naive top-k cosine similarity!
        """
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed + seed_offset)
        max_n = max(sz for _, sz in scales)

        # Reserve strict concept tiers so larger scales unlock genuinely new rare entities
        perm_concepts = rng.permutation(self.n_rare)
        tier1 = perm_concepts[: int(0.55 * self.n_rare)]
        tier2 = perm_concepts[: int(0.82 * self.n_rare)]
        tier3 = perm_concepts  # 100%

        embeddings = np.zeros((max_n, cfg.dim), dtype=np.float64)
        concept_ids = np.full(max_n, -1, dtype=np.int64)
        is_bad_hub = np.zeros(max_n, dtype=bool)
        is_ood_verbose = np.zeros(max_n, dtype=bool)
        cluster_id = np.zeros(max_n, dtype=np.int64)
        token_ids = np.zeros((max_n, 6), dtype=np.int64)
        modifier_noise = np.zeros(max_n, dtype=np.float64)
        source_ids = np.empty(max_n, dtype=object)

        s0 = scales[0][1]
        s1 = scales[1][1] if len(scales) > 1 else max_n

        for idx in range(max_n):
            source_ids[idx] = f"corpus_src_{idx // 5:06d}"
            if idx < s0:
                # Small in-domain-like corpus (analogous to 10K MSR-VTT)
                hub_prob = 0.03
                ood_prob = 0.08
                dup_prob = 0.15
                active_concepts = tier1
            elif idx < s1:
                # Medium expanded corpus (analogous to 100K VideoUFO)
                hub_prob = 0.12
                ood_prob = 0.45
                dup_prob = 0.42
                active_concepts = tier2
            else:
                # Large expanded corpus (analogous to 1M VideoUFO): unlocks all rare concepts,
                # but dense with near-duplicates, OOD modifiers, and confounding bad hubs!
                hub_prob = 0.22
                ood_prob = 0.72
                dup_prob = 0.60
                active_concepts = tier3

            u = rng.random()
            if u < hub_prob:
                # Confounding bad hub: aligns strongly with hub_dir + a decoy concept
                # so its static cosine to many queries is dangerously HIGH, yet it introduces
                # a WRONG entity + noisy modifiers!
                is_bad_hub[idx] = True
                h_idx = int(rng.integers(0, self.n_hub_dirs))
                decoy_c = int(rng.choice(active_concepts))
                # Pull strongly toward hub_dir and slightly toward decoy
                vec = 0.78 * self.hub_dirs[h_idx] + 0.55 * self.concept_vecs[decoy_c] + rng.normal(0.0, 0.14, size=cfg.dim)
                embeddings[idx] = _l2_normalize(vec)
                concept_ids[idx] = -1  # confounding entity (not matching query's true concept reliably)
                is_ood_verbose[idx] = True
                modifier_noise[idx] = float(rng.uniform(0.55, 1.0))
                cluster_id[idx] = 100000 + h_idx * 50 + int(rng.integers(0, 8))
                common = rng.choice(cfg.n_common_tokens, size=4, replace=False)
                wrong_rare = cfg.n_common_tokens + rng.choice(self.n_rare, size=2, replace=False)
                token_ids[idx] = np.concatenate([common, wrong_rare])
            else:
                # Genuine visual-concept caption
                if rng.random() < dup_prob:
                    # Near-duplicate cluster around a popular subset of concepts (crowds top-k!)
                    c_id = int(active_concepts[int(rng.integers(0, max(1, len(active_concepts) // 3)))])
                    cluster_id[idx] = c_id
                    sigma = 0.08
                    hub_leak = 0.18 * self.hub_dirs[c_id % self.n_hub_dirs]
                else:
                    # Clean rare/diverse concept entry (can sit slightly deeper in raw cosine!)
                    c_id = int(rng.choice(active_concepts))
                    cluster_id[idx] = 50000 + idx
                    sigma = 0.15
                    hub_leak = 0.02 * self.hub_dirs[c_id % self.n_hub_dirs]

                vec = self.concept_vecs[c_id] + hub_leak + rng.normal(0.0, sigma, size=cfg.dim)
                embeddings[idx] = _l2_normalize(vec)
                concept_ids[idx] = c_id
                ood = bool(rng.random() < ood_prob)
                is_ood_verbose[idx] = ood
                modifier_noise[idx] = float(rng.uniform(0.25, 0.70) if ood else rng.uniform(0.0, 0.12))
                common = rng.choice(cfg.n_common_tokens, size=4, replace=False)
                decoy_second = int(rng.choice(self.n_rare)) if ood else c_id
                token_ids[idx] = np.concatenate([common, [cfg.n_common_tokens + c_id, cfg.n_common_tokens + decoy_second]])

        chain: Dict[str, Datastore] = {}
        for name, sz in scales:
            chain[name] = Datastore(
                scale_name=name,
                size=sz,
                embeddings=embeddings[:sz].copy(),
                concept_ids=concept_ids[:sz].copy(),
                is_bad_hub=is_bad_hub[:sz].copy(),
                is_ood_verbose=is_ood_verbose[:sz].copy(),
                cluster_id=cluster_id[:sz].copy(),
                token_ids=token_ids[:sz].copy(),
                modifier_noise_level=modifier_noise[:sz].copy(),
                source_ids=source_ids[:sz].copy(),
            )
        return chain

    def patch_cross_attention(self, query: VideoQuery, cand_embeddings: np.ndarray) -> np.ndarray:
        """Simulate X-CLIP prompts_generator cross-attention map a_i in Delta^{P-1}.

        Returns [M, P] softmax attention weights from candidate captions over visual patches.
        """
        # Dot product [M, D] @ [D, P] -> [M, P]
        logits = (cand_embeddings @ query.patches.T) * 6.0
        logits = logits - logits.max(axis=-1, keepdims=True)
        ex = np.exp(logits)
        return ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)

    def xclip_conditioned_score(self, query: VideoQuery, cand_embeddings: np.ndarray) -> np.ndarray:
        """Simulate frozen X-CLIP conditioned scoring s_0(v, i) = q_v^T norm(e_i + alpha * P(e_i, I_v))."""
        attn = self.patch_cross_attention(query, cand_embeddings)  # [M, P]
        visual_ctx = attn @ query.patches  # [M, D]
        cond = _l2_normalize(cand_embeddings + 0.15 * visual_ctx, axis=-1)
        return cond @ query.q_global

    def evaluate_evidence_set(
        self,
        query: VideoQuery,
        ds: Datastore,
        selected_indices: Sequence[int],
        gate_attenuation: Optional[np.ndarray] = None,
        rng_noise: Optional[np.random.Generator] = None,
    ) -> Dict[str, float]:
        """Evaluate a selected set S under three realistic generator metrics:
          1. u_idf: Smooth multi-reference IDF-weighted contrastive log-likelihood gain (CIDEr-aligned).
          2. u_nll: Vanilla uniform-token multi-reference contrastive log-likelihood gain (REPLUG/OptiSet).
          3. cider_beam: Discrete 5-beam captioning CIDEr (with realistic deadzone plateau & OOD penalty!).

        Parameters
        ----------
        gate_attenuation : Optional[np.ndarray]
            Array of shape [len(selected_indices)] in [0, 1] representing VV-ABG visual-verification
            gate survival (1.0 = unattenuated frozen EVCap; <1.0 = unsupported noise attenuated).
        """
        sel = np.asarray(selected_indices, dtype=np.int64)
        k = len(sel)
        if k == 0:
            return {"u_idf": 0.0, "u_nll": 0.0, "cider_beam": 66.92, "aspect_coverage": 0.0, "noise_load": 0.0}

        if gate_attenuation is None:
            gate_signal = np.ones(k, dtype=np.float64)
            gate_noise = np.ones(k, dtype=np.float64)
        else:
            # gate_attenuation is a 2D array [k, 2] -> (signal_keep, noise_keep), or 1D [k]
            ga = np.asarray(gate_attenuation, dtype=np.float64)
            if ga.ndim == 2:
                gate_signal = ga[:, 0]
                gate_noise = ga[:, 1]
            else:
                gate_signal = ga
                gate_noise = ga

        # Compute how well S covers each of the query's true visual aspects (concave diminishing returns!)
        c_ids = ds.concept_ids[sel]
        bad_hubs = ds.is_bad_hub[sel]
        noise_lvl = ds.modifier_noise_level[sel]

        # Track per-token log-probability boost over vision_base_probs
        # Matching a rare concept boosts that concept's log-prob with diminishing returns for duplicates
        token_logp_gain = np.zeros(self.cfg.vocab_size, dtype=np.float64)

        # Common tokens get a slight domain-style boost from in-domain (non-OOD) captions,
        # and slight style penalty from OOD verbose captions (causes uniform NLL to prefer in-domain clichés!)
        in_domain_frac = float(np.mean(~ds.is_ood_verbose[sel]))
        token_logp_gain[: self.cfg.n_common_tokens] = 0.22 * (in_domain_frac - 0.35)

        aspect_covered_hits = np.zeros(self.cfg.n_aspects, dtype=np.float64)
        for slot_i in range(k):
            cid = int(c_ids[slot_i])
            if cid >= 0:
                matches = np.where(query.aspect_concepts == cid)[0]
                if len(matches) > 0:
                    a_idx = int(matches[0])
                    # Signal survives via gate_signal[slot_i]
                    aspect_covered_hits[a_idx] += gate_signal[slot_i]

        # Concave diminishing returns: 1st caption covering aspect a gives big gain,
        # 2nd/3rd duplicate gives almost zero incremental gain (matches P8A!).
        effective_aspect_cov = 1.0 - np.exp(-1.55 * aspect_covered_hits)
        for a_idx in range(self.cfg.n_aspects):
            tok = self.cfg.n_common_tokens + int(query.aspect_concepts[a_idx])
            # Secondary aspects have much lower vision_base_probs -> huge marginal retrieval lift!
            lift_scale = 0.95 if a_idx == 0 else 1.85
            token_logp_gain[tok] += lift_scale * effective_aspect_cov[a_idx]

        # Confounding bad hubs & OOD modifier noise actively SUPPRESS true rare tokens
        # (because frozen EVCap copies hallucinated entities like "robotic arm in a laboratory"!)
        hub_damage = float(np.sum(bad_hubs.astype(np.float64) * gate_noise))
        mod_damage = float(np.sum(noise_lvl * gate_noise)) / max(k, 1)
        # Near-duplicate penalty when multiple items belong to the same cluster (attention dilution)
        unique_clusters = len(set(int(x) for x in ds.cluster_id[sel]))
        redundancy_frac = 1.0 - (unique_clusters / max(k, 1))

        rare_damage = 0.52 * hub_damage + self.cfg.ood_modifier_penalty * mod_damage + 0.35 * redundancy_frac
        for a_idx in range(self.cfg.n_aspects):
            tok = self.cfg.n_common_tokens + int(query.aspect_concepts[a_idx])
            token_logp_gain[tok] -= rare_damage

        # Compute exact multi-reference U_IDF and vanilla U_NLL over all R official references
        u_idf_list = []
        u_nll_list = []
        for ref in query.ref_tokens:
            gains = token_logp_gain[ref]
            w = self.token_idf[ref]
            u_idf_list.append(float(np.sum(w * gains) / np.sum(w)))
            u_nll_list.append(float(np.mean(gains)))
        u_idf = float(np.mean(u_idf_list))
        u_nll = float(np.mean(u_nll_list))

        # Discrete 5-beam captioning CIDEr:
        #   - Heavily rewards rare visual aspects actually copied into the 1-best beam caption
        #   - Penalizes bad hubs & OOD modifier copying (unless gated by VV-ABG!)
        #   - Exhibits realistic discrete quantization / deadzone (so small single-slot tweaks
        #     often leave the 5-beam caption unchanged -> ~65-75% zero-inflation!)
        continuous_quality = (
            66.92
            + 7.8 * float(np.dot(np.array([0.22, 0.30, 0.26, 0.22])[: self.cfg.n_aspects], effective_aspect_cov))
            - 2.45 * hub_damage
            - 3.10 * mod_damage
            - 1.45 * redundancy_frac
        )
        # Discrete beam quantization grid (creates piecewise-constant plateaus like real 5-beam!)
        step = self.cfg.beam_deadzone
        quantized = round(continuous_quality / step) * step
        if rng_noise is not None:
            # Small split-half reference evaluation jitter
            quantized += float(rng_noise.normal(0.0, 0.15))

        return {
            "u_idf": u_idf,
            "u_nll": u_nll,
            "cider_beam": float(quantized),
            "cider_continuous": float(continuous_quality),
            "aspect_coverage": float(np.mean(effective_aspect_cov)),
            "noise_load": float(hub_damage + mod_damage),
            "redundancy_frac": float(redundancy_frac),
        }

    def single_candidate_token_gains(
        self,
        query: VideoQuery,
        ds: Datastore,
        cand_indices: Sequence[int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute individual U_IDF and U_NLL for each candidate c_i in cand_indices."""
        u_idf = np.zeros(len(cand_indices), dtype=np.float64)
        u_nll = np.zeros(len(cand_indices), dtype=np.float64)
        for i, idx in enumerate(cand_indices):
            res = self.evaluate_evidence_set(query, ds, [int(idx)])
            u_idf[i] = res["u_idf"]
            u_nll[i] = res["u_nll"]
        return u_idf, u_nll
