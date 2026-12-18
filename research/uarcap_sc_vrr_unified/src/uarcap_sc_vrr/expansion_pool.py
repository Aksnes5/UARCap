"""Real Nested-Corpus Expansion-Competition Candidate Pool Builder (`10K ⊂ 100K ⊂ 500K ⊂ 1.09M`).

Bridges V4.2's core data-centric discovery into `SC-VRR + EC-MULD`:
  - Bound strictly to V4.2 `S3a` PDQ256+SHA256 media-isolated nested active-row chains (`C_S ⊂ C_L`).
  - For each query video `v`, constructs the expansion-competition candidate pool `P(v)` in bounded
    chunks over `E_source [1,091,712, 512]`:
      1. Small-corpus incumbents:      Top-M_S(C_S)
      2. Real large-corpus newcomers:  Top-M_L(C_L) \\ Top-M_S(C_S)
      3. Deep patch-discovered facts:  Top-M_P(max_p <I_p, e_i>) over C_L
  - Strictly validates nested inclusion (`C_S ⊂ C_L`) and zero query-source leakage!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .xclip_features import CorpusHubnessStats, MultiAspectVisualQuery


@dataclass
class ExpansionCompetitionPool:
    video_id: str
    source_id: str
    global_rows: list[int]  # Deduplicated ordered global row IDs into E_source
    local_in_large: list[int]  # Matching indices inside `large_hubness.active_row_indices`
    captions: list[str]
    origin_tags: list[str]  # "small_incumbent" | "expansion_newcomer" | "patch_deep"
    n_small_incumbents: int
    n_expansion_newcomers: int
    n_patch_deep: int


def build_nested_compliant_scale_rows(
    compliant_full_rows: np.ndarray,
    *,
    chain_seed: int = 42,
    tier_sizes: Sequence[tuple[str, int]] = (("10k", 10_000), ("100k", 100_000), ("500k", 500_000)),
) -> dict[str, np.ndarray]:
    """Deterministically build strictly nested media-isolated scale subsets `10k ⊂ 100k ⊂ 500k ⊂ full_isolated`."""
    full_sorted = np.sort(np.unique(np.asarray(compliant_full_rows, dtype=np.int64)))
    rng = np.random.default_rng(int(chain_seed))
    perm = rng.permutation(full_sorted)

    out: dict[str, np.ndarray] = {}
    prev_set: set[int] = set()
    for name, sz in tier_sizes:
        n_take = min(int(sz), len(perm))
        sub = np.sort(perm[:n_take])
        cur_set = set(sub.tolist())
        assert prev_set.issubset(cur_set), f"Nested chain invariant violated at tier {name}!"
        out[str(name)] = sub
        prev_set = cur_set

    assert prev_set.issubset(set(full_sorted.tolist()))
    out["full_isolated"] = full_sorted
    return out


class ExpansionCompetitionPoolBuilder:
    """Bounded-memory nested-corpus expansion-competition pool builder."""

    def __init__(
        self,
        *,
        m_small: int = 24,
        m_large: int = 48,
        m_patch: int = 24,
        max_pool_size: int = 96,
        chunk_size: int = 65536,
        device: str = "cpu",
    ) -> None:
        self.m_small = max(1, int(m_small))
        self.m_large = max(1, int(m_large))
        self.m_patch = max(0, int(m_patch))
        self.max_pool_size = max(8, int(max_pool_size))
        self.chunk_size = max(256, int(chunk_size))
        self.device = torch.device(device)

    @torch.no_grad()
    def build_pool_for_query(
        self,
        query: MultiAspectVisualQuery,
        E_source: np.ndarray,  # [N_total, D] FP16/FP32 memmap
        *,
        small_active_rows: np.ndarray,
        large_hubness: CorpusHubnessStats,
        caption_lookup_fn: Callable[[int], str],
        clip_source_lookup_fn: Callable[[int], str] | None = None,
    ) -> ExpansionCompetitionPool:
        """Build nested expansion-competition pool strictly excluding query's own source_id."""
        large_act = large_hubness.active_row_indices
        small_set = set(int(r) for r in np.asarray(small_active_rows, dtype=np.int64).tolist())
        large_row_to_loc = {int(r): i for i, r in enumerate(large_act.tolist())}

        # Verify nested inclusion C_S ⊂ C_L
        if not small_set.issubset(large_row_to_loc.keys()):
            raise ValueError("NESTED_CHAIN_VIOLATION: small_active_rows is not a subset of large_hubness.active_row_indices.")

        q_u = F.normalize(query.q_global.to(device=self.device, dtype=torch.float32), dim=-1)
        I_u = F.normalize(query.I_patches.to(device=self.device, dtype=torch.float32), dim=-1)
        q_src = str(query.source_id).strip()

        def _merge_top(cur_vals: torch.Tensor, cur_rows: torch.Tensor, new_vals: torch.Tensor, new_rows: torch.Tensor, k_keep: int):
            if new_vals.numel() == 0:
                return cur_vals, cur_rows
            c_k = min(k_keep, int(new_vals.numel()))
            tv, ti = torch.topk(new_vals, k=c_k)
            av = torch.cat([cur_vals, tv])
            ar = torch.cat([cur_rows, new_rows[ti]])
            fv, fi = torch.topk(av, k=min(k_keep, int(av.numel())))
            return fv, ar[fi]

        s_vals = torch.empty((0,), dtype=torch.float32, device=self.device)
        s_rows = torch.empty((0,), dtype=torch.long, device=self.device)
        l_vals = torch.empty((0,), dtype=torch.float32, device=self.device)
        l_rows = torch.empty((0,), dtype=torch.long, device=self.device)
        p_vals = torch.empty((0,), dtype=torch.float32, device=self.device)
        p_rows = torch.empty((0,), dtype=torch.long, device=self.device)

        N_act = int(len(large_act))
        for st in range(0, N_act, self.chunk_size):
            ed = min(N_act, st + self.chunk_size)
            rows_np = large_act[st:ed]
            if clip_source_lookup_fn is not None:
                valid_mask_np = np.array([str(clip_source_lookup_fn(int(r))).strip() != q_src for r in rows_np], dtype=bool)
            else:
                valid_mask_np = np.ones((ed - st,), dtype=bool)
            if not bool(valid_mask_np.any()):
                continue
            rows_v = rows_np[valid_mask_np]
            ec = F.normalize(torch.as_tensor(np.asarray(E_source[rows_v], dtype=np.float32), device=self.device), dim=-1)
            r_t = torch.as_tensor(rows_v, dtype=torch.long, device=self.device)
            g_sim = torch.matmul(ec, q_u)

            # Large top-M_L
            l_vals, l_rows = _merge_top(l_vals, l_rows, g_sim, r_t, self.m_large)

            # Small top-M_S (strictly inside small_set)
            in_small = np.array([int(r) in small_set for r in rows_v], dtype=bool)
            if bool(in_small.any()):
                in_s_t = torch.as_tensor(in_small, dtype=torch.bool, device=self.device)
                s_vals, s_rows = _merge_top(s_vals, s_rows, g_sim[in_s_t], r_t[in_s_t], self.m_small)

            # Deep patch-max discovery top-M_P
            if self.m_patch > 0:
                p_max = torch.matmul(ec, I_u.T).max(dim=1).values
                p_vals, p_rows = _merge_top(p_vals, p_rows, p_max, r_t, self.m_patch)

        # Assemble deduplicated union preserving exact origin provenance tags
        chosen_rows: list[int] = []
        origin_tags: list[str] = []
        seen: set[int] = set()
        n_s = n_l = n_p = 0

        for r in s_rows.tolist():
            if r not in seen and len(chosen_rows) < self.max_pool_size:
                seen.add(int(r))
                chosen_rows.append(int(r))
                origin_tags.append("small_incumbent")
                n_s += 1
        for r in l_rows.tolist():
            if r not in seen and len(chosen_rows) < self.max_pool_size:
                seen.add(int(r))
                chosen_rows.append(int(r))
                origin_tags.append("expansion_newcomer")
                n_l += 1
        for r in p_rows.tolist():
            if r not in seen and len(chosen_rows) < self.max_pool_size:
                seen.add(int(r))
                chosen_rows.append(int(r))
                origin_tags.append("patch_deep")
                n_p += 1

        return ExpansionCompetitionPool(
            video_id=query.video_id,
            source_id=query.source_id,
            global_rows=chosen_rows,
            local_in_large=[large_row_to_loc[r] for r in chosen_rows],
            captions=[str(caption_lookup_fn(r)) for r in chosen_rows],
            origin_tags=origin_tags,
            n_small_incumbents=n_s,
            n_expansion_newcomers=n_l,
            n_patch_deep=n_p,
        )
