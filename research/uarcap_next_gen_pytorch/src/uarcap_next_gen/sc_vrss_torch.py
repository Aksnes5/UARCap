"""Production PyTorch Million-Scale Chunked SC-VRSS (with First-Class Component Ablations).

Key production guarantees:
  1. ZERO giant [N, N] or [N, B] in-memory similarity matrices:
     - `ChunkedCorpusScaleCalibrator` streams `E` (memmap FP16 [1,091,712, 512]) in fixed chunks
       (e.g., 16,384 rows -> ~32-64 MB peak), normalizing on-the-fly in FP32 without duplicating E!
     - `MultiAspectQueryAdapterTorch.retrieve_chunked_million_scale` streams `E` in fixed chunks
       maintaining running `torch.topk` buffers per visual-aspect head!
  2. Real X-CLIP `prompts_generator` integration (`XCLIPStage2Conditioner`):
     - Runs exact 2-layer `VideoSpecificPrompt` ONLY on the M=128..512 Stage-1 candidates,
       returning exact conditioned scores `s0 [M]`, conditioned vectors `z [M, 512]`, AND exact
       last-layer head-averaged cross-attention patch map `a [M, 196]`.
  3. First-class modular ablation toggles (`SCVRSSAblationConfig`):
     - Directly addresses the local simulation finding where `w_cov -> 0` by supporting all 7
       named ablation arms (`orig_xclip`, `ablation_hubness_only`, `ablation_multiaspect_only`,
       `ablation_multiaspect_hubness`, `ablation_no_patch_cov`, `ablation_patch_cov_only`,
       `sc_vrss_full`) so ineffective components are empirically exposed and pruned!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .protocol_lock import atomic_write_json, sha256_json


@dataclass(frozen=True)
class SCVRSSAblationConfig:
    """Explicit component switches preventing packaging unverified components as innovation."""

    arm_name: str
    use_multiaspect: bool = True
    use_hubness: bool = True
    use_density: bool = True
    use_pairwise_redundancy: bool = True
    use_patch_coverage: bool = True


ABLATION_PRESETS: dict[str, SCVRSSAblationConfig] = {
    "orig_xclip": SCVRSSAblationConfig(
        arm_name="orig_xclip",
        use_multiaspect=False,
        use_hubness=False,
        use_density=False,
        use_pairwise_redundancy=False,
        use_patch_coverage=False,
    ),
    "ablation_hubness_only": SCVRSSAblationConfig(
        arm_name="ablation_hubness_only",
        use_multiaspect=False,
        use_hubness=True,
        use_density=False,
        use_pairwise_redundancy=False,
        use_patch_coverage=False,
    ),
    "ablation_multiaspect_only": SCVRSSAblationConfig(
        arm_name="ablation_multiaspect_only",
        use_multiaspect=True,
        use_hubness=False,
        use_density=False,
        use_pairwise_redundancy=False,
        use_patch_coverage=False,
    ),
    "ablation_multiaspect_hubness": SCVRSSAblationConfig(
        arm_name="ablation_multiaspect_hubness",
        use_multiaspect=True,
        use_hubness=True,
        use_density=True,
        use_pairwise_redundancy=False,
        use_patch_coverage=False,
    ),
    "ablation_no_patch_cov": SCVRSSAblationConfig(
        arm_name="ablation_no_patch_cov",
        use_multiaspect=True,
        use_hubness=True,
        use_density=True,
        use_pairwise_redundancy=True,
        use_patch_coverage=False,
    ),
    "ablation_patch_cov_only": SCVRSSAblationConfig(
        arm_name="ablation_patch_cov_only",
        use_multiaspect=True,
        use_hubness=True,
        use_density=True,
        use_pairwise_redundancy=False,
        use_patch_coverage=True,
    ),
    "sc_vrss_full": SCVRSSAblationConfig(
        arm_name="sc_vrss_full",
        use_multiaspect=True,
        use_hubness=True,
        use_density=True,
        use_pairwise_redundancy=True,
        use_patch_coverage=True,
    ),
}


def get_ablation_config(arm_name: str) -> SCVRSSAblationConfig:
    if arm_name not in ABLATION_PRESETS:
        raise KeyError(f"Unknown SC-VRSS ablation arm {arm_name!r}; valid: {sorted(ABLATION_PRESETS)}")
    return ABLATION_PRESETS[arm_name]


@dataclass
class ScaleStatsBundle:
    """Compact FP32 corpus-scale hubness and density statistics (~8.7 MB for 1.09M entries)."""

    hubness_z: np.ndarray  # [N_active] float32
    density_z: np.ndarray  # [N_active] float32
    raw_hubness: np.ndarray  # [N_active] float32
    raw_density: np.ndarray  # [N_active] float32
    active_row_indices: np.ndarray  # [N_active] int64 indices into raw E
    metadata: dict[str, Any]

    def save(self, out_dir: str | Path, prefix: str = "scale_stats") -> dict[str, str]:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        npz_path = d / f"{prefix}.npz"
        meta_path = d / f"{prefix}_meta.json"
        np.savez(
            npz_path,
            hubness_z=self.hubness_z.astype(np.float32),
            density_z=self.density_z.astype(np.float32),
            raw_hubness=self.raw_hubness.astype(np.float32),
            raw_density=self.raw_density.astype(np.float32),
            active_row_indices=self.active_row_indices.astype(np.int64),
        )
        atomic_write_json(meta_path, self.metadata)
        return {"npz": str(npz_path), "meta": str(meta_path)}

    @classmethod
    def load(cls, out_dir: str | Path, prefix: str = "scale_stats") -> "ScaleStatsBundle":
        d = Path(out_dir)
        data = np.load(d / f"{prefix}.npz")
        meta = json.loads((d / f"{prefix}_meta.json").read_text(encoding="utf-8"))
        return cls(
            hubness_z=data["hubness_z"],
            density_z=data["density_z"],
            raw_hubness=data["raw_hubness"],
            raw_density=data["raw_density"],
            active_row_indices=data["active_row_indices"],
            metadata=meta,
        )


import json  # noqa: E402


class ChunkedCorpusScaleCalibrator:
    """Chunk-streamed offline hubness & local density calibrator for million-scale static E.

    NEVER allocates an [N, N] or [N, |Q_bank|] matrix in RAM or VRAM. Peak working memory
    is strictly O(chunk_size * max(|Q_bank|, n_anchors)) (~32-128 MiB even at N = 1,091,712).
    """

    def __init__(
        self,
        *,
        k_hub: int = 10,
        k_dens: int = 16,
        n_anchors: int = 4096,
        chunk_size: int = 16384,
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        self.k_hub = int(k_hub)
        self.k_dens = int(k_dens)
        self.n_anchors = int(n_anchors)
        self.chunk_size = int(chunk_size)
        self.device = torch.device(device)
        self.seed = int(seed)

    @torch.no_grad()
    def compute(
        self,
        E_source: np.ndarray | torch.Tensor,  # [N_full, D] raw unnormalized FP16/FP32 (can be np.memmap!)
        ref_query_bank: np.ndarray | torch.Tensor,  # [B_q, D] strictly compliant training queries
        *,
        active_row_indices: np.ndarray | None = None,
    ) -> ScaleStatsBundle:
        n_full = int(E_source.shape[0])
        if active_row_indices is None:
            active_rows = np.arange(n_full, dtype=np.int64)
        else:
            active_rows = np.asarray(active_row_indices, dtype=np.int64)
        n_act = int(len(active_rows))

        Q_t = torch.as_tensor(np.asarray(ref_query_bank, dtype=np.float32), device=self.device)
        Q_t = F.normalize(Q_t, p=2, dim=-1)  # [B_q, D]
        kh = min(self.k_hub, int(Q_t.shape[0]))

        # Deterministic anchor subset drawn strictly from active_rows
        rng = np.random.default_rng(self.seed)
        b_anc = min(self.n_anchors, n_act)
        anc_local = rng.choice(n_act, size=b_anc, replace=False)
        anc_global = active_rows[anc_local]
        A_raw = np.asarray(E_source[anc_global], dtype=np.float32)
        A_t = F.normalize(torch.as_tensor(A_raw, device=self.device), p=2, dim=-1)  # [B_anc, D]
        kd = min(self.k_dens, max(1, b_anc - 1))

        raw_hub = np.empty(n_act, dtype=np.float32)
        raw_den = np.empty(n_act, dtype=np.float32)

        for st in range(0, n_act, self.chunk_size):
            ed = min(n_act, st + self.chunk_size)
            row_ids = active_rows[st:ed]
            blk_np = np.asarray(E_source[row_ids], dtype=np.float32)
            blk = F.normalize(torch.as_tensor(blk_np, device=self.device), p=2, dim=-1)  # [C, D]

            # 1. Cross-modal hubness: [C, B_q]
            sim_q = torch.matmul(blk, Q_t.transpose(0, 1))
            top_q = torch.topk(sim_q, k=kh, dim=1, largest=True, sorted=False).values
            raw_hub[st:ed] = top_q.mean(dim=1).cpu().numpy()

            # 2. Local corpus density: [C, B_anc]
            sim_a = torch.matmul(blk, A_t.transpose(0, 1))
            # Drop top-1 to avoid self-match = 1.0 when chunk row is in anchor bank
            k_pull = min(kd + 1, b_anc)
            top_a = torch.topk(sim_a, k=k_pull, dim=1, largest=True, sorted=True).values
            den_slice = top_a[:, 1:] if k_pull > 1 else top_a
            raw_den[st:ed] = den_slice.mean(dim=1).cpu().numpy()

        hub_std = max(float(np.std(raw_hub)), 1e-8)
        den_std = max(float(np.std(raw_den)), 1e-8)
        hub_z = ((raw_hub - float(np.mean(raw_hub))) / hub_std).astype(np.float32)
        den_z = ((raw_den - float(np.mean(raw_den))) / den_std).astype(np.float32)

        meta = {
            "n_full": n_full,
            "n_active": n_act,
            "n_ref_queries": int(Q_t.shape[0]),
            "n_anchors": b_anc,
            "k_hub": kh,
            "k_dens": kd,
            "chunk_size": self.chunk_size,
            "seed": self.seed,
            "raw_hub_mean": float(np.mean(raw_hub)),
            "raw_hub_std": hub_std,
            "raw_den_mean": float(np.mean(raw_den)),
            "raw_den_std": den_std,
            "active_rows_sha256": sha256_json([int(n_act), int(active_rows[0]), int(active_rows[-1])]) if n_act > 0 else "empty",
        }
        return ScaleStatsBundle(
            hubness_z=hub_z,
            density_z=den_z,
            raw_hubness=raw_hub,
            raw_density=raw_den,
            active_row_indices=active_rows,
            metadata=meta,
        )


class MultiAspectQueryAdapterTorch(nn.Module):
    """Stage-1 PyTorch Multi-Aspect Visual Patch Query Adapter with chunked million-scale search."""

    def __init__(self, embed_dim: int = 512, n_heads: int = 4, n_patches: int = 196, init_hub_weight: float = 0.15) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.n_heads = int(n_heads)
        self.n_patches = int(n_patches)

        self.head_queries = nn.Parameter(torch.randn(n_heads, embed_dim) * (embed_dim ** -0.5))
        # Lightweight low-rank residual projection per head (rank 16 -> only 4*2*512*16 = 65K params!)
        self.proj_down = nn.Parameter(torch.randn(n_heads, embed_dim, 16) * (embed_dim ** -0.5))
        self.proj_up = nn.Parameter(torch.zeros(n_heads, 16, embed_dim))  # zero-init -> clean patch pooling at step 0
        self.head_global_mix = nn.Parameter(torch.tensor([1.0] + [0.20] * (n_heads - 1), dtype=torch.float32))
        self.hub_weight = nn.Parameter(torch.tensor(float(init_hub_weight), dtype=torch.float32))

    def compute_aspect_queries(
        self,
        q_global: torch.Tensor,  # [D] or [1, D] (raw unnormalized X-CLIP q)
        I_patches: torch.Tensor,  # [P, D] or [1, P, D] (raw unnormalized X-CLIP I)
        *,
        use_multiaspect: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(aspect_queries [H_eff, D], patch_attn [H_eff, P])` unit-normalized."""
        q_u = F.normalize(q_global.float().reshape(1, -1), p=2, dim=-1)  # [1, D]
        if not use_multiaspect:
            P = int(I_patches.shape[-2])
            unif = torch.full((1, P), 1.0 / max(P, 1), dtype=torch.float32, device=q_u.device)
            return q_u, unif

        I_u = F.normalize(I_patches.float().reshape(-1, self.embed_dim), p=2, dim=-1)  # [P, D]
        P = int(I_u.shape[0])
        logits = torch.matmul(self.head_queries, I_u.transpose(0, 1))  # [H, P]

        # Deterministic spatial patch stratification prior (breaks head symmetry cleanly on 14x14=196 grid!)
        reg_bias = torch.zeros((self.n_heads, P), dtype=torch.float32, device=I_u.device)
        stride = max(1, P // self.n_heads)
        for h in range(self.n_heads):
            st = min(h * stride, P - 1)
            ed = P if h == self.n_heads - 1 else min((h + 1) * stride, P)
            reg_bias[h, st:ed] = 1.0
        attn = F.softmax(logits + reg_bias, dim=-1)  # [H, P]
        pooled = torch.matmul(attn, I_u)  # [H, D]
        delta = torch.einsum("hd,hdr,hrk->hk", pooled, self.proj_down, self.proj_up)
        mix = self.head_global_mix.unsqueeze(-1)  # [H, 1]
        raw_q = mix * q_u + (pooled + delta)
        aspect_q = F.normalize(raw_q, p=2, dim=-1)  # [H, D]
        return aspect_q, attn

    @torch.no_grad()
    def retrieve_chunked_million_scale(
        self,
        q_global: torch.Tensor,  # [D]
        I_patches: torch.Tensor,  # [P, D]
        E_source: np.ndarray | torch.Tensor,  # [N_full, D] raw unnormalized FP16/FP32 (can be np.memmap!)
        scale_stats: ScaleStatsBundle | None,
        *,
        pool_size: int = 128,
        chunk_size: int = 32768,
        use_multiaspect: bool = True,
        use_hubness: bool = True,
        active_row_indices: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Chunk-streamed top-M candidate pool retrieval over N=1.09M+ static embeddings.

        Memory strictly bounded by O(H * chunk_size) — NEVER builds [H, N] in RAM/VRAM!
        Returns indices into `active_rows` (local) AND `E_source` (global), plus Stage-1 scores.
        """
        dev = self.head_queries.device
        aspect_q, _ = self.compute_aspect_queries(
            q_global.to(dev), I_patches.to(dev), use_multiaspect=use_multiaspect
        )  # [H_eff, D]
        H_eff = int(aspect_q.shape[0])

        if active_row_indices is not None:
            active_rows = np.asarray(active_row_indices, dtype=np.int64)
        elif scale_stats is not None:
            active_rows = scale_stats.active_row_indices
        else:
            active_rows = np.arange(int(E_source.shape[0]), dtype=np.int64)
        n_act = int(len(active_rows))
        eff_pool = min(int(pool_size), n_act)
        per_head_k = min(n_act, max(8, (eff_pool + H_eff - 1) // H_eff + 8))
        hub_w = float(self.hub_weight.item()) if (use_hubness and scale_stats is not None) else 0.0

        # Running per-head top-k accumulators on device: [H_eff, K_running]
        run_scores: torch.Tensor | None = None
        run_local_idx: torch.Tensor | None = None

        for st in range(0, n_act, int(chunk_size)):
            ed = min(n_act, st + int(chunk_size))
            global_ids = active_rows[st:ed]
            blk_np = np.asarray(E_source[global_ids], dtype=np.float32)
            blk = F.normalize(torch.as_tensor(blk_np, device=dev), p=2, dim=-1)  # [C, D]

            # [H_eff, C]
            sims = torch.matmul(aspect_q, blk.transpose(0, 1))
            if hub_w != 0.0 and scale_stats is not None:
                hub_blk = torch.as_tensor(scale_stats.hubness_z[st:ed], dtype=torch.float32, device=dev)
                sims = sims - hub_w * hub_blk.unsqueeze(0)

            k_blk = min(per_head_k, ed - st)
            blk_vals, blk_pos = torch.topk(sims, k=k_blk, dim=1, largest=True, sorted=False)
            blk_local = blk_pos + st  # index inside active_rows

            if run_scores is None:
                run_scores = blk_vals
                run_local_idx = blk_local
            else:
                cat_s = torch.cat([run_scores, blk_vals], dim=1)
                cat_i = torch.cat([run_local_idx, blk_local], dim=1)
                k_keep = min(per_head_k, int(cat_s.shape[1]))
                top_v, top_p = torch.topk(cat_s, k=k_keep, dim=1, largest=True, sorted=False)
                run_scores = top_v
                run_local_idx = torch.gather(cat_i, dim=1, index=top_p)

        assert run_scores is not None and run_local_idx is not None
        # Sort each head descending and interleave round-robin so every visual aspect is represented!
        order = torch.argsort(run_scores, dim=1, descending=True)
        sorted_scores = torch.gather(run_scores, dim=1, index=order).cpu().numpy()
        sorted_locals = torch.gather(run_local_idx, dim=1, index=order).cpu().numpy()

        chosen_local: list[int] = []
        chosen_score_map: dict[int, float] = {}
        seen: set[int] = set()
        max_cols = int(sorted_locals.shape[1])
        for col in range(max_cols):
            for h in range(H_eff):
                loc = int(sorted_locals[h, col])
                sc = float(sorted_scores[h, col])
                if loc not in chosen_score_map or sc > chosen_score_map[loc]:
                    chosen_score_map[loc] = sc
                if loc not in seen:
                    seen.add(loc)
                    chosen_local.append(loc)
                    if len(chosen_local) >= eff_pool:
                        break
            if len(chosen_local) >= eff_pool:
                break

        local_arr = np.asarray(chosen_local, dtype=np.int64)
        global_arr = active_rows[local_arr]
        s1_arr = np.asarray([chosen_score_map[int(i)] for i in local_arr], dtype=np.float32)
        return {
            "local_indices": local_arr,
            "global_e_indices": global_arr,
            "stage1_scores": s1_arr,
            "n_heads_used": H_eff,
        }


class XCLIPStage2Conditioner:
    """Real X-CLIP `prompts_generator` Stage-2 scorer extracting `(s0, z, patch_attn_mean)`.

    Directly executes the verified 2-layer `VideoSpecificPrompt` architecture from server
    `models/prompt.py` + `models/xclip_all.py` ONLY on the M candidates (no `cache_text`!).
    """

    def __init__(self, xclip_model: nn.Module, *, device: str | torch.device = "cpu") -> None:
        self.model = xclip_model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        pg = getattr(self.model, "prompts_generator", None)
        if pg is None or not hasattr(pg, "decoder") or len(pg.decoder) != 2:
            raise RuntimeError("Expected X-CLIP model with 2-layer prompts_generator.decoder")
        self.pg = pg
        self.layer0 = pg.decoder[0]
        self.layer1 = pg.decoder[-1]
        self.last_attn = self.layer1.cross_attn
        self.num_heads = int(getattr(self.last_attn, "num_heads", 8))
        self.embed_dim = int(self.last_attn.q_proj.in_features)
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = float(self.head_dim) ** -0.5
        self.device = torch.device(device)

    @torch.no_grad()
    def score_candidates(
        self,
        E_cand: np.ndarray | torch.Tensor,  # [M, 512] RAW unnormalized static text embeddings
        I_single: np.ndarray | torch.Tensor,  # [196, 512] RAW unnormalized visual patches
        q_single: np.ndarray | torch.Tensor,  # [512] RAW unnormalized video query
    ) -> dict[str, torch.Tensor]:
        """Exact FP32 11-step X-CLIP conditioned scoring + last-layer visual patch attention `[M, P]`."""
        E_t = torch.as_tensor(np.asarray(E_cand, dtype=np.float32), device=self.device)  # [M, D]
        I_t = torch.as_tensor(np.asarray(I_single, dtype=np.float32), device=self.device)  # [P, D]
        q_t = F.normalize(torch.as_tensor(np.asarray(q_single, dtype=np.float32), device=self.device).unsqueeze(0), p=2, dim=-1).squeeze(0)

        M_n = int(E_t.shape[0])
        P_n = int(I_t.shape[0])

        M_vis = self.pg.norm(I_t.unsqueeze(0)).float()  # [1, P, D]
        x = self.layer0(E_t.unsqueeze(0), M_vis).float()  # [1, M, D]
        q_in = self.layer1.norm1(x)
        Q = self.last_attn.q_proj(q_in).reshape(1, M_n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        K = self.last_attn.k_proj(M_vis).reshape(1, P_n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = self.last_attn.v_proj(M_vis).reshape(1, P_n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        attn = torch.softmax((Q @ K.transpose(-2, -1)) * self.scale, dim=-1)  # [1, H, M, P]
        ctx = (attn @ V).transpose(1, 2).reshape(1, M_n, self.embed_dim)
        cross = F.linear(ctx, self.last_attn.proj.weight.float(), self.last_attn.proj.bias.float())
        x_res = x + cross
        x_out = x_res + self.layer1.mlp(self.layer1.norm3(x_res))
        cond = E_t.unsqueeze(0) + self.pg.alpha.float() * x_out
        z = F.normalize(cond.squeeze(0), p=2, dim=-1)  # [M, D]
        scores = torch.matmul(z, q_t)  # [M]
        patch_attn_mean = attn.squeeze(0).mean(dim=0)  # [M, P], sums to 1 along P
        return {
            "xclip_scores": scores,
            "conditioned_z": z,
            "patch_attn": patch_attn_mean,
        }

    @torch.no_grad()
    def exact_topk_chunked(
        self,
        E_source: np.ndarray | torch.Tensor,
        I_single: np.ndarray | torch.Tensor,
        q_single: np.ndarray | torch.Tensor,
        *,
        topk: int = 128,
        chunk_size: int = 4096,
        active_row_indices: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Exact chunked full-corpus X-CLIP reference top-K (for Gate 1 oracle comparison)."""
        active_rows = (
            np.arange(int(E_source.shape[0]), dtype=np.int64)
            if active_row_indices is None
            else np.asarray(active_row_indices, dtype=np.int64)
        )
        n_act = int(len(active_rows))
        k_eff = min(int(topk), n_act)
        run_vals: torch.Tensor | None = None
        run_locs: torch.Tensor | None = None

        for st in range(0, n_act, int(chunk_size)):
            ed = min(n_act, st + int(chunk_size))
            gids = active_rows[st:ed]
            out = self.score_candidates(E_source[gids], I_single, q_single)
            sc = out["xclip_scores"]
            kb = min(k_eff, ed - st)
            bv, bp = torch.topk(sc, k=kb, largest=True, sorted=False)
            bl = bp + st
            if run_vals is None:
                run_vals, run_locs = bv, bl
            else:
                cv = torch.cat([run_vals, bv], dim=0)
                cl = torch.cat([run_locs, bl], dim=0)
                tv, tp = torch.topk(cv, k=min(k_eff, int(cv.shape[0])), largest=True, sorted=False)
                run_vals = tv
                run_locs = cl[tp]

        assert run_vals is not None and run_locs is not None
        order = torch.argsort(run_vals, descending=True)
        locs_np = run_locs[order].cpu().numpy().astype(np.int64)
        return {
            "local_indices": locs_np,
            "global_e_indices": active_rows[locs_np],
            "xclip_scores": run_vals[order].cpu().numpy().astype(np.float32),
        }


def risk_averse_listwise_kl_torch(
    scores: torch.Tensor,  # [M_avail]
    marginal_utilities: torch.Tensor,  # [M_avail]
    *,
    tau_score: float = 0.35,
    beta_util: float = 0.12,
    neg_penalty: float = 2.0,
) -> torch.Tensor:
    """Differentiable Risk-Averse Listwise KL(Q_risk || P_score)."""
    u_ra = torch.where(marginal_utilities >= 0.0, marginal_utilities, neg_penalty * marginal_utilities)
    q = F.softmax(u_ra / max(beta_util, 1e-6), dim=-1)
    log_p = F.log_softmax(scores / max(tau_score, 1e-6), dim=-1)
    log_q = torch.log(torch.clamp(q, min=1e-12))
    return torch.sum(q * (log_q - log_p))


class VisualResidualSetSelectorTorch(nn.Module):
    """Stage-2 PyTorch Sequential Greedy Set Selector with explicit component ablation switches.

    Mathematical Accuracy Note (Defect V5-M1 fix):
      While the concave patch-coverage term `phi_concave` alone has diminishing returns, the
      overall greedy step score includes path-dependent max-similarity repulsion (`-w_red * max_j sim`)
      and potentially negative linear/hubness terms. Therefore, the overall SC-VRSS objective is a
      sequential greedy heuristic — NOT a monotone submodular set function — and carries NO (1 - 1/e)
      Nemhauser-Wolsey approximation guarantee!
    """

    def __init__(self, ablation_cfg: SCVRSSAblationConfig | None = None) -> None:
        super().__init__()
        self.cfg = ablation_cfg or ABLATION_PRESETS["sc_vrss_full"]
        self.w_xclip = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.w_s1 = nn.Parameter(torch.tensor(0.8 if self.cfg.use_multiaspect else 0.0, dtype=torch.float32))
        # Softplus-parameterized non-negative concave coverage weight (diminishing returns on coverage
        # term ONLY; overall greedy score with -w_red*max_sim is NOT monotone submodular!)
        self.raw_w_cov = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.w_red = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.w_hub = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.w_den = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        self.log_kappa = nn.Parameter(torch.tensor(float(np.log(4.0)), dtype=torch.float32))

    @staticmethod
    def phi_concave(x: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
        return torch.log1p(kappa * torch.clamp(x, min=0.0)) / torch.clamp(kappa, min=1e-6)

    def step_scores(
        self,
        *,
        xclip_scores: torch.Tensor,  # [M]
        stage1_scores: torch.Tensor,  # [M]
        patch_attn: torch.Tensor,  # [M, P]
        patch_salience: torch.Tensor,  # [P]
        sim_matrix: torch.Tensor,  # [M, M]
        hubness: torch.Tensor,  # [M]
        density: torch.Tensor,  # [M]
        coverage_state: torch.Tensor,  # [P]
        selected_local: Sequence[int],
    ) -> torch.Tensor:
        """Compute sequential greedy step score for all M candidates strictly honoring ablation flags."""
        scores = self.w_xclip * xclip_scores

        if self.cfg.use_multiaspect:
            scores = scores + self.w_s1 * stage1_scores

        if self.cfg.use_patch_coverage:
            P = float(patch_attn.shape[1])
            kappa = torch.exp(torch.clamp(self.log_kappa, -3.0, 4.0))
            w_cov = F.softplus(self.raw_w_cov)  # non-negative concave coverage weight (NOT overall submodular)
            u_before = (coverage_state * P).unsqueeze(0)
            u_after = u_before + (patch_attn * P)
            delta_phi = self.phi_concave(u_after, kappa) - self.phi_concave(u_before, kappa)
            g_cov = torch.matmul(delta_phi, patch_salience)
            scores = scores + w_cov * g_cov

        if self.cfg.use_pairwise_redundancy and len(selected_local) > 0:
            sel_idx = torch.tensor(list(selected_local), dtype=torch.long, device=sim_matrix.device)
            g_red = sim_matrix[:, sel_idx].max(dim=1).values
            scores = scores - self.w_red * g_red

        if self.cfg.use_hubness:
            scores = scores - self.w_hub * hubness

        if self.cfg.use_density:
            scores = scores - self.w_den * density

        return scores

    @torch.no_grad()
    def select_greedy(
        self,
        *,
        xclip_scores: torch.Tensor,
        stage1_scores: torch.Tensor,
        patch_attn: torch.Tensor,
        I_patches: torch.Tensor,  # [P, D]
        conditioned_z: torch.Tensor,  # [M, D]
        hubness: torch.Tensor,
        density: torch.Tensor,
        k: int = 5,
    ) -> list[int]:
        """Deterministic O(M * k) greedy selection returning local candidate indices."""
        dev = xclip_scores.device
        M = int(xclip_scores.shape[0])
        P = int(patch_attn.shape[1])
        I_u = F.normalize(I_patches.float().to(dev), p=2, dim=-1)
        mean_p = F.normalize(I_u.mean(dim=0, keepdim=True), p=2, dim=-1)
        patch_sal = torch.clamp(1.15 - torch.matmul(I_u, mean_p.transpose(0, 1)).squeeze(-1), 0.15, 1.5)
        patch_sal = patch_sal / patch_sal.sum()

        z_u = F.normalize(conditioned_z.float().to(dev), p=2, dim=-1)
        sim_mat = torch.matmul(z_u, z_u.transpose(0, 1))
        cov_state = torch.zeros(P, dtype=torch.float32, device=dev)
        avail = torch.ones(M, dtype=torch.bool, device=dev)
        selected: list[int] = []

        for _ in range(min(int(k), M)):
            sc = self.step_scores(
                xclip_scores=xclip_scores,
                stage1_scores=stage1_scores,
                patch_attn=patch_attn,
                patch_salience=patch_sal,
                sim_matrix=sim_mat,
                hubness=hubness,
                density=density,
                coverage_state=cov_state,
                selected_local=selected,
            )
            masked = torch.where(avail, sc, torch.full_like(sc, -1e9))
            best = int(torch.argmax(masked).item())
            selected.append(best)
            avail[best] = False
            cov_state = cov_state + patch_attn[best]
        return selected

    def export_weights_summary(self) -> dict[str, Any]:
        return {
            "ablation_cfg": asdict(self.cfg),
            "w_xclip": float(self.w_xclip.item()),
            "w_s1": float(self.w_s1.item()) if self.cfg.use_multiaspect else None,
            "w_cov_effective": float(F.softplus(self.raw_w_cov).item()) if self.cfg.use_patch_coverage else None,
            "kappa": float(torch.exp(torch.clamp(self.log_kappa, -3.0, 4.0)).item()) if self.cfg.use_patch_coverage else None,
            "w_red": float(self.w_red.item()) if self.cfg.use_pairwise_redundancy else None,
            "w_hub": float(self.w_hub.item()) if self.cfg.use_hubness else None,
            "w_den": float(self.w_den.item()) if self.cfg.use_density else None,
        }
