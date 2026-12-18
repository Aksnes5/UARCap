"""Production Gate 2 End-to-End Training, 8-Arm Ablation, Checkpointing, Resume & Bootstrap Runner.

Implements Requirements 5 & 6 for Gate 2 (`SC-VRSS` vs `orig_xclip` vs `replug_nll` + 5 component ablations):
  - Enforces hard prerequisite receipts (Gate 0 PASS/PIVOT, Gate 1 PASS/WIDEN, PASSED media isolation).
  - Resumable disk-cached sequential marginal U-IDF + pointwise U-NLL teacher labeling on `train_512`.
  - Real PyTorch training & atomic `.pt` checkpointing for all 8 locked arms (`PROTOCOL_LOCK_GATES.json`).
  - Resumable disk-cached + slate-deduplicated dev evaluation across corpus scales & `k in (5, 7)`.
  - Exact 10,000-resample source-clustered paired bootstrap statistics & mandatory `patch_coverage`
    component-pruning test (`sc_vrss_full - ablation_no_patch_cov`).
  - Full `PersistentGPUBudgetLedger` reservation, timing, VRAM, cache-hit & disk-byte accounting.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cohort_builder import verify_media_isolation_and_e_row_mapping
from .gates_runner import assert_gate_prerequisites
from .gpu_ledger import PersistentGPUBudgetLedger
from .protocol_lock import (
    V5_CACHE_COMPAT_SALT,
    V5_VALIDITY_REVISION,
    assert_not_sealed_video_ids,
    atomic_write_json,
    load_protocol_lock,
    read_json,
    sha256_file,
    sha256_json,
    utc_now_iso,
)
from .sc_vrss_torch import (
    ABLATION_PRESETS,
    ChunkedCorpusScaleCalibrator,
    MultiAspectQueryAdapterTorch,
    ScaleStatsBundle,
    VisualResidualSetSelectorTorch,
    XCLIPStage2Conditioner,
    risk_averse_listwise_kl_torch,
)
from .server_loaders import safe_torch_load
from .u_idf_scorer import UIDFReferenceScorer


# ---------------------------------------------------------------------------
# Source-Clustered Paired Bootstrap (Shared by Gate 2 & Gate 3)
# ---------------------------------------------------------------------------

def source_clustered_paired_bootstrap(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    source_ids: Sequence[str],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact source-clustered paired bootstrap for `mean(scores_a - scores_b)`.

    Resamples unique `source_id` clusters with replacement (weighting each cluster by its exact
    video count, so unequal cluster sizes preserve the exact sample estimator).
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if len(a) == 0 or len(a) != len(b) or len(a) != len(source_ids):
        raise ValueError("scores_a, scores_b, and source_ids must have identical non-zero length.")

    diffs = a - b
    cluster_sums_map: dict[str, float] = {}
    cluster_cnts_map: dict[str, int] = {}
    for d, s in zip(diffs.tolist(), source_ids):
        sk = str(s)
        cluster_sums_map[sk] = cluster_sums_map.get(sk, 0.0) + float(d)
        cluster_cnts_map[sk] = cluster_cnts_map.get(sk, 0) + 1

    keys = sorted(cluster_sums_map.keys())
    c_sums = np.asarray([cluster_sums_map[k] for k in keys], dtype=np.float64)
    c_cnts = np.asarray([cluster_cnts_map[k] for k in keys], dtype=np.float64)
    n_clusters = len(keys)

    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(n_boot), dtype=np.float64)
    # Chunked vectorized sampling keeps peak RAM tiny even for n_boot=10000
    batch_sz = 2000
    for st in range(0, int(n_boot), batch_sz):
        ed = min(int(n_boot), st + batch_sz)
        idx = rng.integers(0, n_clusters, size=(ed - st, n_clusters))
        num = c_sums[idx].sum(axis=1)
        den = c_cnts[idx].sum(axis=1)
        boot_means[st:ed] = num / np.maximum(den, 1.0)

    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    mean_diff = float(np.mean(diffs))
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    p_pos = float(np.mean(boot_means <= 0.0))
    p_neg = float(np.mean(boot_means >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))

    return {
        "n_videos": int(len(a)),
        "n_unique_sources": int(n_clusters),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "mean_diff": round(mean_diff, 6),
        "ci95_low": round(ci_low, 6),
        "ci95_high": round(ci_high, 6),
        "ci95_excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
        "ci95_strictly_positive": bool(ci_low > 0.0),
        "p_one_sided_a_gt_b": round(p_pos, 6),
        "p_two_sided": round(p_two, 6),
    }


# ---------------------------------------------------------------------------
# 8th Locked Baseline Arm: REPLUG-Style Pointwise Uniform U-NLL Adapter
# ---------------------------------------------------------------------------

class REPLUGNLLQueryAdapterTorch(nn.Module):
    """Pointwise uniform U-NLL KL-distilled query adapter (REPLUG baseline in PROTOCOL_LOCK_GATES.json).

    Zero-initialized residual adapter so step-0 equals frozen X-CLIP cosine retrieval, trained
    strictly on pointwise uniform U-NLL KL distillation (no IDF weighting, no hubness, no set residual).
    """

    def __init__(self, embed_dim: int = 512, rank: int = 16, init_temp: float = 0.07) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.rank = int(rank)
        self.proj_down = nn.Linear(embed_dim, rank, bias=False)
        self.proj_up = nn.Linear(rank, embed_dim, bias=False)
        nn.init.normal_(self.proj_down.weight, std=embed_dim ** -0.5)
        nn.init.zeros_(self.proj_up.weight)
        self.log_scale = nn.Parameter(torch.tensor(float(np.log(1.0 / max(init_temp, 1e-4))), dtype=torch.float32))

    def adapt_query(self, q_global: torch.Tensor) -> torch.Tensor:
        q_u = F.normalize(q_global.float().reshape(-1, self.embed_dim), p=2, dim=-1)
        delta = self.proj_up(self.proj_down(q_u))
        return F.normalize(q_u + delta, p=2, dim=-1)

    def score_candidates(self, q_global: torch.Tensor, conditioned_z: torch.Tensor) -> torch.Tensor:
        q_a = self.adapt_query(q_global).squeeze(0)  # [D]
        z_u = F.normalize(conditioned_z.float(), p=2, dim=-1)  # [M, D]
        scale = torch.exp(torch.clamp(self.log_scale, -2.0, 4.0))
        return scale * torch.matmul(z_u, q_a)

    @torch.no_grad()
    def select_topk(self, q_global: torch.Tensor, conditioned_z: torch.Tensor, k: int = 5) -> list[int]:
        scores = self.score_candidates(q_global, conditioned_z)
        k_eff = min(int(k), int(scores.shape[0]))
        return [int(i) for i in torch.topk(scores, k=k_eff, largest=True, sorted=True).indices.cpu().tolist()]


# ---------------------------------------------------------------------------
# Teacher Labeling Cache (Resumable per Video)
# ---------------------------------------------------------------------------

def _build_or_load_teacher_label_record(
    *,
    item: Mapping[str, Any],
    E_source: np.ndarray | torch.Tensor,
    scale_stats: ScaleStatsBundle,
    caption_lookup_fn: Callable[[int], str],
    base_stage1: MultiAspectQueryAdapterTorch,
    xclip_cond: XCLIPStage2Conditioner,
    u_idf_scorer: UIDFReferenceScorer,
    get_visual_embeds_fn: Callable[[str], torch.Tensor],
    cache_dir: Path,
    pool_size: int,
    chunk_size: int,
    n_pointwise_cands: int,
    n_seq_steps: int,
    n_step_cands: int,
    ledger: PersistentGPUBudgetLedger | None,
    cur_vram_fn: Callable[[], float],
) -> dict[str, Any]:
    """Compute or load cached sequential marginal U-IDF + pointwise U-NLL teacher supervision."""
    vid = str(item["video_id"])
    cache_path = cache_dir / f"{vid}.json"
    if cache_path.exists():
        rec = read_json(cache_path)
        if (
            rec.get("complete") is True
            and rec.get("video_id") == vid
            and rec.get("schema_version") == "uarcap_next_gen_gate2_teacher_v2_validity_fixed"
            and rec.get("cache_compat_salt") == V5_CACHE_COMPAT_SALT
        ):
            if ledger is not None:
                ledger.record_u_idf_cache_hit()
            return rec

    q_np = np.asarray(item["q"], dtype=np.float32)
    I_np = np.asarray(item["I"], dtype=np.float32)
    refs = [str(r) for r in item["references"]]
    vis_emb = get_visual_embeds_fn(vid)

    if ledger is not None:
        ledger.check_limits("gate2_teacher_label")

    t_s1 = time.perf_counter()
    s1_out = base_stage1.retrieve_chunked_million_scale(
        torch.as_tensor(q_np),
        torch.as_tensor(I_np),
        E_source,
        scale_stats,
        pool_size=pool_size,
        chunk_size=chunk_size,
        use_multiaspect=True,
        use_hubness=True,
    )
    if ledger is not None:
        ledger.record_xclip_op(full_scan=False, gpu_sec=time.perf_counter() - t_s1, peak_vram_gib=cur_vram_fn())

    loc_idx = s1_out["local_indices"]
    glob_idx = s1_out["global_e_indices"]
    s1_scores = s1_out["stage1_scores"].astype(np.float32)
    hub_c = scale_stats.hubness_z[loc_idx].astype(np.float32)
    den_c = scale_stats.density_z[loc_idx].astype(np.float32)

    s2 = xclip_cond.score_candidates(E_source[glob_idx], I_np, q_np)
    xc_scores = s2["xclip_scores"].detach().cpu().numpy().astype(np.float32)
    z_cond = s2["conditioned_z"].detach().cpu().numpy().astype(np.float32)
    patch_attn = s2["patch_attn"].detach().cpu().numpy().astype(np.float32)
    M = int(len(glob_idx))

    # Candidate subset to score at slot 0: union of top X-CLIP, top Stage-1, and top low-hubness
    n_pw = min(int(n_pointwise_cands), M)
    ord_xc = np.argsort(xc_scores)[::-1].tolist()
    ord_s1 = np.argsort(s1_scores)[::-1].tolist()
    ord_hb = np.argsort(xc_scores - 0.15 * hub_c)[::-1].tolist()
    cand_pool: list[int] = []
    seen_p: set[int] = set()
    for trip in zip(ord_xc, ord_s1, ord_hb):
        for c in trip:
            if c not in seen_p:
                seen_p.add(c)
                cand_pool.append(int(c))
            if len(cand_pool) >= n_pw:
                break
        if len(cand_pool) >= n_pw:
            break
    for c in ord_xc:
        if len(cand_pool) >= n_pw:
            break
        if c not in seen_p:
            seen_p.add(c)
            cand_pool.append(int(c))

    def _score_set(local_cands: Sequence[int]) -> tuple[float, float]:
        caps = [caption_lookup_fn(int(glob_idx[i])) for i in local_cands]
        cached = u_idf_scorer.is_cached(vid, caps, refs)
        if ledger is not None:
            if cached:
                ledger.record_u_idf_cache_hit()
            else:
                ledger.reserve_u_idf_pass()
        t0 = time.perf_counter()
        res = u_idf_scorer.score_contrastive_u_idf(vid, vis_emb, caps, refs)
        dt = time.perf_counter() - t0
        if ledger is not None and not res.get("cache_hit", False):
            ledger.record_u_idf_completion(dt, cur_vram_fn())
        return float(res["u_idf"]), float(res["u_nll"])

    # Slot 0 pointwise U-IDF & U-NLL
    pw_u_idf: list[float] = []
    pw_u_nll: list[float] = []
    for c in cand_pool:
        u_i, u_n = _score_set([c])
        pw_u_idf.append(u_i)
        pw_u_nll.append(u_n)

    seq_steps: list[dict[str, Any]] = [
        {
            "slot": 0,
            "prefix_local": [],
            "cand_local": list(cand_pool),
            "marginal_u_idf": list(pw_u_idf),
        }
    ]
    best0_pos = int(np.argmax(pw_u_idf))
    prefix_local = [int(cand_pool[best0_pos])]
    cur_prefix_u_idf = float(pw_u_idf[best0_pos])

    # Slots 1 .. n_seq_steps - 1 sequential marginal U-IDF teacher trajectory
    for slot in range(1, min(int(n_seq_steps), M)):
        rem = [c for c in cand_pool if c not in prefix_local][: min(int(n_step_cands), max(1, len(cand_pool) - len(prefix_local)))]
        if len(rem) < 2:
            break
        m_gains: list[float] = []
        abs_vals: list[float] = []
        for c in rem:
            u_next, _ = _score_set(prefix_local + [c])
            abs_vals.append(u_next)
            m_gains.append(float(u_next - cur_prefix_u_idf))
        seq_steps.append(
            {
                "slot": int(slot),
                "prefix_local": list(prefix_local),
                "cand_local": list(rem),
                "marginal_u_idf": m_gains,
            }
        )
        best_pos = int(np.argmax(m_gains))
        prefix_local.append(int(rem[best_pos]))
        cur_prefix_u_idf = float(abs_vals[best_pos])

    # Save compact tensors in companion .npz + metadata JSON so JSON stays fast and small!
    npz_path = cache_dir / f"{vid}_feats.npz"
    np.savez(
        npz_path,
        local_indices=loc_idx.astype(np.int64),
        global_e_indices=glob_idx.astype(np.int64),
        xclip_scores=xc_scores,
        stage1_scores=s1_scores,
        hubness=hub_c,
        density=den_c,
        conditioned_z=z_cond,
        patch_attn=patch_attn,
    )
    record = {
        "schema_version": "uarcap_next_gen_gate2_teacher_v2_validity_fixed",
        "protocol_revision": V5_VALIDITY_REVISION,
        "cache_compat_salt": V5_CACHE_COMPAT_SALT,
        "complete": True,
        "video_id": vid,
        "source_id": str(item.get("source_id", vid)),
        "npz_path": str(npz_path),
        "cand_pool_slot0": cand_pool,
        "pointwise_u_idf": pw_u_idf,
        "pointwise_u_nll": pw_u_nll,
        "seq_steps": seq_steps,
    }
    atomic_write_json(cache_path, record)
    return record


# ---------------------------------------------------------------------------
# Arm Training & Checkpointing
# ---------------------------------------------------------------------------

def _compute_patch_salience(I_patches: torch.Tensor) -> torch.Tensor:
    I_u = F.normalize(I_patches.float(), p=2, dim=-1)
    mean_p = F.normalize(I_u.mean(dim=0, keepdim=True), p=2, dim=-1)
    sal = torch.clamp(1.15 - torch.matmul(I_u, mean_p.transpose(0, 1)).squeeze(-1), 0.15, 1.5)
    return sal / torch.clamp(sal.sum(), min=1e-8)


def _train_or_load_arm_checkpoint(
    *,
    arm_name: str,
    train_records: Sequence[Mapping[str, Any]],
    train_items_by_vid: Mapping[str, Mapping[str, Any]],
    E_source: np.ndarray | torch.Tensor,
    embed_dim: int,
    n_patches: int,
    checkpoints_dir: Path,
    device: str | torch.device,
    epochs: int = 8,
    lr: float = 2e-2,
    seed: int = 42,
    ledger: PersistentGPUBudgetLedger | None = None,
    cur_vram_fn: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Train or resume-load `.pt` checkpoint for one of the 8 locked Gate 2 arms."""
    ckpt_path = checkpoints_dir / f"{arm_name}.pt"
    meta_path = checkpoints_dir / f"{arm_name}_meta.json"

    if ckpt_path.exists() and meta_path.exists():
        meta = read_json(meta_path)
        if (
            meta.get("completed") is True
            and meta.get("arm_name") == arm_name
            and meta.get("schema_version") == "uarcap_next_gen_gate2_arm_meta_v2_validity_fixed"
            and meta.get("cache_compat_salt") == V5_CACHE_COMPAT_SALT
        ):
            ckpt = safe_torch_load(ckpt_path, map_location="cpu")
            return {"meta": meta, "checkpoint": ckpt, "resumed": True}

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    t0 = time.perf_counter()
    loss_history: list[float] = []

    if arm_name == "orig_xclip":
        cfg = ABLATION_PRESETS["orig_xclip"]
        selector = VisualResidualSetSelectorTorch(cfg).to(dev)
        with torch.no_grad():
            selector.w_xclip.fill_(1.0)
        payload = {
            "arm_name": arm_name,
            "model_type": "orig_xclip",
            "ablation_cfg": asdict(cfg),
            "selector_state_dict": selector.state_dict(),
        }
        weights_summary = selector.export_weights_summary()

    elif arm_name == "replug_nll":
        adapter = REPLUGNLLQueryAdapterTorch(embed_dim=embed_dim, rank=16).to(dev)
        opt = torch.optim.AdamW(adapter.parameters(), lr=float(lr) * 0.25, weight_decay=1e-4)
        adapter.train()
        for ep in range(int(epochs)):
            ep_losses: list[float] = []
            for rec in train_records:
                vram_now = cur_vram_fn() if cur_vram_fn else 0.0
                if ledger is not None:
                    ledger.reserve_retriever_backward_step(arm_name=arm_name, current_vram_gib=vram_now)
                tb = time.perf_counter()
                try:
                    vid = str(rec["video_id"])
                    feats = np.load(rec["npz_path"])
                    z_all = torch.as_tensor(feats["conditioned_z"], dtype=torch.float32, device=dev)
                    cands = [int(c) for c in rec["cand_pool_slot0"]]
                    q_t = torch.as_tensor(np.asarray(train_items_by_vid[vid]["q"], dtype=np.float32), device=dev)
                    u_nll = torch.tensor(rec["pointwise_u_nll"], dtype=torch.float32, device=dev)
                    opt.zero_grad(set_to_none=True)
                    sc = adapter.score_candidates(q_t, z_all[cands])
                    # Standard REPLUG KL(softmax(U_NLL / beta) || softmax(score))
                    q_dist = F.softmax(u_nll / 0.15, dim=-1)
                    log_p = F.log_softmax(sc, dim=-1)
                    loss = torch.sum(q_dist * (torch.log(torch.clamp(q_dist, min=1e-12)) - log_p))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
                    opt.step()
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
                    )
                ep_losses.append(float(loss.item()))
            if ledger is not None:
                ledger.save()
            loss_history.append(round(float(np.mean(ep_losses)), 6) if ep_losses else 0.0)
        payload = {
            "arm_name": arm_name,
            "model_type": "replug_nll",
            "replug_state_dict": adapter.state_dict(),
        }
        weights_summary = {
            "model_type": "replug_nll",
            "log_scale": float(adapter.log_scale.item()),
            "proj_up_norm": float(adapter.proj_up.weight.norm().item()),
        }

    else:
        cfg = ABLATION_PRESETS[arm_name]
        stage1 = MultiAspectQueryAdapterTorch(embed_dim=embed_dim, n_heads=4, n_patches=n_patches).to(dev)
        selector = VisualResidualSetSelectorTorch(cfg).to(dev)
        params: list[nn.Parameter] = list(selector.parameters())
        if cfg.use_multiaspect:
            params.extend(list(stage1.parameters()))
        opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=1e-4)
        stage1.train()
        selector.train()

        for ep in range(int(epochs)):
            ep_losses = []
            for rec in train_records:
                vram_now = cur_vram_fn() if cur_vram_fn else 0.0
                if ledger is not None:
                    ledger.reserve_retriever_backward_step(arm_name=arm_name, current_vram_gib=vram_now)
                tb = time.perf_counter()
                try:
                    vid = str(rec["video_id"])
                    feats = np.load(rec["npz_path"])
                    glob_idx = feats["global_e_indices"]
                    xc_t = torch.as_tensor(feats["xclip_scores"], dtype=torch.float32, device=dev)
                    hub_t = torch.as_tensor(feats["hubness"], dtype=torch.float32, device=dev)
                    den_t = torch.as_tensor(feats["density"], dtype=torch.float32, device=dev)
                    z_t = F.normalize(torch.as_tensor(feats["conditioned_z"], dtype=torch.float32, device=dev), p=2, dim=-1)
                    pa_t = torch.as_tensor(feats["patch_attn"], dtype=torch.float32, device=dev)
                    sim_mat = torch.matmul(z_t, z_t.transpose(0, 1))

                    q_t = torch.as_tensor(np.asarray(train_items_by_vid[vid]["q"], dtype=np.float32), device=dev)
                    I_t = torch.as_tensor(np.asarray(train_items_by_vid[vid]["I"], dtype=np.float32), device=dev)
                    patch_sal = _compute_patch_salience(I_t)

                    # Differentiable Stage-1 score over the M candidate embeddings
                    if cfg.use_multiaspect:
                        E_cand = F.normalize(
                            torch.as_tensor(np.asarray(E_source[glob_idx], dtype=np.float32), device=dev),
                            p=2,
                            dim=-1,
                        )
                        aspect_q, _ = stage1.compute_aspect_queries(q_t, I_t, use_multiaspect=True)  # [H, D]
                        s1_mat = torch.matmul(aspect_q, E_cand.transpose(0, 1))  # [H, M]
                        if cfg.use_hubness:
                            s1_mat = s1_mat - stage1.hub_weight * hub_t.unsqueeze(0)
                        s1_t = s1_mat.max(dim=0).values
                    else:
                        s1_t = torch.as_tensor(feats["stage1_scores"], dtype=torch.float32, device=dev)

                    opt.zero_grad(set_to_none=True)
                    step_losses: list[torch.Tensor] = []
                    cov_state = torch.zeros(int(pa_t.shape[1]), dtype=torch.float32, device=dev)
                    for st_obj in rec["seq_steps"]:
                        pref = [int(x) for x in st_obj["prefix_local"]]
                        cands = [int(x) for x in st_obj["cand_local"]]
                        marg_u = torch.tensor(st_obj["marginal_u_idf"], dtype=torch.float32, device=dev)
                        if pref:
                            cov_state = pa_t[pref].sum(dim=0)
                        else:
                            cov_state = torch.zeros(int(pa_t.shape[1]), dtype=torch.float32, device=dev)
                        all_sc = selector.step_scores(
                            xclip_scores=xc_t,
                            stage1_scores=s1_t,
                            patch_attn=pa_t,
                            patch_salience=patch_sal,
                            sim_matrix=sim_mat,
                            hubness=hub_t,
                            density=den_t,
                            coverage_state=cov_state,
                            selected_local=pref,
                        )
                        cand_idx = torch.tensor(cands, dtype=torch.long, device=dev)
                        step_losses.append(risk_averse_listwise_kl_torch(all_sc[cand_idx], marg_u))
                    loss = torch.stack(step_losses).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 2.0)
                    opt.step()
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
                    )
                ep_losses.append(float(loss.item()))
            if ledger is not None:
                ledger.save()
            loss_history.append(round(float(np.mean(ep_losses)), 6) if ep_losses else 0.0)

        payload = {
            "arm_name": arm_name,
            "model_type": "sc_vrss",
            "ablation_cfg": asdict(cfg),
            "stage1_state_dict": stage1.state_dict(),
            "selector_state_dict": selector.state_dict(),
        }
        weights_summary = selector.export_weights_summary()

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = ckpt_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_ckpt)
    tmp_ckpt.replace(ckpt_path)

    meta = {
        "schema_version": "uarcap_next_gen_gate2_arm_meta_v2_validity_fixed",
        "protocol_revision": V5_VALIDITY_REVISION,
        "cache_compat_salt": V5_CACHE_COMPAT_SALT,
        "completed": True,
        "completed_utc": utc_now_iso(),
        "arm_name": arm_name,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "epochs": int(epochs) if arm_name != "orig_xclip" else 0,
        "train_sec": round(time.perf_counter() - t0, 4),
        "loss_history": loss_history,
        "weights_summary": weights_summary,
    }
    atomic_write_json(meta_path, meta)
    return {"meta": meta, "checkpoint": payload, "resumed": False}


# ---------------------------------------------------------------------------
# Arm Selection Helper (Reusable by Gate 2 & Gate 3!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def select_captions_with_gate2_arm(
    *,
    arm_checkpoint: Mapping[str, Any],
    q_vec: np.ndarray | torch.Tensor,
    I_mat: np.ndarray | torch.Tensor,
    E_source: np.ndarray | torch.Tensor,
    scale_stats: ScaleStatsBundle,
    xclip_cond: XCLIPStage2Conditioner,
    caption_lookup_fn: Callable[[int], str],
    k: int = 5,
    pool_size: int = 128,
    chunk_size: int = 16384,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Run deterministic Stage-1 + Stage-2 inference using a saved Gate 2 arm checkpoint."""
    dev = torch.device(device)
    model_type = str(arm_checkpoint["model_type"])
    q_t = torch.as_tensor(np.asarray(q_vec, dtype=np.float32), device=dev)
    I_t = torch.as_tensor(np.asarray(I_mat, dtype=np.float32), device=dev)
    embed_dim = int(q_t.shape[-1])
    n_patches = int(I_t.shape[-2])

    if model_type == "orig_xclip":
        s1_adapter = MultiAspectQueryAdapterTorch(embed_dim=embed_dim, n_heads=4, n_patches=n_patches).to(dev).eval()
        s1 = s1_adapter.retrieve_chunked_million_scale(
            q_t, I_t, E_source, scale_stats, pool_size=pool_size, chunk_size=chunk_size,
            use_multiaspect=False, use_hubness=False,
        )
        glob_idx = s1["global_e_indices"]
        s2 = xclip_cond.score_candidates(E_source[glob_idx], I_t, q_t)
        xc = s2["xclip_scores"].detach().cpu().numpy()
        top_loc = np.argsort(xc)[::-1][: min(int(k), len(xc))].tolist()
    elif model_type == "replug_nll":
        s1_adapter = MultiAspectQueryAdapterTorch(embed_dim=embed_dim, n_heads=4, n_patches=n_patches).to(dev).eval()
        s1 = s1_adapter.retrieve_chunked_million_scale(
            q_t, I_t, E_source, scale_stats, pool_size=pool_size, chunk_size=chunk_size,
            use_multiaspect=False, use_hubness=False,
        )
        glob_idx = s1["global_e_indices"]
        s2 = xclip_cond.score_candidates(E_source[glob_idx], I_t, q_t)
        rep = REPLUGNLLQueryAdapterTorch(embed_dim=embed_dim, rank=16).to(dev).eval()
        rep.load_state_dict(arm_checkpoint["replug_state_dict"])
        top_loc = rep.select_topk(q_t, s2["conditioned_z"], k=int(k))
    else:
        cfg_d = arm_checkpoint["ablation_cfg"]
        cfg = ABLATION_PRESETS[str(cfg_d["arm_name"])]
        s1_adapter = MultiAspectQueryAdapterTorch(embed_dim=embed_dim, n_heads=4, n_patches=n_patches).to(dev).eval()
        s1_adapter.load_state_dict(arm_checkpoint["stage1_state_dict"])
        selector = VisualResidualSetSelectorTorch(cfg).to(dev).eval()
        selector.load_state_dict(arm_checkpoint["selector_state_dict"])

        s1 = s1_adapter.retrieve_chunked_million_scale(
            q_t, I_t, E_source, scale_stats, pool_size=pool_size, chunk_size=chunk_size,
            use_multiaspect=cfg.use_multiaspect, use_hubness=cfg.use_hubness,
        )
        loc_idx = s1["local_indices"]
        glob_idx = s1["global_e_indices"]
        s2 = xclip_cond.score_candidates(E_source[glob_idx], I_t, q_t)
        top_loc = selector.select_greedy(
            xclip_scores=s2["xclip_scores"].to(dev),
            stage1_scores=torch.as_tensor(s1["stage1_scores"], dtype=torch.float32, device=dev),
            patch_attn=s2["patch_attn"].to(dev),
            I_patches=I_t,
            conditioned_z=s2["conditioned_z"].to(dev),
            hubness=torch.as_tensor(scale_stats.hubness_z[loc_idx], dtype=torch.float32, device=dev),
            density=torch.as_tensor(scale_stats.density_z[loc_idx], dtype=torch.float32, device=dev),
            k=int(k),
        )

    sel_globals = [int(glob_idx[p]) for p in top_loc]
    sel_caps = [str(caption_lookup_fn(g)) for g in sel_globals]
    return {"global_e_indices": sel_globals, "captions": sel_caps}


# ---------------------------------------------------------------------------
# Full Gate 2 End-to-End Orchestrator
# ---------------------------------------------------------------------------

def run_gate2_retriever_shootout(
    *,
    train_items: Sequence[Mapping[str, Any]],
    dev_items: Sequence[Mapping[str, Any]],
    E_source: np.ndarray | torch.Tensor,
    caption_lookup_fn: Callable[[int], str],
    scale_active_rows: Mapping[str, np.ndarray],
    xclip_cond: XCLIPStage2Conditioner,
    u_idf_scorer: UIDFReferenceScorer,
    get_visual_embeds_fn: Callable[[str], torch.Tensor],
    generate_and_cider_fn: Callable[[str, Sequence[str], Sequence[str]], tuple[str, float]],
    output_dir: str | Path,
    gate0_receipt_path: str | Path,
    gate1_receipt_path: str | Path,
    isolation_receipt_path: str | Path | None = None,
    videoufo_brief_ids_path: str | Path | None = None,
    require_media_isolation: bool = True,
    arms_to_run: Sequence[str] | None = None,
    k_values: Sequence[int] = (5, 7),
    train_scale_key: str = "full",
    small_scale_key: str | None = "100k",
    pool_size: int | None = None,
    chunk_size: int = 16384,
    n_pointwise_cands: int = 16,
    n_seq_steps: int = 5,
    n_step_cands: int = 8,
    epochs: int = 8,
    lr: float = 2e-2,
    n_boot: int | None = None,
    device: str | torch.device = "cpu",
    protocol: Mapping[str, Any] | None = None,
    ledger: PersistentGPUBudgetLedger | None = None,
) -> dict[str, Any]:
    """Execute full resumable Gate 2 training, 8-arm ablation shootout, bootstrap stats & pruning."""
    lock = dict(protocol) if protocol is not None else load_protocol_lock()
    th = lock["gate_thresholds"]["gate2_retriever_shootout"]
    locked_arms = list(lock["data_split_and_sealing_contract"]["gate2_cohort"]["ablation_arms"])
    active_arms = list(arms_to_run) if arms_to_run is not None else locked_arms

    # 1. Hard prerequisites: Gate 0 + Gate 1 PASS receipts + sealed test guard
    prereqs = assert_gate_prerequisites(
        required_receipts={
            "gate0": (Path(gate0_receipt_path), ("GATE0_PASS", "GATE0_PIVOT_BEAM_DPO")),
            "gate1": (Path(gate1_receipt_path), ("GATE1_PASS", "GATE1_FALLBACK_WIDEN_M")),
        },
        target_gate="gate2_retriever_shootout",
    )
    train_vids = [str(it["video_id"]) for it in train_items]
    dev_vids = [str(it["video_id"]) for it in dev_items]
    assert_not_sealed_video_ids(train_vids + dev_vids, context="run_gate2_retriever_shootout")

    # Enforce strict source disjointness between train_items and dev_items!
    train_srcs = {str(it.get("source_id", it["video_id"])) for it in train_items}
    dev_srcs = {str(it.get("source_id", it["video_id"])) for it in dev_items}
    if not train_srcs.isdisjoint(dev_srcs):
        raise RuntimeError(
            f"GATE2_SOURCE_LEAK: train and dev share {len(train_srcs & dev_srcs)} source cluster(s)!"
        )

    # 2. Mandatory Media Isolation binding
    if require_media_isolation:
        if isolation_receipt_path is None or videoufo_brief_ids_path is None:
            raise RuntimeError("ISOLATION_GATE_BLOCKED: Gate 2 requires isolation_receipt_path and videoufo_brief_ids_path.")
        iso_res = verify_media_isolation_and_e_row_mapping(
            isolation_receipt_path=isolation_receipt_path,
            E_shape=E_source.shape,
            videoufo_brief_ids_path=videoufo_brief_ids_path,
            active_row_indices=scale_active_rows[train_scale_key],
            query_source_ids=sorted(train_srcs | dev_srcs),
        )
        isolation_binding = {
            "verified": True,
            "isolation_receipt_path": iso_res["isolation_receipt_path"],
            "isolation_receipt_sha256": iso_res["isolation_receipt_sha256"],
            "isolation_verdict": iso_res["isolation_verdict"],
            "brief_ids_sha256": iso_res["brief_ids_sha256"],
        }
    else:
        isolation_binding = {"verified": False, "reason": "require_media_isolation=False (non-formal test)"}

    eff_pool = int(pool_size) if pool_size is not None else int(prereqs["gate1"]["decision"].get("recommended_pool_size", 128))
    if eff_pool <= 0:
        eff_pool = 128

    out_root = Path(output_dir)
    teacher_dir = out_root / "teacher_labels"
    ckpt_dir = out_root / "checkpoints"
    eval_cache_dir = out_root / "eval_cache"
    slate_cache_dir = out_root / "slate_gen_cache"
    stats_dir = out_root / "scale_stats"
    for d in (teacher_dir, ckpt_dir, eval_cache_dir, slate_cache_dir, stats_dir):
        d.mkdir(parents=True, exist_ok=True)

    dev_t = torch.device(device)
    dev_is_cuda = torch.cuda.is_available() and dev_t.type == "cuda"

    def _vram() -> float:
        return float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3) if dev_is_cuda else 0.0

    if ledger is not None:
        ledger.log_event("gate2_start", {"arms": active_arms, "n_train": len(train_items), "n_dev": len(dev_items)})

    # 3. Compute or load ScaleStatsBundle for each corpus scale strictly using train_items query bank!
    ref_q_bank = np.stack([np.asarray(it["q"], dtype=np.float32) for it in train_items], axis=0)
    scale_bundles: dict[str, ScaleStatsBundle] = {}
    for s_key, act_rows in scale_active_rows.items():
        prefix = f"scale_{s_key}"
        if (stats_dir / f"{prefix}.npz").exists() and (stats_dir / f"{prefix}_meta.json").exists():
            scale_bundles[s_key] = ScaleStatsBundle.load(stats_dir, prefix=prefix)
        else:
            cal = ChunkedCorpusScaleCalibrator(
                k_hub=10,
                k_dens=16,
                n_anchors=min(4096, len(act_rows)),
                chunk_size=chunk_size,
                device=str(dev_t),
            )
            bundle = cal.compute(E_source, ref_q_bank, active_row_indices=act_rows)
            bundle.save(stats_dir, prefix=prefix)
            scale_bundles[s_key] = bundle

    embed_dim = int(ref_q_bank.shape[-1])
    n_patches = int(np.asarray(train_items[0]["I"]).shape[-2])
    base_stage1 = MultiAspectQueryAdapterTorch(embed_dim=embed_dim, n_heads=4, n_patches=n_patches).to(dev_t).eval()

    # 4. Resumable teacher labeling on `train_items` at `train_scale_key`
    teacher_records: list[dict[str, Any]] = []
    train_by_vid = {str(it["video_id"]): it for it in train_items}
    for it in train_items:
        rec = _build_or_load_teacher_label_record(
            item=it,
            E_source=E_source,
            scale_stats=scale_bundles[train_scale_key],
            caption_lookup_fn=caption_lookup_fn,
            base_stage1=base_stage1,
            xclip_cond=xclip_cond,
            u_idf_scorer=u_idf_scorer,
            get_visual_embeds_fn=get_visual_embeds_fn,
            cache_dir=teacher_dir,
            pool_size=eff_pool,
            chunk_size=chunk_size,
            n_pointwise_cands=n_pointwise_cands,
            n_seq_steps=n_seq_steps,
            n_step_cands=n_step_cands,
            ledger=ledger,
            cur_vram_fn=_vram,
        )
        teacher_records.append(rec)

    # 5. Train or resume-load all active arms
    arm_artifacts: dict[str, dict[str, Any]] = {}
    for arm in active_arms:
        arm_artifacts[arm] = _train_or_load_arm_checkpoint(
            arm_name=arm,
            train_records=teacher_records,
            train_items_by_vid=train_by_vid,
            E_source=E_source,
            embed_dim=embed_dim,
            n_patches=n_patches,
            checkpoints_dir=ckpt_dir,
            device=dev_t,
            epochs=epochs,
            lr=lr,
            seed=42,
            ledger=ledger,
            cur_vram_fn=_vram,
        )

    # 6. Resumable & slate-deduplicated dev evaluation across scales & k_values
    # scores_table[arm][f"{scale}_k{k}"] = list[float] aligned with dev_items
    scores_table: dict[str, dict[str, list[float]]] = {arm: {} for arm in active_arms}
    summary_means: dict[str, dict[str, float]] = {arm: {} for arm in active_arms}
    dev_source_ids = [str(it.get("source_id", it["video_id"])) for it in dev_items]

    for s_key in scale_active_rows.keys():
        bundle = scale_bundles[s_key]
        for k_val in k_values:
            cond_key = f"{s_key}_k{int(k_val)}"
            for arm in active_arms:
                arm_cond_dir = eval_cache_dir / arm / cond_key
                arm_cond_dir.mkdir(parents=True, exist_ok=True)
                cond_scores: list[float] = []
                for it in dev_items:
                    vid = str(it["video_id"])
                    refs = [str(r) for r in it["references"]]
                    ev_p = arm_cond_dir / f"{vid}.json"
                    if ev_p.exists():
                        ev_rec = read_json(ev_p)
                        if ev_rec.get("cache_compat_salt") == V5_CACHE_COMPAT_SALT:
                            cond_scores.append(float(ev_rec["cider"]))
                            if ledger is not None:
                                ledger.record_beam5_cache_hit()
                            continue

                    sel = select_captions_with_gate2_arm(
                        arm_checkpoint=arm_artifacts[arm]["checkpoint"],
                        q_vec=it["q"],
                        I_mat=it["I"],
                        E_source=E_source,
                        scale_stats=bundle,
                        xclip_cond=xclip_cond,
                        caption_lookup_fn=caption_lookup_fn,
                        k=int(k_val),
                        pool_size=eff_pool,
                        chunk_size=chunk_size,
                        device=dev_t,
                    )
                    caps = sel["captions"]
                    slate_key = sha256_json({"cache_compat_salt": V5_CACHE_COMPAT_SALT, "vid": vid, "caps": caps})
                    slate_p = slate_cache_dir / f"{slate_key[:2]}" / f"{slate_key}.json"
                    sl_rec = read_json(slate_p) if slate_p.exists() else None
                    if sl_rec is not None and sl_rec.get("cache_compat_salt") == V5_CACHE_COMPAT_SALT:
                        pred_txt = str(sl_rec["prediction"])
                        cider_v = float(sl_rec["cider"])
                        if ledger is not None:
                            ledger.record_beam5_cache_hit()
                    else:
                        if ledger is not None:
                            ledger.reserve_beam5_decode()
                        tb = time.perf_counter()
                        pred_txt, cider_v = generate_and_cider_fn(vid, caps, refs)
                        dt_b = time.perf_counter() - tb
                        if ledger is not None:
                            ledger.record_beam5_completion(dt_b, _vram())
                        atomic_write_json(
                            slate_p,
                            {
                                "protocol_revision": V5_VALIDITY_REVISION,
                                "cache_compat_salt": V5_CACHE_COMPAT_SALT,
                                "video_id": vid,
                                "captions": caps,
                                "prediction": str(pred_txt),
                                "cider": float(cider_v),
                            },
                        )

                    atomic_write_json(
                        ev_p,
                        {
                            "protocol_revision": V5_VALIDITY_REVISION,
                            "cache_compat_salt": V5_CACHE_COMPAT_SALT,
                            "arm": arm,
                            "condition": cond_key,
                            "video_id": vid,
                            "source_id": str(it.get("source_id", vid)),
                            "global_e_indices": sel["global_e_indices"],
                            "captions": caps,
                            "prediction": str(pred_txt),
                            "cider": float(cider_v),
                        },
                    )
                    cond_scores.append(float(cider_v))
                scores_table[arm][cond_key] = cond_scores
                summary_means[arm][cond_key] = round(float(np.mean(cond_scores)), 4)

    # 7. Exact Source-Clustered Paired Bootstrap & Component Pruning Rule
    boot_n = int(n_boot) if n_boot is not None else int(th["bootstrap_resamples"])
    full_k5 = f"{train_scale_key}_k5"
    full_k7 = f"{train_scale_key}_k7"

    # Component pruning check: sc_vrss_full - ablation_no_patch_cov
    pruning_report: dict[str, Any] = {"evaluated": False, "patch_coverage_retained": False}
    best_candidate_arm = "sc_vrss_full" if "sc_vrss_full" in active_arms else active_arms[-1]
    if "sc_vrss_full" in active_arms and "ablation_no_patch_cov" in active_arms and full_k5 in scores_table["sc_vrss_full"]:
        boot_pc_k5 = source_clustered_paired_bootstrap(
            scores_table["sc_vrss_full"][full_k5],
            scores_table["ablation_no_patch_cov"][full_k5],
            dev_source_ids,
            n_boot=boot_n,
            seed=42,
        )
        boot_pc_k7 = (
            source_clustered_paired_bootstrap(
                scores_table["sc_vrss_full"][full_k7],
                scores_table["ablation_no_patch_cov"][full_k7],
                dev_source_ids,
                n_boot=boot_n,
                seed=42,
            )
            if full_k7 in scores_table["sc_vrss_full"]
            else None
        )
        min_pc = float(th["component_pruning_min_patch_cov_marginal_gain"])
        keep_k5 = bool(boot_pc_k5["mean_diff"] >= min_pc and boot_pc_k5["ci95_strictly_positive"])
        keep_k7 = bool(boot_pc_k7 is not None and boot_pc_k7["mean_diff"] >= min_pc and boot_pc_k7["ci95_strictly_positive"])
        patch_cov_retained = bool(keep_k5 or keep_k7)
        pruning_report = {
            "evaluated": True,
            "patch_coverage_retained": patch_cov_retained,
            "min_marginal_gain_threshold": min_pc,
            "full_k5_diff": boot_pc_k5,
            "full_k7_diff": boot_pc_k7,
            "action": "RETAIN_PATCH_COVERAGE" if patch_cov_retained else "PRUNE_PATCH_COVERAGE_FROM_METHOD_CLAIMS",
        }
        if not patch_cov_retained:
            # Automatically select pruned variant if patch_cov didn't justify itself!
            best_candidate_arm = "ablation_no_patch_cov"

    bootstrap_vs_orig: dict[str, dict[str, Any]] = {}
    if "orig_xclip" in active_arms:
        for arm in active_arms:
            if arm == "orig_xclip":
                continue
            bootstrap_vs_orig[arm] = {}
            for cond_key in scores_table[arm].keys():
                bootstrap_vs_orig[arm][cond_key] = source_clustered_paired_bootstrap(
                    scores_table[arm][cond_key],
                    scores_table["orig_xclip"][cond_key],
                    dev_source_ids,
                    n_boot=boot_n,
                    seed=42,
                )

    boot_best_vs_orig_k5 = bootstrap_vs_orig.get(best_candidate_arm, {}).get(full_k5)
    boot_best_vs_orig_k7 = bootstrap_vs_orig.get(best_candidate_arm, {}).get(full_k7)
    boot_best_vs_hub_k5 = (
        source_clustered_paired_bootstrap(
            scores_table[best_candidate_arm][full_k5],
            scores_table["ablation_hubness_only"][full_k5],
            dev_source_ids,
            n_boot=boot_n,
            seed=42,
        )
        if "ablation_hubness_only" in active_arms and full_k5 in scores_table[best_candidate_arm]
        else None
    )
    boot_best_vs_replug_k5 = (
        source_clustered_paired_bootstrap(
            scores_table[best_candidate_arm][full_k5],
            scores_table["replug_nll"][full_k5],
            dev_source_ids,
            n_boot=boot_n,
            seed=42,
        )
        if "replug_nll" in active_arms and full_k5 in scores_table[best_candidate_arm]
        else None
    )

    small_retention_ok = True
    small_boot = None
    if small_scale_key is not None and f"{small_scale_key}_k5" in scores_table.get(best_candidate_arm, {}):
        small_boot = bootstrap_vs_orig.get(best_candidate_arm, {}).get(f"{small_scale_key}_k5")
        if small_boot is not None:
            small_retention_ok = bool(small_boot["mean_diff"] >= float(th["pass_min_small_corpus_delta_cider"]))

    full_k5_ok = bool(
        boot_best_vs_orig_k5 is not None
        and boot_best_vs_orig_k5["mean_diff"] >= float(th["pass_min_full_k5_delta_vs_orig"])
        and ((not th["pass_require_ci95_excludes_zero_on_full"]) or boot_best_vs_orig_k5["ci95_strictly_positive"])
    )
    full_k7_ok = bool(
        boot_best_vs_orig_k7 is None
        or (
            boot_best_vs_orig_k7["mean_diff"] >= float(th["pass_min_full_k7_delta_vs_orig"])
            and ((not th["pass_require_ci95_excludes_zero_on_full"]) or boot_best_vs_orig_k7["ci95_strictly_positive"])
        )
    )
    beats_hub_ok = bool(boot_best_vs_hub_k5 is None or boot_best_vs_hub_k5["mean_diff"] > 0.0)
    beats_rep_ok = bool(boot_best_vs_replug_k5 is None or boot_best_vs_replug_k5["mean_diff"] > 0.0)

    passed = bool(
        small_retention_ok
        and full_k5_ok
        and full_k7_ok
        and ((not th["pass_must_beat_hubness_only_and_replug_on_full"]) or (beats_hub_ok and beats_rep_ok))
    )
    verdict = "GATE2_PASS" if passed else "GATE2_FAIL"

    best_meta = arm_artifacts[best_candidate_arm]["meta"]
    receipt: dict[str, Any] = {
        "schema_version": "uarcap_next_gen_gate2_receipt_v2_validity_fixed",
        "protocol_revision": V5_VALIDITY_REVISION,
        "cache_compat_salt": V5_CACHE_COMPAT_SALT,
        "completed_utc": utc_now_iso(),
        "media_isolation_binding": isolation_binding,
        "prerequisites_verified": {
            "gate0_verdict": prereqs["gate0"]["decision"]["verdict"],
            "gate1_verdict": prereqs["gate1"]["decision"]["verdict"],
        },
        "n_train_videos": len(train_items),
        "n_train_unique_sources": len(train_srcs),
        "n_dev_videos": len(dev_items),
        "n_dev_unique_sources": len(dev_srcs),
        "pool_size_used": eff_pool,
        "arms_evaluated": active_arms,
        "arm_checkpoints": {arm: arm_artifacts[arm]["meta"] for arm in active_arms},
        "best_arm_name": best_candidate_arm,
        "best_arm_checkpoint_path": best_meta["checkpoint_path"],
        "best_arm_checkpoint_sha256": best_meta["checkpoint_sha256"],
        "summary_cider_means": summary_means,
        "bootstrap_vs_orig": bootstrap_vs_orig,
        "component_pruning_report": pruning_report,
        "key_comparisons": {
            "best_vs_orig_full_k5": boot_best_vs_orig_k5,
            "best_vs_orig_full_k7": boot_best_vs_orig_k7,
            "best_vs_hubness_only_full_k5": boot_best_vs_hub_k5,
            "best_vs_replug_nll_full_k5": boot_best_vs_replug_k5,
            "best_vs_orig_small_k5": small_boot,
        },
        "decision": {
            "verdict": verdict,
            "allow_proceed_to_gate3": passed,
            "checks": {
                "small_retention_ok": small_retention_ok,
                "full_k5_ok": full_k5_ok,
                "full_k7_ok": full_k7_ok,
                "beats_hubness_only_ok": beats_hub_ok,
                "beats_replug_nll_ok": beats_rep_ok,
            },
            "thresholds_used": th,
        },
    }
    out_path = out_root / "GATE2_RETRIEVER_SHOOTOUT_RECEIPT.json"
    atomic_write_json(out_path, receipt)
    if ledger is not None:
        ledger.log_event("gate2_complete", {"verdict": verdict, "best_arm": best_candidate_arm})
        receipt["budget_ledger_snapshot"] = ledger.snapshot(output_dir_for_disk_audit=out_root)
        atomic_write_json(out_path, receipt)
    return receipt
