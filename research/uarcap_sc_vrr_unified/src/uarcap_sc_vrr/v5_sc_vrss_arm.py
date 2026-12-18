"""Real Validity-Fixed V5 `SC-VRSS` Arm Integration (`v5_sc_vrss_fixed`) for Unified Shootout.

Directly reuses the REAL validity-fixed V5 `SC-VRSS` model architecture, training objective,
and two-stage inference logic from `uarcap_next_gen` (`118c483f`):
  - `MultiAspectQueryAdapterTorch` (4-head visual patch Stage-1 query adapter)
  - `XCLIPStage2Conditioner` (real 2-layer `VideoSpecificPrompt` Stage-2 conditioning + patch_attn)
  - `VisualResidualSetSelectorTorch(ABLATION_PRESETS["sc_vrss_full"])` (real Stage-2 greedy selector)
  - `ChunkedCorpusScaleCalibrator` (`ScaleStatsBundle`: hubness_z + density_z)
  - `risk_averse_listwise_kl_torch` & `_compute_patch_salience`
  - `select_captions_with_gate2_arm`

Strictly NO approximation, NO empty stub, and NO mixing of `H_risk` / `U-SMI` into `v5_sc_vrss_fixed`:
trained strictly on the identical training sources, identical per-video `ExpansionCompetitionPool`,
identical epochs/lr/seed, and validity-fixed `steps_u_idf` marginal teacher supervision.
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

from .protocol import (
    SC_VRR_PROTOCOL_REVISION,
    SC_VRR_U_SMI_CACHE_SALT,
    V5_CACHE_COMPAT_SALT,
    V5_VALIDITY_REVISION,
    atomic_write_json,
    ensure_v5_validity_src_on_path,
    read_json,
    sha256_file,
    sha256_json,
    utc_now_iso,
)
from .xclip_features import MultiAspectVisualQuery

ensure_v5_validity_src_on_path()
from uarcap_next_gen.gate2_runner import (  # noqa: E402
    _compute_patch_salience,
    select_captions_with_gate2_arm,
)
from uarcap_next_gen.gpu_ledger import PersistentGPUBudgetLedger  # noqa: E402
from uarcap_next_gen.sc_vrss_torch import (  # noqa: E402
    ABLATION_PRESETS,
    ChunkedCorpusScaleCalibrator,
    MultiAspectQueryAdapterTorch,
    ScaleStatsBundle,
    VisualResidualSetSelectorTorch,
    XCLIPStage2Conditioner,
    risk_averse_listwise_kl_torch,
)
from uarcap_next_gen.server_loaders import safe_torch_load  # noqa: E402

V5_UNIFIED_CKPT_SCHEMA = "uarcap_v5_sc_vrss_fixed_unified_ckpt_v1"
V5_UNIFIED_ARM_META_SCHEMA = "uarcap_v5_sc_vrss_fixed_unified_meta_v1"


def compute_or_load_v5_scale_stats(
    *,
    E_source: np.ndarray,
    ref_query_bank: np.ndarray,
    nested_scale_rows: Mapping[str, np.ndarray],
    stats_dir: Path,
    chunk_size: int = 16384,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, ScaleStatsBundle]:
    """Compute or load real V5 `ScaleStatsBundle` (`hubness_z` + `density_z`) for every nested scale."""
    stats_dir.mkdir(parents=True, exist_ok=True)
    cal = ChunkedCorpusScaleCalibrator(
        k_hub=min(10, int(ref_query_bank.shape[0])),
        k_dens=16,
        n_anchors=4096,
        chunk_size=min(int(chunk_size), 16384),
        device=device,
        seed=int(seed),
    )
    out: dict[str, ScaleStatsBundle] = {}
    for s_key, act_rows in nested_scale_rows.items():
        pref = f"v5_scale_stats_{s_key}"
        npz_p = stats_dir / f"{pref}.npz"
        meta_p = stats_dir / f"{pref}_meta.json"
        act_arr = np.asarray(act_rows, dtype=np.int64)
        expected_sig = (
            sha256_json([int(len(act_arr)), int(act_arr[0]), int(act_arr[-1])]) if len(act_arr) > 0 else "empty"
        )
        if npz_p.exists() and meta_p.exists():
            loaded = ScaleStatsBundle.load(stats_dir, prefix=pref)
            if (
                int(loaded.metadata.get("n_active", -1)) == int(len(act_arr))
                and loaded.metadata.get("active_rows_sha256") == expected_sig
            ):
                out[s_key] = loaded
                continue
        bundle = cal.compute(E_source, ref_query_bank, active_row_indices=act_arr)
        bundle.save(stats_dir, prefix=pref)
        out[s_key] = bundle
    return out


def _load_or_compute_v5_pool_s2_features(
    *,
    video_id: str,
    q_vec: np.ndarray,
    I_mat: np.ndarray,
    pool_global_rows: Sequence[int],
    pool_local_in_large: Sequence[int],
    E_source: np.ndarray,
    large_v5_stats: ScaleStatsBundle,
    xclip_cond: XCLIPStage2Conditioner,
    cond_cache_dir: Path,
    ledger: PersistentGPUBudgetLedger | None = None,
    cur_vram_fn: Callable[[], float] | None = None,
) -> dict[str, np.ndarray]:
    """Compute or load real X-CLIP Stage-2 conditioning `(xclip_scores, conditioned_z, patch_attn)` on the exact pool."""
    cond_cache_dir.mkdir(parents=True, exist_ok=True)
    rows_sig = sha256_json([int(r) for r in pool_global_rows])
    npz_p = cond_cache_dir / f"{video_id}_v5_s2.npz"
    meta_p = cond_cache_dir / f"{video_id}_v5_s2_meta.json"
    if npz_p.exists() and meta_p.exists():
        meta = read_json(meta_p)
        if (
            meta.get("video_id") == str(video_id)
            and meta.get("pool_rows_sha256") == rows_sig
            and meta.get("v5_cache_compat_salt") == V5_CACHE_COMPAT_SALT
        ):
            data = np.load(npz_p)
            return {k: data[k] for k in data.files}

    t0 = time.perf_counter()
    g_rows_np = np.asarray(pool_global_rows, dtype=np.int64)
    l_locs_np = np.asarray(pool_local_in_large, dtype=np.int64)
    s2 = xclip_cond.score_candidates(E_source[g_rows_np], I_mat, q_vec)
    dt = time.perf_counter() - t0
    if ledger is not None:
        ledger.record_xclip_op(full_scan=False, gpu_sec=dt, peak_vram_gib=cur_vram_fn() if cur_vram_fn else 0.0)

    payload = {
        "xclip_scores": s2["xclip_scores"].detach().cpu().numpy().astype(np.float32),
        "conditioned_z": s2["conditioned_z"].detach().cpu().numpy().astype(np.float32),
        "patch_attn": s2["patch_attn"].detach().cpu().numpy().astype(np.float32),
        "hubness": large_v5_stats.hubness_z[l_locs_np].astype(np.float32),
        "density": large_v5_stats.density_z[l_locs_np].astype(np.float32),
    }
    np.savez(npz_p, **payload)
    atomic_write_json(
        meta_p,
        {
            "video_id": str(video_id),
            "pool_rows_sha256": rows_sig,
            "v5_cache_compat_salt": V5_CACHE_COMPAT_SALT,
            "n_candidates": int(len(g_rows_np)),
        },
    )
    return payload


def train_or_load_v5_sc_vrss_fixed_arm(
    *,
    train_queries_by_vid: Mapping[str, MultiAspectVisualQuery],
    teacher_records: Sequence[Mapping[str, Any]],
    E_source: np.ndarray,
    large_v5_stats: ScaleStatsBundle,
    xclip_cond: XCLIPStage2Conditioner,
    checkpoints_dir: Path,
    cond_cache_dir: Path,
    epochs: int = 8,
    lr: float = 2e-2,
    seed: int = 42,
    device: str | torch.device = "cpu",
    ledger: PersistentGPUBudgetLedger | None = None,
    cur_vram_fn: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Train or atomically resume-load REAL validity-fixed V5 `SC-VRSS` (`sc_vrss_full`) on unified pools."""
    if xclip_cond is None:
        raise ValueError("v5_sc_vrss_fixed requires a real XCLIPStage2Conditioner (approximations forbidden).")

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = checkpoints_dir / "v5_sc_vrss_fixed.pt"
    meta_p = checkpoints_dir / "v5_sc_vrss_fixed_meta.json"
    inprog_p = checkpoints_dir / "v5_sc_vrss_fixed_inprogress.pt"

    if ckpt_p.exists() and meta_p.exists():
        meta = read_json(meta_p)
        if (
            meta.get("completed") is True
            and meta.get("arm_name") == "v5_sc_vrss_fixed"
            and meta.get("schema_version") == V5_UNIFIED_ARM_META_SCHEMA
            and meta.get("v5_cache_compat_salt") == V5_CACHE_COMPAT_SALT
            and meta.get("cache_compat_salt") == SC_VRR_U_SMI_CACHE_SALT
        ):
            saved = safe_torch_load(ckpt_p, map_location="cpu")
            if (
                saved.get("schema_version") == V5_UNIFIED_CKPT_SCHEMA
                and saved.get("v5_cache_compat_salt") == V5_CACHE_COMPAT_SALT
                and saved.get("cache_compat_salt") == SC_VRR_U_SMI_CACHE_SALT
            ):
                if inprog_p.exists():
                    try:
                        inprog_p.unlink()
                    except OSError:
                        pass
                return {"checkpoint": saved, "summary": meta["summary"], "resumed": True}

    first_q = next(iter(train_queries_by_vid.values()))
    embed_dim = int(first_q.q_global.shape[-1])
    n_patches = int(first_q.I_patches.shape[-2])
    cfg = ABLATION_PRESETS["sc_vrss_full"]
    dev = torch.device(device)

    # Pre-extract/load real X-CLIP Stage-2 conditioning on the EXACT same training expansion pools!
    s2_by_vid: dict[str, dict[str, np.ndarray]] = {}
    for rec in teacher_records:
        vid = str(rec["video_id"])
        q = train_queries_by_vid[vid]
        s2_by_vid[vid] = _load_or_compute_v5_pool_s2_features(
            video_id=vid,
            q_vec=q.q_global.detach().cpu().numpy(),
            I_mat=q.I_patches.detach().cpu().numpy(),
            pool_global_rows=rec["pool_global_rows"],
            pool_local_in_large=rec["pool_local_in_large"],
            E_source=E_source,
            large_v5_stats=large_v5_stats,
            xclip_cond=xclip_cond,
            cond_cache_dir=cond_cache_dir,
            ledger=ledger,
            cur_vram_fn=cur_vram_fn,
        )

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    t0 = time.perf_counter()

    stage1 = MultiAspectQueryAdapterTorch(embed_dim=embed_dim, n_heads=4, n_patches=n_patches).to(dev)
    selector = VisualResidualSetSelectorTorch(cfg).to(dev)
    params: list[nn.Parameter] = list(selector.parameters()) + list(stage1.parameters())
    n_trainable = sum(p.numel() for p in params if p.requires_grad)
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=1e-4)

    loss_history: list[float] = []
    start_ep = 0
    arm_bwd_steps = 0

    if inprog_p.exists():
        ip = safe_torch_load(inprog_p, map_location=str(dev))
        if (
            ip.get("schema_version") == "uarcap_v5_sc_vrss_fixed_inprogress_v1"
            and ip.get("v5_cache_compat_salt") == V5_CACHE_COMPAT_SALT
            and ip.get("cache_compat_salt") == SC_VRR_U_SMI_CACHE_SALT
            and int(ip.get("total_epochs", -1)) == int(epochs)
        ):
            stage1.load_state_dict(ip["stage1_state_dict"])
            selector.load_state_dict(ip["selector_state_dict"])
            opt.load_state_dict(ip["optimizer_state_dict"])
            if ip.get("torch_rng_state") is not None:
                torch.set_rng_state(ip["torch_rng_state"].cpu())
            if ip.get("numpy_rng_state") is not None:
                ns = ip["numpy_rng_state"]
                np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), int(ns[2]), int(ns[3]), float(ns[4])))
            start_ep = int(ip.get("completed_epochs", 0))
            loss_history = list(ip.get("loss_history", []))
            arm_bwd_steps = int(ip.get("retriever_backward_steps_completed", 0))

    def _save_v5_inprogress(completed_ep: int) -> None:
        ns = np.random.get_state()
        ip_tmp = inprog_p.with_suffix(".pt.tmp")
        torch.save(
            {
                "schema_version": "uarcap_v5_sc_vrss_fixed_inprogress_v1",
                "protocol_revision": SC_VRR_PROTOCOL_REVISION,
                "v5_validity_revision": V5_VALIDITY_REVISION,
                "v5_cache_compat_salt": V5_CACHE_COMPAT_SALT,
                "cache_compat_salt": SC_VRR_U_SMI_CACHE_SALT,
                "arm_name": "v5_sc_vrss_fixed",
                "completed_epochs": int(completed_ep),
                "total_epochs": int(epochs),
                "stage1_state_dict": stage1.state_dict(),
                "selector_state_dict": selector.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "torch_rng_state": torch.get_rng_state().cpu(),
                "numpy_rng_state": [ns[0], ns[1].tolist(), int(ns[2]), int(ns[3]), float(ns[4])],
                "loss_history": list(loss_history),
                "retriever_backward_steps_completed": int(arm_bwd_steps),
            },
            ip_tmp,
        )
        ip_tmp.replace(inprog_p)

    stage1.train()
    selector.train()

    for ep_idx in range(start_ep, int(epochs)):
        ep_losses: list[float] = []
        for rec in teacher_records:
            vid = str(rec["video_id"])
            q = train_queries_by_vid[vid]
            g_rows = rec["pool_global_rows"]
            feats = s2_by_vid[vid]

            xc_t = torch.as_tensor(feats["xclip_scores"], dtype=torch.float32, device=dev)
            hub_t = torch.as_tensor(feats["hubness"], dtype=torch.float32, device=dev)
            den_t = torch.as_tensor(feats["density"], dtype=torch.float32, device=dev)
            z_t = F.normalize(torch.as_tensor(feats["conditioned_z"], dtype=torch.float32, device=dev), p=2, dim=-1)
            pa_t = torch.as_tensor(feats["patch_attn"], dtype=torch.float32, device=dev)
            sim_mat = torch.matmul(z_t, z_t.transpose(0, 1))

            q_t = q.q_global.to(device=dev, dtype=torch.float32)
            I_t = q.I_patches.to(device=dev, dtype=torch.float32)
            patch_sal = _compute_patch_salience(I_t)

            # Real differentiable Stage-1 score over the exact unified candidate pool (identical to gate2_runner.py)
            E_cand = F.normalize(
                torch.as_tensor(np.asarray(E_source[g_rows], dtype=np.float32), device=dev),
                p=2,
                dim=-1,
            )
            aspect_q, _ = stage1.compute_aspect_queries(q_t, I_t, use_multiaspect=True)  # [H, D]
            s1_mat = torch.matmul(aspect_q, E_cand.transpose(0, 1)) - stage1.hub_weight * hub_t.unsqueeze(0)
            s1_t = s1_mat.max(dim=0).values

            opt.zero_grad(set_to_none=True)
            step_losses: list[torch.Tensor] = []
            # Strictly use validity-fixed `steps_u_idf` (NEVER `steps_u_smi` / `H_risk`!)
            for st_obj in rec["steps_u_idf"]:
                pref = [int(x) for x in st_obj["prefix"]]
                marg_full = torch.tensor(st_obj["marginal_u"], dtype=torch.float32, device=dev)
                if "scored_local" in st_obj and st_obj["scored_local"]:
                    cands = [int(x) for x in st_obj["scored_local"]]
                else:
                    cands = [i for i in range(int(marg_full.shape[0])) if i not in pref]
                if len(cands) < 2:
                    continue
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
                step_losses.append(risk_averse_listwise_kl_torch(all_sc[cand_idx], marg_full[cand_idx]))
            if not step_losses:
                continue
            loss = torch.stack(step_losses).mean()
            vram_now = cur_vram_fn() if cur_vram_fn else 0.0
            if ledger is not None:
                ledger.reserve_retriever_backward_step(arm_name="v5_sc_vrss_fixed", current_vram_gib=vram_now)
            tb = time.perf_counter()
            try:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()
            except Exception as exc:
                if ledger is not None:
                    ledger.record_retriever_backward_failure(
                        f"{type(exc).__name__}:{exc}",
                        arm_name="v5_sc_vrss_fixed",
                        peak_vram_gib=cur_vram_fn() if cur_vram_fn else 0.0,
                    )
                _save_v5_inprogress(ep_idx)
                raise
            dt_bwd = time.perf_counter() - tb
            arm_bwd_steps += 1
            if ledger is not None:
                ledger.record_retriever_backward_completion(dt_bwd, cur_vram_fn() if cur_vram_fn else 0.0)
            ep_losses.append(float(loss.item()))
        loss_history.append(round(float(np.mean(ep_losses)), 6) if ep_losses else 0.0)
        _save_v5_inprogress(ep_idx + 1)
        if ledger is not None:
            ledger.save()

    stage1.eval()
    selector.eval()
    train_sec = round(time.perf_counter() - t0, 4)

    summary = {
        "arm_name": "v5_sc_vrss_fixed",
        "model_family": "v5_sc_vrss_fixed",
        "model_type": "sc_vrss",
        "teacher_signal": "steps_u_idf_validity_fixed_no_hrisk",
        "n_trainable_params": int(n_trainable),
        "stage1_n_heads": 4,
        "stage1_hub_weight": round(float(stage1.hub_weight.detach().item()), 6),
        "weights_summary": selector.export_weights_summary(),
        "epochs": int(epochs),
        "retriever_backward_steps": int(arm_bwd_steps),
        "llm_backward_steps": 0,
        "train_sec": train_sec,
        "loss_history": loss_history,
    }
    ckpt_payload = {
        "schema_version": V5_UNIFIED_CKPT_SCHEMA,
        "protocol_revision": SC_VRR_PROTOCOL_REVISION,
        "v5_validity_revision": V5_VALIDITY_REVISION,
        "v5_cache_compat_salt": V5_CACHE_COMPAT_SALT,
        "cache_compat_salt": SC_VRR_U_SMI_CACHE_SALT,
        "arm_name": "v5_sc_vrss_fixed",
        "model_type": "sc_vrss",
        "ablation_cfg": asdict(cfg),
        "embed_dim": embed_dim,
        "n_patches": n_patches,
        "stage1_state_dict": stage1.state_dict(),
        "selector_state_dict": selector.state_dict(),
        "summary": summary,
    }

    tmp_p = ckpt_p.with_suffix(".pt.tmp")
    torch.save(ckpt_payload, tmp_p)
    tmp_p.replace(ckpt_p)
    if inprog_p.exists():
        try:
            inprog_p.unlink()
        except OSError:
            pass

    meta = {
        "schema_version": V5_UNIFIED_ARM_META_SCHEMA,
        "protocol_revision": SC_VRR_PROTOCOL_REVISION,
        "v5_validity_revision": V5_VALIDITY_REVISION,
        "v5_cache_compat_salt": V5_CACHE_COMPAT_SALT,
        "cache_compat_salt": SC_VRR_U_SMI_CACHE_SALT,
        "completed": True,
        "completed_utc": utc_now_iso(),
        "arm_name": "v5_sc_vrss_fixed",
        "checkpoint_path": str(ckpt_p),
        "checkpoint_sha256": sha256_file(ckpt_p),
        "summary": summary,
    }
    atomic_write_json(meta_p, meta)
    return {"checkpoint": ckpt_payload, "summary": summary, "resumed": False}


@torch.no_grad()
def select_rows_with_v5_sc_vrss_fixed(
    *,
    v5_checkpoint: Mapping[str, Any],
    query: MultiAspectVisualQuery,
    E_source: np.ndarray,
    scale_stats: ScaleStatsBundle,
    xclip_cond: XCLIPStage2Conditioner,
    caption_lookup_fn: Callable[[int], str],
    k: int = 5,
    pool_size: int = 128,
    chunk_size: int = 16384,
    device: str | torch.device = "cpu",
) -> list[int]:
    """Run real V5 Stage-1 + Stage-2 inference via `select_captions_with_gate2_arm`."""
    res = select_captions_with_gate2_arm(
        arm_checkpoint=v5_checkpoint,
        q_vec=query.q_global.detach().cpu().numpy(),
        I_mat=query.I_patches.detach().cpu().numpy(),
        E_source=E_source,
        scale_stats=scale_stats,
        xclip_cond=xclip_cond,
        caption_lookup_fn=caption_lookup_fn,
        k=int(k),
        pool_size=min(int(pool_size), int(len(scale_stats.active_row_indices))),
        chunk_size=min(int(chunk_size), 32768),
        device=device,
    )
    return [int(r) for r in res["global_e_indices"]]
