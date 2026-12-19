"""Production Server Execution Runner & Budget/Protocol Accounting for `Scale-QDPP` (`Scale-SetDPO + DAgger`).

Designed to plug directly into the existing Ubuntu A6000 runtime (`uarcap_next_gen.server_loaders`,
`EVCapPromptBuilder`, `SharedBeam5GenerationCache`, `v42_ptb_scorer`) AFTER S4 `v2_1_pdqx` completes,
WITHOUT modifying V4.2, SC-VRR, Fixed-V5, or VBF-Scale frozen code or running unauthorized GPU compute!
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from .loo_mbr_optional import build_loo_short_views, select_pure_consensus_mbr
from .qdpp_model import (
    CorpusGeometryStats,
    ScaleQDPPConfig,
    ScaleQDPPNet,
    compute_pool_local_density_z,
)
from .set_dpo_trainer import (
    QueryRolloutRecord,
    ScaleSetDPOConfig,
    build_structured_multiscale_slates,
    source_grouped_oof_model_selection,
    train_scale_setdpo_with_dagger,
)


SEALED_TEST_MIN_VIDEO_NUM = 7010
SCALE_QDPP_CACHE_SCHEMA = "uarcap_scale_qdpp_beam5_cache_v1"
SCALE_QDPP_PROTOCOL_VERSION = "uarcap_scale_qdpp_v1_20261220"


@dataclass(frozen=True)
class ScaleQDPPServerBudgetPlan:
    mode: str
    n_train_sources: int
    n_slates_per_train_query: int
    n_dagger_extra_per_query: float
    n_dev_sources: int
    n_eval_arms: int
    mean_beam5_sec_measured_a6000: float = 0.345
    estimated_train_decodes: int = 0
    estimated_dagger_decodes: int = 0
    estimated_eval_decodes: int = 0
    estimated_total_decodes: int = 0
    estimated_gpu_minutes: float = 0.0
    max_llm_backward_steps: int = 0
    max_retriever_backward_steps: int = 1024
    max_vram_gib: float = 42.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_a6000_budget_plan(
    *,
    mode: str = "minimal_discriminating_128",
    n_train_sources: int = 128,
    n_slates_per_train_query: int = 7,
    n_dev_sources: int = 128,
    n_eval_arms: int = 6,
    mean_beam5_sec: float = 0.345,
) -> ScaleQDPPServerBudgetPlan:
    """Honest A6000 GPU budget projection grounded in real measured `bf373e5d` timing (0.340-0.356s/decode)."""
    tr_dec = int(n_train_sources) * int(n_slates_per_train_query)
    dag_dec = int(n_train_sources)  # worst-case 1 new on-policy decode per training source
    ev_dec = int(n_dev_sources) * int(n_eval_arms)
    tot_dec = tr_dec + dag_dec + ev_dec
    gpu_min = (float(tot_dec) * float(mean_beam5_sec)) / 60.0
    return ScaleQDPPServerBudgetPlan(
        mode=str(mode),
        n_train_sources=int(n_train_sources),
        n_slates_per_train_query=int(n_slates_per_train_query),
        n_dagger_extra_per_query=1.0,
        n_dev_sources=int(n_dev_sources),
        n_eval_arms=int(n_eval_arms),
        mean_beam5_sec_measured_a6000=float(mean_beam5_sec),
        estimated_train_decodes=tr_dec,
        estimated_dagger_decodes=dag_dec,
        estimated_eval_decodes=ev_dec,
        estimated_total_decodes=tot_dec,
        estimated_gpu_minutes=round(gpu_min, 2),
        max_llm_backward_steps=0,
        max_retriever_backward_steps=1024,
        max_vram_gib=42.0,
    )


def assert_strict_source_disjoint_and_unsealed(
    train_vids: Sequence[str],
    eval_vids: Sequence[str],
    video_to_source: Mapping[str, str],
    *,
    allow_sealed_final_eval: bool = False,
) -> dict[str, Any]:
    """Fail-closed source isolation & sealed-test guard (`IDs >= 7010` forbidden during train/dev/OOF!)."""
    import re

    def _vid_num(v: str) -> int:
        m = re.search(r"(\d+)", str(v))
        return int(m.group(1)) if m else -1

    sealed_tr = [v for v in train_vids if _vid_num(v) >= SEALED_TEST_MIN_VIDEO_NUM]
    if sealed_tr:
        raise RuntimeError(f"SEALED_TEST_LEAK_IN_TRAIN: {sealed_tr[:5]}")
    if not allow_sealed_final_eval:
        sealed_ev = [v for v in eval_vids if _vid_num(v) >= SEALED_TEST_MIN_VIDEO_NUM]
        if sealed_ev:
            raise RuntimeError(f"SEALED_TEST_LEAK_IN_DEV_EVAL: {sealed_ev[:5]}")

    tr_src = {str(video_to_source[v]) for v in train_vids}
    ev_src = {str(video_to_source[v]) for v in eval_vids}
    overlap = tr_src & ev_src
    if overlap:
        raise RuntimeError(f"SOURCE_LEAKAGE_DETECTED: {len(overlap)} shared sources, e.g. {sorted(overlap)[:5]}")
    return {
        "n_train_vids": len(train_vids),
        "n_train_sources": len(tr_src),
        "n_eval_vids": len(eval_vids),
        "n_eval_sources": len(ev_src),
        "source_disjoint_verified": True,
        "sealed_test_clean": not allow_sealed_final_eval,
    }


def verify_s4_isolation_receipt_strict(
    receipt_path: str | Path,
    *,
    allowed_protocols: Sequence[str] = ("v2_1_pdqx",),
) -> dict[str, Any]:
    """Fail-closed verification of S4 `receipt_pdq_isolation.json` before any external 1M pool run."""
    p = Path(receipt_path)
    if not p.exists():
        raise FileNotFoundError(f"S4_ISOLATION_RECEIPT_MISSING: {p}")
    rec = json.loads(p.read_text(encoding="utf-8"))
    status = str(rec.get("status", ""))
    proto = str(rec.get("isolation_protocol", ""))
    if status != "ISOLATION_VERIFIED":
        raise RuntimeError(f"S4_ISOLATION_NOT_VERIFIED: status={status!r}")
    if proto not in set(allowed_protocols):
        raise RuntimeError(f"S4_ISOLATION_PROTOCOL_MISMATCH: got {proto!r}, expected one of {list(allowed_protocols)}")
    if rec.get("mih_100pct_recall_verified") is not True:
        raise RuntimeError("S4_MIH_RECALL_NOT_VERIFIED")
    return {
        "verified": True,
        "status": status,
        "isolation_protocol": proto,
        "receipt_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
    }


def compute_strict_beam5_cache_key(
    *,
    video_id: str,
    ordered_evidence_captions: Sequence[str],
    model_identity_tag: str,
    prompt_template_sha256: str,
    beam_cfg_dict: Mapping[str, Any],
    refs_sha256: str,
    scorer_df_sha256: str,
) -> str:
    """7-axis collision-free cache key ensuring incompatible decodes/orders/scorers are NEVER reused."""
    payload = {
        "schema": SCALE_QDPP_CACHE_SCHEMA,
        "video_id": str(video_id),
        "ordered_captions": [" ".join(str(c).splitlines()).strip() for c in ordered_evidence_captions],
        "model_identity_tag": str(model_identity_tag),
        "prompt_template_sha256": str(prompt_template_sha256),
        "beam_cfg": dict(sorted((str(k), v) for k, v in beam_cfg_dict.items())),
        "refs_sha256": str(refs_sha256),
        "scorer_df_sha256": str(scorer_df_sha256),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def source_clustered_paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    source_ids: Sequence[str],
    *,
    n_boot: int = 10000,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Exact source-clustered paired bootstrap CI (`A - B`) respecting video source dependence."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if len(a) != len(b) or len(a) != len(source_ids) or len(a) == 0:
        raise ValueError("Mismatched or empty arrays for paired bootstrap.")
    by_src: dict[str, list[int]] = {}
    for i, s in enumerate(source_ids):
        by_src.setdefault(str(s), []).append(i)
    clusters = list(by_src.values())
    n_c = len(clusters)
    diff = a - b
    obs_diff = float(diff.mean())
    rng = np.random.default_rng(int(seed))
    boot_diffs = np.empty(int(n_boot), dtype=np.float64)
    # Cluster sums & counts for fast O(n_boot * n_c) vectorized bootstrap
    c_sums = np.array([float(diff[idxs].sum()) for idxs in clusters], dtype=np.float64)
    c_cnts = np.array([float(len(idxs)) for idxs in clusters], dtype=np.float64)
    draws = rng.integers(0, n_c, size=(int(n_boot), n_c))
    boot_diffs = c_sums[draws].sum(axis=1) / np.maximum(c_cnts[draws].sum(axis=1), 1.0)
    lo, hi = float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))
    p_one = float(np.mean(boot_diffs <= 0.0))
    p_two = float(2.0 * min(np.mean(boot_diffs <= 0.0), np.mean(boot_diffs >= 0.0)))
    return {
        "n_videos": len(a),
        "n_unique_sources": n_c,
        "mean_a": round(float(a.mean()), 6),
        "mean_b": round(float(b.mean()), 6),
        "mean_diff": round(obs_diff, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "ci95_strictly_positive": bool(lo > 0.0),
        "p_one_sided_a_gt_b": round(p_one, 6),
        "p_two_sided": round(min(1.0, p_two), 6),
    }


def evaluate_all_arms_on_queries(
    *,
    model_9scalar: ScaleQDPPNet,
    eval_records: Sequence[QueryRolloutRecord],
    decode_and_score_fn: Callable[[QueryRolloutRecord, list[int]], tuple[str, float]],
    model_adapter: ScaleQDPPNet | None = None,
    include_optional_loo_mbr: bool = False,
    ngram_idf: Mapping[tuple[str, ...], float] | None = None,
) -> dict[str, Any]:
    """Run fair matched-pool evaluation across all core baselines + `Scale-QDPP` + optional ablations."""
    arms_scores: dict[str, list[float]] = {
        "small_orig_k5": [],
        "large_raw_k5": [],
        "large_raw_k7": [],
        "qb_norm_k5": [],
        "qb_norm_mmr_k5": [],
        "scale_qdpp_9scalar_k5": [],
        "scale_qdpp_9scalar_adak": [],
    }
    if model_adapter is not None:
        arms_scores["scale_qdpp_adapter_adak"] = []
    if include_optional_loo_mbr:
        arms_scores["scale_qdpp_opt_loo_mbr"] = []

    adak_counts: list[int] = []
    source_ids = [r.source_id for r in eval_records]

    with torch.no_grad():
        for rec in eval_records:
            E = rec.pool_embs_unit.cpu().numpy()
            q = rec.q_unit.cpu().numpy()
            zh = rec.z_hub.cpu().numpy()
            sims = E @ q
            z_s = (sims - float(sims.mean())) / (float(sims.std()) + 1e-6)
            sm_idx = np.where(rec.is_small_mask)[0]
            M = len(sims)

            s_sm = sm_idx[np.argsort(-sims[sm_idx])[: min(5, len(sm_idx))]].tolist() if len(sm_idx) > 0 else np.argsort(-sims)[: min(5, M)].tolist()
            s_raw5 = np.argsort(-sims)[: min(5, M)].tolist()
            s_raw7 = np.argsort(-sims)[: min(7, M)].tolist()
            s_qb5 = np.argsort(-(z_s - 0.55 * zh))[: min(5, M)].tolist()
            # QB-Norm + MMR baseline
            s_mmr: list[int] = []
            used: set[int] = set()
            for _ in range(min(5, M)):
                sc = z_s - 0.55 * zh
                if s_mmr:
                    sc = sc - 1.20 * (E @ E[s_mmr].T).max(axis=1)
                for ui in used:
                    sc[ui] = -1e9
                bi = int(np.argmax(sc))
                s_mmr.append(bi)
                used.add(bi)

            sel_k5 = model_9scalar.select_slate(
                q_unit=rec.q_unit,
                pool_embs_unit=rec.pool_embs_unit,
                z_hub=rec.z_hub,
                cap_tokens=rec.cap_tokens,
                z_dens=rec.z_dens,
                mu_corpus_unit=rec.mu_corpus_unit,
                temporal_windows=rec.temporal_windows,
                window_weights=rec.window_weights,
                fixed_k=5,
            )["selected_indices"]
            sel_ada_info = model_9scalar.select_slate(
                q_unit=rec.q_unit,
                pool_embs_unit=rec.pool_embs_unit,
                z_hub=rec.z_hub,
                cap_tokens=rec.cap_tokens,
                z_dens=rec.z_dens,
                mu_corpus_unit=rec.mu_corpus_unit,
                temporal_windows=rec.temporal_windows,
                window_weights=rec.window_weights,
            )
            sel_ada = sel_ada_info["selected_indices"]
            adak_counts.append(len(sel_ada))

            arms_scores["small_orig_k5"].append(decode_and_score_fn(rec, s_sm)[1])
            arms_scores["large_raw_k5"].append(decode_and_score_fn(rec, s_raw5)[1])
            arms_scores["large_raw_k7"].append(decode_and_score_fn(rec, s_raw7)[1])
            arms_scores["qb_norm_k5"].append(decode_and_score_fn(rec, s_qb5)[1])
            arms_scores["qb_norm_mmr_k5"].append(decode_and_score_fn(rec, s_mmr)[1])
            arms_scores["scale_qdpp_9scalar_k5"].append(decode_and_score_fn(rec, sel_k5)[1])
            arms_scores["scale_qdpp_9scalar_adak"].append(decode_and_score_fn(rec, sel_ada)[1])

            if model_adapter is not None:
                sel_adp = model_adapter.select_slate(
                    q_unit=rec.q_unit,
                    pool_embs_unit=rec.pool_embs_unit,
                    z_hub=rec.z_hub,
                    cap_tokens=rec.cap_tokens,
                    z_dens=rec.z_dens,
                    mu_corpus_unit=rec.mu_corpus_unit,
                    temporal_windows=rec.temporal_windows,
                    window_weights=rec.window_weights,
                )["selected_indices"]
                arms_scores["scale_qdpp_adapter_adak"].append(decode_and_score_fn(rec, sel_adp)[1])

            if include_optional_loo_mbr:
                views = build_loo_short_views(sel_k5)
                hyps_and_sc = [decode_and_score_fn(rec, v) for v in views]
                mbr = select_pure_consensus_mbr([h for h, _ in hyps_and_sc], ngram_idf=ngram_idf)
                arms_scores["scale_qdpp_opt_loo_mbr"].append(hyps_and_sc[int(mbr["selected_index"])][1])

    means = {k: round(float(np.mean(v)), 6) for k, v in arms_scores.items()}
    comparisons = {
        "adak_vs_small_orig_k5": source_clustered_paired_bootstrap_ci(
            arms_scores["scale_qdpp_9scalar_adak"], arms_scores["small_orig_k5"], source_ids
        ),
        "adak_vs_large_raw_k5": source_clustered_paired_bootstrap_ci(
            arms_scores["scale_qdpp_9scalar_adak"], arms_scores["large_raw_k5"], source_ids
        ),
        "adak_vs_qb_norm_mmr_k5": source_clustered_paired_bootstrap_ci(
            arms_scores["scale_qdpp_9scalar_adak"], arms_scores["qb_norm_mmr_k5"], source_ids
        ),
        "adak_vs_fixed_k5": source_clustered_paired_bootstrap_ci(
            arms_scores["scale_qdpp_9scalar_adak"], arms_scores["scale_qdpp_9scalar_k5"], source_ids
        ),
    }
    return {
        "schema_version": SCALE_QDPP_PROTOCOL_VERSION,
        "n_eval_queries": len(eval_records),
        "mean_adak": round(float(np.mean(adak_counts)), 4) if adak_counts else 0.0,
        "arm_mean_cider_x100": means,
        "paired_bootstrap": comparisons,
    }
