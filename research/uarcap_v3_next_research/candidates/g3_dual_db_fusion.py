"""Work Package G3 (Priority A): MSR-VTT + VideoUFO Dual-Database Complementary Retrieval Module.

Motivation (Verified Full-Test Case Diagnostics):
    - VideoUFO provides reference words missing from MSR-VTT on 2,227 test videos.
    - MSR-VTT provides reference words missing from VideoUFO on 2,364 test videos.
    - CAVEAT: Lexical complementarity does NOT prove dual-DB captioning gain until empirically tested!

CRITICAL ENGINEERING SAFEGUARD (Anti-Scale-Mixing Guard):
    Raw MSR-VTT similarity scores live on a logit scale (~24–32), whereas VideoUFO X-CLIP cosine
    scores live on a cosine scale (~0.18–0.36). Directly sorting raw combined scores would cause
    MSR-VTT to dominate 100% of slots silently! This module explicitly detects & FORBIDS raw
    uncalibrated score mixing and supports ONLY:
      1. `fixed_ratio_mix` (deterministic slot quota, e.g. 3 MSR-VTT + 2 VideoUFO)
      2. `within_db_rank_fusion_rrf` (scale-invariant Reciprocal Rank Fusion)
      3. `dev300_calibrated_score_fusion` (per-DB z-score calibration frozen on dev300!)
      4. `cross_db_dedup_fusion` (rank fusion + cross-DB lexical deduplication)
      5. `dual_db_plus_frozen_qfes` (calibrated fusion followed by frozen QFES callable)
      6. `query_level_source_routing` (routes query to MSR-VTT / VideoUFO / hybrid via dev300-calibrated stats)

Strict Isolation: `ENABLED_BY_DEFAULT = False`, `NOT_AUTHORIZED_FOR_PRODUCTION`, ZERO test-GT usage!
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

ENABLED_BY_DEFAULT = False
PRODUCTION_AUTHORIZATION_STATUS = "NOT_AUTHORIZED_FOR_PRODUCTION"

_STOP = frozenset({"a", "an", "the", "is", "are", "in", "on", "at", "to", "of", "with", "by", "and", "or"})
_WORD_RE = re.compile(r"[a-zA-Z]+")


@dataclass(frozen=True)
class DualDBCalibrationStats:
    """Frozen per-database score distribution statistics computed STRICTLY on dev300."""
    msrvtt_mean: float
    msrvtt_std: float
    videoufo_mean: float
    videoufo_std: float
    calibration_split: str = "dev300"


@dataclass(frozen=True)
class G3DualDBConfig:
    enabled: bool = False  # Strictly disabled by default!
    mode: str = "within_db_rank_fusion_rrf"
    k: int = 5
    msrvtt_quota: int = 3  # Used in fixed_ratio_mix
    rrf_c: float = 60.0
    msrvtt_weight: float = 0.55
    dedup_jaccard_threshold: float = 0.72
    routing_z_margin: float = 0.60


def _content_set(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(str(text).lower()) if len(w) > 2 and w not in _STOP}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / float(len(a | b))


def detect_cross_db_scale_mismatch(
    msrvtt_scores: Sequence[float],
    videoufo_scores: Sequence[float],
    ratio_threshold: float = 3.0,
) -> dict[str, Any]:
    """Detect logit-vs-cosine scale mismatch (e.g., ~26 vs ~0.26) so raw mixing is forbidden."""
    m_med = float(np.median([abs(float(x)) for x in msrvtt_scores])) if msrvtt_scores else 0.0
    v_med = float(np.median([abs(float(x)) for x in videoufo_scores])) if videoufo_scores else 0.0
    ratio = (max(m_med, v_med) / max(min(m_med, v_med), 1e-9)) if (m_med > 0 and v_med > 0) else 1.0
    return {
        "msrvtt_median_abs": round(m_med, 5),
        "videoufo_median_abs": round(v_med, 5),
        "scale_ratio": round(ratio, 3),
        "scale_mismatch_detected": ratio >= ratio_threshold,
        "raw_score_mixing_forbidden": ratio >= ratio_threshold,
    }


def fit_dev300_score_calibration(
    dev_msrvtt_scores: Sequence[float],
    dev_videoufo_scores: Sequence[float],
    split_name: str = "dev300",
) -> DualDBCalibrationStats:
    """Fit z-score normalization statistics strictly on dev300 (NEVER on test2690/test2990!)."""
    if "test" in split_name.lower():
        raise ValueError(f"FORBIDDEN_TEST_CALIBRATION: cannot fit dual-DB calibration on '{split_name}'")
    m_arr = np.asarray(list(dev_msrvtt_scores), dtype=np.float64)
    v_arr = np.asarray(list(dev_videoufo_scores), dtype=np.float64)
    return DualDBCalibrationStats(
        msrvtt_mean=float(np.mean(m_arr)),
        msrvtt_std=max(float(np.std(m_arr)), 1e-6),
        videoufo_mean=float(np.mean(v_arr)),
        videoufo_std=max(float(np.std(v_arr)), 1e-6),
        calibration_split=split_name,
    )


def fuse_dual_database_candidates(
    *,
    query_id: str,
    msrvtt_candidates: Sequence[Mapping[str, Any]],
    videoufo_candidates: Sequence[Mapping[str, Any]],
    config: G3DualDBConfig,
    calibration: DualDBCalibrationStats | None = None,
    frozen_qfes_fn: Callable[[Sequence[str], Sequence[str]], list[str]] | None = None,
) -> dict[str, Any]:
    """Execute one of the 6 scale-safe dual-database fusion strategies with full provenance trace."""
    if config.mode == "dual_db_plus_frozen_qfes" and frozen_qfes_fn is None:
        # Fixes I01 (P2): nominal fusion+QFES mode MUST NEVER silently skip QFES when callback is missing!
        raise ValueError("MISSING_REQUIRED_CALLBACK: mode='dual_db_plus_frozen_qfes' requires a non-None `frozen_qfes_fn`.")

    m_pool = [
        {
            "caption": str(e["caption"]).strip(),
            "raw_score": float(e.get("score", 0.0)),
            "clip_ids": list(e.get("clip_ids", [])),
            "source_db": "msrvtt_orig",
            "db_rank": i + 1,
        }
        for i, e in enumerate(msrvtt_candidates[:20])
    ]
    v_pool = [
        {
            "caption": str(e["caption"]).strip(),
            "raw_score": float(e.get("score", 0.0)),
            "clip_ids": list(e.get("clip_ids", [])),
            "source_db": "videoufo_full",
            "db_rank": i + 1,
        }
        for i, e in enumerate(videoufo_candidates[:20])
    ]
    scale_audit = detect_cross_db_scale_mismatch(
        [x["raw_score"] for x in m_pool],
        [x["raw_score"] for x in v_pool],
    )

    k = int(config.k)
    selected: list[dict[str, Any]] = []
    routing_decision = "hybrid"

    if config.mode == "fixed_ratio_mix":
        m_take = min(config.msrvtt_quota, k, len(m_pool))
        v_take = min(k - m_take, len(v_pool))
        # Interleave so both sources contribute across early prompt positions
        mi = vi = 0
        while len(selected) < m_take + v_take:
            if mi < m_take:
                selected.append(m_pool[mi])
                mi += 1
            if vi < v_take and len(selected) < m_take + v_take:
                selected.append(v_pool[vi])
                vi += 1

    elif config.mode in {"within_db_rank_fusion_rrf", "cross_db_dedup_fusion", "dual_db_plus_frozen_qfes"}:
        # Fixes I01 (P2): genuine Reciprocal Rank Fusion summing w/(c+rank) per canonical caption key across BOTH DBs!
        agg_by_key: dict[str, dict[str, Any]] = {}
        for item, weight in (
            [(it, config.msrvtt_weight) for it in m_pool]
            + [(it, 1.0 - config.msrvtt_weight) for it in v_pool]
        ):
            ckey = item["caption"].lower()
            contrib = weight / (config.rrf_c + item["db_rank"])
            if ckey not in agg_by_key:
                agg_by_key[ckey] = {
                    **item,
                    "fusion_score": contrib,
                    "contributing_dbs": [item["source_db"]],
                    "best_db_rank": item["db_rank"],
                }
            else:
                agg_by_key[ckey]["fusion_score"] += contrib
                if item["source_db"] not in agg_by_key[ckey]["contributing_dbs"]:
                    agg_by_key[ckey]["contributing_dbs"].append(item["source_db"])
                agg_by_key[ckey]["best_db_rank"] = min(agg_by_key[ckey]["best_db_rank"], item["db_rank"])
        scored_all = sorted(
            agg_by_key.values(),
            key=lambda x: (-x["fusion_score"], x["best_db_rank"], x["source_db"], x["caption"]),
        )

        use_dedup = config.mode in {"cross_db_dedup_fusion", "dual_db_plus_frozen_qfes"}
        chosen_sets: list[set[str]] = []
        for cand in scored_all:
            wset = _content_set(cand["caption"])
            if use_dedup and any(_jaccard(wset, prev) >= config.dedup_jaccard_threshold for prev in chosen_sets):
                continue
            chosen_sets.append(wset)
            selected.append(cand)
            if len(selected) >= k:
                break

    elif config.mode == "dev300_calibrated_score_fusion":
        if calibration is None:
            raise ValueError("dev300_calibrated_score_fusion requires frozen DualDBCalibrationStats from dev300!")
        scored_all = []
        for item in m_pool:
            z = (item["raw_score"] - calibration.msrvtt_mean) / calibration.msrvtt_std
            scored_all.append({**item, "z_score": round(z, 5), "fusion_score": config.msrvtt_weight * z})
        for item in v_pool:
            z = (item["raw_score"] - calibration.videoufo_mean) / calibration.videoufo_std
            scored_all.append({**item, "z_score": round(z, 5), "fusion_score": (1.0 - config.msrvtt_weight) * z})
        scored_all.sort(key=lambda x: (-x["fusion_score"], x["db_rank"]))
        seen_exact = set()
        for cand in scored_all:
            low = cand["caption"].lower()
            if low in seen_exact:
                continue
            seen_exact.add(low)
            selected.append(cand)
            if len(selected) >= k:
                break

    elif config.mode == "query_level_source_routing":
        if calibration is None:
            raise ValueError("query_level_source_routing requires frozen DualDBCalibrationStats from dev300!")
        m_top1_z = ((m_pool[0]["raw_score"] - calibration.msrvtt_mean) / calibration.msrvtt_std) if m_pool else -9.0
        v_top1_z = ((v_pool[0]["raw_score"] - calibration.videoufo_mean) / calibration.videoufo_std) if v_pool else -9.0
        if (m_top1_z - v_top1_z) >= config.routing_z_margin:
            routing_decision = "route_msrvtt_only"
            selected = list(m_pool[:k])
        elif (v_top1_z - m_top1_z) >= config.routing_z_margin:
            routing_decision = "route_videoufo_only"
            selected = list(v_pool[:k])
        else:
            routing_decision = "route_hybrid_rrf"
            sub_cfg = G3DualDBConfig(enabled=config.enabled, mode="cross_db_dedup_fusion", k=k, msrvtt_weight=config.msrvtt_weight, rrf_c=config.rrf_c)
            sub_res = fuse_dual_database_candidates(
                query_id=query_id, msrvtt_candidates=msrvtt_candidates, videoufo_candidates=videoufo_candidates, config=sub_cfg
            )
            selected = sub_res["selected_entries"]
    else:
        raise ValueError(f"Unsupported G3 dual-DB mode: {config.mode}")

    final_captions = [x["caption"] for x in selected]
    qfes_applied = False
    if config.mode == "dual_db_plus_frozen_qfes":
        assert frozen_qfes_fn is not None
        # Fixes I01 (P2): pass full combined 20+20 pool so every selected host caption is present in pool_all
        pool_all = [x["caption"] for x in m_pool] + [x["caption"] for x in v_pool]
        final_captions = list(frozen_qfes_fn(pool_all, final_captions))
        if len(final_captions) != len(selected):
            raise ValueError(
                f"QFES_CALLBACK_COUNT_MISMATCH: expected {len(selected)} filtered captions, got {len(final_captions)}"
            )
        qfes_applied = True

    n_msrvtt = sum(1 for x in selected if x["source_db"] == "msrvtt_orig")
    n_videoufo = sum(1 for x in selected if x["source_db"] == "videoufo_full")
    return {
        "query_id": query_id,
        "mode": config.mode,
        "routing_decision": routing_decision,
        "k_requested": k,
        "k_returned": len(final_captions),
        "k_shortfall": max(0, k - len(final_captions)),
        "qfes_applied": qfes_applied,
        "n_from_msrvtt": n_msrvtt,
        "n_from_videoufo": n_videoufo,
        "scale_mismatch_audit": scale_audit,
        "selected_entries": selected,
        "final_captions": final_captions,
        "uses_test_gt": False,
        "production_authorization": PRODUCTION_AUTHORIZATION_STATUS,
        "lexical_complementarity_caveat": "Lexical complementarity across MSR-VTT & VideoUFO does NOT guarantee captioning CIDEr improvement without formal GPU evaluation.",
    }
