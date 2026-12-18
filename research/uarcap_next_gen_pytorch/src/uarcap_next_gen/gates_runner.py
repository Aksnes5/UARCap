"""Production Gate 0 (U-IDF Alignment), Gate 1 (Stage-1 Million-Scale Recall), and VV-ABG Compat Runners.

Strictly enforces:
  - Single Source of Truth thresholds loaded from `configs/PROTOCOL_LOCK_GATES.json`
  - Hard sealed-test guard (`assert_not_sealed_video_ids`) forbidding test2690/test2990
  - Real measured wall-clock & CUDA peak VRAM telemetry recorded in every receipt
  - Hard prerequisite gating: Gate 2 refuses to run without Gate 0 & Gate 1 PASS receipts;
    Gate 3 refuses to run without Gate 2 PASS + VV-ABG compatibility PASS!
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from .cohort_builder import validate_gate0_cohort_strict, verify_media_isolation_and_e_row_mapping
from .gpu_ledger import PersistentGPUBudgetLedger
from .protocol_lock import (
    V5_CACHE_COMPAT_SALT,
    V5_VALIDITY_REVISION,
    assert_not_sealed_video_ids,
    atomic_write_json,
    load_protocol_lock,
    read_json,
    utc_now_iso,
)
from .sc_vrss_torch import (
    ChunkedCorpusScaleCalibrator,
    MultiAspectQueryAdapterTorch,
    ScaleStatsBundle,
    XCLIPStage2Conditioner,
)
from .u_idf_scorer import EVCapPromptBuilder, PRODUCTION_END_SYM, UIDFReferenceScorer
from .vv_abg_torch import (
    VisualVerifiedAttentionBiasGateTorch,
    compute_vv_abg_counterfactual_loss,
)


def average_ranks_1d(x: Sequence[float]) -> np.ndarray:
    """Exact midrank (average-rank) assignment for tied values (matches scipy.stats.rankdata('average'))."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks_sorted = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        # 1-based average rank for indices [i, j)
        avg_r = 0.5 * ((i + 1) + j)
        ranks_sorted[i:j] = avg_r
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks_sorted
    return out


def spearman_corr_1d(x: Sequence[float], y: Sequence[float]) -> float:
    """Exact tie-aware Spearman rank correlation using standard average ranks (midranks)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if len(xa) < 3 or len(xa) != len(ya):
        return 0.0
    rx = average_ranks_1d(xa)
    ry = average_ranks_1d(ya)
    sx = float(np.std(rx))
    sy = float(np.std(ry))
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    corr = float(np.corrcoef(rx, ry)[0, 1])
    return 0.0 if not np.isfinite(corr) else corr


def evaluate_gate0_verdict(
    *,
    mean_rho_u_idf: float,
    mean_rho_u_nll: float,
    mean_rho_xclip: float,
    top1_u_idf_gain_cider: float,
    protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic Gate 0 PASS / PIVOT_BEAM_DPO / KILL_U_IDF decision strictly per PROTOCOL_LOCK_GATES.json."""
    lock = dict(protocol) if protocol is not None else load_protocol_lock()
    th = lock["gate_thresholds"]["gate0_u_idf_alignment"]

    beats_nll = (not th["pass_must_beat_uniform_nll_spearman"]) or (mean_rho_u_idf > mean_rho_u_nll)
    beats_xc = (not th["pass_must_beat_raw_xclip_spearman"]) or (mean_rho_u_idf > mean_rho_xclip)

    if (
        mean_rho_u_idf >= float(th["pass_min_within_video_spearman"])
        and beats_nll
        and beats_xc
        and top1_u_idf_gain_cider >= float(th["pass_min_top1_dev_cider_gain_x100"])
    ):
        verdict = "GATE0_PASS"
    elif (
        mean_rho_u_idf >= float(th["kill_spearman_below"])
        and top1_u_idf_gain_cider > float(th["kill_top1_gain_leq"])
    ):
        verdict = "GATE0_PIVOT_BEAM_DPO"
    else:
        verdict = "GATE0_KILL_U_IDF"

    return {
        "verdict": verdict,
        "allow_proceed_to_gate1_and_u_idf_training": verdict in ("GATE0_PASS", "GATE0_PIVOT_BEAM_DPO"),
        "enable_beam_dpo_polish": verdict == "GATE0_PIVOT_BEAM_DPO",
        "checks": {
            "rho_u_idf_ge_pass": mean_rho_u_idf >= float(th["pass_min_within_video_spearman"]),
            "beats_uniform_nll": beats_nll,
            "beats_raw_xclip": beats_xc,
            "top1_gain_ge_pass": top1_u_idf_gain_cider >= float(th["pass_min_top1_dev_cider_gain_x100"]),
        },
        "thresholds_used": th,
    }


def _pair_tie_rate_1d(vals: Sequence[float], *, tol: float = 1e-10) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    if n < 2:
        return 0.0
    tied = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += 1
            if abs(arr[i] - arr[j]) <= tol:
                tied += 1
    return float(tied / max(total, 1))


def run_gate0_u_idf_audit(
    *,
    video_items: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    scorer: UIDFReferenceScorer,
    get_visual_embeds_fn: Callable[[str], torch.Tensor],
    generate_and_cider_fn: Callable[[str, Sequence[str], Sequence[str]], float],
    output_dir: str | Path,
    protocol: Mapping[str, Any] | None = None,
    enforce_full_protocol_size: bool = True,
    forbidden_source_ids: Sequence[str] | None = None,
    ledger: PersistentGPUBudgetLedger | None = None,
) -> dict[str, Any]:
    """Execute independent Gate 0 U-IDF alignment audit & measure actual on-device sec/op + VRAM.

    Accepts either a full Gate 0 cohort payload dict (`{"items": [...], "provenance": {...}}`)
    or a sequence of video items. Strictly validates source exclusivity, cohort size, 8 distinct
    candidate sets, finite X-CLIP scores, and zero donor-source leakage BEFORE running GPU ops.
    """
    validation = validate_gate0_cohort_strict(
        video_items,
        protocol=protocol,
        enforce_full_protocol_size=enforce_full_protocol_size,
        forbidden_source_ids=forbidden_source_ids,
    )
    if isinstance(video_items, Mapping):
        items = list(video_items.get("items", []))
        cohort_provenance = dict(video_items.get("provenance", {}))
    else:
        items = list(video_items)
        cohort_provenance = {}

    dev_is_cuda = torch.cuda.is_available() and next(scorer.llama_model.parameters()).is_cuda
    if dev_is_cuda:
        torch.cuda.reset_peak_memory_stats()

    def _cur_vram_gib() -> float:
        return float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3) if dev_is_cuda else 0.0

    rhos_idf: list[float] = []
    rhos_nll: list[float] = []
    rhos_xc: list[float] = []
    nondeg_rhos_idf: list[float] = []
    nondeg_rhos_nll: list[float] = []
    nondeg_rhos_xc: list[float] = []
    tie_rates: list[float] = []
    n_all_tied = 0
    orig_ciders: list[float] = []
    top1_idf_ciders: list[float] = []
    top1_nll_ciders: list[float] = []
    u_idf_latencies: list[float] = []
    beam_latencies: list[float] = []
    per_video_records: list[dict[str, Any]] = []

    if ledger is not None:
        ledger.log_event("gate0_start", {"n_videos": len(items)})

    for item in items:
        vid = str(item["video_id"])
        refs = list(item["references"])
        csets = list(item["candidate_sets"])
        vis_emb = get_visual_embeds_fn(vid)

        u_idfs: list[float] = []
        u_nlls: list[float] = []
        xcs: list[float] = []
        ciders: list[float] = []

        for cs in csets:
            caps = list(cs["captions"])
            was_cached = scorer.is_cached(vid, caps, refs)
            if ledger is not None:
                if was_cached:
                    ledger.record_u_idf_cache_hit()
                else:
                    ledger.reserve_u_idf_pass()
            t0 = time.perf_counter()
            u_res = scorer.score_contrastive_u_idf(vid, vis_emb, caps, refs)
            dt_u = time.perf_counter() - t0
            if not u_res.get("cache_hit", False):
                u_idf_latencies.append(dt_u)
                if ledger is not None:
                    ledger.record_u_idf_completion(dt_u, _cur_vram_gib())
            u_idfs.append(float(u_res["u_idf"]))
            u_nlls.append(float(u_res["u_nll"]))
            xcs.append(float(cs["xclip_mean_score"]))

            if "cider_5beam" in cs and cs["cider_5beam"] is not None:
                c_val = float(cs["cider_5beam"])
                if ledger is not None:
                    ledger.record_beam5_cache_hit()
            else:
                if ledger is not None:
                    ledger.reserve_beam5_decode()
                tb0 = time.perf_counter()
                c_val = float(generate_and_cider_fn(vid, caps, refs))
                dt_b = time.perf_counter() - tb0
                beam_latencies.append(dt_b)
                if ledger is not None:
                    ledger.record_beam5_completion(dt_b, _cur_vram_gib())
            ciders.append(c_val)

        r_idf = spearman_corr_1d(u_idfs, ciders)
        r_nll = spearman_corr_1d(u_nlls, ciders)
        r_xc = spearman_corr_1d(xcs, ciders)
        pair_tie = _pair_tie_rate_1d(ciders)
        is_all_tied = bool(float(np.std(ciders)) < 1e-12)
        if is_all_tied:
            n_all_tied += 1
        else:
            nondeg_rhos_idf.append(r_idf)
            nondeg_rhos_nll.append(r_nll)
            nondeg_rhos_xc.append(r_xc)

        rhos_idf.append(r_idf)
        rhos_nll.append(r_nll)
        rhos_xc.append(r_xc)
        tie_rates.append(pair_tie)
        orig_ciders.append(ciders[0])
        top1_idf_ciders.append(ciders[int(np.argmax(u_idfs))])
        top1_nll_ciders.append(ciders[int(np.argmax(u_nlls))])
        per_video_records.append(
            {
                "video_id": vid,
                "source_id": str(item.get("source_id", vid)),
                "rho_u_idf": r_idf,
                "rho_u_nll": r_nll,
                "rho_xclip": r_xc,
                "cider_pair_tie_rate": round(pair_tie, 4),
                "cider_all_tied_degenerate": is_all_tied,
                "orig_cider": ciders[0],
                "top1_u_idf_cider": top1_idf_ciders[-1],
                "top1_u_nll_cider": top1_nll_ciders[-1],
                "oracle_best_cider": float(np.max(ciders)),
            }
        )

    mean_rho_idf = float(np.mean(rhos_idf))
    mean_rho_nll = float(np.mean(rhos_nll))
    mean_rho_xc = float(np.mean(rhos_xc))
    top1_idf_gain = float(np.mean(top1_idf_ciders) - np.mean(orig_ciders))
    top1_nll_gain = float(np.mean(top1_nll_ciders) - np.mean(orig_ciders))

    decision = evaluate_gate0_verdict(
        mean_rho_u_idf=mean_rho_idf,
        mean_rho_u_nll=mean_rho_nll,
        mean_rho_xclip=mean_rho_xc,
        top1_u_idf_gain_cider=top1_idf_gain,
        protocol=protocol,
    )

    peak_vram_gib = _cur_vram_gib()
    receipt: dict[str, Any] = {
        "schema_version": "uarcap_next_gen_gate0_receipt_v3_validity_fixed",
        "protocol_revision": V5_VALIDITY_REVISION,
        "cache_compat_salt": V5_CACHE_COMPAT_SALT,
        "completed_utc": utc_now_iso(),
        "spearman_rank_method": "average_midrank",
        "cohort_validation": validation,
        "cohort_provenance": cohort_provenance,
        "n_videos": len(items),
        "n_unique_sources": len({str(it.get("source_id", it["video_id"])) for it in items}),
        "metrics": {
            "mean_within_video_spearman_u_idf": round(mean_rho_idf, 6),
            "mean_within_video_spearman_u_nll": round(mean_rho_nll, 6),
            "mean_within_video_spearman_xclip": round(mean_rho_xc, 6),
            "mean_within_video_spearman_u_idf_non_degenerate": round(float(np.mean(nondeg_rhos_idf)), 6) if nondeg_rhos_idf else None,
            "mean_within_video_spearman_u_nll_non_degenerate": round(float(np.mean(nondeg_rhos_nll)), 6) if nondeg_rhos_nll else None,
            "mean_within_video_spearman_xclip_non_degenerate": round(float(np.mean(nondeg_rhos_xc)), 6) if nondeg_rhos_xc else None,
            "n_all_tied_degenerate_videos": int(n_all_tied),
            "mean_cider_pair_tie_rate": round(float(np.mean(tie_rates)), 4),
            "mean_orig_cider": round(float(np.mean(orig_ciders)), 4),
            "mean_top1_u_idf_cider": round(float(np.mean(top1_idf_ciders)), 4),
            "mean_top1_u_nll_cider": round(float(np.mean(top1_nll_ciders)), 4),
            "top1_u_idf_gain_vs_orig": round(top1_idf_gain, 4),
            "top1_u_nll_gain_vs_orig": round(top1_nll_gain, 4),
        },
        "measured_on_device_telemetry": {
            "n_uncached_u_idf_passes": len(u_idf_latencies),
            "mean_u_idf_sec_per_pass": round(float(np.mean(u_idf_latencies)), 5) if u_idf_latencies else None,
            "n_physical_beam5_decodes": len(beam_latencies),
            "mean_beam5_sec_per_decode": round(float(np.mean(beam_latencies)), 5) if beam_latencies else None,
            "peak_cuda_allocated_gib": round(peak_vram_gib, 3),
        },
        "decision": decision,
        "per_video_records": per_video_records,
    }
    out_path = Path(output_dir) / "GATE0_U_IDF_AUDIT_RECEIPT.json"
    atomic_write_json(out_path, receipt)
    if ledger is not None:
        ledger.log_event("gate0_complete", {"verdict": decision["verdict"]})
        receipt["budget_ledger_snapshot"] = ledger.snapshot(output_dir_for_disk_audit=output_dir)
        atomic_write_json(out_path, receipt)
    return receipt


def evaluate_gate1_verdict(
    *,
    u_idf_ceiling_ratio: float | None,
    recall_at_m_vs_xclip_top20: float,
    mean_stage1_latency_sec: float,
    protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic Gate 1 PASS / FALLBACK_WIDEN_M / KILL_STAGE1 / INCOMPLETE_NO_U_IDF decision.

    CRITICAL PROTOCOL GUARANTEE (Requirement 4):
      Recall alone NEVER substitutes for U-IDF oracle ceiling verification!
      If `u_idf_ceiling_ratio is None` (or non-finite), unconditionally emits
      `GATE1_INCOMPLETE_NO_U_IDF_VERIFICATION` with `allow_stage1_static_prefilter = False`.
    """
    lock = dict(protocol) if protocol is not None else load_protocol_lock()
    th = lock["gate_thresholds"]["gate1_stage1_recall"]

    if u_idf_ceiling_ratio is None or not np.isfinite(float(u_idf_ceiling_ratio)):
        return {
            "verdict": "GATE1_INCOMPLETE_NO_U_IDF_VERIFICATION",
            "allow_stage1_static_prefilter": False,
            "recommended_pool_size": -1,
            "reason": (
                "Real U-IDF oracle ceiling verification was NOT executed. "
                "Recall against exact X-CLIP CANNOT substitute for U-IDF utility or authorize GATE1_PASS."
            ),
            "thresholds_used": th,
        }

    ceil_val = float(u_idf_ceiling_ratio)
    if (
        ceil_val >= float(th["pass_min_u_idf_oracle_ceiling_ratio_vs_exact_xclip_top128"])
        and recall_at_m_vs_xclip_top20 >= float(th["pass_min_recall_at_128_vs_exact_xclip_top20"])
        and mean_stage1_latency_sec <= float(th["pass_max_stage1_latency_sec_per_video"])
    ):
        verdict = "GATE1_PASS"
    elif ceil_val >= float(th["kill_stage1_ceiling_ratio_below"]):
        verdict = "GATE1_FALLBACK_WIDEN_M"
    else:
        verdict = "GATE1_KILL_STAGE1"

    return {
        "verdict": verdict,
        "allow_stage1_static_prefilter": verdict in ("GATE1_PASS", "GATE1_FALLBACK_WIDEN_M"),
        "recommended_pool_size": 128 if verdict == "GATE1_PASS" else (256 if verdict == "GATE1_FALLBACK_WIDEN_M" else -1),
        "thresholds_used": th,
    }


def run_gate1_stage1_recall_audit(
    *,
    dev_queries: Sequence[Mapping[str, Any]],
    E_source: np.ndarray | torch.Tensor,
    caption_lookup_fn: Callable[[int], str],
    ref_query_bank: np.ndarray,
    stage1_adapter: MultiAspectQueryAdapterTorch,
    xclip_cond: XCLIPStage2Conditioner,
    u_idf_scorer: UIDFReferenceScorer | None = None,
    get_visual_embeds_fn: Callable[[str], torch.Tensor] | None = None,
    active_row_indices: np.ndarray | None = None,
    isolation_receipt_path: str | Path | None = None,
    videoufo_brief_ids_path: str | Path | None = None,
    caption_csv_check_rows: Mapping[int, str] | None = None,
    require_media_isolation: bool = True,
    pool_size: int = 128,
    chunk_size: int = 16384,
    xclip_chunk_size: int = 4096,
    u_idf_ceiling_subset_n: int = 64,
    u_idf_top_cands_scored: int = 16,
    output_dir: str | Path,
    protocol: Mapping[str, Any] | None = None,
    ledger: PersistentGPUBudgetLedger | None = None,
) -> dict[str, Any]:
    """Execute independent Gate 1 chunked million-scale Stage-1 recall & oracle ceiling audit.

    Enforces Requirement 4:
      1. Formal runs (`require_media_isolation=True`) MUST bind to a PASSED media-isolation receipt
         and verify exact `E` row <-> `videoufo_brief_ids.txt` <-> `VideoUFO.csv` alignment with
         ZERO excluded-clip or query-source leakage!
      2. NEVER substitutes recall for missing U-IDF utility verification: if `u_idf_scorer` is
         omitted or yields no U-IDF scores, emits `GATE1_INCOMPLETE_NO_U_IDF_VERIFICATION`!
    """
    vids = [str(q["video_id"]) for q in dev_queries]
    assert_not_sealed_video_ids(vids, context="run_gate1_stage1_recall_audit")

    isolation_binding: dict[str, Any]
    effective_active_rows = active_row_indices
    if require_media_isolation:
        if isolation_receipt_path is None or videoufo_brief_ids_path is None:
            raise RuntimeError(
                "ISOLATION_GATE_BLOCKED: Gate 1 formal acceptance requires BOTH "
                "`isolation_receipt_path` and `videoufo_brief_ids_path`."
            )
        query_srcs = [str(q["source_id"]) for q in dev_queries if q.get("source_id")]
        iso_res = verify_media_isolation_and_e_row_mapping(
            isolation_receipt_path=isolation_receipt_path,
            E_shape=E_source.shape,
            videoufo_brief_ids_path=videoufo_brief_ids_path,
            active_row_indices=active_row_indices,
            query_source_ids=query_srcs,
            caption_csv_check_rows=caption_csv_check_rows,
        )
        effective_active_rows = iso_res["compliant_active_rows"]
        isolation_binding = {
            "verified": True,
            "isolation_receipt_path": iso_res["isolation_receipt_path"],
            "isolation_receipt_sha256": iso_res["isolation_receipt_sha256"],
            "isolation_verdict": iso_res["isolation_verdict"],
            "brief_ids_sha256": iso_res["brief_ids_sha256"],
            "e_rows_total": iso_res["e_rows_total"],
            "n_compliant_active_rows": iso_res["n_compliant_active_rows"],
        }
    else:
        isolation_binding = {"verified": False, "reason": "require_media_isolation=False (non-formal test only)"}

    dev_is_cuda = torch.cuda.is_available() and stage1_adapter.head_queries.is_cuda

    def _cur_vram_gib() -> float:
        return float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3) if dev_is_cuda else 0.0

    if ledger is not None:
        ledger.log_event("gate1_start", {"n_dev_queries": len(dev_queries), "pool_size": int(pool_size)})

    # 1. Offline chunked hubness & density calibration
    t_cal0 = time.perf_counter()
    calibrator = ChunkedCorpusScaleCalibrator(
        k_hub=10,
        k_dens=16,
        n_anchors=min(4096, len(effective_active_rows) if effective_active_rows is not None else int(E_source.shape[0])),
        chunk_size=chunk_size,
        device=str(stage1_adapter.head_queries.device),
    )
    scale_stats: ScaleStatsBundle = calibrator.compute(
        E_source,
        ref_query_bank,
        active_row_indices=effective_active_rows,
    )
    cal_sec = time.perf_counter() - t_cal0
    scale_stats.save(output_dir, prefix="gate1_scale_stats")

    recalls_vs_top20: list[float] = []
    recalls_vs_top128: list[float] = []
    s1_latencies: list[float] = []
    exact_xclip_latencies: list[float] = []
    s1_ceilings: list[float] = []
    exact_ceilings: list[float] = []

    for idx_q, qitem in enumerate(dev_queries):
        vid = str(qitem["video_id"])
        q_vec = torch.as_tensor(np.asarray(qitem["q"], dtype=np.float32))
        I_mat = torch.as_tensor(np.asarray(qitem["I"], dtype=np.float32))

        if ledger is not None:
            ledger.check_limits("gate1_query")

        # Stage-1 chunked multi-aspect + hubness pool
        t0 = time.perf_counter()
        s1_out = stage1_adapter.retrieve_chunked_million_scale(
            q_vec,
            I_mat,
            E_source,
            scale_stats,
            pool_size=pool_size,
            chunk_size=chunk_size,
            use_multiaspect=True,
            use_hubness=True,
        )
        dt_s1 = time.perf_counter() - t0
        s1_latencies.append(dt_s1)
        if ledger is not None:
            ledger.record_xclip_op(full_scan=False, gpu_sec=dt_s1, peak_vram_gib=_cur_vram_gib())
        s1_globals = set(int(x) for x in s1_out["global_e_indices"])

        # Reference exact full-corpus X-CLIP top-M
        tx0 = time.perf_counter()
        ex_out = xclip_cond.exact_topk_chunked(
            E_source,
            I_mat,
            q_vec,
            topk=pool_size,
            chunk_size=xclip_chunk_size,
            active_row_indices=scale_stats.active_row_indices,
        )
        dt_ex = time.perf_counter() - tx0
        exact_xclip_latencies.append(dt_ex)
        if ledger is not None:
            ledger.record_xclip_op(full_scan=True, gpu_sec=dt_ex, peak_vram_gib=_cur_vram_gib())
        ex_top20 = set(int(x) for x in ex_out["global_e_indices"][:20])
        ex_topM = set(int(x) for x in ex_out["global_e_indices"])

        recalls_vs_top20.append(len(s1_globals & ex_top20) / max(len(ex_top20), 1))
        recalls_vs_top128.append(len(s1_globals & ex_topM) / max(len(ex_topM), 1))

        # U-IDF ceiling audit on first `u_idf_ceiling_subset_n` queries (REQUIRED for GATE1_PASS!)
        if u_idf_scorer is not None and get_visual_embeds_fn is not None and idx_q < u_idf_ceiling_subset_n:
            refs = list(qitem["references"])
            vis_emb = get_visual_embeds_fn(vid)
            s1_list = [int(x) for x in s1_out["global_e_indices"][:u_idf_top_cands_scored]]
            ex_list = [int(x) for x in ex_out["global_e_indices"][:u_idf_top_cands_scored]]
            score_cache: dict[int, float] = {}
            for gid in sorted(set(s1_list) | set(ex_list)):
                cap = caption_lookup_fn(gid)
                was_cached = u_idf_scorer.is_cached(vid, [cap], refs)
                if ledger is not None:
                    if was_cached:
                        ledger.record_u_idf_cache_hit()
                    else:
                        ledger.reserve_u_idf_pass()
                tu0 = time.perf_counter()
                u_res = u_idf_scorer.score_contrastive_u_idf(vid, vis_emb, [cap], refs)
                dt_u = time.perf_counter() - tu0
                if ledger is not None and not u_res.get("cache_hit", False):
                    ledger.record_u_idf_completion(dt_u, _cur_vram_gib())
                score_cache[gid] = float(u_res["u_idf"])
            s1_ceilings.append(max(score_cache[g] for g in s1_list))
            exact_ceilings.append(max(score_cache[g] for g in ex_list))

    mean_rec20 = float(np.mean(recalls_vs_top20))
    mean_recM = float(np.mean(recalls_vs_top128))
    mean_s1_lat = float(np.mean(s1_latencies))
    mean_ex_lat = float(np.mean(exact_xclip_latencies))

    if s1_ceilings and exact_ceilings:
        m_s1 = float(np.mean(s1_ceilings))
        m_ex = float(np.mean(exact_ceilings))
        if m_ex > 1e-6:
            ceil_ratio: float | None = m_s1 / m_ex
        else:
            ceil_ratio = 1.0 if m_s1 >= m_ex else max(0.0, 1.0 + (m_s1 - m_ex))
    else:
        # STRICTLY FORBIDDEN to substitute recall for missing U-IDF verification!
        m_s1 = None
        m_ex = None
        ceil_ratio = None

    decision = evaluate_gate1_verdict(
        u_idf_ceiling_ratio=ceil_ratio,
        recall_at_m_vs_xclip_top20=mean_rec20,
        mean_stage1_latency_sec=mean_s1_lat,
        protocol=protocol,
    )
    receipt: dict[str, Any] = {
        "schema_version": "uarcap_next_gen_gate1_receipt_v3_validity_fixed",
        "protocol_revision": V5_VALIDITY_REVISION,
        "cache_compat_salt": V5_CACHE_COMPAT_SALT,
        "completed_utc": utc_now_iso(),
        "media_isolation_binding": isolation_binding,
        "u_idf_verification_executed": bool(ceil_ratio is not None),
        "n_dev_queries": len(dev_queries),
        "n_u_idf_ceiling_queries_verified": len(s1_ceilings),
        "n_corpus_active_rows": int(len(scale_stats.active_row_indices)),
        "pool_size_M": int(pool_size),
        "metrics": {
            "mean_recall_at_M_vs_exact_xclip_top20": round(mean_rec20, 6),
            "mean_recall_at_M_vs_exact_xclip_topM": round(mean_recM, 6),
            "u_idf_ceiling_stage1_mean": round(m_s1, 6) if m_s1 is not None else None,
            "u_idf_ceiling_exact_xclip_mean": round(m_ex, 6) if m_ex is not None else None,
            "u_idf_ceiling_ratio": round(float(ceil_ratio), 6) if ceil_ratio is not None else None,
        },
        "measured_on_device_telemetry": {
            "offline_hubness_density_sec": round(cal_sec, 4),
            "mean_stage1_sec_per_query": round(mean_s1_lat, 6),
            "mean_exact_xclip_sec_per_query": round(mean_ex_lat, 6),
            "stage1_speedup_vs_exact_xclip": round(mean_ex_lat / max(mean_s1_lat, 1e-9), 2),
        },
        "decision": decision,
    }
    out_path = Path(output_dir) / "GATE1_STAGE1_RECALL_RECEIPT.json"
    atomic_write_json(out_path, receipt)
    if ledger is not None:
        ledger.log_event("gate1_complete", {"verdict": decision["verdict"]})
        receipt["budget_ledger_snapshot"] = ledger.snapshot(output_dir_for_disk_audit=output_dir)
        atomic_write_json(out_path, receipt)
    return receipt


@torch.no_grad()
def production_search_beam_search_replica(
    *,
    embeddings: torch.Tensor,
    tokenizer: Any,
    model: torch.nn.Module,
    beam_width: int = 5,
    max_len: int = 16,
    temperature: float = 1.0,
    length_penalty: float = 1.0,
    end_of_sentences: Sequence[str] = ("\n", ".", " ."),
) -> list[str]:
    """Faithful replica of production `29ec97de:evcap_external/search.py:beam_search` (L190-L298).

    Key production traits faithfully reproduced:
      - NO KV-cache: calls `model(inputs_embeds=generated.type(model.dtype))` with `attention_mask=None`
        at every decoding step `0..max_len-1`!
      - Batch expands from `1` -> `beam_width` after step 0, with growing `q_len = prompt_len + step`.
      - Uses 3 EOS stop tokens `end_of_sentences = ["\\n", ".", " ."]`.
    """
    model.eval()
    device = embeddings.device
    eos_ids = []
    for s in end_of_sentences:
        enc = tokenizer(s, add_special_tokens=False)
        ids = enc["input_ids"] if isinstance(enc, Mapping) else enc.input_ids
        eos_ids.append(int(ids[-1]) if ids else 2)

    embed_layer = model.model.embed_tokens if hasattr(model, "model") else model.transformer.wte
    scores = None
    tokens = None
    seq_lengths = torch.ones(int(beam_width), device=device)
    is_stopped = torch.zeros(int(beam_width), device=device, dtype=torch.bool)
    generated = embeddings.float()

    m_dtype = getattr(model, "dtype", next(model.parameters()).dtype)
    for _ in range(int(max_len)):
        outputs = model(inputs_embeds=generated.to(dtype=m_dtype))
        logits = outputs.logits[:, -1, :].float() / (temperature if temperature > 0 else 1.0)
        logits = torch.log_softmax(logits, dim=-1)
        if scores is None:
            scores, next_tokens = logits.topk(int(beam_width), -1)
            generated = generated.expand(int(beam_width), *generated.shape[1:])
            next_tokens, scores = next_tokens.permute(1, 0), scores.squeeze(0)
            tokens = next_tokens
        else:
            logits[is_stopped] = -float(np.inf)
            logits[is_stopped, 0] = 0.0
            scores_sum = scores[:, None] + logits
            seq_lengths[~is_stopped] += 1
            scores_sum_avg = scores_sum / (seq_lengths[:, None] ** length_penalty)
            scores_sum_avg, next_tokens = scores_sum_avg.view(-1).topk(int(beam_width), -1)
            src = torch.div(next_tokens, scores_sum.shape[1], rounding_mode="trunc")
            seq_lengths = seq_lengths[src]
            next_tokens = (next_tokens % scores_sum.shape[1]).unsqueeze(1)
            tokens = torch.cat((tokens[src], next_tokens), dim=1)
            generated = generated[src]
            scores = scores_sum_avg * seq_lengths
            is_stopped = is_stopped[src]
        next_emb = embed_layer(next_tokens.squeeze(-1)).view(generated.shape[0], 1, -1).float()
        generated = torch.cat((generated, next_emb), dim=1)
        stop_hit = torch.zeros_like(is_stopped)
        for eid in eos_ids:
            stop_hit = stop_hit | next_tokens.squeeze(-1).eq(eid)
        is_stopped = is_stopped | stop_hit
        if bool(is_stopped.all().item()):
            break

    scores = scores / seq_lengths
    out_np = tokens.detach().cpu().numpy()
    texts = [tokenizer.decode(row[: int(ln)].tolist()) for row, ln in zip(out_np, seq_lengths.detach().cpu().tolist())]
    order = scores.argsort(descending=True).detach().cpu().tolist()
    return [texts[i] for i in order]


def run_vv_abg_compatibility_audit(
    *,
    llama_model: torch.nn.Module,
    tokenizer: Any,
    prompt_builder: EVCapPromptBuilder,
    vv_abg: VisualVerifiedAttentionBiasGateTorch,
    visual_embeds: torch.Tensor,  # [1, N_vis, H]
    sample_captions: Sequence[str],
    sample_reference: str,
    beam_width: int = 3,
    max_new_tokens: int = 8,
    prod_beam_search_fn: Callable[..., Any] | None = None,
    output_dir: str | Path | None = None,
    ledger: PersistentGPUBudgetLedger | None = None,
) -> dict[str, Any]:
    """Comprehensive VV-ABG compatibility verification on a real PyTorch Llama/Vicuna model:
      1. Teacher-Forcing (`use_cache=False`) zero-init bit-exact identity (`0.0` via hook short-circuit);
      2. Zero multi-hop suffix-relay leakage at `q_abs >= ret_end` under `-1000.0` suppression (fixes V5-S2);
      3. KV-Cache Prefill+Step (`use_cache=True`) baseline-calibrated TF-vs-KV parity (handles FP16 ULP
         honestly relative to unhooked baseline `base_tf_vs_kv_max_diff`, fixing server 4120a77e FP16 fail!);
      4. Production `evcap_external/search.py:beam_search` (no KV-cache, growing `[B, prompt+step, H]`)
         zero-init exact match AND active-gate execution (P0.4);
      5. HuggingFace `model.generate(num_beams=beam_width)` zero-init exact match AND active-gate execution;
      6. Non-zero finite autograd gradient propagation into ALL VV-ABG parameters (with EVCap `end_sym='\\n'`)
         while 100% of Llama parameters stay frozen (`requires_grad=False`)!
    """
    dev = visual_embeds.device
    dev_is_cuda = torch.cuda.is_available() and dev.type == "cuda"
    model_dtype = next(llama_model.parameters()).dtype
    llama_model.eval()
    for p in llama_model.parameters():
        p.requires_grad_(False)

    def _vram() -> float:
        return float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3) if dev_is_cuda else 0.0

    if ledger is not None:
        ledger.log_event("vv_abg_compat_start", {"beam_width": int(beam_width)})

    built = prompt_builder.build(visual_embeds, sample_captions)
    ref_text_with_eos = " ".join(str(sample_reference).splitlines()).strip() + PRODUCTION_END_SYM
    ref_ids_list = tokenizer(ref_text_with_eos, add_special_tokens=False)["input_ids"]
    if not ref_ids_list:
        ref_ids_list = [1, 2, 3]
    ref_ids = torch.tensor([ref_ids_list], dtype=torch.long, device=dev)
    ref_embs = prompt_builder.embed_tokens(ref_ids)
    full_embs = torch.cat([built.prompt_embeds, ref_embs], dim=1)
    full_attn = torch.ones((1, int(full_embs.shape[1])), dtype=torch.long, device=dev)
    p_attn = torch.ones((1, built.prompt_len), dtype=torch.long, device=dev)

    def _run_kv_step_decode() -> torch.Tensor:
        pre = llama_model(inputs_embeds=built.prompt_embeds, attention_mask=p_attn, use_cache=True, return_dict=True)
        kv = pre.past_key_values
        step_logits = [pre.logits[:, -1:, :].float()]
        cur_len = built.prompt_len
        for t in range(int(ref_ids.shape[1]) - 1):
            cur_len += 1
            s_out = llama_model(
                input_ids=ref_ids[:, t : t + 1],
                attention_mask=torch.ones((1, cur_len), dtype=torch.long, device=dev),
                past_key_values=kv,
                use_cache=True,
                return_dict=True,
            )
            kv = s_out.past_key_values
            step_logits.append(s_out.logits.float())
        return torch.cat(step_logits, dim=1)

    def _run_prod_beam(embeds: torch.Tensor) -> list[str]:
        if prod_beam_search_fn is not None:
            return list(
                prod_beam_search_fn(
                    embeddings=embeds,
                    tokenizer=tokenizer,
                    model=llama_model,
                    beam_width=int(beam_width),
                    max_len=int(max_new_tokens),
                )
            )
        return production_search_beam_search_replica(
            embeddings=embeds,
            tokenizer=tokenizer,
            model=llama_model,
            beam_width=int(beam_width),
            max_len=int(max_new_tokens),
        )

    # 1. Zero-init Teacher-Forcing & KV-Cache identity + baseline unhooked TF-vs-KV precision floor
    vv_abg.eval()
    with torch.no_grad():
        vv_abg.raw_alpha.zero_()
        out_base = llama_model(inputs_embeds=full_embs, attention_mask=full_attn, use_cache=False, return_dict=True).logits.float()
        base_tf_pred = out_base[:, built.prompt_len - 1 : built.prompt_len + int(ref_ids.shape[1]) - 1, :]
        base_kv_pred = _run_kv_step_decode()
        base_tf_vs_kv_max_diff = float((base_tf_pred - base_kv_pred).abs().max().item())

        g0 = vv_abg(built.prompt_embeds, built.visual_embeds, built.retrieved_token_mask, caption_spans=built.caption_spans)
        with vv_abg.apply_to_llama(
            llama_model,
            g0.token_bias,
            prompt_len=built.prompt_len,
            ret_end=built.ret_end,
            retrieved_token_mask=built.retrieved_token_mask,
        ) as ctx0:
            out_z = llama_model(inputs_embeds=full_embs, attention_mask=full_attn, use_cache=False, return_dict=True).logits.float()
            kv_z = _run_kv_step_decode()
        zero_init_fwd_max_diff = float((out_base - out_z).abs().max().item())
        zero_init_kv_max_diff = float((base_kv_pred - kv_z).abs().max().item())
        zero_init_bias_max_abs = float(g0.token_bias.abs().max().item())
        zero_init_short_circuited = bool(ctx0._short_circuited_zero_calls > 0)

        # 2. Multi-hop suffix-relay leakage audit under extreme `-1000.0` bias (V5-S2 proof!)
        # Build a second prompt with same token length if possible, or compare extreme suppression vs perturbed retrieved embeddings
        perturbed_embs = built.prompt_embeds.clone()
        if bool(built.retrieved_token_mask.any().item()):
            perturbed_embs[0, built.retrieved_token_mask[0]] = perturbed_embs[0, built.retrieved_token_mask[0]] + 0.5
        extreme_bias = torch.where(
            built.retrieved_token_mask,
            torch.full((1, built.prompt_len), -1000.0, dtype=torch.float32, device=dev),
            torch.zeros((1, built.prompt_len), dtype=torch.float32, device=dev),
        )
        with vv_abg.apply_to_llama(
            llama_model,
            extreme_bias,
            prompt_len=built.prompt_len,
            ret_end=built.ret_end,
            retrieved_token_mask=built.retrieved_token_mask,
        ):
            l_orig_ext = llama_model(inputs_embeds=built.prompt_embeds, attention_mask=p_attn, use_cache=False, return_dict=True).logits[:, -1, :].float()
            l_pert_ext = llama_model(inputs_embeds=perturbed_embs, attention_mask=p_attn, use_cache=False, return_dict=True).logits[:, -1, :].float()
        suffix_2hop_leak_under_minus1000 = float((l_orig_ext - l_pert_ext).abs().max().item())

        # 3. Production `search.py:beam_search` parity (no KV-cache, growing `[B, prompt+step, H]`, P0.4)
        prod_beam_base = _run_prod_beam(built.prompt_embeds)
        with vv_abg.apply_to_llama(
            llama_model,
            g0.token_bias,
            prompt_len=built.prompt_len,
            ret_end=built.ret_end,
            retrieved_token_mask=built.retrieved_token_mask,
        ):
            prod_beam_zero = _run_prod_beam(built.prompt_embeds)
        prod_beam_zero_exact_match = bool(prod_beam_base == prod_beam_zero)

        # 4. HF `model.generate(num_beams=beam_width)` zero-init parity
        gen_kwargs = dict(
            inputs_embeds=built.prompt_embeds,
            attention_mask=p_attn,
            num_beams=int(beam_width),
            do_sample=False,
            max_new_tokens=int(max_new_tokens),
            min_new_tokens=1,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
            eos_token_id=tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2,
        )
        if ledger is not None:
            ledger.reserve_beam5_decode()
        tb0 = time.perf_counter()
        seq_base = llama_model.generate(**gen_kwargs)
        if ledger is not None:
            ledger.record_beam5_completion(time.perf_counter() - tb0, _vram())

        if ledger is not None:
            ledger.reserve_beam5_decode()
        tb1 = time.perf_counter()
        with vv_abg.apply_to_llama(
            llama_model,
            g0.token_bias,
            prompt_len=built.prompt_len,
            ret_end=built.ret_end,
            retrieved_token_mask=built.retrieved_token_mask,
        ):
            seq_zero = llama_model.generate(**gen_kwargs)
        if ledger is not None:
            ledger.record_beam5_completion(time.perf_counter() - tb1, _vram())
        beam_zero_exact_match = bool(torch.equal(seq_base, seq_zero))

        # 5. Active gate (`raw_alpha = 1.5`): Teacher Forcing == KV-Cache Prefill + Step parity
        vv_abg.raw_alpha.fill_(1.5)
        g_act = vv_abg(built.prompt_embeds, built.visual_embeds, built.retrieved_token_mask, caption_spans=built.caption_spans)
        with vv_abg.apply_to_llama(
            llama_model,
            g_act.token_bias,
            prompt_len=built.prompt_len,
            ret_end=built.ret_end,
            retrieved_token_mask=built.retrieved_token_mask,
        ):
            tf_logits = llama_model(inputs_embeds=full_embs, attention_mask=full_attn, use_cache=False, return_dict=True).logits.float()
            kv_pred_logits = _run_kv_step_decode()
        tf_pred_logits = tf_logits[:, built.prompt_len - 1 : built.prompt_len + int(ref_ids.shape[1]) - 1, :]
        active_tf_vs_kv_max_diff = float((tf_pred_logits - kv_pred_logits).abs().max().item())
        active_changed_logits = float((tf_pred_logits - base_tf_pred).abs().max().item())

        # Active production `search.py:beam_search` AND HF `generate`
        with vv_abg.apply_to_llama(
            llama_model,
            g_act.token_bias,
            prompt_len=built.prompt_len,
            ret_end=built.ret_end,
            retrieved_token_mask=built.retrieved_token_mask,
        ) as ctx_prod:
            prod_beam_act = _run_prod_beam(built.prompt_embeds)
        prod_beam_active_ran_ok = bool(len(prod_beam_act) == int(beam_width) and ctx_prod._hook_invocations > 0)

        if ledger is not None:
            ledger.reserve_beam5_decode()
        tb2 = time.perf_counter()
        with vv_abg.apply_to_llama(
            llama_model,
            g_act.token_bias,
            prompt_len=built.prompt_len,
            ret_end=built.ret_end,
            retrieved_token_mask=built.retrieved_token_mask,
        ) as ctx_beam:
            seq_act = llama_model.generate(**gen_kwargs)
        if ledger is not None:
            ledger.record_beam5_completion(time.perf_counter() - tb2, _vram())
        active_beam_ran_ok = bool(seq_act.shape[0] == 1 and ctx_beam._hook_invocations > 0)

    # 6. Autograd gradient propagation check (from exact raw_alpha=0 AND active raw_alpha=0.5)
    vv_abg.train()
    vv_abg.zero_grad(set_to_none=True)
    with torch.no_grad():
        vv_abg.raw_alpha.fill_(0.0)
    w_idf = torch.ones((1, int(ref_ids.shape[1])), dtype=torch.float32, device=dev)
    if ledger is not None:
        ledger.reserve_backward_step()
    tw0 = time.perf_counter()
    compute_vv_abg_counterfactual_loss(
        llama_model,
        prompt_builder.embed_tokens,
        vv_abg,
        noisy_prompt_embeds=built.prompt_embeds,
        noisy_visual_embeds=built.visual_embeds,
        noisy_ret_mask=built.retrieved_token_mask,
        noisy_caption_spans=built.caption_spans,
        target_ids=ref_ids,
        target_idf_weights=w_idf,
        target_idf_den_weights=w_idf,
        noisy_ret_end=built.ret_end,
        backward_inside_contexts=True,
    )
    if ledger is not None:
        ledger.record_backward_completion(time.perf_counter() - tw0, _vram())
    step0_alpha_grad_nonzero = bool(
        vv_abg.raw_alpha.grad is not None and torch.isfinite(vv_abg.raw_alpha.grad) and abs(float(vv_abg.raw_alpha.grad.item())) > 0.0
    )

    vv_abg.zero_grad(set_to_none=True)
    with torch.no_grad():
        vv_abg.raw_alpha.fill_(0.5)
    if ledger is not None:
        ledger.reserve_backward_step()
    tw1 = time.perf_counter()
    compute_vv_abg_counterfactual_loss(
        llama_model,
        prompt_builder.embed_tokens,
        vv_abg,
        noisy_prompt_embeds=built.prompt_embeds,
        noisy_visual_embeds=built.visual_embeds,
        noisy_ret_mask=built.retrieved_token_mask,
        noisy_caption_spans=built.caption_spans,
        target_ids=ref_ids,
        target_idf_weights=w_idf,
        target_idf_den_weights=w_idf,
        noisy_ret_end=built.ret_end,
        clean_prompt_embeds=built.prompt_embeds,
        clean_visual_embeds=built.visual_embeds,
        clean_ret_mask=built.retrieved_token_mask,
        clean_caption_spans=built.caption_spans,
        clean_ret_end=built.ret_end,
        backward_inside_contexts=True,
    )
    if ledger is not None:
        ledger.record_backward_completion(time.perf_counter() - tw1, _vram())
    grad_norms = {
        name: float(p.grad.norm().item()) if p.grad is not None else 0.0
        for name, p in vv_abg.named_parameters()
    }
    all_params_have_grad = all(v > 0.0 and np.isfinite(v) for v in grad_norms.values())
    llama_grads_none = all(p.grad is None for p in llama_model.parameters())

    with torch.no_grad():
        vv_abg.raw_alpha.zero_()
    vv_abg.zero_grad(set_to_none=True)

    # Dtype-honest TF-vs-KV parity threshold:
    #   FP32 -> strict 1e-4; FP16/BF16 -> calibrated against unhooked baseline GEMM-vs-GEMV floor!
    is_low_prec = model_dtype in (torch.float16, torch.bfloat16)
    tf_vs_kv_tol = max(1e-4, 3.0 * base_tf_vs_kv_max_diff + 0.02) if is_low_prec else 1e-4
    leak_tol = 1e-3 if is_low_prec else 1e-5

    passed = bool(
        zero_init_bias_max_abs == 0.0
        and zero_init_fwd_max_diff == 0.0
        and zero_init_kv_max_diff == 0.0
        and zero_init_short_circuited
        and suffix_2hop_leak_under_minus1000 <= leak_tol
        and prod_beam_zero_exact_match
        and prod_beam_active_ran_ok
        and beam_zero_exact_match
        and active_tf_vs_kv_max_diff <= tf_vs_kv_tol
        and active_changed_logits > 1e-5
        and active_beam_ran_ok
        and step0_alpha_grad_nonzero
        and all_params_have_grad
        and llama_grads_none
    )
    report: dict[str, Any] = {
        "schema_version": "uarcap_next_gen_vv_abg_compat_v3_validity_fixed",
        "protocol_revision": V5_VALIDITY_REVISION,
        "cache_compat_salt": V5_CACHE_COMPAT_SALT,
        "vv_abg_gate_boundary": "ret_end",
        "model_dtype": str(model_dtype),
        "completed_utc": utc_now_iso(),
        "passed": passed,
        "zero_init_bias_max_abs": zero_init_bias_max_abs,
        "zero_init_fwd_max_diff": zero_init_fwd_max_diff,
        "zero_init_kv_max_diff": zero_init_kv_max_diff,
        "zero_init_short_circuited": zero_init_short_circuited,
        "suffix_2hop_leak_under_minus1000": suffix_2hop_leak_under_minus1000,
        "base_unhooked_tf_vs_kv_max_diff": base_tf_vs_kv_max_diff,
        "active_tf_vs_kv_max_diff": active_tf_vs_kv_max_diff,
        "tf_vs_kv_tolerance_used": tf_vs_kv_tol,
        "active_changed_logits_max_abs": active_changed_logits,
        "prod_beam_zero_exact_match": prod_beam_zero_exact_match,
        "prod_beam_active_ran_ok": prod_beam_active_ran_ok,
        "prod_beam_used_real_search_fn": bool(prod_beam_search_fn is not None),
        "beam_zero_exact_match": beam_zero_exact_match,
        "active_beam_ran_ok": active_beam_ran_ok,
        "step0_alpha_grad_nonzero": step0_alpha_grad_nonzero,
        "all_vv_abg_params_grad_nonzero": all_params_have_grad,
        "llama_backbone_completely_frozen_no_grad": llama_grads_none,
        "param_grad_norms": grad_norms,
    }
    if output_dir is not None:
        out_p = Path(output_dir) / "VV_ABG_COMPAT_RECEIPT.json"
        atomic_write_json(out_p, report)
        if ledger is not None:
            ledger.log_event("vv_abg_compat_complete", {"passed": passed})
            report["budget_ledger_snapshot"] = ledger.snapshot(output_dir_for_disk_audit=output_dir)
            atomic_write_json(out_p, report)
    return report


def assert_gate_prerequisites(
    *,
    required_receipts: Mapping[str, tuple[str | Path, Sequence[str]]],
    target_gate: str,
) -> dict[str, Any]:
    """Hard dependency gate: refuses to run Gate 2/3 unless prior Gate receipts exist and PASSED."""
    loaded: dict[str, Any] = {}
    for label, (path, allowed_verdicts) in required_receipts.items():
        p = Path(path)
        if not p.exists():
            raise RuntimeError(
                f"GATE_BLOCKED ({target_gate}): required prerequisite receipt {label} not found at {p}. "
                "Complete Gate 0 and Gate 1 real-model verification BEFORE launching full training!"
            )
        rec = read_json(p)
        verdict = rec.get("decision", {}).get("verdict") if isinstance(rec.get("decision"), dict) else (
            "PASS" if rec.get("passed") is True else "FAIL"
        )
        if verdict not in allowed_verdicts:
            raise RuntimeError(
                f"GATE_BLOCKED ({target_gate}): prerequisite {label} verdict={verdict!r} not in allowed {list(allowed_verdicts)}."
            )
        loaded[label] = rec
    return loaded
