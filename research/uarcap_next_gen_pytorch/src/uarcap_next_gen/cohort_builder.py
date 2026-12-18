"""Compliant Source-Isolated Split Resolver, Gate 0 Candidate-Set Generator, and Gate 1 Isolation Verifier.

Addresses Requirements 2, 3, and 4:
  - Strict source-isolated `train_512` IDF split extraction (never includes held-out dev/val/test!).
  - Deterministic, strictly validated Gate 0 candidate-set builder (8 diverse real candidate sets per
    video across source-exclusive videos, enforcing zero source leakage, real finite X-CLIP scores,
    zero duplicate sets, and explicit provenance).
  - Mandatory Gate 1 media-isolation receipt verification + exact E-row <-> clip_id <-> caption
    alignment check.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from .protocol_lock import (
    assert_not_sealed_video_ids,
    atomic_write_json,
    load_protocol_lock,
    parse_msrvtt_video_num,
    read_json,
    sha256_file,
    sha256_json,
    sha256_text,
    utc_now_iso,
)
from .sc_vrss_torch import (
    ChunkedCorpusScaleCalibrator,
    MultiAspectQueryAdapterTorch,
    XCLIPStage2Conditioner,
)


def extract_source_isolated_splits(
    split_manifest: Mapping[str, Any],
    available_ids: Sequence[str],
    *,
    max_train_video_num: int = 6512,
) -> dict[str, Any]:
    """Extract strictly source-disjoint `train_512` and `heldout_dev` pools from `SOURCE_SPLIT_MANIFEST.json`.

    Supports BOTH production `splits_videos` and legacy `splits.<name>.videos` schemas.
    Enforces:
      - All returned videos strictly satisfy `video_id <= max_train_video_num` (`< 7010` sealed test!).
      - ZERO shared `source_id` (`video_to_cluster`) between `train_512` and `heldout_dev`!
    """
    avail_list = [str(v).strip() for v in available_ids if str(v).strip()]
    assert_not_sealed_video_ids(avail_list, context="extract_source_isolated_splits.available")
    avail_set = set(avail_list)

    v2c_raw = split_manifest.get("video_to_cluster", {})
    if not isinstance(v2c_raw, Mapping) or not v2c_raw:
        raise ValueError("SOURCE_SPLIT_MANIFEST missing non-empty `video_to_cluster` mapping.")
    v2c = {str(k): str(v) for k, v in v2c_raw.items()}

    # Extract train_512 videos from either schema
    if isinstance(split_manifest.get("splits_videos"), Mapping) and "train_512" in split_manifest["splits_videos"]:
        raw_t512 = [str(v) for v in split_manifest["splits_videos"]["train_512"]]
    elif isinstance(split_manifest.get("splits"), Mapping) and "train_512" in split_manifest["splits"]:
        raw_t512 = [str(v) for v in split_manifest["splits"]["train_512"].get("videos", [])]
    else:
        raise KeyError("Cannot find `train_512` in SOURCE_SPLIT_MANIFEST (`splits_videos` or `splits`).")

    train_512_vids: list[str] = []
    train_512_sources: set[str] = set()
    for v in sorted(set(raw_t512)):
        num = parse_msrvtt_video_num(v)
        if num is not None and num > max_train_video_num:
            raise RuntimeError(f"TRAIN_SPLIT_LEAK: train_512 contains non-train video {v!r}")
        if v in avail_set:
            src = v2c.get(v)
            if not src:
                raise KeyError(f"Missing source cluster in video_to_cluster for train_512 video {v!r}")
            train_512_vids.append(v)
            train_512_sources.add(src)

    # Held-out dev videos: in available_ids, strictly <= max_train_video_num, AND source_id DISJOINT from train_512!
    heldout_dev_vids: list[str] = []
    heldout_dev_sources: set[str] = set()
    for v in sorted(avail_set):
        if v in train_512_vids:
            continue
        num = parse_msrvtt_video_num(v)
        if num is not None and num > max_train_video_num:
            continue
        src = v2c.get(v)
        if not src or src in train_512_sources:
            continue  # strict source isolation!
        heldout_dev_vids.append(v)
        heldout_dev_sources.add(src)

    if not train_512_sources.isdisjoint(heldout_dev_sources):
        raise RuntimeError("SOURCE_ISOLATION_VIOLATION: train_512 and heldout_dev share source cluster(s)!")

    return {
        "train_512_vids": train_512_vids,
        "train_512_sources": sorted(train_512_sources),
        "heldout_dev_vids": heldout_dev_vids,
        "heldout_dev_sources": sorted(heldout_dev_sources),
        "video_to_source": {v: v2c[v] for v in train_512_vids + heldout_dev_vids},
    }


def select_canonical_one_video_per_source(
    video_ids: Sequence[str],
    video_to_source: Mapping[str, str],
    *,
    n_sources: int | None = None,
    salt: str = "UARCap_NextGen_Gate0_v1",
) -> list[tuple[str, str]]:
    """Deterministically pick 1 canonical video per unique source, ranked by SHA256(salt|source)."""
    by_src: dict[str, list[str]] = {}
    for v in video_ids:
        src = str(video_to_source[str(v)])
        by_src.setdefault(src, []).append(str(v))

    ranked_sources = sorted(by_src.keys(), key=lambda s: sha256_text(f"{salt}|{s}"))
    if n_sources is not None:
        ranked_sources = ranked_sources[: int(n_sources)]

    selected: list[tuple[str, str]] = []
    for s in ranked_sources:
        # Canonical video = min SHA256(video_id) within cluster
        best_v = min(by_src[s], key=lambda vid: sha256_text(vid))
        selected.append((best_v, s))
    return selected


# ---------------------------------------------------------------------------
# Gate 1 Mandatory Media-Isolation Receipt & E-Row <-> Media-ID Binding
# ---------------------------------------------------------------------------

ALLOWED_ISOLATION_VERDICTS = frozenset(
    {"PASS", "DATA_ISOLATION_PASS", "MEDIA_ISOLATION_PASS", "ISOLATION_PASS", "ISOLATION_VERIFIED", "COMPLETE_VERIFIED"}
)


def verify_media_isolation_and_e_row_mapping(
    *,
    isolation_receipt_path: str | Path,
    E_shape: Sequence[int],
    videoufo_brief_ids_path: str | Path,
    active_row_indices: np.ndarray | None = None,
    query_source_ids: Sequence[str] | None = None,
    caption_csv_check_rows: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Bind Gate 1 (and Gate 0/2/3) strictly to a PASSED media-isolation receipt & verified E-row mapping.

    Raises RuntimeError if:
      - Receipt missing or verdict is not an explicit PASS state;
      - `videoufo_brief_ids.txt` line count != `E.shape[0]`;
      - Any active `E` row maps to an excluded clip_id, excluded source_id, or any query source_id;
      - Any spot-checked `VideoUFO.csv` clip_id disagrees with `videoufo_brief_ids.txt` at the same row.
    """
    rec_p = Path(isolation_receipt_path)
    if not rec_p.exists() or not rec_p.is_file():
        raise RuntimeError(f"ISOLATION_GATE_BLOCKED: media isolation receipt missing at {rec_p}")
    rec = read_json(rec_p)

    # Support both V4.2 closure/isolation receipt schemas and explicit top-level `verdict`/`status`
    verdict = str(
        rec.get("verdict")
        or rec.get("isolation_verdict")
        or rec.get("status")
        or rec.get("decision", {}).get("verdict", "")
    ).strip()
    if verdict not in ALLOWED_ISOLATION_VERDICTS:
        raise RuntimeError(
            f"ISOLATION_GATE_BLOCKED: media isolation receipt verdict={verdict!r} is NOT in passed set {sorted(ALLOWED_ISOLATION_VERDICTS)}."
        )

    ids_p = Path(videoufo_brief_ids_path)
    if not ids_p.exists():
        raise FileNotFoundError(f"Missing videoufo_brief_ids.txt at {ids_p}")
    all_clip_ids = [ln.strip() for ln in ids_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_e = int(E_shape[0])
    if len(all_clip_ids) != n_e:
        raise RuntimeError(
            f"E_ROW_MAPPING_MISMATCH: videoufo_brief_ids has {len(all_clip_ids)} lines != E.shape[0]={n_e}"
        )

    # Optional cross-check of sampled CSV rows against videoufo_brief_ids.txt
    if caption_csv_check_rows:
        for r_idx, csv_cid in caption_csv_check_rows.items():
            if all_clip_ids[int(r_idx)] != str(csv_cid).strip():
                raise RuntimeError(
                    f"E_ROW_CSV_MISMATCH at row {r_idx}: brief_ids={all_clip_ids[int(r_idx)]!r} vs csv={csv_cid!r}"
                )

    excl_clips = set(str(x) for x in rec.get("excluded_clip_ids", []))
    excl_sources = set(str(x) for x in rec.get("excluded_source_ids", []))
    if query_source_ids:
        for qs in query_source_ids:
            # Normalize YouTube prefix if stored as CLUSTER::YT::xxxx or raw prefix
            q_clean = str(qs).split("::")[-1].strip()
            if q_clean:
                excl_sources.add(q_clean)
            excl_sources.add(str(qs).strip())

    # If active_row_indices provided, audit ZERO leakage; otherwise construct compliant active_row_indices!
    if active_row_indices is not None:
        act = np.asarray(active_row_indices, dtype=np.int64)
        if act.size == 0 or int(act.min()) < 0 or int(act.max()) >= n_e:
            raise RuntimeError("E_ROW_MAPPING_OUT_OF_BOUNDS: active_row_indices out of E bounds")
        leaked_clips = 0
        leaked_sources = 0
        for r_i in act.tolist():
            cid = all_clip_ids[r_i]
            src = cid.split(".")[0] if "." in cid else cid
            if cid in excl_clips:
                leaked_clips += 1
            if src in excl_sources:
                leaked_sources += 1
        if leaked_clips > 0 or leaked_sources > 0:
            raise RuntimeError(
                f"ISOLATION_LEAK_DETECTED: active_row_indices contains {leaked_clips} excluded clips "
                f"and {leaked_sources} excluded/query-overlapping sources!"
            )
        compliant_rows = act
    else:
        kept: list[int] = []
        for r_i, cid in enumerate(all_clip_ids):
            src = cid.split(".")[0] if "." in cid else cid
            if cid in excl_clips or src in excl_sources:
                continue
            kept.append(r_i)
        compliant_rows = np.asarray(kept, dtype=np.int64)

    return {
        "verified": True,
        "isolation_receipt_path": str(rec_p),
        "isolation_receipt_sha256": sha256_file(rec_p),
        "isolation_verdict": verdict,
        "e_rows_total": n_e,
        "brief_ids_sha256": sha256_file(ids_p),
        "n_excluded_clips_declared": len(excl_clips),
        "n_excluded_sources_declared": len(excl_sources),
        "n_compliant_active_rows": int(len(compliant_rows)),
        "compliant_active_rows": compliant_rows,
        "all_clip_ids": all_clip_ids,
    }


# ---------------------------------------------------------------------------
# Gate 0 Compliant Candidate-Set Generator & Strict Validator (Requirement 3)
# ---------------------------------------------------------------------------

def _pick_low_redundancy_k(
    cand_indices: np.ndarray,  # [M]
    cand_z: torch.Tensor,  # [M, D] unit normalized
    cand_scores: np.ndarray,  # [M]
    k: int = 5,
    lam: float = 0.55,
) -> list[int]:
    """Greedy MMR diversity set inside candidate pool (returns local positions)."""
    sim = (cand_z @ cand_z.T).detach().cpu().numpy()
    sel = [0]
    avail = np.ones(len(cand_indices), dtype=bool)
    avail[0] = False
    for _ in range(min(k - 1, len(cand_indices) - 1)):
        best_v = -1e9
        best_j = -1
        for j in np.where(avail)[0]:
            max_s = float(np.max(sim[j, sel]))
            val = lam * float(cand_scores[j]) - (1.0 - lam) * max_s
            if val > best_v:
                best_v = val
                best_j = int(j)
        sel.append(best_j)
        avail[best_j] = False
    return sel


def build_gate0_compliant_cohort(
    *,
    selected_vid_sources: Sequence[tuple[str, str]],
    q_by_vid: Mapping[str, np.ndarray],
    I_by_vid: Mapping[str, np.ndarray],
    refs_by_vid: Mapping[str, Sequence[str]],
    E_source: np.ndarray | torch.Tensor,
    clip_ids_all: Sequence[str],
    caption_lookup_fn: Callable[[int], str],
    compliant_active_rows: np.ndarray,
    ref_query_bank: np.ndarray,
    xclip_cond: XCLIPStage2Conditioner,
    stage1_adapter: MultiAspectQueryAdapterTorch,
    k: int = 5,
    pool_size: int = 64,
    chunk_size: int = 16384,
    provenance_meta: Mapping[str, Any] | None = None,
    output_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a strictly compliant Gate 0 cohort with 8 distinct real candidate sets per video.

    Candidate set strategies (index 0 is ALWAYS frozen `orig_xclip_topk`):
      0. `orig_xclip_topk`: Top-k by real X-CLIP conditioned score inside pool.
      1. `static_hubness_topk`: Top-k by X-CLIP score minus corpus hubness.
      2. `multiaspect_stage1_topk`: Top-k by Stage-1 multi-aspect debiased score.
      3. `low_redundancy_mmr`: MMR low-redundancy set over top-32 X-CLIP candidates.
      4. `xclip_rank_6_to_10`: Mid-depth X-CLIP candidates (ranks 5..9).
      5. `xclip_rank_11_to_15`: Deeper X-CLIP candidates (ranks 10..14).
      6. `hybrid_anchor_plus_deep_hub_clean`: Top-2 X-CLIP + top-3 low-hubness deep candidates.
      7. `high_hub_distractor_stress`: High-hubness top-k stress set (tests negative-tail sensitivity!).
    """
    vids = [v for v, _ in selected_vid_sources]
    assert_not_sealed_video_ids(vids, context="build_gate0_compliant_cohort")

    cal = ChunkedCorpusScaleCalibrator(
        k_hub=10,
        k_dens=16,
        n_anchors=min(4096, len(compliant_active_rows)),
        chunk_size=chunk_size,
        device=str(stage1_adapter.head_queries.device),
    )
    scale_stats = cal.compute(E_source, ref_query_bank, active_row_indices=compliant_active_rows)

    items: list[dict[str, Any]] = []
    for vid, src_id in selected_vid_sources:
        q_v = torch.as_tensor(np.asarray(q_by_vid[vid], dtype=np.float32))
        I_v = torch.as_tensor(np.asarray(I_by_vid[vid], dtype=np.float32))
        refs = [str(r) for r in refs_by_vid[vid]]

        s1 = stage1_adapter.retrieve_chunked_million_scale(
            q_v,
            I_v,
            E_source,
            scale_stats,
            pool_size=max(pool_size, 32),
            chunk_size=chunk_size,
            use_multiaspect=True,
            use_hubness=True,
        )
        loc_idx = s1["local_indices"]
        glob_idx = s1["global_e_indices"]
        s1_scores = s1["stage1_scores"]
        hub_c = scale_stats.hubness_z[loc_idx]

        s2 = xclip_cond.score_candidates(E_source[glob_idx], I_v, q_v)
        xc_scores = s2["xclip_scores"].detach().cpu().numpy().astype(np.float64)
        z_cond = s2["conditioned_z"]

        order_xc = np.argsort(xc_scores)[::-1].copy()
        order_hub_clean = np.argsort(xc_scores - 0.15 * hub_c)[::-1].copy()
        order_s1 = np.argsort(s1_scores)[::-1].copy()
        order_high_hub = np.argsort(xc_scores + 0.25 * hub_c)[::-1].copy()

        top32_loc = order_xc[: min(32, len(order_xc))].copy()
        mmr_in_top32 = _pick_low_redundancy_k(top32_loc, z_cond[top32_loc.tolist()], xc_scores[top32_loc], k=k)
        mmr_loc = [int(top32_loc[p]) for p in mmr_in_top32]

        # Build 8 candidate strategies, guaranteeing distinct k-tuples (fallback deterministic shift if collision)
        raw_strategies: list[tuple[str, list[int]]] = [
            ("orig_xclip_topk", [int(i) for i in order_xc[:k]]),
            ("static_hubness_topk", [int(i) for i in order_hub_clean[:k]]),
            ("multiaspect_stage1_topk", [int(i) for i in order_s1[:k]]),
            ("low_redundancy_mmr", mmr_loc),
            ("xclip_rank_6_to_10", [int(i) for i in order_xc[k : 2 * k]]),
            ("xclip_rank_11_to_15", [int(i) for i in order_xc[2 * k : 3 * k]]),
            (
                "hybrid_anchor_plus_deep_clean",
                [int(i) for i in order_xc[:2]]
                + [int(i) for i in order_hub_clean if int(i) not in set(int(x) for x in order_xc[:2])][: k - 2],
            ),
            ("high_hub_distractor_stress", [int(i) for i in order_high_hub[:k]]),
        ]

        seen_tuples: set[tuple[int, ...]] = set()
        candidate_sets: list[dict[str, Any]] = []
        shift_cursor = 3 * k
        for strat_name, local_sel in raw_strategies:
            cur_sel = list(local_sel)
            # Deduplicate exact set collisions against earlier strategies so all 8 sets are genuinely distinct!
            tup = tuple(sorted(cur_sel))
            while tup in seen_tuples and shift_cursor + k <= len(order_xc):
                cur_sel = [int(i) for i in order_xc[shift_cursor : shift_cursor + k]]
                shift_cursor += 1
                tup = tuple(sorted(cur_sel))
            seen_tuples.add(tup)

            gids = [int(glob_idx[p]) for p in cur_sel]
            cids = [str(clip_ids_all[g]) for g in gids]
            csrcs = [c.split(".")[0] if "." in c else c for c in cids]
            caps = [str(caption_lookup_fn(g)) for g in gids]
            candidate_sets.append(
                {
                    "strategy": strat_name,
                    "global_e_indices": gids,
                    "clip_ids": cids,
                    "clip_source_ids": csrcs,
                    "captions": caps,
                    "xclip_mean_score": round(float(np.mean(xc_scores[cur_sel])), 6),
                    "xclip_scores_per_slot": [round(float(xc_scores[p]), 6) for p in cur_sel],
                    "mean_hubness_z": round(float(np.mean(hub_c[cur_sel])), 6),
                }
            )

        items.append(
            {
                "video_id": str(vid),
                "source_id": str(src_id),
                "references": refs,
                "candidate_sets": candidate_sets,
            }
        )

    payload = {
        "schema_version": "uarcap_next_gen_gate0_cohort_v1",
        "generated_utc": utc_now_iso(),
        "n_videos": len(items),
        "n_unique_sources": len({it["source_id"] for it in items}),
        "n_candidate_sets_per_video": 8,
        "slate_k": int(k),
        "provenance": dict(provenance_meta or {}),
        "items": items,
    }
    validate_gate0_cohort_strict(payload, enforce_full_protocol_size=False)
    if output_json_path is not None:
        atomic_write_json(output_json_path, payload)
    return payload


def validate_gate0_cohort_strict(
    cohort_payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    protocol: Mapping[str, Any] | None = None,
    enforce_full_protocol_size: bool = True,
    forbidden_source_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Strictly validate Gate 0 cohort compliance: source exclusivity, size, 8 distinct sets, real scores, provenance."""
    lock = dict(protocol) if protocol is not None else load_protocol_lock()
    g0_cfg = lock["data_split_and_sealing_contract"]["gate0_cohort"]
    req_n_sources = int(g0_cfg["n_sources_fullset_audit"])
    req_n_sets = int(g0_cfg["n_candidate_sets_per_video"])

    if isinstance(cohort_payload, Mapping):
        items = list(cohort_payload.get("items", []))
        prov = dict(cohort_payload.get("provenance", {}))
    else:
        items = list(cohort_payload)
        prov = {}

    if not items:
        raise RuntimeError("GATE0_COHORT_INVALID: cohort has 0 video items.")

    vids = [str(it["video_id"]) for it in items]
    assert_not_sealed_video_ids(vids, context="validate_gate0_cohort_strict")
    if len(set(vids)) != len(vids):
        raise RuntimeError("GATE0_COHORT_INVALID: duplicate video_ids detected in cohort.")

    sources = [str(it.get("source_id", "")).strip() for it in items]
    if any(not s for s in sources):
        raise RuntimeError("GATE0_COHORT_INVALID: missing source_id on one or more items.")
    if len(set(sources)) != len(sources):
        raise RuntimeError("GATE0_COHORT_INVALID: duplicate source_ids violate 1-video-per-source exclusivity.")

    forb_set = set(str(s) for s in (forbidden_source_ids or []))
    overlap_forb = set(sources) & forb_set
    if overlap_forb:
        raise RuntimeError(f"GATE0_COHORT_SOURCE_LEAK: {len(overlap_forb)} cohort sources overlap forbidden split!")

    if enforce_full_protocol_size and len(items) < req_n_sources:
        raise RuntimeError(
            f"GATE0_COHORT_TOO_SMALL: found {len(items)} sources < required protocol size {req_n_sources}."
        )

    for it in items:
        vid = str(it["video_id"])
        src_clean = str(it["source_id"]).split("::")[-1].strip()
        refs = it.get("references", [])
        if not refs:
            raise RuntimeError(f"GATE0_COHORT_INVALID: video {vid} has 0 references.")
        csets = it.get("candidate_sets", [])
        if len(csets) != req_n_sets:
            raise RuntimeError(
                f"GATE0_COHORT_INVALID: video {vid} has {len(csets)} candidate sets != required {req_n_sets}."
            )
        seen_cap_tuples: set[tuple[str, ...]] = set()
        for cs_i, cs in enumerate(csets):
            caps = [str(c).strip() for c in cs.get("captions", []) if str(c).strip()]
            if not caps:
                raise RuntimeError(f"GATE0_COHORT_INVALID: video {vid} set {cs_i} has empty captions.")
            xc = cs.get("xclip_mean_score")
            if xc is None or not math.isfinite(float(xc)):
                raise RuntimeError(f"GATE0_COHORT_INVALID: video {vid} set {cs_i} missing finite xclip_mean_score.")
            # Verify zero clip-source leakage with query source!
            for csrc in cs.get("clip_source_ids", []):
                if str(csrc).strip() in {str(it["source_id"]).strip(), src_clean}:
                    raise RuntimeError(
                        f"GATE0_COHORT_DONOR_LEAK: video {vid} (source {src_clean}) retrieved donor from same source!"
                    )
            ctup = tuple(caps)
            if ctup in seen_cap_tuples:
                raise RuntimeError(f"GATE0_COHORT_DUPLICATE_SET: video {vid} has duplicate candidate set at idx {cs_i}.")
            seen_cap_tuples.add(ctup)

    return {
        "valid": True,
        "n_videos": len(items),
        "n_unique_sources": len(set(sources)),
        "n_candidate_sets_per_video": req_n_sets,
        "full_protocol_size_met": len(items) >= req_n_sources,
        "provenance_present": bool(prov),
    }
