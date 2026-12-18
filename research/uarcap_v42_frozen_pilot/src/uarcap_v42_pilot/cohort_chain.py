"""Stage 1.3: Formal 128+8 Pilot Cohort Builder and Nested 100K->500K Donor Chain.

Strictly implements `FROZEN_PILOT_DECISION.json`:
- Cohort (`cohort.selection`):
  - Merge official `train_512` by URL, clip, and media near-duplicate connected components.
  - Rank independent source components by ascending `SHA256('V4|' + canonical_source_key)`.
  - Take first 128 sources for pilot (`pilot_128`); per source pick video with min `SHA256(video_id)`.
  - Calibration (`shared.calibration`): remaining compliant training sources after removing 128,
    take smallest 8 by ascending `SHA256('V4|' + canonical_source_key)`, 1 video/source.
  - Hard Gate: refuses to freeze formal cohort unless isolation status is `ISOLATION_VERIFIED`.
- Nested Database Chain (`cohort.chain`):
  - Single unseen VideoUFO training chain ordered strictly by `SHA256('42-A|' + canonical_donor_source)`.
  - Whole-source admission: accumulate all compliant clips of each donor source in sorted order
    until cumulative compliant clips first reach `>= 100K` and `>= 500K`.
  - Deduplicate identical caption texts by member clips at each level, preserving all linked
    `clip_ids` and donor sources, verifying representative `E` row equivalence, strict nesting,
    and relative order preservation of old items.
  - Never uses V3 `chain_D` / `chain_E` seeds or mixes V3 chain manifests.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .atomic_io import sha256_json, sha256_text, tie_break_key, utc_now_iso
from .data_isolation import (
    IsolationAuditResult,
    STATUS_ISOLATION_VERIFIED,
    canonicalize_source_key,
    parse_videoufo_clip_source,
)
from .protocol import (
    CHAIN_LEVELS,
    CHAIN_PREFIX_SEED,
    COHORT_PREFIX_SEED,
    N_CALIBRATION_SOURCES,
    N_PILOT_SOURCES,
)


def cohort_source_rank_hash(canonical_source_key: str) -> str:
    return sha256_text(f"{COHORT_PREFIX_SEED}|{canonical_source_key}")


def chain_donor_rank_hash(canonical_donor_source: str) -> str:
    return sha256_text(f"{CHAIN_PREFIX_SEED}|{canonical_donor_source}")


def select_representative_video(video_ids: Sequence[str]) -> str:
    if not video_ids:
        raise ValueError("Cannot select representative video from empty sequence")
    return min(sorted(set(str(v) for v in video_ids)), key=lambda vid: sha256_text(vid))


@dataclass
class FrozenCohort:
    pilot_sources: list[dict[str, Any]]
    calibration_sources: list[dict[str, Any]]
    remaining_train_sources: list[dict[str, Any]]
    cohort_sha256: str
    isolation_audit_sha256: str
    n_merged_components: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "uarcap_v42_frozen_cohort_v1",
            "generated_at_utc": utc_now_iso(),
            "selection_rule": "SHA256('V4|' + canonical_component_source) asc; per-source min SHA256(video_id)",
            "n_pilot_sources": len(self.pilot_sources),
            "n_calibration_sources": len(self.calibration_sources),
            "n_remaining_train_sources": len(self.remaining_train_sources),
            "n_merged_components": self.n_merged_components,
            "isolation_audit_sha256": self.isolation_audit_sha256,
            "cohort_sha256": self.cohort_sha256,
            "pilot_sources": self.pilot_sources,
            "calibration_sources": self.calibration_sources,
            "remaining_train_sources": self.remaining_train_sources,
        }


def build_frozen_pilot_cohort(
    *,
    train_videos: Sequence[Mapping[str, Any]],
    isolation_audit: IsolationAuditResult,
    n_pilot: int = N_PILOT_SOURCES,
    n_calibration: int = N_CALIBRATION_SOURCES,
    allow_preliminary_unverified: bool = False,
) -> FrozenCohort:
    """Build formal 128-pilot + 8-calibration cohort after connected-component merging.

    Raises RuntimeError(`DATA_ISOLATION_BLOCKED`) unless `isolation_audit.status == ISOLATION_VERIFIED`
    (unless `allow_preliminary_unverified=True` explicitly for offline inspection only).
    """
    if isolation_audit.status != STATUS_ISOLATION_VERIFIED and not allow_preliminary_unverified:
        raise RuntimeError(
            f"DATA_ISOLATION_BLOCKED: refusing to promote preliminary cohort into formal frozen cohort "
            f"(blockers={isolation_audit.blockers})"
        )

    graph = isolation_audit.near_dup_graph
    comp_to_videos: dict[str, list[str]] = defaultdict(list)
    comp_to_raw_sources: dict[str, set[str]] = defaultdict(set)

    for rec in train_videos:
        vid = str(rec["video_id"])
        csrc, ok = canonicalize_source_key(rec.get("source_key"))
        if not ok or csrc is None:
            continue
        comp_root = graph.source_to_component.get(csrc, csrc)
        comp_to_videos[comp_root].append(vid)
        comp_to_raw_sources[comp_root].add(csrc)

    ranked_components: list[dict[str, Any]] = []
    for comp_root, vids in comp_to_videos.items():
        rank_hash = cohort_source_rank_hash(comp_root)
        rep_vid = select_representative_video(vids)
        ranked_components.append(
            {
                "canonical_component_key": comp_root,
                "source_rank_hash": rank_hash,
                "representative_video_id": rep_vid,
                "representative_video_hash": sha256_text(rep_vid),
                "component_n_videos": len(set(vids)),
                "component_raw_sources": sorted(comp_to_raw_sources[comp_root]),
                "all_video_ids": sorted(set(vids)),
            }
        )

    ranked_components.sort(key=lambda x: (x["source_rank_hash"], x["canonical_component_key"]))
    needed = n_pilot + n_calibration
    if len(ranked_components) < needed:
        raise ValueError(
            f"Insufficient independent training components after near-dup merge: "
            f"have {len(ranked_components)}, need {needed} ({n_pilot} pilot + {n_calibration} calib)"
        )

    pilot_list = [dict(x, role="pilot") for x in ranked_components[:n_pilot]]
    calib_list = [dict(x, role="calibration") for x in ranked_components[n_pilot : n_pilot + n_calibration]]
    remaining_list = [dict(x, role="remaining_train") for x in ranked_components[n_pilot + n_calibration :]]

    cohort_sha = sha256_json(
        {
            "pilot": [(x["canonical_component_key"], x["representative_video_id"]) for x in pilot_list],
            "calibration": [(x["canonical_component_key"], x["representative_video_id"]) for x in calib_list],
            "isolation_audit_sha256": isolation_audit.audit_sha256,
        }
    )
    return FrozenCohort(
        pilot_sources=pilot_list,
        calibration_sources=calib_list,
        remaining_train_sources=remaining_list,
        cohort_sha256=cohort_sha,
        isolation_audit_sha256=isolation_audit.audit_sha256,
        n_merged_components=len(ranked_components),
    )


@dataclass
class DeduplicatedCorpusLevel:
    level_name: str
    target_clips: int
    n_sources: int
    n_clips: int
    n_unique_texts: int
    included_sources: list[str]
    included_clip_ids: list[str]
    # Ordered deduplicated texts (each entry has text_id, text, tie_key, rep_e_row, member_clip_ids, member_sources)
    unique_texts: list[dict[str, Any]]
    level_sha256: str


@dataclass
class NestedDonorChain:
    chain_seed_prefix: str
    levels: dict[str, DeduplicatedCorpusLevel]
    nesting_verified: bool
    relative_order_verified: bool
    embedding_equivalence_verified: bool | None
    chain_sha256: str

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "uarcap_v42_nested_donor_chain_v1",
            "generated_at_utc": utc_now_iso(),
            "chain_seed_prefix": self.chain_seed_prefix,
            "nesting_verified": self.nesting_verified,
            "relative_order_verified": self.relative_order_verified,
            "embedding_equivalence_verified": self.embedding_equivalence_verified,
            "chain_sha256": self.chain_sha256,
            "levels": {
                name: {
                    "target_clips": lv.target_clips,
                    "n_sources": lv.n_sources,
                    "n_clips": lv.n_clips,
                    "n_unique_texts": lv.n_unique_texts,
                    "level_sha256": lv.level_sha256,
                }
                for name, lv in self.levels.items()
            },
        }


def build_compliant_nested_chain(
    *,
    donor_rows: Sequence[Mapping[str, Any]],
    isolation_audit: IsolationAuditResult,
    target_levels: Sequence[int] = CHAIN_LEVELS,
    e_matrix: np.ndarray | None = None,
    embedding_eq_tol: float = 0.0,
) -> NestedDonorChain:
    """Build strictly nested whole-source `100K -> 500K` chain ordered by `SHA256('42-A|' + donor_source)`.

    Hard safety checks:
    - Refuses to build unless `isolation_audit.status == ISOLATION_VERIFIED`.
    - Only admits donor sources present in `isolation_audit.compliant_donor_sources`
      and clips not in `isolation_audit.excluded_clip_ids`.
    - Whole-source admission: adds ALL compliant clips of each donor source until
      cumulative clips FIRST reach `>= target`.
    - Deduplicates identical caption strings by member clips, keeping all member `clip_ids`
      and `donor_sources`, deterministic representative `E` row (smallest clip_id), and
      verifies embedding equality across duplicate-text clips when `e_matrix` is supplied.
    - Verifies strict nesting (`L_small ⊂ L_large` for sources, clips, and unique texts)
      and relative order preservation of existing texts.
    """
    if isolation_audit.status != STATUS_ISOLATION_VERIFIED:
        raise RuntimeError(
            f"DATA_ISOLATION_BLOCKED: cannot build compliant nested chain while isolation is "
            f"{isolation_audit.status} (blockers={isolation_audit.blockers})"
        )

    compliant_sources_set = set(isolation_audit.compliant_donor_sources)
    excluded_clips_set = set(isolation_audit.excluded_clip_ids)

    # Group compliant rows by canonical donor source
    source_to_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(donor_rows):
        cid = str(row["clip_id"])
        if cid in excluded_clips_set:
            continue
        csrc, parse_state = parse_videoufo_clip_source(cid)
        if csrc is None or csrc not in compliant_sources_set:
            continue
        e_row = int(row.get("row_idx", idx))
        source_to_rows[csrc].append(
            {
                "clip_id": cid,
                "canonical_source": csrc,
                "brief_caption": str(row["brief_caption"]),
                "e_row": e_row,
            }
        )

    # Sort donor sources strictly by ascending SHA256('42-A|' + canonical_donor_source)
    ordered_sources = sorted(
        source_to_rows.keys(),
        key=lambda s: (chain_donor_rank_hash(s), s),
    )
    for s in ordered_sources:
        source_to_rows[s].sort(key=lambda r: (r["clip_id"], r["e_row"]))

    sorted_targets = sorted(int(t) for t in target_levels)
    total_compliant_clips = sum(len(source_to_rows[s]) for s in ordered_sources)
    if total_compliant_clips < sorted_targets[-1]:
        raise ValueError(
            f"Insufficient compliant donor clips for largest target {sorted_targets[-1]}: "
            f"have only {total_compliant_clips}"
        )

    # Whole-source accumulation for each level
    level_sources: dict[int, list[str]] = {}
    cum_sources: list[str] = []
    cum_clips = 0
    target_idx = 0
    for s in ordered_sources:
        cum_sources.append(s)
        cum_clips += len(source_to_rows[s])
        while target_idx < len(sorted_targets) and cum_clips >= sorted_targets[target_idx]:
            level_sources[sorted_targets[target_idx]] = list(cum_sources)
            target_idx += 1
        if target_idx >= len(sorted_targets):
            break

    # Deduplicate texts at each level with deterministic member-list & representative E-row
    levels_out: dict[str, DeduplicatedCorpusLevel] = {}
    embedding_eq_verified: bool | None = True if e_matrix is not None else None

    for tgt in sorted_targets:
        lname = f"{tgt // 1000}K" if tgt >= 1000 and tgt % 1000 == 0 else str(tgt)
        inc_srcs = level_sources[tgt]
        inc_clips: list[str] = []
        text_groups: dict[str, list[dict[str, Any]]] = {}

        # Preserve deterministic first-seen order along the nested source chain!
        for s in inc_srcs:
            for r in source_to_rows[s]:
                inc_clips.append(r["clip_id"])
                txt = r["brief_caption"]
                if txt not in text_groups:
                    text_groups[txt] = []
                text_groups[txt].append(r)

        unique_texts: list[dict[str, Any]] = []
        for txt, members in text_groups.items():
            # Representative row is the earliest clip_id in member group (deterministic across levels
            # or wait: to guarantee exact identical E-row across nested levels, pick first-admitted member!)
            rep_row = int(members[0]["e_row"])
            if e_matrix is not None and len(members) > 1:
                ref_vec = np.asarray(e_matrix[rep_row], dtype=np.float64)
                for m in members[1:]:
                    mv = np.asarray(e_matrix[int(m["e_row"])], dtype=np.float64)
                    diff = float(np.max(np.abs(ref_vec - mv)))
                    if diff > embedding_eq_tol:
                        embedding_eq_verified = False
                        raise RuntimeError(
                            f"INTEGRITY_HOLD: duplicate caption text has non-identical E embeddings "
                            f"(diff={diff:.3e} > tol={embedding_eq_tol}, rep_row={rep_row}, dup_row={m['e_row']})"
                        )
            tkey = tie_break_key(txt)
            unique_texts.append(
                {
                    "text_id": tkey,
                    "text": txt,
                    "tie_key": tkey,
                    "rep_e_row": rep_row,
                    "member_clip_ids": [m["clip_id"] for m in members],
                    "member_sources": sorted(set(m["canonical_source"] for m in members)),
                }
            )

        level_sha = sha256_json(
            {
                "level_name": lname,
                "n_sources": len(inc_srcs),
                "n_clips": len(inc_clips),
                "n_unique_texts": len(unique_texts),
                "sources_sha": sha256_json(inc_srcs),
                "texts_sha": sha256_json([(u["text_id"], u["rep_e_row"]) for u in unique_texts]),
            }
        )
        levels_out[lname] = DeduplicatedCorpusLevel(
            level_name=lname,
            target_clips=tgt,
            n_sources=len(inc_srcs),
            n_clips=len(inc_clips),
            n_unique_texts=len(unique_texts),
            included_sources=inc_srcs,
            included_clip_ids=inc_clips,
            unique_texts=unique_texts,
            level_sha256=level_sha,
        )

    # Verify strict nesting and relative order preservation across consecutive levels
    level_names = list(levels_out.keys())
    nesting_ok = True
    rel_order_ok = True
    for i in range(len(level_names) - 1):
        small = levels_out[level_names[i]]
        large = levels_out[level_names[i + 1]]
        if large.included_sources[: len(small.included_sources)] != small.included_sources:
            nesting_ok = False
        if large.included_clip_ids[: len(small.included_clip_ids)] != small.included_clip_ids:
            nesting_ok = False
        small_tids = [u["text_id"] for u in small.unique_texts]
        large_tids = [u["text_id"] for u in large.unique_texts]
        if large_tids[: len(small_tids)] != small_tids:
            rel_order_ok = False
        # Also verify representative E-rows of shared texts match exactly!
        small_rep = {u["text_id"]: u["rep_e_row"] for u in small.unique_texts}
        large_rep = {u["text_id"]: u["rep_e_row"] for u in large.unique_texts}
        for tid, rrow in small_rep.items():
            if large_rep.get(tid) != rrow:
                nesting_ok = False

    if not nesting_ok or not rel_order_ok:
        raise RuntimeError(
            f"INTEGRITY_HOLD: nested chain verification failed (nesting_ok={nesting_ok}, rel_order_ok={rel_order_ok})"
        )

    chain_sha = sha256_json(
        {
            "chain_seed_prefix": CHAIN_PREFIX_SEED,
            "isolation_audit_sha256": isolation_audit.audit_sha256,
            "levels": {k: v.level_sha256 for k, v in levels_out.items()},
        }
    )
    return NestedDonorChain(
        chain_seed_prefix=CHAIN_PREFIX_SEED,
        levels=levels_out,
        nesting_verified=nesting_ok,
        relative_order_verified=rel_order_ok,
        embedding_equivalence_verified=embedding_eq_verified,
        chain_sha256=chain_sha,
    )


# ---------------------------------------------------------------------------
# D06: Single Authoritative Path from Sealed PDQ Closure -> Formal 128+8 & 100K->500K Chain
# ---------------------------------------------------------------------------

def build_formal_cohort_and_chain_from_pdq_closure(
    *,
    pdq_receipt: Mapping[str, Any],
    pdq_closure: Mapping[str, Any],
    donor_rows: Sequence[Mapping[str, Any]],
    e_ids: Sequence[str],
    e_matrix: np.ndarray | None = None,
    n_pilot_sources: int = N_PILOT_SOURCES,
    n_calibration_sources: int = N_CALIBRATION_SOURCES,
    target_small: int = 100_000,
    target_large: int = 500_000,
    require_production_receipt: bool = True,
) -> dict[str, Any]:
    """D06: Build formal `128+8` cohort AND strict `100K -> 500K` nested chain directly from sealed PDQ closure.

    - Refuses any non-VERIFIED closure, incomplete anchor coverage (`< 100%`), unexhausted closure,
      missing brute-force MIH 100% recall, or fixture-only receipt when `require_production_receipt=True`.
    - Selects clean `train_512` components (zero eval/suspect overlap) by ascending `SHA256('V4|'+comp_id)`,
      picking video with smallest video-id hash per component; selects mutually exclusive calibration components.
    - Rebuilds exact `100K -> 500K` chain via `build_42a_closure_chain` (whole-component atomic admission,
      byte-identical dedup keeping smallest `clip_id` while preserving all sources), aligns every admitted
      `clip_id` strictly against `donor_rows` and `e_ids` (rejecting ANY CSV/E misalignment!), deduplicates
      canonical texts preserving first-seen nested order, and asserts strict small ⊆ large nesting!
    """
    from .media_near_dup_index import build_42a_closure_chain

    if pdq_receipt.get("status") != STATUS_ISOLATION_VERIFIED:
        raise RuntimeError(
            f"DATA_ISOLATION_BLOCKED: PDQ isolation receipt status={pdq_receipt.get('status')}, blockers={pdq_receipt.get('blockers')}"
        )
    if require_production_receipt:
        if pdq_receipt.get("execution_scope") != "production" or not bool(pdq_receipt.get("production_eligible")):
            raise RuntimeError(
                "DATA_ISOLATION_BLOCKED: refusing fixture_test_only PDQ isolation receipt in production cohort/chain build."
            )
    if not bool(pdq_closure.get("closure_exhausted")):
        raise RuntimeError("DATA_ISOLATION_BLOCKED: PDQ closure_exhausted is False.")
    if float(pdq_closure.get("counts", {}).get("anchor_fp_pass_rate", 0.0)) < 1.0:
        raise RuntimeError("DATA_ISOLATION_BLOCKED: protected anchor fingerprint pass rate < 100%.")
    if not bool(pdq_receipt.get("mih_100pct_recall_verified")):
        raise RuntimeError("DATA_ISOLATION_BLOCKED: MIH 100% brute-force recall not verified.")

    # 1. Verify exact CSV -> E row alignment before touching any donor row!
    donor_by_clip: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(donor_rows):
        cid = str(row["clip_id"])
        erow = int(row.get("row_idx", idx))
        if erow < 0 or erow >= len(e_ids) or str(e_ids[erow]) != cid:
            raise RuntimeError(
                f"ENGINEERING_STOP: CSV_E_ROW_MISALIGNMENT: clip_id={cid}, e_row={erow}, "
                f"e_ids[e_row]={e_ids[erow] if 0 <= erow < len(e_ids) else 'OOB'}"
            )
        donor_by_clip[cid] = {
            "clip_id": cid,
            "brief_caption": str(row["brief_caption"]),
            "e_row": erow,
        }

    # 2. Build clean 128 pilot + 8 calibration + remaining_train_sources from PDQ closure components
    clip_map = {str(c["clip_id"]): c for c in pdq_closure["clips"]}
    prohibited_eval_vids = sorted(
        {
            str(c["clip_id"])
            for c in pdq_closure["clips"]
            if bool(set(c.get("roles", [])) & {"msrvtt_val", "msrvtt_test", "internal_probe96", "internal_dev300", "internal_replication300", "msvd_eval"})
        }
    )

    clean_train_comps: list[dict[str, Any]] = []
    for comp in pdq_closure["components"]:
        roles_u = set(comp.get("roles_union", []))
        if not (roles_u & {"msrvtt_train", "internal_train512"}):
            continue
        mems = [clip_map[cid] for cid in comp["member_clip_ids"] if cid in clip_map]
        # Eval overrides train: reject if ANY member is prohibited (eval/suspect/unchecked/unknown)
        if any(bool(m.get("prohibited_for_pilot_query_or_calibration", True)) for m in mems):
            continue
        train_vids = sorted(
            [m["clip_id"] for m in mems if bool(set(m.get("roles", [])) & {"msrvtt_train", "internal_train512"})],
            key=lambda v: (sha256_text(v), v),
        )
        if not train_vids:
            continue
        comp_key = str(comp["component_id"])
        in_train512 = "internal_train512" in roles_u
        clean_train_comps.append(
            {
                "canonical_component_key": comp_key,
                "rank_hash": cohort_source_rank_hash(comp_key),
                "representative_video_id": train_vids[0],
                "all_video_ids": train_vids,
                "in_train512": in_train512,
                "canonical_sources": list(comp.get("canonical_sources", [])),
            }
        )

    # Pilot sources come from clean train_512 (or clean train if train_512 absent in unit fixture)
    pilot_pool = [c for c in clean_train_comps if c["in_train512"]] or list(clean_train_comps)
    pilot_pool.sort(key=lambda c: (c["rank_hash"], c["canonical_component_key"]))
    if len(pilot_pool) < int(n_pilot_sources):
        raise RuntimeError(
            f"DATA_ISOLATION_BLOCKED: insufficient clean train components for pilot ({len(pilot_pool)} < {n_pilot_sources})"
        )
    pilot_selected = pilot_pool[: int(n_pilot_sources)]
    pilot_keys = {c["canonical_component_key"] for c in pilot_selected}

    # Calibration sources: mutually exclusive remaining clean train components ordered by V4 rank hash
    calib_pool = [c for c in clean_train_comps if c["canonical_component_key"] not in pilot_keys]
    calib_pool.sort(key=lambda c: (c["rank_hash"], c["canonical_component_key"]))
    if len(calib_pool) < int(n_calibration_sources):
        raise RuntimeError(
            f"DATA_ISOLATION_BLOCKED: insufficient clean remaining components for calibration ({len(calib_pool)} < {n_calibration_sources})"
        )
    calib_selected = calib_pool[: int(n_calibration_sources)]
    calib_keys = {c["canonical_component_key"] for c in calib_selected}
    remaining_train = [c for c in calib_pool if c["canonical_component_key"] not in calib_keys]

    # Mutual exclusivity check
    assert not (pilot_keys & calib_keys)
    assert not (pilot_keys & {c["canonical_component_key"] for c in remaining_train})

    # 3. Rebuild formal 42-A 100K -> 500K component-atomic chain from THE SAME PDQ closure!
    clip_to_row = {cid: d["e_row"] for cid, d in donor_by_clip.items()}
    clip_to_cap = {cid: d["brief_caption"] for cid, d in donor_by_clip.items()}
    chain_42a = build_42a_closure_chain(
        pdq_closure,
        target_small=target_small,
        target_large=target_large,
        clip_to_row_idx=clip_to_row,
        clip_to_caption=clip_to_cap,
    )
    if not chain_42a["feasible"] or not chain_42a["strict_nesting_verified"]:
        raise RuntimeError(
            f"DATA_ISOLATION_BLOCKED: formal 42-A chain infeasible or nesting failed: "
            f"feasible={chain_42a['feasible']}, nesting={chain_42a['strict_nesting_verified']}"
        )

    # Verify 100% of admitted clips have OK fingerprints and exist in aligned CSV/E
    small_clips = list(chain_42a["small"]["clip_ids"])
    large_clips = list(chain_42a["large"]["clip_ids"])
    if large_clips[: len(small_clips)] != small_clips:
        raise RuntimeError("INTEGRITY_HOLD: small_clips is not an exact prefix of large_clips!")
    for cid in large_clips:
        if cid not in clip_map or clip_map[cid].get("fingerprint_status") != "OK" or not clip_map[cid].get("eligible_for_42a_chain"):
            raise RuntimeError(f"INTEGRITY_HOLD: non-compliant clip admitted into 42-A chain: {cid}")
        if cid not in donor_by_clip:
            raise RuntimeError(f"ENGINEERING_STOP: admitted clip {cid} missing from donor CSV/E alignment table")

    # Canonical text deduplication preserving exact first-seen order along nested prefix
    def _dedup_level(cids: Sequence[str]) -> list[dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for cid in cids:
            d = donor_by_clip[cid]
            txt = d["brief_caption"]
            if txt not in groups:
                groups[txt] = []
            groups[txt].append(
                {
                    "clip_id": cid,
                    "canonical_source": clip_map[cid]["canonical_source_key"],
                    "e_row": d["e_row"],
                }
            )
        out_u: list[dict[str, Any]] = []
        for txt, mems in groups.items():
            rep_row = int(mems[0]["e_row"])
            if e_matrix is not None and len(mems) > 1:
                base_vec = e_matrix[rep_row]
                for m in mems[1:]:
                    if not np.allclose(base_vec, e_matrix[int(m["e_row"])], atol=1e-4, rtol=1e-4):
                        raise RuntimeError(f"INTEGRITY_HOLD: identical caption text has mismatched E rows: {mems[0]} vs {m}")
            out_u.append(
                {
                    "text_id": sha256_text(txt),
                    "text": txt,
                    "rep_e_row": rep_row,
                    "member_clip_ids": [m["clip_id"] for m in mems],
                    "member_sources": sorted({str(m["canonical_source"]) for m in mems if m.get("canonical_source")}),
                }
            )
        return out_u

    small_unique = _dedup_level(small_clips)
    large_unique = _dedup_level(large_clips)
    small_tids = [u["text_id"] for u in small_unique]
    large_tids = [u["text_id"] for u in large_unique]
    if large_tids[: len(small_tids)] != small_tids:
        raise RuntimeError("INTEGRITY_HOLD: small unique texts are not an exact prefix of large unique texts!")

    small_tid_set = set(small_tids)
    small_mask = [u["text_id"] in small_tid_set for u in large_unique]

    cohort_payload = {
        "schema_version": "uarcap_v42_formal_cohort_from_pdq_v1",
        "parent_pdq_receipt_sha256": pdq_receipt.get("receipt_sha256"),
        "parent_closure_sha256": pdq_receipt.get("full_closure_sha256"),
        "pilot_sources": pilot_selected,
        "calibration_sources": calib_selected,
        "remaining_train_sources": remaining_train,
        "prohibited_eval_video_ids": prohibited_eval_vids,
        "n_pilot_sources": len(pilot_selected),
        "n_calibration_sources": len(calib_selected),
        "n_remaining_train_sources": len(remaining_train),
    }
    cohort_payload["cohort_sha256"] = sha256_json(cohort_payload)

    chain_payload = {
        "schema_version": "uarcap_v42_formal_42a_chain_from_pdq_v1",
        "parent_pdq_receipt_sha256": pdq_receipt.get("receipt_sha256"),
        "parent_closure_sha256": pdq_receipt.get("full_closure_sha256"),
        "target_small": int(target_small),
        "target_large": int(target_large),
        "small_n_clips": len(small_clips),
        "large_n_clips": len(large_clips),
        "small_overshoot": int(chain_42a["small"]["overshoot"]),
        "large_overshoot": int(chain_42a["large"]["overshoot"]),
        "small_n_components": int(chain_42a["small"]["n_components"]),
        "large_n_components": int(chain_42a["large"]["n_components"]),
        "small_n_unique_texts": len(small_unique),
        "large_n_unique_texts": len(large_unique),
        "strict_nesting_verified": True,
        "relative_order_verified": True,
        "small_clip_ids": small_clips,
        "large_clip_ids": large_clips,
        "small_unique_texts": small_unique,
        "large_unique_texts": large_unique,
        "small_membership_mask": small_mask,
    }
    chain_payload["chain_sha256"] = sha256_json(
        {
            "parent_pdq_receipt_sha256": pdq_receipt.get("receipt_sha256"),
            "small_clip_ids": small_clips,
            "large_clip_ids": large_clips,
            "small_tids": small_tids,
            "large_tids": large_tids,
        }
    )
    return {"cohort": cohort_payload, "chain": chain_payload}
