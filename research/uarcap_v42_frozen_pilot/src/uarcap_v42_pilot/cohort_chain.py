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
