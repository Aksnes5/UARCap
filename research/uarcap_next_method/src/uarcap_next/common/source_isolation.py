"""Source-Isolated Data Splitting & Leakage Prevention Protocol (Stage 0).

Addresses the historical MSR-VTT leakage documented by the independent audit:
- Historical dev300 and test2690 share 141 underlying YouTube source videos and 27
  time-overlapping clip pairs, so neither may be treated as an independent confirmation set.
- Previously inspected MSVD test670 cannot be labeled an unseen external confirmation set.

This module groups videos into connected components by:
1. Canonical source video identifier (YouTube ID extracted from URL / explicit source_id).
2. Optional media file SHA256 / content hash when available.
3. Temporal overlap on the same source video (merged automatically when same source ID).

All internal development splits (`probe_96`, `train_512`, `dev_300`, `replication_300`) are
partitioned strictly at the source-cluster level from official training sources, and every
retrieval candidate pool excludes both the query video itself and all same-source videos.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from .atomic_io import sha256_json, utc_now_iso

YOUTUBE_ID_RE = re.compile(
    r"(?:v=|youtu\.be/|youtube\.com/(?:embed|shorts|watch\?.*?v=))([A-Za-z0-9_-]{11})"
)


@dataclass(frozen=True)
class VideoSourceRecord:
    video_id: str
    split_origin: str  # e.g. "msrvtt_train", "msrvtt_val", "msrvtt_test"
    source_id: str | None = None
    url: str | None = None
    start_time: float | None = None
    end_time: float | None = None
    content_hash: str | None = None


def extract_canonical_source_id(record: Mapping[str, Any] | VideoSourceRecord) -> tuple[str, bool]:
    """Extract canonical source video ID and return `(source_key, is_verified_source)`.

    Samples lacking verifiable source metadata receive `UNVERIFIED::<video_id>` with
    `is_verified_source=False` so they can never be silently claimed as source-independent.
    """
    if isinstance(record, VideoSourceRecord):
        vid = record.video_id
        src = record.source_id
        url = record.url
    else:
        vid = str(record.get("video_id") or record.get("id") or "")
        src = record.get("source_id") or record.get("youtube_id")
        url = record.get("url")

    if src is not None and str(src).strip():
        return f"SRC::{str(src).strip()}", True

    if url is not None and str(url).strip():
        m = YOUTUBE_ID_RE.search(str(url).strip())
        if m:
            return f"YT::{m.group(1)}", True
        norm_url = str(url).strip().lower()
        return f"URL::{hashlib.sha256(norm_url.encode('utf-8')).hexdigest()[:16]}", True

    return f"UNVERIFIED::{vid}", False


class _UnionFind:
    def __init__(self, items: Sequence[str]) -> None:
        self.parent: dict[str, str] = {x: x for x in items}

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def intervals_overlap(
    start_a: float | None,
    end_a: float | None,
    start_b: float | None,
    end_b: float | None,
    margin_sec: float = 0.0,
) -> bool:
    if start_a is None or end_a is None or start_b is None or end_b is None:
        return False
    return max(start_a, start_b) < min(end_a, end_b) + margin_sec


def build_source_clusters(
    records: Sequence[VideoSourceRecord | Mapping[str, Any]],
) -> dict[str, Any]:
    """Cluster videos into source-isolated connected components.

    Two videos are placed in the same cluster if they share:
    - The same verified canonical source_id / YouTube ID; OR
    - The same non-empty content_hash (file hash or visual hash).
    Also explicitly counts intra-source temporal overlaps for audit reporting.
    """
    norm_records: list[VideoSourceRecord] = []
    for r in records:
        if isinstance(r, VideoSourceRecord):
            norm_records.append(r)
        else:
            norm_records.append(
                VideoSourceRecord(
                    video_id=str(r.get("video_id") or r.get("id")),
                    split_origin=str(r.get("split_origin") or r.get("split") or "unknown"),
                    source_id=r.get("source_id") or r.get("youtube_id"),
                    url=r.get("url"),
                    start_time=float(r["start_time"]) if r.get("start_time") is not None else None,
                    end_time=float(r["end_time"]) if r.get("end_time") is not None else None,
                    content_hash=str(r["content_hash"]) if r.get("content_hash") else None,
                )
            )

    vids = [r.video_id for r in norm_records]
    if len(set(vids)) != len(vids):
        raise ValueError("Duplicate video_id entries detected in source metadata records.")

    uf = _UnionFind(vids)
    by_source: dict[str, list[VideoSourceRecord]] = defaultdict(list)
    by_hash: dict[str, list[str]] = defaultdict(list)
    verified_flag: dict[str, bool] = {}
    canonical_src_by_vid: dict[str, str] = {}

    for r in norm_records:
        skey, is_ver = extract_canonical_source_id(r)
        verified_flag[r.video_id] = is_ver
        canonical_src_by_vid[r.video_id] = skey
        if is_ver:
            by_source[skey].append(r)
        if r.content_hash:
            by_hash[r.content_hash].append(r.video_id)

    overlap_pairs: list[tuple[str, str, str]] = []
    for skey, group in by_source.items():
        if len(group) > 1:
            anchor = group[0].video_id
            for g in group[1:]:
                uf.union(anchor, g.video_id)
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    if intervals_overlap(
                        group[i].start_time,
                        group[i].end_time,
                        group[j].start_time,
                        group[j].end_time,
                    ):
                        overlap_pairs.append((group[i].video_id, group[j].video_id, skey))

    for hkey, group_vids in by_hash.items():
        if len(group_vids) > 1:
            anchor = group_vids[0]
            for v in group_vids[1:]:
                uf.union(anchor, v)

    clusters: dict[str, list[str]] = defaultdict(list)
    vid_to_cluster: dict[str, str] = {}
    for r in norm_records:
        root = uf.find(r.video_id)
        cid = f"CLUSTER::{canonical_src_by_vid[root]}"
        clusters[cid].append(r.video_id)
        vid_to_cluster[r.video_id] = cid

    for cid in clusters:
        clusters[cid].sort()

    unverified_vids = sorted(v for v, ok in verified_flag.items() if not ok)
    return {
        "n_videos": len(norm_records),
        "n_clusters": len(clusters),
        "n_verified_videos": len(norm_records) - len(unverified_vids),
        "n_unverified_videos": len(unverified_vids),
        "unverified_video_ids": unverified_vids,
        "n_temporal_overlap_pairs": len(overlap_pairs),
        "temporal_overlap_pairs": overlap_pairs[:200],
        "clusters": dict(sorted(clusters.items())),
        "video_to_cluster": vid_to_cluster,
        "video_verified": verified_flag,
        "records": {r.video_id: asdict(r) for r in norm_records},
    }


def create_source_isolated_splits(
    records: Sequence[VideoSourceRecord | Mapping[str, Any]],
    *,
    split_source_counts: Mapping[str, int] | None = None,
    allowed_origins: Sequence[str] = ("train", "msrvtt_train", "train_val", "msrvtt_trainval"),
    exclude_clusters: set[str] | None = None,
    require_verified_sources: bool = True,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Build strictly disjoint source-isolated internal development splits.

    Default sizes follow Codex's feasibility plan:
    - `probe_96`: 96 independent training sources (Stage B1 mechanism probe)
    - `train_512`: 512 independent training sources (Stage B2 utility learner training)
    - `dev_300`: 300 independent training sources (Stage B2 internal dev evaluation)
    - `replication_300`: 300 independent training sources (one-shot pre-frozen replication)

    Remaining eligible sources are placed in `reserve_train_pool`.
    Any video whose cluster touches an excluded origin (e.g. legacy test2990) is excluded
    from all internal development splits to guarantee zero source leakage.
    """
    if split_source_counts is None:
        split_source_counts = {
            "probe_96": 96,
            "train_512": 512,
            "dev_300": 300,
            "replication_300": 300,
        }

    cluster_info = build_source_clusters(records)
    allowed_set = {a.lower() for a in allowed_origins}
    rec_map = cluster_info["records"]
    vid_verified = cluster_info["video_verified"]

    # Determine clusters contaminated by non-allowed origins (e.g., official test split)
    contaminated_clusters: set[str] = set(exclude_clusters or set())
    for cid, vids in cluster_info["clusters"].items():
        origins = {str(rec_map[v]["split_origin"]).lower() for v in vids}
        if not origins.issubset(allowed_set):
            contaminated_clusters.add(cid)
        if require_verified_sources and any(not vid_verified[v] for v in vids):
            contaminated_clusters.add(cid)

    eligible_clusters = sorted(
        cid for cid in cluster_info["clusters"] if cid not in contaminated_clusters
    )
    rng = random.Random(seed)
    rng.shuffle(eligible_clusters)

    total_requested = sum(int(v) for v in split_source_counts.values())
    status = "PASS" if len(eligible_clusters) >= total_requested else "INSUFFICIENT_SOURCES"

    splits_clusters: dict[str, list[str]] = {}
    splits_videos: dict[str, list[str]] = {}
    cursor = 0
    for name, req_n in split_source_counts.items():
        take = min(int(req_n), max(0, len(eligible_clusters) - cursor))
        chosen_cids = sorted(eligible_clusters[cursor : cursor + take])
        cursor += take
        splits_clusters[name] = chosen_cids
        vids: list[str] = []
        for cid in chosen_cids:
            vids.extend(cluster_info["clusters"][cid])
        splits_videos[name] = sorted(vids)

    reserve_cids = sorted(eligible_clusters[cursor:])
    splits_clusters["reserve_train_pool"] = reserve_cids
    reserve_vids: list[str] = []
    for cid in reserve_cids:
        reserve_vids.extend(cluster_info["clusters"][cid])
    splits_videos["reserve_train_pool"] = sorted(reserve_vids)

    leakage_audit = verify_split_disjointness(splits_videos, cluster_info["video_to_cluster"])
    if not leakage_audit["is_disjoint"]:
        status = "FAILED_LEAKAGE"

    manifest = {
        "schema_version": "uarcap_next_source_split_manifest_v1",
        "created_at_utc": utc_now_iso(),
        "status": status,
        "seed": seed,
        "allowed_origins": list(allowed_origins),
        "require_verified_sources": require_verified_sources,
        "historical_confirmation_restrictions": {
            "legacy_dev300_allowed_as_confirmation": False,
            "legacy_test2690_allowed_as_confirmation": False,
            "legacy_msvd_test670_allowed_as_unseen_external": False,
            "reason": (
                "Historical dev300/test2690 share 141 source videos and 27 overlapping pairs; "
                "MSVD test670 was previously inspected and cannot be claimed unseen."
            ),
        },
        "summary": {
            "total_input_videos": cluster_info["n_videos"],
            "total_clusters": cluster_info["n_clusters"],
            "n_unverified_videos": cluster_info["n_unverified_videos"],
            "n_contaminated_or_excluded_clusters": len(contaminated_clusters),
            "n_eligible_clusters": len(eligible_clusters),
            "n_requested_clusters": total_requested,
            "n_temporal_overlap_pairs_detected": cluster_info["n_temporal_overlap_pairs"],
            "split_cluster_counts": {k: len(v) for k, v in splits_clusters.items()},
            "split_video_counts": {k: len(v) for k, v in splits_videos.items()},
        },
        "leakage_audit": leakage_audit,
        "splits_clusters": splits_clusters,
        "splits_videos": splits_videos,
        "video_to_cluster": cluster_info["video_to_cluster"],
    }
    manifest["manifest_sha256"] = sha256_json(
        {
            "splits_clusters": splits_clusters,
            "splits_videos": splits_videos,
            "seed": seed,
        }
    )
    return manifest


def verify_split_disjointness(
    splits_videos: Mapping[str, Sequence[str]],
    video_to_cluster: Mapping[str, str],
) -> dict[str, Any]:
    """Verify zero video overlap AND zero source-cluster overlap across all splits."""
    split_names = sorted(splits_videos.keys())
    video_overlaps: list[dict[str, Any]] = []
    cluster_overlaps: list[dict[str, Any]] = []

    split_vid_sets = {k: set(splits_videos[k]) for k in split_names}
    split_cluster_sets = {
        k: {video_to_cluster.get(v, f"MISSING::{v}") for v in splits_videos[k]}
        for k in split_names
    }

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            sa, sb = split_names[i], split_names[j]
            v_inter = sorted(split_vid_sets[sa] & split_vid_sets[sb])
            c_inter = sorted(split_cluster_sets[sa] & split_cluster_sets[sb])
            if v_inter:
                video_overlaps.append({"split_a": sa, "split_b": sb, "count": len(v_inter), "sample": v_inter[:10]})
            if c_inter:
                cluster_overlaps.append({"split_a": sa, "split_b": sb, "count": len(c_inter), "sample": c_inter[:10]})

    return {
        "is_disjoint": (len(video_overlaps) == 0 and len(cluster_overlaps) == 0),
        "n_video_overlap_pairs": len(video_overlaps),
        "n_cluster_overlap_pairs": len(cluster_overlaps),
        "video_overlaps": video_overlaps,
        "cluster_overlaps": cluster_overlaps,
    }


def filter_retrieval_candidates_by_source(
    query_video_id: str,
    candidates: Sequence[Mapping[str, Any]],
    video_to_cluster: Mapping[str, str],
    *,
    external_source_key_field: str = "source_id",
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Remove self-hits and same-source videos from a retrieval candidate list.

    Works for both in-database candidates (matched via `video_to_cluster` / `video_id`)
    and external database candidates (VideoUFO, matched if `source_id` / `url` resolves
    to the query's canonical source cluster).
    """
    q_cluster = video_to_cluster.get(query_video_id)
    q_raw_src = q_cluster.split("CLUSTER::", 1)[1] if (q_cluster and "CLUSTER::" in q_cluster) else None

    kept: list[dict[str, Any]] = []
    stats = {
        "n_input": len(candidates),
        "n_excluded_self": 0,
        "n_excluded_same_source": 0,
        "n_unverified_external": 0,
        "n_kept": 0,
    }

    for cand in candidates:
        cid = str(cand.get("video_id") or cand.get("cand_video_id") or "")
        if cid and cid == query_video_id:
            stats["n_excluded_self"] += 1
            continue

        c_cluster = video_to_cluster.get(cid) if cid else None
        if q_cluster is not None and c_cluster is not None and c_cluster == q_cluster:
            stats["n_excluded_same_source"] += 1
            continue

        # Check external source metadata if present
        ext_src = cand.get(external_source_key_field) or cand.get("url")
        if ext_src:
            ext_key, is_ver = extract_canonical_source_id(
                {"video_id": cid or "ext", "source_id": cand.get(external_source_key_field), "url": cand.get("url")}
            )
            if is_ver and q_raw_src is not None and ext_key == q_raw_src:
                stats["n_excluded_same_source"] += 1
                continue
        elif cid and cid not in video_to_cluster:
            stats["n_unverified_external"] += 1

        kept.append(dict(cand))

    stats["n_kept"] = len(kept)
    return kept, stats
