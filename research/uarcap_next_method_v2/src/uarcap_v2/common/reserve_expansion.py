"""Source-Ordered Reserve Training Pool Expansion (3,460 Reserve Clusters / 4,830 Videos).

Strictly obeys Section 2 rules:
1. Preserves existing `probe_96` (96/141), `train_512` (512/709), `dev_300` (300/408),
   and `replication_300` (300/425) splits and all historical receipts untouched.
2. Expands training sources ONLY from `reserve_train_pool` (3,460 clusters / 4,830 videos)
   in deterministic sorted source-cluster order into nested cumulative training tiers:
     - `train_512`  (existing 512 sources)
     - `train_1024` (+512 reserve sources)
     - `train_2048` (+1,024 more reserve sources)
     - `train_3972` (all remaining reserve sources = 3,972 independent training sources)
3. Zero videos from `probe_96`, `dev_300`, `replication_300`, or legacy `test2990` are ever
   added to training; multiple clips from the same source cluster are never double-counted
   as independent sources.
4. Explicitly records pretraining-exposure disclosure: internal source isolation guarantees
   zero overlap across internal splits, NOT that the frozen EVCap checkpoint never saw
   official MSR-VTT training videos during its original upstream training.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[5]
_V1_SRC = _REPO_ROOT / "research" / "uarcap_next_method" / "src"
if str(_V1_SRC) not in sys.path:
    sys.path.insert(0, str(_V1_SRC))

from uarcap_next.common.atomic_io import sha256_json, utc_now_iso  # noqa: E402


def build_reserve_source_expansion_manifest(
    base_split_manifest: Mapping[str, Any],
    *,
    tier_target_source_counts: Sequence[int] = (512, 1024, 2048, 3972),
    available_video_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Deterministically expand training splits from `reserve_train_pool` in fixed source order."""
    splits_clusters = base_split_manifest["splits_clusters"]
    splits_videos = base_split_manifest["splits_videos"]
    v2c = base_split_manifest["video_to_cluster"]

    protected_splits = ("probe_96", "dev_300", "replication_300")
    protected_clusters: set[str] = set()
    protected_videos: set[str] = set()
    for sp in protected_splits:
        protected_clusters.update(splits_clusters.get(sp, []))
        protected_videos.update(splits_videos.get(sp, []))

    base_train_clusters = sorted(splits_clusters.get("train_512", []))
    reserve_clusters = sorted(
        cid for cid in splits_clusters.get("reserve_train_pool", []) if cid not in protected_clusters
    )

    # Map cluster -> sorted video list strictly filtered to allowed training pool
    cluster_to_vids: dict[str, list[str]] = {}
    for vid in list(splits_videos.get("train_512", [])) + list(splits_videos.get("reserve_train_pool", [])):
        if vid in protected_videos:
            continue
        if available_video_ids is not None and vid not in available_video_ids:
            continue
        cid = v2c.get(vid)
        if cid and cid not in protected_clusters:
            cluster_to_vids.setdefault(cid, []).append(vid)
    for cid in cluster_to_vids:
        cluster_to_vids[cid] = sorted(set(cluster_to_vids[cid]))

    ordered_train_clusters = [c for c in base_train_clusters if c in cluster_to_vids] + [
        c for c in reserve_clusters if c in cluster_to_vids
    ]

    # Build cumulative tiers & disjoint incremental asset-prep batches
    tiers_clusters: dict[str, list[str]] = {}
    tiers_videos: dict[str, list[str]] = {}
    for target_n in tier_target_source_counts:
        take = min(int(target_n), len(ordered_train_clusters))
        cids = ordered_train_clusters[:take]
        vids = sorted(v for c in cids for v in cluster_to_vids[c])
        tname = f"train_{target_n}"
        tiers_clusters[tname] = cids
        tiers_videos[tname] = vids

    # Disjoint reserve expansion batches for asset preparation (excluding already-cached train_512)
    existing_base_set = set(base_train_clusters)
    rem_reserve = [c for c in ordered_train_clusters if c not in existing_base_set]
    batch1_cut = min(1536, len(rem_reserve))  # brings 512 -> 2,048 sources
    batch1_clusters = rem_reserve[:batch1_cut]
    batch2_clusters = rem_reserve[batch1_cut:]

    batches = {
        "batch1_512_to_2048": {
            "n_new_source_clusters": len(batch1_clusters),
            "n_new_videos": sum(len(cluster_to_vids[c]) for c in batch1_clusters),
            "clusters": batch1_clusters,
            "videos": sorted(v for c in batch1_clusters for v in cluster_to_vids[c]),
        },
        "batch2_2048_to_all": {
            "n_new_source_clusters": len(batch2_clusters),
            "n_new_videos": sum(len(cluster_to_vids[c]) for c in batch2_clusters),
            "clusters": batch2_clusters,
            "videos": sorted(v for c in batch2_clusters for v in cluster_to_vids[c]),
        },
    }

    # Verify zero contamination with protected splits
    all_expanded_vids = {v for vs in tiers_videos.values() for v in vs}
    all_expanded_clusters = {c for cs in tiers_clusters.values() for c in cs}
    leak_vids = sorted(all_expanded_vids & protected_videos)
    leak_clusters = sorted(all_expanded_clusters & protected_clusters)
    if leak_vids or leak_clusters:
        raise RuntimeError(f"Reserve expansion contamination detected: vids={len(leak_vids)}, clusters={len(leak_clusters)}")

    manifest = {
        "schema_version": "uarcap_v2_reserve_expansion_manifest_v1",
        "created_at_utc": utc_now_iso(),
        "parent_split_manifest_sha256": base_split_manifest.get("manifest_sha256", "UNKNOWN"),
        "protected_splits_untouched": list(protected_splits),
        "pretraining_exposure_disclosure": (
            "All expanded clusters come strictly from official MSR-VTT training sources and are "
            "disjoint from probe_96, dev_300, replication_300, and test2990. However, internal "
            "source isolation does NOT prove the frozen EVCap checkpoint never saw official MSR-VTT "
            "training videos during original upstream training; external unseen confirmation requires "
            "a strictly separate benchmark."
        ),
        "summary": {
            "base_train_clusters": len(base_train_clusters),
            "reserve_clusters_available": len(rem_reserve),
            "total_train_clusters_available": len(ordered_train_clusters),
            "total_train_videos_available": sum(len(cluster_to_vids[c]) for c in ordered_train_clusters),
            "tier_counts": {
                k: {"n_source_clusters": len(tiers_clusters[k]), "n_videos": len(tiers_videos[k])}
                for k in tiers_clusters
            },
            "batch1_new_videos": batches["batch1_512_to_2048"]["n_new_videos"],
            "batch2_new_videos": batches["batch2_2048_to_all"]["n_new_videos"],
            "zero_overlap_with_protected_splits": True,
        },
        "tiers_clusters": tiers_clusters,
        "tiers_videos": tiers_videos,
        "expansion_batches": batches,
    }
    manifest["expansion_manifest_sha256"] = sha256_json(
        {"tiers_clusters": tiers_clusters, "tiers_videos": tiers_videos}
    )
    return manifest
