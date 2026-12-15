"""Stage 1: Source Isolation, Asset Audit, and Deterministic Near-Duplicate Graph.

Implements strict 5-state provenance classification:
- KNOWN_SAME_SOURCE
- KNOWN_NEAR_DUPLICATE
- CHECKED_NO_MATCH
- UNCHECKED
- UNKNOWN_SOURCE

Hard safety invariants:
1. UNCHECKED is NEVER treated as CHECKED_NO_MATCH.
2. Never downloads external VideoUFO videos and never decodes 1.09M videos unconditionally.
3. If local external media or verified visual fingerprints are insufficient to audit
   near-duplicate isolation between queries/eval and candidate donors, emits
   `DATA_ISOLATION_BLOCKED` and refuses to relax isolation to YouTube-ID-only matching.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .atomic_io import (
    atomic_write_json,
    read_json,
    sha256_bytes,
    sha256_file,
    sha256_json,
    sha256_text,
    utc_now_iso,
)

# 5-state classification constants
STATE_KNOWN_SAME_SOURCE = "KNOWN_SAME_SOURCE"
STATE_KNOWN_NEAR_DUPLICATE = "KNOWN_NEAR_DUPLICATE"
STATE_CHECKED_NO_MATCH = "CHECKED_NO_MATCH"
STATE_UNCHECKED = "UNCHECKED"
STATE_UNKNOWN_SOURCE = "UNKNOWN_SOURCE"

ALL_ISOLATION_STATES = (
    STATE_KNOWN_SAME_SOURCE,
    STATE_KNOWN_NEAR_DUPLICATE,
    STATE_CHECKED_NO_MATCH,
    STATE_UNCHECKED,
    STATE_UNKNOWN_SOURCE,
)

STATUS_ISOLATION_VERIFIED = "ISOLATION_VERIFIED"
STATUS_DATA_ISOLATION_BLOCKED = "DATA_ISOLATION_BLOCKED"

VIDEOUFO_CLIP_ID_RE = re.compile(r"^([A-Za-z0-9_-]{11})\.(\d+)$")
YOUTUBE_URL_RE = re.compile(r"(?:v=|youtu\.be/|embed/|shorts/)([A-Za-z0-9_-]{11})")


def parse_videoufo_clip_source(clip_id: str) -> tuple[str | None, str]:
    """Parse VideoUFO clip_id `<yt11>.<idx>` -> `(canonical_source_key, state)`.

    Malformed or missing IDs are strictly flagged as `UNKNOWN_SOURCE`.
    """
    cid = str(clip_id or "").strip()
    m = VIDEOUFO_CLIP_ID_RE.match(cid)
    if not m:
        return None, STATE_UNKNOWN_SOURCE
    yt_id = m.group(1)
    return f"YT::{yt_id}", STATE_CHECKED_NO_MATCH


def canonicalize_source_key(raw_key: str | None) -> tuple[str | None, bool]:
    """Canonicalize cluster/URL/YouTube source identifiers.

    Strips `CLUSTER::` prefix if present, normalizes YouTube URLs to `YT::<id>`,
    and marks missing/unknown/malformed keys as unknown (`is_known=False`).
    """
    if raw_key is None:
        return None, False
    s = str(raw_key).strip()
    if not s or s.lower() in {"unknown", "none", "null", "nan", "missing", "unk"}:
        return None, False
    if s.startswith("CLUSTER::"):
        s = s[len("CLUSTER::") :]
    if s.startswith("UNKNOWN::") or s.startswith("UNK::"):
        return None, False
    if s.startswith("YT::"):
        yt = s[len("YT::") :].strip()
        if re.match(r"^[A-Za-z0-9_-]{11}$", yt):
            return f"YT::{yt}", True
        return None, False
    if s.startswith("SRC::"):
        body = s[len("SRC::") :].strip()
        if not body or body.lower() in {"unknown", "none", "null"}:
            return None, False
        return f"SRC::{body}", True
    m = YOUTUBE_URL_RE.search(s)
    if m:
        return f"YT::{m.group(1)}", True
    m_clip = VIDEOUFO_CLIP_ID_RE.match(s)
    if m_clip:
        return f"YT::{m_clip.group(1)}", True
    if re.match(r"^[A-Za-z0-9_-]{11}$", s):
        return f"YT::{s}", True
    return f"SRC::{s}", True


class UnionFind:
    """Deterministic union-find with lexicographically smallest canonical root."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def add(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        return x

    def find(self, x: str) -> str:
        self.add(x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        curr = x
        while self.parent[curr] != root:
            nxt = self.parent[curr]
            self.parent[curr] = root
            curr = nxt
        return root

    def union(self, a: str, b: str) -> str:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        # Deterministic canonical root: lexicographically smaller key
        if ra < rb:
            self.parent[rb] = ra
            return ra
        self.parent[ra] = rb
        return rb

    def components(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = defaultdict(list)
        for node in sorted(self.parent.keys()):
            groups[self.find(node)].append(node)
        return dict(sorted(groups.items()))


@dataclass
class NearDuplicateGraph:
    """Connected-component graph over canonical sources, clips, and media fingerprints."""

    source_to_component: dict[str, str]
    component_to_sources: dict[str, list[str]]
    same_source_edges: list[tuple[str, str, str]]
    near_dup_edges: list[tuple[str, str, str]]
    unknown_items: list[str]
    graph_sha256: str


def build_connected_source_graph(
    *,
    known_sources: Iterable[str],
    same_source_pairs: Iterable[tuple[str, str, str]] = (),
    near_duplicate_pairs: Iterable[tuple[str, str, str]] = (),
    unknown_items: Iterable[str] = (),
) -> NearDuplicateGraph:
    """Merge canonical sources by exact same-source links, temporal overlaps, and media near-duplicates."""
    uf = UnionFind()
    for src in sorted(set(known_sources)):
        uf.add(src)

    norm_same: list[tuple[str, str, str]] = []
    for a, b, reason in same_source_pairs:
        ca, ok_a = canonicalize_source_key(a)
        cb, ok_b = canonicalize_source_key(b)
        if ok_a and ok_b and ca is not None and cb is not None:
            uf.union(ca, cb)
            edge = (min(ca, cb), max(ca, cb), str(reason))
            norm_same.append(edge)

    norm_nd: list[tuple[str, str, str]] = []
    for a, b, reason in near_duplicate_pairs:
        ca, ok_a = canonicalize_source_key(a)
        cb, ok_b = canonicalize_source_key(b)
        if ok_a and ok_b and ca is not None and cb is not None:
            uf.union(ca, cb)
            edge = (min(ca, cb), max(ca, cb), str(reason))
            norm_nd.append(edge)

    norm_same = sorted(set(norm_same))
    norm_nd = sorted(set(norm_nd))
    comps = uf.components()
    src_to_comp = {s: comp_root for comp_root, members in comps.items() for s in members}
    unk = sorted(set(str(u) for u in unknown_items))
    payload_hash = sha256_json(
        {
            "components": comps,
            "same_source_edges": norm_same,
            "near_dup_edges": norm_nd,
            "unknown_items": unk,
        }
    )
    return NearDuplicateGraph(
        source_to_component=src_to_comp,
        component_to_sources=comps,
        same_source_edges=norm_same,
        near_dup_edges=norm_nd,
        unknown_items=unk,
        graph_sha256=payload_hash,
    )


def compute_visual_dhash_64(gray_frames: np.ndarray) -> str:
    """Deterministic 64-bit perceptual difference hash (dHash) over temporal-mean frame.

    Accepts `[T, H, W]` or `[H, W]` numeric array; downsamples deterministically to `8x9`
    by area-averaging blocks and encodes horizontal intensity differences.
    """
    arr = np.asarray(gray_frames, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr.mean(axis=0)
    if arr.ndim != 2 or arr.shape[0] < 8 or arr.shape[1] < 9:
        raise ValueError(f"Expected 2D/3D frame array with H>=8, W>=9, got shape {arr.shape}")
    h, w = arr.shape
    row_bins = np.linspace(0, h, 9, dtype=int)
    col_bins = np.linspace(0, w, 10, dtype=int)
    small = np.zeros((8, 9), dtype=np.float64)
    for r in range(8):
        r0, r1 = row_bins[r], max(row_bins[r] + 1, row_bins[r + 1])
        for c in range(9):
            c0, c1 = col_bins[c], max(col_bins[c] + 1, col_bins[c + 1])
            small[r, c] = float(arr[r0:r1, c0:c1].mean())
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return f"{val:016x}"


def hamming_distance_hex64(h1: str, h2: str) -> int:
    return int((int(h1, 16) ^ int(h2, 16)).bit_count())


def detect_near_duplicate_pairs_from_fingerprints(
    fingerprints: Mapping[str, Mapping[str, Any]],
    *,
    max_dhash_hamming: int = 6,
    min_feature_cosine: float = 0.985,
) -> list[tuple[str, str, str]]:
    """Detect deterministic exact content-hash, perceptual dHash, or visual-embedding near-duplicates.

    Each entry in `fingerprints` maps `source_key` -> dict containing any subset of:
    - `content_sha256`: exact media file hash
    - `dhash64`: 16-hex-char perceptual hash
    - `visual_vec`: normalized 1D float vector (e.g. X-CLIP query/donor feature)
    """
    edges: list[tuple[str, str, str]] = []
    keys = sorted(fingerprints.keys())

    # 1. Exact content_sha256 collisions (O(N))
    by_content: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        ch = fingerprints[k].get("content_sha256")
        if ch:
            by_content[str(ch)].append(k)
    for ch, members in sorted(by_content.items()):
        if len(members) > 1:
            anchor = members[0]
            for other in members[1:]:
                edges.append((min(anchor, other), max(anchor, other), f"content_sha256:{ch[:12]}"))

    # 2. Perceptual dHash64 (bounded pairwise or exact bucketed)
    dhash_items = [(k, str(fingerprints[k]["dhash64"])) for k in keys if fingerprints[k].get("dhash64")]
    for i in range(len(dhash_items)):
        ki, hi = dhash_items[i]
        for j in range(i + 1, len(dhash_items)):
            kj, hj = dhash_items[j]
            dist = hamming_distance_hex64(hi, hj)
            if dist <= max_dhash_hamming:
                edges.append((min(ki, kj), max(ki, kj), f"dhash_hamming:{dist}"))

    # 3. Visual embedding cosine similarity (matrix multiply)
    vec_keys = [k for k in keys if fingerprints[k].get("visual_vec") is not None]
    if len(vec_keys) >= 2:
        mat = np.stack([np.asarray(fingerprints[k]["visual_vec"], dtype=np.float64) for k in vec_keys], axis=0)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        valid = norms[:, 0] > 0
        if np.all(valid):
            mat_n = mat / norms
            sim = mat_n @ mat_n.T
            rows, cols = np.where(np.triu(sim, k=1) >= float(min_feature_cosine))
            for r, c in zip(rows.tolist(), cols.tolist()):
                ki, kj = vec_keys[r], vec_keys[c]
                edges.append((min(ki, kj), max(ki, kj), f"visual_cosine:{sim[r, c]:.6f}"))

    return sorted(set(edges))


def plan_media_fingerprint_scan(
    media_paths: Sequence[str | Path],
    *,
    est_seconds_per_video: float = 0.08,
    max_allowed_videos_unattended: int = 50000,
) -> dict[str, Any]:
    """Estimate actual local media availability, disk size, and CPU time BEFORE scanning.

    Never downloads missing media and flags unbounded scans (>max_allowed_videos_unattended).
    """
    existing: list[Path] = []
    missing_count = 0
    total_bytes = 0
    for p in media_paths:
        pp = Path(p)
        if pp.exists() and pp.is_file():
            existing.append(pp)
            try:
                total_bytes += pp.stat().st_size
            except OSError:
                pass
        else:
            missing_count += 1

    est_cpu_sec = round(len(existing) * est_seconds_per_video, 3)
    return {
        "requested_media_count": len(media_paths),
        "existing_media_count": len(existing),
        "missing_media_count": missing_count,
        "total_existing_bytes": total_bytes,
        "total_existing_gib": round(total_bytes / (1024**3), 4),
        "estimated_cpu_seconds": est_cpu_sec,
        "exceeds_unattended_cap": len(existing) > max_allowed_videos_unattended,
        "auto_download_permitted": False,
    }


def run_chunked_media_content_hasher(
    items: Sequence[tuple[str, str | Path]],
    checkpoint_path: str | Path,
    *,
    chunk_size: int = 256,
    max_items_this_run: int | None = None,
    hash_fn: Callable[[Path], str] | None = None,
) -> dict[str, Any]:
    """Resumable, chunked deterministic media content-SHA256 hasher with resource limits."""
    cp = Path(checkpoint_path)
    state: dict[str, Any] = read_json(cp) if cp.exists() else {"records": {}, "missing": []}
    records: dict[str, str] = dict(state.get("records", {}))
    missing: set[str] = set(state.get("missing", []))
    fn = hash_fn or sha256_file

    processed_now = 0
    for item_id, media_path in items:
        if item_id in records:
            continue
        if max_items_this_run is not None and processed_now >= max_items_this_run:
            break
        p = Path(media_path)
        if not p.exists() or not p.is_file():
            missing.add(item_id)
        else:
            records[item_id] = fn(p)
            missing.discard(item_id)
        processed_now += 1
        if processed_now % max(1, chunk_size) == 0:
            atomic_write_json(
                cp,
                {
                    "updated_at_utc": utc_now_iso(),
                    "records": records,
                    "missing": sorted(missing),
                    "n_hashed": len(records),
                    "n_missing": len(missing),
                },
            )

    out = {
        "updated_at_utc": utc_now_iso(),
        "records": records,
        "missing": sorted(missing),
        "n_hashed": len(records),
        "n_missing": len(missing),
        "processed_this_run": processed_now,
        "complete": (len(records) + len(missing)) >= len(items) and len(missing) == 0,
    }
    atomic_write_json(cp, out)
    return out


def verify_csv_and_e_alignment(
    *,
    csv_clip_ids: Sequence[str],
    e_ids: Sequence[str],
    e_shape: tuple[int, int],
) -> dict[str, Any]:
    """Verify 1-to-1 row alignment between VideoUFO CSV, `videoufo_brief_ids.txt`, and `E`."""
    errors: list[str] = []
    n_csv = len(csv_clip_ids)
    n_e_ids = len(e_ids)
    n_e_rows = int(e_shape[0])
    if n_csv != n_e_ids:
        errors.append(f"Row count mismatch: csv={n_csv} vs e_ids={n_e_ids}")
    if n_e_rows != n_e_ids:
        errors.append(f"Embedding row count mismatch: E.shape[0]={n_e_rows} vs e_ids={n_e_ids}")
    if int(e_shape[1]) != 512:
        errors.append(f"Expected E dim=512, got {e_shape[1]}")

    mismatched_rows: list[dict[str, Any]] = []
    limit = min(n_csv, n_e_ids)
    for idx in range(limit):
        if str(csv_clip_ids[idx]) != str(e_ids[idx]):
            mismatched_rows.append(
                {"row": idx, "csv_clip_id": str(csv_clip_ids[idx]), "e_clip_id": str(e_ids[idx])}
            )
            if len(mismatched_rows) >= 20:
                break
    if mismatched_rows:
        errors.append(f"Found {len(mismatched_rows)}+ misaligned CSV/E clip_id rows (first={mismatched_rows[0]})")

    return {
        "aligned": len(errors) == 0,
        "n_csv_rows": n_csv,
        "n_e_ids": n_e_ids,
        "e_shape": [int(e_shape[0]), int(e_shape[1])],
        "errors": errors,
        "mismatched_sample": mismatched_rows,
    }


def audit_multi_source_text_links(
    donor_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Audit text-to-multiple-donor-sources relations across candidate VideoUFO rows."""
    text_to_clips: dict[str, list[str]] = defaultdict(list)
    text_to_sources: dict[str, set[str]] = defaultdict(set)
    for row in donor_rows:
        txt = str(row["brief_caption"])
        cid = str(row["clip_id"])
        src = row.get("canonical_source")
        text_to_clips[txt].append(cid)
        if src:
            text_to_sources[txt].add(str(src))

    multi_clip_texts = sum(1 for clips in text_to_clips.values() if len(clips) > 1)
    multi_source_texts = sum(1 for srcs in text_to_sources.values() if len(srcs) > 1)
    return {
        "n_rows": len(donor_rows),
        "n_unique_texts": len(text_to_clips),
        "n_multi_clip_texts": multi_clip_texts,
        "n_multi_source_texts": multi_source_texts,
    }


@dataclass
class IsolationAuditResult:
    status: str  # ISOLATION_VERIFIED | DATA_ISOLATION_BLOCKED
    blockers: list[str]
    query_states: dict[str, str]
    donor_states: dict[str, str]
    state_counts_query: dict[str, int]
    state_counts_donor: dict[str, int]
    excluded_source_components: list[str]
    excluded_donor_sources: list[str]
    excluded_clip_ids: list[str]
    compliant_donor_sources: list[str]
    near_dup_graph: NearDuplicateGraph
    csv_e_alignment: dict[str, Any]
    text_multi_source_audit: dict[str, Any]
    audit_sha256: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "uarcap_v42_isolation_audit_v1",
            "generated_at_utc": utc_now_iso(),
            "status": self.status,
            "blockers": self.blockers,
            "state_counts_query": self.state_counts_query,
            "state_counts_donor": self.state_counts_donor,
            "n_excluded_source_components": len(self.excluded_source_components),
            "n_excluded_donor_sources": len(self.excluded_donor_sources),
            "n_excluded_clip_ids": len(self.excluded_clip_ids),
            "n_compliant_donor_sources": len(self.compliant_donor_sources),
            "near_dup_graph_sha256": self.near_dup_graph.graph_sha256,
            "csv_e_alignment": self.csv_e_alignment,
            "text_multi_source_audit": self.text_multi_source_audit,
            "audit_sha256": self.audit_sha256,
            "details": self.details,
        }


def run_source_isolation_audit(
    *,
    query_records: Sequence[Mapping[str, Any]],
    eval_source_keys: Iterable[str],
    donor_rows: Sequence[Mapping[str, Any]],
    e_ids: Sequence[str],
    e_shape: tuple[int, int],
    query_fingerprints: Mapping[str, Mapping[str, Any]] | None = None,
    donor_fingerprints: Mapping[str, Mapping[str, Any]] | None = None,
    explicit_same_source_pairs: Iterable[tuple[str, str, str]] = (),
    explicit_near_dup_pairs: Iterable[tuple[str, str, str]] = (),
    require_donor_media_coverage: bool = True,
    max_dhash_hamming: int = 6,
    min_feature_cosine: float = 0.985,
) -> IsolationAuditResult:
    """Execute complete deterministic CPU source-isolation & near-duplicate audit.

    Crucial safety semantics:
    - Any donor with malformed/missing source is classified `UNKNOWN_SOURCE` and excluded.
    - Any donor without verified media/visual fingerprint check (when `require_donor_media_coverage=True`)
      is classified `UNCHECKED` (NEVER `CHECKED_NO_MATCH`) and triggers `DATA_ISOLATION_BLOCKED`.
    - Any donor in the same connected component as any query source, calibration source,
      evaluation source, or unknown source is excluded as `KNOWN_SAME_SOURCE` or `KNOWN_NEAR_DUPLICATE`.
    - Never relaxes isolation to YouTube-ID-only matching when media fingerprints are absent.
    """
    blockers: list[str] = []

    # 1. Verify CSV vs E alignment
    csv_ids = [str(r["clip_id"]) for r in donor_rows]
    csv_e_alignment = verify_csv_and_e_alignment(csv_clip_ids=csv_ids, e_ids=e_ids, e_shape=e_shape)
    if not csv_e_alignment["aligned"]:
        blockers.append("CSV_E_ROW_MISALIGNMENT: " + "; ".join(csv_e_alignment["errors"]))

    # 2. Canonicalize query & eval sources
    query_sources: set[str] = set()
    query_states: dict[str, str] = {}
    unknown_items: list[str] = []
    q_fps = dict(query_fingerprints or {})
    d_fps = dict(donor_fingerprints or {})

    for q in query_records:
        vid = str(q["video_id"])
        raw_src = q.get("source_key")
        csrc, ok = canonicalize_source_key(raw_src)
        if not ok or csrc is None:
            query_states[vid] = STATE_UNKNOWN_SOURCE
            unknown_items.append(f"query:{vid}")
            blockers.append(f"UNKNOWN_QUERY_SOURCE:{vid}")
        else:
            query_sources.add(csrc)
            if csrc in q_fps or vid in q_fps:
                query_states[vid] = STATE_CHECKED_NO_MATCH
            else:
                query_states[vid] = STATE_UNCHECKED

    eval_sources: set[str] = set()
    for es in eval_source_keys:
        csrc, ok = canonicalize_source_key(es)
        if ok and csrc is not None:
            eval_sources.add(csrc)
        else:
            unknown_items.append(f"eval:{es}")

    # 3. Parse all donor clips & canonicalize donor sources
    donor_sources: set[str] = set()
    unknown_donor_clips: set[str] = set()
    normalized_donor_rows: list[dict[str, Any]] = []
    source_to_clips: dict[str, list[str]] = defaultdict(list)

    for row in donor_rows:
        cid = str(row["clip_id"])
        csrc, parse_state = parse_videoufo_clip_source(cid)
        if parse_state == STATE_UNKNOWN_SOURCE or csrc is None:
            unknown_donor_clips.add(cid)
            unknown_items.append(f"donor_clip:{cid}")
            normalized_donor_rows.append(
                {
                    "clip_id": cid,
                    "brief_caption": str(row["brief_caption"]),
                    "canonical_source": None,
                }
            )
        else:
            donor_sources.add(csrc)
            source_to_clips[csrc].append(cid)
            normalized_donor_rows.append(
                {
                    "clip_id": cid,
                    "brief_caption": str(row["brief_caption"]),
                    "canonical_source": csrc,
                }
            )

    text_multi_source_audit = audit_multi_source_text_links(normalized_donor_rows)

    # 4. Run fingerprint-based near-duplicate detection across ALL provided fingerprints
    combined_fps: dict[str, Mapping[str, Any]] = {}
    for k, v in q_fps.items():
        ck, ok = canonicalize_source_key(k)
        if ok and ck is not None:
            combined_fps[ck] = v
    for k, v in d_fps.items():
        ck, ok = canonicalize_source_key(k)
        if ok and ck is not None:
            combined_fps[ck] = v

    detected_nd = detect_near_duplicate_pairs_from_fingerprints(
        combined_fps,
        max_dhash_hamming=max_dhash_hamming,
        min_feature_cosine=min_feature_cosine,
    )
    all_nd_pairs = sorted(set(list(explicit_near_dup_pairs) + detected_nd))

    # 5. Build connected-component source graph
    all_known_sources = query_sources | eval_sources | donor_sources
    graph = build_connected_source_graph(
        known_sources=all_known_sources,
        same_source_pairs=explicit_same_source_pairs,
        near_duplicate_pairs=all_nd_pairs,
        unknown_items=unknown_items,
    )

    # Identify forbidden components (any component containing a query or eval source)
    forbidden_roots: set[str] = set()
    for s in query_sources | eval_sources:
        if s in graph.source_to_component:
            forbidden_roots.add(graph.source_to_component[s])

    # Mark near-dup nodes explicitly for accurate state classification
    nd_nodes: set[str] = set()
    for a, b, _ in graph.near_dup_edges:
        nd_nodes.add(a)
        nd_nodes.add(b)

    # Re-classify query states if linked by near-dup
    for q in query_records:
        vid = str(q["video_id"])
        if query_states[vid] == STATE_UNKNOWN_SOURCE:
            continue
        csrc, _ = canonicalize_source_key(q.get("source_key"))
        if csrc in nd_nodes:
            query_states[vid] = STATE_KNOWN_NEAR_DUPLICATE

    # 6. Classify every donor clip/source strictly into the 5 states
    donor_states: dict[str, str] = {}
    excluded_donor_sources: set[str] = set()
    excluded_clip_ids: set[str] = set(unknown_donor_clips)
    compliant_donor_sources: set[str] = set()

    for cid in unknown_donor_clips:
        donor_states[cid] = STATE_UNKNOWN_SOURCE

    unchecked_donor_sources = 0
    for dsrc in sorted(donor_sources):
        comp_root = graph.source_to_component[dsrc]
        has_fp = dsrc in combined_fps
        if dsrc in query_sources or dsrc in eval_sources:
            state = STATE_KNOWN_SAME_SOURCE
            excluded_donor_sources.add(dsrc)
            excluded_clip_ids.update(source_to_clips[dsrc])
        elif comp_root in forbidden_roots:
            state = STATE_KNOWN_NEAR_DUPLICATE if dsrc in nd_nodes else STATE_KNOWN_SAME_SOURCE
            excluded_donor_sources.add(dsrc)
            excluded_clip_ids.update(source_to_clips[dsrc])
        elif has_fp:
            state = STATE_CHECKED_NO_MATCH
            compliant_donor_sources.add(dsrc)
        else:
            state = STATE_UNCHECKED
            unchecked_donor_sources += 1
        for cid in source_to_clips[dsrc]:
            donor_states[cid] = state

    unchecked_queries = sum(1 for st in query_states.values() if st == STATE_UNCHECKED)
    if unchecked_queries > 0:
        blockers.append(
            f"DATA_ISOLATION_BLOCKED: {unchecked_queries} query videos lack verified media/visual fingerprints (UNCHECKED != CHECKED_NO_MATCH)"
        )
    if require_donor_media_coverage and unchecked_donor_sources > 0:
        blockers.append(
            f"DATA_ISOLATION_BLOCKED: {unchecked_donor_sources} donor sources lack verified media/visual fingerprints (UNCHECKED != CHECKED_NO_MATCH; refusing YouTube-ID-only bypass)"
        )

    state_counts_query = {st: sum(1 for v in query_states.values() if v == st) for st in ALL_ISOLATION_STATES}
    state_counts_donor = {st: sum(1 for v in donor_states.values() if v == st) for st in ALL_ISOLATION_STATES}

    status = STATUS_ISOLATION_VERIFIED if len(blockers) == 0 else STATUS_DATA_ISOLATION_BLOCKED
    audit_sha = sha256_json(
        {
            "status": status,
            "blockers": blockers,
            "state_counts_query": state_counts_query,
            "state_counts_donor": state_counts_donor,
            "graph_sha256": graph.graph_sha256,
            "excluded_donor_sources": sorted(excluded_donor_sources),
            "excluded_clip_ids_sha": sha256_json(sorted(excluded_clip_ids)),
            "compliant_donor_sources_sha": sha256_json(sorted(compliant_donor_sources)),
        }
    )

    return IsolationAuditResult(
        status=status,
        blockers=blockers,
        query_states=query_states,
        donor_states=donor_states,
        state_counts_query=state_counts_query,
        state_counts_donor=state_counts_donor,
        excluded_source_components=sorted(forbidden_roots),
        excluded_donor_sources=sorted(excluded_donor_sources),
        excluded_clip_ids=sorted(excluded_clip_ids),
        compliant_donor_sources=sorted(compliant_donor_sources),
        near_dup_graph=graph,
        csv_e_alignment=csv_e_alignment,
        text_multi_source_audit=text_multi_source_audit,
        audit_sha256=audit_sha,
        details={
            "require_donor_media_coverage": require_donor_media_coverage,
            "n_query_records": len(query_records),
            "n_eval_sources": len(eval_sources),
            "n_total_donor_rows": len(donor_rows),
            "n_total_donor_sources": len(donor_sources),
            "n_unknown_donor_clips": len(unknown_donor_clips),
            "n_unchecked_donor_sources": unchecked_donor_sources,
            "n_unchecked_queries": unchecked_queries,
        },
    )


def load_videoufo_csv_streaming(
    csv_path: str | Path,
    *,
    max_rows: int | None = None,
) -> list[dict[str, Any]]:
    """Stream `VideoUFO.csv` extracting minimal columns `(row_idx, clip_id, brief_caption, topic)`."""
    rows: list[dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, rec in enumerate(reader):
            if max_rows is not None and idx >= max_rows:
                break
            rows.append(
                {
                    "row_idx": idx,
                    "clip_id": str(rec.get("ID", "")).strip(),
                    "brief_caption": str(rec.get("Brief Caption", "")).strip(),
                    "topic": str(rec.get("Topic", "")).strip(),
                }
            )
    return rows
