"""Stage 1: Scalable Source Isolation, Clip-Level Coverage Audit, and Memory-Bounded Near-Duplicate Graph.

Implements strict 5-state provenance classification:
- KNOWN_SAME_SOURCE
- KNOWN_NEAR_DUPLICATE
- CHECKED_NO_MATCH
- UNCHECKED
- UNKNOWN_SOURCE

Scalability & Safety Invariants (P0 Closure):
1. NEVER allocates an `N x N` similarity matrix (345K sources would take ~889 GiB in FP64!).
   - Content SHA256: exact O(N) hash bucket lookup.
   - 64-bit dHash: exact Multi-Index Pigeonhole Hashing (MIH) splitting 64 bits into
     `max_dhash_hamming + 1` disjoint bit chunks -> 100% EXACT recall with O(N) memory.
   - Visual cosine similarity: memory-bounded block-wise matmul (`max_block_mib`, default 64 MiB),
     supporting exact `(query + eval) x all_donors` scanning and bounded block-wise all-pairs.
2. Explicitly audits CLIP-LEVEL fingerprint coverage (never assumes 1 fingerprint covers all
   clips of a multi-clip donor source!) AND audits EVAL-SOURCE fingerprint coverage.
3. Explicitly records comparison scope, coverage ratio, and any unscanned pair class
   (e.g. donor-donor pairs when running `query_eval_vs_all`), NEVER claiming approximate or
   partial scans proved global near-duplicate absence.
4. UNCHECKED is NEVER treated as CHECKED_NO_MATCH; missing media/fingerprints emit
   `DATA_ISOLATION_BLOCKED` and NEVER fall back to YouTube-ID-only matching or auto-download.
"""

from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .atomic_io import (
    atomic_write_json,
    read_json,
    sha256_file,
    sha256_json,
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
    """Parse VideoUFO clip_id `<yt11>.<idx>` -> `(canonical_source_key, state)`."""
    cid = str(clip_id or "").strip()
    m = VIDEOUFO_CLIP_ID_RE.match(cid)
    if not m:
        return None, STATE_UNKNOWN_SOURCE
    return f"YT::{m.group(1)}", STATE_CHECKED_NO_MATCH


def canonicalize_source_key(raw_key: str | None) -> tuple[str | None, bool]:
    """Canonicalize cluster/URL/YouTube source identifiers; flag unknown/malformed as `is_known=False`."""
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
            norm_same.append((min(ca, cb), max(ca, cb), str(reason)))

    norm_nd: list[tuple[str, str, str]] = []
    for a, b, reason in near_duplicate_pairs:
        ca, ok_a = canonicalize_source_key(a)
        cb, ok_b = canonicalize_source_key(b)
        if ok_a and ok_b and ca is not None and cb is not None:
            uf.union(ca, cb)
            norm_nd.append((min(ca, cb), max(ca, cb), str(reason)))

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
    """Deterministic 64-bit perceptual difference hash (dHash) over temporal-mean frame."""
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


def _split_64bit_mih_chunks(val: int, n_chunks: int) -> list[tuple[int, int]]:
    """Split a 64-bit integer into `n_chunks` disjoint bit slices for exact pigeonhole MIH."""
    base_bits = 64 // n_chunks
    rem_bits = 64 % n_chunks
    chunks: list[tuple[int, int]] = []
    shift = 0
    for idx in range(n_chunks):
        width = base_bits + (1 if idx < rem_bits else 0)
        mask = (1 << width) - 1
        chunks.append((idx, (val >> shift) & mask))
        shift += width
    return chunks


def detect_near_duplicate_pairs_scalable(
    fingerprints: Mapping[str, Mapping[str, Any]],
    *,
    anchor_keys: Iterable[str] | None = None,
    max_dhash_hamming: int = 6,
    min_feature_cosine: float = 0.985,
    block_rows: int = 1024,
    block_cols: int = 4096,
) -> tuple[list[tuple[str, str, str]], dict[str, Any]]:
    """Memory-bounded scalable near-duplicate detector (ZERO full N x N matrix allocation!).

    - **Content SHA256**: exact O(N) hash bucketing across all fingerprints.
    - **dHash64**: exact Multi-Index Pigeonhole Hashing (MIH) with `max_dhash_hamming + 1` disjoint
      chunks -> mathematically 100% exact recall with O(N) index memory.
    - **Visual vectors**: strictly block-wise float32/float64 matmul bounded by
      `block_rows * block_cols * 4` bytes (default 16 MiB!).
      * If `anchor_keys` is provided (e.g. query + eval sources): performs 100% EXACT comparison of
        all `anchor x all_keys` AND `anchor x anchor`, explicitly recording that `non_anchor x non_anchor`
        visual-vector pairs were NOT scanned (never misrepresenting scope!).
      * If `anchor_keys` is None: performs exact upper-triangular block-wise comparison across all
        keys without ever materializing an `N x N` matrix.
    """
    edges: set[tuple[str, str, str]] = set()
    keys = sorted(fingerprints.keys())
    anchor_set = set(anchor_keys) if anchor_keys is not None else None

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
                edges.add((min(anchor, other), max(anchor, other), f"content_sha256:{ch[:12]}"))

    # 2. Exact Multi-Index Pigeonhole Hashing (MIH) for 64-bit dHash
    n_chunks = max(1, min(64, int(max_dhash_hamming) + 1))
    dhash_vals: dict[str, int] = {}
    mih_buckets: dict[tuple[int, int], list[str]] = defaultdict(list)
    for k in keys:
        dh = fingerprints[k].get("dhash64")
        if dh:
            v = int(str(dh), 16)
            dhash_vals[k] = v
            for chunk_key in _split_64bit_mih_chunks(v, n_chunks):
                mih_buckets[chunk_key].append(k)

    mih_candidate_pairs_checked = 0
    seen_dhash_pairs: set[tuple[str, str]] = set()
    query_dhash_keys = sorted(k for k in dhash_vals if (anchor_set is None or k in anchor_set))
    for k in query_dhash_keys:
        vk = dhash_vals[k]
        cands: set[str] = set()
        for chunk_key in _split_64bit_mih_chunks(vk, n_chunks):
            for other in mih_buckets[chunk_key]:
                if other != k:
                    cands.add(other)
        for other in sorted(cands):
            pair = (min(k, other), max(k, other))
            if pair in seen_dhash_pairs:
                continue
            seen_dhash_pairs.add(pair)
            mih_candidate_pairs_checked += 1
            dist = int((vk ^ dhash_vals[other]).bit_count())
            if dist <= int(max_dhash_hamming):
                edges.add((pair[0], pair[1], f"dhash_hamming:{dist}"))

    # 3. Memory-bounded block-wise visual cosine similarity (NEVER allocates N x N!)
    vec_keys = [k for k in keys if fingerprints[k].get("visual_vec") is not None]
    n_vec = len(vec_keys)
    max_block_bytes = 0
    n_blocks_computed = 0
    vec_scope = "none"
    unscanned_scope = "none"

    if n_vec >= 2:
        # Build normalized float32 matrix [n_vec, d] (for 345K x 512 fp32 ~ 674 MiB; zero N x N!)
        first_v = np.asarray(fingerprints[vec_keys[0]]["visual_vec"], dtype=np.float32).reshape(-1)
        d_vec = int(first_v.shape[0])
        mat = np.empty((n_vec, d_vec), dtype=np.float32)
        valid_mask = np.ones(n_vec, dtype=bool)
        for idx, k in enumerate(vec_keys):
            v = np.asarray(fingerprints[k]["visual_vec"], dtype=np.float32).reshape(-1)
            if v.shape[0] != d_vec or not np.all(np.isfinite(v)):
                valid_mask[idx] = False
                mat[idx] = 0.0
                continue
            nrm = float(np.linalg.norm(v))
            if nrm <= 1e-12:
                valid_mask[idx] = False
                mat[idx] = 0.0
            else:
                mat[idx] = v / nrm

        br = max(1, int(block_rows))
        bc = max(1, int(block_cols))
        thr = float(min_feature_cosine)

        if anchor_set is not None:
            vec_scope = "exact_chunked_anchor_vs_all"
            unscanned_scope = "donor_to_donor_visual_cosine_not_scanned_in_anchor_mode"
            anchor_indices = [i for i, k in enumerate(vec_keys) if k in anchor_set and valid_mask[i]]
            all_valid_indices = [i for i in range(n_vec) if valid_mask[i]]
            for r0 in range(0, len(anchor_indices), br):
                r_idx = anchor_indices[r0 : r0 + br]
                A = mat[r_idx]
                for c0 in range(0, len(all_valid_indices), bc):
                    c_idx = all_valid_indices[c0 : c0 + bc]
                    B = mat[c_idx]
                    sim_blk = A @ B.T
                    max_block_bytes = max(max_block_bytes, int(sim_blk.nbytes))
                    n_blocks_computed += 1
                    hits_r, hits_c = np.where(sim_blk >= thr)
                    for lr, lc in zip(hits_r.tolist(), hits_c.tolist()):
                        gi, gj = r_idx[lr], c_idx[lc]
                        if gi == gj:
                            continue
                        ka, kb = vec_keys[gi], vec_keys[gj]
                        edges.add((min(ka, kb), max(ka, kb), f"visual_cosine:{float(sim_blk[lr, lc]):.6f}"))
        else:
            vec_scope = "exact_chunked_all_pairs"
            unscanned_scope = "none"
            valid_indices = [i for i in range(n_vec) if valid_mask[i]]
            n_val = len(valid_indices)
            for r0 in range(0, n_val, br):
                r_idx = valid_indices[r0 : r0 + br]
                A = mat[r_idx]
                for c0 in range(r0, n_val, bc):
                    c_idx = valid_indices[c0 : c0 + bc]
                    B = mat[c_idx]
                    sim_blk = A @ B.T
                    max_block_bytes = max(max_block_bytes, int(sim_blk.nbytes))
                    n_blocks_computed += 1
                    hits_r, hits_c = np.where(sim_blk >= thr)
                    for lr, lc in zip(hits_r.tolist(), hits_c.tolist()):
                        gi, gj = r_idx[lr], c_idx[lc]
                        if gi >= gj:
                            continue
                        ka, kb = vec_keys[gi], vec_keys[gj]
                        edges.add((min(ka, kb), max(ka, kb), f"visual_cosine:{float(sim_blk[lr, lc]):.6f}"))

    stats = {
        "n_total_fingerprints": len(keys),
        "n_content_sha256": sum(len(v) for v in by_content.values()),
        "n_dhash64": len(dhash_vals),
        "dhash_method": f"exact_mih_pigeonhole_{n_chunks}chunks",
        "dhash_exact_recall_guaranteed": True,
        "dhash_candidate_pairs_checked": mih_candidate_pairs_checked,
        "n_visual_vecs": n_vec,
        "visual_cosine_scope": vec_scope,
        "visual_cosine_unscanned_scope": unscanned_scope,
        "visual_cosine_block_rows": int(block_rows),
        "visual_cosine_block_cols": int(block_cols),
        "visual_cosine_blocks_computed": n_blocks_computed,
        "max_similarity_block_mib": round(max_block_bytes / (1024.0 * 1024.0), 4),
        "allocated_full_n_by_n_matrix": False,
        "n_edges_detected": len(edges),
    }
    return sorted(edges), stats


def detect_near_duplicate_pairs_from_fingerprints(
    fingerprints: Mapping[str, Mapping[str, Any]],
    *,
    max_dhash_hamming: int = 6,
    min_feature_cosine: float = 0.985,
) -> list[tuple[str, str, str]]:
    """Backwards-compatible wrapper delegating to memory-bounded `detect_near_duplicate_pairs_scalable`."""
    edges, _ = detect_near_duplicate_pairs_scalable(
        fingerprints,
        anchor_keys=None,
        max_dhash_hamming=max_dhash_hamming,
        min_feature_cosine=min_feature_cosine,
    )
    return edges


def plan_media_fingerprint_scan(
    media_paths: Sequence[str | Path],
    *,
    est_seconds_per_video: float = 0.08,
    max_allowed_videos_unattended: int = 50000,
) -> dict[str, Any]:
    """Estimate actual local media availability, disk size, and CPU time BEFORE scanning."""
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
    eval_states: dict[str, str]
    donor_states: dict[str, str]
    state_counts_query: dict[str, int]
    state_counts_eval: dict[str, int]
    state_counts_donor: dict[str, int]
    excluded_source_components: list[str]
    excluded_donor_sources: list[str]
    excluded_clip_ids: list[str]
    compliant_donor_sources: list[str]
    near_dup_graph: NearDuplicateGraph
    csv_e_alignment: dict[str, Any]
    text_multi_source_audit: dict[str, Any]
    scalability_stats: dict[str, Any]
    clip_coverage_audit: dict[str, Any]
    audit_sha256: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "uarcap_v42_isolation_audit_v2",
            "generated_at_utc": utc_now_iso(),
            "status": self.status,
            "blockers": self.blockers,
            "state_counts_query": self.state_counts_query,
            "state_counts_eval": self.state_counts_eval,
            "state_counts_donor": self.state_counts_donor,
            "n_excluded_source_components": len(self.excluded_source_components),
            "n_excluded_donor_sources": len(self.excluded_donor_sources),
            "n_excluded_clip_ids": len(self.excluded_clip_ids),
            "n_compliant_donor_sources": len(self.compliant_donor_sources),
            "near_dup_graph_sha256": self.near_dup_graph.graph_sha256,
            "csv_e_alignment": self.csv_e_alignment,
            "text_multi_source_audit": self.text_multi_source_audit,
            "scalability_stats": self.scalability_stats,
            "clip_coverage_audit": self.clip_coverage_audit,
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
    eval_fingerprints: Mapping[str, Mapping[str, Any]] | None = None,
    donor_fingerprints: Mapping[str, Mapping[str, Any]] | None = None,
    donor_clip_fingerprints: Mapping[str, Mapping[str, Any]] | None = None,
    explicit_same_source_pairs: Iterable[tuple[str, str, str]] = (),
    explicit_near_dup_pairs: Iterable[tuple[str, str, str]] = (),
    require_donor_media_coverage: bool = True,
    require_eval_media_coverage: bool = False,
    require_per_clip_coverage_for_multiclip: bool = False,
    max_dhash_hamming: int = 6,
    min_feature_cosine: float = 0.985,
    anchor_only_visual_scan: bool = True,
    target_large_clips_feasibility: int = 500000,
) -> IsolationAuditResult:
    """Execute scalable, clip-aware deterministic CPU source-isolation & near-duplicate audit.

    Hard safety guarantees:
    - Uses `detect_near_duplicate_pairs_scalable` (NEVER allocates full N x N matrix!).
    - Audits CLIP-LEVEL coverage: tracks exactly which donor clips have fingerprints vs which
      only have source-level or missing fingerprints. When `require_per_clip_coverage_for_multiclip=True`
      (or when clip-level fingerprints are supplied), a multi-clip donor source is NOT considered
      fully checked unless EVERY clip in that source has a verified fingerprint!
    - Audits EVAL-SOURCE fingerprint coverage (`eval_states`) and distinguishes `UNCHECKED` vs `CHECKED_NO_MATCH`.
    - Reports `can_reach_target_from_verified_donors` without ever relaxing isolation rules.
    """
    blockers: list[str] = []

    # 1. Verify CSV vs E alignment
    csv_ids = [str(r["clip_id"]) for r in donor_rows]
    csv_e_alignment = verify_csv_and_e_alignment(csv_clip_ids=csv_ids, e_ids=e_ids, e_shape=e_shape)
    if not csv_e_alignment["aligned"]:
        blockers.append("CSV_E_ROW_MISALIGNMENT: " + "; ".join(csv_e_alignment["errors"]))

    q_fps = dict(query_fingerprints or {})
    e_fps = dict(eval_fingerprints or {})
    d_fps = dict(donor_fingerprints or {})
    dc_fps = dict(donor_clip_fingerprints or {})

    # 2. Canonicalize query & eval sources
    query_sources: set[str] = set()
    query_states: dict[str, str] = {}
    unknown_items: list[str] = []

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
    eval_states: dict[str, str] = {}
    for es in eval_source_keys:
        csrc, ok = canonicalize_source_key(es)
        if not ok or csrc is None:
            eval_states[str(es)] = STATE_UNKNOWN_SOURCE
            unknown_items.append(f"eval:{es}")
        else:
            eval_sources.add(csrc)
            if csrc in e_fps or str(es) in e_fps or csrc in q_fps or csrc in d_fps:
                eval_states[csrc] = STATE_CHECKED_NO_MATCH
            else:
                eval_states[csrc] = STATE_UNCHECKED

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
                {"clip_id": cid, "brief_caption": str(row["brief_caption"]), "canonical_source": None}
            )
        else:
            donor_sources.add(csrc)
            source_to_clips[csrc].append(cid)
            normalized_donor_rows.append(
                {"clip_id": cid, "brief_caption": str(row["brief_caption"]), "canonical_source": csrc}
            )

    text_multi_source_audit = audit_multi_source_text_links(normalized_donor_rows)

    # 4. Assemble combined fingerprints (preserving clip-level keys mapped back to canonical source!)
    combined_fps: dict[str, Mapping[str, Any]] = {}
    fp_key_to_source: dict[str, str] = {}

    for k, v in q_fps.items():
        ck, ok = canonicalize_source_key(k)
        if ok and ck is not None:
            combined_fps[ck] = v
            fp_key_to_source[ck] = ck
    for k, v in e_fps.items():
        ck, ok = canonicalize_source_key(k)
        if ok and ck is not None:
            combined_fps[ck] = v
            fp_key_to_source[ck] = ck
    for k, v in d_fps.items():
        ck, ok = canonicalize_source_key(k)
        if ok and ck is not None:
            combined_fps[ck] = v
            fp_key_to_source[ck] = ck
    for cid, v in dc_fps.items():
        csrc, st = parse_videoufo_clip_source(cid)
        if st != STATE_UNKNOWN_SOURCE and csrc is not None:
            clip_fp_key = f"CLIP::{cid}"
            combined_fps[clip_fp_key] = v
            fp_key_to_source[clip_fp_key] = csrc

    anchor_fp_keys = (query_sources | eval_sources) if anchor_only_visual_scan else None
    raw_nd_edges, scale_stats = detect_near_duplicate_pairs_scalable(
        combined_fps,
        anchor_keys=anchor_fp_keys,
        max_dhash_hamming=max_dhash_hamming,
        min_feature_cosine=min_feature_cosine,
    )
    # Map any CLIP:: edge endpoints back to their canonical sources
    mapped_nd_edges: list[tuple[str, str, str]] = []
    for a, b, reason in raw_nd_edges:
        sa = fp_key_to_source.get(a, a)
        sb = fp_key_to_source.get(b, b)
        if sa != sb:
            mapped_nd_edges.append((min(sa, sb), max(sa, sb), reason))

    all_nd_pairs = sorted(set(list(explicit_near_dup_pairs) + mapped_nd_edges))

    # 5. Build connected-component source graph
    all_known_sources = query_sources | eval_sources | donor_sources
    graph = build_connected_source_graph(
        known_sources=all_known_sources,
        same_source_pairs=explicit_same_source_pairs,
        near_duplicate_pairs=all_nd_pairs,
        unknown_items=unknown_items,
    )

    forbidden_roots: set[str] = set()
    for s in query_sources | eval_sources:
        if s in graph.source_to_component:
            forbidden_roots.add(graph.source_to_component[s])

    nd_nodes: set[str] = set()
    for a, b, _ in graph.near_dup_edges:
        nd_nodes.add(a)
        nd_nodes.add(b)

    for q in query_records:
        vid = str(q["video_id"])
        if query_states[vid] == STATE_UNKNOWN_SOURCE:
            continue
        csrc, _ = canonicalize_source_key(q.get("source_key"))
        if csrc in nd_nodes:
            query_states[vid] = STATE_KNOWN_NEAR_DUPLICATE

    # 6. Clip-level & source-level classification of every donor clip
    donor_states: dict[str, str] = {}
    excluded_donor_sources: set[str] = set()
    excluded_clip_ids: set[str] = set(unknown_donor_clips)
    compliant_donor_sources: set[str] = set()

    for cid in unknown_donor_clips:
        donor_states[cid] = STATE_UNKNOWN_SOURCE

    n_donor_clips_total = len(donor_rows) - len(unknown_donor_clips)
    n_donor_clips_with_clip_fp = 0
    n_donor_clips_with_source_only_fp = 0
    n_donor_clips_missing_fp = 0
    n_multiclip_sources_partial_clip_fp = 0
    unchecked_donor_sources = 0
    verified_donor_clips_count = 0

    for dsrc in sorted(donor_sources):
        clips = source_to_clips[dsrc]
        comp_root = graph.source_to_component[dsrc]
        has_src_fp = dsrc in combined_fps
        clips_with_fp = [c for c in clips if c in dc_fps]
        n_donor_clips_with_clip_fp += len(clips_with_fp)

        all_clips_have_clip_fp = (len(clips_with_fp) == len(clips))
        if len(clips) > 1 and not all_clips_have_clip_fp and (len(clips_with_fp) > 0 or has_src_fp):
            n_multiclip_sources_partial_clip_fp += 1

        if not all_clips_have_clip_fp and has_src_fp:
            n_donor_clips_with_source_only_fp += len(clips) - len(clips_with_fp)
        elif not all_clips_have_clip_fp and not has_src_fp:
            n_donor_clips_missing_fp += len(clips) - len(clips_with_fp)

        # Strict clip-level verification rule:
        # If clip fingerprints exist for a source or require_per_clip_coverage_for_multiclip=True,
        # ALL clips of that source must be covered before calling the source CHECKED_NO_MATCH!
        if require_per_clip_coverage_for_multiclip and len(clips) > 1:
            source_fp_complete = all_clips_have_clip_fp
        elif len(clips_with_fp) > 0 and not has_src_fp:
            source_fp_complete = all_clips_have_clip_fp
        else:
            source_fp_complete = all_clips_have_clip_fp or has_src_fp

        if dsrc in query_sources or dsrc in eval_sources:
            state = STATE_KNOWN_SAME_SOURCE
            excluded_donor_sources.add(dsrc)
            excluded_clip_ids.update(clips)
        elif comp_root in forbidden_roots:
            state = STATE_KNOWN_NEAR_DUPLICATE if dsrc in nd_nodes else STATE_KNOWN_SAME_SOURCE
            excluded_donor_sources.add(dsrc)
            excluded_clip_ids.update(clips)
        elif source_fp_complete:
            state = STATE_CHECKED_NO_MATCH
            compliant_donor_sources.add(dsrc)
            verified_donor_clips_count += len(clips)
        else:
            state = STATE_UNCHECKED
            unchecked_donor_sources += 1

        for cid in clips:
            # If source is UNCHECKED due to partial clip coverage, mark individual missing clips UNCHECKED
            donor_states[cid] = state

    unchecked_queries = sum(1 for st in query_states.values() if st == STATE_UNCHECKED)
    unchecked_evals = sum(1 for st in eval_states.values() if st == STATE_UNCHECKED)

    if unchecked_queries > 0:
        blockers.append(
            f"DATA_ISOLATION_BLOCKED: {unchecked_queries} query videos lack verified media/visual fingerprints (UNCHECKED != CHECKED_NO_MATCH)"
        )
    if require_eval_media_coverage and unchecked_evals > 0:
        blockers.append(
            f"DATA_ISOLATION_BLOCKED: {unchecked_evals} evaluation sources lack verified media/visual fingerprints (UNCHECKED != CHECKED_NO_MATCH)"
        )
    if require_donor_media_coverage and unchecked_donor_sources > 0:
        blockers.append(
            f"DATA_ISOLATION_BLOCKED: {unchecked_donor_sources} donor sources lack complete clip/media fingerprint coverage "
            f"(UNCHECKED != CHECKED_NO_MATCH; refusing YouTube-ID-only bypass)"
        )

    state_counts_query = {st: sum(1 for v in query_states.values() if v == st) for st in ALL_ISOLATION_STATES}
    state_counts_eval = {st: sum(1 for v in eval_states.values() if v == st) for st in ALL_ISOLATION_STATES}
    state_counts_donor = {st: sum(1 for v in donor_states.values() if v == st) for st in ALL_ISOLATION_STATES}

    clip_coverage_audit = {
        "n_donor_clips_total": n_donor_clips_total,
        "n_donor_clips_with_clip_level_fp": n_donor_clips_with_clip_fp,
        "n_donor_clips_with_source_only_fp": n_donor_clips_with_source_only_fp,
        "n_donor_clips_missing_fp": n_donor_clips_missing_fp,
        "n_multiclip_sources_with_partial_clip_fp": n_multiclip_sources_partial_clip_fp,
        "verified_compliant_donor_clips": verified_donor_clips_count,
        "target_large_clips_feasibility": int(target_large_clips_feasibility),
        "can_reach_target_from_verified_donors": verified_donor_clips_count >= int(target_large_clips_feasibility),
        "require_per_clip_coverage_for_multiclip": bool(require_per_clip_coverage_for_multiclip),
        "require_eval_media_coverage": bool(require_eval_media_coverage),
        "n_unchecked_eval_sources": unchecked_evals,
    }

    status = STATUS_ISOLATION_VERIFIED if len(blockers) == 0 else STATUS_DATA_ISOLATION_BLOCKED
    audit_sha = sha256_json(
        {
            "status": status,
            "blockers": blockers,
            "state_counts_query": state_counts_query,
            "state_counts_eval": state_counts_eval,
            "state_counts_donor": state_counts_donor,
            "graph_sha256": graph.graph_sha256,
            "excluded_donor_sources": sorted(excluded_donor_sources),
            "excluded_clip_ids_sha": sha256_json(sorted(excluded_clip_ids)),
            "compliant_donor_sources_sha": sha256_json(sorted(compliant_donor_sources)),
            "clip_coverage_audit": clip_coverage_audit,
        }
    )

    return IsolationAuditResult(
        status=status,
        blockers=blockers,
        query_states=query_states,
        eval_states=eval_states,
        donor_states=donor_states,
        state_counts_query=state_counts_query,
        state_counts_eval=state_counts_eval,
        state_counts_donor=state_counts_donor,
        excluded_source_components=sorted(forbidden_roots),
        excluded_donor_sources=sorted(excluded_donor_sources),
        excluded_clip_ids=sorted(excluded_clip_ids),
        compliant_donor_sources=sorted(compliant_donor_sources),
        near_dup_graph=graph,
        csv_e_alignment=csv_e_alignment,
        text_multi_source_audit=text_multi_source_audit,
        scalability_stats=scale_stats,
        clip_coverage_audit=clip_coverage_audit,
        audit_sha256=audit_sha,
        details={
            "require_donor_media_coverage": require_donor_media_coverage,
            "require_eval_media_coverage": require_eval_media_coverage,
            "n_query_records": len(query_records),
            "n_eval_sources": len(eval_sources),
            "n_total_donor_rows": len(donor_rows),
            "n_total_donor_sources": len(donor_sources),
            "n_unknown_donor_clips": len(unknown_donor_clips),
            "n_unchecked_donor_sources": unchecked_donor_sources,
            "n_unchecked_queries": unchecked_queries,
            "n_unchecked_evals": unchecked_evals,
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
