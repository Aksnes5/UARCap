"""Exact Multi-Index Hashing (Wide 10-seg r=2 <=29 & Narrow 8-seg r=1 <=15),
Monotonic Time-Sequence Alignment, Transitive Closure & 42-A Component-Atomic Chain.

Strictly implements `SOURCE_ISOLATION_PROTOCOL_ADDENDUM.json` (commit 9d583c91f669c0e80c4b7883c630a4bcbd4dbc35):
- Exact canonical source & valid-file SHA256 equijoins.
- Wide MIH: big-endian 256 bits split into 6x26-bit + 4x25-bit segments (10 segments),
  radius-2 bucket enumeration per segment, full 256-bit Hamming <= 29 verification.
  (If all 10 segments differ by >= 3 bits, total Hamming >= 30 -> 100% exact recall.)
- Narrow MIH: big-endian 256 bits split into 8x32-bit segments, radius-1 per segment,
  full 256-bit Hamming <= 15 verification.
- Compact CSR NumPy array storage (zero Python dict-of-list explosion, zero hot-bucket
  truncation, zero Top-K pruning, zero topic filtering).
- Monotonic 1-to-1 temporal alignment over slopes +[0.75..1.35] and -[0.75..1.35] (step 0.01),
  offset endpoints `y - a*x +/- 0.55`, residual <= 0.55s, exact DP tie-break
  `(max_matches, min_total_hamming, earliest_start)`.
- Exact Strong (full-short OR contiguous local segment) / Suspect / No-match rules.
- Transitive closure via Union-Find + iterative wide-frontier propagation for both merged
  protected members and suspect-linked donor components (without promoting suspect to strong).
- 42-A component-atomic nested chain builder with byte-identical dedup (keep smallest clip_id,
  preserve all source links) and strict nesting audit.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

from .atomic_io import sha256_json, utc_now_iso

# Exact lookup tables for 8-bit and 16-bit popcount (64 KB L1/L2 cache-resident)
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_POPCOUNT_LUT16 = (
    _POPCOUNT_LUT[np.arange(65536, dtype=np.uint32) & 0xFF]
    + _POPCOUNT_LUT[(np.arange(65536, dtype=np.uint32) >> 8) & 0xFF]
).astype(np.uint8)

# Wide path (v1 & v2): 6x26-bit + 4x25-bit = 256 bits (big-endian bit order), r=2, d<=29
WIDE_SEGMENT_BITS: tuple[int, ...] = (26, 26, 26, 26, 26, 26, 25, 25, 25, 25)
WIDE_SEGMENT_RADIUS: int = 2
WIDE_MAX_HAMMING: int = 29

# Narrow path v1 (`v1_pdq256`): 8x32-bit = 256 bits (big-endian bit order), r=1, d<=15
NARROW_SEGMENT_BITS: tuple[int, ...] = (32, 32, 32, 32, 32, 32, 32, 32)
NARROW_SEGMENT_RADIUS: int = 1
NARROW_MAX_HAMMING: int = 15

# Narrow path v2 / v2.1 (`v2_pdqx`, `v2_1_pdqx`): 4x22-bit + 8x21-bit = 256 bits, r=1, d<=23 (12*(1+1)=24 > 23)
NARROW_V2_SEGMENT_BITS: tuple[int, ...] = (22, 22, 22, 22, 21, 21, 21, 21, 21, 21, 21, 21)
NARROW_V2_SEGMENT_RADIUS: int = 1
NARROW_V2_MAX_HAMMING: int = 23

# Auxiliary crop90 cross-scale path (`v2_1_pdqx`): 6x26-bit + 4x25-bit = 256 bits, r=1, d<=19 (10*(1+1)=20 > 19)
AUX_CROP90_SEGMENT_BITS: tuple[int, ...] = (26, 26, 26, 26, 26, 26, 25, 25, 25, 25)
AUX_CROP90_SEGMENT_RADIUS: int = 1
AUX_CROP90_MAX_HAMMING: int = 19


def get_mih_geometry_for_protocol(isolation_protocol: str = "v1_pdq256") -> dict[str, dict[str, Any]]:
    """Return exact Wide, Narrow (and Auxiliary Crop90 for `v2_1_pdqx`) MIH geometries."""
    p = str(isolation_protocol).strip()
    if p == "v1_pdq256":
        return {
            "wide": {
                "segment_bits": WIDE_SEGMENT_BITS,
                "radius": WIDE_SEGMENT_RADIUS,
                "max_hamming": WIDE_MAX_HAMMING,
            },
            "narrow": {
                "segment_bits": NARROW_SEGMENT_BITS,
                "radius": NARROW_SEGMENT_RADIUS,
                "max_hamming": NARROW_MAX_HAMMING,
            },
        }
    if p == "v2_pdqx":
        return {
            "wide": {
                "segment_bits": WIDE_SEGMENT_BITS,
                "radius": WIDE_SEGMENT_RADIUS,
                "max_hamming": WIDE_MAX_HAMMING,
            },
            "narrow": {
                "segment_bits": NARROW_V2_SEGMENT_BITS,
                "radius": NARROW_V2_SEGMENT_RADIUS,
                "max_hamming": NARROW_V2_MAX_HAMMING,
            },
        }
    if p == "v2_1_pdqx":
        return {
            "wide": {
                "segment_bits": WIDE_SEGMENT_BITS,
                "radius": WIDE_SEGMENT_RADIUS,
                "max_hamming": WIDE_MAX_HAMMING,
            },
            "narrow": {
                "segment_bits": NARROW_V2_SEGMENT_BITS,
                "radius": NARROW_V2_SEGMENT_RADIUS,
                "max_hamming": NARROW_V2_MAX_HAMMING,
            },
            "aux_crop90": {
                "segment_bits": AUX_CROP90_SEGMENT_BITS,
                "radius": AUX_CROP90_SEGMENT_RADIUS,
                "max_hamming": AUX_CROP90_MAX_HAMMING,
            },
        }
    raise ValueError(f"Unsupported isolation_protocol={isolation_protocol!r}")

# Temporal alignment constants (FROZEN per Codex addendum)
TEMPORAL_SLOPE_MIN = 0.75
TEMPORAL_SLOPE_MAX = 1.35
TEMPORAL_SLOPE_STEP = 0.01
TEMPORAL_RESIDUAL_MAX_SEC = 0.55
TEMPORAL_FRAME_PAIR_MAX_HAMMING = 29

# Strong / Suspect thresholds (FROZEN per Codex addendum)
STRONG_FULL_MIN_MATCHES = 6
STRONG_FULL_MIN_COVERAGE = 0.60
STRONG_FULL_SPAN_ABS_SEC = 2.0
STRONG_FULL_SPAN_FRAC = 0.60
STRONG_FULL_MIN_DISTINCT_HASHES = 3
STRONG_FULL_MAX_MEDIAN_HAMMING = 22.0

STRONG_LOCAL_MIN_MATCHES = 10
STRONG_LOCAL_MIN_SPAN_SEC = 4.0
STRONG_LOCAL_MIN_DENSITY = 0.70
STRONG_LOCAL_MIN_DISTINCT_HASHES = 5
STRONG_LOCAL_MAX_MEDIAN_HAMMING = 20.0

SUSPECT_MIN_MATCHES = 3
SUSPECT_MIN_DISTINCT_HASHES = 2
SUSPECT_SPAN_ABS_SEC = 0.75
SUSPECT_SPAN_FRAC = 0.40

FIVE_STATES = (
    "KNOWN_SAME_SOURCE",
    "KNOWN_NEAR_DUPLICATE",
    "UNKNOWN_SOURCE",
    "UNCHECKED",
    "CHECKED_NO_MATCH",
)


# ---------------------------------------------------------------------------
# 1. Exact 256-Bit Bit-Slicing & Hamming Distance
# ---------------------------------------------------------------------------

def hamming_256_one_to_many(query_bytes32: np.ndarray, db_bytes32: np.ndarray) -> np.ndarray:
    """Exact 256-bit Hamming distance from 1 query `(32,)` to N DB hashes `(N, 32)` using 16-bit popcount LUT."""
    q = np.ascontiguousarray(query_bytes32, dtype=np.uint8).reshape(1, 32)
    db = np.ascontiguousarray(db_bytes32, dtype=np.uint8).reshape(-1, 32)
    if db.shape[0] == 0:
        return np.zeros((0,), dtype=np.int32)
    q16 = q.view(np.uint16)
    db16 = db.view(np.uint16)
    xor16 = np.bitwise_xor(db16, q16)
    return _POPCOUNT_LUT16[xor16].sum(axis=1, dtype=np.int32)


def hamming_256_pairwise(a_bytes32: np.ndarray, b_bytes32: np.ndarray, *, row_block: int = 64) -> np.ndarray:
    """Exact 256-bit pairwise Hamming matrix `(Na, Nb)` with L2-friendly chunking and 16-bit popcount LUT."""
    a = np.ascontiguousarray(a_bytes32, dtype=np.uint8).reshape(-1, 32)
    b = np.ascontiguousarray(b_bytes32, dtype=np.uint8).reshape(-1, 32)
    na, nb = int(a.shape[0]), int(b.shape[0])
    if na == 0 or nb == 0:
        return np.zeros((na, nb), dtype=np.int32)
    a16 = a.view(np.uint16)
    b16 = b.view(np.uint16)
    if na * nb <= 65_536:
        xor16 = np.bitwise_xor(a16[:, None, :], b16[None, :, :])
        return _POPCOUNT_LUT16[xor16].sum(axis=2, dtype=np.int32)
    out = np.empty((na, nb), dtype=np.int32)
    blk = max(1, int(row_block))
    for st in range(0, na, blk):
        ed = min(na, st + blk)
        xor16 = np.bitwise_xor(a16[st:ed, None, :], b16[None, :, :])
        out[st:ed] = _POPCOUNT_LUT16[xor16].sum(axis=2, dtype=np.int32)
    return out


def extract_big_endian_segments(hashes_bytes32: np.ndarray, segment_bits: Sequence[int]) -> list[np.ndarray]:
    """Slice `(N, 32)` big-endian uint8 hashes into exact uint32 segment keys.

    Bit 0 is MSB of byte 0; bit 255 is LSB of byte 31.
    """
    assert sum(segment_bits) == 256, f"segment_bits must sum to 256, got {sum(segment_bits)}"
    arr = np.asarray(hashes_bytes32, dtype=np.uint8).reshape(-1, 32)
    n = arr.shape[0]
    if n == 0:
        return [np.zeros((0,), dtype=np.uint32) for _ in segment_bits]

    # Unpack 4 big-endian uint64 words for fast vectorized bit extraction
    u64 = np.zeros((n, 4), dtype=np.uint64)
    for w in range(4):
        base = w * 8
        val = np.zeros(n, dtype=np.uint64)
        for k in range(8):
            val = (val << np.uint64(8)) | arr[:, base + k].astype(np.uint64)
        u64[:, w] = val

    segments: list[np.ndarray] = []
    bit_pos = 0
    for width in segment_bits:
        w_start = bit_pos // 64
        offset = bit_pos % 64
        mask = np.uint64((1 << width) - 1)
        if offset + width <= 64:
            shift = np.uint64(64 - (offset + width))
            seg = (u64[:, w_start] >> shift) & mask
        else:
            hi_bits = 64 - offset
            lo_bits = width - hi_bits
            hi_mask = np.uint64((1 << hi_bits) - 1)
            hi = u64[:, w_start] & hi_mask
            lo = u64[:, w_start + 1] >> np.uint64(64 - lo_bits)
            seg = (hi << np.uint64(lo_bits)) | lo
        segments.append(seg.astype(np.uint32))
        bit_pos += width
    return segments


def _radius_xor_masks(width: int, radius: int) -> np.ndarray:
    """All uint32 XOR masks of Hamming weight <= `radius` for a `width`-bit segment."""
    masks: list[int] = [0]
    if radius >= 1:
        for i in range(width):
            masks.append(1 << i)
    if radius >= 2:
        for i in range(width):
            bi = 1 << i
            for j in range(i + 1, width):
                masks.append(bi | (1 << j))
    if radius >= 3:
        raise ValueError("Radius > 2 not supported in MIH masks")
    return np.asarray(masks, dtype=np.uint32)


# ---------------------------------------------------------------------------
# 2. Compact CSR Multi-Index Hash Table (Zero Hot-Bucket Truncation, Zero Top-K)
# ---------------------------------------------------------------------------

def _query_csr_batch_exact(
    query_hashes_bytes32: np.ndarray,
    *,
    db_hashes: np.ndarray,
    unique_keys: Sequence[np.ndarray],
    offsets_list: Sequence[np.ndarray],
    frame_ids_list: Sequence[np.ndarray],
    segment_bits: Sequence[int],
    xor_masks: Sequence[np.ndarray],
    max_hamming: int,
    q_batch_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized C-level batch MIH exact lookup returning `(q_indices, db_frame_ids, exact_dists)`.

    100.000% bit-identical to per-frame `query_frame_matches`, with ZERO hot-bucket truncation,
    ZERO Top-K pruning, and bounded peak RAM via chunking over queries and verification blocks.
    """
    q_all = np.ascontiguousarray(query_hashes_bytes32, dtype=np.uint8).reshape(-1, 32)
    n_q = int(q_all.shape[0])
    n_db = int(db_hashes.shape[0])
    if n_q == 0 or n_db == 0:
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )

    max_masks = max((int(m.size) for m in xor_masks), default=1)
    bs = int(q_batch_size) if q_batch_size is not None else (256 if max_masks > 64 else 1024)
    bs = max(1, bs)

    db16 = np.ascontiguousarray(db_hashes, dtype=np.uint8).reshape(-1, 32).view(np.uint16)
    q_all16 = q_all.view(np.uint16)

    out_q_parts: list[np.ndarray] = []
    out_f_parts: list[np.ndarray] = []
    out_d_parts: list[np.ndarray] = []

    for q0 in range(0, n_q, bs):
        q1 = min(n_q, q0 + bs)
        q_blk = q_all[q0:q1]
        q_blk16 = q_all16[q0:q1]
        q_segs = extract_big_endian_segments(q_blk, segment_bits)

        cand_q_parts: list[np.ndarray] = []
        cand_f_parts: list[np.ndarray] = []

        for s_idx, q_seg_arr in enumerate(q_segs):
            ukeys = unique_keys[s_idx]
            if ukeys.size == 0:
                continue
            offs = offsets_list[s_idx]
            fids = frame_ids_list[s_idx]
            masks = xor_masks[s_idx]
            m_s = int(masks.size)
            neighbors = np.bitwise_xor(q_seg_arr[:, None], masks[None, :])
            flat_nb = neighbors.ravel()
            pos = np.searchsorted(ukeys, flat_nb)
            valid_idx = np.flatnonzero(pos < ukeys.size)
            if valid_idx.size == 0:
                continue
            valid_pos = pos[valid_idx]
            hit_mask = ukeys[valid_pos] == flat_nb[valid_idx]
            if not np.any(hit_mask):
                continue
            hit_flat = valid_idx[hit_mask]
            hit_pos = valid_pos[hit_mask]
            local_q = (hit_flat // m_s).astype(np.int32)
            starts = offs[hit_pos]
            lens = offs[hit_pos + 1] - starts
            tot = int(lens.sum())
            if tot <= 0:
                continue
            cum_before = np.cumsum(lens, dtype=np.int64) - lens
            gather_idx = np.arange(tot, dtype=np.int64) + np.repeat(starts - cum_before, lens)
            cand_q_parts.append(np.repeat(local_q, lens))
            cand_f_parts.append(fids[gather_idx])

        if not cand_q_parts:
            continue

        all_cq = np.concatenate(cand_q_parts)
        all_cf = np.concatenate(cand_f_parts)
        # Exact deduplication of (local_q, db_fid) pairs via 64-bit packed keys
        keys64 = (all_cq.astype(np.int64) << np.int64(32)) | (all_cf.astype(np.int64) & np.int64(0xFFFFFFFF))
        uniq_keys = np.unique(keys64)
        u_lq = (uniq_keys >> np.int64(32)).astype(np.int32)
        u_f = (uniq_keys & np.int64(0xFFFFFFFF)).astype(np.int32)

        # Bounded-RAM exact 256-bit Hamming verification
        n_cand = int(u_lq.size)
        ver_blk = 65_536
        for v0 in range(0, n_cand, ver_blk):
            v1 = min(n_cand, v0 + ver_blk)
            sub_lq = u_lq[v0:v1]
            sub_f = u_f[v0:v1]
            xor16 = np.bitwise_xor(q_blk16[sub_lq], db16[sub_f])
            dists = _POPCOUNT_LUT16[xor16].sum(axis=1, dtype=np.int32)
            keep = dists <= int(max_hamming)
            if np.any(keep):
                out_q_parts.append(sub_lq[keep] + np.int32(q0))
                out_f_parts.append(sub_f[keep])
                out_d_parts.append(dists[keep])

    if not out_q_parts:
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )
    return (
        np.concatenate(out_q_parts),
        np.concatenate(out_f_parts),
        np.concatenate(out_d_parts),
    )


class CompactMIHIndex:
    """Exact bounded-memory CSR Multi-Index Hash table over 256-bit PDQ hashes.

    Stores per-segment sorted `(unique_keys: uint32, offsets: int64, frame_ids: int32)`.
    NEVER truncates hot buckets, NEVER applies Top-K, NEVER filters by topic.
    """

    def __init__(
        self,
        db_hashes_bytes32: np.ndarray,
        frame_to_clip: np.ndarray,
        segment_bits: Sequence[int],
        radius: int,
        max_hamming: int,
    ) -> None:
        self.db_hashes = np.ascontiguousarray(db_hashes_bytes32, dtype=np.uint8).reshape(-1, 32)
        self.frame_to_clip = np.ascontiguousarray(frame_to_clip, dtype=np.int32).reshape(-1)
        if self.db_hashes.shape[0] != self.frame_to_clip.shape[0]:
            raise ValueError("db_hashes and frame_to_clip length mismatch")
        self.segment_bits = tuple(int(b) for b in segment_bits)
        self.radius = int(radius)
        self.max_hamming = int(max_hamming)
        self.n_frames = int(self.db_hashes.shape[0])

        self._unique_keys: list[np.ndarray] = []
        self._offsets: list[np.ndarray] = []
        self._frame_ids: list[np.ndarray] = []
        self._xor_masks: list[np.ndarray] = [
            _radius_xor_masks(w, self.radius) for w in self.segment_bits
        ]

        segs = extract_big_endian_segments(self.db_hashes, self.segment_bits)
        for seg_keys in segs:
            if self.n_frames == 0:
                self._unique_keys.append(np.zeros((0,), dtype=np.uint32))
                self._offsets.append(np.zeros((1,), dtype=np.int64))
                self._frame_ids.append(np.zeros((0,), dtype=np.int32))
                continue
            order = np.argsort(seg_keys, kind="mergesort")
            sorted_keys = seg_keys[order]
            sorted_fids = order.astype(np.int32)
            uniq_keys, first_idx, counts = np.unique(sorted_keys, return_index=True, return_counts=True)
            offsets = np.empty(len(uniq_keys) + 1, dtype=np.int64)
            offsets[:-1] = first_idx
            offsets[-1] = self.n_frames
            self._unique_keys.append(uniq_keys)
            self._offsets.append(offsets)
            self._frame_ids.append(sorted_fids)

    def query_frame_matches(self, query_hash_bytes32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(matched_db_frame_ids, exact_hamming_distances)` with `dist <= max_hamming`.

        100% exact recall: enumerates ALL buckets within `radius` in ALL segments,
        deduplicates candidate frame IDs without truncation, and checks exact 256-bit Hamming.
        """
        if self.n_frames == 0:
            return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)

        q = np.asarray(query_hash_bytes32, dtype=np.uint8).reshape(1, 32)
        q_segs = extract_big_endian_segments(q, self.segment_bits)
        cand_chunks: list[np.ndarray] = []

        for s_idx, q_seg_arr in enumerate(q_segs):
            ukeys = self._unique_keys[s_idx]
            if ukeys.size == 0:
                continue
            offsets = self._offsets[s_idx]
            fids = self._frame_ids[s_idx]
            neighbors = np.bitwise_xor(q_seg_arr[0], self._xor_masks[s_idx])
            pos = np.searchsorted(ukeys, neighbors)
            in_bounds = pos < ukeys.size
            pos_valid = pos[in_bounds]
            if pos_valid.size == 0:
                continue
            hit_mask = ukeys[pos_valid] == neighbors[in_bounds]
            hit_pos = pos_valid[hit_mask]
            if hit_pos.size == 0:
                continue
            for p in hit_pos:
                cand_chunks.append(fids[offsets[p] : offsets[p + 1]])

        if not cand_chunks:
            return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)

        cand_fids = np.unique(np.concatenate(cand_chunks))
        dists = hamming_256_one_to_many(q[0], self.db_hashes[cand_fids])
        keep = dists <= self.max_hamming
        return cand_fids[keep], dists[keep]

    def query_frames_batch(
        self,
        query_hashes_bytes32: np.ndarray,
        *,
        q_batch_size: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized batch MIH query returning `(q_indices, matched_db_frame_ids, exact_dists)`.

        100.000% bit-identical to looping `query_frame_matches` per row (zero truncation, zero Top-K).
        """
        return _query_csr_batch_exact(
            query_hashes_bytes32,
            db_hashes=self.db_hashes,
            unique_keys=self._unique_keys,
            offsets_list=self._offsets,
            frame_ids_list=self._frame_ids,
            segment_bits=self.segment_bits,
            xor_masks=self._xor_masks,
            max_hamming=self.max_hamming,
            q_batch_size=q_batch_size,
        )

    def query_clip_candidates(
        self,
        query_orig_hashes: np.ndarray,
        query_mirror_hashes: np.ndarray | None = None,
        *,
        exclude_clip_idx: int | None = None,
    ) -> set[int]:
        """Return all unique DB clip indices having >= 1 frame within `max_hamming` (orig OR mirror).

        Deduplicates identical query frame hashes and executes a single vectorized batch MIH lookup
        (100% exact vs per-frame lookup, major speedup on both Wide and Narrow indices).
        """
        if self.n_frames == 0:
            return set()
        uniq_rows: list[np.ndarray] = []
        seen_q: set[bytes] = set()
        for arr in (query_orig_hashes, query_mirror_hashes):
            if arr is None or arr.shape[0] == 0:
                continue
            a2 = np.ascontiguousarray(arr, dtype=np.uint8).reshape(-1, 32)
            for r in range(a2.shape[0]):
                raw_b = a2[r].tobytes()
                if raw_b not in seen_q:
                    seen_q.add(raw_b)
                    uniq_rows.append(a2[r])
        if not uniq_rows:
            return set()
        q_mat = np.stack(uniq_rows, axis=0)
        _q_idx, fids, _dists = self.query_frames_batch(q_mat)
        if fids.size == 0:
            return set()
        cids = np.unique(self.frame_to_clip[fids])
        if exclude_clip_idx is None:
            return {int(c) for c in cids}
        ex = int(exclude_clip_idx)
        return {int(c) for c in cids if int(c) != ex}

    def memory_footprint_bytes(self) -> int:
        total = int(self.db_hashes.nbytes + self.frame_to_clip.nbytes)
        for u, o, f in zip(self._unique_keys, self._offsets, self._frame_ids):
            total += int(u.nbytes + o.nbytes + f.nbytes)
        return total


def build_wide_mih_index(db_orig_hashes: np.ndarray, frame_to_clip: np.ndarray) -> CompactMIHIndex:
    """Wide path: 6x26-bit + 4x25-bit, radius=2 per segment, exact 256-bit Hamming <= 29."""
    return CompactMIHIndex(
        db_hashes_bytes32=db_orig_hashes,
        frame_to_clip=frame_to_clip,
        segment_bits=WIDE_SEGMENT_BITS,
        radius=WIDE_SEGMENT_RADIUS,
        max_hamming=WIDE_MAX_HAMMING,
    )


def build_narrow_mih_index(db_orig_hashes: np.ndarray, frame_to_clip: np.ndarray) -> CompactMIHIndex:
    """Narrow path v1: 8x32-bit, radius=1 per segment, exact 256-bit Hamming <= 15."""
    return CompactMIHIndex(
        db_hashes_bytes32=db_orig_hashes,
        frame_to_clip=frame_to_clip,
        segment_bits=NARROW_SEGMENT_BITS,
        radius=NARROW_SEGMENT_RADIUS,
        max_hamming=NARROW_MAX_HAMMING,
    )


def build_wide_mih_index_for_protocol(
    db_orig_hashes: np.ndarray,
    frame_to_clip: np.ndarray,
    *,
    isolation_protocol: str = "v1_pdq256",
) -> CompactMIHIndex:
    g = get_mih_geometry_for_protocol(isolation_protocol)["wide"]
    return CompactMIHIndex(
        db_hashes_bytes32=db_orig_hashes,
        frame_to_clip=frame_to_clip,
        segment_bits=g["segment_bits"],
        radius=g["radius"],
        max_hamming=g["max_hamming"],
    )


def build_narrow_mih_index_for_protocol(
    db_orig_hashes: np.ndarray,
    frame_to_clip: np.ndarray,
    *,
    isolation_protocol: str = "v1_pdq256",
) -> CompactMIHIndex:
    g = get_mih_geometry_for_protocol(isolation_protocol)["narrow"]
    return CompactMIHIndex(
        db_hashes_bytes32=db_orig_hashes,
        frame_to_clip=frame_to_clip,
        segment_bits=g["segment_bits"],
        radius=g["radius"],
        max_hamming=g["max_hamming"],
    )


def build_aux_crop90_mih_index_for_protocol(
    db_hashes: np.ndarray,
    frame_to_clip: np.ndarray,
    *,
    isolation_protocol: str = "v2_1_pdqx",
) -> CompactMIHIndex:
    """Build exact 10-seg r=1 d<=19 auxiliary crop-complement MIH index (`v2_1_pdqx`)."""
    geom = get_mih_geometry_for_protocol(isolation_protocol)
    if "aux_crop90" not in geom:
        raise ValueError(f"Protocol {isolation_protocol!r} does not define aux_crop90 MIH geometry")
    g = geom["aux_crop90"]
    return CompactMIHIndex(
        db_hashes_bytes32=db_hashes,
        frame_to_clip=frame_to_clip,
        segment_bits=g["segment_bits"],
        radius=g["radius"],
        max_hamming=g["max_hamming"],
    )


def verify_mih_recall_against_brute_force(
    index: CompactMIHIndex,
    query_hashes: np.ndarray,
) -> dict[str, Any]:
    """Compare CompactMIHIndex results against exact all-pairs brute force.

    Protocol requires 100.0% candidate recall within `index.max_hamming`.
    """
    q = np.asarray(query_hashes, dtype=np.uint8).reshape(-1, 32)
    bf_total = 0
    mih_total = 0
    missed = 0
    extra = 0

    for i in range(q.shape[0]):
        bf_dists = hamming_256_one_to_many(q[i], index.db_hashes)
        bf_set = set(int(x) for x in np.where(bf_dists <= index.max_hamming)[0])
        mih_fids, _ = index.query_frame_matches(q[i])
        mih_set = set(int(x) for x in mih_fids)
        bf_total += len(bf_set)
        mih_total += len(mih_set)
        missed += len(bf_set - mih_set)
        extra += len(mih_set - bf_set)

    recall = 1.0 if bf_total == 0 else float(bf_total - missed) / float(bf_total)
    return {
        "max_hamming": index.max_hamming,
        "segment_bits": list(index.segment_bits),
        "radius": index.radius,
        "n_queries": int(q.shape[0]),
        "n_db_frames": int(index.n_frames),
        "brute_force_hits": int(bf_total),
        "mih_hits": int(mih_total),
        "missed_hits": int(missed),
        "spurious_hits": int(extra),
        "recall": recall,
        "passed_100pct_recall": (missed == 0 and extra == 0),
    }


# ---------------------------------------------------------------------------
# 3. Exact Monotonic 1-to-1 Time-Sequence Alignment & Strong/Suspect Classification
# ---------------------------------------------------------------------------

def _all_temporal_slopes() -> np.ndarray:
    """Slopes 0.75..1.35 step 0.01 AND time-reversed -0.75..-1.35 step 0.01."""
    pos = np.round(np.arange(TEMPORAL_SLOPE_MIN, TEMPORAL_SLOPE_MAX + 1e-9, TEMPORAL_SLOPE_STEP), 2)
    neg = -pos
    return np.concatenate([pos, neg])


_ALL_SLOPES = _all_temporal_slopes()

# Visit slopes near +1.00 first (then near -1.00) so best_m reaches optimum immediately and
# prunes sub-optimal windows across all remaining slopes, while preserving 100% bit-exact
# original-order tie-breaking via `-orig_slope_idx`!
_SLOPES_HEURISTIC_ORDER: tuple[int, ...] = tuple(
    sorted(
        range(len(_ALL_SLOPES)),
        key=lambda idx: (
            0 if float(_ALL_SLOPES[idx]) > 0.0 else 1,
            round(abs(abs(float(_ALL_SLOPES[idx])) - 1.0), 4),
            idx,
        ),
    )
)


def _solve_strictly_monotonic_1to1_reference_o_w2(
    pairs_i: np.ndarray,
    pairs_j: np.ndarray,
    pairs_d: np.ndarray,
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    *,
    increasing_j: bool,
) -> list[tuple[int, int, int]]:
    """Original O(W^2) reference DP retained strictly for bit-exact regression verification."""
    k = len(pairs_i)
    if k == 0:
        return []
    if increasing_j:
        order = np.lexsort((pairs_j, pairs_i))
    else:
        order = np.lexsort((-pairs_j, pairs_i))
    si = pairs_i[order]
    sj = pairs_j[order]
    sd = pairs_d[order]

    dp_count = [1] * k
    dp_neg_d = [-int(sd[p]) for p in range(k)]
    dp_neg_sx = [-float(pts_x[si[p]]) for p in range(k)]
    dp_neg_sy = [-float(pts_y[sj[p]]) for p in range(k)]
    parent = [-1] * k

    best_idx = 0
    best_key = (dp_count[0], dp_neg_d[0], dp_neg_sx[0], dp_neg_sy[0])

    for p in range(k):
        ip = int(si[p])
        jp = int(sj[p])
        dp_val = int(sd[p])
        cur_best = (dp_count[p], dp_neg_d[p], dp_neg_sx[p], dp_neg_sy[p])
        cur_par = -1
        for q in range(p):
            if int(si[q]) < ip:
                ok = (int(sj[q]) < jp) if increasing_j else (int(sj[q]) > jp)
                if ok:
                    cand = (
                        dp_count[q] + 1,
                        dp_neg_d[q] - dp_val,
                        dp_neg_sx[q],
                        dp_neg_sy[q],
                    )
                    if cand > cur_best:
                        cur_best = cand
                        cur_par = q
        dp_count[p], dp_neg_d[p], dp_neg_sx[p], dp_neg_sy[p] = cur_best
        parent[p] = cur_par
        if cur_best > best_key:
            best_key = cur_best
            best_idx = p

    seq: list[tuple[int, int, int]] = []
    cur = best_idx
    while cur != -1:
        seq.append((int(si[cur]), int(sj[cur]), int(sd[cur])))
        cur = parent[cur]
    seq.reverse()
    return seq


def _solve_strictly_monotonic_1to1(
    pairs_i: np.ndarray,
    pairs_j: np.ndarray,
    pairs_d: np.ndarray,
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    *,
    increasing_j: bool,
) -> list[tuple[int, int, int]]:
    """Exact O(W log U) Fenwick-Tree (BIT) DP for strictly monotonic 1-to-1 frame matching.

    Mathematically 100.000% bit-identical to `_solve_strictly_monotonic_1to1_reference_o_w2`:
      - Separable 4-tuple key `(count, -sum_d, -start_x, -start_y)` is strictly preserved by
        prefix maximum queries over `rank(j_q) < rank(j_p)` across strictly earlier `i`-groups.
      - Exact 5th tie-break key `-q` ensures the smallest index `q` wins exact 4-tuple ties,
        reproducing the exact same parent pointers and reconstructed sequence on every input!
    """
    k = int(len(pairs_i))
    if k == 0:
        return []
    if increasing_j:
        order = np.lexsort((pairs_j, pairs_i))
    else:
        order = np.lexsort((-pairs_j, pairs_i))
    si = pairs_i[order]
    sj = pairs_j[order]
    sd = pairs_d[order]

    # Exact O(W) fast-path: if all pairs already have strictly increasing i and strictly monotonic j,
    # the entire sorted list is the unique maximum-length 1-to-1 chain!
    if k == 1:
        return [(int(si[0]), int(sj[0]), int(sd[0]))]
    if bool(np.all(si[1:] > si[:-1])):
        if (increasing_j and bool(np.all(sj[1:] > sj[:-1]))) or (
            (not increasing_j) and bool(np.all(sj[1:] < sj[:-1]))
        ):
            return [(int(si[idx]), int(sj[idx]), int(sd[idx])) for idx in range(k)]

    si_list = si.tolist()
    sj_list = sj.tolist()
    sd_list = sd.tolist()
    px_list = pts_x.tolist()
    py_list = pts_y.tolist()

    # Coordinate-compress distinct j values into 1..U so strict monotonicity is `rank[j_q] < rank[j_p]`
    uniq_j = sorted(set(sj_list), reverse=(not increasing_j))
    u_size = len(uniq_j)
    j_to_rank = {val: idx + 1 for idx, val in enumerate(uniq_j)}

    # Fenwick tree storing (count, neg_d, neg_sx, neg_sy, -pair_idx) or None
    bit: list[tuple[int, int, float, float, int] | None] = [None] * (u_size + 1)
    parent = [-1] * k
    best_idx = 0
    best_key4 = (-1, 0, -1e18, -1e18)

    # Process pairs grouped by equal `i` so `i_q < i_p` is strictly enforced before BIT updates
    start = 0
    while start < k:
        cur_i = si_list[start]
        end = start + 1
        while end < k and si_list[end] == cur_i:
            end += 1

        pending_updates: list[tuple[int, tuple[int, int, float, float, int]]] = []
        neg_px_i = -float(px_list[cur_i])

        for p in range(start, end):
            jp = sj_list[p]
            dp_val = sd_list[p]
            rj = j_to_rank[jp]

            # Prefix max query over [1 .. rj - 1]
            pred_best: tuple[int, int, float, float, int] | None = None
            idx = rj - 1
            while idx > 0:
                node = bit[idx]
                if node is not None and (pred_best is None or node > pred_best):
                    pred_best = node
                idx &= idx - 1

            base_key4 = (1, -dp_val, neg_px_i, -float(py_list[jp]))
            if pred_best is not None:
                cand_key4 = (pred_best[0] + 1, pred_best[1] - dp_val, pred_best[2], pred_best[3])
                if cand_key4 > base_key4:
                    cur_key4 = cand_key4
                    parent[p] = -pred_best[4]
                else:
                    cur_key4 = base_key4
                    parent[p] = -1
            else:
                cur_key4 = base_key4
                parent[p] = -1

            if cur_key4 > best_key4:
                best_key4 = cur_key4
                best_idx = p

            pending_updates.append((rj, (cur_key4[0], cur_key4[1], cur_key4[2], cur_key4[3], -p)))

        for rj, val_tuple in pending_updates:
            idx = rj
            while idx <= u_size:
                cur_node = bit[idx]
                if cur_node is None or val_tuple > cur_node:
                    bit[idx] = val_tuple
                idx += idx & -idx

        start = end

    seq: list[tuple[int, int, int]] = []
    cur = best_idx
    while cur != -1:
        seq.append((si_list[cur], sj_list[cur], sd_list[cur]))
        cur = parent[cur]
    seq.reverse()
    return seq


def _align_single_direction_reference(
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    pair_d: np.ndarray,
) -> dict[str, Any]:
    """Original unoptimized reference slope/window enumeration (retained for bit-exact unit testing)."""
    if pair_i.size == 0:
        return {
            "matches": [],
            "n_matches": 0,
            "total_hamming": 0,
            "slope": 0.0,
            "offset": 0.0,
            "time_reversed": False,
        }

    px = pts_x[pair_i].astype(np.float64)
    py = pts_y[pair_j].astype(np.float64)
    eps = 1e-9
    win_width = 2.0 * TEMPORAL_RESIDUAL_MAX_SEC + eps

    best_seq: list[tuple[int, int, int]] = []
    best_key: tuple[int, int, float, float] = (0, 0, -1e18, -1e18)
    best_slope = 0.0
    best_offset = 0.0

    for a in _ALL_SLOPES:
        a_f = float(a)
        increasing_j = a_f > 0.0
        residuals = py - a_f * px
        order = np.argsort(residuals)
        r_sorted = residuals[order]
        si_ord = pair_i[order]
        sj_ord = pair_j[order]
        sd_ord = pair_d[order]
        k = int(len(r_sorted))

        right = 0
        prev_right = -1
        for left in range(k):
            limit = r_sorted[left] + win_width
            while right < k and r_sorted[right] <= limit:
                right += 1
            if right == prev_right:
                continue
            prev_right = right
            if (right - left) < max(1, best_key[0]):
                continue
            w_i = si_ord[left:right]
            w_j = sj_ord[left:right]
            w_d = sd_ord[left:right]
            if min(len(np.unique(w_i)), len(np.unique(w_j))) < best_key[0]:
                continue

            seq = _solve_strictly_monotonic_1to1_reference_o_w2(
                w_i, w_j, w_d, pts_x, pts_y, increasing_j=increasing_j
            )
            if not seq:
                continue
            m = len(seq)
            tot_d = sum(t[2] for t in seq)
            sx = float(pts_x[seq[0][0]])
            sy = float(pts_y[seq[0][1]])
            cand_key = (m, -tot_d, -sx, -sy)
            if cand_key > best_key:
                best_key = cand_key
                best_seq = seq
                best_slope = a_f
                best_offset = float(0.5 * (r_sorted[left] + r_sorted[right - 1]))

    return {
        "matches": best_seq,
        "n_matches": len(best_seq),
        "total_hamming": sum(t[2] for t in best_seq),
        "slope": best_slope,
        "offset": best_offset,
        "time_reversed": bool(best_slope < 0.0),
    }


def _align_single_direction(
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    pair_d: np.ndarray,
    *,
    min_matches_floor: int = 0,
    max_hamming_at_floor: int | None = None,
) -> dict[str, Any]:
    """Exact enumeration over all 122 slopes +/- [0.75..1.35] and offset windows width 1.10s.

    Uses exact mathematical speedups (ZERO approximation, ZERO threshold relaxation):
      1. Exact global upper bound `(upper_m, -D_min(upper_m), -min_valid_px, -min_valid_py)`
         where `D_min(m) = max(sum of m smallest row_min_d, sum of m smallest col_min_d)`.
      2. Exact monotonicity pigeonhole pre-filter when `req_m == n_x` (for `n_x == n_y`, only
         `j == i` or `j == n_x - 1 - i` can participate in an `m == n_x` matching!).
      3. Heuristic slope ordering (+1.00 outward) with exact `(-orig_slope_idx, -left_idx)` tie-break.
      4. C-vectorized `np.searchsorted` maximal-window endpoint detection + O(K) sliding-window
         `(n_uniq_i, n_uniq_j)` counters.
      5. Descending-`ub_m` window visit order so the central peak window solves FIRST and immediately
         lifts `best_key[0]`, pruning all off-diagonal windows via exact `ub_m < best_key[0]` break.
      6. Exact `min_sum_d` lower-bound pruning when `ub_m == best_key[0]`.
      7. Exact O(W log U) Fenwick-tree DP (`_solve_strictly_monotonic_1to1`).
    """
    if pair_i.size == 0:
        return {
            "matches": [],
            "n_matches": 0,
            "total_hamming": 0,
            "slope": 0.0,
            "offset": 0.0,
            "time_reversed": False,
        }

    px = pts_x[pair_i].astype(np.float64)
    py = pts_y[pair_j].astype(np.float64)
    n_x = int(len(pts_x))
    n_y = int(len(pts_y))
    eps = 1e-9
    win_width = 2.0 * TEMPORAL_RESIDUAL_MAX_SEC + eps

    # Exact global upper bound on (m, -tot_d, -sx, -sy) via per-row and per-col minimum Hamming
    row_min = np.full(n_x, 10**9, dtype=np.int32)
    np.minimum.at(row_min, pair_i, pair_d)
    valid_rows = row_min < 10**9
    u_i = int(np.count_nonzero(valid_rows))

    col_min = np.full(n_y, 10**9, dtype=np.int32)
    np.minimum.at(col_min, pair_j, pair_d)
    valid_cols = col_min < 10**9
    u_j = int(np.count_nonzero(valid_cols))

    upper_m = u_i if u_i < u_j else u_j
    best_m_floor = max(0, int(min_matches_floor))
    if upper_m == 0 or upper_m < best_m_floor:
        return {
            "matches": [],
            "n_matches": 0,
            "total_hamming": 0,
            "slope": 0.0,
            "offset": 0.0,
            "time_reversed": False,
        }

    row_sorted = np.sort(row_min[valid_rows])
    col_sorted = np.sort(col_min[valid_cols])
    row_min_prefix = np.concatenate(([0], np.cumsum(row_sorted, dtype=np.int64)))
    col_min_prefix = np.concatenate(([0], np.cumsum(col_sorted, dtype=np.int64)))
    global_min_d_arr = np.maximum(row_min_prefix[: upper_m + 1], col_min_prefix[: upper_m + 1])

    # If caller knows we cannot win unless beating (best_m_floor, max_hamming_at_floor) at upper_m == best_m_floor
    if (
        max_hamming_at_floor is not None
        and upper_m == best_m_floor
        and int(global_min_d_arr[upper_m]) >= int(max_hamming_at_floor)
    ):
        return {
            "matches": [],
            "n_matches": 0,
            "total_hamming": 0,
            "slope": 0.0,
            "offset": 0.0,
            "time_reversed": False,
        }

    min_valid_px = float(np.min(pts_x[valid_rows]))
    min_valid_py = float(np.min(pts_y[valid_cols]))
    global_max_4 = (upper_m, -int(global_min_d_arr[upper_m]), -min_valid_px, -min_valid_py)

    # Exact monotonicity pigeonhole precomputation for full-length equal-size matchings (n_x == n_y)
    diag_pos_ready = False
    diag_pos_px: np.ndarray | None = None
    diag_pos_py: np.ndarray | None = None
    diag_pos_sum_d = 10**18
    diag_neg_ready = False
    diag_neg_px: np.ndarray | None = None
    diag_neg_py: np.ndarray | None = None
    diag_neg_sum_d = 10**18
    if n_x == n_y and upper_m == n_x:
        dp_mask = pair_i == pair_j
        if int(np.count_nonzero(dp_mask)) == n_x:
            diag_pos_ready = True
            diag_pos_px = px[dp_mask]
            diag_pos_py = py[dp_mask]
            diag_pos_sum_d = int(np.sum(pair_d[dp_mask], dtype=np.int64))
        dn_mask = (pair_i + pair_j) == (n_x - 1)
        if int(np.count_nonzero(dn_mask)) == n_x:
            diag_neg_ready = True
            diag_neg_px = px[dn_mask]
            diag_neg_py = py[dn_mask]
            diag_neg_sum_d = int(np.sum(pair_d[dn_mask], dtype=np.int64))

    best_seq: list[tuple[int, int, int]] = []
    # Full 6-tuple key: (m, -tot_d, -sx, -sy, -orig_slope_idx, -left_idx)
    best_key: tuple[int, int, float, float, int, int] = (0, 0, -1e18, -1e18, -10**9, -10**9)
    best_slope = 0.0
    best_offset = 0.0

    for orig_s_idx in _SLOPES_HEURISTIC_ORDER:
        # Exact global-optimum short-circuit: once global_max_4 is achieved,
        # no slope with orig_s_idx > -best_key[4] can EVER beat the 6-tuple key!
        if best_key[:4] == global_max_4 and orig_s_idx > -best_key[4]:
            continue

        a_f = float(_ALL_SLOPES[orig_s_idx])
        increasing_j = a_f > 0.0
        req_m = best_key[0] if best_key[0] > best_m_floor else best_m_floor

        # Exact monotonicity pigeonhole pre-filter when req_m == n_x == n_y:
        # The ONLY strictly monotonic 1-to-1 bijection of size n_x is j == i (a > 0) or j == n_x-1-i (a < 0)!
        if n_x == n_y and req_m == n_x:
            if increasing_j:
                if not diag_pos_ready:
                    continue
                if best_key[0] == n_x and diag_pos_sum_d > -best_key[1]:
                    continue
                if best_key[0] == n_x and diag_pos_sum_d == -best_key[1] and orig_s_idx > -best_key[4] and best_key[2] == -min_valid_px and best_key[3] == -min_valid_py:
                    continue
                assert diag_pos_px is not None and diag_pos_py is not None
                r_diag = diag_pos_py - a_f * diag_pos_px
                if float(np.max(r_diag) - np.min(r_diag)) > win_width:
                    continue
            else:
                if not diag_neg_ready:
                    continue
                if best_key[0] == n_x and diag_neg_sum_d > -best_key[1]:
                    continue
                if best_key[0] == n_x and diag_neg_sum_d == -best_key[1] and orig_s_idx > -best_key[4] and best_key[2] == -min_valid_px and best_key[3] == -min_valid_py:
                    continue
                assert diag_neg_px is not None and diag_neg_py is not None
                r_diag = diag_neg_py - a_f * diag_neg_px
                if float(np.max(r_diag) - np.min(r_diag)) > win_width:
                    continue

        residuals = py - a_f * px
        order = np.argsort(residuals)
        r_sorted = residuals[order]
        k = int(len(r_sorted))

        # Vectorized maximal window endpoints in C
        right_arr = np.searchsorted(r_sorted, r_sorted + win_width, side="right")
        is_max = np.empty(k, dtype=bool)
        is_max[0] = True
        if k > 1:
            is_max[1:] = right_arr[1:] > right_arr[:-1]

        max_lefts_arr = np.nonzero(is_max)[0]
        max_rights_arr = right_arr[max_lefts_arr]
        max_lens_arr = max_rights_arr - max_lefts_arr
        min_w_needed = 1 if req_m < 1 else req_m
        if max_lens_arr.size == 0 or int(np.max(max_lens_arr)) < min_w_needed:
            continue

        si_ord = pair_i[order]
        sj_ord = pair_j[order]
        sd_ord = pair_d[order]
        si_ord_l = si_ord.tolist()
        sj_ord_l = sj_ord.tolist()
        r_sorted_list = r_sorted.tolist()

        # O(K) sliding-window scan collecting ONLY candidate windows with ub_m >= req_m
        keep_idx = np.nonzero(max_lens_arr >= min_w_needed)[0]
        kept_lefts = max_lefts_arr[keep_idx].tolist()
        kept_rights = max_rights_arr[keep_idx].tolist()

        cnt_i = [0] * n_x
        cnt_j = [0] * n_y
        n_uniq_i = 0
        n_uniq_j = 0
        cur_l = 0
        cur_r = 0

        cand_windows: list[tuple[int, int, int, int, int, int]] = []
        for left, right in zip(kept_lefts, kept_rights):
            if left >= cur_r:
                for p_old in range(cur_l, cur_r):
                    cnt_i[si_ord_l[p_old]] = 0
                    cnt_j[sj_ord_l[p_old]] = 0
                n_uniq_i = 0
                n_uniq_j = 0
                cur_l = left
                cur_r = left
            else:
                while cur_l < left:
                    ii = si_ord_l[cur_l]
                    jj = sj_ord_l[cur_l]
                    cnt_i[ii] -= 1
                    if cnt_i[ii] == 0:
                        n_uniq_i -= 1
                    cnt_j[jj] -= 1
                    if cnt_j[jj] == 0:
                        n_uniq_j -= 1
                    cur_l += 1

            while cur_r < right:
                ii = si_ord_l[cur_r]
                jj = sj_ord_l[cur_r]
                if cnt_i[ii] == 0:
                    n_uniq_i += 1
                cnt_i[ii] += 1
                if cnt_j[jj] == 0:
                    n_uniq_j += 1
                cnt_j[jj] += 1
                cur_r += 1

            ub_m = n_uniq_i if n_uniq_i < n_uniq_j else n_uniq_j
            if ub_m >= min_w_needed:
                cand_windows.append((ub_m, right - left, left, right, n_uniq_i, n_uniq_j))

        if not cand_windows:
            continue

        # Peak-window-first ordering: highest ub_m first, then widest, then smallest left!
        # Lifts best_key[0] immediately on the central alignment window and prunes off-diagonal windows.
        cand_windows.sort(key=lambda t: (-t[0], -t[1], t[2]))

        for ub_m, _wlen, left, right, win_ui, win_uj in cand_windows:
            req_m_now = best_key[0] if best_key[0] > best_m_floor else best_m_floor
            if ub_m < req_m_now:
                # Sorted by descending ub_m -> no remaining window in this slope can reach req_m_now!
                break

            # If we already hit global_max_4 at this exact slope (or an earlier orig_s_idx), skip worse tie-breaks
            if best_key[:4] == global_max_4:
                if orig_s_idx > -best_key[4]:
                    break
                if orig_s_idx == -best_key[4] and left > -best_key[5]:
                    continue

            w_i = si_ord[left:right]
            w_j = sj_ord[left:right]
            w_d = sd_ord[left:right]

            # Exact lower-bound pruning on total Hamming when ub_m == best_key[0] (>0)
            if best_key[0] > 0 and ub_m == best_key[0]:
                if win_ui == ub_m:
                    min_d_map: dict[int, int] = {}
                    for ii, dd in zip(w_i.tolist(), w_d.tolist()):
                        prev = min_d_map.get(ii)
                        if prev is None or dd < prev:
                            min_d_map[ii] = dd
                    if sum(min_d_map.values()) > -best_key[1]:
                        continue
                elif win_uj == ub_m:
                    min_d_map_j: dict[int, int] = {}
                    for jj, dd in zip(w_j.tolist(), w_d.tolist()):
                        prev = min_d_map_j.get(jj)
                        if prev is None or dd < prev:
                            min_d_map_j[jj] = dd
                    if sum(min_d_map_j.values()) > -best_key[1]:
                        continue

            seq = _solve_strictly_monotonic_1to1(w_i, w_j, w_d, pts_x, pts_y, increasing_j=increasing_j)
            if not seq:
                continue
            m = len(seq)
            tot_d = sum(t[2] for t in seq)
            sx = float(pts_x[seq[0][0]])
            sy = float(pts_y[seq[0][1]])
            cand_key = (m, -tot_d, -sx, -sy, -orig_s_idx, -left)
            if cand_key > best_key:
                best_key = cand_key
                best_seq = seq
                best_slope = a_f
                best_offset = float(0.5 * (r_sorted_list[left] + r_sorted_list[right - 1]))

    return {
        "matches": best_seq,
        "n_matches": len(best_seq),
        "total_hamming": sum(t[2] for t in best_seq),
        "slope": best_slope,
        "offset": best_offset,
        "time_reversed": bool(best_slope < 0.0),
    }


def _evaluate_alignment_rules(
    seq: list[tuple[int, int, int]],
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    orig_x_bytes: np.ndarray,
    orig_y_bytes: np.ndarray,
    duration_short: float,
) -> dict[str, Any]:
    """Evaluate exact Codex Strong (full-short OR contiguous local) and Suspect rules."""
    m = len(seq)
    n_valid_short = int(len(pts_x))
    if m == 0 or n_valid_short == 0:
        return {
            "verdict": "NO_MATCH",
            "rule_triggered": None,
            "n_matches": 0,
            "coverage_short": 0.0,
            "span_short_sec": 0.0,
            "span_long_sec": 0.0,
            "distinct_hashes_short": 0,
            "distinct_hashes_long": 0,
            "median_hamming": None,
        }

    idxs_x = [t[0] for t in seq]
    idxs_y = [t[1] for t in seq]
    dists = np.asarray([t[2] for t in seq], dtype=np.float64)

    tx = pts_x[idxs_x]
    ty = pts_y[idxs_y]
    span_short = float(np.max(tx) - np.min(tx))
    span_long = float(np.max(ty) - np.min(ty))
    cov_short = float(m) / float(n_valid_short)
    distinct_x = len({bytes(orig_x_bytes[i]) for i in idxs_x})
    distinct_y = len({bytes(orig_y_bytes[j]) for j in idxs_y})
    med_d = float(np.median(dists))

    # 1. Strong Full-Short Rule
    req_span_strong = min(STRONG_FULL_SPAN_ABS_SEC, STRONG_FULL_SPAN_FRAC * float(duration_short))
    strong_full = (
        m >= STRONG_FULL_MIN_MATCHES
        and cov_short >= STRONG_FULL_MIN_COVERAGE - 1e-12
        and span_short >= req_span_strong - 1e-9
        and distinct_x >= STRONG_FULL_MIN_DISTINCT_HASHES
        and distinct_y >= STRONG_FULL_MIN_DISTINCT_HASHES
        and med_d <= STRONG_FULL_MAX_MEDIAN_HAMMING + 1e-9
    )

    # 2. Strong Contiguous Local Segment Rule (exact O(m^2) using binary search & incremental distinct counts)
    strong_local = False
    local_detail: dict[str, Any] | None = None
    if not strong_full and m >= STRONG_LOCAL_MIN_MATCHES:
        pts_x_sorted = np.sort(pts_x)
        pts_y_sorted = np.sort(pts_y)
        hx_map: dict[bytes, int] = {}
        hy_map: dict[bytes, int] = {}
        hx_ids: list[int] = []
        hy_ids: list[int] = []
        for i in idxs_x:
            bx = bytes(orig_x_bytes[i])
            if bx not in hx_map:
                hx_map[bx] = len(hx_map)
            hx_ids.append(hx_map[bx])
        for j in idxs_y:
            by = bytes(orig_y_bytes[j])
            if by not in hy_map:
                hy_map[by] = len(hy_map)
            hy_ids.append(hy_map[by])
        tx_l = tx.tolist()
        ty_l = ty.tolist()
        d_l = [int(t[2]) for t in seq]

        for l in range(0, m - STRONG_LOCAL_MIN_MATCHES + 1):
            seen_x: set[int] = set()
            seen_y: set[int] = set()
            x_min = tx_l[l]
            x_max = tx_l[l]
            y_min = ty_l[l]
            y_max = ty_l[l]
            for r in range(l, m):
                tx_r = tx_l[r]
                ty_r = ty_l[r]
                if tx_r < x_min:
                    x_min = tx_r
                if tx_r > x_max:
                    x_max = tx_r
                if ty_r < y_min:
                    y_min = ty_r
                if ty_r > y_max:
                    y_max = ty_r
                seen_x.add(hx_ids[r])
                seen_y.add(hy_ids[r])
                sm = r - l + 1
                if sm < STRONG_LOCAL_MIN_MATCHES:
                    continue
                s_span_x = x_max - x_min
                s_span_y = y_max - y_min
                if s_span_x < STRONG_LOCAL_MIN_SPAN_SEC - 1e-9 or s_span_y < STRONG_LOCAL_MIN_SPAN_SEC - 1e-9:
                    continue
                if len(seen_x) < STRONG_LOCAL_MIN_DISTINCT_HASHES or len(seen_y) < STRONG_LOCAL_MIN_DISTINCT_HASHES:
                    continue
                win_valid_x = int(
                    np.searchsorted(pts_x_sorted, x_max + 1e-9, side="right")
                    - np.searchsorted(pts_x_sorted, x_min - 1e-9, side="left")
                )
                win_valid_y = int(
                    np.searchsorted(pts_y_sorted, y_max + 1e-9, side="right")
                    - np.searchsorted(pts_y_sorted, y_min - 1e-9, side="left")
                )
                if win_valid_x == 0 or win_valid_y == 0:
                    continue
                dens_x = float(sm) / float(win_valid_x)
                dens_y = float(sm) / float(win_valid_y)
                if dens_x < STRONG_LOCAL_MIN_DENSITY - 1e-12 or dens_y < STRONG_LOCAL_MIN_DENSITY - 1e-12:
                    continue
                sub_med = float(np.median(d_l[l : r + 1]))
                if sub_med <= STRONG_LOCAL_MAX_MEDIAN_HAMMING + 1e-9:
                    strong_local = True
                    local_detail = {
                        "local_matches": sm,
                        "span_x_sec": s_span_x,
                        "span_y_sec": s_span_y,
                        "density_x": dens_x,
                        "density_y": dens_y,
                        "distinct_hashes_x": len(seen_x),
                        "distinct_hashes_y": len(seen_y),
                        "median_hamming": sub_med,
                    }
                    break
            if strong_local:
                break

    if strong_full:
        verdict = "STRONG"
        rule = "strong_full_short_clip"
    elif strong_local:
        verdict = "STRONG"
        rule = "strong_contiguous_local_segment"
    else:
        req_span_suspect = min(SUSPECT_SPAN_ABS_SEC, SUSPECT_SPAN_FRAC * float(duration_short))
        is_suspect = (
            m >= SUSPECT_MIN_MATCHES
            and distinct_x >= SUSPECT_MIN_DISTINCT_HASHES
            and distinct_y >= SUSPECT_MIN_DISTINCT_HASHES
            and span_short >= req_span_suspect - 1e-9
        )
        if is_suspect:
            verdict = "SUSPECT"
            rule = "suspect_monotonic_overlap"
        else:
            verdict = "NO_MATCH"
            rule = None

    return {
        "verdict": verdict,
        "rule_triggered": rule,
        "n_matches": m,
        "coverage_short": cov_short,
        "span_short_sec": span_short,
        "span_long_sec": span_long,
        "distinct_hashes_short": distinct_x,
        "distinct_hashes_long": distinct_y,
        "median_hamming": med_d,
        "local_segment_detail": local_detail,
    }


def verify_candidate_pair_temporal(
    clip_a: Mapping[str, Any],
    clip_b: Mapping[str, Any],
    *,
    max_frame_hamming: int = TEMPORAL_FRAME_PAIR_MAX_HAMMING,
) -> dict[str, Any]:
    """Exact temporal alignment & Strong/Suspect verdict for two fingerprinted clips.

    Each clip dict must provide:
    - `clip_id`: str
    - `duration_sec`: float
    - `pts`: np.ndarray (N,)
    - `orig_hashes`: np.ndarray (N, 32) uint8
    - `mirror_hashes`: np.ndarray (N, 32) uint8
    """
    hmax = int(max_frame_hamming)
    # Shorter clip -> x axis; tie-break by lexicographical clip_id
    da = float(clip_a["duration_sec"])
    db = float(clip_b["duration_sec"])
    id_a = str(clip_a["clip_id"])
    id_b = str(clip_b["clip_id"])
    if (da, id_a) <= (db, id_b):
        short_c, long_c = clip_a, clip_b
    else:
        short_c, long_c = clip_b, clip_a

    pts_x = np.asarray(short_c["pts"], dtype=np.float64)
    pts_y = np.asarray(long_c["pts"], dtype=np.float64)
    orig_x = np.asarray(short_c["orig_hashes"], dtype=np.uint8).reshape(-1, 32)
    mir_x = np.asarray(short_c["mirror_hashes"], dtype=np.uint8).reshape(-1, 32)
    orig_y = np.asarray(long_c["orig_hashes"], dtype=np.uint8).reshape(-1, 32)
    d_short = float(short_c["duration_sec"])

    verdict_rank = {"NO_MATCH": 0, "SUSPECT": 1, "STRONG": 2}
    best_result: dict[str, Any] | None = None
    n_short_frames = int(len(pts_x))

    for direction_name, q_hashes in (("normal", orig_x), ("mirrored", mir_x)):
        # Exact unbeatable short-circuit: once normal achieves (STRONG, n_short_frames, total_hamming=0),
        # mirrored can NEVER strictly exceed (verdict_rank=2, n_short_frames, 0)!
        if (
            direction_name == "mirrored"
            and best_result is not None
            and best_result["verdict"] == "STRONG"
            and int(best_result["n_matches"]) >= n_short_frames
            and int(best_result["total_hamming"]) == 0
        ):
            break

        # If normal already achieved STRONG with m_best matches, mirrored can only beat it with >= m_best!
        min_floor = (
            int(best_result["n_matches"])
            if (direction_name == "mirrored" and best_result is not None and best_result["verdict"] == "STRONG")
            else 0
        )
        max_d_at_floor = (
            int(best_result["total_hamming"])
            if (
                direction_name == "mirrored"
                and best_result is not None
                and best_result["verdict"] == "STRONG"
                and int(best_result["n_matches"]) >= n_short_frames
            )
            else None
        )

        dmat = hamming_256_pairwise(q_hashes, orig_y)
        pi, pj = np.where(dmat <= hmax)
        pd = dmat[pi, pj] if pi.size > 0 else np.zeros((0,), dtype=np.int32)
        if pi.size < min_floor:
            continue
        aligned = _align_single_direction(
            pts_x,
            pts_y,
            pi.astype(np.int32),
            pj.astype(np.int32),
            pd.astype(np.int32),
            min_matches_floor=min_floor,
            max_hamming_at_floor=max_d_at_floor,
        )
        ev = _evaluate_alignment_rules(aligned["matches"], pts_x, pts_y, orig_x, orig_y, d_short)
        res = {
            "short_clip_id": str(short_c["clip_id"]),
            "long_clip_id": str(long_c["clip_id"]),
            "direction": direction_name,
            "slope": aligned["slope"],
            "offset": aligned["offset"],
            "time_reversed": aligned["time_reversed"],
            "total_hamming": aligned["total_hamming"],
            **ev,
        }
        if best_result is None:
            best_result = res
        else:
            cur_score = (verdict_rank[res["verdict"]], res["n_matches"], -res["total_hamming"])
            prev_score = (verdict_rank[best_result["verdict"]], best_result["n_matches"], -best_result["total_hamming"])
            if cur_score > prev_score:
                best_result = res

    assert best_result is not None
    return best_result


def _clip_crop90_view(clip: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "clip_id": str(clip["clip_id"]),
        "duration_sec": float(clip["duration_sec"]),
        "pts": clip["pts"],
        "orig_hashes": clip["crop90_orig_hashes"],
        "mirror_hashes": clip["crop90_mirror_hashes"],
    }


def verify_candidate_pair_dualscale_v21(
    clip_a: Mapping[str, Any],
    clip_b: Mapping[str, Any],
    *,
    try_primary: bool = True,
    try_aux_a_c90_to_b_full: bool = True,
    try_aux_a_full_to_b_c90: bool = True,
    aux_max_hamming: int = AUX_CROP90_MAX_HAMMING,
) -> dict[str, Any]:
    """Protocol v2.1 (`v2_1_pdqx`) fallback-only dual-scale temporal verification.

    1. Runs exact primary `(A_full, B_full)` temporal alignment (`max_frame_hamming=29`) if `try_primary`.
    2. ONLY IF primary was skipped OR returned `NO_MATCH`, evaluates bidirectional cross-scale
       `(A_crop90, B_full)` and `(A_full, B_crop90)` under strict `max_frame_hamming=19` with
       identical frozen Strong/Suspect rules.
    """
    verdict_rank = {"NO_MATCH": 0, "SUSPECT": 1, "STRONG": 2}
    best: dict[str, Any] | None = None

    if try_primary:
        prim = verify_candidate_pair_temporal(clip_a, clip_b, max_frame_hamming=TEMPORAL_FRAME_PAIR_MAX_HAMMING)
        prim["matched_view"] = "primary_full" if prim["verdict"] != "NO_MATCH" else None
        prim["aux_fallback_triggered"] = False
        if prim["verdict"] in {"STRONG", "SUSPECT"}:
            return prim
        best = prim

    has_a_c90 = clip_a.get("crop90_orig_hashes") is not None and clip_a.get("crop90_mirror_hashes") is not None
    has_b_c90 = clip_b.get("crop90_orig_hashes") is not None and clip_b.get("crop90_mirror_hashes") is not None

    aux_candidates: list[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
    if try_aux_a_c90_to_b_full and has_a_c90:
        aux_candidates.append(("aux_a_c90_b_full", _clip_crop90_view(clip_a), clip_b))
    if try_aux_a_full_to_b_c90 and has_b_c90:
        aux_candidates.append(("aux_a_full_b_c90", clip_a, _clip_crop90_view(clip_b)))

    aux_triggered = False
    for view_tag, va, vb in aux_candidates:
        aux_triggered = True
        cand = verify_candidate_pair_temporal(va, vb, max_frame_hamming=int(aux_max_hamming))
        cand["matched_view"] = view_tag if cand["verdict"] != "NO_MATCH" else None
        cand["aux_fallback_triggered"] = True
        if best is None:
            best = cand
        else:
            c_sc = (verdict_rank[cand["verdict"]], cand["n_matches"], -cand["total_hamming"])
            b_sc = (verdict_rank[best["verdict"]], best["n_matches"], -best["total_hamming"])
            if c_sc > b_sc:
                best = cand
        if best["verdict"] == "STRONG":
            break

    if best is None:
        best = verify_candidate_pair_temporal(clip_a, clip_b, max_frame_hamming=TEMPORAL_FRAME_PAIR_MAX_HAMMING)
        best["matched_view"] = "primary_full" if best["verdict"] != "NO_MATCH" else None
        best["aux_fallback_triggered"] = False
    elif aux_triggered:
        best["aux_fallback_triggered"] = True
    return best


# ---------------------------------------------------------------------------
# 4. Transitive Closure, Role Precedence & Quarantine Engine
# ---------------------------------------------------------------------------

class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


EVAL_ROLES = frozenset(
    {
        "msrvtt_val",
        "msrvtt_test",
        "internal_probe96",
        "internal_dev300",
        "internal_replication300",
        "msvd_eval",
    }
)
TRAIN_ROLES = frozenset({"msrvtt_train", "internal_train512"})
PROTECTED_ANCHOR_ROLES = EVAL_ROLES | TRAIN_ROLES


def run_pdq_isolation_closure(
    clips: Sequence[Mapping[str, Any]],
    *,
    orig_hashes: np.ndarray,
    mirror_hashes: np.ndarray,
    pts: np.ndarray,
    clip_offsets: np.ndarray,
    include_narrow_donor_index: bool = True,
    msvd_manifest_verified: bool = False,
    isolation_protocol: str = "v1_pdq256",
) -> dict[str, Any]:
    """Execute complete Codex exact + wide MIH + narrow MIH + temporal verification + transitive closure.

    Each clip entry in `clips` contains:
    - `clip_id`: str
    - `roles`: list[str] (e.g. `["donor"]`, `["msrvtt_train", "internal_train512"]`, `["msrvtt_test"]`, `["msvd_eval"]`)
    - `canonical_source_key`: str | None
    - `file_sha256`: str | None
    - `file_valid`: bool (default True if decode_status == "OK")
    - `fingerprint_status`: "OK" | "UNCHECKED"
    - `duration_sec`: float
    """
    n = len(clips)
    clip_ids = [str(c["clip_id"]) for c in clips]
    roles_list = [set(c.get("roles", ["donor"])) for c in clips]
    is_anchor = [bool(r & PROTECTED_ANCHOR_ROLES) for r in roles_list]
    is_donor = ["donor" in r for r in roles_list]
    is_fp_ok = [c.get("fingerprint_status") == "OK" and bool(c.get("file_valid", True)) for c in clips]

    # Build clip slices helper
    def _clip_view(idx: int) -> dict[str, Any]:
        s, e = int(clip_offsets[idx]), int(clip_offsets[idx + 1])
        return {
            "clip_id": clip_ids[idx],
            "duration_sec": float(clips[idx].get("duration_sec", 0.0)),
            "pts": pts[s:e],
            "orig_hashes": orig_hashes[s:e],
            "mirror_hashes": mirror_hashes[s:e],
        }

    uf = _UnionFind(n)
    exact_source_edges: list[dict[str, Any]] = []
    exact_sha_edges: list[dict[str, Any]] = []
    strong_nd_edges: list[dict[str, Any]] = []
    suspect_edges: list[dict[str, Any]] = []
    verified_pairs: dict[tuple[int, int], dict[str, Any]] = {}

    # 1. Exact equijoin: canonical_source_key
    by_src: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(clips):
        sk = c.get("canonical_source_key")
        if sk:
            by_src[str(sk)].append(i)
    for sk, idxs in by_src.items():
        if len(idxs) > 1:
            root = idxs[0]
            for other in idxs[1:]:
                uf.union(root, other)
                exact_source_edges.append({"a": clip_ids[root], "b": clip_ids[other], "reason": "same_canonical_source", "key": sk})

    # 2. Exact equijoin: valid file_sha256
    by_sha: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(clips):
        fsha = c.get("file_sha256")
        fvalid = bool(c.get("file_valid", c.get("decode_status") == "OK"))
        if fsha and fvalid:
            by_sha[str(fsha)].append(i)
    for fsha, idxs in by_sha.items():
        if len(idxs) > 1:
            root = idxs[0]
            for other in idxs[1:]:
                uf.union(root, other)
                exact_sha_edges.append({"a": clip_ids[root], "b": clip_ids[other], "reason": "exact_file_sha256", "sha256": fsha})

    # 3. Build Wide MIH index over ALL eligible (`OK`) clips' orig frames
    wide_frame_chunks: list[np.ndarray] = []
    wide_f2c_chunks: list[np.ndarray] = []
    for i in range(n):
        if not is_fp_ok[i]:
            continue
        s, e = int(clip_offsets[i]), int(clip_offsets[i + 1])
        if e > s:
            wide_frame_chunks.append(orig_hashes[s:e])
            wide_f2c_chunks.append(np.full(e - s, i, dtype=np.int32))
    wide_db = np.concatenate(wide_frame_chunks, axis=0) if wide_frame_chunks else np.zeros((0, 32), dtype=np.uint8)
    wide_f2c = np.concatenate(wide_f2c_chunks, axis=0) if wide_f2c_chunks else np.zeros((0,), dtype=np.int32)
    wide_index = build_wide_mih_index_for_protocol(wide_db, wide_f2c, isolation_protocol=isolation_protocol)

    # Helper to verify a candidate pair once
    def _verify_and_record(u: int, v: int, source_path: str) -> str:
        a, b = (u, v) if u < v else (v, u)
        if a == b:
            return "SAME"
        if (a, b) in verified_pairs:
            return verified_pairs[(a, b)]["verdict"]
        res = verify_candidate_pair_temporal(_clip_view(a), _clip_view(b))
        res["clip_a"] = clip_ids[a]
        res["clip_b"] = clip_ids[b]
        res["idx_a"] = a
        res["idx_b"] = b
        res["index_path"] = source_path
        verified_pairs[(a, b)] = res
        if res["verdict"] == "STRONG":
            uf.union(a, b)
            strong_nd_edges.append(res)
        elif res["verdict"] == "SUSPECT":
            suspect_edges.append(res)
        return res["verdict"]

    # 4. Narrow MIH index among all eligible donor clips (orig & mirror vs donor orig)
    narrow_candidates_checked = 0
    if include_narrow_donor_index:
        nar_frame_chunks: list[np.ndarray] = []
        nar_f2c_chunks: list[np.ndarray] = []
        donor_ok_indices = [i for i in range(n) if is_donor[i] and is_fp_ok[i]]
        for i in donor_ok_indices:
            s, e = int(clip_offsets[i]), int(clip_offsets[i + 1])
            if e > s:
                nar_frame_chunks.append(orig_hashes[s:e])
                nar_f2c_chunks.append(np.full(e - s, i, dtype=np.int32))
        nar_db = np.concatenate(nar_frame_chunks, axis=0) if nar_frame_chunks else np.zeros((0, 32), dtype=np.uint8)
        nar_f2c = np.concatenate(nar_f2c_chunks, axis=0) if nar_f2c_chunks else np.zeros((0,), dtype=np.int32)
        narrow_index = build_narrow_mih_index_for_protocol(nar_db, nar_f2c, isolation_protocol=isolation_protocol)

        for i in donor_ok_indices:
            s, e = int(clip_offsets[i]), int(clip_offsets[i + 1])
            if e <= s:
                continue
            cand_clips = narrow_index.query_clip_candidates(orig_hashes[s:e], mirror_hashes[s:e], exclude_clip_idx=i)
            for j in sorted(cand_clips):
                narrow_candidates_checked += 1
                _verify_and_record(i, j, "narrow_donor_mih")

    # 5. Iterative Wide-Path Closure Propagation from ALL protected anchors & suspect-linked donor components
    # Track which clip indices have already been wide-queried
    wide_queried: set[int] = set()
    # Track suspect adjacency between clip indices (never merged in UF!)
    suspect_adj: dict[int, set[int]] = defaultdict(set)
    for se in suspect_edges:
        suspect_adj[se["idx_a"]].add(se["idx_b"])
        suspect_adj[se["idx_b"]].add(se["idx_a"])

    # Helper: compute current protected strong roots and suspect-quarantined roots
    def _current_protected_and_suspect_frontier() -> list[int]:
        comp_members: dict[int, list[int]] = defaultdict(list)
        for idx in range(n):
            comp_members[uf.find(idx)].append(idx)

        protected_roots: set[int] = {uf.find(idx) for idx in range(n) if is_anchor[idx]}
        # BFS over suspect edges starting from protected components to propagate conservative quarantine
        quarantined_roots: set[int] = set(protected_roots)
        queue = list(protected_roots)
        while queue:
            r = queue.pop()
            for mem in comp_members[r]:
                for nb in suspect_adj.get(mem, ()):
                    nb_r = uf.find(nb)
                    if nb_r not in quarantined_roots:
                        quarantined_roots.add(nb_r)
                        queue.append(nb_r)

        frontier: list[int] = []
        for r in quarantined_roots:
            for mem in comp_members[r]:
                if is_fp_ok[mem] and mem not in wide_queried:
                    frontier.append(mem)
        return sorted(frontier)

    closure_rounds = 0
    wide_candidates_checked = 0
    while True:
        frontier = _current_protected_and_suspect_frontier()
        if not frontier:
            break
        closure_rounds += 1
        for i in frontier:
            wide_queried.add(i)
            s, e = int(clip_offsets[i]), int(clip_offsets[i + 1])
            if e <= s:
                continue
            cand_clips = wide_index.query_clip_candidates(orig_hashes[s:e], mirror_hashes[s:e], exclude_clip_idx=i)
            for j in sorted(cand_clips):
                wide_candidates_checked += 1
                v = _verify_and_record(i, j, f"wide_closure_round_{closure_rounds}")
                if v == "SUSPECT":
                    suspect_adj[i].add(j)
                    suspect_adj[j].add(i)

    # 6. Final Component Table, Role Unions, Quarantine Reasons & 5-State Semantics
    comp_members: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        comp_members[uf.find(idx)].append(idx)

    # Deterministic component ID = min clip_id in component
    root_to_comp_id: dict[int, str] = {
        r: f"comp::{min(clip_ids[m] for m in mems)}" for r, mems in comp_members.items()
    }
    comp_roles: dict[int, set[str]] = {
        r: set().union(*(roles_list[m] for m in mems)) for r, mems in comp_members.items()
    }

    # Protected roots & eval roots
    protected_roots = {r for r, rs in comp_roles.items() if bool(rs & PROTECTED_ANCHOR_ROLES)}
    eval_roots = {r for r, rs in comp_roles.items() if bool(rs & EVAL_ROLES)}

    # Suspect propagation from eval roots (prohibits train query/calibration) and from protected roots (quarantines donors)
    def _propagate_suspect_roots(seed_roots: set[int]) -> set[int]:
        visited = set(seed_roots)
        q = list(seed_roots)
        while q:
            r = q.pop()
            for mem in comp_members[r]:
                for nb in suspect_adj.get(mem, ()):
                    nb_r = uf.find(nb)
                    if nb_r not in visited:
                        visited.add(nb_r)
                        q.append(nb_r)
        return visited

    eval_suspect_reachable = _propagate_suspect_roots(eval_roots) - eval_roots
    protected_suspect_reachable = _propagate_suspect_roots(protected_roots) - protected_roots

    # Any component with a donor-donor suspect edge is also quarantined
    donor_suspect_roots: set[int] = set()
    for se in suspect_edges:
        ra, rb = uf.find(se["idx_a"]), uf.find(se["idx_b"])
        if ra not in protected_roots:
            donor_suspect_roots.add(ra)
        if rb not in protected_roots:
            donor_suspect_roots.add(rb)

    # Track strong ND membership for state naming
    strong_nd_nodes: set[int] = set()
    for e in strong_nd_edges:
        strong_nd_nodes.add(e["idx_a"])
        strong_nd_nodes.add(e["idx_b"])

    # Cross-eval overlaps (within same component or via suspect edge)
    cross_eval_overlaps: list[dict[str, Any]] = []
    for r, rs in comp_roles.items():
        ev_present = sorted(rs & EVAL_ROLES)
        if len(ev_present) > 1:
            cross_eval_overlaps.append(
                {
                    "component_id": root_to_comp_id[r],
                    "relation": "STRONG_COMPONENT",
                    "eval_roles": ev_present,
                    "member_clip_ids": [clip_ids[m] for m in comp_members[r]],
                }
            )
    for se in suspect_edges:
        ra, rb = uf.find(se["idx_a"]), uf.find(se["idx_b"])
        ev_a = comp_roles[ra] & EVAL_ROLES
        ev_b = comp_roles[rb] & EVAL_ROLES
        if ev_a and ev_b and (ev_a != ev_b or ra != rb):
            cross_eval_overlaps.append(
                {
                    "component_a": root_to_comp_id[ra],
                    "component_b": root_to_comp_id[rb],
                    "relation": "SUSPECT_EDGE",
                    "eval_roles_union": sorted(ev_a | ev_b),
                    "clip_a": se["clip_a"],
                    "clip_b": se["clip_b"],
                }
            )

    # Component-level health & donor eligibility
    comp_disqualify_reasons: dict[int, list[str]] = {}
    for r, mems in comp_members.items():
        reasons: list[str] = []
        if r in protected_roots:
            reasons.append("PROTECTED_ANCHOR_COMPONENT")
        if r in protected_suspect_reachable:
            reasons.append("SUSPECT_PROPAGATED_FROM_PROTECTED")
        if r in donor_suspect_roots:
            reasons.append("UNRESOLVED_SUSPECT_EDGE")
        if any(not clips[m].get("canonical_source_key") for m in mems):
            reasons.append("COMPONENT_HAS_UNKNOWN_SOURCE")
        if any(not is_fp_ok[m] for m in mems):
            reasons.append("COMPONENT_HAS_UNCHECKED_CLIP")
        comp_disqualify_reasons[r] = reasons

    # Per-clip status table
    clip_records: list[dict[str, Any]] = []
    state_counts: dict[str, int] = {s: 0 for s in FIVE_STATES}
    anchor_fp_ok = 0
    anchor_total = 0
    eligible_donor_clips = 0
    quarantined_donor_clips = 0

    for i, c in enumerate(clips):
        r = uf.find(i)
        mems = comp_members[r]
        reasons = list(comp_disqualify_reasons[r])
        has_unknown_src = not bool(c.get("canonical_source_key"))
        fp_ok = is_fp_ok[i]

        if is_anchor[i]:
            anchor_total += 1
            if fp_ok:
                anchor_fp_ok += 1

        # Determine 5-state classification
        if not fp_ok:
            state = "UNCHECKED"
        elif has_unknown_src:
            state = "UNKNOWN_SOURCE"
        elif r in protected_roots and is_donor[i]:
            # Donor merged into protected anchor component: same source vs near-dup
            same_src_with_anchor = any(
                is_anchor[m] and clips[m].get("canonical_source_key") == c.get("canonical_source_key")
                for m in mems
            )
            state = "KNOWN_SAME_SOURCE" if same_src_with_anchor else "KNOWN_NEAR_DUPLICATE"
        elif i in strong_nd_nodes and not is_donor[i]:
            state = "KNOWN_NEAR_DUPLICATE"
        else:
            state = "CHECKED_NO_MATCH"

        state_counts[state] += 1

        # Eval overrides train
        prohibited_train = (r in eval_roots) or (r in eval_suspect_reachable) or (not fp_ok) or has_unknown_src
        donor_eligible = bool(is_donor[i] and len(reasons) == 0)
        if is_donor[i]:
            if donor_eligible:
                eligible_donor_clips += 1
            else:
                quarantined_donor_clips += 1

        clip_records.append(
            {
                "clip_id": clip_ids[i],
                "roles": sorted(roles_list[i]),
                "component_id": root_to_comp_id[r],
                "component_roles_union": sorted(comp_roles[r]),
                "canonical_source_key": c.get("canonical_source_key"),
                "file_sha256": c.get("file_sha256"),
                "fingerprint_status": "OK" if fp_ok else "UNCHECKED",
                "state": state,
                "quarantine_reasons": reasons,
                "eligible_for_42a_chain": donor_eligible,
                "prohibited_for_pilot_query_or_calibration": bool(prohibited_train),
            }
        )

    # Components summary
    components_summary: list[dict[str, Any]] = []
    for r, mems in sorted(comp_members.items(), key=lambda kv: root_to_comp_id[kv[0]]):
        components_summary.append(
            {
                "component_id": root_to_comp_id[r],
                "n_members": len(mems),
                "member_clip_ids": sorted(clip_ids[m] for m in mems),
                "canonical_sources": sorted({str(clips[m]["canonical_source_key"]) for m in mems if clips[m].get("canonical_source_key")}),
                "roles_union": sorted(comp_roles[r]),
                "quarantine_reasons": comp_disqualify_reasons[r],
                "eligible_for_42a_chain": (
                    all(is_donor[m] for m in mems) and len(comp_disqualify_reasons[r]) == 0
                ),
            }
        )

    anchor_pass_rate = 1.0 if anchor_total == 0 else float(anchor_fp_ok) / float(anchor_total)
    closure_complete = True

    return {
        "schema_version": "uarcap_v42_pdq_isolation_closure_v1",
        "generated_at_utc": utc_now_iso(),
        "closure_exhausted": closure_complete,
        "closure_rounds": closure_rounds,
        "wide_candidates_checked": wide_candidates_checked,
        "narrow_candidates_checked": narrow_candidates_checked,
        "wide_index_memory_bytes": wide_index.memory_footprint_bytes(),
        "msvd_manifest_verified": bool(msvd_manifest_verified),
        "counts": {
            "total_clips": n,
            "anchor_total": anchor_total,
            "anchor_fp_ok": anchor_fp_ok,
            "anchor_fp_pass_rate": anchor_pass_rate,
            "eligible_donor_clips": eligible_donor_clips,
            "quarantined_donor_clips": quarantined_donor_clips,
            "n_components": len(components_summary),
            "n_exact_source_edges": len(exact_source_edges),
            "n_exact_sha_edges": len(exact_sha_edges),
            "n_strong_near_dup_edges": len(strong_nd_edges),
            "n_suspect_edges": len(suspect_edges),
            "n_cross_eval_overlaps": len(cross_eval_overlaps),
            "state_counts": state_counts,
        },
        "exact_source_edges": exact_source_edges,
        "exact_sha_edges": exact_sha_edges,
        "strong_near_dup_edges": strong_nd_edges,
        "suspect_edges": suspect_edges,
        "cross_eval_overlaps": cross_eval_overlaps,
        "components": components_summary,
        "clips": clip_records,
    }


# ---------------------------------------------------------------------------
# 5. 42-A Component-Atomic Nested Chain After Full Closure Freeze
# ---------------------------------------------------------------------------

def _hash_42a(canonical_source_key: str) -> str:
    return hashlib.sha256(f"42-A|{canonical_source_key}".encode("utf-8")).hexdigest()


def build_42a_closure_chain(
    closure_result: Mapping[str, Any],
    *,
    target_small: int = 100_000,
    target_large: int = 500_000,
    clip_to_row_idx: Mapping[str, int] | None = None,
    clip_to_caption: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build strict 100K -> 500K component-atomic nested chain per Codex `chain` rules.

    - Only eligible donor strong components after full closure freeze.
    - Multi-source strong components ordered by earliest `SHA256('42-A|' + canonical_source_key)`
      among members and admitted atomically once (no re-seeding; large components may appear earlier).
    - Exact byte-identical files (`file_sha256`) deduplicated to smallest `clip_id`,
      retaining all source links.
    - First complete prefix reaching `>= target_small` and `>= target_large` distinct compliant clip_ids.
    - Reports overshoot, independent files, source components, distinct texts, and strict nesting audit.
    """
    clip_map = {c["clip_id"]: c for c in closure_result["clips"]}
    eligible_comps = [c for c in closure_result["components"] if c["eligible_for_42a_chain"]]

    # Prepare atomic component entries with byte-identical deduplication
    comp_entries: list[dict[str, Any]] = []
    for comp in eligible_comps:
        srcs = comp["canonical_sources"]
        if not srcs:
            continue
        sort_hash = min(_hash_42a(s) for s in srcs)
        mems = sorted(comp["member_clip_ids"])
        # Byte-identical dedup within component: keep smallest clip_id per file_sha256, preserve all source links
        by_sha: dict[str, list[str]] = defaultdict(list)
        dedup_clips: list[str] = []
        preserved_links: list[dict[str, Any]] = []
        for cid in mems:
            rec = clip_map[cid]
            fsha = rec.get("file_sha256")
            if fsha:
                by_sha[str(fsha)].append(cid)
            else:
                dedup_clips.append(cid)
        for fsha, cids in sorted(by_sha.items()):
            cids_sorted = sorted(cids)
            keeper = cids_sorted[0]
            dedup_clips.append(keeper)
            if len(cids_sorted) > 1:
                preserved_links.append(
                    {
                        "kept_clip_id": keeper,
                        "deduped_clip_ids": cids_sorted[1:],
                        "file_sha256": fsha,
                        "preserved_sources": sorted({clip_map[x]["canonical_source_key"] for x in cids_sorted}),
                    }
                )
        dedup_clips = sorted(set(dedup_clips))
        comp_entries.append(
            {
                "component_id": comp["component_id"],
                "earliest_42a_hash": sort_hash,
                "canonical_sources": srcs,
                "kept_clip_ids": dedup_clips,
                "raw_member_count": len(mems),
                "byte_dedup_removed": len(mems) - len(dedup_clips),
                "preserved_byte_dup_links": preserved_links,
            }
        )

    # Sort ascending by earliest 42-A hash, tie-break by component_id
    comp_entries.sort(key=lambda e: (e["earliest_42a_hash"], e["component_id"]))

    # Cumulative prefix admission
    cum_clips: list[str] = []
    cum_comps: list[str] = []
    small_prefix_end: int | None = None
    large_prefix_end: int | None = None

    for idx, ce in enumerate(comp_entries):
        cum_clips.extend(ce["kept_clip_ids"])
        cum_comps.append(ce["component_id"])
        if small_prefix_end is None and len(cum_clips) >= target_small:
            small_prefix_end = idx + 1
        if large_prefix_end is None and len(cum_clips) >= target_large:
            large_prefix_end = idx + 1

    feasible = (small_prefix_end is not None) and (large_prefix_end is not None)

    def _summarize_prefix(prefix_end: int | None, target: int) -> dict[str, Any]:
        if prefix_end is None:
            return {
                "target": target,
                "reached": False,
                "n_components": len(comp_entries),
                "n_compliant_clips": len(cum_clips),
                "overshoot": len(cum_clips) - target,
                "clip_ids": list(cum_clips),
                "component_ids": list(cum_comps),
            }
        chosen = comp_entries[:prefix_end]
        cids = [cid for e in chosen for cid in e["kept_clip_ids"]]
        comp_ids = [e["component_id"] for e in chosen]
        distinct_files = len({clip_map[cid].get("file_sha256") for cid in cids if clip_map[cid].get("file_sha256")})
        distinct_sources = len({s for e in chosen for s in e["canonical_sources"]})
        row_indices = [int(clip_to_row_idx[cid]) for cid in cids if clip_to_row_idx and cid in clip_to_row_idx]
        distinct_texts = (
            len({clip_to_caption[cid].strip().lower() for cid in cids if clip_to_caption and cid in clip_to_caption})
            if clip_to_caption is not None
            else None
        )
        return {
            "target": target,
            "reached": True,
            "n_components": len(comp_ids),
            "n_compliant_clips": len(cids),
            "overshoot": len(cids) - target,
            "n_independent_files": distinct_files,
            "n_distinct_canonical_sources": distinct_sources,
            "n_distinct_texts": distinct_texts,
            "n_byte_dedup_removed": sum(e["byte_dedup_removed"] for e in chosen),
            "clip_ids": cids,
            "component_ids": comp_ids,
            "row_indices": row_indices if clip_to_row_idx is not None else None,
        }

    small_summary = _summarize_prefix(small_prefix_end, target_small)
    large_summary = _summarize_prefix(large_prefix_end, target_large)

    small_set = set(small_summary["clip_ids"])
    large_set = set(large_summary["clip_ids"])
    strict_nested_clips = small_set.issubset(large_set)
    strict_nested_comps = set(small_summary["component_ids"]).issubset(set(large_summary["component_ids"]))

    return {
        "schema_version": "uarcap_v42_42a_closure_chain_v1",
        "generated_at_utc": utc_now_iso(),
        "ordering_note": "Multi-source strong components are ordered by earliest SHA256('42-A|'+canonical_source_key) and admitted atomically once; larger multi-source components may therefore appear earlier than under single-source ordering.",
        "feasible": feasible,
        "total_eligible_components": len(comp_entries),
        "total_eligible_dedup_clips": len(cum_clips),
        "strict_nesting_verified": bool(strict_nested_clips and strict_nested_comps),
        "small": small_summary,
        "large": large_summary,
        "chain_digest": sha256_json(
            {
                "small_clip_ids": small_summary["clip_ids"],
                "large_clip_ids": large_summary["clip_ids"],
            }
        ),
    }
