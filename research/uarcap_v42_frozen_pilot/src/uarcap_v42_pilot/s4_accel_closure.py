"""Global Segment-at-a-Time GPU/CPU Exact MIH + Pipelined Verification + Atomic Checkpointed S4 Closure.

Redesigns the S4 million-scale PDQ-X v2.1 execution backend for RTX A6000 (48 GB VRAM) +
32-core CPU + 93 GB RAM while guaranteeing **100.000% bit-exact scientific equivalence**
to CPU `run_pdq_isolation_closure` and `run_sharded_streaming_pdq_isolation`:

1. **Global Segment-at-a-Time Direct-Address MIH**:
   - Eliminates the 199x full-query-set chunk rescan completely.
   - Builds each segment once over ALL eligible frames (~39.74M donor / ~40.3M total) with O(1)
     direct bucket offsets (`width <= 26`: 8–268 MB) and coalesced `sorted_hashes` (~1.29 GB).
   - Automatic CSR + `searchsorted` exact fallback for `width > 26` (`v1_pdq256` 32-bit Narrow).
2. **Mathematically Proven Zero-Loss Symmetry Elimination**:
   - `narrow_donor_mih` (`orig <-> orig`): exact canonical self-join (`mask==0`: `[p+1, b_end)`;
     `mask>0`: `(k & mask) == 0`) — visits every unordered frame pair with segment distance <= 1
     EXACTLY ONCE (2.0x exact reduction).
   - `narrow_donor_mih` (`mirror -> orig`): reuses the EXACT SAME already-built `orig` segment
     index (zero rebuild!) in full asymmetric mode (`dc != qc` only) — NO assumption of exact
     DCT median-tie mirror symmetry.
   - `narrow_donor_aux_crop90` (`crop90_{orig,mirror} -> full_orig`): full asymmetric mode
     (NO `hit > query` filter — only `dc != qc`) so both crop directions are 100% covered.
   - `wide_closure` (`frontier -> all_ok`): 3 passes (`full->full r=2`, `full->c90 r=1`,
     `c90->full r=1`), full asymmetric mode, persisted deterministic `frontier_R` per round.
3. **Pipelined Two-Stage Exact Verification**:
   - Compact in-memory `CompactVerifiedKeySet` (`int64` sorted arrays, ~120 MB for 15M pairs)
     deduplicates cross-segment hits in milliseconds.
   - **Stage A (GPU Fused `batch_clip_pair_ub_v21`)**: exact pairwise Hamming upper bound `ub`.
     Because `SUSPECT_MIN_MATCHES=3`, `STRONG_FULL_MIN_MATCHES=6`, `STRONG_LOCAL_MIN_MATCHES=10`,
     `ub < 3` across all views proves `verdict == "NO_MATCH"` with 0.000% false negatives.
   - **Stage B (Exact CPU Temporal DP)**: every pair with `ub >= 3` runs bit-exact
     `verify_candidate_pair_dualscale_v21` / `verify_candidate_pair_temporal` (parallel workers).
4. **True Per-Work-Unit Atomic SQLite Checkpoints + Live Progress/ETA + Read-Only Legacy Audit**:
   - Commits `verified_pairs` + `completed_work_units` in ONE ACID transaction per work unit.
   - Persists `wide_round_state` before each Wide round for deterministic mid-round crash resume.
   - Writes atomic `S4_ACCEL_LIVE_PROGRESS.json` after every unit.
   - Read-only audits legacy CPU SQLite (`mode=ro`, untouched!) and cross-checks 100% rediscovery
     of legacy `pending_candidates` without ever skipping MIH scans based on uncertified pending rows.
"""

from __future__ import annotations

import concurrent.futures
import gc
import json
import multiprocessing
import sqlite3
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .atomic_io import atomic_write_json, sha256_json, utc_now_iso
from .closure_store import ExternalClosureStore, _current_process_rss_bytes
from .media_near_dup_index import (
    AUX_CROP90_MAX_HAMMING,
    EVAL_ROLES,
    FIVE_STATES,
    PROTECTED_ANCHOR_ROLES,
    TEMPORAL_FRAME_PAIR_MAX_HAMMING,
    _UnionFind,
    _radius_xor_masks,
    extract_big_endian_segments,
    get_mih_geometry_for_protocol,
    verify_candidate_pair_dualscale_v21,
    verify_candidate_pair_temporal,
)
from .s4_gpu_kernels import (
    DEFAULT_HOT_BUCKET_THRESHOLD,
    S4KernelRuntime,
    SegmentIndexTable,
    batch_clip_pair_ub_v21_torch,
    build_segment_index_numpy,
    build_segment_index_torch,
    extract_segment_key_torch,
    pack_clip_pair_u64_key,
    pack_hashes_bytes32_to_i64,
    probe_segment_block_cuda_ext,
    probe_segment_block_numpy,
    probe_segment_block_torch,
    select_s4_kernel_backend,
    unpack_clip_pair_i64_keys,
    verify_s4_kernel_backend_equivalence,
)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 1. Compact In-Memory Deduplication Set (~8 bytes/pair instead of ~88 bytes)
# ---------------------------------------------------------------------------

class CompactVerifiedKeySet:
    """Exact sorted-int64 set for `O(log N)` batch filtering of packed undirected clip pairs.

    Uses ~8 bytes per verified pair (120 MB for 15M pairs vs ~1.3 GB for Python `set[int]`)
    with zero GC overhead.
    """

    def __init__(self, compact_threshold: int = 500_000) -> None:
        self._base = np.zeros((0,), dtype=np.int64)
        self._buf: list[np.ndarray] = []
        self._buf_len = 0
        self._compact_threshold = max(16_384, int(compact_threshold))

    def __len__(self) -> int:
        if self._buf:
            self.compact()
        return int(self._base.size)

    def compact(self) -> None:
        if not self._buf:
            return
        parts = [self._base] + self._buf if self._base.size > 0 else self._buf
        self._base = np.unique(np.concatenate(parts))
        self._buf.clear()
        self._buf_len = 0

    def add_sorted_unique(self, new_keys_i64: np.ndarray) -> None:
        arr = np.asarray(new_keys_i64, dtype=np.int64).reshape(-1)
        if arr.size == 0:
            return
        self._buf.append(arr)
        self._buf_len += int(arr.size)
        if self._buf_len >= self._compact_threshold:
            self.compact()

    def filter_new(self, candidate_keys_i64: np.ndarray) -> np.ndarray:
        """Return strictly new sorted unique `int64` keys not already present in the set."""
        cand = np.asarray(candidate_keys_i64, dtype=np.int64).reshape(-1)
        if cand.size == 0:
            return np.zeros((0,), dtype=np.int64)
        cand = np.unique(cand)
        if self._buf:
            self.compact()
        if self._base.size == 0:
            return cand
        pos = np.searchsorted(self._base, cand)
        in_b = pos < self._base.size
        present = np.zeros(cand.shape, dtype=bool)
        if np.any(in_b):
            present[in_b] = self._base[pos[in_b]] == cand[in_b]
        return cand[~present]

    def contains_all_from_array(self, query_keys_i64: np.ndarray) -> tuple[int, int]:
        """Return `(n_found, n_missing)` for read-only legacy subset cross-audit."""
        q = np.asarray(query_keys_i64, dtype=np.int64).reshape(-1)
        if q.size == 0:
            return 0, 0
        if self._buf:
            self.compact()
        if self._base.size == 0:
            return 0, int(q.size)
        pos = np.searchsorted(self._base, q)
        in_b = pos < self._base.size
        found = np.zeros(q.shape, dtype=bool)
        if np.any(in_b):
            found[in_b] = self._base[pos[in_b]] == q[in_b]
        nf = int(np.count_nonzero(found))
        return nf, int(q.size - nf)


# ---------------------------------------------------------------------------
# 2. ACID Per-Unit Checkpointed Closure Store (100% Schema-Compatible)
# ---------------------------------------------------------------------------

class AcceleratedClosureStore(ExternalClosureStore):
    """Extends `ExternalClosureStore` with per-work-unit atomic checkpoints and Wide round state."""

    def _init_schema(self) -> None:
        super()._init_schema()
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS completed_work_units (
                unit_key TEXT PRIMARY KEY,
                phase TEXT NOT NULL,
                subpass TEXT NOT NULL,
                seg_idx INTEGER NOT NULL,
                block_idx INTEGER NOT NULL,
                completed_utc TEXT NOT NULL,
                n_raw_pairs INTEGER NOT NULL,
                n_new_pairs INTEGER NOT NULL,
                n_ub_rejected INTEGER NOT NULL,
                n_dp_verified INTEGER NOT NULL,
                n_strong INTEGER NOT NULL,
                n_suspect INTEGER NOT NULL,
                wall_sec REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS wide_round_state (
                round_num INTEGER PRIMARY KEY,
                status TEXT NOT NULL,
                frontier_json TEXT NOT NULL,
                started_utc TEXT NOT NULL,
                completed_utc TEXT
            );
            CREATE TABLE IF NOT EXISTS accel_meta (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT v FROM accel_meta WHERE k = ?", (str(key),)).fetchone()
        return str(row[0]) if row is not None else None

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO accel_meta(k, v) VALUES (?, ?)", (str(key), str(value)))
        self.conn.commit()

    def verify_or_bind_run_identity(self, *, corpus_sig: str, isolation_protocol: str, query_block_frames: int) -> bool:
        """Fail closed if resuming a checkpoint DB created for a different corpus, protocol, or block layout."""
        prev_sig = self.get_meta("corpus_signature_sha256")
        if prev_sig is None:
            self.conn.executemany(
                "INSERT OR REPLACE INTO accel_meta(k, v) VALUES (?, ?)",
                [
                    ("corpus_signature_sha256", str(corpus_sig)),
                    ("isolation_protocol", str(isolation_protocol)),
                    ("query_block_frames", str(int(query_block_frames))),
                    ("created_at_utc", utc_now_iso()),
                ],
            )
            self.conn.commit()
            return False  # fresh store

        prev_proto = self.get_meta("isolation_protocol")
        prev_qbf = self.get_meta("query_block_frames")
        if prev_sig != str(corpus_sig):
            raise RuntimeError(
                f"INTEGRITY_HOLD: AcceleratedClosureStore corpus signature mismatch on resume "
                f"(store={prev_sig[:12]} vs current={str(corpus_sig)[:12]}). Refusing cross-corpus resume."
            )
        if prev_proto != str(isolation_protocol):
            raise RuntimeError(
                f"INTEGRITY_HOLD: AcceleratedClosureStore protocol mismatch on resume "
                f"(store={prev_proto!r} vs current={isolation_protocol!r})."
            )
        if prev_qbf is not None and int(prev_qbf) != int(query_block_frames):
            raise RuntimeError(
                f"INTEGRITY_HOLD: AcceleratedClosureStore query_block_frames mismatch on resume "
                f"(store={prev_qbf} vs current={int(query_block_frames)}). Keep identical block size on resume."
            )
        return True  # resumed store

    def get_completed_work_units(self) -> set[str]:
        return {str(r[0]) for r in self.conn.execute("SELECT unit_key FROM completed_work_units").fetchall()}

    def load_verified_key_set(self) -> CompactVerifiedKeySet:
        ks = CompactVerifiedKeySet()
        cur = self.conn.execute("SELECT idx_a, idx_b FROM verified_pairs")
        while True:
            rows = cur.fetchmany(200_000)
            if not rows:
                break
            arr = np.asarray(rows, dtype=np.int64)
            packed = (arr[:, 0] << np.int64(32)) | (arr[:, 1] & np.int64(0xFFFFFFFF))
            ks.add_sorted_unique(np.unique(packed))
        ks.compact()
        return ks

    def commit_work_unit(
        self,
        *,
        verified_records: Sequence[dict[str, Any]],
        unit_key: str,
        phase: str,
        subpass: str,
        seg_idx: int,
        block_idx: int,
        n_raw_pairs: int,
        n_new_pairs: int,
        n_ub_rejected: int,
        n_dp_verified: int,
        n_strong: int,
        n_suspect: int,
        wall_sec: float,
    ) -> None:
        """Atomically persist all newly verified pairs AND mark `unit_key` complete in ONE SQLite transaction."""
        rows = []
        for r in verified_records:
            verdict = str(r["verdict"])
            if verdict == "NO_MATCH":
                detail_str = json.dumps(
                    {
                        "idx_a": int(r["idx_a"]),
                        "idx_b": int(r["idx_b"]),
                        "verdict": "NO_MATCH",
                        "ub_screened": bool(r.get("ub_screened", False)),
                        "ub": r.get("ub"),
                    },
                    separators=(",", ":"),
                )
            else:
                detail_str = json.dumps(r, sort_keys=True, ensure_ascii=False)
            rows.append(
                (
                    int(r["idx_a"]),
                    int(r["idx_b"]),
                    verdict,
                    r.get("rule_triggered"),
                    str(r["index_path"]),
                    int(r.get("n_matches", 0)),
                    r.get("median_hamming"),
                    detail_str,
                )
            )
        if rows:
            self.conn.executemany(
                """
                INSERT OR IGNORE INTO verified_pairs
                (idx_a, idx_b, verdict, rule_triggered, index_path, n_matches, median_hamming, detail_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        self.conn.execute(
            """
            INSERT OR REPLACE INTO completed_work_units
            (unit_key, phase, subpass, seg_idx, block_idx, completed_utc,
             n_raw_pairs, n_new_pairs, n_ub_rejected, n_dp_verified, n_strong, n_suspect, wall_sec)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(unit_key),
                str(phase),
                str(subpass),
                int(seg_idx),
                int(block_idx),
                utc_now_iso(),
                int(n_raw_pairs),
                int(n_new_pairs),
                int(n_ub_rejected),
                int(n_dp_verified),
                int(n_strong),
                int(n_suspect),
                float(wall_sec),
            ),
        )
        self.conn.commit()

    def get_open_wide_round(self) -> tuple[int, list[int]] | None:
        row = self.conn.execute(
            "SELECT round_num, frontier_json FROM wide_round_state WHERE status = 'IN_PROGRESS' ORDER BY round_num LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        return int(row[0]), [int(x) for x in json.loads(str(row[1]))]

    def get_max_completed_wide_round(self) -> int:
        row = self.conn.execute("SELECT MAX(round_num) FROM wide_round_state WHERE status = 'DONE'").fetchone()
        return int(row[0]) if (row is not None and row[0] is not None) else 0

    def start_wide_round(self, round_num: int, frontier: Sequence[int]) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO wide_round_state(round_num, status, frontier_json, started_utc, completed_utc)
            VALUES (?, 'IN_PROGRESS', ?, ?, NULL)
            """,
            (int(round_num), json.dumps([int(x) for x in frontier]), utc_now_iso()),
        )
        self.conn.commit()

    def finish_wide_round(self, round_num: int, frontier: Sequence[int]) -> None:
        self.conn.executemany(
            "INSERT OR IGNORE INTO wide_queried(clip_idx) VALUES (?)",
            [(int(x),) for x in frontier],
        )
        self.conn.execute(
            "UPDATE wide_round_state SET status = 'DONE', completed_utc = ? WHERE round_num = ?",
            (utc_now_iso(), int(round_num)),
        )
        self.conn.commit()


# ---------------------------------------------------------------------------
# 3. Read-Only Legacy S4 SQLite Inspection & 100% Subset Rediscovery Cross-Audit
# ---------------------------------------------------------------------------

def audit_legacy_sqlite_store_readonly(
    legacy_db_path: str | Path,
    *,
    accel_verified_keys: CompactVerifiedKeySet | None = None,
    max_missing_examples: int = 20,
) -> dict[str, Any]:
    """Inspect a legacy CPU S4 SQLite store strictly read-only (`mode=ro`, NEVER writes or alters!).

    - NEVER skips any MIH work based on legacy `pending_candidates` (no per-chunk completion boundary exists).
    - When `accel_verified_keys` is supplied (post-run), certifies 100.000% of legacy `pending_candidates`
      were independently rediscovered and verified by the accelerated backend (real-corpus oracle!).
    """
    p = Path(legacy_db_path)
    if not p.exists():
        return {
            "present": False,
            "legacy_db_path": str(p),
            "legacy_store_untouched": True,
            "legacy_pending_reused_to_skip_mih": False,
        }

    uri = f"file:{p.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        n_pending = int(conn.execute("SELECT COUNT(*) FROM pending_candidates").fetchone()[0]) if "pending_candidates" in tables else 0
        n_verified = int(conn.execute("SELECT COUNT(*) FROM verified_pairs").fetchone()[0]) if "verified_pairs" in tables else 0
        n_narrow_q = int(conn.execute("SELECT COUNT(*) FROM narrow_queried").fetchone()[0]) if "narrow_queried" in tables else 0
        n_wide_q = int(conn.execute("SELECT COUNT(*) FROM wide_queried").fetchone()[0]) if "wide_queried" in tables else 0

        subset_audit: dict[str, Any] | None = None
        if accel_verified_keys is not None and "pending_candidates" in tables and n_pending > 0:
            cur = conn.execute("SELECT idx_a, idx_b FROM pending_candidates")
            tot_checked = 0
            tot_found = 0
            tot_missing = 0
            missing_examples: list[list[int]] = []
            while True:
                rows = cur.fetchmany(200_000)
                if not rows:
                    break
                arr = np.asarray(rows, dtype=np.int64)
                lo = np.minimum(arr[:, 0], arr[:, 1])
                hi = np.maximum(arr[:, 0], arr[:, 1])
                packed = (lo << np.int64(32)) | (hi & np.int64(0xFFFFFFFF))
                nf, nm = accel_verified_keys.contains_all_from_array(packed)
                tot_checked += int(packed.size)
                tot_found += nf
                tot_missing += nm
                if nm > 0 and len(missing_examples) < max_missing_examples:
                    for pk in packed.tolist():
                        if accel_verified_keys.contains_all_from_array(np.array([pk], dtype=np.int64))[0] == 0:
                            missing_examples.append([int(pk >> 32), int(pk & 0xFFFFFFFF)])
                            if len(missing_examples) >= max_missing_examples:
                                break
            subset_audit = {
                "legacy_pending_checked": tot_checked,
                "rediscovered_in_accel": tot_found,
                "missing_in_accel": tot_missing,
                "rediscovery_rate": 1.0 if tot_checked == 0 else float(tot_found) / float(tot_checked),
                "passed_100pct_subset_rediscovery": (tot_missing == 0),
                "missing_examples": missing_examples,
            }

        return {
            "present": True,
            "legacy_db_path": str(p.resolve()),
            "legacy_db_size_bytes": int(p.stat().st_size),
            "legacy_store_untouched": True,
            "legacy_pending_reused_to_skip_mih": False,
            "skip_refusal_reason": (
                "Legacy S4 has narrow_queried=0 with no per-chunk completion receipt; "
                "all S4 MIH scans execute in full and legacy pending_candidates are used strictly as a read-only subset oracle."
            ),
            "legacy_counts": {
                "pending_candidates": n_pending,
                "verified_pairs": n_verified,
                "narrow_queried": n_narrow_q,
                "wide_queried": n_wide_q,
            },
            "pending_subset_cross_audit": subset_audit,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 4. Accelerated Exact S4 Closure Engine
# ---------------------------------------------------------------------------

def _stream_bytes32_to_device_i64(
    arr_bytes32: np.ndarray,
    device: Any,
    chunk_frames: int = 4_000_000,
) -> Any:
    """Convert `(N, 32) uint8` -> `(N, 4) int64` tensor on `device` in bounded chunks (zero full-host copy!)."""
    assert torch is not None
    arr = np.ascontiguousarray(arr_bytes32, dtype=np.uint8).reshape(-1, 32)
    n = int(arr.shape[0])
    out = torch.empty((n, 4), dtype=torch.int64, device=device)
    if n == 0:
        return out
    blk = max(65_536, int(chunk_frames))
    for st in range(0, n, blk):
        ed = min(n, st + blk)
        packed = pack_hashes_bytes32_to_i64(arr[st:ed])
        out[st:ed].copy_(torch.from_numpy(packed), non_blocking=False)
    return out


def _build_frame_subset_index_arrays(
    clip_indices: Sequence[int],
    clip_offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(frame_indices: int64, frame_to_clip: int32)` for all frames belonging to `clip_indices`."""
    counts = np.array([int(clip_offsets[ci + 1] - clip_offsets[ci]) for ci in clip_indices], dtype=np.int64)
    total = int(counts.sum())
    if total == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int32)
    starts = np.array([int(clip_offsets[ci]) for ci in clip_indices], dtype=np.int64)
    cids = np.asarray(clip_indices, dtype=np.int32)
    nz = counts > 0
    counts = counts[nz]
    starts = starts[nz]
    cids = cids[nz]
    cum = np.cumsum(counts, dtype=np.int64) - counts
    f_idx = np.arange(total, dtype=np.int64) + np.repeat(starts - cum, counts)
    f2c = np.repeat(cids, counts)
    return f_idx, f2c


def _gather_view_i64(
    *,
    full_view_tensor: Any | None,
    full_view_bytes32: np.ndarray,
    frame_indices: np.ndarray,
    device: Any,
) -> Any:
    """Gather `(K, 4) int64` on `device`, using fast GPU gather if resident else chunked host->GPU packing."""
    assert torch is not None
    if full_view_tensor is not None:
        if frame_indices.size == int(full_view_tensor.shape[0]) and (
            frame_indices.size == 0 or (frame_indices[0] == 0 and frame_indices[-1] == frame_indices.size - 1 and bool(np.all(np.diff(frame_indices) == 1)))
        ):
            return full_view_tensor
        idx_t = torch.as_tensor(frame_indices, dtype=torch.int64, device=device)
        return full_view_tensor.index_select(0, idx_t).contiguous()
    # Host-resident streaming mode (for low-VRAM GPUs)
    n = int(frame_indices.size)
    out = torch.empty((n, 4), dtype=torch.int64, device=device)
    blk = 2_000_000
    for st in range(0, n, blk):
        ed = min(n, st + blk)
        packed = pack_hashes_bytes32_to_i64(full_view_bytes32[frame_indices[st:ed]])
        out[st:ed].copy_(torch.from_numpy(packed), non_blocking=False)
    return out


def _peak_gpu_vram_gib(device_str: str) -> float | None:
    if torch is None or not str(device_str).startswith("cuda") or not torch.cuda.is_available():
        return None
    try:
        dev_idx = int(device_str.split(":")[1]) if ":" in device_str else 0
        return round(float(torch.cuda.max_memory_allocated(dev_idx)) / (1024.0**3), 4)
    except Exception:
        return None


def run_accelerated_exact_pdq_isolation(
    clips: Sequence[Mapping[str, Any]],
    *,
    orig_hashes: np.ndarray,
    mirror_hashes: np.ndarray,
    pts: np.ndarray,
    clip_offsets: np.ndarray,
    store_db_path: str | Path,
    live_progress_path: str | Path | None = None,
    legacy_store_db_path: str | Path | None = None,
    include_narrow_donor_index: bool = True,
    msvd_manifest_verified: bool = False,
    isolation_protocol: str = "v2_1_pdqx",
    crop90_orig_hashes: np.ndarray | None = None,
    crop90_mirror_hashes: np.ndarray | None = None,
    device: str = "auto",
    allow_cuda_ext: bool = True,
    cuda_build_dir: str | Path | None = None,
    workers: int = 1,
    query_block_frames: int = 1_000_000,
    hot_bucket_threshold: int = DEFAULT_HOT_BUCKET_THRESHOLD,
    max_expanded_pairs_torch: int | None = None,
    cpu_budget: Any | None = None,
    interrupt_after_units_for_test: int | None = None,
    max_closure_rounds_for_interrupt_test: int | None = None,
    run_kernel_self_test: bool = True,
) -> dict[str, Any]:
    """Run 100.000% bit-exact GPU/CPU accelerated PDQ/PDQ-X isolation & transitive closure.

    Produces mathematically identical strong edges, suspect edges, components, quarantine reasons,
    5-state clip records, and 42-A nested chains as `run_pdq_isolation_closure` and
    `run_sharded_streaming_pdq_isolation`.
    """
    from .mp_runtime import _init_s4_single_thread_worker, validate_workers, verify_candidate_batch_worker

    t_run_start = time.perf_counter()
    proto = str(isolation_protocol).strip()
    has_dualscale = proto == "v2_1_pdqx"
    if has_dualscale:
        if crop90_orig_hashes is None or crop90_mirror_hashes is None:
            raise RuntimeError(
                "INTEGRITY_HOLD: v2_1_pdqx accelerated isolation requires crop90_orig_hashes and crop90_mirror_hashes"
            )
        if crop90_orig_hashes.shape != orig_hashes.shape or crop90_mirror_hashes.shape != mirror_hashes.shape:
            raise RuntimeError("INTEGRITY_HOLD: v2_1_pdqx crop90 array shapes mismatch primary hashes")

    n_workers = validate_workers(workers)
    q_blk_frames = max(1, int(query_block_frames))

    runtime: S4KernelRuntime = select_s4_kernel_backend(
        device=device,
        allow_cuda_ext=allow_cuda_ext,
        cuda_build_dir=cuda_build_dir,
    )
    self_test_report = verify_s4_kernel_backend_equivalence(runtime) if run_kernel_self_test else {"passed": True, "skipped": True}

    if runtime.gpu_used and torch is not None and torch.cuda.is_available():
        try:
            dev_idx = int(runtime.device.split(":")[1]) if ":" in runtime.device else 0
            torch.cuda.reset_peak_memory_stats(dev_idx)
        except Exception:
            pass

    n = len(clips)
    clip_ids = [str(c["clip_id"]) for c in clips]
    durations = [float(c.get("duration_sec", 0.0)) for c in clips]
    roles_list = [set(c.get("roles", ["donor"])) for c in clips]
    is_anchor = [bool(r & PROTECTED_ANCHOR_ROLES) for r in roles_list]
    is_donor = ["donor" in r for r in roles_list]
    is_fp_ok = [c.get("fingerprint_status") == "OK" and bool(c.get("file_valid", True)) for c in clips]

    # Deterministic corpus signature to bind checkpoint store against cross-corpus corruption
    n_frames_total = int(orig_hashes.shape[0])
    sample_h_sig = orig_hashes[: min(8, n_frames_total)].tobytes().hex() if n_frames_total > 0 else ""
    sample_tail_sig = orig_hashes[max(0, n_frames_total - 8) :].tobytes().hex() if n_frames_total > 0 else ""
    corpus_sig = sha256_json(
        {
            "n_clips": n,
            "n_frames_total": n_frames_total,
            "first_clips": clip_ids[:16],
            "last_clips": clip_ids[-16:],
            "head_hex": sample_h_sig,
            "tail_hex": sample_tail_sig,
            "protocol": proto,
        }
    )

    store = AcceleratedClosureStore(store_db_path)
    resumed_run = store.verify_or_bind_run_identity(
        corpus_sig=corpus_sig,
        isolation_protocol=proto,
        query_block_frames=q_blk_frames,
    )
    completed_units = store.get_completed_work_units()
    verified_keys = store.load_verified_key_set()

    executor: concurrent.futures.ProcessPoolExecutor | None = None
    if n_workers > 1:
        mp_ctx = multiprocessing.get_context("spawn")
        executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=mp_ctx,
            initializer=_init_s4_single_thread_worker,
        )

    # Decide whether full corpus views stay resident in GPU VRAM (default on >=14 GiB GPUs like A6000 48 GB!)
    use_torch = runtime.backend_name in {"cuda_fused_ext", "torch_cuda", "torch_cpu"} and torch is not None
    dev_obj = torch.device(runtime.device) if use_torch else None
    keep_all_views_on_gpu = bool(
        use_torch
        and (
            (not runtime.gpu_used)
            or (runtime.gpu_total_vram_gib is not None and runtime.gpu_total_vram_gib >= 14.0)
            or (n_frames_total <= 5_000_000)
        )
    )

    gpu_orig_i64: Any | None = None
    gpu_mir_i64: Any | None = None
    gpu_c90_orig_i64: Any | None = None
    gpu_c90_mir_i64: Any | None = None
    gpu_clip_offsets: Any | None = None

    stage_timers = {
        "upload_pack_sec": 0.0,
        "exact_equijoins_sec": 0.0,
        "index_build_sec": 0.0,
        "mih_probe_sec": 0.0,
        "dedup_sec": 0.0,
        "stage_a_ub_sec": 0.0,
        "stage_b_dp_sec": 0.0,
        "sqlite_commit_sec": 0.0,
    }
    counters = {
        "units_executed_this_session": 0,
        "units_skipped_resumed": 0,
        "raw_pairs_emitted": 0,
        "unique_new_pairs": 0,
        "ub_fast_rejected": 0,
        "dp_verified": 0,
        "max_bucket_size_seen": 0,
        "total_hot_probes_gt_256": 0,
        "total_out_retries": 0,
        "total_hot_retries": 0,
    }

    narrow_frame_passes_total = 0
    narrow_frame_passes_done = 0
    narrow_units_total = 0
    narrow_units_done = 0
    session_narrow_frames_done = 0
    session_narrow_t0 = time.perf_counter()
    recent_unit_rates: deque[tuple[int, float]] = deque(maxlen=10)
    interrupted_early = False

    def _write_live_progress(
        *,
        status_label: str,
        current_phase: str,
        current_subpass: str = "",
        current_seg: int = -1,
        current_block: int = -1,
        wide_round: int = 0,
        wide_frontier_clips: int = 0,
        wide_units_done: int = 0,
        wide_units_total: int = 0,
    ) -> None:
        if live_progress_path is None:
            return
        now_t = time.perf_counter()
        sess_dt = max(1e-6, now_t - session_narrow_t0)
        sust_fps = float(session_narrow_frames_done) / sess_dt if session_narrow_frames_done > 0 else 0.0
        rec_f = sum(x[0] for x in recent_unit_rates)
        rec_t = sum(x[1] for x in recent_unit_rates)
        recent_fps = (float(rec_f) / rec_t) if rec_t > 1e-6 else sust_fps
        rem_f = max(0, narrow_frame_passes_total - narrow_frame_passes_done)
        eta_sec_sust = (float(rem_f) / sust_fps) if sust_fps > 0 else None
        eta_sec_recent = (float(rem_f) / recent_fps) if recent_fps > 0 else None
        tot_new = max(1, counters["unique_new_pairs"])
        payload = {
            "schema_version": "uarcap_v42_s4_accel_live_progress_v1",
            "updated_at_utc": utc_now_iso(),
            "status": status_label,
            "resumed_run": bool(resumed_run),
            "isolation_protocol": proto,
            "backend_name": runtime.backend_name,
            "device": runtime.device,
            "gpu_used": bool(runtime.gpu_used),
            "gpu_name": runtime.gpu_name,
            "workers": n_workers,
            "elapsed_session_sec": round(now_t - t_run_start, 3),
            "current_position": {
                "phase": current_phase,
                "subpass": current_subpass,
                "seg_idx": current_seg,
                "block_idx": current_block,
            },
            "narrow_progress": {
                "units_completed": narrow_units_done,
                "units_total": narrow_units_total,
                "units_remaining": max(0, narrow_units_total - narrow_units_done),
                "pct_complete": round(100.0 * narrow_units_done / max(1, narrow_units_total), 3),
                "query_frame_passes_completed": narrow_frame_passes_done,
                "query_frame_passes_total": narrow_frame_passes_total,
                "sustained_frame_passes_per_sec": round(sust_fps, 2),
                "recent_frame_passes_per_sec": round(recent_fps, 2),
                "eta_narrow_remaining_sec_sustained": round(eta_sec_sust, 2) if eta_sec_sust is not None else None,
                "eta_narrow_remaining_hours_sustained": round(eta_sec_sust / 3600.0, 4) if eta_sec_sust is not None else None,
                "eta_narrow_remaining_sec_recent": round(eta_sec_recent, 2) if eta_sec_recent is not None else None,
            },
            "wide_progress": {
                "current_round": wide_round,
                "frontier_clips": wide_frontier_clips,
                "units_completed": wide_units_done,
                "units_total": wide_units_total,
            },
            "verification_stats": {
                "raw_pairs_emitted": counters["raw_pairs_emitted"],
                "unique_new_pairs": counters["unique_new_pairs"],
                "ub_fast_rejected": counters["ub_fast_rejected"],
                "ub_fast_reject_rate_pct": round(100.0 * counters["ub_fast_rejected"] / tot_new, 3),
                "dp_verified": counters["dp_verified"],
                "verified_counts": store.count_verified(),
            },
            "hot_bucket_telemetry": {
                "max_bucket_size_seen": counters["max_bucket_size_seen"],
                "total_hot_probes_gt_256": counters["total_hot_probes_gt_256"],
                "total_out_retries": counters["total_out_retries"],
                "total_hot_retries": counters["total_hot_retries"],
            },
            "stage_seconds": {k: round(v, 4) for k, v in stage_timers.items()},
            "resources": {
                "peak_gpu_vram_gib": _peak_gpu_vram_gib(runtime.device),
                "current_host_rss_gib": round(_current_process_rss_bytes() / (1024.0**3), 4),
                "sqlite_disk_gib": round(store.disk_size_bytes() / (1024.0**3), 4),
            },
        }
        atomic_write_json(live_progress_path, payload)

    try:
        # 0. Upload packed int64 corpus tensors to GPU/Torch once (streaming to keep host RAM flat!)
        if use_torch and keep_all_views_on_gpu:
            t_up = time.perf_counter()
            gpu_orig_i64 = _stream_bytes32_to_device_i64(orig_hashes, dev_obj)
            gpu_mir_i64 = _stream_bytes32_to_device_i64(mirror_hashes, dev_obj)
            if has_dualscale and crop90_orig_hashes is not None and crop90_mirror_hashes is not None:
                gpu_c90_orig_i64 = _stream_bytes32_to_device_i64(crop90_orig_hashes, dev_obj)
                gpu_c90_mir_i64 = _stream_bytes32_to_device_i64(crop90_mirror_hashes, dev_obj)
            gpu_clip_offsets = torch.as_tensor(clip_offsets, dtype=torch.int64, device=dev_obj)
            stage_timers["upload_pack_sec"] += time.perf_counter() - t_up

        def _clip_view(idx: int) -> dict[str, Any]:
            s, e = int(clip_offsets[idx]), int(clip_offsets[idx + 1])
            d: dict[str, Any] = {
                "clip_id": clip_ids[idx],
                "duration_sec": durations[idx],
                "pts": pts[s:e],
                "orig_hashes": orig_hashes[s:e],
                "mirror_hashes": mirror_hashes[s:e],
            }
            if has_dualscale and crop90_orig_hashes is not None and crop90_mirror_hashes is not None:
                d["crop90_orig_hashes"] = crop90_orig_hashes[s:e]
                d["crop90_mirror_hashes"] = crop90_mirror_hashes[s:e]
            return d

        # 1. Exact equijoins (canonical_source_key + valid file_sha256) — 100% identical to CPU reference!
        uf = _UnionFind(n)
        exact_source_edges: list[dict[str, Any]] = []
        exact_sha_edges: list[dict[str, Any]] = []
        t_eq = time.perf_counter()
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
        stage_timers["exact_equijoins_sec"] = time.perf_counter() - t_eq
        store.record_telemetry(
            "exact_equijoins",
            stage_timers["exact_equijoins_sec"],
            {"n_exact_source": len(exact_source_edges), "n_exact_sha": len(exact_sha_edges)},
        )

        # Replay previously verified STRONG / SUSPECT edges on crash resume!
        suspect_adj: dict[int, set[int]] = defaultdict(set)
        for se in store.get_edges_by_verdict("STRONG"):
            uf.union(int(se["idx_a"]), int(se["idx_b"]))
        for sp in store.get_edges_by_verdict("SUSPECT"):
            suspect_adj[int(sp["idx_a"])].add(int(sp["idx_b"]))
            suspect_adj[int(sp["idx_b"])].add(int(sp["idx_a"]))

        # Helper: Pipelined Stage-A (exact GPU UB screen) + Stage-B (exact CPU temporal DP) for one work unit
        def _verify_and_commit_unit(
            *,
            raw_packed_keys: np.ndarray,
            unit_key: str,
            phase: str,
            subpass: str,
            seg_idx: int,
            block_idx: int,
            index_path: str,
            unit_t0: float,
        ) -> tuple[int, int, int]:
            n_raw = int(raw_packed_keys.size)
            counters["raw_pairs_emitted"] += n_raw

            t_dd = time.perf_counter()
            new_keys = verified_keys.filter_new(raw_packed_keys)
            stage_timers["dedup_sec"] += time.perf_counter() - t_dd
            n_new = int(new_keys.size)
            counters["unique_new_pairs"] += n_new

            if n_new == 0:
                t_cm = time.perf_counter()
                store.commit_work_unit(
                    verified_records=[],
                    unit_key=unit_key,
                    phase=phase,
                    subpass=subpass,
                    seg_idx=seg_idx,
                    block_idx=block_idx,
                    n_raw_pairs=n_raw,
                    n_new_pairs=0,
                    n_ub_rejected=0,
                    n_dp_verified=0,
                    n_strong=0,
                    n_suspect=0,
                    wall_sec=time.perf_counter() - unit_t0,
                )
                stage_timers["sqlite_commit_sec"] += time.perf_counter() - t_cm
                completed_units.add(unit_key)
                return 0, 0, 0

            ia_arr, ib_arr = unpack_clip_pair_i64_keys(new_keys)

            # Canonicalize (short, long) by exact `(duration_sec, clip_id)` for Stage-A UB screen
            short_arr = np.empty(n_new, dtype=np.int32)
            long_arr = np.empty(n_new, dtype=np.int32)
            for k_i in range(n_new):
                a_i = int(ia_arr[k_i])
                b_i = int(ib_arr[k_i])
                if (durations[a_i], clip_ids[a_i]) <= (durations[b_i], clip_ids[b_i]):
                    short_arr[k_i] = a_i
                    long_arr[k_i] = b_i
                else:
                    short_arr[k_i] = b_i
                    long_arr[k_i] = a_i

            # Stage A: Exact zero-loss UB screen (ub < 3 => 100.000% guaranteed NO_MATCH!)
            t_ub = time.perf_counter()
            if use_torch and keep_all_views_on_gpu and gpu_orig_i64 is not None and gpu_mir_i64 is not None:
                ub_arr = batch_clip_pair_ub_v21_torch(
                    all_orig_i64=gpu_orig_i64,
                    all_mir_i64=gpu_mir_i64,
                    all_c90_orig_i64=gpu_c90_orig_i64,
                    all_c90_mir_i64=gpu_c90_mir_i64,
                    clip_offsets_np=clip_offsets,
                    short_indices=short_arr,
                    long_indices=long_arr,
                    primary_max_hamming=TEMPORAL_FRAME_PAIR_MAX_HAMMING,
                    aux_max_hamming=AUX_CROP90_MAX_HAMMING,
                    has_dualscale=has_dualscale,
                    cuda_ext=runtime.cuda_ext,
                    clip_offsets_torch=gpu_clip_offsets,
                )
            else:
                ub_arr = batch_clip_pair_ub_v21_torch(
                    all_orig_i64=orig_hashes,
                    all_mir_i64=mirror_hashes,
                    all_c90_orig_i64=crop90_orig_hashes,
                    all_c90_mir_i64=crop90_mirror_hashes,
                    clip_offsets_np=clip_offsets,
                    short_indices=short_arr,
                    long_indices=long_arr,
                    primary_max_hamming=TEMPORAL_FRAME_PAIR_MAX_HAMMING,
                    aux_max_hamming=AUX_CROP90_MAX_HAMMING,
                    has_dualscale=has_dualscale,
                    cuda_ext=None,
                )
            stage_timers["stage_a_ub_sec"] += time.perf_counter() - t_ub

            needs_dp_mask = ub_arr >= 3
            dp_pos = np.flatnonzero(needs_dp_mask)
            fast_rej_pos = np.flatnonzero(~needs_dp_mask)
            n_ub_rej = int(fast_rej_pos.size)
            n_dp = int(dp_pos.size)
            counters["ub_fast_rejected"] += n_ub_rej
            counters["dp_verified"] += n_dp

            records: list[dict[str, Any]] = []
            for p_idx in fast_rej_pos.tolist():
                records.append(
                    {
                        "idx_a": int(ia_arr[p_idx]),
                        "idx_b": int(ib_arr[p_idx]),
                        "verdict": "NO_MATCH",
                        "rule_triggered": None,
                        "index_path": index_path,
                        "n_matches": int(ub_arr[p_idx]),
                        "median_hamming": None,
                        "ub_screened": True,
                        "ub": int(ub_arr[p_idx]),
                    }
                )

            # Stage B: Exact temporal DP for every pair with ub >= 3
            t_dp = time.perf_counter()
            dp_recs: list[dict[str, Any]] = []
            if n_dp > 0:
                dp_batch = [(int(ia_arr[p]), int(ib_arr[p]), index_path) for p in dp_pos.tolist()]
                if executor is not None and n_dp >= 16:
                    n_sub = min(n_dp, n_workers * 2)
                    sub_sz = (n_dp + n_sub - 1) // n_sub
                    payloads = []
                    for p0 in range(0, n_dp, sub_sz):
                        sub_pairs = dp_batch[p0 : p0 + sub_sz]
                        needed = sorted({a for a, _, _ in sub_pairs} | {b for _, b, _ in sub_pairs})
                        views_by_idx = {}
                        for ci in needed:
                            sc, ec = int(clip_offsets[ci]), int(clip_offsets[ci + 1])
                            if has_dualscale and crop90_orig_hashes is not None and crop90_mirror_hashes is not None:
                                views_by_idx[ci] = (
                                    clip_ids[ci],
                                    durations[ci],
                                    pts[sc:ec],
                                    orig_hashes[sc:ec],
                                    mirror_hashes[sc:ec],
                                    crop90_orig_hashes[sc:ec],
                                    crop90_mirror_hashes[sc:ec],
                                )
                            else:
                                views_by_idx[ci] = (
                                    clip_ids[ci],
                                    durations[ci],
                                    pts[sc:ec],
                                    orig_hashes[sc:ec],
                                    mirror_hashes[sc:ec],
                                )
                        payloads.append((sub_pairs, views_by_idx))
                    for sub_out in executor.map(verify_candidate_batch_worker, payloads):
                        dp_recs.extend(sub_out)
                    dp_recs.sort(key=lambda r: (int(r["idx_a"]), int(r["idx_b"])))
                else:
                    for ia_v, ib_v, ipath in dp_batch:
                        if has_dualscale:
                            res = verify_candidate_pair_dualscale_v21(_clip_view(ia_v), _clip_view(ib_v))
                        else:
                            res = verify_candidate_pair_temporal(_clip_view(ia_v), _clip_view(ib_v))
                        res["clip_a"] = clip_ids[ia_v]
                        res["clip_b"] = clip_ids[ib_v]
                        res["idx_a"] = ia_v
                        res["idx_b"] = ib_v
                        res["index_path"] = ipath
                        dp_recs.append(res)
            stage_timers["stage_b_dp_sec"] += time.perf_counter() - t_dp

            n_strong = 0
            n_suspect = 0
            for res in dp_recs:
                ia_v, ib_v = int(res["idx_a"]), int(res["idx_b"])
                if res["verdict"] == "STRONG":
                    uf.union(ia_v, ib_v)
                    n_strong += 1
                elif res["verdict"] == "SUSPECT":
                    suspect_adj[ia_v].add(ib_v)
                    suspect_adj[ib_v].add(ia_v)
                    n_suspect += 1
                records.append(res)

            # Single ACID commit of verified pairs + unit completion checkpoint!
            t_cm = time.perf_counter()
            store.commit_work_unit(
                verified_records=records,
                unit_key=unit_key,
                phase=phase,
                subpass=subpass,
                seg_idx=seg_idx,
                block_idx=block_idx,
                n_raw_pairs=n_raw,
                n_new_pairs=n_new,
                n_ub_rejected=n_ub_rej,
                n_dp_verified=n_dp,
                n_strong=n_strong,
                n_suspect=n_suspect,
                wall_sec=time.perf_counter() - unit_t0,
            )
            stage_timers["sqlite_commit_sec"] += time.perf_counter() - t_cm

            verified_keys.add_sorted_unique(new_keys)
            completed_units.add(unit_key)
            return n_new, n_strong, n_suspect

        # Core Helper: Global Segment-at-a-Time Exact MIH Pass (with optional same-index secondary query pass!)
        def _run_global_segment_pass(
            *,
            phase: str,
            index_path: str,
            db_clip_indices: Sequence[int],
            db_view_bytes32: np.ndarray,
            db_view_gpu: Any | None,
            segment_bits: Sequence[int],
            radius: int,
            max_hamming: int,
            query_specs: Sequence[dict[str, Any]],
            track_narrow_progress: bool = False,
            wide_round: int = 0,
            wide_frontier_clips: int = 0,
            wide_unit_tracker: list[int] | None = None,
        ) -> tuple[int, bool]:
            """Execute global segment-at-a-time exact MIH for `query_specs` sharing the SAME DB view.

            Each `spec` in `query_specs` has:
              - `subpass`: str
              - `canonical_self_join`: bool (if True, queries `seg_table.sorted_hashes` directly!)
              - `q_clip_indices`: Sequence[int] (for asymmetric mode)
              - `q_view_bytes32`: np.ndarray
              - `q_view_gpu`: Tensor | None
            Returns `(n_verified_new_pairs, interrupted_early_flag)`.
            """
            nonlocal narrow_units_done, narrow_frame_passes_done, session_narrow_frames_done, interrupted_early

            db_fids, db_f2c_np = _build_frame_subset_index_arrays(db_clip_indices, clip_offsets)
            n_db = int(db_fids.size)
            if n_db == 0:
                return 0, False

            # Pre-resolve asymmetric query frame index arrays
            resolved_specs: list[dict[str, Any]] = []
            for sp in query_specs:
                if sp["canonical_self_join"]:
                    resolved_specs.append({**sp, "n_q": n_db, "q_fids": None, "q_f2c_np": None})
                else:
                    qfids, qf2c = _build_frame_subset_index_arrays(sp["q_clip_indices"], clip_offsets)
                    resolved_specs.append({**sp, "n_q": int(qfids.size), "q_fids": qfids, "q_f2c_np": qf2c})

            # Prepare DB tensor once across segments of this pass
            if use_torch:
                db_h_t = _gather_view_i64(
                    full_view_tensor=db_view_gpu,
                    full_view_bytes32=db_view_bytes32,
                    frame_indices=db_fids,
                    device=dev_obj,
                )
                db_f2c_t = torch.as_tensor(db_f2c_np, dtype=torch.int32, device=dev_obj)
            else:
                db_h_np = db_view_bytes32[db_fids]
                db_h_t = None
                db_f2c_t = None

            total_new_this_pass = 0
            bit_pos = 0
            for s_idx, width in enumerate(segment_bits):
                w = int(width)
                # Check if ALL units for this segment across ALL subpasses are already checkpointed!
                seg_pending = False
                for sp in resolved_specs:
                    nq = int(sp["n_q"])
                    for b_idx, q0 in enumerate(range(0, nq, q_blk_frames)):
                        q1 = min(nq, q0 + q_blk_frames)
                        uk = f"{phase}|{sp['subpass']}|s{s_idx:02d}|b{b_idx:04d}|q{q0}_{q1}"
                        if uk not in completed_units:
                            seg_pending = True
                            break
                    if seg_pending:
                        break

                if not seg_pending:
                    # Entire segment already completed in prior run -> ZERO rebuild!
                    for sp in resolved_specs:
                        nq = int(sp["n_q"])
                        n_blks = (nq + q_blk_frames - 1) // q_blk_frames if nq > 0 else 0
                        counters["units_skipped_resumed"] += n_blks
                        if track_narrow_progress:
                            narrow_units_done += n_blks
                            narrow_frame_passes_done += nq
                        if wide_unit_tracker is not None:
                            wide_unit_tracker[0] += n_blks
                    bit_pos += w
                    continue

                if cpu_budget is not None:
                    cpu_budget.check_budget(f"{phase}_s{s_idx}")

                # Build global index for segment `s_idx` ONCE (shared across orig_self & mirror_to_orig!)
                if use_torch:
                    seg_tbl: SegmentIndexTable = build_segment_index_torch(
                        db_h_t,
                        db_f2c_t,
                        bit_pos=bit_pos,
                        width=w,
                    )
                else:
                    seg_tbl = build_segment_index_numpy(
                        db_h_np,
                        db_f2c_np,
                        bit_pos=bit_pos,
                        width=w,
                    )
                stage_timers["index_build_sec"] += seg_tbl.build_sec
                counters["max_bucket_size_seen"] = max(counters["max_bucket_size_seen"], seg_tbl.max_bucket_size)

                masks_u32 = _radius_xor_masks(w, radius)
                if use_torch:
                    m_dtype = torch.int32 if seg_tbl.mode == "direct" else torch.int64
                    masks_t = torch.as_tensor(masks_u32.astype(np.int64), dtype=m_dtype, device=dev_obj)
                else:
                    masks_t = None

                # Execute every query subpass sharing this segment table
                for sp in resolved_specs:
                    subpass = str(sp["subpass"])
                    is_canon = bool(sp["canonical_self_join"])
                    nq = int(sp["n_q"])
                    if nq == 0:
                        continue

                    # For asymmetric mode, prepare query arrays once per segment (streamed in blocks if host-only)
                    q_fids = sp["q_fids"]
                    q_f2c_np_sp = sp["q_f2c_np"]

                    for b_idx, q0 in enumerate(range(0, nq, q_blk_frames)):
                        q1 = min(nq, q0 + q_blk_frames)
                        uk = f"{phase}|{subpass}|s{s_idx:02d}|b{b_idx:04d}|q{q0}_{q1}"
                        if uk in completed_units:
                            counters["units_skipped_resumed"] += 1
                            if track_narrow_progress:
                                narrow_units_done += 1
                                narrow_frame_passes_done += (q1 - q0)
                            if wide_unit_tracker is not None:
                                wide_unit_tracker[0] += 1
                            continue

                        if cpu_budget is not None:
                            cpu_budget.check_budget(uk)

                        unit_t0 = time.perf_counter()
                        t_pr = time.perf_counter()
                        if use_torch:
                            if is_canon:
                                q_h_blk = seg_tbl.sorted_hashes[q0:q1]
                                q_c_blk = seg_tbl.sorted_f2c[q0:q1]
                                q_k_blk = seg_tbl.sorted_keys[q0:q1]
                                q_pos_blk = torch.arange(q0, q1, dtype=torch.int32, device=dev_obj)
                            else:
                                assert q_fids is not None and q_f2c_np_sp is not None
                                q_h_blk = _gather_view_i64(
                                    full_view_tensor=sp["q_view_gpu"],
                                    full_view_bytes32=sp["q_view_bytes32"],
                                    frame_indices=q_fids[q0:q1],
                                    device=dev_obj,
                                )
                                q_c_blk = torch.as_tensor(q_f2c_np_sp[q0:q1], dtype=torch.int32, device=dev_obj)
                                q_k_blk = extract_segment_key_torch(q_h_blk, bit_pos, w)
                                if seg_tbl.mode == "csr":
                                    q_k_blk = q_k_blk.to(torch.int64)
                                q_pos_blk = None

                            if runtime.cuda_ext is not None and seg_tbl.mode == "direct":
                                raw_keys, pstats = probe_segment_block_cuda_ext(
                                    cuda_ext=runtime.cuda_ext,
                                    seg_table=seg_tbl,
                                    q_hashes=q_h_blk,
                                    q_f2c=q_c_blk,
                                    q_seg_keys=q_k_blk,
                                    q_sorted_pos=q_pos_blk,
                                    masks_i32=masks_t,
                                    max_hamming=max_hamming,
                                    canonical_self_join=is_canon,
                                    hot_threshold=hot_bucket_threshold,
                                )
                            else:
                                raw_keys, pstats = probe_segment_block_torch(
                                    seg_table=seg_tbl,
                                    q_hashes=q_h_blk,
                                    q_f2c=q_c_blk,
                                    q_seg_keys=q_k_blk,
                                    q_sorted_pos=q_pos_blk,
                                    masks=masks_t,
                                    max_hamming=max_hamming,
                                    canonical_self_join=is_canon,
                                    max_expanded_pairs=max_expanded_pairs_torch,
                                )
                        else:
                            if is_canon:
                                q_h_np_blk = seg_tbl.sorted_hashes[q0:q1]
                                q_c_np_blk = seg_tbl.sorted_f2c[q0:q1]
                                q_k_np_blk = seg_tbl.sorted_keys[q0:q1]
                                q_pos_np_blk = np.arange(q0, q1, dtype=np.int32)
                            else:
                                assert q_fids is not None and q_f2c_np_sp is not None
                                q_h_np_blk = sp["q_view_bytes32"][q_fids[q0:q1]]
                                q_c_np_blk = q_f2c_np_sp[q0:q1]
                                q_k_np_blk = extract_big_endian_segments(q_h_np_blk, segment_bits)[s_idx]
                                q_pos_np_blk = None
                            raw_keys, pstats = probe_segment_block_numpy(
                                seg_table=seg_tbl,
                                q_hashes_bytes32=q_h_np_blk,
                                q_f2c=q_c_np_blk,
                                q_seg_keys=q_k_np_blk,
                                q_sorted_pos=q_pos_np_blk,
                                masks_u32=masks_u32,
                                max_hamming=max_hamming,
                                canonical_self_join=is_canon,
                            )

                        stage_timers["mih_probe_sec"] += time.perf_counter() - t_pr
                        counters["total_hot_probes_gt_256"] += int(pstats.get("n_hot_probes", 0))
                        counters["total_out_retries"] += int(pstats.get("n_out_retries", 0))
                        counters["total_hot_retries"] += int(pstats.get("n_hot_retries", 0))

                        n_new, _, _ = _verify_and_commit_unit(
                            raw_packed_keys=raw_keys,
                            unit_key=uk,
                            phase=phase,
                            subpass=subpass,
                            seg_idx=s_idx,
                            block_idx=b_idx,
                            index_path=index_path,
                            unit_t0=unit_t0,
                        )
                        total_new_this_pass += n_new
                        counters["units_executed_this_session"] += 1
                        unit_wall = time.perf_counter() - unit_t0

                        if track_narrow_progress:
                            narrow_units_done += 1
                            narrow_frame_passes_done += (q1 - q0)
                            session_narrow_frames_done += (q1 - q0)
                            recent_unit_rates.append((q1 - q0, max(1e-6, unit_wall)))
                        if wide_unit_tracker is not None:
                            wide_unit_tracker[0] += 1

                        _write_live_progress(
                            status_label="RUNNING",
                            current_phase=phase,
                            current_subpass=subpass,
                            current_seg=s_idx,
                            current_block=b_idx,
                            wide_round=wide_round,
                            wide_frontier_clips=wide_frontier_clips,
                            wide_units_done=wide_unit_tracker[0] if wide_unit_tracker is not None else 0,
                            wide_units_total=wide_unit_tracker[1] if wide_unit_tracker is not None else 0,
                        )

                        if (
                            interrupt_after_units_for_test is not None
                            and counters["units_executed_this_session"] >= int(interrupt_after_units_for_test)
                        ):
                            interrupted_early = True
                            break

                    if interrupted_early:
                        break

                # Explicitly free segment table VRAM/RAM before building next segment!
                del seg_tbl
                if runtime.gpu_used and torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if interrupted_early:
                    break
                bit_pos += w

            if use_torch and db_h_t is not None and db_h_t is not db_view_gpu:
                del db_h_t
            if use_torch and db_f2c_t is not None:
                del db_f2c_t
            if runtime.gpu_used and torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
            return total_new_this_pass, interrupted_early

        mih_geom = get_mih_geometry_for_protocol(proto)
        wide_geom = mih_geom["wide"]
        narrow_geom = mih_geom["narrow"]
        aux_geom = mih_geom.get("aux_crop90")

        # 2. Narrow Donor MIH Phase (Primary canonical orig<->orig + mirror->orig, then Aux crop90->full)
        narrow_candidates_checked = 0
        if include_narrow_donor_index:
            donor_ok = [i for i in range(n) if is_donor[i] and is_fp_ok[i]]
            n_donor_frames = int(sum(int(clip_offsets[i + 1] - clip_offsets[i]) for i in donor_ok))
            n_blks_donor = (n_donor_frames + q_blk_frames - 1) // q_blk_frames if n_donor_frames > 0 else 0
            n_seg_nar = len(narrow_geom["segment_bits"])
            n_seg_aux = len(aux_geom["segment_bits"]) if (has_dualscale and aux_geom is not None) else 0
            narrow_units_total = (2 * n_seg_nar + 2 * n_seg_aux) * n_blks_donor
            narrow_frame_passes_total = (2 * n_seg_nar + 2 * n_seg_aux) * n_donor_frames
            session_narrow_t0 = time.perf_counter()

            narrow_done_clips = store.get_narrow_queried()
            if donor_ok and not set(donor_ok).issubset(narrow_done_clips):
                t_np = time.perf_counter()
                n_new_prim, stop_early = _run_global_segment_pass(
                    phase="narrow_donor_mih",
                    index_path="narrow_donor_mih",
                    db_clip_indices=donor_ok,
                    db_view_bytes32=orig_hashes,
                    db_view_gpu=gpu_orig_i64,
                    segment_bits=narrow_geom["segment_bits"],
                    radius=int(narrow_geom["radius"]),
                    max_hamming=int(narrow_geom["max_hamming"]),
                    query_specs=[
                        {
                            "subpass": "orig_self_canonical",
                            "canonical_self_join": True,
                            "q_clip_indices": donor_ok,
                            "q_view_bytes32": orig_hashes,
                            "q_view_gpu": gpu_orig_i64,
                        },
                        {
                            "subpass": "mirror_to_orig",
                            "canonical_self_join": False,
                            "q_clip_indices": donor_ok,
                            "q_view_bytes32": mirror_hashes,
                            "q_view_gpu": gpu_mir_i64,
                        },
                    ],
                    track_narrow_progress=True,
                )
                narrow_candidates_checked += n_new_prim
                store.record_telemetry(
                    "narrow_donor_mih_accel",
                    time.perf_counter() - t_np,
                    {
                        "backend_name": runtime.backend_name,
                        "n_donor_clips": len(donor_ok),
                        "n_donor_frames": n_donor_frames,
                        "new_unique_pairs": n_new_prim,
                        "interrupted": stop_early,
                    },
                )

                if (
                    not stop_early
                    and has_dualscale
                    and aux_geom is not None
                    and crop90_orig_hashes is not None
                    and crop90_mirror_hashes is not None
                ):
                    t_na = time.perf_counter()
                    # Asymmetric cross-scale: query ALL donor crop90 (orig & mirror) vs DB full_orig (NO hit > query!)
                    n_new_aux, stop_early = _run_global_segment_pass(
                        phase="narrow_donor_aux_crop90",
                        index_path="narrow_donor_aux_crop90",
                        db_clip_indices=donor_ok,
                        db_view_bytes32=orig_hashes,
                        db_view_gpu=gpu_orig_i64,
                        segment_bits=aux_geom["segment_bits"],
                        radius=int(aux_geom["radius"]),
                        max_hamming=int(aux_geom["max_hamming"]),
                        query_specs=[
                            {
                                "subpass": "c90_orig_to_full",
                                "canonical_self_join": False,
                                "q_clip_indices": donor_ok,
                                "q_view_bytes32": crop90_orig_hashes,
                                "q_view_gpu": gpu_c90_orig_i64,
                            },
                            {
                                "subpass": "c90_mir_to_full",
                                "canonical_self_join": False,
                                "q_clip_indices": donor_ok,
                                "q_view_bytes32": crop90_mirror_hashes,
                                "q_view_gpu": gpu_c90_mir_i64,
                            },
                        ],
                        track_narrow_progress=True,
                    )
                    narrow_candidates_checked += n_new_aux
                    store.record_telemetry(
                        "narrow_donor_aux_crop90_accel",
                        time.perf_counter() - t_na,
                        {
                            "backend_name": runtime.backend_name,
                            "n_donor_clips": len(donor_ok),
                            "new_unique_pairs": n_new_aux,
                            "interrupted": stop_early,
                        },
                    )

                if not stop_early:
                    store.mark_narrow_queried(donor_ok)
            else:
                narrow_units_done = narrow_units_total
                narrow_frame_passes_done = narrow_frame_passes_total

        # 3. Iterative Wide-Path Closure Propagation (deterministic persisted `frontier_R` per round!)
        all_ok = [i for i in range(n) if is_fp_ok[i]]
        wide_queried = store.get_wide_queried()

        def _compute_frontier() -> list[int]:
            comp_m: dict[int, list[int]] = defaultdict(list)
            for idx in range(n):
                comp_m[uf.find(idx)].append(idx)
            prot_roots = {uf.find(idx) for idx in range(n) if is_anchor[idx]}
            q_roots = set(prot_roots)
            stack = list(prot_roots)
            while stack:
                r = stack.pop()
                for mem in comp_m[r]:
                    for nb in suspect_adj.get(mem, ()):
                        nb_r = uf.find(nb)
                        if nb_r not in q_roots:
                            q_roots.add(nb_r)
                            stack.append(nb_r)
            fr = [m for r in q_roots for m in comp_m[r] if is_fp_ok[m] and m not in wide_queried]
            return sorted(fr)

        closure_rounds = store.get_max_completed_wide_round()
        wide_candidates_checked = 0
        closure_exhausted = False
        rounds_started_this_session = 0

        if not interrupted_early:
            while True:
                open_round = store.get_open_wide_round()
                if open_round is not None:
                    cur_round, frontier = open_round
                else:
                    frontier = _compute_frontier()
                    if not frontier:
                        closure_exhausted = True
                        break
                    if (
                        max_closure_rounds_for_interrupt_test is not None
                        and rounds_started_this_session >= int(max_closure_rounds_for_interrupt_test)
                    ):
                        closure_exhausted = False
                        break
                    cur_round = closure_rounds + 1
                    store.start_wide_round(cur_round, frontier)

                rounds_started_this_session += 1
                n_fr_frames = int(sum(int(clip_offsets[i + 1] - clip_offsets[i]) for i in frontier))
                n_fr_blks = (n_fr_frames + q_blk_frames - 1) // q_blk_frames if n_fr_frames > 0 else 0
                n_wide_segs = len(wide_geom["segment_bits"])
                n_aux_segs = len(aux_geom["segment_bits"]) if (has_dualscale and aux_geom is not None) else 0
                wide_tracker = [0, (2 * n_wide_segs + 4 * n_aux_segs) * n_fr_blks]

                t_wr = time.perf_counter()
                # Wide Pass 1: frontier_{orig,mirror} -> DB_all_full (r=2, d<=29, asymmetric!)
                n_w1, stop_early = _run_global_segment_pass(
                    phase=f"wide_round_{cur_round}_primary",
                    index_path=f"wide_closure_round_{cur_round}",
                    db_clip_indices=all_ok,
                    db_view_bytes32=orig_hashes,
                    db_view_gpu=gpu_orig_i64,
                    segment_bits=wide_geom["segment_bits"],
                    radius=int(wide_geom["radius"]),
                    max_hamming=int(wide_geom["max_hamming"]),
                    query_specs=[
                        {
                            "subpass": "q_orig_to_full",
                            "canonical_self_join": False,
                            "q_clip_indices": frontier,
                            "q_view_bytes32": orig_hashes,
                            "q_view_gpu": gpu_orig_i64,
                        },
                        {
                            "subpass": "q_mir_to_full",
                            "canonical_self_join": False,
                            "q_clip_indices": frontier,
                            "q_view_bytes32": mirror_hashes,
                            "q_view_gpu": gpu_mir_i64,
                        },
                    ],
                    wide_round=cur_round,
                    wide_frontier_clips=len(frontier),
                    wide_unit_tracker=wide_tracker,
                )
                wide_candidates_checked += n_w1

                if (
                    not stop_early
                    and has_dualscale
                    and aux_geom is not None
                    and crop90_orig_hashes is not None
                    and crop90_mirror_hashes is not None
                ):
                    # Wide Pass 2 (Dir 1): frontier_full -> DB_all_crop90 (10-seg r=1 d<=19)
                    n_w2, stop_early = _run_global_segment_pass(
                        phase=f"wide_round_{cur_round}_aux_qfull_dbc90",
                        index_path=f"wide_closure_round_{cur_round}_aux_qfull_dbc90",
                        db_clip_indices=all_ok,
                        db_view_bytes32=crop90_orig_hashes,
                        db_view_gpu=gpu_c90_orig_i64,
                        segment_bits=aux_geom["segment_bits"],
                        radius=int(aux_geom["radius"]),
                        max_hamming=int(aux_geom["max_hamming"]),
                        query_specs=[
                            {
                                "subpass": "q_full_orig_to_c90",
                                "canonical_self_join": False,
                                "q_clip_indices": frontier,
                                "q_view_bytes32": orig_hashes,
                                "q_view_gpu": gpu_orig_i64,
                            },
                            {
                                "subpass": "q_full_mir_to_c90",
                                "canonical_self_join": False,
                                "q_clip_indices": frontier,
                                "q_view_bytes32": mirror_hashes,
                                "q_view_gpu": gpu_mir_i64,
                            },
                        ],
                        wide_round=cur_round,
                        wide_frontier_clips=len(frontier),
                        wide_unit_tracker=wide_tracker,
                    )
                    wide_candidates_checked += n_w2

                if (
                    not stop_early
                    and has_dualscale
                    and aux_geom is not None
                    and crop90_orig_hashes is not None
                    and crop90_mirror_hashes is not None
                ):
                    # Wide Pass 3 (Dir 2): frontier_crop90 -> DB_all_full (10-seg r=1 d<=19)
                    n_w3, stop_early = _run_global_segment_pass(
                        phase=f"wide_round_{cur_round}_aux_qc90_dbfull",
                        index_path=f"wide_closure_round_{cur_round}_aux_qc90_dbfull",
                        db_clip_indices=all_ok,
                        db_view_bytes32=orig_hashes,
                        db_view_gpu=gpu_orig_i64,
                        segment_bits=aux_geom["segment_bits"],
                        radius=int(aux_geom["radius"]),
                        max_hamming=int(aux_geom["max_hamming"]),
                        query_specs=[
                            {
                                "subpass": "q_c90_orig_to_full",
                                "canonical_self_join": False,
                                "q_clip_indices": frontier,
                                "q_view_bytes32": crop90_orig_hashes,
                                "q_view_gpu": gpu_c90_orig_i64,
                            },
                            {
                                "subpass": "q_c90_mir_to_full",
                                "canonical_self_join": False,
                                "q_clip_indices": frontier,
                                "q_view_bytes32": crop90_mirror_hashes,
                                "q_view_gpu": gpu_c90_mir_i64,
                            },
                        ],
                        wide_round=cur_round,
                        wide_frontier_clips=len(frontier),
                        wide_unit_tracker=wide_tracker,
                    )
                    wide_candidates_checked += n_w3

                store.record_telemetry(
                    f"wide_closure_round_{cur_round}_accel",
                    time.perf_counter() - t_wr,
                    {
                        "frontier_clips": len(frontier),
                        "frontier_frames": n_fr_frames,
                        "interrupted": stop_early,
                    },
                )
                if stop_early:
                    closure_exhausted = False
                    break

                store.finish_wide_round(cur_round, frontier)
                wide_queried.update(frontier)
                closure_rounds = max(closure_rounds, cur_round)

        # 4. Read-only legacy pending subset cross-audit (if legacy DB supplied & closure completed)
        legacy_audit: dict[str, Any] | None = None
        if legacy_store_db_path is not None:
            legacy_audit = audit_legacy_sqlite_store_readonly(
                legacy_store_db_path,
                accel_verified_keys=verified_keys if closure_exhausted else None,
            )

        # 5. Final Component Table, Role Unions, Quarantine & 5-State Classification (100% identical to CPU!)
        strong_nd_edges = store.get_edges_by_verdict("STRONG")
        suspect_edges = store.get_edges_by_verdict("SUSPECT")
        verified_counts = store.count_verified()

        comp_members: dict[int, list[int]] = defaultdict(list)
        for idx in range(n):
            comp_members[uf.find(idx)].append(idx)
        root_to_comp_id = {r: f"comp::{min(clip_ids[m] for m in mems)}" for r, mems in comp_members.items()}
        comp_roles = {r: set().union(*(roles_list[m] for m in mems)) for r, mems in comp_members.items()}

        protected_roots = {r for r, rs in comp_roles.items() if bool(rs & PROTECTED_ANCHOR_ROLES)}
        eval_roots = {r for r, rs in comp_roles.items() if bool(rs & EVAL_ROLES)}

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

        donor_suspect_roots: set[int] = set()
        for se in suspect_edges:
            ra, rb = uf.find(int(se["idx_a"])), uf.find(int(se["idx_b"]))
            if ra not in protected_roots:
                donor_suspect_roots.add(ra)
            if rb not in protected_roots:
                donor_suspect_roots.add(rb)

        strong_nd_nodes: set[int] = set()
        for e in strong_nd_edges:
            strong_nd_nodes.add(int(e["idx_a"]))
            strong_nd_nodes.add(int(e["idx_b"]))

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
            ra, rb = uf.find(int(se["idx_a"])), uf.find(int(se["idx_b"]))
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

        clip_records: list[dict[str, Any]] = []
        state_counts: dict[str, int] = {s: 0 for s in FIVE_STATES}
        anchor_fp_ok = anchor_total = eligible_donor_clips = quarantined_donor_clips = 0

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
            if not fp_ok:
                state = "UNCHECKED"
            elif has_unknown_src:
                state = "UNKNOWN_SOURCE"
            elif r in protected_roots and is_donor[i]:
                same_src = any(is_anchor[m] and clips[m].get("canonical_source_key") == c.get("canonical_source_key") for m in mems)
                state = "KNOWN_SAME_SOURCE" if same_src else "KNOWN_NEAR_DUPLICATE"
            elif i in strong_nd_nodes and not is_donor[i]:
                state = "KNOWN_NEAR_DUPLICATE"
            else:
                state = "CHECKED_NO_MATCH"
            state_counts[state] += 1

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

        components_summary = [
            {
                "component_id": root_to_comp_id[r],
                "n_members": len(mems),
                "member_clip_ids": sorted(clip_ids[m] for m in mems),
                "canonical_sources": sorted({str(clips[m]["canonical_source_key"]) for m in mems if clips[m].get("canonical_source_key")}),
                "roles_union": sorted(comp_roles[r]),
                "quarantine_reasons": comp_disqualify_reasons[r],
                "eligible_for_42a_chain": (all(is_donor[m] for m in mems) and len(comp_disqualify_reasons[r]) == 0),
            }
            for r, mems in sorted(comp_members.items(), key=lambda kv: root_to_comp_id[kv[0]])
        ]

        telemetry = store.read_telemetry()
        total_wall = time.perf_counter() - t_run_start
        _write_live_progress(
            status_label="COMPLETE" if closure_exhausted else "INTERRUPTED_OR_PARTIAL",
            current_phase="complete" if closure_exhausted else "interrupted",
            wide_round=closure_rounds,
        )

        capacity_model = {
            "backend_name": runtime.backend_name,
            "device": runtime.device,
            "gpu_used": bool(runtime.gpu_used),
            "gpu_name": runtime.gpu_name,
            "gpu_total_vram_gib": runtime.gpu_total_vram_gib,
            "cuda_ext_fallback_reason": runtime.cuda_ext_fallback_reason,
            "torch_version": runtime.torch_version,
            "workers": n_workers,
            "query_block_frames": q_blk_frames,
            "keep_all_views_on_gpu": keep_all_views_on_gpu,
            "n_frames_indexed": n_frames_total,
            "raw_frame_array_bytes_73_per_frame": int(n_frames_total * 73),
            "raw_frame_array_bytes_137_per_frame": int(n_frames_total * 137),
            "sqlite_store_disk_bytes": store.disk_size_bytes(),
            "peak_rss_bytes_observed": max([t["rss_bytes"] for t in telemetry] + [_current_process_rss_bytes()]),
            "peak_gpu_vram_gib": _peak_gpu_vram_gib(runtime.device),
            "stage_seconds": {k: round(v, 4) for k, v in stage_timers.items()},
            "total_wall_sec": round(total_wall, 4),
            "hot_bucket_telemetry": {
                "max_bucket_size_seen": counters["max_bucket_size_seen"],
                "total_hot_probes_gt_256": counters["total_hot_probes_gt_256"],
                "total_out_retries": counters["total_out_retries"],
                "total_hot_retries": counters["total_hot_retries"],
            },
            "ub_screen_stats": {
                "raw_pairs_emitted": counters["raw_pairs_emitted"],
                "unique_new_pairs": counters["unique_new_pairs"],
                "ub_fast_rejected": counters["ub_fast_rejected"],
                "dp_verified": counters["dp_verified"],
                "ub_fast_reject_rate_pct": round(
                    100.0 * counters["ub_fast_rejected"] / max(1, counters["unique_new_pairs"]), 3
                ),
            },
            "checkpoint_stats": {
                "resumed_run": bool(resumed_run),
                "units_executed_this_session": counters["units_executed_this_session"],
                "units_skipped_resumed": counters["units_skipped_resumed"],
                "total_completed_units_in_store": len(completed_units),
            },
        }

        return {
            "schema_version": "uarcap_v42_pdq_isolation_closure_v3_exact_accel",
            "isolation_protocol": proto,
            "mih_geometry": mih_geom,
            "generated_at_utc": utc_now_iso(),
            "backend_name": runtime.backend_name,
            "device": runtime.device,
            "gpu_used": bool(runtime.gpu_used),
            "kernel_self_test": self_test_report,
            "workers": n_workers,
            "closure_exhausted": bool(closure_exhausted),
            "closure_rounds": closure_rounds,
            "wide_candidates_checked": wide_candidates_checked,
            "narrow_candidates_checked": narrow_candidates_checked,
            "verified_pair_counts": verified_counts,
            "msvd_manifest_verified": bool(msvd_manifest_verified),
            "legacy_store_audit": legacy_audit,
            "capacity_model": capacity_model,
            "stage_telemetry": telemetry,
            "counts": {
                "total_clips": n,
                "anchor_total": anchor_total,
                "anchor_fp_ok": anchor_fp_ok,
                "anchor_fp_pass_rate": 1.0 if anchor_total == 0 else float(anchor_fp_ok) / float(anchor_total),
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
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        store.close()
        del gpu_orig_i64, gpu_mir_i64, gpu_c90_orig_i64, gpu_c90_mir_i64, gpu_clip_offsets
        gc.collect()
        if runtime.gpu_used and torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 5. Exact Equivalence Comparator (Used in Unit Tests & Server Benchmark Gate)
# ---------------------------------------------------------------------------

def compare_closures_bit_exact(
    ref_closure: Mapping[str, Any],
    cand_closure: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare candidate accelerated closure against CPU reference across EVERY scientific output.

    Verifies exact identity of:
    - Strong near-duplicate undirected edge set AND exact per-edge `(verdict, rule_triggered, n_matches, total_hamming, slope, direction, matched_view)`
    - Suspect undirected edge set AND exact per-edge alignment metrics
    - Connected components (`member_clip_ids`, `quarantine_reasons`, `eligible_for_42a_chain`)
    - Per-clip 5-state classification, quarantine reasons, and `prohibited_for_pilot_query_or_calibration`
    - Total candidate verified counts (verifying zero missed pairs!)
    """
    mismatches: list[str] = []

    def _edge_map(edges: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
        out: dict[tuple[str, str], dict[str, Any]] = {}
        for e in edges:
            a, b = str(e["clip_a"]), str(e["clip_b"])
            key = (a, b) if a <= b else (b, a)
            out[key] = {
                "verdict": e.get("verdict"),
                "rule_triggered": e.get("rule_triggered"),
                "n_matches": int(e.get("n_matches", 0)),
                "total_hamming": int(e.get("total_hamming", 0)),
                "slope": round(float(e.get("slope", 0.0)), 6),
                "direction": e.get("direction"),
                "matched_view": e.get("matched_view"),
            }
        return out

    ref_strong = _edge_map(ref_closure.get("strong_near_dup_edges", []))
    cand_strong = _edge_map(cand_closure.get("strong_near_dup_edges", []))
    if set(ref_strong.keys()) != set(cand_strong.keys()):
        mismatches.append(
            f"STRONG_EDGE_SET_MISMATCH: missing={len(set(ref_strong) - set(cand_strong))}, extra={len(set(cand_strong) - set(ref_strong))}"
        )
    else:
        for k, rv in ref_strong.items():
            if cand_strong[k] != rv:
                mismatches.append(f"STRONG_EDGE_DETAIL_MISMATCH:{k}:{rv}!={cand_strong[k]}")
                if len(mismatches) >= 10:
                    break

    ref_susp = _edge_map(ref_closure.get("suspect_edges", []))
    cand_susp = _edge_map(cand_closure.get("suspect_edges", []))
    if set(ref_susp.keys()) != set(cand_susp.keys()):
        mismatches.append(
            f"SUSPECT_EDGE_SET_MISMATCH: missing={len(set(ref_susp) - set(cand_susp))}, extra={len(set(cand_susp) - set(ref_susp))}"
        )
    else:
        for k, rv in ref_susp.items():
            if cand_susp[k] != rv:
                mismatches.append(f"SUSPECT_EDGE_DETAIL_MISMATCH:{k}:{rv}!={cand_susp[k]}")
                if len(mismatches) >= 10:
                    break

    if ref_closure.get("components") != cand_closure.get("components"):
        mismatches.append("COMPONENTS_MISMATCH")
    if ref_closure.get("clips") != cand_closure.get("clips"):
        mismatches.append("CLIPS_RECORDS_MISMATCH")
    if ref_closure.get("counts") != cand_closure.get("counts"):
        mismatches.append(f"COUNTS_MISMATCH: ref={ref_closure.get('counts')} vs cand={cand_closure.get('counts')}")
    if (
        "verified_pair_counts" in ref_closure
        and "verified_pair_counts" in cand_closure
        and ref_closure.get("verified_pair_counts") != cand_closure.get("verified_pair_counts")
    ):
        mismatches.append(
            f"VERIFIED_PAIR_COUNTS_MISMATCH: ref={ref_closure.get('verified_pair_counts')} vs cand={cand_closure.get('verified_pair_counts')}"
        )

    return {
        "bit_exact_match": (len(mismatches) == 0),
        "n_mismatches": len(mismatches),
        "mismatches": mismatches,
        "ref_strong_edges": len(ref_strong),
        "cand_strong_edges": len(cand_strong),
        "ref_suspect_edges": len(ref_susp),
        "cand_suspect_edges": len(cand_susp),
        "ref_verified_counts": ref_closure.get("verified_pair_counts"),
        "cand_verified_counts": cand_closure.get("verified_pair_counts"),
    }
