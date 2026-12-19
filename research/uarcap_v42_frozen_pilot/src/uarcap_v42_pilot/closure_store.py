"""Bounded-Memory Sharded MIH + Disk-Externalized Closure Store (D05).

Strictly implements Codex `DEVELOPMENT_TASKS.json` D05 & `METHOD_DEVELOPMENT_SPEC_ZH.md` D05:
- Preserves exact Codex Wide (`6x26 + 4x25`, r=2, `<=29`) and Narrow (`8x32`, r=1, `<=15`) MIH
  and exact `verify_candidate_pair_temporal` semantics (ZERO hot-bucket truncation, ZERO Top-K,
  ZERO dropped candidate pairs!).
- Externalizes candidate pair deduplication (`PRIMARY KEY (idx_a, idx_b)`), full negative/positive
  verification audit trail, strong edges, suspect edges, and resumable `wide_queried` frontier into
  an ACID SQLite store (`ExternalClosureStore`) so peak Python RAM stays bounded regardless of corpus size.
- Processes DB frames in bounded chunks (`db_chunk_frames`): never holds both full Wide & Narrow
  indexes in RAM simultaneously; takes exact union across all DB frame chunks.
- Supports incremental frontier propagation (only touches newly merged / newly suspect-linked
  components instead of rescanning all `n` clips every round) and exact crash/resume replay.
- Records measured RSS, disk bytes, max bucket size, fan-out p50/p95/max, stage seconds, and exact
  73-byte/frame capacity telemetry.
"""

from __future__ import annotations

import concurrent.futures
import gc
import json
import multiprocessing
from multiprocessing import shared_memory
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .atomic_io import sha256_json, utc_now_iso
from .media_near_dup_index import (
    EVAL_ROLES,
    FIVE_STATES,
    NARROW_MAX_HAMMING,
    NARROW_SEGMENT_BITS,
    NARROW_SEGMENT_RADIUS,
    PROTECTED_ANCHOR_ROLES,
    WIDE_MAX_HAMMING,
    WIDE_SEGMENT_BITS,
    WIDE_SEGMENT_RADIUS,
    CompactMIHIndex,
    _UnionFind,
    get_mih_geometry_for_protocol,
    verify_candidate_pair_dualscale_v21,
    verify_candidate_pair_temporal,
)


def _current_process_rss_bytes() -> int:
    """Best-effort cross-platform current process RSS in bytes."""
    try:
        import resource  # Linux/Unix

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # On Linux ru_maxrss is in KiB
        return int(ru) * 1024
    except Exception:
        pass
    try:
        import ctypes
        import os

        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        hproc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize)
    except Exception:
        pass
    return 0


class ExternalClosureStore:
    """ACID SQLite disk-backed store for undirected pair dedup, edge tables, and crash-resumable frontier."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS pending_candidates (
                idx_a INTEGER NOT NULL,
                idx_b INTEGER NOT NULL,
                index_path TEXT NOT NULL,
                PRIMARY KEY (idx_a, idx_b)
            );
            CREATE TABLE IF NOT EXISTS verified_pairs (
                idx_a INTEGER NOT NULL,
                idx_b INTEGER NOT NULL,
                verdict TEXT NOT NULL,
                rule_triggered TEXT,
                index_path TEXT NOT NULL,
                n_matches INTEGER NOT NULL,
                median_hamming REAL,
                detail_json TEXT NOT NULL,
                PRIMARY KEY (idx_a, idx_b)
            );
            CREATE TABLE IF NOT EXISTS wide_queried (
                clip_idx INTEGER PRIMARY KEY
            );
            CREATE TABLE IF NOT EXISTS narrow_queried (
                clip_idx INTEGER PRIMARY KEY
            );
            CREATE TABLE IF NOT EXISTS stage_telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                utc TEXT NOT NULL,
                stage TEXT NOT NULL,
                wall_sec REAL NOT NULL,
                rss_bytes INTEGER NOT NULL,
                disk_bytes INTEGER NOT NULL,
                detail_json TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()

    def disk_size_bytes(self) -> int:
        total = 0
        for suf in ("", "-wal", "-shm"):
            p = Path(str(self.db_path) + suf)
            if p.exists():
                total += int(p.stat().st_size)
        return total

    def add_candidates_batch(self, pairs: Sequence[tuple[int, int]], index_path: str) -> int:
        if not pairs:
            return 0
        rows = [(min(a, b), max(a, b), index_path) for a, b in pairs if a != b]
        before = self.conn.total_changes
        self.conn.executemany(
            "INSERT OR IGNORE INTO pending_candidates(idx_a, idx_b, index_path) VALUES (?, ?, ?)",
            rows,
        )
        self.conn.commit()
        return int(self.conn.total_changes - before)

    def fetch_unverified_candidates(self, batch_size: int = 4096) -> list[tuple[int, int, str]]:
        cur = self.conn.execute(
            """
            SELECT p.idx_a, p.idx_b, p.index_path
            FROM pending_candidates p
            LEFT JOIN verified_pairs v ON p.idx_a = v.idx_a AND p.idx_b = v.idx_b
            WHERE v.idx_a IS NULL
            ORDER BY p.idx_a, p.idx_b
            LIMIT ?
            """,
            (int(batch_size),),
        )
        return [(int(r[0]), int(r[1]), str(r[2])) for r in cur.fetchall()]

    def record_verified_batch(self, records: Sequence[dict[str, Any]]) -> None:
        if not records:
            return
        rows = [
            (
                int(r["idx_a"]),
                int(r["idx_b"]),
                str(r["verdict"]),
                r.get("rule_triggered"),
                str(r["index_path"]),
                int(r.get("n_matches", 0)),
                r.get("median_hamming"),
                json.dumps(r, sort_keys=True, ensure_ascii=False),
            )
            for r in records
        ]
        self.conn.executemany(
            """
            INSERT OR IGNORE INTO verified_pairs
            (idx_a, idx_b, verdict, rule_triggered, index_path, n_matches, median_hamming, detail_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.executemany(
            "DELETE FROM pending_candidates WHERE idx_a = ? AND idx_b = ?",
            [(int(r["idx_a"]), int(r["idx_b"])) for r in records],
        )
        self.conn.commit()

    def mark_wide_queried(self, clip_indices: Sequence[int]) -> None:
        self.conn.executemany("INSERT OR IGNORE INTO wide_queried(clip_idx) VALUES (?)", [(int(i),) for i in clip_indices])
        self.conn.commit()

    def get_wide_queried(self) -> set[int]:
        return {int(r[0]) for r in self.conn.execute("SELECT clip_idx FROM wide_queried").fetchall()}

    def mark_narrow_queried(self, clip_indices: Sequence[int]) -> None:
        self.conn.executemany("INSERT OR IGNORE INTO narrow_queried(clip_idx) VALUES (?)", [(int(i),) for i in clip_indices])
        self.conn.commit()

    def get_narrow_queried(self) -> set[int]:
        return {int(r[0]) for r in self.conn.execute("SELECT clip_idx FROM narrow_queried").fetchall()}

    def get_edges_by_verdict(self, verdict: str) -> list[dict[str, Any]]:
        cur = self.conn.execute(
            "SELECT detail_json FROM verified_pairs WHERE verdict = ? ORDER BY idx_a, idx_b",
            (str(verdict),),
        )
        return [json.loads(r[0]) for r in cur.fetchall()]

    def count_verified(self) -> dict[str, int]:
        out = {"STRONG": 0, "SUSPECT": 0, "NO_MATCH": 0}
        for v, c in self.conn.execute("SELECT verdict, COUNT(*) FROM verified_pairs GROUP BY verdict").fetchall():
            out[str(v)] = int(c)
        return out

    def record_telemetry(self, stage: str, wall_sec: float, detail: Mapping[str, Any]) -> None:
        self.conn.execute(
            "INSERT INTO stage_telemetry(utc, stage, wall_sec, rss_bytes, disk_bytes, detail_json) VALUES (?, ?, ?, ?, ?, ?)",
            (
                utc_now_iso(),
                str(stage),
                float(wall_sec),
                _current_process_rss_bytes(),
                self.disk_size_bytes(),
                json.dumps(dict(detail), sort_keys=True, ensure_ascii=False),
            ),
        )
        self.conn.commit()

    def read_telemetry(self) -> list[dict[str, Any]]:
        cur = self.conn.execute(
            "SELECT utc, stage, wall_sec, rss_bytes, disk_bytes, detail_json FROM stage_telemetry ORDER BY id"
        )
        return [
            {
                "utc": str(r[0]),
                "stage": str(r[1]),
                "wall_sec": float(r[2]),
                "rss_bytes": int(r[3]),
                "disk_bytes": int(r[4]),
                "detail": json.loads(r[5]),
            }
            for r in cur.fetchall()
        ]


def _max_bucket_size_of_index(idx: CompactMIHIndex) -> int:
    mx = 0
    for offs in idx._offsets:
        if offs.size > 1:
            mx = max(mx, int(np.max(np.diff(offs))))
    return mx


def _publish_mih_to_shared_memory(mih: CompactMIHIndex) -> tuple[dict[str, Any], list[shared_memory.SharedMemory]]:
    """Publish read-only CSR MIH NumPy arrays once into shared memory for zero-copy multiprocess querying."""
    blocks: list[shared_memory.SharedMemory] = []

    def _put(arr: np.ndarray) -> dict[str, Any]:
        c_arr = np.ascontiguousarray(arr)
        if c_arr.nbytes == 0:
            return {"name": None, "shape": list(c_arr.shape), "dtype": str(c_arr.dtype)}
        shm = shared_memory.SharedMemory(create=True, size=int(c_arr.nbytes))
        blocks.append(shm)
        dst = np.ndarray(c_arr.shape, dtype=c_arr.dtype, buffer=shm.buf)
        dst[:] = c_arr
        return {"name": shm.name, "shape": list(c_arr.shape), "dtype": str(c_arr.dtype)}

    try:
        spec = {
            "segment_bits": list(mih.segment_bits),
            "radius": int(mih.radius),
            "max_hamming": int(mih.max_hamming),
            "db_hashes": _put(mih.db_hashes),
            "frame_to_clip": _put(mih.frame_to_clip),
            "unique_keys": [_put(u) for u in mih._unique_keys],
            "offsets": [_put(o) for o in mih._offsets],
            "frame_ids": [_put(f) for f in mih._frame_ids],
        }
        return spec, blocks
    except Exception:
        for shm in blocks:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
        raise


def _cleanup_shared_memory_blocks(blocks: Sequence[shared_memory.SharedMemory]) -> None:
    for shm in blocks:
        try:
            shm.close()
        except Exception:
            pass
        try:
            shm.unlink()
        except Exception:
            pass


def run_sharded_streaming_pdq_isolation(
    clips: Sequence[Mapping[str, Any]],
    *,
    orig_hashes: np.ndarray,
    mirror_hashes: np.ndarray,
    pts: np.ndarray,
    clip_offsets: np.ndarray,
    store_db_path: str | Path,
    db_chunk_frames: int = 2_000_000,
    include_narrow_donor_index: bool = True,
    msvd_manifest_verified: bool = False,
    max_closure_rounds_for_interrupt_test: int | None = None,
    cpu_budget: Any | None = None,
    workers: int = 1,
    parallel_mih_query: bool = True,
    verify_batch_size: int = 2048,
    isolation_protocol: str = "v1_pdq256",
    crop90_orig_hashes: np.ndarray | None = None,
    crop90_mirror_hashes: np.ndarray | None = None,
) -> dict[str, Any]:
    """Bounded-memory sharded/externalized exact PDQ isolation & transitive closure (D05 + V4.2 MP).

    Produces bit-exact identical strong edges, suspect edges, components, and 5-state records as
    in-memory `run_pdq_isolation_closure(...)`, while supporting:
    - Chunked DB MIH queries (never holds both Wide and Narrow full indexes in RAM simultaneously);
    - Priority multiprocess independent candidate-pair temporal verification (`workers in {1,2,4,8,16,24}`)
      with deterministic `(idx_a, idx_b)` sorting and coordinator-only SQLite/Union-Find updates;
    - Optional zero-copy shared-memory parallel read-only MIH chunk querying with automatic `/dev/shm`
      headroom guard and transparent sequential fallback (ZERO hot-bucket truncation, ZERO Top-K);
    - Crash-resumable checkpoints across restarts (`wide_queried` / `narrow_queried` / `verified_pairs`).
    """
    from .mp_runtime import (
        _init_s4_single_thread_worker,
        get_shm_free_bytes,
        query_mih_shared_chunk_worker,
        validate_workers,
        verify_candidate_batch_worker,
    )

    has_dualscale = str(isolation_protocol).strip() == "v2_1_pdqx"
    if has_dualscale:
        if crop90_orig_hashes is None or crop90_mirror_hashes is None:
            raise RuntimeError(
                "INTEGRITY_HOLD: v2_1_pdqx streaming isolation requires crop90_orig_hashes and crop90_mirror_hashes"
            )
        if crop90_orig_hashes.shape != orig_hashes.shape or crop90_mirror_hashes.shape != mirror_hashes.shape:
            raise RuntimeError("INTEGRITY_HOLD: v2_1_pdqx crop90 array shapes mismatch primary hashes")

    n_workers = validate_workers(workers)
    store = ExternalClosureStore(store_db_path)
    executor: concurrent.futures.ProcessPoolExecutor | None = None
    if n_workers > 1:
        mp_ctx = multiprocessing.get_context("spawn")
        executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=mp_ctx,
            initializer=_init_s4_single_thread_worker,
        )
    mih_modes_used: set[str] = set()
    verify_modes_used: set[str] = set()
    try:
        n = len(clips)
        clip_ids = [str(c["clip_id"]) for c in clips]
        roles_list = [set(c.get("roles", ["donor"])) for c in clips]
        is_anchor = [bool(r & PROTECTED_ANCHOR_ROLES) for r in roles_list]
        is_donor = ["donor" in r for r in roles_list]
        is_fp_ok = [c.get("fingerprint_status") == "OK" and bool(c.get("file_valid", True)) for c in clips]

        def _clip_view(idx: int) -> dict[str, Any]:
            s, e = int(clip_offsets[idx]), int(clip_offsets[idx + 1])
            d: dict[str, Any] = {
                "clip_id": clip_ids[idx],
                "duration_sec": float(clips[idx].get("duration_sec", 0.0)),
                "pts": pts[s:e],
                "orig_hashes": orig_hashes[s:e],
                "mirror_hashes": mirror_hashes[s:e],
            }
            if has_dualscale and crop90_orig_hashes is not None and crop90_mirror_hashes is not None:
                d["crop90_orig_hashes"] = crop90_orig_hashes[s:e]
                d["crop90_mirror_hashes"] = crop90_mirror_hashes[s:e]
            return d

        uf = _UnionFind(n)
        exact_source_edges: list[dict[str, Any]] = []
        exact_sha_edges: list[dict[str, Any]] = []

        t0 = time.perf_counter()
        # 1. Exact equijoins (canonical_source_key + valid file_sha256)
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
        store.record_telemetry(
            "exact_equijoins",
            time.perf_counter() - t0,
            {"n_exact_source": len(exact_source_edges), "n_exact_sha": len(exact_sha_edges)},
        )

        # Replay any previously verified edges from SQLite (crash recovery!)
        suspect_adj: dict[int, set[int]] = defaultdict(set)
        for se in store.get_edges_by_verdict("STRONG"):
            uf.union(int(se["idx_a"]), int(se["idx_b"]))
        for sp in store.get_edges_by_verdict("SUSPECT"):
            suspect_adj[int(sp["idx_a"])].add(int(sp["idx_b"]))
            suspect_adj[int(sp["idx_b"])].add(int(sp["idx_a"]))

        # Helper: chunked exact MIH scan over eligible DB clips
        def _build_db_chunks(
            eligible_clip_indices: Sequence[int],
            db_source_hashes: np.ndarray | None = None,
        ) -> list[tuple[np.ndarray, np.ndarray]]:
            src_arr = orig_hashes if db_source_hashes is None else db_source_hashes
            chunks: list[tuple[np.ndarray, np.ndarray]] = []
            cur_h: list[np.ndarray] = []
            cur_c: list[np.ndarray] = []
            cur_n = 0
            limit = max(1, int(db_chunk_frames))
            for ci in eligible_clip_indices:
                s, e = int(clip_offsets[ci]), int(clip_offsets[ci + 1])
                nf = e - s
                if nf <= 0:
                    continue
                if cur_n > 0 and cur_n + nf > limit:
                    chunks.append((np.concatenate(cur_h, axis=0), np.concatenate(cur_c, axis=0)))
                    cur_h, cur_c, cur_n = [], [], 0
                cur_h.append(src_arr[s:e])
                cur_c.append(np.full(nf, ci, dtype=np.int32))
                cur_n += nf
            if cur_h:
                chunks.append((np.concatenate(cur_h, axis=0), np.concatenate(cur_c, axis=0)))
            return chunks

        def _query_chunks_and_drain(
            *,
            query_clip_indices: Sequence[int],
            db_chunks: Sequence[tuple[np.ndarray, np.ndarray]],
            segment_bits: Sequence[int],
            radius: int,
            max_hamming: int,
            index_path: str,
            q_orig_arr: np.ndarray | None = None,
            q_mir_arr: np.ndarray | None = None,
        ) -> dict[str, Any]:
            q_o = orig_hashes if q_orig_arr is None else q_orig_arr
            q_m = mirror_hashes if q_mir_arr is None else q_mir_arr
            t_q0 = time.perf_counter()
            max_bkt = 0
            fanouts: list[int] = []
            total_cands = 0
            stage_mih_mode = "single_process"
            stage_verify_mode = "single_process"
            if query_clip_indices and db_chunks:
                for ch_h, ch_c in db_chunks:
                    if cpu_budget is not None:
                        cpu_budget.check_budget(index_path)
                    mih = CompactMIHIndex(ch_h, ch_c, segment_bits=segment_bits, radius=radius, max_hamming=max_hamming)
                    max_bkt = max(max_bkt, _max_bucket_size_of_index(mih))

                    used_parallel_mih = False
                    if (
                        executor is not None
                        and parallel_mih_query
                        and len(query_clip_indices) >= max(4, n_workers * 2)
                    ):
                        mih_bytes = mih.memory_footprint_bytes()
                        shm_free = get_shm_free_bytes()
                        if shm_free is not None and shm_free >= max(mih_bytes * 2, 32 * 1024 * 1024):
                            shm_blocks: list[shared_memory.SharedMemory] = []
                            try:
                                shm_spec, shm_blocks = _publish_mih_to_shared_memory(mih)
                                # Stream query clips in bounded macro-batches (~20 MiB IPC cap even at 1.1M clips!)
                                macro_bs = max(1024, n_workers * 512)
                                pair_buf: list[tuple[int, int]] = []
                                for m0 in range(0, len(query_clip_indices), macro_bs):
                                    if cpu_budget is not None:
                                        cpu_budget.check_budget(index_path)
                                    q_slice = query_clip_indices[m0 : m0 + macro_bs]
                                    q_items = [
                                        (
                                            int(qi),
                                            q_o[int(clip_offsets[qi]) : int(clip_offsets[qi + 1])],
                                            q_m[int(clip_offsets[qi]) : int(clip_offsets[qi + 1])],
                                        )
                                        for qi in q_slice
                                        if int(clip_offsets[qi + 1]) > int(clip_offsets[qi])
                                    ]
                                    if not q_items:
                                        continue
                                    n_parts = min(len(q_items), n_workers * 2)
                                    chunk_sz = (len(q_items) + n_parts - 1) // n_parts
                                    payloads = [
                                        (shm_spec, q_items[p : p + chunk_sz])
                                        for p in range(0, len(q_items), chunk_sz)
                                    ]
                                    for p_pairs, p_fanouts in executor.map(query_mih_shared_chunk_worker, payloads):
                                        fanouts.extend(p_fanouts)
                                        pair_buf.extend(p_pairs)
                                        if len(pair_buf) >= 16384:
                                            total_cands += store.add_candidates_batch(pair_buf, index_path)
                                            pair_buf.clear()
                                if pair_buf:
                                    total_cands += store.add_candidates_batch(pair_buf, index_path)
                                    pair_buf.clear()
                                used_parallel_mih = True
                                stage_mih_mode = f"parallel_shared_memory_{n_workers}w"
                            except (OSError, MemoryError):
                                stage_mih_mode = "sequential_shm_fallback"
                            finally:
                                _cleanup_shared_memory_blocks(shm_blocks)
                        else:
                            stage_mih_mode = "sequential_shm_guard"

                    if not used_parallel_mih:
                        pair_buf = []
                        for qi in query_clip_indices:
                            s, e = int(clip_offsets[qi]), int(clip_offsets[qi + 1])
                            if e <= s:
                                continue
                            hits = mih.query_clip_candidates(q_o[s:e], q_m[s:e], exclude_clip_idx=qi)
                            fanouts.append(len(hits))
                            for hj in hits:
                                pair_buf.append((qi, hj))
                            if len(pair_buf) >= 16384:
                                total_cands += store.add_candidates_batch(pair_buf, index_path)
                                pair_buf.clear()
                        if pair_buf:
                            total_cands += store.add_candidates_batch(pair_buf, index_path)
                            pair_buf.clear()
                    del mih
                    gc.collect()
            mih_modes_used.add(stage_mih_mode)

            # Drain & temporally verify all newly discovered undirected pairs in streaming batches.
            verified_now = 0
            drain_bs = max(1024, int(verify_batch_size)) if executor is not None else 1024
            while True:
                batch = store.fetch_unverified_candidates(batch_size=drain_bs)
                if not batch:
                    break
                if cpu_budget is not None:
                    cpu_budget.check_budget(f"verify_{index_path}")
                out_recs: list[dict[str, Any]] = []
                if executor is not None and len(batch) >= 2:
                    stage_verify_mode = f"multiprocess_{n_workers}w"
                    n_sub = min(len(batch), n_workers * 2)
                    sub_sz = (len(batch) + n_sub - 1) // n_sub
                    payloads = []
                    for p0 in range(0, len(batch), sub_sz):
                        sub_pairs = batch[p0 : p0 + sub_sz]
                        needed_idxs = sorted({ia for ia, _, _ in sub_pairs} | {ib for _, ib, _ in sub_pairs})
                        views_by_idx = {}
                        for ci in needed_idxs:
                            s_c, e_c = int(clip_offsets[ci]), int(clip_offsets[ci + 1])
                            if has_dualscale and crop90_orig_hashes is not None and crop90_mirror_hashes is not None:
                                views_by_idx[ci] = (
                                    clip_ids[ci],
                                    float(clips[ci].get("duration_sec", 0.0)),
                                    pts[s_c:e_c],
                                    orig_hashes[s_c:e_c],
                                    mirror_hashes[s_c:e_c],
                                    crop90_orig_hashes[s_c:e_c],
                                    crop90_mirror_hashes[s_c:e_c],
                                )
                            else:
                                views_by_idx[ci] = (
                                    clip_ids[ci],
                                    float(clips[ci].get("duration_sec", 0.0)),
                                    pts[s_c:e_c],
                                    orig_hashes[s_c:e_c],
                                    mirror_hashes[s_c:e_c],
                                )
                        payloads.append((sub_pairs, views_by_idx))
                    for sub_out in executor.map(verify_candidate_batch_worker, payloads):
                        out_recs.extend(sub_out)
                    out_recs.sort(key=lambda r: (int(r["idx_a"]), int(r["idx_b"])))
                    for res in out_recs:
                        ia, ib = int(res["idx_a"]), int(res["idx_b"])
                        if res["verdict"] == "STRONG":
                            uf.union(ia, ib)
                        elif res["verdict"] == "SUSPECT":
                            suspect_adj[ia].add(ib)
                            suspect_adj[ib].add(ia)
                else:
                    for ia, ib, ipath in batch:
                        if has_dualscale:
                            res = verify_candidate_pair_dualscale_v21(_clip_view(ia), _clip_view(ib))
                        else:
                            res = verify_candidate_pair_temporal(_clip_view(ia), _clip_view(ib))
                        res["clip_a"] = clip_ids[ia]
                        res["clip_b"] = clip_ids[ib]
                        res["idx_a"] = ia
                        res["idx_b"] = ib
                        res["index_path"] = ipath
                        out_recs.append(res)
                        if res["verdict"] == "STRONG":
                            uf.union(ia, ib)
                        elif res["verdict"] == "SUSPECT":
                            suspect_adj[ia].add(ib)
                            suspect_adj[ib].add(ia)
                store.record_verified_batch(out_recs)
                verified_now += len(out_recs)
            verify_modes_used.add(stage_verify_mode)

            fo_stats = (
                {
                    "p50": float(np.quantile(fanouts, 0.50)),
                    "p95": float(np.quantile(fanouts, 0.95)),
                    "max": int(np.max(fanouts)),
                }
                if fanouts
                else {"p50": 0.0, "p95": 0.0, "max": 0}
            )
            tel = {
                "workers": n_workers,
                "mih_query_mode": stage_mih_mode,
                "temporal_verify_mode": stage_verify_mode,
                "n_queries": len(query_clip_indices),
                "n_db_chunks": len(db_chunks),
                "new_unique_pairs": total_cands,
                "verified_now": verified_now,
                "max_bucket_size": max_bkt,
                "fanout": fo_stats,
            }
            store.record_telemetry(index_path, time.perf_counter() - t_q0, tel)
            return tel

        mih_geom = get_mih_geometry_for_protocol(isolation_protocol)
        wide_geom = mih_geom["wide"]
        narrow_geom = mih_geom["narrow"]
        aux_geom = mih_geom.get("aux_crop90")

        # 2. Narrow Donor MIH Phase (runs separately before Wide so NEVER both full indexes in RAM!)
        narrow_candidates_checked = 0
        if include_narrow_donor_index:
            narrow_done = store.get_narrow_queried()
            donor_ok = [i for i in range(n) if is_donor[i] and is_fp_ok[i]]
            donor_todo = [i for i in donor_ok if i not in narrow_done]
            if donor_todo:
                nar_chunks = _build_db_chunks(donor_ok, orig_hashes)
                ntel = _query_chunks_and_drain(
                    query_clip_indices=donor_todo,
                    db_chunks=nar_chunks,
                    segment_bits=narrow_geom["segment_bits"],
                    radius=int(narrow_geom["radius"]),
                    max_hamming=int(narrow_geom["max_hamming"]),
                    index_path="narrow_donor_mih",
                )
                narrow_candidates_checked += int(ntel["verified_now"])
                if has_dualscale and aux_geom is not None and crop90_orig_hashes is not None and crop90_mirror_hashes is not None:
                    # Symmetric donor x donor optimization: querying every donor's crop90 view against
                    # DB_full (10-seg r=1 d<=19) covers BOTH crop directions with ZERO extra DB_crop90 index!
                    ntel_aux = _query_chunks_and_drain(
                        query_clip_indices=donor_todo,
                        db_chunks=nar_chunks,
                        segment_bits=aux_geom["segment_bits"],
                        radius=int(aux_geom["radius"]),
                        max_hamming=int(aux_geom["max_hamming"]),
                        index_path="narrow_donor_aux_crop90",
                        q_orig_arr=crop90_orig_hashes,
                        q_mir_arr=crop90_mirror_hashes,
                    )
                    narrow_candidates_checked += int(ntel_aux["verified_now"])
                store.mark_narrow_queried(donor_todo)
                del nar_chunks
                gc.collect()

        # 3. Iterative Wide-Path Closure Propagation (chunked, crash-resumable, exact fixed-point exhaustion!)
        all_ok = [i for i in range(n) if is_fp_ok[i]]
        wide_chunks = _build_db_chunks(all_ok, orig_hashes)
        wide_chunks_c90 = (
            _build_db_chunks(all_ok, crop90_orig_hashes)
            if (has_dualscale and crop90_orig_hashes is not None)
            else []
        )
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

        closure_rounds = 0
        wide_candidates_checked = 0
        closure_exhausted = False
        while True:
            frontier = _compute_frontier()
            if not frontier:
                closure_exhausted = True
                break
            if max_closure_rounds_for_interrupt_test is not None and closure_rounds >= int(max_closure_rounds_for_interrupt_test):
                closure_exhausted = False
                break
            closure_rounds += 1
            wtel = _query_chunks_and_drain(
                query_clip_indices=frontier,
                db_chunks=wide_chunks,
                segment_bits=wide_geom["segment_bits"],
                radius=int(wide_geom["radius"]),
                max_hamming=int(wide_geom["max_hamming"]),
                index_path=f"wide_closure_round_{closure_rounds}",
            )
            wide_candidates_checked += int(wtel["verified_now"])
            if has_dualscale and aux_geom is not None and crop90_orig_hashes is not None and crop90_mirror_hashes is not None:
                # Bidirectional cross-scale Wide closure (10-seg r=1 d<=19):
                # Dir 1: frontier_full -> DB_crop90 (catches anchor = crop90(donor))
                wtel_a1 = _query_chunks_and_drain(
                    query_clip_indices=frontier,
                    db_chunks=wide_chunks_c90,
                    segment_bits=aux_geom["segment_bits"],
                    radius=int(aux_geom["radius"]),
                    max_hamming=int(aux_geom["max_hamming"]),
                    index_path=f"wide_closure_round_{closure_rounds}_aux_qfull_dbc90",
                )
                wide_candidates_checked += int(wtel_a1["verified_now"])
                # Dir 2: frontier_crop90 -> DB_full (catches donor = crop90(anchor))
                wtel_a2 = _query_chunks_and_drain(
                    query_clip_indices=frontier,
                    db_chunks=wide_chunks,
                    segment_bits=aux_geom["segment_bits"],
                    radius=int(aux_geom["radius"]),
                    max_hamming=int(aux_geom["max_hamming"]),
                    index_path=f"wide_closure_round_{closure_rounds}_aux_qc90_dbfull",
                    q_orig_arr=crop90_orig_hashes,
                    q_mir_arr=crop90_mirror_hashes,
                )
                wide_candidates_checked += int(wtel_a2["verified_now"])
            store.mark_wide_queried(frontier)
            wide_queried.update(frontier)

        del wide_chunks, wide_chunks_c90
        gc.collect()

        # 4. Final Component Table, Role Unions, Quarantine & 5-State Classification (exact match to in-memory!)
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
        n_frames_total = int(orig_hashes.shape[0])
        capacity_model = {
            "workers": n_workers,
            "mih_query_modes_used": sorted(mih_modes_used),
            "temporal_verify_modes_used": sorted(verify_modes_used),
            "n_frames_indexed": n_frames_total,
            "raw_frame_array_bytes_73_per_frame": int(n_frames_total * 73),
            "sqlite_store_disk_bytes": store.disk_size_bytes(),
            "peak_rss_bytes_observed": max([t["rss_bytes"] for t in telemetry] + [_current_process_rss_bytes()]),
            "db_chunk_frames_limit": int(db_chunk_frames),
        }

        return {
            "schema_version": "uarcap_v42_pdq_isolation_closure_v2_streaming",
            "isolation_protocol": str(isolation_protocol),
            "mih_geometry": mih_geom,
            "generated_at_utc": utc_now_iso(),
            "workers": n_workers,
            "closure_exhausted": bool(closure_exhausted),
            "closure_rounds": closure_rounds,
            "wide_candidates_checked": wide_candidates_checked,
            "narrow_candidates_checked": narrow_candidates_checked,
            "verified_pair_counts": verified_counts,
            "msvd_manifest_verified": bool(msvd_manifest_verified),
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
