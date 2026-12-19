"""Multiprocess CPU Acceleration Runtime, Resource Telemetry & Auto Worker Selector (V4.2).

Designed for 32-core / 93 GiB Linux server + identical Windows laptop testing:
- Supports configurable worker counts in `{1, 2, 4, 8, 16, 24}` with strict single-thread
  decoding & BLAS inside every worker process (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`,
  PyAV `thread_type="NONE"`, `thread_count=1`).
- Uses `multiprocessing.get_context("spawn")` so workers NEVER fork/CoW-duplicate the
  multi-gigabyte coordinator manifest and NEVER hit FFmpeg/PyAV fork-unsafety.
- Tracks exact OS PIDs for true coordinator + worker aggregate RSS measurement,
  hard per-clip timeout termination, single-worker crash detection & bounded retry,
  Linux `/proc/stat` iowait telemetry, and `/dev/shm` headroom guards.
- Provides deterministic `select_optimal_safe_workers(...)` to choose the highest-throughput
  resource-safe worker count from real server sweep measurements.
"""

from __future__ import annotations

import ctypes
import multiprocessing
import os
import queue
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

ALLOWED_WORKER_COUNTS: tuple[int, ...] = (1, 2, 4, 8, 16, 24)
DEFAULT_WORKER_SWEEP_COUNTS: tuple[int, ...] = (1, 2, 4, 8, 16, 24)


def validate_workers(workers: int) -> int:
    """Validate that worker count is one of `{1, 2, 4, 8, 16, 24}`."""
    try:
        w = int(workers)
    except Exception as exc:
        raise ValueError(f"Invalid workers={workers!r}; allowed values: {ALLOWED_WORKER_COUNTS}") from exc
    if w not in ALLOWED_WORKER_COUNTS:
        raise ValueError(f"Unsupported workers={w}; allowed values: {ALLOWED_WORKER_COUNTS}")
    return w


def validate_worker_sweep_counts(worker_counts: Sequence[int]) -> list[int]:
    """Validate, deduplicate, and sort ascending worker sweep counts."""
    if not worker_counts:
        raise ValueError("worker_counts must be non-empty")
    return sorted({validate_workers(w) for w in worker_counts})


def enforce_single_thread_worker_env() -> None:
    """Force single-threaded BLAS/OpenMP/FFmpeg inside each spawned worker process BEFORE NumPy/PyAV import."""
    for env_key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "OPENCV_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[env_key] = "1"


# ---------------------------------------------------------------------------
# Cross-Platform Host RAM, Process-Tree RSS, Linux iowait & /dev/shm Telemetry
# ---------------------------------------------------------------------------

def get_host_resources() -> dict[str, Any]:
    """Read real host CPU count and total/available RAM bytes (Linux `/proc/meminfo` or Windows API)."""
    cpu_count = int(os.cpu_count() or 1)
    total_ram = 0
    avail_ram = 0

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            vals: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split(":")
                if len(parts) == 2:
                    key = parts[0].strip()
                    toks = parts[1].strip().split()
                    if toks and toks[0].isdigit():
                        vals[key] = int(toks[0]) * 1024
            total_ram = int(vals.get("MemTotal", 0))
            avail_ram = int(vals.get("MemAvailable", vals.get("MemFree", 0)))
        except Exception:
            pass
    elif os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(ms)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                total_ram = int(ms.ullTotalPhys)
                avail_ram = int(ms.ullAvailPhys)
        except Exception:
            pass

    return {
        "cpu_count": cpu_count,
        "total_ram_bytes": total_ram,
        "available_ram_bytes": avail_ram,
        "total_ram_gib": round(total_ram / (1024.0**3), 3) if total_ram > 0 else None,
        "available_ram_gib": round(avail_ram / (1024.0**3), 3) if avail_ram > 0 else None,
    }


def get_pid_rss_bytes(pid: int) -> int:
    """Best-effort live RSS in bytes for a single OS PID (Linux `/proc/<pid>/status` or Windows PSAPI)."""
    proc_status = Path(f"/proc/{int(pid)}/status")
    if proc_status.exists():
        try:
            for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    toks = line.split()
                    if len(toks) >= 2 and toks[1].isdigit():
                        return int(toks[1]) * 1024
        except Exception:
            return 0
    if os.name == "nt":
        try:
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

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

            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            if int(pid) == os.getpid():
                hproc = k32.GetCurrentProcess()
                close_handle = False
            else:
                hproc = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
                close_handle = True
            if not hproc:
                return 0
            try:
                counters = _PROCESS_MEMORY_COUNTERS()
                counters.cb = ctypes.sizeof(counters)
                if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
                    return int(counters.WorkingSetSize)
            finally:
                if close_handle:
                    k32.CloseHandle(hproc)
        except Exception:
            return 0
    return 0


def get_process_tree_rss_bytes(worker_pids: Sequence[int] = ()) -> dict[str, int]:
    """Measure live coordinator RSS, aggregate worker RSS, and combined process-tree RSS in bytes."""
    coord_rss = get_pid_rss_bytes(os.getpid())
    workers_rss = 0
    alive_count = 0
    seen: set[int] = {os.getpid()}
    for pid in worker_pids:
        if pid is None:
            continue
        p_int = int(pid)
        if p_int <= 0 or p_int in seen:
            continue
        seen.add(p_int)
        r = get_pid_rss_bytes(p_int)
        if r > 0:
            workers_rss += r
            alive_count += 1
    return {
        "coordinator_rss_bytes": int(coord_rss),
        "workers_rss_bytes": int(workers_rss),
        "total_rss_bytes": int(coord_rss + workers_rss),
        "measured_workers": alive_count,
    }


def read_linux_cpu_iowait_ticks() -> tuple[int, int] | None:
    """Read `(iowait_ticks, total_ticks)` from Linux `/proc/stat`, or `None` on non-Linux hosts."""
    stat_p = Path("/proc/stat")
    if not stat_p.exists():
        return None
    try:
        first = stat_p.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
        parts = first.split()
        if len(parts) >= 6 and parts[0] == "cpu":
            nums = [int(x) for x in parts[1:] if x.isdigit()]
            if len(nums) >= 5:
                return int(nums[4]), int(sum(nums))
    except Exception:
        pass
    return None


def compute_iowait_pct(
    start_ticks: tuple[int, int] | None,
    end_ticks: tuple[int, int] | None,
) -> float | None:
    if start_ticks is None or end_ticks is None:
        return None
    d_io = int(end_ticks[0]) - int(start_ticks[0])
    d_tot = int(end_ticks[1]) - int(start_ticks[1])
    if d_tot <= 0 or d_io < 0:
        return None
    return round(100.0 * float(d_io) / float(d_tot), 3)


def get_shm_free_bytes() -> int | None:
    """Check free shared-memory headroom (`/dev/shm` on Linux, available RAM on Windows)."""
    shm_dir = Path("/dev/shm")
    if shm_dir.exists():
        try:
            return int(shutil.disk_usage(str(shm_dir)).free)
        except Exception:
            return None
    hr = get_host_resources()
    avail = int(hr.get("available_ram_bytes", 0))
    return avail if avail > 0 else None


# ---------------------------------------------------------------------------
# Spawned Worker Targets (Top-Level Picklable, Zero Full-Manifest Loading!)
# ---------------------------------------------------------------------------

def _fingerprint_worker_loop(
    worker_id: int,
    in_q: Any,
    out_q: Any,
    backend_mode: str,
    precomputed_tc_digest: str,
    decode_fn: Any = None,
    isolation_protocol: str = "v1_pdq256",
) -> None:
    """Spawned worker loop: strict single-threaded decoding + compact binary PDQ/PDQ-X return.

    NEVER reads the full media manifest; receives only tiny per-clip tuples over IPC.
    """
    enforce_single_thread_worker_env()
    import numpy as np

    from .media_pdq_fingerprint import extract_clip_pdq_fingerprint

    while True:
        try:
            msg = in_q.get()
        except (EOFError, OSError):
            break
        if msg is None:
            break

        idx_pos, clip_id, file_path, source_key, roles, per_clip_timeout_sec = msg
        t_w0 = time.perf_counter()
        t_c0 = time.process_time()
        try:
            rec = extract_clip_pdq_fingerprint(
                clip_id=clip_id,
                video_path=file_path,
                source_key=source_key,
                roles=roles,
                backend_mode=backend_mode,
                isolation_protocol=isolation_protocol,
                per_clip_timeout_sec=per_clip_timeout_sec,
                decode_fn=decode_fn,
                precomputed_toolchain_digest=precomputed_tc_digest,
            )
            frames = rec.get("frames", [])
            n_fr = len(frames)
            has_c90 = isolation_protocol == "v2_1_pdqx"
            if n_fr > 0:
                if has_c90:
                    packed = (
                        np.stack([np.asarray(fr["orig_bytes"], dtype=np.uint8).reshape(32) for fr in frames], axis=0),
                        np.stack([np.asarray(fr["mirror_bytes"], dtype=np.uint8).reshape(32) for fr in frames], axis=0),
                        np.asarray([float(fr["pts"]) for fr in frames], dtype=np.float32),
                        np.asarray([int(fr["frame_idx"]) for fr in frames], dtype=np.int32),
                        np.asarray([int(fr["quality"]) for fr in frames], dtype=np.uint8),
                        np.stack([np.asarray(fr["crop90_orig_bytes"], dtype=np.uint8).reshape(32) for fr in frames], axis=0),
                        np.stack([np.asarray(fr["crop90_mirror_bytes"], dtype=np.uint8).reshape(32) for fr in frames], axis=0),
                    )
                else:
                    packed = (
                        np.stack([np.asarray(fr["orig_bytes"], dtype=np.uint8).reshape(32) for fr in frames], axis=0),
                        np.stack([np.asarray(fr["mirror_bytes"], dtype=np.uint8).reshape(32) for fr in frames], axis=0),
                        np.asarray([float(fr["pts"]) for fr in frames], dtype=np.float32),
                        np.asarray([int(fr["frame_idx"]) for fr in frames], dtype=np.int32),
                        np.asarray([int(fr["quality"]) for fr in frames], dtype=np.uint8),
                    )
            else:
                if has_c90:
                    packed = (
                        np.zeros((0, 32), dtype=np.uint8),
                        np.zeros((0, 32), dtype=np.uint8),
                        np.zeros((0,), dtype=np.float32),
                        np.zeros((0,), dtype=np.int32),
                        np.zeros((0,), dtype=np.uint8),
                        np.zeros((0, 32), dtype=np.uint8),
                        np.zeros((0, 32), dtype=np.uint8),
                    )
                else:
                    packed = (
                        np.zeros((0, 32), dtype=np.uint8),
                        np.zeros((0, 32), dtype=np.uint8),
                        np.zeros((0,), dtype=np.float32),
                        np.zeros((0,), dtype=np.int32),
                        np.zeros((0,), dtype=np.uint8),
                    )
            rec["frames"] = []
            rec["_packed_frames"] = packed
            clip_wall = max(0.0, time.perf_counter() - t_w0)
            clip_cpu = max(0.0, time.process_time() - t_c0)
            out_q.put((worker_id, "OK", idx_pos, rec, clip_wall, clip_cpu))
        except TimeoutError as exc:
            clip_wall = max(0.0, time.perf_counter() - t_w0)
            clip_cpu = max(0.0, time.process_time() - t_c0)
            out_q.put((worker_id, "TIMEOUT", idx_pos, clip_id, str(exc), clip_wall, clip_cpu))
        except Exception as exc:
            clip_wall = max(0.0, time.perf_counter() - t_w0)
            clip_cpu = max(0.0, time.process_time() - t_c0)
            out_q.put((worker_id, "ERROR", idx_pos, clip_id, str(exc), clip_wall, clip_cpu))


class ManagedFingerprintPool:
    """Coordinator-owned spawned worker pool with exact PID tracking, hard timeout & crash recovery."""

    def __init__(
        self,
        *,
        workers: int,
        backend_mode: str,
        precomputed_tc_digest: str,
        decode_fn: Any = None,
        isolation_protocol: str = "v1_pdq256",
    ) -> None:
        self.workers = validate_workers(workers)
        self.backend_mode = str(backend_mode)
        self.precomputed_tc_digest = str(precomputed_tc_digest)
        self.decode_fn = decode_fn
        self.isolation_protocol = str(isolation_protocol)
        self.ctx = multiprocessing.get_context("spawn")
        self.out_q = self.ctx.Queue(maxsize=max(64, self.workers * 4))
        self.in_qs: dict[int, Any] = {}
        self.procs: dict[int, Any] = {}
        self.in_flight: dict[int, dict[str, Any]] = {}

    def start(self) -> None:
        for wid in range(self.workers):
            self._spawn_worker(wid)

    def _spawn_worker(self, wid: int) -> None:
        q_in = self.ctx.Queue(maxsize=4)
        p = self.ctx.Process(
            target=_fingerprint_worker_loop,
            args=(
                wid,
                q_in,
                self.out_q,
                self.backend_mode,
                self.precomputed_tc_digest,
                self.decode_fn,
                self.isolation_protocol,
            ),
            daemon=True,
        )
        p.start()
        self.in_qs[wid] = q_in
        self.procs[wid] = p

    def respawn_worker(self, wid: int) -> None:
        self.terminate_worker(wid)
        self._spawn_worker(wid)

    def terminate_worker(self, wid: int) -> None:
        p = self.procs.get(wid)
        if p is not None and p.is_alive():
            p.terminate()
            p.join(timeout=1.5)
            if p.is_alive():
                try:
                    p.kill()
                except Exception:
                    pass
                p.join(timeout=1.0)
        q_in = self.in_qs.get(wid)
        if q_in is not None:
            try:
                q_in.close()
            except Exception:
                pass
        self.in_flight.pop(wid, None)

    def idle_worker_ids(self) -> list[int]:
        return [wid for wid in range(self.workers) if wid not in self.in_flight and self.procs[wid].is_alive()]

    def active_pids(self) -> list[int]:
        return [int(p.pid) for p in self.procs.values() if p is not None and p.is_alive() and p.pid is not None]

    def dispatch(self, wid: int, task_tuple: tuple[Any, ...], *, timeout_sec: float) -> None:
        self.in_flight[wid] = {
            "task": task_tuple,
            "dispatched_at": time.monotonic(),
            "timeout_sec": float(timeout_sec),
        }
        self.in_qs[wid].put(task_tuple)

    def poll_result(self, timeout: float = 0.05) -> tuple[Any, ...] | None:
        try:
            msg = self.out_q.get(timeout=timeout)
        except queue.Empty:
            return None
        wid = int(msg[0])
        self.in_flight.pop(wid, None)
        return msg

    def check_dead_or_timed_out_workers(self, hard_grace_sec: float = 3.0) -> tuple[list[tuple[int, dict[str, Any]]], list[tuple[int, dict[str, Any]]]]:
        now = time.monotonic()
        dead: list[tuple[int, dict[str, Any]]] = []
        timed_out: list[tuple[int, dict[str, Any]]] = []
        for wid, meta in list(self.in_flight.items()):
            p = self.procs[wid]
            if not p.is_alive():
                dead.append((wid, meta))
            elif (now - float(meta["dispatched_at"])) > (float(meta["timeout_sec"]) + float(hard_grace_sec)):
                timed_out.append((wid, meta))
        return dead, timed_out

    def close(self, *, graceful_timeout: float = 3.0) -> None:
        for wid, q_in in list(self.in_qs.items()):
            try:
                if self.procs[wid].is_alive():
                    q_in.put_nowait(None)
            except Exception:
                pass
        deadline = time.monotonic() + float(graceful_timeout)
        for wid, p in list(self.procs.items()):
            rem = max(0.05, deadline - time.monotonic())
            p.join(timeout=rem)
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)
                if p.is_alive():
                    try:
                        p.kill()
                    except Exception:
                        pass
                    p.join(timeout=0.5)
        for q_in in self.in_qs.values():
            try:
                q_in.close()
                q_in.cancel_join_thread()
            except Exception:
                pass
        try:
            self.out_q.close()
            self.out_q.cancel_join_thread()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# S4 Multiprocess Workers: Independent Candidate-Pair Verification & Shared-Mem MIH
# ---------------------------------------------------------------------------

def _init_s4_single_thread_worker() -> None:
    enforce_single_thread_worker_env()


def verify_candidate_batch_worker(payload: tuple[list[tuple[int, int, str]], dict[int, tuple[Any, ...]]]) -> list[dict[str, Any]]:
    """Verify an independent batch of candidate `(idx_a, idx_b)` clip pairs using exact temporal alignment
    (or fallback-only dual-scale verification when 7-tuple `v2_1_pdqx` views are provided)."""
    enforce_single_thread_worker_env()
    from .media_near_dup_index import verify_candidate_pair_dualscale_v21, verify_candidate_pair_temporal

    pairs, views_by_idx = payload
    out: list[dict[str, Any]] = []
    view_cache: dict[int, dict[str, Any]] = {}
    has_dualscale = False
    for idx, tup in views_by_idx.items():
        if len(tup) == 7:
            cid, dur, pts_arr, orig_arr, mir_arr, c90_orig_arr, c90_mir_arr = tup
            has_dualscale = True
            view_cache[idx] = {
                "clip_id": cid,
                "duration_sec": dur,
                "pts": pts_arr,
                "orig_hashes": orig_arr,
                "mirror_hashes": mir_arr,
                "crop90_orig_hashes": c90_orig_arr,
                "crop90_mirror_hashes": c90_mir_arr,
            }
        else:
            cid, dur, pts_arr, orig_arr, mir_arr = tup
            view_cache[idx] = {
                "clip_id": cid,
                "duration_sec": dur,
                "pts": pts_arr,
                "orig_hashes": orig_arr,
                "mirror_hashes": mir_arr,
            }

    for ia, ib, ipath in pairs:
        va = view_cache[ia]
        vb = view_cache[ib]
        if has_dualscale:
            res = verify_candidate_pair_dualscale_v21(va, vb)
        else:
            res = verify_candidate_pair_temporal(va, vb)
        res["clip_a"] = va["clip_id"]
        res["clip_b"] = vb["clip_id"]
        res["idx_a"] = int(ia)
        res["idx_b"] = int(ib)
        res["index_path"] = str(ipath)
        out.append(res)
    return out


def query_mih_shared_chunk_worker(
    payload: tuple[dict[str, Any], list[tuple[int, Any, Any]]],
) -> tuple[list[tuple[int, int]], list[int]]:
    """Attach read-only shared-memory CSR MIH arrays and execute vectorized exact recall queries on a query clip slice."""
    enforce_single_thread_worker_env()
    from multiprocessing import shared_memory

    import numpy as np

    from .media_near_dup_index import _query_csr_batch_exact, _radius_xor_masks

    spec, query_items = payload
    segment_bits = tuple(int(b) for b in spec["segment_bits"])
    radius = int(spec["radius"])
    max_hamming = int(spec["max_hamming"])
    xor_masks = [_radius_xor_masks(w, radius) for w in segment_bits]

    opened: list[shared_memory.SharedMemory] = []

    def _attach(desc: Mapping[str, Any]) -> np.ndarray:
        shape = tuple(int(x) for x in desc["shape"])
        dtype = np.dtype(desc["dtype"])
        if desc["name"] is None:
            return np.zeros(shape, dtype=dtype)
        shm = shared_memory.SharedMemory(name=str(desc["name"]))
        opened.append(shm)
        return np.ndarray(shape, dtype=dtype, buffer=shm.buf)

    try:
        db_hashes = _attach(spec["db_hashes"])
        frame_to_clip = _attach(spec["frame_to_clip"])
        n_frames = int(db_hashes.shape[0])
        unique_keys = [_attach(d) for d in spec["unique_keys"]]
        offsets_list = [_attach(d) for d in spec["offsets"]]
        frame_ids_list = [_attach(d) for d in spec["frame_ids"]]

        if n_frames == 0 or not query_items:
            return [], [0] * len(query_items)

        # Deduplicate query hashes across the ENTIRE worker slice so identical frames hit MIH once!
        uniq_rows: list[np.ndarray] = []
        hash_to_uid: dict[bytes, int] = {}
        clip_q_uids: list[tuple[int, list[int]]] = []

        for qi, q_orig, q_mir in query_items:
            uids: list[int] = []
            seen_local: set[int] = set()
            for arr in (q_orig, q_mir):
                if arr is None or arr.shape[0] == 0:
                    continue
                a2 = np.ascontiguousarray(arr, dtype=np.uint8).reshape(-1, 32)
                for r in range(a2.shape[0]):
                    rb = a2[r].tobytes()
                    uid = hash_to_uid.get(rb)
                    if uid is None:
                        uid = len(uniq_rows)
                        hash_to_uid[rb] = uid
                        uniq_rows.append(a2[r])
                    if uid not in seen_local:
                        seen_local.add(uid)
                        uids.append(uid)
            clip_q_uids.append((int(qi), uids))

        if not uniq_rows:
            return [], [0] * len(query_items)

        q_mat = np.stack(uniq_rows, axis=0)
        q_idx_arr, fids_arr, _dists_arr = _query_csr_batch_exact(
            q_mat,
            db_hashes=db_hashes,
            unique_keys=unique_keys,
            offsets_list=offsets_list,
            frame_ids_list=frame_ids_list,
            segment_bits=segment_bits,
            xor_masks=xor_masks,
            max_hamming=max_hamming,
        )

        # Group matched DB clip IDs by unique query hash id
        uid_to_cids: dict[int, np.ndarray] = {}
        if q_idx_arr.size > 0:
            order = np.argsort(q_idx_arr, kind="mergesort")
            sq = q_idx_arr[order]
            sc = frame_to_clip[fids_arr[order]]
            u_qs, firsts, counts = np.unique(sq, return_index=True, return_counts=True)
            for uq, st, cnt in zip(u_qs.tolist(), firsts.tolist(), counts.tolist()):
                uid_to_cids[int(uq)] = np.unique(sc[st : st + cnt])

        pairs_out: list[tuple[int, int]] = []
        fanouts_out: list[int] = []
        for qi, uids in clip_q_uids:
            hits: set[int] = set()
            for uid in uids:
                c_arr = uid_to_cids.get(uid)
                if c_arr is not None:
                    for c in c_arr.tolist():
                        ci = int(c)
                        if ci != qi:
                            hits.add(ci)
            fanouts_out.append(len(hits))
            for hj in sorted(hits):
                pairs_out.append((qi, hj))
        return pairs_out, fanouts_out
    finally:
        for shm in opened:
            try:
                shm.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Automatic Worker-Count Selector (Throughput + Peak RAM + Disk Bottleneck)
# ---------------------------------------------------------------------------

def select_optimal_safe_workers(
    measurements: Sequence[Mapping[str, Any]],
    *,
    host_total_ram_gib: float,
    host_cpu_count: int,
    max_ram_fraction: float = 0.50,
    min_free_ram_gib: float = 16.0,
    min_marginal_gain_pct: float = 3.0,
    max_iowait_pct: float = 35.0,
    efficiency_margin_pct: float = 3.0,
) -> dict[str, Any]:
    """Deterministically select the highest-efficiency resource-safe worker count from real measurements.

    Evaluates each tested worker count `w` on:
    1. Correctness: `COMPLETE`, `n_ok > 0`, `not all_decodes_failed`, `bit_exact_vs_baseline`,
       zero timeouts, zero worker crashes;
    2. Memory safety: `peak_total_rss_gib <= max_ram_fraction * host_total_ram_gib` AND
       `host_total_ram_gib - peak_total_rss_gib >= min_free_ram_gib`;
    3. CPU & Disk I/O bottleneck guard: flags Linux `iowait > max_iowait_pct`, throughput regression
       below any smaller safe worker count, or marginal throughput plateau `< min_marginal_gain_pct`;
    4. Selection: among all safe candidates, selects the smallest `w` within `efficiency_margin_pct`
       of peak measured throughput to maximize speed while avoiding unnecessary RAM/disk contention.
    """
    rows = sorted([dict(r) for r in measurements], key=lambda x: int(x["workers"]))
    if not rows:
        return {
            "selection_status": "NO_MEASUREMENTS",
            "recommended_workers": None,
            "selection_rationale": "No worker sweep measurements provided.",
            "evaluated_configs": [],
        }

    # Baseline throughput from w=1 if present, else smallest tested w
    base_row = next((r for r in rows if int(r["workers"]) == 1), rows[0])
    base_tps = max(1e-9, float(base_row.get("measured_clips_per_sec", 0.0) or 0.0))

    effective_min_free_ram = min(float(min_free_ram_gib), max(0.0, float(host_total_ram_gib) * (1.0 - float(max_ram_fraction))))
    ram_ceiling_gib = max(0.0, min(float(host_total_ram_gib) * float(max_ram_fraction), float(host_total_ram_gib) - effective_min_free_ram))

    evaluated: list[dict[str, Any]] = []
    best_prev_safe_tps = 0.0
    best_prev_safe_w: int | None = None

    for r in rows:
        w = int(r["workers"])
        tps = float(r.get("measured_clips_per_sec", 0.0) or 0.0)
        peak_rss_gib = float(r.get("peak_total_rss_gib", 0.0) or 0.0)
        ram_frac = (peak_rss_gib / float(host_total_ram_gib)) if host_total_ram_gib > 0 else 0.0
        est_free_ram_gib = max(0.0, float(host_total_ram_gib) - peak_rss_gib) if host_total_ram_gib > 0 else 0.0
        iowait = r.get("avg_iowait_pct")
        iowait_f = float(iowait) if iowait is not None else None

        reasons: list[str] = []
        if str(r.get("status", "")) != "COMPLETE" or int(r.get("n_ok", 0) or 0) <= 0 or bool(r.get("all_decodes_failed", False)):
            reasons.append(f"CAMPAIGN_NOT_COMPLETE_OR_NO_VALID_FP:{r.get('status')}")
        if r.get("bit_exact_vs_baseline") is False:
            reasons.append("BIT_EQUIVALENCE_MISMATCH_VS_SINGLE_PROCESS")
        if int(r.get("n_timeouts", 0) or 0) > 0:
            reasons.append(f"CLIP_TIMEOUTS:{r.get('n_timeouts')}")
        if int(r.get("worker_failures", 0) or 0) > 0:
            reasons.append(f"WORKER_CRASHES:{r.get('worker_failures')}")
        if host_total_ram_gib > 0 and peak_rss_gib > ram_ceiling_gib + 1e-9:
            reasons.append(
                f"MEMORY_CEILING_EXCEEDED:peak={peak_rss_gib:.3f}GiB>limit={ram_ceiling_gib:.3f}GiB"
            )
        if w > int(host_cpu_count) and int(host_cpu_count) > 0:
            reasons.append(f"EXCEEDS_HOST_CPU_CORES:{w}>{host_cpu_count}")
        if iowait_f is not None and iowait_f > float(max_iowait_pct):
            reasons.append(f"DISK_IOWAIT_SATURATED:{iowait_f:.1f}%>{max_iowait_pct:.1f}%")

        marginal_gain_pct: float | None = None
        disk_bottleneck = False
        if best_prev_safe_w is not None and best_prev_safe_tps > 0.0:
            marginal_gain_pct = round(100.0 * (tps - best_prev_safe_tps) / best_prev_safe_tps, 3)
            if tps < best_prev_safe_tps:
                disk_bottleneck = True
                reasons.append(
                    f"THROUGHPUT_REGRESSED_BELOW_W{best_prev_safe_w}:{tps:.3f}<{best_prev_safe_tps:.3f}"
                )
            elif marginal_gain_pct < float(min_marginal_gain_pct):
                disk_bottleneck = True

        if iowait_f is not None and iowait_f > float(max_iowait_pct):
            disk_bottleneck = True

        eligible = len(reasons) == 0 and tps > 0.0
        if eligible and tps > best_prev_safe_tps:
            best_prev_safe_tps = tps
            best_prev_safe_w = w

        speedup = round(tps / base_tps, 4) if tps > 0.0 else 0.0
        efficiency = round(speedup / float(w), 4) if w > 0 else 0.0

        evaluated.append(
            {
                **r,
                "speedup_vs_baseline": speedup,
                "scaling_efficiency": efficiency,
                "peak_ram_fraction": round(ram_frac, 4),
                "estimated_free_ram_gib": round(est_free_ram_gib, 3),
                "marginal_gain_pct_vs_prev_best": marginal_gain_pct,
                "disk_bottleneck_detected": bool(disk_bottleneck),
                "memory_safe": not any("MEMORY_CEILING_EXCEEDED" in x for x in reasons),
                "eligible_for_selection": eligible,
                "rejection_reasons": reasons,
            }
        )

    eligible_rows = [e for e in evaluated if e["eligible_for_selection"]]
    if not eligible_rows:
        return {
            "selection_status": "NO_SAFE_WORKER_CONFIG_FOUND",
            "recommended_workers": None,
            "ram_ceiling_gib": round(ram_ceiling_gib, 3),
            "selection_rationale": "All tested worker configurations failed safety, correctness, or memory/IO constraints.",
            "evaluated_configs": evaluated,
        }

    best_tps = max(float(e["measured_clips_per_sec"]) for e in eligible_rows)
    threshold_tps = best_tps * (1.0 - float(efficiency_margin_pct) / 100.0)
    near_best = [e for e in eligible_rows if float(e["measured_clips_per_sec"]) >= threshold_tps - 1e-12]
    chosen = min(near_best, key=lambda e: int(e["workers"]))

    return {
        "selection_status": "OPTIMAL_SAFE_SELECTED",
        "recommended_workers": int(chosen["workers"]),
        "recommended_measured_clips_per_sec": float(chosen["measured_clips_per_sec"]),
        "recommended_speedup_vs_baseline": float(chosen["speedup_vs_baseline"]),
        "recommended_scaling_efficiency": float(chosen["scaling_efficiency"]),
        "recommended_projected_wall_hours": chosen.get("projected_1101712_wall_hours"),
        "recommended_peak_total_rss_gib": float(chosen.get("peak_total_rss_gib", 0.0)),
        "ram_ceiling_gib": round(ram_ceiling_gib, 3),
        "best_safe_measured_clips_per_sec": round(best_tps, 4),
        "efficiency_margin_pct": float(efficiency_margin_pct),
        "selection_rationale": (
            f"Selected workers={chosen['workers']} ({chosen['measured_clips_per_sec']:.3f} clips/s, "
            f"{chosen['speedup_vs_baseline']:.2f}x vs baseline, peak_rss={chosen.get('peak_total_rss_gib', 0.0):.3f}GiB <= {ram_ceiling_gib:.2f}GiB) "
            f"as smallest safe config within {efficiency_margin_pct:.1f}% of peak safe throughput ({best_tps:.3f} clips/s)."
        ),
        "evaluated_configs": evaluated,
    }
