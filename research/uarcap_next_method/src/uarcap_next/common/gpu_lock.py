"""Shared GPU Lock Protocol, V3 RESEARCH_HOLD Compatibility, and OOM-Safe Batch Helper.

Guarantees:
- Uses the exact shared `/home/bn/videoufo_research/gpu.lock` via `fcntl.flock` on Linux.
- NEVER deletes, unlinks, or bypasses `gpu.lock`.
- NEVER preempts an active V3 selective worker; GPU stages wait until V3 is in `RESEARCH_HOLD`
  (or V3 worker singleton lock is free) AND `gpu.lock` is legitimately acquired.
- Maintains an independent singleton lock (`next_method_singleton.lock`) and independent
  hold receipt (`NEXT_METHOD_RESEARCH_HOLD.json`) inside the new runtime root so legacy V3
  artifacts and `RESEARCH_HOLD.json` are never touched.
"""

from __future__ import annotations

import contextlib
import os
import time
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

from .atomic_io import atomic_write_json, load_json, utc_now_iso

T = TypeVar("T")

DEFAULT_SHARED_GPU_LOCK = Path("/home/bn/videoufo_research/gpu.lock")
DEFAULT_V3_RUNTIME_ROOT = Path("/home/bn/uarcap_v3_runtime")


def write_next_heartbeat(
    runtime_root: Path,
    *,
    activity: str,
    task_id: str | None = None,
    progress_done: int | None = None,
    progress_total: int | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "schema": "uarcap_next.heartbeat.v1",
        "epoch": time.time(),
        "utc": utc_now_iso(),
        "pid": os.getpid(),
        "activity": activity,
        "task_id": task_id,
    }
    if progress_done is not None:
        payload["progress_done"] = int(progress_done)
    if progress_total is not None:
        payload["progress_total"] = int(progress_total)
    if extra:
        payload["extra"] = extra
    atomic_write_json(Path(runtime_root) / "NEXT_METHOD_HEARTBEAT.json", payload)


def check_v3_production_safe_for_gpu(v3_runtime_root: Path = DEFAULT_V3_RUNTIME_ROOT) -> dict[str, Any]:
    """Read-only check confirming legacy V3 worker is in RESEARCH_HOLD or not holding singleton lock."""
    v3 = Path(v3_runtime_root)
    if not v3.exists():
        return {"v3_dir_present": False, "safe_to_acquire_gpu": True, "reason": "v3_runtime_root_not_present"}
    hold_p = v3 / "RESEARCH_HOLD.json"
    maint_p = v3 / "MAINTENANCE_WINDOW.json"
    v3_lock = v3 / "v3_worker_singleton.lock"
    singleton_free = True
    if v3_lock.exists():
        fh = open(v3_lock, "a+", encoding="utf-8")
        try:
            try:
                import fcntl  # type: ignore

                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    singleton_free = True
                except BlockingIOError:
                    singleton_free = False
            except ImportError:
                singleton_free = True
        finally:
            fh.close()
    v3_hold = load_json(hold_p) if hold_p.is_file() else None
    return {
        "v3_dir_present": True,
        "v3_research_hold_present": v3_hold is not None,
        "v3_maintenance_present": maint_p.is_file(),
        "v3_worker_singleton_free": singleton_free,
        "safe_to_acquire_gpu": bool(singleton_free),
        "reason": "v3_in_research_hold" if (v3_hold is not None and singleton_free) else ("v3_worker_idle" if singleton_free else "v3_worker_actively_running"),
    }


@contextlib.contextmanager
def acquire_next_method_singleton(runtime_root: Path) -> Iterator[bool]:
    """Exclusive singleton lock strictly isolated inside the new next-method runtime root."""
    lp = Path(runtime_root) / "next_method_singleton.lock"
    lp.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lp, "a+", encoding="utf-8")
    acquired = False
    try:
        try:
            import fcntl  # type: ignore

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except BlockingIOError:
                acquired = False
        except ImportError:
            try:
                import msvcrt  # type: ignore

                fh.seek(0)
                if lp.stat().st_size == 0:
                    fh.write(" ")
                    fh.flush()
                fh.seek(0)
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    acquired = True
                except OSError:
                    acquired = False
            except Exception:
                acquired = True
        yield acquired
    finally:
        if acquired:
            try:
                import fcntl  # type: ignore

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except ImportError:
                try:
                    import msvcrt  # type: ignore

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                except Exception:
                    pass
            except Exception:
                pass
        fh.close()


@contextlib.contextmanager
def acquire_shared_gpu_lock(
    *,
    lock_path: Path = DEFAULT_SHARED_GPU_LOCK,
    runtime_root: Path,
    task_id: str,
    v3_runtime_root: Path | None = DEFAULT_V3_RUNTIME_ROOT,
    require_v3_idle: bool = True,
    timeout_sec: float = 14400.0,
    poll_sec: float = 10.0,
) -> Iterator[None]:
    """Acquire shared `/home/bn/videoufo_research/gpu.lock` without preempting V3 or deleting the lock."""
    lp = Path(lock_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + float(timeout_sec)

    if require_v3_idle and v3_runtime_root is not None:
        while True:
            chk = check_v3_production_safe_for_gpu(v3_runtime_root)
            if chk["safe_to_acquire_gpu"]:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for V3 worker to finish before {task_id}: {chk}")
            write_next_heartbeat(runtime_root, activity="WAITING_V3_RESEARCH_HOLD", task_id=task_id, extra=chk)
            time.sleep(poll_sec)

    fh = open(lp, "a+", encoding="utf-8")
    locked = False
    try:
        try:
            import fcntl  # type: ignore

            write_next_heartbeat(runtime_root, activity="WAITING_SHARED_GPU_LOCK", task_id=task_id)
            while True:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting on shared GPU lock {lp} for {task_id}")
                    write_next_heartbeat(runtime_root, activity="WAITING_SHARED_GPU_LOCK", task_id=task_id)
                    time.sleep(poll_sec)
        except ImportError:
            pass
        write_next_heartbeat(runtime_root, activity="GPU_ACTIVE", task_id=task_id)
        yield
    finally:
        if locked:
            try:
                import fcntl  # type: ignore

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
        fh.close()


def run_with_oom_batch_backoff(
    fn: Callable[[int], T],
    *,
    initial_batch_size: int = 1,
    min_batch_size: int = 1,
) -> tuple[T, int]:
    """Execute a GPU callable with deterministic halving on CUDA OOM (never alters scientific semantics)."""
    bs = max(min_batch_size, int(initial_batch_size))
    while True:
        try:
            return fn(bs), bs
        except RuntimeError as exc:
            msg = str(exc).lower()
            is_oom = ("out of memory" in msg) or ("cuda error: out of memory" in msg)
            if (not is_oom) or bs <= min_batch_size:
                raise
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            bs = max(min_batch_size, bs // 2)


def write_heartbeat(
    heartbeat_path: str | Path,
    *,
    task_id: str,
    phase: str,
    status: str,
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "schema": "uarcap_next.heartbeat.v1",
        "epoch": time.time(),
        "utc": utc_now_iso(),
        "pid": os.getpid(),
        "task_id": task_id,
        "phase": phase,
        "status": status,
    }
    if extra:
        payload["extra"] = extra
    atomic_write_json(heartbeat_path, payload)


def check_v3_research_hold_and_lock(
    *,
    v3_hold_path: str | Path | None = None,
    v3_worker_lock_path: str | Path | None = None,
    shared_gpu_lock_path: str | Path = DEFAULT_SHARED_GPU_LOCK,
) -> dict[str, Any]:
    """Read-only coordination check verifying V3 RESEARCH_HOLD is active & V3 lock is free."""
    hold_exists = bool(v3_hold_path and Path(v3_hold_path).is_file())
    hold_status = None
    if hold_exists and v3_hold_path is not None:
        try:
            hold_data = load_json(v3_hold_path)
            hold_status = str(hold_data.get("status", "PRESENT"))
        except Exception:
            hold_status = "UNREADABLE"

    v3_lock_free = True
    if v3_worker_lock_path and Path(v3_worker_lock_path).exists():
        fh = open(v3_worker_lock_path, "a+", encoding="utf-8")
        try:
            try:
                import fcntl  # type: ignore

                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    v3_lock_free = True
                except BlockingIOError:
                    v3_lock_free = False
            except ImportError:
                v3_lock_free = True
        finally:
            fh.close()

    safe = bool(hold_exists and v3_lock_free)
    return {
        "v3_research_hold_exists": hold_exists,
        "v3_research_hold_status": hold_status,
        "v3_worker_lock_free": v3_lock_free,
        "shared_gpu_lock_path": str(shared_gpu_lock_path),
        "safe_for_next_method_gpu": safe,
    }


class SharedGPULock:
    """Context-manager wrapper for non-destructive shared `/home/bn/videoufo_research/gpu.lock`."""

    def __init__(self, lock_path: str | Path = DEFAULT_SHARED_GPU_LOCK, *, owner_tag: str = "uarcap_next") -> None:
        self.lock_path = Path(lock_path)
        self.owner_tag = owner_tag
        self._fh: Any = None
        self._acquired = False

    def __enter__(self) -> "SharedGPULock":
        return self

    def acquire_nonblocking(self) -> bool:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.lock_path, "a+", encoding="utf-8")
        try:
            import fcntl  # type: ignore

            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._acquired = True
            except BlockingIOError:
                self._acquired = False
        except ImportError:
            # Windows offline unit-test fallback (non-destructive file handle)
            self._acquired = True
        return self._acquired

    def release(self) -> None:
        if self._fh is not None:
            if self._acquired:
                try:
                    import fcntl  # type: ignore

                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None
            self._acquired = False

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


class WorkerSingletonLock:
    """Context-manager wrapper for isolated `next_method_singleton.lock`."""

    def __init__(self, lock_path: str | Path) -> None:
        self.lock_path = Path(lock_path)
        self._cm: Any = None
        self._acquired = False

    def __enter__(self) -> "WorkerSingletonLock":
        return self

    def acquire(self) -> bool:
        self._cm = acquire_next_method_singleton(self.lock_path.parent)
        self._acquired = bool(self._cm.__enter__())
        return self._acquired

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._cm is not None:
            self._cm.__exit__(exc_type, exc_val, exc_tb)
            self._cm = None
            self._acquired = False


class TaskBudgetGuard:
    """Real-time intra-task GPU wall-clock budget guard (P1-8).

    Checked at sample boundaries inside long GPU tasks (B1, B2, A1, C1, asset prep) so a
    stage approaching its allocated limit flushes its JSONL checkpoint and exits cleanly
    with `DEFERRED_BY_BUDGET` rather than overrunning overnight GPU limits.
    """

    def __init__(
        self,
        max_gpu_hours: float,
        *,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_gpu_hours = max(0.0, float(max_gpu_hours))
        self.max_seconds = self.max_gpu_hours * 3600.0
        self._clock = clock_fn
        self._start = float(clock_fn())

    def elapsed_seconds(self) -> float:
        return max(0.0, float(self._clock()) - self._start)

    def elapsed_hours(self) -> float:
        return self.elapsed_seconds() / 3600.0

    def remaining_seconds(self) -> float:
        return max(0.0, self.max_seconds - self.elapsed_seconds())

    def is_exceeded(self) -> bool:
        return self.elapsed_seconds() >= self.max_seconds


def wait_for_v3_and_gpu_lock(
    *,
    v3_hold_path: str | Path | None,
    v3_worker_lock_path: str | Path | None,
    shared_gpu_lock_path: str | Path,
    heartbeat_path: str | Path | None = None,
    task_id: str = "gpu_stage",
    poll_sec: float = 30.0,
    timeout_sec: float = 14400.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> tuple[SharedGPULock | None, dict[str, Any]]:
    """Wait safely (WAITING state, never permanent BLOCKED) while V3 holds GPU, then acquire lock.

    Never preempts V3 Worker, never deletes `gpu.lock`. Returns `(acquired_lock, info)` on
    success or `(None, info)` only if `timeout_sec` expires.
    """
    t0 = float(clock_fn())
    deadline = t0 + float(timeout_sec)
    n_wait_cycles = 0

    while True:
        coord = check_v3_research_hold_and_lock(
            v3_hold_path=v3_hold_path,
            v3_worker_lock_path=v3_worker_lock_path,
            shared_gpu_lock_path=shared_gpu_lock_path,
        )
        if coord["safe_for_next_method_gpu"]:
            lock = SharedGPULock(shared_gpu_lock_path, owner_tag=f"uarcap_next::{task_id}")
            if lock.acquire_nonblocking():
                return lock, {
                    "acquired": True,
                    "waited_cycles": n_wait_cycles,
                    "waited_sec": round(max(0.0, float(clock_fn()) - t0), 3),
                    "coord": coord,
                }
            lock.release()

        now = float(clock_fn())
        if now >= deadline:
            return None, {
                "acquired": False,
                "reason": "timeout_waiting_for_v3_hold_or_gpu_lock",
                "waited_cycles": n_wait_cycles,
                "waited_sec": round(max(0.0, now - t0), 3),
                "coord": coord,
            }

        n_wait_cycles += 1
        if heartbeat_path is not None:
            write_heartbeat(
                heartbeat_path,
                task_id=task_id,
                phase="WAITING",
                status="WAITING_FOR_V3_AND_GPU_LOCK",
                extra={"waited_cycles": n_wait_cycles, "coord": coord},
            )
        sleep_fn(min(poll_sec, max(0.0, deadline - now)))
