"""LF-safe atomic JSON/JSONL I/O, SHA-256 hashing, and cooperative GPU/process locking.

All writers force UTF-8 with POSIX LF (`\\n`) line endings so hashes match across
Windows development hosts and Linux BN server deployments.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
from typing import Any, Iterator, Sequence


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, normalize_crlf: bool = False) -> str:
    raw = Path(path).read_bytes()
    if normalize_crlf:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def sha256_file_stream(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Streaming SHA-256 for large files (e.g., checkpoints on server)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupt JSONL line {line_no} in {p}: {exc}") from exc
    return rows


def atomic_write_text(path: Path, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    normalized = text.replace("\r\n", "\n")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(normalized)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)


def atomic_write_json(path: Path, obj: Any, indent: int = 2) -> None:
    atomic_write_text(path, json.dumps(obj, indent=indent, ensure_ascii=False) + "\n")


def atomic_write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    atomic_write_text(path, ("\n".join(lines) + "\n") if lines else "")


def append_jsonl_fsync(path: Path, row: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with p.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def resolve_git_sha(repo_root: Path | None = None, explicit_sha: str | None = None) -> str:
    if explicit_sha and str(explicit_sha).strip():
        return str(explicit_sha).strip()
    target = repo_root or Path(__file__).resolve().parents[4]
    try:
        return subprocess.check_output(
            ["git", "-C", str(target), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except Exception:
        return "UNKNOWN_GIT_SHA"


class FileLockBusyError(RuntimeError):
    """Raised when an exclusive OS file lock is held by another process."""


class GPULockBusyError(FileLockBusyError):
    """Raised when the shared BN GPU lock is held or foreign GPU compute apps are active."""


@dataclass(frozen=True)
class GPULockConfig:
    lock_path: Path
    run_id: str
    gpu_uuid: str | None = None
    require_nvidia_smi_idle: bool = True
    sidecar_dir: Path | None = None


_HELD_LOCKS: dict[str, dict[str, Any]] = {}
_HELD_LOCKS_GUARD = threading.Lock()


def query_nvidia_smi_compute_pids(gpu_uuid: str | None = None) -> tuple[bool, list[str], str]:
    """Read-only non-destructive nvidia-smi query. Never kills processes."""
    cmd = ["nvidia-smi"]
    if gpu_uuid:
        cmd.extend(["-i", gpu_uuid])
    cmd.extend(["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=10)
    except FileNotFoundError:
        return False, [], "nvidia-smi not found"
    except subprocess.CalledProcessError as exc:
        return False, [], f"nvidia-smi error (rc={exc.returncode}): {exc.output.strip()}"
    except Exception as exc:
        return False, [], f"nvidia-smi failed: {exc}"
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    return True, lines, "ok"


def _acquire_os_lock(file_obj: Any) -> None:
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        import fcntl

        try:
            fcntl.flock(file_obj.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise FileLockBusyError("Lock is currently held by another process (fcntl.flock).") from exc
    elif os.name == "nt":
        import msvcrt

        file_obj.seek(0, os.SEEK_END)
        if file_obj.tell() == 0:
            file_obj.write(b" ")
            file_obj.flush()
        file_obj.seek(0)
        try:
            msvcrt.locking(file_obj.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise FileLockBusyError("Lock is currently held by another process (msvcrt).") from exc
    else:
        raise RuntimeError(f"Unsupported OS for file lock: {sys.platform}")


def _release_os_lock(file_obj: Any) -> None:
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        import fcntl

        fcntl.flock(file_obj.fileno(), fcntl.LOCK_UN)
    elif os.name == "nt":
        import msvcrt

        file_obj.seek(0)
        try:
            msvcrt.locking(file_obj.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass


@contextmanager
def acquire_exclusive_file_lock(lock_path: Path) -> Iterator[Path]:
    """Non-blocking single-instance process lock (does not unlink inode on release)."""
    resolved = Path(lock_path).resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    mode = "r+b" if resolved.exists() else "a+b"
    fh = resolved.open(mode)
    locked = False
    try:
        _acquire_os_lock(fh)
        locked = True
        yield resolved
    finally:
        if locked:
            try:
                _release_os_lock(fh)
            except OSError:
                pass
        fh.close()


@contextmanager
def acquire_cooperative_gpu_lock(cfg: GPULockConfig) -> Iterator[dict[str, Any]]:
    """Cooperative BN server GPU lock compatible with /home/bn/videoufo_research/gpu.lock.

    Never kills foreign GPU processes and never deletes or truncates the shared lock file.
    """
    lock_path = Path(cfg.lock_path).resolve()
    key = str(lock_path)

    with _HELD_LOCKS_GUARD:
        held = _HELD_LOCKS.get(key)
        if held is not None:
            held["count"] = int(held["count"]) + 1
            nested_meta = dict(held["meta"])
            nested_meta["reentrant"] = True
            nested_meta["nesting"] = held["count"]
        else:
            nested_meta = None
    if nested_meta is not None:
        try:
            yield nested_meta
        finally:
            with _HELD_LOCKS_GUARD:
                cur = _HELD_LOCKS.get(key)
                if cur is not None:
                    cur["count"] = max(0, int(cur["count"]) - 1)
                    if int(cur["count"]) == 0:
                        _HELD_LOCKS.pop(key, None)
        return

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "r+b" if lock_path.exists() else "a+b"
    fh = lock_path.open(mode)
    sidecar: Path | None = None
    locked = False
    try:
        try:
            _acquire_os_lock(fh)
        except FileLockBusyError as exc:
            raise GPULockBusyError(str(exc)) from exc
        locked = True

        if cfg.require_nvidia_smi_idle:
            ok, active_apps, msg = query_nvidia_smi_compute_pids(cfg.gpu_uuid)
            if not ok:
                raise GPULockBusyError(f"Cannot confirm GPU idle state via nvidia-smi: {msg}")
            if active_apps:
                raise GPULockBusyError(
                    "Refusing to run: active GPU compute process(es) detected (NEVER auto-killed): "
                    + "; ".join(active_apps)
                )

        meta: dict[str, Any] = {
            "run_id": cfg.run_id,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "gpu_uuid": cfg.gpu_uuid,
            "lock_path": str(lock_path),
            "acquired_at_utc": utcnow(),
        }
        if cfg.sidecar_dir is not None:
            cfg.sidecar_dir.mkdir(parents=True, exist_ok=True)
            sidecar = cfg.sidecar_dir / f"gpu_lock_holder_{cfg.run_id}.json"
            atomic_write_json(sidecar, meta)

        with _HELD_LOCKS_GUARD:
            _HELD_LOCKS[key] = {"count": 1, "fh": fh, "sidecar": sidecar, "meta": meta}
        try:
            yield meta
        finally:
            with _HELD_LOCKS_GUARD:
                _HELD_LOCKS.pop(key, None)
    finally:
        if sidecar is not None and sidecar.exists():
            try:
                sidecar.unlink()
            except OSError:
                pass
        if locked:
            try:
                _release_os_lock(fh)
            except OSError:
                pass
        fh.close()
