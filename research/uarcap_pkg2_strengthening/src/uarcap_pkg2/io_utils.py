"""Atomic I/O, SHA-256 provenance helpers, and cooperative non-destructive GPU locking."""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Iterator


def utcnow() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, normalize_lf: bool = False) -> str:
    data = Path(path).read_bytes()
    if normalize_lf:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        return rows
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def atomic_write_text(path: Path, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def append_jsonl_fsync(path: Path, row: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def query_nvidia_smi_summary() -> dict[str, Any]:
    """Read-only GPU probe; never terminates foreign GPU jobs."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader",
            ],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        ).strip()
        apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        ).strip()
        active_apps = [ln.strip() for ln in apps.splitlines() if ln.strip()]
        return {"available": True, "gpu_raw": out, "active_compute_apps": active_apps, "error": None}
    except Exception as exc:
        return {"available": False, "gpu_raw": "", "active_compute_apps": [], "error": str(exc)}


@contextlib.contextmanager
def cooperative_gpu_lock(lock_path: Path | None, owner_tag: str = "uarcap_pkg2") -> Iterator[None]:
    """Acquire cooperative non-destructive GPU lock file on Linux (no-op when lock_path is None)."""
    if lock_path is None or os.name == "nt":
        yield
        return
    import fcntl

    p = Path(lock_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.ftruncate(fd, 0)
        payload = json.dumps({"owner": owner_tag, "pid": os.getpid(), "utc": utcnow()}) + "\n"
        os.write(fd, payload.encode("utf-8"))
        os.fsync(fd)
        yield
    except BlockingIOError as exc:
        raise RuntimeError(f"GPU_LOCK_BUSY: {lock_path} is held by another job") from exc
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def pid_is_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False
