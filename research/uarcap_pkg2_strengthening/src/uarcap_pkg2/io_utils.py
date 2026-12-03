"""Atomic I/O, SHA-256 provenance helpers, and cooperative non-destructive GPU locking."""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Iterator

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def resolve_git_sha(package_root: Path | None = None) -> str:
    """Resolve the exact 40-char Git commit SHA at runtime (never returns a placeholder)."""
    env_sha = os.environ.get("UARCAP_PKG2_GIT_SHA", "").strip().lower()
    if _HEX40_RE.fullmatch(env_sha):
        return env_sha
    cwd = Path(package_root) if package_root is not None else Path(__file__).resolve().parent
    try:
        out = subprocess.check_output(
            ["git", "-C", str(cwd), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip().lower()
        if _HEX40_RE.fullmatch(out):
            return out
    except Exception:
        pass
    return "UNAVAILABLE_OUTSIDE_GIT"


def verify_sha256sums_file(
    package_root: Path,
    sums_filename: str = "PKG2_SHA256SUMS.txt",
) -> dict[str, Any]:
    """Verify every file listed in PKG2_SHA256SUMS.txt against current disk bytes (LF-normalized)."""
    sums_path = Path(package_root) / sums_filename
    if not sums_path.is_file():
        return {
            "ok": False,
            "sums_path": str(sums_path),
            "n_checked": 0,
            "missing": [sums_filename],
            "mismatched": [],
        }
    missing: list[str] = []
    mismatched: list[dict[str, str]] = []
    n_checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.split(None, 1)
        if len(parts) != 2:
            mismatched.append({"file": s, "error": "MALFORMED_SHA256_LINE"})
            continue
        exp_sha, rel = parts[0].lower(), parts[1].strip()
        target = Path(package_root) / rel
        n_checked += 1
        if not target.is_file():
            missing.append(rel)
            continue
        act_sha = sha256_file(target, normalize_lf=True)
        if act_sha != exp_sha:
            mismatched.append({"file": rel, "expected": exp_sha, "actual": act_sha})
    return {
        "ok": (n_checked > 0 and not missing and not mismatched),
        "sums_path": str(sums_path),
        "n_checked": n_checked,
        "missing": missing,
        "mismatched": mismatched,
    }


def utcnow() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, normalize_lf: bool = False) -> str:
    h = hashlib.sha256()
    if normalize_lf:
        data = Path(path).read_bytes().replace(b"\r\n", b"\n")
        h.update(data)
        return h.hexdigest()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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
    """Side-effect-free liveness probe.

    NOTE: On Windows `os.kill(pid, 0)` maps signal 0 to CTRL_C_EVENT and would broadcast a Ctrl+C to the
    whole console process group (raising KeyboardInterrupt in the caller and sibling processes), so a
    Win32 `OpenProcess` / `GetExitCodeProcess` probe is used there instead.
    """
    if not pid or int(pid) <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
