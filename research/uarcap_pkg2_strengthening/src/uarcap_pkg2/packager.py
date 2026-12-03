"""Leak-free result packager and SHA-256 manifest generator for UARCap Package 2."""
from __future__ import annotations

import datetime
import tarfile
from pathlib import Path
from typing import Any

from .io_utils import atomic_write_json, atomic_write_text, resolve_git_sha, sha256_file, utcnow

FORBIDDEN_EXTS = {".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".mp4", ".avi", ".mkv", ".tsv", ".npy", ".npz"}


def package_pkg2_results(
    *,
    runtime_root: Path,
    out_dir: Path,
    include_tarball: bool = True,
    compresslevel: int = 3,
    git_commit_sha: str | None = None,
) -> dict[str, Any]:
    """Collect all formal predictions, receipts, gates, watchdog logs, and analyses with SHA-256."""
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[Path] = []
    skipped: list[str] = []

    for sub in ("gates", "smoke", "formal", "analysis", "watchdog"):
        d = runtime_root / sub
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() in FORBIDDEN_EXTS or p.stat().st_size > 200 * 1024 * 1024:
                skipped.append(p.relative_to(runtime_root).as_posix())
                continue
            candidates.append(p)

    sha_lines: list[str] = []
    file_entries: list[dict[str, Any]] = []
    for p in candidates:
        rel = p.relative_to(runtime_root).as_posix()
        h = sha256_file(p)
        sha_lines.append(f"{h}  {rel}")
        file_entries.append({"path": rel, "bytes": p.stat().st_size, "sha256": h})

    sha_path = out_dir / f"UARCAP_PKG2_RESULTS_{ts}_SHA256SUMS.txt"
    atomic_write_text(sha_path, "\n".join(sha_lines) + ("\n" if sha_lines else ""))

    tar_path: Path | None = None
    tar_sha: str | None = None
    if include_tarball:
        tar_path = out_dir / f"UARCAP_PKG2_RESULTS_{ts}.tar.gz"
        with tarfile.open(tar_path, "w:gz", compresslevel=compresslevel) as tf:
            for p in candidates:
                tf.add(p, arcname=p.relative_to(runtime_root).as_posix())
            tf.add(sha_path, arcname=sha_path.name)
        tar_sha = sha256_file(tar_path)

    manifest = {
        "schema": "uarcap_pkg2.delivery_manifest.v1",
        "generated_utc": utcnow(),
        "git_commit_sha": git_commit_sha or resolve_git_sha(),
        "timestamp_tag": ts,
        "runtime_root": str(runtime_root),
        "n_files_packaged": len(file_entries),
        "n_files_skipped_by_guard": len(skipped),
        "skipped_files": skipped,
        "sha256sums_file": sha_path.name,
        "tarball_file": tar_path.name if tar_path else None,
        "tarball_sha256": tar_sha,
        "files": file_entries,
    }
    man_path = out_dir / f"UARCAP_PKG2_RESULTS_{ts}_MANIFEST.json"
    atomic_write_json(man_path, manifest)
    return manifest
