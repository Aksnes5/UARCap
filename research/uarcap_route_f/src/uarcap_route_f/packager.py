"""Auditable result packager for UARCap Route F with leak-free & no-weights guards."""
from __future__ import annotations

from pathlib import Path
import tarfile
from typing import Any

from .io_utils import atomic_write_json, atomic_write_text, sha256_file, utcnow

FORBIDDEN_EXTENSIONS = {
    ".pt", ".pth", ".bin", ".safetensors", ".ckpt", ".onnx",
    ".mp4", ".avi", ".mkv", ".mov", ".npy", ".npz", ".key", ".pem",
}
FORBIDDEN_NAME_TOKENS = ("secret", "token", "password", "credential", "private_session", ".env")
MAX_SINGLE_FILE_BYTES = 100 * 1024 * 1024  # 100 MB safety ceiling


def _is_forbidden_file(path: Path) -> str | None:
    ext = path.suffix.lower()
    if ext in FORBIDDEN_EXTENSIONS:
        return f"FORBIDDEN_EXTENSION:{ext}"
    low = path.name.lower()
    for tok in FORBIDDEN_NAME_TOKENS:
        if tok in low:
            return f"FORBIDDEN_FILENAME_TOKEN:{tok}"
    if path.stat().st_size > MAX_SINGLE_FILE_BYTES:
        return f"EXCEEDS_MAX_FILE_SIZE:{path.stat().st_size}"
    return None


def package_route_f_results(
    source_dir: Path,
    out_tar_gz: Path,
    *,
    extra_files: list[Path] | None = None,
) -> dict[str, Any]:
    """Bundle Route F receipts, predictions, traces, and analyses into a SHA-256 verified tar.gz."""
    src = Path(source_dir).resolve()
    out_tar = Path(out_tar_gz).resolve()
    out_tar.parent.mkdir(parents=True, exist_ok=True)

    collected: list[tuple[Path, str]] = []
    skipped: list[dict[str, str]] = []

    if src.is_dir():
        for p in sorted(src.rglob("*")):
            if not p.is_file():
                continue
            if p.resolve() == out_tar:
                continue
            if p.name.endswith(".lock") or p.name.endswith(".tmp"):
                continue
            reason = _is_forbidden_file(p)
            if reason is not None:
                skipped.append({"path": str(p), "reason": reason})
                continue
            rel = p.relative_to(src).as_posix()
            collected.append((p, rel))

    for ef in extra_files or []:
        ep = Path(ef).resolve()
        if not ep.is_file():
            continue
        reason = _is_forbidden_file(ep)
        if reason is not None:
            skipped.append({"path": str(ep), "reason": reason})
            continue
        collected.append((ep, f"extra/{ep.name}"))

    sha_lines: list[str] = []
    file_entries: list[dict[str, Any]] = []
    for abs_p, arc_name in collected:
        digest = sha256_file(abs_p)
        size = abs_p.stat().st_size
        sha_lines.append(f"{digest}  {arc_name}")
        file_entries.append({"arcname": arc_name, "bytes": size, "sha256": digest})

    sums_path = out_tar.parent / f"{out_tar.stem.replace('.tar', '')}_SHA256SUMS.txt"
    atomic_write_text(sums_path, ("\n".join(sha_lines) + "\n") if sha_lines else "")

    with tarfile.open(out_tar, "w:gz") as tf:
        for abs_p, arc_name in collected:
            tf.add(abs_p, arcname=arc_name)
        tf.add(sums_path, arcname="PACKAGE_SHA256SUMS.txt")

    tar_sha = sha256_file(out_tar)
    manifest = {
        "schema": "uarcap_route_f.package_manifest.v1",
        "generated_utc": utcnow(),
        "archive_path": str(out_tar),
        "archive_bytes": out_tar.stat().st_size,
        "archive_sha256": tar_sha,
        "sums_file": str(sums_path),
        "n_files_packaged": len(collected),
        "n_files_skipped_by_guard": len(skipped),
        "skipped_files": skipped,
        "files": file_entries,
    }
    atomic_write_json(out_tar.parent / f"{out_tar.stem.replace('.tar', '')}_MANIFEST.json", manifest)
    return manifest
