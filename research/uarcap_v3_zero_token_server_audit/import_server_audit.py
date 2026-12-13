#!/usr/bin/env python3
"""Laptop-Side Importer & Integrity Verifier for Zero-Token Server Audit Bundles (Section 6).

Accepts either:
  - A `.tar.gz` archive transferred back from Ubuntu (with optional `.tar.gz.sha256` sidecar), OR
  - A directory checked out from `bn/uarcap-v3-production-readonly-audit-20261213`.

Verifies:
  1. Archive SHA-256 (if `.sha256` sidecar present)
  2. Path-traversal safety before tar extraction
  3. Every file listed in `SHA256SUMS.txt` matches exact SHA-256
  4. All required files from `SERVER_AUDIT_OUTPUT_SCHEMA.json` are present
  5. Copies verified bundle into a clean local staging directory for `analyze_server_audit.py`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256sums_file(bundle_dir: Path) -> dict[str, Any]:
    sha_file = bundle_dir / "SHA256SUMS.txt"
    if not sha_file.is_file():
        return {"ok": False, "error": "SHA256SUMS.txt missing", "n_checked": 0, "mismatches": []}
    mismatches: list[dict[str, str]] = []
    n_checked = 0
    for raw in sha_file.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            mismatches.append({"line": line, "reason": "malformed_sha_line"})
            continue
        expected, rel = parts[0].strip().lower(), parts[1].strip()
        target = bundle_dir / rel
        if not target.is_file():
            mismatches.append({"path": rel, "reason": "missing_file"})
            continue
        actual = sha256_file(target)
        n_checked += 1
        if actual != expected:
            mismatches.append({"path": rel, "reason": f"sha_mismatch:{actual}!={expected}"})
    return {"ok": len(mismatches) == 0 and n_checked > 0, "n_checked": n_checked, "mismatches": mismatches}


def safe_extract_tar_gz(archive_path: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved_dest = dest_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            target = (dest_dir / m.name).resolve()
            if not str(target).startswith(str(resolved_dest)):
                raise ValueError(f"Path traversal blocked in tar member: {m.name}")
            if m.issym() or m.islnk():
                raise ValueError(f"Symlink/hardlink blocked in audit archive: {m.name}")
        tf.extractall(dest_dir)
    # Locate the extracted bundle directory containing AUDIT_MANIFEST.json
    manifests = list(dest_dir.rglob("AUDIT_MANIFEST.json"))
    if not manifests:
        raise ValueError(f"Extracted archive missing AUDIT_MANIFEST.json: {archive_path}")
    return manifests[0].parent


def import_server_audit_bundle(
    source_path: Path,
    dest_dir: Path,
    *,
    schema_path: Path | None = None,
) -> dict[str, Any]:
    schema = json.loads((schema_path or (SCRIPT_DIR / "SERVER_AUDIT_OUTPUT_SCHEMA.json")).read_text(encoding="utf-8"))
    required_files = list(schema.get("required_bundle_files", []))

    archive_sha_check: dict[str, Any] | None = None
    if source_path.is_file() and (source_path.name.endswith(".tar.gz") or source_path.name.endswith(".tgz")):
        actual_arch_sha = sha256_file(source_path)
        sidecar = Path(str(source_path) + ".sha256")
        if sidecar.is_file():
            exp_sha = sidecar.read_text(encoding="utf-8-sig").strip().split()[0].lower()
            if actual_arch_sha != exp_sha:
                raise ValueError(f"Archive SHA-256 mismatch: actual={actual_arch_sha} expected={exp_sha}")
            archive_sha_check = {"sidecar_verified": True, "sha256": actual_arch_sha}
        else:
            archive_sha_check = {"sidecar_verified": False, "sha256": actual_arch_sha}
        bundle_dir = safe_extract_tar_gz(source_path, dest_dir)
    elif source_path.is_dir():
        dest_dir.mkdir(parents=True, exist_ok=True)
        bundle_dir = dest_dir / source_path.name
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir)
        shutil.copytree(source_path, bundle_dir)
    else:
        raise FileNotFoundError(f"Audit source not found: {source_path}")

    sha_verify = verify_sha256sums_file(bundle_dir)
    if not sha_verify["ok"]:
        raise ValueError(f"Bundle SHA256SUMS verification FAILED: {sha_verify}")

    missing_required = [fn for fn in required_files if not (bundle_dir / fn).is_file()]
    if missing_required:
        raise ValueError(f"Bundle missing required schema files: {missing_required}")

    manifest = json.loads((bundle_dir / "AUDIT_MANIFEST.json").read_text(encoding="utf-8"))
    receipt = {
        "schema": "uarcap_v3.imported_server_audit_receipt.v1",
        "source_path": str(source_path),
        "verified_bundle_dir": str(bundle_dir),
        "archive_sha_check": archive_sha_check,
        "sha256sums_verification": sha_verify,
        "required_files_complete": True,
        "manifest_headline": manifest.get("s01_headline"),
        "module_statuses": manifest.get("module_statuses"),
    }
    (bundle_dir / "IMPORT_VERIFICATION_RECEIPT.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Import and verify a returned UARCap V3 server audit bundle.")
    ap.add_argument("--source", type=Path, required=True, help="Path to .tar.gz archive or bundle directory")
    ap.add_argument("--dest", type=Path, required=True, help="Local laptop destination workspace")
    args = ap.parse_args(argv)
    res = import_server_audit_bundle(args.source, args.dest)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
