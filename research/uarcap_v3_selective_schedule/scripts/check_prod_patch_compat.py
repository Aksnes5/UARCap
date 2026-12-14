#!/usr/bin/env python3
"""Deterministic Production Patch Compatibility & Unknown Local Modification Checker (P0-6).

Verifies every target file in `PATCH_ALLOWLIST.json` on the production server against
known certified pre-deploy SHA256 digests (`PRODUCTION_PATCH_COMPATIBILITY_MATRIX.json`).
If ANY production file has an unknown local modification:
  - REFUSES automatic overwrite (`compatible: false`);
  - Exports minimal SHA256 + unified diff snippet (`UNKNOWN_PROD_MODS_REPORT.json`) for laptop merge;
  - NEVER asks the server agent to manually resolve code conflicts.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from uarcap_qfes.atomic_io import atomic_write_json, load_json, utc_now_iso


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_production_compatibility(
    *,
    prod_repo_root: Path,
    source_repo_root: Path,
    matrix_path: Path | None = None,
    out_report_path: Path | None = None,
) -> dict[str, Any]:
    prod = Path(prod_repo_root)
    src = Path(source_repo_root)
    mat_p = matrix_path or (src / "research" / "uarcap_v3_selective_schedule" / "PRODUCTION_PATCH_COMPATIBILITY_MATRIX.json")
    matrix = load_json(mat_p)

    results: list[dict[str, Any]] = []
    unknown_mods: list[dict[str, Any]] = []
    symlink_violations: list[str] = []

    for item in matrix.get("files", []):
        rel = str(item["relative_path"])
        target = prod / rel
        src_file = src / rel
        known_shas = set(item.get("accepted_pre_deploy_sha256_lf", []))
        target_sha = str(item["target_sha256_lf"])

        # Check target or any parent dir up to prod root for symlink
        cur = target
        sym_hit = None
        while cur != prod and cur != cur.parent:
            if cur.is_symlink():
                sym_hit = str(cur)
                break
            cur = cur.parent
        if sym_hit is not None:
            symlink_violations.append(sym_hit)
            results.append({"relative_path": rel, "status": "BLOCKED_SYMLINK", "symlink_path": sym_hit})
            continue

        if not target.exists():
            if item.get("allow_absent_in_prod", False):
                results.append({"relative_path": rel, "status": "COMPATIBLE_NEW_FILE"})
            else:
                results.append({"relative_path": rel, "status": "COMPATIBLE_NEW_FILE_ABSENT_IN_PROD"})
            continue

        prod_sha = sha256_lf(target)
        if prod_sha == target_sha:
            results.append({"relative_path": rel, "status": "ALREADY_AT_TARGET_SHA", "prod_sha256_lf": prod_sha})
        elif prod_sha in known_shas:
            results.append({"relative_path": rel, "status": "COMPATIBLE_KNOWN_PRE_DEPLOY_SHA", "prod_sha256_lf": prod_sha})
        else:
            diff_preview: list[str] = []
            try:
                prod_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                src_lines = src_file.read_text(encoding="utf-8", errors="replace").splitlines() if src_file.is_file() else []
                diff_preview = list(
                    difflib.unified_diff(prod_lines, src_lines, fromfile=f"prod/{rel}", tofile=f"candidate/{rel}", lineterm="", n=2)
                )[:120]
            except Exception:
                pass
            mod_rec = {
                "relative_path": rel,
                "status": "UNKNOWN_LOCAL_MODIFICATION_BLOCKED",
                "prod_sha256_lf": prod_sha,
                "known_pre_deploy_shas": sorted(known_shas),
                "target_sha256_lf": target_sha,
                "minimal_diff_preview": diff_preview,
            }
            unknown_mods.append(mod_rec)
            results.append(mod_rec)

    compatible = (len(unknown_mods) == 0) and (len(symlink_violations) == 0)
    report = {
        "schema": "uarcap_v3.prod_patch_compat_check.v1",
        "generated_utc": utc_now_iso(),
        "prod_repo_root": str(prod),
        "source_repo_root": str(src),
        "compatible": compatible,
        "status": "COMPATIBLE_READY_FOR_DEPLOY" if compatible else "BLOCKED_UNKNOWN_PROD_MODIFICATION_OR_SYMLINK",
        "n_files_checked": len(results),
        "n_unknown_local_modifications": len(unknown_mods),
        "n_symlink_violations": len(symlink_violations),
        "unknown_local_modifications": unknown_mods,
        "symlink_violations": symlink_violations,
        "files": results,
    }
    if out_report_path is not None:
        atomic_write_json(out_report_path, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify production files match known certified pre-deploy SHAs (P0-6).")
    ap.add_argument("--prod-repo-root", type=Path, default=Path("/home/bn/UARCap_v3_repo"))
    ap.add_argument("--source-repo-root", type=Path, required=True)
    ap.add_argument("--matrix-file", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    rep = check_production_compatibility(
        prod_repo_root=args.prod_repo_root,
        source_repo_root=args.source_repo_root,
        matrix_path=args.matrix_file,
        out_report_path=args.out,
    )
    print(json.dumps({k: v for k, v in rep.items() if k != "files"}, indent=2, ensure_ascii=False))
    return 0 if rep["compatible"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
