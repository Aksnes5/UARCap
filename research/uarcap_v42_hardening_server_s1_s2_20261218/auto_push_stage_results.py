#!/usr/bin/env python3
"""Auto-push small sealed stage results to an independent GitHub results branch.

Designed for UARCap V4.2 unattended stages:
- Copies only small text/JSON artifacts (never raw media, weights, or large shards).
- Generates SHA256SUMS.txt, commits in a dedicated results repo, pushes with retries,
  and verifies the remote branch SHA via `git ls-remote`.
- Safe to call repeatedly (idempotent when nothing changed).

Usage example:
  python auto_push_stage_results.py --stage s3b \
    --source-dir /home/bn/videoufo_research/v42_frozen_pilot_runs/pdq_iso_01/receipts \
    --dest-repo /home/bn/videoufo_research/v42_hardening_delivery_repo \
    --branch bn/uarcap-v42-hardening-server-results-20261218 \
    --dest-subdir research/uarcap_v42_hardening_server_results/s3b \
    --max-total-mb 20
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ALLOWED_EXT = {".json", ".md", ".txt", ".diff", ".log", ".csv", ".yaml", ".yml"}
FORBIDDEN_NAME_PARTS = ("raw_media", "weights", ".pth", ".pt", ".mp4", ".npy", ".npz")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=check, text=True, capture_output=True)


def collect_small_files(source_dir: Path, per_file_mb: float, total_mb: float) -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    max_file = int(per_file_mb * 1024 * 1024)
    max_total = int(total_mb * 1024 * 1024)
    total = 0
    for p in sorted(source_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(source_dir).as_posix()
        lname = p.name.lower()
        if p.suffix.lower() not in ALLOWED_EXT:
            continue
        if any(part in lname for part in FORBIDDEN_NAME_PARTS):
            continue
        size = p.stat().st_size
        if size > max_file:
            continue
        if total + size > max_total:
            continue
        files.append((p, rel))
        total += size
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description="Auto-push small V4.2 stage results to independent branch")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--dest-repo", required=True)
    ap.add_argument("--branch", required=True)
    ap.add_argument("--dest-subdir", required=True)
    ap.add_argument("--remote", default="origin")
    ap.add_argument("--max-file-mb", type=float, default=2.0)
    ap.add_argument("--max-total-mb", type=float, default=20.0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = Path(args.source_dir).resolve()
    dest_repo = Path(args.dest_repo).resolve()
    dest_dir = dest_repo / args.dest_subdir
    if not src.is_dir():
        print(json.dumps({"status": "ERROR", "reason": f"source_dir_missing:{src}"}))
        return 2
    if not (dest_repo / ".git").exists():
        print(json.dumps({"status": "ERROR", "reason": f"dest_repo_not_git:{dest_repo}"}))
        return 2

    copied: list[dict] = []
    for p, rel in collect_small_files(src, args.max_file_mb, args.max_total_mb):
        dst = dest_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if args.dry_run:
            copied.append({"rel": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)})
        else:
            shutil.copy2(p, dst)
            copied.append({"rel": rel, "bytes": dst.stat().st_size, "sha256": sha256_file(dst)})

    receipt = {
        "schema": "uarcap_v42_auto_push_stage_results_v1",
        "stage": args.stage,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dry_run": bool(args.dry_run),
        "branch": args.branch,
        "dest_subdir": args.dest_subdir,
        "n_files": len(copied),
        "total_bytes": sum(x["bytes"] for x in copied),
        "files": copied,
    }
    if args.dry_run:
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        return 0

    # Write checksums at dest_dir and store push receipt alongside it in dest_repo
    if copied:
        lines = []
        for p in sorted(dest_dir.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS.txt":
                lines.append(f"{sha256_file(p)}  {p.relative_to(dest_dir).as_posix()}")
        (dest_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        receipt["checksums_file"] = str((dest_dir / "SHA256SUMS.txt").relative_to(dest_repo))
        receipt["checksums_sha256"] = sha256_file(dest_dir / "SHA256SUMS.txt")
        receipt_path = dest_dir / f"PUSH_RECEIPT_{args.stage}.json"
        receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Ensure branch exists in dest repo
    cur = run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=dest_repo, check=False)
    cur_branch = cur.stdout.strip() if cur.returncode == 0 else ""
    if cur_branch != args.branch:
        ex = run(["git", "checkout", "-B", args.branch], cwd=dest_repo, check=False)
        if ex.returncode != 0:
            print(json.dumps({"status": "ERROR", "step": "checkout", "stderr": ex.stderr[-1000:]}))
            return 3

    run(["git", "add", args.dest_subdir], cwd=dest_repo, check=True)
    diff = run(["git", "diff", "--cached", "--quiet"], cwd=dest_repo, check=False)
    if diff.returncode != 0:
        msg = f"results({args.stage}): auto-push small sealed artifacts\n\n- n_files={len(copied)} total_bytes={receipt['total_bytes']}\n- SHA256SUMS included; raw media/weights/large shards excluded\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"
        run(["git", "commit", "-m", msg], cwd=dest_repo, check=True)
    head = run(["git", "rev-parse", "HEAD"], cwd=dest_repo, check=True).stdout.strip()

    push_ok = False
    last_err = ""
    for attempt in range(1, max(1, int(args.retries)) + 1):
        pr = run(["git", "push", "-u", args.remote, args.branch], cwd=dest_repo, check=False)
        if pr.returncode == 0:
            push_ok = True
            break
        last_err = (pr.stderr or pr.stdout)[-1500:]
        time.sleep(min(30, 5 * attempt))

    remote_sha = None
    if push_ok:
        # verify remote ref via ls-remote (retry briefly)
        for _ in range(3):
            lr = run(["git", "ls-remote", args.remote, f"refs/heads/{args.branch}"], cwd=dest_repo, check=False)
            if lr.returncode == 0 and lr.stdout.strip():
                remote_sha = lr.stdout.strip().split()[0]
                break
            time.sleep(3)

    receipt.update({
        "local_head": head,
        "pushed": bool(push_ok),
        "remote_sha": remote_sha,
        "remote_verified": bool(push_ok and remote_sha == head),
        "last_error": last_err if not push_ok else None,
    })
    if copied:
        receipt_path = dest_dir / f"PUSH_RECEIPT_{args.stage}.json"
        receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0 if receipt["remote_verified"] else 4


if __name__ == "__main__":
    sys.exit(main())
