#!/usr/bin/env python3
"""Push small exploratory GPU-idle-window stage results to a dedicated GitHub branch.

No raw media, no model weights, no large feature matrices are pushed. Only JSON reports, state,
ledger, authorization, small logs tail, and scripts (reproducibility).
"""
from __future__ import annotations

import datetime
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/bn/videoufo_research/gpu_idle_research_20261219")
DELIVERY = Path("/home/bn/videoufo_research/gpu_idle_research_delivery_repo")
REMOTE = "ssh://git@ssh.github.com:443/Aksnes5/UARCap.git"
BRANCH = "bn/uarcap-gpu-idle-research-20261219"
SUBDIR = "research/uarcap_gpu_idle_research_20261219"
LOG = ROOT / "logs" / "push_results.log"


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg):
    line = f"[{utc()}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ensure_repo():
    if not (DELIVERY / ".git").exists():
        DELIVERY.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-b", BRANCH], cwd=str(DELIVERY), check=True, capture_output=True, text=True)
        subprocess.run(["git", "remote", "add", "origin", REMOTE], cwd=str(DELIVERY), check=True, capture_output=True, text=True)
    rem = subprocess.run(["git", "remote", "get-url", "origin"], cwd=str(DELIVERY), capture_output=True, text=True)
    if rem.returncode != 0:
        subprocess.run(["git", "remote", "add", "origin", REMOTE], cwd=str(DELIVERY), check=True, capture_output=True, text=True)


def main():
    reason = sys.argv[1] if len(sys.argv) > 1 else "stage_update"
    ensure_repo()
    dest = DELIVERY / SUBDIR
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "reports").mkdir(parents=True, exist_ok=True)
    (dest / "state").mkdir(parents=True, exist_ok=True)
    (dest / "scripts").mkdir(parents=True, exist_ok=True)
    copied = []
    for p in sorted((ROOT / "reports").glob("*.json")):
        if p.stat().st_size <= 5 * 1024 * 1024:
            shutil.copy2(p, dest / "reports" / p.name)
            copied.append(dest / "reports" / p.name)
    for p in sorted((ROOT / "state").glob("*.json")):
        if p.stat().st_size <= 5 * 1024 * 1024:
            shutil.copy2(p, dest / "state" / p.name)
            copied.append(dest / "state" / p.name)
    if (ROOT / "AUTH_GPU_IDLE_4H.json").exists():
        shutil.copy2(ROOT / "AUTH_GPU_IDLE_4H.json", dest / "AUTH_GPU_IDLE_4H.json")
        copied.append(dest / "AUTH_GPU_IDLE_4H.json")
    for p in sorted((ROOT / "scripts").glob("*.py")):
        if p.stat().st_size <= 512 * 1024:
            shutil.copy2(p, dest / "scripts" / p.name)
            copied.append(dest / "scripts" / p.name)
    # push only a small tail of logs (diagnostics, no large files)
    lp = ROOT / "logs" / "phase_vbf.log"
    if lp.exists():
        tail = lp.read_text(errors="ignore")[-8000:]
        (dest / "logs").mkdir(parents=True, exist_ok=True)
        (dest / "logs" / "phase_vbf_tail.log").write_text(tail, encoding="utf-8")
        copied.append(dest / "logs" / "phase_vbf_tail.log")
    lp2 = ROOT / "logs" / "phase_scvrr.log"
    if lp2.exists():
        tail = lp2.read_text(errors="ignore")[-8000:]
        (dest / "logs").mkdir(parents=True, exist_ok=True)
        (dest / "logs" / "phase_scvrr_tail.log").write_text(tail, encoding="utf-8")
        copied.append(dest / "logs" / "phase_scvrr_tail.log")
    sums = []
    for p in sorted(dest.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            sums.append(f"{sha256_file(p)}  {p.relative_to(dest).as_posix()}")
    (dest / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    with open(ROOT / "state" / "push.lock", "w") as lf:
        import fcntl

        fcntl.flock(lf, fcntl.LOCK_EX)
        subprocess.run(["git", "-C", str(DELIVERY), "add", SUBDIR], check=True, capture_output=True, text=True, timeout=60)
        diff = subprocess.run(["git", "-C", str(DELIVERY), "diff", "--cached", "--quiet"], capture_output=True)
        if diff.returncode != 0:
            msg = f"gpu-idle-research: {reason} at {utc()}\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"
            subprocess.run(["git", "-C", str(DELIVERY), "commit", "-m", msg], check=True, capture_output=True, text=True, timeout=60)
        pushed = False
        err = ""
        for a in range(3):
            pr = subprocess.run(["git", "-C", str(DELIVERY), "push", "-u", "origin", f"HEAD:{BRANCH}"], capture_output=True, text=True, timeout=120)
            if pr.returncode == 0:
                pushed = True
                break
            err = (pr.stderr or pr.stdout)[-800:]
            time.sleep(3)
        head = subprocess.run(["git", "-C", str(DELIVERY), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        remote = None
        if pushed:
            lr = subprocess.run(["git", "-C", str(DELIVERY), "ls-remote", "origin", f"refs/heads/{BRANCH}"], capture_output=True, text=True, timeout=30)
            if lr.returncode == 0 and lr.stdout.strip():
                remote = lr.stdout.strip().split()[0]
        log(f"reason={reason} pushed={pushed} local_head={head} remote_sha={remote} verified={bool(pushed and remote == head)} err={err[:200]}")
        print({"reason": reason, "pushed": pushed, "local_head": head, "remote_sha": remote, "remote_verified": bool(pushed and remote == head), "n_files": len(sums)})
        return 0 if pushed and remote == head else 1


if __name__ == "__main__":
    raise SystemExit(main())
