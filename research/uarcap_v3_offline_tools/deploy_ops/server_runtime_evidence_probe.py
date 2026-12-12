"""Read-Only Ubuntu A6000 Host Runtime Evidence Probe (B02, D01, G10, J05, J09, J10).

ZERO side effects: never writes into `/media/bn`, never sends signals, never touches `gpu.lock`
destructively, and never alters active worker state. Designed to collect the exact real-host
evidence that cannot be certified from an offline Windows laptop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


def sha256_file_safe(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_deployed_source_tree(repo_root: Path) -> dict[str, Any]:
    """Capture full `uarcap_qfes/*.py` SHA256 inventory and git HEAD/dirty diff (J09)."""
    pkg_dir = repo_root / "research" / "uarcap_query_guided_selection" / "src" / "uarcap_qfes"
    file_shas: dict[str, str] = {}
    if pkg_dir.exists():
        for p in sorted(pkg_dir.glob("*.py")):
            d = sha256_file_safe(p)
            if d:
                file_shas[p.name] = d

    git_head = None
    git_dirty: list[str] = []
    if (repo_root / ".git").exists():
        p_head = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        if p_head.returncode == 0:
            git_head = p_head.stdout.strip()
        p_st = subprocess.run(["git", "-C", str(repo_root), "status", "--porcelain"], capture_output=True, text=True, check=False)
        if p_st.returncode == 0:
            git_dirty = [ln for ln in p_st.stdout.splitlines() if ln.strip()]

    return {
        "repo_root": str(repo_root),
        "git_head": git_head,
        "git_dirty_entries": git_dirty,
        "uarcap_qfes_py_sha256": file_shas,
        "tree_digest_sha256": hashlib.sha256(
            json.dumps(file_shas, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }


def probe_p9_script_gpu_lock_references(script_paths: Sequence[Path]) -> dict[str, Any]:
    """Static read-only inspection of P9 runner scripts for secondary gpu.lock acquisition (G10)."""
    findings: dict[str, Any] = {}
    for sp in script_paths:
        if not sp.is_file():
            findings[str(sp)] = {"exists": False}
            continue
        txt = sp.read_text(encoding="utf-8", errors="replace")
        lock_lines = [
            {"line": idx, "text": ln.strip()}
            for idx, ln in enumerate(txt.splitlines(), 1)
            if "gpu.lock" in ln or "gpu_lock" in ln or "flock" in ln
        ]
        findings[str(sp)] = {
            "exists": True,
            "sha256": sha256_file_safe(sp),
            "n_lock_references": len(lock_lines),
            "lock_references": lock_lines[:20],
            "potential_nested_lock_conflict": len(lock_lines) > 0,
        }
    return findings


def probe_process_tree_ticks_linux(root_pid: int, proc_root: Path = Path("/proc")) -> dict[str, Any]:
    """Read-only process-tree CPU tick collector (parent + descendant children) addressing J05."""
    if not proc_root.exists() or root_pid <= 0:
        return {"supported_on_host": False, "root_pid": root_pid, "total_ticks": None, "members": []}

    children_by_ppid: dict[int, list[int]] = {}
    ticks_by_pid: dict[int, int] = {}
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            raw = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            fields = raw.rsplit(")", 1)[1].split()
            ppid = int(fields[1])
            utime, stime = int(fields[11]), int(fields[12])
            children_by_ppid.setdefault(ppid, []).append(pid)
            ticks_by_pid[pid] = utime + stime
        except Exception:
            continue

    visited: list[int] = []
    stack = [root_pid]
    while stack:
        cur = stack.pop()
        if cur in visited or cur not in ticks_by_pid:
            continue
        visited.append(cur)
        stack.extend(children_by_ppid.get(cur, []))

    members = [{"pid": p, "cpu_ticks": ticks_by_pid[p]} for p in sorted(visited)]
    return {
        "supported_on_host": True,
        "root_pid": root_pid,
        "n_processes_in_tree": len(members),
        "parent_ticks": ticks_by_pid.get(root_pid),
        "total_tree_ticks": sum(m["cpu_ticks"] for m in members) if members else None,
        "members": members,
    }


def probe_checkpoint_key_inventory_summary(runtime_root: Path) -> dict[str, Any]:
    """Summarize recorded checkpoint missing/unexpected key counts from RUN_RECEIPT.json (B02)."""
    runs_dir = runtime_root / "runs"
    if not runs_dir.exists():
        return {"runs_dir_exists": False, "n_receipts": 0, "missing_key_count_hist": {}}
    hist: dict[str, int] = {}
    sample_missing_keys: list[str] = []
    n_rec = 0
    for rdir in sorted(runs_dir.iterdir()):
        rp = rdir / "RUN_RECEIPT.json"
        if not rp.is_file():
            continue
        try:
            rec = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            continue
        n_rec += 1
        la = rec.get("load_audit") or {}
        mk = la.get("n_missing_keys")
        if mk is not None:
            hist[str(mk)] = hist.get(str(mk), 0) + 1
        if not sample_missing_keys and isinstance(la.get("missing_keys_sample"), list):
            sample_missing_keys = [str(x) for x in la["missing_keys_sample"][:20]]
    return {
        "runs_dir_exists": True,
        "n_receipts": n_rec,
        "missing_key_count_hist": hist,
        "sample_missing_keys_from_receipts": sample_missing_keys,
        "requires_gpu_forward_proof_for_full_b02_closure": True,
    }


def build_host_evidence_report(
    repo_root: str | Path,
    runtime_root: str | Path,
    p9_scripts: Sequence[str | Path] = (),
) -> dict[str, Any]:
    repo = Path(repo_root)
    rt = Path(runtime_root)
    pid_file = rt / "worker.pid"
    wpid = int(pid_file.read_text(encoding="utf-8").strip()) if (pid_file.is_file() and pid_file.read_text(encoding="utf-8").strip().isdigit()) else -1

    return {
        "schema": "uarcap_v3.host_runtime_evidence_probe.v1",
        "platform": sys.platform,
        "read_only_probe": True,
        "j09_deployed_source_tree": probe_deployed_source_tree(repo),
        "j05_worker_process_tree": probe_process_tree_ticks_linux(wpid),
        "b02_receipt_load_audit_summary": probe_checkpoint_key_inventory_summary(rt),
        "g10_p9_script_lock_inspection": probe_p9_script_gpu_lock_references([Path(p) for p in p9_scripts]),
        "d01_stochastic_repro_note": (
            "D01 (205/300 dev300 drift & 27/30 SP02 drift) requires controlled GPU same-input replay "
            "with per-sample RNG trace and explicit eval-mode vs training-mode submodule audit on Ubuntu A6000."
        ),
        "j10_m4_note": (
            "J10 historical M4 failures on live server snapshot require isolated M4 re-packaging under the "
            "constrained 6-path _PATH_TOKEN_ALLOWLIST (J02) after clean deployment gate."
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only Ubuntu host evidence probe for server-dependent audit items.")
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--runtime-root", required=True)
    ap.add_argument("--p9-script", action="append", default=[])
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args(argv)
    rep = build_host_evidence_report(args.repo_root, args.runtime_root, p9_scripts=args.p9_script)
    txt = json.dumps(rep, indent=2, ensure_ascii=False)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
