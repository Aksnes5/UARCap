#!/usr/bin/env python3
"""Read-Only Production Preflight for UARCap V3 Selective Contraction (2026-12-14).

Strictly read-only: NEVER mutates files, NEVER stops workers, NEVER acquires GPU lock,
NEVER runs GPU inference, NEVER reads credentials or `/proc/<pid>/environ`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

from uarcap_qfes.atomic_io import load_json, utc_now_iso
from uarcap_qfes.execution_policy import (
    ACTIVE_POLICY_FILENAME,
    DRAIN_REACHED_FILENAME,
    DRAIN_REQUEST_FILENAME,
    MAINTENANCE_WINDOW_FILENAME,
    RESEARCH_HOLD_FILENAME,
)
from uarcap_qfes.watchdog_recovery import find_scheduler_pids, read_pid, pid_alive


def _sha256_lf(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _check_systemd_timer(unit: str) -> dict[str, Any]:
    out: dict[str, Any] = {"unit": unit}
    for scope, cmd in (
        ("user", ["systemctl", "--user", "is-active", unit]),
        ("system", ["systemctl", "is-active", unit]),
    ):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
            out[scope] = {"returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
        except Exception as exc:
            out[scope] = {"returncode": -1, "error": f"{type(exc).__name__}:{exc}"}
    return out


def run_selective_prod_preflight(
    *,
    runtime_root: Path,
    prod_repo_root: Path,
    source_repo_root: Path,
    server_paths_file: Path | None = None,
) -> dict[str, Any]:
    rt = Path(runtime_root)
    prod = Path(prod_repo_root)
    src = Path(source_repo_root)
    sp_path = server_paths_file or (prod / "research" / "uarcap_query_guided_selection" / "configs" / "server_paths.json")
    sp = load_json(sp_path) if sp_path.is_file() else {}
    assets = sp.get("original_assets", {})

    dag_path = rt / "TASK_DAG_LIVE.json"
    dag = load_json(dag_path) if dag_path.is_file() else {}
    tasks = dag.get("tasks", [])
    state_counts: dict[str, int] = {}
    running_ids: list[str] = []
    for t in tasks:
        st = str(t.get("state", "UNKNOWN"))
        state_counts[st] = state_counts.get(st, 0) + 1
        if st == "RUNNING":
            running_ids.append(str(t["task_id"]))

    worker_pid = read_pid(rt)
    worker_alive = pid_alive(worker_pid) if worker_pid else False
    sched_pids = find_scheduler_pids(rt)

    hb_p = rt / "HEARTBEAT.json"
    hb = load_json(hb_p) if hb_p.is_file() else {}

    # Check symlinks & critical preserved paths in prod repo
    preserved_checks: dict[str, Any] = {}
    for rel in (
        "manifests",
        "research/original_paper_faithful_baseline",
        "research/uarcap_query_guided_selection/configs/server_paths.json",
    ):
        p = prod / rel
        preserved_checks[rel] = {
            "exists": p.exists(),
            "is_symlink": p.is_symlink(),
            "symlink_target": os.readlink(p) if p.is_symlink() else None,
        }

    # Check P5 A3 upstream QFES utility files (0-GPU prerequisite)
    p5_a3_prereqs: dict[str, Any] = {}
    for db in ("msrvtt_orig", "videoufo_100k", "videoufo_full"):
        up = rt / "assets" / "qfes" / f"{db}__f5_cap_utility__k7.json"
        p5_a3_prereqs[db] = {"utility_path": str(up), "exists": up.is_file()}
    cal_p = rt / "assets" / "adaptive" / "P5_DEV300_CALIBRATION_RECEIPT.json"
    p5_a3_prereqs["calibration_receipt"] = {"path": str(cal_p), "exists": cal_p.is_file()}

    # Check P6/P7 shared Vicuna tokenizer dir and MSVD assets
    vicuna_dir = str(assets.get("vicuna_tokenizer_dir", ""))
    p6_p7_assets = {
        "vicuna_tokenizer_dir": {"path": vicuna_dir, "exists": Path(vicuna_dir).is_dir() if vicuna_dir else False},
        "fusion_checkpoint": {"path": str(assets.get("fusion_checkpoint", "")), "exists": Path(str(assets.get("fusion_checkpoint", ""))).is_file() if assets.get("fusion_checkpoint") else False},
        "msvd_checkpoint": {"path": str(assets.get("msvd_checkpoint", "")), "exists": Path(str(assets.get("msvd_checkpoint", ""))).is_file() if assets.get("msvd_checkpoint") else False},
        "msvd_test_yaml": {"path": str(assets.get("msvd_test_yaml", "")), "exists": Path(str(assets.get("msvd_test_yaml", ""))).is_file() if assets.get("msvd_test_yaml") else False},
        "msvd_indomain_rerank": {"path": str(assets.get("msvd_indomain_rerank", "")), "exists": Path(str(assets.get("msvd_indomain_rerank", ""))).is_file() if assets.get("msvd_indomain_rerank") else False},
        "msvd_external_top20": {"path": str(assets.get("msvd_external_top20", "")), "exists": Path(str(assets.get("msvd_external_top20", ""))).is_file() if assets.get("msvd_external_top20") else False},
        "msvd_test_gt_json": {"path": str(assets.get("msvd_test_gt_json", "")), "exists": Path(str(assets.get("msvd_test_gt_json", ""))).is_file() if assets.get("msvd_test_gt_json") else False},
    }

    # Verify PATCH_ALLOWLIST.json integrity in source checkout
    allowlist_p = src / "research" / "uarcap_v3_selective_schedule" / "PATCH_ALLOWLIST.json"
    allowlist_ok = False
    allowlist_mismatches: list[str] = []
    if allowlist_p.is_file():
        al = load_json(allowlist_p)
        allowlist_ok = True
        for item in al.get("allowlisted_files", []):
            fp = src / item["relative_path"]
            if not fp.is_file():
                allowlist_ok = False
                allowlist_mismatches.append(f"MISSING:{item['relative_path']}")
            elif _sha256_lf(fp) != item["sha256_lf"]:
                allowlist_ok = False
                allowlist_mismatches.append(f"SHA_MISMATCH:{item['relative_path']}")

    control_markers = {
        fn: (rt / fn).is_file()
        for fn in (
            ACTIVE_POLICY_FILENAME,
            DRAIN_REQUEST_FILENAME,
            DRAIN_REACHED_FILENAME,
            MAINTENANCE_WINDOW_FILENAME,
            RESEARCH_HOLD_FILENAME,
        )
    }

    gpu_lock_path = Path(str(sp.get("gpu_lock_file") or "/home/bn/videoufo_research/gpu.lock"))
    return {
        "schema": "uarcap_v3.selective_prod_preflight.v1",
        "generated_utc": utc_now_iso(),
        "readonly": True,
        "runtime_root": str(rt),
        "prod_repo_root": str(prod),
        "source_repo_root": str(src),
        "dag": {
            "exists": dag_path.is_file(),
            "n_tasks": len(tasks),
            "state_counts": state_counts,
            "running_task_ids": running_ids,
        },
        "worker": {
            "pid_file_value": worker_pid,
            "pid_alive": worker_alive,
            "scheduler_pids_found": sched_pids,
            "heartbeat": hb,
        },
        "gpu_lock": {
            "path": str(gpu_lock_path),
            "exists": gpu_lock_path.exists(),
        },
        "control_markers": control_markers,
        "preserved_prod_paths": preserved_checks,
        "p5_a3_prereqs": p5_a3_prereqs,
        "p6_p7_assets": p6_p7_assets,
        "patch_allowlist_source_verified": allowlist_ok,
        "patch_allowlist_mismatches": allowlist_mismatches,
        "systemd_timers": [
            _check_systemd_timer("uarcap-v3-watchdog.timer"),
            _check_systemd_timer("uarcap-v3-stage-deliver.timer"),
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only production preflight for UARCap V3 selective schedule.")
    ap.add_argument("--runtime-root", type=Path, default=Path("/home/bn/uarcap_v3_runtime"))
    ap.add_argument("--prod-repo-root", type=Path, default=Path("/home/bn/UARCap_v3_repo"))
    ap.add_argument("--source-repo-root", type=Path, required=True)
    ap.add_argument("--server-paths", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    rep = run_selective_prod_preflight(
        runtime_root=args.runtime_root,
        prod_repo_root=args.prod_repo_root,
        source_repo_root=args.source_repo_root,
        server_paths_file=args.server_paths,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["patch_allowlist_source_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
