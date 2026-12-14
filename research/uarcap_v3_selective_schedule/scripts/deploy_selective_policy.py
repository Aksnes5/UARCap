#!/usr/bin/env python3
"""Allowlist-Only Selective Policy & Engineering Patch Deployer (Default Dry-Run, Sections 11 & 16).

Safety invariants:
- Defaults to `--dry-run` (zero mutations).
- NEVER runs `git reset --hard`, `git checkout -f`, or bulk directory overwrites.
- NEVER touches `configs/server_paths.json`, symlinks (`manifests`, `original_paper_faithful_baseline`),
  `runs/`, `assets/`, or completed historical DAG tasks.
- Requires active `MAINTENANCE_WINDOW.json` and 0 running scheduler PIDs before `--apply`.
- Holds dedicated `maintenance_handoff.lock` lease (NEVER touches/deletes `gpu.lock`).
- Backs up every pre-existing target file before copying so `rollback_selective_deploy.py`
  can restore code cleanly without touching post-deploy research progress.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Callable, Sequence

from uarcap_qfes.atomic_io import atomic_write_json, load_json, sha256_file, utc_now_iso
from uarcap_qfes.constants import (
    STATE_BLOCKED_BY_ASSET,
    STATE_BLOCKED_BY_DEPENDENCY,
    STATE_FAILED,
    STATE_PENDING,
    TERMINAL_SUCCESS_STATES,
)
from uarcap_qfes.execution_policy import (
    ACTIVE_POLICY_FILENAME,
    clear_research_hold,
    load_execution_policy,
    read_maintenance_window,
)
from uarcap_qfes.watchdog_recovery import acquire_maintenance_lease, find_scheduler_pids, pid_alive, read_pid

AUTHORIZED_REQUEUE_TASKS: dict[str, set[str]] = {
    "milestone__M4_P2_QFES_FREEZE": {STATE_FAILED},
    "milestone__M5_P2_QFES_CORE_24": {STATE_FAILED},
    "milestone__M6_P3_QFES_SCALES": {STATE_FAILED},
    "gate__p6_fusion_decoupled_invariance": {STATE_FAILED},
    "p5__msrvtt_orig__a3_joint_qfes_adaptive": {STATE_BLOCKED_BY_ASSET},
    "p5__videoufo_100k__a3_joint_qfes_adaptive": {STATE_BLOCKED_BY_ASSET},
    "p5__videoufo_full__a3_joint_qfes_adaptive": {STATE_BLOCKED_BY_ASSET},
    "milestone__M7_P5_ADAPTIVE_15": {STATE_BLOCKED_BY_DEPENDENCY},
}


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _is_forbidden_path(rel: str, forbidden: Sequence[str]) -> bool:
    norm = rel.replace("\\", "/").strip("/")
    for f in forbidden:
        fn = f.replace("\\", "/").strip("/")
        if norm == fn or norm.startswith(fn + "/"):
            return True
    return False


def deploy_selective_schedule(
    *,
    source_repo_root: Path,
    prod_repo_root: Path,
    runtime_root: Path,
    policy_source_path: Path | None = None,
    allowlist_path: Path | None = None,
    apply: bool = False,
    find_sched_fn: Callable[[Path], list[int]] = lambda rt: find_scheduler_pids(rt),
    pid_alive_fn: Callable[[int | None], bool] = pid_alive,
) -> dict[str, Any]:
    src = Path(source_repo_root)
    prod = Path(prod_repo_root)
    rt = Path(runtime_root)
    al_p = allowlist_path or (src / "research" / "uarcap_v3_selective_schedule" / "PATCH_ALLOWLIST.json")
    pol_src = policy_source_path or (src / "research" / "uarcap_v3_selective_schedule" / "RESEARCH_EXECUTION_POLICY_20261214.json")

    allowlist_doc = load_json(al_p)
    forbidden = list(allowlist_doc.get("forbidden_overwrite_paths", []))
    policy = load_execution_policy(pol_src)

    # 1. Verify every allowlisted source file SHA256 and ensure zero overlap with forbidden paths
    planned_copies: list[dict[str, Any]] = []
    for item in allowlist_doc.get("allowlisted_files", []):
        rel = str(item["relative_path"]).replace("\\", "/")
        if _is_forbidden_path(rel, forbidden):
            raise RuntimeError(f"REFUSED: allowlist entry overlaps forbidden path: {rel}")
        src_file = src / rel
        if not src_file.is_file():
            raise FileNotFoundError(f"Allowlisted source file missing: {src_file}")
        actual_sha = _sha256_lf(src_file)
        if actual_sha != item["sha256_lf"]:
            raise RuntimeError(f"SHA256 mismatch for {rel}: expected {item['sha256_lf']}, got {actual_sha}")
        dst_file = prod / rel
        if dst_file.is_symlink():
            raise RuntimeError(f"REFUSED: target path is a symlink in production repo: {dst_file}")
        planned_copies.append(
            {
                "relative_path": rel,
                "src": str(src_file),
                "dst": str(dst_file),
                "dst_existed_before": dst_file.is_file(),
                "src_sha256_lf": actual_sha,
            }
        )

    # 2. Inspect planned DAG requeues (STRICTLY authorized recoverable tasks only)
    dag_path = rt / "TASK_DAG_LIVE.json"
    dag_doc = load_json(dag_path) if dag_path.is_file() else None
    planned_requeues: list[dict[str, Any]] = []
    if dag_doc is not None:
        for t in dag_doc.get("tasks", []):
            tid = str(t["task_id"])
            st = str(t.get("state", ""))
            if st in TERMINAL_SUCCESS_STATES:
                continue
            allowed_from = AUTHORIZED_REQUEUE_TASKS.get(tid)
            if allowed_from and st in allowed_from:
                planned_requeues.append({"task_id": tid, "from_state": st, "to_state": STATE_PENDING})

    if not apply:
        return {
            "schema": "uarcap_v3.selective_deploy_plan.v1",
            "mode": "DRY_RUN_READ_ONLY",
            "generated_utc": utc_now_iso(),
            "policy_id": policy.policy_id,
            "policy_sha256": policy.policy_sha256,
            "n_files_to_deploy": len(planned_copies),
            "files": planned_copies,
            "planned_dag_requeues": planned_requeues,
            "maintenance_window_active": read_maintenance_window(rt) is not None,
        }

    # 3. Real `--apply` safety gates
    if read_maintenance_window(rt) is None:
        raise RuntimeError("REFUSED_APPLY: MAINTENANCE_WINDOW.json is NOT active. Enter maintenance first.")
    wpid = read_pid(rt)
    sched_pids = find_sched_fn(rt)
    if (wpid and pid_alive_fn(wpid)) or sched_pids:
        raise RuntimeError(
            f"REFUSED_APPLY: active worker still running (worker_pid={wpid}, sched_pids={sched_pids}). Wait for boundary first."
        )

    deploy_id = "deploy_" + utc_now_iso().replace(":", "").replace("-", "").replace(".", "")
    backup_dir = rt / "deploy_backups" / deploy_id
    backup_files_dir = backup_dir / "code_backup"
    lease_path = rt / "maintenance_handoff.lock"

    with acquire_maintenance_lease(lease_path, owner_tag=deploy_id):
        backup_files_dir.mkdir(parents=True, exist_ok=True)
        backup_entries: list[dict[str, Any]] = []

        # Backup pre-deploy policy and DAG snapshot (for audit only; rollback never overwrites post-deploy DAG progress)
        active_pol_dst = rt / ACTIVE_POLICY_FILENAME
        had_prior_policy = active_pol_dst.is_file()
        prior_policy_backup = None
        if had_prior_policy:
            prior_policy_backup = str(backup_dir / "PRE_DEPLOY_ACTIVE_EXECUTION_POLICY.json")
            shutil.copy2(active_pol_dst, prior_policy_backup)
        if dag_path.is_file():
            shutil.copy2(dag_path, backup_dir / "PRE_DEPLOY_TASK_DAG_LIVE.json")

        # Backup & copy each allowlisted file atomically
        for entry in planned_copies:
            rel = entry["relative_path"]
            src_f = Path(entry["src"])
            dst_f = Path(entry["dst"])
            bkp_rel = None
            pre_sha = None
            if dst_f.is_file():
                bkp_target = backup_files_dir / rel
                bkp_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst_f, bkp_target)
                bkp_rel = rel
                pre_sha = _sha256_lf(dst_f)
            backup_entries.append(
                {
                    "relative_path": rel,
                    "existed_before": dst_f.is_file(),
                    "backup_relative_path": bkp_rel,
                    "pre_deploy_sha256_lf": pre_sha,
                    "post_deploy_sha256_lf": entry["src_sha256_lf"],
                }
            )
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst_f.with_suffix(dst_f.suffix + ".tmp_deploy")
            raw_lf = src_f.read_bytes().replace(b"\r\n", b"\n")
            tmp_dst.write_bytes(raw_lf)
            if rel.endswith(".sh"):
                try:
                    os.chmod(tmp_dst, 0o755)
                except OSError:
                    pass
            os.replace(tmp_dst, dst_f)

        # Install ACTIVE_EXECUTION_POLICY.json
        raw_pol = pol_src.read_bytes().replace(b"\r\n", b"\n")
        tmp_pol = active_pol_dst.with_suffix(".json.tmp_deploy")
        tmp_pol.write_bytes(raw_pol)
        os.replace(tmp_pol, active_pol_dst)
        clear_research_hold(rt)

        # Apply ONLY the authorized requeues to TASK_DAG_LIVE.json (NEVER touching completed or deferred tasks!)
        applied_requeues: list[dict[str, Any]] = []
        if dag_doc is not None and planned_requeues:
            req_map = {r["task_id"]: r for r in planned_requeues}
            for t in dag_doc.get("tasks", []):
                tid = str(t["task_id"])
                if tid in req_map and t.get("state") not in TERMINAL_SUCCESS_STATES:
                    t["state"] = STATE_PENDING
                    t["failure_reason"] = None
                    t["blocked_reason"] = None
                    t["finished_utc"] = None
                    t["attempts"] = 0
                    applied_requeues.append(req_map[tid])
            dag_doc["updated_utc"] = utc_now_iso()
            atomic_write_json(dag_path, dag_doc)

        backup_manifest = {
            "schema": "uarcap_v3.selective_deploy_backup_manifest.v1",
            "deploy_id": deploy_id,
            "deployed_utc": utc_now_iso(),
            "prod_repo_root": str(prod),
            "runtime_root": str(rt),
            "source_repo_root": str(src),
            "policy_id": policy.policy_id,
            "policy_sha256": sha256_file(active_pol_dst),
            "had_prior_active_policy": had_prior_policy,
            "prior_policy_backup": prior_policy_backup,
            "files": backup_entries,
            "applied_dag_requeues": applied_requeues,
            "rollback_preserves_post_deploy_progress": True,
        }
        atomic_write_json(backup_dir / "BACKUP_MANIFEST.json", backup_manifest)
        atomic_write_json(rt / "LATEST_SELECTIVE_DEPLOY.json", {"deploy_id": deploy_id, "backup_dir": str(backup_dir), "manifest_path": str(backup_dir / "BACKUP_MANIFEST.json"), "deployed_utc": backup_manifest["deployed_utc"]})
        return {
            "schema": "uarcap_v3.selective_deploy_receipt.v1",
            "mode": "APPLIED",
            "ok": True,
            "deploy_id": deploy_id,
            "backup_dir": str(backup_dir),
            "n_files_deployed": len(backup_entries),
            "applied_dag_requeues": applied_requeues,
            "active_policy_path": str(active_pol_dst),
        }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Allowlist-only deployer for UARCap V3 selective schedule (default dry-run).")
    ap.add_argument("--source-repo-root", type=Path, required=True)
    ap.add_argument("--prod-repo-root", type=Path, default=Path("/home/bn/UARCap_v3_repo"))
    ap.add_argument("--runtime-root", type=Path, default=Path("/home/bn/uarcap_v3_runtime"))
    ap.add_argument("--policy-file", type=Path, default=None)
    ap.add_argument("--allowlist-file", type=Path, default=None)
    ap.add_argument("--apply", action="store_true", help="Apply allowlisted patch (default is read-only dry-run)")
    args = ap.parse_args(argv)

    res = deploy_selective_schedule(
        source_repo_root=args.source_repo_root,
        prod_repo_root=args.prod_repo_root,
        runtime_root=args.runtime_root,
        policy_source_path=args.policy_file,
        allowlist_path=args.allowlist_file,
        apply=args.apply,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
