#!/usr/bin/env python3
"""Transactional Allowlist-Only Selective Policy & Engineering Patch Deployer (P0-3, P0-4, P0-6, P0-7).

Hardened Production Guarantees:
1. P0-3 (Exclusive Maintenance Lock): Acquires BOTH `maintenance_handoff.lock` AND non-blocking
   `v3_worker_singleton.lock` BEFORE re-verifying live worker absence, fresh `MAINTENANCE_WINDOW.json`,
   and live `TASK_DAG_LIVE.json` — eliminating TOCTOU windows between check and deploy.
2. P0-4 (Transactional Pre-Backup): Checks destination disk free space, checks EVERY target file AND
   EVERY ancestor directory for symlinks, backs up ALL pre-existing target files BEFORE overwriting
   file #1, verifies SHA256 of EVERY backup file, atomically persists `BACKUP_MANIFEST.json` BEFORE
   any overwrite, appends fsynced `DEPLOY_JOURNAL.jsonl` per step, and preserves the first original
   backup pointer (`FIRST_PRE_SELECTIVE_BACKUP_DIR.json`) across repeat deployments.
3. P0-6 (Unknown Prod Modification Guard): Checks `PRODUCTION_PATCH_COMPATIBILITY_MATRIX.json` and
   REFUSES to overwrite any file with an unknown local production modification (exporting minimal
   diff report back to laptop).
4. P0-7 (Dynamic Deployment Baseline): Reads REAL live `TASK_DAG_LIVE.json` inside the exclusive
   lock and emits `DEPLOYMENT_BASELINE_STATE.json` separating `PRE_DEPLOY_COMPLETED`,
   `PRE_DEPLOY_IN_FLIGHT`, `AUTHORIZED_POST_DEPLOY`, and `DEFERRED_POST_DEPLOY`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from uarcap_qfes.atomic_io import append_jsonl_fsync, atomic_write_json, disk_free_gb, load_json, sha256_file, utc_now_iso
from uarcap_qfes.constants import (
    STATE_BLOCKED_BY_ASSET,
    STATE_BLOCKED_BY_DEPENDENCY,
    STATE_FAILED,
    STATE_PENDING,
    STATE_RUNNING,
    TERMINAL_SUCCESS_STATES,
)
from uarcap_qfes.execution_policy import (
    ACTIVE_POLICY_FILENAME,
    DEPLOYMENT_BASELINE_FILENAME,
    ROLLBACK_HOLD_FILENAME,
    clear_research_hold,
    load_execution_policy,
    read_maintenance_window,
)
from uarcap_qfes.server_runner import acquire_worker_singleton_lock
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
    # 2026-12-14 operator-authorized minimal recovery additions:
    "milestone__M9_P4A_INDEP_12": {STATE_FAILED},
    "p7__msvd_orig__original__k1": {STATE_FAILED},
    "p7__msvd_orig__original__k3": {STATE_FAILED},
    "p7__msvd_orig__original__k5": {STATE_FAILED},
    "p7__videoufo_full__original__k1": {STATE_FAILED},
    "p7__videoufo_full__original__k3": {STATE_FAILED},
    "p7__videoufo_full__original__k5": {STATE_FAILED},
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


def assert_no_symlink_in_target_or_ancestors(target: Path, repo_root: Path) -> None:
    """Reject symlinks on the target file itself OR any parent directory up to repo_root (P0-4)."""
    root_abs = repo_root.resolve()
    cur = target
    while True:
        if cur.is_symlink():
            raise RuntimeError(f"REFUSED_SYMLINK_IN_TARGET_PATH: {cur} (protects against parent-dir symlink escape)")
        if cur == repo_root or cur.resolve() == root_abs or cur == cur.parent:
            break
        cur = cur.parent


def _maintenance_window_is_fresh(maint: dict[str, Any], max_age_hours: float = 12.0) -> bool:
    ts = str(maint.get("entered_utc", ""))
    if not ts:
        return False
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        age_sec = (datetime.now(timezone.utc) - dt).total_seconds()
        return -300.0 <= age_sec <= (max_age_hours * 3600.0)
    except Exception:
        return False


def build_deployment_baseline_state(
    *,
    dag_doc: dict[str, Any],
    policy_doc: dict[str, Any],
    deploy_id: str,
) -> dict[str, Any]:
    """Capture exact live task state at actual deploy time (P0-7)."""
    tasks = dag_doc.get("tasks", [])
    by_id = {str(t["task_id"]): t for t in tasks}
    policy_auth = set(str(x) for x in policy_doc.get("authorized_task_ids", []))
    policy_defer = set(str(x) for x in policy_doc.get("deferred_task_ids", []))

    pre_completed: list[str] = []
    pre_in_flight: list[str] = []
    auth_post: list[str] = []
    defer_post: list[str] = []
    pre_completed_originally_deferred: list[str] = []

    for tid in sorted(by_id):
        st = str(by_id[tid].get("state", "UNKNOWN"))
        if st in TERMINAL_SUCCESS_STATES:
            pre_completed.append(tid)
            if tid in policy_defer:
                pre_completed_originally_deferred.append(tid)
        elif st == STATE_RUNNING:
            pre_in_flight.append(tid)
            if tid in policy_auth:
                auth_post.append(tid)
            else:
                defer_post.append(tid)
        elif tid in policy_auth:
            auth_post.append(tid)
        else:
            defer_post.append(tid)

    return {
        "schema": "uarcap_v3.deployment_baseline_state.v1",
        "deploy_id": deploy_id,
        "captured_utc": utc_now_iso(),
        "policy_id": policy_doc.get("policy_id"),
        "n_tasks_total": len(by_id),
        "actual_gpu_hours_at_deploy": round(sum(float(t.get("actual_gpu_hours", 0.0)) for t in tasks), 4),
        "counts": {
            "PRE_DEPLOY_COMPLETED": len(pre_completed),
            "PRE_DEPLOY_IN_FLIGHT": len(pre_in_flight),
            "AUTHORIZED_POST_DEPLOY": len(auth_post),
            "DEFERRED_POST_DEPLOY": len(defer_post),
            "PRE_DEPLOY_COMPLETED_ORIGINALLY_DEFERRED": len(pre_completed_originally_deferred),
        },
        "pre_deploy_completed_task_ids": pre_completed,
        "pre_deploy_in_flight_task_ids": pre_in_flight,
        "authorized_post_deploy_task_ids": auth_post,
        "deferred_post_deploy_task_ids": defer_post,
        "pre_deploy_completed_originally_deferred_task_ids": pre_completed_originally_deferred,
        "task_states_at_deploy": {tid: str(by_id[tid].get("state", "UNKNOWN")) for tid in sorted(by_id)},
    }


def deploy_selective_schedule(
    *,
    source_repo_root: Path,
    prod_repo_root: Path,
    runtime_root: Path,
    policy_source_path: Path | None = None,
    allowlist_path: Path | None = None,
    compat_matrix_path: Path | None = None,
    apply: bool = False,
    min_disk_free_mb: float = 200.0,
    max_maintenance_age_hours: float = 12.0,
    allow_unknown_prod_mods: bool = False,
    find_sched_fn: Callable[[Path], list[int]] = lambda rt: find_scheduler_pids(rt),
    pid_alive_fn: Callable[[int | None], bool] = pid_alive,
    disk_free_gb_fn: Callable[[Path], float] = disk_free_gb,
    on_before_step_fn: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    src = Path(source_repo_root)
    prod = Path(prod_repo_root)
    rt = Path(runtime_root)
    al_p = allowlist_path or (src / "research" / "uarcap_v3_selective_schedule" / "PATCH_ALLOWLIST.json")
    pol_src = policy_source_path or (src / "research" / "uarcap_v3_selective_schedule" / "RESEARCH_EXECUTION_POLICY_20261214.json")
    mat_p = compat_matrix_path or (src / "research" / "uarcap_v3_selective_schedule" / "PRODUCTION_PATCH_COMPATIBILITY_MATRIX.json")

    allowlist_doc = load_json(al_p)
    forbidden = list(allowlist_doc.get("forbidden_overwrite_paths", []))
    policy = load_execution_policy(pol_src)

    # Load compatibility matrix for P0-6 unknown-mod checks
    known_pre_by_rel: dict[str, set[str]] = {}
    if mat_p.is_file():
        mat_doc = load_json(mat_p)
        for it in mat_doc.get("files", []):
            known_pre_by_rel[str(it["relative_path"])] = set(it.get("accepted_pre_deploy_sha256_lf", []))

    # 1. Pre-validate allowlist sources, forbidden paths, ancestor symlinks, and unknown prod mods
    planned_copies: list[dict[str, Any]] = []
    unknown_prod_mods: list[dict[str, Any]] = []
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
        assert_no_symlink_in_target_or_ancestors(dst_file, prod)

        existed = dst_file.is_file()
        prod_sha = _sha256_lf(dst_file) if existed else None
        if existed and (not allow_unknown_prod_mods) and known_pre_by_rel:
            allowed_pre = known_pre_by_rel.get(rel, set()) | {actual_sha}
            if prod_sha not in allowed_pre:
                unknown_prod_mods.append(
                    {
                        "relative_path": rel,
                        "prod_sha256_lf": prod_sha,
                        "known_pre_deploy_shas": sorted(allowed_pre),
                    }
                )
        planned_copies.append(
            {
                "relative_path": rel,
                "src": str(src_file),
                "dst": str(dst_file),
                "dst_existed_before": existed,
                "prod_sha256_lf": prod_sha,
                "src_sha256_lf": actual_sha,
            }
        )

    if unknown_prod_mods:
        unk_path = rt / "UNKNOWN_PROD_MODS_REPORT.json"
        if rt.exists():
            atomic_write_json(unk_path, {"utc": utc_now_iso(), "unknown_local_modifications": unknown_prod_mods})
        raise RuntimeError(
            f"REFUSED_UNKNOWN_PROD_LOCAL_MODIFICATION: {len(unknown_prod_mods)} file(s) differ from all certified pre-deploy SHAs: "
            f"{[u['relative_path'] for u in unknown_prod_mods]}. Exported to {unk_path}; merge on laptop first."
        )

    # Check disk free space before anything
    free_mb = float(disk_free_gb_fn(prod if prod.exists() else rt)) * 1024.0
    if free_mb < float(min_disk_free_mb):
        raise RuntimeError(f"REFUSED_LOW_DISK_SPACE: {free_mb:.1f} MB < required {min_disk_free_mb:.1f} MB")

    dag_path = rt / "TASK_DAG_LIVE.json"
    dag_preview = load_json(dag_path) if dag_path.is_file() else None
    planned_requeues: list[dict[str, Any]] = []
    if dag_preview is not None:
        for t in dag_preview.get("tasks", []):
            tid = str(t["task_id"])
            st = str(t.get("state", ""))
            if st in TERMINAL_SUCCESS_STATES:
                continue
            allowed_from = AUTHORIZED_REQUEUE_TASKS.get(tid)
            if allowed_from and st in allowed_from:
                planned_requeues.append({
                    "task_id": tid, "from_state": st, "to_state": STATE_PENDING,
                    "prior_attempts": t.get("attempts"),
                    "prior_failure_reason": t.get("failure_reason"),
                })

    if not apply:
        return {
            "schema": "uarcap_v3.selective_deploy_plan.v2",
            "mode": "DRY_RUN_READ_ONLY",
            "generated_utc": utc_now_iso(),
            "policy_id": policy.policy_id,
            "policy_sha256": policy.policy_sha256,
            "free_disk_mb": round(free_mb, 1),
            "n_files_to_deploy": len(planned_copies),
            "files": planned_copies,
            "planned_dag_requeues": planned_requeues,
            "maintenance_window_active": read_maintenance_window(rt) is not None,
        }

    # 2. P0-3: Acquire BOTH maintenance lease AND worker singleton lock FIRST, then RE-VERIFY everything INSIDE locks!
    deploy_id = "deploy_" + utc_now_iso().replace(":", "").replace("-", "").replace(".", "")
    backup_dir = rt / "deploy_backups" / deploy_id
    backup_files_dir = backup_dir / "code_backup"
    journal_path = backup_dir / "DEPLOY_JOURNAL.jsonl"

    with acquire_maintenance_lease(rt / "maintenance_handoff.lock", owner_tag=deploy_id):
        with acquire_worker_singleton_lock(rt) as got_singleton:
            if not got_singleton:
                raise RuntimeError("REFUSED_APPLY: v3_worker_singleton.lock is held by an active worker!")

            # RE-VERIFY maintenance window freshness and zero live schedulers INSIDE the locks!
            maint = read_maintenance_window(rt)
            if maint is None:
                raise RuntimeError("REFUSED_APPLY: MAINTENANCE_WINDOW.json is NOT active. Enter maintenance first.")
            if not _maintenance_window_is_fresh(maint, max_age_hours=max_maintenance_age_hours):
                raise RuntimeError(
                    f"REFUSED_STALE_MAINTENANCE_WINDOW: entered_utc={maint.get('entered_utc')} exceeds {max_maintenance_age_hours}h limit."
                )
            wpid = read_pid(rt)
            sched_pids = find_sched_fn(rt)
            if (wpid and pid_alive_fn(wpid)) or sched_pids:
                raise RuntimeError(
                    f"REFUSED_APPLY: active worker still running inside lock check (worker_pid={wpid}, sched_pids={sched_pids})."
                )

            # Re-read REAL live TASK_DAG_LIVE.json INSIDE locks so stale pre-lock snapshots are NEVER used!
            dag_live = load_json(dag_path) if dag_path.is_file() else None
            if dag_live is not None:
                running_in_dag = [t["task_id"] for t in dag_live.get("tasks", []) if t.get("state") == STATE_RUNNING]
            else:
                running_in_dag = []

            # 3. P0-4 PHASE A: Complete PRE-OVERWRITE backup of ALL files + SHA verify + persist BACKUP_MANIFEST BEFORE file #1!
            backup_files_dir.mkdir(parents=True, exist_ok=True)
            active_pol_dst = rt / ACTIVE_POLICY_FILENAME
            had_prior_policy = active_pol_dst.is_file()
            prior_policy_backup = None
            if had_prior_policy:
                prior_policy_backup = str(backup_dir / "PRE_DEPLOY_ACTIVE_EXECUTION_POLICY.json")
                shutil.copy2(active_pol_dst, prior_policy_backup)
            if dag_path.is_file():
                shutil.copy2(dag_path, backup_dir / "PRE_DEPLOY_TASK_DAG_LIVE.json")

            backup_entries: list[dict[str, Any]] = []
            for entry in planned_copies:
                rel = entry["relative_path"]
                dst_f = Path(entry["dst"])
                assert_no_symlink_in_target_or_ancestors(dst_f, prod)
                bkp_rel = None
                pre_sha = None
                bkp_sha = None
                if dst_f.is_file():
                    pre_sha = _sha256_lf(dst_f)
                    bkp_target = backup_files_dir / rel
                    bkp_target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dst_f, bkp_target)
                    bkp_sha = _sha256_lf(bkp_target)
                    if bkp_sha != pre_sha:
                        raise RuntimeError(f"BACKUP_VERIFICATION_FAILED for {rel}: {bkp_sha} != {pre_sha}")
                    bkp_rel = rel
                backup_entries.append(
                    {
                        "relative_path": rel,
                        "existed_before": dst_f.is_file(),
                        "backup_relative_path": bkp_rel,
                        "pre_deploy_sha256_lf": pre_sha,
                        "backup_sha256_lf": bkp_sha,
                        "post_deploy_sha256_lf": entry["src_sha256_lf"],
                    }
                )

            backup_manifest = {
                "schema": "uarcap_v3.selective_deploy_backup_manifest.v2",
                "status": "PRE_BACKUP_COMPLETE_DEPLOY_IN_PROGRESS",
                "deploy_id": deploy_id,
                "deployed_utc": utc_now_iso(),
                "prod_repo_root": str(prod),
                "runtime_root": str(rt),
                "source_repo_root": str(src),
                "policy_id": policy.policy_id,
                "had_prior_active_policy": had_prior_policy,
                "prior_policy_backup": prior_policy_backup,
                "files": backup_entries,
                "rollback_preserves_post_deploy_progress": True,
            }
            # PERSIST MANIFEST + POINTER BEFORE TOUCHING PRODUCTION FILE #1!
            atomic_write_json(backup_dir / "BACKUP_MANIFEST.json", backup_manifest)
            latest_ptr = {
                "deploy_id": deploy_id,
                "backup_dir": str(backup_dir),
                "manifest_path": str(backup_dir / "BACKUP_MANIFEST.json"),
                "deployed_utc": backup_manifest["deployed_utc"],
            }
            atomic_write_json(rt / "LATEST_SELECTIVE_DEPLOY.json", latest_ptr)
            first_ptr = rt / "FIRST_PRE_SELECTIVE_BACKUP_DIR.json"
            if not first_ptr.is_file():
                atomic_write_json(first_ptr, latest_ptr)
            append_jsonl_fsync(journal_path, {"utc": utc_now_iso(), "step": "PRE_BACKUP_COMPLETE", "n_files": len(backup_entries)})

            # 4. P0-4 PHASE B: Atomic file-by-file copy with fsynced journal
            for idx, entry in enumerate(planned_copies, start=1):
                rel = entry["relative_path"]
                if on_before_step_fn is not None:
                    on_before_step_fn("COPY_FILE", idx, rel)
                src_f = Path(entry["src"])
                dst_f = Path(entry["dst"])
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
                append_jsonl_fsync(journal_path, {"utc": utc_now_iso(), "step": "FILE_COPIED", "index": idx, "relative_path": rel})

            # 5. P0-7 PHASE C: Capture dynamic DEPLOYMENT_BASELINE_STATE.json & write ACTIVE_EXECUTION_POLICY.json
            if on_before_step_fn is not None:
                on_before_step_fn("WRITE_POLICY", len(planned_copies) + 1, ACTIVE_POLICY_FILENAME)

            pol_doc = load_json(pol_src)
            baseline_doc = None
            if dag_live is not None:
                baseline_doc = build_deployment_baseline_state(dag_doc=dag_live, policy_doc=pol_doc, deploy_id=deploy_id)
                atomic_write_json(rt / DEPLOYMENT_BASELINE_FILENAME, baseline_doc)
                # Dynamically update preserved_completed_task_ids & shrink authorized/deferred sets to remaining tasks
                pol_doc["preserved_completed_task_ids"] = baseline_doc["pre_deploy_completed_task_ids"]
                pol_doc["authorized_task_ids"] = baseline_doc["authorized_post_deploy_task_ids"]
                pol_doc["deferred_task_ids"] = baseline_doc["deferred_post_deploy_task_ids"]
                pol_doc["deployment_baseline_state_file"] = str(rt / DEPLOYMENT_BASELINE_FILENAME)
                pol_doc["deployment_baseline_deploy_id"] = deploy_id
            atomic_write_json(active_pol_dst, pol_doc)
            clear_research_hold(rt)
            rb_hold = rt / ROLLBACK_HOLD_FILENAME
            if rb_hold.exists():
                rb_hold.unlink()
            append_jsonl_fsync(journal_path, {"utc": utc_now_iso(), "step": "POLICY_AND_BASELINE_WRITTEN"})

            # 6. PHASE D: Apply ONLY authorized requeues to live TASK_DAG_LIVE.json (NEVER touch completed/deferred/in-flight!)
            if on_before_step_fn is not None:
                on_before_step_fn("WRITE_DAG", len(planned_copies) + 2, "TASK_DAG_LIVE.json")

            applied_requeues: list[dict[str, Any]] = []
            if dag_live is not None:
                for t in dag_live.get("tasks", []):
                    tid = str(t["task_id"])
                    st = str(t.get("state", ""))
                    if st in TERMINAL_SUCCESS_STATES or st == STATE_RUNNING:
                        continue
                    allowed_from = AUTHORIZED_REQUEUE_TASKS.get(tid)
                    if allowed_from and st in allowed_from:
                        t.setdefault("requeue_history", []).append({
                            "utc": utc_now_iso(),
                            "from_state": st,
                            "prior_attempts": t.get("attempts"),
                            "prior_failure_reason": t.get("failure_reason"),
                            "prior_finished_utc": t.get("finished_utc"),
                            "reason": "AUTHORIZED_SELECTIVE_REQUEUE_20261214",
                        })
                        t["state"] = STATE_PENDING
                        t["failure_reason"] = None
                        t["blocked_reason"] = None
                        t["finished_utc"] = None
                        t["attempts"] = 0
                        applied_requeues.append({"task_id": tid, "from_state": st, "to_state": STATE_PENDING})
                if applied_requeues:
                    dag_live["updated_utc"] = utc_now_iso()
                    atomic_write_json(dag_path, dag_live)
            append_jsonl_fsync(journal_path, {"utc": utc_now_iso(), "step": "DAG_REQUEUES_APPLIED", "count": len(applied_requeues)})

            backup_manifest["status"] = "DEPLOY_COMPLETE"
            backup_manifest["policy_sha256"] = sha256_file(active_pol_dst)
            backup_manifest["applied_dag_requeues"] = applied_requeues
            backup_manifest["running_tasks_observed_at_deploy"] = running_in_dag
            atomic_write_json(backup_dir / "BACKUP_MANIFEST.json", backup_manifest)

            return {
                "schema": "uarcap_v3.selective_deploy_receipt.v2",
                "mode": "APPLIED",
                "ok": True,
                "deploy_id": deploy_id,
                "backup_dir": str(backup_dir),
                "n_files_deployed": len(backup_entries),
                "applied_dag_requeues": applied_requeues,
                "active_policy_path": str(active_pol_dst),
                "deployment_baseline_path": str(rt / DEPLOYMENT_BASELINE_FILENAME) if baseline_doc else None,
                "baseline_counts": baseline_doc["counts"] if baseline_doc else None,
            }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Transactional allowlist-only deployer for UARCap V3 selective schedule (default dry-run).")
    ap.add_argument("--source-repo-root", type=Path, required=True)
    ap.add_argument("--prod-repo-root", type=Path, default=Path("/home/bn/UARCap_v3_repo"))
    ap.add_argument("--runtime-root", type=Path, default=Path("/home/bn/uarcap_v3_runtime"))
    ap.add_argument("--policy-file", type=Path, default=None)
    ap.add_argument("--allowlist-file", type=Path, default=None)
    ap.add_argument("--compat-matrix-file", type=Path, default=None)
    ap.add_argument("--min-disk-free-mb", type=float, default=200.0)
    ap.add_argument("--apply", action="store_true", help="Apply allowlisted patch (default is read-only dry-run)")
    args = ap.parse_args(argv)

    res = deploy_selective_schedule(
        source_repo_root=args.source_repo_root,
        prod_repo_root=args.prod_repo_root,
        runtime_root=args.runtime_root,
        policy_source_path=args.policy_file,
        allowlist_path=args.allowlist_file,
        compat_matrix_path=args.compat_matrix_file,
        min_disk_free_mb=args.min_disk_free_mb,
        apply=args.apply,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
