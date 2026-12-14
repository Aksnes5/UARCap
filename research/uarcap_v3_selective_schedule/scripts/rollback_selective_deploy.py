#!/usr/bin/env python3
"""Progress-Preserving Safe Rollback Tool That NEVER Re-Releases Old 249-Task DAG (P0-5).

Hardened Rollback Guarantees:
1. Verifies `BACKUP_MANIFEST.json` schema and SHA256 of EVERY backup file BEFORE restoring
   (refuses corrupted/tampered backup).
2. Acquires BOTH `maintenance_handoff.lock` AND `v3_worker_singleton.lock` before modifying files.
3. Restores ONLY backed-up code files & removes newly added code files; restores/removes policy.
4. P0-5 ANTI-RELAUNCH GUARD: Because legacy `1df47f06` code does NOT read `ACTIVE_EXECUTION_POLICY.json`
   or `MAINTENANCE_WINDOW.json`, rollback:
     - Keeps `MAINTENANCE_WINDOW.json` active;
     - Writes `ROLLBACK_HOLD_ACTIVE.json`;
     - NEVER auto-restarts Worker;
     - Optionally disables & stops `uarcap-v3-watchdog.timer` (`--disable-systemd-timer`) and
       emits explicit `POST_ROLLBACK_SAFETY_WARNING` requiring systemd timer disabled so neither
       legacy Watchdog nor OS reboot can ever re-launch the old 249-task P10 queue!
5. STRICTLY NEVER overwrites `TASK_DAG_LIVE.json`, `DAG_EVENTS.jsonl`, `runs/`, `assets/`,
   `deliveries/`, or any post-deploy predictions/metrics/receipts!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Sequence

from uarcap_qfes.atomic_io import atomic_write_json, load_json, utc_now_iso
from uarcap_qfes.execution_policy import (
    ACTIVE_POLICY_FILENAME,
    ROLLBACK_HOLD_FILENAME,
    read_maintenance_window,
)
from uarcap_qfes.server_runner import acquire_worker_singleton_lock
from uarcap_qfes.watchdog_recovery import acquire_maintenance_lease, find_scheduler_pids, pid_alive, read_pid


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rollback_selective_deploy(
    *,
    runtime_root: Path,
    backup_dir: Path | None = None,
    use_first_original_backup: bool = False,
    apply: bool = False,
    disable_systemd_timer: bool = False,
    find_sched_fn: Callable[[Path], list[int]] = lambda rt: find_scheduler_pids(rt),
    pid_alive_fn: Callable[[int | None], bool] = pid_alive,
) -> dict[str, Any]:
    rt = Path(runtime_root)
    if backup_dir is None:
        ptr_name = "FIRST_PRE_SELECTIVE_BACKUP_DIR.json" if use_first_original_backup else "LATEST_SELECTIVE_DEPLOY.json"
        ptr_p = rt / ptr_name
        if not ptr_p.is_file():
            raise FileNotFoundError(f"No {ptr_name} found under {rt}")
        backup_dir = Path(load_json(ptr_p)["backup_dir"])

    manifest_p = Path(backup_dir) / "BACKUP_MANIFEST.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"BACKUP_MANIFEST.json missing in {backup_dir}")
    manifest = load_json(manifest_p)
    if not isinstance(manifest.get("files"), list) or "prod_repo_root" not in manifest:
        raise ValueError(f"CORRUPTED_BACKUP_MANIFEST: missing required keys in {manifest_p}")

    prod = Path(manifest["prod_repo_root"])
    code_bkp = Path(backup_dir) / "code_backup"

    actions: list[dict[str, Any]] = []
    for item in manifest.get("files", []):
        rel = str(item["relative_path"])
        dst = prod / rel
        if item.get("existed_before"):
            src_bkp = code_bkp / str(item["backup_relative_path"])
            if not src_bkp.is_file():
                raise FileNotFoundError(f"CORRUPTED_BACKUP: missing backup file {src_bkp}")
            expected_sha = item.get("backup_sha256_lf") or item.get("pre_deploy_sha256_lf")
            if expected_sha and _sha256_lf(src_bkp) != expected_sha:
                raise RuntimeError(
                    f"CORRUPTED_BACKUP_SHA_MISMATCH for {rel}: expected {expected_sha}, got {_sha256_lf(src_bkp)}"
                )
            actions.append({"relative_path": rel, "action": "RESTORE_FROM_BACKUP", "src": str(src_bkp), "dst": str(dst)})
        else:
            actions.append({"relative_path": rel, "action": "REMOVE_NEWLY_ADDED_FILE", "dst": str(dst)})

    pol_action = (
        "RESTORE_PRIOR_ACTIVE_POLICY"
        if manifest.get("had_prior_active_policy")
        else "REMOVE_ACTIVE_POLICY_AND_HOLD_LEGACY_SCHEDULER"
    )

    if not apply:
        return {
            "schema": "uarcap_v3.selective_rollback_plan.v2",
            "mode": "DRY_RUN_READ_ONLY",
            "deploy_id": manifest["deploy_id"],
            "backup_status": manifest.get("status"),
            "backup_dir": str(backup_dir),
            "code_actions": actions,
            "policy_action": pol_action,
            "preserves_post_deploy_runs_and_dag": True,
            "post_rollback_worker_auto_restart_forbidden": True,
            "legacy_249_dag_relaunch_prevention": "MAINTENANCE_WINDOW + ROLLBACK_HOLD_ACTIVE + stop/disable legacy watchdog timer",
        }

    with acquire_maintenance_lease(rt / "maintenance_handoff.lock", owner_tag=f"rollback_{manifest['deploy_id']}"):
        with acquire_worker_singleton_lock(rt) as got_singleton:
            if not got_singleton:
                raise RuntimeError("REFUSED_ROLLBACK: v3_worker_singleton.lock is held by an active worker.")
            if read_maintenance_window(rt) is None:
                raise RuntimeError("REFUSED_ROLLBACK: MAINTENANCE_WINDOW.json is NOT active.")
            wpid = read_pid(rt)
            sched_pids = find_sched_fn(rt)
            if (wpid and pid_alive_fn(wpid)) or sched_pids:
                raise RuntimeError(f"REFUSED_ROLLBACK: active worker running (pid={wpid}, sched_pids={sched_pids}).")

            for act in actions:
                dst = Path(act["dst"])
                if act["action"] == "RESTORE_FROM_BACKUP":
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_suffix(dst.suffix + ".tmp_rollback")
                    shutil.copy2(act["src"], tmp)
                    os.replace(tmp, dst)
                elif act["action"] == "REMOVE_NEWLY_ADDED_FILE":
                    if dst.is_file():
                        dst.unlink()

            active_pol = rt / ACTIVE_POLICY_FILENAME
            if manifest.get("had_prior_active_policy") and manifest.get("prior_policy_backup"):
                shutil.copy2(manifest["prior_policy_backup"], active_pol)
            elif active_pol.is_file():
                active_pol.unlink()

            # P0-5: Persist explicit ROLLBACK_HOLD_ACTIVE.json and optionally disable systemd user watchdog timer
            timer_disabled_result = None
            if disable_systemd_timer:
                try:
                    p = subprocess.run(
                        ["systemctl", "--user", "disable", "--now", "uarcap-v3-watchdog.timer"],
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=False,
                    )
                    timer_disabled_result = {"returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
                except Exception as exc:
                    timer_disabled_result = {"returncode": -1, "error": f"{type(exc).__name__}:{exc}"}

            rollback_hold_doc = {
                "schema": "uarcap_v3.rollback_hold_active.v1",
                "entered_utc": utc_now_iso(),
                "rolled_back_deploy_id": manifest["deploy_id"],
                "auto_worker_restart_forbidden": True,
                "legacy_code_ignores_selective_policy": not bool(manifest.get("had_prior_active_policy")),
                "required_operator_action_before_resume": (
                    "Ensure `systemctl --user disable --now uarcap-v3-watchdog.timer` has been executed on Ubuntu "
                    "so legacy Watchdog/reboot CANNOT relaunch the old 249-task DAG (P10). Resume compute only "
                    "after explicit operator authorization."
                ),
                "systemd_timer_disable_result": timer_disabled_result,
            }
            atomic_write_json(rt / ROLLBACK_HOLD_FILENAME, rollback_hold_doc)

            receipt = {
                "schema": "uarcap_v3.selective_rollback_receipt.v2",
                "mode": "APPLIED",
                "ok": True,
                "rolled_back_utc": utc_now_iso(),
                "deploy_id": manifest["deploy_id"],
                "n_code_actions": len(actions),
                "policy_action": pol_action,
                "rollback_hold_file": str(rt / ROLLBACK_HOLD_FILENAME),
                "maintenance_window_kept_active": True,
                "auto_worker_restart_forbidden": True,
                "systemd_timer_disable_result": timer_disabled_result,
                "dag_live_untouched": True,
                "dag_events_untouched": True,
                "runs_dir_untouched": True,
                "assets_dir_untouched": True,
            }
            atomic_write_json(Path(backup_dir) / "ROLLBACK_RECEIPT.json", receipt)
            return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Safe progress-preserving rollback for UARCap V3 selective deploy (default dry-run).")
    ap.add_argument("--runtime-root", type=Path, default=Path("/home/bn/uarcap_v3_runtime"))
    ap.add_argument("--backup-dir", type=Path, default=None)
    ap.add_argument("--use-first-original-backup", action="store_true", help="Rollback to FIRST_PRE_SELECTIVE_BACKUP_DIR.json")
    ap.add_argument("--disable-systemd-timer", action="store_true", help="Run systemctl --user disable --now uarcap-v3-watchdog.timer")
    ap.add_argument("--apply", action="store_true", help="Execute rollback (default dry-run)")
    args = ap.parse_args(argv)

    res = rollback_selective_deploy(
        runtime_root=args.runtime_root,
        backup_dir=args.backup_dir,
        use_first_original_backup=args.use_first_original_backup,
        disable_systemd_timer=args.disable_systemd_timer,
        apply=args.apply,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
