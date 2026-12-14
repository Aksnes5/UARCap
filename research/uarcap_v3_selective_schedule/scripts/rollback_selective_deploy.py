#!/usr/bin/env python3
"""Progress-Preserving Code & Policy Rollback Tool (Section 14 #15 & #16).

Restores ONLY code files and prior policy backed up in `BACKUP_MANIFEST.json`.
STRICTLY NEVER overwrites `TASK_DAG_LIVE.json`, `runs/`, `assets/`, `deliveries/`, or any
predictions/metrics/receipts generated AFTER deployment!
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Callable, Sequence

from uarcap_qfes.atomic_io import atomic_write_json, load_json, utc_now_iso
from uarcap_qfes.execution_policy import ACTIVE_POLICY_FILENAME, read_maintenance_window
from uarcap_qfes.watchdog_recovery import acquire_maintenance_lease, find_scheduler_pids, pid_alive, read_pid


def rollback_selective_deploy(
    *,
    runtime_root: Path,
    backup_dir: Path | None = None,
    apply: bool = False,
    find_sched_fn: Callable[[Path], list[int]] = lambda rt: find_scheduler_pids(rt),
    pid_alive_fn: Callable[[int | None], bool] = pid_alive,
) -> dict[str, Any]:
    rt = Path(runtime_root)
    if backup_dir is None:
        latest_p = rt / "LATEST_SELECTIVE_DEPLOY.json"
        if not latest_p.is_file():
            raise FileNotFoundError(f"No LATEST_SELECTIVE_DEPLOY.json found under {rt}")
        backup_dir = Path(load_json(latest_p)["backup_dir"])

    manifest_p = Path(backup_dir) / "BACKUP_MANIFEST.json"
    manifest = load_json(manifest_p)
    prod = Path(manifest["prod_repo_root"])
    code_bkp = Path(backup_dir) / "code_backup"

    actions: list[dict[str, Any]] = []
    for item in manifest.get("files", []):
        rel = str(item["relative_path"])
        dst = prod / rel
        if item.get("existed_before"):
            src_bkp = code_bkp / str(item["backup_relative_path"])
            if not src_bkp.is_file():
                raise FileNotFoundError(f"Backup file missing: {src_bkp}")
            actions.append({"relative_path": rel, "action": "RESTORE_FROM_BACKUP", "src": str(src_bkp), "dst": str(dst)})
        else:
            actions.append({"relative_path": rel, "action": "REMOVE_NEWLY_ADDED_FILE", "dst": str(dst)})

    pol_action = (
        "RESTORE_PRIOR_ACTIVE_POLICY"
        if manifest.get("had_prior_active_policy")
        else "REMOVE_ACTIVE_POLICY"
    )

    if not apply:
        return {
            "schema": "uarcap_v3.selective_rollback_plan.v1",
            "mode": "DRY_RUN_READ_ONLY",
            "deploy_id": manifest["deploy_id"],
            "backup_dir": str(backup_dir),
            "code_actions": actions,
            "policy_action": pol_action,
            "preserves_post_deploy_runs_and_dag": True,
        }

    if read_maintenance_window(rt) is None:
        raise RuntimeError("REFUSED_ROLLBACK: MAINTENANCE_WINDOW.json is NOT active.")
    wpid = read_pid(rt)
    sched_pids = find_sched_fn(rt)
    if (wpid and pid_alive_fn(wpid)) or sched_pids:
        raise RuntimeError(f"REFUSED_ROLLBACK: active worker running (pid={wpid}, sched_pids={sched_pids}).")

    with acquire_maintenance_lease(rt / "maintenance_handoff.lock", owner_tag=f"rollback_{manifest['deploy_id']}"):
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

        receipt = {
            "schema": "uarcap_v3.selective_rollback_receipt.v1",
            "mode": "APPLIED",
            "ok": True,
            "rolled_back_utc": utc_now_iso(),
            "deploy_id": manifest["deploy_id"],
            "n_code_actions": len(actions),
            "policy_action": pol_action,
            "dag_live_untouched": True,
            "runs_dir_untouched": True,
            "assets_dir_untouched": True,
        }
        atomic_write_json(Path(backup_dir) / "ROLLBACK_RECEIPT.json", receipt)
        return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Progress-preserving rollback for UARCap V3 selective deploy (default dry-run).")
    ap.add_argument("--runtime-root", type=Path, default=Path("/home/bn/uarcap_v3_runtime"))
    ap.add_argument("--backup-dir", type=Path, default=None)
    ap.add_argument("--apply", action="store_true", help="Execute rollback (default dry-run)")
    args = ap.parse_args(argv)

    res = rollback_selective_deploy(runtime_root=args.runtime_root, backup_dir=args.backup_dir, apply=args.apply)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
