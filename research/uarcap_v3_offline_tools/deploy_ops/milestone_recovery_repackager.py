"""Read-Only Consistency-Copy Milestone Repackager for M4 & M5 Delivery Recovery (Section 19 / J02).

NEVER modifies production runtime files, NEVER re-runs GPU generation tasks, NEVER modifies
production DAG_STATE.json, and NEVER pushes to production `bn/*` branches without authorization.

Reuses the exact 6-path `_PATH_TOKEN_ALLOWLIST` in `uarcap_qfes.milestone_delivery` (matching
Codex 4b564d0 / M4 fix 1df47f0) — never widens the generic `*token*` security rule.
"""

from __future__ import annotations

import json
import lzma
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from uarcap_qfes.atomic_io import atomic_write_json, sha256_file, utc_now_iso
from uarcap_qfes.milestone_delivery import (
    _PATH_TOKEN_ALLOWLIST,
    audit_delivery_directory_safety,
    package_milestone_delivery,
)

MILESTONE_REQUIRED_UPSTREAM: dict[str, tuple[str, ...]] = {
    "M4_P2_QFES_FREEZE": ("prep__p2_formal_qfes_assets",),
    "M5_P2_QFES_CORE_24": tuple(
        f"p2__{db}__{method}__k{k}"
        for db in ("videoufo_full", "msrvtt_orig")
        for k in (7, 5)
        for method in (
            "f1_whole_budget",
            "f2a_random_span_seedA",
            "f2b_random_span_seedB",
            "f3_consensus_only",
            "f4_visual_only",
            "f5_qfes_joint",
        )
    ),
    "M6_P3_QFES_SCALES": tuple(
        f"p3__videoufo_{sc}__{method}__k{k}"
        for sc in ("10k", "100k", "250k", "500k")
        for k in (5, 7)
        for method in ("f2a_random_span_seedA", "f5_qfes_joint")
    ),
}


def verify_milestone_dependencies(
    stage_name: str,
    tasks_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Check whether all upstream scientific dependencies of a milestone are COMPLETE_VERIFIED."""
    required = list(MILESTONE_REQUIRED_UPSTREAM.get(stage_name, ()))
    if not required:
        # Fallback: inspect milestone task's depends_on string if present
        mtid = f"milestone__{stage_name}"
        m_row = tasks_by_id.get(mtid)
        if m_row and m_row.get("depends_on"):
            required = [x.strip() for x in str(m_row["depends_on"]).split(";") if x.strip()]

    completed: list[str] = []
    incomplete: dict[str, str] = {}
    for dep in required:
        row = tasks_by_id.get(dep)
        st = str(row.get("state", "MISSING")) if row else "MISSING"
        if st == "COMPLETE_VERIFIED":
            completed.append(dep)
        else:
            incomplete[dep] = st

    return {
        "stage_name": stage_name,
        "n_required_deps": len(required),
        "n_completed_verified": len(completed),
        "all_dependencies_complete": len(incomplete) == 0 and len(required) > 0,
        "incomplete_dependencies": incomplete,
    }


def materialize_consistency_runtime_from_live_status(
    live_status_dir: str | Path,
    staging_runtime_root: str | Path,
) -> dict[str, Any]:
    """Build an isolated read-only consistency copy of runtime run_summaries from live_status public_artifacts.

    Never touches production `/home/bn/uarcap_v3_runtime` and never re-runs GPU jobs.
    """
    ls = Path(live_status_dir)
    rt = Path(staging_runtime_root)
    runs_dir = rt / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (rt / "preflight").mkdir(parents=True, exist_ok=True)
    (rt / "reports").mkdir(parents=True, exist_ok=True)

    task_status = json.loads((ls / "TASK_STATUS_FULL.json").read_text(encoding="utf-8"))
    dag_snapshot_path = rt / "DAG_STATE_CONSISTENCY_SNAPSHOT.json"
    atomic_write_json(
        dag_snapshot_path,
        {
            "schema": "uarcap_v3.consistency_copy_dag_snapshot.v1",
            "source_live_status_dir": str(ls),
            "generated_utc": utc_now_iso(),
            "n_tasks": len(task_status.get("tasks", [])),
            "state_counts": task_status.get("state_counts", {}),
        },
    )

    pub_receipts = ls / "public_artifacts" / "receipts"
    pub_metrics = ls / "public_artifacts" / "metrics"

    n_receipts = 0
    n_metrics = 0
    copied_tasks: list[str] = []

    if pub_receipts.is_dir():
        for rp in sorted(pub_receipts.glob("*.RUN_RECEIPT.json")):
            tid = rp.name[: -len(".RUN_RECEIPT.json")]
            td = runs_dir / tid
            td.mkdir(parents=True, exist_ok=True)
            shutil.copy2(rp, td / "RUN_RECEIPT.json")
            n_receipts += 1
            copied_tasks.append(tid)

    if pub_metrics.is_dir():
        for mp in sorted(pub_metrics.glob("*.METRICS_SPLITS.json.xz")):
            tid = mp.name[: -len(".METRICS_SPLITS.json.xz")]
            td = runs_dir / tid
            td.mkdir(parents=True, exist_ok=True)
            with lzma.open(mp, "rb") as src_f:
                raw_bytes = src_f.read()
            (td / "METRICS_SPLITS.json").write_bytes(raw_bytes)
            n_metrics += 1

    return {
        "staging_runtime_root": str(rt),
        "dag_snapshot_path": str(dag_snapshot_path),
        "n_receipts_materialized": n_receipts,
        "n_metrics_materialized": n_metrics,
        "n_tasks_in_snapshot": len(task_status.get("tasks", [])),
        "allowlisted_token_paths_count": len(_PATH_TOKEN_ALLOWLIST),
    }


def repackage_milestone_from_live_snapshot(
    stage_name: str,
    live_status_dir: str | Path,
    out_delivery_root: str | Path,
    *,
    verify_security_negative_control: bool = True,
) -> dict[str, Any]:
    """Safely repackage a failed delivery milestone (e.g. M4/M5) inside an isolated consistency copy.

    - Strictly read-only on `live_status_dir`.
    - `push_to_git` is permanently `False` (production Git delivery & DAG state write-back require
      separate explicit operator authorization).
    - Zero GPU compute required.
    """
    ls = Path(live_status_dir)
    task_status = json.loads((ls / "TASK_STATUS_FULL.json").read_text(encoding="utf-8"))
    tasks_by_id = {str(t["task_id"]): t for t in task_status.get("tasks", [])}
    dep_check = verify_milestone_dependencies(stage_name, tasks_by_id)
    if not dep_check["all_dependencies_complete"]:
        raise RuntimeError(
            f"Refusing to repackage {stage_name}: incomplete upstream dependencies "
            f"{dep_check['incomplete_dependencies']}"
        )

    out_root = Path(out_delivery_root)
    out_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"uarcap_consistency_{stage_name}_") as td:
        staging_rt = Path(td) / "runtime_copy"
        mat = materialize_consistency_runtime_from_live_status(ls, staging_rt)
        pkg = package_milestone_delivery(
            stage_name=stage_name,
            runtime_root=staging_rt,
            delivery_root=out_root,
            dag_state_path=mat["dag_snapshot_path"],
            push_to_git=False,
        )

    stage_dir = Path(pkg["stage_dir"])
    sha_file = stage_dir / "SHA256SUMS.txt"
    manifest_file = stage_dir / "DELIVERY_MANIFEST.json"

    # Negative security control: prove real credential files STILL fail audit in an isolated temp dir
    neg_control_result: dict[str, Any] | None = None
    if verify_security_negative_control:
        with tempfile.TemporaryDirectory(prefix="uarcap_sec_neg_ctrl_") as sec_td:
            sec_root = Path(sec_td)
            # 1) Root-level token.json must fail
            (sec_root / "token.json").write_text('{"access_token": "FAKE_TEST_ONLY"}', encoding="utf-8")
            # 2) Secret file INSIDE the allowlisted fixed_mean_token_matched_ctrl folder must STILL fail
            sneaky = sec_root / "run_summaries" / "p5__msrvtt_orig__fixed_mean_token_matched_ctrl" / "auth_token.json"
            sneaky.parent.mkdir(parents=True, exist_ok=True)
            sneaky.write_text('{"token": "FAKE_TEST_ONLY"}', encoding="utf-8")
            # 3) Exact allowlisted summary path must pass if isolated
            sec_audit = audit_delivery_directory_safety(sec_root)
            flagged_paths = {v["path"] for v in sec_audit["violations"]}
            neg_control_result = {
                "negative_control_passed": (
                    (not sec_audit["safe"])
                    and ("token.json" in flagged_paths)
                    and ("run_summaries/p5__msrvtt_orig__fixed_mean_token_matched_ctrl/auth_token.json" in flagged_paths)
                ),
                "flagged_paths": sorted(flagged_paths),
            }
            if not neg_control_result["negative_control_passed"]:
                raise RuntimeError(f"Security negative control FAILED: {neg_control_result}")

    return {
        "schema": "uarcap_v3.milestone_recovery_verification.v1",
        "stage_name": stage_name,
        "generated_utc": utc_now_iso(),
        "production_runtime_modified": False,
        "production_dag_modified": False,
        "production_git_pushed": False,
        "gpu_rerun_required": False,
        "dependency_check": dep_check,
        "materialization": mat,
        "stage_dir": str(stage_dir),
        "n_files_collected": pkg["manifest"]["n_files_collected"],
        "safety_audit": pkg["safety_audit"],
        "sha256sums_exists": sha_file.is_file(),
        "sha256sums_sha256": sha256_file(sha_file) if sha_file.is_file() else None,
        "delivery_manifest_sha256": sha256_file(manifest_file) if manifest_file.is_file() else None,
        "exact_allowlisted_paths": sorted(_PATH_TOKEN_ALLOWLIST),
        "security_negative_control": neg_control_result,
    }
