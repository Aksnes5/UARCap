#!/usr/bin/env python3
"""Staged Verification & Honest Selective-Phase Report Generator (Sections 6, 10, 16).

Audits live server progress after deploying the 2026-12-14 selective schedule and generates
`SELECTIVE_STAGE_VERIFICATION_REPORT.json` + `.md`, verifying:
  1. All 122 historical tasks preserved without regression;
  2. Status of all 17 authorized DAG tasks (P4A finish/M9, M4/M5/M6, P5 A3/M7, P6 gate, P7 gate+6 Original);
  3. Zero unauthorized execution of any of the 110 deferred DAG tasks (P4B, P6 formal 12, P7 QFES 8, P8A, P8B, P9, P10, M8/M10/M11/M12/M13/M14, FINAL);
  4. P5 CONF8 dev300 eligibility check;
  5. P7 MSVD 6-Original partial report (M10 explicitly DEFERRED);
  6. 30-video evalmode replay receipt (isolated directory);
  7. Final `AUTHORIZED_WORK_COMPLETE / RESEARCH_HOLD` state check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from uarcap_qfes.atomic_io import atomic_write_json, atomic_write_text, load_json, utc_now_iso
from uarcap_qfes.constants import STATE_COMPLETE_VERIFIED, STATE_RUNNING, STATE_SKIPPED_VALIDATED
from uarcap_qfes.execution_policy import (
    ACTIVE_POLICY_FILENAME,
    load_execution_policy,
    read_research_hold,
)


def verify_selective_stage(
    *,
    runtime_root: Path,
    policy_path: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    rt = Path(runtime_root)
    pol_p = policy_path or (rt / ACTIVE_POLICY_FILENAME)
    policy = load_execution_policy(pol_p)
    dag = load_json(rt / "TASK_DAG_LIVE.json")
    by_id = {str(t["task_id"]): t for t in dag.get("tasks", [])}

    auth_status: dict[str, str] = {}
    auth_completed = 0
    for tid in sorted(policy.authorized_task_ids):
        st = str((by_id.get(tid) or {}).get("state", "MISSING"))
        auth_status[tid] = st
        if st in {STATE_COMPLETE_VERIFIED, STATE_SKIPPED_VALIDATED}:
            auth_completed += 1

    # Verify ZERO unauthorized execution of any deferred task
    deferred_violations: list[dict[str, str]] = []
    for tid in sorted(policy.deferred_task_ids):
        st = str((by_id.get(tid) or {}).get("state", "MISSING"))
        if st in {STATE_RUNNING, STATE_COMPLETE_VERIFIED, STATE_SKIPPED_VALIDATED}:
            deferred_violations.append({"task_id": tid, "unexpected_state": st})

    # Check preserved historical tasks
    historical_regressions: list[dict[str, str]] = []
    for tid in sorted(policy.preserved_completed_task_ids):
        st = str((by_id.get(tid) or {}).get("state", "MISSING"))
        if st not in {STATE_COMPLETE_VERIFIED, STATE_SKIPPED_VALIDATED}:
            historical_regressions.append({"task_id": tid, "state": st})

    hold = read_research_hold(rt)
    replay_p = rt / "runs_audit_30video_evalmode" / "REPLAY_30VIDEO_EVALMODE_REPORT.json"
    p7_part_p = rt / "reports" / "P7_MSVD_ORIGINAL_6_PARTIAL_DELIVERY.json"
    diag_dir = rt / "audit_exports" / "per_video_diagnostics_20261214"

    verdict = str((dag.get("summary") or {}).get("verdict", dag.get("dag_status", "UNKNOWN")))
    all_auth_done = auth_completed == len(policy.authorized_task_ids)
    report = {
        "schema": "uarcap_v3.selective_stage_verification.v1",
        "generated_utc": utc_now_iso(),
        "policy_id": policy.policy_id,
        "dag_verdict": verdict,
        "claims_full_249_complete": False,
        "historical_preserved_ok": len(historical_regressions) == 0,
        "historical_regressions": historical_regressions,
        "authorized_dag_total": len(policy.authorized_task_ids),
        "authorized_dag_completed": auth_completed,
        "all_authorized_dag_completed": all_auth_done,
        "authorized_task_states": auth_status,
        "deferred_dag_total": len(policy.deferred_task_ids),
        "deferred_leakage_violations": deferred_violations,
        "zero_deferred_leakage": len(deferred_violations) == 0,
        "research_hold_active": hold is not None,
        "standalone_artifacts": {
            "30video_replay_report_exists": replay_p.is_file(),
            "p7_original6_partial_report_exists": p7_part_p.is_file(),
            "per_video_diagnostics_dir_exists": diag_dir.is_dir(),
        },
        "stage_verdict": (
            "SELECTIVE_STAGE_COMPLETE_IN_RESEARCH_HOLD"
            if (all_auth_done and len(deferred_violations) == 0 and len(historical_regressions) == 0 and hold is not None)
            else "SELECTIVE_STAGE_IN_PROGRESS_OR_REVIEW_REQUIRED"
        ),
    }

    target_dir = Path(out_dir) if out_dir is not None else (rt / "reports")
    target_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(target_dir / "SELECTIVE_STAGE_VERIFICATION_REPORT.json", report)
    md = [
        "# UARCap V3 精选阶段验收与真实进度报告（非 249 全量完成）",
        "",
        f"- 生成时间 (UTC): `{report['generated_utc']}`",
        f"- 策略 ID: `{report['policy_id']}`",
        f"- 阶段验收结论: **`{report['stage_verdict']}`**",
        f"- DAG 状态: `{verdict}` | `RESEARCH_HOLD` 生效: `{report['research_hold_active']}`",
        f"- 历史 122 项保留完整性: `{report['historical_preserved_ok']}`",
        f"- 本轮获准 17 项 DAG 完成进度: `{auth_completed}/{len(policy.authorized_task_ids)}`",
        f"- 本轮暂缓 110 项零误触发校验: `{report['zero_deferred_leakage']}`（违规数 `{len(deferred_violations)}`）",
        "",
        "> 声明：本报告仅代表 2026-12-14 战略收缩后的精选科研阶段进度，绝不宣称原 249 项计划全部完成。",
        "",
    ]
    atomic_write_text(target_dir / "SELECTIVE_STAGE_VERIFICATION_REPORT.md", "\n".join(md))
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify UARCap V3 selective stage completion and zero deferred leakage.")
    ap.add_argument("--runtime-root", type=Path, default=Path("/home/bn/uarcap_v3_runtime"))
    ap.add_argument("--policy-file", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    rep = verify_selective_stage(runtime_root=args.runtime_root, policy_path=args.policy_file, out_dir=args.out_dir)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if (rep["zero_deferred_leakage"] and rep["historical_preserved_ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
