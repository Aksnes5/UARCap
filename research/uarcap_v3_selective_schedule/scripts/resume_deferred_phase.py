#!/usr/bin/env python3
"""Explicit Operator-Authorized Resume Tool for Deferred UARCap V3 Phases/Tasks (Sections 9 & 10).

Requires explicit `--confirm-operator` and `--reason` before modifying `ACTIVE_EXECUTION_POLICY.json`
or clearing `RESEARCH_HOLD.json`. Defaults to read-only `--dry-run`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from uarcap_qfes.execution_policy import authorize_phase_resume


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Explicitly authorize deferred UARCap V3 phase(s) or task(s) for resumption.")
    ap.add_argument("--runtime-root", type=Path, default=Path("/home/bn/uarcap_v3_runtime"))
    ap.add_argument("--dag-state", type=Path, default=None, help="Defaults to <runtime-root>/TASK_DAG_LIVE.json")
    ap.add_argument("--authorize-phase", action="append", default=[], help="Phase to authorize (e.g. P6, P7, P4B, P8A, P8B, P9, P10)")
    ap.add_argument("--authorize-task", action="append", default=[], help="Specific task_id to authorize")
    ap.add_argument("--operator", default="operator")
    ap.add_argument("--reason", required=True, help="Explicit scientific/operator reason for resuming deferred tasks")
    ap.add_argument("--unblock-dependency-reset", action="store_true", help="Also reset BLOCKED_BY_DEPENDENCY tasks in newly authorized set back to PENDING")
    ap.add_argument("--confirm-operator", action="store_true", help="Required flag to apply change (without this flag runs dry-run)")
    args = ap.parse_args(argv)

    dag_path = args.dag_state or (args.runtime_root / "TASK_DAG_LIVE.json")
    res = authorize_phase_resume(
        runtime_root=args.runtime_root,
        dag_state_path=dag_path,
        phases=args.authorize_phase,
        task_ids=args.authorize_task,
        operator=args.operator,
        reason=args.reason,
        unblock_dependency_reset=args.unblock_dependency_reset,
        dry_run=not args.confirm_operator,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
