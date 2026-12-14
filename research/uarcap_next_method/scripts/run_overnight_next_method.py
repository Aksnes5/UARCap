#!/usr/bin/env python3
"""Autonomous 12-18h Overnight Runner for UARCap Next-Method Research (P1-7 & P1-8 Fixed).

Fixes implemented:
- P1-7: Uses real V3 runtime path (`/home/bn/uarcap_v3_runtime` via configurable resolution);
  bound `SERVER_RUNTIME_CONFIG.json` paths always override defaults; when V3 is active or
  `gpu.lock` is busy, safely enters WAITING polling loop (`wait_for_v3_and_gpu_lock`) instead
  of permanently marking tasks `BLOCKED_BY_ASSET`. Never preempts V3 or deletes `gpu.lock`.
- P1-8: Clean Linux `sys.path` setup supporting direct execution
  `python3 research/uarcap_next_method/scripts/run_overnight_next_method.py` from ANY CWD;
  `stage0_cpu` verifies BOTH asset probe AND real Stage-0 source-isolation + Vicuna tokenizer
  `FEASIBILITY_GATE.json`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_PKG_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PKG_ROOT / "src"
for _p in (str(_PKG_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from uarcap_next.common.atomic_io import atomic_write_json, load_json, utc_now_iso
from uarcap_next.common.gpu_lock import (
    WorkerSingletonLock,
    wait_for_v3_and_gpu_lock,
    write_heartbeat,
)
from uarcap_next.scheduler.dag_engine import (
    STATE_BLOCKED_BY_ASSET,
    STATE_COMPLETE_VERIFIED,
    STATE_FAILED_SCIENTIFIC,
    OvernightDAGEngine,
)
from uarcap_next.scheduler.task_executor import make_offline_dry_run_executor


def _import_probe_and_stage_helpers():
    """Import sibling script helpers reliably regardless of CWD on Linux or Windows."""
    from scripts.SERVER_ASSET_PROBE import probe_server_assets, resolve_v3_coordination_paths  # type: ignore
    from scripts.run_next_method_gpu_stage import execute_server_gpu_task  # type: ignore

    return probe_server_assets, resolve_v3_coordination_paths, execute_server_gpu_task


def _verify_stage0_cpu(
    asset_req_path: Path,
    runtime_cfg: dict[str, Any] | None,
    runtime_dir: Path,
) -> dict[str, Any]:
    """Run asset probe AND verify Stage-0 source isolation + real Vicuna tokenizer gate (P1-8)."""
    probe_server_assets, _, _ = _import_probe_and_stage_helpers()
    probe = probe_server_assets(asset_req_path, runtime_config=runtime_cfg, dry_run=False)
    tdir = runtime_dir / "tasks" / "stage0_cpu"
    tdir.mkdir(parents=True, exist_ok=True)
    probe_out = tdir / "SERVER_ASSET_PROBE_RESULT.json"
    atomic_write_json(probe_out, probe)

    if probe["overall_status"] in {"FAILED", "BLOCKED"}:
        return {
            "state": STATE_BLOCKED_BY_ASSET,
            "reason": f"stage0_asset_probe_{probe['overall_status']}",
            "receipt_path": str(probe_out),
            "actual_gpu_hours": 0.0,
        }

    # Verify Stage 0 FEASIBILITY_GATE.json (source isolation + real Vicuna tokenizer coverage)
    gate_path = (
        Path(runtime_cfg["stage0_feasibility_gate_path"])
        if (runtime_cfg and runtime_cfg.get("stage0_feasibility_gate_path"))
        else (runtime_dir / "stage0" / "FEASIBILITY_GATE.json")
    )
    if not gate_path.is_file():
        return {
            "state": STATE_BLOCKED_BY_ASSET,
            "reason": f"missing_stage0_feasibility_gate:{gate_path}",
            "receipt_path": str(probe_out),
            "actual_gpu_hours": 0.0,
        }

    gate = load_json(gate_path)
    checks = gate.get("checks") or {}
    if (
        gate.get("overall_status") != "PASS"
        or checks.get("source_isolation") != "PASS"
        or checks.get("token_budget_coverage") != "PASS"
        or checks.get("tokenizer_is_real_vicuna") != "PASS"
    ):
        return {
            "state": STATE_FAILED_SCIENTIFIC,
            "reason": f"stage0_feasibility_gate_not_pass:{gate.get('overall_status')}:{checks}",
            "receipt_path": str(gate_path),
            "actual_gpu_hours": 0.0,
        }

    receipt = {
        "task_id": "stage0_cpu",
        "probe_overall_status": probe["overall_status"],
        "stage0_gate_status": gate["overall_status"],
        "stage0_checks": checks,
        "manifest_sha256": gate.get("manifest_sha256"),
        "budget_audit_sha256": gate.get("budget_audit_sha256"),
        "verified_at_utc": utc_now_iso(),
    }
    rpath = tdir / "TASK_RECEIPT.json"
    atomic_write_json(rpath, receipt)
    return {
        "state": STATE_COMPLETE_VERIFIED,
        "scientific_outcome": "PASS",
        "receipt_path": str(rpath),
        "actual_gpu_hours": 0.0,
    }


def _build_server_executor(
    asset_req_path: Path,
    asset_req: dict[str, Any],
    policy: dict[str, Any],
    gate_policy: dict[str, Any],
    runtime_dir: Path,
    *,
    runtime_config_path: Path | None = None,
    v3_wait_poll_sec: float = 30.0,
    v3_wait_timeout_sec: float = 14400.0,
) -> Any:
    """Server executor enforcing V3 safe WAITING, shared gpu.lock, and bound runtime_config."""
    _, resolve_v3_coordination_paths, execute_server_gpu_task = _import_probe_and_stage_helpers()

    def _load_rcfg() -> dict[str, Any] | None:
        p = runtime_config_path or (runtime_dir / "SERVER_RUNTIME_CONFIG.json")
        return load_json(p) if p.is_file() else None

    def _exec(task: dict[str, Any], rdir: Path) -> dict[str, Any]:
        tid = task["task_id"]
        rcfg = _load_rcfg()
        hb_path = rdir / "NEXT_METHOD_HEARTBEAT.json"
        write_heartbeat(hb_path, task_id=tid, phase=task["phase"], status="RUNNING")

        if not task.get("requires_gpu", False):
            return _verify_stage0_cpu(asset_req_path, rcfg, rdir)

        if rcfg is None:
            return {
                "state": STATE_BLOCKED_BY_ASSET,
                "reason": f"missing_server_runtime_config:{runtime_config_path or (rdir / 'SERVER_RUNTIME_CONFIG.json')}",
                "actual_gpu_hours": 0.0,
            }

        v3_paths = resolve_v3_coordination_paths(asset_req, rcfg)
        lock, wait_info = wait_for_v3_and_gpu_lock(
            v3_hold_path=v3_paths["v3_research_hold_path"],
            v3_worker_lock_path=v3_paths["v3_worker_lock_path"],
            shared_gpu_lock_path=v3_paths["shared_gpu_lock_path"],
            heartbeat_path=hb_path,
            task_id=tid,
            poll_sec=v3_wait_poll_sec,
            timeout_sec=v3_wait_timeout_sec,
        )
        if lock is None:
            return {
                "state": STATE_BLOCKED_BY_ASSET,
                "reason": f"v3_wait_timeout:{wait_info}",
                "actual_gpu_hours": 0.0,
            }

        try:
            write_heartbeat(hb_path, task_id=tid, phase=task["phase"], status="GPU_ACTIVE", extra=wait_info)
            return execute_server_gpu_task(task, rcfg, gate_policy, rdir)
        finally:
            lock.release()

    return _exec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Autonomous 12-18h Overnight Scheduler for UARCap Next-Method.")
    parser.add_argument("--dag", type=Path, default=_PKG_ROOT / "EXPERIMENT_DAG.json")
    parser.add_argument("--policy", type=Path, default=_PKG_ROOT / "OVERNIGHT_EXECUTION_POLICY.json")
    parser.add_argument("--gate-policy", type=Path, default=_PKG_ROOT / "SCIENTIFIC_GATE_POLICY.json")
    parser.add_argument("--asset-requirements", type=Path, default=_PKG_ROOT / "SERVER_ASSET_REQUIREMENTS.json")
    parser.add_argument("--runtime-config", type=Path, default=None, help="Path to SERVER_RUNTIME_CONFIG.json")
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--max-gpu-hours", type=float, default=None)
    parser.add_argument("--v3-wait-poll-sec", type=float, default=30.0)
    parser.add_argument("--v3-wait-timeout-sec", type=float, default=14400.0)
    parser.add_argument("--dry-run", action="store_true", help="Run offline synthetic dry-run (no GPU; NEVER claimed as real 12h capacity).")
    parser.add_argument("--dry-run-fail-b1", action="store_true", help="Simulate B1 scientific failure routing.")
    args = parser.parse_args(argv)

    dag_spec = load_json(args.dag)
    policy = load_json(args.policy)
    gate_policy = load_json(args.gate_policy)
    asset_req = load_json(args.asset_requirements)
    if args.max_gpu_hours is not None:
        policy["max_overnight_gpu_hours"] = float(args.max_gpu_hours)

    args.runtime_dir.mkdir(parents=True, exist_ok=True)
    with WorkerSingletonLock(args.runtime_dir / "next_method_singleton.lock") as wlock:
        if not wlock.acquire():
            print("[OVERNIGHT] Another next-method worker instance is already active.", file=sys.stderr)
            return 3

        engine = OvernightDAGEngine(dag_spec, policy, gate_policy, args.runtime_dir)
        if args.dry_run:
            executor = make_offline_dry_run_executor(force_b1_fail=args.dry_run_fail_b1)
        else:
            executor = _build_server_executor(
                args.asset_requirements,
                asset_req,
                policy,
                gate_policy,
                args.runtime_dir,
                runtime_config_path=args.runtime_config,
                v3_wait_poll_sec=args.v3_wait_poll_sec,
                v3_wait_timeout_sec=args.v3_wait_timeout_sec,
            )

        hold = engine.run_all(executor)
        write_heartbeat(
            args.runtime_dir / "NEXT_METHOD_HEARTBEAT.json",
            task_id="ALL_COMPLETE",
            phase="HOLD",
            status="HOLD_ACTIVE",
            extra={"elapsed_gpu_hours": hold["elapsed_gpu_hours"]},
        )

    print(
        f"[OVERNIGHT] Completed -> NEXT_METHOD_RESEARCH_HOLD.json | "
        f"elapsed_gpu_hours={hold['elapsed_gpu_hours']} | counts={hold['task_state_counts']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
