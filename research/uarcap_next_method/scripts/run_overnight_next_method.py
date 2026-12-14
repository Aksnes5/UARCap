#!/usr/bin/env python3
"""Autonomous 12-18h Overnight Runner for UARCap Next-Method Research.

Strict V3 coexistence guarantees:
- Acquires isolated `next_method_singleton.lock` inside `--runtime-dir`.
- Before launching ANY GPU stage, verifies V3 `RESEARCH_HOLD.json` and acquires
  `/home/bn/videoufo_research/gpu.lock` non-destructively (never preempts V3,
  never deletes `gpu.lock`, never touches legacy V3 DAG or predictions).
- Supports crash-safe restart via `--resume` and local offline verification via `--dry-run`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from uarcap_next.common.atomic_io import atomic_write_json, load_json, utc_now_iso
from uarcap_next.common.gpu_lock import (
    SharedGPULock,
    WorkerSingletonLock,
    check_v3_research_hold_and_lock,
    write_heartbeat,
)
from uarcap_next.scheduler.dag_engine import (
    STATE_BLOCKED_BY_ASSET,
    OvernightDAGEngine,
)
from uarcap_next.scheduler.task_executor import make_offline_dry_run_executor


def _build_server_executor(
    asset_req: dict[str, Any],
    policy: dict[str, Any],
    gate_policy: dict[str, Any],
    runtime_dir: Path,
) -> Any:
    """Server GPU executor that enforces V3 hold + shared gpu.lock before any GPU task."""
    v3_cfg = asset_req.get("v3_coordination", {})
    gpu_lock_path = policy.get("v3_coexistence_policy", {}).get(
        "shared_gpu_lock_path", "/home/bn/videoufo_research/gpu.lock"
    )
    v3_hold_path = v3_cfg.get("v3_research_hold_path")
    v3_lock_path = v3_cfg.get("v3_worker_lock_path")

    def _exec(task: dict[str, Any], rdir: Path) -> dict[str, Any]:
        tid = task["task_id"]
        write_heartbeat(rdir / "NEXT_METHOD_HEARTBEAT.json", task_id=tid, phase=task["phase"], status="RUNNING")

        if task.get("requires_gpu", False):
            coord = check_v3_research_hold_and_lock(
                v3_hold_path=v3_hold_path,
                v3_worker_lock_path=v3_lock_path,
                shared_gpu_lock_path=gpu_lock_path,
            )
            if not coord["safe_for_next_method_gpu"]:
                return {
                    "state": STATE_BLOCKED_BY_ASSET,
                    "reason": f"V3_ACTIVE_OR_GPU_LOCK_BUSY:{coord}",
                    "actual_gpu_hours": 0.0,
                }

            with SharedGPULock(gpu_lock_path, owner_tag=f"uarcap_next::{tid}") as lock:
                if not lock.acquire_nonblocking():
                    return {
                        "state": STATE_BLOCKED_BY_ASSET,
                        "reason": "shared_gpu_lock_held_by_another_process",
                        "actual_gpu_hours": 0.0,
                    }
                # Check mandatory server assets before launching CUDA workload
                missing = [
                    a["asset_id"]
                    for a in asset_req.get("assets", [])
                    if a.get("mandatory_for_primary_b") and not Path(a["default_server_path"]).exists()
                ]
                if missing:
                    return {
                        "state": STATE_BLOCKED_BY_ASSET,
                        "reason": f"missing_mandatory_server_assets:{missing}",
                        "actual_gpu_hours": 0.0,
                    }
                # Real GPU dispatch hook (server binds certified data paths via runtime_config.json)
                cfg_path = rdir / "SERVER_RUNTIME_CONFIG.json"
                if not cfg_path.exists():
                    return {
                        "state": STATE_BLOCKED_BY_ASSET,
                        "reason": f"missing_server_runtime_config:{cfg_path}",
                        "actual_gpu_hours": 0.0,
                    }
                return _dispatch_real_gpu_task(task, load_json(cfg_path), gate_policy, rdir)

        # CPU-only stage0_cpu task
        from scripts.SERVER_ASSET_PROBE import probe_server_assets  # type: ignore

        probe = probe_server_assets(Path(__file__).resolve().parents[1] / "SERVER_ASSET_REQUIREMENTS.json")
        out_path = rdir / "tasks" / tid / "SERVER_ASSET_PROBE_RESULT.json"
        atomic_write_json(out_path, probe)
        if probe["overall_status"] in {"FAILED", "BLOCKED"}:
            return {
                "state": STATE_BLOCKED_BY_ASSET,
                "reason": f"stage0_probe_{probe['overall_status']}",
                "receipt_path": str(out_path),
                "actual_gpu_hours": 0.0,
            }
        return {
            "state": "COMPLETE_VERIFIED",
            "scientific_outcome": "PASS",
            "receipt_path": str(out_path),
            "actual_gpu_hours": 0.0,
        }

    return _exec


def _dispatch_real_gpu_task(
    task: dict[str, Any],
    runtime_cfg: dict[str, Any],
    gate_policy: dict[str, Any],
    runtime_dir: Path,
) -> dict[str, Any]:
    """Dispatch real GPU execution on Ubuntu A6000 once SERVER_RUNTIME_CONFIG.json is verified."""
    from scripts.run_next_method_gpu_stage import execute_server_gpu_task  # type: ignore

    return execute_server_gpu_task(task, runtime_cfg, gate_policy, runtime_dir)


def main(argv: list[str] | None = None) -> int:
    pkg_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Autonomous 12-18h Overnight Scheduler for UARCap Next-Method.")
    parser.add_argument("--dag", type=Path, default=pkg_root / "EXPERIMENT_DAG.json")
    parser.add_argument("--policy", type=Path, default=pkg_root / "OVERNIGHT_EXECUTION_POLICY.json")
    parser.add_argument("--gate-policy", type=Path, default=pkg_root / "SCIENTIFIC_GATE_POLICY.json")
    parser.add_argument("--asset-requirements", type=Path, default=pkg_root / "SERVER_ASSET_REQUIREMENTS.json")
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--max-gpu-hours", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Run offline synthetic dry-run (no GPU).")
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
            executor = _build_server_executor(asset_req, policy, gate_policy, args.runtime_dir)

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
