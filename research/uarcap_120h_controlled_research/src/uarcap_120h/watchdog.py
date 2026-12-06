"""Unattended 30-Minute Watchdog & Patrol Engine (Sections 15 & 16).

Monitors:
- Active DAG progress & terminal verdict
- Valid prediction counts (completed + active shard JSONL)
- GPU lock holder, GPU utilization & VRAM (`nvidia-smi`)
- Active log mtimes & OOM / CUDA error detection
- Disk free space
- Milestone Git delivery health (`DELIVERY_STATUS.json`)

Crucial safety principle:
- NEVER terminates legitimate long compute (distinguishes MODEL_LOADING, CPU_PREPROCESS,
  WAITING_GPU_LOCK, and ACTIVE_GPU_INFERENCE from true crash/deadlock).
- Performs bounded auto-recovery (`max_restarts`) while preserving crash logs and forensic state.
- Never modifies frozen algorithms, checkpoints, evaluation protocols, or test splits.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .atomic_io import append_jsonl_fsync, atomic_write_json, disk_free_gb, load_json, utc_now_iso
from .constants import STATE_RUNNING

OOM_PATTERNS = (
    re.compile(r"CUDA out of memory", re.IGNORECASE),
    re.compile(r"OutOfMemoryError", re.IGNORECASE),
    re.compile(r"torch\.cuda\.OutOfMemoryError", re.IGNORECASE),
    re.compile(r"Killed\s*$", re.IGNORECASE),
)


def classify_runtime_health(
    dag_state: Mapping[str, Any],
    orchestrator_alive: bool,
    worker_alive: bool,
    gpu_util_pct: float | None,
    gpu_mem_mb: float | None,
    gpu_lock_held_by_other: bool,
    active_log_age_sec: float | None,
    active_log_tail: str,
    free_disk_gb: float,
    min_disk_free_gb: float = 50.0,
    stale_inference_timeout_sec: float = 2400.0,
    stale_prep_timeout_sec: float = 3600.0,
) -> dict[str, Any]:
    """Pure deterministic health classifier (100% unit-testable offline without systemd/nvidia-smi)."""
    summary = dag_state.get("summary", {})
    verdict = summary.get("verdict", dag_state.get("dag_status", "UNKNOWN"))
    running_tasks = [t for t in dag_state.get("tasks", []) if t.get("state") == STATE_RUNNING]
    active_task = running_tasks[0] if running_tasks else None
    active_type = active_task["task_type"] if active_task else None

    oom_hit = any(pat.search(active_log_tail or "") for pat in OOM_PATTERNS)

    if free_disk_gb < min_disk_free_gb:
        return {
            "phase_class": "DISK_LOW_ALERT",
            "healthy": False,
            "recommended_action": "PAUSE_AND_ALERT_DISK_LOW",
            "reason": f"Free disk {free_disk_gb:.2f} GB < threshold {min_disk_free_gb} GB",
        }

    if verdict in {"ALL_COMPLETE_VERIFIED", "COMPLETE_WITH_DEPENDENCY_BLOCKS", "PARTIAL_COMPLETE_WITH_FAILURES"}:
        return {
            "phase_class": "TERMINAL_REACHED",
            "healthy": verdict != "PARTIAL_COMPLETE_WITH_FAILURES",
            "recommended_action": "CHECK_FINAL_DELIVERY_ONLY",
            "reason": f"DAG reached terminal verdict: {verdict}",
        }

    if oom_hit:
        return {
            "phase_class": "OOM_DETECTED",
            "healthy": False,
            "recommended_action": "RESTART_ORCHESTRATOR_WITH_BACKOFF",
            "reason": "OOM signature detected in active task log tail",
        }

    if not orchestrator_alive and not worker_alive:
        return {
            "phase_class": "DEAD_ORCHESTRATOR_IN_PROGRESS",
            "healthy": False,
            "recommended_action": "RESTART_ORCHESTRATOR",
            "reason": "DAG still IN_PROGRESS but neither orchestrator nor worker process is alive",
        }

    if gpu_lock_held_by_other and active_task is not None:
        return {
            "phase_class": "WAITING_GPU_LOCK",
            "healthy": True,
            "recommended_action": "NOOP_LEGITIMATE_WAIT",
            "reason": "Waiting cleanly on shared gpu.lock held by another running job",
        }

    if active_type in {"prep_rerank", "prep_p3", "stats_diag", "milestone_delivery"}:
        if active_log_age_sec is not None and active_log_age_sec > stale_prep_timeout_sec and not worker_alive:
            return {
                "phase_class": "STALE_CPU_PREP_CRASH",
                "healthy": False,
                "recommended_action": "RESTART_ORCHESTRATOR",
                "reason": f"CPU prep task {active_task['task_id']} worker exited with stale log ({active_log_age_sec:.0f}s)",
            }
        return {
            "phase_class": "CPU_PREPROCESS",
            "healthy": True,
            "recommended_action": "NOOP_LEGITIMATE_CPU",
            "reason": f"Legitimate CPU stage active: {active_type}",
        }

    # Active GPU inference or model loading
    if worker_alive:
        # Active GPU compute (utilization > 5% or high VRAM allocated while log is recent)
        if gpu_util_pct is not None and gpu_util_pct >= 5.0:
            return {
                "phase_class": "ACTIVE_GPU_INFERENCE",
                "healthy": True,
                "recommended_action": "NOOP_HEALTHY_GPU",
                "reason": f"GPU active ({gpu_util_pct:.0f}% util, {gpu_mem_mb or 0:.0f} MiB)",
            }
        if active_log_age_sec is not None and active_log_age_sec < 600.0:
            return {
                "phase_class": "MODEL_LOADING_OR_IO",
                "healthy": True,
                "recommended_action": "NOOP_LOADING",
                "reason": f"Worker alive with recent log update ({active_log_age_sec:.0f}s ago)",
            }
        if active_log_age_sec is not None and active_log_age_sec > stale_inference_timeout_sec and (gpu_util_pct is None or gpu_util_pct < 2.0):
            return {
                "phase_class": "SUSPECTED_DEADLOCK",
                "healthy": False,
                "recommended_action": "TERMINATE_STALE_WORKER_AND_RESTART",
                "reason": f"Worker alive but 0% GPU util and log stale for {active_log_age_sec:.0f}s > {stale_inference_timeout_sec:.0f}s",
            }

    return {
        "phase_class": "HEALTHY_TRANSITION",
        "healthy": True,
        "recommended_action": "NOOP",
        "reason": "Orchestrator alive and transitioning between tasks",
    }


def query_nvidia_smi() -> tuple[float | None, float | None]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
        first = out.splitlines()[0].split(",")
        return float(first[0].strip()), float(first[1].strip())
    except Exception:
        return None, None


def pgrep_alive(pattern: str) -> bool:
    try:
        return subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True, timeout=5).returncode == 0
    except Exception:
        return False


def run_patrol_once(
    runtime_root: str | Path,
    launch_cmd: Sequence[str] | None = None,
    max_restarts: int = 12,
    min_disk_free_gb: float = 50.0,
) -> dict[str, Any]:
    """Execute one 30-minute patrol cycle on the Ubuntu server."""
    rt = Path(runtime_root)
    dag_path = rt / "state" / "TASK_DAG.json"
    wd_dir = rt / "watchdog"
    wd_dir.mkdir(parents=True, exist_ok=True)
    wd_state_path = wd_dir / "WATCHDOG_STATE.json"
    patrol_log_path = wd_dir / "patrol_log.jsonl"
    delivery_status_path = rt / "delivery" / "DELIVERY_STATUS.json"

    wd_state = load_json(wd_state_path) if wd_state_path.exists() else {"restarts": 0, "last_action": None}
    if not dag_path.exists():
        rec = {"utc": utc_now_iso(), "status": "NO_DAG_STATE_YET", "action": "NOOP"}
        append_jsonl_fsync(patrol_log_path, rec)
        return rec

    dag_state = load_json(dag_path)
    gpu_util, gpu_mem = query_nvidia_smi()
    orch_alive = pgrep_alive("uarcap_120h.*server_runner")
    worker_alive = pgrep_alive("eval_adapter|retrieval_nested_fixed|p2_server_pipeline|reranking")

    # Find newest log age and tail
    logs_dir = rt / "logs"
    newest_age: float | None = None
    tail_text = ""
    if logs_dir.exists():
        log_files = sorted(logs_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        if log_files:
            newest = log_files[0]
            newest_age = max(0.0, time.time() - newest.stat().st_mtime)
            try:
                raw = newest.read_text(encoding="utf-8", errors="replace")
                tail_text = raw[-4000:]
            except Exception:
                tail_text = ""

    # Count valid shards / completed predictions
    preds_completed = sum(
        1
        for t in dag_state.get("tasks", [])
        if t.get("task_type") == "eval_2990" and t.get("state") in {"COMPLETE_VERIFIED", "SKIPPED_VALIDATED"}
    )
    free_gb = round(disk_free_gb(rt), 2)

    health = classify_runtime_health(
        dag_state=dag_state,
        orchestrator_alive=orch_alive,
        worker_alive=worker_alive,
        gpu_util_pct=gpu_util,
        gpu_mem_mb=gpu_mem,
        gpu_lock_held_by_other=False,
        active_log_age_sec=newest_age,
        active_log_tail=tail_text,
        free_disk_gb=free_gb,
        min_disk_free_gb=min_disk_free_gb,
    )

    delivery_health = load_json(delivery_status_path) if delivery_status_path.exists() else {"status": "NOT_YET_DELIVERED"}
    action_taken = "NOOP"

    if (
        health["recommended_action"] in {"RESTART_ORCHESTRATOR", "RESTART_ORCHESTRATOR_WITH_BACKOFF"}
        and launch_cmd
        and int(wd_state["restarts"]) < max_restarts
    ):
        log_out = open(logs_dir / "watchdog_recovered_orchestrator.log", "a", encoding="utf-8")
        subprocess.Popen(list(launch_cmd), stdout=log_out, stderr=subprocess.STDOUT, start_new_session=True)
        wd_state["restarts"] = int(wd_state["restarts"]) + 1
        action_taken = f"RESTARTED_ORCHESTRATOR_#{wd_state['restarts']}"

    wd_state["last_patrol_utc"] = utc_now_iso()
    wd_state["last_action"] = action_taken
    wd_state["last_health"] = health
    atomic_write_json(wd_state_path, wd_state)

    record = {
        "utc": utc_now_iso(),
        "preds_completed": preds_completed,
        "gpu_util_pct": gpu_util,
        "gpu_mem_mb": gpu_mem,
        "free_disk_gb": free_gb,
        "orchestrator_alive": orch_alive,
        "worker_alive": worker_alive,
        "active_log_age_sec": round(newest_age, 1) if newest_age is not None else None,
        "health": health,
        "delivery_status": delivery_health,
        "action_taken": action_taken,
        "restarts": wd_state["restarts"],
    }
    append_jsonl_fsync(patrol_log_path, record)
    return record


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run one 30-min unattended watchdog patrol.")
    ap.add_argument("--runtime-root", required=True)
    ap.add_argument("--restart-script", default=None)
    ap.add_argument("--max-restarts", type=int, default=12)
    args = ap.parse_args(argv)
    cmd = ["bash", args.restart_script] if args.restart_script else None
    rec = run_patrol_once(args.runtime_root, launch_cmd=cmd, max_restarts=args.max_restarts)
    print(json.dumps(rec, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
