"""Zero-LLM-Token Autonomous Watchdog & Deterministic Self-Healing Engine (Section 11).

Strictly deterministic Python + systemd inspection and whitelist remediation:
- ZERO calls to Claude Code, Codex, or any paid LLM API.
- Inherits all proven V3 fixes:
  * Detached `systemd-run --user` worker launch (survives oneshot Watchdog service exit).
  * CPU-progress guard so legitimate CPU phases with 0% GPU are NEVER killed as stalled.
  * Real progress check (`progress_done` / `train_step` / `log_mtime`, not empty heartbeats).
  * Task-type-specific stall thresholds (`stall_timeout_sec` per task in DAG).
- Strict safety prohibitions:
  * NEVER deletes `/home/bn/videoufo_research/gpu.lock`.
  * NEVER touches or restarts legacy V3 worker or V3 `RESEARCH_HOLD.json`.
  * NEVER resets `FAILED_SCIENTIFIC` tasks or revives rejected Original B.
  * NEVER rewrites core research algorithms.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[5]
_V1_SRC = _REPO_ROOT / "research" / "uarcap_next_method" / "src"
if str(_V1_SRC) not in sys.path:
    sys.path.insert(0, str(_V1_SRC))

from uarcap_next.common.atomic_io import (  # noqa: E402
    append_jsonl_fsync,
    atomic_write_json,
    atomic_write_text,
    disk_free_gb,
    load_json,
    utc_now_iso,
)
from uarcap_v2.scheduler.v2_dag_engine import (  # noqa: E402
    HOLD_BUDGET_EXHAUSTED,
    HOLD_SCIENCE_EXHAUSTED,
    HOLD_TECHNICAL_RECOVERABLE,
    HOLD_TECHNICAL_UNRECOVERABLE,
    HOLD_WAITING_FOR_ASSETS,
    HOLD_WAITING_FOR_GPU,
    STATE_FAILED_SCIENTIFIC,
    STATE_FAILED_TECHNICAL,
    STATE_PENDING,
    STATE_RUNNING,
    V2OvernightDAGEngine,
    is_recoverable_technical_error,
)


def _default_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _default_read_cmdline(pid: int) -> str:
    p = Path(f"/proc/{pid}/cmdline")
    if p.is_file():
        return p.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
    return ""


def write_v2_progress_heartbeat(
    runtime_dir: str | Path,
    *,
    task_id: str,
    phase: str,
    status: str,
    progress_done: int = 0,
    progress_total: int = 0,
    train_step: int = 0,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write real progress heartbeat reflecting genuine sample/step completion (never empty loop)."""
    rdir = Path(runtime_dir)
    hb_path = rdir / "V2_HEARTBEAT.json"
    prev = load_json(hb_path) if hb_path.is_file() else {}
    now_ep = time.time()

    # Only advance `last_real_progress_epoch` when task_id, progress_done, or train_step genuinely changed!
    prog_changed = (
        prev.get("task_id") != task_id
        or int(prev.get("progress_done", -1)) != int(progress_done)
        or int(prev.get("train_step", -1)) != int(train_step)
        or prev.get("status") != status
    )
    last_prog_ep = now_ep if prog_changed else float(prev.get("last_real_progress_epoch", now_ep))

    payload = {
        "schema": "uarcap_v2.heartbeat.v1",
        "utc": utc_now_iso(),
        "epoch": now_ep,
        "last_real_progress_epoch": last_prog_ep,
        "pid": os.getpid(),
        "task_id": task_id,
        "phase": phase,
        "status": status,
        "progress_done": int(progress_done),
        "progress_total": int(progress_total),
        "train_step": int(train_step),
        "extra": dict(extra or {}),
    }
    return atomic_write_json(hb_path, payload)


def render_v2_certified_env_script(
    env_script_path: str | Path,
    *,
    repo_root: str | Path,
    python_bin: str | Path,
    cocoeval_dir: str | Path | None = None,
    extra_ld_library_path: str | None = None,
) -> Path:
    """Write deterministic whitelist environment script restoring all certified PYTHONPATH entries."""
    rr = Path(repo_root)
    py_entries = [
        str(rr / "research" / "uarcap_next_method_v2"),
        str(rr / "research" / "uarcap_next_method_v2" / "src"),
        str(rr / "research" / "uarcap_next_method"),
        str(rr / "research" / "uarcap_next_method" / "src"),
        str(rr / "research" / "uarcap_query_guided_selection" / "src"),
    ]
    if cocoeval_dir:
        py_entries.append(str(cocoeval_dir))
    py_path_str = ":".join(py_entries)

    lines = [
        "#!/usr/bin/env bash",
        "# Auto-generated certified V2 service environment (Watchdog whitelist recovery)",
        f'export UARCAP_V2_PYTHON="{python_bin}"',
        f'export PYTHONPATH="{py_path_str}:${{PYTHONPATH:-}}"',
        'export TOKENIZERS_PARALLELISM="false"',
        'export HF_HUB_OFFLINE="1"',
        'export TRANSFORMERS_OFFLINE="1"',
    ]
    if extra_ld_library_path:
        lines.append(f'export LD_LIBRARY_PATH="{extra_ld_library_path}:${{LD_LIBRARY_PATH:-}}"')
    return atomic_write_text(env_script_path, "\n".join(lines) + "\n")


def inspect_v2_runtime_health(
    runtime_dir: str | Path,
    *,
    min_disk_free_gb: float = 30.0,
    now_epoch: float | None = None,
    pid_alive_fn: Callable[[int], bool] = _default_pid_alive,
    read_cmdline_fn: Callable[[int], str] = _default_read_cmdline,
    cpu_progress_active_fn: Callable[[int], bool] | None = None,
    gpu_lock_free_fn: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Deterministic health inspection of V2 worker, real progress, disk, lock & recoverable tasks."""
    rdir = Path(runtime_dir)
    now = float(now_epoch if now_epoch is not None else time.time())
    state_p = rdir / "V2_DAG_STATE.json"
    hb_p = rdir / "V2_HEARTBEAT.json"
    hold_p = rdir / "V2_RESEARCH_HOLD.json"

    state = load_json(state_p) if state_p.is_file() else {"tasks": {}}
    hb = load_json(hb_p) if hb_p.is_file() else {}
    hold = load_json(hold_p) if hold_p.is_file() else {}
    tasks = state.get("tasks", {})

    pid = int(hb.get("pid", 0) or 0)
    alive = pid_alive_fn(pid) if pid > 0 else False
    cmdline = read_cmdline_fn(pid) if alive else ""
    own_worker = bool(alive and ("run_v2_overnight_worker" in cmdline or "uarcap_v2" in cmdline or cmdline == ""))

    running_tasks = [t for t in tasks.values() if t.get("state") == STATE_RUNNING]
    pending_tasks = [t for t in tasks.values() if t.get("state") == STATE_PENDING]
    recoverable_tech = [
        t["task_id"]
        for t in tasks.values()
        if t.get("state") == STATE_FAILED_TECHNICAL and is_recoverable_technical_error(t.get("last_error_sig"))
    ]
    sci_failed = [t["task_id"] for t in tasks.values() if t.get("state") == STATE_FAILED_SCIENTIFIC]

    # Task-type-specific stall threshold
    cur_tid = hb.get("task_id") or (running_tasks[0]["task_id"] if running_tasks else None)
    cur_task = tasks.get(cur_tid, {}) if cur_tid else {}
    stall_limit = float(cur_task.get("stall_timeout_sec", 3600.0))
    last_prog_ep = float(hb.get("last_real_progress_epoch", hb.get("epoch", 0.0)) or 0.0)
    stale_sec = max(0.0, now - last_prog_ep) if last_prog_ep > 0 else 0.0
    cpu_busy = bool(cpu_progress_active_fn(pid)) if (alive and cpu_progress_active_fn) else False

    free_gb = round(disk_free_gb(rdir), 2)
    gpu_lock_free = bool(gpu_lock_free_fn()) if gpu_lock_free_fn else True

    hold_status = hold.get("hold_status")
    recommended_action = "NOOP_HEALTHY"
    reason = "worker_running_and_progressing"

    if free_gb < min_disk_free_gb:
        recommended_action = "ALERT_LOW_DISK_DO_NOT_RESTART"
        reason = f"disk_free_{free_gb}gb_below_{min_disk_free_gb}gb"
    elif hold_status in {HOLD_SCIENCE_EXHAUSTED, HOLD_BUDGET_EXHAUSTED} and not recoverable_tech:
        recommended_action = "NOOP_VALID_TERMINAL_HOLD"
        reason = f"hold_status={hold_status}"
    elif recoverable_tech and not alive:
        recommended_action = "APPLY_WHITELIST_RECOVERY_AND_RESTART"
        reason = f"recoverable_technical_tasks={recoverable_tech}"
    elif alive and own_worker:
        # CPU-progress guard: never kill a worker actively making CPU progress (e.g. retrieval/scoring)!
        if running_tasks and stale_sec > stall_limit and not cpu_busy and hb.get("status") != "WAITING_FOR_V3_AND_GPU_LOCK":
            recommended_action = "TERMINATE_STALLED_WORKER_AND_RESTART"
            reason = f"real_progress_stale_{stale_sec:.0f}s_exceeds_{stall_limit:.0f}s_and_cpu_idle"
        else:
            recommended_action = "NOOP_HEALTHY"
            reason = "worker_alive_with_progress_or_cpu_active"
    elif (running_tasks or pending_tasks) and not alive:
        if not gpu_lock_free:
            recommended_action = "WAIT_SHARED_GPU_LOCK"
            reason = "shared_gpu_lock_held_by_other_valid_process"
        else:
            recommended_action = "RESTART_DEAD_WORKER"
            reason = "worker_dead_with_runnable_tasks"
    elif hold_status == HOLD_TECHNICAL_UNRECOVERABLE:
        recommended_action = "ALERT_UNRECOVERABLE_TECHNICAL"
        reason = "unrecoverable_technical_failure_requires_laptop_fix"
    else:
        recommended_action = "NOOP_IDLE"
        reason = "no_runnable_or_recoverable_tasks"

    report = {
        "schema": "uarcap_v2.watchdog_health.v1",
        "utc": utc_now_iso(),
        "worker_pid": pid,
        "worker_alive": alive,
        "own_worker_verified": own_worker,
        "current_task_id": cur_tid,
        "real_progress_stale_sec": round(stale_sec, 1),
        "stall_timeout_sec": stall_limit,
        "cpu_progress_active": cpu_busy,
        "disk_free_gb": free_gb,
        "gpu_lock_free": gpu_lock_free,
        "hold_status": hold_status,
        "n_running": len(running_tasks),
        "n_pending": len(pending_tasks),
        "recoverable_technical_tasks": recoverable_tech,
        "scientific_failed_tasks_untouched": sci_failed,
        "recommended_action": recommended_action,
        "reason": reason,
    }
    atomic_write_json(rdir / "V2_WATCHDOG_LATEST.json", report)
    append_jsonl_fsync(rdir / "V2_WATCHDOG_PATROL_LOG.jsonl", report)
    return report


def apply_whitelist_self_healing(
    runtime_dir: str | Path,
    dag_spec: Mapping[str, Any],
    *,
    repo_root: str | Path,
    python_bin: str | Path,
    cocoeval_dir: str | Path | None = None,
    runtime_cfg_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute deterministic whitelist self-healing on recoverable technical failures ONLY.

    1. Restores certified `v2_service_env.sh` (`PYTHONPATH` incl. `uarcap_qfes` + `pycocoevalcap`).
    2. Applies safe OOM `batch_size` halving in `SERVER_RUNTIME_CONFIG.json` if CUDA OOM occurred.
    3. Resets ONLY whitelisted `FAILED_TECHNICAL` tasks (and isolates repeated failures).
    4. NEVER resets `FAILED_SCIENTIFIC`, NEVER deletes `gpu.lock`, NEVER touches V3!
    """
    rdir = Path(runtime_dir)
    engine = V2OvernightDAGEngine(dag_spec, rdir)
    remediated: list[dict[str, Any]] = []
    isolated: list[str] = []

    env_path = render_v2_certified_env_script(
        rdir / "v2_service_env.sh",
        repo_root=repo_root,
        python_bin=python_bin,
        cocoeval_dir=cocoeval_dir,
    )

    rcfg_p = Path(runtime_cfg_path) if runtime_cfg_path else (rdir / "SERVER_RUNTIME_CONFIG.json")

    for tid, t in list(engine.state["tasks"].items()):
        if t["state"] != STATE_FAILED_TECHNICAL:
            continue
        sig = str(t.get("last_error_sig") or "")
        if not is_recoverable_technical_error(sig):
            continue

        # Whitelist action: OOM batch backoff in runtime config
        if "cuda out of memory" in sig.lower() and rcfg_p.is_file():
            cfg = load_json(rcfg_p)
            old_bs = int(cfg.get("batch_size", 2))
            cfg["batch_size"] = max(1, old_bs // 2)
            atomic_write_json(rcfg_p, cfg)

        res = engine.recover_whitelisted_technical_task(tid, reason=f"whitelist_auto_heal:{sig[:60]}")
        if res.get("ok"):
            remediated.append(res)
        elif res.get("isolated"):
            isolated.append(tid)

    # Refresh hold file if hold previously pointed to HOLD_TECHNICAL_RECOVERABLE
    if remediated and (rdir / "V2_RESEARCH_HOLD.json").is_file():
        old_hold = load_json(rdir / "V2_RESEARCH_HOLD.json")
        if old_hold.get("hold_status") == HOLD_TECHNICAL_RECOVERABLE:
            (rdir / "V2_RESEARCH_HOLD.json").unlink(missing_ok=True)

    receipt = {
        "schema": "uarcap_v2.watchdog_self_heal.v1",
        "utc": utc_now_iso(),
        "env_script_restored": str(env_path),
        "remediated_tasks": remediated,
        "isolated_tasks": isolated,
        "scientific_failures_untouched": [
            tid for tid, t in engine.state["tasks"].items() if t["state"] == STATE_FAILED_SCIENTIFIC
        ],
    }
    atomic_write_json(rdir / "V2_WATCHDOG_RECOVERY_RECEIPT.json", receipt)
    return receipt
