"""Deterministic watchdog recovery policy, backoff, and preflight verification.

No LLM/API calls.  Pure Python so the same logic is unit-testable without touching a
live worker.  The shell wrapper (`scripts/watchdog_patrol.sh`) performs the actual
signals / systemd actions based on `decide()`.

Safety invariants:
  * never start a second V3 scheduler (singleton + /proc scan),
  * never restart while another process holds the shared GPU lock,
  * refuse to start code that lacks the verified P2 tokenizer compatibility fix,
  * exponential backoff 1m -> 5m -> 15m -> 30m, then CRITICAL (no infinite hammering),
  * a scientific negative result / terminal DAG verdict is never treated as an
    engineering failure and never restarted.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

BACKOFF_SEC = (60, 300, 900, 1800)
MAX_ATTEMPTS = 5
DEFAULT_ALLOWED_EVAL_ADAPTER_SHA256 = (
    "d0a548b5e4df44d898d1d8a2939f03b7b91358c8e5d2eb4584db5df5c5680284",  # offline-readiness 20261214-r3
    "943e9e5743e447e506b693ebaa76ec0dd181766a4e09cb595f1847630d9be39e",  # offline-readiness 20261212-r2
    "7dbc4786af3e1a80eac56a2d51815084dfaa32db34cd2ef52b415b2dbbf6dde7",  # deployed historical: fix + local random_seed
    "ff20d9429b56371093e1f030008c8eae85ec81291b8237b4b59604ea07668d5e",  # fix branch ac3bd52
    "fc1a8a9f4a2949698e1cb218021becb9806763dcd112e301960b6ed989d81210",  # offline-readiness 20261212-r1
    "8fbb8be9e87569a1cad4a1b3ca0acdca4708b850a23fce5f84c4aff06f8b44db",  # 2026-12-14 selective deployment + restored random_seed
)
RECOMMENDED_DEPLOY_EVAL_ADAPTER_SHA256 = (
    "d0a548b5e4df44d898d1d8a2939f03b7b91358c8e5d2eb4584db5df5c5680284",  # offline-readiness recommended
    "8fbb8be9e87569a1cad4a1b3ca0acdca4708b850a23fce5f84c4aff06f8b44db",  # 2026-12-14 deployed patched eval_adapter
)

RESTART_ACTIONS = frozenset({"BOUNDED_STALL_RECOVERY_OWN_WORKER", "RESTART_RUNNER_WITH_CRASH_RECOVERY"})
HEALTHY_ACTIONS = frozenset({"HEALTHY_NO_INTERVENTION", "WAIT_NO_INTERVENTION", "WAIT_ACTIVE_GPU_COMPUTE", "WAITING_GPU_LOCK"})
NO_RESTART_ACTIONS = frozenset({
    "STOP_WATCHDOG_AND_ARCHIVE_FINAL_RECEIPT",
    "MAINTENANCE_HOLD_NO_INTERVENTION",
    "RESEARCH_HOLD_NO_RESTART",
    "PAUSE_NEW_TASKS_AND_ALERT",
    "REFUSED_KILL_UNVERIFIED_PID",
    "STALL_RECOVERY_LIMIT_REACHED_ALERT",
})
NON_CRITICAL_NO_RESTART_ACTIONS = frozenset({
    "STOP_WATCHDOG_AND_ARCHIVE_FINAL_RECEIPT",
    "MAINTENANCE_HOLD_NO_INTERVENTION",
    "RESEARCH_HOLD_NO_RESTART",
})


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_state(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"schema": "uarcap_v3.watchdog_recovery_state.v1", "attempts": 0, "next_allowed_epoch": 0.0,
                "critical": False, "last_action": None, "history": []}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"schema": "uarcap_v3.watchdog_recovery_state.v1", "attempts": 0, "next_allowed_epoch": 0.0,
                "critical": False, "last_action": None, "history": []}


def save_state(path: str | Path, state: Mapping[str, Any]) -> None:
    Path(path).write_text(json.dumps(dict(state), indent=1, ensure_ascii=False), encoding="utf-8")


def decide(report: Mapping[str, Any], state: Mapping[str, Any], now_epoch: float | None = None) -> dict[str, Any]:
    """Return {action, reason, attempts, next_allowed_epoch, critical}."""
    now = float(now_epoch if now_epoch is not None else time.time())
    action = str(report.get("recommended_action"))
    attempts = int(state.get("attempts", 0))
    critical = bool(state.get("critical", False))
    next_allowed = float(state.get("next_allowed_epoch", 0.0) or 0.0)

    if action in HEALTHY_ACTIONS:
        return {"action": "NO_ACTION", "reason": f"healthy:{report.get('health_status')}", "attempts": 0,
                "next_allowed_epoch": 0.0, "critical": False, "reset": True}
    if action in NO_RESTART_ACTIONS:
        return {"action": "NO_RESTART", "reason": f"non_retryable:{action}", "attempts": attempts,
                "next_allowed_epoch": next_allowed, "critical": action not in NON_CRITICAL_NO_RESTART_ACTIONS}
    if action not in RESTART_ACTIONS:
        return {"action": "NO_ACTION", "reason": f"unhandled_action:{action}", "attempts": attempts,
                "next_allowed_epoch": next_allowed, "critical": critical}
    if critical:
        return {"action": "CRITICAL_NO_RETRY", "reason": "retry_budget_exhausted", "attempts": attempts,
                "next_allowed_epoch": next_allowed, "critical": True}
    if now < next_allowed:
        return {"action": "WAIT_BACKOFF", "reason": f"next_allowed_in={int(next_allowed-now)}s", "attempts": attempts,
                "next_allowed_epoch": next_allowed, "critical": False}
    return {"action": "ATTEMPT_RESTART", "reason": action, "attempts": attempts,
            "next_allowed_epoch": next_allowed, "critical": False}


def record_attempt(state: dict[str, Any], now_epoch: float | None = None, backoff: Sequence[int] = BACKOFF_SEC,
                   max_attempts: int = MAX_ATTEMPTS, reason: str = "") -> dict[str, Any]:
    now = float(now_epoch if now_epoch is not None else time.time())
    state = dict(state)
    attempts = int(state.get("attempts", 0)) + 1
    state["attempts"] = attempts
    state["last_attempt_epoch"] = now
    state["last_attempt_utc"] = utc_now()
    state["last_reason"] = reason
    idx = min(attempts - 1, len(backoff) - 1)
    state["next_allowed_epoch"] = now + float(backoff[idx])
    state["critical"] = attempts >= max_attempts
    hist = list(state.get("history", []))
    hist.append({"utc": utc_now(), "attempt": attempts, "reason": reason,
                 "next_allowed_epoch": state["next_allowed_epoch"], "critical": state["critical"]})
    state["history"] = hist[-20:]
    return state


def record_success(state: dict[str, Any], new_pid: int | None = None) -> dict[str, Any]:
    state = dict(state)
    state.update({"attempts": 0, "next_allowed_epoch": 0.0, "critical": False,
                  "last_success_utc": utc_now(), "last_success_pid": new_pid})
    state["history"] = list(state.get("history", []))[-20:]
    return state


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_fixed_code(repo_root: str | Path, allowed_sha256: Sequence[str] = DEFAULT_ALLOWED_EVAL_ADAPTER_SHA256) -> dict[str, Any]:
    p = Path(repo_root) / "research/uarcap_query_guided_selection/src/uarcap_qfes/eval_adapter.py"
    if not p.exists():
        return {"ok": False, "reason": "eval_adapter_missing", "path": str(p)}
    text = p.read_text(encoding="utf-8")
    digest = sha256_file(p)
    has_fix = "make_clip_tokenize_compat" in text
    allowed = digest in set(allowed_sha256)
    return {"ok": bool(has_fix and allowed), "reason": "verified_fix_present" if (has_fix and allowed)
            else ("fix_marker_missing" if not has_fix else "unexpected_eval_adapter_sha256"),
            "path": str(p), "sha256": digest, "has_fix_marker": has_fix, "sha256_allowed": allowed}


def _ppid_of(pid: int) -> int | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rest = raw.rsplit(")", 1)[1].split()
        return int(rest[1])
    except Exception:
        return None


def find_scheduler_pids(runtime_root: str | Path, exclude_pids: Sequence[int] = ()) -> list[int]:
    """Return *top-level* PIDs whose cmdline is a uarcap_qfes.server_runner for this runtime.

    Python dataloader / multiprocessing children inherit the parent's argv, so they also
    match the cmdline.  A child whose PPID is itself a matching scheduler is part of the
    same single scheduler and must not be counted as a duplicate.  If the parent dies and
    a child survives (reparented to init), the child is returned and blocks a restart.
    """
    rt = str(Path(runtime_root))
    exclude = {int(x) for x in exclude_pids}
    found: list[int] = []
    proc_root = Path("/proc")
    if not proc_root.exists():
        return []
    for p in proc_root.iterdir():
        if not p.name.isdigit():
            continue
        pid = int(p.name)
        if pid in exclude:
            continue
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace")
        except Exception:
            continue
        if "uarcap_qfes.server_runner" in cmd and (rt in cmd or Path(runtime_root).name in cmd):
            found.append(pid)
    found_set = set(found)
    top: list[int] = []
    for pid in found:
        ppid = _ppid_of(pid)
        if ppid is None:
            # The process vanished between the /proc scan and the stat read (short-lived
            # helper fork); it is not a scheduler.
            continue
        if ppid in found_set:
            continue
        top.append(pid)
    return sorted(top)


def gpu_lock_is_free(lock_path: str | Path) -> dict[str, Any]:
    """Point-in-time probe ONLY (non-atomic; releases flock immediately — NOT a maintenance lease!).

    Note (J08): Because another process can acquire `lock_path` immediately after release, callers
    performing deployment handoff MUST hold a dedicated maintenance lease (`acquire_maintenance_lease`)
    separately from this advisory GPU-lock probe.
    """
    import fcntl

    p = Path(lock_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        fh = open(p, "a+", encoding="utf-8")
    except Exception as exc:
        return {"free": False, "reason": f"cannot_open:{type(exc).__name__}:{exc}"}
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"free": False, "reason": "held_by_other_process"}
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return {"free": True, "reason": "acquired_and_released"}
    finally:
        fh.close()


def acquire_maintenance_lease(lease_path: str | Path, owner_tag: str = "deploy_handoff") -> Any:
    """Context manager holding a dedicated non-blocking maintenance lease during deployment handoff (J08).

    Strictly separated from the shared GPU task lock (`gpu.lock`) so handoff serialization never
    re-introduces check-then-use TOCTOU windows or interferes with unrelated GPU workers.
    """
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        p = Path(lease_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fh = open(p, "a+", encoding="utf-8")
        try:
            try:
                import fcntl  # type: ignore

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except ImportError:
                pass
            fh.seek(0)
            fh.truncate()
            fh.write(json.dumps({"owner": owner_tag, "pid": os.getpid(), "utc": utc_now()}) + "\n")
            fh.flush()
            yield p
        finally:
            try:
                import fcntl  # type: ignore

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            fh.close()

    return _ctx()


def build_start_command(runtime_root: str | Path, repo_root: str | Path, python_bin: str | Path,
                        unit: str = "uarcap-v3-worker") -> list[str]:
    pkg = Path(repo_root) / "research/uarcap_query_guided_selection"
    return [
        "systemd-run", "--user", "--collect", f"--unit={unit}",
        f"--property=WorkingDirectory={pkg}",
        f"--setenv=LD_LIBRARY_PATH={Path(runtime_root) / 'nvidia_580_178_libs'}",
        "/usr/bin/env", "bash", str(pkg / "scripts/run_task_worker.sh"),
        str(runtime_root), str(repo_root), str(python_bin), "1",
    ]


def read_pid(runtime_root: str | Path) -> int | None:
    p = Path(runtime_root) / "worker.pid"
    try:
        v = int(p.read_text(encoding="utf-8").strip())
        return v if v > 0 else None
    except Exception:
        return None


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def verify_started(runtime_root: str | Path, heartbeat_epoch_before: float,
                   timeout_sec: float = 60.0,
                   sleep_fn: Callable[[float], None] = time.sleep,
                   now_fn: Callable[[], float] = time.time,
                   verify_process_fn: Callable[[int], bool] | None = None) -> dict[str, Any]:
    """Verify a restarted worker wrote its PID, stays alive, and advanced its OWN heartbeat (J01).

    Fixes J01 (P1): requires `hb.get("pid") == pid` (matching Codex 4b564d0) and supports optional
    process-instance identity check (`verify_process_fn`) to defend against PID reuse.
    """
    rt = Path(runtime_root)
    deadline = now_fn() + float(timeout_sec)
    last: dict[str, Any] = {}
    while now_fn() < deadline:
        pid = read_pid(rt)
        alive = pid_alive(pid)
        proc_ok = bool(verify_process_fn(pid)) if (pid and alive and verify_process_fn is not None) else True
        try:
            hb = json.loads((rt / "HEARTBEAT.json").read_text(encoding="utf-8"))
        except Exception:
            hb = {}
        hb_pid = hb.get("pid")
        pid_matched = (pid is not None) and (hb_pid is not None) and (int(hb_pid) == int(pid))
        last = {
            "pid": pid,
            "alive": alive,
            "process_identity_ok": proc_ok,
            "heartbeat_pid": hb_pid,
            "heartbeat_pid_matched": pid_matched,
            "heartbeat_epoch": hb.get("epoch"),
            "task_id": hb.get("task_id"),
        }
        if pid and alive and proc_ok and pid_matched and float(hb.get("epoch") or 0.0) > float(heartbeat_epoch_before):
            last.update({"ok": True, "reason": "pid_alive_and_heartbeat_advanced"})
            return last
        sleep_fn(2.0)
    last.update({"ok": False, "reason": "start_verification_timeout"})
    return last
