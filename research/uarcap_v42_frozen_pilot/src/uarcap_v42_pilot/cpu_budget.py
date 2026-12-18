"""Persistent CPU Wall-Clock Budget Ledger & Strict Old-V3 Terminal State Machine (D03).

Strictly implements Codex `DEVELOPMENT_TASKS.json` D03 & `SERVER_EXECUTION_ROADMAP.md` S0/S1:
- Persistent cumulative wall-clock and CPU-second budget across restarts (NEVER resets on resume;
  on resume takes the tighter of persisted remaining wall seconds and any new cap).
- Covers slow single-clip decode timeouts, validation transforms, sharded extraction,
  MIH indexing, closure rounds, and disk writes.
- Read-only Old-V3 inspection distinguishing 3 mutually exclusive states:
  1. `V3_TERMINAL_SEALED`: ALL whitelisted task IDs are `COMPLETE_VERIFIED`, zero running/ready/
     failed/pending whitelist items, terminal receipt exists and agrees with worker exit/idle.
     A stale historical `ACTIVE` heartbeat from before sealing does NOT cause infinite pausing.
  2. `V3_ACTIVE_HEALTHY`: Whitelist still running, heartbeat fresh & healthy, watchdog clean,
     free disk >= `min_free_disk_gib`. Only permits overlap when `allow_active_v3_overlap=True`.
  3. `V3_PAUSED_OR_UNKNOWN`: Missing required files when not sealed, stale active heartbeat,
     watchdog alert/IO contention, terminal-vs-worker contradiction, forged/incomplete terminal
     receipt, or low disk headroom -> stops THIS CPU job cleanly (NEVER writes/touches V3!).
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .atomic_io import atomic_write_json, read_json, utc_now_iso

STATE_V3_TERMINAL_SEALED = "V3_TERMINAL_SEALED"
STATE_V3_ACTIVE_HEALTHY = "V3_ACTIVE_HEALTHY"
STATE_V3_PAUSED_OR_UNKNOWN = "V3_PAUSED_OR_UNKNOWN"

DEFAULT_MIN_FREE_DISK_GIB = 20.0
DEFAULT_MAX_HEARTBEAT_STALE_SEC = 600.0
DEFAULT_WATCH_INTERVAL_SEC = 60.0
DEFAULT_PER_CLIP_TIMEOUT_SEC = 120.0


class CPUBudgetExceededError(RuntimeError):
    """Raised cleanly when persistent CPU wall-clock cap or per-step timeout is reached."""


class PersistentCPUBudget:
    """Persistent cumulative CPU wall-clock budget ledger that NEVER resets across restarts."""

    def __init__(
        self,
        ledger_path: str | Path,
        *,
        max_wall_seconds: float | None = None,
        clock_fn: Callable[[], float] | None = None,
        process_clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self._clock = clock_fn or time.monotonic
        self._pclock = process_clock_fn or time.process_time
        self._session_t0 = float(self._clock())
        self._session_cpu0 = float(self._pclock())

        if self.ledger_path.exists():
            data = read_json(self.ledger_path)
            self._base_wall = float(data.get("cumulative_wall_seconds", 0.0))
            self._base_cpu = float(data.get("cumulative_cpu_seconds", 0.0))
            prev_cap = data.get("authorized_wall_seconds")
            # NEVER inflate an existing authorized cap on restart; take the tighter limit!
            if prev_cap is not None and max_wall_seconds is not None:
                eff_cap: float | None = min(float(prev_cap), float(max_wall_seconds))
            elif prev_cap is not None:
                eff_cap = float(prev_cap)
            else:
                eff_cap = float(max_wall_seconds) if max_wall_seconds is not None else None
            self._state = dict(data)
            self._state["authorized_wall_seconds"] = eff_cap
            self._state["resume_count"] = int(data.get("resume_count", 0)) + 1
        else:
            eff_cap = float(max_wall_seconds) if max_wall_seconds is not None else None
            self._base_wall = 0.0
            self._base_cpu = 0.0
            self._state = {
                "schema_version": "uarcap_v42_cpu_budget_ledger_v1",
                "created_at_utc": utc_now_iso(),
                "authorized_wall_seconds": eff_cap,
                "cumulative_wall_seconds": 0.0,
                "cumulative_cpu_seconds": 0.0,
                "resume_count": 0,
                "last_pause_reason": None,
                "resumable_cursor": {},
                "stage_events": [],
            }
            self.save()

    @property
    def authorized_wall_seconds(self) -> float | None:
        v = self._state.get("authorized_wall_seconds")
        return float(v) if v is not None else None

    def elapsed_wall_seconds(self) -> float:
        return self._base_wall + max(0.0, float(self._clock()) - self._session_t0)

    def elapsed_cpu_seconds(self) -> float:
        return self._base_cpu + max(0.0, float(self._pclock()) - self._session_cpu0)

    def remaining_wall_seconds(self) -> float | None:
        cap = self.authorized_wall_seconds
        if cap is None:
            return None
        return max(0.0, cap - self.elapsed_wall_seconds())

    def step_timeout_seconds(self, default_step_timeout_sec: float = DEFAULT_PER_CLIP_TIMEOUT_SEC) -> float:
        """Compute bounded outer timeout for a single clip decode/ffmpeg subprocess."""
        rem = self.remaining_wall_seconds()
        if rem is None:
            return float(default_step_timeout_sec)
        if rem <= 0.0:
            raise CPUBudgetExceededError(
                f"CPU_WALL_BUDGET_EXCEEDED: elapsed={self.elapsed_wall_seconds():.2f}s >= cap={self.authorized_wall_seconds:.2f}s"
            )
        return max(0.1, min(float(default_step_timeout_sec), rem))

    def check_budget(self, stage: str = "step") -> float | None:
        rem = self.remaining_wall_seconds()
        if rem is not None and rem <= 0.0:
            reason = (
                f"CPU_WALL_BUDGET_EXCEEDED:{stage}:"
                f"elapsed={self.elapsed_wall_seconds():.3f}s>=cap={self.authorized_wall_seconds:.3f}s"
            )
            self.record_pause(reason)
            raise CPUBudgetExceededError(reason)
        return rem

    def record_stage_event(self, stage: str, detail: Mapping[str, Any] | None = None) -> None:
        self._state["stage_events"].append(
            {
                "utc": utc_now_iso(),
                "stage": str(stage),
                "cumulative_wall_seconds": round(self.elapsed_wall_seconds(), 4),
                "cumulative_cpu_seconds": round(self.elapsed_cpu_seconds(), 4),
                "remaining_wall_seconds": (
                    round(self.remaining_wall_seconds(), 4) if self.remaining_wall_seconds() is not None else None
                ),
                "detail": dict(detail or {}),
            }
        )
        self.save()

    def update_cursor(self, cursor: Mapping[str, Any]) -> None:
        self._state["resumable_cursor"] = dict(cursor)
        self.save()

    def record_pause(self, reason: str, cursor: Mapping[str, Any] | None = None) -> None:
        self._state["last_pause_reason"] = str(reason)
        if cursor is not None:
            self._state["resumable_cursor"] = dict(cursor)
        self.save()

    def save(self) -> None:
        self._state["updated_at_utc"] = utc_now_iso()
        self._state["cumulative_wall_seconds"] = round(self.elapsed_wall_seconds(), 4)
        self._state["cumulative_cpu_seconds"] = round(self.elapsed_cpu_seconds(), 4)
        rem = self.remaining_wall_seconds()
        self._state["remaining_wall_seconds"] = round(rem, 4) if rem is not None else None
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.ledger_path, self._state)

    def snapshot(self) -> dict[str, Any]:
        self.save()
        return dict(self._state)


def _extract_whitelist_ids(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, dict):
        for k in ("whitelist_task_ids", "authorized_tasks", "whitelist", "tasks", "task_ids"):
            if isinstance(raw.get(k), list):
                return [str(x) for x in raw[k]]
    return []


def inspect_old_v3_state(
    *,
    disk_check_path: str | Path = ".",
    min_free_disk_gib: float = DEFAULT_MIN_FREE_DISK_GIB,
    whitelist_path: str | Path | None = None,
    status_path: str | Path | None = None,
    terminal_receipt_path: str | Path | None = None,
    heartbeat_path: str | Path | None = None,
    watchdog_path: str | Path | None = None,
    allow_active_v3_overlap: bool = False,
    max_heartbeat_stale_sec: float = DEFAULT_MAX_HEARTBEAT_STALE_SEC,
    now_epoch_fn: Callable[[], float] | None = None,
    disk_free_gib_fn: Callable[[str | Path], float] | None = None,
    v3_guard_enabled: bool = True,
) -> dict[str, Any]:
    """Read-only Old-V3 S0 state machine.

    NEVER treats missing files as safe when `v3_guard_enabled=True`!
    NEVER pauses infinitely on a stale historical `ACTIVE` heartbeat after verified V3 terminal sealing!
    NEVER writes to or touches any V3 file or process!
    """
    now_fn = now_epoch_fn or time.time
    free_fn = disk_free_gib_fn or (lambda p: shutil.disk_usage(str(p)).free / (1024.0**3))

    # 1. Disk headroom check ALWAYS runs first
    free_gib = float(free_fn(disk_check_path))
    if free_gib < float(min_free_disk_gib):
        return {
            "state": STATE_V3_PAUSED_OR_UNKNOWN,
            "should_pause": True,
            "reason": f"LOW_DISK_HEADROOM:{free_gib:.2f}GiB<{min_free_disk_gib:.2f}GiB",
            "free_disk_gib": round(free_gib, 3),
        }

    if not v3_guard_enabled:
        return {
            "state": STATE_V3_TERMINAL_SEALED,
            "should_pause": False,
            "reason": None,
            "free_disk_gib": round(free_gib, 3),
            "note": "v3_guard_disabled_offline_local_mode",
        }

    # 2. Check Watchdog alert (if provided)
    if watchdog_path is not None:
        wp = Path(watchdog_path)
        if not wp.exists():
            return {
                "state": STATE_V3_PAUSED_OR_UNKNOWN,
                "should_pause": True,
                "reason": f"V3_WATCHDOG_FILE_MISSING:{wp}",
                "free_disk_gib": round(free_gib, 3),
            }
        try:
            wd_obj = read_json(wp)
        except Exception as exc:
            return {
                "state": STATE_V3_PAUSED_OR_UNKNOWN,
                "should_pause": True,
                "reason": f"V3_WATCHDOG_UNREADABLE:{exc}",
                "free_disk_gib": round(free_gib, 3),
            }
        wd_status = str(wd_obj.get("status") or wd_obj.get("health_status") or "").upper()
        if any(tok in wd_status for tok in ("ALERT", "ERROR", "STALL", "FAIL", "IO_CONTENTION", "CRITICAL")):
            return {
                "state": STATE_V3_PAUSED_OR_UNKNOWN,
                "should_pause": True,
                "reason": f"V3_WATCHDOG_ALERT:{wd_status}",
                "free_disk_gib": round(free_gib, 3),
            }

    # 3. Check whitelist + live status + terminal receipt (exact S0 terminal rule!)
    has_whitelist = whitelist_path is not None
    has_status = status_path is not None
    has_terminal = terminal_receipt_path is not None

    wl_ids: list[str] = []
    status_obj: dict[str, Any] | None = None
    term_obj: dict[str, Any] | None = None

    if has_whitelist:
        wlp = Path(whitelist_path)
        if not wlp.exists():
            return {
                "state": STATE_V3_PAUSED_OR_UNKNOWN,
                "should_pause": True,
                "reason": f"V3_WHITELIST_MISSING:{wlp}",
                "free_disk_gib": round(free_gib, 3),
            }
        wl_ids = _extract_whitelist_ids(read_json(wlp))
        if not wl_ids:
            return {
                "state": STATE_V3_PAUSED_OR_UNKNOWN,
                "should_pause": True,
                "reason": "V3_WHITELIST_EMPTY",
                "free_disk_gib": round(free_gib, 3),
            }

    if has_status:
        stp = Path(status_path)
        if not stp.exists():
            return {
                "state": STATE_V3_PAUSED_OR_UNKNOWN,
                "should_pause": True,
                "reason": f"V3_STATUS_MISSING:{stp}",
                "free_disk_gib": round(free_gib, 3),
            }
        status_obj = read_json(stp)

    if has_terminal:
        tp = Path(terminal_receipt_path)
        if tp.exists():
            term_obj = read_json(tp)

    # Evaluate S0 terminal sealing strictly if terminal receipt exists
    if term_obj is not None:
        if not wl_ids or status_obj is None:
            return {
                "state": STATE_V3_PAUSED_OR_UNKNOWN,
                "should_pause": True,
                "reason": "V3_TERMINAL_RECEIPT_WITHOUT_WHITELIST_AND_STATUS_VERIFICATION",
                "free_disk_gib": round(free_gib, 3),
            }
        task_states = status_obj.get("task_states", {})
        not_verified = [tid for tid in wl_ids if str(task_states.get(tid, "")).upper() != "COMPLETE_VERIFIED"]
        active_wl = [tid for tid in wl_ids if str(task_states.get(tid, "")).upper() in {"RUNNING", "READY", "PENDING", "FAILED"}]
        worker_state = str(term_obj.get("worker_state", status_obj.get("worker_state", ""))).upper()
        term_sealed = bool(term_obj.get("sealed", False)) and str(term_obj.get("status", "")).upper() in {
            "TERMINAL_SEALED",
            "COMPLETE_VERIFIED",
            "SEALED",
        }
        worker_done = worker_state in {"EXITED", "IDLE", "STOPPED", "COMPLETED"}
        if term_sealed and not not_verified and not active_wl and worker_done:
            # S0 verified normal terminal state: historical stale ACTIVE heartbeat does NOT pause!
            return {
                "state": STATE_V3_TERMINAL_SEALED,
                "should_pause": False,
                "reason": None,
                "free_disk_gib": round(free_gib, 3),
                "whitelist_verified_count": len(wl_ids),
                "note": "All whitelisted V3 tasks COMPLETE_VERIFIED and terminal receipt agrees with idle/exited worker; historical stale heartbeat ignored per S0.",
            }
        return {
            "state": STATE_V3_PAUSED_OR_UNKNOWN,
            "should_pause": True,
            "reason": (
                f"V3_TERMINAL_CONTRADICTION:sealed={term_sealed},missing_verified={len(not_verified)},"
                f"active_wl={len(active_wl)},worker_state={worker_state}"
            ),
            "free_disk_gib": round(free_gib, 3),
        }

    # 4. Not terminally sealed -> inspect heartbeat (missing heartbeat is NEVER safe!)
    if heartbeat_path is None:
        return {
            "state": STATE_V3_PAUSED_OR_UNKNOWN,
            "should_pause": True,
            "reason": "V3_STATE_UNKNOWN_NO_HEARTBEAT_OR_TERMINAL_RECEIPT",
            "free_disk_gib": round(free_gib, 3),
        }

    hbp = Path(heartbeat_path)
    if not hbp.exists():
        return {
            "state": STATE_V3_PAUSED_OR_UNKNOWN,
            "should_pause": True,
            "reason": f"V3_HEARTBEAT_MISSING:{hbp}",
            "free_disk_gib": round(free_gib, 3),
        }

    try:
        hb = read_json(hbp)
    except Exception as exc:
        return {
            "state": STATE_V3_PAUSED_OR_UNKNOWN,
            "should_pause": True,
            "reason": f"V3_HEARTBEAT_READ_ERROR:{exc}",
            "free_disk_gib": round(free_gib, 3),
        }

    hb_status = str(hb.get("health_status") or hb.get("status") or hb.get("worker_activity") or "").upper()
    if any(tok in hb_status for tok in ("ALERT", "STALL", "ERROR", "OOM", "IO_CONTENTION", "FAIL")):
        return {
            "state": STATE_V3_PAUSED_OR_UNKNOWN,
            "should_pause": True,
            "reason": f"OLD_V3_ALERT:{hb_status}",
            "free_disk_gib": round(free_gib, 3),
        }

    # Compute heartbeat age using explicit epoch if present or file mtime
    hb_ts = hb.get("timestamp_epoch")
    ref_mtime = float(hb_ts) if hb_ts is not None else float(hbp.stat().st_mtime)
    age_sec = float(now_fn()) - ref_mtime
    if age_sec > float(max_heartbeat_stale_sec):
        return {
            "state": STATE_V3_PAUSED_OR_UNKNOWN,
            "should_pause": True,
            "reason": f"OLD_V3_HEARTBEAT_STALE:{age_sec:.1f}s>{max_heartbeat_stale_sec:.1f}s",
            "free_disk_gib": round(free_gib, 3),
        }

    # Heartbeat is fresh & healthy -> V3 is actively running!
    if allow_active_v3_overlap:
        return {
            "state": STATE_V3_ACTIVE_HEALTHY,
            "should_pause": False,
            "reason": None,
            "free_disk_gib": round(free_gib, 3),
            "heartbeat_age_sec": round(age_sec, 2),
            "note": "low_priority_overlap_explicitly_permitted_on_healthy_v3",
        }
    return {
        "state": STATE_V3_ACTIVE_HEALTHY,
        "should_pause": True,
        "reason": "OLD_V3_ACTIVE_WAIT_FOR_SEAL_OR_OVERLAP_PERMISSION",
        "free_disk_gib": round(free_gib, 3),
        "heartbeat_age_sec": round(age_sec, 2),
    }
