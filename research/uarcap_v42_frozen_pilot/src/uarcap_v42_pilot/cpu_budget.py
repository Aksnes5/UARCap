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

from datetime import datetime
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .atomic_io import atomic_write_json, read_json, sha256_file, utc_now_iso

STATE_V3_TERMINAL_SEALED = "V3_TERMINAL_SEALED"
STATE_V3_ACTIVE_HEALTHY = "V3_ACTIVE_HEALTHY"
STATE_V3_PAUSED_OR_UNKNOWN = "V3_PAUSED_OR_UNKNOWN"

DEFAULT_MIN_FREE_DISK_GIB = 20.0
DEFAULT_MAX_HEARTBEAT_STALE_SEC = 600.0
DEFAULT_WATCH_INTERVAL_SEC = 60.0
DEFAULT_PER_CLIP_TIMEOUT_SEC = 120.0

_TERMINAL_DAG_VERDICTS = {
    "AUTHORIZED_WORK_COMPLETE",
    "TERMINAL_SEALED",
    "COMPLETE_VERIFIED",
    "ALL_AUTHORIZED_COMPLETE",
    "ALL_COMPLETE",
    "SEALED",
    "COMPLETED",
}
_ACTIVE_DAG_VERDICTS = {"IN_PROGRESS", "RUNNING", "ACTIVE"}
_DONE_WORKER_STATES = {"EXITED", "IDLE", "STOPPED", "COMPLETED", "INACTIVE", "NOT_RUNNING"}
_ACTIVE_TASK_STATES = {
    "RUNNING",
    "READY",
    "PENDING",
    "FAILED",
    "BLOCKED_BY_ASSET",
    "BLOCKED_BY_DEPENDENCY",
    "SCIENTIFIC_FAIL",
}
_SAFE_WATCHDOG_ACTIONS = {
    "",
    "HEALTHY_NO_INTERVENTION",
    "RESEARCH_HOLD_NO_RESTART",
    "NONE",
    "NO_ACTION",
    "NO_INTERVENTION",
}


class CPUBudgetExceededError(RuntimeError):
    """Raised cleanly when persistent CPU wall-clock cap or per-step timeout is reached."""


def _read_prior_ledger_summaries(
    current_ledger_path: Path,
    prior_ledger_paths: Sequence[str | Path] | None,
) -> list[dict[str, Any]]:
    """Read-only snapshot of prior phase ledgers (NEVER modifies or overwrites old ledgers!)."""
    if not prior_ledger_paths:
        return []
    cur_res = current_ledger_path.resolve()
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for raw_p in prior_ledger_paths:
        p = Path(raw_p)
        if not p.exists() or not p.is_file():
            continue
        p_res = p.resolve()
        if p_res == cur_res or str(p_res) in seen:
            continue
        seen.add(str(p_res))
        try:
            d = read_json(p)
        except Exception:
            continue
        out.append(
            {
                "ledger_path": str(p_res),
                "ledger_sha256": sha256_file(p),
                "phase": str(d.get("phase", "legacy")),
                "authorized_wall_seconds": d.get("authorized_wall_seconds"),
                "cumulative_wall_seconds": round(float(d.get("cumulative_wall_seconds", 0.0)), 4),
                "cumulative_cpu_seconds": round(float(d.get("cumulative_cpu_seconds", 0.0)), 4),
                "created_at_utc": d.get("created_at_utc"),
                "updated_at_utc": d.get("updated_at_utc"),
            }
        )
    return out


class PersistentCPUBudget:
    """Persistent cumulative CPU wall-clock budget ledger that NEVER resets across restarts.

    Phase-scoped ledgers (e.g., standalone benchmark vs separately authorized full extraction)
    keep each phase's authorized wall-clock cap independent while strictly enforcing
    `min(prev_cap, max_wall_seconds)` on restarts within the SAME phase and recording
    a read-only audit link (`prior_ledgers`) to preserve earlier phase ledgers and elapsed time.
    """

    def __init__(
        self,
        ledger_path: str | Path,
        *,
        max_wall_seconds: float | None = None,
        phase: str = "default",
        prior_ledger_paths: Sequence[str | Path] | None = None,
        inherited_wall_seconds: float = 0.0,
        inherited_wall_source: str | None = None,
        clock_fn: Callable[[], float] | None = None,
        process_clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self._clock = clock_fn or time.monotonic
        self._pclock = process_clock_fn or time.process_time
        self._session_t0 = float(self._clock())
        self._session_cpu0 = float(self._pclock())
        self._external_worker_cpu = 0.0
        inh_wall = max(0.0, float(inherited_wall_seconds or 0.0))

        if self.ledger_path.exists():
            data = read_json(self.ledger_path)
            persisted_wall = float(data.get("cumulative_wall_seconds", 0.0))
            self._base_wall = max(persisted_wall, inh_wall)
            self._base_cpu = float(data.get("cumulative_cpu_seconds", 0.0))
            prev_cap = data.get("authorized_wall_seconds")
            # NEVER inflate an existing authorized cap on restart within the same phase; take the tighter limit!
            if prev_cap is not None and max_wall_seconds is not None:
                eff_cap: float | None = min(float(prev_cap), float(max_wall_seconds))
            elif prev_cap is not None:
                eff_cap = float(prev_cap)
            else:
                eff_cap = float(max_wall_seconds) if max_wall_seconds is not None else None
            self._state = dict(data)
            self._state.setdefault("phase", str(phase))
            self._state["authorized_wall_seconds"] = eff_cap
            self._state["resume_count"] = int(data.get("resume_count", 0)) + 1
            if inh_wall > float(data.get("inherited_prior_wall_seconds", 0.0)):
                self._state["inherited_prior_wall_seconds"] = round(inh_wall, 4)
                self._state["inherited_prior_wall_source"] = inherited_wall_source
            prior_list = list(self._state.get("prior_ledgers", []))
            if not prior_list and prior_ledger_paths:
                prior_list = _read_prior_ledger_summaries(self.ledger_path, prior_ledger_paths)
                self._state["prior_ledgers"] = prior_list
            self._prior_wall = round(sum(float(x.get("cumulative_wall_seconds", 0.0)) for x in prior_list), 4)
            self._prior_cpu = round(sum(float(x.get("cumulative_cpu_seconds", 0.0)) for x in prior_list), 4)
            self._state["prior_cumulative_wall_seconds"] = self._prior_wall
            self._state["prior_cumulative_cpu_seconds"] = self._prior_cpu
        else:
            eff_cap = float(max_wall_seconds) if max_wall_seconds is not None else None
            self._base_wall = inh_wall
            self._base_cpu = 0.0
            prior_list = _read_prior_ledger_summaries(self.ledger_path, prior_ledger_paths)
            self._prior_wall = round(sum(float(x.get("cumulative_wall_seconds", 0.0)) for x in prior_list), 4)
            self._prior_cpu = round(sum(float(x.get("cumulative_cpu_seconds", 0.0)) for x in prior_list), 4)
            self._state = {
                "schema_version": "uarcap_v42_cpu_budget_ledger_v2",
                "phase": str(phase),
                "created_at_utc": utc_now_iso(),
                "authorized_wall_seconds": eff_cap,
                "inherited_prior_wall_seconds": round(inh_wall, 4),
                "inherited_prior_wall_source": inherited_wall_source,
                "cumulative_wall_seconds": round(inh_wall, 4),
                "cumulative_cpu_seconds": 0.0,
                "prior_ledgers": prior_list,
                "prior_cumulative_wall_seconds": self._prior_wall,
                "prior_cumulative_cpu_seconds": self._prior_cpu,
                "combined_cumulative_wall_seconds": round(self._prior_wall + inh_wall, 4),
                "combined_cumulative_cpu_seconds": self._prior_cpu,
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

    @property
    def prior_cumulative_wall_seconds(self) -> float:
        return float(self._prior_wall)

    @property
    def prior_cumulative_cpu_seconds(self) -> float:
        return float(self._prior_cpu)

    def elapsed_wall_seconds(self) -> float:
        return self._base_wall + max(0.0, float(self._clock()) - self._session_t0)

    def add_worker_cpu_seconds(self, delta_cpu_seconds: float) -> None:
        if delta_cpu_seconds > 0.0:
            self._external_worker_cpu += float(delta_cpu_seconds)

    def elapsed_cpu_seconds(self) -> float:
        return self._base_cpu + max(0.0, float(self._pclock()) - self._session_cpu0) + self._external_worker_cpu

    def combined_elapsed_wall_seconds(self) -> float:
        return self._prior_wall + self.elapsed_wall_seconds()

    def combined_elapsed_cpu_seconds(self) -> float:
        return self._prior_cpu + self.elapsed_cpu_seconds()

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
                "combined_cumulative_wall_seconds": round(self.combined_elapsed_wall_seconds(), 4),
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
        cur_w = round(self.elapsed_wall_seconds(), 4)
        cur_c = round(self.elapsed_cpu_seconds(), 4)
        self._state["cumulative_wall_seconds"] = cur_w
        self._state["cumulative_cpu_seconds"] = cur_c
        self._state["prior_cumulative_wall_seconds"] = self._prior_wall
        self._state["prior_cumulative_cpu_seconds"] = self._prior_cpu
        self._state["combined_cumulative_wall_seconds"] = round(self._prior_wall + cur_w, 4)
        self._state["combined_cumulative_cpu_seconds"] = round(self._prior_cpu + cur_c, 4)
        rem = self.remaining_wall_seconds()
        self._state["remaining_wall_seconds"] = round(rem, 4) if rem is not None else None
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.ledger_path, self._state)

    def snapshot(self) -> dict[str, Any]:
        self.save()
        return dict(self._state)


def _extract_id_sequence(items: Sequence[Any]) -> list[str]:
    out: list[str] = []
    for x in items:
        if isinstance(x, str):
            s = x.strip()
            if s:
                out.append(s)
        elif isinstance(x, Mapping):
            tid = x.get("task_id") or x.get("id")
            if isinstance(tid, str) and tid.strip():
                out.append(tid.strip())
    return list(dict.fromkeys(out))


def _extract_whitelist_ids(raw: Any) -> list[str]:
    """Extract ordered unique whitelisted V3 task IDs from real GitHub & legacy V3 schemas.

    Supports:
    - `ACTIVE_EXECUTION_POLICY.json`: `authorized_task_ids` (list[str])
    - `RESERVE_RECOVERY_AUTHORIZATION_20261215.json`: `whitelist` (list[str])
    - `V3_RESERVE_LIVE_STATUS.json`: `authorized_task_ids` (list[str]) or `authorized_tasks` (list[dict])
    - Legacy / synthetic schemas: plain `list[str]`, `whitelist_task_ids`, `task_ids`, `tasks`.
    """
    if isinstance(raw, list):
        return _extract_id_sequence(raw)
    if isinstance(raw, Mapping):
        for k in (
            "authorized_task_ids",
            "whitelist_task_ids",
            "whitelist",
            "authorized_tasks",
            "task_ids",
            "tasks",
        ):
            val = raw.get(k)
            if isinstance(val, list):
                ids = _extract_id_sequence(val)
                if ids:
                    return ids
            elif isinstance(val, Mapping) and val:
                # Avoid misreading state-count histograms like {"COMPLETE_VERIFIED": 45}
                if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in val.values()):
                    ids = [str(tk).strip() for tk in val.keys() if str(tk).strip()]
                    if ids:
                        return list(dict.fromkeys(ids))
    return []


def _extract_task_state_map(status_obj: Mapping[str, Any]) -> dict[str, str]:
    """Extract `{task_id: UPPERCASE_STATE}` from real `V3_RESERVE_LIVE_STATUS.json`,
    `TASK_STATUS_FULL.json`, or synthetic `task_states` dicts.
    """
    out: dict[str, str] = {}

    # 1. Synthetic / explicit map: `task_states: {tid: state_str}`
    ts_map = status_obj.get("task_states")
    if isinstance(ts_map, Mapping):
        for k, v in ts_map.items():
            if isinstance(v, str):
                out[str(k)] = v.strip().upper()
            elif isinstance(v, Mapping):
                st = v.get("state") or v.get("status") or v.get("derived_state") or ""
                if st:
                    out[str(k)] = str(st).strip().upper()

    # 2. Real GitHub `V3_RESERVE_LIVE_STATUS.json`: `authorized_tasks: [{"task_id": ..., "state": ...}]`
    auth_tasks = status_obj.get("authorized_tasks")
    if isinstance(auth_tasks, list):
        for item in auth_tasks:
            if isinstance(item, Mapping):
                tid = item.get("task_id") or item.get("id")
                st = item.get("state") or item.get("status") or item.get("derived_state") or ""
                if isinstance(tid, str) and tid.strip() and st:
                    out[tid.strip()] = str(st).strip().upper()

    # 3. Real GitHub `TASK_STATUS_FULL.json`: `tasks: [{"task_id": ..., "state": ..., "derived_state": ...}]`
    tasks_field = status_obj.get("tasks")
    if isinstance(tasks_field, list):
        for item in tasks_field:
            if isinstance(item, Mapping):
                tid = item.get("task_id") or item.get("id")
                st = item.get("state") or item.get("derived_state") or item.get("status") or ""
                if isinstance(tid, str) and tid.strip() and st:
                    out.setdefault(tid.strip(), str(st).strip().upper())
    elif isinstance(tasks_field, Mapping):
        for k, v in tasks_field.items():
            if isinstance(v, str):
                out.setdefault(str(k), v.strip().upper())
            elif isinstance(v, Mapping):
                st = v.get("state") or v.get("derived_state") or v.get("status") or ""
                if st:
                    out.setdefault(str(k), str(st).strip().upper())

    return out


def _parse_worker_done_state(obj: Mapping[str, Any] | None) -> tuple[bool | None, str]:
    """Return `(is_worker_done_or_None, label)` supporting real `worker_alive` bool & `worker_state` str."""
    if not isinstance(obj, Mapping):
        return None, ""
    if isinstance(obj.get("worker_alive"), bool):
        if obj["worker_alive"]:
            return False, "WORKER_ALIVE"
        return True, "EXITED_NOT_ALIVE"
    ws = str(obj.get("worker_state") or "").strip().upper()
    if ws:
        return (ws in _DONE_WORKER_STATES), ws
    return None, ""


def _parse_iso_utc_epoch(val: Any) -> float | None:
    if not isinstance(val, str) or not val.strip():
        return None
    try:
        return datetime.fromisoformat(val.strip().replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def _extract_heartbeat_epoch(hb: Mapping[str, Any], file_path: Path | None = None) -> float | None:
    for k in ("timestamp_epoch", "epoch"):
        v = hb.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    for k in ("utc", "timestamp_utc", "generated_at_utc", "heartbeat_utc"):
        ep = _parse_iso_utc_epoch(hb.get(k))
        if ep is not None:
            return ep
    if file_path is not None and file_path.exists():
        return float(file_path.stat().st_mtime)
    return None


def _check_watchdog_alert(wd_obj: Mapping[str, Any]) -> str | None:
    """Return alert reason string if real `WATCHDOG_LATEST.json` or embedded watchdog indicates trouble."""
    wd_status = str(
        wd_obj.get("health_status") or wd_obj.get("status") or wd_obj.get("watchdog_health_status") or ""
    ).upper()
    if any(tok in wd_status for tok in ("ALERT", "ERROR", "STALL", "FAIL", "IO_CONTENTION", "CRITICAL", "ORPHAN", "OOM", "CRASH")):
        return f"V3_WATCHDOG_ALERT:{wd_status}"

    rec_act = str(
        wd_obj.get("recommended_action") or wd_obj.get("watchdog_recommended_action") or ""
    ).strip().upper()
    if rec_act not in _SAFE_WATCHDOG_ACTIONS:
        if any(tok in rec_act for tok in ("RESTART", "ALERT", "ERROR", "STALL", "FAIL", "INTERVENE", "KILL", "ABORT")):
            return f"V3_WATCHDOG_ACTION_ALERT:{rec_act}"

    if wd_obj.get("orphan_running_task"):
        return f"V3_WATCHDOG_ORPHAN_RUNNING_TASK:{wd_obj.get('orphan_running_task')}"
    if wd_obj.get("maintenance_hold_active") is True:
        return "V3_WATCHDOG_MAINTENANCE_HOLD_ACTIVE"
    return None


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
    """Read-only Old-V3 S0 state machine compatible with real GitHub V3 reserve/live status JSONs.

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
    wd_obj: dict[str, Any] | None = None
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
        wd_alert = _check_watchdog_alert(wd_obj)
        if wd_alert:
            return {
                "state": STATE_V3_PAUSED_OR_UNKNOWN,
                "should_pause": True,
                "reason": wd_alert,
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
        try:
            wl_ids = _extract_whitelist_ids(read_json(wlp))
        except Exception as exc:
            return {
                "state": STATE_V3_PAUSED_OR_UNKNOWN,
                "should_pause": True,
                "reason": f"V3_WHITELIST_UNREADABLE:{exc}",
                "free_disk_gib": round(free_gib, 3),
            }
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
        try:
            status_obj = read_json(stp)
        except Exception as exc:
            return {
                "state": STATE_V3_PAUSED_OR_UNKNOWN,
                "should_pause": True,
                "reason": f"V3_STATUS_UNREADABLE:{exc}",
                "free_disk_gib": round(free_gib, 3),
            }
        # Also inspect embedded watchdog block in `V3_RESERVE_LIVE_STATUS.json` if present
        emb_wd = status_obj.get("watchdog")
        if isinstance(emb_wd, Mapping):
            emb_alert = _check_watchdog_alert(emb_wd)
            if emb_alert:
                return {
                    "state": STATE_V3_PAUSED_OR_UNKNOWN,
                    "should_pause": True,
                    "reason": emb_alert,
                    "free_disk_gib": round(free_gib, 3),
                }

    if has_terminal:
        tp = Path(terminal_receipt_path)
        if tp.exists():
            try:
                term_obj = read_json(tp)
            except Exception as exc:
                return {
                    "state": STATE_V3_PAUSED_OR_UNKNOWN,
                    "should_pause": True,
                    "reason": f"V3_TERMINAL_RECEIPT_UNREADABLE:{exc}",
                    "free_disk_gib": round(free_gib, 3),
                }

    # Evaluate S0 terminal sealing strictly if terminal receipt exists
    if term_obj is not None:
        if not wl_ids or status_obj is None:
            return {
                "state": STATE_V3_PAUSED_OR_UNKNOWN,
                "should_pause": True,
                "reason": "V3_TERMINAL_RECEIPT_WITHOUT_WHITELIST_AND_STATUS_VERIFICATION",
                "free_disk_gib": round(free_gib, 3),
            }
        task_states = _extract_task_state_map(status_obj)
        not_verified = [tid for tid in wl_ids if task_states.get(tid, "") != "COMPLETE_VERIFIED"]
        active_wl = [tid for tid in wl_ids if task_states.get(tid, "") in _ACTIVE_TASK_STATES]
        current_running = [str(x) for x in (status_obj.get("current_running_tasks") or []) if str(x).strip()]
        status_verdict = str(status_obj.get("dag_verdict") or status_obj.get("dag_status") or "").strip().upper()
        status_verdict_contradicts = status_verdict in _ACTIVE_DAG_VERDICTS

        term_status_str = str(term_obj.get("status") or term_obj.get("dag_verdict") or "").strip().upper()
        term_sealed_flag = (
            bool(term_obj.get("sealed", False))
            or bool(term_obj.get("hold_file_present", False))
            or bool(term_obj.get("watchdog_restart_suppressed", False))
        )
        term_sealed = term_sealed_flag and (term_status_str in _TERMINAL_DAG_VERDICTS)

        t_done, t_lbl = _parse_worker_done_state(term_obj)
        s_done, s_lbl = _parse_worker_done_state(status_obj)
        w_done, w_lbl = _parse_worker_done_state(wd_obj)
        emb_wd_done, emb_wd_lbl = _parse_worker_done_state(
            status_obj.get("watchdog") if isinstance(status_obj.get("watchdog"), Mapping) else None
        )
        explicit_worker_checks = [x for x in (t_done, s_done, w_done, emb_wd_done) if x is not None]
        worker_done = (
            bool(explicit_worker_checks)
            and all(explicit_worker_checks)
            and (t_done is True or s_done is True)
        )
        worker_lbl = t_lbl or s_lbl or w_lbl or emb_wd_lbl or "UNKNOWN"

        if term_sealed and not not_verified and not active_wl and not current_running and not status_verdict_contradicts and worker_done:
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
                f"active_wl={len(active_wl)},running={len(current_running)},"
                f"dag_verdict={status_verdict or 'NONE'},worker_state={worker_lbl}"
            ),
            "free_disk_gib": round(free_gib, 3),
        }

    # 4. Not terminally sealed -> inspect heartbeat (separate file OR embedded in real V3_RESERVE_LIVE_STATUS.json)
    hb: Mapping[str, Any] | None = None
    hbp: Path | None = None
    if heartbeat_path is not None:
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
    elif status_obj is not None and isinstance(status_obj.get("heartbeat"), Mapping):
        hb = status_obj["heartbeat"]
    else:
        return {
            "state": STATE_V3_PAUSED_OR_UNKNOWN,
            "should_pause": True,
            "reason": "V3_STATE_UNKNOWN_NO_HEARTBEAT_OR_TERMINAL_RECEIPT",
            "free_disk_gib": round(free_gib, 3),
        }

    # If live status explicitly reports worker not alive while NOT terminally sealed -> pause cleanly!
    if status_obj is not None:
        s_done, s_lbl = _parse_worker_done_state(status_obj)
        if s_done is True:
            return {
                "state": STATE_V3_PAUSED_OR_UNKNOWN,
                "should_pause": True,
                "reason": f"OLD_V3_WORKER_NOT_ALIVE_WITHOUT_TERMINAL_SEAL:{s_lbl}",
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

    # Compute heartbeat age using explicit `timestamp_epoch`, real V3 `epoch`, ISO `utc`, or file mtime
    ref_epoch = _extract_heartbeat_epoch(hb, hbp)
    if ref_epoch is None:
        return {
            "state": STATE_V3_PAUSED_OR_UNKNOWN,
            "should_pause": True,
            "reason": "OLD_V3_HEARTBEAT_NO_TIMESTAMP",
            "free_disk_gib": round(free_gib, 3),
        }
    age_sec = float(now_fn()) - ref_epoch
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
