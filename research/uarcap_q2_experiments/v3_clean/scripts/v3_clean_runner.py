#!/usr/bin/env python3
"""Hardened unattended V3 Clean task runner (Post-Audit Production v2).

Implements ALL 13 Section-3 reliability & isolation guarantees:
  1. Single-instance exclusive lock (`state/v3_clean_runner.lock`).
  2. Task identity, version binding (`source_git_sha`, `manifest_sha256`, `queue_sha256`),
     and process-group tracking (`pgid`).
  3. Atomic fsynced state persistence (`os.replace`).
  4. 60-second lightweight heartbeat (`state/V3_CLEAN_HEARTBEAT.json`).
  5. Real output progress monitoring (append-only JSONL line count + byte growth + stall timer).
  6. Bounded automatic retry with exponential backoff (`RETRY_WAIT` -> `FAILED`).
  7. Safe process-group termination (`killpg` SIGTERM -> grace -> SIGKILL on POSIX; tree kill on Windows).
  8. Resumable checkpointing + strict version-bound artifact verification (via `prediction_integrity`).
  9. Upstream failure propagation (`depends_on` failure -> immediate `BLOCKED_DEPENDENCY`).
 10. Independent tasks continue executing normally.
 11. Explicit `BLOCKED_DEPENDENCY` terminal status.
 12. Partial-completion evaluation (`allow_partial_depends_on` runs final eval with `--allow-partial`
     when >=1 upstream succeeded and all others are terminal).
 13. Distinct terminal runner statuses (`ALL_DONE`, `PARTIAL_DONE`, `FAILED`) with ZERO infinite idle loop.
 14. Strict dry-run isolation (never pollutes production state or logs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prediction_integrity import (
    audit_prediction_file,
    build_expected_diagnostic_keys,
    build_expected_formal_keys,
    read_jsonl,
)

DEFAULT_ROOT = Path("/home/bn/uarcap_q2_runtime/v3_clean")
TERMINAL_SUCCESS = {"COMPLETED", "SKIPPED"}
TERMINAL_FAILURE = {"FAILED", "BLOCKED_EXTERNAL", "BLOCKED_DEPENDENCY"}
TERMINAL = TERMINAL_SUCCESS | TERMINAL_FAILURE


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def utcnow_dt() -> datetime:
    return datetime.now(timezone.utc)


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_json(p: Path, default: Any) -> Any:
    if not p.is_file():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def write_json_atomic(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
    data = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def terminate_process_group(proc: subprocess.Popen[Any], grace_sec: float = 5.0) -> None:
    """Safely terminate an entire child process group (POSIX killpg / Windows taskkill)."""
    try:
        if os.name != "nt":
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except Exception:
        pass
    deadline = time.time() + grace_sec
    while time.time() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.2)
    try:
        if os.name != "nt":
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGKILL)
        else:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class SingleInstanceLock:
    """Cross-platform non-blocking exclusive lock preventing concurrent runner instances."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self._fp: Any = None

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.lock_path.open("a+", encoding="utf-8")
        try:
            if os.name == "nt":
                import msvcrt

                self._fp.seek(0)
                msvcrt.locking(self._fp.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._fp.close()
            self._fp = None
            raise RuntimeError(f"SINGLE_INSTANCE_LOCK_BUSY: {self.lock_path} ({exc})") from exc
        self._fp.seek(0)
        self._fp.truncate()
        self._fp.write(json.dumps({"pid": os.getpid(), "acquired_utc": utcnow()}) + "\n")
        self._fp.flush()

    def release(self) -> None:
        if self._fp is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._fp.seek(0)
                msvcrt.locking(self._fp.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            self._fp.close()
        except Exception:
            pass
        self._fp = None


def verify_task_artifacts(
    task: dict[str, Any],
    root: Path,
    version_binding: dict[str, str | None] | None = None,
    allow_mock: bool = False,
) -> tuple[bool, str]:
    """Verify expected files + receipt status + version bindings + optional prediction integrity."""
    expected_rels = task.get("expected", [])
    if not expected_rels:
        return False, "no_expected_artifacts_declared"
    vb = version_binding or {}
    exp_manifest_sha = vb.get("manifest_sha256")
    exp_source_sha = vb.get("source_git_sha")

    paths = [Path(rel) if Path(rel).is_absolute() else (root / rel) for rel in expected_rels]
    for p in paths:
        if not p.is_file() or p.stat().st_size == 0:
            return False, f"missing_or_empty:{p.name}"
        if p.suffix.lower() == ".json":
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                return False, f"invalid_json:{p.name}:{exc}"
            if isinstance(obj, dict):
                st_val = str(obj.get("status", "")).upper()
                gs_val = str(obj.get("gate_status", "")).upper()
                if st_val in ("RUNNING", "FAILED", "SMOKE_GATE_FAILED", "DRY_RUN"):
                    return False, f"bad_status:{p.name}:{st_val}"
                if gs_val == "FAIL":
                    return False, f"gate_fail:{p.name}"
                # Version binding check on receipts / gate reports
                if exp_manifest_sha and obj.get("manifest_file_sha256") and obj["manifest_file_sha256"] != exp_manifest_sha:
                    return False, f"manifest_sha_mismatch:{p.name}"
                if exp_manifest_sha and obj.get("manifest_sha256") and obj["manifest_sha256"] != exp_manifest_sha:
                    return False, f"manifest_sha_mismatch:{p.name}"
                if exp_source_sha and obj.get("source_git_sha") and obj["source_git_sha"] != exp_source_sha:
                    return False, f"source_sha_mismatch:{p.name}"
                if not allow_mock and obj.get("backend_mode") == "CPU_MOCK_TEST":
                    return False, f"cpu_mock_rejected:{p.name}"

    # Deep prediction-key integrity check for formal & diagnostic tasks
    ispec = task.get("integrity_spec")
    if ispec:
        mpath = Path(ispec["manifest"])
        if not mpath.is_file():
            return False, f"integrity_manifest_missing:{mpath}"
        mitems = {str(r["item_id"]): r for r in read_jsonl(mpath)}
        pred_p = Path(ispec["predictions"]) if Path(ispec["predictions"]).is_absolute() else (root / ispec["predictions"])
        rec_rel = ispec.get("receipt")
        rec_p = (Path(rec_rel) if Path(rec_rel).is_absolute() else (root / rec_rel)) if rec_rel else None
        kind = ispec.get("kind", "formal")
        if kind == "diagnostic":
            exp_keys = build_expected_diagnostic_keys(
                mitems,
                include_evidence_only=bool(ispec.get("include_evidence_only", True)),
                limit_items=int(ispec.get("limit_items", 0)),
            )
            key_field = "diagnostic"
        else:
            exp_keys = build_expected_formal_keys(
                mitems,
                conditions=list(ispec.get("conditions", ["A0", "NEU", "NEG", "POS_EXTERNAL"])),
                only_vl_subset=bool(ispec.get("only_vl_subset", False)),
                limit_items=int(ispec.get("limit_items", 0)),
            )
            key_field = "condition"
        rep = audit_prediction_file(
            manifest_path=mpath,
            manifest_items=mitems,
            predictions_path=pred_p,
            expected_keys=exp_keys,
            key_field=key_field,
            expected_model_id=ispec.get("model_id"),
            expected_source_sha=exp_source_sha,
            receipt_path=rec_p,
            allow_mock=allow_mock,
            allow_partial=False,
        )
        if rep["gate_status"] != "PASS":
            return False, f"integrity_fail:{[e['code'] for e in rep['errors']]}"
    return True, "ok"


def reconcile_task_state_on_artifacts(
    task_state: dict[str, Any],
    artifact_paths: list[Path],
    note: str = "verified preexisting artifacts",
    task: dict[str, Any] | None = None,
    root: Path | None = None,
    version_binding: dict[str, str | None] | None = None,
    allow_mock: bool = False,
) -> bool:
    """Reconcile task state against verified preexisting artifacts without BUG-006 stale exit_code=1."""
    if task is not None and root is not None:
        ok, _ = verify_task_artifacts(task, root, version_binding=version_binding, allow_mock=allow_mock)
        if not ok:
            return False
    else:
        if not artifact_paths:
            return False
        for p in artifact_paths:
            if not p.is_file() or p.stat().st_size == 0:
                return False
            if p.suffix.lower() == ".json":
                try:
                    obj = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(obj, dict):
                        if str(obj.get("status", "")).upper() in ("RUNNING", "FAILED", "SMOKE_GATE_FAILED", "DRY_RUN"):
                            return False
                        if str(obj.get("gate_status", "")).upper() == "FAIL":
                            return False
                except Exception:
                    return False

    prev_exit = task_state.get("exit_code")
    prev_fin = task_state.get("finished_utc")
    if prev_exit not in (None, 0) and prev_fin:
        try:
            prev_ts = datetime.fromisoformat(str(prev_fin).replace("Z", "+00:00")).timestamp()
            newest_art = max(p.stat().st_mtime for p in artifact_paths)
            if newest_art < prev_ts:
                return False
        except Exception:
            return False

    history = list(task_state.get("attempt_history") or [])
    if task_state.get("exit_code") is not None or task_state.get("status") in ("FAILED", "RETRY_WAIT"):
        history.append({
            "prior_status": task_state.get("status"),
            "prior_exit_code": task_state.get("exit_code"),
            "prior_started_utc": task_state.get("started_utc"),
            "prior_finished_utc": task_state.get("finished_utc"),
            "prior_note": task_state.get("note"),
            "archived_utc": utcnow(),
        })
    task_state["attempt_history"] = history
    task_state["status"] = "COMPLETED"
    task_state["exit_code"] = None
    task_state["next_retry_after_utc"] = None
    task_state["completion_source"] = "VERIFIED_PREEXISTING_ARTIFACTS"
    task_state["finished_utc"] = utcnow()
    task_state["note"] = note
    return True


def _count_jsonl_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    try:
        with path.open("rb") as f:
            return sum(1 for line in f if line.strip())
    except Exception:
        return 0


class CleanRunner:
    def __init__(
        self,
        queue_path: Path,
        state_path: Path,
        root: Path = DEFAULT_ROOT,
        once: bool = False,
        dry_run: bool = False,
        skip_gpu_check: bool = False,
        allow_mock: bool = False,
        expected_source_sha: str | None = None,
        expected_manifest_sha: str | None = None,
        heartbeat_interval_sec: float = 60.0,
        poll_interval_sec: float = 1.0,
    ):
        self.root = root
        self.dry_run = dry_run
        # Strict dry-run isolation: NEVER write into production state/logs!
        if dry_run:
            if not state_path.name.endswith(".dryrun.json"):
                state_path = state_path.with_suffix(".dryrun.json")
            self.log_dir = root / "logs_dryrun"
            self.heartbeat_path = state_path.parent / "V3_CLEAN_HEARTBEAT.dryrun.json"
            self.lock_path = state_path.parent / "v3_clean_runner.dryrun.lock"
        else:
            self.log_dir = root / "logs"
            self.heartbeat_path = root / "state" / "V3_CLEAN_HEARTBEAT.json"
            self.lock_path = root / "state" / "v3_clean_runner.lock"

        self.stop_file = root / "state" / "V3_CLEAN_STOP_REQUESTED"
        self.queue_path = queue_path
        self.state_path = state_path
        self.once = once
        self.skip_gpu_check = skip_gpu_check
        self.allow_mock = allow_mock
        self.heartbeat_interval_sec = max(0.2, float(heartbeat_interval_sec))
        self.poll_interval_sec = max(0.05, float(poll_interval_sec))

        self.queue = load_json(queue_path, {"tasks": []})
        self.queue_sha256 = sha256_file(queue_path) if queue_path.is_file() else None
        self.version_binding = {
            "source_git_sha": expected_source_sha,
            "manifest_sha256": expected_manifest_sha or self.queue.get("expected_manifest_sha256"),
            "queue_sha256": self.queue_sha256,
        }

        self.state = load_json(
            state_path,
            {
                "schema": "uarcap_q2_v3_clean.runner_state.v2",
                "dry_run": dry_run,
                "version_binding": self.version_binding,
                "tasks": {},
                "created_utc": utcnow(),
                "status": "RUNNING",
            },
        )
        # Refuse reusing a state file bound to a DIFFERENT queue/manifest/source version!
        old_vb = self.state.get("version_binding") or {}
        for k in ("source_git_sha", "manifest_sha256"):
            if self.version_binding.get(k) and old_vb.get(k) and old_vb[k] != self.version_binding[k]:
                raise RuntimeError(
                    f"RUNNER_STATE_VERSION_MISMATCH key={k} state={old_vb[k]} expected={self.version_binding[k]}. "
                    "Refusing cross-version state reuse."
                )
        self.state["version_binding"] = self.version_binding
        self.state["dry_run"] = dry_run

        self.tasks = {t["id"]: t for t in self.queue.get("tasks", [])}
        for tid, t in self.tasks.items():
            st = self.state.setdefault("tasks", {}).setdefault(
                tid,
                {
                    "status": t.get("status", "PENDING"),
                    "attempts": 0,
                    "auto_retry_count": 0,
                    "attempt_history": [],
                    "cmd_sha256": sha256_text(str(t.get("cmd", ""))),
                },
            )
            st.setdefault("attempt_history", [])
            st.setdefault("attempts", 0)
            st.setdefault("auto_retry_count", 0)
            st["cmd_sha256"] = sha256_text(str(t.get("cmd", "")))

        # Recover interrupted RUNNING tasks if PID died
        for tid, st in self.state["tasks"].items():
            if st.get("status") == "RUNNING" and not pid_alive(st.get("pid")):
                st["status"] = "READY"
                st["pid"] = None
                st["note"] = "recovered after runner/process restart; re-verifying artifacts"

        self._stop = False
        self._lock = threading.Lock()
        self._instance_lock = SingleInstanceLock(self.lock_path)
        self._current_progress: dict[str, Any] = {}

    def save(self) -> None:
        with self._lock:
            for tid, st in self.state.get("tasks", {}).items():
                if st.get("status") == "COMPLETED" and st.get("exit_code") not in (None, 0):
                    raise RuntimeError(
                        f"RUNNER_STATE_INVARIANT_VIOLATION task={tid} status=COMPLETED with exit_code={st.get('exit_code')}"
                    )
            self.state["updated_utc"] = utcnow()
            write_json_atomic(self.state_path, self.state)

    def write_heartbeat(self) -> None:
        counts: dict[str, int] = {}
        for st in self.state.get("tasks", {}).values():
            k = str(st.get("status", "UNKNOWN"))
            counts[k] = counts.get(k, 0) + 1
        hb = {
            "schema": "uarcap_q2_v3_clean.heartbeat.v2",
            "dry_run": self.dry_run,
            "pid": os.getpid(),
            "updated_utc": utcnow(),
            "runner_status": self.state.get("status"),
            "current_task": self.state.get("current_task"),
            "current_progress": dict(self._current_progress),
            "task_counts": counts,
            "version_binding": self.version_binding,
            "stop_requested": self.stop_file.exists(),
        }
        write_json_atomic(self.heartbeat_path, hb)

    def _heartbeat_loop(self) -> None:
        while not self._stop:
            try:
                self.write_heartbeat()
            except Exception:
                pass
            end = time.time() + self.heartbeat_interval_sec
            while not self._stop and time.time() < end:
                time.sleep(min(0.25, max(0.05, end - time.time())))

    def expected_paths(self, task: dict[str, Any]) -> list[Path]:
        return [Path(rel) if Path(rel).is_absolute() else (self.root / rel) for rel in task.get("expected", [])]

    def propagate_dependencies_and_retries(self) -> bool:
        """Promote eligible RETRY_WAIT tasks & propagate terminal upstream failures to BLOCKED_DEPENDENCY."""
        changed = False
        now = utcnow_dt()
        # 1. Promote RETRY_WAIT whose backoff elapsed
        for tid, st in self.state["tasks"].items():
            if st.get("status") == "RETRY_WAIT":
                nra = st.get("next_retry_after_utc")
                if not nra or now >= datetime.fromisoformat(str(nra).replace("Z", "+00:00")):
                    st["status"] = "READY"
                    st["note"] = f"backoff elapsed; ready for retry #{st.get('auto_retry_count', 0)}"
                    changed = True

        # 2. Fixed-point propagation of upstream terminal failures
        loop_changed = True
        while loop_changed:
            loop_changed = False
            for tid, t in self.tasks.items():
                st = self.state["tasks"][tid]
                if st.get("status") in TERMINAL or st.get("status") == "RUNNING":
                    continue
                hard_deps = list(t.get("depends_on", []))
                failed_hard = [d for d in hard_deps if self.state["tasks"].get(d, {}).get("status") in TERMINAL_FAILURE]
                if failed_hard:
                    st["status"] = "BLOCKED_DEPENDENCY"
                    st["blocked_by"] = failed_hard
                    st["finished_utc"] = utcnow()
                    st["note"] = f"blocked by terminal upstream failure(s): {failed_hard}"
                    changed = True
                    loop_changed = True
                    continue
                # Partial-allowed dependencies: blocked ONLY if ALL optional upstreams failed!
                opt_deps = list(t.get("allow_partial_depends_on", []))
                if opt_deps:
                    opt_statuses = [self.state["tasks"].get(d, {}).get("status") for d in opt_deps]
                    if all(s in TERMINAL for s in opt_statuses) and not any(s in TERMINAL_SUCCESS for s in opt_statuses):
                        st["status"] = "BLOCKED_DEPENDENCY"
                        st["blocked_by"] = opt_deps
                        st["finished_utc"] = utcnow()
                        st["note"] = "all partial-allowed upstream tasks failed/blocked"
                        changed = True
                        loop_changed = True
        if changed:
            self.save()
        return changed

    def _task_deps_satisfied(self, tid: str) -> tuple[bool, bool]:
        """Return (all_deps_ready, needs_partial_flag)."""
        t = self.tasks[tid]
        for dep in t.get("depends_on", []):
            if self.state["tasks"].get(dep, {}).get("status") not in TERMINAL_SUCCESS:
                return False, False
        opt_deps = list(t.get("allow_partial_depends_on", []))
        if not opt_deps:
            return True, False
        statuses = [self.state["tasks"].get(d, {}).get("status") for d in opt_deps]
        if not all(s in TERMINAL for s in statuses):
            return False, False
        if not any(s in TERMINAL_SUCCESS for s in statuses):
            return False, False
        any_failed = any(s in TERMINAL_FAILURE for s in statuses)
        return True, any_failed

    def ready(self, tid: str) -> tuple[bool, bool]:
        t = self.tasks[tid]
        st = self.state["tasks"][tid]
        if st.get("status") in TERMINAL or st.get("status") in ("RUNNING", "RETRY_WAIT"):
            return False, False
        deps_ok, needs_partial = self._task_deps_satisfied(tid)
        if not deps_ok:
            return False, False
        # Do not auto-adopt preexisting artifacts in dry_run or when partial eval is needed after upstream change
        if not self.dry_run and not needs_partial:
            if reconcile_task_state_on_artifacts(
                st,
                self.expected_paths(t),
                task=t,
                root=self.root,
                version_binding=self.version_binding,
                allow_mock=self.allow_mock,
            ):
                self.save()
                return False, False
        if t.get("requires_gpu") and not self.skip_gpu_check and not self.dry_run:
            for other, ost in self.state["tasks"].items():
                if other != tid and ost.get("status") == "RUNNING" and self.tasks.get(other, {}).get("requires_gpu"):
                    return False, False
            try:
                used = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
                ).strip().splitlines()[0]
                if int(used) > 5000:
                    return False, False
            except Exception:
                return False, False
        return True, needs_partial

    def run_task(self, tid: str, needs_partial: bool = False) -> None:
        t = self.tasks[tid]
        st = self.state["tasks"][tid]
        attempt_no = int(st.get("attempts", 0)) + 1
        started = utcnow()
        cmd = str(t["cmd"])
        if needs_partial and " --allow-partial" not in cmd:
            cmd = cmd + " --allow-partial"

        st.update({
            "status": "RUNNING",
            "started_utc": started,
            "attempts": attempt_no,
            "exit_code": None,
            "partial_mode_invoked": needs_partial,
        })
        self.state["current_task"] = tid
        self.save()

        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{tid}.attempt{attempt_no}.log"
        progress_rel = t.get("progress_file")
        progress_path = (Path(progress_rel) if Path(progress_rel).is_absolute() else (self.root / progress_rel)) if progress_rel else None
        t0 = time.time()
        last_rows = _count_jsonl_rows(progress_path) if progress_path else 0
        last_prog_ts = t0
        self._current_progress = {"task_id": tid, "rows_observed": last_rows, "last_progress_utc": utcnow(), "stall_sec": 0.0}

        if self.dry_run:
            log_path.write_text(f"# DRY_RUN {started} cwd={t['cwd']}\n# {cmd}\n", encoding="utf-8")
            rc: Any = 0
            ok = True
            art_reason = "dry_run"
        else:
            timeout = float(t.get("timeout_sec", 0) or 0) or None
            cwd = Path(t["cwd"])
            cwd.mkdir(parents=True, exist_ok=True)
            with log_path.open("w", encoding="utf-8") as log:
                log.write(f"# {started} cwd={cwd}\n# {cmd}\n")
                log.flush()
                kwargs: dict[str, Any] = {
                    "shell": True,
                    "cwd": str(cwd),
                    "stdout": log,
                    "stderr": subprocess.STDOUT,
                    "stdin": subprocess.DEVNULL,
                }
                if os.name != "nt":
                    kwargs["start_new_session"] = True
                proc = subprocess.Popen(cmd, **kwargs)
                st["pid"] = proc.pid
                if os.name != "nt":
                    try:
                        st["pgid"] = os.getpgid(proc.pid)
                    except Exception:
                        st["pgid"] = proc.pid
                self.save()
                while True:
                    rc_poll = proc.poll()
                    if rc_poll is not None:
                        rc = rc_poll
                        break
                    if progress_path is not None:
                        cur_rows = _count_jsonl_rows(progress_path)
                        if cur_rows > last_rows:
                            last_rows = cur_rows
                            last_prog_ts = time.time()
                        self._current_progress = {
                            "task_id": tid,
                            "rows_observed": cur_rows,
                            "last_progress_utc": datetime.fromtimestamp(last_prog_ts, tz=timezone.utc).isoformat(),
                            "stall_sec": round(time.time() - last_prog_ts, 1),
                        }
                    if timeout and (time.time() - t0) > timeout:
                        terminate_process_group(proc)
                        rc = "TIMEOUT"
                        break
                    if self._stop or self.stop_file.exists():
                        terminate_process_group(proc)
                        rc = "STOPPED"
                        break
                    time.sleep(self.poll_interval_sec)

            if rc == 0:
                if needs_partial:
                    # Partial eval still requires expected files & non-FAIL JSON
                    ok, art_reason = verify_task_artifacts(
                        {**t, "integrity_spec": None},
                        self.root,
                        version_binding=self.version_binding,
                        allow_mock=self.allow_mock,
                    )
                else:
                    ok, art_reason = verify_task_artifacts(
                        t,
                        self.root,
                        version_binding=self.version_binding,
                        allow_mock=self.allow_mock,
                    )
            else:
                ok, art_reason = False, f"nonzero_exit:{rc}"

        elapsed = round(time.time() - t0, 1)
        finished = utcnow()
        history = list(st.get("attempt_history") or [])
        history.append({
            "attempt": attempt_no,
            "started_utc": started,
            "finished_utc": finished,
            "elapsed_sec": elapsed,
            "exit_code": rc,
            "artifacts_ok": ok,
            "artifact_check_reason": art_reason,
            "rows_observed": self._current_progress.get("rows_observed"),
            "log": str(log_path),
        })
        st["attempt_history"] = history
        st["elapsed_sec"] = elapsed
        st["finished_utc"] = finished
        st["pid"] = None

        if ok:
            st["exit_code"] = 0
            st["status"] = "COMPLETED"
            st["next_retry_after_utc"] = None
            st["completion_source"] = "DRY_RUN" if self.dry_run else "RUNNER_EXECUTION"
            st["note"] = "completed cleanly" + (" (partial mode)" if needs_partial else "")
        else:
            st["exit_code"] = rc
            max_retries = int(t.get("max_retries", 0))
            retries_used = int(st.get("auto_retry_count", 0))
            if rc != "STOPPED" and retries_used < max_retries:
                backoff_base = float(t.get("backoff_base_sec", 1800.0))
                delay = backoff_base * (2 ** retries_used)
                next_dt = utcnow_dt() + timedelta(seconds=delay)
                st["auto_retry_count"] = retries_used + 1
                st["status"] = "RETRY_WAIT"
                st["next_retry_after_utc"] = next_dt.isoformat()
                st["note"] = f"attempt failed ({art_reason}); retry {retries_used + 1}/{max_retries} after {delay:.1f}s"
            else:
                st["status"] = "FAILED"
                st["next_retry_after_utc"] = None
                st["note"] = f"terminal failure after {attempt_no} attempt(s): exit={rc}; reason={art_reason}"

        self.state["current_task"] = None
        self._current_progress = {}
        self.save()

    def _compute_terminal_runner_status(self) -> str:
        statuses = [st.get("status") for st in self.state["tasks"].values()]
        if all(s in TERMINAL_SUCCESS for s in statuses):
            return "ALL_DONE"
        if any(s == "COMPLETED" for s in statuses):
            return "PARTIAL_DONE"
        return "FAILED"

    def run(self) -> int:
        self._instance_lock.acquire()
        hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        hb_thread.start()
        try:
            self.state["status"] = "RUNNING"
            self.save()
            while not self._stop:
                if self.stop_file.exists():
                    self.state["stop_requested"] = True
                    self.state["status"] = "STOPPED"
                    self.save()
                    break

                self.propagate_dependencies_and_retries()

                progress = False
                for tid in sorted(self.tasks, key=lambda x: (self.tasks[x].get("priority", 999), x)):
                    is_ready, needs_partial = self.ready(tid)
                    if not is_ready:
                        continue
                    self.run_task(tid, needs_partial=needs_partial)
                    progress = True
                    if self.once:
                        return 0
                    break

                if not progress:
                    self.propagate_dependencies_and_retries()
                    non_term = [tid for tid, st in self.state["tasks"].items() if st.get("status") not in TERMINAL]
                    if not non_term:
                        self.state["status"] = self._compute_terminal_runner_status()
                        self.save()
                        break

                    # Check if any task is waiting on a finite RETRY_WAIT timer or external GPU busy
                    retry_waits = [
                        st.get("next_retry_after_utc")
                        for st in self.state["tasks"].values()
                        if st.get("status") == "RETRY_WAIT" and st.get("next_retry_after_utc")
                    ]
                    any_gpu_waiting = any(
                        self.tasks[tid].get("requires_gpu")
                        and self._task_deps_satisfied(tid)[0]
                        and self.state["tasks"][tid].get("status") not in TERMINAL
                        and self.state["tasks"][tid].get("status") != "RETRY_WAIT"
                        for tid in non_term
                    )
                    if retry_waits:
                        earliest = min(datetime.fromisoformat(str(x).replace("Z", "+00:00")) for x in retry_waits)
                        wait_s = max(0.05, min(15.0, (earliest - utcnow_dt()).total_seconds()))
                        time.sleep(wait_s)
                        continue
                    if any_gpu_waiting and not self.skip_gpu_check and not self.dry_run:
                        time.sleep(15.0)
                        continue
                    # ZERO INFINITE IDLE LOOP: no task can ever make progress!
                    for tid in non_term:
                        st = self.state["tasks"][tid]
                        st["status"] = "BLOCKED_DEPENDENCY"
                        st["note"] = "no executable path remaining (unmet dependency or deadlock prevented)"
                    self.state["status"] = self._compute_terminal_runner_status()
                    self.save()
                    break

                if self.once:
                    break
            return 0 if self.state.get("status") in ("ALL_DONE", "PARTIAL_DONE", "STOPPED") else 1
        finally:
            self._stop = True
            try:
                self.write_heartbeat()
            except Exception:
                pass
            self._instance_lock.release()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--expected-source-sha", default=None)
    ap.add_argument("--expected-manifest-sha", default=None)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-gpu-check", action="store_true")
    ap.add_argument("--allow-mock", action="store_true")
    ap.add_argument("--heartbeat-interval", type=float, default=60.0)
    args = ap.parse_args(argv)
    runner = CleanRunner(
        queue_path=args.queue,
        state_path=args.state,
        root=args.root,
        once=args.once,
        dry_run=args.dry_run,
        skip_gpu_check=args.skip_gpu_check,
        allow_mock=args.allow_mock,
        expected_source_sha=args.expected_source_sha,
        expected_manifest_sha=args.expected_manifest_sha,
        heartbeat_interval_sec=args.heartbeat_interval,
    )
    def _sig(signum: int, frame: Any) -> None:
        runner._stop = True
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
