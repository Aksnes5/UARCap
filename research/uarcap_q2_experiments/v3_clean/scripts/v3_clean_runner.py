#!/usr/bin/env python3
"""Unattended V3 Clean task runner (v3_clean, fixes BUG-006).

Fixes over legacy `v3/scripts/v3_runner.py`:
  1. Strictly isolates all state/logs/outputs under `--root` (`/home/bn/uarcap_q2_runtime/v3_clean`
     by default; NEVER writes into legacy `/home/bn/uarcap_q2_runtime/v3`).
  2. Maintains full `attempt_history` per task and enforces state/exit-code consistency:
       - NEVER emits `status == "COMPLETED"` alongside nonzero top-level `exit_code`.
       - When checking pre-existing expected artifacts, verifies that any JSON receipt among
         expected files does not report `FAILED`/`RUNNING`, and refuses to auto-complete if
         a previous failed attempt finished AFTER the artifact mtime.
       - Archives prior attempts cleanly into `attempt_history` before clearing stale fields.
  3. Supports `--dry-run` and `--skip-gpu-check` for deterministic Windows CPU E2E tests.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_ROOT = Path("/home/bn/uarcap_q2_runtime/v3_clean")
TERMINAL = {"COMPLETED", "FAILED", "BLOCKED_EXTERNAL", "SKIPPED"}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(p: Path, default: Any) -> Any:
    if not p.is_file():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def reconcile_task_state_on_artifacts(
    task_state: dict[str, Any],
    artifact_paths: list[Path],
    note: str = "verified preexisting artifacts",
) -> bool:
    """Reconcile task state when expected artifacts exist, preventing BUG-006 stale exit_code=1.

    Returns True iff artifacts are valid, newer than any failed attempt, and no receipt JSON
    indicates FAILED/RUNNING. Archives any prior attempt into `attempt_history` and clears
    stale top-level nonzero `exit_code` before setting `status = COMPLETED`.
    """
    if not artifact_paths:
        return False
    for p in artifact_paths:
        if not p.is_file() or p.stat().st_size == 0:
            return False
        if p.suffix.lower() == ".json":
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(obj, dict):
                    st_val = str(obj.get("status", "")).upper()
                    gs_val = str(obj.get("gate_status", "")).upper()
                    if st_val in ("RUNNING", "FAILED", "SMOKE_GATE_FAILED"):
                        return False
                    if gs_val == "FAIL":
                        return False
            except Exception:
                return False

    # Refuse to auto-complete if a previous failed attempt finished AFTER the artifact mtime!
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
    if task_state.get("exit_code") is not None or task_state.get("status") == "FAILED":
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
    task_state["completion_source"] = "VERIFIED_PREEXISTING_ARTIFACTS"
    task_state["finished_utc"] = utcnow()
    task_state["note"] = note
    return True


class CleanRunner:
    def __init__(
        self,
        queue_path: Path,
        state_path: Path,
        root: Path = DEFAULT_ROOT,
        once: bool = False,
        dry_run: bool = False,
        skip_gpu_check: bool = False,
    ):
        self.root = root
        self.log_dir = root / "logs"
        self.stop_file = root / "state" / "V3_CLEAN_STOP_REQUESTED"
        self.queue_path = queue_path
        self.state_path = state_path
        self.once = once
        self.dry_run = dry_run
        self.skip_gpu_check = skip_gpu_check
        self.queue = load_json(queue_path, {"tasks": []})
        self.state = load_json(
            state_path,
            {"schema": "uarcap_q2_v3_clean.runner_state.v1", "tasks": {}, "created_utc": utcnow()},
        )
        self.tasks = {t["id"]: t for t in self.queue.get("tasks", [])}
        for tid, t in self.tasks.items():
            self.state.setdefault("tasks", {}).setdefault(tid, {"status": t.get("status", "PENDING"), "attempt_history": []})
        for tid, st in self.state["tasks"].items():
            if st.get("status") == "RUNNING" and st.get("pid") and not pid_alive(int(st["pid"])):
                st["status"] = "READY"
                st["note"] = "external process exited; re-checking artifacts"
        self._stop = False
        self._lock = threading.Lock()

    def save(self) -> None:
        with self._lock:
            # Hard invariant check (prevents BUG-006 regression!)
            for tid, st in self.state.get("tasks", {}).items():
                if st.get("status") == "COMPLETED" and st.get("exit_code") not in (None, 0):
                    raise RuntimeError(f"RUNNER_STATE_INVARIANT_VIOLATION task={tid} status=COMPLETED with exit_code={st.get('exit_code')}")
            self.state["updated_utc"] = utcnow()
            write_json(self.state_path, self.state)

    def expected_paths(self, task: dict[str, Any]) -> list[Path]:
        return [Path(rel) if Path(rel).is_absolute() else (self.root / rel) for rel in task.get("expected", [])]

    def artifacts_ok(self, task: dict[str, Any]) -> bool:
        paths = self.expected_paths(task)
        if not paths:
            return False
        for p in paths:
            if not p.is_file() or p.stat().st_size == 0:
                return False
            if p.suffix.lower() == ".json":
                try:
                    obj = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(obj, dict):
                        if str(obj.get("status", "")).upper() in ("RUNNING", "FAILED", "SMOKE_GATE_FAILED"):
                            return False
                        if str(obj.get("gate_status", "")).upper() == "FAIL":
                            return False
                except Exception:
                    return False
        return True

    def ready(self, tid: str) -> bool:
        t = self.tasks[tid]
        st = self.state["tasks"][tid]
        if st.get("status") in TERMINAL:
            return False
        for dep in t.get("depends_on", []):
            if self.state["tasks"].get(dep, {}).get("status") != "COMPLETED":
                return False
        if reconcile_task_state_on_artifacts(st, self.expected_paths(t)):
            self.save()
            return False
        if t.get("requires_gpu") and not self.skip_gpu_check:
            for other, ost in self.state["tasks"].items():
                if other != tid and ost.get("status") == "RUNNING" and self.tasks.get(other, {}).get("requires_gpu"):
                    return False
            try:
                used = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
                ).strip().splitlines()[0]
                if int(used) > 5000:
                    return False
            except Exception:
                return False
        return True

    def run_task(self, tid: str) -> None:
        t = self.tasks[tid]
        st = self.state["tasks"][tid]
        attempt_no = int(st.get("attempts", 0)) + 1
        started = utcnow()
        st.update({"status": "RUNNING", "started_utc": started, "attempts": attempt_no, "exit_code": None})
        self.state["current_task"] = tid
        self.save()

        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{tid}.attempt{attempt_no}.log"
        t0 = time.time()

        if self.dry_run:
            log_path.write_text(f"# DRY_RUN {started} cwd={t['cwd']}\n# {t['cmd']}\n", encoding="utf-8")
            rc = 0
            ok = True
        else:
            timeout = int(t.get("timeout_sec", 0) or 0) or None
            with log_path.open("w", encoding="utf-8") as log:
                log.write(f"# {started} cwd={t['cwd']}\n# {t['cmd']}\n")
                log.flush()
                kwargs: dict[str, Any] = {
                    "shell": True,
                    "cwd": t["cwd"],
                    "stdout": log,
                    "stderr": subprocess.STDOUT,
                    "stdin": subprocess.DEVNULL,
                }
                if os.name != "nt":
                    kwargs["start_new_session"] = True
                proc = subprocess.Popen(t["cmd"], **kwargs)
                st["pid"] = proc.pid
                self.save()
                while True:
                    rc_poll = proc.poll()
                    if rc_poll is not None:
                        rc = rc_poll
                        break
                    if timeout and (time.time() - t0) > timeout:
                        proc.terminate()
                        rc = "TIMEOUT"
                        break
                    if self._stop or self.stop_file.exists():
                        proc.terminate()
                        rc = "STOPPED"
                        break
                    time.sleep(1)
            ok = (rc == 0) and self.artifacts_ok(t)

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
            "log": str(log_path),
        })
        st["attempt_history"] = history
        st["exit_code"] = rc
        st["elapsed_sec"] = elapsed
        st["finished_utc"] = finished
        if ok:
            st["status"] = "COMPLETED"
            st["completion_source"] = "DRY_RUN" if self.dry_run else "RUNNER_EXECUTION"
            st["note"] = "completed cleanly"
        else:
            st["status"] = "FAILED"
            st["note"] = f"exit={rc}; artifacts_ok={self.artifacts_ok(t)}"
        self.state["current_task"] = None
        self.save()

    def run(self) -> int:
        while not self._stop:
            if self.stop_file.exists():
                self.state["stop_requested"] = True
                self.save()
                break
            progress = False
            for tid in sorted(self.tasks, key=lambda x: (self.tasks[x].get("priority", 999), x)):
                if not self.ready(tid):
                    continue
                self.run_task(tid)
                progress = True
                if self.once:
                    return 0
                break
            if not progress:
                pending = [tid for tid, st in self.state["tasks"].items() if st.get("status") not in TERMINAL]
                if not pending:
                    self.state["status"] = "ALL_DONE"
                    self.save()
                    break
                if self.dry_run or self.once:
                    break
                time.sleep(15)
            if self.once:
                break
        self.save()
        return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-gpu-check", action="store_true")
    args = ap.parse_args(argv)
    runner = CleanRunner(
        queue_path=args.queue,
        state_path=args.state,
        root=args.root,
        once=args.once,
        dry_run=args.dry_run,
        skip_gpu_check=args.skip_gpu_check,
    )
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
