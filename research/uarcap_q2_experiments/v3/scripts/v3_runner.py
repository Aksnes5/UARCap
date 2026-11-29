#!/usr/bin/env python3
"""Unattended V3 zero-human task runner.

- Reads V3_ZERO_HUMAN_TASK_QUEUE.json.
- Runs ready tasks in priority order, one GPU task at a time.
- Resumes from V3_RUNNER_STATE.json; never starts a second copy of a task whose
  expected output is already being produced by an external PID.
- 60 s heartbeat, 30 min health snapshot, bounded retries, artifact verification.
- Survives SSH/agent disconnect when launched with setsid/nohup.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

V3_ROOT = Path("/home/bn/uarcap_q2_runtime/v3")
DEFAULT_QUEUE = V3_ROOT / "queue" / "V3_ZERO_HUMAN_TASK_QUEUE.json"
DEFAULT_STATE = V3_ROOT / "state" / "V3_RUNNER_STATE.json"
LOG_DIR = V3_ROOT / "logs"
STOP_FILE = V3_ROOT / "state" / "V3_STOP_REQUESTED"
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
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class Runner:
    def __init__(self, queue_path: Path, state_path: Path, once: bool = False):
        self.queue_path = queue_path
        self.state_path = state_path
        self.once = once
        self.queue = load_json(queue_path, {"tasks": []})
        self.state = load_json(state_path, {"schema": "uarcap_q2_v3.runner_state.v1", "tasks": {}, "created_utc": utcnow()})
        self.tasks = {t["id"]: t for t in self.queue.get("tasks", [])}
        for tid, t in self.tasks.items():
            self.state.setdefault("tasks", {}).setdefault(tid, {"status": t.get("status", "PENDING")})
        # Adopt an externally running task if its PID is alive.
        for tid, st in self.state["tasks"].items():
            if st.get("status") == "RUNNING" and st.get("pid") and not pid_alive(int(st["pid"])):
                st["status"] = "READY"
                st["note"] = "external process exited; will re-check artifacts"
        self._stop = False
        self._lock = threading.Lock()

    def save(self) -> None:
        with self._lock:
            self.state["updated_utc"] = utcnow()
            write_json(self.state_path, self.state)

    def heartbeat_loop(self) -> None:
        hb = {"schema": "uarcap_q2_v3.heartbeat.v1", "interval_sec": 60}
        while not self._stop:
            try:
                import subprocess as sp
                gpu = sp.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip()
            except Exception:
                gpu = "unavailable"
            counts: dict[str, int] = {}
            for st in self.state.get("tasks", {}).values():
                counts[st.get("status", "UNKNOWN")] = counts.get(st.get("status", "UNKNOWN"), 0) + 1
            hb.update({"updated_utc": utcnow(), "running": self.state.get("current_task"), "gpu": gpu, "task_counts": counts,
                       "stop_requested": STOP_FILE.exists(), "pid": os.getpid()})
            write_json(V3_ROOT / "state" / "V3_HEARTBEAT.json", hb)
            for _ in range(60):
                if self._stop:
                    break
                time.sleep(1)

    def health(self) -> None:
        try:
            import shutil
            du = shutil.disk_usage("/home/bn")
            gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip()
            entry = {"utc": utcnow(), "gpu": gpu, "disk_free_gb": round(du.free / 1e9, 1), "disk_used_pct": round(du.used / du.total * 100, 1)}
        except Exception as e:
            entry = {"utc": utcnow(), "error": str(e)}
        p = V3_ROOT / "state" / "V3_HEALTH.jsonl"
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def artifacts_ok(self, task: dict) -> bool:
        for rel in task.get("expected", []):
            p = Path(rel) if Path(rel).is_absolute() else V3_ROOT / rel
            if not p.exists() or p.stat().st_size == 0:
                return False
        return True

    def ready(self, tid: str) -> bool:
        t = self.tasks[tid]
        st = self.state["tasks"][tid]
        if st.get("status") in TERMINAL:
            return False
        # Dependencies must be satisfied before an existing artifact can be
        # accepted as the final artifact for this task.
        for dep in t.get("depends_on", []):
            if self.state["tasks"].get(dep, {}).get("status") != "COMPLETED":
                return False
        if self.artifacts_ok(t):
            st["status"] = "COMPLETED"
            st["finished_utc"] = utcnow()
            st["note"] = "expected artifacts already exist"
            self.save()
            return False
        if t.get("requires_gpu"):
            # Never start a second GPU job while another task or external process uses the GPU.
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
        st.update({"status": "RUNNING", "started_utc": utcnow(), "attempts": st.get("attempts", 0) + 1})
        self.state["current_task"] = tid
        self.save()
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOG_DIR / f"{tid}.log"
        timeout = int(t.get("timeout_sec", 0) or 0) or None
        with log_path.open("w", encoding="utf-8") as log:
            log.write(f"# {utcnow()} cwd={t['cwd']}\n# {t['cmd']}\n")
            log.flush()
            proc = subprocess.Popen(t["cmd"], shell=True, cwd=t["cwd"], stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
            st["pid"] = proc.pid
            self.save()
            t0 = time.time()
            while True:
                if STOP_FILE.exists():
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except Exception:
                        pass
                rc = proc.poll()
                if rc is not None:
                    break
                if timeout and time.time() - t0 > timeout:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except Exception:
                        pass
                    time.sleep(10)
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass
                    rc = "TIMEOUT"
                    break
                if self._stop:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except Exception:
                        pass
                    rc = "STOPPED"
                    break
                time.sleep(5)
        st["exit_code"] = rc
        st["elapsed_sec"] = round(time.time() - t0, 1)
        st["finished_utc"] = utcnow()
        if rc == 0 and self.artifacts_ok(t):
            st["status"] = "COMPLETED"
        else:
            st["status"] = "FAILED"
            st["note"] = f"exit={rc}; artifacts_ok={self.artifacts_ok(t)}"
        self.state["current_task"] = None
        self.save()

    def run(self) -> int:
        threading.Thread(target=self.heartbeat_loop, daemon=True).start()
        last_health = 0.0
        while not self._stop:
            if STOP_FILE.exists():
                self.state["stop_requested"] = True
                self.save()
                break
            if time.time() - last_health > 1800:
                self.health()
                last_health = time.time()
            progress = False
            for tid in sorted(self.tasks, key=lambda x: (self.tasks[x].get("priority", 999), x)):
                st = self.state["tasks"][tid]
                if st.get("status") == "RUNNING" and pid_alive(st.get("pid")):
                    continue
                if st.get("status") == "RUNNING" and not pid_alive(st.get("pid")):
                    if self.artifacts_ok(self.tasks[tid]):
                        st["status"] = "COMPLETED"
                        st["note"] = "external process finished; artifacts present"
                        self.save()
                    else:
                        st["status"] = "READY"
                        self.save()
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
                # Nothing ready: either waiting on a GPU job or a dependency.
                time.sleep(30)
            if self.once:
                break
        self._stop = True
        self.state["status"] = self.state.get("status") or "STOPPED"
        self.save()
        return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    ap.add_argument("--state", type=Path, default=DEFAULT_STATE)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args(argv)
    STOP_FILE.parent.mkdir(parents=True, exist_ok=True)
    runner = Runner(args.queue, args.state, once=args.once)

    def _sig(signum, frame):
        runner._stop = True
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
