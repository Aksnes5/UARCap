#!/usr/bin/env python3
"""One-shot coordinator: retry adapted CapST after bounded frame pilots.

The first CapST full attempt failed before engine initialization because the
systemd runner PATH/LD_LIBRARY_PATH did not expose libnvrtc-builtins.so.13.0.
The unit environment is now fixed.  This service waits for the four bounded
frame pilots to finish, stops the runner, reopens the adapted CapST task and the
final snapshot, then restarts the runner.  It never runs a GPU model itself.
"""
from __future__ import annotations
import json, os, subprocess, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

V = Path("/home/bn/uarcap_q2_runtime/v3")
STATE = V / "state/V3_RUNNER_STATE.json"
QUEUE = V / "queue/V3_ZERO_HUMAN_TASK_QUEUE.json"
OUT = V / "state/V3_CAPST_RETRY_AFTER_PILOTS.json"
LOG = V / "logs/v3_capst_retry_after_pilots.log"
SERVICE = "uarcap-v3-runner.service"
FRAMES = ["v3_frame32_qwen_pilot", "v3_frame64_qwen_pilot",
          "v3_frame32_videollama_pilot", "v3_frame64_videollama_pilot"]
TERMINAL = {"COMPLETED", "FAILED", "BLOCKED_EXTERNAL", "SKIPPED"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{now()} {msg}\n")


def jread(p: Path, d: Any) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return d


def jwrite(p: Path, obj: Any) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def sh(cmd: str, timeout: int = 60) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, shell=True, text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=timeout)
        return p.returncode, p.stdout.strip()
    except Exception as exc:
        return 1, f"ERROR:{exc}"


def main() -> int:
    deadline = time.time() + 4 * 3600
    log("START waiting for frame pilots")
    while time.time() < deadline:
        st = jread(STATE, {"tasks": {}})
        tasks = st.get("tasks", {})
        if all(tasks.get(f, {}).get("status") in TERMINAL for f in FRAMES):
            break
        time.sleep(60)
    else:
        jwrite(OUT, {"schema": "uarcap_q2_v3.capst_retry_after_pilots.v1", "utc": now(),
                     "status": "TIMEOUT_WAITING_PILOTS"})
        log("TIMEOUT waiting for pilots")
        return 1
    # Do not stop a live GPU child.
    for pat in ("[r]un_vidhalluc_mcq", "[c]apst_local_judge"):
        rc, out = sh(f"pgrep -f '{pat}' || true")
        if out:
            log(f"WAIT active GPU child {pat}: {out}")
            time.sleep(60)
    st = jread(STATE, {"tasks": {}})
    tasks = st.setdefault("tasks", {})
    if tasks.get("v3_capst_local_full", {}).get("status") == "COMPLETED":
        jwrite(OUT, {"schema": "uarcap_q2_v3.capst_retry_after_pilots.v1", "utc": now(),
                     "status": "NOOP_CAPST_ALREADY_COMPLETED"})
        log("NOOP capst already complete")
        return 0
    rc, out = sh(f"systemctl --user stop {SERVICE}")
    time.sleep(5)
    st = jread(STATE, {"tasks": {}})
    tasks = st.setdefault("tasks", {})
    tasks.setdefault("v3_capst_local_full", {})["status"] = "READY"
    tasks["v3_capst_local_full"]["note"] = "retry after NVRTC environment fix; adapted metric only"
    tasks["v3_capst_local_full"]["auto_retry_count"] = int(tasks["v3_capst_local_full"].get("auto_retry_count", 0) or 0) + 1
    tasks.setdefault("v3_final_snapshot", {})["status"] = "PENDING"
    tasks["v3_final_snapshot"]["note"] = "reopened after frame pilots and CapST retry"
    tasks.setdefault("v3_final_report", {})["status"] = "READY"
    tasks.setdefault("v3_final_paper", {})["status"] = "READY"
    st["current_task"] = None
    st["status"] = "RUNNING"
    st["updated_utc"] = now()
    jwrite(STATE, st)
    rc2, out2 = sh(f"systemctl --user start {SERVICE}")
    time.sleep(5)
    active = sh(f"systemctl --user is-active {SERVICE}")[1]
    jwrite(OUT, {"schema": "uarcap_q2_v3.capst_retry_after_pilots.v1", "utc": now(),
                 "status": "COMPLETED", "stop_rc": rc, "stop_out": out,
                 "start_rc": rc2, "start_out": out2, "runner_state": active,
                 "frame_statuses": {f: tasks.get(f, {}).get("status") for f in FRAMES}})
    log("COMPLETED reopened CapST and restarted runner")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
