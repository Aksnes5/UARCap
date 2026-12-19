#!/usr/bin/env python3
"""Independent patrol/watchdog for the approved 4h GPU idle-window research tasks.

- Quick check every 60s (daemon); full patrol every 30min (cron + daemon).
- Immediately preempts exploration if S4 final isolation passes or formal GPU orchestrator starts.
- Restarts dead non-terminal exploration phases (max 3 consecutive auto-fixes per same fault).
- Pushes stage results/repairs to GitHub via push_results.py.
- Engineering auto-repair only; never changes scientific thresholds/budgets/scales; never resets 4h wall ledger.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import idle_common as C  # noqa: E402

PY = "/home/bn/uarcap_v3_runtime/venv_preflight/bin/python"
ROOT = C.ROOT
PATROL_STATE = C.STATE_DIR / "idle_patrol_state.json"
LOG = C.LOGS / "idle_patrol.log"
MAX_FIX = 3
QUICK_SEC = 60
FULL_SEC = 1800


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_event(event: str, detail=None, level: str = "INFO"):
    rec = {"utc": utc(), "epoch": time.time(), "level": level, "event": event, "detail": detail or {}}
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if level in ("WARN", "ERROR", "FIX", "ALERT"):
        print(json.dumps(rec, ensure_ascii=False), flush=True)


def find_procs(script_name: str) -> list[int]:
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            c = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "ignore").strip()
        except Exception:
            continue
        if not c or script_name not in c:
            continue
        if "/bin/bash -c" in c or "idle_patrol.py" in c or "push_results.py" in c:
            continue
        out.append(int(d.name))
    return sorted(set(out))


def launch_env():
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["LD_LIBRARY_PATH"] = "/home/bn/uarcap_v3_runtime/nvidia_580_178_libs:" + env.get("LD_LIBRARY_PATH", "")
    env["TORCH_HOME"] = "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/torch_cache"
    env["HF_HOME"] = "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/hf_cache"
    env["TRANSFORMERS_CACHE"] = env["HF_HOME"]
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["V5_VICUNA_TOKENIZER_DIR"] = "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/models/vicuna-7b-v1.3"
    env["PATH"] = "/home/bn/uarcap_v42_tools/bin:" + env.get("PATH", "")
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["NUMEXPR_NUM_THREADS"] = "2"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def launch_phase(phase: str) -> int:
    if phase == "vbf":
        script = SCRIPTS_DIR / "phase_vbf.py"
        args = ["--device", "cuda:0", "--tasks", "probe,utility,efficiency"]
        logf = C.LOGS / "phase_vbf.log"
    elif phase == "scvrr":
        script = SCRIPTS_DIR / "phase_scvrr.py"
        args = ["--device", "cuda:0"]
        logf = C.LOGS / "phase_scvrr.log"
    else:
        raise ValueError(phase)
    cmd = ["nice", "-n", "10", "ionice", "-c", "3", PY, str(script)] + args
    lf = open(logf, "a", encoding="utf-8")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=launch_env())
    (C.STATE_DIR / f"phase_{phase}.pid").write_text(str(p.pid))
    log_event("phase_launched", {"phase": phase, "pid": p.pid, "cmd": cmd}, level="FIX")
    return p.pid


def push_results(reason: str):
    try:
        r = subprocess.run([PY, str(SCRIPTS_DIR / "push_results.py"), reason], capture_output=True, text=True, timeout=180)
        log_event("push_results", {"reason": reason, "rc": r.returncode, "stdout_tail": (r.stdout or "")[-600:], "stderr_tail": (r.stderr or "")[-300:]})
        return r.returncode == 0
    except Exception as exc:
        log_event("push_results_error", {"reason": reason, "error": f"{type(exc).__name__}:{exc}"}, level="WARN")
        return False


def gpu_util_mem() -> dict:
    try:
        env = launch_env()
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            env=env, capture_output=True, text=True, timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [x.strip() for x in r.stdout.strip().split(",")]
            return {"util_pct": float(parts[0]), "mem_used_mb": float(parts[1])}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}:{exc}"}
    return {}


def kill_phase_procs(reason: str, graceful_sec: int = 20):
    killed = []
    for script in ("phase_vbf.py", "phase_vbf_xmodal.py", "phase_scvrr.py"):
        for pid in find_procs(script):
            try:
                pgid = os.getpgid(pid)
            except Exception:
                pgid = None
            try:
                if pgid:
                    os.killpg(pgid, signal.SIGTERM)
                else:
                    os.kill(pid, signal.SIGTERM)
                killed.append({"pid": pid, "script": script, "signal": "SIGTERM", "reason": reason})
            except Exception as exc:
                killed.append({"pid": pid, "script": script, "error": str(exc), "reason": reason})
    deadline = time.time() + graceful_sec
    while time.time() < deadline:
        if not find_procs("phase_vbf.py") and not find_procs("phase_vbf_xmodal.py") and not find_procs("phase_scvrr.py"):
            break
        time.sleep(1)
    for script in ("phase_vbf.py", "phase_vbf_xmodal.py", "phase_scvrr.py"):
        for pid in find_procs(script):
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
                killed.append({"pid": pid, "script": script, "signal": "SIGKILL", "reason": reason})
            except Exception:
                try:
                    os.kill(pid, signal.SIGKILL)
                    killed.append({"pid": pid, "script": script, "signal": "SIGKILL", "reason": reason})
                except Exception:
                    pass
    time.sleep(2)
    return killed


def check_and_repair(full: bool = False):
    s = C.read_json(PATROL_STATE, {}) or {}
    counts = s.setdefault("consecutive_fixes", {})
    now = time.time()
    ledger = C.read_json(C.LEDGER_PATH, {}) or {}
    elapsed = 0.0
    try:
        elapsed = max(0.0, now - float(ledger.get("clock_started_epoch", now)))
    except Exception:
        pass
    anomalies = []
    actions = []
    preempt, why = C.formal_preemption_check()
    state = C.read_json(C.EXPLORATION_STATE, {}) or {}
    phases = state.get("phases", {}) or {}
    pv_status = str((phases.get("vbf_scale_trainset") or {}).get("status", ""))
    ps_status = str((phases.get("scvrr_real_gpu_training") or {}).get("status", ""))
    px_status = str((phases.get("vbf_scale_trainset_xmodal") or {}).get("status", ""))
    all_done = (pv_status == "COMPLETE" and ps_status == "COMPLETE" and px_status in ("COMPLETE", ""))
    running_vbf = find_procs("phase_vbf.py")
    running_scvrr = find_procs("phase_scvrr.py")

    if preempt and all_done:
        log_event("formal_gpu_priority_observed_after_all_exploration_complete", {"reason": why, "gpu_lock_free": True})
        return
    if preempt:
        anomalies.append({"type": "FORMAL_GPU_PRIORITY_PREEMPT", "reason": why})
        if running_vbf or running_scvrr:
            killed = kill_phase_procs(why or "formal_preemption")
            actions.append({"action": "preempt_kill", "killed": killed})
        # mark active phases preempted (do not overwrite COMPLETE)
        st = C.read_json(C.EXPLORATION_STATE, {}) or {}
        st.setdefault("phases", {})
        if st["phases"].get("vbf_scale_trainset", {}).get("status") not in ("COMPLETE",):
            st["phases"].setdefault("vbf_scale_trainset", {})["status"] = "PREEMPTED_FOR_FORMAL_GPU"
        if st["phases"].get("scvrr_real_gpu_training", {}).get("status") not in ("COMPLETE",):
            st["phases"].setdefault("scvrr_real_gpu_training", {})["status"] = "PREEMPTED_FOR_FORMAL_GPU"
        st["status"] = "PREEMPTED_FOR_FORMAL_GPU"
        st["preempt_reason"] = why
        st["updated_at_utc"] = utc()
        C.atomic_write_json(C.EXPLORATION_STATE, st)
        # verify gpu lock released
        lock_free = True
        try:
            ino = os.stat(C.GPU_LOCK).st_ino
            lock_free = not any(str(ino) in l for l in open("/proc/locks"))
        except Exception:
            pass
        actions.append({"action": "gpu_lock_check", "free": lock_free})
        push_results("preempted_for_formal_gpu")
        log_event("patrol_complete", {"full": full, "preempted": True, "reason": why, "actions": actions, "gpu_lock_free": lock_free}, level="WARN")
        s["updated_at_utc"] = utc()
        C.atomic_write_json(PATROL_STATE, s)
        return
    if elapsed >= C.WALL_CAP_SEC or "BUDGET_STOP" in str(state.get("status", "")):
        if all_done:
            log_event("wall_cap_reached_after_all_exploration_complete", {"elapsed_wall_sec": round(elapsed, 2)})
            C.atomic_write_json(PATROL_STATE, s)
            return
        if running_vbf or running_scvrr:
            killed = kill_phase_procs("wall_cap_4h_reached")
            actions.append({"action": "budget_stop_kill", "killed": killed})
        st = C.read_json(C.EXPLORATION_STATE, {}) or {}
        st["status"] = "STOPPED_WALL_CAP_4H"
        st["updated_at_utc"] = utc()
        C.atomic_write_json(C.EXPLORATION_STATE, st)
        if full:
            push_results("wall_cap_4h_stopped")
        log_event("patrol_complete", {"full": full, "elapsed_wall_sec": round(elapsed, 2), "stopped": "WALL_CAP_4H", "actions": actions}, level="WARN")
        C.atomic_write_json(PATROL_STATE, s)
        return

    # Normal auto-chain / repair
    gpu = gpu_util_mem()
    desired = None
    if pv_status == "COMPLETE" and ps_status not in ("COMPLETE", "PREEMPTED_FOR_FORMAL_GPU", "STOPPED_WALL_CAP_4H"):
        if not running_scvrr:
            desired = "scvrr"
    elif pv_status not in ("COMPLETE", "PREEMPTED_FOR_FORMAL_GPU", "STOPPED_WALL_CAP_4H"):
        if not running_vbf:
            desired = "vbf"
    if desired:
        fault = f"phase_dead:{desired}"
        c = int(counts.get(fault, 0))
        if c >= MAX_FIX:
            anomalies.append({"type": "AUTO_FIX_LIMIT_REACHED", "fault": fault, "attempts": c})
            log_event("auto_fix_limit_reached", {"fault": fault, "attempts": c}, level="ALERT")
        else:
            counts[fault] = c + 1
            if desired == "vbf":
                C.update_state("vbf_scale_trainset", "RESTARTING_AFTER_ENGINEERING_FAULT", note=f"auto-restart attempt {c+1} by idle_patrol")
            else:
                C.update_state("scvrr_real_gpu_training", "RESTARTING_AFTER_ENGINEERING_FAULT", note=f"auto-restart attempt {c+1} by idle_patrol")
            pid = launch_phase(desired)
            actions.append({"action": "restart_phase", "phase": desired, "pid": pid, "attempt": c + 1, "fault": fault})
            log_event("auto_fix_attempt", {"fault": fault, "attempt": c + 1, "pid": pid, "gpu": gpu}, level="FIX")
            push_results(f"auto_repaired_{fault}_attempt{c+1}")
    else:
        # healthy for current phases: clear dead phase fix counters
        for k in list(counts):
            if k.startswith("phase_dead:"):
                counts.pop(k, None)

    # heartbeat staleness for alive phase
    hb = C.read_json(C.HEARTBEAT, {}) or {}
    hb_age = None
    try:
        hb_age = round(now - float(hb.get("last_heartbeat_epoch", hb.get("epoch", now))), 1)
    except Exception:
        pass
    if (running_vbf or running_scvrr) and hb_age is not None and hb_age > 900 and float(gpu.get("util_pct", 0.0) or 0.0) < 1.0:
        anomalies.append({"type": "POSSIBLE_STALE_HEARTBEAT", "hb_age_sec": hb_age, "gpu": gpu})
        active = "vbf" if running_vbf else "scvrr"
        fault = f"phase_stale:{active}"
        c = int(counts.get(fault, 0))
        if c < MAX_FIX:
            counts[fault] = c + 1
            killed = kill_phase_procs(f"stale_heartbeat:{hb_age}s")
            pid = launch_phase(active)
            actions.append({"action": "stale_heartbeat_restart", "phase": active, "killed": killed, "pid": pid, "attempt": c + 1})
            log_event("auto_fix_attempt", {"fault": fault, "attempt": c + 1, "hb_age": hb_age, "pid": pid}, level="FIX")
            push_results(f"auto_repaired_{fault}_attempt{c+1}")
        else:
            log_event("auto_fix_limit_reached", {"fault": fault, "attempts": c}, level="ALERT")
    else:
        for k in list(counts):
            if k.startswith("phase_stale:"):
                counts.pop(k, None)

    # stage transitions push
    stage_sig = f"vbf={pv_status}|scvrr={ps_status}|running_vbf={bool(running_vbf)}|running_scvrr={bool(running_scvrr)}"
    changed = bool(s.get("last_stage_sig") and s.get("last_stage_sig") != stage_sig)
    if s.get("last_stage_sig") is None:
        s["last_stage_sig"] = stage_sig
    elif changed:
        s["last_stage_sig"] = stage_sig
        actions.append({"action": "stage_transition_push", "sig": stage_sig})
        log_event("stage_transition_observed", {"previous": s.get("last_stage_sig"), "current": stage_sig})
        push_results(f"stage_transition_{pv_status}_{ps_status}")
    if full:
        push_results("30min_patrol")
    patrol = {
        "utc": utc(),
        "full": full,
        "elapsed_wall_sec": round(elapsed, 2),
        "phases": {"vbf": pv_status, "scvrr": ps_status},
        "procs": {"vbf": running_vbf, "scvrr": running_scvrr},
        "gpu": gpu,
        "heartbeat_age_sec": hb_age,
        "anomalies": anomalies,
        "actions": actions,
        "consecutive_fixes": counts,
        "ledger_counts": ledger.get("counts"),
        "ledger_peak_vram_gib": ledger.get("peak_cuda_vram_gib"),
    }
    if full:
        C.atomic_write_json(C.STATE_DIR / f"patrol_{utc().replace(':','').replace('-','')}.json", patrol)
        C.atomic_write_json(C.STATE_DIR / "latest_patrol.json", patrol)
    s["last_patrol_utc"] = utc()
    s["last_patrol_epoch"] = now
    s["updated_at_utc"] = utc()
    C.atomic_write_json(PATROL_STATE, s)
    log_event("patrol_complete", {"full": full, "phases": {"vbf": pv_status, "scvrr": ps_status}, "procs": {"vbf": len(running_vbf), "scvrr": len(running_scvrr)}, "gpu": gpu, "hb_age": hb_age, "anomalies": len(anomalies), "actions": len(actions), "elapsed": round(elapsed, 1)})


def once():
    lockf = open(C.STATE_DIR / "patrol.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    try:
        check_and_repair(full=True)
    finally:
        fcntl.flock(lockf, fcntl.LOCK_UN)
        lockf.close()


def ensure_daemon():
    pidf = C.STATE_DIR / "idle_patrol_daemon.pid"
    alive = False
    if pidf.exists():
        try:
            pid = int(pidf.read_text().strip())
            c = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "ignore")
            alive = "idle_patrol.py" in c and "--daemon" in c
        except Exception:
            alive = False
    if not alive:
        subprocess.Popen(
            ["/usr/bin/python3", str(SCRIPTS_DIR / "idle_patrol.py"), "--daemon"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, start_new_session=True,
        )
        log_event("daemon_respawned", {})


def daemon_loop():
    pidf = C.STATE_DIR / "idle_patrol_daemon.pid"
    if pidf.exists():
        try:
            old = int(pidf.read_text().strip())
            c = Path(f"/proc/{old}/cmdline").read_bytes().decode("utf-8", "ignore")
            if old != os.getpid() and "idle_patrol.py" in c and "--daemon" in c:
                return
        except Exception:
            pass
    pidf.write_text(str(os.getpid()))
    log_event("daemon_start", {"pid": os.getpid(), "quick_sec": QUICK_SEC, "full_sec": FULL_SEC})
    last_full = 0.0
    while True:
        try:
            now = time.time()
            if now - last_full >= FULL_SEC:
                # quick check but full flag for patrol artifacts/push
                lockf = open(C.STATE_DIR / "patrol.lock", "w")
                try:
                    fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    check_and_repair(full=True)
                except BlockingIOError:
                    pass
                finally:
                    try:
                        fcntl.flock(lockf, fcntl.LOCK_UN)
                    except Exception:
                        pass
                    lockf.close()
                last_full = now
            else:
                check_and_repair(full=False)
        except Exception as exc:
            log_event("daemon_loop_error", {"error": f"{type(exc).__name__}:{exc}"}, level="ERROR")
        time.sleep(QUICK_SEC)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--daemon", action="store_true")
    ap.add_argument("--ensure-daemon", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.ensure_daemon:
        ensure_daemon()
    elif a.daemon:
        daemon_loop()
    elif a.once:
        once()
    elif a.status:
        print(json.dumps({"state": C.read_json(C.EXPLORATION_STATE, {}), "patrol": C.read_json(PATROL_STATE, {})}, ensure_ascii=False, indent=2))
    else:
        once()
