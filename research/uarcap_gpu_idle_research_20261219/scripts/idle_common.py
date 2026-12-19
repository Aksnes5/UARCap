#!/usr/bin/env python3
"""Shared utilities for the user-approved 4h independent GPU idle-window research tasks.

Exploration only. Never touches formal Gate VBF-0 / Phase1 / Phase2 artifacts, never uses the
un-isolated 1.09M VideoUFO external pool or sealed test IDs >=7010, never modifies frozen protocols,
and always preempts itself if S4 final isolation passes or the formal GPU orchestrator starts.
"""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Mapping

# Offline server asset cache & no network downloads (EVCap BLIP2/EVA weights in local torch cache)
os.environ.setdefault("TORCH_HOME", "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/torch_cache")
os.environ.setdefault("HF_HOME", "/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/hf_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", os.environ.get("HF_HOME", ""))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/bn/videoufo_research/gpu_idle_research_20261219")
SCRIPTS = ROOT / "scripts"
REPORTS = ROOT / "reports"
CACHE = ROOT / "cache"
CKPT = ROOT / "checkpoints"
STATE_DIR = ROOT / "state"
LOGS = ROOT / "logs"
for _p in (REPORTS, CACHE, CKPT, STATE_DIR, LOGS):
    _p.mkdir(parents=True, exist_ok=True)

VBF_REPO = Path("/home/bn/videoufo_research/vbf_scale_workspace/repo")
VBF_PKG = VBF_REPO / "research" / "uarcap_open_research_vbf_scale_20261219"
SC_REPO = Path("/home/bn/videoufo_research/sc_vrr_backward_fix_workspace/repo")
SC_PKG = SC_REPO / "research" / "uarcap_sc_vrr_unified"
NG_PKG = SC_REPO / "research" / "uarcap_next_gen_pytorch"
V42_PKG = SC_REPO / "research" / "uarcap_v42_frozen_pilot"
SERVER_CFG_PATH = V42_PKG / "configs" / "server_asset_paths_from_handoff.json"
GPU_LOCK = Path("/home/bn/videoufo_research/gpu.lock")
WD_FORMAL = Path("/home/bn/videoufo_research/v42_frozen_pilot_runs/pdq_iso_01")
CPU_STATE = Path("/home/bn/videoufo_research/v42_hardening_runs/v42_exec_state.json")
GPU_STATE = Path("/home/bn/videoufo_research/gpu_unattended_20261218/GPU_ORCH_STATE.json")
AUTH_PATH = ROOT / "AUTH_GPU_IDLE_4H.json"
LEDGER_PATH = ROOT / "state" / "gpu_budget_ledger.json"
EXPLORATION_STATE = STATE_DIR / "idle_research_state.json"
HEARTBEAT = STATE_DIR / "heartbeat.json"
GATE_NAME = "gpu_idle_research_20261219_4h"
WALL_CAP_SEC = 14400.0

for _p in (VBF_PKG / "src", SC_PKG / "src", NG_PKG / "src", V42_PKG / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def now_epoch() -> float:
    return time.time()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def read_json(path: str | Path, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def atomic_write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
        f.write("\n")
    os.replace(tmp, p)


def append_jsonl(path: str | Path, rec: Mapping[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


_STOP = {"stop": False, "reason": None}


def request_stop(reason: str = "SIGTERM") -> None:
    _STOP["stop"] = True
    _STOP["reason"] = reason


def stop_requested() -> bool:
    return bool(_STOP["stop"])


def install_signal_handlers() -> None:
    def _h(signum, _frame):
        request_stop(f"signal:{signum}")

    for s in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(s, _h)
        except Exception:
            pass


def formal_preemption_check() -> tuple[bool, str | None]:
    """Preempt the exploratory task IMMEDIATELY if S4 final isolation passed or formal GPU stage started."""
    try:
        for name in ("receipt_pdq_isolation.json", "receipt_pdq_isolation_v2_1_pdqx.json"):
            p = WD_FORMAL / "receipts" / name
            if p.exists():
                rec = read_json(p, {}) or {}
                if rec.get("status") == "ISOLATION_VERIFIED" and rec.get("isolation_protocol") == "v2_1_pdqx":
                    return True, f"S4_FINAL_ISOLATION_VERIFIED:{name}"
        cs = read_json(CPU_STATE, {}) or {}
        cstat = str(cs.get("overall_status", ""))
        if cstat.startswith("ISOLATION_VERIFIED") or "ISOLATION_VERIFIED_AWAITING" in cstat:
            return True, f"CPU_STATE_ISOLATION_VERIFIED:{cstat}"
        st4 = (cs.get("stages") or {}).get("S4") or {}
        if str(st4.get("status", "")) == "PASS_ISOLATION_VERIFIED":
            return True, "CPU_S4_STAGE_PASS_ISOLATION_VERIFIED"
        gs = read_json(GPU_STATE, {}) or {}
        if not bool(gs.get("terminal", True)):
            gstage = str(gs.get("current_stage", ""))
            gstat = str(gs.get("overall_status", ""))
            wait_ok = (gstage == "WAIT_CPU_ISOLATION") and (
                "WAIT_S4_FINAL_ISOLATION" in gstat or "WAIT_CPU_ISOLATION" in gstat
            )
            if gstage and not wait_ok:
                return True, f"FORMAL_GPU_ORCHESTRATOR_ACTIVE:{gstage}/{gstat}"
            for k, v in (gs.get("stages") or {}).items():
                if isinstance(v, dict) and str(v.get("status", "")).startswith("RUNNING"):
                    return True, f"FORMAL_GPU_STAGE_RUNNING:{k}"
    except Exception as exc:
        return False, f"preemption_check_error:{type(exc).__name__}:{exc}"
    return False, None


def update_state(phase: str, status: str, **extra: Any) -> dict[str, Any]:
    st = read_json(EXPLORATION_STATE, {}) or {}
    st.setdefault("schema_version", "uarcap_gpu_idle_research_state_v1")
    st["updated_at_utc"] = utc()
    st["phase"] = phase
    st["status"] = status
    st.setdefault("phases", {})
    st["phases"][phase] = {
        "status": status,
        "updated_at_utc": st["updated_at_utc"],
        **{k: v for k, v in extra.items() if k in ("progress", "note", "report_path", "items_done", "items_total", "pid")},
    }
    st["pid"] = os.getpid()
    st["last_heartbeat_epoch"] = now_epoch()
    # preserve any extra phase-specific fields at top-level too
    for k in ("last_ledger_snapshot", "preempt_reason", "budget_stop_reason", "window_start_utc", "wall_cap_seconds"):
        if k in extra:
            st[k] = extra[k]
    atomic_write_json(EXPLORATION_STATE, st)
    atomic_write_json(
        HEARTBEAT,
        {
            "utc": utc(),
            "epoch": now_epoch(),
            "pid": os.getpid(),
            "phase": phase,
            "status": status,
            **{k: v for k, v in extra.items() if k in ("progress", "items_done", "items_total", "preempt_reason", "budget_stop_reason")},
        },
    )
    return st


def ensure_authorization_and_ledger() -> tuple[dict[str, Any], Any]:
    """Create the independent idle-window authorization once and load the persistent 4h ledger."""
    from uarcap_next_gen.gpu_ledger import (
        PersistentGPUBudgetLedger,
        create_gate_authorization_payload,
        load_and_verify_gpu_authorization,
    )

    if not AUTH_PATH.exists():
        payload = create_gate_authorization_payload(
            authorized_gate=GATE_NAME,
            max_wall_seconds=WALL_CAP_SEC,
            max_beam5_decodes=1200,
            max_u_idf_passes=1200,
            max_backward_steps=0,
            max_llm_backward_steps=0,
            max_retriever_backward_steps=4096,
            max_vram_gib=42.0,
            issued_by="user_approved_independent_gpu_idle_window_20261219",
            notes=(
                "Independent GPU idle-window exploration (train_512 / heldout_dev internal only; no external 1.09M pool; "
                "no sealed test IDs >=7010; not formal Gate VBF-0 / Phase1 / Phase2). Cumulative wall cap 4h=14400s; "
                "LLM backward strictly 0; VRAM <=42GiB; preempt immediately if S4 final isolation passes."
            ),
        )
        payload["approval_context"] = {
            "user_message_utc": utc(),
            "priority_tasks": [
                "VBF-Scale train-set limited exploration (VBF, VBF-Decode, terminator protection, utility)",
                "U-VBF vs U-SMI vs U-IDF generation utility prediction on legal train-internal candidates",
                "SC-VRR / lightweight retriever real GPU small-scale training, gradients, convergence, checkpoint resume",
                "Real generator inference efficiency & safe reusable cache verification",
            ],
            "independent_directory": str(ROOT),
            "independent_ledger": str(LEDGER_PATH),
            "formal_gpu_orchestrator_priority": True,
            "s4_pass_preempts_immediately": True,
        }
        atomic_write_json(AUTH_PATH, payload)
    auth = load_and_verify_gpu_authorization(AUTH_PATH, expected_gate=GATE_NAME)
    ledger = PersistentGPUBudgetLedger.from_authorization(LEDGER_PATH, auth)
    return auth, ledger


def vram_gib() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return round(float(torch.cuda.max_memory_allocated()) / (1024 ** 3), 4)
    except Exception:
        pass
    return 0.0


@contextlib.contextmanager
def gpu_lock_session(phase: str):
    from uarcap_next_gen.server_loaders import NonBlockingGPULock

    ok_preempt, why = formal_preemption_check()
    if ok_preempt:
        request_stop(why or "preempt_before_lock")
        raise RuntimeError(f"PREEMPTED_BEFORE_GPU_LOCK:{why}")
    lock = NonBlockingGPULock(GPU_LOCK, authorized=True)
    with lock:
        # Write our owner tag after acquiring (NonBlockingGPULock writes generic owner line; keep fd held)
        try:
            with open(GPU_LOCK, "a", encoding="utf-8") as f:
                f.write(f"idle_research_phase={phase} pid={os.getpid()} utc={utc()}\n")
        except Exception:
            pass
        update_state(phase, "RUNNING_GPU_LOCK_HELD", pid=os.getpid())
        try:
            yield
        finally:
            cur = (((read_json(EXPLORATION_STATE, {}) or {}).get("phases") or {}).get(phase) or {}).get("status")
            if cur not in ("COMPLETE", "PREEMPTED_FOR_FORMAL_GPU", "STOPPED_WALL_CAP_4H", "STOPPED", "BUDGET_STOP", "ERROR", "INCOMPLETE"):
                update_state(phase, "RELEASED_GPU_LOCK", pid=os.getpid())


def check_preempt_or_budget(ledger: Any, phase: str, stage: str = "step") -> bool:
    """Return True if execution should stop cleanly (preempt / budget / signal)."""
    if stop_requested():
        return True
    pre, why = formal_preemption_check()
    if pre:
        request_stop(why or "formal_preemption")
        update_state(phase, "PREEMPTING_FOR_FORMAL_GPU", preempt_reason=why)
        return True
    try:
        ledger.check_limits(stage, current_vram_gib=vram_gib())
    except RuntimeError as exc:
        if "BUDGET_STOP" in str(exc):
            update_state(phase, "BUDGET_STOP", budget_stop_reason=str(exc))
            return True
        raise
    return False
