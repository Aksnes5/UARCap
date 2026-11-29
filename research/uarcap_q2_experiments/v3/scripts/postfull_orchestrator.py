#!/usr/bin/env python3
"""One-shot post-full coordinator for the V3 overnight chain.

Waits for the fixed Video-LLaMA full run, ensures the CPU evaluator artifact exists,
then stops the runner briefly, repairs the queue/state terminal bookkeeping, and
restarts the runner so the adapted-CapST supplement and final snapshot can execute.

It never runs a GPU model itself, never kills another user's GPU job, and writes a
receipt for every action.  Intended to run as a systemd user oneshot service.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

V = Path("/home/bn/uarcap_q2_runtime/v3")
RECEIPT = V / "outputs/videollama_optiontext_full/run_receipt.json"
PRED = V / "outputs/videollama_optiontext_full/predictions.jsonl"
EVAL = V / "outputs/videollama_optiontext_full/eval/V3_VIDHALLUC_INTERVENTION_RESULTS.json"
QUEUE = V / "queue/V3_ZERO_HUMAN_TASK_QUEUE.json"
STATE = V / "state/V3_RUNNER_STATE.json"
LOG = V / "logs/v3_postfull_orchestrator.log"
OUT = V / "state/V3_POST_FULL_ORCHESTRATION.json"
SERVICE = "uarcap-v3-runner.service"
PYTHON = "/home/bn/anaconda3/envs/videollama2/bin/python"
EVAL_SCRIPT = "/home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments/v3/scripts/eval_vidhalluc_intervention.py"
MANIFEST = str(V / "samples/V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl")
EXPECTED_ROWS = 11860


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{now()} {msg}\n")


def jread(p: Path, default: Any) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def jwrite(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def sh(cmd: list[str], timeout: int = 30) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        return p.returncode, p.stdout.strip()
    except Exception as exc:
        return 1, f"ERROR:{exc}"


def count_lines(p: Path) -> int:
    try:
        return sum(1 for x in p.read_text(encoding="utf-8").splitlines() if x.strip())
    except Exception:
        return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-hours", type=float, default=8.0)
    args = ap.parse_args()
    deadline = time.time() + args.wait_hours * 3600
    actions: list[dict] = []
    log("START waiting for fixed Video-LLaMA full receipt")
    while time.time() < deadline:
        rec = jread(RECEIPT, {})
        if rec.get("status") == "COMPLETED":
            break
        if RECEIPT.is_file() and rec.get("status") == "COMPLETED":
            break
        time.sleep(60)
    else:
        log("TIMEOUT waiting for full receipt")
        jwrite(OUT, {"schema": "uarcap_q2_v3.postfull_orchestration.v1", "utc": now(),
                     "status": "TIMEOUT_WAITING_FULL", "actions": actions})
        return 1
    # Allow fsync/process teardown to finish.
    time.sleep(20)
    rows = count_lines(PRED)
    rec = jread(RECEIPT, {})
    actions.append({"action": "full_receipt_observed", "status": rec.get("status"), "rows": rows,
                    "expected_rows": EXPECTED_ROWS, "n_error": rec.get("n_error"),
                    "n_parse_fail": rec.get("n_parse_fail")})
    log(f"FULL receipt completed rows={rows} errors={rec.get('n_error')}")
    if rows < EXPECTED_ROWS:
        actions.append({"action": "ABORT", "reason": "row_count_below_frozen_expected", "rows": rows,
                        "expected": EXPECTED_ROWS})
        jwrite(OUT, {"schema": "uarcap_q2_v3.postfull_orchestration.v1", "utc": now(),
                     "status": "ABORTED_INCOMPLETE_FULL", "actions": actions})
        return 1

    # Let the runner's own CPU evaluator finish first; only run a fallback if the
    # artifact is still absent after a bounded wait.
    eval_deadline = time.time() + 600
    while not EVAL.is_file() and time.time() < eval_deadline:
        time.sleep(20)
    if not EVAL.is_file():
        rc, out = sh([PYTHON, EVAL_SCRIPT, "--manifest", MANIFEST, "--predictions", str(PRED),
                      "--out-dir", str(PRED.parent / "eval")], timeout=1800)
        actions.append({"action": "run_eval_fallback", "rc": rc, "tail": out[-800:]})
        log(f"EVAL_FALLBACK rc={rc}")
    else:
        actions.append({"action": "eval_artifact_present"})
    if not EVAL.is_file():
        jwrite(OUT, {"schema": "uarcap_q2_v3.postfull_orchestration.v1", "utc": now(),
                     "status": "ABORTED_EVAL_MISSING", "actions": actions})
        return 1

    # Stop the runner only after the GPU job and evaluator are finished.
    rc, out = sh(["systemctl", "--user", "stop", SERVICE], timeout=60)
    actions.append({"action": "stop_runner", "rc": rc, "out": out})
    time.sleep(5)
    rc, active = sh(["systemctl", "--user", "is-active", SERVICE], timeout=15)
    actions.append({"action": "runner_state_after_stop", "rc": rc, "active": active})

    # Patch the queue: smoke completed -> adapted CapST full ready (after Video-LLaMA),
    # and reopen the final snapshot that was wrongly marked complete from stale artifacts.
    queue = jread(QUEUE, {"tasks": []})
    for t in queue.get("tasks", []):
        tid = t.get("id")
        if tid == "v3_videollama_optiontext_smoke":
            t["status"] = "COMPLETED"
            t["note"] = "fixed 100-item option-text pilot completed; 423/423 rows, 0 errors, 0 parse failures"
        elif tid == "v3_videollama_optiontext_full":
            t["status"] = "COMPLETED"
            t["note"] = f"fixed full run completed; {rows} rows written"
        elif tid == "v3_videollama_eval":
            t["status"] = "COMPLETED"
            t["note"] = "official-answer evaluator artifact exists"
        elif tid == "v3_capst_local_smoke":
            t["status"] = "COMPLETED"
            t["note"] = "adapted local CapST smoke completed; parse failures preserved and reported; NOT official CapST"
        elif tid == "v3_capst_local_full":
            t["status"] = "READY"
            t["priority"] = 65
            t["timeout_sec"] = 21600
            t["note"] = "adapted local CapST over all existing prediction rows; run after Video-LLaMA; NOT official CapST; 6h cap"
        elif tid == "v3_final_snapshot":
            t["status"] = "PENDING"
            t["priority"] = 70
            t["note"] = "reopened after full second-model result; final composer must read all real artifacts"
    # Bounded frame-count technical pilots.  These are explicitly NOT formal arms;
    # they test the requested 32/64 decode after the main runs, and preserve failures.
    extras = [
        {
            "id": "v3_frame32_qwen_pilot", "priority": 66, "requires_gpu": True, "status": "READY",
            "cwd": "/home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments/v3",
            "cmd": "env VLLM_USE_FLASHINFER_SAMPLER=0 /home/bn/frozen200_venv_20261108/bin/python /home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments/v3/scripts/run_vidhalluc_mcq_qwen.py --manifest /home/bn/uarcap_q2_runtime/v3/samples/V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl --out-dir /home/bn/uarcap_q2_runtime/v3/outputs/frame32_qwen_pilot --limit-items 50 --conditions A0,NEG --num-frames 32",
            "expected": ["outputs/frame32_qwen_pilot/predictions.jsonl", "outputs/frame32_qwen_pilot/run_receipt.json"],
            "depends_on": [], "gate": "TECHNICAL_PILOT_NOT_FORMAL", "timeout_sec": 1800,
            "note": "32-frame Qwen technical pilot, 50 fixed items, A0/NEG; not a formal frame-budget claim",
        },
        {
            "id": "v3_frame64_qwen_pilot", "priority": 67, "requires_gpu": True, "status": "READY",
            "cwd": "/home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments/v3",
            "cmd": "env VLLM_USE_FLASHINFER_SAMPLER=0 /home/bn/frozen200_venv_20261108/bin/python /home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments/v3/scripts/run_vidhalluc_mcq_qwen.py --manifest /home/bn/uarcap_q2_runtime/v3/samples/V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl --out-dir /home/bn/uarcap_q2_runtime/v3/outputs/frame64_qwen_pilot --limit-items 20 --conditions A0,NEG --num-frames 64",
            "expected": ["outputs/frame64_qwen_pilot/predictions.jsonl", "outputs/frame64_qwen_pilot/run_receipt.json"],
            "depends_on": [], "gate": "TECHNICAL_PILOT_NOT_FORMAL", "timeout_sec": 1800,
            "note": "64-frame Qwen technical pilot, 20 fixed items, A0/NEG; failure is preserved as evidence",
        },
        {
            "id": "v3_frame32_videollama_pilot", "priority": 68, "requires_gpu": True, "status": "READY",
            "cwd": "/home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments/v3",
            "cmd": "env PYTHONPATH=/home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments TORCH_HOME=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/torch_cache HUGGINGFACE_HUB_CACHE=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/hf_cache TRANSFORMERS_CACHE=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/venv/bin/python /home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments/v3/scripts/run_vidhalluc_mcq_videollama.py --manifest /home/bn/uarcap_q2_runtime/v3/samples/V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl --out-dir /home/bn/uarcap_q2_runtime/v3/outputs/frame32_videollama_pilot --limit 50 --conditions A0,NEG --num-frames 32",
            "expected": ["outputs/frame32_videollama_pilot/predictions.jsonl", "outputs/frame32_videollama_pilot/run_receipt.json"],
            "depends_on": [], "gate": "TECHNICAL_PILOT_NOT_FORMAL", "timeout_sec": 1800,
            "note": "32-frame Video-LLaMA technical pilot, 50 fixed items, A0/NEG; not formal",
        },
        {
            "id": "v3_frame64_videollama_pilot", "priority": 69, "requires_gpu": True, "status": "READY",
            "cwd": "/home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments/v3",
            "cmd": "env PYTHONPATH=/home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments TORCH_HOME=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/torch_cache HUGGINGFACE_HUB_CACHE=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/hf_cache TRANSFORMERS_CACHE=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/venv/bin/python /home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments/v3/scripts/run_vidhalluc_mcq_videollama.py --manifest /home/bn/uarcap_q2_runtime/v3/samples/V3_VIDHALLUC_INTERVENTION_MANIFEST.jsonl --out-dir /home/bn/uarcap_q2_runtime/v3/outputs/frame64_videollama_pilot --limit 20 --conditions A0,NEG --num-frames 64",
            "expected": ["outputs/frame64_videollama_pilot/predictions.jsonl", "outputs/frame64_videollama_pilot/run_receipt.json"],
            "depends_on": [], "gate": "TECHNICAL_PILOT_NOT_FORMAL", "timeout_sec": 1800,
            "note": "64-frame Video-LLaMA technical pilot, 20 fixed items, A0/NEG; failure preserved",
        },
    ]
    have = {t.get("id") for t in queue.setdefault("tasks", [])}
    for e in extras:
        if e["id"] in have:
            for t in queue["tasks"]:
                if t.get("id") == e["id"]:
                    t.update({k: v for k, v in e.items() if k != "status"})
                    t["status"] = "READY"
        else:
            queue["tasks"].append(e)
    report_task = {
        "id": "v3_final_report", "priority": 71, "requires_gpu": False, "status": "READY",
        "cwd": "/home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments/v3",
        "cmd": "/home/bn/anaconda3/envs/videollama2/bin/python /home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments/v3/scripts/compose_v3_final_report.py",
        "expected": ["protocol/V3_FINAL_REPORT.md", "protocol/V3_FINAL_REPORT.json"],
        "depends_on": [], "gate": "G6_CLAIMS_MAPPED", "timeout_sec": 600,
        "note": "final machine-evidence report from all persisted artifacts; no imputation",
    }
    if "v3_final_report" in have:
        for t in queue["tasks"]:
            if t.get("id") == "v3_final_report":
                t.update({k: v for k, v in report_task.items() if k != "status"})
                t["status"] = "READY"
    else:
        queue["tasks"].append(report_task)
    paper_task = {
        "id": "v3_final_paper", "priority": 72, "requires_gpu": False, "status": "READY",
        "cwd": "/home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments/v3",
        "cmd": "/home/bn/anaconda3/envs/videollama2/bin/python /home/bn/uarcap_q2_carebench/research/uarcap_q2_experiments/v3/scripts/compose_v3_paper.py",
        "expected": ["paper/V3_PAPER_FINAL.md", "paper/V3_PAPER_FINAL.json"],
        "depends_on": [], "gate": "G6_CLAIMS_MAPPED", "timeout_sec": 600,
        "note": "final paper generated from the authored draft plus real artifacts; missing results are stated",
    }
    if "v3_final_paper" in have:
        for t in queue["tasks"]:
            if t.get("id") == "v3_final_paper":
                t.update({k: v for k, v in paper_task.items() if k != "status"})
                t["status"] = "READY"
    else:
        queue["tasks"].append(paper_task)
    jwrite(QUEUE, queue)
    actions.append({"action": "queue_patched", "path": str(QUEUE), "extra_tasks": [e["id"] for e in extras]})

    state = jread(STATE, {"tasks": {}})
    tasks = state.setdefault("tasks", {})
    for tid, status, note in (
        ("v3_videollama_optiontext_smoke", "COMPLETED", "fixed option-text pilot; 423 rows"),
        ("v3_videollama_optiontext_full", "COMPLETED", f"full fixed run; {rows} rows"),
        ("v3_videollama_eval", "COMPLETED", "CPU evaluator completed"),
        ("v3_capst_local_smoke", "COMPLETED", "adapted smoke; parse failures preserved"),
        ("v3_capst_local_full", "READY", "awaiting runner; adapted metric only"),
        ("v3_final_snapshot", "PENDING", "reopened after second-model full run"),
        ("v3_frame32_qwen_pilot", "READY", "32-frame Qwen technical pilot; not formal"),
        ("v3_frame64_qwen_pilot", "READY", "64-frame Qwen technical pilot; not formal"),
        ("v3_frame32_videollama_pilot", "READY", "32-frame Video-LLaMA technical pilot; not formal"),
        ("v3_frame64_videollama_pilot", "READY", "64-frame Video-LLaMA technical pilot; not formal"),
        ("v3_final_report", "READY", "final machine-evidence report; not yet run"),
        ("v3_final_paper", "READY", "final paper; not yet run"),
    ):
        tasks.setdefault(tid, {})["status"] = status
        tasks[tid]["note"] = note
        tasks[tid].pop("finished_utc", None) if status != "COMPLETED" else None
    state["current_task"] = None
    state["status"] = "RUNNING"
    state["updated_utc"] = now()
    jwrite(STATE, state)
    actions.append({"action": "state_patched", "path": str(STATE)})

    rc, out = sh(["systemctl", "--user", "start", SERVICE], timeout=60)
    actions.append({"action": "start_runner", "rc": rc, "out": out})
    time.sleep(5)
    rc, active = sh(["systemctl", "--user", "is-active", SERVICE], timeout=15)
    actions.append({"action": "runner_state_after_start", "rc": rc, "active": active})
    jwrite(OUT, {"schema": "uarcap_q2_v3.postfull_orchestration.v1", "utc": now(),
                 "status": "COMPLETED", "rows": rows, "actions": actions})
    log("COMPLETED queue/state patched and runner restarted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
