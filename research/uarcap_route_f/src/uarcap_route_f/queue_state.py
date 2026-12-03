"""Persistent append-only task queue, deduplication, and atomic resume state for Route F."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .evidence_builder import BUDGETS, CUE_CONDITIONS
from .io_utils import (
    append_jsonl_fsync,
    atomic_write_json,
    read_json,
    read_jsonl,
    sha256_file,
    utcnow,
)

TERMINAL_STATUSES = {
    "COMPLETED",
    "FAILED_TECHNICAL_GATE",
    "FAILED_SCIENTIFIC_GATE",
    "BLOCKED_EXTERNAL",
    "FAILED_EXHAUSTED_RETRIES",
}


def task_key(item_id: str, budget: str, cue_condition: str) -> str:
    return f"{item_id}|{budget}|{cue_condition}"


def output_key(item_id: str, protocol: str, budget: str, cue_condition: str) -> str:
    return f"{item_id}|{protocol}|{budget}|{cue_condition}"


def build_expected_task_keys(
    manifest_items: list[dict[str, Any]],
    budgets: tuple[str, ...] = BUDGETS,
    cue_conditions: tuple[str, ...] = CUE_CONDITIONS,
) -> list[tuple[dict[str, Any], str, str]]:
    """Deterministic item-ordered task list grouped by clip for single-pass visual encoding."""
    ordered = sorted(manifest_items, key=lambda x: (int(x.get("split_index", 0)), str(x["item_id"])))
    tasks: list[tuple[dict[str, Any], str, str]] = []
    for it in ordered:
        for b in budgets:
            for c in cue_conditions:
                tasks.append((it, b, c))
    return tasks


def load_completed_keys(run_dir: Path) -> dict[str, set[str]]:
    """Inspect append-only JSONL files and return completed (ok=True) key sets."""
    cap_rows = read_jsonl(run_dir / "predictions_caption.jsonl")
    mcq_rows = read_jsonl(run_dir / "predictions_mcq.jsonl")
    trace_rows = read_jsonl(run_dir / "shared_input_traces.jsonl")

    cap_ok = {
        task_key(str(r["item_id"]), str(r["budget"]), str(r["cue_condition"]))
        for r in cap_rows
        if r.get("ok") is True
    }
    mcq_ok = {
        task_key(str(r["item_id"]), str(r["budget"]), str(r["cue_condition"]))
        for r in mcq_rows
        if r.get("ok") is True
    }
    trace_ok = {
        task_key(str(r["item_id"]), str(r["budget"]), str(r["cue_condition"]))
        for r in trace_rows
        if r.get("ok") is True
    }
    # A (item, budget, cue) pair is completed ONLY when BOTH protocols and its shared trace succeeded!
    both_ok = cap_ok & mcq_ok & trace_ok
    return {
        "caption_ok": cap_ok,
        "mcq_ok": mcq_ok,
        "trace_ok": trace_ok,
        "completed_pairs": both_ok,
    }


def deduplicate_jsonl_records(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Keep the first valid (`ok=True`) row per canonical output key; fall back to latest error row if none ok."""
    ok_by_key: dict[str, dict[str, Any]] = {}
    err_by_key: dict[str, dict[str, Any]] = {}
    dup_count = 0
    for r in rows:
        k = output_key(str(r["item_id"]), str(r["protocol"]), str(r["budget"]), str(r["cue_condition"]))
        if r.get("ok") is True:
            if k in ok_by_key:
                dup_count += 1
            else:
                ok_by_key[k] = r
        else:
            if k in err_by_key:
                dup_count += 1
            err_by_key[k] = r

    merged: list[dict[str, Any]] = []
    seen = set(ok_by_key.keys()) | set(err_by_key.keys())
    for k in sorted(seen):
        merged.append(ok_by_key[k] if k in ok_by_key else err_by_key[k])
    return merged, dup_count


class RunStateManager:
    """Atomic state tracker and append-only prediction writer for Route F runs."""

    def __init__(
        self,
        run_dir: Path,
        run_mode: str,
        backend_mode: str,
        manifest_path: Path,
        source_git_sha: str,
        total_pairs: int,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.run_dir / "runtime_state.json"
        self.caption_path = self.run_dir / "predictions_caption.jsonl"
        self.mcq_path = self.run_dir / "predictions_mcq.jsonl"
        self.trace_path = self.run_dir / "shared_input_traces.jsonl"
        self.lock_path = self.run_dir / "runner.lock"

        existing = read_json(self.state_path) if self.state_path.is_file() else {}
        retries_prev = int(existing.get("retry_count", 0)) if isinstance(existing, dict) else 0
        self.state: dict[str, Any] = {
            "schema": "uarcap_route_f.runtime_state.v1",
            "run_mode": run_mode,
            "backend_mode": backend_mode,
            "status": "RUNNING",
            "pid": os.getpid(),
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
            "source_git_sha": source_git_sha,
            "started_utc": existing.get("started_utc") or utcnow(),
            "updated_utc": utcnow(),
            "heartbeat_utc": utcnow(),
            "total_pairs": total_pairs,
            "completed_pairs": 0,
            "error_pairs": 0,
            "peak_vram_mib": int(existing.get("peak_vram_mib", 0)),
            "elapsed_sec": float(existing.get("elapsed_sec", 0.0)),
            "retry_count": retries_prev,
            "last_exit_code": None,
            "last_error": None,
            "blocking_evidence": None,
        }
        self.flush_state()

    def flush_state(self) -> None:
        self.state["updated_utc"] = utcnow()
        self.state["heartbeat_utc"] = utcnow()
        atomic_write_json(self.state_path, self.state)

    def write_pair_result(
        self,
        caption_row: dict[str, Any],
        mcq_row: dict[str, Any],
        trace_row: dict[str, Any],
    ) -> None:
        """Append caption, mcq, and shared-input trace rows with fsync (never overwrite)."""
        append_jsonl_fsync(self.caption_path, caption_row)
        append_jsonl_fsync(self.mcq_path, mcq_row)
        append_jsonl_fsync(self.trace_path, trace_row)

    def update_progress(
        self,
        completed_pairs: int,
        error_pairs: int,
        peak_vram_mib: int,
        elapsed_sec: float,
    ) -> None:
        self.state["completed_pairs"] = int(completed_pairs)
        self.state["error_pairs"] = int(error_pairs)
        self.state["peak_vram_mib"] = max(int(self.state.get("peak_vram_mib", 0)), int(peak_vram_mib))
        self.state["elapsed_sec"] = round(float(elapsed_sec), 2)
        self.flush_state()

    def mark_terminal(
        self,
        status: str,
        exit_code: int,
        last_error: str | None = None,
        blocking_evidence: dict[str, Any] | None = None,
    ) -> None:
        self.state["status"] = status
        self.state["finished_utc"] = utcnow()
        self.state["last_exit_code"] = int(exit_code)
        self.state["last_error"] = last_error
        if blocking_evidence is not None:
            self.state["blocking_evidence"] = blocking_evidence
        self.flush_state()
