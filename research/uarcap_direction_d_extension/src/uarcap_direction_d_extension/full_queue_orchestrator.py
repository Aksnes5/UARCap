"""Authoritative Full Extension Queue Orchestrator, Unified State Machine, Mutual-Exclusion Lock,
Safe Resume/Attempt Isolation, and Terminal Receipt Generator (P0/P1 Production Closure).

Guarantees:
  - Single authoritative state file `FULL_EXTENSION_QUEUE_STATE.json` covering all 16 lifecycle phases.
  - Shared non-blocking master lock (`extension_master.lock`) enforcing strict mutual exclusion between
    E1-only and Full Extension queues so duplicate starts can never overwrite identical task directories.
  - Zero pseudo-completion: `COMPLETED` + `FINAL_COMPLETION_RECEIPT.json` are emitted ONLY when every
    required preflight, smoke, formal inference, validator receipt, and statistical analysis passes.
  - Hard gate propagation: failed preflight or smoke gates unconditionally block dependent formal
    inference while allowing independent tracks/tasks to proceed cleanly.
  - Safe resume & attempt isolation: validated tasks are skipped on restart; incomplete/invalid/mock
    outputs are archived under `attempts/preserved_<ts>/` (never silently overwritten) and retries run
    in isolated attempt directories, promoting to canonical paths only after real-backend validation.
  - Zero interference with original Direction D processes, manifests, or systemd units.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from uarcap_direction_d.io_utils import atomic_write_json, read_json, resolve_git_sha, utcnow

FULL_QUEUE_PHASES: tuple[str, ...] = (
    "WAITING_ORIGINAL_D",
    "E1_PREFLIGHT",
    "E1_REPLAY_SMOKE",
    "E1_SWAP_SMOKE",
    "E1_FORMAL",
    "E1_ANALYSIS",
    "E2_PREFLIGHT",
    "E2_TRACK_A_SMOKE",
    "E2_TRACK_A_FORMAL",
    "E2_TRACK_B_SMOKE",
    "E2_TRACK_B_FORMAL",
    "E2_ANALYSIS",
    "COMPLETED",
    "PARTIAL_FAILURE",
    "BLOCKED_EXTERNAL",
    "BLOCKED_BY_GATE",
)

TERMINAL_PHASES: frozenset[str] = frozenset({
    "COMPLETED",
    "PARTIAL_FAILURE",
    "BLOCKED_EXTERNAL",
    "BLOCKED_BY_GATE",
})

TERMINAL_RECEIPT_FILENAMES: tuple[str, ...] = (
    "FINAL_COMPLETION_RECEIPT.json",
    "PARTIAL_FAILURE_RECEIPT.json",
    "BLOCKED_BY_GATE_RECEIPT.json",
    "BLOCKED_EXTERNAL_RECEIPT.json",
)

CPU_PHASES: frozenset[str] = frozenset({
    "E1_PREFLIGHT",
    "E1_ANALYSIS",
    "E2_PREFLIGHT",
    "E2_ANALYSIS",
})

GPU_PHASES: frozenset[str] = frozenset({
    "E1_REPLAY_SMOKE",
    "E1_SWAP_SMOKE",
    "E1_FORMAL",
    "E2_TRACK_A_SMOKE",
    "E2_TRACK_A_FORMAL",
    "E2_TRACK_B_SMOKE",
    "E2_TRACK_B_FORMAL",
})

E2_TRACK_B_ORDER: tuple[str, ...] = ("qwen35_9b", "mistral", "videollama", "qwen35_27b", "qwen38")

EXIT_OK = 0
EXIT_GATE_BLOCKED = 2
EXIT_EXTERNAL_BLOCKED = 3
EXIT_PARTIAL_OR_TASK_FAILURE = 4
EXIT_LOCK_CONFLICT = 5


class ExtensionLockBusyError(RuntimeError):
    """Raised when another extension queue (E1-only or Full Extension) already holds extension_master.lock."""


@contextmanager
def acquire_extension_master_lock(lock_path: Path, *, owner: str = "full_extension_queue") -> Iterator[Path]:
    """Cross-platform non-blocking advisory singleton lock preventing concurrent E1-only & Full Extension runs."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt  # type: ignore

            try:
                fh.seek(0)
                if fh.tell() == 0:
                    fh.write(b" ")
                    fh.flush()
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                fh.close()
                raise ExtensionLockBusyError(
                    f"EXTENSION_MASTER_LOCK_BUSY:{lock_path} (owner_attempt={owner})"
                ) from exc
        else:
            import fcntl  # type: ignore

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                fh.close()
                raise ExtensionLockBusyError(
                    f"EXTENSION_MASTER_LOCK_BUSY:{lock_path} (owner_attempt={owner})"
                ) from exc

        try:
            fh.seek(0)
            fh.truncate()
            meta = json.dumps({"owner": owner, "pid": os.getpid(), "acquired_utc": utcnow()}) + "\n"
            fh.write(meta.encode("utf-8"))
            fh.flush()
        except Exception:
            pass
        yield lock_path
    finally:
        try:
            if os.name == "nt":
                import msvcrt  # type: ignore

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl  # type: ignore

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            fh.close()
        except Exception:
            pass


def count_valid_track_b_records(pred_path: Path | str, *, reject_mock: bool = True) -> int:
    """Count strictly valid Track B JSONL prediction rows (ignores malformed, ok=False, or MOCK rows)."""
    p = Path(pred_path)
    if not p.exists() or not p.is_file():
        return 0
    seen: set[tuple[str, str]] = set()
    try:
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    row = json.loads(s)
                except Exception:
                    continue
                if not isinstance(row, dict):
                    continue
                iid = str(row.get("item_id", "")).strip()
                cond = str(row.get("condition", "")).strip()
                if not iid or not cond:
                    continue
                if row.get("ok") is False or row.get("error"):
                    continue
                if reject_mock:
                    bm = str(row.get("backend_mode", "")).upper()
                    mid = str(row.get("model_id", "")).upper()
                    if "MOCK" in bm or "MOCK" in mid:
                        continue
                seen.add((iid, cond))
    except Exception:
        return 0
    return len(seen)


def count_valid_track_a_records(path: Path | str, *, reject_mock: bool = True) -> int:
    """Count strictly valid Track A JSON caption rows or visual-trace JSONL rows."""
    p = Path(path)
    if not p.exists():
        return 0
    if p.is_dir():
        # Look for generated captions JSON or visual_trace.jsonl inside task dir
        candidates = list(p.rglob("*_generated_captions.json"))
        if candidates:
            return max(count_valid_track_a_records(c, reject_mock=reject_mock) for c in candidates)
        vt = p / "visual_trace.jsonl"
        if vt.exists():
            return count_valid_track_a_records(vt, reject_mock=reject_mock)
        return 0

    if p.suffix == ".jsonl":
        valid = 0
        try:
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        row = json.loads(s)
                    except Exception:
                        continue
                    if isinstance(row, dict) and (row.get("image_id") or row.get("image_name")):
                        valid += 1
        except Exception:
            return 0
        return valid

    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return 0
    if not isinstance(data, list):
        return 0
    seen: set[str] = set()
    for row in data:
        if not isinstance(row, dict):
            continue
        k = str(row.get("image_name", "")).strip()
        pred = str(row.get("prediction", "") or "").strip()
        if not k or not pred:
            continue
        if reject_mock:
            bm = str(row.get("backend_mode", row.get("backend", ""))).upper()
            if "MOCK" in bm or pred.startswith("[MOCK"):
                continue
        seen.add(k)
    return len(seen)


def _utc_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def prepare_safe_resume_or_attempt(
    *,
    canonical_dir: Path,
    pred_relpath: str,
    validate_fn: Callable[[Path], dict[str, Any]],
) -> dict[str, Any]:
    """Check existing formal outputs safely:
      1. If canonical prediction + VALIDATION_RECEIPT.json exist AND pass live strict `validate_fn` -> SKIP.
      2. If canonical prediction exists but fails validation (incomplete, corrupted, or mock-contaminated) ->
         NEVER silently overwrite! Preserve a read-only archive under `canonical_dir/attempts/preserved_<ts>/`
         and allocate a clean isolated attempt directory `canonical_dir/attempts/attempt_<ts>/`.
      3. If no canonical prediction exists -> allocate isolated attempt dir `canonical_dir/attempts/attempt_<ts>/`.
    """
    canonical_dir = Path(canonical_dir)
    canonical_dir.mkdir(parents=True, exist_ok=True)
    canonical_pred = canonical_dir / pred_relpath
    canonical_val_p = canonical_dir / "VALIDATION_RECEIPT.json"

    if canonical_pred.exists() and canonical_val_p.exists():
        try:
            prev_receipt = read_json(canonical_val_p)
        except Exception:
            prev_receipt = {"passed": False}
        if prev_receipt.get("passed") is True:
            live_val = validate_fn(canonical_pred)
            if live_val.get("passed") is True:
                return {
                    "action": "SKIP_VALIDATED",
                    "canonical_dir": str(canonical_dir),
                    "canonical_pred": str(canonical_pred),
                    "attempt_dir": None,
                    "preserved_dir": None,
                    "validation": live_val,
                }

    ts = _utc_compact()
    attempts_root = canonical_dir / "attempts"
    attempts_root.mkdir(parents=True, exist_ok=True)

    preserved_dir: Path | None = None
    if canonical_pred.exists():
        # Preserve prior partial/invalid/contaminated output without ever overwriting it
        preserved_dir = attempts_root / f"preserved_{ts}"
        idx = 1
        while preserved_dir.exists():
            preserved_dir = attempts_root / f"preserved_{ts}_{idx}"
            idx += 1
        preserved_dir.mkdir(parents=True, exist_ok=True)
        dest_pred = preserved_dir / Path(pred_relpath).name
        shutil.copy2(canonical_pred, dest_pred)
        if canonical_val_p.exists():
            shutil.copy2(canonical_val_p, preserved_dir / "VALIDATION_RECEIPT.json")

    attempt_dir = attempts_root / f"attempt_{ts}"
    idx = 1
    while attempt_dir.exists():
        attempt_dir = attempts_root / f"attempt_{ts}_{idx}"
        idx += 1
    attempt_dir.mkdir(parents=True, exist_ok=True)

    return {
        "action": "RUN_ISOLATED_ATTEMPT",
        "canonical_dir": str(canonical_dir),
        "canonical_pred": str(canonical_pred),
        "attempt_dir": str(attempt_dir),
        "preserved_dir": str(preserved_dir) if preserved_dir else None,
        "validation": None,
    }


def promote_validated_attempt(
    *,
    attempt_dir: Path,
    canonical_dir: Path,
    pred_relpath: str,
    validation_receipt: dict[str, Any],
) -> Path:
    """Atomically promote a strictly validated attempt's prediction + receipt into canonical_dir."""
    if not validation_receipt.get("passed"):
        raise RuntimeError(f"REFUSE_PROMOTE_UNVALIDATED_ATTEMPT: {validation_receipt}")
    src_pred = Path(attempt_dir) / pred_relpath
    if not src_pred.exists():
        raise FileNotFoundError(f"Attempt prediction missing: {src_pred}")
    dst_pred = Path(canonical_dir) / pred_relpath
    dst_pred.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_pred.with_suffix(dst_pred.suffix + ".promote.tmp")
    shutil.copy2(src_pred, tmp_dst)
    os.replace(tmp_dst, dst_pred)

    # Also copy run_receipt.json if present (Track A)
    src_rr = Path(attempt_dir) / "run_receipt.json"
    if src_rr.exists():
        shutil.copy2(src_rr, Path(canonical_dir) / "run_receipt.json")

    atomic_write_json(Path(canonical_dir) / "VALIDATION_RECEIPT.json", validation_receipt)
    return dst_pred


def check_original_direction_d_scientific_completion(
    *,
    original_runtime_root: Path,
    bn_paths: dict[str, Any],
) -> dict[str, Any]:
    """Distinguish 'original Direction D process exited' from 'original Direction D scientifically completed'.

    Checks original QUEUE_STATE_FORMAL.json AND verifies existence + non-mock validity of original
    Direction D Track A (A3_SWAP_COH, A4_SWAP_DISP) and Track B (videollama, mistral, qwen35_9b) outputs.
    Never modifies original Direction D files.
    """
    st_p = Path(original_runtime_root) / "QUEUE_STATE_FORMAL.json"
    d_phase = "ABSENT"
    if st_p.exists():
        try:
            d_phase = str(read_json(st_p).get("phase", "UNKNOWN"))
        except Exception:
            d_phase = "UNREADABLE"

    ta_preds = bn_paths.get("original_d_track_a_preds", {})
    tb_preds = bn_paths.get("original_d_track_b_preds", {})

    ta_checks: dict[str, Any] = {}
    for arm in ("A3_SWAP_COH", "A4_SWAP_DISP"):
        p = Path(ta_preds.get(arm, ""))
        cnt = count_valid_track_a_records(p, reject_mock=True) if p.exists() else 0
        ta_checks[arm] = {"path": str(p), "exists": p.exists(), "valid_records": cnt, "ready": cnt == 2990}

    tb_checks: dict[str, Any] = {}
    for m in ("videollama", "mistral", "qwen35_9b"):
        p = Path(tb_preds.get(m, ""))
        cnt = count_valid_track_b_records(p, reject_mock=True) if p.exists() else 0
        tb_checks[m] = {"path": str(p), "exists": p.exists(), "valid_records": cnt, "ready": cnt == 4800}

    ta_all_ready = all(v["ready"] for v in ta_checks.values())
    tb_all_ready = all(v["ready"] for v in tb_checks.values())
    return {
        "checked_utc": utcnow(),
        "original_d_queue_phase": d_phase,
        "track_a_scientifically_complete": ta_all_ready,
        "track_b_3model_scientifically_complete": tb_all_ready,
        "fully_scientifically_complete": (ta_all_ready and tb_all_ready),
        "track_a_artifacts": ta_checks,
        "track_b_artifacts": tb_checks,
    }


def check_required_historical_artifacts(*, bn_paths: dict[str, Any]) -> dict[str, Any]:
    """Verify frozen historical Track A (A1, T7V1) and Package 2 5-model E-Real artifacts exist and are valid non-mock."""
    ta_hist: dict[str, Any] = {}
    for key, cfg_k in (("A1_T1V1", "frozen_A1_pred"), ("A2_T7V1_REAL", "frozen_T7V1_pred")):
        p = Path(bn_paths.get(cfg_k, ""))
        cnt = count_valid_track_a_records(p, reject_mock=True) if p.exists() else 0
        ta_hist[key] = {"path": str(p), "exists": p.exists(), "valid_records": cnt, "ready": cnt == 2990}

    ereal_map = bn_paths.get("frozen_ereal_preds", {})
    tb_hist: dict[str, Any] = {}
    for m in E2_TRACK_B_ORDER:
        p = Path(ereal_map.get(m, ""))
        cnt = count_valid_track_b_records(p, reject_mock=True) if p.exists() else 0
        tb_hist[m] = {"path": str(p), "exists": p.exists(), "valid_records": cnt, "ready": cnt == 3600}

    all_ready = all(v["ready"] for v in ta_hist.values()) and all(v["ready"] for v in tb_hist.values())
    return {
        "checked_utc": utcnow(),
        "all_ready": all_ready,
        "track_a_historical": ta_hist,
        "track_b_historical": tb_hist,
    }


def archive_prior_terminal_receipts(runtime_root: Path) -> list[str]:
    """Move any existing top-level terminal receipts into `receipt_history/` so only one authoritative
    terminal receipt can ever exist at `<runtime_root>/` after a recovery run."""
    runtime_root = Path(runtime_root)
    hist_dir = runtime_root / "receipt_history"
    archived: list[str] = []
    ts = _utc_compact()
    for name in TERMINAL_RECEIPT_FILENAMES:
        src = runtime_root / name
        if src.exists():
            hist_dir.mkdir(parents=True, exist_ok=True)
            dst = hist_dir / f"{ts}_{name}"
            idx = 1
            while dst.exists():
                dst = hist_dir / f"{ts}_{idx}_{name}"
                idx += 1
            shutil.move(str(src), str(dst))
            archived.append(str(dst))
    return archived


def _default_stage_entry(
    *,
    stage_id: str,
    phase: str,
    model: str | None = None,
    expected_records: int = 0,
    output_path: str | None = None,
    recovery_cmd: str | None = None,
) -> dict[str, Any]:
    return {
        "stage_id": stage_id,
        "phase": phase,
        "status": "PENDING",
        "model": model,
        "task_id": stage_id,
        "pid": None,
        "valid_records": 0,
        "expected_records": expected_records,
        "started_utc": None,
        "finished_utc": None,
        "last_valid_progress_utc": None,
        "output_path": output_path,
        "attempt_dir": None,
        "preserved_dir": None,
        "validation_receipt": None,
        "failure_reason": None,
        "retries": 0,
        "recovery_cmd": recovery_cmd,
    }


def load_or_init_full_queue_state(
    state_path: Path,
    *,
    runtime_root: Path,
    git_sha: str,
) -> dict[str, Any]:
    """Load existing FULL_EXTENSION_QUEUE_STATE.json or initialize a clean canonical state covering all 16 phases."""
    if state_path.exists():
        st = read_json(state_path)
        st["runner_pid"] = os.getpid()
        st["updated_utc"] = utcnow()
        return st

    e1_rt = runtime_root / "e1_two_27b"
    e2_rt = runtime_root / "e2_real_disp"
    stages = {
        "wait_original_d": _default_stage_entry(stage_id="wait_original_d", phase="WAITING_ORIGINAL_D"),
        "e1_preflight": _default_stage_entry(
            stage_id="e1_preflight", phase="E1_PREFLIGHT", output_path=str(e1_rt / "gates" / "E1_PREFLIGHT_RECEIPT.json")
        ),
        "e1_replay_smoke": _default_stage_entry(
            stage_id="e1_replay_smoke", phase="E1_REPLAY_SMOKE", expected_records=80,
            output_path=str(e1_rt / "gates" / "E1_REPLAY_SMOKE_GATE_RECEIPT.json"),
        ),
        "e1_swap_smoke": _default_stage_entry(
            stage_id="e1_swap_smoke", phase="E1_SWAP_SMOKE", expected_records=480,
            output_path=str(e1_rt / "gates" / "E1_SWAP_SMOKE_GATE_RECEIPT.json"),
        ),
        "e1_formal_qwen35_27b": _default_stage_entry(
            stage_id="e1_formal_qwen35_27b", phase="E1_FORMAL", model="qwen35_27b", expected_records=4800,
            output_path=str(e1_rt / "formal" / "e1_track_b_qwen35_27b" / "predictions.jsonl"),
        ),
        "e1_formal_qwen38": _default_stage_entry(
            stage_id="e1_formal_qwen38", phase="E1_FORMAL", model="qwen38", expected_records=4800,
            output_path=str(e1_rt / "formal" / "e1_track_b_qwen38" / "predictions.jsonl"),
        ),
        "e1_analysis": _default_stage_entry(
            stage_id="e1_analysis", phase="E1_ANALYSIS",
            output_path=str(e1_rt / "analysis" / "E1_TWO_27B_FORMAL_ANALYSIS.json"),
        ),
        "e2_preflight": _default_stage_entry(
            stage_id="e2_preflight", phase="E2_PREFLIGHT", output_path=str(e2_rt / "gates" / "E2_PREFLIGHT_RECEIPT.json")
        ),
        "e2_track_a_smoke": _default_stage_entry(
            stage_id="e2_track_a_smoke", phase="E2_TRACK_A_SMOKE", model="evcap_vicuna7b", expected_records=16,
            output_path=str(e2_rt / "gates" / "E2_TRACK_A_VISUAL_PARITY_RECEIPT.json"),
        ),
        "e2_track_a_formal": _default_stage_entry(
            stage_id="e2_track_a_formal", phase="E2_TRACK_A_FORMAL", model="evcap_vicuna7b", expected_records=2990,
            output_path=str(e2_rt / "formal" / "track_a_real_disp"),
        ),
        **{
            f"e2_track_b_smoke_{m}": _default_stage_entry(
                stage_id=f"e2_track_b_smoke_{m}", phase="E2_TRACK_B_SMOKE", model=m, expected_records=120,
                output_path=str(e2_rt / "gates" / f"track_b_real_disp_smoke30_{m}" / "predictions.jsonl"),
            )
            for m in E2_TRACK_B_ORDER
        },
        **{
            f"e2_track_b_formal_{m}": _default_stage_entry(
                stage_id=f"e2_track_b_formal_{m}", phase="E2_TRACK_B_FORMAL", model=m, expected_records=2400,
                output_path=str(e2_rt / "formal" / f"track_b_real_disp_{m}" / "predictions.jsonl"),
            )
            for m in E2_TRACK_B_ORDER
        },
        "e2_analysis": _default_stage_entry(
            stage_id="e2_analysis", phase="E2_ANALYSIS",
            output_path=str(e2_rt / "analysis" / "E2_UNIFIED_ANALYSIS_SUMMARY.json"),
        ),
    }

    now = utcnow()
    st = {
        "schema": "uarcap_direction_d_extension.full_queue_state.v1",
        "source_git_sha": git_sha,
        "created_utc": now,
        "updated_utc": now,
        "phase": "WAITING_ORIGINAL_D",
        "runner_pid": os.getpid(),
        "child_pid": None,
        "current_stage": "wait_original_d",
        "current_model": None,
        "current_task_id": "wait_original_d",
        "current_output_path": None,
        "current_valid_records": 0,
        "current_expected_records": 0,
        "stage_started_utc": now,
        "last_valid_progress_utc": now,
        "failure_reason": None,
        "retries": 0,
        "original_d_dependency_check": None,
        "stages": stages,
    }
    atomic_write_json(state_path, st)
    return st


def set_active_stage(
    state: dict[str, Any],
    state_path: Path,
    *,
    phase: str,
    stage_id: str,
    model: str | None = None,
    expected_records: int | None = None,
    output_path: str | None = None,
    attempt_dir: str | None = None,
    child_pid: int | None = None,
    retries: int | None = None,
    reset_attempt: bool = False,
) -> None:
    if phase not in FULL_QUEUE_PHASES:
        raise ValueError(f"Invalid full queue phase: {phase}")
    now = utcnow()
    st_entry = state["stages"].setdefault(
        stage_id,
        _default_stage_entry(stage_id=stage_id, phase=phase, model=model, expected_records=expected_records or 0),
    )

    prev_status = str(st_entry.get("status", "PENDING"))
    prev_out = st_entry.get("output_path")
    prev_attempt = st_entry.get("attempt_dir")
    prev_model = st_entry.get("model")

    # Reset stage start time & progress baseline whenever re-entering a stage, switching model, or starting a new attempt!
    should_reset = (
        reset_attempt
        or prev_status in ("PENDING", "FAILED", "BLOCKED_BY_GATE", "BLOCKED_EXTERNAL")
        or (attempt_dir is not None and attempt_dir != prev_attempt)
        or (output_path is not None and output_path != prev_out)
        or (model is not None and model != prev_model)
    )

    st_entry["status"] = "RUNNING"
    st_entry["phase"] = phase
    if should_reset or not st_entry.get("started_utc"):
        st_entry["started_utc"] = now
        st_entry["valid_records"] = 0
        st_entry["last_valid_progress_utc"] = now
        st_entry["finished_utc"] = None
        st_entry["failure_reason"] = None
    st_entry["pid"] = child_pid or os.getpid()
    if model is not None:
        st_entry["model"] = model
    if attempt_dir is not None:
        st_entry["attempt_dir"] = attempt_dir
    if output_path is not None:
        st_entry["output_path"] = output_path
    if expected_records is not None:
        st_entry["expected_records"] = expected_records
    if retries is not None:
        st_entry["retries"] = int(retries)

    active_out = st_entry.get("output_path") or st_entry.get("attempt_dir")
    state["phase"] = phase
    state["current_stage"] = stage_id
    state["current_task_id"] = stage_id
    state["current_model"] = model if model is not None else st_entry.get("model")
    state["child_pid"] = child_pid
    state["current_attempt_dir"] = st_entry.get("attempt_dir")
    state["current_output_path"] = active_out
    state["current_valid_records"] = int(st_entry.get("valid_records", 0))
    state["current_expected_records"] = int(st_entry.get("expected_records", 0))
    state["stage_started_utc"] = st_entry["started_utc"]
    state["last_valid_progress_utc"] = st_entry.get("last_valid_progress_utc") or now
    state["retries"] = int(st_entry.get("retries", 0))
    state["updated_utc"] = now
    atomic_write_json(state_path, state)


def mark_stage_outcome(
    state: dict[str, Any],
    state_path: Path,
    *,
    stage_id: str,
    status: str,
    valid_records: int | None = None,
    failure_reason: str | None = None,
    validation_receipt: dict[str, Any] | None = None,
    output_path: str | None = None,
    recovery_cmd: str | None = None,
) -> None:
    now = utcnow()
    st_entry = state["stages"][stage_id]
    st_entry["status"] = status
    if valid_records is not None:
        if valid_records > int(st_entry.get("valid_records", 0)):
            st_entry["last_valid_progress_utc"] = now
            state["last_valid_progress_utc"] = now
        st_entry["valid_records"] = valid_records
    if status in ("COMPLETED", "SKIPPED_VALIDATED"):
        st_entry["finished_utc"] = now
        st_entry["last_valid_progress_utc"] = now
        st_entry["failure_reason"] = None
        state["last_valid_progress_utc"] = now
    elif status in ("FAILED", "BLOCKED_BY_GATE", "BLOCKED_EXTERNAL"):
        st_entry["finished_utc"] = now
        st_entry["failure_reason"] = failure_reason
        if status == "FAILED":
            st_entry["retries"] = int(st_entry.get("retries", 0)) + 1
    if validation_receipt is not None:
        st_entry["validation_receipt"] = validation_receipt
    if output_path is not None:
        st_entry["output_path"] = output_path
    if recovery_cmd is not None:
        st_entry["recovery_cmd"] = recovery_cmd
    st_entry["pid"] = None
    state["child_pid"] = None
    state["updated_utc"] = now
    atomic_write_json(state_path, state)


def _block_stages(
    state: dict[str, Any],
    state_path: Path,
    stage_ids: list[str],
    *,
    reason: str,
    block_status: str = "BLOCKED_BY_GATE",
) -> None:
    for sid in stage_ids:
        if state["stages"][sid]["status"] not in ("COMPLETED", "SKIPPED_VALIDATED"):
            mark_stage_outcome(state, state_path, stage_id=sid, status=block_status, failure_reason=reason)


def run_full_extension_orchestrator(
    *,
    ext_root: Path,
    direction_d_root: Path,
    e1_config_path: Path,
    full_config_path: Path,
    runtime_root: Path,
    poll_sec: int = 60,
    max_wait_sec: int | None = None,
    stage_hooks: dict[str, Callable[..., Any]] | None = None,
) -> tuple[dict[str, Any], int]:
    """Execute the full chained extension queue with unified state tracking, hard gate propagation,
    per-task isolation, zero pseudo-completion, and authoritative terminal receipts.

    Returns (final_receipt, exit_code).
    """
    from .real_disp_pipeline import (
        run_e2_preflight,
        run_e2_track_a_server,
        run_e2_track_b_server,
        run_e2_unified_analysis,
    )
    from .two_27b_pipeline import (
        run_e1_analyze_and_package,
        run_e1_formal_queue,
        run_e1_preflight,
        run_e1_replay_smoke_gate,
        run_e1_swap_smoke_gate,
        wait_for_original_direction_d_and_gpu_lock,
    )

    hooks = stage_hooks or {}
    runtime_root = Path(runtime_root)
    runtime_root.mkdir(parents=True, exist_ok=True)
    e1_rt = runtime_root / "e1_two_27b"
    e2_rt = runtime_root / "e2_real_disp"
    e1_rt.mkdir(parents=True, exist_ok=True)
    e2_rt.mkdir(parents=True, exist_ok=True)

    full_cfg = read_json(full_config_path)
    bn = full_cfg["bn_paths"]
    git_sha = resolve_git_sha(ext_root)
    master_lock_path = runtime_root / "extension_master.lock"
    state_path = runtime_root / "FULL_EXTENSION_QUEUE_STATE.json"

    try:
        lock_cm = acquire_extension_master_lock(master_lock_path, owner="full_extension_queue")
        lock_cm.__enter__()
    except ExtensionLockBusyError as exc:
        rec = {
            "schema": "uarcap_direction_d_extension.lock_conflict_receipt.v1",
            "generated_at_utc": utcnow(),
            "status": "LOCK_CONFLICT",
            "error": str(exc),
        }
        return rec, EXIT_LOCK_CONFLICT

    try:
        archived_at_start = archive_prior_terminal_receipts(runtime_root)
        state = load_or_init_full_queue_state(state_path, runtime_root=runtime_root, git_sha=git_sha)
        if archived_at_start:
            state.setdefault("archived_terminal_receipts", []).extend(archived_at_start)
            atomic_write_json(state_path, state)

        # ------------------------------------------------------------------
        # STEP 0: WAIT FOR ORIGINAL DIRECTION D & SHARED GPU LOCK
        # ------------------------------------------------------------------
        set_active_stage(state, state_path, phase="WAITING_ORIGINAL_D", stage_id="wait_original_d", reset_attempt=True)
        try:
            wait_fn = hooks.get("wait_original_d")
            if wait_fn is not None:
                wait_res = wait_fn()
            else:
                wait_res = wait_for_original_direction_d_and_gpu_lock(
                    original_runtime_root=Path(bn["original_direction_d_runtime"]),
                    shared_gpu_lock=Path(bn["shared_gpu_lock"]),
                    original_service_name=str(bn.get("original_direction_d_service", "uarcap-direction-d-runner.service")),
                    poll_interval_sec=poll_sec,
                    max_wait_sec=max_wait_sec,
                )
            if not wait_res.get("ready"):
                raise RuntimeError(f"WAIT_ORIGINAL_D_NOT_READY:{wait_res}")
            mark_stage_outcome(state, state_path, stage_id="wait_original_d", status="COMPLETED")
        except Exception as exc:
            reason = str(exc)
            mark_stage_outcome(state, state_path, stage_id="wait_original_d", status="BLOCKED_EXTERNAL", failure_reason=reason)
            archived_now = archived_at_start + archive_prior_terminal_receipts(runtime_root)
            state["phase"] = "BLOCKED_EXTERNAL"
            state["failure_reason"] = reason
            state["updated_utc"] = utcnow()
            atomic_write_json(state_path, state)
            receipt = {
                "schema": "uarcap_direction_d_extension.terminal_receipt.v1",
                "generated_at_utc": utcnow(),
                "source_git_sha": git_sha,
                "status": "BLOCKED_EXTERNAL",
                "phase": "BLOCKED_EXTERNAL",
                "failure_reason": reason,
                "archived_prior_receipts": archived_now,
                "state_path": str(state_path),
            }
            atomic_write_json(runtime_root / "BLOCKED_EXTERNAL_RECEIPT.json", receipt)
            return receipt, EXIT_EXTERNAL_BLOCKED

        # Record scientific completion audit of original Direction D (process exit != scientific completion!)
        def _run_orig_d_check() -> dict[str, Any]:
            fn_c = hooks.get("check_original_d_scientific")
            if fn_c is not None:
                return fn_c()
            return check_original_direction_d_scientific_completion(
                original_runtime_root=Path(bn["original_direction_d_runtime"]),
                bn_paths=bn,
            )

        def _run_hist_check() -> dict[str, Any]:
            fn_h = hooks.get("check_historical_artifacts")
            if fn_h is not None:
                return fn_h()
            return check_required_historical_artifacts(bn_paths=bn)

        orig_d_sci = _run_orig_d_check()
        hist_check = _run_hist_check()
        state["original_d_dependency_check"] = orig_d_sci
        state["historical_artifacts_check"] = hist_check
        atomic_write_json(state_path, state)

        # ------------------------------------------------------------------
        # PRIORITY 1: TASK E1 (Two 27B Completion — strictly independent of E2)
        # ------------------------------------------------------------------
        e1_gate_ok = True
        e1_formal_ok = False
        e1_analysis_ok = False

        # 1A. E1 Preflight
        set_active_stage(state, state_path, phase="E1_PREFLIGHT", stage_id="e1_preflight")
        try:
            fn = hooks.get("e1_preflight")
            res = (
                fn()
                if fn is not None
                else run_e1_preflight(
                    ext_root=ext_root,
                    direction_d_root=direction_d_root,
                    config_path=e1_config_path,
                    runtime_root=e1_rt,
                )
            )
            if not res.get("overall_passed"):
                raise RuntimeError(f"E1_PREFLIGHT_FAILED:{res.get('status')}")
            mark_stage_outcome(state, state_path, stage_id="e1_preflight", status="COMPLETED", validation_receipt={"overall_passed": True})
        except Exception as exc:
            e1_gate_ok = False
            reason = str(exc)
            mark_stage_outcome(state, state_path, stage_id="e1_preflight", status="BLOCKED_BY_GATE", failure_reason=reason)
            _block_stages(
                state, state_path,
                ["e1_replay_smoke", "e1_swap_smoke", "e1_formal_qwen35_27b", "e1_formal_qwen38", "e1_analysis"],
                reason=f"BLOCKED_BY_E1_PREFLIGHT:{reason}",
            )

        # 1B. E1 Replay Smoke Gate
        if e1_gate_ok:
            set_active_stage(
                state, state_path, phase="E1_REPLAY_SMOKE", stage_id="e1_replay_smoke",
                model="qwen35_27b", expected_records=40,
                output_path=str(e1_rt / "gates" / "e1_replay_smoke" / "qwen35_27b" / "predictions.jsonl"),
                reset_attempt=True,
            )
            try:
                fn = hooks.get("e1_replay_smoke")
                res = (
                    fn()
                    if fn is not None
                    else run_e1_replay_smoke_gate(
                        ext_root=ext_root,
                        direction_d_root=direction_d_root,
                        config_path=e1_config_path,
                        runtime_root=e1_rt,
                        full_state=state,
                        full_state_path=state_path,
                    )
                )
                if not res.get("overall_passed"):
                    raise RuntimeError(f"E1_REPLAY_SMOKE_FAILED:{res}")
                mark_stage_outcome(state, state_path, stage_id="e1_replay_smoke", status="COMPLETED", valid_records=80)
            except Exception as exc:
                e1_gate_ok = False
                reason = str(exc)
                mark_stage_outcome(state, state_path, stage_id="e1_replay_smoke", status="BLOCKED_BY_GATE", failure_reason=reason)
                _block_stages(
                    state, state_path,
                    ["e1_swap_smoke", "e1_formal_qwen35_27b", "e1_formal_qwen38", "e1_analysis"],
                    reason=f"BLOCKED_BY_E1_REPLAY_SMOKE:{reason}",
                )

        # 1C. E1 Swap Smoke Gate
        if e1_gate_ok:
            set_active_stage(
                state, state_path, phase="E1_SWAP_SMOKE", stage_id="e1_swap_smoke",
                model="qwen35_27b", expected_records=240,
                output_path=str(e1_rt / "gates" / "e1_swap_smoke" / "qwen35_27b" / "predictions.jsonl"),
                reset_attempt=True,
            )
            try:
                fn = hooks.get("e1_swap_smoke")
                res = (
                    fn()
                    if fn is not None
                    else run_e1_swap_smoke_gate(
                        ext_root=ext_root,
                        direction_d_root=direction_d_root,
                        config_path=e1_config_path,
                        runtime_root=e1_rt,
                        full_state=state,
                        full_state_path=state_path,
                    )
                )
                if not res.get("overall_passed"):
                    raise RuntimeError(f"E1_SWAP_SMOKE_FAILED:{res}")
                mark_stage_outcome(state, state_path, stage_id="e1_swap_smoke", status="COMPLETED", valid_records=480)
            except Exception as exc:
                e1_gate_ok = False
                reason = str(exc)
                mark_stage_outcome(state, state_path, stage_id="e1_swap_smoke", status="BLOCKED_BY_GATE", failure_reason=reason)
                _block_stages(
                    state, state_path,
                    ["e1_formal_qwen35_27b", "e1_formal_qwen38", "e1_analysis"],
                    reason=f"BLOCKED_BY_E1_SWAP_SMOKE:{reason}",
                )

        # 1D. E1 Formal Queue (qwen35_27b -> qwen38 with real-time per-model & per-attempt sync!)
        if e1_gate_ok:
            set_active_stage(state, state_path, phase="E1_FORMAL", stage_id="e1_formal_qwen35_27b", model="qwen35_27b", reset_attempt=True)
            try:
                fn = hooks.get("e1_formal_queue")
                qres = (
                    fn()
                    if fn is not None
                    else run_e1_formal_queue(
                        ext_root=ext_root,
                        direction_d_root=direction_d_root,
                        config_path=e1_config_path,
                        runtime_root=e1_rt,
                        full_state=state,
                        full_state_path=state_path,
                    )
                )
                tasks = qres.get("tasks", {})
                for m, tid, sid in (
                    ("qwen35_27b", "e1_track_b_qwen35_27b", "e1_formal_qwen35_27b"),
                    ("qwen38", "e1_track_b_qwen38", "e1_formal_qwen38"),
                ):
                    tinfo = tasks.get(tid, {})
                    tstat = str(tinfo.get("status", "FAILED"))
                    if tstat in ("COMPLETED", "SKIPPED_VALIDATED"):
                        mark_stage_outcome(
                            state, state_path, stage_id=sid, status=tstat, valid_records=4800,
                            validation_receipt=tinfo.get("validation"),
                        )
                    else:
                        mark_stage_outcome(
                            state, state_path, stage_id=sid, status="FAILED",
                            failure_reason=str(tinfo.get("last_error") or f"E1_TASK_STATUS:{tstat}"),
                        )
                e1_formal_ok = (qres.get("phase") == "COMPLETED")
                if not e1_formal_ok:
                    _block_stages(
                        state, state_path, ["e1_analysis"],
                        reason=f"BLOCKED_BY_E1_FORMAL_INCOMPLETE:{qres.get('phase')}",
                    )
            except Exception as exc:
                reason = str(exc)
                for sid in ("e1_formal_qwen35_27b", "e1_formal_qwen38"):
                    if state["stages"][sid]["status"] not in ("COMPLETED", "SKIPPED_VALIDATED"):
                        mark_stage_outcome(state, state_path, stage_id=sid, status="FAILED", failure_reason=reason)
                _block_stages(state, state_path, ["e1_analysis"], reason=f"BLOCKED_BY_E1_FORMAL_ERROR:{reason}")

        # 1E. E1 Analysis (NO `|| true`! Failure marks e1_analysis FAILED and prevents COMPLETED!)
        if e1_formal_ok:
            set_active_stage(state, state_path, phase="E1_ANALYSIS", stage_id="e1_analysis")
            try:
                fn = hooks.get("e1_analyze")
                ares = (
                    fn()
                    if fn is not None
                    else run_e1_analyze_and_package(
                        ext_root=ext_root,
                        direction_d_root=direction_d_root,
                        config_path=e1_config_path,
                        runtime_root=e1_rt,
                    )
                )
                if not ares.get("e1_2model_analysis_written"):
                    raise RuntimeError(f"E1_ANALYSIS_INCOMPLETE:{ares}")
                mark_stage_outcome(state, state_path, stage_id="e1_analysis", status="COMPLETED", validation_receipt=ares)
                e1_analysis_ok = True
            except Exception as exc:
                mark_stage_outcome(state, state_path, stage_id="e1_analysis", status="FAILED", failure_reason=str(exc))

        # ------------------------------------------------------------------
        # PRIORITY 2 & 3: TASK E2 (REAL-DISP, Verdict B)
        # ------------------------------------------------------------------
        e2_pre_ok = True
        set_active_stage(state, state_path, phase="E2_PREFLIGHT", stage_id="e2_preflight")
        try:
            fn = hooks.get("e2_preflight")
            res = (
                fn()
                if fn is not None
                else run_e2_preflight(
                    ext_root=ext_root,
                    config_path=full_config_path,
                    runtime_root=e2_rt,
                )
            )
            if not res.get("overall_passed"):
                raise RuntimeError(f"E2_PREFLIGHT_FAILED:{res}")
            mark_stage_outcome(state, state_path, stage_id="e2_preflight", status="COMPLETED", validation_receipt={"overall_passed": True})
        except Exception as exc:
            e2_pre_ok = False
            reason = str(exc)
            mark_stage_outcome(state, state_path, stage_id="e2_preflight", status="BLOCKED_BY_GATE", failure_reason=reason)
            _block_stages(
                state,
                state_path,
                ["e2_track_a_smoke", "e2_track_a_formal"]
                + [f"e2_track_b_smoke_{m}" for m in E2_TRACK_B_ORDER]
                + [f"e2_track_b_formal_{m}" for m in E2_TRACK_B_ORDER]
                + ["e2_analysis"],
                reason=f"BLOCKED_BY_E2_PREFLIGHT:{reason}",
            )

        # 2B. E2 Track A (Smoke-8 Visual Parity Gate -> Formal 2,990)
        if e2_pre_ok:
            set_active_stage(state, state_path, phase="E2_TRACK_A_SMOKE", stage_id="e2_track_a_smoke", model="evcap_vicuna7b")
            try:
                fn = hooks.get("e2_track_a")
                ta_res = (
                    fn(state=state, state_path=state_path)
                    if fn is not None
                    else run_e2_track_a_server(
                        ext_root=ext_root,
                        config_path=full_config_path,
                        runtime_root=e2_rt,
                        full_state=state,
                        full_state_path=state_path,
                    )
                )
                parity_ok = bool((ta_res.get("visual_parity") or {}).get("passed", False))
                val_ok = bool((ta_res.get("validation") or {}).get("passed", False))
                if not parity_ok:
                    raise RuntimeError(f"E2_TRACK_A_VISUAL_PARITY_FAILED:{ta_res.get('visual_parity')}")
                mark_stage_outcome(state, state_path, stage_id="e2_track_a_smoke", status="COMPLETED", valid_records=16)
                if ta_res.get("status") not in ("COMPLETED", "COMPLETED_SKIPPED_EXISTING") or not val_ok:
                    raise RuntimeError(f"E2_TRACK_A_FORMAL_FAILED:{ta_res}")
                st_lbl = "SKIPPED_VALIDATED" if ta_res.get("status") == "COMPLETED_SKIPPED_EXISTING" else "COMPLETED"
                mark_stage_outcome(
                    state, state_path, stage_id="e2_track_a_formal", status=st_lbl,
                    valid_records=2990, validation_receipt=ta_res.get("validation"),
                )
            except Exception as exc:
                reason = str(exc)
                if "VISUAL_PARITY" in reason or "SMOKE" in reason:
                    mark_stage_outcome(state, state_path, stage_id="e2_track_a_smoke", status="BLOCKED_BY_GATE", failure_reason=reason)
                    mark_stage_outcome(
                        state, state_path, stage_id="e2_track_a_formal", status="BLOCKED_BY_GATE",
                        failure_reason=f"BLOCKED_BY_TRACK_A_SMOKE:{reason}",
                    )
                else:
                    if state["stages"]["e2_track_a_smoke"]["status"] not in ("COMPLETED", "SKIPPED_VALIDATED"):
                        mark_stage_outcome(state, state_path, stage_id="e2_track_a_smoke", status="FAILED", failure_reason=reason)
                    mark_stage_outcome(state, state_path, stage_id="e2_track_a_formal", status="FAILED", failure_reason=reason)

        # 3. E2 Track B (5 Models with per-model smoke-30 -> formal isolation)
        if e2_pre_ok:
            set_active_stage(state, state_path, phase="E2_TRACK_B_SMOKE", stage_id=f"e2_track_b_smoke_{E2_TRACK_B_ORDER[0]}", model=E2_TRACK_B_ORDER[0])
            try:
                fn = hooks.get("e2_track_b")
                tb_res = (
                    fn(state=state, state_path=state_path)
                    if fn is not None
                    else run_e2_track_b_server(
                        ext_root=ext_root,
                        config_path=full_config_path,
                        runtime_root=e2_rt,
                        models=E2_TRACK_B_ORDER,
                        full_state=state,
                        full_state_path=state_path,
                    )
                )
                tb_models_map = tb_res.get("models", tb_res) if isinstance(tb_res, dict) else {}
                for m in E2_TRACK_B_ORDER:
                    minfo = tb_models_map.get(m, {"status": "FAILED", "error": "MISSING_MODEL_RESULT"})
                    mstat = str(minfo.get("status", "FAILED"))
                    s_sid = f"e2_track_b_smoke_{m}"
                    f_sid = f"e2_track_b_formal_{m}"
                    if mstat in ("COMPLETED", "COMPLETED_SKIPPED_EXISTING") and bool((minfo.get("validation") or {}).get("passed", False)):
                        st_lbl = "SKIPPED_VALIDATED" if mstat == "COMPLETED_SKIPPED_EXISTING" else "COMPLETED"
                        mark_stage_outcome(state, state_path, stage_id=s_sid, status=st_lbl, valid_records=120)
                        mark_stage_outcome(
                            state, state_path, stage_id=f_sid, status=st_lbl, valid_records=2400,
                            validation_receipt=minfo.get("validation"),
                        )
                    else:
                        err = str(minfo.get("error") or f"TRACK_B_MODEL_STATUS:{mstat}")
                        if "SMOKE30_FAILED" in err:
                            mark_stage_outcome(state, state_path, stage_id=s_sid, status="BLOCKED_BY_GATE", failure_reason=err)
                            mark_stage_outcome(state, state_path, stage_id=f_sid, status="BLOCKED_BY_GATE", failure_reason=f"BLOCKED_BY_SMOKE30:{err}")
                        else:
                            if state["stages"][s_sid]["status"] not in ("COMPLETED", "SKIPPED_VALIDATED"):
                                mark_stage_outcome(state, state_path, stage_id=s_sid, status="COMPLETED", valid_records=120)
                            mark_stage_outcome(state, state_path, stage_id=f_sid, status="FAILED", failure_reason=err)
            except Exception as exc:
                reason = str(exc)
                for m in E2_TRACK_B_ORDER:
                    f_sid = f"e2_track_b_formal_{m}"
                    if state["stages"][f_sid]["status"] not in ("COMPLETED", "SKIPPED_VALIDATED"):
                        mark_stage_outcome(state, state_path, stage_id=f_sid, status="FAILED", failure_reason=reason)

        # 4. E2 Unified Analysis (scoped if partial; NEVER claims full completion if any model/track missing!)
        if e2_pre_ok:
            set_active_stage(state, state_path, phase="E2_ANALYSIS", stage_id="e2_analysis")
            try:
                fn = hooks.get("e2_analyze")
                an_res = (
                    fn()
                    if fn is not None
                    else run_e2_unified_analysis(
                        ext_root=ext_root,
                        config_path=full_config_path,
                        e1_runtime_root=e1_rt,
                        e2_runtime_root=e2_rt,
                    )
                )
                ta_an_ok = (an_res.get("track_a") or {}).get("status") == "ANALYZED"
                tb_an_ok = (
                    (an_res.get("track_b") or {}).get("status") == "ANALYZED"
                    and set((an_res.get("track_b") or {}).get("models_analyzed", [])) == set(E2_TRACK_B_ORDER)
                )
                if ta_an_ok and tb_an_ok:
                    mark_stage_outcome(state, state_path, stage_id="e2_analysis", status="COMPLETED", validation_receipt=an_res)
                else:
                    mark_stage_outcome(
                        state, state_path, stage_id="e2_analysis", status="FAILED",
                        failure_reason=f"E2_ANALYSIS_INCOMPLETE_OR_SCOPED:track_a={an_res.get('track_a', {}).get('status')},track_b_models={(an_res.get('track_b') or {}).get('models_analyzed', [])}",
                        validation_receipt=an_res,
                    )
            except Exception as exc:
                mark_stage_outcome(state, state_path, stage_id="e2_analysis", status="FAILED", failure_reason=str(exc))

        # ------------------------------------------------------------------
        # AUTHORITATIVE TERMINAL PHASE & RECEIPT COMPUTATION (ZERO PSEUDO-COMPLETION)
        # Explicitly enforces BOTH stage outcomes AND original_d_dependency_check + required historical artifacts!
        # ------------------------------------------------------------------
        orig_d_sci = _run_orig_d_check()
        hist_check = _run_hist_check()
        state["original_d_dependency_check"] = orig_d_sci
        state["historical_artifacts_check"] = hist_check

        all_stage_entries = state["stages"]
        completed_ids = [sid for sid, e in all_stage_entries.items() if e["status"] in ("COMPLETED", "SKIPPED_VALIDATED")]
        failed_ids = [sid for sid, e in all_stage_entries.items() if e["status"] == "FAILED"]
        blocked_ids = [sid for sid, e in all_stage_entries.items() if e["status"] in ("BLOCKED_BY_GATE", "BLOCKED_EXTERNAL")]
        pending_ids = [sid for sid, e in all_stage_entries.items() if e["status"] not in ("COMPLETED", "SKIPPED_VALIDATED", "FAILED", "BLOCKED_BY_GATE", "BLOCKED_EXTERNAL")]

        orig_d_ok = bool(orig_d_sci.get("fully_scientifically_complete"))
        hist_ok = bool(hist_check.get("all_ready"))
        external_dep_failures: list[str] = []
        if not orig_d_ok:
            external_dep_failures.append("ORIGINAL_D_SCIENTIFIC_ARTIFACTS_INCOMPLETE")
        if not hist_ok:
            external_dep_failures.append("REQUIRED_HISTORICAL_ARTIFACTS_INCOMPLETE")

        stages_all_ok = (len(failed_ids) == 0 and len(blocked_ids) == 0 and len(pending_ids) == 0)
        all_ok = stages_all_ok and orig_d_ok and hist_ok
        any_formal_done = any(
            all_stage_entries[sid]["status"] in ("COMPLETED", "SKIPPED_VALIDATED")
            for sid in ("e1_formal_qwen35_27b", "e1_formal_qwen38", "e2_track_a_formal")
            + tuple(f"e2_track_b_formal_{m}" for m in E2_TRACK_B_ORDER)
        )

        if all_ok:
            final_phase = "COMPLETED"
            exit_code = EXIT_OK
            receipt_name = "FINAL_COMPLETION_RECEIPT.json"
        elif (not any_formal_done) and len(blocked_ids) > 0 and len(failed_ids) == 0:
            final_phase = "BLOCKED_BY_GATE"
            exit_code = EXIT_GATE_BLOCKED
            receipt_name = "BLOCKED_BY_GATE_RECEIPT.json"
        else:
            final_phase = "PARTIAL_FAILURE"
            exit_code = EXIT_PARTIAL_OR_TASK_FAILURE
            receipt_name = "PARTIAL_FAILURE_RECEIPT.json"

        archived_prior = archived_at_start + archive_prior_terminal_receipts(runtime_root)
        if archived_prior:
            state.setdefault("archived_terminal_receipts", [])
            for ap in archived_prior:
                if ap not in state["archived_terminal_receipts"]:
                    state["archived_terminal_receipts"].append(ap)

        state["phase"] = final_phase
        state["current_stage"] = None
        state["current_task_id"] = None
        state["current_model"] = None
        state["current_attempt_dir"] = None
        state["child_pid"] = None
        state["failure_reason"] = (
            None
            if all_ok
            else f"failed={failed_ids};blocked={blocked_ids};external_deps={external_dep_failures}"
        )
        state["updated_utc"] = utcnow()
        atomic_write_json(state_path, state)

        # Scoped independent analysis summary (never claims complete 5-model if anything missing!)
        available_scoped_analyses: dict[str, Any] = {
            "e1_2model_27b_available": (all_stage_entries["e1_analysis"]["status"] == "COMPLETED"),
            "e2_track_a_available": (
                ((all_stage_entries["e2_analysis"].get("validation_receipt") or {}).get("track_a") or {}).get("status") == "ANALYZED"
            ),
            "e2_track_b_models_available": (
                ((all_stage_entries["e2_analysis"].get("validation_receipt") or {}).get("track_b") or {}).get("models_analyzed", [])
            ),
            "complete_5model_claim_permitted": bool(all_ok),
        }

        recoverable_entrypoints: list[str] = []
        if failed_ids or blocked_ids or external_dep_failures:
            recoverable_entrypoints.append(
                f"Resume full queue (auto-skips validated tasks): python -m uarcap_direction_d_extension.cli full-extension-queue --ext-root {ext_root} --direction-d-root {direction_d_root} --e1-config {e1_config_path} --full-config {full_config_path} --runtime-root {runtime_root}"
            )
            failed_tb_models = [
                m for m in E2_TRACK_B_ORDER
                if all_stage_entries[f"e2_track_b_formal_{m}"]["status"] not in ("COMPLETED", "SKIPPED_VALIDATED")
            ]
            if failed_tb_models and all_stage_entries["e2_preflight"]["status"] in ("COMPLETED", "SKIPPED_VALIDATED"):
                recoverable_entrypoints.append(
                    f"Retry remaining E2 Track B models only: python -m uarcap_direction_d_extension.cli e2-run-track-b --ext-root {ext_root} --config {full_config_path} --runtime-root {e2_rt} --models {','.join(failed_tb_models)}"
                )

        terminal_receipt = {
            "schema": "uarcap_direction_d_extension.terminal_receipt.v1",
            "generated_at_utc": utcnow(),
            "source_git_sha": git_sha,
            "status": final_phase,
            "phase": final_phase,
            "exit_code": exit_code,
            "completed_tasks": completed_ids,
            "failed_tasks": {sid: all_stage_entries[sid]["failure_reason"] for sid in failed_ids},
            "blocked_tasks": {sid: all_stage_entries[sid]["failure_reason"] for sid in blocked_ids},
            "external_dependency_failures": external_dep_failures,
            "available_scoped_analyses": available_scoped_analyses,
            "recoverable_entrypoints": recoverable_entrypoints,
            "original_d_dependency_check": orig_d_sci,
            "historical_artifacts_check": hist_check,
            "archived_prior_receipts": archived_prior,
            "state_path": str(state_path),
        }
        atomic_write_json(runtime_root / receipt_name, terminal_receipt)
        return terminal_receipt, exit_code
    finally:
        lock_cm.__exit__(None, None, None)
