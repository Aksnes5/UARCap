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

import hashlib
import json
import os
import shutil
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from uarcap_direction_d.io_utils import atomic_write_json, read_json, read_jsonl, resolve_git_sha, sha256_file, utcnow
from uarcap_direction_d.validator import validate_track_a_predictions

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


REQUIRED_HISTORICAL_SHA_KEYS: tuple[str, ...] = (
    "frozen_A1_pred",
    "frozen_T7V1_pred",
    "frozen_ereal_videollama",
    "frozen_ereal_mistral",
    "frozen_ereal_qwen35_9b",
    "frozen_ereal_qwen35_27b",
    "frozen_ereal_qwen38",
)


def _is_hex64(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdefABCDEF" for c in val)


def _is_hex40(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 40 and all(c in "0123456789abcdefABCDEF" for c in val)


def _sha256_lf(path: Path) -> str:
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _verify_delivery_sha256sums(delivery_dir: Path) -> dict[str, Any]:
    """Verify every file listed in original Direction D `delivery/DELIVERY_SHA256SUMS.txt` against disk.

    P1 repeat-packaging diagnostic:
      Original `packager.py::package_delivery_directory` excludes `DELIVERY_SHA256SUMS.txt` when
      building the SHA-256 ledger, then writes `DELIVERY_MANIFEST.json`. On a clean first run,
      `DELIVERY_MANIFEST.json` is absent during hashing and verification passes cleanly. On a
      repeat packaging run into the same directory, the prior `DELIVERY_MANIFEST.json` gets hashed
      into `DELIVERY_SHA256SUMS.txt` and then overwritten, producing a self-referential SHA drift
      on `DELIVERY_MANIFEST.json` alone. We NEVER silently ignore ANY other file mismatch; we fail
      closed and emit an explicit diagnostic + verifiable remediation handoff when repeat-packaging
      self-reference drift is detected.
    """
    sums_p = delivery_dir / "DELIVERY_SHA256SUMS.txt"
    man_p = delivery_dir / "DELIVERY_MANIFEST.json"
    if not sums_p.exists() or not man_p.exists():
        return {
            "passed": False,
            "n_checked": 0,
            "mismatches": ["MISSING_DELIVERY_SHA256SUMS_OR_MANIFEST"],
            "non_manifest_mismatches": ["MISSING_DELIVERY_SHA256SUMS_OR_MANIFEST"],
            "repeat_packaging_self_reference_detected": False,
            "remediation_handoff": None,
            "sha_map": {},
        }
    try:
        man = read_json(man_p)
    except Exception as exc:
        return {
            "passed": False,
            "n_checked": 0,
            "mismatches": [f"UNREADABLE_DELIVERY_MANIFEST:{exc}"],
            "non_manifest_mismatches": [f"UNREADABLE_DELIVERY_MANIFEST:{exc}"],
            "repeat_packaging_self_reference_detected": False,
            "remediation_handoff": None,
            "sha_map": {},
        }
    mismatches: list[str] = []
    non_manifest_mismatches: list[str] = []
    manifest_self_ref_mismatch = False
    sha_map: dict[str, str] = {}
    for line in sums_p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            msg = f"MALFORMED_LINE:{line[:40]}"
            mismatches.append(msg)
            non_manifest_mismatches.append(msg)
            continue
        exp_sha, rel = parts[0].strip().lower(), parts[1].strip()
        target = delivery_dir / rel
        if not target.exists():
            msg = f"MISSING:{rel}"
            mismatches.append(msg)
            non_manifest_mismatches.append(msg)
            continue
        raw_h = sha256_file(target).lower()
        lf_h = _sha256_lf(target).lower()
        sha_map[rel] = raw_h
        if exp_sha not in (raw_h, lf_h):
            if rel == "DELIVERY_MANIFEST.json":
                manifest_self_ref_mismatch = True
                mismatches.append("REPEAT_PACKAGING_SELF_REFERENCE_DRIFT:DELIVERY_MANIFEST.json")
            else:
                msg = f"SHA_MISMATCH:{rel}"
                mismatches.append(msg)
                non_manifest_mismatches.append(msg)
    expected_n = int(man.get("n_files", -1))
    if expected_n != len(sha_map):
        msg = f"MANIFEST_COUNT_MISMATCH:manifest={expected_n},ledger={len(sha_map)}"
        mismatches.append(msg)
        non_manifest_mismatches.append(msg)

    remediation_handoff: dict[str, Any] | None = None
    if manifest_self_ref_mismatch:
        remediation_handoff = {
            "diagnosis": (
                "Original Direction D packager.py::package_delivery_directory was invoked more than once "
                "on the same delivery directory, hashing prior DELIVERY_MANIFEST.json into "
                "DELIVERY_SHA256SUMS.txt before overwriting DELIVERY_MANIFEST.json."
            ),
            "all_other_delivery_files_verified": (len(non_manifest_mismatches) == 0),
            "non_manifest_mismatches": non_manifest_mismatches,
            "independent_verifiable_fix_steps": [
                "1. Do NOT modify any raw_predictions/, analysis JSONs, or validation receipts.",
                "2. Verify all non-manifest entries in DELIVERY_SHA256SUMS.txt match disk (0 mismatches).",
                "3. Archive/remove ONLY the two self-referential ledger files: delivery/DELIVERY_MANIFEST.json and delivery/DELIVERY_SHA256SUMS.txt.",
                "4. Re-run packager.py::package_delivery_directory(delivery_root) ONCE on the cleaned delivery directory so DELIVERY_MANIFEST.json is not hashed into DELIVERY_SHA256SUMS.txt.",
                "5. Independently verify with `cd delivery && sha256sum -c DELIVERY_SHA256SUMS.txt` (all OK, 0 mismatches).",
            ],
        }

    return {
        "passed": (len(mismatches) == 0 and len(sha_map) > 0),
        "n_checked": len(sha_map),
        "mismatches": mismatches,
        "non_manifest_mismatches": non_manifest_mismatches,
        "repeat_packaging_self_reference_detected": manifest_self_ref_mismatch,
        "remediation_handoff": remediation_handoff,
        "sha_map": sha_map,
    }


def check_original_direction_d_scientific_completion(
    *,
    original_runtime_root: Path,
    bn_paths: dict[str, Any],
    direction_d_root: Path | None = None,
) -> dict[str, Any]:
    """Verify original Direction D true scientific completion against the exact `server_pipeline.py` & `packager.py` contract.

    Strictly separates three states:
      1. `predictions_generation_complete`: all 5 formal predictions pass strict real-backend validators.
      2. `statistics_complete`: FORMAL_VALIDATION_RECEIPT.json passed + TRACK_A_FORMAL_ANALYSIS.json and
         TRACK_B_FORMAL_ANALYSIS.json exist, are non-mock, and contain all required primary contrasts & models.
      3. `scientifically_complete` (`fully_scientifically_complete`): QUEUE_STATE_FORMAL.json phase is
         `COMPLETE_VERIFIED`, `delivery/FINAL_DELIVERY_STATUS.json` is `COMPLETE_VERIFIED`,
         `delivery/DELIVERY_SHA256SUMS.txt` matches disk, delivery raw predictions match live formal predictions
         byte-for-byte (SHA-256), frozen manifests match, AND both predictions & statistics are complete!
    """
    from .protocol_ext import TRACK_B_SWAP_CONDITIONS
    from .two_27b_pipeline import validate_ext_track_b_predictions

    orig_rt = Path(original_runtime_root)
    delivery_dir = orig_rt / "delivery"
    analysis_dir = orig_rt / "analysis"
    formal_dir = orig_rt / "formal"
    d_root = Path(direction_d_root) if direction_d_root is not None else Path(bn_paths.get("direction_d_readonly_root", ""))
    d_man_dir = d_root / "manifests"

    failures: list[str] = []

    # 1. Original QUEUE_STATE_FORMAL.json phase MUST be COMPLETE_VERIFIED
    st_p = orig_rt / "QUEUE_STATE_FORMAL.json"
    d_phase = "ABSENT"
    if st_p.exists():
        try:
            d_phase = str(read_json(st_p).get("phase", "UNKNOWN"))
        except Exception:
            d_phase = "UNREADABLE"
    queue_phase_ok = (d_phase == "COMPLETE_VERIFIED")
    if not queue_phase_ok:
        failures.append(f"QUEUE_PHASE_NOT_COMPLETE_VERIFIED:{d_phase}")

    # 2. Load frozen manifests for strict validator checks
    ta_all_keys: set[str] | None = None
    tb_ids: set[str] | None = None
    tb_gt: dict[str, str] | None = None
    if (d_man_dir / "TRACK_A_EXCHANGE_META_2990.json").exists():
        ta_all_keys = set(read_json(d_man_dir / "TRACK_A_EXCHANGE_META_2990.json").keys())
    if (d_man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl").exists():
        tb_items = read_jsonl(d_man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")
        tb_ids = {str(r["item_id"]) for r in tb_items}
        tb_gt = {str(r["item_id"]): str(r["correct_presented_letter"]) for r in tb_items}

    # 3. Strict validation of all 5 formal prediction files (Track A 2 arms + Track B 3 models)
    ta_preds = bn_paths.get("original_d_track_a_preds", {})
    tb_preds = bn_paths.get("original_d_track_b_preds", {})

    ta_checks: dict[str, Any] = {}
    for arm, tid in (("A3_SWAP_COH", "track_a_swap_coh"), ("A4_SWAP_DISP", "track_a_swap_disp")):
        p = Path(ta_preds.get(arm, ""))
        if not p.exists():
            alt = formal_dir / tid / "generated_captions.json"
            if alt.exists():
                p = alt
        receipt_p = formal_dir / tid / "run_receipt.json"
        if not receipt_p.exists() and p.exists():
            cand_rr = p.parent.parent / "run_receipt.json"
            if cand_rr.exists():
                receipt_p = cand_rr
        if ta_all_keys is not None and p.exists():
            val = validate_track_a_predictions(
                p,
                expected_keys=ta_all_keys,
                require_real_backend=True,
                receipt_path=receipt_p,
            )
            ta_checks[arm] = {"path": str(p), "exists": True, "ready": bool(val["passed"]), "validation": val}
        else:
            ta_checks[arm] = {
                "path": str(p),
                "exists": p.exists(),
                "ready": False,
                "validation": {"passed": False, "errors": ["MISSING_PRED_OR_MANIFEST"]},
            }
        if not ta_checks[arm]["ready"]:
            failures.append(f"PRED_VALIDATION_FAILED:{arm}")

    tb_checks: dict[str, Any] = {}
    for m in ("videollama", "mistral", "qwen35_9b"):
        p = Path(tb_preds.get(m, ""))
        if not p.exists():
            alt = formal_dir / f"track_b_{m}" / "predictions.jsonl"
            if alt.exists():
                p = alt
        if tb_ids is not None and tb_gt is not None and p.exists():
            val = validate_ext_track_b_predictions(
                p,
                model_key=m,
                expected_item_ids=tb_ids,
                expected_conditions=TRACK_B_SWAP_CONDITIONS,
                correct_letter_by_item=tb_gt,
                require_real_backend=True,
                min_parse_rate=0.98,
            )
            tb_checks[m] = {"path": str(p), "exists": True, "ready": bool(val["passed"]), "validation": val}
        else:
            tb_checks[m] = {
                "path": str(p),
                "exists": p.exists(),
                "ready": False,
                "validation": {"passed": False, "errors": ["MISSING_PRED_OR_MANIFEST"]},
            }
        if not tb_checks[m]["ready"]:
            failures.append(f"PRED_VALIDATION_FAILED:track_b_{m}")

    ta_preds_ready = all(v["ready"] for v in ta_checks.values())
    tb_preds_ready = all(v["ready"] for v in tb_checks.values())
    predictions_generation_complete = ta_preds_ready and tb_preds_ready

    # 4. delivery/FINAL_DELIVERY_STATUS.json check
    fds_p = delivery_dir / "FINAL_DELIVERY_STATUS.json"
    fds_ok = False
    fds_data: dict[str, Any] = {}
    req_5_tasks = {"track_a_swap_coh", "track_a_swap_disp", "track_b_videollama", "track_b_mistral", "track_b_qwen35_9b"}
    if fds_p.exists():
        try:
            fds_data = read_json(fds_p)
            fds_ok = (
                fds_data.get("delivery_status") == "COMPLETE_VERIFIED"
                and len(fds_data.get("failed_tasks", ["x"])) == 0
                and req_5_tasks.issubset(set(fds_data.get("passed_tasks", [])))
                and fds_data.get("track_a_analysis_written") is True
                and {"videollama", "mistral", "qwen35_9b"}.issubset(set(fds_data.get("track_b_models_analyzed", [])))
                and bool((fds_data.get("manifest_bundle_self_verification") or {}).get("passed"))
            )
        except Exception:
            fds_ok = False
    if not fds_ok:
        failures.append("FINAL_DELIVERY_STATUS_INVALID_OR_MISSING")

    # 5. FORMAL_VALIDATION_RECEIPT.json check (delivery & analysis)
    fvr_candidates = [delivery_dir / "FORMAL_VALIDATION_RECEIPT.json", analysis_dir / "FORMAL_VALIDATION_RECEIPT.json"]
    fvr_p = next((c for c in fvr_candidates if c.exists()), None)
    fvr_ok = False
    if fvr_p is not None:
        try:
            fvr = read_json(fvr_p)
            chk_map = fvr.get("checks", {})
            fvr_ok = (
                fvr.get("overall_passed") is True
                and fvr.get("is_synthetic_mock") is not True
                and fvr.get("is_mock") is not True
                and all(bool((chk_map.get(t) or {}).get("passed")) for t in req_5_tasks)
            )
        except Exception:
            fvr_ok = False
    if not fvr_ok:
        failures.append("FORMAL_VALIDATION_RECEIPT_FAILED_OR_MISSING")

    # 6. TRACK_A_FORMAL_ANALYSIS.json & TRACK_B_FORMAL_ANALYSIS.json completeness & non-mock check
    ta_an_p = delivery_dir / "TRACK_A_FORMAL_ANALYSIS.json"
    if not ta_an_p.exists():
        ta_an_p = analysis_dir / "TRACK_A_FORMAL_ANALYSIS.json"
    ta_an_ok = False
    if ta_an_p.exists():
        try:
            ta_an = read_json(ta_an_p)
            pc = ta_an.get("primary_contrasts_holm3", {})
            ta_an_ok = (
                ta_an.get("is_mock") is not True
                and ta_an.get("is_synthetic_mock") is not True
                and isinstance(pc, dict)
                and len(pc) >= 3
                and bool(ta_an.get("additive_identity_check"))
            )
        except Exception:
            ta_an_ok = False
    if not ta_an_ok:
        failures.append("TRACK_A_FORMAL_ANALYSIS_MISSING_OR_INVALID")

    tb_an_p = delivery_dir / "TRACK_B_FORMAL_ANALYSIS.json"
    if not tb_an_p.exists():
        tb_an_p = analysis_dir / "TRACK_B_FORMAL_ANALYSIS.json"
    tb_an_ok = False
    if tb_an_p.exists():
        try:
            tb_an = read_json(tb_an_p)
            pm = tb_an.get("per_model", {})
            tb_an_ok = (
                tb_an.get("is_mock") is not True
                and tb_an.get("is_synthetic_mock") is not True
                and all(
                    m in pm
                    and "J1_REAL_minus_COH" in pm[m]
                    and "J2_COH_minus_DISP" in pm[m]
                    and "J3_DISP_minus_SINGLE" in pm[m]
                    for m in ("videollama", "mistral", "qwen35_9b")
                )
            )
        except Exception:
            tb_an_ok = False
    if not tb_an_ok:
        failures.append("TRACK_B_FORMAL_ANALYSIS_MISSING_OR_INVALID")

    statistics_complete = bool(fvr_ok and ta_an_ok and tb_an_ok)

    # 7. Delivery SHA-256 ledger integrity + cross-check delivery raw_predictions SHA == live formal predictions SHA
    ledger_check = _verify_delivery_sha256sums(delivery_dir)
    if not ledger_check["passed"]:
        failures.append(f"DELIVERY_SHA256SUMS_FAILED:{ledger_check['mismatches'][:5]}")

    sha_sync_mismatches: list[str] = []
    if ledger_check["passed"]:
        for arm, tid in (("A3_SWAP_COH", "track_a_swap_coh"), ("A4_SWAP_DISP", "track_a_swap_disp")):
            live_p = Path(ta_checks[arm]["path"])
            deliv_p = delivery_dir / "raw_predictions" / f"{tid}_generated_captions.json"
            if (not deliv_p.exists()) or (not live_p.exists()) or (_sha256_lf(deliv_p) != _sha256_lf(live_p)):
                sha_sync_mismatches.append(f"SHA_DRIFT:{tid}")
        for m in ("videollama", "mistral", "qwen35_9b"):
            live_p = Path(tb_checks[m]["path"])
            deliv_p = delivery_dir / "raw_predictions" / f"track_b_{m}_predictions.jsonl"
            if (not deliv_p.exists()) or (not live_p.exists()) or (_sha256_lf(deliv_p) != _sha256_lf(live_p)):
                sha_sync_mismatches.append(f"SHA_DRIFT:track_b_{m}")
    else:
        sha_sync_mismatches.append("SKIPPED_DUE_TO_LEDGER_FAIL")
    if sha_sync_mismatches:
        failures.extend(sha_sync_mismatches)

    # 8. Delivery frozen manifest bundle matches frozen Direction D manifest checksums
    man_match_ok = True
    frozen_sums_p = d_man_dir / "DIRECTION_D_MANIFEST_SHA256SUMS.txt"
    deliv_sums_p = delivery_dir / "manifests" / "DIRECTION_D_MANIFEST_SHA256SUMS.txt"
    if frozen_sums_p.exists():
        if (not deliv_sums_p.exists()) or (_sha256_lf(deliv_sums_p) != _sha256_lf(frozen_sums_p)):
            man_match_ok = False
            failures.append("DELIVERY_MANIFEST_BUNDLE_SHA_MISMATCH")

    scientifically_complete = bool(
        queue_phase_ok
        and predictions_generation_complete
        and statistics_complete
        and fds_ok
        and ledger_check["passed"]
        and len(sha_sync_mismatches) == 0
        and man_match_ok
    )

    return {
        "checked_utc": utcnow(),
        "original_d_queue_phase": d_phase,
        "queue_phase_complete_verified": queue_phase_ok,
        "predictions_generation_complete": predictions_generation_complete,
        "statistics_complete": statistics_complete,
        "final_delivery_status_ok": fds_ok,
        "formal_validation_receipt_ok": fvr_ok,
        "track_a_analysis_ok": ta_an_ok,
        "track_b_analysis_ok": tb_an_ok,
        "delivery_sha256_ledger_ok": ledger_check["passed"],
        "delivery_sha256_ledger_detail": {
            "n_checked": ledger_check["n_checked"],
            "mismatches": ledger_check["mismatches"],
            "non_manifest_mismatches": ledger_check.get("non_manifest_mismatches", []),
            "repeat_packaging_self_reference_detected": ledger_check.get("repeat_packaging_self_reference_detected", False),
            "remediation_handoff": ledger_check.get("remediation_handoff"),
        },
        "delivery_vs_live_prediction_sha_sync_ok": (len(sha_sync_mismatches) == 0),
        "delivery_manifest_bundle_match_ok": man_match_ok,
        "track_a_scientifically_complete": bool(ta_preds_ready and ta_an_ok and fds_ok and ledger_check["passed"] and len(sha_sync_mismatches) == 0),
        "track_b_3model_scientifically_complete": bool(tb_preds_ready and tb_an_ok and fds_ok and ledger_check["passed"] and len(sha_sync_mismatches) == 0),
        "scientifically_complete": scientifically_complete,
        "fully_scientifically_complete": scientifically_complete,
        "failure_reasons": failures,
        "track_a_artifacts": ta_checks,
        "track_b_artifacts": tb_checks,
    }


def check_required_historical_artifacts(
    *,
    bn_paths: dict[str, Any],
    expected_historical_sha256_lf: dict[str, str] | None = None,
    direction_d_root: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed verification of all 7 frozen historical artifacts (Track A A1/T7V1 + 5-model Package 2 E-Real).

    All 7 required historical SHA-256 entries MUST be present, valid 64-char hex, and match actual
    on-disk LF-normalized SHA-256 digests. Missing or malformed expected SHAs fail closed explicitly.
    """
    from .protocol_ext import TRACK_B_HISTORICAL_CONDITIONS
    from .two_27b_pipeline import validate_ext_track_b_predictions

    exp_shas = expected_historical_sha256_lf if isinstance(expected_historical_sha256_lf, dict) else {}
    d_root = Path(direction_d_root) if direction_d_root is not None else Path(bn_paths.get("direction_d_readonly_root", ""))
    d_man_dir = d_root / "manifests"

    missing_or_invalid_expected_shas: list[str] = [
        k for k in REQUIRED_HISTORICAL_SHA_KEYS if not _is_hex64(exp_shas.get(k))
    ]

    ta_all_keys: set[str] | None = None
    tb_ids: set[str] | None = None
    tb_gt: dict[str, str] | None = None
    if (d_man_dir / "TRACK_A_EXCHANGE_META_2990.json").exists():
        ta_all_keys = set(read_json(d_man_dir / "TRACK_A_EXCHANGE_META_2990.json").keys())
    if (d_man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl").exists():
        tb_items = read_jsonl(d_man_dir / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")
        tb_ids = {str(r["item_id"]) for r in tb_items}
        tb_gt = {str(r["item_id"]): str(r["correct_presented_letter"]) for r in tb_items}

    ta_hist: dict[str, Any] = {}
    for key, cfg_k in (("A1_T1V1", "frozen_A1_pred"), ("A2_T7V1_REAL", "frozen_T7V1_pred")):
        p = Path(bn_paths.get(cfg_k, ""))
        exp_h = exp_shas.get(cfg_k)
        exp_h_valid = _is_hex64(exp_h)
        sha_ok = False
        sha_error: str | None = None
        actual_h = None
        if not exp_h_valid:
            sha_error = f"MISSING_OR_INVALID_EXPECTED_HISTORICAL_SHA256:{cfg_k}"
        elif not p.exists():
            sha_error = f"MISSING_FILE:{p}"
        else:
            actual_h = _sha256_lf(p)
            if actual_h.lower() == str(exp_h).lower():
                sha_ok = True
            else:
                sha_error = f"HISTORICAL_SHA256_MISMATCH:{actual_h}!={exp_h}"
        # Historical A1/T7V1 lack modern backend_mode fields -> authenticity proven by fail-closed pinned SHA-256 + strict key/empty/mock check!
        val_ok = False
        val_res: dict[str, Any] = {"passed": False, "errors": ["MISSING_FILE_OR_MANIFEST"]}
        if p.exists() and ta_all_keys is not None:
            val_res = validate_track_a_predictions(p, expected_keys=ta_all_keys, require_real_backend=False)
            val_ok = bool(val_res["passed"]) and int(val_res.get("n_mock_rows", 0)) == 0
        ta_hist[key] = {
            "path": str(p),
            "exists": p.exists(),
            "sha256_lf": actual_h,
            "expected_sha256_lf": exp_h,
            "expected_sha_valid": exp_h_valid,
            "sha_verified": sha_ok,
            "sha_error": sha_error,
            "validator_passed": val_ok,
            "ready": bool(sha_ok and val_ok),
            "validation": val_res,
        }

    ereal_map = bn_paths.get("frozen_ereal_preds", {})
    tb_hist: dict[str, Any] = {}
    for m in E2_TRACK_B_ORDER:
        cfg_k = f"frozen_ereal_{m}"
        p = Path(ereal_map.get(m, ""))
        exp_h = exp_shas.get(cfg_k)
        exp_h_valid = _is_hex64(exp_h)
        sha_ok = False
        sha_error = None
        actual_h = None
        if not exp_h_valid:
            sha_error = f"MISSING_OR_INVALID_EXPECTED_HISTORICAL_SHA256:{cfg_k}"
        elif not p.exists():
            sha_error = f"MISSING_FILE:{p}"
        else:
            actual_h = _sha256_lf(p)
            if actual_h.lower() == str(exp_h).lower():
                sha_ok = True
            else:
                sha_error = f"HISTORICAL_SHA256_MISMATCH:{actual_h}!={exp_h}"
        val_ok = False
        val_res = {"passed": False, "errors": ["MISSING_FILE_OR_MANIFEST"]}
        if p.exists() and tb_ids is not None and tb_gt is not None:
            val_res = validate_ext_track_b_predictions(
                p,
                model_key=m,
                expected_item_ids=tb_ids,
                expected_conditions=TRACK_B_HISTORICAL_CONDITIONS,
                correct_letter_by_item=tb_gt,
                require_real_backend=True,
                expected_git_sha=None,
                min_parse_rate=0.98,
            )
            val_ok = bool(val_res["passed"])
        tb_hist[m] = {
            "path": str(p),
            "exists": p.exists(),
            "sha256_lf": actual_h,
            "expected_sha256_lf": exp_h,
            "expected_sha_valid": exp_h_valid,
            "sha_verified": sha_ok,
            "sha_error": sha_error,
            "validator_passed": val_ok,
            "ready": bool(sha_ok and val_ok),
            "validation": val_res,
        }

    all_ready = (
        len(missing_or_invalid_expected_shas) == 0
        and all(v["ready"] for v in ta_hist.values())
        and all(v["ready"] for v in tb_hist.values())
    )
    return {
        "checked_utc": utcnow(),
        "all_ready": all_ready,
        "missing_or_invalid_expected_historical_shas": missing_or_invalid_expected_shas,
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
        if attempt_dir is None:
            st_entry["attempt_dir"] = None
    st_entry["pid"] = child_pid or os.getpid()
    if model is not None:
        st_entry["model"] = model
    if attempt_dir is not None:
        st_entry["attempt_dir"] = attempt_dir
    if output_path is not None:
        st_entry["output_path"] = output_path
    if expected_records is not None:
        st_entry["expected_records"] = expected_records
    elif should_reset and st_entry.get("expected_records") is None:
        st_entry["expected_records"] = 0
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
    retries_override: int | None = None,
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
        st_entry["attempt_dir"] = None
        state["last_valid_progress_utc"] = now
    elif status in ("FAILED", "BLOCKED_BY_GATE", "BLOCKED_EXTERNAL"):
        st_entry["finished_utc"] = now
        st_entry["failure_reason"] = failure_reason
        if retries_override is not None:
            st_entry["retries"] = int(retries_override)
        elif status == "FAILED":
            st_entry["retries"] = int(st_entry.get("retries", 0)) + 1
    if retries_override is not None and status not in ("FAILED", "BLOCKED_BY_GATE", "BLOCKED_EXTERNAL"):
        st_entry["retries"] = int(retries_override)
    if validation_receipt is not None:
        st_entry["validation_receipt"] = validation_receipt
    if output_path is not None:
        st_entry["output_path"] = output_path
    if recovery_cmd is not None:
        st_entry["recovery_cmd"] = recovery_cmd
    st_entry["pid"] = None
    if state.get("current_stage") == stage_id:
        state["child_pid"] = None
        state["current_attempt_dir"] = st_entry.get("attempt_dir")
        state["current_output_path"] = st_entry.get("output_path")
        state["current_valid_records"] = int(st_entry.get("valid_records", 0))
        state["current_expected_records"] = int(st_entry.get("expected_records", 0))
        state["retries"] = int(st_entry.get("retries", 0))
    else:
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


def _detect_protected_completed_e2_sha(
    *,
    full_cfg: dict[str, Any],
    e2_rt: Path,
    expected_e2_git_sha: str | None = None,
) -> tuple[str | None, bool]:
    """Return `(effective_e2_git_sha, should_protect_e2)` when completed E2 assets exist on disk."""
    if expected_e2_git_sha is not None:
        return str(expected_e2_git_sha), True
    pinned = str(full_cfg.get("completed_execution_provenance", {}).get("e2_completed_real_execution", "")).strip()
    if not _is_hex40(pinned):
        return None, False
    cand_receipts = [e2_rt / "formal" / "track_a_real_disp" / "run_receipt.json"] + [
        e2_rt / "formal" / f"track_b_real_disp_{m}" / "run_receipt.json"
        for m in E2_TRACK_B_ORDER
    ]
    for rp in cand_receipts:
        if rp.exists():
            try:
                obs = str(read_json(rp).get("source_git_sha", "")).strip()
                if obs.lower() == pinned.lower():
                    return pinned, True
            except Exception:
                pass
    return None, False


def run_full_extension_orchestrator(
    *,
    ext_root: Path,
    direction_d_root: Path,
    e1_config_path: Path,
    full_config_path: Path,
    runtime_root: Path,
    poll_sec: int = 60,
    max_wait_sec: int | None = None,
    expected_e2_git_sha: str | None = None,
    protect_completed_e2: bool | None = None,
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
                direction_d_root=direction_d_root,
            )

        def _run_hist_check() -> dict[str, Any]:
            fn_h = hooks.get("check_historical_artifacts")
            if fn_h is not None:
                return fn_h()
            return check_required_historical_artifacts(
                bn_paths=bn,
                expected_historical_sha256_lf=full_cfg.get("expected_historical_sha256_lf"),
                direction_d_root=direction_d_root,
            )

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
                            retries_override=int(tinfo.get("retries", state["stages"][sid].get("retries", 0))),
                        )
                    else:
                        mark_stage_outcome(
                            state, state_path, stage_id=sid, status="FAILED",
                            failure_reason=str(tinfo.get("last_error") or f"E1_TASK_STATUS:{tstat}"),
                            retries_override=int(tinfo.get("retries", state["stages"][sid].get("retries", 0))),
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
        # Auto-detect completed 8c6f07ca... E2 assets and protect them from accidental archival/re-execution.
        # ------------------------------------------------------------------
        detected_e2_sha, detected_protect_e2 = _detect_protected_completed_e2_sha(
            full_cfg=full_cfg,
            e2_rt=e2_rt,
            expected_e2_git_sha=expected_e2_git_sha,
        )
        effective_e2_sha = expected_e2_git_sha or detected_e2_sha
        effective_protect_e2 = bool(detected_protect_e2 if protect_completed_e2 is None else protect_completed_e2)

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
                        expected_existing_git_sha=effective_e2_sha,
                        protect_existing_e2=effective_protect_e2,
                        full_state=state,
                        full_state_path=state_path,
                    )
                )
                parity_ok = bool((ta_res.get("visual_parity") or {}).get("passed", False))
                val_ok = bool((ta_res.get("validation") or {}).get("passed", False))
                if not parity_ok:
                    raise RuntimeError(f"E2_TRACK_A_VISUAL_PARITY_FAILED:{ta_res.get('visual_parity')}")
                st_smoke_lbl = "SKIPPED_VALIDATED" if ta_res.get("status") == "COMPLETED_SKIPPED_EXISTING" else "COMPLETED"
                mark_stage_outcome(state, state_path, stage_id="e2_track_a_smoke", status=st_smoke_lbl, valid_records=16)
                if ta_res.get("status") not in ("COMPLETED", "COMPLETED_SKIPPED_EXISTING") or not val_ok:
                    raise RuntimeError(f"E2_TRACK_A_FORMAL_FAILED:{ta_res}")
                st_lbl = "SKIPPED_VALIDATED" if ta_res.get("status") == "COMPLETED_SKIPPED_EXISTING" else "COMPLETED"
                mark_stage_outcome(
                    state, state_path, stage_id="e2_track_a_formal", status=st_lbl,
                    valid_records=2990, validation_receipt=ta_res.get("validation"),
                )
            except Exception as exc:
                reason = str(exc)
                if "VISUAL_PARITY" in reason or "SMOKE" in reason or "PROTECTED_E2" in reason:
                    mark_stage_outcome(state, state_path, stage_id="e2_track_a_smoke", status="BLOCKED_BY_GATE", failure_reason=reason)
                    mark_stage_outcome(
                        state, state_path, stage_id="e2_track_a_formal", status="BLOCKED_BY_GATE",
                        failure_reason=f"BLOCKED_BY_TRACK_A_GATE:{reason}",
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
                        expected_existing_git_sha=effective_e2_sha,
                        protect_existing_e2=effective_protect_e2,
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
                        if "SMOKE30_FAILED" in err or "PROTECTED_E2" in err:
                            mark_stage_outcome(state, state_path, stage_id=s_sid, status="BLOCKED_BY_GATE", failure_reason=err)
                            mark_stage_outcome(state, state_path, stage_id=f_sid, status="BLOCKED_BY_GATE", failure_reason=f"BLOCKED_BY_TRACK_B_GATE:{err}")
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
                        orig_d_runtime_root=Path(bn["original_direction_d_runtime"]),
                        expected_e1_git_sha=git_sha,
                        expected_e2_git_sha=effective_e2_sha,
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


def run_e1_recovery_and_finalize(
    *,
    ext_root: Path,
    direction_d_root: Path,
    e1_config_path: Path,
    full_config_path: Path,
    runtime_root: Path,
    expected_e2_git_sha: str | None = None,
    verify_e2_sha256_ledger: bool = False,
    require_e2_smoke30: bool = True,
    require_e2_track_b_receipts: bool = True,
    poll_sec: int = 60,
    max_wait_sec: int | None = None,
    allow_cider_mock_fallback: bool = False,
    n_boot: int = 2000,
    stage_hooks: dict[str, Callable[..., Any]] | None = None,
) -> tuple[dict[str, Any], int]:
    """Dedicated BN server recovery entrypoint:
      1. Acquires shared `extension_master.lock` and syncs `FULL_EXTENSION_QUEUE_STATE.json` for `full-watchdog`.
      2. Strictly verifies all 14,990 already-completed E2 predictions & receipts under pinned E2 git SHA
         (`8c6f07ca43800b9e529663da1953d3c7b86e12c1`). Marks all 13 E2 execution stages `SKIPPED_VALIDATED`
         with ZERO E2 GPU calls. If ANY protected E2 asset fails verification, blocks immediately (exit 2)
         and NEVER silently archives or re-runs E2!
      3. Executes ONLY the remaining E1 stages:
         `e1_preflight` -> `e1_replay_smoke` -> `e1_swap_smoke` -> `e1_formal_qwen35_27b` ->
         `e1_formal_qwen38` -> `e1_analysis`.
      4. Re-runs unified 5-model `e2_analysis` with explicit mixed execution provenance
         (`original_d=42e2b631...`, `e2=8c6f07ca...`, `e1=<new_sha>`, `analysis_code=<new_sha>`),
         preserving prior 3-model scoped partial `E2_ANALYSIS` in `analysis/archive_prior/`.
      5. Emits authoritative terminal receipt (`FINAL_COMPLETION_RECEIPT.json` exit 0 ONLY on full 5-model completion).
    """
    from .protocol_ext import COMPLETED_E2_REAL_EXECUTION_GIT_SHA, ORIGINAL_D_FROZEN_GIT_SHA
    from .real_disp_pipeline import (
        run_e2_unified_analysis,
        verify_completed_e2_assets_strict,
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
    prov_cfg = full_cfg.get("completed_execution_provenance", {})
    analysis_code_git_sha = resolve_git_sha(ext_root)
    e1_git_sha = analysis_code_git_sha
    orig_d_git_sha = str(
        prov_cfg.get("original_direction_d_formal_execution")
        or full_cfg.get("parent_commits", {}).get("direction_d_frozen_code")
        or ORIGINAL_D_FROZEN_GIT_SHA
    )
    e2_pinned_sha = str(
        expected_e2_git_sha
        or prov_cfg.get("e2_completed_real_execution")
        or COMPLETED_E2_REAL_EXECUTION_GIT_SHA
    )

    master_lock_path = runtime_root / "extension_master.lock"
    state_path = runtime_root / "FULL_EXTENSION_QUEUE_STATE.json"
    e2_protected_stages = (
        ["e2_preflight", "e2_track_a_smoke", "e2_track_a_formal"]
        + [f"e2_track_b_smoke_{m}" for m in E2_TRACK_B_ORDER]
        + [f"e2_track_b_formal_{m}" for m in E2_TRACK_B_ORDER]
    )

    try:
        lock_cm = acquire_extension_master_lock(master_lock_path, owner="e1_recovery_and_finalize")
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
        state = load_or_init_full_queue_state(state_path, runtime_root=runtime_root, git_sha=analysis_code_git_sha)
        state["execution_mode"] = "E1_RECOVERY_AND_FINALIZE"
        state["provenance_git_shas"] = {
            "analysis_code_git_sha": analysis_code_git_sha,
            "original_direction_d": orig_d_git_sha,
            "e1_two_27b_execution": e1_git_sha,
            "e2_real_disp_execution": e2_pinned_sha,
        }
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
                "source_git_sha": analysis_code_git_sha,
                "execution_mode": "E1_RECOVERY_AND_FINALIZE",
                "status": "BLOCKED_EXTERNAL",
                "phase": "BLOCKED_EXTERNAL",
                "failure_reason": reason,
                "archived_prior_receipts": archived_now,
                "state_path": str(state_path),
            }
            atomic_write_json(runtime_root / "BLOCKED_EXTERNAL_RECEIPT.json", receipt)
            return receipt, EXIT_EXTERNAL_BLOCKED

        def _run_orig_d_check() -> dict[str, Any]:
            fn_c = hooks.get("check_original_d_scientific")
            if fn_c is not None:
                return fn_c()
            return check_original_direction_d_scientific_completion(
                original_runtime_root=Path(bn["original_direction_d_runtime"]),
                bn_paths=bn,
                direction_d_root=direction_d_root,
            )

        def _run_hist_check() -> dict[str, Any]:
            fn_h = hooks.get("check_historical_artifacts")
            if fn_h is not None:
                return fn_h()
            return check_required_historical_artifacts(
                bn_paths=bn,
                expected_historical_sha256_lf=full_cfg.get("expected_historical_sha256_lf"),
                direction_d_root=direction_d_root,
            )

        orig_d_sci = _run_orig_d_check()
        hist_check = _run_hist_check()
        state["original_d_dependency_check"] = orig_d_sci
        state["historical_artifacts_check"] = hist_check
        atomic_write_json(state_path, state)

        # ------------------------------------------------------------------
        # STEP 1: STRICT VERIFICATION & PROTECTION OF ALL 14,990 COMPLETED E2 ASSETS
        # Fail-fast if ANY protected E2 asset fails verification: NEVER archive or re-run E2!
        # ------------------------------------------------------------------
        fn_e2v = hooks.get("verify_completed_e2")
        e2_verify = (
            fn_e2v()
            if fn_e2v is not None
            else verify_completed_e2_assets_strict(
                ext_root=ext_root,
                config_path=full_config_path,
                e2_runtime_root=e2_rt,
                expected_e2_git_sha=e2_pinned_sha,
                require_smoke30=require_e2_smoke30,
                require_track_b_run_receipts=require_e2_track_b_receipts,
                verify_sha256_ledger=verify_e2_sha256_ledger,
                models=E2_TRACK_B_ORDER,
            )
        )
        atomic_write_json(e2_rt / "E2_PROTECTED_ASSET_VERIFICATION_RECEIPT.json", e2_verify)
        state["e2_protected_asset_verification"] = {
            "passed": bool(e2_verify.get("passed")),
            "expected_e2_git_sha": e2_pinned_sha,
            "total_verified_e2_formal_rows": int(e2_verify.get("total_verified_e2_formal_rows", 0)),
            "e2_gpu_reexecutions": 0,
            "errors": list(e2_verify.get("errors", [])),
        }

        if not e2_verify.get("passed"):
            reason = f"PROTECTED_E2_ASSET_VERIFICATION_FAILED:{e2_verify.get('errors')}"
            _block_stages(state, state_path, e2_protected_stages + ["e2_analysis"], reason=reason)
            archived_now = archived_at_start + archive_prior_terminal_receipts(runtime_root)
            state["phase"] = "BLOCKED_BY_GATE"
            state["current_stage"] = None
            state["failure_reason"] = reason
            state["updated_utc"] = utcnow()
            atomic_write_json(state_path, state)
            receipt = {
                "schema": "uarcap_direction_d_extension.terminal_receipt.v1",
                "generated_at_utc": utcnow(),
                "source_git_sha": analysis_code_git_sha,
                "execution_mode": "E1_RECOVERY_AND_FINALIZE",
                "provenance_git_shas": state["provenance_git_shas"],
                "status": "BLOCKED_BY_GATE",
                "phase": "BLOCKED_BY_GATE",
                "exit_code": EXIT_GATE_BLOCKED,
                "failure_reason": reason,
                "e2_protection_summary": {
                    "e2_gpu_reexecutions": 0,
                    "policy": "FAIL_FAST_NEVER_SILENTLY_ARCHIVE_OR_RERUN_E2",
                    "verification_receipt_path": str(e2_rt / "E2_PROTECTED_ASSET_VERIFICATION_RECEIPT.json"),
                    "errors": list(e2_verify.get("errors", [])),
                },
                "archived_prior_receipts": archived_now,
                "state_path": str(state_path),
            }
            atomic_write_json(runtime_root / "BLOCKED_BY_GATE_RECEIPT.json", receipt)
            return receipt, EXIT_GATE_BLOCKED

        # All 14,990 completed E2 predictions & receipts passed strict live verification -> mark SKIPPED_VALIDATED!
        mark_stage_outcome(
            state, state_path, stage_id="e2_preflight", status="SKIPPED_VALIDATED",
            validation_receipt={"overall_passed": True, "provenance_git_sha": e2_pinned_sha},
        )
        mark_stage_outcome(
            state, state_path, stage_id="e2_track_a_smoke", status="SKIPPED_VALIDATED",
            valid_records=16, validation_receipt={"passed": True, "provenance_git_sha": e2_pinned_sha},
        )
        mark_stage_outcome(
            state, state_path, stage_id="e2_track_a_formal", status="SKIPPED_VALIDATED",
            valid_records=2990, validation_receipt=(e2_verify.get("track_a") or {}).get("formal"),
        )
        for m in E2_TRACK_B_ORDER:
            m_chk = (e2_verify.get("track_b") or {}).get(m, {})
            mark_stage_outcome(
                state, state_path, stage_id=f"e2_track_b_smoke_{m}", status="SKIPPED_VALIDATED",
                valid_records=120, validation_receipt=m_chk.get("smoke30_validation"),
            )
            mark_stage_outcome(
                state, state_path, stage_id=f"e2_track_b_formal_{m}", status="SKIPPED_VALIDATED",
                valid_records=2400, validation_receipt=m_chk.get("formal_validation"),
            )

        # ------------------------------------------------------------------
        # STEP 2: REMAINING TASK E1 STAGES ONLY (Gates -> 9,600 Formal Rows -> E1 Analysis)
        # ------------------------------------------------------------------
        e1_gate_ok = True
        e1_formal_ok = False

        # 2A. E1 Preflight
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

        # 2B. E1 Replay Smoke Gate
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

        # 2C. E1 Swap Smoke Gate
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

        # 2D. E1 Formal Queue (qwen35_27b -> qwen38, 9,600 rows)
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
                            retries_override=int(tinfo.get("retries", state["stages"][sid].get("retries", 0))),
                        )
                    else:
                        mark_stage_outcome(
                            state, state_path, stage_id=sid, status="FAILED",
                            failure_reason=str(tinfo.get("last_error") or f"E1_TASK_STATUS:{tstat}"),
                            retries_override=int(tinfo.get("retries", state["stages"][sid].get("retries", 0))),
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

        # 2E. E1 Analysis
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
                        expected_e1_git_sha=e1_git_sha,
                        expected_orig_d_git_sha=orig_d_git_sha,
                        n_boot=n_boot,
                    )
                )
                if not ares.get("e1_2model_analysis_written"):
                    raise RuntimeError(f"E1_ANALYSIS_INCOMPLETE:{ares}")
                mark_stage_outcome(state, state_path, stage_id="e1_analysis", status="COMPLETED", validation_receipt=ares)
            except Exception as exc:
                mark_stage_outcome(state, state_path, stage_id="e1_analysis", status="FAILED", failure_reason=str(exc))

        # ------------------------------------------------------------------
        # STEP 3: UNIFIED 5-MODEL E2 ANALYSIS (Explicit Mixed Provenance SHAs)
        # ------------------------------------------------------------------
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
                    orig_d_runtime_root=Path(bn["original_direction_d_runtime"]),
                    expected_orig_d_git_sha=orig_d_git_sha,
                    expected_e1_git_sha=e1_git_sha,
                    expected_e2_git_sha=e2_pinned_sha,
                    allow_cider_mock_fallback=allow_cider_mock_fallback,
                    n_boot=n_boot,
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
                    failure_reason=f"E2_ANALYSIS_INCOMPLETE_OR_SCOPED:track_a={(an_res.get('track_a') or {}).get('status')},track_b_models={(an_res.get('track_b') or {}).get('models_analyzed', [])}",
                    validation_receipt=an_res,
                )
        except Exception as exc:
            mark_stage_outcome(state, state_path, stage_id="e2_analysis", status="FAILED", failure_reason=str(exc))

        # ------------------------------------------------------------------
        # STEP 4: AUTHORITATIVE TERMINAL RECEIPT (ZERO PSEUDO-COMPLETION)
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
        all_ok = stages_all_ok and orig_d_ok and hist_ok and bool(e2_verify.get("passed"))

        if all_ok:
            final_phase = "COMPLETED"
            exit_code = EXIT_OK
            receipt_name = "FINAL_COMPLETION_RECEIPT.json"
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

        terminal_receipt = {
            "schema": "uarcap_direction_d_extension.terminal_receipt.v1",
            "generated_at_utc": utcnow(),
            "source_git_sha": analysis_code_git_sha,
            "execution_mode": "E1_RECOVERY_AND_FINALIZE",
            "provenance_git_shas": state["provenance_git_shas"],
            "status": final_phase,
            "phase": final_phase,
            "exit_code": exit_code,
            "completed_tasks": completed_ids,
            "failed_tasks": {sid: all_stage_entries[sid]["failure_reason"] for sid in failed_ids},
            "blocked_tasks": {sid: all_stage_entries[sid]["failure_reason"] for sid in blocked_ids},
            "external_dependency_failures": external_dep_failures,
            "e2_protection_summary": {
                "e2_gpu_reexecutions": 0,
                "expected_e2_git_sha": e2_pinned_sha,
                "verified_e2_formal_rows": int(e2_verify.get("total_verified_e2_formal_rows", 0)),
                "protected_e2_stages_skipped_validated": [
                    sid for sid in e2_protected_stages if all_stage_entries[sid]["status"] == "SKIPPED_VALIDATED"
                ],
                "verification_receipt_path": str(e2_rt / "E2_PROTECTED_ASSET_VERIFICATION_RECEIPT.json"),
            },
            "available_scoped_analyses": available_scoped_analyses,
            "original_d_dependency_check": orig_d_sci,
            "historical_artifacts_check": hist_check,
            "archived_prior_receipts": archived_prior,
            "state_path": str(state_path),
        }
        atomic_write_json(runtime_root / receipt_name, terminal_receipt)
        return terminal_receipt, exit_code
    finally:
        lock_cm.__exit__(None, None, None)
