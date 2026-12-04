"""Hard result integrity validator — rejects missing, duplicate, parse-error, or mock-contaminated outputs."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .io_utils import atomic_write_json, read_json, read_jsonl, utcnow
from .protocol import TRACK_B_NEW_CONDITIONS


def validate_track_a_predictions(
    pred_path: Path | str,
    *,
    expected_keys: set[str],
    require_real_backend: bool = True,
    receipt_path: Path | str | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    p = Path(pred_path)
    if not p.exists():
        return {"passed": False, "errors": [f"MISSING_FILE:{p}"]}
    rows = read_json(p)
    if not isinstance(rows, list):
        return {"passed": False, "errors": ["INVALID_JSON_LIST"]}

    seen: set[str] = set()
    dups = 0
    empty_preds = 0
    mock_rows = 0
    for r in rows:
        k = str(r.get("image_name", ""))
        if k in seen:
            dups += 1
        seen.add(k)
        pred = str(r.get("prediction", "") or "").strip()
        if not pred:
            empty_preds += 1
        if "MOCK" in str(r.get("backend", "")).upper() or pred.startswith("[MOCK"):
            mock_rows += 1

    missing = expected_keys - seen
    if missing:
        errors.append(f"MISSING_VIDEOS:{len(missing)}")
    if dups > 0:
        errors.append(f"DUPLICATE_VIDEOS:{dups}")
    if empty_preds > 0:
        errors.append(f"EMPTY_PREDICTIONS:{empty_preds}")
    if require_real_backend and mock_rows > 0:
        errors.append(f"MOCK_CONTAMINATION_ROWS:{mock_rows}")

    if receipt_path is not None and Path(receipt_path).exists():
        rc = read_json(receipt_path)
        if require_real_backend and "MOCK" in str(rc.get("backend", "")).upper():
            errors.append("MOCK_CONTAMINATION_RECEIPT")

    return {
        "passed": len(errors) == 0,
        "n_rows": len(rows),
        "n_unique_keys": len(seen),
        "n_missing": len(missing),
        "n_duplicates": dups,
        "n_empty": empty_preds,
        "n_mock_rows": mock_rows,
        "errors": errors,
    }


def validate_track_b_predictions(
    pred_path: Path | str,
    *,
    expected_item_ids: set[str],
    expected_conditions: tuple[str, ...] = TRACK_B_NEW_CONDITIONS,
    require_real_backend: bool = True,
    min_parse_rate: float = 0.98,
) -> dict[str, Any]:
    errors: list[str] = []
    p = Path(pred_path)
    if not p.exists():
        return {"passed": False, "errors": [f"MISSING_FILE:{p}"]}
    rows = read_jsonl(p)

    expected_keys = {(iid, c) for iid in expected_item_ids for c in expected_conditions}
    seen: set[tuple[str, str]] = set()
    dups = 0
    runtime_errs = 0
    parse_ok = 0
    mock_rows = 0

    for r in rows:
        key = (str(r.get("item_id", "")), str(r.get("condition", "")))
        if key not in expected_keys:
            continue
        if key in seen:
            dups += 1
        seen.add(key)
        if r.get("error"):
            runtime_errs += 1
        ans = str(r.get("parsed_answer") or r.get("predicted_letter") or "").strip().upper()
        if ans in ("A", "B", "C", "D"):
            parse_ok += 1
        if "MOCK" in str(r.get("backend", "")).upper() or "MOCK" in str(r.get("model_id", "")).upper():
            mock_rows += 1

    missing = expected_keys - seen
    parse_rate = parse_ok / max(1, len(seen))
    if missing:
        errors.append(f"MISSING_ROWS:{len(missing)}")
    if dups > 0:
        errors.append(f"DUPLICATE_ROWS:{dups}")
    if runtime_errs > 0:
        errors.append(f"RUNTIME_ERROR_ROWS:{runtime_errs}")
    if parse_rate < min_parse_rate:
        errors.append(f"LOW_PARSE_RATE:{parse_rate:.4f}<{min_parse_rate}")
    if require_real_backend and mock_rows > 0:
        errors.append(f"MOCK_CONTAMINATION_ROWS:{mock_rows}")

    return {
        "passed": len(errors) == 0,
        "expected_rows": len(expected_keys),
        "indexed_rows": len(seen),
        "n_missing": len(missing),
        "n_duplicates": dups,
        "n_runtime_errors": runtime_errs,
        "parse_rate": round(parse_rate, 4),
        "n_mock_rows": mock_rows,
        "errors": errors,
    }


def write_validation_receipt(checks: dict[str, dict[str, Any]], out_path: Path, *, is_mock: bool = False) -> dict[str, Any]:
    all_ok = all(v.get("passed", False) for v in checks.values())
    receipt = {
        "schema": "uarcap_direction_d.validation_receipt.v1",
        "generated_utc": utcnow(),
        "data_authenticity_banner": "CPU_MOCK_SYNTHETIC_NOT_FORMAL" if is_mock else "REAL_GPU_FORMAL_VALIDATION",
        "overall_passed": all_ok,
        "checks": checks,
    }
    atomic_write_json(out_path, receipt)
    return receipt
