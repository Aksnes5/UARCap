"""Hard result integrity validator using exact verified Package 2 / V3 clean production contracts.

Real Track B JSONL contract (verified verbatim from 4037461f):
  - `parsed_letter` ("A"|"B"|"C"|"D" or None on parse fail)
  - `is_correct` (bool; cross-checked against frozen manifest `correct_presented_letter`)
  - `ok` (bool)
  - `backend_mode`:
      videollama -> "EVCAP_VIDEOLLAMA_GPU_REAL"
      mistral    -> "MISTRAL_VLLM_GPU_REAL"
      qwen35_9b  -> "VLLM_GPU_REAL"
  - `source_git_sha` (40-char hex)
  - `model_id` (exact expected model ID per model)
  - Video-LLaMA additionally carries `tie_detected` (bool) and `option_text_scores_mean` (dict).

Rejects: missing rows, duplicate keys, UNEXPECTED rows, parse failures beyond threshold,
`ok=False` rows, `is_correct` ground-truth inconsistencies, invalid/mock `backend_mode`,
invalid `source_git_sha`, or model ID mismatches.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .io_utils import atomic_write_json, read_json, read_jsonl, utcnow
from .protocol import TRACK_B_MODEL_IDS, TRACK_B_NEW_CONDITIONS

EXPECTED_REAL_BACKEND_MODES: dict[str, str] = {
    "videollama": "EVCAP_VIDEOLLAMA_GPU_REAL",
    "mistral": "MISTRAL_VLLM_GPU_REAL",
    "qwen35_9b": "VLLM_GPU_REAL",
}

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)


def extract_parsed_letter(row: dict[str, Any]) -> str:
    """Strictly extract `parsed_letter` from real production JSONL row."""
    val = row.get("parsed_letter")
    if val is None:
        return ""
    return str(val).strip().upper()


def validate_track_a_predictions(
    pred_path: Path | str,
    *,
    expected_keys: set[str],
    require_real_backend: bool = True,
    receipt_path: Path | str | None = None,
    expected_git_sha: str | None = None,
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
    unexpected = 0
    empty_preds = 0
    mock_rows = 0
    for r in rows:
        k = str(r.get("image_name", ""))
        if k not in expected_keys:
            unexpected += 1
            continue
        if k in seen:
            dups += 1
        seen.add(k)
        pred = str(r.get("prediction", "") or "").strip()
        if not pred:
            empty_preds += 1
        bm = str(r.get("backend_mode", r.get("backend", ""))).upper()
        if "MOCK" in bm or pred.startswith("[MOCK"):
            mock_rows += 1

    missing = expected_keys - seen
    if missing:
        errors.append(f"MISSING_VIDEOS:{len(missing)}")
    if unexpected > 0:
        errors.append(f"UNEXPECTED_VIDEOS:{unexpected}")
    if dups > 0:
        errors.append(f"DUPLICATE_VIDEOS:{dups}")
    if empty_preds > 0:
        errors.append(f"EMPTY_PREDICTIONS:{empty_preds}")
    if require_real_backend and mock_rows > 0:
        errors.append(f"MOCK_CONTAMINATION_ROWS:{mock_rows}")

    if receipt_path is not None:
        rp = Path(receipt_path)
        if not rp.exists():
            if require_real_backend:
                errors.append(f"MISSING_RECEIPT:{rp}")
        else:
            rc = read_json(rp)
            bm = str(rc.get("backend_mode", rc.get("backend", "")))
            if require_real_backend:
                if bm != "EVCAP_VIDEOLLAMA_GPU_REAL" or rc.get("is_synthetic_mock") is True:
                    errors.append(f"INVALID_RECEIPT_BACKEND:{bm}")
                sha = str(rc.get("source_git_sha", ""))
                if not _HEX40_RE.match(sha):
                    errors.append(f"INVALID_RECEIPT_GIT_SHA:{sha}")
                elif expected_git_sha and sha.lower() != expected_git_sha.lower():
                    errors.append(f"RECEIPT_GIT_SHA_MISMATCH:{sha}!={expected_git_sha}")

    return {
        "passed": len(errors) == 0,
        "n_rows": len(rows),
        "n_unique_keys": len(seen),
        "n_missing": len(missing),
        "n_unexpected": unexpected,
        "n_duplicates": dups,
        "n_empty": empty_preds,
        "n_mock_rows": mock_rows,
        "errors": errors,
    }


def validate_track_b_predictions(
    pred_path: Path | str,
    *,
    model_key: str,
    expected_item_ids: set[str],
    expected_conditions: tuple[str, ...] = TRACK_B_NEW_CONDITIONS,
    correct_letter_by_item: dict[str, str] | None = None,
    require_real_backend: bool = True,
    expected_git_sha: str | None = None,
    min_parse_rate: float = 0.98,
) -> dict[str, Any]:
    errors: list[str] = []
    p = Path(pred_path)
    if not p.exists():
        return {"passed": False, "errors": [f"MISSING_FILE:{p}"]}
    rows = read_jsonl(p)

    expected_keys = {(iid, c) for iid in expected_item_ids for c in expected_conditions}
    exp_backend = EXPECTED_REAL_BACKEND_MODES[model_key]
    exp_model_id = TRACK_B_MODEL_IDS[model_key]

    seen: set[tuple[str, str]] = set()
    dups = 0
    unexpected = 0
    not_ok_rows = 0
    parse_ok = 0
    tie_rows = 0
    vl_missing_score_rows = 0
    bad_backend_rows = 0
    bad_model_id_rows = 0
    bad_git_sha_rows = 0
    is_correct_mismatch_rows = 0
    mock_rows = 0

    for r in rows:
        iid = str(r.get("item_id", ""))
        cond = str(r.get("condition", ""))
        key = (iid, cond)
        if key not in expected_keys:
            unexpected += 1
            continue
        if key in seen:
            dups += 1
        seen.add(key)

        bm = str(r.get("backend_mode", ""))
        mid = str(r.get("model_id", ""))
        if "MOCK" in bm.upper() or "MOCK" in mid.upper():
            mock_rows += 1

        if require_real_backend:
            if bm != exp_backend:
                bad_backend_rows += 1
            if mid != exp_model_id:
                bad_model_id_rows += 1
            sha = str(r.get("source_git_sha", ""))
            if not _HEX40_RE.match(sha) or (expected_git_sha and sha.lower() != expected_git_sha.lower()):
                bad_git_sha_rows += 1

        ok_flag = r.get("ok")
        if ok_flag is False or r.get("error"):
            not_ok_rows += 1

        ans = extract_parsed_letter(r)
        if ans in ("A", "B", "C", "D"):
            parse_ok += 1

        if model_key == "videollama":
            if bool(r.get("tie_detected")):
                tie_rows += 1
            scores_m = r.get("option_text_scores_mean")
            if not isinstance(scores_m, dict) or set(scores_m.keys()) != {"A", "B", "C", "D"}:
                vl_missing_score_rows += 1

        # Verify `is_correct` consistency with frozen ground-truth answer
        gt_let = (
            correct_letter_by_item[iid].strip().upper()
            if (correct_letter_by_item and iid in correct_letter_by_item)
            else str(r.get("correct_presented_letter", "")).strip().upper()
        )
        if gt_let in ("A", "B", "C", "D"):
            expected_corr = (ans == gt_let)
            if bool(r.get("is_correct")) != expected_corr:
                is_correct_mismatch_rows += 1

    missing = expected_keys - seen
    parse_rate = parse_ok / max(1, len(seen))
    if missing:
        errors.append(f"MISSING_ROWS:{len(missing)}")
    if unexpected > 0:
        errors.append(f"UNEXPECTED_ROWS:{unexpected}")
    if dups > 0:
        errors.append(f"DUPLICATE_ROWS:{dups}")
    if not_ok_rows > 0:
        errors.append(f"NOT_OK_OR_ERROR_ROWS:{not_ok_rows}")
    if parse_rate < min_parse_rate:
        errors.append(f"LOW_PARSE_RATE:{parse_rate:.4f}<{min_parse_rate}")
    if is_correct_mismatch_rows > 0:
        errors.append(f"IS_CORRECT_GT_MISMATCH:{is_correct_mismatch_rows}")
    if require_real_backend:
        if mock_rows > 0:
            errors.append(f"MOCK_CONTAMINATION_ROWS:{mock_rows}")
        if bad_backend_rows > 0:
            errors.append(f"INVALID_BACKEND_MODE_ROWS:{bad_backend_rows}")
        if bad_model_id_rows > 0:
            errors.append(f"INVALID_MODEL_ID_ROWS:{bad_model_id_rows}")
        if bad_git_sha_rows > 0:
            errors.append(f"INVALID_SOURCE_GIT_SHA_ROWS:{bad_git_sha_rows}")
        if model_key == "videollama" and vl_missing_score_rows > 0:
            errors.append(f"VIDEOLLAMA_MISSING_OPTION_SCORES:{vl_missing_score_rows}")

    return {
        "passed": len(errors) == 0,
        "model_key": model_key,
        "expected_rows": len(expected_keys),
        "indexed_rows": len(seen),
        "n_missing": len(missing),
        "n_unexpected": unexpected,
        "n_duplicates": dups,
        "n_not_ok": not_ok_rows,
        "parse_rate": round(parse_rate, 4),
        "n_tie_detected": tie_rows,
        "n_is_correct_mismatch": is_correct_mismatch_rows,
        "n_mock_rows": mock_rows,
        "n_bad_backend": bad_backend_rows,
        "n_bad_model_id": bad_model_id_rows,
        "n_bad_git_sha": bad_git_sha_rows,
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
