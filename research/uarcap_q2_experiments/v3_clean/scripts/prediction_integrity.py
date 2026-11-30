#!/usr/bin/env python3
"""Strict prediction & artifact integrity validator for V3 Clean VidHalluc ACH.

Enforces manifest-driven frozen denominators (NOT derived from existing prediction files):
  - Formal Tier A per model: A0 (2,783) + NEU (2,783) + NEG (2,783) + POS_EXTERNAL (728) = 9,077 keys
  - Formal Tier A two models: 18,154 keys
  - No-video diagnostics (Qwen): TEXT_ONLY (2,783) + EVIDENCE_ONLY_POS_EXTERNAL (728) + EVIDENCE_ONLY_NEG (728) = 4,239 keys
  - Total Tier A formal + diagnostic expected records: 22,393

Checks:
  1. Expected (item_id, condition/diagnostic) key set from frozen manifest & protocol plan.
  2. Actual key set, missing keys, unexpected/extra keys (rejects legacy `vh3_*`).
  3. Duplicate keys separated into:
       - `retry_recovery_duplicates` (prior `ok=False` later superseded by `ok=True`)
       - `benign_identical_duplicates` (multiple `ok=True` with identical `parsed_letter`)
       - `conflicting_predictions` (multiple `ok=True` with DIFFERENT `parsed_letter` -> BLOCKING!)
  4. Five mutually exclusive per-expected-key outcome states:
       `MISSING_RECORD`, `RUNTIME_ERROR`, `PARSE_FAILURE`, `VALID_TIE`, `VALID_PREDICTION`.
  5. Exact manifest SHA-256, expected model_id, source git SHA / code version, backend mode
     (rejects `CPU_MOCK_TEST` unless `--allow-mock` explicitly set in test suites), and
     receipt-to-file consistency (rejects partial/uncompleted receipts).
"""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
from typing import Any

VALID_LETTERS = {"A", "B", "C", "D"}
REAL_GPU_BACKENDS = {"VLLM_GPU_REAL", "EVCAP_VIDEOLLAMA_GPU_REAL"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_expected_formal_keys(
    manifest_items: dict[str, dict[str, Any]],
    conditions: list[str],
    only_vl_subset: bool = False,
    limit_items: int = 0,
) -> list[tuple[str, str]]:
    """Build exact deterministic expected (item_id, condition) keys strictly from the manifest."""
    selected = list(manifest_items.values())
    if only_vl_subset:
        selected = [it for it in selected if it.get("vl_secondary_subset")]
    selected.sort(key=lambda x: str(x["item_id"]))
    if limit_items > 0:
        selected = selected[:limit_items]
    keys: list[tuple[str, str]] = []
    for it in selected:
        for c in conditions:
            if it["conditions"].get(c, {}).get("evidence"):
                keys.append((str(it["item_id"]), str(c)))
    return keys


def build_expected_diagnostic_keys(
    manifest_items: dict[str, dict[str, Any]],
    include_evidence_only: bool = True,
    limit_items: int = 0,
) -> list[tuple[str, str]]:
    """Build exact deterministic expected (item_id, diagnostic) keys strictly from the manifest."""
    selected = sorted(manifest_items.values(), key=lambda x: str(x["item_id"]))
    if limit_items > 0:
        selected = selected[:limit_items]
    keys: list[tuple[str, str]] = []
    for it in selected:
        keys.append((str(it["item_id"]), "TEXT_ONLY"))
    if include_evidence_only:
        for it in selected:
            if it.get("pos_external_available") and it["conditions"].get("POS_EXTERNAL", {}).get("evidence"):
                keys.append((str(it["item_id"]), "EVIDENCE_ONLY_POS_EXTERNAL"))
                keys.append((str(it["item_id"]), "EVIDENCE_ONLY_NEG"))
    return keys


def classify_row_outcome(row: dict[str, Any] | None) -> str:
    """Classify a single resolved record into one of 5 mutually exclusive categories."""
    if row is None:
        return "MISSING_RECORD"
    if not row.get("ok"):
        return "RUNTIME_ERROR"
    letter = row.get("parsed_letter")
    if letter in VALID_LETTERS:
        return "VALID_PREDICTION"
    if row.get("tie_detected"):
        return "VALID_TIE"
    return "PARSE_FAILURE"


def audit_prediction_file(
    manifest_path: Path,
    manifest_items: dict[str, dict[str, Any]],
    predictions_path: Path,
    expected_keys: list[tuple[str, str]],
    key_field: str = "condition",
    expected_model_id: str | None = None,
    expected_source_sha: str | None = None,
    expected_checkpoint_sha: str | None = None,
    receipt_path: Path | None = None,
    allow_mock: bool = False,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Perform full integrity audit on a prediction JSONL + optional receipt against manifest plan."""
    manifest_sha = sha256_file(manifest_path)
    expected_set = set(expected_keys)
    raw_rows = read_jsonl(predictions_path)

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if not predictions_path.is_file():
        errors.append({"code": "PREDICTIONS_FILE_MISSING", "path": str(predictions_path)})

    # Group all rows by (item_id, key_field)
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    legacy_ids_found: list[str] = []
    mock_rows_count = 0
    bad_backend_rows = 0
    bad_manifest_sha_rows = 0
    bad_model_id_rows = 0
    bad_source_sha_rows = 0
    observed_models: set[str] = set()
    observed_backends: set[str] = set()
    observed_manifest_shas: set[str] = set()
    observed_source_shas: set[str] = set()

    for idx, r in enumerate(raw_rows):
        iid = str(r.get("item_id", ""))
        kval = str(r.get(key_field, ""))
        if iid.startswith("vh3_") and not iid.startswith("vh3c_"):
            legacy_ids_found.append(iid)
        by_key[(iid, kval)].append(r)

        bm = str(r.get("backend_mode", ""))
        if bm:
            observed_backends.add(bm)
        if bm == "CPU_MOCK_TEST":
            mock_rows_count += 1
        elif bm and bm not in REAL_GPU_BACKENDS:
            bad_backend_rows += 1
        elif not bm:
            bad_backend_rows += 1

        msha = r.get("manifest_file_sha256")
        if msha:
            observed_manifest_shas.add(str(msha))
        if r.get("ok") and msha != manifest_sha:
            bad_manifest_sha_rows += 1

        mid = r.get("model_id")
        if mid:
            observed_models.add(str(mid))
        if expected_model_id and mid and str(mid) != expected_model_id:
            bad_model_id_rows += 1

        ssha = r.get("source_git_sha")
        if ssha:
            observed_source_shas.add(str(ssha))
        if expected_source_sha and r.get("ok") and str(ssha or "") != expected_source_sha:
            bad_source_sha_rows += 1

    if legacy_ids_found:
        errors.append({"code": "LEGACY_LEAKED_ITEM_IDS_DETECTED", "count": len(legacy_ids_found), "examples": legacy_ids_found[:5]})
    if mock_rows_count > 0 and not allow_mock:
        errors.append({"code": "CPU_MOCK_BACKEND_REJECTED", "count": mock_rows_count})
    if bad_backend_rows > 0:
        errors.append({"code": "UNKNOWN_OR_MISSING_BACKEND_MODE", "count": bad_backend_rows, "observed": sorted(observed_backends)})
    if bad_manifest_sha_rows > 0:
        errors.append({
            "code": "MANIFEST_SHA256_MISMATCH",
            "count": bad_manifest_sha_rows,
            "expected": manifest_sha,
            "observed": sorted(observed_manifest_shas),
        })
    if bad_model_id_rows > 0:
        errors.append({
            "code": "MODEL_IDENTITY_MISMATCH",
            "count": bad_model_id_rows,
            "expected": expected_model_id,
            "observed": sorted(observed_models),
        })
    if bad_source_sha_rows > 0:
        errors.append({
            "code": "SOURCE_VERSION_MISMATCH",
            "count": bad_source_sha_rows,
            "expected": expected_source_sha,
            "observed": sorted(observed_source_shas),
        })

    actual_set = set(by_key.keys())
    missing_keys = sorted(expected_set - actual_set)
    unexpected_keys = sorted(actual_set - expected_set)

    # Audit duplicates & resolve canonical row per expected key
    retry_recovery_dups: list[tuple[str, str]] = []
    benign_identical_dups: list[tuple[str, str]] = []
    conflicting_dups: list[dict[str, Any]] = []
    resolved: dict[tuple[str, str], dict[str, Any] | None] = {}

    for key in expected_keys:
        recs = by_key.get(key, [])
        if not recs:
            resolved[key] = None
            continue
        ok_recs = [r for r in recs if r.get("ok")]
        err_recs = [r for r in recs if not r.get("ok")]
        if len(recs) > 1:
            if len(ok_recs) == 1 and len(err_recs) >= 1:
                retry_recovery_dups.append(key)
            elif len(ok_recs) > 1:
                distinct_letters = {r.get("parsed_letter") for r in ok_recs}
                if len(distinct_letters) > 1:
                    conflicting_dups.append({
                        "key": list(key),
                        "distinct_parsed_letters": sorted(str(x) for x in distinct_letters),
                        "n_ok_rows": len(ok_recs),
                    })
                else:
                    benign_identical_dups.append(key)
        # Canonical selection: latest ok row if any, else latest error row
        resolved[key] = ok_recs[-1] if ok_recs else recs[-1]

    if conflicting_dups:
        errors.append({"code": "CONFLICTING_DUPLICATE_PREDICTIONS", "count": len(conflicting_dups), "examples": conflicting_dups[:10]})
    if benign_identical_dups:
        warnings.append({"code": "BENIGN_IDENTICAL_DUPLICATE_KEYS", "count": len(benign_identical_dups)})
    if unexpected_keys:
        errors.append({"code": "UNEXPECTED_EXTRA_KEYS_OUTSIDE_PLAN", "count": len(unexpected_keys), "examples": [list(k) for k in unexpected_keys[:10]]})
    if missing_keys and not allow_partial:
        errors.append({"code": "MISSING_EXPECTED_KEYS", "count": len(missing_keys), "examples": [list(k) for k in missing_keys[:10]]})
    elif missing_keys and allow_partial:
        warnings.append({"code": "PARTIAL_RUN_MISSING_KEYS_IN_DENOMINATOR", "count": len(missing_keys)})

    # Five mutually exclusive outcome counts across expected keys
    outcome_counts = collections.Counter()
    outcome_by_cond: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for key in expected_keys:
        cat = classify_row_outcome(resolved[key])
        outcome_counts[cat] += 1
        outcome_by_cond[key[1]][cat] += 1

    # Receipt consistency check
    receipt_audit: dict[str, Any] = {"checked": False}
    if receipt_path is not None:
        if not receipt_path.is_file():
            errors.append({"code": "RECEIPT_FILE_MISSING", "path": str(receipt_path)})
        else:
            rec = json.loads(receipt_path.read_text(encoding="utf-8"))
            r_status = str(rec.get("status", ""))
            r_msha = rec.get("manifest_file_sha256")
            r_model = rec.get("model_id")
            r_backend = rec.get("backend_mode")
            r_rows = rec.get("n_rows_written")
            r_done_before = int(rec.get("n_done_before", rec.get("n_tasks_already_done", 0)) or 0)
            r_source_sha = rec.get("source_git_sha")
            r_ckpt_sha = rec.get("checkpoint_sha256")

            receipt_errs: list[str] = []
            if r_status not in ("COMPLETED", "COMPLETE_NO_TASKS"):
                receipt_errs.append(f"receipt_status={r_status}")
            if r_msha != manifest_sha:
                receipt_errs.append(f"receipt_manifest_sha_mismatch({r_msha}!={manifest_sha})")
            if expected_model_id and r_model != expected_model_id:
                receipt_errs.append(f"receipt_model_mismatch({r_model}!={expected_model_id})")
            if r_backend == "CPU_MOCK_TEST" and not allow_mock:
                receipt_errs.append("receipt_cpu_mock_rejected")
            if expected_source_sha and str(r_source_sha or "") != expected_source_sha:
                receipt_errs.append(f"receipt_source_sha_mismatch({r_source_sha}!={expected_source_sha})")
            if expected_checkpoint_sha and r_ckpt_sha and r_ckpt_sha != expected_checkpoint_sha:
                receipt_errs.append(f"receipt_checkpoint_sha_mismatch")
            # Check total rows written + previously done vs actual file rows (for non-resumed or resumed consistency)
            if isinstance(r_rows, int) and (r_rows + r_done_before) < len(expected_keys) and not allow_partial:
                receipt_errs.append(f"receipt_partial_count({r_rows}+{r_done_before}<{len(expected_keys)})")
            if isinstance(r_rows, int) and r_rows > len(raw_rows):
                receipt_errs.append(f"receipt_exceeds_file_rows({r_rows}>{len(raw_rows)})")

            if receipt_errs:
                errors.append({"code": "RECEIPT_CONSISTENCY_FAILURE", "details": receipt_errs})
            receipt_audit = {
                "checked": True,
                "receipt_path": str(receipt_path),
                "status": r_status,
                "model_id": r_model,
                "backend_mode": r_backend,
                "manifest_file_sha256": r_msha,
                "source_git_sha": r_source_sha,
                "n_rows_written": r_rows,
                "actual_file_rows": len(raw_rows),
                "receipt_errors": receipt_errs,
            }

    gate_status = "PASS" if not errors else "FAIL"
    return {
        "schema": "uarcap_q2_v3_clean.prediction_integrity_audit.v1",
        "gate_status": gate_status,
        "predictions_path": str(predictions_path),
        "manifest_sha256_expected": manifest_sha,
        "allow_mock": allow_mock,
        "allow_partial": allow_partial,
        "n_expected_keys": len(expected_keys),
        "n_actual_unique_keys": len(actual_set),
        "n_raw_rows": len(raw_rows),
        "n_missing_keys": len(missing_keys),
        "n_unexpected_keys": len(unexpected_keys),
        "n_retry_recovery_duplicates": len(retry_recovery_dups),
        "n_benign_identical_duplicates": len(benign_identical_dups),
        "n_conflicting_duplicates": len(conflicting_dups),
        "observed_models": sorted(observed_models),
        "observed_backends": sorted(observed_backends),
        "observed_source_shas": sorted(observed_source_shas),
        "outcome_taxonomy_totals": {
            cat: int(outcome_counts.get(cat, 0))
            for cat in ("VALID_PREDICTION", "VALID_TIE", "PARSE_FAILURE", "RUNTIME_ERROR", "MISSING_RECORD")
        },
        "outcome_taxonomy_by_arm": {
            arm: {
                cat: int(cnts.get(cat, 0))
                for cat in ("VALID_PREDICTION", "VALID_TIE", "PARSE_FAILURE", "RUNTIME_ERROR", "MISSING_RECORD")
            }
            for arm, cnts in sorted(outcome_by_cond.items())
        },
        "receipt_audit": receipt_audit,
        "errors": errors,
        "warnings": warnings,
        "_resolved_map": resolved,
    }
