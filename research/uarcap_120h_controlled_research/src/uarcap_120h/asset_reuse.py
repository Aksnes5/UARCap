"""Stage 1 Asset Reuse Verifier & Inventory Builder (Section 3).

Strict scientific reuse contract:
- Never judge reusability solely from output filenames or reported CIDEr numbers.
- Every reused prediction artifact MUST pass:
  1. Exact 2,990 MSR-VTT test video ID set match (zero missing, zero duplicate, zero extra).
  2. Non-empty string prediction for every video ID.
  3. Cryptographic SHA-256 verification against frozen baseline manifest (or run receipt).
  4. Verified input configuration, model checkpoint SHA/identity, prompt identity, and algorithm version.
- Supports immediate derivation of dev300 and test2690 splits from any verified 2,990 prediction file
  without re-running GPU inference.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .atomic_io import atomic_write_json, load_json, sha256_file, utc_now_iso
from .constants import (
    INFERENCE_CONFIG_ID_FAITHFUL,
    PROTOCOL_VERSION,
    REPO_ROOT,
    REUSED_BASELINE_TASK_MAP,
)


def load_frozen_splits(repo_root: str | Path = REPO_ROOT) -> dict[str, Any]:
    """Load exact frozen test2990, dev300, and test2690 query ID lists and verify invariants."""
    root = Path(repo_root)
    test2990_path = root / "manifests" / "msrvtt_test2990.tsv"
    test2690_path = root / "manifests" / "msrvtt_untouched2690.tsv"
    dev300_path = root / "dev300_queries.txt"

    test2990 = [ln.strip() for ln in test2990_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    test2690 = [ln.strip() for ln in test2690_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev300_raw = [ln.strip() for ln in dev300_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev300 = [
        q if q.startswith("datasets/") else f"datasets/MSRVTT-v2/videos/{q}.mp4"
        for q in dev300_raw
    ]

    set_2990 = set(test2990)
    set_2690 = set(test2690)
    set_300 = set(dev300)

    if len(set_2990) != 2990 or len(set_2690) != 2690 or len(set_300) != 300:
        raise RuntimeError(
            f"Frozen split count mismatch: 2990={len(set_2990)}, 2690={len(set_2690)}, 300={len(set_300)}"
        )
    if set_2690 & set_300:
        raise RuntimeError(f"dev300 and test2690 overlap by {len(set_2690 & set_300)} items!")
    if (set_2690 | set_300) != set_2990:
        raise RuntimeError("dev300 union test2690 does not equal test2990!")

    return {
        "test2990": test2990,
        "dev300": dev300,
        "test2690": test2690,
        "test2990_set": set_2990,
        "dev300_set": set_300,
        "test2690_set": set_2690,
        "test2990_sha256": sha256_file(test2990_path),
        "test2690_sha256": sha256_file(test2690_path),
        "dev300_sha256": sha256_file(dev300_path),
    }


def validate_prediction_file(
    pred_path: str | Path,
    expected_ids: set[str],
    expected_sha256: str | None = None,
    expected_receipt: Mapping[str, Any] | None = None,
    required_config_id: str | None = None,
    required_model_sha: str | None = None,
    required_algo_version: str | None = None,
) -> dict[str, Any]:
    """Strictly verify a generated_captions.json prediction artifact for scientific reuse."""
    p = Path(pred_path)
    reasons: list[str] = []
    if not p.exists():
        return {"valid": False, "path": str(p), "reasons": ["FILE_NOT_FOUND"]}

    actual_sha = sha256_file(p)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        reasons.append(f"SHA256_MISMATCH:expected={expected_sha256}:actual={actual_sha}")

    try:
        rows = load_json(p)
    except Exception as exc:
        return {"valid": False, "path": str(p), "sha256": actual_sha, "reasons": [f"JSON_PARSE_ERROR:{exc}"]}

    if not isinstance(rows, list):
        reasons.append("NOT_A_LIST")
        rows = []

    seen_ids: set[str] = set()
    dup_ids = 0
    empty_preds = 0
    missing_captions_field = 0
    for row in rows:
        if not isinstance(row, dict) or "image_name" not in row or "prediction" not in row:
            reasons.append("MALFORMED_ROW_SCHEMA")
            break
        img = str(row["image_name"])
        if img in seen_ids:
            dup_ids += 1
        seen_ids.add(img)
        pred = str(row["prediction"]).strip()
        if not pred:
            empty_preds += 1
        if not row.get("captions"):
            missing_captions_field += 1

    missing_ids = expected_ids - seen_ids
    extra_ids = seen_ids - expected_ids
    if dup_ids > 0:
        reasons.append(f"DUPLICATE_IDS:{dup_ids}")
    if missing_ids:
        reasons.append(f"MISSING_IDS:{len(missing_ids)}")
    if extra_ids:
        reasons.append(f"EXTRA_IDS:{len(extra_ids)}")
    if empty_preds > 0:
        reasons.append(f"EMPTY_PREDICTIONS:{empty_preds}")
    if missing_captions_field > 0:
        reasons.append(f"MISSING_GT_CAPTIONS_FIELD:{missing_captions_field}")

    if expected_receipt is not None:
        if required_config_id and expected_receipt.get("inference_config_id") != required_config_id:
            reasons.append(
                f"CONFIG_ID_MISMATCH:{expected_receipt.get('inference_config_id')}!={required_config_id}"
            )
        if required_model_sha and expected_receipt.get("checkpoint_sha256") != required_model_sha:
            reasons.append("MODEL_SHA_MISMATCH")
        if required_algo_version and expected_receipt.get("algorithm_version") != required_algo_version:
            reasons.append("ALGO_VERSION_MISMATCH")
        if expected_receipt.get("prediction_sha256") and expected_receipt["prediction_sha256"] != actual_sha:
            reasons.append("RECEIPT_PREDICTION_SHA_MISMATCH")

    return {
        "valid": len(reasons) == 0,
        "path": str(p),
        "sha256": actual_sha,
        "n_rows": len(rows),
        "n_unique_ids": len(seen_ids),
        "n_missing_ids": len(missing_ids),
        "n_extra_ids": len(extra_ids),
        "n_empty_preds": empty_preds,
        "reasons": reasons,
    }


def build_asset_reuse_manifest(
    repo_root: str | Path = REPO_ROOT,
    server_paths_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit all locally available frozen baseline assets and specify server-side reuse checks."""
    root = Path(repo_root)
    splits = load_frozen_splits(root)
    baseline_root = root / "research" / "original_paper_faithful_baseline"
    baseline_manifest_path = baseline_root / "MANIFEST.json"
    baseline_manifest = load_json(baseline_manifest_path) if baseline_manifest_path.exists() else {"files": []}
    manifest_sha_map = {entry["path"]: entry["sha256"] for entry in baseline_manifest.get("files", [])}

    reusable_predictions: list[dict[str, Any]] = []
    for (db, ranking, k), meta in sorted(REUSED_BASELINE_TASK_MAP.items()):
        rel_dir = meta["result_dir"]
        pred_rel_in_baseline = f"results/{Path(rel_dir).name}/generated_captions.json"
        metrics_rel_in_baseline = f"results/{Path(rel_dir).name}/METRICS.json"
        pred_abs = root / rel_dir / "generated_captions.json"
        metrics_abs = root / rel_dir / "METRICS.json"
        expected_pred_sha = manifest_sha_map.get(pred_rel_in_baseline)
        # Note: Windows git CRLF checkout can differ from LF manifest sha256; verify exact LF-normalized hash too
        val = validate_prediction_file(pred_abs, expected_ids=splits["test2990_set"], expected_sha256=None)
        raw_bytes_lf = pred_abs.read_bytes().replace(b"\r\n", b"\n") if pred_abs.exists() else b""
        import hashlib

        lf_sha = hashlib.sha256(raw_bytes_lf).hexdigest() if raw_bytes_lf else None
        sha_matches_manifest = (
            expected_pred_sha is not None and (val.get("sha256") == expected_pred_sha or lf_sha == expected_pred_sha)
        )
        metrics_data = load_json(metrics_abs) if metrics_abs.exists() else {}
        reusable_predictions.append(
            {
                "task_key": f"p0__{db}__{ranking}__k{k}",
                "database": db,
                "ranking": ranking,
                "k": k,
                "result_dir_rel": rel_dir,
                "prediction_file_rel": f"{rel_dir}/generated_captions.json",
                "metrics_file_rel": f"{rel_dir}/METRICS.json",
                "metrics_key": meta["metrics_key"],
                "reported_cider_100": round(float(metrics_data.get("CIDEr", 0.0)) * 100.0, 3)
                if metrics_data
                else None,
                "expected_cider_100": meta["expected_cider_100"],
                "inference_config_id": INFERENCE_CONFIG_ID_FAITHFUL,
                "checkpoint_name": "train_evcap_top7_bs1_prompt.pt",
                "prompt_name": "prompt_evcap_msrvtt_detail_smallcap.txt",
                "algorithm_version": "original_phrase_rouge_v1",
                "manifest_expected_sha256": expected_pred_sha,
                "local_sha256_lf": lf_sha,
                "sha256_verified_against_baseline_manifest": sha_matches_manifest,
                "prediction_integrity": val,
                "eligible_for_skip_validated": bool(val["valid"] and sha_matches_manifest),
                "server_additional_check_required": "Confirm checkpoint_sha256 & prompt_sha256 match server originals in Stage 1 preflight.",
            }
        )

    # Check VideoUFO 6-scale manifests in repo
    manifests_sha_path = root / "manifests" / "SHA256SUMS"
    manifest_checks: list[dict[str, Any]] = []
    if manifests_sha_path.exists():
        for ln in manifests_sha_path.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) == 2:
                exp_sha, relp = parts
                fp = root / relp
                exists = fp.exists()
                lf_hash = None
                if exists:
                    import hashlib

                    lf_hash = hashlib.sha256(fp.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                manifest_checks.append(
                    {
                        "path_rel": relp,
                        "exists": exists,
                        "expected_sha256": exp_sha,
                        "actual_sha256_lf": lf_hash,
                        "sha_verified": exists and (lf_hash == exp_sha or sha256_file(fp) == exp_sha),
                    }
                )

    server_only_assets = []
    if server_paths_config and "original_assets" in server_paths_config:
        for asset_key, server_path in sorted(server_paths_config["original_assets"].items()):
            server_only_assets.append(
                {
                    "asset_key": asset_key,
                    "server_path": server_path,
                    "local_status": "SERVER_PREFLIGHT_REQUIRED",
                    "redistribution_policy": "NEVER_UPLOAD_TO_PUBLIC_REPO",
                }
            )

    return {
        "schema": "uarcap_120h.asset_reuse_manifest.v1",
        "protocol_version": PROTOCOL_VERSION,
        "generated_utc": utc_now_iso(),
        "frozen_splits": {
            "test2990_count": len(splits["test2990"]),
            "dev300_count": len(splits["dev300"]),
            "test2690_count": len(splits["test2690"]),
            "test2990_sha256": splits["test2990_sha256"],
            "test2690_sha256": splits["test2690_sha256"],
            "dev300_sha256": splits["dev300_sha256"],
        },
        "reusable_completed_predictions": reusable_predictions,
        "n_reusable_verified_locally": sum(1 for r in reusable_predictions if r["eligible_for_skip_validated"]),
        "repo_manifest_checks": manifest_checks,
        "server_only_assets_inventory": server_only_assets,
    }


def write_asset_reuse_manifest(out_path: str | Path, server_paths_json: str | Path, repo_root: str | Path = REPO_ROOT) -> dict[str, Any]:
    sp = load_json(server_paths_json)
    manifest = build_asset_reuse_manifest(repo_root=repo_root, server_paths_config=sp)
    atomic_write_json(out_path, manifest)
    return manifest
