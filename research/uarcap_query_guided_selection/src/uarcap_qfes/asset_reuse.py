"""Stage 1 Asset Reuse Verifier & Cross-Config Identical-Input Prediction Deduplicator (§3, §7.5, §21)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Mapping

from .atomic_io import atomic_write_json, load_json, sha256_file, sha256_file_lf, utc_now_iso
from .constants import (
    INFERENCE_CONFIG_ID_FAITHFUL,
    PROTOCOL_VERSION,
    REPO_ROOT,
    REUSED_BASELINE_TASK_MAP,
)


def load_frozen_splits(repo_root: str | Path = REPO_ROOT) -> dict[str, Any]:
    root = Path(repo_root)
    p2990 = root / "manifests" / "msrvtt_test2990.tsv"
    p2690 = root / "manifests" / "msrvtt_untouched2690.tsv"
    p300 = root / "dev300_queries.txt"

    t2990 = [ln.strip() for ln in p2990.read_text(encoding="utf-8").splitlines() if ln.strip()]
    t2690 = [ln.strip() for ln in p2690.read_text(encoding="utf-8").splitlines() if ln.strip()]
    d300 = [
        q if q.startswith("datasets/") else f"datasets/MSRVTT-v2/videos/{q}.mp4"
        for q in (ln.strip() for ln in p300.read_text(encoding="utf-8").splitlines() if ln.strip())
    ]
    s2990, s2690, s300 = set(t2990), set(t2690), set(d300)
    if len(s2990) != 2990 or len(s2690) != 2690 or len(s300) != 300:
        raise RuntimeError(f"Frozen split count mismatch: 2990={len(s2990)}, 2690={len(s2690)}, 300={len(s300)}")
    if (s2690 & s300) or (s2690 | s300) != s2990:
        raise RuntimeError("Frozen split partition invariant violated!")
    return {
        "test2990": t2990,
        "dev300": d300,
        "test2690": t2690,
        "test2990_set": s2990,
        "dev300_set": s300,
        "test2690_set": s2690,
        "test2990_sha256": sha256_file_lf(p2990),
        "test2690_sha256": sha256_file_lf(p2690),
        "dev300_sha256": sha256_file_lf(p300),
    }


def validate_prediction_file(
    pred_path: str | Path,
    expected_ids: set[str],
    expected_sha256: str | None = None,
    expected_receipt: Mapping[str, Any] | None = None,
    required_config_id: str | None = None,
    required_model_sha: str | None = None,
    required_input_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Strict scientific verification for prediction reuse (never relies on filename or CIDEr)."""
    p = Path(pred_path)
    reasons: list[str] = []
    if not p.exists():
        return {"valid": False, "path": str(p), "reasons": ["FILE_NOT_FOUND"]}

    actual_sha = sha256_file(p)
    actual_sha_lf = sha256_file_lf(p)
    if expected_sha256 and actual_sha != expected_sha256 and actual_sha_lf != expected_sha256:
        reasons.append(f"SHA256_MISMATCH:expected={expected_sha256}")

    try:
        rows = load_json(p)
    except Exception as exc:
        return {"valid": False, "path": str(p), "reasons": [f"JSON_PARSE_ERROR:{exc}"]}

    if not isinstance(rows, list):
        reasons.append("NOT_A_LIST")
        rows = []

    seen: set[str] = set()
    dups = 0
    empty = 0
    for r in rows:
        if not isinstance(r, dict) or "image_name" not in r or "prediction" not in r:
            reasons.append("MALFORMED_ROW_SCHEMA")
            break
        raw_img = r["image_name"]
        raw_pred = r["prediction"]
        if not isinstance(raw_img, str) or not raw_img.strip():
            reasons.append("MALFORMED_IMAGE_NAME")
            break
        img = raw_img
        if img in seen:
            dups += 1
        seen.add(img)
        if not isinstance(raw_pred, str) or not raw_pred.strip():
            empty += 1

    missing = expected_ids - seen
    extra = seen - expected_ids
    if dups:
        reasons.append(f"DUPLICATE_IDS:{dups}")
    if missing:
        reasons.append(f"MISSING_IDS:{len(missing)}")
    if extra:
        reasons.append(f"EXTRA_IDS:{len(extra)}")
    if empty:
        reasons.append(f"EMPTY_PREDICTIONS:{empty}")

    if expected_receipt is not None:
        if required_config_id and expected_receipt.get("inference_config_id") != required_config_id:
            reasons.append(f"CONFIG_ID_MISMATCH:{expected_receipt.get('inference_config_id')}!={required_config_id}")
        if required_model_sha and expected_receipt.get("checkpoint_sha256") != required_model_sha:
            reasons.append("MODEL_SHA_MISMATCH")
        if required_input_fingerprint and expected_receipt.get("input_text_fingerprint") != required_input_fingerprint:
            reasons.append("INPUT_TEXT_FINGERPRINT_MISMATCH")
        if expected_receipt.get("prediction_sha256") and expected_receipt["prediction_sha256"] != actual_sha:
            reasons.append("RECEIPT_PREDICTION_SHA_MISMATCH")

    return {
        "valid": len(reasons) == 0,
        "path": str(p),
        "sha256": actual_sha,
        "sha256_lf": actual_sha_lf,
        "n_rows": len(rows),
        "n_unique_ids": len(seen),
        "n_missing": len(missing),
        "n_empty": empty,
        "reasons": reasons,
    }


class IdenticalInputPredictionRegistry:
    """Safe cross-config prediction deduplicator (§7.5, §10, §21).

    If two configurations share the exact same model config, checkpoint, prompt, decoding, AND
    byte-identical rendered caption inputs across all queries, reuses the verified prediction file
    without redundant GPU compute and writes an explicit provenance link receipt.
    """

    def __init__(self, registry_path: str | Path) -> None:
        self.registry_path = Path(registry_path)
        self.entries: dict[str, dict[str, Any]] = load_json(self.registry_path) if self.registry_path.exists() else {}

    def register(self, input_fingerprint: str, source_task_id: str, prediction_path: str | Path, prediction_sha256: str) -> None:
        self.entries[input_fingerprint] = {
            "source_task_id": source_task_id,
            "prediction_path": str(prediction_path),
            "prediction_sha256": prediction_sha256,
            "registered_utc": utc_now_iso(),
        }
        atomic_write_json(self.registry_path, self.entries)

    def try_reuse(
        self,
        input_fingerprint: str,
        target_pred_path: str | Path,
        expected_ids: set[str],
    ) -> dict[str, Any] | None:
        hit = self.entries.get(input_fingerprint)
        if not hit:
            return None
        src = Path(hit["prediction_path"])
        val = validate_prediction_file(src, expected_ids=expected_ids, expected_sha256=hit["prediction_sha256"])
        if not val["valid"]:
            return None
        dst = Path(target_pred_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return {
            "reused_via_identical_input_fingerprint": True,
            "input_fingerprint": input_fingerprint,
            "source_task_id": hit["source_task_id"],
            "source_prediction_path": str(src),
            "copied_to": str(dst),
            "prediction_sha256": hit["prediction_sha256"],
        }


def build_asset_reuse_manifest(
    repo_root: str | Path = REPO_ROOT,
    server_paths_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    root = Path(repo_root)
    splits = load_frozen_splits(root)
    baseline_manifest_path = root / "research" / "original_paper_faithful_baseline" / "MANIFEST.json"
    bman = load_json(baseline_manifest_path) if baseline_manifest_path.exists() else {"files": []}
    sha_map = {e["path"]: e["sha256"] for e in bman.get("files", [])}

    reusable: list[dict[str, Any]] = []
    for (db, ranking, k), meta in sorted(REUSED_BASELINE_TASK_MAP.items()):
        rel_dir = meta["result_dir"]
        pred_rel_in_b = f"results/{Path(rel_dir).name}/generated_captions.json"
        pred_abs = root / rel_dir / "generated_captions.json"
        metrics_abs = root / rel_dir / "METRICS.json"
        exp_sha = sha_map.get(pred_rel_in_b)
        val = validate_prediction_file(pred_abs, expected_ids=splits["test2990_set"], expected_sha256=exp_sha)
        m_data = load_json(metrics_abs) if metrics_abs.exists() else {}
        reusable.append(
            {
                "task_id": f"p0__{db}__{ranking}__k{k}",
                "database": db,
                "ranking": ranking,
                "k": k,
                "prediction_file_rel": f"{rel_dir}/generated_captions.json",
                "reported_cider_100": round(float(m_data.get("CIDEr", 0.0)) * 100.0, 3) if m_data else None,
                "expected_cider_100": meta["expected_cider_100"],
                "inference_config_id": INFERENCE_CONFIG_ID_FAITHFUL,
                "checkpoint_name": "train_evcap_top7_bs1_prompt.pt",
                "prompt_name": "prompt_evcap_msrvtt_detail_smallcap.txt",
                "manifest_expected_sha256": exp_sha,
                "prediction_validation": val,
                "eligible_for_skip_validated": bool(val["valid"]),
                "server_check_required": "Confirm server checkpoint_sha256 and prompt_sha256 match baseline during Stage 1 preflight.",
            }
        )

    server_only = []
    if server_paths_config and "original_assets" in server_paths_config:
        for key, spath in sorted(server_paths_config["original_assets"].items()):
            server_only.append(
                {"asset_key": key, "server_path": spath, "local_status": "SERVER_PREFLIGHT_REQUIRED", "upload_policy": "FORBIDDEN"}
            )

    return {
        "schema": "uarcap_v3.asset_reuse_manifest.v1",
        "protocol_version": PROTOCOL_VERSION,
        "generated_utc": utc_now_iso(),
        "frozen_splits": {
            "test2990": 2990,
            "dev300": 300,
            "test2690": 2690,
            "test2990_sha256": splits["test2990_sha256"],
            "test2690_sha256": splits["test2690_sha256"],
            "dev300_sha256": splits["dev300_sha256"],
        },
        "reusable_completed_predictions": reusable,
        "n_reusable_verified_locally": sum(1 for r in reusable if r["eligible_for_skip_validated"]),
        "server_only_assets_inventory": server_only,
    }
