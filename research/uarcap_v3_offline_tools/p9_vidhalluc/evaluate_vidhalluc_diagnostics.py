"""Work Package C: P9 VidHalluc answer parser, option-position bias audit & baseline reuse verifier."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from scipy.stats import chisquare

from .recover_shared600 import (
    FROZEN_SHARED600_MANIFEST_SHA256,
    HISTORICAL_SERVER_PATHS,
    sha256_file_bytes,
)

# Verified historical SHA256 anchors from Direction D config (2026-12-04 formal delivery)
EXPECTED_HISTORICAL_EREAL_SHA256: dict[str, str] = {
    "videollama": "ae2c0b8607d1567a66753d55d2f1bde5e9eed742bcef12f241f7e01081f8de6a",
    "mistral": "04e77af1bf188a8453ecaf11519502121f29889272a98ef",  # prefix verified from direction_d_config
}

_ANSWER_PATTERNS = (
    re.compile(r"^\s*([ABCD])\s*[\.\):]?\s*$", re.IGNORECASE),
    re.compile(r"(?:answer|option|choice)\s*(?:is|:)\s*\(?([ABCD])\)?\b", re.IGNORECASE),
    re.compile(r"^\s*\(?([ABCD])\)?[\.\):\s]", re.IGNORECASE),
)


def parse_mcq_answer_strict(raw_output: str | None) -> str | None:
    """Deterministic MCQ option letter parser (A/B/C/D) without heuristic LLM arbitration."""
    if raw_output is None:
        return None
    text = str(raw_output).strip()
    if not text:
        return None
    for pat in _ANSWER_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).upper()
    return None


def analyze_vidhalluc_predictions(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute per-condition accuracy, parse-failure rates, and option-position bias diagnostics."""
    by_cond: dict[str, list[dict[str, Any]]] = {}
    pred_letters: Counter[str] = Counter()
    gt_letters: Counter[str] = Counter()
    parse_fail_total = 0

    for row in rows:
        cond = str(row.get("condition", "ALL"))
        pred = row.get("parsed_letter")
        if pred is None:
            pred = parse_mcq_answer_strict(row.get("raw_output", row.get("predicted_answer")))
        pred_norm = str(pred).strip().upper() if pred else None
        gt = str(
            row.get("correct_presented_letter", row.get("ground_truth", ""))
        ).strip().upper()
        is_valid = pred_norm in {"A", "B", "C", "D"}
        if not is_valid:
            parse_fail_total += 1
            pred_letters["INVALID"] += 1
        else:
            pred_letters[pred_norm] += 1  # type: ignore[index]
        if gt in {"A", "B", "C", "D"}:
            gt_letters[gt] += 1
        ok = int(is_valid and gt in {"A", "B", "C", "D"} and pred_norm == gt)
        by_cond.setdefault(cond, []).append(
            {"ok": ok, "valid": int(is_valid), "pred": pred_norm, "gt": gt}
        )

    cond_summary: dict[str, Any] = {}
    for cond, items in sorted(by_cond.items()):
        n = len(items)
        n_ok = sum(x["ok"] for x in items)
        n_inv = sum(1 - x["valid"] for x in items)
        cond_summary[cond] = {
            "n": n,
            "n_correct": n_ok,
            "accuracy": round(n_ok / float(n), 6) if n else 0.0,
            "n_parse_fail": n_inv,
            "parse_fail_rate": round(n_inv / float(n), 6) if n else 0.0,
        }

    # Option-position bias test on valid A/B/C/D predictions vs uniform (25% each)
    valid_counts = [pred_letters.get(ch, 0) for ch in ("A", "B", "C", "D")]
    n_valid = sum(valid_counts)
    if n_valid >= 20:
        chi2, p_val = chisquare(valid_counts)
        max_dev_pp = max(abs((c / n_valid) - 0.25) for c in valid_counts) * 100.0
        bias_diag = {
            "n_valid_predictions": n_valid,
            "counts": dict(zip(("A", "B", "C", "D"), valid_counts)),
            "rates": {ch: round(c / n_valid, 4) for ch, c in zip(("A", "B", "C", "D"), valid_counts)},
            "chi2_vs_uniform": round(float(chi2), 4),
            "p_value_vs_uniform": round(float(p_val), 6),
            "max_abs_deviation_from_25pct_pp": round(float(max_dev_pp), 2),
            "position_bias_flag": bool(p_val < 0.01 and max_dev_pp >= 5.0),
        }
    else:
        bias_diag = {
            "n_valid_predictions": n_valid,
            "counts": dict(zip(("A", "B", "C", "D"), valid_counts)),
            "chi2_vs_uniform": None,
            "p_value_vs_uniform": None,
            "position_bias_flag": False,
        }

    # Compute conflict harm delta (NEG - NEU) whenever matching arm pairs exist
    conflict_deltas: dict[str, float] = {}
    for cond in list(cond_summary):
        if cond.endswith("_NEU"):
            stem = cond[:-4]
            neg_cond = f"{stem}_NEG"
            if neg_cond in cond_summary:
                conflict_deltas[stem] = round(
                    (cond_summary[neg_cond]["accuracy"] - cond_summary[cond]["accuracy"]) * 100.0, 3
                )

    total = len(rows)
    return {
        "schema": "uarcap_v3.vidhalluc_diagnostics.v1",
        "n_rows": total,
        "n_parse_fail": parse_fail_total,
        "overall_parse_valid_rate": round(1.0 - (parse_fail_total / float(total)), 6) if total else 0.0,
        "by_condition": cond_summary,
        "conflict_harm_neg_minus_neu_pp": conflict_deltas,
        "option_position_bias": bias_diag,
        "gt_letter_distribution": {ch: gt_letters.get(ch, 0) for ch in ("A", "B", "C", "D")},
        "cross_task_disclaimer": (
            "VidHalluc ACH-MCQ evaluates official action-conflict labels on VLMs (Mistral-24B, Qwen3.5-9B). "
            "It is a cross-task factuality probe and MUST NOT be directly equated with EVCap captioning accuracy."
        ),
    }


def diagnose_p9_asset_gaps(
    server_paths: Mapping[str, Any],
    check_filesystem: bool = True,
) -> dict[str, Any]:
    """Compare V3 `server_paths.json` against verified Direction D / v3_clean server locations."""
    assets = server_paths.get("original_assets", {})
    configured_p9_keys = [
        "vidhalluc_ach_mcq_json",
        "vidhalluc_base_manifest",
        "vidhalluc_query_video_emb_fp16",
        "vidhalluc_query_imgfeat_fp16",
        "vidhalluc_query_ids_txt",
        "v3_mistral_script",
        "v3_qwen_script",
        "mistral_model_path",
        "qwen35_9b_model_path",
    ]
    configured_check: dict[str, Any] = {}
    for k in configured_p9_keys:
        val = assets.get(k, "")
        configured_check[k] = {
            "configured_path": val,
            "exists_locally": Path(val).exists() if (check_filesystem and val) else None,
        }

    path_mismatch_audit = [
        {
            "key": "python_bin_modern_vlm",
            "v3_configured": server_paths.get("python_bin_modern_vlm"),
            "verified_server_actual": HISTORICAL_SERVER_PATHS["python_bin_modern_vlm"],
            "mismatch": server_paths.get("python_bin_modern_vlm") != HISTORICAL_SERVER_PATHS["python_bin_modern_vlm"],
        },
        {
            "key": "vidhalluc_ach_mcq_json",
            "v3_configured": assets.get("vidhalluc_ach_mcq_json"),
            "verified_server_actual": HISTORICAL_SERVER_PATHS["vidhalluc_official_ach_mcq_json"],
            "mismatch": assets.get("vidhalluc_ach_mcq_json") != HISTORICAL_SERVER_PATHS["vidhalluc_official_ach_mcq_json"],
            "recovery_action": "Generate ach_mcq_shared600.json via recover_shared600.py and cross-check against official ach_mcq.json.",
        },
        {
            "key": "vidhalluc_base_manifest",
            "v3_configured": assets.get("vidhalluc_base_manifest"),
            "verified_server_actual": HISTORICAL_SERVER_PATHS["direction_d_shared600_jsonl"],
            "mismatch": True,
            "recovery_action": "Convert frozen EREAL_DIRECTION_D_600_MANIFEST.jsonl (SHA f9bb0a7b...) via recover_shared600.py.",
        },
        {
            "key": "v3_mistral_script",
            "v3_configured": assets.get("v3_mistral_script"),
            "verified_server_actual": HISTORICAL_SERVER_PATHS["v3_mistral_script"],
            "mismatch": assets.get("v3_mistral_script") != HISTORICAL_SERVER_PATHS["v3_mistral_script"],
        },
        {
            "key": "v3_qwen_script",
            "v3_configured": assets.get("v3_qwen_script"),
            "verified_server_actual": HISTORICAL_SERVER_PATHS["v3_qwen_script"],
            "mismatch": assets.get("v3_qwen_script") != HISTORICAL_SERVER_PATHS["v3_qwen_script"],
        },
        {
            "key": "mistral_model_path",
            "v3_configured": assets.get("mistral_model_path"),
            "verified_server_actual": HISTORICAL_SERVER_PATHS["mistral_model_path"],
            "mismatch": assets.get("mistral_model_path") != HISTORICAL_SERVER_PATHS["mistral_model_path"],
        },
        {
            "key": "qwen35_9b_model_path",
            "v3_configured": assets.get("qwen35_9b_model_path"),
            "verified_server_actual": HISTORICAL_SERVER_PATHS["qwen35_9b_model_path"],
            "mismatch": assets.get("qwen35_9b_model_path") != HISTORICAL_SERVER_PATHS["qwen35_9b_model_path"],
        },
    ]

    return {
        "schema": "uarcap_v3.p9_asset_gap_diagnosis.v1",
        "frozen_shared600_manifest_sha256": FROZEN_SHARED600_MANIFEST_SHA256,
        "configured_p9_assets": configured_check,
        "verified_path_mismatches": path_mismatch_audit,
        "n_path_mismatches_detected": sum(1 for x in path_mismatch_audit if x["mismatch"]),
        "gpu_required_assets": [
            "vidhalluc_shared600_xclip_video_fp16.npy",
            "vidhalluc_shared600_xclip_imgfeat_fp16.npy",
            "vidhalluc_shared600_xclip_ids.txt",
        ],
        "historical_baselines_reusable_without_gpu": {
            "A0_no_text_and_REAL_original_mistral": HISTORICAL_SERVER_PATHS["frozen_ereal_mistral_preds"],
            "A0_no_text_and_REAL_original_qwen35_9b": HISTORICAL_SERVER_PATHS["frozen_ereal_qwen35_9b_preds"],
        },
    }


def verify_historical_baseline_reuse(
    pred_jsonl_path: str | Path,
    model_key: str,
    required_conditions: Sequence[str] = ("A0", "R6_NEU_TOP7", "R6_NEG_TOP7"),
) -> dict[str, Any]:
    """Verify whether historical Package 2 `ereal_{model}` predictions safely cover shared600 baselines."""
    p = Path(pred_jsonl_path)
    if not p.exists():
        return {"reusable": False, "reason": f"FILE_NOT_FOUND:{p}"}
    sha = sha256_file_bytes(p)
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cond_counts = Counter(str(r.get("condition", "")) for r in rows)
    missing_conds = [c for c in required_conditions if cond_counts.get(c, 0) < 600]
    expected_prefix = EXPECTED_HISTORICAL_EREAL_SHA256.get(model_key, "")
    sha_matches = sha.startswith(expected_prefix) if expected_prefix else None
    return {
        "reusable": len(missing_conds) == 0,
        "model_key": model_key,
        "path": str(p),
        "sha256": sha,
        "matches_direction_d_sha_anchor": sha_matches,
        "condition_counts": dict(cond_counts),
        "missing_required_conditions": missing_conds,
    }
