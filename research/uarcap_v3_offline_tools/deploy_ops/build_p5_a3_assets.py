#!/usr/bin/env python3
"""Standalone Zero-GPU P5 A3 (`a3_joint_qfes_adaptive`) Asset Builder & Verifier (Section 13).

Resolves the 3 P5 A3 `BLOCKED_BY_ASSET` tasks WITHOUT re-tuning on test2690, WITHOUT falling back
to A1/A2 when QFES utility is missing, WITHOUT overwriting already-valid A3 assets by default,
and WITHOUT running extra GPU feature extraction.

Supports `--dry-run` (default read-only precheck), `--write` (atomic write into `assets/adaptive/`),
and `--require-maintenance-window` (production safety guard).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from uarcap_qfes.adaptive_budget import build_adaptive_ext_payload
from uarcap_qfes.atomic_io import atomic_write_json, load_json, sha256_file, utc_now_iso
from uarcap_qfes.qfes_filter import PromptTokenBudgetCounter, load_vicuna_prompt_token_counter
from uarcap_qfes.reranking import normalize_msrvtt_raw_top20_to_entries

A3_DATABASES: tuple[str, ...] = ("msrvtt_orig", "videoufo_100k", "videoufo_full")

FROZEN_HISTORICAL_P5_PARAMS: dict[str, float] = {
    "a1_abstain_sim": 0.22,
    "a1_rel_drop_ratio": 0.90,
    "a2_novel_gain_min": 0.45,
    "a3_joint_stop": 0.30,
}


def _build_sim_lookup(top20: Mapping[str, Any], orig_reranked: Mapping[str, Any]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for qid, row in orig_reranked.items():
        caps = [str(c) for c in row[0]]
        score_map: dict[str, float] = {}
        for entry in top20.get(qid, []):
            c = str(entry.get("caption", ""))
            if c not in score_map:
                score_map[c] = float(entry.get("sim", entry.get("score", 0.0)))
        out[qid] = [score_map.get(c, 0.0) for c in caps]
    return out


def build_p5_a3_assets(
    *,
    runtime_root: Path,
    server_paths: Mapping[str, Any],
    ordered_test2990_ids: Sequence[str],
    databases: Sequence[str] = A3_DATABASES,
    prompt_counter: PromptTokenBudgetCounter | None = None,
    dry_run: bool = True,
    force_overwrite: bool = False,
    require_maintenance_window: bool = False,
) -> dict[str, Any]:
    """Verify or materialize the 3 frozen P5-A3 evidence packs strictly from real QFES utility JSONs."""
    if (not dry_run) and require_maintenance_window and (not (Path(runtime_root) / "MAINTENANCE_WINDOW.json").is_file()):
        raise RuntimeError(
            "REFUSED_P5_A3_WRITE_OUTSIDE_MAINTENANCE: MAINTENANCE_WINDOW.json must be active before writing production A3 assets."
        )

    assets = server_paths["original_assets"]
    assets_root = runtime_root / "assets"
    a_out = assets_root / "adaptive"
    cal_p = a_out / "P5_DEV300_CALIBRATION_RECEIPT.json"
    if not cal_p.is_file():
        alt_cal = runtime_root / "p5_adaptive" / "P5_DEV300_CALIBRATION_RECEIPT.json"
        if alt_cal.is_file():
            cal_p = alt_cal

    if not cal_p.is_file():
        raise FileNotFoundError(
            f"Frozen P5_DEV300_CALIBRATION_RECEIPT.json not found under {a_out} or {runtime_root / 'p5_adaptive'}. "
            "Refusing to fabricate uncalibrated A3 parameters."
        )

    frozen_cal = load_json(cal_p)
    frozen_params = dict(frozen_cal.get("params") or frozen_cal.get("selected_params") or {})
    if not frozen_params:
        raise ValueError(f"Calibration receipt {cal_p} has empty `params`; refusing to substitute defaults.")

    if len(ordered_test2990_ids) != len(set(ordered_test2990_ids)):
        raise ValueError("ordered_test2990_ids contains duplicate IDs")

    if prompt_counter is None:
        prompt_counter = load_vicuna_prompt_token_counter(
            assets["vicuna_tokenizer_dir"],
            assets["prompt_original"],
        )

    per_db: dict[str, Any] = {}
    all_ready = True
    for db in databases:
        util_p = assets_root / "qfes" / f"{db}__f5_cap_utility__k7.json"
        target_p = a_out / f"{db}__a3_joint_qfes_adaptive.json"
        diag_out_p = a_out / f"{db}__a3_joint_qfes_adaptive__diag.json"

        if db == "msrvtt_orig":
            top20_p = Path(assets["msrvtt_raw_top20_sim"])
            orig_p = Path(assets["msrvtt_reranked_rouge"])
        else:
            sc = db.replace("videoufo_", "")
            top20_p = assets_root / "retrieval" / f"chain_a_{sc}_top20.json"
            orig_p = assets_root / "reranked" / f"chain_a_{sc}_original.json"

        missing = [str(p) for p in (util_p, top20_p, orig_p) if not p.is_file()]
        if missing:
            all_ready = False
            per_db[db] = {
                "status": "BLOCKED_MISSING_UPSTREAM_ASSET",
                "missing_files": missing,
                "fallback_to_a1_forbidden": True,
                "gpu_feature_compute_needed": not util_p.is_file(),
            }
            continue

        if dry_run:
            per_db[db] = {
                "status": "READY_TO_BUILD_ZERO_GPU",
                "utility_path": str(util_p),
                "utility_sha256": sha256_file(util_p),
                "target_path": str(target_p),
                "target_already_exists": target_p.is_file(),
                "gpu_feature_compute_needed": False,
            }
            continue

        if target_p.is_file() and not force_overwrite:
            existing_ext = load_json(target_p)
            if set(existing_ext.keys()) == set(ordered_test2990_ids):
                per_db[db] = {
                    "status": "PRESERVED_EXISTING_VALID_ASSET",
                    "n_queries": len(existing_ext),
                    "target_path": str(target_p),
                    "target_sha256": sha256_file(target_p),
                    "utility_sha256": sha256_file(util_p),
                    "gpu_feature_compute_needed": False,
                }
                continue

        top20_raw = load_json(top20_p)
        top20_db = normalize_msrvtt_raw_top20_to_entries(top20_raw) if db == "msrvtt_orig" else top20_raw
        orig_r = load_json(orig_p)
        util_db = load_json(util_p)

        expected_set = set(ordered_test2990_ids)
        missing_in_util = sorted(expected_set - set(util_db.keys()))
        missing_in_orig = sorted(expected_set - set(orig_r.keys()))
        if missing_in_util or missing_in_orig:
            raise ValueError(
                f"Incomplete query coverage for {db}: missing_in_util={len(missing_in_util)}, missing_in_orig={len(missing_in_orig)}"
            )
        empty_util = [q for q in ordered_test2990_ids if not util_db.get(q)]
        if empty_util:
            raise ValueError(f"Empty QFES utility vectors in {db} for {len(empty_util)} queries (sample={empty_util[:5]})")

        sim_db = _build_sim_lookup(top20_db, orig_r)
        a_out.mkdir(parents=True, exist_ok=True)
        ext_p, diag_p = build_adaptive_ext_payload(
            ordered_test2990_ids,
            orig_r,
            policy="a3_joint_qfes_adaptive",
            params=frozen_params,
            sim_lookup=sim_db,
            qfes_cap_utility=util_db,
            prompt_counter=prompt_counter,
        )
        diag_p["calibration_receipt_path"] = str(cal_p)
        diag_p["calibration_receipt_sha256"] = sha256_file(cal_p)
        diag_p["qfes_utility_sha256"] = sha256_file(util_p)
        diag_p["frozen_params_used"] = frozen_params
        diag_p["test2690_tuned"] = False

        atomic_write_json(target_p, ext_p, indent=1, sort_keys=False)
        atomic_write_json(diag_out_p, diag_p)
        per_db[db] = {
            "status": "BUILT_AND_VERIFIED",
            "n_queries": len(ext_p),
            "target_path": str(target_p),
            "target_sha256": sha256_file(target_p),
            "diag_path": str(diag_out_p),
            "utility_sha256": sha256_file(util_p),
            "k_distribution": diag_p.get("k_distribution"),
            "mean_full_prompt_tokens": diag_p.get("mean_full_prompt_tokens"),
            "gpu_feature_compute_needed": False,
        }

    receipt = {
        "schema": "uarcap_v3.p5_a3_asset_build_receipt.v1",
        "generated_utc": utc_now_iso(),
        "dry_run": dry_run,
        "calibration_receipt_path": str(cal_p),
        "calibration_receipt_sha256": sha256_file(cal_p),
        "frozen_params_used": frozen_params,
        "tokenizer_provenance": prompt_counter.tokenizer_provenance,
        "all_databases_ready": all_ready,
        "databases": per_db,
    }
    if not dry_run:
        atomic_write_json(a_out / "P5_A3_ASSET_BUILD_RECEIPT.json", receipt)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build or dry-run verify P5 A3 adaptive evidence packs (0 GPU).")
    ap.add_argument("--runtime-root", type=Path, required=True)
    ap.add_argument("--server-paths", type=Path, required=True)
    ap.add_argument("--ids-manifest", type=Path, required=True, help="Ordered 2990 test IDs file")
    ap.add_argument("--write", action="store_true", help="Actually write A3 packs (default is read-only --dry-run)")
    ap.add_argument("--force-overwrite", action="store_true", help="Overwrite already-valid existing A3 packs")
    ap.add_argument("--require-maintenance-window", action="store_true", help="Require MAINTENANCE_WINDOW.json before --write")
    args = ap.parse_args(argv)

    sp = load_json(args.server_paths)
    ids = [ln.strip() for ln in args.ids_manifest.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    res = build_p5_a3_assets(
        runtime_root=args.runtime_root,
        server_paths=sp,
        ordered_test2990_ids=ids,
        dry_run=not args.write,
        force_overwrite=args.force_overwrite,
        require_maintenance_window=args.require_maintenance_window,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["all_databases_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
